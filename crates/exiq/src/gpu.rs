use std::ffi::c_void;
use std::sync::Mutex;

use exiq_cuda as cu;
use exiq_cuda::{CudaBuffer, ExKv, KvPager};
use exiq_format::ModelMeta;

use crate::error::{Error, Result};
use crate::excache::{self, ExCacheConfig, ExCacheInfo, PageIndex, PAGE_TOKENS};
use crate::model::{FRef, Model};
use crate::session::{Prefill, PrefillStatus};

const _: () = assert!(cu::KV_PAGE == PAGE_TOKENS);

pub(crate) const PREFILL_CHUNK_SIZE: usize = 512;

pub(crate) static GPU_LOCK: Mutex<()> = Mutex::new(());

enum KvStore {
    Plain(KvPager),
    Ex(ExKv),
}

impl KvStore {

    fn handle(&self) -> &KvPager {
        match self {
            KvStore::Plain(k) => k,
            KvStore::Ex(e) => e.handle(),
        }
    }
}

struct Workspace {
    d_x: CudaBuffer,
    d_x_norm: CudaBuffer,
    d_q: CudaBuffer,
    d_k: CudaBuffer,
    d_v: CudaBuffer,
    kv: KvStore,
    d_attn_out: CudaBuffer,
    d_act: CudaBuffer,
    d_logits: CudaBuffer,
    d_xq: CudaBuffer,
    d_xmeta: CudaBuffer,

    d_batch_x: CudaBuffer,
    d_batch_x_fp16: CudaBuffer,
    d_batch_q: CudaBuffer,
    d_batch_k: CudaBuffer,
    d_batch_v: CudaBuffer,
    d_batch_attn_out: CudaBuffer,
    d_batch_gate: CudaBuffer,
    d_batch_up: CudaBuffer,
    d_batch_act: CudaBuffer,
    d_batch_mlp_out: CudaBuffer,
}

impl Workspace {
    fn new(m: &ModelMeta, n_logits: usize, ex: Option<&ExCacheConfig>) -> Option<Self> {
        let q_dim = m.q_dim();
        let kv_dim = m.kv_dim();
        let max_cols = m.dim.max(m.hidden_dim).max(q_dim);
        let rows = PREFILL_CHUNK_SIZE;
        let kv = match ex {
            None => KvStore::Plain(KvPager::new(m.n_layers, m.n_kv_heads, m.head_dim)?),
            Some(c) => {
                let limit = c.host_kv_bytes.min(usize::MAX as u64) as usize;
                KvStore::Ex(ExKv::new(m.n_layers, m.n_kv_heads, m.head_dim, limit)?)
            }
        };
        Some(Self {
            d_x: CudaBuffer::new(m.dim * 4)?,
            d_x_norm: CudaBuffer::new(m.dim * 4)?,
            d_q: CudaBuffer::new(q_dim * 4)?,
            d_k: CudaBuffer::new(kv_dim * 4)?,
            d_v: CudaBuffer::new(kv_dim * 4)?,
            kv,
            d_attn_out: CudaBuffer::new(q_dim * 4)?,
            d_act: CudaBuffer::new(m.hidden_dim * 4)?,
            d_logits: CudaBuffer::new(n_logits * 4)?,
            d_xq: CudaBuffer::new(max_cols)?,
            d_xmeta: CudaBuffer::new((max_cols / 32) * 8)?,

            d_batch_x: CudaBuffer::new(rows * m.dim * 4)?,

            d_batch_x_fp16: CudaBuffer::new(rows * max_cols * 2)?,
            d_batch_q: CudaBuffer::new(rows * q_dim * 4)?,
            d_batch_k: CudaBuffer::new(rows * kv_dim * 4)?,
            d_batch_v: CudaBuffer::new(rows * kv_dim * 4)?,
            d_batch_attn_out: CudaBuffer::new(rows * q_dim * 4)?,
            d_batch_gate: CudaBuffer::new(rows * m.hidden_dim * 4)?,
            d_batch_up: CudaBuffer::new(rows * m.hidden_dim * 4)?,
            d_batch_act: CudaBuffer::new(rows * m.hidden_dim * 4)?,
            d_batch_mlp_out: CudaBuffer::new(rows * m.dim * 4)?,
        })
    }
}

struct ExRuntime {
    cfg: ExCacheConfig,
    budget_pages: usize,
    index: PageIndex,
    fetched_total: u64,
    evicted_total: u64,
    forgotten_total: u64,
    last_fetched: Vec<usize>,
    last_evicted: Vec<usize>,
    last_hits: Vec<(usize, f32)>,

    ingest: bool,
}

fn eff_budget(rt: &ExRuntime) -> usize {
    if rt.ingest && rt.cfg.ingest_window_pages > 0 {
        rt.budget_pages.min(rt.cfg.sink_pages + rt.cfg.ingest_window_pages.max(rt.cfg.recent_pages))
    } else {
        rt.budget_pages
    }
}

pub(crate) struct GpuState {
    ws: Workspace,
    ex: Option<ExRuntime>,
}

#[inline(always)]
fn wp(base: *const c_void, off: usize) -> *const c_void {

    unsafe { (base as *const u8).add(off) as *const c_void }
}

#[inline(always)]
fn fp(base: *const c_void, r: FRef) -> *const c_void {
    wp(base, r.offset)
}

fn make_room(e: &mut ExKv, rt: &mut ExRuntime, k: usize, protect: &[usize]) -> std::result::Result<Vec<usize>, String> {
    let total = e.n_pages();
    let mut evictable: Vec<bool> = (0..total).map(|p| e.is_resident(p) && e.has_host(p)).collect();
    for &p in protect {
        if p < total {
            evictable[p] = false;
        }
    }
    let victims = excache::pick_victims(&rt.index, &evictable, total + 1, k, &rt.cfg);
    if victims.len() < k {
        return Err("no evictable KV pages: increase the ExCache VRAM budget".to_string());
    }
    for &p in &victims {
        e.evict(p)?;
        rt.evicted_total += 1;
    }
    Ok(victims)
}

fn forget_one(e: &mut ExKv, rt: &mut ExRuntime) -> std::result::Result<(), String> {
    let total = e.n_pages();
    let forgettable: Vec<bool> = (0..total).map(|p| e.has_host(p) && !e.is_resident(p)).collect();
    let victims = excache::pick_forget(&rt.index, &forgettable, total, 1, &rt.cfg);
    match victims.first() {
        Some(&p) => {
            e.forget(p)?;
            rt.forgotten_total += 1;
            Ok(())
        }
        None => Err("host KV budget exceeded and there is no page that may be forgotten".to_string()),
    }
}

fn ensure_saved(e: &mut ExKv, rt: &mut ExRuntime, upto: usize) -> std::result::Result<(), String> {
    loop {
        match e.save_full_pages(upto) {
            Ok(()) => return Ok(()),
            Err(msg) if msg == exiq_cuda::HOST_FULL => forget_one(e, rt)?,
            Err(msg) => return Err(msg),
        }
    }
}

fn learn_capacity(e: &ExKv, rt: &mut ExRuntime) {
    if !e.can_alloc_page() && rt.budget_pages > e.n_resident() {
        rt.budget_pages = e.n_resident().max(rt.cfg.min_budget_pages());
    }
}

fn reserve(
    kv: &mut KvStore,
    ex: &mut Option<ExRuntime>,
    real_pos: usize,
    len: usize,
) -> std::result::Result<usize, String> {
    match kv {
        KvStore::Plain(k) => {
            k.ensure(real_pos + len - 1)?;
            Ok(real_pos)
        }
        KvStore::Ex(e) => {
            let rt = ex.as_mut().ok_or("excache runtime is missing")?;
            let last_page = (real_pos + len - 1) / PAGE_TOKENS;

            ensure_saved(e, rt, real_pos / PAGE_TOKENS)?;
            while e.n_pages() <= last_page {
                learn_capacity(e, rt);
                if e.n_resident() >= eff_budget(rt) || !e.can_alloc_page() {
                    make_room(e, rt, 1, &[])?;
                }
                e.append_page()?;
            }
            e.commit_table();
            e.compact_pos(real_pos).ok_or_else(|| "KV page is not active".to_string())
        }
    }
}

impl GpuState {
    pub fn new(model: &Model, ex: Option<&ExCacheConfig>) -> Result<Self> {
        let ws = Workspace::new(&model.meta, model.n_logits(), ex)
            .ok_or_else(|| Error::OutOfMemory("cannot allocate GPU workspace".into()))?;

        let ex_rt = match (ex, &ws.kv) {
            (Some(cfg), KvStore::Ex(kv)) => {
                cfg.validate()?;
                let page_bytes = kv.page_bytes() as u64;

                let free = cu::gpu_mem_free_bytes() as u64;
                let usable = free.saturating_sub(cu::KV_VRAM_RESERVE as u64);
                let usable = (usable as f64 * (1.0 - cfg.reserve_ratio as f64)) as u64;
                let budget_bytes = cfg.vram_kv_bytes.map_or(usable, |b| b.min(usable));
                let budget_pages = (budget_bytes / page_bytes.max(1)) as usize;
                if budget_pages < cfg.min_budget_pages() {
                    return Err(Error::OutOfMemory(format!(
                        "ExCache needs at least {} KV pages ({} MiB) of VRAM, available {} pages",
                        cfg.min_budget_pages(),
                        (cfg.min_budget_pages() as u64 * page_bytes) >> 20,
                        budget_pages
                    )));
                }
                Some(ExRuntime {
                    cfg: cfg.clone(),
                    budget_pages,
                    index: PageIndex::new(model.meta.dim),
                    fetched_total: 0,
                    evicted_total: 0,
                    forgotten_total: 0,
                    last_fetched: Vec::new(),
                    last_evicted: Vec::new(),
                    last_hits: Vec::new(),
                    ingest: false,
                })
            }
            _ => None,
        };
        Ok(Self { ws, ex: ex_rt })
    }

    pub fn kv_reserved_bytes(&self) -> usize {
        match &self.ws.kv {
            KvStore::Plain(k) => k.used_bytes(),
            KvStore::Ex(e) => e.vram_bytes(),
        }
    }

    pub fn align_prefix(&self, prefix: usize, cached_len: usize) -> usize {
        if self.ex.is_none() || prefix == cached_len {
            prefix
        } else {
            prefix / PAGE_TOKENS * PAGE_TOKENS
        }
    }

    pub fn prepare(&mut self, model: &Model, cached: &[u32], new_tokens: &[u32], retrieve: bool) -> Result<()> {
        let Self { ws, ex } = self;
        let (KvStore::Ex(kv), Some(rt)) = (&mut ws.kv, ex.as_mut()) else {
            return Ok(());
        };

        let full_pages = cached.len() / PAGE_TOKENS;
        let keep = (cached.len() + PAGE_TOKENS - 1) / PAGE_TOKENS;
        kv.truncate_to_pages(keep);
        rt.index.truncate(full_pages, cached);
        ensure_saved(kv, rt, full_pages).map_err(Error::KvCapacity)?;
        rt.index.update(cached, model.embed());

        rt.last_fetched.clear();
        rt.last_evicted.clear();
        rt.last_hits.clear();

        if retrieve && full_pages > 0 && !new_tokens.is_empty() {
            rt.index.turn += 1;
            let query = rt.index.query_vector(new_tokens, model.embed());
            let resident = kv.resident_flags();
            let alive: Vec<bool> = (0..kv.n_pages()).map(|p| !kv.is_dead(p)).collect();
            let plan =
                excache::make_plan(&mut rt.index, &resident, &alive, full_pages, rt.budget_pages, &query, &rt.cfg);
            rt.last_evicted = plan.evict.clone();
            rt.last_fetched = plan.fetch.clone();
            rt.last_hits = plan.hits.clone();

            let mut protect: Vec<usize> = plan.fetch.clone();
            protect.extend(plan.hits.iter().map(|&(p, _)| p));

            for &p in &plan.evict {
                kv.evict(p).map_err(Error::KvCapacity)?;
            }
            rt.evicted_total += plan.evict.len() as u64;
            for &p in &plan.fetch {

                learn_capacity(kv, rt);
                if !kv.can_alloc_page() {
                    let evicted = make_room(kv, rt, 1, &protect).map_err(Error::KvCapacity)?;
                    rt.last_evicted.extend(evicted);
                }
                kv.fetch(p).map_err(Error::KvCapacity)?;
                rt.fetched_total += 1;
            }
        }
        kv.commit_table();
        Ok(())
    }

    pub fn ingest_split(&self, todo_len: usize) -> Option<usize> {
        let rt = self.ex.as_ref()?;
        if rt.cfg.ingest_window_pages == 0 {
            return None;
        }
        let tail = rt.cfg.query_tail_tokens;
        if todo_len > tail + PREFILL_CHUNK_SIZE {
            Some(todo_len - tail)
        } else {
            None
        }
    }

    pub fn set_ingest(&mut self, on: bool) {
        let Self { ws, ex } = self;
        let (KvStore::Ex(kv), Some(rt)) = (&mut ws.kv, ex.as_mut()) else {
            return;
        };
        rt.ingest = on && rt.cfg.ingest_window_pages > 0;
        if rt.ingest {
            let target = eff_budget(rt);
            if kv.n_resident() > target {
                let upto = kv.n_pages().saturating_sub(1);
                let _ = ensure_saved(kv, rt, upto);
                let mut excess = kv.n_resident() - target;
                while excess > 0 {
                    if make_room(kv, rt, 1, &[]).is_err() {
                        break;
                    }
                    excess -= 1;
                }
                kv.commit_table();
            }
        }
    }

    pub fn pin_prefix(&mut self, tokens: usize) {
        if let Some(rt) = self.ex.as_mut() {
            rt.index.set_pinned_prefix((tokens + PAGE_TOKENS - 1) / PAGE_TOKENS);
        }
    }

    pub fn excache_info(&self) -> Option<ExCacheInfo> {
        let (KvStore::Ex(kv), Some(rt)) = (&self.ws.kv, self.ex.as_ref()) else {
            return None;
        };
        Some(ExCacheInfo {
            pages_total: kv.n_pages(),
            pages_resident: kv.n_resident(),
            pages_host: (0..kv.n_pages()).filter(|&p| kv.has_host(p)).count(),
            budget_pages: rt.budget_pages,
            page_tokens: PAGE_TOKENS,
            vram_bytes: kv.vram_bytes() as u64,
            host_bytes: kv.host_bytes() as u64,
            fetched_total: rt.fetched_total,
            evicted_total: rt.evicted_total,
            pages_forgotten: kv.n_forgotten(),
            forgotten_total: rt.forgotten_total,
            last_fetched: rt.last_fetched.clone(),
            last_evicted: rt.last_evicted.clone(),
            last_hits: rt.last_hits.clone(),
        })
    }

    pub fn prefill(
        &mut self,
        model: &Model,
        tokens: &[u32],
        start_pos: usize,
        cancel: &dyn Fn() -> bool,
        logits: &mut [f32],
    ) -> Result<Prefill> {
        let cfg = &model.meta;
        let (dim, hidden, hd) = (cfg.dim, cfg.hidden_dim, cfg.head_dim);
        let eps = cfg.rms_eps;
        let sqrt_hd = (hd as f32).sqrt();
        let d_model = model.gpu_ptr();
        let embed = model.embed();
        let Self { ws, ex } = self;

        let mut pos = start_pos;
        let mut done = 0usize;
        let mut last_len = 0usize;

        while done < tokens.len() {
            if cancel() {
                return Ok(Prefill { done, status: PrefillStatus::Cancelled });
            }
            let chunk_len = (tokens.len() - done).min(PREFILL_CHUNK_SIZE);

            let c0 = match reserve(&mut ws.kv, ex, pos, chunk_len) {
                Ok(c) => c,
                Err(e) => {
                    log::warn!("exiq: KV cache full during prefill: {e}");
                    return Ok(Prefill { done, status: PrefillStatus::KvFull });
                }
            };

            let mut host = Vec::with_capacity(chunk_len * dim);
            for &tok in &tokens[done..done + chunk_len] {
                let off = tok as usize * dim;
                host.extend(embed[off..off + dim].iter().map(|v| v.to_f32()));
            }
            ws.d_batch_x.copy_from_host(&host);

            for (l, layer) in model.layers.iter().enumerate() {
                cu::gpu_rmsnorm_batch(&mut ws.d_batch_x_fp16, &ws.d_batch_x, fp(d_model, layer.in_norm), chunk_len, dim, eps);

                cu::gpu_gemm_w4a16_wmma(d_model, layer.q.offset, &ws.d_batch_x_fp16, &mut ws.d_batch_q, chunk_len, layer.q.cols, layer.q.rows);
                cu::gpu_gemm_w4a16_wmma(d_model, layer.k.offset, &ws.d_batch_x_fp16, &mut ws.d_batch_k, chunk_len, layer.k.cols, layer.k.rows);
                cu::gpu_gemm_w4a16_wmma(d_model, layer.v.offset, &ws.d_batch_x_fp16, &mut ws.d_batch_v, chunk_len, layer.v.cols, layer.v.rows);

                if let Some(b) = layer.bq {
                    cu::gpu_add_bias_batch(&mut ws.d_batch_q, fp(d_model, b), chunk_len, layer.q.rows);
                }
                if let Some(b) = layer.bk {
                    cu::gpu_add_bias_batch(&mut ws.d_batch_k, fp(d_model, b), chunk_len, layer.k.rows);
                }
                if let Some(b) = layer.bv {
                    cu::gpu_add_bias_batch(&mut ws.d_batch_v, fp(d_model, b), chunk_len, layer.v.rows);
                }

                cu::gpu_rope_batch(&mut ws.d_batch_q, &mut ws.d_batch_k, cfg.n_heads, cfg.n_kv_heads, hd, pos, cfg.rope_theta, chunk_len);
                cu::gpu_kv_store_batch_paged(ws.kv.handle(), l, &ws.d_batch_k, &ws.d_batch_v, cfg.n_kv_heads, hd, c0, chunk_len);
                cu::gpu_attention_prefill_paged(&mut ws.d_batch_attn_out, &ws.d_batch_q, ws.kv.handle(), l, cfg.n_heads, cfg.n_kv_heads, hd, c0, chunk_len, sqrt_hd);

                cu::gpu_f32_to_f16(&mut ws.d_batch_x_fp16, &ws.d_batch_attn_out, chunk_len * layer.o.cols);
                cu::gpu_gemm_w4a16_wmma(d_model, layer.o.offset, &ws.d_batch_x_fp16, &mut ws.d_batch_mlp_out, chunk_len, layer.o.cols, layer.o.rows);
                cu::gpu_add_residual_batch(&mut ws.d_batch_x, &ws.d_batch_mlp_out, chunk_len * dim);

                cu::gpu_rmsnorm_batch(&mut ws.d_batch_x_fp16, &ws.d_batch_x, fp(d_model, layer.post_norm), chunk_len, dim, eps);
                cu::gpu_gemm_w4a16_wmma(d_model, layer.gate.offset, &ws.d_batch_x_fp16, &mut ws.d_batch_gate, chunk_len, dim, hidden);
                cu::gpu_gemm_w4a16_wmma(d_model, layer.up.offset, &ws.d_batch_x_fp16, &mut ws.d_batch_up, chunk_len, dim, hidden);
                cu::gpu_swiglu_batch(&mut ws.d_batch_act, &ws.d_batch_gate, &ws.d_batch_up, chunk_len * hidden);

                cu::gpu_f32_to_f16(&mut ws.d_batch_x_fp16, &ws.d_batch_act, chunk_len * hidden);
                cu::gpu_gemm_w4a16_wmma(d_model, layer.down.offset, &ws.d_batch_x_fp16, &mut ws.d_batch_mlp_out, chunk_len, hidden, dim);
                cu::gpu_add_residual_batch(&mut ws.d_batch_x, &ws.d_batch_mlp_out, chunk_len * dim);
            }

            done += chunk_len;
            pos += chunk_len;
            last_len = chunk_len;
        }

        unsafe {
            let src = (ws.d_batch_x.ptr as *const f32).add((last_len - 1) * dim) as *const c_void;
            cu::copy_gpu_to_gpu(&mut ws.d_x, src, dim * 4);
        }
        Self::write_logits(ws, model, logits);
        Ok(Prefill { done, status: PrefillStatus::Complete })
    }

    pub fn forward_token(&mut self, model: &Model, token: u32, pos: usize, logits: &mut [f32]) -> Result<()> {
        let cfg = &model.meta;
        let (dim, hidden, hd) = (cfg.dim, cfg.hidden_dim, cfg.head_dim);
        let eps = cfg.rms_eps;
        let sqrt_hd = (hd as f32).sqrt();
        let d_model = model.gpu_ptr();
        let Self { ws, ex } = self;

        let c = reserve(&mut ws.kv, ex, pos, 1).map_err(Error::KvCapacity)?;

        let embed = model.embed();
        let off = token as usize * dim;
        let host_x: Vec<f32> = embed[off..off + dim].iter().map(|v| v.to_f32()).collect();
        ws.d_x.copy_from_host(&host_x);

        for (l, layer) in model.layers.iter().enumerate() {
            cu::gpu_rmsnorm(&mut ws.d_x_norm, &ws.d_x, fp(d_model, layer.in_norm), dim, eps);
            cu::gpu_quantize_x_q8(&ws.d_x_norm, &mut ws.d_xq, &mut ws.d_xmeta, dim);

            cu::gpu_matvec_q4_dp4a(d_model, layer.q.offset, &ws.d_xq, &ws.d_xmeta, Some(&mut ws.d_q), layer.bq.map(|b| fp(d_model, b)), None, layer.q.rows, layer.q.cols);
            cu::gpu_matvec_q4_dp4a(d_model, layer.k.offset, &ws.d_xq, &ws.d_xmeta, Some(&mut ws.d_k), layer.bk.map(|b| fp(d_model, b)), None, layer.k.rows, layer.k.cols);
            cu::gpu_matvec_q4_dp4a(d_model, layer.v.offset, &ws.d_xq, &ws.d_xmeta, Some(&mut ws.d_v), layer.bv.map(|b| fp(d_model, b)), None, layer.v.rows, layer.v.cols);

            cu::gpu_rope(&mut ws.d_q, &mut ws.d_k, cfg.n_heads, cfg.n_kv_heads, hd, pos, cfg.rope_theta);
            cu::gpu_kv_store_paged(ws.kv.handle(), l, &ws.d_k, &ws.d_v, cfg.n_kv_heads, hd, c);
            cu::gpu_attention_decode_paged(&mut ws.d_attn_out, &ws.d_q, ws.kv.handle(), l, cfg.n_heads, cfg.n_kv_heads, hd, c, sqrt_hd);

            cu::gpu_quantize_x_q8(&ws.d_attn_out, &mut ws.d_xq, &mut ws.d_xmeta, layer.o.cols);
            cu::gpu_matvec_q4_dp4a(d_model, layer.o.offset, &ws.d_xq, &ws.d_xmeta, None, None, Some(&mut ws.d_x), layer.o.rows, layer.o.cols);

            cu::gpu_rmsnorm(&mut ws.d_x_norm, &ws.d_x, fp(d_model, layer.post_norm), dim, eps);
            cu::gpu_quantize_x_q8(&ws.d_x_norm, &mut ws.d_xq, &mut ws.d_xmeta, dim);

            cu::gpu_swiglu_dp4a(d_model, layer.gate.offset, layer.up.offset, &ws.d_xq, &ws.d_xmeta, &mut ws.d_act, hidden, dim);

            cu::gpu_quantize_x_q8(&ws.d_act, &mut ws.d_xq, &mut ws.d_xmeta, hidden);
            cu::gpu_matvec_q4_dp4a(d_model, layer.down.offset, &ws.d_xq, &ws.d_xmeta, None, None, Some(&mut ws.d_x), layer.down.rows, layer.down.cols);
        }

        Self::write_logits(ws, model, logits);
        Ok(())
    }

    fn write_logits(ws: &mut Workspace, model: &Model, logits: &mut [f32]) {
        let d_model = model.gpu_ptr();
        let dim = model.meta.dim;
        cu::gpu_rmsnorm(&mut ws.d_x_norm, &ws.d_x, fp(d_model, model.final_norm), dim, model.meta.rms_eps);
        cu::gpu_quantize_x_q8(&ws.d_x_norm, &mut ws.d_xq, &mut ws.d_xmeta, dim);
        let head = model.lm_head;
        cu::gpu_matvec_q4_dp4a(d_model, head.offset, &ws.d_xq, &ws.d_xmeta, Some(&mut ws.d_logits), None, None, head.rows, head.cols);
        ws.d_logits.copy_to_host(logits);
    }
}
