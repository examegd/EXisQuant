use half::f16;
use rayon::prelude::*;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use exiq_format::{ModelMeta, BLOCK_SIZE};

use crate::error::{Error, Result};
use crate::model::{Model, QRef};
use crate::session::{Prefill, PrefillStatus};

pub struct Q8Act {
    pub q: Vec<i8>,
    pub s: Vec<f32>,
}

impl Q8Act {
    pub fn new(max_len: usize) -> Self {
        Self { q: vec![0i8; max_len], s: vec![0.0f32; max_len / BLOCK_SIZE] }
    }

    pub fn quantize(&mut self, src: &[f32]) {
        debug_assert!(src.len() % BLOCK_SIZE == 0 && src.len() <= self.q.len());
        #[cfg(target_arch = "x86_64")]
        unsafe {
            if is_x86_feature_detected!("avx2") {
                quantize_q8_avx2(src, &mut self.q, &mut self.s);
                return;
            }
        }
        quantize_q8_scalar(src, &mut self.q, &mut self.s);
    }
}

fn quantize_q8_scalar(src: &[f32], q: &mut [i8], s: &mut [f32]) {
    for (b, blk) in src.chunks_exact(BLOCK_SIZE).enumerate() {
        let max_abs = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let id = if max_abs > 0.0 { 127.0 / max_abs } else { 0.0 };
        s[b] = max_abs / 127.0;
        for (i, &v) in blk.iter().enumerate() {
            q[b * BLOCK_SIZE + i] = (v * id).round() as i8;
        }
    }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quantize_q8_avx2(src: &[f32], q: &mut [i8], s: &mut [f32]) {
    let nb = src.len() / BLOCK_SIZE;
    let sign_mask = _mm256_set1_ps(-0.0);
    let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for b in 0..nb {
        let p = src.as_ptr().add(b * BLOCK_SIZE);
        let v0 = _mm256_loadu_ps(p);
        let v1 = _mm256_loadu_ps(p.add(8));
        let v2 = _mm256_loadu_ps(p.add(16));
        let v3 = _mm256_loadu_ps(p.add(24));

        let mut m = _mm256_andnot_ps(sign_mask, v0);
        m = _mm256_max_ps(m, _mm256_andnot_ps(sign_mask, v1));
        m = _mm256_max_ps(m, _mm256_andnot_ps(sign_mask, v2));
        m = _mm256_max_ps(m, _mm256_andnot_ps(sign_mask, v3));
        let m4 = _mm_max_ps(_mm256_extractf128_ps::<1>(m), _mm256_castps256_ps128(m));
        let m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        let m1 = _mm_max_ss(m2, _mm_movehdup_ps(m2));
        let max_abs = _mm_cvtss_f32(m1);

        s[b] = max_abs / 127.0;
        let id = if max_abs != 0.0 { 127.0 / max_abs } else { 0.0 };
        let idv = _mm256_set1_ps(id);

        let i0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, idv));
        let i1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, idv));
        let i2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, idv));
        let i3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, idv));

        let p01 = _mm256_packs_epi32(i0, i1);
        let p23 = _mm256_packs_epi32(i2, i3);
        let pk = _mm256_packs_epi16(p01, p23);
        let pk = _mm256_permutevar8x32_epi32(pk, perm);
        _mm256_storeu_si256(q.as_mut_ptr().add(b * BLOCK_SIZE) as *mut __m256i, pk);
    }
}

fn dot_row_q4_q8_scalar(scales: &[u16], w: &[u8], xq: &[i8], xs: &[f32], nb: usize) -> f32 {
    let mut sum = 0.0f32;
    for b in 0..nb {
        let wp = &w[b * 16..(b + 1) * 16];
        let xp = &xq[b * 32..(b + 1) * 32];
        let mut isum = 0i32;
        for i in 0..16 {
            let lo = (wp[i] & 0x0F) as i32 - 8;
            let hi = (wp[i] >> 4) as i32 - 8;
            isum += lo * xp[2 * i] as i32 + hi * xp[2 * i + 1] as i32;
        }
        sum += isum as f32 * f16::from_bits(scales[b]).to_f32() * xs[b];
    }
    sum
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_row_q4_q8_avx2(
    scales: *const u16,
    wq: *const u8,
    xq: *const i8,
    xs: *const f32,
    nb: usize,
) -> f32 {
    let mask = _mm_set1_epi8(0x0F);
    let eight = _mm256_set1_epi8(8);
    let ones = _mm256_set1_epi16(1);
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();

    macro_rules! block {
        ($b:expr, $acc:ident) => {{
            let bi: usize = $b;

            let raw = _mm_loadu_si128(wq.add(bi * 16) as *const __m128i);
            let lo = _mm_and_si128(raw, mask);
            let hi = _mm_and_si128(_mm_srli_epi16::<4>(raw), mask);

            let w = _mm256_inserti128_si256::<1>(
                _mm256_castsi128_si256(_mm_unpacklo_epi8(lo, hi)),
                _mm_unpackhi_epi8(lo, hi),
            );
            let w = _mm256_sub_epi8(w, eight);
            let x = _mm256_loadu_si256(xq.add(bi * 32) as *const __m256i);

            let ax = _mm256_sign_epi8(w, w);
            let sx = _mm256_sign_epi8(x, w);
            let p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, sx), ones);

            let ws = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128(*scales.add(bi) as i32)));
            let d = _mm256_mul_ps(ws, _mm256_broadcast_ss(&*xs.add(bi)));
            $acc = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(p32), $acc);
        }};
    }

    let mut b = 0usize;
    while b + 2 <= nb {
        block!(b, acc0);
        block!(b + 1, acc1);
        b += 2;
    }
    if b < nb {
        block!(b, acc0);
    }

    let total = _mm256_add_ps(acc0, acc1);
    let hi = _mm256_extractf128_ps::<1>(total);
    let lo = _mm256_castps256_ps128(total);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

pub(crate) fn matvec_q4(data: &[u8], t: QRef, xa: &Q8Act, y: &mut [f32]) {
    let rows = t.rows;
    let nb = t.cols / BLOCK_SIZE;
    let total_blocks = rows * nb;

    let scales: &[u16] =
        unsafe { std::slice::from_raw_parts(data.as_ptr().add(t.offset) as *const u16, total_blocks) };
    let w_start = t.offset + total_blocks * 2;
    let weights: &[u8] = &data[w_start..w_start + total_blocks * 16];
    let xq = &xa.q[..t.cols];
    let xs = &xa.s[..nb];

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c");

    y[..rows].par_iter_mut().enumerate().for_each(|(row, out)| {
        let s = &scales[row * nb..(row + 1) * nb];
        let w = &weights[row * nb * 16..(row + 1) * nb * 16];

        #[cfg(target_arch = "x86_64")]
        unsafe {
            if use_avx2 {
                *out = dot_row_q4_q8_avx2(s.as_ptr(), w.as_ptr(), xq.as_ptr(), xs.as_ptr(), nb);
                return;
            }
        }

        *out = dot_row_q4_q8_scalar(s, w, xq, xs, nb);
    });
}

#[inline(always)]
fn rmsnorm(out: &mut [f32], x: &[f32], weight: &[f16], eps: f32) {
    let ss: f32 = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv_std = 1.0 / (ss + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv_std * weight[i].to_f32();
    }
}

fn rope_inv_freq(head_dim: usize, theta: f32) -> Vec<f32> {
    (0..head_dim / 2).map(|i| 1.0 / theta.powf((2 * i) as f32 / head_dim as f32)).collect()
}

#[inline(always)]
fn apply_rope(vec: &mut [f32], n_heads: usize, head_dim: usize, cos: &[f32], sin: &[f32]) {
    let half = head_dim / 2;
    for h in 0..n_heads {
        let head = &mut vec[h * head_dim..(h + 1) * head_dim];
        let (a, b) = head.split_at_mut(half);
        for i in 0..half {
            let (v0, v1) = (a[i], b[i]);
            a[i] = v0 * cos[i] - v1 * sin[i];
            b[i] = v0 * sin[i] + v1 * cos[i];
        }
    }
}

#[inline(always)]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline(always)]
fn quantize_to_i8(src: &[f32], dst: &mut [i8]) -> f32 {
    let mut max_val = 0.0f32;
    for &v in src {
        let a = v.abs();
        if a > max_val {
            max_val = a;
        }
    }
    let scale = if max_val > 0.0 { max_val / 127.0 } else { 1.0 };
    let inv_scale = 1.0 / scale;
    for (i, &v) in src.iter().enumerate() {
        dst[i] = (v * inv_scale).round().clamp(-128.0, 127.0) as i8;
    }
    scale
}

pub(crate) struct CpuState {
    max_seq: usize,
    k_bytes: Vec<Vec<i8>>,
    k_scales: Vec<Vec<f32>>,
    v_bytes: Vec<Vec<i8>>,
    v_scales: Vec<Vec<f32>>,
    x: Vec<f32>,
    x_norm: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_out: Vec<f32>,
    o_proj: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    act: Vec<f32>,
    mlp_out: Vec<f32>,
    xa: Q8Act,
    inv_freq: Vec<f32>,
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
}

impl CpuState {
    pub fn new(m: &ModelMeta, max_seq: usize) -> Self {
        let kv_elems = m.n_kv_heads * max_seq * m.head_dim;
        let kv_sc = m.n_kv_heads * max_seq;
        let q_dim = m.q_dim();
        Self {
            max_seq,
            k_bytes: vec![vec![0i8; kv_elems]; m.n_layers],
            k_scales: vec![vec![1.0f32; kv_sc]; m.n_layers],
            v_bytes: vec![vec![0i8; kv_elems]; m.n_layers],
            v_scales: vec![vec![1.0f32; kv_sc]; m.n_layers],
            x: vec![0.0; m.dim],
            x_norm: vec![0.0; m.dim],
            q: vec![0.0; q_dim],
            k: vec![0.0; m.kv_dim()],
            v: vec![0.0; m.kv_dim()],
            attn_out: vec![0.0; q_dim],
            o_proj: vec![0.0; m.dim],
            gate: vec![0.0; m.hidden_dim],
            up: vec![0.0; m.hidden_dim],
            act: vec![0.0; m.hidden_dim],
            mlp_out: vec![0.0; m.dim],
            xa: Q8Act::new(m.dim.max(m.hidden_dim).max(q_dim)),
            inv_freq: rope_inv_freq(m.head_dim, m.rope_theta),
            rope_cos: vec![0.0; m.head_dim / 2],
            rope_sin: vec![0.0; m.head_dim / 2],
        }
    }

    pub fn prefill(
        &mut self,
        model: &Model,
        tokens: &[u32],
        start_pos: usize,
        cancel: &dyn Fn() -> bool,
        logits: &mut [f32],
    ) -> Result<Prefill> {
        let n = tokens.len();
        for (i, &t) in tokens.iter().enumerate() {
            if cancel() {
                return Ok(Prefill { done: i, status: PrefillStatus::Cancelled });
            }
            let out = if i + 1 == n { Some(&mut *logits) } else { None };
            self.forward_token(model, t, start_pos + i, out)?;
        }
        Ok(Prefill { done: n, status: PrefillStatus::Complete })
    }

    pub fn forward_token(&mut self, model: &Model, token: u32, pos: usize, logits: Option<&mut [f32]>) -> Result<()> {
        if pos >= self.max_seq {
            return Err(Error::KvCapacity(format!("position {pos} >= max_context {}", self.max_seq)));
        }
        let cfg = &model.meta;
        let eps = cfg.rms_eps;
        let (n_heads, n_kv, hd, dim) = (cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.dim);
        let sqrt_head_dim = (hd as f32).sqrt();
        let data = model.weights();

        let Self {
            max_seq, k_bytes, k_scales, v_bytes, v_scales, x, x_norm, q, k, v, attn_out, o_proj, gate, up, act,
            mlp_out, xa, inv_freq, rope_cos, rope_sin,
        } = self;
        let max_seq = *max_seq;

        let embed = model.embed();
        let off = token as usize * dim;
        for i in 0..dim {
            x[i] = embed[off + i].to_f32();
        }
        for i in 0..hd / 2 {
            let (s, c) = (pos as f32 * inv_freq[i]).sin_cos();
            rope_sin[i] = s;
            rope_cos[i] = c;
        }

        for (l, layer) in model.layers.iter().enumerate() {
            rmsnorm(x_norm, x, model.fp16(layer.in_norm), eps);
            xa.quantize(x_norm);

            matvec_q4(data, layer.q, xa, q);
            matvec_q4(data, layer.k, xa, k);
            matvec_q4(data, layer.v, xa, v);

            if let Some(b) = layer.bq {
                let b = model.fp16(b);
                for i in 0..q.len() {
                    q[i] += b[i].to_f32();
                }
            }
            if let Some(b) = layer.bk {
                let b = model.fp16(b);
                for i in 0..k.len() {
                    k[i] += b[i].to_f32();
                }
            }
            if let Some(b) = layer.bv {
                let b = model.fp16(b);
                for i in 0..v.len() {
                    v[i] += b[i].to_f32();
                }
            }

            apply_rope(q, n_heads, hd, rope_cos, rope_sin);
            apply_rope(k, n_kv, hd, rope_cos, rope_sin);

            for kv_h in 0..n_kv {
                let byte_off = kv_h * (max_seq * hd) + pos * hd;
                let scale_off = kv_h * max_seq + pos;
                let k_src = &k[kv_h * hd..(kv_h + 1) * hd];
                let v_src = &v[kv_h * hd..(kv_h + 1) * hd];
                k_scales[l][scale_off] = quantize_to_i8(k_src, &mut k_bytes[l][byte_off..byte_off + hd]);
                v_scales[l][scale_off] = quantize_to_i8(v_src, &mut v_bytes[l][byte_off..byte_off + hd]);
            }

            let kv_mul = n_heads / n_kv;
            let (kb, ks, vb, vs) = (&k_bytes[l], &k_scales[l], &v_bytes[l], &v_scales[l]);
            let q_ro: &[f32] = q;
            attn_out.par_chunks_mut(hd).enumerate().for_each(|(h, head_out)| {
                let kv_h = h / kv_mul;
                let q_head = &q_ro[h * hd..(h + 1) * hd];
                let byte_base = kv_h * (max_seq * hd);
                let scale_base = kv_h * max_seq;
                let mut scores = vec![0.0f32; pos + 1];

                let mut max_s = f32::NEG_INFINITY;
                for p in 0..=pos {
                    let kp = &kb[byte_base + p * hd..byte_base + (p + 1) * hd];
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += q_head[d] * (kp[d] as f32);
                    }
                    let s = (dot * ks[scale_base + p]) / sqrt_head_dim;
                    scores[p] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_s = 0.0f32;
                for p in 0..=pos {
                    scores[p] = (scores[p] - max_s).exp();
                    sum_s += scores[p];
                }
                let inv_sum = 1.0 / sum_s;

                head_out.fill(0.0);
                for p in 0..=pos {
                    let vp = &vb[byte_base + p * hd..byte_base + (p + 1) * hd];
                    let w = scores[p] * inv_sum * vs[scale_base + p];
                    for d in 0..hd {
                        head_out[d] += w * (vp[d] as f32);
                    }
                }
            });

            xa.quantize(attn_out);
            matvec_q4(data, layer.o, xa, o_proj);
            for i in 0..dim {
                x[i] += o_proj[i];
            }

            rmsnorm(x_norm, x, model.fp16(layer.post_norm), eps);
            xa.quantize(x_norm);
            matvec_q4(data, layer.gate, xa, gate);
            matvec_q4(data, layer.up, xa, up);
            for i in 0..cfg.hidden_dim {
                act[i] = silu(gate[i]) * up[i];
            }
            xa.quantize(act);
            matvec_q4(data, layer.down, xa, mlp_out);
            for i in 0..dim {
                x[i] += mlp_out[i];
            }
        }

        if let Some(out) = logits {
            rmsnorm(x_norm, x, model.fp16(model.final_norm), eps);
            xa.quantize(x_norm);
            matvec_q4(data, model.lm_head, xa, out);
        }
        Ok(())
    }
}
