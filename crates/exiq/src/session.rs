use std::ops::ControlFlow;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use tokenizers::Tokenizer;

use crate::cpu::CpuState;
use crate::error::{Error, Result};
use crate::excache::{ExCacheConfig, ExCacheInfo};
use crate::info::SessionInfo;
use crate::model::{Device, Model};
use crate::sampler::Sampler;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PrefillStatus {
    Complete,
    Cancelled,

    KvFull,
}

pub(crate) struct Prefill {

    pub done: usize,
    pub status: PrefillStatus,
}

enum Backend {
    Cpu(CpuState),
    #[cfg(feature = "cuda")]
    Cuda(crate::gpu::GpuState),
}

impl Backend {
    fn prefill(
        &mut self,
        model: &Model,
        tokens: &[u32],
        start: usize,
        cancel: &dyn Fn() -> bool,
        logits: &mut [f32],
    ) -> Result<Prefill> {
        match self {
            Backend::Cpu(s) => s.prefill(model, tokens, start, cancel, logits),
            #[cfg(feature = "cuda")]
            Backend::Cuda(s) => s.prefill(model, tokens, start, cancel, logits),
        }
    }

    fn forward(&mut self, model: &Model, token: u32, pos: usize, logits: &mut [f32]) -> Result<()> {
        match self {
            Backend::Cpu(s) => s.forward_token(model, token, pos, Some(logits)),
            #[cfg(feature = "cuda")]
            Backend::Cuda(s) => s.forward_token(model, token, pos, logits),
        }
    }

    #[allow(unused_variables)]
    fn align_prefix(&self, prefix: usize, cached_len: usize) -> usize {
        match self {
            Backend::Cpu(_) => prefix,
            #[cfg(feature = "cuda")]
            Backend::Cuda(s) => s.align_prefix(prefix, cached_len),
        }
    }

    #[allow(unused_variables)]
    fn prepare(&mut self, model: &Model, cached: &[u32], new_tokens: &[u32], retrieve: bool) -> Result<()> {
        match self {
            Backend::Cpu(_) => Ok(()),
            #[cfg(feature = "cuda")]
            Backend::Cuda(s) => s.prepare(model, cached, new_tokens, retrieve),
        }
    }

    #[allow(unused_variables)]
    fn ingest_split(&self, todo_len: usize) -> Option<usize> {
        match self {
            Backend::Cpu(_) => None,
            #[cfg(feature = "cuda")]
            Backend::Cuda(s) => s.ingest_split(todo_len),
        }
    }

    #[allow(unused_variables)]
    fn set_ingest(&mut self, on: bool) {
        match self {
            Backend::Cpu(_) => {}
            #[cfg(feature = "cuda")]
            Backend::Cuda(s) => s.set_ingest(on),
        }
    }

    #[allow(unused_variables)]
    fn pin_prefix(&mut self, tokens: usize) {
        match self {
            Backend::Cpu(_) => {}
            #[cfg(feature = "cuda")]
            Backend::Cuda(s) => s.pin_prefix(tokens),
        }
    }

    fn excache_info(&self) -> Option<ExCacheInfo> {
        match self {
            Backend::Cpu(_) => None,
            #[cfg(feature = "cuda")]
            Backend::Cuda(s) => s.excache_info(),
        }
    }

    fn prefill_chunk(&self) -> usize {
        match self {
            Backend::Cpu(_) => 64,
            #[cfg(feature = "cuda")]
            Backend::Cuda(_) => crate::gpu::PREFILL_CHUNK_SIZE,
        }
    }

    fn kv_reserved_bytes(&self, model: &Model, max_context: usize) -> u64 {
        match self {
            Backend::Cpu(_) => (max_context * model.kv_bytes_per_token()) as u64,
            #[cfg(feature = "cuda")]
            Backend::Cuda(s) => s.kv_reserved_bytes() as u64,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SessionConfig {

    pub max_context: usize,

    pub excache: Option<ExCacheConfig>,
}

impl SessionConfig {
    pub fn new(max_context: usize) -> Self {
        Self { max_context, excache: None }
    }

    pub fn with_excache(mut self, cfg: ExCacheConfig) -> Self {
        self.excache = Some(cfg);
        self
    }
}

impl Default for SessionConfig {
    fn default() -> Self {
        Self::new(4096)
    }
}

#[derive(Debug, Clone)]
pub struct GenParams {

    pub max_tokens: usize,

    pub min_tokens: usize,

    pub temperature: f32,

    pub top_p: f32,

    pub top_k: usize,

    pub min_p: f32,

    pub repeat_penalty: f32,

    pub repeat_last_n: usize,

    pub presence_penalty: f32,

    pub frequency_penalty: f32,

    pub logit_bias: Vec<(u32, f32)>,

    pub seed: Option<u64>,

    pub stop_tokens: Option<Vec<u32>>,

    pub stop_strings: Vec<String>,
}

impl Default for GenParams {
    fn default() -> Self {
        Self {
            max_tokens: 256,
            min_tokens: 0,
            temperature: 0.7,
            top_p: 0.9,
            top_k: 64,
            min_p: 0.0,
            repeat_penalty: 1.1,
            repeat_last_n: 256,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            logit_bias: Vec::new(),
            seed: None,
            stop_tokens: None,
            stop_strings: vec!["<|im_end|>".into(), "<|endoftext|>".into(), "</s>".into()],
        }
    }
}

impl GenParams {

    pub fn greedy() -> Self {
        Self { temperature: 0.0, repeat_penalty: 1.0, ..Self::default() }
    }

    pub fn max_tokens(mut self, v: usize) -> Self {
        self.max_tokens = v;
        self
    }
    pub fn min_tokens(mut self, v: usize) -> Self {
        self.min_tokens = v;
        self
    }
    pub fn temperature(mut self, v: f32) -> Self {
        self.temperature = v;
        self
    }
    pub fn top_p(mut self, v: f32) -> Self {
        self.top_p = v;
        self
    }
    pub fn top_k(mut self, v: usize) -> Self {
        self.top_k = v;
        self
    }
    pub fn min_p(mut self, v: f32) -> Self {
        self.min_p = v;
        self
    }
    pub fn repeat_penalty(mut self, v: f32) -> Self {
        self.repeat_penalty = v;
        self
    }
    pub fn repeat_last_n(mut self, v: usize) -> Self {
        self.repeat_last_n = v;
        self
    }
    pub fn presence_penalty(mut self, v: f32) -> Self {
        self.presence_penalty = v;
        self
    }
    pub fn frequency_penalty(mut self, v: f32) -> Self {
        self.frequency_penalty = v;
        self
    }
    pub fn seed(mut self, v: u64) -> Self {
        self.seed = Some(v);
        self
    }
    pub fn logit_bias(mut self, token: u32, bias: f32) -> Self {
        self.logit_bias.push((token, bias));
        self
    }
    pub fn stop_tokens(mut self, tokens: Vec<u32>) -> Self {
        self.stop_tokens = Some(tokens);
        self
    }
    pub fn stop_string(mut self, s: impl Into<String>) -> Self {
        self.stop_strings.push(s.into());
        self
    }

    pub fn validate(&self) -> Result<()> {
        let bad = |m: &str| Err(Error::InvalidParam(m.to_string()));
        if self.max_tokens == 0 {
            return bad("max_tokens must be >= 1");
        }
        if self.min_tokens > self.max_tokens {
            return bad("min_tokens must be <= max_tokens");
        }
        if !(self.temperature.is_finite() && self.temperature >= 0.0) {
            return bad("temperature must be finite and >= 0");
        }
        if !(self.top_p > 0.0 && self.top_p <= 1.0) {
            return bad("top_p must be in (0, 1]");
        }
        if !(0.0..=1.0).contains(&self.min_p) {
            return bad("min_p must be in [0, 1]");
        }
        if !(self.repeat_penalty.is_finite() && self.repeat_penalty > 0.0) {
            return bad("repeat_penalty must be finite and > 0");
        }
        if !(self.presence_penalty.is_finite() && self.frequency_penalty.is_finite()) {
            return bad("presence_penalty and frequency_penalty must be finite");
        }
        Ok(())
    }
}

#[derive(Clone, Default, Debug)]
pub struct CancelToken(Arc<AtomicBool>);

impl CancelToken {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn from_flag(flag: Arc<AtomicBool>) -> Self {
        Self(flag)
    }
    pub fn cancel(&self) {
        self.0.store(true, Ordering::Relaxed);
    }
    pub fn reset(&self) {
        self.0.store(false, Ordering::Relaxed);
    }
    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {

    Stop,

    Length,

    Cancelled,

    ContextFull,
}

#[derive(Debug, Clone, Copy)]
pub enum Event<'a> {

    Prefill { done: usize, total: usize },

    Token { id: u32 },

    Text(&'a str),
}

#[derive(Debug, Clone)]
pub struct Stats {
    pub prompt_tokens: usize,

    pub reused_tokens: usize,
    pub generated_tokens: usize,
    pub prefill: Duration,
    pub decode: Duration,

    pub total: Duration,

    pub time_to_first_token: Option<Duration>,

    pub cached_after: usize,

    pub stop_token: Option<u32>,
    pub finish: FinishReason,
}

impl Stats {
    pub fn decode_tokens_per_sec(&self) -> f64 {
        let s = self.decode.as_secs_f64();
        if s > 0.0 {
            self.generated_tokens as f64 / s
        } else {
            0.0
        }
    }

    pub fn prefill_tokens_per_sec(&self) -> f64 {
        let s = self.prefill.as_secs_f64();
        let n = self.prompt_tokens.saturating_sub(self.reused_tokens);
        if s > 0.0 {
            n as f64 / s
        } else {
            0.0
        }
    }
}

impl std::fmt::Display for Stats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "prompt {} tokens (from cache {}), generated {}; prefill {:.0} ms ({:.0} tok/s), first token {}, decode {:.1} tok/s, total {:.2} s, result {:?}",
            self.prompt_tokens,
            self.reused_tokens,
            self.generated_tokens,
            self.prefill.as_secs_f64() * 1000.0,
            self.prefill_tokens_per_sec(),
            self.time_to_first_token
                .map_or("-".to_string(), |d| format!("{:.0} ms", d.as_secs_f64() * 1000.0)),
            self.decode_tokens_per_sec(),
            self.total.as_secs_f64(),
            self.finish
        )
    }
}

pub struct Session {
    model: Arc<Model>,
    backend: Backend,

    cached: Vec<u32>,
    max_context: usize,
}

impl Model {
    pub fn new_session(self: &Arc<Self>, cfg: SessionConfig) -> Result<Session> {
        Session::new(Arc::clone(self), cfg)
    }
}

impl Session {
    pub fn new(model: Arc<Model>, cfg: SessionConfig) -> Result<Self> {
        if cfg.max_context < 2 {
            return Err(Error::InvalidParam("max_context must be >= 2".into()));
        }
        if let Some(ex) = &cfg.excache {
            ex.validate()?;
            if model.device() != Device::Cuda {
                return Err(Error::Unsupported("ExCache requires the CUDA backend".into()));
            }
        }
        let backend = match model.device() {
            Device::Cpu | Device::Auto => Backend::Cpu(CpuState::new(&model.meta, cfg.max_context)),
            #[cfg(feature = "cuda")]
            Device::Cuda => Backend::Cuda(crate::gpu::GpuState::new(&model, cfg.excache.as_ref())?),
            #[cfg(not(feature = "cuda"))]
            Device::Cuda => return Err(Error::CudaUnavailable),
        };
        Ok(Self { model, backend, cached: Vec::new(), max_context: cfg.max_context })
    }

    pub fn model(&self) -> &Arc<Model> {
        &self.model
    }

    pub fn max_context(&self) -> usize {
        self.max_context
    }

    pub fn remaining_context(&self) -> usize {
        self.max_context.saturating_sub(self.cached.len())
    }

    pub fn cached_tokens(&self) -> &[u32] {
        &self.cached
    }

    pub fn info(&self) -> SessionInfo {
        let per = self.model.kv_bytes_per_token() as u64;
        SessionInfo {
            device: self.model.device(),
            max_context: self.max_context,
            cached_tokens: self.cached.len(),
            free_tokens: self.remaining_context(),
            kv_bytes_used: self.cached.len() as u64 * per,
            kv_bytes_reserved: self.backend.kv_reserved_bytes(&self.model, self.max_context),
        }
    }

    pub fn reset(&mut self) {
        self.cached.clear();
    }

    pub fn truncate(&mut self, n: usize) {
        let n = self.backend.align_prefix(n, self.cached.len());
        self.cached.truncate(n);
    }

    pub fn excache_info(&self) -> Option<ExCacheInfo> {
        self.backend.excache_info()
    }

    pub fn pin_prefix(&mut self, tokens: usize) {
        self.backend.pin_prefix(tokens);
    }

    pub fn append(&mut self, tokens: &[u32]) -> Result<()> {
        let model = Arc::clone(&self.model);
        model.pool.install(|| self.append_inner(tokens))
    }

    fn append_inner(&mut self, tokens: &[u32]) -> Result<()> {
        if tokens.is_empty() {
            return Ok(());
        }
        let total = self.cached.len() + tokens.len();
        if total >= self.max_context {
            return Err(Error::ContextOverflow { prompt: total, max: self.max_context });
        }
        #[cfg(feature = "cuda")]
        let _gpu_guard = if matches!(self.backend, Backend::Cuda(_)) {
            Some(crate::gpu::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner()))
        } else {
            None
        };
        let model = Arc::clone(&self.model);
        self.backend.prepare(&model, &self.cached, tokens, false)?;

        let bulk = self.backend.ingest_split(tokens.len()).is_some();
        self.backend.set_ingest(bulk);
        let r = self.append_loop(&model, tokens);
        self.backend.set_ingest(false);
        r
    }

    fn append_loop(&mut self, model: &Arc<Model>, tokens: &[u32]) -> Result<()> {
        let chunk = self.backend.prefill_chunk();
        let mut logits = vec![0.0f32; model.n_logits()];
        for piece in tokens.chunks(chunk) {
            let start = self.cached.len();
            let pf = self.backend.prefill(model, piece, start, &|| false, &mut logits)?;
            self.cached.extend_from_slice(&piece[..pf.done]);
            if pf.status != PrefillStatus::Complete {
                return Err(Error::KvCapacity("append stopped: KV cache is full".into()));
            }
        }
        Ok(())
    }

    fn prefill_segment(
        &mut self,
        model: &Arc<Model>,
        seg: &[u32],
        cancelled: &dyn Fn() -> bool,
        on_event: &mut dyn FnMut(Event<'_>) -> ControlFlow<()>,
        done_total: &mut usize,
        total: usize,
        logits: &mut [f32],
    ) -> Result<PrefillStatus> {
        let chunk = self.backend.prefill_chunk();
        for piece in seg.chunks(chunk) {
            let start = self.cached.len();
            let pf = self.backend.prefill(model, piece, start, cancelled, logits)?;
            self.cached.extend_from_slice(&piece[..pf.done]);
            *done_total += pf.done;
            if pf.status != PrefillStatus::Complete {
                return Ok(pf.status);
            }
            if on_event(Event::Prefill { done: *done_total, total }).is_break() {
                return Ok(PrefillStatus::Cancelled);
            }
        }
        Ok(PrefillStatus::Complete)
    }

    pub fn set_max_context(&mut self, new_max: usize) -> Result<()> {
        if new_max < 2 {
            return Err(Error::InvalidParam("max_context must be >= 2".into()));
        }
        if matches!(self.backend, Backend::Cpu(_)) {
            if new_max != self.max_context {
                self.backend = Backend::Cpu(CpuState::new(&self.model.meta, new_max));
                self.cached.clear();
            }
        } else {
            self.cached.truncate(new_max - 1);
        }
        self.max_context = new_max;
        Ok(())
    }

    pub fn logits_for(&mut self, prompt: &[u32]) -> Result<Vec<f32>> {
        let model = Arc::clone(&self.model);
        model.pool.install(|| self.logits_inner(prompt))
    }

    fn logits_inner(&mut self, prompt: &[u32]) -> Result<Vec<f32>> {
        if prompt.is_empty() {
            return Err(Error::EmptyPrompt);
        }
        if prompt.len() >= self.max_context {
            return Err(Error::ContextOverflow { prompt: prompt.len(), max: self.max_context });
        }
        #[cfg(feature = "cuda")]
        let _gpu_guard = if matches!(self.backend, Backend::Cuda(_)) {
            Some(crate::gpu::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner()))
        } else {
            None
        };
        let model = Arc::clone(&self.model);
        self.cached.clear();
        self.backend.prepare(&model, &[], prompt, false)?;
        let mut logits = vec![0.0f32; model.n_logits()];
        let pf = self.backend.prefill(&model, prompt, 0, &|| false, &mut logits)?;
        self.cached.extend_from_slice(&prompt[..pf.done]);
        if pf.status != PrefillStatus::Complete {
            return Err(Error::KvCapacity("prefill did not complete".into()));
        }
        Ok(logits)
    }

    pub fn generate_text<F>(
        &mut self,
        prompt: &str,
        params: &GenParams,
        cancel: Option<&CancelToken>,
        on_text: F,
    ) -> Result<Stats>
    where
        F: FnMut(&str) -> ControlFlow<()> + Send,
    {
        let ids = self.model.encode(prompt)?;
        self.generate(&ids, params, cancel, on_text)
    }

    pub fn generate<F>(
        &mut self,
        prompt: &[u32],
        params: &GenParams,
        cancel: Option<&CancelToken>,
        mut on_text: F,
    ) -> Result<Stats>
    where
        F: FnMut(&str) -> ControlFlow<()> + Send,
    {
        self.generate_events(prompt, params, cancel, move |ev| match ev {
            Event::Text(t) => on_text(t),
            _ => ControlFlow::Continue(()),
        })
    }

    pub fn generate_events<F>(
        &mut self,
        prompt: &[u32],
        params: &GenParams,
        cancel: Option<&CancelToken>,
        mut on_event: F,
    ) -> Result<Stats>
    where
        F: FnMut(Event<'_>) -> ControlFlow<()> + Send,
    {
        params.validate()?;
        let model = Arc::clone(&self.model);
        model.pool.install(|| self.generate_core(prompt, params, cancel, &mut on_event))
    }

    fn generate_core(
        &mut self,
        prompt: &[u32],
        params: &GenParams,
        cancel: Option<&CancelToken>,
        on_event: &mut dyn FnMut(Event<'_>) -> ControlFlow<()>,
    ) -> Result<Stats> {
        let started = Instant::now();
        let model = Arc::clone(&self.model);
        if prompt.is_empty() {
            return Err(Error::EmptyPrompt);
        }
        if prompt.len() >= self.max_context {
            return Err(Error::ContextOverflow { prompt: prompt.len(), max: self.max_context });
        }
        let cancelled = || cancel.map_or(false, |c| c.is_cancelled());

        #[cfg(feature = "cuda")]
        let _gpu_guard = if matches!(self.backend, Backend::Cuda(_)) {
            Some(crate::gpu::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner()))
        } else {
            None
        };

        let mut prefix = self.cached.iter().zip(prompt).take_while(|(a, b)| a == b).count();
        prefix = prefix.min(prompt.len() - 1);
        prefix = self.backend.align_prefix(prefix, self.cached.len());
        self.cached.truncate(prefix);

        let split = self.backend.ingest_split(prompt.len() - prefix);
        self.backend.prepare(&model, &self.cached, &prompt[prefix..], split.is_none())?;

        let mut stats = Stats {
            prompt_tokens: prompt.len(),
            reused_tokens: prefix,
            generated_tokens: 0,
            prefill: Duration::ZERO,
            decode: Duration::ZERO,
            total: Duration::ZERO,
            time_to_first_token: None,
            cached_after: 0,
            stop_token: None,
            finish: FinishReason::Length,
        };
        fn seal(mut s: Stats, started: Instant, cached: usize) -> Stats {
            s.total = started.elapsed();
            s.cached_after = cached;
            s
        }

        let t0 = Instant::now();
        let todo = &prompt[prefix..];
        let mut logits = vec![0.0f32; model.n_logits()];
        let mut done_total = 0usize;
        let mut status = PrefillStatus::Complete;
        let mut tail_start = 0usize;
        if let Some(bulk_len) = split {

            self.backend.set_ingest(true);
            let r = self.prefill_segment(&model, &todo[..bulk_len], &cancelled, on_event, &mut done_total, todo.len(), &mut logits);
            self.backend.set_ingest(false);
            status = r?;
            tail_start = bulk_len;
            if status == PrefillStatus::Complete {

                self.backend.prepare(&model, &self.cached, &todo[tail_start..], true)?;
            }
        }
        if status == PrefillStatus::Complete {
            status = self.prefill_segment(&model, &todo[tail_start..], &cancelled, on_event, &mut done_total, todo.len(), &mut logits)?;
        }
        stats.prefill = t0.elapsed();
        match status {
            PrefillStatus::Complete => {}
            PrefillStatus::Cancelled => {
                stats.finish = FinishReason::Cancelled;
                return Ok(seal(stats, started, self.cached.len()));
            }
            PrefillStatus::KvFull => {
                stats.finish = FinishReason::ContextFull;
                return Ok(seal(stats, started, self.cached.len()));
            }
        }

        let stop = params.stop_tokens.clone().unwrap_or_else(|| model.stop_tokens());
        let mut sampler = Sampler::new(params.seed);
        let mut history: Vec<u32> = Vec::new();
        let mut detok = Detok::default();
        let t1 = Instant::now();

        loop {
            if history.len() < params.min_tokens {
                for &s in &stop {
                    if let Some(l) = logits.get_mut(s as usize) {
                        *l = f32::NEG_INFINITY;
                    }
                }
            }
            let tok = sampler.sample(&mut logits, &history, params);
            if stop.contains(&tok) {
                stats.finish = FinishReason::Stop;
                stats.stop_token = Some(tok);
                break;
            }
            history.push(tok);
            if stats.time_to_first_token.is_none() {
                stats.time_to_first_token = Some(started.elapsed());
            }
            if on_event(Event::Token { id: tok }).is_break() {
                stats.finish = FinishReason::Cancelled;
                break;
            }

            if let Some(delta) = detok.step(model.tokenizer(), &history) {
                if params.stop_strings.iter().any(|s| !s.is_empty() && delta.contains(s.as_str())) {
                    stats.finish = FinishReason::Stop;
                    break;
                }
                if on_event(Event::Text(&delta)).is_break() {
                    stats.finish = FinishReason::Cancelled;
                    break;
                }
            }

            if history.len() >= params.max_tokens {
                stats.finish = FinishReason::Length;
                break;
            }
            if cancelled() {
                stats.finish = FinishReason::Cancelled;
                break;
            }
            let pos = self.cached.len();
            if pos >= self.max_context {
                stats.finish = FinishReason::ContextFull;
                break;
            }
            match self.backend.forward(&model, tok, pos, &mut logits) {
                Ok(()) => self.cached.push(tok),
                Err(Error::KvCapacity(msg)) => {
                    log::warn!("exiq: KV cache full: {msg}");
                    stats.finish = FinishReason::ContextFull;
                    break;
                }
                Err(e) => return Err(e),
            }
        }

        stats.generated_tokens = history.len();
        stats.decode = t1.elapsed();
        Ok(seal(stats, started, self.cached.len()))
    }
}

#[derive(Default)]
struct Detok {
    prefix_offset: usize,
    read_offset: usize,
}

impl Detok {
    fn step(&mut self, tk: &Tokenizer, ids: &[u32]) -> Option<String> {
        let prefix_text = tk.decode(&ids[self.prefix_offset..self.read_offset], false).unwrap_or_default();
        let new_text = tk.decode(&ids[self.prefix_offset..], false).unwrap_or_default();
        if new_text.len() > prefix_text.len() && !new_text.ends_with('\u{FFFD}') {
            let delta: String = if new_text.starts_with(&prefix_text) {
                new_text[prefix_text.len()..].to_string()
            } else {

                new_text.chars().skip(prefix_text.chars().count()).collect()
            };
            self.prefix_offset = self.read_offset;
            self.read_offset = ids.len();
            if delta.is_empty() {
                None
            } else {
                Some(delta)
            }
        } else {
            None
        }
    }
}
