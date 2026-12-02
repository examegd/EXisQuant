use std::collections::HashMap;
use std::fmt;

use half::f16;
use rayon::prelude::*;

use crate::error::{Error, Result};

pub const PAGE_TOKENS: usize = 128;

#[derive(Debug, Clone)]
pub struct ExCacheConfig {

    pub vram_kv_bytes: Option<u64>,

    pub host_kv_bytes: u64,

    pub sink_pages: usize,

    pub recent_pages: usize,

    pub retrieve_pages: usize,

    pub neighbor_pages: usize,

    pub min_similarity: f32,

    pub relative_similarity: f32,

    pub reserve_ratio: f32,

    pub decay_turns: f32,

    pub ingest_window_pages: usize,

    pub query_tail_tokens: usize,
}

impl Default for ExCacheConfig {
    fn default() -> Self {
        Self {
            vram_kv_bytes: None,
            host_kv_bytes: 8u64 << 30,
            sink_pages: 1,
            recent_pages: 4,
            retrieve_pages: 12,
            neighbor_pages: 1,
            min_similarity: 0.05,
            relative_similarity: 0.5,
            reserve_ratio: 0.10,
            decay_turns: 8.0,
            ingest_window_pages: 32,
            query_tail_tokens: 512,
        }
    }
}

impl ExCacheConfig {
    pub fn vram_kv_bytes(mut self, v: u64) -> Self {
        self.vram_kv_bytes = Some(v);
        self
    }
    pub fn host_kv_bytes(mut self, v: u64) -> Self {
        self.host_kv_bytes = v;
        self
    }
    pub fn sink_pages(mut self, v: usize) -> Self {
        self.sink_pages = v;
        self
    }
    pub fn recent_pages(mut self, v: usize) -> Self {
        self.recent_pages = v;
        self
    }
    pub fn retrieve_pages(mut self, v: usize) -> Self {
        self.retrieve_pages = v;
        self
    }
    pub fn neighbor_pages(mut self, v: usize) -> Self {
        self.neighbor_pages = v;
        self
    }
    pub fn min_similarity(mut self, v: f32) -> Self {
        self.min_similarity = v;
        self
    }
    pub fn relative_similarity(mut self, v: f32) -> Self {
        self.relative_similarity = v;
        self
    }
    pub fn ingest_window_pages(mut self, v: usize) -> Self {
        self.ingest_window_pages = v;
        self
    }
    pub fn query_tail_tokens(mut self, v: usize) -> Self {
        self.query_tail_tokens = v;
        self
    }
    pub fn reserve_ratio(mut self, v: f32) -> Self {
        self.reserve_ratio = v;
        self
    }

    pub fn min_budget_pages(&self) -> usize {
        self.sink_pages + self.recent_pages + 2
    }

    pub fn validate(&self) -> Result<()> {
        let bad = |m: &str| Err(Error::InvalidParam(format!("excache: {m}")));
        if self.recent_pages == 0 {
            return bad("recent_pages must be >= 1");
        }
        if !(0.0..=0.5).contains(&self.reserve_ratio) {
            return bad("reserve_ratio must be in [0, 0.5]");
        }
        if !(self.decay_turns > 0.0) {
            return bad("decay_turns must be > 0");
        }
        if !(-1.0..=1.0).contains(&self.min_similarity) {
            return bad("min_similarity must be in [-1, 1]");
        }
        if self.query_tail_tokens < 16 {
            return bad("query_tail_tokens must be >= 16");
        }
        if !(0.0..=1.0).contains(&self.relative_similarity) {
            return bad("relative_similarity must be in [0, 1]");
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Default)]
pub struct ExCacheInfo {
    pub pages_total: usize,
    pub pages_resident: usize,

    pub pages_host: usize,
    pub budget_pages: usize,
    pub page_tokens: usize,
    pub vram_bytes: u64,
    pub host_bytes: u64,
    pub fetched_total: u64,
    pub evicted_total: u64,

    pub pages_forgotten: usize,
    pub forgotten_total: u64,

    pub last_fetched: Vec<usize>,
    pub last_evicted: Vec<usize>,

    pub last_hits: Vec<(usize, f32)>,
}

impl fmt::Display for ExCacheInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mib = |b: u64| b as f64 / (1024.0 * 1024.0);
        writeln!(
            f,
            "ExCache: {} pages of {} tokens each; in VRAM {}/{} ({:.0} MiB), copies in RAM {} ({:.0} MiB)",
            self.pages_total,
            self.page_tokens,
            self.pages_resident,
            self.budget_pages,
            mib(self.vram_bytes),
            self.pages_host,
            mib(self.host_bytes)
        )?;
        writeln!(
            f,
            "         over the entire period: loaded {}, unloaded {}, discarded {} (currently discarded: {})",
            self.fetched_total, self.evicted_total, self.forgotten_total, self.pages_forgotten
        )?;
        let hits: Vec<String> = self.last_hits.iter().map(|(p, s)| format!("p.{p} ({s:.2})")).collect();
        write!(
            f,
            "         last request: matches [{}], loaded {:?}, unloaded {:?}",
            hits.join(", "),
            self.last_fetched,
            self.last_evicted
        )
    }
}

fn idf(df: &HashMap<u32, u32>, n_pages: usize, token: u32) -> f32 {
    let d = df.get(&token).copied().unwrap_or(0) as f32;
    (((n_pages as f32) + 1.0) / (d + 0.5)).ln().max(0.0)
}

fn weighted_mean<F: Fn(u32) -> f32>(tokens: &[u32], embed: &[f16], dim: usize, weight: F) -> Vec<f32> {
    let vocab = embed.len() / dim;
    let mut v = vec![0.0f32; dim];
    for &t in tokens {
        let ti = t as usize;
        if ti >= vocab {
            continue;
        }
        let w = weight(t);
        if w <= 0.0 {
            continue;
        }
        let row = &embed[ti * dim..(ti + 1) * dim];
        for i in 0..dim {
            v[i] += w * row[i].to_f32();
        }
    }
    let inv = 1.0 / tokens.len().max(1) as f32;
    for x in v.iter_mut() {
        *x *= inv;
    }
    v
}

pub(crate) struct PageIndex {
    dim: usize,

    summaries: Vec<Vec<f32>>,
    last_used: Vec<u64>,
    last_sim: Vec<f32>,

    df: HashMap<u32, u32>,

    idf_pages: usize,

    pinned_prefix: usize,

    pub turn: u64,
}

impl PageIndex {
    pub fn new(dim: usize) -> Self {
        Self { dim, summaries: Vec::new(), last_used: Vec::new(), last_sim: Vec::new(), df: HashMap::new(), idf_pages: 0, pinned_prefix: 0, turn: 0 }
    }

    pub fn set_pinned_prefix(&mut self, pages: usize) {
        self.pinned_prefix = pages;
    }

    pub fn pinned_prefix(&self) -> usize {
        self.pinned_prefix
    }

    pub fn n_pages(&self) -> usize {
        self.summaries.len()
    }

    pub fn truncate(&mut self, pages: usize, tokens: &[u32]) {
        if pages >= self.summaries.len() {
            return;
        }
        self.summaries.truncate(pages);
        self.last_used.truncate(pages);
        self.last_sim.truncate(pages);
        self.df.clear();
        for p in 0..pages {
            self.add_df(&tokens[p * PAGE_TOKENS..(p + 1) * PAGE_TOKENS]);
        }
        self.idf_pages = 0;
    }

    fn add_df(&mut self, page: &[u32]) {
        let mut uniq: Vec<u32> = page.to_vec();
        uniq.sort_unstable();
        uniq.dedup();
        for t in uniq {
            *self.df.entry(t).or_insert(0) += 1;
        }
    }

    pub fn update(&mut self, tokens: &[u32], embed: &[f16]) {
        let full = tokens.len() / PAGE_TOKENS;
        if full < self.summaries.len() {
            self.truncate(full, tokens);
        }
        let old = self.summaries.len();
        for p in old..full {
            self.add_df(&tokens[p * PAGE_TOKENS..(p + 1) * PAGE_TOKENS]);
            self.summaries.push(Vec::new());
            self.last_used.push(self.turn);
            self.last_sim.push(0.0);
        }
        if full == 0 {
            return;
        }
        let dim = self.dim;
        let n = full;
        let recompute_all = self.idf_pages == 0 || full > self.idf_pages + self.idf_pages / 4 + 4;
        let df = &self.df;
        if recompute_all {
            let all: Vec<Vec<f32>> = (0..full)
                .into_par_iter()
                .map(|p| weighted_mean(&tokens[p * PAGE_TOKENS..(p + 1) * PAGE_TOKENS], embed, dim, |t| idf(df, n, t)))
                .collect();
            self.summaries = all;
            self.idf_pages = full;
        } else {
            for p in old..full {
                self.summaries[p] =
                    weighted_mean(&tokens[p * PAGE_TOKENS..(p + 1) * PAGE_TOKENS], embed, dim, |t| idf(df, n, t));
            }
        }
    }

    pub fn query_vector(&self, tokens: &[u32], embed: &[f16]) -> Vec<f32> {
        let n = self.summaries.len().max(1);
        weighted_mean(tokens, embed, self.dim, |t| idf(&self.df, n, t))
    }

    pub fn scores(&self, query: &[f32]) -> Vec<f32> {
        let n = self.summaries.len();
        if n == 0 {
            return Vec::new();
        }
        let dim = self.dim;
        let mut mu = vec![0.0f32; dim];
        for s in &self.summaries {
            if s.len() == dim {
                for i in 0..dim {
                    mu[i] += s[i];
                }
            }
        }
        let inv = 1.0 / n as f32;
        for x in mu.iter_mut() {
            *x *= inv;
        }
        let q: Vec<f32> = query.iter().zip(&mu).map(|(a, b)| a - b).collect();
        let qn = q.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
        self.summaries
            .par_iter()
            .map(|s| {
                if s.len() != dim {
                    return -1.0;
                }
                let (mut dot, mut nn) = (0.0f32, 0.0f32);
                for i in 0..dim {
                    let v = s[i] - mu[i];
                    dot += q[i] * v;
                    nn += v * v;
                }
                dot / (qn * nn.sqrt().max(1e-12))
            })
            .collect()
    }

    pub fn touch(&mut self, page: usize, sim: f32) {
        if page < self.last_used.len() {
            self.last_used[page] = self.turn;
            self.last_sim[page] = sim;
        }
    }

    pub fn importance(&self, page: usize, total_pages: usize, cfg: &ExCacheConfig) -> f32 {
        if page < cfg.sink_pages || page < self.pinned_prefix {
            return 1.0;
        }
        let pos = (page as f32 + 1.0) / total_pages.max(1) as f32;
        let last = self.last_used.get(page).copied().unwrap_or(self.turn);
        let age = self.turn.saturating_sub(last) as f32;
        let used = (-age / cfg.decay_turns.max(0.1)).exp();
        let sim = self.last_sim.get(page).copied().unwrap_or(0.0).clamp(0.0, 1.0);
        (0.5 * pos + 0.3 * used + 0.2 * sim).clamp(0.0, 1.0)
    }
}

pub(crate) struct Plan {
    pub fetch: Vec<usize>,
    pub evict: Vec<usize>,

    pub hits: Vec<(usize, f32)>,
}

fn is_protected(p: usize, total_pages: usize, cfg: &ExCacheConfig) -> bool {
    p < cfg.sink_pages || p + cfg.recent_pages >= total_pages
}

pub(crate) fn make_plan(
    index: &mut PageIndex,
    resident: &[bool],
    alive: &[bool],
    full_pages: usize,
    budget_pages: usize,
    query: &[f32],
    cfg: &ExCacheConfig,
) -> Plan {
    let total = resident.len();
    let n_resident = resident.iter().filter(|&&r| r).count();
    let scores = index.scores(query);

    let mut ranked: Vec<(usize, f32)> = scores
        .iter()
        .cloned()
        .enumerate()
        .take(full_pages)
        .filter(|&(p, s)| {
            !is_protected(p, total, cfg) && s >= cfg.min_similarity && alive.get(p).copied().unwrap_or(true)
        })
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    if let Some(&(_, best)) = ranked.first() {
        let thr = best * cfg.relative_similarity;
        ranked.retain(|&(_, sc)| sc >= thr);
    }
    ranked.truncate(cfg.retrieve_pages);
    for &(p, s) in &ranked {
        index.touch(p, s);
    }

    let mut wanted: Vec<usize> = Vec::new();
    let mut keep = vec![false; total];
    {
        let mut push = |p: usize| {
            if p < full_pages
                && p < total
                && !is_protected(p, total, cfg)
                && alive.get(p).copied().unwrap_or(true)
                && !keep[p]
            {
                keep[p] = true;
                wanted.push(p);
            }
        };
        for &(p, _) in &ranked {
            push(p);
        }
        for &(p, _) in &ranked {
            for d in 1..=cfg.neighbor_pages {
                if p >= d {
                    push(p - d);
                }
                push(p + d);
            }
        }
    }

    let mut fetch: Vec<usize> = wanted.iter().cloned().filter(|&p| !resident[p]).collect();
    let free = budget_pages.saturating_sub(n_resident);
    let need = fetch.len().saturating_sub(free);
    let mut evict: Vec<usize> = Vec::new();
    if need > 0 {
        let mut victims: Vec<(usize, f32)> = (0..total)
            .filter(|&p| resident[p] && !is_protected(p, total, cfg) && !keep[p])
            .map(|p| (p, index.importance(p, total, cfg)))
            .collect();
        victims.sort_by(|a, b| a.1.total_cmp(&b.1));
        evict = victims.iter().take(need).map(|&(p, _)| p).collect();
        if evict.len() < need {

            fetch.truncate(free + evict.len());
        }
    }
    Plan { fetch, evict, hits: ranked }
}

pub(crate) fn pick_victims(
    index: &PageIndex,
    evictable: &[bool],
    total_after: usize,
    k: usize,
    cfg: &ExCacheConfig,
) -> Vec<usize> {
    let mut v: Vec<(usize, f32)> = (0..evictable.len())
        .filter(|&p| evictable[p] && !is_protected(p, total_after, cfg))
        .map(|p| (p, index.importance(p, total_after, cfg)))
        .collect();
    v.sort_by(|a, b| a.1.total_cmp(&b.1));
    v.into_iter().take(k).map(|(p, _)| p).collect()
}

pub(crate) fn pick_forget(
    index: &PageIndex,
    forgettable: &[bool],
    total_after: usize,
    k: usize,
    cfg: &ExCacheConfig,
) -> Vec<usize> {
    let floor = cfg.sink_pages.max(index.pinned_prefix());
    let mut v: Vec<(usize, f32)> = (0..forgettable.len())
        .filter(|&p| forgettable[p] && p >= floor && p + cfg.recent_pages < total_after)
        .map(|p| (p, index.importance(p, total_after, cfg)))
        .collect();
    v.sort_by(|a, b| a.1.total_cmp(&b.1));
    v.into_iter().take(k).map(|(p, _)| p).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const DIM: usize = 8;

    fn embed() -> Vec<f16> {
        let mut e = vec![f16::from_f32(0.0); DIM * DIM];
        for t in 0..DIM {
            e[t * DIM + t] = f16::from_f32(1.0);
        }
        e
    }

    fn tokens() -> Vec<u32> {
        let mut t: Vec<u32> = (0..9 * PAGE_TOKENS + 5).map(|i| (i % 4) as u32).collect();
        t[3 * PAGE_TOKENS + 10] = 7;
        t
    }

    #[test]
    fn query_finds_page_with_rare_token() {
        let toks = tokens();
        let e = embed();
        let mut idx = PageIndex::new(DIM);
        idx.update(&toks, &e);
        assert_eq!(idx.n_pages(), 9);
        let q = idx.query_vector(&[7], &e);
        let s = idx.scores(&q);
        let best = s.iter().cloned().enumerate().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap().0;
        assert_eq!(best, 3);
    }

    #[test]
    fn plan_fetches_hit_and_respects_budget() {
        let toks = tokens();
        let e = embed();
        let cfg = ExCacheConfig::default().retrieve_pages(1).neighbor_pages(0).min_similarity(0.0);
        let mut idx = PageIndex::new(DIM);
        idx.update(&toks, &e);
        let q = idx.query_vector(&[7], &e);

        let mut resident = vec![false; 10];
        for p in [0, 6, 7, 8, 9] {
            resident[p] = true;
        }
        let alive = vec![true; 10];

        let plan = make_plan(&mut idx, &resident, &alive, 9, 6, &q, &cfg);
        assert_eq!(plan.fetch, vec![3]);
        assert!(plan.evict.is_empty());

        let plan = make_plan(&mut idx, &resident, &alive, 9, 5, &q, &cfg);
        assert!(plan.fetch.is_empty());
        assert!(plan.evict.is_empty());
    }

    #[test]
    fn forget_skips_pinned_sink_and_recent_and_prefers_old() {
        let cfg = ExCacheConfig::default();
        let mut idx = PageIndex::new(DIM);
        idx.set_pinned_prefix(3);
        let forgettable = vec![true; 20];
        let v = pick_forget(&idx, &forgettable, 20, 4, &cfg);
        assert_eq!(v.len(), 4);
        for &p in &v {
            assert!(p >= 3 && p + 4 < 20, "The protected page {p} has fallen victim.");
        }
        assert_eq!(v, vec![3, 4, 5, 6]);
    }

    #[test]
    fn plan_ignores_forgotten_pages() {
        let toks = tokens();
        let e = embed();
        let cfg = ExCacheConfig::default().retrieve_pages(1).neighbor_pages(0).min_similarity(0.0);
        let mut idx = PageIndex::new(DIM);
        idx.update(&toks, &e);
        let q = idx.query_vector(&[7], &e);
        let mut resident = vec![false; 10];
        for p in [0, 6, 7, 8, 9] {
            resident[p] = true;
        }
        let mut alive = vec![true; 10];
        alive[3] = false;
        let plan = make_plan(&mut idx, &resident, &alive, 9, 8, &q, &cfg);
        assert!(!plan.fetch.contains(&3));
    }

    #[test]
    fn victims_skip_sink_and_recent() {
        let cfg = ExCacheConfig::default();
        let idx = PageIndex::new(DIM);
        let evictable = vec![true; 10];
        let v = pick_victims(&idx, &evictable, 11, 3, &cfg);
        assert_eq!(v.len(), 3);
        for p in v {
            assert!(p >= 1 && p + 4 < 11, "The protected page {p} has fallen victim.");
        }
    }
}
