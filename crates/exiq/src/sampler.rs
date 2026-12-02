use std::collections::HashMap;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::session::GenParams;

pub(crate) struct Sampler {
    state: u64,
}

impl Sampler {
    pub fn new(seed: Option<u64>) -> Self {
        let seed = seed.unwrap_or_else(|| {
            SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0x9E37_79B9)
        });
        Self { state: seed }
    }

    fn next_f32(&mut self) -> f32 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 40) as f32 / (1u64 << 24) as f32
    }

    pub fn sample(&mut self, logits: &mut [f32], history: &[u32], p: &GenParams) -> u32 {

        for &(tok, bias) in &p.logit_bias {
            if let Some(l) = logits.get_mut(tok as usize) {
                *l += bias;
            }
        }

        let use_penalty = p.repeat_penalty != 1.0 || p.presence_penalty != 0.0 || p.frequency_penalty != 0.0;
        if use_penalty && p.repeat_last_n > 0 && !history.is_empty() {
            let start = history.len().saturating_sub(p.repeat_last_n);
            let mut counts: HashMap<u32, u32> = HashMap::new();
            for &t in &history[start..] {
                *counts.entry(t).or_insert(0) += 1;
            }
            for (&tok, &count) in &counts {
                if let Some(l) = logits.get_mut(tok as usize) {
                    if p.repeat_penalty != 1.0 {
                        if *l > 0.0 {
                            *l /= p.repeat_penalty;
                        } else {
                            *l *= p.repeat_penalty;
                        }
                    }
                    *l -= p.frequency_penalty * count as f32 + p.presence_penalty;
                }
            }
        }

        if p.temperature <= 0.01 {
            return logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i as u32)
                .unwrap_or(0);
        }

        let inv_t = 1.0 / p.temperature;
        let max_l = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for l in logits.iter_mut() {
            *l = ((*l - max_l) * inv_t).exp();
            sum += *l;
        }
        let inv_sum = 1.0 / sum;
        for l in logits.iter_mut() {
            *l *= inv_sum;
        }

        let n = logits.len();
        let k = if p.top_k == 0 { n } else { p.top_k.min(n) };
        let mut idx: Vec<u32> = (0..n as u32).collect();
        if k < n {
            idx.select_nth_unstable_by(k, |&a, &b| logits[b as usize].total_cmp(&logits[a as usize]));
        }
        let mut cand: Vec<(u32, f32)> = idx[..k].iter().map(|&i| (i, logits[i as usize])).collect();
        cand.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

        if p.min_p > 0.0 {
            let thr = p.min_p * cand[0].1;
            let keep = cand.iter().take_while(|c| c.1 >= thr).count().max(1);
            cand.truncate(keep);
        }

        if p.top_p < 1.0 {
            let total: f32 = cand.iter().map(|c| c.1).sum();
            let mut cum = 0.0f32;
            let mut cutoff = cand.len();
            for (i, c) in cand.iter().enumerate() {
                cum += c.1 / total;
                if cum >= p.top_p {
                    cutoff = i + 1;
                    break;
                }
            }
            cand.truncate(cutoff);
        }

        let mass: f32 = cand.iter().map(|c| c.1).sum();
        let r = self.next_f32() * mass;
        let mut acc = 0.0f32;
        for &(tok, pr) in &cand {
            acc += pr;
            if acc >= r {
                return tok;
            }
        }
        cand[0].0
    }
}
