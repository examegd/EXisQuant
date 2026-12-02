use exiq::{Device, LoadOptions, Model, SessionConfig};

fn top(l: &[f32], n: usize) -> Vec<(usize, f32)> {
    let mut v: Vec<(usize, f32)> = l.iter().cloned().enumerate().collect();
    v.sort_by(|a, b| b.1.total_cmp(&a.1));
    v.truncate(n);
    v
}

fn logits_on(path: &str, device: Device, prompt: &str) -> exiq::Result<(std::sync::Arc<Model>, Vec<u32>, Vec<f32>)> {
    let model = Model::load(path, &LoadOptions { device, threads: 0 })?;
    let ids = model.encode(prompt)?;
    let mut s = model.new_session(SessionConfig::new(2048))?;
    let l = s.logits_for(&ids)?;
    Ok((model, ids, l))
}

fn main() -> exiq::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: compare <model.exiq> <prompt> [repeat]");
        std::process::exit(2);
    }

    let reps: usize = args.get(3).and_then(|v| v.parse().ok()).unwrap_or(1);
    let prompt = args[2].repeat(reps);
    let (mc, ids, lc) = logits_on(&args[1], Device::Cpu, &prompt)?;
    let (_mg, _, lg) = logits_on(&args[1], Device::Cuda, &prompt)?;
    println!("prompt tokens: {ids:?}");

    for (name, l) in [("CPU ", &lc), ("CUDA", &lg)] {
        let m = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let z: f32 = l.iter().map(|x| (x - m).exp()).sum();
        print!("{name} top5:");
        for (i, v) in top(l, 5) {
            let t = mc.decode(&[i as u32]).unwrap_or_default().replace('\n', "\\n");
            print!("  {t:?} p={:.3}", (v - m).exp() / z);
        }
        println!();
    }

    let dot: f64 = lc.iter().zip(&lg).map(|(a, b)| *a as f64 * *b as f64).sum();
    let na: f64 = lc.iter().map(|a| (*a as f64).powi(2)).sum::<f64>().sqrt();
    let nb: f64 = lg.iter().map(|a| (*a as f64).powi(2)).sum::<f64>().sqrt();
    let max_abs = lc.iter().zip(&lg).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let mean_abs = lc.iter().zip(&lg).map(|(a, b)| (a - b).abs()).sum::<f32>() / lc.len() as f32;
    println!("cosine = {:.5}, max|diff| = {max_abs:.3}, mean|diff| = {mean_abs:.3}", dot / (na * nb));
    println!("argmax equal: {}", top(&lc, 1)[0].0 == top(&lg, 1)[0].0);
    Ok(())
}
