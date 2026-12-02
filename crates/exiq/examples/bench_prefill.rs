use exiq::{Device, GenParams, LoadOptions, Model, SessionConfig};
use std::ops::ControlFlow;
use std::time::Instant;

fn main() -> exiq::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: bench_prefill <model.exiq> [tokens]");
        std::process::exit(2);
    }
    let want: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(2048);
    let model = Model::load(&args[1], &LoadOptions::default().device(Device::Cuda))?;
    println!("{}", model.info());
    println!("EXIQ_GEMM = {:?}\n", std::env::var("EXIQ_GEMM").ok());

    let text = "Weight quantization allows running large language models on limited video memory hardware. ".repeat(want / 8 + 16);
    let mut ids = model.encode_with(&text, false)?;
    ids.truncate(want);
    let n = ids.len();
    println!("test prompt: {n} tokens\n");

    println!("{:>14} | {:>9} | {:>8}", "chunk (tokens)", "time, s", "tok/s");
    for m in [16usize, 64, 128, 512] {
        let mut s = model.new_session(SessionConfig::new(n + 256))?;
        let t0 = Instant::now();
        for piece in ids.chunks(m) {
            s.append(piece)?;
        }
        let dt = t0.elapsed().as_secs_f64();
        println!("{:>14} | {:>9.2} | {:>8.0}", m, dt, n as f64 / dt);
    }

    let mut s = model.new_session(SessionConfig::new(n + 256))?;
    let head = 512.min(n / 2);
    let t0 = Instant::now();
    s.append(&ids[..head])?;
    let t_head = t0.elapsed().as_secs_f64();
    s.append(&ids[head..n - head])?;
    let t1 = Instant::now();
    s.append(&ids[n - head..])?;
    let t_tail = t1.elapsed().as_secs_f64();
    println!(
        "\nchunk of {head} tokens at depth 0: {:.0} tok/s, at depth ~{}: {:.0} tok/s (diff = attention cost)",
        head as f64 / t_head,
        n - head,
        head as f64 / t_tail
    );

    let mut s = model.new_session(SessionConfig::new(n + 256))?;
    s.append(&ids[..n - 1])?;
    let params = GenParams::greedy().max_tokens(64).min_tokens(64);
    let stats = s.generate(&ids, &params, None, |_| ControlFlow::Continue(()))?;
    println!("decode at depth ~{n}: {:.1} tok/s", stats.decode_tokens_per_sec());
    Ok(())
}