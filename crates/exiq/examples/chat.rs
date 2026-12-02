use exiq::{Device, GenParams, LoadOptions, Model, SessionConfig};
use std::io::Write;
use std::ops::ControlFlow;

fn main() -> exiq::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: chat <model.exiq> <prompt> [cpu|cuda|auto] [max_tokens] [temperature]");
        std::process::exit(2);
    }
    let device = args.get(3).map(|s| Device::parse(s)).unwrap_or(Device::Auto);
    let max_tokens = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(128);
    let temperature: f32 = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(0.7);

    let model = Model::load(&args[1], &LoadOptions { device, threads: 0 })?;
    eprintln!("device: {:?}, layers: {}", model.device(), model.meta().n_layers);
    let mut session = model.new_session(SessionConfig::new(4096))?;

    let params = GenParams { max_tokens, temperature, seed: Some(1), ..GenParams::default() };
    let stats = session.generate_text(&args[2], &params, None, |t| {
        print!("{t}");
        let _ = std::io::stdout().flush();
        ControlFlow::Continue(())
    })?;
    eprintln!(
        "\n[prompt {} (reused {}), generated {}, prefill {:?}, {:.1} tok/s, {:?}]",
        stats.prompt_tokens, stats.reused_tokens, stats.generated_tokens, stats.prefill,
        stats.decode_tokens_per_sec(), stats.finish
    );
    Ok(())
}
