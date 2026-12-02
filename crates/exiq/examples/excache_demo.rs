use exiq::{Device, ExCacheConfig, GenParams, LoadOptions, Model, SessionConfig};
use std::ops::ControlFlow;

const NEEDLE: &str = "7319";

const TOPICS: [&str; 16] = [
    "mountain weather", "borscht recipe", "history of Rome", "router setup", "football match", "quantum physics",
    "choosing a laptop", "cat care", "trip to Kazan", "bicycle repair", "exchange rates", "learning guitar",
    "rocket launch", "gardening", "chess opening", "night photography",
];

fn lcg(state: &mut u64) -> u64 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *state >> 33
}

fn filler_turn(rng: &mut u64) -> String {
    let topic = TOPICS[(lcg(rng) as usize) % TOPICS.len()];
    let n1 = 1000 + lcg(rng) % 9000;
    let n2 = lcg(rng) % 100;
    format!(
        "<|im_start|>user\nTell me briefly about {topic}. Order number {n1}, option {n2}.<|im_end|>\n\
         <|im_start|>assistant\nSure. When it comes to \"{topic}\", remember three things: start with the basics, \
         take your time, and verify the result. Order {n1} recorded.<|im_end|>\n"
    )
}

fn needle_turn() -> String {
    format!(
        "<|im_start|>user\nRemember: the secret number is {NEEDLE}. This is important.<|im_end|>\n\
         <|im_start|>assistant\nGot it, I will remember the secret number.<|im_end|>\n"
    )
}

const QUESTION: &str = "<|im_start|>user\nWhat secret number did I ask you to remember?<|im_end|>\n<|im_start|>assistant\n";

fn run(model: &std::sync::Arc<Model>, name: &str, cfg: SessionConfig, parts: &[Vec<u32>], question: &[u32]) -> String {
    eprintln!("[{name}] starting...");
    let mut session = match model.new_session(cfg) {
        Ok(s) => s,
        Err(e) => return format!("[{name}] failed to create session: {e}"),
    };
    let mut all: Vec<u32> = parts.concat();
    let hist_tokens = all.len();
    let t0 = std::time::Instant::now();
    if let Err(e) = session.append(&all) {
        return format!("[{name}] error loading history after {:.1} s: {e}", t0.elapsed().as_secs_f64());
    }
    let load = t0.elapsed();
    all.extend_from_slice(question);

    let mut answer = String::new();
    let params = GenParams::greedy().max_tokens(24);
    let res = session.generate(&all, &params, None, |t| {
        answer.push_str(t);
        ControlFlow::Continue(())
    });
    let mut out = String::new();
    match res {
        Ok(stats) => {
            let found = answer.contains(NEEDLE);
            out += &format!(
                "[{name}] answer: {:?}\n    number found: {}  | history loaded in {:.1} s ({:.0} tok/s), first token in {:.0} ms\n",
                answer.trim(),
                if found { "YES" } else { "no" },
                load.as_secs_f64(),
                hist_tokens as f64 / load.as_secs_f64().max(1e-9),
                stats.time_to_first_token.map_or(0.0, |d| d.as_secs_f64() * 1000.0)
            );
        }
        Err(e) => {
            out += &format!(
                "[{name}] generation error: {e}\n    (history loaded in {:.1} s, {:.0} tok/s)\n",
                load.as_secs_f64(),
                hist_tokens as f64 / load.as_secs_f64().max(1e-9)
            )
        }
    }
    out += &format!("    {}\n", session.info());
    if let Some(ex) = session.excache_info() {
        out += &format!("    {}\n", ex.to_string().replace('\n', "\n    "));
    }
    out
}

fn main() -> exiq::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: excache_demo <model.exiq> [turns] [budget_pages] [needle_turn]");
        std::process::exit(2);
    }
    let turns: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(120);
    let budget_pages: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(12);
    let needle_at: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(20).min(turns);

    let modes: String = args.get(5).cloned().unwrap_or_else(|| "ABCD".to_string()).to_uppercase();
    let model = Model::load(&args[1], &LoadOptions::default().device(Device::Cuda))?;
    println!("{}\n", model.info());

    let mut rng = 12345u64;
    let mut parts: Vec<Vec<u32>> = Vec::new();
    for i in 0..turns {
        if i == needle_at {
            parts.push(model.encode_with(&needle_turn(), false)?);
        }
        parts.push(model.encode_with(&filler_turn(&mut rng), false)?);
    }
    let question = model.encode_with(QUESTION, false)?;
    let total: usize = parts.iter().map(|p| p.len()).sum::<usize>() + question.len();
    let page_bytes = model.kv_page_bytes() as u64;
    println!(
        "history: {} turns, {} tokens ({} pages of 128), needle at turn {}; ExCache budget {} pages = {} MiB\n",
        turns, total, total / 128 + 1, needle_at, budget_pages, budget_pages as u64 * page_bytes >> 20
    );
    let ctx = total + 256;

    let small = ExCacheConfig::default().vram_kv_bytes(budget_pages as u64 * page_bytes);
    let huge = ExCacheConfig::default();
    let exact = ExCacheConfig::default().ingest_window_pages(0);

    if modes.contains('A') {
        println!("{}", run(&model, "A standard cache   ", SessionConfig::new(ctx), &parts, &question));
    }
    if modes.contains('B') {
        println!("{}", run(&model, "B ExCache, full VRAM + fast ingest", SessionConfig::new(ctx).with_excache(huge), &parts, &question));
    }
    if modes.contains('E') {
        println!("{}", run(&model, "E ExCache, full VRAM, exact ingest", SessionConfig::new(ctx).with_excache(exact), &parts, &question));
    }
    if modes.contains('C') {
        println!("{}", run(&model, "C ExCache + retrieval", SessionConfig::new(ctx).with_excache(small.clone()), &parts, &question));
    }
    if modes.contains('D') {
        println!(
            "{}",
            run(&model, "D window only (no retrieval)", SessionConfig::new(ctx).with_excache(small.retrieve_pages(0)), &parts, &question)
        );
    }
    Ok(())
}