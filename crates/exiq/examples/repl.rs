use exiq::{hardware, Device, Event, ExCacheConfig, GenParams, LoadOptions, Model, SessionConfig};
use std::io::{self, Write};
use std::ops::ControlFlow;

fn build_prompt(system: &str, turns: &[(String, String)], user: &str) -> String {
    let mut p = String::new();
    if !system.is_empty() {
        p += &format!("<|im_start|>system\n{system}<|im_end|>\n");
    }
    for (u, a) in turns {
        p += &format!("<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n{a}<|im_end|>\n");
    }
    p += &format!("<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n");
    p
}

const HELP: &str = "\
/info            model, session, and hardware info
/reset           reset conversation
/temp X          temperature (0 = greedy)
/top_p X         nucleus sampling, (0, 1]
/top_k N         0 = off
/min_p X         [0, 1]
/rep X           repeat penalty (1 = off)
/max N           max tokens per reply
/seed N|off      fixed seed or random
/ctx N|auto      context size (resets conversation on CPU)
/exit            exit";

fn main() -> exiq::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: repl <model.exiq> [cpu|cuda|auto] [max_tokens] [system prompt]");
        std::process::exit(2);
    }
    let device = args.get(2).map(|s| Device::parse(s)).unwrap_or(Device::Auto);
    let max_tokens: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(512);
    let system = args.get(4).cloned().unwrap_or_else(|| "You are a helpful assistant.".to_string());

    let model = Model::load(&args[1], &LoadOptions::default().device(device))?;
    let ex_arg = args.get(5).cloned().unwrap_or_default();
    let use_ex = ex_arg.starts_with("ex");
    let mut max_ctx = if use_ex {
        32768
    } else {
        model.recommended_max_context().map(|c| c.clamp(1024, 8192)).unwrap_or(4096)
    };
    let mut cfg = SessionConfig::new(max_ctx);
    if use_ex {
        let mut ex = ExCacheConfig::default();
        if let Some(mib) = ex_arg.strip_prefix("ex:").and_then(|m| m.parse::<u64>().ok()) {
            ex = ex.vram_kv_bytes(mib << 20);
        }
        cfg = cfg.with_excache(ex);
    }
    let mut session = model.new_session(cfg)?;
    eprintln!("{}\n{}\n/help for commands\n", model.info(), session.info());

    let mut params = GenParams::default().max_tokens(max_tokens).temperature(0.7).top_p(0.9).repeat_penalty(1.05);
    let mut turns: Vec<(String, String)> = Vec::new();

    loop {
        print!("You: ");
        io::stdout().flush().ok();
        let mut line = String::new();
        if io::stdin().read_line(&mut line)? == 0 {
            break;
        }
        let user = line.trim();
        if user.is_empty() {
            continue;
        }

        if let Some(cmd) = user.strip_prefix('/') {
            let mut it = cmd.split_whitespace();
            let name = it.next().unwrap_or("");
            let arg = it.next();
            let f = || arg.and_then(|a| a.parse::<f32>().ok());
            let n = || arg.and_then(|a| a.parse::<usize>().ok());
            match name {
                "exit" => break,
                "help" => eprintln!("{HELP}\n"),
                "info" => {
                    eprintln!("{}\n{}\n{}\n", model.info(), session.info(), hardware::info());
                    if let Some(ex) = session.excache_info() {
                        eprintln!("{ex}\n");
                    }
                }
                "reset" => {
                    turns.clear();
                    session.reset();
                    eprintln!("(conversation reset)\n");
                }
                "temp" => set(f(), |v| params.temperature = v, "temperature"),
                "top_p" => set(f(), |v| params.top_p = v, "top_p"),
                "min_p" => set(f(), |v| params.min_p = v, "min_p"),
                "rep" => set(f(), |v| params.repeat_penalty = v, "repeat_penalty"),
                "top_k" => set(n(), |v| params.top_k = v, "top_k"),
                "max" => set(n(), |v| params.max_tokens = v.max(1), "max_tokens"),
                "seed" => match arg {
                    Some("off") => {
                        params.seed = None;
                        eprintln!("seed: random\n");
                    }
                    Some(a) => match a.parse::<u64>() {
                        Ok(v) => {
                            params.seed = Some(v);
                            eprintln!("seed = {v}\n");
                        }
                        Err(_) => eprintln!("number or 'off' required\n"),
                    },
                    None => eprintln!("seed: {:?}\n", params.seed),
                },
                "ctx" => {
                    let new_ctx = match arg {
                        Some("auto") => model.recommended_max_context(),
                        _ => n(),
                    };
                    match new_ctx {
                        Some(c) => match session.set_max_context(c) {
                            Ok(()) => {
                                max_ctx = c;
                                if model.device() == Device::Cpu {
                                    turns.clear();
                                }
                                eprintln!("{}\n", session.info());
                            }
                            Err(e) => eprintln!("error: {e}\n"),
                        },
                        None => eprintln!("usage: /ctx N | /ctx auto\n"),
                    }
                }
                _ => eprintln!("unknown command, see /help\n"),
            }
            continue;
        }

        let ids = loop {
            let ids = model.encode(&build_prompt(&system, &turns, user))?;
            if ids.len() + params.max_tokens < max_ctx || turns.is_empty() {
                break ids;
            }
            turns.remove(0);
        };

        let mut reply = String::new();
        let mut started = false;
        let result = session.generate_events(&ids, &params, None, |ev| {
            match ev {
                Event::Prefill { done, total } if total > 128 => eprint!("\r[prefill {done}/{total}]"),
                Event::Text(t) => {
                    if !started {
                        started = true;
                        eprint!("\r{:30}\r", "");
                        print!("Bot: ");
                    }
                    print!("{t}");
                    io::stdout().flush().ok();
                    reply.push_str(t);
                }
                _ => {}
            }
            ControlFlow::Continue(())
        });

        match result {
            Ok(stats) => {
                println!();
                eprintln!("[{stats}]");
                if let Some(ex) = session.excache_info() {
                    eprintln!("{ex}");
                }
                eprintln!();
                turns.push((user.to_string(), reply.trim().to_string()));
            }
            Err(e) => eprintln!("\nError: {e}\n"),
        }
    }
    Ok(())
}

fn set<T: std::fmt::Display>(v: Option<T>, apply: impl FnOnce(T), name: &str) {
    match v {
        Some(v) => {
            eprintln!("{name} = {v}\n");
            apply(v);
        }
        None => eprintln!("{name}: number required\n"),
    }
}