use exiq::{
    hardware, CancelToken, Device, Event, ExCacheConfig, FinishReason, GenParams, LoadOptions, Model, Session,
    SessionConfig, Stats,
};
use std::io::{self, Write};
use std::ops::ControlFlow;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const USAGE: &str = "\
exiq-chat <model.exiq> [flags]

  --device cpu|cuda|auto   device (default: auto)
  --threads N              CPU threads (0 = all)
  --ctx N                  context size in tokens (default: 65536 with ExCache, otherwise based on free VRAM)
  --max-tokens N           max tokens in response (1024)
  --temp X  --top-p X  --top-k N  --rep X  --seed N
  --system \"text\"          system prompt
  --raw                    disable chat template (for base models: raw text continuation)

  ExCache (CUDA only): KV cache with cold pages in host RAM
  --ex                     enable ExCache
  --ex-mib N               VRAM budget for KV in MiB (default: all free)
  --ex-window N            attention window for bulk ingest in 128-token pages (0 = exact ingest, 32)
  --ex-retrieve N          number of pages to retrieve per query (12)
  --ex-host-gib N          host RAM limit for offloaded pages in GiB (8)
";

const HELP: &str = "\
/help               this help
/exit               exit (Ctrl+C during generation cancels the reply, otherwise exits)
/reset              start a new conversation
/info               model, session, hardware, ExCache
/stats              stats for the last reply
/ex                 toggle showing ExCache state after each reply
/load <file>        load a text file to include before your next message
/docs               list pending files
/unload             clear pending files
/retry              regenerate the last reply
/save <file>        save the conversation to a file
/system <text>      change system prompt (resets conversation)
/pin N              pin the first N tokens so they are not forgotten on RAM pressure (system prompt is pinned automatically)
/temp X   /top_p X   /top_k N   /min_p X   /rep X   /max N   /seed N|off   generation parameters
A trailing \\ continues input onto the next line (multiline input).";

#[derive(Clone, Copy, PartialEq, Eq)]
enum Template {
    ChatMl,
    Raw,
}

struct Args {
    model: String,
    device: Device,
    threads: usize,
    ctx: Option<usize>,
    max_tokens: usize,
    temp: f32,
    top_p: f32,
    top_k: usize,
    rep: f32,
    seed: Option<u64>,
    system: String,
    template: Template,
    ex: bool,
    ex_mib: Option<u64>,
    ex_window: Option<usize>,
    ex_retrieve: Option<usize>,
    ex_host_gib: Option<u64>,
}

fn num<T: FromStr>(s: String, flag: &str) -> T {
    s.trim().parse().unwrap_or_else(|_| {
        eprintln!("{flag}: invalid value '{s}'");
        std::process::exit(2)
    })
}

fn parse_args() -> Args {
    let mut it = std::env::args().skip(1);
    let mut a = Args {
        model: String::new(),
        device: Device::Auto,
        threads: 0,
        ctx: None,
        max_tokens: 1024,
        temp: 0.7,
        top_p: 0.9,
        top_k: 40,
        rep: 1.05,
        seed: None,
        system: "You are a helpful assistant.".to_string(),
        template: Template::ChatMl,
        ex: false,
        ex_mib: None,
        ex_window: None,
        ex_retrieve: None,
        ex_host_gib: None,
    };
    while let Some(arg) = it.next() {
        let mut val = |name: &str| -> String {
            it.next().unwrap_or_else(|| {
                eprintln!("{name}: value required");
                std::process::exit(2)
            })
        };
        match arg.as_str() {
            "-h" | "--help" => {
                println!("{USAGE}");
                std::process::exit(0);
            }
            "--device" => a.device = Device::parse(&val("--device")),
            "--threads" => a.threads = num(val("--threads"), "--threads"),
            "--ctx" => a.ctx = Some(num(val("--ctx"), "--ctx")),
            "--max-tokens" => a.max_tokens = num(val("--max-tokens"), "--max-tokens"),
            "--temp" => a.temp = num(val("--temp"), "--temp"),
            "--top-p" => a.top_p = num(val("--top-p"), "--top-p"),
            "--top-k" => a.top_k = num(val("--top-k"), "--top-k"),
            "--rep" => a.rep = num(val("--rep"), "--rep"),
            "--seed" => a.seed = Some(num(val("--seed"), "--seed")),
            "--system" => a.system = val("--system"),
            "--raw" => a.template = Template::Raw,
            "--ex" => a.ex = true,
            "--ex-mib" => a.ex_mib = Some(num(val("--ex-mib"), "--ex-mib")),
            "--ex-window" => a.ex_window = Some(num(val("--ex-window"), "--ex-window")),
            "--ex-retrieve" => a.ex_retrieve = Some(num(val("--ex-retrieve"), "--ex-retrieve")),
            "--ex-host-gib" => a.ex_host_gib = Some(num(val("--ex-host-gib"), "--ex-host-gib")),
            s if s.starts_with("--") => {
                eprintln!("unknown flag {s}\n\n{USAGE}");
                std::process::exit(2);
            }
            _ => {
                if a.model.is_empty() {
                    a.model = arg.clone();
                } else {
                    eprintln!("unexpected argument '{arg}'\n\n{USAGE}");
                    std::process::exit(2);
                }
            }
        }
    }
    a
}

fn tok_system(model: &Model, t: Template, text: &str) -> exiq::Result<Vec<u32>> {
    if text.is_empty() {
        return Ok(Vec::new());
    }
    match t {
        Template::ChatMl => model.encode_with(&format!("<|im_start|>system\n{text}<|im_end|>\n"), true),
        Template::Raw => model.encode_with(&format!("{text}\n\n"), true),
    }
}

fn tok_user(model: &Model, t: Template, text: &str) -> exiq::Result<Vec<u32>> {
    match t {
        Template::ChatMl => {
            model.encode_with(&format!("<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"), false)
        }
        Template::Raw => model.encode_with(text, false),
    }
}

fn tok_end(model: &Model, t: Template) -> exiq::Result<Vec<u32>> {
    match t {
        Template::ChatMl => model.encode_with("<|im_end|>\n", false),
        Template::Raw => model.encode_with("\n", false),
    }
}

struct Turn {
    user: Vec<u32>,
    assistant: Vec<u32>,
}

struct State {
    system_text: String,
    sys: Vec<u32>,
    turns: Vec<Turn>,
    params: GenParams,
    cancel: CancelToken,
    generating: Arc<AtomicBool>,
    template: Template,
    show_ex: bool,
    docs: Vec<(String, String)>,
    last_stats: Option<Stats>,
}

fn build_prompt(sys: &[u32], turns: &[Turn], next: &[u32]) -> Vec<u32> {
    let mut p: Vec<u32> = Vec::with_capacity(sys.len() + next.len() + turns.iter().map(|t| t.user.len() + t.assistant.len()).sum::<usize>());
    p.extend_from_slice(sys);
    for t in turns {
        p.extend_from_slice(&t.user);
        p.extend_from_slice(&t.assistant);
    }
    p.extend_from_slice(next);
    p
}

fn nanos_seed() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(1)
}

fn run_turn(session: &mut Session, model: &Model, st: &mut State, user_tokens: Vec<u32>, retry: bool) -> exiq::Result<()> {
    let max_ctx = session.max_context();
    let mut prompt = build_prompt(&st.sys, &st.turns, &user_tokens);
    let mut trimmed = 0usize;
    while prompt.len() + st.params.max_tokens >= max_ctx && !st.turns.is_empty() {
        st.turns.remove(0);
        trimmed += 1;
        prompt = build_prompt(&st.sys, &st.turns, &user_tokens);
    }
    if prompt.len() >= max_ctx {
        eprintln!("Turn exceeds context size: {} tokens with max context {max_ctx}.", prompt.len());
        return Ok(());
    }
    if trimmed > 0 {
        eprintln!("(context full: dropped {trimmed} older turns)");
    }

    let mut params = st.params.clone();
    if retry {
        params.seed = Some(nanos_seed());
    }

    let mut gen_ids: Vec<u32> = Vec::new();
    let mut printed = false;
    let t_load = Instant::now();
    st.cancel.reset();
    st.generating.store(true, Ordering::Relaxed);
    let res = session.generate_events(&prompt, &params, Some(&st.cancel), |ev| {
        match ev {
            Event::Prefill { done, total } => {
                if total >= 256 {
                    let rate = done as f64 / t_load.elapsed().as_secs_f64().max(1e-9);
                    eprint!("\rloading context: {done}/{total} tokens ({rate:.0} tok/s)   ");
                }
            }
            Event::Token { id } => gen_ids.push(id),
            Event::Text(t) => {
                if !printed {
                    printed = true;
                    eprint!("\r{:70}\r", "");
                    print!("Bot: ");
                }
                print!("{t}");
                io::stdout().flush().ok();
            }
        }
        ControlFlow::Continue(())
    });
    st.generating.store(false, Ordering::Relaxed);

    match res {
        Ok(stats) => {
            if !printed {
                eprint!("\r{:70}\r", "");
                print!("Bot: (empty)");
            }
            println!();
            let mut assistant = gen_ids;
            assistant.extend(tok_end(model, st.template)?);
            st.turns.push(Turn { user: user_tokens, assistant });
            eprintln!("[{stats}]");
            match stats.finish {
                FinishReason::Cancelled => eprintln!("(cancelled)"),
                FinishReason::ContextFull => eprintln!("(context or KV memory full)"),
                FinishReason::Length => eprintln!("(hit --max-tokens limit: /max N)"),
                FinishReason::Stop => {}
            }
            if st.show_ex {
                if let Some(ex) = session.excache_info() {
                    eprintln!("{ex}");
                }
            }
            eprintln!();
            st.last_stats = Some(stats);
        }
        Err(e) => eprintln!("\nGeneration error: {e}\n"),
    }
    Ok(())
}

fn read_input() -> Option<String> {
    let mut text = String::new();
    loop {
        let mut line = String::new();
        if io::stdin().read_line(&mut line).ok()? == 0 {
            return if text.is_empty() { None } else { Some(text) };
        }
        let l = line.trim_end_matches(|c: char| c == '\r' || c == '\n');
        if let Some(stripped) = l.strip_suffix('\\') {
            text.push_str(stripped);
            text.push('\n');
            print!("... ");
            io::stdout().flush().ok();
            continue;
        }
        text.push_str(l);
        return Some(text);
    }
}

fn parse_or<T: FromStr>(s: &str) -> Option<T> {
    s.trim().parse().ok()
}

fn main() -> exiq::Result<()> {
    let args = parse_args();
    if args.model.is_empty() {
        eprintln!("{USAGE}");
        std::process::exit(2);
    }

    let model = Model::load(&args.model, &LoadOptions::default().device(args.device).threads(args.threads))?;
    eprintln!("{}\n", model.info());

    let ctx = args.ctx.unwrap_or_else(|| {
        if args.ex {
            65536
        } else {
            model.recommended_max_context().map(|c| c.clamp(1024, 16384)).unwrap_or(4096)
        }
    });
    let mut cfg = SessionConfig::new(ctx);
    if args.ex {
        let mut ex = ExCacheConfig::default();
        if let Some(m) = args.ex_mib {
            ex = ex.vram_kv_bytes(m << 20);
        }
        if let Some(w) = args.ex_window {
            ex = ex.ingest_window_pages(w);
        }
        if let Some(r) = args.ex_retrieve {
            ex = ex.retrieve_pages(r);
        }
        if let Some(g) = args.ex_host_gib {
            ex = ex.host_kv_bytes(g << 30);
        }
        cfg = cfg.with_excache(ex);
    }
    let mut session = model.new_session(cfg)?;
    eprintln!("{}", session.info());
    if let Some(ex) = session.excache_info() {
        eprintln!("{ex}");
    }
    eprintln!("/help: list commands. Ctrl+C cancels generation.\n");

    let mut params = GenParams::default()
        .max_tokens(args.max_tokens)
        .temperature(args.temp)
        .top_p(args.top_p)
        .top_k(args.top_k)
        .repeat_penalty(args.rep);
    params.seed = args.seed;

    let cancel = CancelToken::new();
    let generating = Arc::new(AtomicBool::new(false));
    {
        let c = cancel.clone();
        let g = Arc::clone(&generating);
        ctrlc::set_handler(move || {
            if g.load(Ordering::Relaxed) {
                c.cancel();
            } else {
                std::process::exit(130);
            }
        })
        .expect("failed to set Ctrl+C handler");
    }

    let sys = tok_system(&model, args.template, &args.system)?;
    let mut st = State {
        system_text: args.system.clone(),
        sys,
        turns: Vec::new(),
        params,
        cancel,
        generating,
        template: args.template,
        show_ex: false,
        docs: Vec::new(),
        last_stats: None,
    };

    session.pin_prefix(st.sys.len());

    loop {
        print!("You: ");
        io::stdout().flush().ok();
        let Some(input) = read_input() else { break };
        let input = input.trim().to_string();

        if let Some(cmd) = input.strip_prefix('/') {
            if !cmd.contains('\n') {
                let (name, rest) = match cmd.split_once(char::is_whitespace) {
                    Some((n, r)) => (n, r.trim()),
                    None => (cmd, ""),
                };
                match name {
                    "exit" | "quit" | "q" => break,
                    "help" => eprintln!("{HELP}\n"),
                    "reset" => {
                        st.turns.clear();
                        st.docs.clear();
                        session.reset();
                        eprintln!("(conversation reset)\n");
                    }
                    "info" => {
                        eprintln!("{}\n{}\n{}", model.info(), session.info(), hardware::info());
                        if let Some(ex) = session.excache_info() {
                            eprintln!("{ex}");
                        }
                        eprintln!("turns in history: {}\n", st.turns.len());
                    }
                    "stats" => match &st.last_stats {
                        Some(s) => eprintln!("[{s}]\n"),
                        None => eprintln!("no replies yet\n"),
                    },
                    "ex" => {
                        st.show_ex = !st.show_ex;
                        eprintln!("ExCache status after reply: {}\n", if st.show_ex { "on" } else { "off" });
                    }
                    "load" => {
                        let path = rest.trim_matches('"');
                        if path.is_empty() {
                            eprintln!("usage: /load <file>\n");
                        } else {
                            match std::fs::read(path) {
                                Ok(bytes) => {
                                    let text = String::from_utf8_lossy(&bytes).into_owned();
                                    let toks = model.count_tokens(&text).unwrap_or(0);
                                    eprintln!("file queued: {} chars, ~{toks} tokens; will be sent with next message\n", text.chars().count());
                                    let name = std::path::Path::new(path)
                                        .file_name()
                                        .map(|n| n.to_string_lossy().into_owned())
                                        .unwrap_or_else(|| path.to_string());
                                    st.docs.push((name, text));
                                }
                                Err(e) => eprintln!("failed to read '{path}': {e}\n"),
                            }
                        }
                    }
                    "docs" => {
                        if st.docs.is_empty() {
                            eprintln!("no pending files\n");
                        }
                        for (n, t) in &st.docs {
                            eprintln!("  {n}: {} chars", t.chars().count());
                        }
                    }
                    "unload" => {
                        st.docs.clear();
                        eprintln!("pending files cleared\n");
                    }
                    "retry" => match st.turns.pop() {
                        Some(t) => {
                            if let Err(e) = run_turn(&mut session, &model, &mut st, t.user, true) {
                                eprintln!("error: {e}\n");
                            }
                        }
                        None => eprintln!("nothing to retry\n"),
                    },
                    "save" => {
                        let path = rest.trim_matches('"');
                        let mut all = st.sys.clone();
                        for t in &st.turns {
                            all.extend_from_slice(&t.user);
                            all.extend_from_slice(&t.assistant);
                        }
                        match model.decode(&all).map_err(|e| e.to_string()).and_then(|text| std::fs::write(path, text).map_err(|e| e.to_string())) {
                            Ok(()) => eprintln!("conversation saved: {path}\n"),
                            Err(e) => eprintln!("failed to save: {e}\n"),
                        }
                    }
                    "system" => match tok_system(&model, st.template, rest) {
                        Ok(ids) => {
                            st.system_text = rest.to_string();
                            st.sys = ids;
                            session.pin_prefix(st.sys.len());
                            st.turns.clear();
                            session.reset();
                            eprintln!("system prompt updated, conversation reset: \"{}\"\n", st.system_text);
                        }
                        Err(e) => eprintln!("error: {e}\n"),
                    },
                    "pin" => match parse_or::<usize>(rest) {
                        Some(n) => {
                            session.pin_prefix(n);
                            eprintln!("pinned first {n} tokens\n");
                        }
                        None => eprintln!("usage: /pin N\n"),
                    },
                    "temp" => match parse_or::<f32>(rest) {
                        Some(v) => {
                            st.params.temperature = v;
                            eprintln!("temperature = {v}\n");
                        }
                        None => eprintln!("number required\n"),
                    },
                    "top_p" => match parse_or::<f32>(rest) {
                        Some(v) => {
                            st.params.top_p = v;
                            eprintln!("top_p = {v}\n");
                        }
                        None => eprintln!("number required\n"),
                    },
                    "min_p" => match parse_or::<f32>(rest) {
                        Some(v) => {
                            st.params.min_p = v;
                            eprintln!("min_p = {v}\n");
                        }
                        None => eprintln!("number required\n"),
                    },
                    "rep" => match parse_or::<f32>(rest) {
                        Some(v) => {
                            st.params.repeat_penalty = v;
                            eprintln!("repeat_penalty = {v}\n");
                        }
                        None => eprintln!("number required\n"),
                    },
                    "top_k" => match parse_or::<usize>(rest) {
                        Some(v) => {
                            st.params.top_k = v;
                            eprintln!("top_k = {v}\n");
                        }
                        None => eprintln!("integer required\n"),
                    },
                    "max" => match parse_or::<usize>(rest) {
                        Some(v) if v >= 1 => {
                            st.params.max_tokens = v;
                            eprintln!("max_tokens = {v}\n");
                        }
                        _ => eprintln!("integer >= 1 required\n"),
                    },
                    "seed" => {
                        if rest == "off" {
                            st.params.seed = None;
                            eprintln!("seed: random\n");
                        } else {
                            match parse_or::<u64>(rest) {
                                Some(v) => {
                                    st.params.seed = Some(v);
                                    eprintln!("seed = {v}\n");
                                }
                                None => eprintln!("number or 'off' required\n"),
                            }
                        }
                    }
                    _ => eprintln!("unknown command, see /help\n"),
                }
                continue;
            }
        }

        if input.is_empty() && st.docs.is_empty() {
            continue;
        }

        let mut text = String::new();
        for (name, body) in st.docs.drain(..) {
            text.push_str(&format!("Document \"{name}\":\n{body}\n\n"));
        }
        text.push_str(&input);

        match tok_user(&model, st.template, &text) {
            Ok(tokens) => {
                if let Err(e) = run_turn(&mut session, &model, &mut st, tokens, false) {
                    eprintln!("error: {e}\n");
                }
            }
            Err(e) => eprintln!("tokenization error: {e}\n"),
        }
    }
    Ok(())
}