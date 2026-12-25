//! The command's flags, parsed as argparse does, and the checks on them in a
//! fixed order with fixed words.
//!
//! Port of `zig/src/server/benchmark_args.zig` (266 lines).

use crate::benchmark_upload;
use crate::fields::py_int_text;
use crate::tool_params::py_float;

/// Upstream: `benchmark_args.zig:7  pub const Action`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    Run,
    Publish,
    Inspect,
    Login,
    Logout,
    Suites,
    Help,
}

/// Upstream: `benchmark_args.zig:8  pub const Backend`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Auto,
    Mlx,
    Cuda,
    Rocm,
}

impl Backend {
    fn parse(s: &str) -> Option<Backend> {
        match s {
            "auto" => Some(Backend::Auto),
            "mlx" => Some(Backend::Mlx),
            "cuda" => Some(Backend::Cuda),
            "rocm" => Some(Backend::Rocm),
            _ => None,
        }
    }
}

/// Upstream: `benchmark_args.zig:10  pub const Args`.
#[derive(Clone, Debug, PartialEq)]
pub struct Args {
    pub action: Action,
    pub target: String,
    pub file: Option<String>,
    pub backend: Backend,
    pub server: Option<String>,
    pub model_id: Option<String>,
    pub chat_only: bool,
    pub tokens: i64,
    pub reps: i64,
    pub temperatures: Vec<f64>,
    pub serial: bool,
    pub context: Option<i64>,
    pub kv_cache: Option<String>,
    pub drafter: String,
    pub timeout: f64,
    /// null: scaled with the checkpoint's weights (``server.startupTimeout``).
    pub startup_timeout: Option<f64>,
    pub output: Option<String>,
    pub publish: bool,
    pub yes: bool,
    pub upload_url: String,
    pub token_stdin: bool,
}

impl Default for Args {
    fn default() -> Args {
        Args {
            action: Action::Run,
            target: String::new(),
            file: None,
            backend: Backend::Auto,
            server: None,
            model_id: None,
            chat_only: false,
            tokens: 256,
            reps: 5,
            temperatures: vec![1.0, 0.0],
            serial: false,
            context: None,
            kv_cache: None,
            drafter: "auto".into(),
            timeout: 600.0,
            startup_timeout: None,
            output: None,
            publish: false,
            yes: false,
            upload_url: benchmark_upload::DEFAULT_API.to_string(),
            token_stdin: false,
        }
    }
}

/// Upstream: `benchmark_args.zig:35  pub const usage_line`.
pub const USAGE_LINE: &str = "usage: tensorfold benchmark [-h] [--backend {auto,mlx,cuda,rocm}] [--server SERVER] [--model-id MODEL_ID] [--chat-only] [--tokens TOKENS] [--reps REPS] [--temperatures TEMPERATURES] [--serial] [--context CONTEXT] [--kv-cache {bf16,fp8}] [--drafter DRAFTER] [--timeout TIMEOUT] [--startup-timeout STARTUP_TIMEOUT] [--output OUTPUT] [--publish] [--yes] [--upload-url UPLOAD_URL] [--token-stdin] [target] [file]";

/// Upstream: `benchmark_args.zig` Flag.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Flag {
    pub name: &'static str,
    pub value: bool,
    pub help: &'static str,
}

/// Upstream: `benchmark_args.zig:39  pub const flags`.
pub const FLAGS: [Flag; 20] = [
    Flag { name: "--backend", value: true, help: "auto, mlx, cuda or rocm (default: auto, this build's backend)" },
    Flag { name: "--server", value: true, help: "attach to an existing server; result stays unranked without a server manifest" },
    Flag { name: "--chat-only", value: false, help: "declare an attached checkpoint has no raw-text mode; code uses one user chat message (v2 only)" },
    Flag { name: "--model-id", value: true, help: "model alias to request from an attached server" },
    Flag { name: "--tokens", value: true, help: "output tokens per request (default: 256)" },
    Flag { name: "--reps", value: true, help: "measured repetitions per workload and temperature (default: 5)" },
    Flag { name: "--temperatures", value: true, help: "comma-separated sampling temperatures (default: 1.0,0)" },
    Flag { name: "--serial", value: false, help: "use the same engine with drafts disabled" },
    Flag { name: "--context", value: true, help: "explicit prompt plus reply capacity" },
    Flag { name: "--kv-cache", value: true, help: "the managed server's attention cache format: bf16 (default) or fp8" },
    Flag { name: "--drafter", value: true, help: "a drafter checkpoint directory or cached repo ID for the managed server; auto (default) passes the family's own drafter when cached; none passes none" },
    Flag { name: "--download", value: false, help: "not supported natively; run tensorfold pull MODEL first" },
    Flag { name: "--timeout", value: true, help: "request timeout in seconds (default: 600)" },
    Flag { name: "--startup-timeout", value: true, help: "managed server startup timeout in seconds (default: 600, plus 6 per GB of weights past 20 GB, at most 3600)" },
    Flag { name: "--output", value: true, help: "receipt path (default: ~/.tensorfold/benchmarks/RUN_ID.json)" },
    Flag { name: "--publish", value: false, help: "refused for community-v2 until receiver support ships; save locally" },
    Flag { name: "--yes", value: false, help: "explicitly approve public upload without the interactive prompt" },
    Flag { name: "--upload-url", value: true, help: "benchmark API base URL (default: https://tensorfold.dev/api/benchmarks/v1)" },
    Flag { name: "--token-stdin", value: false, help: "for login, read a contributor token from stdin" },
    Flag { name: "--help", value: false, help: "show this help message and exit" },
];

/// Why parsing refused: usage exits 2, invalid exits 1.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParseError {
    Usage(String),
    Invalid(String),
}

impl ParseError {
    pub fn message(&self) -> &str {
        match self {
            ParseError::Usage(s) | ParseError::Invalid(s) => s,
        }
    }
}

fn usage(message: String) -> ParseError {
    ParseError::Usage(message)
}

fn invalid(message: &str) -> ParseError {
    ParseError::Invalid(message.to_string())
}

/// The flag a long option names, exactly or by a unique prefix as argparse allows.
///
/// Upstream: `benchmark_args.zig:73  fn find`.
fn find(name: &str) -> Result<Option<Flag>, ParseError> {
    let mut hits: Vec<&str> = Vec::new();
    let mut hit: Option<Flag> = None;
    for f in FLAGS {
        if f.name == name {
            return Ok(Some(f));
        }
        if f.name.starts_with(name) && name.len() > 2 {
            hits.push(f.name);
            hit = Some(f);
        }
    }
    if hits.len() > 1 {
        return Err(usage(format!(
            "ambiguous option: {name} could match {}",
            hits.join(", ")
        )));
    }
    Ok(hit)
}

/// argparse's pass, then the checks; ``Usage`` exits 2 with the usage line, ``Invalid`` exits 1.
///
/// Upstream: `benchmark_args.zig:88  pub fn parse`.
pub fn parse(argv: &[&str]) -> Result<Args, ParseError> {
    let mut out = Args::default();
    let mut positional: Vec<&str> = Vec::new();
    let mut temperatures = "1.0,0".to_string();
    let mut i = 0usize;
    while i < argv.len() {
        let token = argv[i];
        if token == "-h" {
            return Ok(Args {
                action: Action::Help,
                ..Args::default()
            });
        }
        if !token.starts_with("--") || token.len() == 2 {
            if positional.len() == 2 {
                return Err(usage(format!("unrecognized arguments: {token}")));
            }
            positional.push(token);
            i += 1;
            continue;
        }
        let eq = token.find('=');
        let name = &token[..eq.unwrap_or(token.len())];
        let Some(flag) = find(name)? else {
            return Err(usage(format!("unrecognized arguments: {token}")));
        };
        let name = flag.name;
        let mut value = "";
        if flag.value {
            if let Some(e) = eq {
                value = &token[e + 1..];
            } else {
                i += 1;
                if i >= argv.len() || argv[i].starts_with("--") {
                    return Err(usage(format!("argument {name}: expected one argument")));
                }
                value = argv[i];
            }
        } else if let Some(e) = eq {
            return Err(usage(format!(
                "argument {name}: ignored explicit argument '{}'",
                &token[e + 1..]
            )));
        }
        match name {
            "--help" => {
                return Ok(Args {
                    action: Action::Help,
                    ..Args::default()
                })
            }
            "--download" => {
                return Err(usage(
                    "--download is not supported natively; run tensorfold pull MODEL first".into(),
                ))
            }
            "--backend" => {
                out.backend = Backend::parse(value).ok_or_else(|| {
                    usage(format!(
                        "argument --backend: invalid choice: '{value}' (choose from auto, mlx, cuda, rocm)"
                    ))
                })?;
            }
            "--server" => out.server = Some(value.to_string()),
            "--model-id" => out.model_id = Some(value.to_string()),
            "--chat-only" => out.chat_only = true,
            "--tokens" => out.tokens = parse_int(name, value)?,
            "--reps" => out.reps = parse_int(name, value)?,
            "--temperatures" => temperatures = value.to_string(),
            "--serial" => out.serial = true,
            "--context" => out.context = Some(parse_int(name, value)?),
            "--kv-cache" => {
                if value != "bf16" && value != "fp8" {
                    return Err(usage(format!(
                        "argument --kv-cache: invalid choice: '{value}' (choose from bf16, fp8)"
                    )));
                }
                out.kv_cache = Some(value.to_string());
            }
            "--drafter" => out.drafter = value.to_string(),
            "--timeout" => out.timeout = parse_float(name, value)?,
            "--startup-timeout" => out.startup_timeout = Some(parse_float(name, value)?),
            "--output" => out.output = Some(value.to_string()),
            "--publish" => out.publish = true,
            "--yes" => out.yes = true,
            "--upload-url" => out.upload_url = value.to_string(),
            "--token-stdin" => out.token_stdin = true,
            _ => {}
        }
        i += 1;
    }
    if !positional.is_empty() {
        out.target = positional[0].to_string();
    }
    if positional.len() > 1 {
        out.file = Some(positional[1].to_string());
    }
    checks(&mut out, &temperatures)?;
    Ok(out)
}

/// Upstream: `benchmark_args.zig:147  fn int`.
fn parse_int(name: &str, v: &str) -> Result<i64, ParseError> {
    let text = py_int_text(v).ok_or_else(|| {
        usage(format!("argument {name}: invalid int value: '{v}'"))
    })?;
    Ok(match text.parse::<i64>() {
        Ok(n) => n,
        Err(_) => {
            if text.starts_with('-') {
                i64::MIN
            } else {
                i64::MAX
            }
        }
    })
}

/// Upstream: `benchmark_args.zig:152  fn float`.
fn parse_float(name: &str, v: &str) -> Result<f64, ParseError> {
    py_float(v).ok_or_else(|| usage(format!("argument {name}: invalid float value: '{v}'")))
}

/// The checks after parsing; the first that fails names the problem.
///
/// Upstream: `benchmark_args.zig:157  fn checks`.
fn checks(out: &mut Args, temperatures: &str) -> Result<(), ParseError> {
    if out.target.is_empty() {
        return Err(invalid(
            "Choose a model ID, or benchmark publish/inspect/login/logout/suites",
        ));
    }
    for act in [
        Action::Publish,
        Action::Inspect,
        Action::Login,
        Action::Logout,
        Action::Suites,
    ] {
        let name = match act {
            Action::Publish => "publish",
            Action::Inspect => "inspect",
            Action::Login => "login",
            Action::Logout => "logout",
            Action::Suites => "suites",
            _ => "",
        };
        if out.target == name {
            out.action = act;
        }
    }
    if out.chat_only && (out.action != Action::Run || out.server.is_none()) {
        return Err(invalid(
            "--chat-only applies only to a v2 run with --server; managed runs use the native family declaration",
        ));
    }
    if out.kv_cache.is_some() && out.server.is_some() {
        return Err(invalid(
            "--kv-cache applies only to a managed run; an attached server's cache format is its own",
        ));
    }
    if out.action == Action::Publish || out.action == Action::Inspect {
        if out.file.is_none() {
            return Err(invalid("This action needs a receipt JSON file"));
        }
        return Ok(());
    }
    if out.action != Action::Run {
        if out.file.is_some() {
            return Err(invalid("This action does not take a receipt file"));
        }
        return Ok(());
    }
    if out.file.is_some() || out.token_stdin {
        return Err(invalid("Unexpected benchmark argument"));
    }
    let mut temps: Vec<f64> = Vec::new();
    for item in temperatures.split(',') {
        match py_float(item) {
            Some(t) => temps.push(t),
            None => {
                return Err(invalid(
                    "Temperatures must be comma-separated finite numbers",
                ))
            }
        }
    }
    let mut distinct = true;
    for (i, x) in temps.iter().enumerate() {
        for y in &temps[..i] {
            if x == y {
                distinct = false;
            }
        }
    }
    if temps.is_empty() || temps.len() > 4 || !distinct {
        return Err(invalid("Choose one to four distinct temperatures"));
    }
    for x in &temps {
        if !x.is_finite() || *x < 0.0 || *x > 2.0 {
            return Err(invalid(
                "Temperatures must be finite numbers between 0 and 2",
            ));
        }
    }
    out.temperatures = temps;
    if !(2..=8192).contains(&out.tokens) || !(1..=20).contains(&out.reps) {
        return Err(invalid(
            "Tokens must be 2..8192 and repetitions 1..20",
        ));
    }
    if let Some(c) = out.context {
        if !(1..=10_000_000).contains(&c) {
            return Err(invalid("Context must be a positive token count"));
        }
    }
    for given in [Some(out.timeout), out.startup_timeout]
        .into_iter()
        .flatten()
    {
        if !given.is_finite() || given <= 0.0 {
            return Err(invalid("Timeouts must be finite positive seconds"));
        }
    }
    Ok(())
}

/// ``-h``: the usage line and one line per flag.
///
/// Upstream: `benchmark_args.zig:190  pub fn help`.
pub fn help() -> String {
    let mut out = format!(
        "{USAGE_LINE}\n\nRun and save community-v2 locally. V2 publication is disabled until receiver support ships.\nPublish accepts eligible legacy community-v1 receipts.\n\npositional arguments:\n  target  model ID or checkpoint directory, or publish/inspect/login/logout/suites\n  file    receipt JSON for publish or inspect\n\noptions:\n"
    );
    for f in FLAGS {
        out.push_str(&format!("  {:<18} {}\n", f.name, f.help));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `benchmark_args.zig:195  test "the checks run in a fixed
    /// order with fixed words; parse errors are usage errors"`.
    #[test]
    fn the_checks_run_in_a_fixed_order_with_fixed_words_parse_errors_are_usage_errors() {
        let invalid_cases: Vec<(Vec<&str>, &str)> = vec![
            (vec![], "Choose a model ID, or benchmark publish/inspect/login/logout/suites"),
            (vec!["inspect"], "This action needs a receipt JSON file"),
            (vec!["logout", "run.json"], "This action does not take a receipt file"),
            (vec!["example/model", "run.json"], "Unexpected benchmark argument"),
            (vec!["example/model", "--token-stdin"], "Unexpected benchmark argument"),
            (vec!["example/model", "--temperatures", "1,x"], "Temperatures must be comma-separated finite numbers"),
            (vec!["example/model", "--temperatures", "1,1.0"], "Choose one to four distinct temperatures"),
            (vec!["example/model", "--temperatures", "0,0.5,1,1.5,2"], "Choose one to four distinct temperatures"),
            (vec!["example/model", "--temperatures", "inf"], "Temperatures must be finite numbers between 0 and 2"),
            (vec!["example/model", "--temperatures", "-1"], "Temperatures must be finite numbers between 0 and 2"),
            (vec!["example/model", "--tokens", "1"], "Tokens must be 2..8192 and repetitions 1..20"),
            (vec!["example/model", "--reps", "21"], "Tokens must be 2..8192 and repetitions 1..20"),
            (vec!["example/model", "--context", "0"], "Context must be a positive token count"),
            (vec!["example/model", "--timeout", "nan"], "Timeouts must be finite positive seconds"),
            (vec!["example/model", "--startup-timeout", "0"], "Timeouts must be finite positive seconds"),
        ];
        for (argv, want) in &invalid_cases {
            let err = parse(argv).expect_err("invalid");
            assert!(matches!(err, ParseError::Invalid(_)), "{argv:?}: {err:?}");
            assert_eq!(err.message(), *want);
        }
        for argv in [
            vec!["m", "--backend", "metal"],
            vec!["m", "--tokens", "x"],
            vec!["m", "--timeout"],
            vec!["m", "--bogus"],
            vec!["m", "--download"],
            vec!["a", "b", "c"],
            vec!["m", "--t", "1"],
            vec!["m", "--serial=1"],
        ] {
            assert!(matches!(parse(&argv), Err(ParseError::Usage(_))), "{argv:?}");
        }
        let ok = parse(&[
            "example/model",
            "--temp=0",
            "--tokens",
            " 1_0 ",
            "--serial",
            "--server",
            "http://127.0.0.1:1",
        ])
        .expect("ok");
        assert!(ok.action == Action::Run && ok.tokens == 10 && ok.serial);
        assert_eq!(ok.temperatures, vec![0.0]);
        assert_eq!(parse(&["publish", "run.json", "--yes"]).unwrap().action, Action::Publish);
        assert_eq!(parse(&["suites", "-h"]).unwrap().action, Action::Help);
    }

    /// Upstream: `benchmark_args.zig:229  test "--backend takes rocm, and
    /// the usage line, help and invalid choice name it"`.
    #[test]
    fn backend_takes_rocm_and_the_usage_line_help_and_invalid_choice_name_it() {
        assert_eq!(parse(&["m", "--backend", "rocm"]).unwrap().backend, Backend::Rocm);
        let err = parse(&["m", "--backend", "hip"]).unwrap_err();
        assert_eq!(
            err.message(),
            "argument --backend: invalid choice: 'hip' (choose from auto, mlx, cuda, rocm)"
        );
        let out = help();
        assert!(out.contains("[--backend {auto,mlx,cuda,rocm}]"));
        assert!(out.contains("auto, mlx, cuda or rocm (default: auto"));
    }

    /// Upstream: `benchmark_args.zig:243  test "the --drafter help says how
    /// to name a drafter, that auto passes the family's cached one and none passes none"`.
    #[test]
    fn the_drafter_help_says_how_to_name_a_drafter() {
        let out = help();
        assert!(out.contains("--drafter          a drafter checkpoint directory or cached repo ID"));
        assert!(out.contains("auto (default) passes the family's own drafter when cached; none passes none"));
    }

    /// Upstream: `benchmark_args.zig:252  test "--kv-cache takes bf16 or
    /// fp8, and only a managed run takes it"`.
    #[test]
    fn kv_cache_takes_bf16_or_fp8_and_only_a_managed_run_takes_it() {
        assert_eq!(parse(&["m", "--kv-cache", "fp8"]).unwrap().kv_cache.as_deref(), Some("fp8"));
        assert!(parse(&["m"]).unwrap().kv_cache.is_none());
        let err = parse(&["m", "--kv-cache", "fp4"]).unwrap_err();
        assert_eq!(
            err.message(),
            "argument --kv-cache: invalid choice: 'fp4' (choose from bf16, fp8)"
        );
        let err = parse(&["m", "--server", "http://127.0.0.1:1", "--kv-cache", "fp8"]).unwrap_err();
        assert!(matches!(err, ParseError::Invalid(_)));
        assert_eq!(
            err.message(),
            "--kv-cache applies only to a managed run; an attached server's cache format is its own"
        );
        assert!(help().contains("[--kv-cache {bf16,fp8}]"));
    }
}
