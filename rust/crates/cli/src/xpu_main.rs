//! `tensorfold-xpu` on Linux with an Intel GPU: a model run on token ids,
//! serial decode; model_type picks the family.
//!
//! Port of the pure CLI surface of `zig/src/cli/xpu_main.zig` (293 lines):
//! usage, the refused CUDA flags, token parsing, options and family choice.

pub const USAGE: &str = "\
usage: tensorfold-xpu run MODEL --tokens ID,ID,... | --tokens-file PATH [--max-tokens N] [--no-drafts] [--ignore-eos] [--context N]
         [--device N] [--force ID,ID,...] [--logits] [--report PATH]
       tensorfold-xpu devices
  --force   teacher forcing: feed these ids after the prompt, one step per id (the end token never stops)
  --prefill ROWS  the prompt in windows of ROWS tokens (16 and up)
  --logits  print each step's five largest logits (\"step N pos P top5: id:logit ...\")
  Serial decode only: MTP drafts, sampling and the CUDA engine's graph and kernel options are not available here.
";

/// CUDA `run` options this engine cannot honour; naming one is an error, not
/// a no-op.
///
/// Upstream: `xpu_main.zig:23  const unsupported`.
pub const UNSUPPORTED: &[&str] = &[
    "--temperature",
    "--top-k",
    "--top-p",
    "--min-p",
    "--seed",
    "--kernels",
    "--dump",
    "--costs",
    "--segments",
    "--counts",
    "--repeat",
    "--profile",
    "--eager",
    "--solo",
];

/// Upstream: `xpu_main.zig:27  const Options`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Options {
    pub model: String,
    pub tokens: Vec<u32>,
    pub force: Option<Vec<u32>>,
    pub max_tokens: usize,
    pub context: usize,
    pub stop_eos: bool,
    pub logits: bool,
    pub device: Option<u32>,
    pub report: Option<String>,
    pub prefill: u32,
}

impl Options {
    #[must_use]
    pub fn new(model: &str) -> Options {
        Options {
            model: model.to_string(),
            tokens: Vec::new(),
            force: None,
            max_tokens: 256,
            context: 4096,
            stop_eos: true,
            logits: false,
            device: None,
            report: None,
            prefill: 0,
        }
    }
}

/// Upstream: `xpu_main.zig:39  const Parsed`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Parsed {
    Run(Options),
    Refuse(String),
}

/// Upstream: `xpu_main.zig:41  fn isUnsupported`.
#[must_use]
pub fn is_unsupported(arg: &str) -> bool {
    UNSUPPORTED.contains(&arg)
}

/// Upstream: `xpu_main.zig:46  fn parseIds`.
///
/// # Errors
/// A token that is not a whole u32.
pub fn parse_ids(text: &str) -> Result<Vec<u32>, String> {
    text.split([',', ' '])
        .filter(|t| !t.is_empty())
        .map(|t| t.parse::<u32>().map_err(|e| e.to_string()))
        .collect()
}

/// The ids in a file (comma or space separated), for prompts too long for a
/// command line.
///
/// Upstream: `xpu_main.zig:55  fn readIds`.
///
/// # Errors
/// The file's I/O or a malformed id.
pub fn read_ids(path: &str) -> Result<Vec<u32>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    parse_ids(text.trim_matches([' ', '\r', '\n']))
}

/// The options after `run MODEL`; an unsupported or unknown one comes back as
/// a refusal naming it.
///
/// Upstream: `xpu_main.zig:69  fn parse`.
///
/// # Errors
/// A malformed numeric value or token file.
pub fn parse(model: &str, rest: &[&str]) -> Result<Parsed, String> {
    let mut o = Options::new(model);
    let mut i = 0usize;
    while i < rest.len() {
        let a = rest[i];
        let takes = matches!(
            a,
            "--tokens"
                | "--tokens-file"
                | "--max-tokens"
                | "--context"
                | "--ctx"
                | "--device"
                | "--force"
                | "--report"
                | "--prefill"
        );
        if takes && i + 1 >= rest.len() {
            return Ok(Parsed::Refuse("missing value after the option".into()));
        }
        let value = if takes { rest[i + 1] } else { "" };
        if takes {
            i += 1;
        }
        match a {
            "--tokens" => o.tokens = parse_ids(value)?,
            "--tokens-file" => o.tokens = read_ids(value)?,
            "--force" => o.force = Some(parse_ids(value)?),
            "--max-tokens" => o.max_tokens = value.parse().map_err(|e: std::num::ParseIntError| e.to_string())?,
            "--context" | "--ctx" => o.context = value.parse().map_err(|e: std::num::ParseIntError| e.to_string())?,
            "--device" => o.device = Some(value.parse().map_err(|e: std::num::ParseIntError| e.to_string())?),
            "--report" => o.report = Some(value.to_string()),
            "--prefill" => o.prefill = value.parse().map_err(|e: std::num::ParseIntError| e.to_string())?,
            "--ignore-eos" => o.stop_eos = false,
            "--logits" => o.logits = true,
            "--no-drafts" => {}
            _ => return Ok(Parsed::Refuse(a.to_string())),
        }
        i += 1;
    }
    Ok(Parsed::Run(o))
}

/// The family a config.json's model_type names; any other type is refused.
///
/// Upstream: `xpu_main.zig:163  const Family` and `family`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    Nemotron,
}

/// Upstream: `xpu_main.zig:166  fn family`.
#[must_use]
pub fn family(model_type: &str) -> Option<Family> {
    if model_type == "nemotron_h" {
        Some(Family::Nemotron)
    } else {
        None
    }
}

/// One enumerated Intel GPU, as the host shell prints it.
///
/// Port-added (upstream `xpu_main.zig:208  fn devices` reads `xpu.context.Entry`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceInfo {
    pub index: usize,
    pub name: String,
    pub eus: u32,
    pub clock_mhz: u32,
    pub max_alloc_bytes: u64,
}

/// Formats one device line exactly as upstream `devices` prints it.
#[must_use]
pub fn device_line(d: &DeviceInfo) -> String {
    format!(
        "device {}: {} EUs={} clock={}MHz maxalloc={}MiB",
        d.index,
        d.name,
        d.eus,
        d.clock_mhz,
        d.max_alloc_bytes >> 20
    )
}

/// Lists devices without touching hardware; the real Linux XPU driver backs
/// this with `xpu.context.enumerate`.
///
/// Port-added (upstream `xpu_main.zig:208  fn devices`).
pub trait DeviceSource {
    /// # Errors
    /// Driver open/enumeration failure.
    fn enumerate(&mut self) -> Result<Vec<DeviceInfo>, String>;
}

/// Runs the `devices` subcommand against a device source.
///
/// # Errors
/// The writer's I/O error.
pub fn devices_with(
    source: &mut dyn DeviceSource,
    out: &mut dyn std::io::Write,
    err: &mut dyn std::io::Write,
) -> std::io::Result<u8> {
    match source.enumerate() {
        Ok(devices) => {
            for d in &devices {
                writeln!(out, "{}", device_line(d))?;
            }
            Ok(0)
        }
        Err(e) => {
            writeln!(err, "{e}")?;
            Ok(1)
        }
    }
}

/// The top-5 token/logit pair upstream prints for a step.
pub type Top5 = (u32, f64);

/// One decode request handed to the engine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GenerateRequest {
    pub tokens: Vec<u32>,
    pub count: usize,
    pub stop_eos: bool,
    pub force: Option<Vec<u32>>,
    pub top5: bool,
    pub prefill_rows: u32,
}

/// What an engine returns for one request.
#[derive(Clone, Debug, PartialEq)]
pub struct Generation {
    pub tokens: Vec<u32>,
    pub top5: Vec<Vec<Top5>>,
    pub lpf: Vec<[f64; 2]>,
    pub prefill_seconds: f64,
    pub decode_seconds: f64,
    pub rounds: u32,
    pub interrupted: bool,
}

/// The safe run loop's engine seam; the real Linux XPU driver backs this
/// with its Nemotron engine.
///
/// Port-added (upstream `xpu_main.zig:171  load` and `run`).
pub trait Engine {
    fn max_len(&self) -> usize;
    fn load_seconds(&self) -> f64;
    fn device_bytes(&self) -> u64;
    /// # Errors
    /// A generation or device failure.
    fn generate(&mut self, req: &GenerateRequest) -> Result<Generation, String>;
}

/// The room/count a request runs: forced ids cover `count`, else context
/// room limits it; at least one token is generated.
///
/// Upstream: `xpu_main.zig:238  fn run`'s `room` and `count`.
///
/// # Errors
/// An error string for an empty prompt.
pub fn run_plan(o: &Options, max_len: usize) -> Result<(usize, usize), String> {
    if o.tokens.is_empty() {
        return Err("run needs --tokens".into());
    }
    let room = if let Some(f) = &o.force {
        f.len()
    } else {
        max_len + 1 - (max_len + 1).min(o.tokens.len())
    };
    let count = o.max_tokens.min(room).max(1);
    Ok((room, count))
}

/// The full SHA-256 hex digest over the JSON token list (`ids_json.write`).
#[must_use]
pub fn token_sha256(tokens: &[u32]) -> String {
    use sha2::Digest as _;
    let text = tensorfold_core::ids_json::write(tokens);
    let digest = sha2::Sha256::digest(text.as_bytes());
    let mut out = String::with_capacity(64);
    for b in digest {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

/// The 12-hex-character token digest upstream prints.
#[must_use]
pub fn token_sha12(tokens: &[u32]) -> String {
    token_sha256(tokens)[..12].to_string()
}

/// Runs one loaded engine and prints/writes the same lines and report as
/// upstream `xpu_main.zig:238  fn run`; returns 130 when interrupted.
///
/// # Errors
/// The writers' or report file's I/O error.
pub fn run_with(
    engine: &mut dyn Engine,
    o: &Options,
    out: &mut dyn std::io::Write,
    err: &mut dyn std::io::Write,
) -> std::io::Result<u8> {
    let (_, count) = match run_plan(o, engine.max_len()) {
        Ok(v) => v,
        Err(problem) => {
            writeln!(err, "{problem}\n{USAGE}")?;
            return Ok(2);
        }
    };
    writeln!(
        out,
        "loaded in {:.1} s, device memory {:.2} GB",
        engine.load_seconds(),
        engine.device_bytes() as f64 / 1e9
    )?;
    let req = GenerateRequest {
        tokens: o.tokens.clone(),
        count,
        stop_eos: o.stop_eos,
        force: o.force.clone(),
        top5: o.logits,
        prefill_rows: o.prefill,
    };
    let res = match engine.generate(&req) {
        Ok(r) => r,
        Err(e) => {
            if e == "Interrupted" {
                writeln!(
                    err,
                    "interrupted: the queue was drained, device memory is freed on exit"
                )?;
                return Ok(130);
            }
            writeln!(err, "{e}")?;
            return Ok(1);
        }
    };
    for (i, top) in res.top5.iter().enumerate() {
        write!(
            out,
            "step {i} pos {} top5:",
            o.tokens.len().saturating_sub(1) + i
        )?;
        for (id, v) in top {
            write!(out, " {id}:{v:.4}")?;
        }
        writeln!(out)?;
        if let Some(f) = &o.force {
            if let Some(lpf) = res.lpf.get(i) {
                if let Some(forced) = f.get(i) {
                    writeln!(
                        out,
                        "step {i} lpf {forced} {:.5} {:.5}",
                        lpf[0], lpf[1]
                    )?;
                }
            }
        }
    }
    if res.interrupted {
        writeln!(
            out,
            "interrupted: stopped after {} tokens, device work finished",
            res.tokens.len()
        )?;
    }
    write!(out, "generated ids:")?;
    for t in &res.tokens {
        write!(out, " {t}")?;
    }
    writeln!(out)?;
    let full_hex = token_sha256(&res.tokens);
    let hex = &full_hex[..12];
    let steps = res.tokens.len().saturating_sub(1).max(1);
    let ms = res.decode_seconds * 1e3 / steps as f64;
    let tps = if ms > 0.0 { 1e3 / ms } else { 0.0 };
    writeln!(
        out,
        "tokens {} sha {hex} prefill {:.4}s decode {:.4}s {:.3} ms/token ({:.1} tokens/s) rounds {} accepted 0",
        res.tokens.len(),
        res.prefill_seconds,
        res.decode_seconds,
        ms,
        tps,
        res.rounds
    )?;
    if let Some(path) = &o.report {
        let value = serde_json::json!({
            "engine": "zig-xpu",
            "prompt_tokens": o.tokens,
            "tokens": res.tokens,
            "token_sha256": full_hex,
            "prefill_seconds": res.prefill_seconds,
            "decode_seconds": res.decode_seconds,
            "ms_per_token": ms,
            "rounds": res.rounds,
            "accepted_drafts": 0,
            "drafted": 0,
            "drafts": false,
            "forced": o.force.is_some(),
            "load_seconds": engine.load_seconds(),
            "max_len": engine.max_len(),
            "device_bytes": engine.device_bytes(),
        });
        std::fs::write(path, serde_json::to_string(&value).unwrap_or_default())?;
    }
    Ok(if res.interrupted { 130 } else { 0 })
}

/// The host CLI shell for `tensorfold-xpu` (upstream `xpu_main.zig:104
/// main`): usage, the refused CUDA flags, `devices` without hardware, and the
/// clear refusal for a run that needs the Intel GPU engine (port-added seam;
/// the real driver open lives with the XPU runtime).
///
/// # Errors
/// The writers' I/O error.
pub fn host_command(
    args: &[&str],
    out: &mut dyn std::io::Write,
    err: &mut dyn std::io::Write,
) -> std::io::Result<u8> {
    if args.is_empty() {
        err.write_all(USAGE.as_bytes())?;
        return Ok(2);
    }
    if args[0] == "devices" {
        writeln!(
            err,
            "tensorfold-xpu: the Intel GPU device scan is not available in this build"
        )?;
        return Ok(1);
    }
    if args[0] != "run" || args.len() < 2 {
        err.write_all(USAGE.as_bytes())?;
        return Ok(2);
    }
    let _ = out;
    let parsed = match parse(args[1], &args[2..]) {
        Ok(p) => p,
        Err(e) => {
            writeln!(err, "unknown option or bad usage: {e}\n{USAGE}")?;
            return Ok(2);
        }
    };
    let o = match parsed {
        Parsed::Run(o) => o,
        Parsed::Refuse(what) => {
            if is_unsupported(&what) {
                writeln!(
                    err,
                    "{what} is not available on the Intel GPU engine (serial greedy decode only)\n{USAGE}"
                )?;
            } else {
                writeln!(err, "unknown option or bad usage: {what}\n{USAGE}")?;
            }
            return Ok(2);
        }
    };
    if o.tokens.is_empty() {
        writeln!(err, "run needs --tokens\n{USAGE}")?;
        return Ok(2);
    }
    writeln!(
        err,
        "tensorfold-xpu: the Intel GPU engine is not available in this build"
    )?;
    Ok(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `xpu_main.zig:268  test "the CUDA run options this engine cannot honour are refused by name"`.
    #[test]
    fn the_cuda_run_options_this_engine_cannot_honour_are_refused_by_name() {
        for u in UNSUPPORTED {
            let p = parse("m", &["--tokens", "1,2", u]).unwrap();
            assert_eq!(p, Parsed::Refuse((*u).to_string()));
        }
        let p = parse("m", &["--bogus"]).unwrap();
        assert_eq!(p, Parsed::Refuse("--bogus".into()));
    }

    /// Upstream: `xpu_main.zig:278  test "model types pick a family, others are refused"`.
    #[test]
    fn model_types_pick_a_family_others_are_refused() {
        assert_eq!(family("nemotron_h"), Some(Family::Nemotron));
        assert_eq!(family("llama"), None);
        assert_eq!(family(""), None);
    }

    /// Upstream: `xpu_main.zig:283  test "run options parse"`.
    #[test]
    fn run_options_parse() {
        let p = parse(
            "m",
            &[
                "--tokens",
                "1, 2,3",
                "--max-tokens",
                "5",
                "--no-drafts",
                "--ignore-eos",
                "--force",
                "7,8",
                "--device",
                "1",
                "--logits",
            ],
        )
        .unwrap();
        let Parsed::Run(run) = p else { panic!("expected run") };
        assert_eq!(run.tokens, [1, 2, 3]);
        assert_eq!(run.force.as_deref(), Some(&[7, 8][..]));
        assert_eq!(run.max_tokens, 5);
        assert!(!run.stop_eos && run.logits);
        assert_eq!(run.device, Some(1));
    }

    struct FakeSource(Vec<DeviceInfo>);
    impl DeviceSource for FakeSource {
        fn enumerate(&mut self) -> Result<Vec<DeviceInfo>, String> {
            Ok(self.0.clone())
        }
    }

    /// Port-added: the device-listing host shell prints upstream's line format.
    #[test]
    fn device_host_shell_formats_enumerated_devices() {
        let mut source = FakeSource(vec![DeviceInfo {
            index: 0,
            name: "Intel(R) Arc(TM) B580".into(),
            eus: 384,
            clock_mhz: 2850,
            max_alloc_bytes: 4 << 30,
        }]);
        let mut out = Vec::new();
        let mut err = Vec::new();
        assert_eq!(devices_with(&mut source, &mut out, &mut err).unwrap(), 0);
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "device 0: Intel(R) Arc(TM) B580 EUs=384 clock=2850MHz maxalloc=4096MiB\n"
        );
        let mut bad = FakeSource(vec![]);
        struct Failing;
        impl DeviceSource for Failing {
            fn enumerate(&mut self) -> Result<Vec<DeviceInfo>, String> {
                Err("no XPU device".into())
            }
        }
        let mut out = Vec::new();
        let mut err = Vec::new();
        assert_eq!(devices_with(&mut Failing, &mut out, &mut err).unwrap(), 1);
        assert!(String::from_utf8(err).unwrap().contains("no XPU device"));
        let _ = devices_with(&mut bad, &mut Vec::new(), &mut Vec::new()).unwrap();
    }

    struct FakeEngine {
        result: Result<Generation, String>,
        requests: Vec<GenerateRequest>,
        max_len: usize,
    }

    impl Engine for FakeEngine {
        fn max_len(&self) -> usize {
            self.max_len
        }
        fn load_seconds(&self) -> f64 {
            1.25
        }
        fn device_bytes(&self) -> u64 {
            2 << 30
        }
        fn generate(&mut self, req: &GenerateRequest) -> Result<Generation, String> {
            self.requests.push(req.clone());
            self.result.clone()
        }
    }

    fn sample_generation() -> Generation {
        Generation {
            tokens: vec![4, 5, 6],
            top5: vec![vec![(6, 1.5), (5, 0.5)]],
            lpf: vec![[0.25, 0.75]],
            prefill_seconds: 0.1,
            decode_seconds: 0.2,
            rounds: 3,
            interrupted: false,
        }
    }

    /// Port-added: the engine loop formats top-5/lpf/generated ids/summary and
    /// writes the report JSON without hardware.
    #[test]
    fn engine_loop_formats_output_and_writes_report() {
        let dir = std::env::temp_dir().join(format!("tf-xpu-main-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let report = dir.join("report.json");
        let mut engine = FakeEngine {
            result: Ok(sample_generation()),
            requests: Vec::new(),
            max_len: 4096,
        };
        let o = Options {
            model: "m".into(),
            tokens: vec![1, 2],
            force: Some(vec![5]),
            max_tokens: 8,
            context: 4096,
            stop_eos: true,
            logits: true,
            device: None,
            report: Some(report.to_string_lossy().into_owned()),
            prefill: 0,
        };
        let mut out = Vec::new();
        let mut err = Vec::new();
        assert_eq!(run_with(&mut engine, &o, &mut out, &mut err).unwrap(), 0);
        let text = String::from_utf8(out).unwrap();
        for want in [
            "loaded in 1.2 s, device memory 2.15 GB",
            "step 0 pos 1 top5: 6:1.5000 5:0.5000",
            "step 0 lpf 5 0.25000 0.75000",
            "generated ids: 4 5 6",
            "rounds 3 accepted 0",
        ] {
            assert!(text.contains(want), "missing {want:?} in:\n{text}");
        }
        let req = &engine.requests[0];
        assert_eq!(req.count, 1, "forced length bounds count");
        assert_eq!(req.force.as_deref(), Some(&[5][..]));
        let json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&report).unwrap()).unwrap();
        assert_eq!(json["engine"], "zig-xpu");
        assert_eq!(json["max_len"], 4096);
        assert_eq!(json["token_sha256"].as_str().unwrap().len(), 64);
        assert_eq!(json["rounds"], 3);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Port-added: the host shell answers usage, refused CUDA flags by name,
    /// `devices` unavailable, and a valid run with the engine-missing refusal.
    #[test]
    fn host_shell_reports_usage_refusals_and_the_missing_engine() {
        let mut out = Vec::new();
        let mut err = Vec::new();
        assert_eq!(host_command(&[], &mut out, &mut err).unwrap(), 2);
        assert!(String::from_utf8_lossy(&err).contains("usage: tensorfold-xpu"));
        err.clear();
        assert_eq!(
            host_command(&["run", "m", "--tokens", "1,2", "--temperature", "0.7"], &mut out, &mut err)
                .unwrap(),
            2
        );
        assert!(String::from_utf8_lossy(&err)
            .contains("--temperature is not available on the Intel GPU engine"));
        err.clear();
        assert_eq!(
            host_command(&["run", "m", "--tokens", "1,2", "--eager"], &mut out, &mut err).unwrap(),
            2
        );
        assert!(String::from_utf8_lossy(&err)
            .contains("--eager is not available on the Intel GPU engine"));
        err.clear();
        assert_eq!(
            host_command(&["run", "m", "--tokens", "1,2"], &mut out, &mut err).unwrap(),
            1
        );
        assert!(String::from_utf8_lossy(&err).contains("not available in this build"));
        err.clear();
        assert_eq!(
            host_command(&["run", "m", "--tokens", "1,2", "--bogus"], &mut out, &mut err).unwrap(),
            2
        );
        assert!(String::from_utf8_lossy(&err).contains("unknown option or bad usage: --bogus"));
        err.clear();
        assert_eq!(host_command(&["devices"], &mut out, &mut err).unwrap(), 1);
        assert!(String::from_utf8_lossy(&err).contains("device scan"));
    }

    /// Port-added: plan arithmetic and interruption exit status match upstream.
    #[test]
    fn run_plan_and_interruption_follow_upstream() {
        let mut o = Options::new("m");
        assert!(run_plan(&o, 10).is_err());
        o.tokens = vec![1, 2, 3];
        o.max_tokens = 4;
        assert_eq!(run_plan(&o, 10), Ok((8, 4)));
        o.max_tokens = 100;
        assert_eq!(run_plan(&o, 10), Ok((8, 8)));
        o.force = Some(vec![7, 8]);
        assert_eq!(run_plan(&o, 10), Ok((2, 2)));
        let mut engine = FakeEngine {
            result: Ok(Generation {
                interrupted: true,
                ..sample_generation()
            }),
            requests: Vec::new(),
            max_len: 10,
        };
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = run_with(&mut engine, &o, &mut out, &mut err).unwrap();
        assert_eq!(code, 130);
        assert!(String::from_utf8(out).unwrap().contains("device work finished"));
        let mut engine = FakeEngine {
            result: Err("Interrupted".into()),
            requests: Vec::new(),
            max_len: 10,
        };
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = run_with(&mut engine, &o, &mut out, &mut err).unwrap();
        assert_eq!(code, 130);
        assert!(String::from_utf8(err)
            .unwrap()
            .contains("queue was drained"));
    }
}
