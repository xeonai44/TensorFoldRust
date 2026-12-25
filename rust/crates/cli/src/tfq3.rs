//! `tensorfold tfq3 MODEL`: pull or resolve any Safetensors checkpoint and
//! quantize to TFQ3.
//!
//! Port of `zig/src/cli/tfq3.zig` (546 lines) and `tfq3_cli_inspect.zig`
//! (55 lines). Allocators/io handles are Rust's std; the hook surface is a
//! [`Host`] trait so tests inject pull, converter lookup and spawn effects.

use crate::hub;
use crate::pull_auth::EnvMap;
use crate::tfq3_cli_output as output_guard;
use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};

/// Upstream: `tfq3.zig:10  pub const install_cmd`.
pub const INSTALL_CMD: &str = "see https://github.com/ashhart/TFQ#installation (install a pinned release and verify its published checksum)";

/// Upstream: `tfq3.zig:12  pub const usage`.
pub const USAGE: &str = "\
usage: tensorfold tfq3 MODEL [--out DIR] [--profile 4b|3.5b|3b] [--bits 3|4|5]
                             [--target-gib GB] [--fit auto|GB] [--residual auto|bf16|q8]
                             [--head-bits 0|4|5] [--ple-bits 3|4] [--trace FILE]
                             [--nonmoe-model DIR] [--family auto|qwen27|flashnext|glm|generic]
                             [--quantize-vision] [--quantize-drafter] [--quantize-embed]
                             [--native] [--converter PATH] [--skip-existing] [--no-pull] [--dry-run]
       tensorfold tfq3 inspect [-v] DIR
       tensorfold tfq3 doctor [--converter PATH]
";

/// Upstream: `tfq3.zig:24  pub const Family`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    Qwen27,
    Flashnext,
    Glm,
    Generic,
}

impl Family {
    /// Upstream: `tfq3.zig:29  pub fn name`.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Family::Qwen27 => "qwen27",
            Family::Flashnext => "flashnext",
            Family::Glm => "glm",
            Family::Generic => "generic",
        }
    }

    /// Upstream: `tfq3.zig:38  pub fn parse`.
    #[must_use]
    pub fn parse(text: &str) -> Option<Family> {
        match text {
            "qwen27" => Some(Family::Qwen27),
            "flashnext" => Some(Family::Flashnext),
            "glm" => Some(Family::Glm),
            "generic" => Some(Family::Generic),
            _ => None,
        }
    }

    /// Upstream: `tfq3.zig:47  pub fn fromModelType`.
    #[must_use]
    pub fn from_model_type(model_type: &str) -> Option<Family> {
        if model_type == "qwen3_5" || model_type == "qwen3_5_text" {
            Some(Family::Qwen27)
        } else if model_type == "qwen4_exp" {
            Some(Family::Flashnext)
        } else if model_type == "glm5_next" {
            Some(Family::Glm)
        } else {
            None
        }
    }
}

/// Upstream: `tfq3.zig:58  pub const Residual`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Residual {
    Auto,
    Bf16,
    Q8,
}

impl Residual {
    /// Upstream: `tfq3.zig:64  pub fn name`.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Residual::Auto => "auto",
            Residual::Bf16 => "bf16",
            Residual::Q8 => "q8",
        }
    }
}

/// Upstream: `tfq3.zig:73  pub const Mode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Help,
    Convert,
    Inspect,
    Doctor,
}

/// Upstream: `tfq3.zig:75  pub const Options`.
#[derive(Clone, Debug, PartialEq)]
pub struct Options {
    pub mode: Mode,
    pub model: String,
    pub out_dir: Option<String>,
    pub family: Option<Family>,
    pub profile: String,
    pub bits: Option<String>,
    pub target_gib: Option<String>,
    pub fit: Option<String>,
    pub residual: Residual,
    pub residual_set: bool,
    pub head_bits: String,
    pub ple_bits: String,
    pub ple_bits_set: bool,
    pub trace: Option<String>,
    pub nonmoe_model: Option<String>,
    pub converter: Option<String>,
    pub quantize_vision: bool,
    pub quantize_drafter: bool,
    pub quantize_embed: bool,
    pub native: bool,
    pub skip_existing: bool,
    pub no_pull: bool,
    pub dry_run: bool,
    pub verbose: bool,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            mode: Mode::Convert,
            model: String::new(),
            out_dir: None,
            family: None,
            profile: "4b".into(),
            bits: None,
            target_gib: None,
            fit: None,
            residual: Residual::Auto,
            residual_set: false,
            head_bits: "4".into(),
            ple_bits: "3".into(),
            ple_bits_set: false,
            trace: None,
            nonmoe_model: None,
            converter: None,
            quantize_vision: false,
            quantize_drafter: false,
            quantize_embed: false,
            native: false,
            skip_existing: false,
            no_pull: false,
            dry_run: false,
            verbose: false,
        }
    }
}

impl Options {
    /// Upstream: `tfq3.zig:109  pub fn wantsGeneric`.
    #[must_use]
    pub fn wants_generic(&self) -> bool {
        self.bits.is_some()
            || self.target_gib.is_some()
            || self.fit.is_some()
            || self.quantize_vision
            || self.quantize_drafter
            || self.quantize_embed
    }
}

/// What the command touches: writers, environment/cache override and effects.
pub struct Context<'a> {
    pub out: &'a mut dyn Write,
    pub err: &'a mut dyn Write,
    pub env: Option<&'a EnvMap>,
    pub cache_override: Option<&'a str>,
    pub host: &'a mut dyn Host,
}

/// The effects `tfq3` invokes: pull, converter discovery and spawning.
pub trait Host {
    fn pull(
        &mut self,
        env: Option<&EnvMap>,
        cache_override: Option<&str>,
        out: &mut dyn Write,
        err: &mut dyn Write,
        spec: &str,
    ) -> i32;
    fn find_converter(&mut self, env: Option<&EnvMap>, explicit: Option<&str>)
        -> Option<String>;
    /// Spawns the external converter; `env` is the explicit environment map
    /// when the caller provided one (the child gets exactly that map).
    fn spawn(&mut self, env: Option<&EnvMap>, argv: &[String]) -> i32;
}

/// The production host: pull into the Hugging Face cache, find `tfq3` on
/// PATH or beside this executable, and spawn it.
pub struct RealHost;

impl Host for RealHost {
    fn pull(
        &mut self,
        env: Option<&EnvMap>,
        cache_override: Option<&str>,
        out: &mut dyn Write,
        _err: &mut dyn Write,
        spec: &str,
    ) -> i32 {
        crate::pull::run_with(out, env, cache_override, spec) as i32
    }

    fn find_converter(
        &mut self,
        env: Option<&EnvMap>,
        explicit: Option<&str>,
    ) -> Option<String> {
        if let Some(p) = explicit {
            let full = expand_home_opt(env, p);
            if Path::new(&full).is_absolute() || full.contains(['/', '\\']) {
                return is_file(&full).then_some(full);
            }
            return find_on_path(env, &full);
        }
        let exe_name = if cfg!(target_os = "windows") {
            "tfq3.exe"
        } else {
            "tfq3"
        };
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                let beside = dir.join(exe_name).to_string_lossy().into_owned();
                if is_file(&beside) {
                    return Some(beside);
                }
            }
        }
        if let Some(home) = home_dir(env) {
            let local = Path::new(&home).join(".local/bin").join(exe_name);
            let s = local.to_string_lossy().into_owned();
            if is_file(&s) {
                return Some(s);
            }
        }
        if cfg!(not(target_os = "windows")) {
            for cand in ["/opt/homebrew/bin/tfq3", "/usr/local/bin/tfq3"] {
                if is_file(cand) {
                    return Some(cand.to_string());
                }
            }
        }
        find_on_path(env, exe_name)
    }

    fn spawn(&mut self, env: Option<&EnvMap>, argv: &[String]) -> i32 {
        let Some(mut cmd) = command_for_spawn(argv, env) else {
            return 1;
        };
        match cmd.status() {
            Ok(status) => status_code(status.code(), exit_signal(&status)),
            Err(e) => {
                let _ = writeln!(std::io::stderr(), "tensorfold tfq3: {e}");
                1
            }
        }
    }
}

/// The command for an external converter: when `env` is present the child
/// gets exactly that map (cleared first), as Zig's `environ_map = ctx.env`.
/// Upstream: `tfq3.zig  defaultSpawn` (port-added host-testable helper).
fn command_for_spawn(argv: &[String], env: Option<&EnvMap>) -> Option<std::process::Command> {
    let (program, rest) = argv.split_first()?;
    let mut cmd = std::process::Command::new(program);
    cmd.args(rest);
    if let Some(map) = env {
        cmd.env_clear();
        for (k, v) in map {
            cmd.env(k, v);
        }
    }
    Some(cmd)
}

fn exit_signal(status: &std::process::ExitStatus) -> Option<i32> {
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        status.signal()
    }
    #[cfg(not(unix))]
    {
        let _ = status;
        None
    }
}

/// Upstream: `tfq3.zig  defaultSpawn`'s exit mapping: code capped at 255,
/// a signalled child 128 + signal (capped at 127), else 1.
#[must_use]
pub fn status_code(code: Option<i32>, signal: Option<i32>) -> i32 {
    match code {
        Some(c) => c.min(255),
        None => match signal {
            Some(sig) => 128 + sig.min(127),
            None => 1,
        },
    }
}

fn is_file(path: &str) -> bool {
    std::fs::metadata(path).map(|m| m.is_file()).unwrap_or(false)
}

fn find_on_path(env: Option<&EnvMap>, exe_name: &str) -> Option<String> {
    let path_env = env_value(env, "PATH")?;
    for dir in path_env.split(':') {
        if dir.is_empty() {
            continue;
        }
        let cand = Path::new(dir).join(exe_name);
        let s = cand.to_string_lossy().into_owned();
        if is_file(&s) {
            return Some(s);
        }
    }
    None
}

fn env_value<'a>(env: Option<&'a EnvMap>, name: &str) -> Option<&'a str> {
    env.and_then(|e| e.get(name).map(String::as_str))
}

fn home_dir(env: Option<&EnvMap>) -> Option<String> {
    env_value(env, "HOME")
        .or_else(|| env_value(env, "USERPROFILE"))
        .map(str::to_string)
        .or_else(|| std::env::var("HOME").ok())
}

/// Parses argv after `tfq3`; returns null on usage errors.
///
/// Upstream: `tfq3.zig:139  pub fn parseArgs`.
#[must_use]
pub fn parse_args(args: &[&str]) -> Option<Options> {
    if args.is_empty() {
        return None;
    }
    if matches!(args[0], "--help" | "-h" | "help") {
        return Some(Options {
            mode: Mode::Help,
            ..Options::default()
        });
    }
    if args[0] == "doctor" {
        let mut o = Options {
            mode: Mode::Doctor,
            ..Options::default()
        };
        let mut i = 1usize;
        while i < args.len() {
            if args[i] == "--converter" {
                if i + 1 >= args.len() {
                    return None;
                }
                i += 1;
                o.converter = Some(args[i].to_string());
            } else {
                return None;
            }
            i += 1;
        }
        return Some(o);
    }
    if args[0] == "inspect" {
        let mut o = Options {
            mode: Mode::Inspect,
            ..Options::default()
        };
        let mut i = 1usize;
        while i < args.len() {
            if args[i] == "-v" || args[i] == "--verbose" {
                o.verbose = true;
            } else if args[i] == "--converter" {
                if i + 1 >= args.len() {
                    return None;
                }
                i += 1;
                o.converter = Some(args[i].to_string());
            } else if args[i].starts_with('-') || !o.model.is_empty() {
                return None;
            } else {
                o.model = args[i].to_string();
            }
            i += 1;
        }
        return (!o.model.is_empty()).then_some(o);
    }
    let mut o = Options::default();
    let mut i = usize::from(args[0] == "convert");
    while i < args.len() {
        let arg = args[i];
        if arg == "--help" || arg == "-h" {
            return Some(Options {
                mode: Mode::Help,
                ..Options::default()
            });
        }
        let needs_value = matches!(
            arg,
            "--out"
                | "-o"
                | "--family"
                | "--profile"
                | "--bits"
                | "--target-gib"
                | "--fit"
                | "--residual"
                | "--head-bits"
                | "--ple-bits"
                | "--trace"
                | "--nonmoe-model"
                | "--converter"
        );
        if needs_value {
            if i + 1 >= args.len() {
                return None;
            }
            i += 1;
            let v = args[i];
            match arg {
                "--out" | "-o" => o.out_dir = Some(v.to_string()),
                "--family" => {
                    o.family = if v == "auto" {
                        None
                    } else {
                        Some(Family::parse(v)?)
                    };
                }
                "--profile" => {
                    if !valid_choice(v, &["4b", "3.5b", "3b"]) {
                        return None;
                    }
                    o.profile = v.to_string();
                }
                "--bits" => {
                    if !valid_choice(v, &["3", "4", "5"]) {
                        return None;
                    }
                    o.bits = Some(v.to_string());
                }
                "--target-gib" => {
                    parse_pos_f64(v)?;
                    o.target_gib = Some(v.to_string());
                }
                "--fit" => {
                    if v != "auto" && parse_pos_f64(v).is_none() {
                        return None;
                    }
                    o.fit = Some(v.to_string());
                }
                "--residual" => {
                    o.residual = match v {
                        "auto" => Residual::Auto,
                        "bf16" => Residual::Bf16,
                        "q8" => Residual::Q8,
                        _ => return None,
                    };
                    o.residual_set = true;
                }
                "--head-bits" => {
                    if !valid_choice(v, &["0", "4", "5"]) {
                        return None;
                    }
                    o.head_bits = v.to_string();
                }
                "--ple-bits" => {
                    if !valid_choice(v, &["3", "4"]) {
                        return None;
                    }
                    o.ple_bits = v.to_string();
                    o.ple_bits_set = true;
                }
                "--trace" => o.trace = Some(v.to_string()),
                "--nonmoe-model" => o.nonmoe_model = Some(v.to_string()),
                "--converter" => o.converter = Some(v.to_string()),
                _ => unreachable!(),
            }
        } else if arg == "--quantize-vision" {
            o.quantize_vision = true;
        } else if arg == "--quantize-drafter" {
            o.quantize_drafter = true;
        } else if arg == "--quantize-embed" {
            o.quantize_embed = true;
        } else if arg == "--native" {
            o.native = true;
        } else if arg == "--skip-existing" {
            o.skip_existing = true;
        } else if arg == "--no-pull" || arg == "--no-download" {
            o.no_pull = true;
        } else if arg == "--dry-run" {
            o.dry_run = true;
        } else if arg.starts_with('-') || !o.model.is_empty() {
            return None;
        } else {
            o.model = arg.to_string();
        }
        i += 1;
    }
    (!o.model.is_empty()).then_some(o)
}

fn valid_choice(val: &str, choices: &[&str]) -> bool {
    choices.contains(&val)
}

fn parse_pos_f64(s: &str) -> Option<f64> {
    let v: f64 = s.parse().ok()?;
    let max_gib = f64::from(u32::MAX) * 4096.0; // u64::MAX / GiB, kept finite
    if !v.is_finite() || v <= 0.0 || v >= max_gib {
        None
    } else {
        Some(v)
    }
}

/// Upstream: `tfq3.zig:232  pub fn run`.
///
/// # Errors
/// The writers' I/O error.
pub fn run(
    out: &mut dyn Write,
    err: &mut dyn Write,
    env: Option<&EnvMap>,
    args: &[&str],
) -> std::io::Result<u8> {
    let mut host = RealHost;
    let mut ctx = Context {
        out,
        err,
        env,
        cache_override: None,
        host: &mut host,
    };
    run_with(&mut ctx, args)
}

/// Upstream: `tfq3.zig:238  pub fn runWith`.
///
/// # Errors
/// The writers' I/O error.
pub fn run_with(ctx: &mut Context<'_>, args: &[&str]) -> std::io::Result<u8> {
    let Some(o) = parse_args(args) else {
        ctx.err.write_all(USAGE.as_bytes())?;
        return Ok(2);
    };
    match o.mode {
        Mode::Help => {
            ctx.out.write_all(USAGE.as_bytes())?;
            Ok(0)
        }
        Mode::Doctor => run_doctor(ctx, &o),
        Mode::Inspect => run_inspect(ctx, &o),
        Mode::Convert => run_convert(ctx, &o),
    }
}

fn run_doctor(ctx: &mut Context<'_>, o: &Options) -> std::io::Result<u8> {
    let conv = ctx.host.find_converter(ctx.env, o.converter.as_deref());
    if let Some(c) = conv {
        ctx.out.flush()?;
        return Ok(ctx.host.spawn(ctx.env, &[c, "doctor".to_string()]) as u8);
    }
    if o.converter.is_some() {
        missing_converter(ctx.err, o.converter.as_deref(), None)?;
        return Ok(1);
    }
    ctx.out.write_all(
        b"native Zig TFQ3 encoder: unavailable (its dense layout has no production loader)\n",
    )?;
    writeln!(
        ctx.out,
        "GPU converter (tfq3):    not installed; for ~10x faster Metal/CUDA conversion:\n  {INSTALL_CMD}"
    )?;
    Ok(0)
}

fn run_inspect(ctx: &mut Context<'_>, o: &Options) -> std::io::Result<u8> {
    let dir = expand_home(ctx.env, &o.model);
    if !Path::new(&dir).is_dir() {
        writeln!(ctx.err, "tensorfold tfq3: {dir} is not a directory")?;
        return Ok(1);
    }
    if let Some(conv) = ctx.host.find_converter(ctx.env, o.converter.as_deref()) {
        ctx.out.flush()?;
        let mut argv = vec![conv, "inspect".into()];
        if o.verbose {
            argv.push("-v".into());
        }
        argv.push(dir);
        return Ok(ctx.host.spawn(ctx.env, &argv) as u8);
    }
    if o.converter.is_some() {
        missing_converter(ctx.err, o.converter.as_deref(), None)?;
        return Ok(1);
    }
    inspect_native(ctx.out, ctx.err, &dir)
}

fn run_convert(ctx: &mut Context<'_>, o: &Options) -> std::io::Result<u8> {
    let conv = if o.native {
        None
    } else {
        ctx.host.find_converter(ctx.env, o.converter.as_deref())
    };
    let use_native = o.native || (conv.is_none() && o.converter.is_none());
    let expanded = expand_home(ctx.env, &o.model);
    let src_dir;
    let mut from_repo = false;
    let mut needs_pull = false;
    if Path::new(&expanded).is_dir() {
        src_dir = expanded.clone();
    } else if let Some(spec) = split_repo_spec(&o.model) {
        from_repo = true;
        let root = cache_dir(ctx.env, ctx.cache_override);
        if let Some(snap) =
            cached_snapshot_rev(&root, &spec.repo, spec.rev.as_deref())
        {
            src_dir = snap.to_string_lossy().into_owned();
        } else if o.no_pull {
            writeln!(
                ctx.err,
                "tensorfold tfq3: {} is not in the Hugging Face cache; run: tensorfold pull {}",
                o.model, o.model
            )?;
            return Ok(1);
        } else if o.dry_run {
            needs_pull = true;
            src_dir = format!("<pull:{}>", o.model);
        } else {
            if conv.is_none() && o.converter.is_some() {
                missing_converter(ctx.err, o.converter.as_deref(), Some(&o.model))?;
                return Ok(1);
            }
            if use_native {
                return reject_native_options(ctx.err, o, o.family);
            }
            writeln!(
                ctx.out,
                "tensorfold tfq3: pulling {} into Hugging Face cache...",
                o.model
            )?;
            ctx.out.flush()?;
            let code = ctx.host.pull(
                ctx.env,
                ctx.cache_override,
                ctx.out,
                ctx.err,
                &o.model,
            );
            if code != 0 {
                return Ok(code as u8);
            }
            let Some(snap) =
                cached_snapshot_rev(&root, &spec.repo, spec.rev.as_deref())
            else {
                writeln!(
                    ctx.err,
                    "tensorfold tfq3: pulled {} but no cached snapshot with config.json was found",
                    o.model
                )?;
                return Ok(1);
            };
            src_dir = snap.to_string_lossy().into_owned();
        }
    } else {
        writeln!(
            ctx.err,
            "tensorfold tfq3: {} is neither a directory nor a Hugging Face repo id (owner/name)",
            o.model
        )?;
        return Ok(2);
    }

    let out_dir = if let Some(d) = &o.out_dir {
        expand_home(ctx.env, d)
    } else {
        default_out_dir(&o.model, &expanded, from_repo)
    };
    let mut family = o.family;
    let mut residual = o.residual;
    let mut model_type = "unknown".to_string();
    if !needs_pull {
        model_type = detect_model_type(Path::new(&src_dir));
        if family.is_none() {
            family = Some(if o.wants_generic() {
                Family::Generic
            } else {
                Family::from_model_type(&model_type).unwrap_or(Family::Generic)
            });
        }
        if residual == Residual::Auto {
            let q = hub::quantization(Path::new(&src_dir));
            residual = if q.is_some_and(|(bits, _)| bits == 8) {
                Residual::Q8
            } else {
                Residual::Bf16
            };
        }
    }

    if conv.is_none() && o.converter.is_some() && !o.dry_run {
        missing_converter(ctx.err, o.converter.as_deref(), Some(&o.model))?;
        return Ok(1);
    }

    let mut argv: Vec<String> = vec![
        conv.clone().unwrap_or_else(|| "tfq3".into()),
        "convert".into(),
        src_dir.clone(),
        "--out".into(),
        out_dir.clone(),
        "--no-pull".into(),
    ];
    if let Some(f) = family {
        argv.push("--family".into());
        argv.push(f.name().into());
    }
    if family.is_none() || family == Some(Family::Qwen27) {
        argv.extend([
            "--profile".into(),
            o.profile.clone(),
            "--residual".into(),
            residual.name().into(),
            "--head-bits".into(),
            o.head_bits.clone(),
        ]);
    } else if family == Some(Family::Flashnext) {
        argv.extend(["--ple-bits".into(), o.ple_bits.clone()]);
    } else if family == Some(Family::Generic) {
        argv.extend([
            "--profile".into(),
            o.profile.clone(),
            "--residual".into(),
            residual.name().into(),
            "--head-bits".into(),
            o.head_bits.clone(),
        ]);
    }
    if let Some(b) = &o.bits {
        argv.extend(["--bits".into(), b.clone()]);
    }
    if let Some(g) = &o.target_gib {
        argv.extend(["--target-gib".into(), g.clone()]);
    }
    if let Some(f) = &o.fit {
        argv.extend(["--fit".into(), f.clone()]);
    }
    if o.quantize_vision {
        argv.push("--quantize-vision".into());
    }
    if o.quantize_drafter {
        argv.push("--quantize-drafter".into());
    }
    if o.quantize_embed {
        argv.push("--quantize-embed".into());
    }
    if let Some(t) = &o.trace {
        argv.extend(["--trace".into(), expand_home(ctx.env, t)]);
    }
    if let Some(nm) = &o.nonmoe_model {
        argv.extend(["--nonmoe-model".into(), expand_home(ctx.env, nm)]);
    }
    if o.skip_existing {
        argv.push("--skip-existing".into());
    }

    if o.dry_run {
        if needs_pull {
            writeln!(ctx.out, "[dry-run] pull {}", o.model)?;
        }
        writeln!(
            ctx.out,
            "source:    {src_dir}\noutput:    {out_dir}\nfamily:    {} (model_type={model_type})\nconverter: {}",
            family.map_or("auto", Family::name),
            if use_native {
                "native (refused: no production loader)"
            } else {
                conv.as_deref().unwrap_or("not installed")
            }
        )?;
        write!(ctx.out, "[dry-run]")?;
        for arg in &argv {
            write!(ctx.out, " {arg}")?;
        }
        ctx.out.write_all(b"\n")?;
        if conv.is_none() {
            writeln!(ctx.out, "install GPU converter: {INSTALL_CMD}")?;
        }
        return Ok(0);
    }
    if use_native {
        return reject_native_options(ctx.err, o, family);
    }
    if output_guard::check(
        ctx.err,
        Path::new(&src_dir),
        Path::new(&out_dir),
        o.skip_existing,
    )? != 0
    {
        return Ok(1);
    }
    ctx.out.flush()?;
    Ok(ctx.host.spawn(ctx.env, &argv) as u8)
}

fn reject_native_options(
    err: &mut dyn Write,
    o: &Options,
    family: Option<Family>,
) -> std::io::Result<u8> {
    if o.profile == "3.5b" {
        err.write_all(b"tensorfold tfq3: native conversion does not support --profile 3.5b\n")?;
        return Ok(1);
    }
    if o.residual_set {
        err.write_all(
            b"tensorfold tfq3: native conversion does not support explicit --residual semantics\n",
        )?;
        return Ok(1);
    }
    if o.ple_bits_set {
        err.write_all(b"tensorfold tfq3: native conversion does not support --ple-bits\n")?;
        return Ok(1);
    }
    if o.trace.is_some() {
        err.write_all(b"tensorfold tfq3: native conversion does not support --trace\n")?;
        return Ok(1);
    }
    if o.nonmoe_model.is_some() {
        err.write_all(b"tensorfold tfq3: native conversion does not support --nonmoe-model\n")?;
        return Ok(1);
    }
    if o.skip_existing {
        err.write_all(b"tensorfold tfq3: native conversion does not support --skip-existing\n")?;
        return Ok(1);
    }
    if let Some(f) = family {
        if f != Family::Generic {
            writeln!(
                err,
                "tensorfold tfq3: native conversion does not support {} family layout (--family {})",
                f.name(),
                f.name()
            )?;
            return Ok(1);
        }
    }
    err.write_all(
        b"tensorfold tfq3: native conversion is unavailable: its dense layout has no production loader; install the external converter\n",
    )?;
    Ok(1)
}

/// Validates native output using the same table and shard loaders as inference.
///
/// Upstream: `tfq3.zig:397  pub fn inspectNative` and `tfq3_cli_inspect.zig:7 run`.
///
/// # Errors
/// The writers' I/O error.
pub fn inspect_native(
    out: &mut dyn Write,
    err: &mut dyn Write,
    dir: &str,
) -> std::io::Result<u8> {
    let tbl_path = Path::new(dir).join("pw_v3_tables.bin");
    let tbl = match std::fs::read(&tbl_path) {
        Ok(b) if b.len() <= 64 << 10 => b,
        Ok(_) => {
            writeln!(err, "FAIL {}: FileTooBig", tbl_path.display())?;
            return Ok(1);
        }
        Err(e) => {
            writeln!(err, "FAIL {}: {e}", tbl_path.display())?;
            return Ok(1);
        }
    };
    if let Err(e) = crate::tfq3_validate::tables(&tbl) {
        writeln!(err, "FAIL {}: {e}", tbl_path.display())?;
        return Ok(1);
    }
    let encoding = match tensorfold_core::tfq3_row_signs::from_tables(&tbl) {
        Ok(e) => e,
        Err(e) => {
            writeln!(err, "FAIL {}: {e}", tbl_path.display())?;
            return Ok(1);
        }
    };
    writeln!(
        out,
        "OK   {} PWV3 v3 | 16384 bytes | row_signs={}",
        tbl_path.display(),
        match encoding {
            tensorfold_core::tfq3_row_signs::Encoding::Unmarked => "unmarked",
            tensorfold_core::tfq3_row_signs::Encoding::Absolute => "absolute",
        }
    )?;
    let entries = match std::fs::read_dir(dir) {
        Ok(e) => e,
        Err(e) => {
            writeln!(err, "FAIL {dir}: {e}")?;
            return Ok(1);
        }
    };
    let mut names: Vec<String> = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.ends_with(".tffpw") {
            let ok_kind = entry
                .file_type()
                .map(|t| t.is_file() || t.is_symlink())
                .unwrap_or(false);
            if ok_kind {
                names.push(name);
            }
        }
    }
    if names.is_empty() {
        writeln!(err, "FAIL {dir}: no .tffpw shards found")?;
        return Ok(1);
    }
    names.sort();
    let mut ok = 0usize;
    for name in &names {
        let path = Path::new(dir).join(name);
        let meta = match std::fs::metadata(&path) {
            Ok(m) => m,
            Err(e) => {
                writeln!(err, "FAIL {}: {e}", path.display())?;
                return Ok(1);
            }
        };
        let size = meta.len();
        if size & 16383 != 0 {
            writeln!(
                err,
                "FAIL {}: size {size} is not 16 KiB-aligned",
                path.display()
            )?;
            return Ok(1);
        }
        let info = match crate::tfq3_validate::shard(&path, size) {
            Ok(i) => i,
            Err(e) => {
                writeln!(err, "FAIL {}: {e}", path.display())?;
                return Ok(1);
            }
        };
        let gib = size as f64 / (1u64 << 30) as f64;
        match info.kind {
            crate::tfq3_validate::Kind::Dense => writeln!(
                out,
                "OK   {} TFPN v3 | {} tensors | {gib:.3} GiB",
                path.display(),
                info.tensors
            )?,
            crate::tfq3_validate::Kind::Layer => writeln!(
                out,
                "OK   {} TFPW v3 | L{:02} | {} experts | {gib:.3} GiB",
                path.display(),
                info.layer,
                info.experts
            )?,
        }
        ok += 1;
    }
    writeln!(out, "validated {ok} TFQ3 shard(s) in {dir}")?;
    Ok(0)
}

fn missing_converter(
    err: &mut dyn Write,
    explicit: Option<&str>,
    model: Option<&str>,
) -> std::io::Result<()> {
    if let Some(p) = explicit {
        writeln!(err, "tensorfold tfq3: converter not found at {p}")?;
        return Ok(());
    }
    writeln!(
        err,
        "tensorfold tfq3: converter 'tfq3' was not found.\nInstall it once (auto-detects Apple Silicon Metal or NVIDIA CUDA):\n  {INSTALL_CMD}"
    )?;
    if let Some(m) = model {
        writeln!(err, "Then re-run:\n  tensorfold tfq3 {m}")?;
    }
    Ok(())
}

/// Upstream: `tfq3.zig:437  fn splitRepoSpec`.
fn split_repo_spec(spec: &str) -> Option<RepoSpec> {
    let at = spec.find('@');
    let repo = at.map_or(spec, |i| &spec[..i]);
    let rev = at.map(|i| spec[i + 1..].to_string());
    if !hub::is_repo_id_like(repo) {
        return None;
    }
    if let Some(r) = &rev {
        if !tensorfold_core::checkpoint_names::revision_ok(r) {
            return None;
        }
    }
    Some(RepoSpec {
        repo: repo.to_string(),
        rev,
    })
}

struct RepoSpec {
    repo: String,
    rev: Option<String>,
}

/// Upstream: `tfq3.zig:450  fn expandHome`.
fn expand_home(env: Option<&EnvMap>, path: &str) -> String {
    let Some(rest) = path.strip_prefix("~/") else {
        return path.to_string();
    };
    let Some(home) = home_dir(env) else {
        return path.to_string();
    };
    Path::new(&home).join(rest).to_string_lossy().into_owned()
}

fn expand_home_opt(env: Option<&EnvMap>, path: &str) -> String {
    expand_home(env, path)
}

/// Upstream: `tfq3.zig:457  fn defaultOutDir`.
fn default_out_dir(raw: &str, expanded: &str, from_repo: bool) -> String {
    if from_repo {
        if let Some(spec) = split_repo_spec(raw) {
            if let Some(slash) = spec.repo.find('/') {
                return format!("./{}-TFQ3", &spec.repo[slash + 1..]);
            }
        }
    }
    let cwd = std::fs::canonicalize(".").unwrap_or_else(|_| PathBuf::from("."));
    let joined = if Path::new(expanded).is_absolute() {
        PathBuf::from(expanded)
    } else {
        cwd.join(expanded)
    };
    format!("{}-TFQ3", normalize_lexical(&joined).display())
}

fn normalize_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for c in path.components() {
        use std::path::Component;
        match c {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// Reads root `model_type` or `text_config.model_type` from config.json.
///
/// Upstream: `tfq3.zig:484  pub fn detectModelType`.
#[must_use]
pub fn detect_model_type(dir: &Path) -> String {
    let Some(text) = tensorfold_core::checkpoint_config::optional(dir) else {
        return "unknown".into();
    };
    let Ok(serde_json::Value::Object(root)) = serde_json::from_slice::<serde_json::Value>(&text)
    else {
        return "unknown".into();
    };
    if let Some(serde_json::Value::String(mt)) = root.get("model_type") {
        if !mt.is_empty() {
            return tensorfold_core::checkpoint_config::canonical_model_type(mt).to_string();
        }
    }
    if let Some(serde_json::Value::Object(tc)) = root.get("text_config") {
        if let Some(serde_json::Value::String(mt)) = tc.get("model_type") {
            if !mt.is_empty() {
                return tensorfold_core::checkpoint_config::canonical_model_type(mt).to_string();
            }
        }
    }
    "unknown".into()
}

fn cache_dir(env: Option<&EnvMap>, override_dir: Option<&str>) -> PathBuf {
    if let Some(o) = override_dir {
        return PathBuf::from(o);
    }
    if let Some(v) = env_value(env, "HF_HUB_CACHE") {
        return PathBuf::from(v);
    }
    if let Some(v) = env_value(env, "HF_HOME") {
        return PathBuf::from(v).join("hub");
    }
    let process_env: HashMap<String, String> = std::env::vars().collect();
    if let Some(v) = env_value(Some(&process_env), "HF_HUB_CACHE") {
        return PathBuf::from(v);
    }
    if let Some(v) = env_value(Some(&process_env), "HF_HOME") {
        return PathBuf::from(v).join("hub");
    }
    home_dir(env)
        .map(|h| PathBuf::from(h).join(".cache/huggingface/hub"))
        .unwrap_or_default()
}

fn snapshot_has_index(snapshot: &Path) -> bool {
    ["config.json", "model_index.json"].iter().any(|name| {
        let path = snapshot.join(name);
        if path.is_file() {
            return true;
        }
        std::fs::symlink_metadata(&path)
            .map(|m| m.file_type().is_symlink())
            .unwrap_or(false)
    })
}

/// Upstream: `hub.zig:113  pub fn cachedSnapshotRev`.
fn cached_snapshot_rev(root: &Path, repo: &str, revision: Option<&str>) -> Option<PathBuf> {
    let dir_name = hub::repo_dir_name(repo)?;
    let base = root.join(dir_name);
    let snapshots = base.join("snapshots");
    if let Some(requested) = revision {
        if !tensorfold_core::checkpoint_names::revision_ok(requested) {
            return None;
        }
        if hub::hex_sha(requested) {
            let snapshot = snapshots.join(requested);
            return snapshot.is_dir().then_some(snapshot);
        }
        if let Ok(text) = std::fs::read_to_string(base.join("refs").join(requested)) {
            let rev = text.trim();
            if hub::hex_sha(rev) {
                let snapshot = snapshots.join(rev);
                if snapshot.is_dir() {
                    return Some(snapshot);
                }
            }
        }
        let snapshot = snapshots.join(requested);
        return snapshot.is_dir().then_some(snapshot);
    }
    if let Ok(text) = std::fs::read_to_string(base.join("refs/main")) {
        let rev = text.trim();
        if hub::hex_sha(rev) {
            let snapshot = snapshots.join(rev);
            if snapshot.is_dir() {
                return Some(snapshot);
            }
        }
    }
    let entries = std::fs::read_dir(&snapshots).ok()?;
    let mut newest: Option<(std::time::SystemTime, PathBuf)> = None;
    for entry in entries.flatten() {
        if !entry.path().is_dir() {
            continue;
        }
        let snapshot = entry.path();
        if !snapshot_has_index(&snapshot) {
            continue;
        }
        let Ok(meta) = entry.metadata() else { continue };
        let Ok(mtime) = meta.modified() else { continue };
        if newest.as_ref().is_none_or(|(t, _)| mtime > *t) {
            newest = Some((mtime, snapshot));
        }
    }
    newest.map(|(_, p)| p)
}

#[cfg(test)]
#[path = "tfq3_test.rs"]
mod tests;
