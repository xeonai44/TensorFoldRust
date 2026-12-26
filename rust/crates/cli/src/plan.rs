//! The `plan` command: the serve startup's memory arithmetic without loading
//! weights, per RAM class.
//!
//! Port of `zig/src/cli/plan.zig` (351 lines). The CUDA admission arithmetic
//! lives in `tensorfold_nemotron::cuda_memory`; the host-memory report and its
//! flag parsing are the same as upstream. The Metal pre-load plan reader
//! (`planMetal`) is not ported in this host build, so `run` answers the
//! admission's refusal for the Metal-only flags.

use crate::hub;
use crate::plan_options::Start;
use crate::pull_auth::EnvMap;
use std::io::Write;
use std::path::Path;
use tensorfold_nemotron::cuda_memory::{self, MemInfo, Pool, WeightError};

/// One GiB.
///
/// Upstream: `plan.zig:8  pub const GiB`.
pub const GIB: u64 = 1 << 30;
const GIBF: f64 = GIB as f64;

fn gibf(bytes: u64) -> f64 {
    bytes as f64 / GIBF
}

/// The engine set supplies its own admission reader. Upstream:
/// `plan.zig:6  pub const supported`. The Rust host build always carries the
/// CUDA admission reader, so a plan can always be answered.
pub const SUPPORTED: bool = true;

/// The flags `plan` takes: an explicit budget (as
/// TENSORFOLD_CUDA_MEMORY_LIMIT_GB would set it) and RAM classes.
///
/// Upstream: `plan.zig:20  pub const Options`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Options {
    pub mem_gb: Option<f64>,
    pub ram: Vec<u64>,
    pub start: Start,
}

/// MODEL plus the parsed flags, or None when the argv shape is wrong.
///
/// Upstream: `plan.zig:23  pub const Parsed`.
#[derive(Clone, Debug, PartialEq)]
pub struct Parsed {
    pub model: String,
    pub mem_gb: Option<f64>,
    pub ram: Vec<u64>,
    pub start: Start,
}

/// `tensorfold plan MODEL [--memory-gb GIB] [--ram GB]...`: the model first,
/// then the repeatable flags. `args` is `argv[1..]` as in upstream.
///
/// Upstream: `plan.zig:27  pub fn parseArgs`.
#[must_use]
pub fn parse_args(args: &[&str]) -> Option<Parsed> {
    let first = *args.first()?;
    let mut start = Start::default();
    let mut mem_gb: Option<f64> = None;
    let mut ram: Vec<u64> = Vec::new();
    let mut i = 1usize;
    while i < args.len() {
        if args[i] == "--memory-gb" {
            i += 1;
            if i >= args.len() {
                return None;
            }
            mem_gb = args[i].parse::<f64>().ok();
            mem_gb?;
        } else if args[i] == "--ram" {
            i += 1;
            if i >= args.len() {
                return None;
            }
            ram.push(args[i].parse::<u64>().ok()?);
        } else {
            i += 1;
            if i >= args.len() || !start.parse(args[i - 1], args[i]) {
                return None;
            }
        }
        i += 1;
    }
    Some(Parsed {
        model: first.to_string(),
        mem_gb,
        ram,
        start,
    })
}

/// The checkpoint and the machine's memory, resolved from `model` and the
/// environment, for `report`.
///
/// Upstream: `plan.zig:53  pub const Inputs`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Inputs {
    pub title: String,
    pub model: String,
    pub weights: u64,
    pub mem: Option<MemInfo>,
    pub reserve_text: Option<String>,
    pub limit_text: Option<String>,
    pub mem_gb: Option<f64>,
    pub ram: Vec<u64>,
}

/// One budget the admission would grant at startup: its label, its grant with
/// nothing held yet, its reserve.
struct Row {
    label: String,
    grant: u64,
    reserve: u64,
}

fn weight_error_name(e: &WeightError) -> &'static str {
    match e {
        WeightError::NoIndex => "NoIndex",
        WeightError::NoWeightMap => "NoWeightMap",
        WeightError::InvalidWeightMap => "InvalidWeightMap",
        WeightError::InvalidWeightFile => "InvalidWeightFile",
        WeightError::WeightSizeOverflow => "WeightSizeOverflow",
        WeightError::FileNotFound(_) => "FileNotFound",
        WeightError::Json(_) => "Json",
        WeightError::Io(_) => "Io",
    }
}

/// The plan's verdicts and hint, on the values `in` carries. Returns the
/// process exit code.
///
/// Upstream: `plan.zig:66  pub fn report`.
///
/// # Errors
/// The writer's I/O error.
pub fn report(out: &mut dyn Write, in_: &Inputs) -> std::io::Result<u8> {
    let Some(mem) = in_.mem else {
        writeln!(
            out,
            "{}: plan answers the host memory an integrated device admits from (/proc/meminfo's MemTotal and MemAvailable); a discrete CUDA device's capacity is its own startup report",
            in_.model
        )?;
        return Ok(1);
    };
    let unified = true; // the host-memory admission: an integrated device's counts are procfs's
    let floor = cuda_memory::floor(unified);
    let reserve = match cuda_memory::reserve_bytes(in_.reserve_text.as_deref(), mem.total, unified) {
        Ok(r) => r,
        Err(_) => {
            writeln!(
                out,
                "TENSORFOLD_MEMORY_RESERVE_GIB={}: a number of GiB from {} to the memory's size",
                in_.reserve_text.as_deref().unwrap_or(""),
                floor.least
            )?;
            return Ok(1);
        }
    };
    let limit = match cuda_memory::limit_bytes(in_.limit_text.as_deref()) {
        Ok(l) => l,
        Err(_) => {
            writeln!(
                out,
                "TENSORFOLD_CUDA_MEMORY_LIMIT_GB={}: a positive number of GiB whose byte count fits in a 64-bit size",
                in_.limit_text.as_deref().unwrap_or("")
            )?;
            return Ok(1);
        }
    };
    let pool = Pool {
        free: mem.available,
        total: mem.total,
        reserve,
        limit,
        unified,
        parked: 0,
    };
    let mut rows = vec![Row {
        label: "this machine's default".into(),
        grant: pool.room(0),
        reserve,
    }];
    if let Some(asked) = in_.mem_gb {
        let text = format!("{asked}");
        let cap = match cuda_memory::limit_bytes(Some(&text)) {
            Ok(Some(cap)) => cap,
            _ => {
                writeln!(
                    out,
                    "--memory-gb {asked}: a positive number of GiB whose byte count fits in a 64-bit size"
                )?;
                return Ok(1);
            }
        };
        let capped = Pool {
            free: mem.available,
            total: mem.total,
            reserve,
            limit: Some(cap),
            unified,
            parked: 0,
        };
        rows.push(Row {
            label: "--memory-gb".into(),
            grant: capped.room(0),
            reserve,
        });
    }
    for &class in &in_.ram {
        let Some(total) = class.checked_mul(GIB) else {
            writeln!(
                out,
                "--ram {class}: a number of GiB whose byte count fits in a 64-bit size"
            )?;
            return Ok(1);
        };
        let Ok(class_reserve) = cuda_memory::reserve_bytes(None, total, unified) else {
            unreachable!("the default floor always scales");
        };
        let class_pool = Pool {
            free: total,
            total,
            reserve: class_reserve,
            limit: None,
            unified,
            parked: 0,
        };
        rows.push(Row {
            label: format!("--ram {class} GB class"),
            grant: class_pool.room(0),
            reserve: class_reserve,
        });
    }
    writeln!(out, "plan for {} ({}) on this machine", in_.title, in_.model)?;
    write!(
        out,
        "memory {:.0} GiB, {:.0} GiB available, {:.1} GiB reserved for everything else",
        gibf(mem.total),
        gibf(mem.available),
        gibf(reserve)
    )?;
    if let Some(cap) = limit {
        write!(
            out,
            ", capped to {:.1} GiB by TENSORFOLD_CUDA_MEMORY_LIMIT_GB",
            gibf(cap)
        )?;
    }
    writeln!(out)?;
    writeln!(out, "weights {:.1} GiB", gibf(in_.weights))?;
    let mut verdict: u8 = 0;
    for row in &rows {
        if in_.weights > row.grant {
            verdict = 1;
            writeln!(
                out,
                "{}: {:.1} GiB budget — does not fit; the model and one prompt chunk need about {:.1} GiB",
                row.label,
                gibf(row.grant),
                gibf(in_.weights.saturating_add(row.reserve))
            )?;
        } else {
            writeln!(
                out,
                "{}: {:.1} GiB budget — fits; about {:.1} GiB for prompts, streams and caches beside the weights",
                row.label,
                gibf(row.grant),
                gibf(row.grant - in_.weights)
            )?;
        }
    }
    if verdict != 0 {
        hint(out, in_, mem, reserve, limit)?;
    }
    Ok(verdict)
}

/// The environment that would fit the weights, or nothing when no single one
/// can (#281's raise_hint).
///
/// Upstream: `plan.zig:130  fn hint`.
fn hint(
    out: &mut dyn Write,
    in_: &Inputs,
    mem: MemInfo,
    reserve: u64,
    limit: Option<u64>,
) -> std::io::Result<()> {
    let unified = true;
    let floor = cuda_memory::floor(unified);
    let least = (floor.least * GIBF) as u64;
    if mem.available.saturating_sub(least) < in_.weights {
        return Ok(()); // the machine cannot hold them at any reserve
    }
    if mem.available.saturating_sub(reserve) >= in_.weights {
        // the reserve is fine, so the cap is the only cause
        writeln!(
            out,
            "hint: TENSORFOLD_CUDA_MEMORY_LIMIT_GB past {:.1} would fit the weights (this machine's own grant is {:.1} GiB)",
            gibf(in_.weights.saturating_add(reserve)),
            gibf(mem.available.saturating_sub(reserve))
        )?;
    } else if limit.is_none_or(|cap| cap >= in_.weights) {
        // a reserve at or under free less the weights fits
        let r = mem
            .available
            .saturating_sub(in_.weights)
            .saturating_sub(floor.at_least)
            .max(least);
        writeln!(
            out,
            "hint: TENSORFOLD_MEMORY_RESERVE_GIB={:.1} would fit the weights (this machine's memory takes up to {:.1} GiB of them)",
            gibf(r),
            gibf(mem.available.saturating_sub(least))
        )?;
    }
    Ok(())
}

fn env_value<'a>(env: Option<&'a EnvMap>, name: &str) -> Option<&'a str> {
    env.and_then(|m| m.get(name).map(String::as_str))
}

/// The `plan` command: the admission's own weights and reserve, before weights
/// load; returns the exit code.
///
/// Upstream: `plan.zig:147  pub fn run`.
///
/// # Errors
/// The writer's I/O error.
pub fn run(
    out: &mut dyn Write,
    env: Option<&EnvMap>,
    model: &str,
    o: &Options,
) -> std::io::Result<u8> {
    let dir = if Path::new(model).is_dir() {
        model.to_string()
    } else if hub::is_repo_id_like(model) {
        let root = hub::cache_dir_with(env, None);
        match hub::cached_snapshot(&root, model) {
            Some(snapshot) => snapshot.to_string_lossy().into_owned(),
            None => {
                writeln!(
                    out,
                    "{model} is not in the Hugging Face cache; run: tensorfold pull {model}"
                )?;
                return Ok(1);
            }
        }
    } else {
        writeln!(
            out,
            "{model} is neither a directory nor a Hugging Face repo id (owner/name)"
        )?;
        return Ok(1);
    };
    let mut problem = String::new();
    match tensorfold_core::checkpoint_config::read(Path::new(&dir), &mut problem) {
        Ok(Some(_)) => {}
        Ok(None) => {}
        Err(_) => {
            writeln!(out, "{model}: {problem}")?;
            return Ok(1);
        }
    }
    let model_type = hub::model_type(Path::new(&dir));
    let Some(family) = hub::family(&model_type) else {
        writeln!(
            out,
            "{model}: no registered Zig family serves model_type {model_type}; the 0.6 line may: tensorfold@0.6"
        )?;
        return Ok(1);
    };
    if o.start.context.is_some() || o.start.lanes_fixed || o.start.prompt_cache_gib.is_some() {
        out.write_all(
            b"plan: --context, --parallel and --prompt-cache-gib need the Metal admission reader in this build\n",
        )?;
        return Ok(1);
    }
    let weights = match cuda_memory::weight_bytes(Path::new(&dir)) {
        Ok(w) => w,
        Err(e) => {
            writeln!(
                out,
                "{model}: cannot count the checkpoint's weight files ({}); refusing to plan",
                weight_error_name(&e)
            )?;
            return Ok(1);
        }
    };
    if weights == 0 {
        writeln!(out, "{model}: no safetensors under {dir} to plan from")?;
        return Ok(1);
    }
    let mem = std::fs::read("/proc/meminfo")
        .ok()
        .and_then(|bytes| cuda_memory::meminfo(&String::from_utf8_lossy(&bytes)));
    report(
        out,
        &Inputs {
            title: family.title.to_string(),
            model: model.to_string(),
            weights,
            mem,
            reserve_text: env_value(env, "TENSORFOLD_MEMORY_RESERVE_GIB").map(str::to_string),
            limit_text: env_value(env, "TENSORFOLD_CUDA_MEMORY_LIMIT_GB").map(str::to_string),
            mem_gb: o.mem_gb,
            ram: o.ram.clone(),
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inputs(weights: u64, total: u64, available: u64) -> Inputs {
        Inputs {
            title: "Test family".into(),
            model: "Org/Test".into(),
            weights,
            mem: Some(MemInfo { total, available }),
            reserve_text: None,
            limit_text: None,
            mem_gb: None,
            ram: Vec::new(),
        }
    }

    fn written(in_: &Inputs) -> String {
        let mut out = Vec::new();
        let _ = report(&mut out, in_).unwrap();
        String::from_utf8(out).unwrap()
    }

    /// Upstream: `plan.zig:242  test "plan: a small checkpoint fits the default budget"`.
    #[test]
    fn plan_a_small_checkpoint_fits_the_default_budget() {
        let g: u64 = GIB;
        let out = written(&inputs(6 * g, 48 * g, 48 * g));
        assert!(out.contains("fits") && !out.contains("does not fit"), "{out}");
        assert!(out.contains("weights 6.0 GiB"), "{out}");
        assert!(
            out.contains("this machine's default: 43.2 GiB budget — fits; about 37.2 GiB"),
            "{out}"
        );
    }

    /// Upstream: `plan.zig:256  test "plan: a big checkpoint refuses and names the need"`.
    #[test]
    fn plan_a_big_checkpoint_refuses_and_names_the_need() {
        let g: u64 = GIB;
        let mut in_ = inputs(21 * g, 48 * g, 48 * g);
        in_.mem_gb = Some(30.0);
        in_.ram = vec![24];
        let mut out = Vec::new();
        let verdict = report(&mut out, &in_).unwrap();
        assert_eq!(verdict, 1);
        let text = String::from_utf8(out).unwrap();
        assert!(
            text.contains("this machine's default: 43.2 GiB budget — fits; about 22.2 GiB"),
            "{text}"
        );
        assert!(
            text.contains("--ram 24 GB class: 20.0 GiB budget — does not fit; the model and one prompt chunk need about 25.0 GiB"),
            "{text}"
        );
        assert!(
            text.contains("--memory-gb: 30.0 GiB budget — fits; about 9.0 GiB"),
            "{text}"
        );
    }

    /// Upstream: `plan.zig:276  test "plan: the hint names the reserve that fits the weights"`.
    #[test]
    fn plan_the_hint_names_the_reserve_that_fits_the_weights() {
        let g: u64 = GIB;
        let out = written(&inputs(21 * g, 24 * g, 24 * g));
        assert!(
            out.contains("hint: TENSORFOLD_MEMORY_RESERVE_GIB=2.0 would fit the weights"),
            "{out}"
        );
        assert!(
            out.contains("this machine's memory takes up to 22.0 GiB of them"),
            "{out}"
        );
    }

    /// Upstream: `plan.zig:288  test "plan: the hint names the cap when the limit refuses what the machine would grant"`.
    #[test]
    fn plan_the_hint_names_the_cap_when_the_limit_refuses_what_the_machine_would_grant() {
        let g: u64 = GIB;
        let mut in_ = inputs(21 * g, 48 * g, 48 * g);
        in_.limit_text = Some("10".into());
        let out = written(&in_);
        assert!(
            out.contains("hint: TENSORFOLD_CUDA_MEMORY_LIMIT_GB past 25.8 would fit the weights"),
            "{out}"
        );
        assert!(out.contains("this machine's own grant is 43.2 GiB"), "{out}");
    }

    /// Upstream: `plan.zig:301  test "plan: no hint when even the least reserve cannot hold the weights"`.
    #[test]
    fn plan_no_hint_when_even_the_least_reserve_cannot_hold_the_weights() {
        let g: u64 = GIB;
        let out = written(&inputs(21 * g, 24 * g, 10 * g));
        assert!(!out.contains("hint:"), "{out}");
        assert!(out.contains("does not fit"), "{out}");
        let mut both_short = inputs(21 * g, 48 * g, 48 * g);
        both_short.reserve_text = Some("40".into());
        both_short.limit_text = Some("10".into());
        let both = written(&both_short);
        assert!(!both.contains("hint:"), "{both}");
    }

    /// Upstream: `plan.zig:316  test "plan: an unreadable host memory refuses with the startup report line"`.
    #[test]
    fn plan_an_unreadable_host_memory_refuses_with_the_startup_report_line() {
        let mut in_ = inputs(6 * GIB, 48 * GIB, 48 * GIB);
        in_.mem = None;
        let mut out = Vec::new();
        assert_eq!(report(&mut out, &in_).unwrap(), 1);
        assert!(String::from_utf8(out).unwrap().contains("its own startup report"));
    }

    /// Upstream: `plan.zig:330  test "plan: a bad reserve variable is refused with the admission's own text"`.
    #[test]
    fn plan_a_bad_reserve_variable_is_refused_with_the_admissions_own_text() {
        let mut in_ = inputs(6 * GIB, 48 * GIB, 48 * GIB);
        in_.reserve_text = Some("1".into());
        let out = written(&in_);
        assert!(
            out.contains(
                "TENSORFOLD_MEMORY_RESERVE_GIB=1: a number of GiB from 2 to the memory's size"
            ),
            "{out}"
        );
    }

    /// Upstream: `plan.zig:341  test "plan: ram classes floor at 4 GiB and share a tenth above it"`.
    #[test]
    fn plan_ram_classes_floor_at_4_gib_and_share_a_tenth_above_it() {
        let g: u64 = GIB;
        let mut in_ = inputs(g, 48 * g, 48 * g);
        in_.ram = vec![16, 128];
        let out = written(&in_);
        assert!(out.contains("--ram 16 GB class: 12.0 GiB budget"), "{out}");
        assert!(out.contains("--ram 128 GB class: 115.2 GiB budget"), "{out}");
    }

    /// Upstream: `plan.zig:352  test "plan: parseArgs takes the model first and the repeatable flags after it"`.
    #[test]
    fn plan_parse_args_takes_the_model_first_and_the_repeatable_flags_after_it() {
        let argv = ["Org/Test", "--memory-gb", "30.5", "--ram", "32", "--ram", "64"];
        let parsed = parse_args(&argv).unwrap();
        assert_eq!(parsed.model, "Org/Test");
        assert_eq!(parsed.mem_gb, Some(30.5));
        assert_eq!(parsed.ram, vec![32, 64]);
        assert!(parse_args(&["Org/Test"]).is_some());
        assert!(parse_args(&[]).is_none());
        assert!(parse_args(&["Org/Test", "--ram"]).is_none());
        assert!(parse_args(&["Org/Test", "--wat"]).is_none());
    }

    /// Upstream: `plan.zig:372  test "plan: Metal builds answer and accept serve memory flags"`.
    /// Port-added: this host build always has the admission reader, and the
    /// flags parse into the shared `plan_options::Start`.
    #[test]
    fn plan_accepts_serve_memory_flags() {
        assert!(std::hint::black_box(SUPPORTED));
        let parsed = parse_args(&[
            "Org/Compact",
            "--context",
            "32768",
            "--parallel",
            "1",
            "--prompt-cache-gib",
            "0",
        ])
        .unwrap();
        assert_eq!(parsed.start.context, Some(32768));
        assert_eq!(parsed.start.lanes, 1);
        assert!(parsed.start.lanes_fixed);
        assert_eq!(parsed.start.prompt_cache_gib, Some(0.0));
    }

    /// Port-added: `run` refuses a model that is neither a directory nor a
    /// repo id, and a missing cached repo, with upstream's words.
    #[test]
    fn plan_run_refuses_a_missing_model_and_a_bad_repo_id() {
        let env: EnvMap = EnvMap::new();
        let mut out = Vec::new();
        assert_eq!(
            run(&mut out, Some(&env), "not/a/repo", &Options::default()).unwrap(),
            1
        );
        assert!(String::from_utf8(out).unwrap().contains("neither a directory nor a Hugging Face repo id"));
        let mut out = Vec::new();
        let missing = format!(
            "Org/NotCached{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        assert_eq!(
            run(&mut out, Some(&env), &missing, &Options::default()).unwrap(),
            1
        );
        assert!(String::from_utf8(out).unwrap().contains("not in the Hugging Face cache"));
    }

    /// Upstream: `plan.zig:372` reads a host memory report for a direct
    /// directory; on hosts without `/proc/meminfo` it refuses with that line.
    /// Port-added: the family lookup and host report seam stay host-only.
    #[test]
    fn plan_run_reports_a_directory_without_proc_meminfo() {
        let dir = std::env::temp_dir().join(format!(
            "tf-plan-dir-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), r#"{"model_type":"qwen3_5"}"#).unwrap();
        std::fs::write(dir.join("model.safetensors"), vec![b'x'; 1024]).unwrap();
        let mut out = Vec::new();
        let code = run(&mut out, None, dir.to_str().unwrap(), &Options::default()).unwrap();
        let text = String::from_utf8(out).unwrap();
        #[cfg(target_os = "linux")]
        {
            assert_eq!(code, 0);
            assert!(text.contains("weights 0.0 GiB"), "{text}");
        }
        #[cfg(not(target_os = "linux"))]
        {
            assert_eq!(code, 1);
            assert!(text.contains("startup report"), "{text}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
