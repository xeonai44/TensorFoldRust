//! Looped Qwen3.8-27B adapter settings: the sidecar JSON, the launch loop count
//! and the refusals; no weights read.
//!
//! Port of `zig/src/families/qwen3_5/looped_config.zig` (156 lines).

use serde_json::{Map, Value};
use std::sync::Mutex;

/// The only adapter layout this engine runs: the core 24..39 of Qwen3.8-27B's
/// 64 layers.
pub const BASE_LAYERS: usize = 64;
pub const CORE_START: usize = 24;
pub const CORE_END: usize = 40;
/// Pass tables in the checkpoint have 7 rows; the published checkpoints train
/// up to 4 passes.
pub const MAX_PASSES: usize = 4;

/// The adapter's settings.
///
/// Upstream: `looped_config.zig:11  pub const Adapter`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Adapter {
    pub core_start: usize,
    pub core_end: usize,
    pub mixer_rank: usize,
    pub entry_rank: usize,
    pub lora_rank: usize,
    pub lora_alpha: f32,
    pub coda_lora_rank: usize,
    pub coda_lora_layers: usize,
    /// Highest loop count the checkpoint was trained for.
    pub t_max: usize,
}

impl Adapter {
    /// The core's length.
    ///
    /// Upstream: `looped_config.zig:23  pub fn coreLen`.
    pub fn core_len(&self) -> usize {
        self.core_end - self.core_start
    }

    /// Logical layers (one cache slot each) for `loops` runs of the core.
    ///
    /// Upstream: `looped_config.zig:28  pub fn logicalLayers`.
    pub fn logical_layers(&self, loops: usize) -> usize {
        self.core_start + loops * self.core_len() + (BASE_LAYERS - self.core_end)
    }

    /// `alpha / rank`, folded into each `lora_b` when a pass's LoRA is built.
    ///
    /// Upstream: `looped_config.zig:33  pub fn loraScale`.
    pub fn lora_scale(&self) -> f32 {
        self.lora_alpha / self.lora_rank as f32
    }
}

/// The adapter's refusals (upstream's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadAdapterConfig,
    UnsupportedAdapterMode,
    UnsupportedAdapterLayout,
    BadLoopCount,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadAdapterConfig => "BadAdapterConfig",
            Error::UnsupportedAdapterMode => "UnsupportedAdapterMode",
            Error::UnsupportedAdapterLayout => "UnsupportedAdapterLayout",
            Error::BadLoopCount => "BadLoopCount",
        })
    }
}

impl std::error::Error for Error {}

fn log_error(msg: &str) {
    eprintln!("{msg}");
}

type Reporter = fn(&str);

/// Where a refusal's message goes; a test can swap it.
static REPORT: Mutex<Reporter> = Mutex::new(log_error);

/// Swap the reporter, returning the one it replaces.
pub fn set_report(r: Reporter) -> Reporter {
    std::mem::replace(&mut *REPORT.lock().expect("report lock"), r)
}

/// Send one formatted refusal message to the reporter.
///
/// Upstream: `looped_config.zig:53  pub fn say`.
pub fn say(msg: &str) {
    (REPORT.lock().expect("report lock"))(msg);
}

fn refuse<T>(err: Error, msg: String) -> Result<T, Error> {
    say(&msg);
    Err(err)
}

fn field<'a>(o: &'a Map<String, Value>, scope: &str, key: &str) -> Result<&'a Value, Error> {
    match o.get(key) {
        Some(v) => Ok(v),
        None => refuse(
            Error::BadAdapterConfig,
            format!("{scope}{key} is missing; the sidecar must carry it"),
        ),
    }
}

fn object<'a>(
    o: &'a Map<String, Value>,
    scope: &str,
    key: &str,
) -> Result<&'a Map<String, Value>, Error> {
    match field(o, scope, key)? {
        Value::Object(x) => Ok(x),
        x => refuse(
            Error::BadAdapterConfig,
            format!("{scope}{key} is {x}; it is not an object"),
        ),
    }
}

fn uint(o: &Map<String, Value>, scope: &str, key: &str) -> Result<usize, Error> {
    match field(o, scope, key)? {
        Value::Number(n) => match n.as_i64() {
            Some(i) if i >= 0 => usize::try_from(i).map_err(|_| Error::BadAdapterConfig),
            Some(i) => refuse(
                Error::BadAdapterConfig,
                format!("{scope}{key} is {i}; it must be a non-negative integer"),
            ),
            None => refuse(
                Error::BadAdapterConfig,
                format!("{scope}{key} is {n}; it must be a non-negative integer"),
            ),
        },
        x => refuse(
            Error::BadAdapterConfig,
            format!("{scope}{key} is {x}; it must be a non-negative integer"),
        ),
    }
}

fn flag(o: &Map<String, Value>, scope: &str, key: &str) -> Result<bool, Error> {
    match field(o, scope, key)? {
        Value::Bool(x) => Ok(*x),
        x => refuse(
            Error::BadAdapterConfig,
            format!("{scope}{key} is {x}; it must be true or false"),
        ),
    }
}

fn text<'a>(o: &'a Map<String, Value>, scope: &str, key: &str) -> Result<&'a str, Error> {
    match field(o, scope, key)? {
        Value::String(x) => Ok(x),
        x => refuse(
            Error::BadAdapterConfig,
            format!("{scope}{key} is {x}; it must be a string"),
        ),
    }
}

fn number(o: &Map<String, Value>, scope: &str, key: &str) -> Result<f32, Error> {
    let f = match field(o, scope, key)? {
        Value::Number(n) => n.as_f64().expect("a JSON number is an f64"),
        x => {
            return refuse(
                Error::BadAdapterConfig,
                format!("{scope}{key} is {x}; it must be a number"),
            );
        }
    };
    if !f.is_finite() || f <= 0.0 {
        return refuse(
            Error::BadAdapterConfig,
            format!("{scope}{key} is {f}; it must be above 0"),
        );
    }
    // checked as narrowed: 1e-100 is above 0 as an f64 but 0 as an f32, 1e39
    // infinite, a subnormal scale imprecise
    let g = f as f32;
    if !g.is_normal() {
        return refuse(
            Error::BadAdapterConfig,
            format!(
                "{scope}{key} is {f:e}; it must be a normal f32, {:e} to {:e}",
                f32::MIN_POSITIVE,
                f32::MAX
            ),
        );
    }
    Ok(g)
}

fn only_text(scope: &str, key: &str, got: &str, want: &str) -> Result<(), Error> {
    if got != want {
        return refuse(
            Error::UnsupportedAdapterMode,
            format!("{scope}{key} is \"{got}\"; this engine runs \"{want}\""),
        );
    }
    Ok(())
}

fn only_flag(scope: &str, key: &str, got: bool, want: bool) -> Result<(), Error> {
    if got != want {
        return refuse(
            Error::UnsupportedAdapterMode,
            format!("{scope}{key} is {got}; this engine runs {want}"),
        );
    }
    Ok(())
}

/// Read the sidecar JSON (`version`, `loop_config`, `T_max`) and refuse every
/// layout this slice does not run.
///
/// Upstream: `looped_config.zig:118  pub fn parseAdapter`.
///
/// # Errors
/// [`Error::BadAdapterConfig`] for a malformed sidecar,
/// [`Error::UnsupportedAdapterMode`] for another mode, and
/// [`Error::UnsupportedAdapterLayout`] for a layout this engine does not run.
pub fn parse_adapter(root: &Value) -> Result<Adapter, Error> {
    let Value::Object(top) = root else {
        return refuse(
            Error::BadAdapterConfig,
            "the sidecar is not a JSON object".into(),
        );
    };
    let version = field(top, "", "version")?;
    if !matches!(version, Value::Number(n) if n.as_u64() == Some(2)) {
        return refuse(
            Error::UnsupportedAdapterLayout,
            format!("version is {version}; this engine runs 2"),
        );
    }
    let lc = object(top, "", "loop_config")?;
    let s = "loop_config.";
    only_text(s, "mode", text(lc, s, "mode")?, "gated_workspace")?;
    only_text(
        s,
        "lora_targets",
        text(lc, s, "lora_targets")?,
        "routing_and_out",
    )?;
    // The pass gates are per pass; an unconditioned or FP32-LoRA adapter has
    // different tensors and maths.
    only_flag(
        s,
        "per_pass_conditioning",
        flag(lc, s, "per_pass_conditioning")?,
        true,
    )?;
    only_flag(s, "fp32_lora_eval", flag(lc, s, "fp32_lora_eval")?, false)?;
    only_flag(
        s,
        "enable_dflash_bridges",
        flag(lc, s, "enable_dflash_bridges")?,
        false,
    )?;
    let a = Adapter {
        core_start: uint(lc, s, "core_start")?,
        core_end: uint(lc, s, "core_end")?,
        mixer_rank: uint(lc, s, "mixer_rank")?,
        entry_rank: uint(lc, s, "entry_rank")?,
        lora_rank: uint(lc, s, "lora_rank")?,
        lora_alpha: number(lc, s, "lora_alpha")?,
        coda_lora_rank: uint(lc, s, "coda_lora_rank")?,
        coda_lora_layers: uint(lc, s, "coda_lora_layers")?,
        t_max: uint(top, "", "T_max")?,
    };
    if a.core_start != CORE_START {
        return refuse(
            Error::UnsupportedAdapterLayout,
            format!(
                "loop_config.core_start is {}; this engine runs {CORE_START}",
                a.core_start
            ),
        );
    }
    if a.core_end != CORE_END {
        return refuse(
            Error::UnsupportedAdapterLayout,
            format!(
                "loop_config.core_end is {}; this engine runs {CORE_END}",
                a.core_end
            ),
        );
    }
    for (k, v) in [
        ("mixer_rank", a.mixer_rank),
        ("entry_rank", a.entry_rank),
        ("lora_rank", a.lora_rank),
        ("coda_lora_rank", a.coda_lora_rank),
    ] {
        if v == 0 {
            return refuse(
                Error::BadAdapterConfig,
                format!("loop_config.{k} is 0; it must be at least 1"),
            );
        }
    }
    if a.coda_lora_layers > BASE_LAYERS - a.core_end {
        return refuse(
            Error::UnsupportedAdapterLayout,
            format!(
                "loop_config.coda_lora_layers is {}; this engine runs at most {}",
                a.coda_lora_layers,
                BASE_LAYERS - a.core_end
            ),
        );
    }
    if a.t_max < 1 || a.t_max > MAX_PASSES {
        return refuse(
            Error::UnsupportedAdapterLayout,
            format!("T_max is {}; this engine runs 1 to {MAX_PASSES}", a.t_max),
        );
    }
    Ok(a)
}

/// The launch loop count (`1` is plain Qwen); a count past what the checkpoint
/// trained is refused, not clamped.
///
/// Upstream: `looped_config.zig:153  pub fn passes`.
///
/// # Errors
/// [`Error::BadLoopCount`] outside 1..=the adapter's T_max.
pub fn passes(a: Adapter, requested: usize) -> Result<usize, Error> {
    if requested < 1 || requested > a.t_max {
        return refuse(
            Error::BadLoopCount,
            format!(
                "the loop count is {requested}; this checkpoint runs 1 to {}",
                a.t_max
            ),
        );
    }
    Ok(requested)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Upstream has no walk for the parser; this fixture is the sidecar the
    /// refusals perturb.
    fn sidecar() -> Value {
        json!({
            "version": 2,
            "T_max": 3,
            "loop_config": {
                "mode": "gated_workspace",
                "lora_targets": "routing_and_out",
                "per_pass_conditioning": true,
                "fp32_lora_eval": false,
                "enable_dflash_bridges": false,
                "core_start": 24, "core_end": 40,
                "mixer_rank": 4, "entry_rank": 2, "lora_rank": 8,
                "lora_alpha": 16.0, "coda_lora_rank": 2, "coda_lora_layers": 4
            }
        })
    }

    /// Upstream has no walk for the admitted sidecar; this one pins the fields,
    /// the derived widths and the loop count.
    #[test]
    fn the_sidecar_is_admitted() {
        let a = parse_adapter(&sidecar()).expect("the released sidecar");
        assert_eq!(a.core_len(), 16);
        assert_eq!(a.logical_layers(1), 64);
        assert_eq!(a.logical_layers(2), 80);
        assert_eq!(a.lora_scale(), 2.0);
        assert_eq!(passes(a, 1), Ok(1));
        assert_eq!(passes(a, 3), Ok(3));
    }

    /// Upstream has no walk for the refusals; this one pins each.
    #[test]
    fn every_unsupported_sidecar_is_refused() {
        let cases = [
            json!({ "version": 1 }),
            json!({ "version": 2, "T_max": 3, "loop_config": { "mode": "plain" } }),
        ];
        for case in cases {
            assert!(parse_adapter(&case).is_err(), "{case}");
        }
        let mut bad = sidecar();
        bad["loop_config"]["core_start"] = json!(25);
        assert!(matches!(
            parse_adapter(&bad),
            Err(Error::UnsupportedAdapterLayout)
        ));
        let mut bad = sidecar();
        bad["loop_config"]["lora_rank"] = json!(0);
        assert!(matches!(parse_adapter(&bad), Err(Error::BadAdapterConfig)));
        let mut bad = sidecar();
        bad["loop_config"]["coda_lora_layers"] = json!(25);
        assert!(matches!(
            parse_adapter(&bad),
            Err(Error::UnsupportedAdapterLayout)
        ));
        let mut bad = sidecar();
        bad["T_max"] = json!(5);
        assert!(matches!(
            parse_adapter(&bad),
            Err(Error::UnsupportedAdapterLayout)
        ));
        let mut bad = sidecar();
        bad["loop_config"]["lora_alpha"] = json!(1e-100);
        assert!(matches!(parse_adapter(&bad), Err(Error::BadAdapterConfig)));
        let a = parse_adapter(&sidecar()).expect("the released sidecar");
        assert_eq!(passes(a, 0), Err(Error::BadLoopCount));
        assert_eq!(passes(a, 4), Err(Error::BadLoopCount));
        assert!(!sidecar().is_array());
    }
}
