//! Validated SenseNova loop and mHC settings, independent of device state.
//!
//! Port of `zig/src/families/qwen3_5/loop_config.zig` (82 lines).

use serde_json::{Map, Value};

/// The mHC settings.
///
/// Upstream: `loop_config.zig:4  pub const Mhc`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mhc {
    pub start: usize,
    pub end: usize,
    pub streams: usize,
    pub iterations: usize,
    pub fixed_identity: bool,
    pub pre_scale: f64,
}

/// The loop settings.
///
/// Upstream: `loop_config.zig:13  pub const Config`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    pub start: usize,
    pub end: usize,
    pub count: usize,
    pub mhc: Option<Mhc>,
}

/// The parse's refusal (upstream's `error.BadLoopConfig`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BadLoopConfig;

impl std::fmt::Display for BadLoopConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadLoopConfig")
    }
}

impl std::error::Error for BadLoopConfig {}

/// The loop count's refusal (upstream's `error.BadLoops`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BadLoops;

impl std::fmt::Display for BadLoops {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadLoops")
    }
}

impl std::error::Error for BadLoops {}

impl Config {
    /// The same settings with `loops` iterations (1 to 4).
    ///
    /// Upstream: `loop_config.zig:19  pub fn withLoops`.
    ///
    /// # Errors
    /// [`BadLoops`] outside 1..=4.
    pub fn with_loops(self, loops: usize) -> Result<Config, BadLoops> {
        if !(1..=4).contains(&loops) {
            return Err(BadLoops);
        }
        Ok(Config {
            count: loops,
            ..self
        })
    }
}

fn object(v: Option<&Value>) -> Result<&Map<String, Value>, BadLoopConfig> {
    match v {
        Some(Value::Object(o)) => Ok(o),
        _ => Err(BadLoopConfig),
    }
}

fn uint(o: &Map<String, Value>, key: &str) -> Result<usize, BadLoopConfig> {
    match o.get(key) {
        Some(Value::Number(n)) => n
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .ok_or(BadLoopConfig),
        _ => Err(BadLoopConfig),
    }
}

fn known(o: &Map<String, Value>, keys: &[&str]) -> Result<(), BadLoopConfig> {
    for key in o.keys() {
        if !keys.contains(&key.as_str()) {
            return Err(BadLoopConfig);
        }
    }
    Ok(())
}

/// The loop and mHC settings of a config document's root.
///
/// Upstream: `loop_config.zig:51  pub fn parse`.
///
/// # Errors
/// [`BadLoopConfig`] for a missing, malformed or inconsistent setting.
pub fn parse(root: &Map<String, Value>, layers: usize) -> Result<Config, BadLoopConfig> {
    let lp = object(root.get("loop_settings"))?;
    if let Some(gate) = lp.get("use_gate") {
        if !matches!(gate, Value::Bool(false)) {
            return Err(BadLoopConfig); // no loop gate
        }
    }
    let start = uint(lp, "start")?;
    let end = uint(lp, "end")?;
    let count = uint(lp, "eval_count")?;
    if start >= end || end > layers || count == 0 {
        return Err(BadLoopConfig);
    }
    let Some(Value::Array(counts)) = lp.get("counts") else {
        return Err(BadLoopConfig);
    };
    if counts.len() != 1 {
        return Err(BadLoopConfig);
    }
    match &counts[0] {
        Value::Number(n) if n.as_u64() == Some(count as u64) => {}
        _ => return Err(BadLoopConfig),
    }
    let mut result = Config {
        start,
        end,
        count,
        mhc: None,
    };
    if let Some(value) = root.get("mhc") {
        if !value.is_null() {
            let m = object(Some(value))?;
            known(
                m,
                &[
                    "start",
                    "end",
                    "streams",
                    "iterations",
                    "fixed_identity",
                    "pre_scale",
                ],
            )?;
            let ms = uint(m, "start")?;
            let me = uint(m, "end")?;
            let streams = uint(m, "streams")?;
            let iterations = uint(m, "iterations")?;
            let Some(fixed) = m.get("fixed_identity") else {
                return Err(BadLoopConfig);
            };
            let scale: f64 = match m.get("pre_scale") {
                Some(Value::Number(n)) => n.as_f64().ok_or(BadLoopConfig)?,
                Some(_) => return Err(BadLoopConfig),
                None => 1.0,
            };
            let Value::Bool(fixed) = fixed else {
                return Err(BadLoopConfig);
            };
            if ms >= me
                || me > layers
                || (streams != 2 && streams != 4)
                || iterations == 0
                || !scale.is_finite()
                || scale <= 0.0
            {
                return Err(BadLoopConfig);
            }
            if !(me <= start || (ms >= start && me <= end) || ms >= end) {
                return Err(BadLoopConfig);
            }
            result.mhc = Some(Mhc {
                start: ms,
                end: me,
                streams,
                iterations,
                fixed_identity: *fixed,
                pre_scale: scale,
            });
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn root(v: Value) -> Map<String, Value> {
        match v {
            Value::Object(o) => o,
            _ => panic!("an object"),
        }
    }

    /// Upstream has no walk for the parser; this one pins the admitted loops and
    /// mHC, a null mHC, and the loop count's bounds.
    #[test]
    fn the_released_settings_parse() {
        let doc = json!({
            "loop_settings": { "start": 4, "end": 12, "eval_count": 2, "counts": [2] },
            "mhc": { "start": 6, "end": 10, "streams": 4, "iterations": 3,
                     "fixed_identity": true, "pre_scale": 0.5 }
        });
        let c = parse(&root(doc), 16).expect("the released loops");
        assert_eq!((c.start, c.end, c.count), (4, 12, 2));
        let m = c.mhc.expect("mhc");
        assert_eq!((m.start, m.end, m.streams, m.iterations), (6, 10, 4, 3));
        assert!(m.fixed_identity);
        assert_eq!(m.pre_scale, 0.5);
        let bare = json!({ "loop_settings": { "start": 0, "end": 1, "eval_count": 1, "counts": [1] }, "mhc": null });
        assert_eq!(parse(&root(bare), 16).expect("no mhc").mhc, None);
        let c = c.with_loops(4).expect("four loops");
        assert_eq!(c.count, 4);
        assert_eq!(c.with_loops(0), Err(BadLoops));
        assert_eq!(c.with_loops(5), Err(BadLoops));
    }

    /// Upstream has no walk for the refusals; this one pins each inconsistent
    /// setting.
    #[test]
    fn inconsistent_settings_are_refused() {
        let good = json!({
            "loop_settings": { "start": 4, "end": 12, "eval_count": 2, "counts": [2] },
            "mhc": { "start": 6, "end": 10, "streams": 2, "iterations": 1,
                     "fixed_identity": false }
        });
        let cases = [
            json!({ "loop_settings": { "start": 12, "end": 12, "eval_count": 2, "counts": [2] } }),
            json!({ "loop_settings": { "start": 4, "end": 17, "eval_count": 2, "counts": [2] } }),
            json!({ "loop_settings": { "start": 4, "end": 12, "eval_count": 2, "counts": [3] } }),
            json!({ "loop_settings": { "start": 4, "end": 12, "eval_count": 2, "counts": [2, 2] } }),
            json!({ "loop_settings": { "start": 4, "end": 12, "eval_count": 2, "counts": [2], "use_gate": true } }),
            json!({ "loop_settings": { "start": 4, "end": 12, "eval_count": 2, "counts": [2] },
                    "mhc": { "start": 6, "end": 10, "streams": 3, "iterations": 1 } }),
            json!({ "loop_settings": { "start": 4, "end": 12, "eval_count": 2, "counts": [2] },
                    "mhc": { "start": 6, "end": 10, "streams": 2, "iterations": 0 } }),
            json!({ "loop_settings": { "start": 4, "end": 12, "eval_count": 2, "counts": [2] },
                    "mhc": { "start": 6, "end": 10, "streams": 2, "iterations": 1, "pre_scale": 0 } }),
            json!({ "loop_settings": { "start": 4, "end": 12, "eval_count": 2, "counts": [2] },
                    "mhc": { "start": 6, "end": 10, "streams": 2, "iterations": 1, "extra": 1 } }),
            json!({ "loop_settings": { "start": 4, "end": 12, "eval_count": 2, "counts": [2] },
                    "mhc": { "start": 2, "end": 6, "streams": 2, "iterations": 1 } }),
        ];
        for case in cases {
            assert!(parse(&root(case.clone()), 16).is_err(), "{case}");
        }
        parse(&root(good), 16).expect("the good document");
    }
}
