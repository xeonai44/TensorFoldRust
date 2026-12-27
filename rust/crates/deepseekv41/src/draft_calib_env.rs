//! The served engine's draft pricing: a stored calibration table picked by
//! engine shape (`TF_DSV41_CALIB`), or defaults.
//!
//! Port of `zig/src/families/deepseek_v41/draft/calib_env.zig` (248 lines)
//! and its host tests (`calib_env_test.zig`, 206 lines) against
//! `fixtures/calib-golden.json`.

use std::path::{Path, PathBuf};

use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use tensorfold_core::environment_read::{self, Plain, ReadEnvironment};

use crate::draft_calib_measure::{self, Method};
use crate::draft_costs::{self, Costs};
use crate::draft_depth::{self, Settings as DepthSettings};
use crate::draft_joint;

/// Upstream: `calib_env.zig:10  pub const Mode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Cached,
    Default,
    Real,
    Measure,
    Zig,
}

/// The engine the table was measured on: slots, world, DSpark, the device and
/// weights `id`; context preferred.
///
/// Upstream: `calib_env.zig:13  pub const Shape`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Shape {
    pub slots: u32,
    pub world: u32,
    pub dspark: bool,
    pub context: Option<u64>,
    pub id: u64,
}

/// Upstream: `calib_env.zig:16  pub const Source`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Default,
    Cached,
    Measure,
    Measured,
}

/// Upstream: `calib_env.zig:19  pub const Engine`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Engine {
    Python,
    Zig,
}

/// The module's refusals.
#[derive(Debug)]
pub enum Error {
    InvalidEnvironment,
    Costs(draft_costs::Error),
    Io(std::io::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::InvalidEnvironment => f.write_str("InvalidEnvironment"),
            Error::Costs(e) => e.fmt(f),
            Error::Io(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

impl From<draft_costs::Error> for Error {
    fn from(e: draft_costs::Error) -> Self {
        Error::Costs(e)
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

/// Upstream: `calib_env.zig:22  pub const Loaded`.
#[derive(Clone, Debug)]
pub struct Loaded {
    pub costs: Costs,
    pub source: Source,
    pub path: Option<String>,
}

/// What the environment asks for (strings as read; `None`: unset).
///
/// Upstream: `calib_env.zig:33  pub const Knobs`.
#[derive(Clone, Debug, Default)]
pub struct Knobs {
    pub mode: Option<String>,
    pub dir: Option<String>,
    pub file: Option<String>,
    pub home: Option<String>,
}

impl Knobs {
    /// Upstream: `calib_env.zig:40  fromEnv`.
    #[must_use]
    pub fn from_env() -> Knobs {
        Knobs {
            mode: std::env::var("TF_DSV41_CALIB").ok(),
            dir: std::env::var("TF_DSV41_CALIB_DIR").ok(),
            file: std::env::var("TF_DSV41_CALIB_FILE").ok(),
            home: std::env::var("HOME").ok(),
        }
    }
}

fn trimmed(v: Option<&str>) -> Option<&str> {
    let t = v?.trim_matches([' ', '\t', '\r', '\n']);
    if t.is_empty() {
        None
    } else {
        Some(t)
    }
}

/// Upstream: `calib_env.zig:52  pub fn mode`.
///
/// # Errors
/// [`Error::InvalidEnvironment`] for a word outside the five modes.
pub fn mode(raw: Option<&str>) -> Result<Mode, Error> {
    let parsed = environment_read::parse("TF_DSV41_CALIB", raw)
        .map_err(|_| Error::InvalidEnvironment)?
        .unwrap_or(0);
    Ok(match parsed {
        0 => Mode::Cached,
        1 => Mode::Default,
        2 => Mode::Real,
        3 => Mode::Measure,
        4 => Mode::Zig,
        _ => return Err(Error::InvalidEnvironment),
    })
}

/// The cost table for `want`; `default_rows`: the defaults' row count.
///
/// Upstream: `calib_env.zig:57  pub fn load`.
///
/// # Errors
/// [`Error::InvalidEnvironment`], the table's [`draft_costs::Error`], or the
/// file system's refusal.
pub fn load(k: &Knobs, want: Shape, default_rows: usize) -> Result<Loaded, Error> {
    let m = mode(k.mode.as_deref())?;
    match m {
        Mode::Default => return Ok(defaults(default_rows)),
        Mode::Measure => return Ok(measure(default_rows)),
        Mode::Cached | Mode::Real | Mode::Zig => {}
    }
    if let Some(f) = trimmed(k.file.as_deref()) {
        return Ok(Loaded {
            costs: read_entry(Path::new(f))?,
            source: Source::Cached,
            path: Some(f.to_owned()),
        });
    }
    let Some(dir) = dir_of(k) else {
        return Ok(if m == Mode::Zig {
            measure(default_rows)
        } else {
            defaults(default_rows)
        });
    };
    let engine = if m == Mode::Zig {
        Engine::Zig
    } else {
        Engine::Python
    };
    let Some(path) = pick_of(Path::new(&dir), want, engine)? else {
        return Ok(if m == Mode::Zig {
            measure(default_rows)
        } else {
            defaults(default_rows)
        });
    };
    let costs = read_entry(&path)?;
    Ok(Loaded {
        costs,
        source: Source::Cached,
        path: Some(path.to_string_lossy().into_owned()),
    })
}

/// `TF_DSV41_CALIB_DIR`, else `~/.cache/tensorfold/dsv41-calib`.
///
/// Upstream: `calib_env.zig:75  pub fn dirOf`.
#[must_use]
pub fn dir_of(k: &Knobs) -> Option<String> {
    if let Some(d) = trimmed(k.dir.as_deref()) {
        return Some(d.to_owned());
    }
    let home = trimmed(k.home.as_deref())?;
    Some(format!("{home}/.cache/tensorfold/dsv41-calib"))
}

fn measure(rows: usize) -> Loaded {
    Loaded {
        costs: draft_costs::defaults(rows),
        source: Source::Measure,
        path: None,
    }
}

fn defaults(rows: usize) -> Loaded {
    Loaded {
        costs: draft_costs::defaults(rows),
        source: Source::Default,
        path: None,
    }
}

/// One entry's table as the ranks share it.
///
/// Upstream: `calib_env.zig:90  pub fn readEntry`.
///
/// # Errors
/// The file or table's refusal.
pub fn read_entry(path: &Path) -> Result<Costs, Error> {
    let bytes = std::fs::read(path)?;
    let raw = Costs::parse_json(&bytes)?;
    Ok(shared(&raw))
}

/// `c` after rank 0's share: microsecond ints and back.
///
/// Upstream: `calib_env.zig:98  pub fn shared`.
#[must_use]
pub fn shared(c: &Costs) -> Costs {
    let ints = c.encode();
    Costs::decode(&ints).unwrap_or_else(|_| c.clone())
}

/// The directory's reference-engine `calib-*.json` for `want`'s shape.
///
/// Upstream: `calib_env.zig:114  pub fn pick`.
///
/// # Errors
/// Directory iteration's refusal.
pub fn pick(dir: &Path, want: Shape) -> Result<Option<PathBuf>, Error> {
    pick_of(dir, want, Engine::Python)
}

/// `pick` over one engine's entries.
///
/// Upstream: `calib_env.zig:119  pub fn pickOf`.
///
/// # Errors
/// Directory iteration's refusal.
pub fn pick_of(dir: &Path, want: Shape, engine: Engine) -> Result<Option<PathBuf>, Error> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Ok(None);
    };
    let mut best: Option<PathBuf> = None;
    let mut best_rank: u8 = 0;
    let mut best_time: Vec<u8> = Vec::new();
    for e in entries.flatten() {
        let Ok(kind) = e.file_type() else {
            continue;
        };
        if !kind.is_file() && !kind.is_symlink() {
            continue;
        }
        let name = e.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        if !name.starts_with("calib-") || !name.ends_with(".json") {
            continue;
        }
        let path = dir.join(name);
        let Ok(bytes) = std::fs::read(&path) else {
            continue;
        };
        let Ok(meta) = serde_json::from_slice::<Value>(&bytes) else {
            continue;
        };
        let eng = meta.get("engine").and_then(Value::as_str).unwrap_or("");
        if (eng == "zig") != (engine == Engine::Zig) {
            continue;
        }
        let m = meta.get("meta").and_then(Value::as_object);
        let shape = m
            .and_then(|m| m.get("shape"))
            .and_then(Value::as_object);
        let getu = |k: &str| shape.and_then(|s| s.get(k)).and_then(Value::as_u64).unwrap_or(0);
        let shape_dspark = shape
            .and_then(|s| s.get("dspark"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let shape_context = shape
            .and_then(|s| s.get("context"))
            .and_then(Value::as_u64);
        if getu("world") != u64::from(want.world)
            || getu("slots") < u64::from(want.slots)
            || shape_dspark != want.dspark
            || getu("id") != want.id
        {
            continue;
        }
        if Costs::parse_json(&bytes).is_err() {
            continue;
        }
        let rank: u8 = 1
            + if getu("slots") == u64::from(want.slots) {
                2
            } else {
                0
            }
            + u8::from(want.context.is_some() && shape_context == want.context);
        let time = m
            .and_then(|m| m.get("time"))
            .and_then(Value::as_str)
            .unwrap_or("");
        let t = &time.as_bytes()[..time.len().min(32)];
        let newer = t > best_time.as_slice();
        if best.is_none() || rank > best_rank || (rank == best_rank && newer) {
            best = Some(path);
            best_rank = rank;
            best_time = t.to_vec();
        }
    }
    Ok(best)
}

/// A Zig measurement's file: `calib-zig-<shape SHA-256, 16 hex>.json`.
///
/// Upstream: `calib_env.zig:170  pub fn zigName`.
///
/// # Errors
/// Never fails in this port.
pub fn zig_name(want: Shape) -> String {
    let base = format!(
        "slots={} world={} dspark={} context={}",
        want.slots,
        want.world,
        u8::from(want.dspark),
        want.context.unwrap_or(0)
    );
    let k = if want.id == 0 {
        base
    } else {
        format!("{base} id={:x}", want.id)
    };
    let mut h = Sha256::new();
    h.update(k.as_bytes());
    let digest = h.finalize();
    let hex: String = digest[..8].iter().map(|b| format!("{b:02x}")).collect();
    format!("calib-zig-{hex}.json")
}

/// What a Zig measurement stores beside its table.
///
/// Upstream: `calib_env.zig:184  pub const Record`.
#[derive(Clone, Debug)]
pub struct Record {
    pub method: Method,
    pub seconds: f64,
    pub kept: Vec<f64>,
    pub tokens: usize,
}

impl Default for Record {
    fn default() -> Record {
        Record {
            method: Method::default(),
            seconds: 0.0,
            kept: Vec::new(),
            tokens: 0,
        }
    }
}

fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

fn utc_time(secs: i64) -> String {
    let secs = secs.max(0);
    let days = secs / 86_400;
    let rem = secs % 86_400;
    let (y, m, d) = civil_from_days(days);
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}",
        rem / 3600,
        (rem % 3600) / 60,
        rem % 60
    )
}

/// Writes `c` for `want` into `dir` as `zig_name` atomically; returns its path;
/// `now_s` stamps `meta.time`.
///
/// Upstream: `calib_env.zig:196  pub fn store`.
///
/// # Errors
/// The file system's refusal.
pub fn store(
    dir: &str,
    want: Shape,
    c: &Costs,
    rec: &Record,
    now_s: i64,
) -> Result<String, Error> {
    std::fs::create_dir_all(dir)?;
    let name = zig_name(want);
    let path = Path::new(dir).join(&name);
    let tmp = format!("{}.{}.tmp", path.display(), std::process::id());
    let m = &rec.method;
    let shape = json!({
        "slots": want.slots,
        "world": want.world,
        "dspark": want.dspark,
        "context": want.context,
        "id": want.id,
    });
    let meta = json!({
        "shape": shape,
        "time": utc_time(now_s),
        "method": {
            "reps": m.reps,
            "warm": m.warm,
            "stat": match m.stat { draft_calib_measure::Stat::Median => "median", draft_calib_measure::Stat::Min => "min" },
            "recheck": m.recheck,
            "shape": match m.shape { draft_calib_measure::Shape::Raw => "raw", draft_calib_measure::Shape::Fit => "fit" },
            "cycle": m.cycle,
            "deep": m.deep,
        },
        "seconds": rec.seconds,
        "kept_rank0": rec.kept,
        "prompt_tokens": rec.tokens,
        "engine": "zig",
    });
    let doc = json!({
        "verify": c.verify,
        "draft": c.draft,
        "slot": c.slot,
        "engine": "zig",
        "meta": meta,
    });
    let bytes = serde_json::to_string(&doc).map_err(std::io::Error::other)?;
    if let Err(e) = std::fs::write(&tmp, &bytes) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e.into());
    }
    if let Err(e) = std::fs::rename(&tmp, &path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e.into());
    }
    Ok(path.to_string_lossy().into_owned())
}

/// `TF_DSV41_DRAFT_PLAIN_STREAMS`' largest value: the most slots a server
/// runs.
///
/// Upstream: `calib_env.zig:238  pub const max_plain_streams`.
pub const MAX_PLAIN_STREAMS: usize = 16;

fn value<T: Plain, E: ReadEnvironment + ?Sized>(
    env: &E,
    name: &str,
    default: T,
) -> Result<T, Error> {
    let raw = env.get(name);
    let parsed = environment_read::parse(name, raw.as_deref())
        .map_err(|_| Error::InvalidEnvironment)?;
    Ok(match parsed {
        Some(n) => T::decode(n),
        None => default,
    })
}

/// The depth's knobs (`TF_DSV41_DEPTH`, `_DRAFT_DEPTH`, `_DRAFT_SKIP`,
/// `_DEPTH_JOINT`, `_DEPTH_FAIR`, `_DEPTH_HOST_MS`, rows cap, code accept,
/// plain streams).
///
/// Upstream: `calib_env.zig:242  pub fn depthSettings`.
///
/// # Errors
/// [`Error::InvalidEnvironment`] for a malformed knob.
pub fn depth_settings<E: ReadEnvironment + ?Sized>(env: &E) -> Result<DepthSettings, Error> {
    let mut s = DepthSettings::default();
    s.code_accept = value(env, "TF_DSV41_CODE_ACCEPT", s.code_accept)?;
    if s.code_accept {
        s.context_bucket = value(env, "TF_DSV41_GRAPH_BUCKET", s.context_bucket)?;
    }
    let mode: u64 = value(env, "TF_DSV41_DEPTH", 0u64)?;
    s.mode = match mode {
        0 => draft_depth::Mode::Cost,
        1 => draft_depth::Mode::Static,
        _ => return Err(Error::InvalidEnvironment),
    };
    s.cap = value(
        env,
        "TF_DSV41_DRAFT_DEPTH",
        if s.mode == draft_depth::Mode::Cost {
            5usize
        } else {
            3usize
        },
    )?;
    s.skip = value(env, "TF_DSV41_DRAFT_SKIP", s.skip)?;
    s.joint = value::<u64, _>(env, "TF_DSV41_DEPTH_JOINT", u64::from(s.joint))? as u8;
    if s.joint > 2 {
        return Err(Error::InvalidEnvironment);
    }
    s.fair = value(env, "TF_DSV41_DEPTH_FAIR", draft_joint::FAIR)?;
    s.host_ms = value(env, "TF_DSV41_DEPTH_HOST_MS", draft_joint::HOST_MS)?;
    if let Some(v) = value::<Option<u64>, _>(env, "TF_DSV41_GRAPH_ROWS_MAX", None)? {
        s.max_rows = v.clamp(1, draft_costs::MAX_ROWS as u64);
    }
    s.plain_streams = value(env, "TF_DSV41_DRAFT_PLAIN_STREAMS", s.plain_streams)?;
    Ok(s)
}

/// Upstream: `calib_env.zig:261  pub fn env`.
#[must_use]
pub fn env(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

/// `depth_settings` for a pass of `block` drafts: the cost depth's default cap
/// is the block when past 5.
///
/// Upstream: `calib_env.zig:266  pub fn depthSettingsFor`.
///
/// # Errors
/// As [`depth_settings`].
pub fn depth_settings_for<E: ReadEnvironment + ?Sized>(
    env: &E,
    block: usize,
) -> Result<DepthSettings, Error> {
    let mut s = depth_settings(env)?;
    let raw = env.get("TF_DSV41_DRAFT_DEPTH");
    if s.mode == draft_depth::Mode::Cost && trimmed(raw.as_deref()).is_none() {
        s.cap = s.cap.max(block.min(15));
    }
    Ok(s)
}

/// `TF_DSV41_DRAFT_PLAIN_STREAMS` as `depth_settings` reads it (set and
/// non-blank).
///
/// Upstream: `calib_env.zig:275  pub fn plainStreamsSet`.
#[must_use]
pub fn plain_streams_set() -> bool {
    let raw = std::env::var("TF_DSV41_DRAFT_PLAIN_STREAMS").ok();
    trimmed(raw.as_deref()).is_some()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicU64, Ordering};

    const GOLDEN: &str = include_str!("../fixtures/calib-golden.json");

    struct Env(HashMap<String, String>);

    impl ReadEnvironment for Env {
        fn get(&self, name: &str) -> Option<String> {
            self.0.get(name).cloned()
        }
    }

    impl Env {
        fn new(pairs: &[(&str, &str)]) -> Env {
            Env(
                pairs
                    .iter()
                    .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
                    .collect(),
            )
        }
    }

    struct TmpDir(PathBuf);

    impl TmpDir {
        fn new() -> TmpDir {
            static N: AtomicU64 = AtomicU64::new(0);
            let p = std::env::temp_dir().join(format!(
                "tf-dsv41-calib-{}-{}",
                std::process::id(),
                N.fetch_add(1, Ordering::Relaxed)
            ));
            let _ = std::fs::remove_dir_all(&p);
            std::fs::create_dir_all(&p).expect("tmp dir");
            TmpDir(p)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TmpDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn num(v: &Value) -> f64 {
        v.as_f64().expect("number")
    }

    /// Mirrors `calib_env_test.zig:18  test "a served cached calibration: the entry, the shared table and every depth choice equal Python's"`.
    #[test]
    fn a_served_cached_calibration_equals_pythons() {
        let parsed: Value = serde_json::from_str(GOLDEN).expect("golden");
        let tmp = TmpDir::new();
        for f in parsed["files"].as_array().expect("files") {
            let name = f["name"].as_str().expect("name");
            let content = serde_json::to_string(&f["content"]).expect("content");
            std::fs::write(tmp.path().join(name), content).expect("write");
        }
        let w = &parsed["want"];
        let want = Shape {
            slots: w["slots"].as_u64().expect("slots") as u32,
            world: w["world"].as_u64().expect("world") as u32,
            dspark: w["dspark"].as_bool().expect("dspark"),
            context: w["context"].as_u64(),
            id: 0,
        };
        let got = load(
            &Knobs {
                dir: Some(tmp.path().to_string_lossy().into_owned()),
                ..Knobs::default()
            },
            want,
            16,
        )
        .expect("load");
        assert_eq!(Source::Cached, got.source);
        assert_eq!(
            parsed["pick"].as_str().expect("pick"),
            Path::new(got.path.as_deref().expect("path"))
                .file_name()
                .and_then(|s| s.to_str())
                .expect("basename")
        );
        let c = &parsed["costs"];
        let verify = c["verify"].as_array().expect("verify");
        assert_eq!(verify.len(), got.costs.verify.len());
        for (x, &y) in verify.iter().zip(&got.costs.verify) {
            assert_eq!(num(x), y);
        }
        assert_eq!(num(&c["draft"]), got.costs.draft);
        assert_eq!(num(&c["slot"]), got.costs.slot);
        let mut trees = 0usize;
        for ask in parsed["asks"].as_array().expect("asks") {
            let mut d = draft_depth::Depth::new(got.costs.clone(), 5, DepthSettings::default());
            let conf: Vec<f64> = ask["conf"]
                .as_array()
                .expect("conf")
                .iter()
                .map(num)
                .collect();
            let most = ask["most"].as_u64().expect("most") as usize;
            let first = ask["first"].as_u64().map(|x| x as u32);
            if let Some(sv) = ask.get("sibs") {
                let sibs: Vec<f64> = sv.as_array().expect("sibs").iter().map(num).collect();
                let t = d
                    .choose_tree(
                        0,
                        &conf,
                        most,
                        &sibs,
                        true,
                        first,
                        draft_tree_dup(),
                        4,
                    )
                    .unwrap();
                assert_eq!(ask["k"].as_u64().expect("k") as usize, t.k);
                for (l, &g) in ask["lens"]
                    .as_array()
                    .expect("lens")
                    .iter()
                    .zip(t.lens.iter())
                {
                    assert_eq!(l.as_u64().expect("lens") as usize, g);
                }
                trees += 1;
            } else {
                assert_eq!(
                    ask["k"].as_u64().expect("k") as usize,
                    d.choose(0, &conf, most, true, first).unwrap()
                );
            }
        }
        assert!(trees > 0);
    }

    fn draft_tree_dup() -> crate::draft_tree::Dup {
        crate::draft_tree::Dup {
            ms: 0.4,
            rows: true,
        }
    }

    /// Mirrors `calib_env_test.zig:68  test "no entry for this engine: the defaults; more slots fit; a named file wins; the modes"`.
    #[test]
    fn no_entry_defaults_more_slots_fit_named_file_wins_and_modes() {
        let tmp = TmpDir::new();
        let root = tmp.path().to_string_lossy().into_owned();
        let want = Shape {
            slots: 1,
            world: 2,
            dspark: true,
            ..Shape::default()
        };
        let none = load(
            &Knobs {
                dir: Some(root.clone()),
                ..Knobs::default()
            },
            want,
            16,
        )
        .expect("load");
        assert_eq!(Source::Default, none.source);
        assert_eq!(42.0, none.costs.verify[0]);
        std::fs::write(
            tmp.path().join("calib-x.json"),
            r#"{"verify": [20.0004999, 25.0005], "draft": 3.0, "meta": {"shape": {"slots": 1, "world": 1, "dspark": true}}}"#,
        )
        .unwrap();
        let wrong = load(
            &Knobs {
                dir: Some(root.clone()),
                ..Knobs::default()
            },
            want,
            16,
        )
        .expect("load");
        assert_eq!(Source::Default, wrong.source);
        let named = load(
            &Knobs {
                dir: Some(root.clone()),
                file: Some(tmp.path().join("calib-x.json").to_string_lossy().into_owned()),
                ..Knobs::default()
            },
            want,
            16,
        )
        .expect("load");
        assert_eq!(vec![20.0, 25.0], named.costs.verify);
        let dflt = load(
            &Knobs {
                mode: Some("Default".to_owned()),
                dir: Some(root.clone()),
                ..Knobs::default()
            },
            want,
            16,
        )
        .expect("load");
        assert_eq!(Source::Default, dflt.source);
        std::fs::write(
            tmp.path().join("calib-p.json"),
            r#"{"verify": [21.0, 26.0], "draft": 3.6, "meta": {"shape": {"slots": 4, "world": 2, "dspark": true}, "time": "2026-10-07T12:00:00"}}"#,
        )
        .unwrap();
        std::fs::write(
            tmp.path().join("calib-q.json"),
            r#"{"verify": [22.0, 27.0], "draft": 3.6, "meta": {"shape": {"slots": 4, "world": 2, "dspark": true}, "time": "2026-10-06T12:00:00"}}"#,
        )
        .unwrap();
        let served = load(
            &Knobs {
                mode: Some("real".to_owned()),
                dir: Some(root.clone()),
                ..Knobs::default()
            },
            want,
            16,
        )
        .expect("load");
        assert_eq!(
            "calib-p.json",
            Path::new(served.path.as_deref().unwrap()).file_name().unwrap()
        );
        assert!(matches!(
            load(
                &Knobs {
                    mode: Some("measured".to_owned()),
                    ..Knobs::default()
                },
                want,
                16
            ),
            Err(Error::InvalidEnvironment)
        ));
    }

    /// Mirrors `calib_env_test.zig:107  test "code acceptance is default off and rejects invalid flags"`.
    #[test]
    fn code_acceptance_is_default_off_and_rejects_invalid_flags() {
        assert!(!depth_settings(&Env::new(&[])).unwrap().code_accept);
        assert!(
            depth_settings(&Env::new(&[("TF_DSV41_CODE_ACCEPT", "on")]))
                .unwrap()
                .code_accept
        );
        assert!(matches!(
            depth_settings(&Env::new(&[("TF_DSV41_CODE_ACCEPT", "maybe")])),
            Err(Error::InvalidEnvironment)
        ));
    }

    /// Mirrors `calib_env_test.zig:118  test "the depth's knobs read as Python's"`.
    #[test]
    fn the_depths_knobs_read_as_pythons() {
        let d = depth_settings(&Env::new(&[])).unwrap();
        assert!(
            d.mode == draft_depth::Mode::Cost
                && d.cap == 5
                && d.skip
                && d.joint == 1
        );
        let s = depth_settings(&Env::new(&[
            ("TF_DSV41_DEPTH", "static"),
            ("TF_DSV41_DRAFT_SKIP", "off"),
            ("TF_DSV41_DEPTH_JOINT", "2"),
            ("TF_DSV41_DEPTH_FAIR", "1.5"),
            ("TF_DSV41_GRAPH_ROWS_MAX", "32"),
        ]))
        .unwrap();
        assert!(
            s.mode == draft_depth::Mode::Static
                && s.cap == 3
                && !s.skip
                && s.joint == 2
                && s.fair == 1.5
                && s.max_rows == 32
        );
        assert!(matches!(
            depth_settings(&Env::new(&[("TF_DSV41_DRAFT_DEPTH", "16")])),
            Err(Error::InvalidEnvironment)
        ));
        assert!(matches!(
            depth_settings(&Env::new(&[("TF_DSV41_DEPTH_JOINT", "3")])),
            Err(Error::InvalidEnvironment)
        ));
    }

    /// Mirrors `calib_env_test.zig:134  test "draft graph knobs retain blank defaults, trimming and row clamps"`.
    #[test]
    fn draft_graph_knobs_retain_blank_defaults_trimming_and_row_clamps() {
        let low = depth_settings(&Env::new(&[
            ("TF_DSV41_CODE_ACCEPT", "on"),
            ("TF_DSV41_GRAPH_BUCKET", " 1024 "),
            ("TF_DSV41_GRAPH_ROWS_MAX", "0"),
        ]))
        .unwrap();
        assert_eq!(1024, low.context_bucket);
        assert_eq!(1, low.max_rows);
        assert_eq!(
            64,
            depth_settings(&Env::new(&[("TF_DSV41_GRAPH_ROWS_MAX", "128")]))
                .unwrap()
                .max_rows
        );
        let blank = depth_settings(&Env::new(&[
            ("TF_DSV41_CODE_ACCEPT", "on"),
            ("TF_DSV41_GRAPH_BUCKET", " "),
            ("TF_DSV41_GRAPH_ROWS_MAX", "\t"),
        ]))
        .unwrap();
        assert_eq!(2048, blank.context_bucket);
        assert_eq!(64, blank.max_rows);
    }

    /// Mirrors `calib_env_test.zig:149  test "a block past 5 raises the cost depth's default cap to it; a set depth or the static mode keep theirs"`.
    #[test]
    fn a_block_past_5_raises_the_cost_depths_default_cap() {
        assert_eq!(5, depth_settings_for(&Env::new(&[]), 5).unwrap().cap);
        assert_eq!(7, depth_settings_for(&Env::new(&[]), 7).unwrap().cap);
        assert_eq!(5, depth_settings_for(&Env::new(&[]), 3).unwrap().cap);
        assert_eq!(
            4,
            depth_settings_for(&Env::new(&[("TF_DSV41_DRAFT_DEPTH", "4")]), 7)
                .unwrap()
                .cap
        );
        assert_eq!(
            3,
            depth_settings_for(&Env::new(&[("TF_DSV41_DEPTH", "static")]), 7)
                .unwrap()
                .cap
        );
    }

    /// Mirrors `calib_env_test.zig:160  test "TF_DSV41_CALIB=measure / zig: the engine measures; a stored Zig table is read back by zig only"`.
    #[test]
    fn measure_zig_and_stored_zig_table_round_trip() {
        let tmp = TmpDir::new();
        let root = tmp.path().to_string_lossy().into_owned();
        let want = Shape {
            slots: 4,
            world: 2,
            dspark: true,
            context: Some(1_048_576),
            id: 0,
        };
        let m = load(
            &Knobs {
                mode: Some("Measure".to_owned()),
                dir: Some(root.clone()),
                ..Knobs::default()
            },
            want,
            64,
        )
        .expect("load");
        assert_eq!(Source::Measure, m.source);
        assert_eq!(64, m.costs.verify.len());
        let none = load(
            &Knobs {
                mode: Some("zig".to_owned()),
                dir: Some(root.clone()),
                ..Knobs::default()
            },
            want,
            64,
        )
        .expect("load");
        assert_eq!(Source::Measure, none.source);
        std::fs::write(
            tmp.path().join("calib-py.json"),
            r#"{"verify": [21.0, 26.0], "draft": 3.6, "meta": {"shape": {"slots": 4, "world": 2, "dspark": true}, "time": "2026-10-07T12:00:00"}}"#,
        )
        .unwrap();
        let c = Costs {
            verify: vec![20.0004999, 24.5, 24.25, 30.0],
            draft: 3.5005,
            slot: 0.611,
        };
        let path = store(
            &root,
            want,
            &c,
            &Record {
                method: Method::default(),
                seconds: 7.25,
                kept: vec![20.0, 24.4],
                tokens: 201,
            },
            1_791_504_000,
        )
        .expect("store");
        let name = zig_name(want);
        assert!(name.starts_with("calib-zig-") && name.len() == "calib-zig-.json".len() + 16);
        assert_eq!(
            name,
            Path::new(&path).file_name().unwrap().to_str().unwrap()
        );
        let z = load(
            &Knobs {
                mode: Some("zig".to_owned()),
                dir: Some(root.clone()),
                ..Knobs::default()
            },
            want,
            64,
        )
        .expect("load");
        assert_eq!(Source::Cached, z.source);
        assert_eq!(
            name,
            Path::new(z.path.as_deref().unwrap())
                .file_name()
                .unwrap()
                .to_str()
                .unwrap()
        );
        assert_eq!(vec![20.0, 24.5, 24.25, 30.0], z.costs.verify);
        assert_eq!(3.5, z.costs.draft);
        assert_eq!(0.611, z.costs.slot);
        let py = load(
            &Knobs {
                mode: Some("cached".to_owned()),
                dir: Some(root.clone()),
                ..Knobs::default()
            },
            want,
            64,
        )
        .expect("load");
        assert_eq!(
            "calib-py.json",
            Path::new(py.path.as_deref().unwrap())
                .file_name()
                .unwrap()
                .to_str()
                .unwrap()
        );
        let real = load(
            &Knobs {
                mode: Some("real".to_owned()),
                dir: Some(root.clone()),
                ..Knobs::default()
            },
            Shape {
                slots: 1,
                world: 2,
                dspark: true,
                ..Shape::default()
            },
            64,
        )
        .expect("load");
        assert_eq!(
            "calib-py.json",
            Path::new(real.path.as_deref().unwrap())
                .file_name()
                .unwrap()
                .to_str()
                .unwrap()
        );
        let bytes = std::fs::read(tmp.path().join(&name)).expect("read");
        let f: Value = serde_json::from_slice(&bytes).expect("stored json");
        assert_eq!("zig", f["engine"].as_str().unwrap());
        assert_eq!("2026-10-09T00:00:00", f["meta"]["time"].as_str().unwrap());
        assert_eq!(1_048_576, f["meta"]["shape"]["context"].as_u64().unwrap());
        assert_eq!("median", f["meta"]["method"]["stat"].as_str().unwrap());
        let other = load(
            &Knobs {
                mode: Some("zig".to_owned()),
                dir: Some(root.clone()),
                ..Knobs::default()
            },
            Shape {
                slots: 4,
                world: 1,
                dspark: true,
                ..Shape::default()
            },
            64,
        )
        .expect("load");
        assert_eq!(Source::Measure, other.source);
    }

    /// Mirrors `plain_streams_test.zig:22  test "TF_DSV41_DRAFT_PLAIN_STREAMS: 0 when unset, 0 to 16 taken, anything else refused by name"`.
    #[test]
    fn plain_streams_knob_parses_and_refuses_out_of_range() {
        assert_eq!(0, depth_settings(&Env::new(&[])).unwrap().plain_streams);
        for (raw, want) in [("0", 0usize), ("3", 3), (" 16 ", 16)] {
            assert_eq!(
                want,
                depth_settings(&Env::new(&[("TF_DSV41_DRAFT_PLAIN_STREAMS", raw)]))
                    .unwrap()
                    .plain_streams
            );
        }
        for raw in ["17", "4294967296", "18446744073709551616", "-1", "oops", "3x"] {
            assert!(matches!(
                depth_settings(&Env::new(&[("TF_DSV41_DRAFT_PLAIN_STREAMS", raw)])),
                Err(Error::InvalidEnvironment)
            ));
        }
    }
}
