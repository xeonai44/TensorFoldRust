//! Measured CUDA window prices in the shared build/chip/model cache; no
//! request-time calibration.
//!
//! Port of `zig/src/families/qwen3_5/cuda_window_costs.zig` (61 lines). The
//! module has no inline tests; port-added walks pin the record digest, validity
//! and acceptance rules and the hit/miss/reference-drift resolve path over an
//! explicit temp cache root.
//!
//! Labelled adaptations:
//! - Zig's `std.Io`/allocator parameters are omitted; the awake clock is the
//!   [`Clock`] trait from `cuda_startup_profile` and the explicit cache root is
//!   `Option<&Path>`.
//! - `sampler.run()` is the [`Sampler`] trait (upstream's `anytype` sampler),
//!   returning the sampler's own error as `ResolveError::Sampler`.
//! - The `extern struct Record` is a `#[repr(C)]` Rust record with the same
//!   field order/size (schema, rows, key, ms, digest) serialized explicitly
//!   field-by-field (native endian) instead of `@memcpy` over raw bytes, so no
//!   `unsafe` is needed; files keep the shared `TFWC2\n` envelope.
//! - `root == None` uses `tensorfold_lanes::cost_cache::load/save`; an explicit
//!   root reads/writes the same envelope in that directory for tests.

use std::path::{Path, PathBuf};

use tensorfold_lanes::cost_rule;
use tensorfold_lanes::cost_cache;

use crate::cuda_startup_profile::{Clock, Times};

/// Upstream: `cuda_window_costs.zig:6  pub const most`.
pub const MOST: usize = 64;
/// Shared cache envelope magic (upstream `cost_cache.zig:8 magic`).
pub const MAGIC: &[u8; 6] = b"TFWC2\n";

/// Upstream: `cuda_window_costs.zig:7  pub const Keys`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Keys {
    pub current: [u8; 32],
    pub reference: [u8; 32],
}

/// Upstream: `cuda_window_costs.zig:8  pub const Measured`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Measured {
    pub ms: [f64; MOST],
    pub phases: Times,
}

impl Default for Measured {
    fn default() -> Measured {
        Measured {
            ms: [0.0; MOST],
            phases: Times::default(),
        }
    }
}

/// Upstream: `cuda_window_costs.zig:9  pub const Result`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Resolved {
    pub measured: Measured,
    pub hit: bool,
    pub retried: bool,
}

/// Upstream: `cuda_window_costs.zig:10  pub const Record`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Record {
    pub schema: u32,
    pub rows: u32,
    pub key: [u8; 32],
    pub ms: [f64; MOST],
    pub digest: [u8; 32],
}

impl tensorfold_lanes::cost_cache::Pod for Record {}

impl Default for Record {
    fn default() -> Record {
        Record {
            schema: 1,
            rows: 0,
            key: [0; 32],
            ms: [0.0; MOST],
            digest: [0; 32],
        }
    }
}

impl Record {
    /// The pre-digest bytes of the record: schema, rows, key and ms in
    /// native-endian exact field order (upstream
    /// `std.mem.asBytes(&value)[0..@offsetOf(Record, "digest")]`).
    fn prefix_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(std::mem::size_of::<Record>());
        out.extend_from_slice(&self.schema.to_ne_bytes());
        out.extend_from_slice(&self.rows.to_ne_bytes());
        out.extend_from_slice(&self.key);
        for m in &self.ms {
            out.extend_from_slice(&m.to_ne_bytes());
        }
        out
    }

    /// The whole record in its `#[repr(C)]` native-endian layout.
    fn encode(&self) -> Vec<u8> {
        let mut out = self.prefix_bytes();
        out.extend_from_slice(&self.digest);
        out
    }

    /// Decode a record from the cache's native-endian bytes; `None` when the
    /// length is wrong.
    fn from_bytes(bytes: &[u8]) -> Option<Record> {
        if bytes.len() != MAGIC.len() + std::mem::size_of::<Record>() {
            return None;
        }
        if &bytes[..MAGIC.len()] != MAGIC {
            return None;
        }
        let body = &bytes[MAGIC.len()..];
        let take_u32 = |at: usize| -> u32 {
            let mut b = [0u8; 4];
            b.copy_from_slice(&body[at..at + 4]);
            u32::from_ne_bytes(b)
        };
        let schema = take_u32(0);
        let rows = take_u32(4);
        let mut key = [0u8; 32];
        key.copy_from_slice(&body[8..40]);
        let mut ms = [0.0f64; MOST];
        for (i, m) in ms.iter_mut().enumerate() {
            let at = 40 + i * 8;
            let mut b = [0u8; 8];
            b.copy_from_slice(&body[at..at + 8]);
            *m = f64::from_ne_bytes(b);
        }
        let digest_at = 40 + MOST * 8;
        let mut digest_bytes = [0u8; 32];
        digest_bytes.copy_from_slice(&body[digest_at..digest_at + 32]);
        let record = Record {
            schema,
            rows,
            key,
            ms,
            digest: digest_bytes,
        };
        debug_assert_eq!(body.len(), std::mem::size_of::<Record>());
        Some(record)
    }
}

/// Upstream: `cuda_window_costs.zig:12  pub fn keys`.
#[must_use]
pub fn keys(exe: &[u8], parts: &[&str]) -> Keys {
    Keys {
        current: cost_cache::build_key(exe, parts),
        reference: cost_cache::reference_key(parts),
    }
}

/// Upstream: `cuda_window_costs.zig:16  pub fn valid`.
#[must_use]
pub fn valid(ms: &[f64]) -> bool {
    if ms.is_empty() || ms.len() > MOST {
        return false;
    }
    ms.iter().all(|m| *m > 0.0 && m.is_finite())
}

/// Upstream: `cuda_window_costs.zig:22  pub fn record`.
#[must_use]
pub fn record(key: [u8; 32], rows: u32, ms: [f64; MOST]) -> Record {
    let mut value = Record {
        schema: 1,
        rows,
        key,
        ms,
        digest: [0; 32],
    };
    value.digest = digest(&value.prefix_bytes());
    value
}

fn digest(bytes: &[u8]) -> [u8; 32] {
    use tensorfold_core::sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(bytes);
    let out = h.finalize();
    let mut d = [0u8; 32];
    d.copy_from_slice(&out);
    d
}

/// Upstream: `cuda_window_costs.zig:28  pub fn accepted`.
#[must_use]
pub fn accepted(value: &Record, key: [u8; 32], rows: u32) -> bool {
    if value.schema != 1 || value.rows != rows || rows == 0 || rows as usize > MOST || value.key != key {
        return false;
    }
    let n = rows as usize;
    if !valid(&value.ms[..n]) {
        return false;
    }
    // upstream: every trailing slot must be the canonical zero bit pattern
    if value.ms[n..].iter().any(|m| m.to_bits() != 0) {
        return false;
    }
    let expected = record(key, rows, value.ms);
    value.digest == expected.digest
}

fn hex(k: &[u8; 32]) -> String {
    k.iter().map(|b| format!("{b:02x}")).collect()
}

fn cache_path(key: &[u8; 32], root: Option<&Path>) -> Option<PathBuf> {
    match root {
        Some(dir) => Some(dir.join(format!("{}.bin", hex(key)))),
        None => std::env::var_os("HOME")
            .map(|home| PathBuf::from(home).join(format!(".cache/tensorfold/window-costs/{}.bin", hex(key)))),
    }
}

/// Explicit-root/global cache read (upstream `cost_cache.zig:73  loadAt`).
pub fn load_at(key: &[u8; 32], root: Option<&Path>) -> Option<Record> {
    match root {
        None => cost_cache::load::<Record>(key),
        Some(_) => {
            let bytes = std::fs::read(cache_path(key, root)?).ok()?;
            if bytes.len() > 1 << 20 {
                return None;
            }
            Record::from_bytes(&bytes)
        }
    }
}

/// Explicit-root/global cache write (upstream `cost_cache.zig:143  saveAt`).
pub fn save_at(key: &[u8; 32], value: &Record, root: Option<&Path>) {
    match root {
        None => cost_cache::save(key, value),
        Some(_) => {
            let Some(path) = cache_path(key, root) else {
                return;
            };
            if let Some(dir) = path.parent() {
                let _ = std::fs::create_dir_all(dir);
            }
            let bytes = [MAGIC.as_slice(), &value.encode()].concat();
            let temp = path.with_extension(format!("{}.tmp", std::process::id()));
            if std::fs::write(&temp, &bytes).is_err() {
                return;
            }
            if std::fs::rename(&temp, &path).is_err() {
                let _ = std::fs::remove_file(&temp);
            }
        }
    }
}

/// The sampler upstream takes as `anytype`: one full measurement pass.
pub trait Sampler {
    type Error;
    fn run(&mut self) -> Result<Measured, Self::Error>;
}

/// Why resolving a table failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolveError<E> {
    UnsupportedWindowCosts,
    InvalidWindowMeasurements,
    Sampler(E),
}

impl<E: std::fmt::Display> std::fmt::Display for ResolveError<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ResolveError::UnsupportedWindowCosts => f.write_str("UnsupportedWindowCosts"),
            ResolveError::InvalidWindowMeasurements => f.write_str("InvalidWindowMeasurements"),
            ResolveError::Sampler(e) => e.fmt(f),
        }
    }
}

impl<E: std::fmt::Debug + std::fmt::Display> std::error::Error for ResolveError<E> {}

/// Upstream: `cuda_window_costs.zig:33  pub fn resolve`.
///
/// # Errors
/// [`ResolveError::UnsupportedWindowCosts`] for `rows` outside `1..=MOST`,
/// [`ResolveError::InvalidWindowMeasurements`] when a pass has any
/// non-positive/non-finite width or a missing width, or the sampler's own
/// refusal.
pub fn resolve<C, S>(
    clock: &C,
    identity: Option<&Keys>,
    rows: u32,
    root: Option<&Path>,
    sampler: &mut S,
) -> Result<Resolved, ResolveError<S::Error>>
where
    C: Clock + ?Sized,
    S: Sampler,
{
    if rows == 0 || rows as usize > MOST {
        return Err(ResolveError::UnsupportedWindowCosts);
    }
    let n = rows as usize;
    let started = clock.now_ns();
    if let Some(id) = identity {
        if let Some(kept) = load_at(&id.current, root) {
            if accepted(&kept, id.current, rows) {
                return Ok(Resolved {
                    measured: Measured {
                        ms: kept.ms,
                        phases: Times {
                            calibration: (clock.now_ns() - started).max(0),
                            ..Times::default()
                        },
                    },
                    hit: true,
                    retried: false,
                });
            }
        }
    }
    let mut measured = sampler.run().map_err(ResolveError::Sampler)?;
    if !valid(&measured.ms[..n]) {
        return Err(ResolveError::InvalidWindowMeasurements);
    }
    measured.ms[n..].fill(0.0);
    let mut retried = false;
    if let Some(id) = identity {
        if let Some(reference) = load_at(&id.reference, root) {
            if accepted(&reference, id.reference, rows)
                && cost_rule::drifted(&measured.ms[..n], &reference.ms[..n])
            {
                let again = sampler.run().map_err(ResolveError::Sampler)?;
                if !valid(&again.ms[..n]) {
                    return Err(ResolveError::InvalidWindowMeasurements);
                }
                for (m, next) in measured.ms[..n].iter_mut().zip(again.ms[..n].iter()) {
                    *m = m.min(*next);
                }
                measured.phases.add(again.phases);
                retried = true;
            }
        }
    }
    if let Some(id) = identity {
        save_at(&id.current, &record(id.current, rows, measured.ms), root);
        save_at(&id.reference, &record(id.reference, rows, measured.ms), root);
    }
    measured.phases.calibration = (clock.now_ns() - started
        - measured.phases.reserve
        - measured.phases.warmups
        - measured.phases.load)
        .max(0);
    Ok(Resolved {
        measured,
        hit: false,
        retried,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    struct TempRoot(PathBuf);

    impl TempRoot {
        fn new(name: &str) -> TempRoot {
            let dir = std::env::temp_dir().join(format!(
                "tf-qwen35-window-costs-{name}-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            std::fs::create_dir_all(&dir).unwrap();
            TempRoot(dir)
        }
    }

    impl Drop for TempRoot {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    struct StepClock(i128);
    impl Clock for StepClock {
        fn now_ns(&self) -> i128 {
            self.0
        }
    }

    fn ms(values: &[f64]) -> [f64; MOST] {
        let mut out = [0.0; MOST];
        out[..values.len()].copy_from_slice(values);
        out
    }

    /// Port-added: `valid`, `record` and `accepted` mirror
    /// `cuda_window_costs.zig:16-31` (shape, finite positive times, zero
    /// padding, schema/rows/key and digest checks).
    #[test]
    fn the_record_digest_and_acceptance_rules() {
        assert!(!valid(&[]));
        assert!(!valid(&[0.0]));
        assert!(!valid(&[f64::NAN]));
        assert!(!valid(&[f64::INFINITY]));
        assert!(!valid(&[-1.0]));
        assert!(valid(&[1.0, 2.0]));
        assert!(!valid(&[1.0; MOST + 1]));
        let key = [7u8; 32];
        let r = record(key, 2, ms(&[1.5, 2.5]));
        assert!(accepted(&r, key, 2));
        assert!(!accepted(&r, [8u8; 32], 2));
        assert!(!accepted(&r, key, 1));
        assert!(!accepted(&r, key, 0));
        assert!(!accepted(&r, key, 65));
        let mut bad = r;
        bad.schema = 2;
        assert!(!accepted(&bad, key, 2));
        let mut bad = r;
        bad.ms[2] = -0.0; // non-canonical trailing zero bits
        assert!(!accepted(&bad, key, 2));
        let mut bad = r;
        bad.ms[0] = 9.0;
        assert!(!accepted(&bad, key, 2));
        let mut bad = r;
        bad.rows = 3;
        assert!(!accepted(&bad, key, 2));
        let bytes = r.encode();
        let decoded = Record::from_bytes(&[MAGIC.as_slice(), &bytes].concat()).unwrap();
        assert_eq!(decoded, r);
        assert!(Record::from_bytes(&bytes).is_none());
        assert_eq!(std::mem::size_of::<Record>(), 4 + 4 + 32 + MOST * 8 + 32);
        assert_eq!(keys(b"exe", &["a"]).reference, cost_cache::reference_key(&["a"]));
        assert_eq!(keys(b"exe", &["a"]).current, cost_cache::build_key(b"exe", &["a"]));
    }

    struct Script {
        runs: Vec<Measured>,
        calls: usize,
    }

    impl Sampler for Script {
        type Error = &'static str;
        fn run(&mut self) -> Result<Measured, &'static str> {
            let Some(out) = self.runs.get(self.calls) else {
                return Err("empty");
            };
            self.calls += 1;
            Ok(*out)
        }
    }

    /// Port-added: a miss saves current+reference, the second call hits, and a
    /// drifted reference triggers one retry keeping each width's minimum.
    #[test]
    fn the_cache_round_trip_hit_retry_and_refusals() {
        let root = TempRoot::new("roundtrip");
        let clock = StepClock(100);
        let id = keys(b"exe", &["wall-chain"]);
        let first = Measured {
            ms: ms(&[10.0, 20.0]),
            phases: Times {
                reserve: 10,
                warmups: 20,
                load: 5,
                ..Times::default()
            },
        };
        let mut script = Script {
            runs: vec![first],
            calls: 0,
        };
        let out = resolve(&clock, Some(&id), 2, Some(&root.0), &mut script).unwrap();
        assert!(!out.hit && !out.retried);
        assert_eq!(out.measured.ms[..2], [10.0, 20.0]);
        assert_eq!(out.measured.ms[2..], [0.0; MOST - 2]);
        // the clock stands still in this scripted run, so elapsed is 0
        assert_eq!(out.measured.phases.calibration, 0);
        assert!(load_at(&id.current, Some(&root.0)).is_some());
        assert!(load_at(&id.reference, Some(&root.0)).is_some());

        // a fresh hit: no sampler call
        let mut none = Script {
            runs: vec![first],
            calls: 0,
        };
        let hit = resolve(&StepClock(250), Some(&id), 2, Some(&root.0), &mut none).unwrap();
        assert!(hit.hit && !hit.retried);
        assert_eq!(none.calls, 0);
        assert_eq!(hit.measured.ms[..2], [10.0, 20.0]);
        assert_eq!(hit.measured.phases.calibration, 0);

        // drift from the reference (15 ms vs 10/20 stored): a miss on the
        // current build key (removed) then one retry keeps the minima
        std::fs::remove_file(root.0.join(format!("{}.bin", hex(&id.current)))).unwrap();
        let drifted = Measured {
            ms: ms(&[30.0, 15.0]),
            phases: Times {
                warmups: 7,
                ..Times::default()
            },
        };
        let again = Measured {
            ms: ms(&[25.0, 18.0]),
            phases: Times {
                warmups: 3,
                ..Times::default()
            },
        };
        let mut script = Script {
            runs: vec![drifted, again],
            calls: 0,
        };
        let out = resolve(&clock, Some(&id), 2, Some(&root.0), &mut script).unwrap();
        assert!(!out.hit && out.retried);
        assert_eq!(script.calls, 2);
        assert_eq!(out.measured.ms[..2], [25.0, 15.0]);
        assert_eq!(out.measured.phases.warmups, 10);

        // refusals
        let mut script = Script { runs: vec![first], calls: 0 };
        assert_eq!(
            resolve(&clock, None, 0, Some(&root.0), &mut script).unwrap_err(),
            ResolveError::UnsupportedWindowCosts
        );
        assert_eq!(
            resolve(&clock, None, 65, Some(&root.0), &mut script).unwrap_err(),
            ResolveError::UnsupportedWindowCosts
        );
        let bad = Measured {
            ms: ms(&[1.0, -2.0]),
            phases: Times::default(),
        };
        let mut script = Script { runs: vec![bad], calls: 0 };
        assert_eq!(
            resolve(&clock, None, 2, Some(&root.0), &mut script).unwrap_err(),
            ResolveError::InvalidWindowMeasurements
        );
        // no identity: measures, saves nothing, clears trailing slots
        let mut script = Script {
            runs: vec![Measured { ms: ms(&[4.0, 5.0, 6.0]), phases: Times::default() }],
            calls: 0,
        };
        let out = resolve(&clock, None, 2, Some(&root.0), &mut script).unwrap();
        assert_eq!(out.measured.ms[1], 5.0);
        assert_eq!(out.measured.ms[2], 0.0);
    }

    struct Ramp {
        current: std::cell::Cell<i128>,
        step: i128,
    }

    impl Clock for Ramp {
        fn now_ns(&self) -> i128 {
            let now = self.current.get();
            self.current.set(now + self.step);
            now
        }
    }

    /// Port-added: the miss calibration subtracts reserve/warmups/load from the
    /// elapsed awake time (clamped at zero) and a hit's calibration is one
    /// clock reading (upstream `cuda_window_costs.zig:63`, `:43`).
    #[test]
    fn calibration_subtracts_the_charged_phases_and_hit_reads_elapsed_once() {
        let root = TempRoot::new("calibration");
        let measured = Measured {
            ms: ms(&[10.0, 20.0]),
            phases: Times { reserve: 10, warmups: 20, load: 5, ..Times::default() },
        };
        let mut s = Script { runs: vec![measured], calls: 0 };
        // now read at start (0), at end (100): elapsed 100, minus 35 = 65
        let clock = Ramp { current: std::cell::Cell::new(0), step: 100 };
        let out = resolve(&clock, None, 2, Some(&root.0), &mut s).unwrap();
        assert!(!out.hit);
        assert_eq!(out.measured.phases.calibration, 65);
        // with phases above elapsed, calibration clamps to zero
        let measured = Measured {
            ms: ms(&[1.0]),
            phases: Times { reserve: 90, warmups: 20, load: 5, ..Times::default() },
        };
        let mut s = Script { runs: vec![measured], calls: 0 };
        let clock = Ramp { current: std::cell::Cell::new(0), step: 10 };
        let out = resolve(&clock, None, 1, Some(&root.0), &mut s).unwrap();
        assert_eq!(out.measured.phases.calibration, 0);
        // hit: started read then elapsed read one step later
        let id = keys(b"exe", &["cal"]);
        let saved = Measured { ms: ms(&[10.0, 20.0]), phases: Times::default() };
        let mut s = Script { runs: vec![saved], calls: 0 };
        let c0 = Ramp { current: std::cell::Cell::new(0), step: 100 };
        let _ = resolve(&c0, Some(&id), 2, Some(&root.0), &mut s).unwrap();
        let mut s = Script { runs: vec![saved], calls: 0 };
        let c1 = Ramp { current: std::cell::Cell::new(0), step: 25 };
        let hit = resolve(&c1, Some(&id), 2, Some(&root.0), &mut s).unwrap();
        assert!(hit.hit);
        assert_eq!(hit.measured.phases.calibration, 25);
    }

    #[test]
    fn the_script_sampler_reports_its_own_error() {
        let root = TempRoot::new("err");
        let script_cell = Rc::new(RefCell::new(0usize));
        struct Failing(Rc<RefCell<usize>>);
        impl Sampler for Failing {
            type Error = &'static str;
            fn run(&mut self) -> Result<Measured, &'static str> {
                *self.0.borrow_mut() += 1;
                Err("sampler")
            }
        }
        let mut s = Failing(script_cell.clone());
        let err = resolve(&StepClock(0), None, 1, Some(&root.0), &mut s).unwrap_err();
        assert_eq!(err, ResolveError::Sampler("sampler"));
        assert_eq!(*script_cell.borrow(), 1);
    }
}
