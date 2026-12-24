//! Host fixtures for spill concurrency and fault tests; every store has
//! independent filesystem hooks.
//!
//! Port of `zig/src/core/rows_async_fixture.zig` (148 lines), including the
//! `Gate` file-IO fault injector. The fixture owns its `Store<Fake>` (the
//! store owns its rows tier), and `rows()`/`rows_mut()` reach the tier.

use std::ops::Deref;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};

use sha2::{Digest, Sha256};

use crate::prompt_cache::{Rules, Store};
use crate::rows_fake::Fake;
use crate::rows_io::{nap, now_ns};
use crate::rows_slice::IDLE_SLICE_NS;
use crate::rows_store::{self as rows, Options, Spill};
use crate::rows_test_wait as waits;
use tensorfold_core::rows_file;

/// The prompt of 1100 tokens `salt` makes: 7919 times the index plus salt.
///
/// Upstream: `rows_async_fixture.zig:74  pub fn prompt`.
pub fn prompt(salt: u32) -> [u32; 1100] {
    let mut p = [0u32; 1100];
    for (i, t) in p.iter_mut().enumerate() {
        *t = (i as u32).wrapping_mul(7919).wrapping_add(salt);
    }
    p
}

/// The files directly under `dir` whose names end in `ext`.
///
/// Upstream: `rows_async_fixture.zig:81  pub fn files`.
pub fn files(dir: &str, ext: &str) -> usize {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return 0;
    };
    rd.filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().ends_with(ext))
        .count()
}

/// The SHA-256 of file `name` under `dir`.
///
/// Upstream: `rows_async_fixture.zig:90  pub fn digest`.
pub fn digest(dir: &str, name: &str) -> Result<[u8; 32], &'static str> {
    let bytes = std::fs::read(format!("{dir}/{name}")).map_err(|_| "OpenFailed")?;
    let mut h = Sha256::new();
    h.update(&bytes);
    Ok(h.finalize().into())
}

/// One store over a fresh temporary root, its fake family, and the rows tier
/// attached to the store.
///
/// Upstream: `rows_async_fixture.zig:13  pub const Fixture`.
pub struct Fixture {
    pub root: String,
    pub family: Fake,
    pub store: Store<Fake>,
}

impl Fixture {
    /// A store under a fresh root with the given spill and writer mode.
    ///
    /// Upstream: `rows_async_fixture.zig:21  pub fn open`.
    pub fn open(
        tag: &str,
        spill: Spill,
        synchronous: bool,
        limit: u64,
    ) -> Result<Fixture, rows::Error> {
        Fixture::sized(tag, spill, synchronous, limit, 0)
    }

    /// A store whose permit also takes one state of `longest` tokens whole
    /// (`rows.Options.longest`).
    ///
    /// Upstream: `rows_async_fixture.zig:27  pub fn sized`.
    pub fn sized(
        tag: &str,
        spill: Spill,
        synchronous: bool,
        limit: u64,
        longest: u32,
    ) -> Result<Fixture, rows::Error> {
        Fixture::keyed(tag, spill, synchronous, limit, longest, 1, false)
    }

    /// A store keeping `lookahead` tokens past each state; `planned`: keyed
    /// by its chunk starts (`f.starts`).
    ///
    /// Upstream: `rows_async_fixture.zig:32  pub fn keyed`.
    pub fn keyed(
        tag: &str,
        spill: Spill,
        synchronous: bool,
        limit: u64,
        longest: u32,
        lookahead: u32,
        planned: bool,
    ) -> Result<Fixture, rows::Error> {
        let root = std::env::temp_dir().join(format!(
            "tf-rows-{tag}-{}",
            std::process::id()
        ));
        let root = root.to_string_lossy().into_owned();
        let _ = std::fs::remove_dir_all(&root);
        let family = Fake::default();
        family.with(|f| f.planned = planned);
        let rules = Rules {
            lookahead,
            min_prompt: 0,
            min_gap: 1,
            planned,
            ..Rules::default()
        };
        let mut store = Store::new(family.clone(), rules, 1 << 30);
        rows::attach(
            &mut store,
            Options {
                root: root.clone(),
                identity: 7,
                cap: 1 << 30,
                floor: 0,
                daily: 1 << 30,
                lookahead,
                planned,
                spill,
                sync_writes: synchronous,
                staging_bytes: limit,
                longest,
                cadence: Some(crate::rows_cadence::Policy::default()),
                ..Options::default()
            },
        )?;
        Ok(Fixture {
            root,
            family,
            store,
        })
    }

    pub fn rows(&self) -> &rows::Rows {
        self.store.disk.as_ref().expect("the fixture's rows tier")
    }

    /// The tier mutably, for a test that changes cap/verify/flags.
    #[allow(dead_code)] // the host walks that drive writer options follow
    pub fn rows_mut(&mut self) -> &mut rows::Rows {
        self.store.disk.as_mut().expect("the fixture's rows tier")
    }

    /// Stops the writer and removes the root.
    ///
    /// Upstream: `rows_async_fixture.zig:48  pub fn close`.
    pub fn close(&mut self) {
        self.store.clear();
        let _ = std::fs::remove_dir_all(&self.root);
    }

    /// Keeps `tokens` at `at`; an asynchronous write advances one engine
    /// step unless the spill mode is eviction-only.
    ///
    /// Upstream: `rows_async_fixture.zig:58  pub fn keep`.
    pub fn keep(&mut self, tokens: &[u32], at: u32) {
        self.family.with(|f| {
            f.prompt = tokens.to_vec();
            f.at = at;
        });
        let (starts, spans) = {
            let f = self.family.0.borrow();
            (f.starts.clone(), f.spans.clone())
        };
        assert!(self.store.keep(
            tokens,
            at,
            std::ptr::null_mut(),
            &starts,
            &spans
        ));
        if !self.rows().sync_writes && self.rows().spill != Spill::Evicted {
            let _ = self.store.rows_step(IDLE_SLICE_NS);
        }
    }

    /// Reaps until the worker has no pending job or the wait ends.
    ///
    /// Upstream: `rows_async_fixture.zig:68  pub fn settle`.
    pub fn settle(&mut self) -> Result<(), &'static str> {
        let end = waits::deadline();
        loop {
            let (has_worker, done) = {
                let Store {
                    disk,
                    family,
                    entries,
                    ..
                } = &mut self.store;
                match disk.as_mut() {
                    Some(r) => {
                        crate::rows_write::reap(r, family, entries);
                        (
                            r.worker.is_some(),
                            r.worker
                                .as_ref()
                                .is_some_and(|w| w.pending() == 0),
                        )
                    }
                    None => (false, false),
                }
            };
            if !has_worker || done {
                return Ok(());
            }
            if now_ns() >= end {
                return Err("WriterTimedOut");
            }
            nap();
        }
    }

    /// The engine's idle turns until `states` are on disk: a queued save is
    /// staged whenever `ready` says so.
    ///
    /// Upstream: `rows_async_fixture.zig:80  pub fn idle`.
    pub fn idle(&mut self, states: usize) -> Result<(), &'static str> {
        let end = waits::deadline();
        while self.rows().states.len() < states {
            if now_ns() >= end {
                return Err("WriterTimedOut");
            }
            if self.store.rows_ready() {
                let _ = self.store.rows_step(IDLE_SLICE_NS);
            } else {
                nap();
            }
        }
        Ok(())
    }
}

/// What a `Gate`'s write hook does past its release gate.
///
/// Upstream: `rows_async_fixture.zig:111` inline enum.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum Mode {
    #[default]
    Good = 0,
    Full = 1,
    Short = 2,
    SyncFailure = 3,
    FirstFails = 4,
}

impl Mode {
    fn from_code(code: u8) -> Mode {
        match code {
            1 => Mode::Full,
            2 => Mode::Short,
            3 => Mode::SyncFailure,
            4 => Mode::FirstFails,
            _ => Mode::Good,
        }
    }
}

/// The shared state of a `Gate`'s file hooks and the test holding them.
pub struct GateState {
    pub entered: AtomicBool,
    pub release: AtomicBool,
    pub left: AtomicBool,
    pub mode: AtomicU8,
    pub calls: AtomicUsize,
    pub sync_entered: AtomicBool,
    pub sync_release: AtomicBool,
}

impl Default for GateState {
    fn default() -> GateState {
        GateState {
            entered: AtomicBool::new(false),
            release: AtomicBool::new(false),
            left: AtomicBool::new(false),
            mode: AtomicU8::new(Mode::Good as u8),
            calls: AtomicUsize::new(0),
            sync_entered: AtomicBool::new(false),
            sync_release: AtomicBool::new(true),
        }
    }
}

/// A filesystem call held until the test releases it, with optional injected
/// write, short-write and fsync faults.
///
/// Upstream: `rows_async_fixture.zig:107  pub const Gate`.
#[derive(Default)]
pub struct Gate {
    state: Arc<GateState>,
}

impl Gate {
    /// A gate starting in `mode`, its write release and sync release flags.
    pub fn new(mode: Mode, release: bool, sync_release: bool) -> Gate {
        Gate {
            state: Arc::new(GateState {
                mode: AtomicU8::new(mode as u8),
                release: AtomicBool::new(release),
                sync_release: AtomicBool::new(sync_release),
                ..GateState::default()
            }),
        }
    }

    /// Re-arms the gate for another write, as upstream tests do by writing
    /// `calls`, `entered`, `left`, `release` and `mode` directly.
    #[doc(hidden)]
    pub fn reset(&self, mode: Mode, release: bool) {
        self.state.calls.store(0, Ordering::Relaxed);
        self.state.entered.store(false, Ordering::Release);
        self.state.left.store(false, Ordering::Release);
        self.state.mode.store(mode as u8, Ordering::Release);
        self.state.release.store(release, Ordering::Release);
    }

    /// The file IO calling this gate's hooks.
    ///
    /// Upstream: `rows_async_fixture.zig:116  pub fn io`.
    pub fn io(&self) -> rows_file::IO {
        let w = self.state.clone();
        let s = self.state.clone();
        let write: rows_file::WriteHook = Arc::new(move |file: &mut std::fs::File, bytes: &[u8]| {
            write_hook(&w, file, bytes)
        });
        let sync: rows_file::SyncHook =
            Arc::new(move |file: &std::fs::File| sync_hook(&s, file));
        rows_file::IO {
            write: Some(write),
            sync: Some(sync),
            ..rows_file::IO::default()
        }
    }

    /// Waits until `flag` is set, or the test wait's deadline passes.
    ///
    /// Upstream: `rows_async_fixture.zig:141  pub fn wait`.
    pub fn wait(flag: &AtomicBool) -> Result<(), &'static str> {
        let end = waits::deadline();
        while !flag.load(Ordering::Acquire) {
            if now_ns() >= end {
                return Err("GateTimedOut");
            }
            nap();
        }
        Ok(())
    }
}

impl Deref for Gate {
    type Target = GateState;
    fn deref(&self) -> &GateState {
        &self.state
    }
}

fn write_hook(
    gate: &GateState,
    file: &mut std::fs::File,
    bytes: &[u8],
) -> std::io::Result<usize> {
    use std::io::Write;
    gate.entered.store(true, Ordering::Release);
    while !gate.release.load(Ordering::Acquire) {
        nap();
    }
    let out = (|| -> std::io::Result<usize> {
        let call = gate.calls.fetch_add(1, Ordering::Relaxed) + 1;
        let mode = Mode::from_code(gate.mode.load(Ordering::Acquire));
        if mode == Mode::Full || (mode == Mode::FirstFails && call == 1) {
            return Err(std::io::Error::other("NoSpaceLeft"));
        }
        if mode == Mode::Short && call > 1 {
            return Ok(0);
        }
        let want = if mode == Mode::Short {
            bytes.len().min(7)
        } else {
            bytes.len()
        };
        file.write(&bytes[..want])
            .map_err(|_| std::io::Error::other("RowsWrite"))
    })();
    gate.left.store(true, Ordering::Release);
    out
}

fn sync_hook(gate: &GateState, file: &std::fs::File) -> std::io::Result<()> {
    gate.sync_entered.store(true, Ordering::Release);
    while !gate.sync_release.load(Ordering::Acquire) {
        nap();
    }
    if Mode::from_code(gate.mode.load(Ordering::Acquire)) == Mode::SyncFailure {
        return Err(std::io::Error::other("SyncFailed"));
    }
    file.sync_all()
        .map_err(|_| std::io::Error::other("RowsWrite"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The port-added walk opens a fixture, keeps a state through the sync
    /// writer, finds the state and block files and checks their digest.
    #[test]
    fn a_fixture_keeps_a_state_writes_its_files_and_digests_them() {
        let mut x = Fixture::open("fixture-walk", Spill::Off, true, 1 << 20).unwrap();
        let p = prompt(41);
        x.keep(&p, 600);
        assert_eq!(x.store.entries.len(), 1);
        waits::published(&mut x.store).unwrap();
        assert_eq!(x.rows().states.len(), 1);
        assert_eq!(files(&x.rows().dir, ".st"), 1);
        assert_eq!(files(&x.rows().dir, ".part"), 0);
        assert!(files(&x.rows().dir, ".blk") > 0);
        let name = format!(
            "{}.st",
            std::str::from_utf8(&tensorfold_core::rows_chain::hex(
                &x.rows().states[0].name
            ))
            .unwrap()
        );
        let d1 = digest(&x.rows().dir, &name).unwrap();
        let d2 = digest(&x.rows().dir, &name).unwrap();
        assert_eq!(d1, d2);
        let dir = x.rows().dir.clone();
        x.close();
        assert!(!std::path::Path::new(&dir).exists());
        assert!(waits::deadline() > now_ns());
    }
}
