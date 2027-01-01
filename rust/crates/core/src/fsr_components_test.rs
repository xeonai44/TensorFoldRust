//! The six-component expert pool's plan charge, coalesced demand, retained
//! forecast ownership, fail-closed refusal of partial or changed payloads and
//! the shared uncached-descriptor policy.
//!
//! Port of `zig/src/core/fsr/components_test.zig` (145 lines, 4 walks). Labelled
//! adaptations: the test source's counters live in atomics behind a shared
//! `Arc` (the arena owns its source through `Arc`); slab snapshots are taken
//! from the arena's own slab views while it is alive, and the invalid-slab
//! init walk runs after the first arena is deinitialised because safe Rust
//! cannot alias the same backing arrays across two live arenas.

#![cfg(all(test, target_os = "macos"))]

use crate::fsr_arena::{Arena, ArenaError, Job, WORKER_STACK_BYTES};
use crate::fsr_cache::{CacheError, Slot};
use crate::fsr_file::{self, FileError};
use crate::fsr_plan::{self, PlanError};
use crate::fsr_reader::{FsrReader, ReadError, Span};
use std::cell::Cell;
use std::mem::size_of;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// The test source's counters (`Source` in components_test.zig:7).
struct SourceState {
    data: Vec<u8>,
    checks: AtomicUsize,
    calls: AtomicUsize,
    chunk: usize,
    stop: AtomicUsize,
    change: AtomicBool,
    started: AtomicBool,
}

#[derive(Clone)]
struct Source {
    state: Arc<SourceState>,
}

impl Source {
    fn new(data: Vec<u8>, chunk: usize) -> Source {
        Source {
            state: Arc::new(SourceState {
                data,
                checks: AtomicUsize::new(0),
                calls: AtomicUsize::new(0),
                chunk,
                stop: AtomicUsize::new(usize::MAX),
                change: AtomicBool::new(false),
                started: AtomicBool::new(false),
            }),
        }
    }

    fn checks(&self) -> usize {
        self.state.checks.load(Ordering::Relaxed)
    }

    fn reset_checks(&self) {
        self.state.checks.store(0, Ordering::Relaxed);
    }

    fn calls(&self) -> usize {
        self.state.calls.load(Ordering::Relaxed)
    }

    fn reset_calls(&self) {
        self.state.calls.store(0, Ordering::Relaxed);
    }

    fn stop_after(&self, extra: usize) {
        self.state
            .stop
            .store(self.calls().saturating_add(extra), Ordering::Relaxed);
    }

    fn stop_never(&self) {
        self.state.stop.store(usize::MAX, Ordering::Relaxed);
    }

    fn set_change(&self, change: bool) {
        self.state.change.store(change, Ordering::Relaxed);
    }

    fn started(&self) -> bool {
        self.state.started.load(Ordering::Acquire)
    }

    fn reset_started(&self) {
        self.state.started.store(false, Ordering::Release);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TestError {
    Read(ReadError),
}

impl From<ReadError> for TestError {
    fn from(e: ReadError) -> Self {
        TestError::Read(e)
    }
}

impl std::fmt::Display for TestError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TestError::Read(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for TestError {}

impl FsrReader for Source {
    type Error = TestError;

    fn file_size(&self, file: usize) -> Result<u64, TestError> {
        if file != 0 {
            return Err(ReadError::NoFile.into());
        }
        self.state.checks.fetch_add(1, Ordering::Relaxed);
        let changed = self.state.change.load(Ordering::Relaxed)
            && self.state.calls.load(Ordering::Relaxed) > 0;
        Ok((self.state.data.len() + usize::from(changed)) as u64)
    }

    fn read_at(&self, _file: usize, dst: &mut [u8], offset: u64) -> Result<usize, TestError> {
        self.state.started.store(true, Ordering::Release);
        self.state.calls.fetch_add(1, Ordering::Relaxed);
        let calls = self.state.calls.load(Ordering::Relaxed);
        if calls > self.state.stop.load(Ordering::Relaxed) {
            return Ok(0);
        }
        let n = dst.len().min(self.state.chunk);
        let at = offset as usize;
        dst[..n].copy_from_slice(&self.state.data[at..at + n]);
        Ok(n)
    }
}

/// Four experts of six 4-byte components (components_test.zig:26).
fn experts() -> [[Span; 6]; 4] {
    let mut out = [[Span::default(); 6]; 4];
    for (key, expert) in out.iter_mut().enumerate() {
        for (part, span) in expert.iter_mut().enumerate() {
            *span = Span {
                file: 0,
                offset: ((part * 4 + key) * 4) as u64,
                length: 4,
            };
        }
    }
    out
}

fn slabs_with_short<const N: usize, const S: usize>(
    memory: &mut [[u8; S]; N],
    short: Option<usize>,
) -> [&mut [u8]; N] {
    let views: Vec<&mut [u8]> = memory
        .iter_mut()
        .enumerate()
        .map(|(i, m)| {
            let len = if Some(i) == short {
                m.len() - 1
            } else {
                m.len()
            };
            &mut m[..len]
        })
        .collect();
    views.try_into().expect("one slab per component")
}

fn slabs<const N: usize, const S: usize>(memory: &mut [[u8; S]; N]) -> [&mut [u8]; N] {
    slabs_with_short(memory, None)
}

/// Upstream `:40` "FSR six-component plan charges its descriptors and complete
/// layer union".
#[test]
fn fsr_six_component_plan_charges_its_descriptors_and_complete_layer_union() {
    let parts: [u64; 6] = [5_898_240, 368_640, 5_898_240, 368_640, 5_898_240, 368_640];
    let stride: u64 = 18_800_640;
    let p = fsr_plan::pool_of::<6>(384 * stride + 13, parts, 15_744, 384).expect("pool plan");
    assert_eq!(384, p.slots);
    assert_eq!(stride, p.stride);
    assert_eq!(384 * stride, p.slabs);
    assert_eq!(13, p.unused);
    let per_slot = (size_of::<Slot>() + size_of::<Job>() + size_of::<usize>()) as u64;
    let per_key =
        (6 * (size_of::<Span>() + size_of::<u64>()) + 2 * size_of::<i32>() + 1 + size_of::<u64>())
            as u64;
    assert_eq!(
        384 * per_slot + 15_744 * per_key + WORKER_STACK_BYTES as u64 + 4096,
        p.metadata
    );
    assert_eq!(
        fsr_plan::pool_of::<6>(384 * stride - 1, parts, 15_744, 384),
        Err(PlanError::ExpertPoolTooSmall)
    );
    let mut bad = parts;
    bad[5] = 0;
    assert_eq!(
        fsr_plan::pool_of::<6>(8 << 30, bad, 15_744, 384),
        Err(PlanError::InvalidExpertStride)
    );
    bad[5] = u64::from(u32::MAX) + 1;
    assert_eq!(
        fsr_plan::pool_of::<6>(8 << 30, bad, 15_744, 384),
        Err(PlanError::InvalidExpertStride)
    );
    assert_eq!(
        fsr_plan::pool_of::<6>(8 << 30, parts, 10, 11),
        Err(PlanError::InvalidPoolShape)
    );
}

/// Upstream `:60` "FSR six-component arena coalesces full demand and retains
/// forecast ownership".
#[test]
fn fsr_six_component_arena_coalesces_full_demand_and_retains_forecast_ownership() {
    let ex = experts();
    let data: Vec<u8> = (0..96).map(|i| (i * 17) as u8).collect();
    let src = Source::new(data.clone(), 3);
    let mut memory = [[0xa5u8; 12]; 6];
    let mut s =
        Arena::init(src.clone(), &ex, [4; 6], slabs(&mut memory)).expect("six-component arena");
    src.reset_checks();
    s.demand(&[1, 0, 1]).expect("demand keys 1 and 0");
    assert_eq!(2, src.checks());
    assert_eq!(48, s.io.bytes);
    assert_eq!(2, s.demand_misses);
    for key in [0usize, 1] {
        let slot = s.clock.map.as_slice()[key] as usize;
        for (part, slab) in s.slabs.iter().enumerate() {
            assert_eq!(&data[(part * 4 + key) * 4..][..4], &slab[slot * 4..][..4]);
        }
    }
    let held = s.clock.map.as_slice()[0];
    let calls = src.calls();
    s.demand(&[0]).expect("demand held key");
    assert_eq!(calls, src.calls());
    src.reset_started();
    s.forecast(&[2]).expect("forecast key 2");
    while !src.started() {
        std::thread::yield_now();
    }
    s.join().expect("join forecast");
    assert_eq!(held, s.clock.map.as_slice()[0]);
    assert!(s.clock.map.as_slice()[2] >= 0);
    s.demand(&[0, 2]).expect("demand held and forecast keys");
    assert_eq!(24, s.io.bytes - 48);
    s.deinit();
}

/// Upstream `:94` "FSR six-component arena refuses partial or changed payload
/// before publication".
#[test]
fn fsr_six_component_arena_refuses_partial_or_changed_payload_before_publication() {
    let ex = experts();
    let data = vec![7u8; 96];
    let src = Source::new(data, usize::MAX);
    let mut memory = [[0xa5u8; 8]; 6];
    let mut s =
        Arena::init(src.clone(), &ex, [4; 6], slabs(&mut memory)).expect("six-component arena");
    s.demand(&[0]).expect("demand key 0");
    let held = s.clock.map.as_slice()[0] as usize;
    let before: Vec<Vec<u8>> = s
        .slabs
        .iter()
        .map(|slab| slab[held * 4..][..4].to_vec())
        .collect();
    src.stop_after(2);
    assert_eq!(
        s.demand(&[0, 1]),
        Err(ArenaError::Source(TestError::Read(ReadError::ShortRead)))
    );
    assert_eq!(s.clock.map.as_slice()[1], -1);
    for (part, slab) in s.slabs.iter().enumerate() {
        assert_eq!(before[part], &slab[held * 4..][..4]);
    }
    src.stop_never();
    src.reset_calls();
    src.set_change(true);
    assert_eq!(
        s.demand(&[1]),
        Err(ArenaError::Source(TestError::Read(
            ReadError::CheckpointChanged
        )))
    );
    assert_eq!(s.clock.map.as_slice()[1], -1);
    assert_eq!(
        s.demand(&[0, 1, 2]),
        Err(ArenaError::Cache(CacheError::ActiveUnionExceedsPool))
    );
    s.deinit();

    // invalid slabs and spans are refused before a source read.
    let mut bad_memory = [[0xa5u8; 8]; 6];
    let bad_slabs = slabs_with_short(&mut bad_memory, Some(5));
    assert!(matches!(
        Arena::init(src.clone(), &ex, [4; 6], bad_slabs),
        Err(ArenaError::InvalidSlab)
    ));
    let mut bad = ex;
    bad[3][5].length = 5;
    let mut valid_memory = [[0xa5u8; 8]; 6];
    let valid_slabs = slabs(&mut valid_memory);
    assert!(matches!(
        Arena::init(src.clone(), &bad, [4; 6], valid_slabs),
        Err(ArenaError::InvalidSlab)
    ));
}

/// Upstream `:125` "FSR six-component owners require the same fail-closed
/// uncached file policy".
#[test]
fn fsr_six_component_owners_require_the_same_fail_closed_uncached_file_policy() {
    let failed = Cell::new(false);
    let calls = Cell::new(0);
    let fake = |fd: libc::c_int, command: libc::c_int, value: libc::c_int| {
        assert_eq!((fd, command, value), (7, libc::F_NOCACHE, 1));
        calls.set(calls.get() + 1);
        if failed.get() { -1 } else { 0 }
    };
    fsr_file::require_cache_bypass(7, fake).expect("bypass enabled");
    failed.set(true);
    assert_eq!(
        fsr_file::require_cache_bypass(7, fake),
        Err(FileError::CacheBypassFailed)
    );
    assert_eq!(2, calls.get());
}
