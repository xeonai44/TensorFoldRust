//! The command encoder the Nemotron forward writes into.
//!
//! Port of `zig/src/families/nemotron/encoder.zig` (113 lines) — the
//! mx.fast.metal_kernel-shaped dispatch wrapper: whole-thread dispatch with
//! the group clamped to the grid, the concurrent-encoder barrier rule, the
//! GPU-written threadgroup gates, and the drop/profiler seams. macOS-gated.

#![cfg(target_os = "macos")]

use tensorfold_metal::{Buffer, Encoder, Pipeline};

/// A compute encoder that dispatches as mx.fast.metal_kernel does:
/// dispatchThreads, group = min(threadgroup, grid) (upstream encoder.zig:7
/// Enc).
pub struct Enc<'e> {
    pub e: Encoder<'e>,
    dispatches: usize,
    /// a concurrent encoder: a barrier before every dispatch not marked
    /// `alongside`
    concurrent: bool,
    skip: bool,
    /// dispatches whose threadgroup counts the GPU writes (a GPU-side
    /// round's head levels)
    gate: Option<GateRaw>,
}

/// A level's dispatches as whole threadgroups, their counts read from
/// `live` (zeros: skipped) or recorded into `tmpl` (upstream encoder.zig:21
/// Gate).
pub struct Gate<'a> {
    pub live: &'a Buffer,
    /// the 3-u32 entry this level's first dispatch reads
    pub base: usize,
    /// recording: each dispatch's counts also go here (for the GPU to copy
    /// to later levels)
    pub tmpl: Option<&'a mut [u32]>,
    pub at: usize,
}

/// The gate erased to raw parts (upstream re-points `e.gate` between a
/// round's dispatches — the forward's attend swaps a window's chain and
/// tree paths' gates mid-pass; the port erases the recording's lifetime,
/// whose memory lives in the gate's caller's frame for those dispatches —
/// qwen27's `*mut Runner` seam).
struct GateRaw {
    live: *const Buffer,
    base: usize,
    tmpl: *mut u32,
    tmpl_len: usize,
    at: usize,
}

impl GateRaw {
    fn of(gate: Gate<'_>) -> GateRaw {
        let (tmpl, tmpl_len) = match gate.tmpl {
            Some(t) => (t.as_mut_ptr(), t.len()),
            None => (std::ptr::null_mut(), 0),
        };
        GateRaw {
            live: gate.live,
            base: gate.base,
            tmpl,
            tmpl_len,
            at: gate.at,
        }
    }
}

impl<'e> Enc<'e> {
    pub fn new(e: Encoder<'e>) -> Enc<'e> {
        Enc {
            e,
            dispatches: 0,
            concurrent: false,
            skip: false,
            gate: None,
        }
    }

    /// A concurrent encoder: a barrier before every dispatch not marked
    /// `alongside` (upstream's `.concurrent` field set).
    pub fn concurrent(mut self) -> Self {
        self.concurrent = true;
        self
    }

    /// The GPU-written threadgroup gate (upstream's `.gate` field set).
    pub fn with_gate(mut self, gate: Gate<'_>) -> Self {
        self.gate = Some(GateRaw::of(gate));
        self
    }

    /// Swap the active gate mid-pass, or lift it (`None`) — upstream
    /// encoder.zig's `e.gate = ...` between a window's chain and tree
    /// paths (forward's attend). The old gate's recording memory stays
    /// the caller's.
    pub fn set_gate(&mut self, gate: Option<Gate<'_>>) {
        self.gate = gate.map(GateRaw::of);
    }

    /// The next dispatch reads nothing the dispatches since the last
    /// barrier write: no barrier before it (upstream encoder.zig:33
    /// alongside).
    pub fn alongside(&mut self) {
        self.skip = true;
    }

    pub fn pipe(&mut self, p: &Pipeline) {
        self.e.set_pipeline(p);
    }

    pub fn buf(&mut self, b: &Buffer, offset: usize, index: usize) {
        self.e.set_buffer(b, offset, index);
    }

    pub fn bytes<T: Copy>(&mut self, value: &T, index: usize) {
        self.e.set_value(value, index);
    }

    /// Raw bytes at a slot (upstream's `e.e.setBytes` — the prefill
    /// launches' P arrays and extra payloads).
    pub fn set_bytes(&mut self, bytes: &[u8], index: usize) {
        self.e.set_bytes(index, bytes);
    }

    /// The dispatch (upstream encoder.zig:46  run): whole threadgroups, a
    /// group that does not divide its grid halves until it does (these
    /// kernels index by thread); the gate's dispatches run indirect from
    /// `live`.
    pub fn run(&mut self, grid: [usize; 3], group: [usize; 3]) {
        if let Some(g) = &mut self.gate {
            // whole threadgroups: a group that does not divide its grid
            // halves until it does
            let mut size = [0usize; 3];
            let mut n = [0u32; 3];
            for d in 0..3 {
                size[d] = group[d].min(grid[d]);
                while grid[d] % size[d] != 0 {
                    size[d] /= 2;
                }
                n[d] = (grid[d] / size[d]) as u32;
            }
            if !g.tmpl.is_null() {
                // the recording lives in the gate's caller's frame (see
                // GateRaw)
                let t = unsafe { std::slice::from_raw_parts_mut(g.tmpl, g.tmpl_len) };
                t[3 * g.at..][..3].copy_from_slice(&n);
            }
            let live = unsafe { &*g.live };
            self.e.dispatch_indirect(live, (g.base + g.at) * 12, size);
            g.at += 1;
        } else {
            self.e.dispatch(
                (grid[0] as u64, grid[1] as u64, grid[2] as u64),
                (
                    group[0].min(grid[0]) as u64,
                    group[1].min(grid[1]) as u64,
                    group[2].min(grid[2]) as u64,
                ),
            );
        }
        self.dispatches += 1;
    }

    pub fn dispatches(&self) -> usize {
        self.dispatches
    }
}

/// GPU time by kernel, each dispatch alone in a command buffer (upstream
/// encoder.zig:71  Profiler — the port's seam rides the phases' spans; the
/// per-kernel probe lands with the cost harness).
#[derive(Default)]
pub struct Profiler;
