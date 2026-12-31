//! Part's cap-stride zero slice: a one-rank native out projection's writeback
//! adds it once, not `sk - 1` cleared slices.
//!
//! Port of the host-pure predicates and helpers of
//! `zig/src/families/flashnext/cuda_zero_slice.zig` (`spends` `:11`, `usable`
//! `:28`, `Slices` `:33`, `slices` `:36`, `clearsY` `:40`) and all four walks
//! of `cuda_zero_slice_test.zig` (`:170`, `:174`, `:179`, `:185`) over a safe
//! host emulation of the out-projection lane and writeback.
//!
//! Device gap: upstream `lane` (`:16`) launches through CUDA `Kernels`,
//! `Stream`, `Scratch` and `Q4`; those device types and launches stay
//! unported, so this module carries the pure predicates and the host test's
//! emulated lane.

use crate::cuda_prompt_wt::DIMS;

/// A lane write into part that reaches the zero slice: a legacy tile's
/// slices, or a native slice past cap rows.
///
/// Upstream: `cuda_zero_slice.zig:11  pub fn spends`.
#[must_use]
pub fn spends(native: bool, sk: usize, m: usize, n: usize, cap: usize) -> bool {
    sk > 1 && (!native || m.saturating_mul(n) > cap.saturating_mul(DIMS))
}

/// A layer's out projection may skip its clears: the zero slice intact,
/// nothing kept, one rank, a native projection.
///
/// Upstream: `cuda_zero_slice.zig:28  pub fn usable`.
#[must_use]
pub fn usable(intact: bool, mix_branch: u64, collective: bool, native_out: bool) -> bool {
    intact && mix_branch == 0 && !collective && native_out
}

/// The layer writeback's slices of part.
///
/// Upstream: `cuda_zero_slice.zig:33  pub const Slices`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Slices {
    pub stride: usize,
    pub count: usize,
}

/// The layer writeback's slices of part: the projection's and the zero slice
/// at cap rows when `zero`, else its own at `n` rows.
///
/// Upstream: `cuda_zero_slice.zig:36  pub fn slices`.
#[must_use]
pub fn slices(zero: bool, cap: usize, n: usize, out_slices: usize) -> Slices {
    if zero {
        Slices {
            stride: cap.saturating_mul(DIMS),
            count: 2,
        }
    } else {
        Slices {
            stride: n.saturating_mul(DIMS),
            count: out_slices,
        }
    }
}

/// One rank's down kernel and sharedScatter write every MoE slot; another
/// rank needs y cleared for the rank sum.
///
/// Upstream: `cuda_zero_slice.zig:40  pub fn clearsY`.
#[must_use]
pub fn clears_y(world: usize, rank: usize) -> bool {
    world != 1 || rank != 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_prompt_wt::{OUT_SK, STREAMS};

    const CAP: usize = 8;
    const POISON: u32 = 0xffc0_dead;

    /// Deterministic values: -0, +0, a NaN with a payload, both infinities
    /// among finite values of either sign. Upstream hashes with Wyhash;
    /// this test stand-in is a labelled deterministic mix (the walks compare
    /// old against new bits and fill counts, never stored golden values).
    fn value(call: u32, i: usize) -> u32 {
        match i % 61 {
            0 => 0x8000_0000,
            1 => 0,
            2 => 0x7fc0_1234,
            3 => 0x7f80_0000,
            4 => 0xff80_0000,
            _ => {
                let mut h = u64::from(call)
                    .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    .wrapping_add(i as u64);
                h ^= h >> 33;
                h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
                h ^= h >> 33;
                (h as u32 & 0x807f_ffff) | ((100 + ((h >> 40) % 50) as u32) << 23)
            }
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Path {
        Old,
        New,
    }

    /// Device memory as f32 bits: lane tiles write values from a running
    /// count, memsets write zero bytes (`cuda_zero_slice_test.zig:15 Emu`).
    struct Rig {
        mem: Vec<u32>,
        writes: u32,
        memsets: usize,
        part_zero: bool,
    }

    impl Rig {
        fn new() -> Rig {
            let mut mem = vec![POISON; OUT_SK * CAP * DIMS];
            for v in &mut mem[CAP * DIMS..2 * CAP * DIMS] {
                *v = 0;
            }
            Rig {
                mem,
                writes: 0,
                memsets: 0,
                part_zero: true,
            }
        }

        fn fill(&mut self, at: usize, count: usize) {
            self.writes += 1;
            let call = self.writes;
            for i in 0..count {
                self.mem[at + i] = value(call, i);
            }
        }

        fn memset(&mut self, at: usize, count: usize) {
            for v in &mut self.mem[at..at + count] {
                *v = 0;
            }
            self.memsets += 1;
        }

        /// One layer's out projection and writeback as `cuda_batch.zig`'s
        /// chunk runs them; appends each value's slice sum (upstream
        /// `Rig.layer`/`Rig.writeback`).
        fn layer(
            &mut self,
            path: Path,
            n: usize,
            kept: bool,
            collective: bool,
            out: &mut Vec<u32>,
        ) {
            let zero =
                path == Path::New && usable(self.part_zero, u64::from(kept), collective, true);
            // `zs.lane` first spends the zero slice when the write reaches it,
            // then takes the native zero path or returns null to `tiles.matmul`.
            if spends(true, OUT_SK, n, DIMS, CAP) {
                self.part_zero = false;
            }
            let zero_path = zero && OUT_SK > 1;
            let (stride, count) = if zero_path {
                self.fill(0, n * DIMS);
                let sl = slices(true, CAP, n, 1);
                (sl.stride, sl.count)
            } else {
                // tiles.matmul's native lane: one f32 slice then the zero
                // slice cleared by cuMemsetD8Async, returning two slices
                self.fill(0, n * DIMS);
                let out_slices = if OUT_SK > 1 {
                    self.memset(n * DIMS, n * DIMS);
                    2
                } else {
                    1
                };
                let sl = slices(false, CAP, n, out_slices);
                (sl.stride, sl.count)
            };
            for i in 0..n * DIMS {
                let mut acc = f32::from_bits(self.mem[i]);
                for j in 1..count {
                    acc += f32::from_bits(self.mem[j * stride + i]);
                }
                out.push(acc.to_bits());
            }
        }

        /// An MTP head pass (native, zero_slices off): the fallback matmul
        /// fills m rows and clears the following m rows.
        fn mtp(&mut self, m: usize) {
            let rows = STREAMS * m;
            if spends(true, 4, rows, DIMS, CAP) {
                self.part_zero = false;
            }
            self.fill(0, rows * DIMS);
            self.memset(rows * DIMS, rows * DIMS);
        }

        /// A legacy lane (no native projection): its `sk` tiles write `sk`
        /// slices of `m` rows.
        fn legacy(&mut self, m: usize) {
            if spends(false, 4, m, DIMS, CAP) {
                self.part_zero = false;
            }
            for j in 0..4 {
                self.fill(j * m * DIMS, m * DIMS);
            }
        }
    }

    #[derive(Clone, Copy)]
    enum Step {
        Layer {
            n: usize,
            kept: bool,
            collective: bool,
        },
        Mtp(usize),
        Legacy(usize),
    }

    const fn layer(n: usize) -> Step {
        Step::Layer {
            n,
            kept: false,
            collective: false,
        }
    }

    /// A sequence of passes over one part buffer; `undo` puts the zero slice
    /// back after each spending call (the control).
    fn run(path: Path, steps: &[Step], undo: bool, out: &mut Vec<u32>) -> usize {
        let mut r = Rig::new();
        for &st in steps {
            match st {
                Step::Layer {
                    n,
                    kept,
                    collective,
                } => r.layer(path, n, kept, collective, out),
                Step::Mtp(m) => {
                    r.mtp(m);
                    if undo {
                        r.part_zero = true;
                    }
                }
                Step::Legacy(m) => {
                    r.legacy(m);
                    if undo {
                        r.part_zero = true;
                    }
                }
            }
        }
        r.memsets
    }

    fn same(steps: &[Step]) -> usize {
        let mut old = Vec::new();
        let mut new = Vec::new();
        let cleared = run(Path::Old, steps, false, &mut old);
        let kept = run(Path::New, steps, false, &mut new);
        assert_eq!(old, new);
        cleared - kept
    }

    /// Upstream: `cuda_zero_slice_test.zig:170`.
    #[test]
    fn native_passes_at_part_and_full_capacity_give_the_old_clears_bits_and_skip_their_fills() {
        assert_eq!(3, same(&[layer(3), layer(CAP), layer(1)]));
    }

    /// Upstream: `cuda_zero_slice_test.zig:174`.
    #[test]
    fn an_mtp_head_pass_or_a_legacy_lane_between_native_passes_spends_it_and_the_old_path_runs() {
        assert_eq!(1, same(&[layer(5), Step::Mtp(3), layer(CAP), layer(2)]));
        assert_eq!(1, same(&[layer(CAP), Step::Legacy(CAP / 2), layer(4)]));
    }

    /// Upstream: `cuda_zero_slice_test.zig:179`.
    #[test]
    fn a_kept_branch_or_two_ranks_keep_the_old_path_and_only_another_rank_clears_the_moe_output() {
        let kept = Step::Layer {
            n: 4,
            kept: true,
            collective: false,
        };
        let collective = Step::Layer {
            n: 4,
            kept: false,
            collective: true,
        };
        assert_eq!(1, same(&[kept, collective, layer(4)]));
        assert!(!clears_y(1, 0));
        assert!(clears_y(2, 0) && clears_y(2, 1));
    }

    /// Upstream: `cuda_zero_slice_test.zig:185`.
    #[test]
    fn control_with_spending_calls_invalidation_undone_leaves_the_old_paths_sums() {
        let cases: [[Step; 3]; 2] = [
            [layer(5), Step::Mtp(3), layer(CAP)],
            [layer(CAP), Step::Legacy(CAP / 2), layer(4)],
        ];
        for steps in cases {
            let mut old = Vec::new();
            let mut new = Vec::new();
            run(Path::Old, &steps, false, &mut old);
            run(Path::New, &steps, true, &mut new);
            assert_ne!(old, new);
        }
    }
}
