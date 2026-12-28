//! GPU bit-exactness gate and L2-cold A-B-B-A microbenchmark for TensorFold
//! Myelin candidates.
//!
//! Host subset of `zig/src/core/myelin/bench.zig` (342 lines): weight-set refs,
//! yield hook, evaluation outcome/timing/row-check result shapes and
//! `layoutFor` (the layout a genome compiles under for a shape key, including
//! skip ranges, split-K/group cuts and long-dispatch row capacity). GPU
//! compile/check/time/verify loops driven by queues and buffers stay device
//! gaps.

pub use crate::lane_projection::{
    Layout, Output, Projection, Ref, MAX_REG_ROWS, REG_ROWS,
};
use super::genome::{Genome, ShapeKey};

/// `bench.zig:10  pub const WeightSet`.
#[derive(Clone, Copy)]
pub struct WeightSet<'a> {
    pub w: Ref<'a>,
    pub sb: Ref<'a>,
}

/// `bench.zig:15  pub const YieldHook` adapted to a Rust closure reference
/// (upstream carries an `anyopaque` context plus function pointer).
pub struct YieldHook<'a> {
    pub check: &'a dyn Fn() -> bool,
}

impl YieldHook<'_> {
    /// `bench.zig:19  pub fn shouldYield`.
    pub fn should_yield(&self) -> bool {
        (self.check)()
    }
}

/// `bench.zig:15  pub const YieldHook` (free helper over an optional hook).
pub fn should_yield(hook: Option<&YieldHook<'_>>) -> bool {
    hook.is_some_and(YieldHook::should_yield)
}

/// `bench.zig:24  pub const EvalOutcome`.
#[derive(Default)]
pub struct EvalOutcome {
    pub passed_exact: bool,
    pub served_rows: u32,
    pub bit_exact: bool,
    pub yielded: bool,
    pub max_abs_err: f32,
    pub compile_ms: f64,
    pub baseline_us: f64,
    pub candidate_us: f64,
    pub gain_pct: f64,
    pub base_max_threads: u32,
    pub base_tgem_bytes: u32,
    pub cand_max_threads: u32,
    pub cand_tgem_bytes: u32,
    /// Timed against main's kernel, not against a variant in place: the gain
    /// is the whole gain over main.
    pub vs_main: bool,
    pub projection: Option<Projection>,
}

impl EvalOutcome {
    /// Upstream defaults: `vs_main = true`, everything else zero/false/None.
    #[must_use]
    pub fn new() -> EvalOutcome {
        EvalOutcome {
            vs_main: true,
            ..EvalOutcome::default()
        }
    }
}

/// `bench.zig:44  pub const Compiled`.
pub struct Compiled {
    pub projection: Projection,
    pub source: Vec<u8>,
    pub compile_ms: f64,
}

/// `bench.zig:71  pub fn layoutFor`.
///
/// The caller's two-entry range buffer is filled with the skip half-ranges and
/// referenced by the returned layout only when `key.skip > 0`.
#[must_use]
pub fn layout_for<'a>(
    key: ShapeKey,
    g: Genome,
    ranges_buf: &'a mut [(usize, usize); 2],
) -> Layout<'a> {
    let half = key.n as usize / 64;
    let skip = key.skip as usize;
    ranges_buf[0] = (skip, half.saturating_sub(skip));
    ranges_buf[1] = (half + skip, half.saturating_sub(skip));
    let sk: usize = g.effective_sk(&key) as usize;
    let max_rows: usize = if g.long_dispatch {
        MAX_REG_ROWS
    } else {
        REG_ROWS
    };
    Layout {
        n: key.n as usize,
        k: key.k as usize,
        format: crate::lane_projection::Format {
            bits: key.bits,
            group: key.group as usize,
        },
        sk,
        pf: if g.pf == 0 { 1 } else { g.pf as usize },
        ranges: if key.skip > 0 { &ranges_buf[..] } else { &[] },
        groups: if key.cut[1] > 0 {
            Some((key.cut[0] as usize, key.cut[1] as usize))
        } else {
            None
        },
        output: if key.output_f32 {
            Output::F32
        } else {
            Output::Bf16
        },
        precompute_sums: true,
        reg: true,
        rows: max_rows,
        inline_sums: g.inline_sums,
        ..Layout::default()
    }
}

/// `bench.zig:93  pub const RowCheck`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RowCheck {
    Equal,
    Yielded,
    Differ(f32),
}

/// `bench.zig:127  pub const Timing`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Timing {
    pub yielded: bool,
    pub base_us: f64,
    pub cand_us: f64,
    pub gain_pct: f64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::myelin::genome::Phase;
    use crate::myelin::policy::{regime_for, Regime};

    /// Port-added: layoutFor skip ranges, cuts, output, inline sums and
    /// long-dispatch row capacity; outcome/timing/hook defaults.
    #[test]
    fn layout_for_shapes_and_bench_host_types() {
        let key = ShapeKey {
            n: 10240,
            k: 5120,
            bits: 4,
            group: 64,
            sk: 2,
            ..ShapeKey::default()
        };
        let g = Genome {
            pf: 0,
            inline_sums: true,
            ..Genome::default()
        };
        let mut ranges = [(0usize, 0usize); 2];
        let l = layout_for(key, g, &mut ranges);
        assert_eq!(10240, l.n);
        assert_eq!(5120, l.k);
        assert_eq!(4, l.format.bits);
        assert_eq!(64, l.format.group);
        assert_eq!(2, l.sk);
        assert_eq!(1, l.pf);
        assert!(l.ranges.is_empty());
        assert_eq!(None, l.groups);
        assert_eq!(Output::Bf16, l.output);
        assert!(l.precompute_sums);
        assert!(l.reg);
        assert_eq!(REG_ROWS, l.rows);
        assert!(l.inline_sums);
        assert_eq!([(0, 160), (160, 160)], ranges);

        let skip_key = ShapeKey {
            skip: 2,
            cut: [1, 3],
            output_f32: true,
            phase: Phase::Decode,
            ..key
        };
        let g_long = Genome {
            pf: 2,
            long_dispatch: true,
            sk_override: 4,
            rm: 2,
            tn: 2,
            ..Genome::default()
        };
        let mut skip_ranges = [(0usize, 0usize); 2];
        let sl = layout_for(skip_key, g_long, &mut skip_ranges);
        assert_eq!(4, sl.sk);
        assert_eq!(2, sl.pf);
        assert_eq!(&[(2, 158), (162, 158)][..], sl.ranges);
        assert_eq!(Some((1, 3)), sl.groups);
        assert_eq!(Output::F32, sl.output);
        assert_eq!(MAX_REG_ROWS, sl.rows);
        assert_eq!(Regime::DecodeBatch, regime_for(skip_key, 4));

        let outcome = EvalOutcome::new();
        assert!(outcome.vs_main);
        assert!(!outcome.passed_exact);
        assert_eq!(0, outcome.served_rows);
        assert!(outcome.projection.is_none());
        let d = EvalOutcome::default();
        assert!(!d.vs_main);

        let t = Timing::default();
        assert!(!t.yielded);
        assert_eq!(0.0, t.gain_pct);
        assert_eq!(RowCheck::Equal, RowCheck::Equal);
        assert_eq!(RowCheck::Yielded, RowCheck::Yielded);
        assert_eq!(RowCheck::Differ(0.25), RowCheck::Differ(0.25));

        assert!(!should_yield(None));
        let hook = YieldHook {
            check: &|| true,
        };
        assert!(should_yield(Some(&hook)));
        let never = YieldHook {
            check: &|| false,
        };
        assert!(!should_yield(Some(&never)));
    }
}
