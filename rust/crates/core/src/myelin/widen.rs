//! Myelin's row rule after a promotion: a variant is checked and timed a
//! 16-row block count at a time, then served.
//!
//! Host subset of `zig/src/core/myelin/widen.zig` (164 lines): `Slot`/
//! `WidenSlot` counters, host `EngineSlotHost`/`HostProjection` view over the
//! evolved projection identity and row capacity, `runs`, `serve`, `won_at`,
//! `install`, `restored`, `status_quo`, `target`, `due` slot scan and
//! `publish_locked`. Device `step`/`advance` checks and benchmarks stay GPU
//! gaps.

use super::exact;
use super::genome::ShapeKey;
use super::policy::{RowPlan, MAX_SCRATCH_OUT_BYTES};
use super::scheduler::FAST_IDLE_NS;
use super::state::ShapeRecord;

/// `widen.zig:14  pub const Slot` host counters (pipeline handle represented
/// by `Option<u32>` identity on `WidenSlot`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WidenSlot {
    pub peak_rows: u32,
    pub pipe: Option<u32>,
    pub capacity: u32,
    pub timed: u8,
    pub fast: u8,
    pub errors: u8,
    pub error_calls: u64,
}

impl Default for WidenSlot {
    fn default() -> WidenSlot {
        WidenSlot {
            peak_rows: 1,
            pipe: None,
            capacity: 0,
            timed: 0,
            fast: 0,
            errors: 0,
            error_calls: 0,
        }
    }
}

/// Host stand-in for `lane.Projection`'s identity and row capacity.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostProjection {
    pub pipe_id: u32,
    pub max_rows: u32,
}

/// Host stand-in for `rt.EngineSlot` fields the row rule reads.
#[derive(Clone, Debug, Default)]
pub struct EngineSlotHost {
    pub key: ShapeKey,
    pub baseline: HostProjection,
    pub evolved: Option<HostProjection>,
    pub widen: WidenSlot,
    pub has_baseline: bool,
    pub local_calls: u64,
    pub shape_idx: usize,
    pub witness_calls: u64,
}

/// Whether the variant in place runs a dispatch of `rows`: checked there, and
/// timed no slower at its block count (`widen.zig:28  fn runs`).
#[must_use]
pub fn runs(sl: &EngineSlotHost, ev: HostProjection, rows: u32, main_rows: u32) -> bool {
    if !exact::serves(rows, ev.max_rows, main_rows) {
        return false;
    }
    let tracked = sl.widen.pipe.is_some_and(|p| p == ev.pipe_id);
    !tracked || (sl.widen.fast & exact::block_bit(rows.min(ev.max_rows))) != 0
}

/// A dispatch of `rows`: the slot's peak, then its variant where `runs`
/// allows, else main's kernel (`widen.zig:34  pub fn serve`).
pub fn serve(
    sl: &mut EngineSlotHost,
    rows: u32,
    baseline: &HostProjection,
    main_only: bool,
) -> HostProjection {
    sl.widen.peak_rows = sl.widen.peak_rows.max(rows);
    if main_only {
        return *baseline;
    }
    let Some(ev) = sl.evolved else {
        return *baseline;
    };
    if !runs(sl, ev, rows, baseline.max_rows) {
        return *baseline;
    }
    sl.witness_calls += 1;
    ev
}

/// The block count a candidate was timed faster at: that of the rows its
/// benchmark ran (`widen.zig:47  pub fn wonAt`).
#[must_use]
pub fn won_at(bench_rows: u32, served_rows: u32) -> u8 {
    exact::block_bit(bench_rows.min(served_rows))
}

/// Puts a checked variant in place, clamped to its checked rows; `fast`: the
/// block counts it was timed faster at (`widen.zig:52  pub fn install`).
pub fn install(sl: &mut EngineSlotHost, proj: HostProjection, capacity: u32, fast: u8) {
    sl.evolved = Some(proj);
    sl.widen = WidenSlot {
        peak_rows: sl.widen.peak_rows,
        pipe: Some(proj.pipe_id),
        capacity,
        timed: fast,
        fast,
        errors: 0,
        error_calls: 0,
    };
}

/// A variant an undo put back serves nothing until it is timed again; it
/// keeps the rows it was checked at (`widen.zig:59  pub fn restored`).
pub fn restored(sl: &mut EngineSlotHost) {
    let Some(ev) = sl.evolved else {
        return;
    };
    sl.widen = WidenSlot {
        peak_rows: sl.widen.peak_rows,
        pipe: Some(ev.pipe_id),
        capacity: ev.max_rows,
        timed: 0,
        fast: 0,
        errors: 0,
        error_calls: 0,
    };
}

/// What a dispatch of a candidate's benched rows runs today: the variant in
/// place where it serves, else main's kernel
/// (`widen.zig:67  pub fn statusQuo`).
#[must_use]
pub fn status_quo(sl: &EngineSlotHost, plan: RowPlan, capacity: u32) -> HostProjection {
    let Some(active) = sl.evolved else {
        return sl.baseline;
    };
    let rows = plan
        .bench_rows
        .min(exact::checked_rows(plan.test_rows, capacity));
    if runs(sl, active, rows, sl.baseline.max_rows) {
        active
    } else {
        sl.baseline
    }
}

/// The top row of the block count `sl`'s variant is timed at next; null
/// unless the installed pipeline is in place (`widen.zig:76  pub fn target`).
#[must_use]
pub fn target(sl: &EngineSlotHost) -> Option<u32> {
    if !sl.has_baseline {
        return None;
    }
    let ev = sl.evolved?;
    let pipe = sl.widen.pipe?;
    if pipe != ev.pipe_id {
        return None;
    }
    if sl.widen.errors > 0 && sl.widen.error_calls == sl.local_calls {
        return None;
    }
    let elem_bytes: usize = if sl.key.output_f32 { 4 } else { 2 };
    let row_bytes = (sl.key.n as usize * elem_bytes).max(1);
    let max_safe = (MAX_SCRATCH_OUT_BYTES / row_bytes).min(exact::WIDE_ROWS as usize) as u32;
    exact::next_block(
        sl.widen.timed,
        sl.widen.peak_rows,
        sl.widen.capacity.min(max_safe),
    )
}

/// Whether a variant waits on a block count, once the server has been quiet
/// as long as a candidate's compile asks (`widen.zig:93  pub fn due`, slot
/// scan over host slots).
#[must_use]
pub fn due_slots(last_infer_ns: i64, now_ns: i64, slots: &[EngineSlotHost]) -> bool {
    if last_infer_ns > 0 && now_ns - last_infer_ns < FAST_IDLE_NS {
        return false;
    }
    slots.iter().any(|sl| target(sl).is_some())
}

/// The slot's checked rows, served block counts and widest dispatch for the
/// status page (`widen.zig:104  pub fn publishLocked`).
pub fn publish_locked(rec: &mut ShapeRecord, sl: &EngineSlotHost) {
    rec.checked_rows = sl.evolved.map_or(0, |ev| ev.max_rows);
    rec.served_blocks = if sl.evolved.is_some() { sl.widen.fast } else { 0 };
    rec.peak_rows = sl.widen.peak_rows;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slot() -> EngineSlotHost {
        EngineSlotHost {
            key: ShapeKey {
                n: 64,
                k: 64,
                phase: super::super::genome::Phase::Prefill,
                ..ShapeKey::default()
            },
            baseline: HostProjection {
                pipe_id: 1,
                max_rows: 128,
            },
            has_baseline: true,
            ..EngineSlotHost::default()
        }
    }

    /// Mirrors `observe_rows_test.zig:37` test "a witness call counts only a
    /// dispatch the variant serves" (host slot view stands in for the myelin
    /// rig's slot table and dispatch helper).
    #[test]
    fn a_witness_call_counts_only_a_dispatch_the_variant_serves() {
        let base = HostProjection {
            pipe_id: 0,
            max_rows: exact::WIDE_ROWS,
        };
        let mut sl = EngineSlotHost {
            key: ShapeKey {
                n: 64,
                k: 64,
                phase: super::super::genome::Phase::Prefill,
                ..ShapeKey::default()
            },
            baseline: base,
            has_baseline: true,
            ..EngineSlotHost::default()
        };
        assert_eq!(base, serve(&mut sl, 16, &base, false));
        assert_eq!(16, sl.widen.peak_rows);
        assert_eq!(0, sl.witness_calls);

        let ev = HostProjection {
            pipe_id: 2,
            max_rows: 64,
        };
        install(&mut sl, ev, 64, exact::block_bit(16));
        // row 16 is served by the checked variant and counted
        assert_eq!(ev, serve(&mut sl, 16, &base, false));
        assert_eq!(1, sl.witness_calls);
        // past the checked rows main's kernel serves and nothing counts
        assert_eq!(base, serve(&mut sl, 128, &base, false));
        assert_eq!(1, sl.witness_calls);
    }

    /// Port-added: row-rule serve/witness gate, install/restore, target block
    /// progression, error settle, status quo, publish and idle due scan.
    #[test]
    fn widen_row_rule_serves_times_and_publishes() {
        let base = HostProjection {
            pipe_id: 1,
            max_rows: 128,
        };
        assert_eq!(exact::block_bit(1), won_at(1, 64));
        assert_eq!(exact::block_bit(64), won_at(128, 64));

        let mut sl = slot();
        assert_eq!(base, serve(&mut sl, 16, &base, false));
        assert_eq!(16, sl.widen.peak_rows);
        assert_eq!(0, sl.witness_calls);
        assert_eq!(None, target(&sl));

        // install a 64-row checked variant fast at 1-block rows (16 rows)
        let ev = HostProjection {
            pipe_id: 2,
            max_rows: 64,
        };
        install(&mut sl, ev, 64, exact::block_bit(16));
        assert_eq!(Some(ev), sl.evolved);
        assert_eq!(Some(2), sl.widen.pipe);
        assert_eq!(64, sl.widen.capacity);
        assert_eq!(exact::block_bit(16), sl.widen.fast);
        assert_eq!(exact::block_bit(16), sl.widen.timed);
        // 32 rows is not in fast bits yet: baseline serves, peak grows to 32
        assert_eq!(base, serve(&mut sl, 32, &base, false));
        assert_eq!(32, sl.widen.peak_rows);
        assert_eq!(0, sl.witness_calls);
        assert_eq!(Some(32), target(&sl));
        // mark 32-row block fast; witness counts only served dispatch
        sl.widen.fast |= exact::block_bit(32);
        assert_eq!(ev, serve(&mut sl, 32, &base, false));
        assert_eq!(1, sl.witness_calls);
        // main_only bypasses the variant but still tracks dispatch peak
        assert_eq!(base, serve(&mut sl, 128, &base, true));
        assert_eq!(128, sl.widen.peak_rows);
        // checked-row gate: 128 > 64 runs main's kernel and counts nothing
        assert_eq!(base, serve(&mut sl, 128, &base, false));
        assert_eq!(1, sl.witness_calls);

        // target next timed block: 48 rows after 16/32 timed
        sl.widen.timed |= exact::block_bit(32);
        sl.widen.timed |= exact::block_bit(48);
        assert_eq!(Some(64), target(&sl));
        sl.widen.timed |= exact::block_bit(64);
        assert_eq!(None, target(&sl)); // capacity 64 reached
        // errors stop targeting until the next dispatch/error count moves
        sl.widen.capacity = 128;
        sl.widen.peak_rows = 128;
        sl.widen.timed = 0;
        let peak_before = sl.widen.peak_rows;
        sl.widen.errors = 1;
        sl.local_calls = 5;
        sl.widen.error_calls = 5;
        assert_eq!(None, target(&sl));
        sl.local_calls = 6;
        assert_eq!(Some(16), target(&sl));
        assert_eq!(peak_before, sl.widen.peak_rows);

        // status quo uses min(bench rows, checked rows)
        let plan = RowPlan {
            test_rows: 64,
            bench_rows: 32,
        };
        sl.widen.fast = exact::block_bit(16) | exact::block_bit(32);
        assert_eq!(ev, status_quo(&sl, plan, 64));
        sl.widen.fast = exact::block_bit(16);
        assert_eq!(base, status_quo(&sl, plan, 64));
        let small_plan = RowPlan {
            test_rows: 64,
            bench_rows: 16,
        };
        assert_eq!(ev, status_quo(&sl, small_plan, 16));
        let no_evolved = EngineSlotHost {
            evolved: None,
            ..slot()
        };
        assert_eq!(base, status_quo(&no_evolved, plan, 64));

        // restored keeps peak rows and checked capacity but clears timing/fast
        restored(&mut sl);
        assert_eq!(Some(ev), sl.evolved);
        assert_eq!(128, sl.widen.peak_rows);
        assert_eq!(Some(2), sl.widen.pipe);
        assert_eq!(64, sl.widen.capacity);
        assert_eq!(0, sl.widen.timed);
        assert_eq!(0, sl.widen.fast);
        assert_eq!(0, sl.widen.errors);
        assert_eq!(0, sl.widen.error_calls);
        assert_eq!(base, serve(&mut sl, 32, &base, false));
        let no_evolved_mut = &mut EngineSlotHost {
            evolved: None,
            widen: WidenSlot::default(),
            ..slot()
        };
        restored(no_evolved_mut);
        assert_eq!(1, no_evolved_mut.widen.peak_rows);

        // publish reads checked rows, served bits and peak
        sl.widen.fast = 0b101;
        let mut rec = ShapeRecord::default();
        publish_locked(&mut rec, &sl);
        assert_eq!(64, rec.checked_rows);
        assert_eq!(0b101, rec.served_blocks);
        assert_eq!(128, rec.peak_rows);
        let mut rec2 = ShapeRecord::default();
        publish_locked(&mut rec2, &no_evolved);
        assert_eq!(0, rec2.checked_rows);
        assert_eq!(0, rec2.served_blocks);

        // due scan: fresh infer suppresses; quiet + target wakes
        sl.widen.errors = 0;
        sl.widen.timed = 0;
        assert_eq!(Some(16), target(&sl));
        let quiet = 400_000_000;
        assert!(!due_slots(quiet - 10, quiet, std::slice::from_ref(&sl)));
        assert!(due_slots(quiet - FAST_IDLE_NS - 1, quiet, std::slice::from_ref(&sl)));
        assert!(!due_slots(0, 0, std::slice::from_ref(&no_evolved)));

        // missing baseline or mismatched pipe refuses target
        let mut no_base = slot();
        no_base.has_baseline = false;
        assert_eq!(None, target(&no_base));
        let mut mismatched = slot();
        install(&mut mismatched, ev, 64, 1);
        mismatched.widen.pipe = Some(9);
        assert_eq!(None, target(&mismatched));
        // serve with mismatched pipe but untracked: runs through serves/fast
        assert_eq!(ev, serve(&mut mismatched, 16, &base, false));
    }
}
