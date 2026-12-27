//! The planner's verdict as the lane host's (`sched_host.zig`): which hold a
//! wait met, its one skip, a refusal's words.
//!
//! Port of `zig/src/families/deepseek_v41/sched_verdict.zig` (32 lines) and
//! the pure/adapter tests from `sched_verdict_test.zig` (222 lines). The
//! lane-host/load-ledger round-loop integration tests stay a runtime gap.

use crate::kv_sched::{Counts, Refusal, Short, Verdict as SchedVerdict};
use tensorfold_core::wait_reason::Wait;
use tensorfold_lanes::lane_rounds::Verdict as LaneVerdict;

/// The lane host's verdict for one not admitted; `before`/`after`: its
/// counts; `words`: this pass's refusal wording
/// (`sched_verdict.zig:7  pub fn held`).
pub fn held(
    v: SchedVerdict,
    before: &Counts,
    after: &Counts,
    words: &mut String,
) -> LaneVerdict {
    match v {
        SchedVerdict::Admit(_) => LaneVerdict::Admit, // sched_host records the admission first
        // the planner's own counters say which hold it met: the KV pool's
        // pages or the memory floor
        SchedVerdict::Wait => LaneVerdict::Wait(if after.pool_waits > before.pool_waits {
            Wait::KvPool
        } else {
            Wait::MemoryFloor
        }),
        SchedVerdict::Skip => LaneVerdict::Skip(Wait::PrefillConcurrent), // its one skip: a long prompt past the concurrent bound
        SchedVerdict::Refuse(r) => {
            *words = match r {
                Refusal::TooLarge => "the request needs more KV pool pages than the pool has".to_owned(),
                Refusal::Memory(m) => short(m),
            };
            LaneVerdict::Refuse
        }
    }
}

/// A memory refusal's words: the priced need against usable above the hard
/// floor, each in GiB with two decimals (`sched_verdict.zig:24  pub fn short`).
///
/// Port adaptation: Rust's float-to-int cast saturates where Zig
/// `@intFromFloat` traps on invalid floors, and `format!` aborts on
/// allocation failure instead of returning Zig's fallback sentence.
#[must_use]
pub fn short(m: Short) -> String {
    let gib = 1024.0 * 1024.0 * 1024.0;
    let floor = (m.floor_gib * gib) as i64;
    let above = (m.usable - floor).max(0); // usable less the floor; never below 0 GiB
    let need = m.need as f64 / gib;
    let have = above as f64 / gib;
    format!(
        "the prompt's prefill needs {need:.2} GiB but {have:.2} GiB is usable above the {floor:.2} GiB floor (TF_DSV41_FLOOR_HARD_GIB)",
        floor = m.floor_gib
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv_sched::{Floor, Job, Meminfo, Planner, PriceKnobs, Settings};
    use crate::kv_sched::{Admission, Counts as C};
    use tensorfold_core::session_store::{Miss, Reason};

    fn admits() -> SchedVerdict {
        SchedVerdict::Admit(Admission {
            need: 1,
            hit: None,
            miss: Miss {
                reason: Reason::Cold,
                shared: 0,
                resumed: 0,
            },
        })
    }

    /// Port-added from `sched_verdict_test.zig`'s planner side: every verdict
    /// kind maps to the lane host's wait/tag and refusal words.
    #[test]
    fn held_maps_wait_skip_refuse_and_words() {
        let before = C::default();
        let mut words = String::new();
        assert_eq!(LaneVerdict::Admit, held(admits(), &before, &before, &mut words));
        assert_eq!(
            LaneVerdict::Wait(Wait::MemoryFloor),
            held(SchedVerdict::Wait, &before, &before, &mut words)
        );
        let mut after = before.clone();
        after.pool_waits += 1;
        assert_eq!(
            LaneVerdict::Wait(Wait::KvPool),
            held(SchedVerdict::Wait, &before, &after, &mut words)
        );
        assert_eq!(
            LaneVerdict::Skip(Wait::PrefillConcurrent),
            held(SchedVerdict::Skip, &before, &before, &mut words)
        );
        assert_eq!(
            LaneVerdict::Refuse,
            held(SchedVerdict::Refuse(Refusal::TooLarge), &before, &before, &mut words)
        );
        assert_eq!(
            "the request needs more KV pool pages than the pool has",
            words
        );
        let m = Short {
            usable: 8 * (1i64 << 30) + (1i64 << 28),
            need: 3 * (1i64 << 30),
            floor_gib: 6.0,
        };
        assert_eq!(
            LaneVerdict::Refuse,
            held(SchedVerdict::Refuse(Refusal::Memory(m)), &before, &before, &mut words)
        );
        assert_eq!(
            "the prompt's prefill needs 3.00 GiB but 2.25 GiB is usable above the 6.00 GiB floor (TF_DSV41_FLOOR_HARD_GIB)",
            words
        );
    }

    /// Mirrors `sched_verdict_test.zig:181` test "wait reason ledger:
    /// DeepSeek's memory refusals in one pass each keep their own GiB words"
    /// at the wording layer.
    #[test]
    fn memory_refusals_in_one_pass_keep_own_gib_words() {
        let gib = 1i64 << 30;
        let a = Short {
            usable: 8 * gib + gib / 4,
            need: 3 * gib,
            floor_gib: 6.0,
        };
        let b = Short {
            usable: 6 * gib + gib / 2,
            need: 3 * gib,
            floor_gib: 6.0,
        };
        assert_eq!(
            "the prompt's prefill needs 3.00 GiB but 2.25 GiB is usable above the 6.00 GiB floor (TF_DSV41_FLOOR_HARD_GIB)",
            short(a)
        );
        assert_eq!(
            "the prompt's prefill needs 3.00 GiB but 0.50 GiB is usable above the 6.00 GiB floor (TF_DSV41_FLOOR_HARD_GIB)",
            short(b)
        );
        // usable below the floor saturates at 0 GiB, never negative
        let low = Short {
            usable: 5 * gib,
            need: gib,
            floor_gib: 6.0,
        };
        assert_eq!(
            "the prompt's prefill needs 1.00 GiB but 0.00 GiB is usable above the 6.00 GiB floor (TF_DSV41_FLOOR_HARD_GIB)",
            short(low)
        );
    }

    /// Mirrors `sched_verdict_test.zig:197` test "memory refusal words: the
    /// real planner's refusal reports priced need, usable above the floor and
    /// the floor".
    #[test]
    fn real_planner_memory_refusal_reports_need_usable_and_floor() {
        let gib = 1i64 << 30;
        let mut s = Settings {
            floor: Some(Floor {
                hard_gib: 6.0,
                refuse_s: 30.0,
                ..Floor::default()
            }),
            price: PriceKnobs {
                chunk_gib: 1.0,
                host_gib: 0.0,
                index_gib: 2.0,
                budget_mib: 256,
                index_positions: 32768,
                ..PriceKnobs::default()
            },
            ..Settings::default()
        };
        s.adapt = None;
        let mut p = Planner::new(s);
        // usable = MemFree 8.75 GiB (no page cache credit); 32768 prompt rows priced 1 GiB once + 2 GiB index = 3 GiB
        let mi = Meminfo {
            free: 8 * gib + 3 * gib / 4,
            available: 8 * gib + 3 * gib / 4,
            dirty: 0,
            writeback: 0,
            mapped: 0,
        };
        let job = Job {
            key: 7,
            n: 32769,
            max_new: 4,
            submitted: 0.0,
        };
        for (i, now) in [0.0f64, 31.0].into_iter().enumerate() {
            let mut round = p.begin_admit();
            let before = p.counts.clone();
            let v = p.admit(&mut round, job, None, now, Some(mi)).unwrap();
            let mut words = String::new();
            let out = held(v, &before, &p.counts, &mut words);
            if i == 0 {
                assert_eq!(LaneVerdict::Wait(Wait::MemoryFloor), out); // nothing refused before refuse_s
                continue;
            }
            assert_eq!(LaneVerdict::Refuse, out);
            assert_eq!(
                "the prompt's prefill needs 3.00 GiB but 2.75 GiB is usable above the 6.00 GiB floor (TF_DSV41_FLOOR_HARD_GIB)",
                words
            );
        }
        assert_eq!(1, p.counts.mem_refused);
    }
}
