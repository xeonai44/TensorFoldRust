//! The MTP adapter that exposes its model state through the shared drafter
//! contract.
//!
//! Port of `zig/src/families/qwen3_5/cuda_mtp_contract.zig` (22 lines): the
//! `prior` acceptance table (`:5`), `Adapter` (`:7`) with `taps` (`:13`) and
//! `facts` (`:17`). Labelled adaptations: Zig's `Adapter(comptime Mtp: type)`
//! namespace of `*anyopaque` vtable shims is a typed Rust `Adapter` over the
//! host-visible [`MtpSizing`] slice of `Mtp`; the pointer casts disappear, and
//! `ringBytes()` becomes [`MtpSizing::ring_bytes`]. `Config.DraftKv`'s
//! default `.scope = .stream` is spelled out as [`KvScope::Stream`].

use tensorfold_lanes::config::{Cost, DraftKv, KvDtype, KvScope};
use tensorfold_lanes::drafter::Facts;

use crate::cuda_mtp_memory::MtpSizing;

/// Acceptance by depth (1 to 7) on the reference's chat text; the prior table
/// the adapter returns for the depth rule.
/// Upstream: `cuda_mtp_contract.zig:5  const prior = [_]f64{ 0.7, 0.55, 0.45, 0.4, 0.35, 0.3, 0.3 }`.
pub const PRIOR: [f64; 7] = [0.7, 0.55, 0.45, 0.4, 0.35, 0.3, 0.3];

/// The MTP adapter that exposes its model state through the shared drafter
/// contract.
///
/// Upstream: `cuda_mtp_contract.zig:7  pub fn Adapter(comptime Mtp: type) type`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Adapter;

impl Adapter {
    /// The target layers the drafter reads.
    /// Upstream: `cuda_mtp_contract.zig:13  pub fn taps(p: *anyopaque) []const u32`.
    #[must_use]
    pub fn taps(m: &MtpSizing) -> &[u32] {
        m.taps()
    }

    /// The facts the round loop builds from the MTP model state.
    /// Upstream: `cuda_mtp_contract.zig:17  pub fn facts`.
    #[must_use]
    pub fn facts(m: &MtpSizing) -> Facts<'_> {
        let costs: &[Cost] = &m.costs[..m.n_costs];
        Facts {
            limit_shared_drafts: true,
            depth: m.depth,
            step_ms: m.step_ms,
            prior: &PRIOR,
            plain_guard: true,
            batched: !m.trees,
            draft_kv: Some(DraftKv {
                bytes: m.ring_bytes() as u64,
                dtype: KvDtype::Bf16,
                scope: KvScope::Stream,
            }),
            stream_bytes: m.stream_bytes,
            trees: m.trees,
            window_costs: costs,
            lane_costs: costs,
            ..Facts::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_mtp_memory::MOST_WINDOW;
    use tensorfold_lanes::config::Model as LaneModel;
    use tensorfold_lanes::drafted::Drafted;
    use tensorfold_lanes::drafter::{Absorb, Drafter, Hold};
    use tensorfold_lanes::fake::Fake;
    use tensorfold_lanes::Stream;

    fn no_costs() -> [Cost; MOST_WINDOW] {
        [Cost {
            width: 0,
            ms: 0.0,
        }; MOST_WINDOW]
    }

    fn mtp(
        capacity: usize,
        depth: u32,
        trees: bool,
        ring_bytes: usize,
        stream_bytes: usize,
        step_ms: f64,
        n_costs: usize,
    ) -> MtpSizing {
        MtpSizing {
            capacity,
            depth,
            trees,
            tap: [0],
            ring_bytes,
            step_offset: 0,
            area_bytes: 0,
            stream_bytes,
            scratch_bytes: 0,
            costs: no_costs(),
            step_ms,
            n_costs,
        }
    }

    /// A drafter carrying the contract's `taps`/`facts` through the lanes
    /// `Drafter` trait so it can be attached to `Drafted` as upstream's
    /// `head.drafter()` is.
    struct ContractDrafter {
        m: MtpSizing,
    }

    impl Drafter for ContractDrafter {
        fn taps(&self) -> &[u32] {
            Adapter::taps(&self.m)
        }

        fn facts(&self) -> Facts<'_> {
            Adapter::facts(&self.m)
        }

        fn open(&mut self, _s: *mut Stream<'_>) -> Result<(), tensorfold_lanes::Error> {
            Ok(())
        }

        fn absorb(&mut self, _items: &[Absorb<'_, '_>]) -> Result<(), tensorfold_lanes::Error> {
            Ok(())
        }

        fn hold_legacy(&mut self, _items: &[Hold<'_, '_>]) -> Result<(), tensorfold_lanes::Error> {
            Ok(())
        }

        fn held(
            &mut self,
            _streams: &[*mut Stream<'_>],
            _out: &mut [&mut [u32]],
        ) -> Result<(), tensorfold_lanes::Error> {
            Ok(())
        }

        fn release(&mut self, _s: *mut Stream<'_>) {}
    }

    /// Upstream `cuda_native.zig:258 laneFacts` / `cuda_native_plan.zig:26`:
    /// the 16-row window, 32 verify-row lane facts the grants walk attaches
    /// to.
    fn lane_facts() -> LaneModel<'static> {
        LaneModel {
            exact_width: 16,
            hidden_rows: true,
            batch_rows: 32,
            max_streams: crate::cuda_mtp_memory::MAX_SEGS as u32,
            streams_exact: true,
            copy_match: 5,
            context_copies: true,
            lone_cost_tile: 16,
            ..LaneModel::default()
        }
    }

    /// Mirrors `cuda_native_grants_test.zig:12  test "shared head costs: Qwen
    /// CUDA MTP retains costed copy grants in chains and trees"`: the MTP
    /// adapter's facts over the 16/32 lane facts attach through `Drafted` for
    /// both chains and trees. The upstream walk then runs
    /// `shared_head_cost_check.check(m)`; here the host facts half is pinned
    /// directly (the cost/rule replay lives in the lanes integration suite).
    #[test]
    fn shared_head_costs_qwen_cuda_mtp_retains_costed_copy_grants_in_chains_and_trees() {
        for trees in [false, true] {
            let m = mtp(16, 3, trees, 0, 0, 2.0, 0);
            let wrapped = Drafted::init(
                Box::new(Fake::new()),
                Box::new(ContractDrafter { m }),
            )
            .unwrap();
            let facts = wrapped.facts(lane_facts());
            assert!(facts.allocate_shared_drafts);
            assert!(facts.limit_shared_drafts, "trees {trees}");
            assert!(facts.mtp && facts.speculate);
            assert_eq!(3, facts.drafts);
            assert_eq!(2.0, facts.mtp_step_ms);
            assert_eq!(PRIOR.as_slice(), facts.draft_prior);
            assert_eq!(!trees, facts.draft_streams);
            assert_eq!(trees, facts.head_trees);
            assert_eq!(
                Some(DraftKv {
                    bytes: 0,
                    dtype: KvDtype::Bf16,
                    scope: KvScope::Stream,
                }),
                facts.draft_kv
            );
            assert_eq!(5, facts.copy_match);
        }
    }

    /// Port-added: every field of `Adapter::facts`, including the borrowed
    /// cost tables and the upstream defaults left untouched.
    #[test]
    fn port_added_facts_mirror_every_field_and_cost_slice() {
        let mut m = mtp(512, 5, true, 4096, 12_288, 1.25, 3);
        m.tap = [7];
        m.costs[0] = Cost {
            width: 1,
            ms: 12.0,
        };
        m.costs[1] = Cost {
            width: 8,
            ms: 26.5,
        };
        m.costs[2] = Cost {
            width: 32,
            ms: 44.0,
        };
        assert_eq!(&[7][..], Adapter::taps(&m));
        let facts = Adapter::facts(&m);
        assert!(facts.limit_shared_drafts);
        assert_eq!(5, facts.depth);
        assert_eq!(1.25, facts.step_ms);
        assert_eq!(PRIOR.as_slice(), facts.prior);
        // `PRIOR` is a `const` (as upstream's `const prior` is), so the
        // adapter's promoted slice is compared by its values above.
        assert!(facts.plain_guard);
        assert!(!facts.batched);
        assert_eq!(
            Some(DraftKv {
                bytes: 4096,
                dtype: KvDtype::Bf16,
                scope: KvScope::Stream,
            }),
            facts.draft_kv
        );
        assert_eq!(12_288, facts.stream_bytes);
        assert!(facts.trees);
        assert_eq!(&m.costs[..3], facts.window_costs);
        assert_eq!(&m.costs[..3], facts.lane_costs);
        assert!(std::ptr::eq(
            facts.window_costs.as_ptr(),
            facts.lane_costs.as_ptr()
        ));
        // Upstream's struct defaults stay in place for the fields the
        // adapter does not set.
        let defaults = Facts::default();
        assert_eq!(defaults.fixed_block, facts.fixed_block);
        assert_eq!(defaults.shared_heads, facts.shared_heads);
        assert_eq!(defaults.copy_match, facts.copy_match);
        assert_eq!(defaults.tree_nodes, facts.tree_nodes);
        assert_eq!(defaults.shared_cap, facts.shared_cap);
        assert_eq!(defaults.chances, facts.chances);
        assert_eq!(defaults.confidence_floor, facts.confidence_floor);
        assert_eq!(defaults.slack, facts.slack);
        assert_eq!(defaults.copy_first, facts.copy_first);
        assert_eq!(defaults.hold_costs, facts.hold_costs);
        assert_eq!(defaults.lazy_rows, facts.lazy_rows);
        assert_eq!(defaults.prompt_reach, facts.prompt_reach);
        assert_eq!(defaults.absorb_ms, facts.absorb_ms);
        assert_eq!(defaults.prefill_warm_last_row, facts.prefill_warm_last_row);
        m.trees = false;
        assert!(Adapter::facts(&m).batched);
    }

    /// Port-added: the seven-entry prior table is upstream's exact sequence,
    /// strictly falling to depth six and flat at its final pair.
    #[test]
    fn port_added_prior_table_is_the_reference_acceptance_by_depth() {
        assert_eq!(
            [0.7, 0.55, 0.45, 0.4, 0.35, 0.3, 0.3],
            PRIOR
        );
        assert_eq!(7, PRIOR.len());
        assert!(PRIOR.iter().all(|p| (0.0..=1.0).contains(p)));
        assert!(PRIOR[..6].windows(2).all(|w| w[0] > w[1]));
        assert_eq!(PRIOR[5], PRIOR[6]);
        let m = mtp(16, 3, false, 64, 128, 0.5, 0);
        assert_eq!(PRIOR.as_slice(), Adapter::facts(&m).prior);
    }

    /// Port-added: `limit_shared_drafts` stays on through the `Drafted`
    /// wrapper whatever the target's own flag, unless a confidence floor
    /// suppresses it; target costs survive an empty adapter table and are
    /// replaced by a populated one.
    #[test]
    fn port_added_limit_shared_drafts_and_cost_override_through_drafted() {
        let costs = [
            Cost {
                width: 1,
                ms: 7.0,
            },
            Cost {
                width: 16,
                ms: 19.0,
            },
        ];
        for target_limit in [false, true] {
            let m = mtp(16, 3, false, 64, 128, 2.0, 0);
            let wrapped = Drafted::init(
                Box::new(Fake::new()),
                Box::new(ContractDrafter { m }),
            )
            .unwrap();
            let target = LaneModel {
                limit_shared_drafts: target_limit,
                window_costs: &costs,
                lane_costs: &costs,
                ..lane_facts()
            };
            let facts = wrapped.facts(target);
            assert!(facts.limit_shared_drafts);
            // An empty adapter cost table leaves the target's tables alone.
            assert_eq!(costs.as_slice(), facts.window_costs);
            assert_eq!(costs.as_slice(), facts.lane_costs);
        }

        let mut m = mtp(16, 3, false, 64, 128, 2.0, 1);
        m.costs[0] = Cost {
            width: 8,
            ms: 21.0,
        };
        let wrapped = Drafted::init(
            Box::new(Fake::new()),
            Box::new(ContractDrafter { m }),
        )
        .unwrap();
        let target = LaneModel {
            window_costs: &costs,
            lane_costs: &costs,
            ..lane_facts()
        };
        let facts = wrapped.facts(target);
        assert_eq!(&[Cost { width: 8, ms: 21.0 }], facts.window_costs);
        assert_eq!(&[Cost { width: 8, ms: 21.0 }], facts.lane_costs);

        // A confidence floor on the target clears the retained limit.
        let m = mtp(16, 3, false, 64, 128, 2.0, 0);
        let wrapped = Drafted::init(
            Box::new(Fake::new()),
            Box::new(ContractDrafter { m }),
        )
        .unwrap();
        let confidence = LaneModel {
            draft_confidence: Some(0.4),
            ..lane_facts()
        };
        assert!(!wrapped.facts(confidence).limit_shared_drafts);
    }
}
