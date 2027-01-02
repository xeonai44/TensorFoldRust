//! Host walks for the compact GDN slot schedule and the params record.
//!
//! Mirrors the remaining walks of `zig/src/families/qwen27/gdn_test.zig`
//! (`:14` record layout is pinned inline in `gdn_contract.rs`, `:24`
//! compact schedule here).

use crate::config::Config;
use crate::gdn_contract::{Bytes, Error, Shape, Storage, WeightKinds};
use crate::gdn_plan::{MAX_ROWS, Plan, PlanError, validate_plan};
use crate::state::Window;
use tensorfold_core::tree_slots;

fn config() -> Config {
    Config::default_with(5120, 17408, 64, 248320, 24, 4, 256, 16, 48, 128, 128, 4)
}

const NATIVE: WeightKinds = WeightKinds {
    conv: Storage::Bf16,
    a_log: Storage::F32,
    dt: Storage::Bf16,
    norm: Storage::F32,
};

/// Mirrors `gdn_test.zig:24` test "compact GDN schedules isolate unequal
/// streams and overflow keeps the snapshot plan valid": a 33-row binary tree
/// and a 5-row chain share one round; the compact plan validates both
/// segment schedules, a corrupted read slot refuses, and a one-slot limit
/// falls back to the non-compact flatten with the same parents and keeps.
#[test]
fn compact_gdn_schedules_isolate_unequal_streams_and_overflow_keeps_the_snapshot_plan_valid() {
    let mut parents = [0i32; 33];
    for (row, parent) in parents.iter_mut().enumerate() {
        *parent = if row == 0 { -1 } else { ((row - 1) / 2) as i32 };
    }
    let bush = Window::init(100, &parents, 4, 128).unwrap();
    let chain = Window::init(200, &[-1, 0, 1, 2, 3], 4, 512).unwrap();
    let shape = Shape::init(config()).unwrap();
    let p = shape.params(38, 4, NATIVE).unwrap();
    let inputs = [
        crate::gdn_plan::Input {
            window: &bush,
            state_slot: 3,
            next_slot: 0,
            path: &[0, 2, 5],
        },
        crate::gdn_plan::Input {
            window: &chain,
            state_slot: 2,
            next_slot: 1,
            path: &[],
        },
    ];
    let mut plan = Plan::init(&p, &inputs).unwrap();
    assert!(plan.compact);
    assert!(plan.flowing);
    validate_plan(&shape, 4, 64, &plan).unwrap();
    tree_slots::validate(&parents, &plan.slot_steps[0..33], 0, 16).unwrap();
    tree_slots::validate(&chain.parents, &plan.slot_steps[33..], 33, 16).unwrap();
    assert_eq!(-1, plan.slot_steps[33].read_slot);
    let saved = plan.slot_steps[1];
    plan.slot_steps[1].read_slot = 15;
    assert_eq!(
        validate_plan(&shape, 4, 64, &plan),
        Err(PlanError::BadGdnPoolPlan)
    );
    plan.slot_steps[1] = saved;
    let fallback = Plan::init_slots(&p, &inputs, 1).unwrap();
    assert!(!fallback.compact);
    validate_plan(&shape, 4, 64, &fallback).unwrap();
    assert_eq!(plan.parents, fallback.parents);
    assert_eq!(plan.kept_rows, fallback.kept_rows);
    assert_eq!(
        Plan::init_slots(&p, &inputs, 0).err(),
        Some(PlanError::BadSlotPlan)
    );
    assert_eq!(
        Plan::init_slots(&p, &inputs, 17).err(),
        Some(PlanError::BadSlotPlan)
    );
}

/// Port-added walk over the new `advance` record word (`gdn_contract.zig:42`)
/// and the frame row ceiling (`gpu_frame.zig:10 max_rows` = 2048): a zero
/// advance is accepted by the byte check, a nonzero advance is refused, and
/// params accept up to 2,048 rows and refuse 2,049.
#[test]
fn params_carry_zero_advance_and_the_frame_row_ceiling_is_2048() {
    let shape = Shape::init(config()).unwrap();
    let p = shape.params(8, 4, NATIVE).unwrap();
    assert_eq!(0, p.advance);
    assert_eq!(0, p.zba_stride);
    assert!(Bytes::init(&shape, &p, NATIVE).is_ok());
    let mut advanced = p;
    advanced.advance = 1;
    assert_eq!(
        Bytes::init(&shape, &advanced, NATIVE),
        Err(Error::BadGdnDispatch)
    );
    let wide = shape.params(MAX_ROWS, 4, NATIVE).unwrap();
    assert_eq!(MAX_ROWS as u32, wide.rows);
    assert_eq!(
        shape.params(MAX_ROWS + 1, 4, NATIVE),
        Err(Error::BadGdnDispatch)
    );
    assert_eq!(2048, MAX_ROWS);
}
