//! Mini DSpark's tensor-unit attention launches (zig/tests/contract/metal_inkling2_dspark_units.zig).
//!
//! Port of `zig/src/core/contract/inkling2_dspark_units_metal_records.zig` (18 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "metal inkling2 dspark_units tf_ink2_dspark_attn_units",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal inkling2 dspark_units tf_ink2_dspark_attn_merge",
        threads: 128,
        tg_memory: 32,
        reserved: 128,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn the_tensor_unit_attention_s_launches_reserve_their_threads_and_carry_no_m1_m2_compile_receipts()
{
    for record in RECORDS {
        assert_eq!(record.m1, 0);
        assert_eq!(record.m2, 0);
        assert_eq!(record.threads, record.reserved);
        assert!(!record.offline);
        assert!(record.name.starts_with("metal inkling2 dspark_units "));
    }
}
