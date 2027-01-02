//! Host walk for the M3 Ultra 2,048-row prompt chain layout.
//!
//! Mirrors `zig/src/families/qwen27/attention_test.zig:41` test "M3 Ultra
//! unlocks 2048-row linear chains without 4x pob over-allocation"; the other
//! walks of that file are already inline in `attention.rs`.

use crate::attention::Field;
use crate::attention_memory::{Layout, Limits};
use crate::attention_plan::{self as planning, Geometry, Plan, Window};
use crate::prompt_rows;

#[test]
fn m3_ultra_unlocks_2048_row_linear_chains_without_4x_pob_over_allocation() {
    assert_eq!(2048, prompt_rows::requested(17, false, None));
    assert_eq!(512, prompt_rows::requested(15, false, None));
    assert_eq!(2048, prompt_rows::requested_model(15, false, true, None));
    assert_eq!(512, prompt_rows::requested_model(15, false, false, None));
    assert_eq!(512, prompt_rows::requested_model(14, false, true, None));

    let g_m3 = Geometry {
        heads: 16,
        kv_heads: 4,
        shared_prefix: false,
        fuse_chain: true,
        wide_prompt: true,
        ..Geometry::default()
    };
    assert_eq!(2048, g_m3.prompt_rows(2048));
    let fuse = Geometry {
        shared_prefix: false,
        fuse_chain: true,
        ..Geometry::default()
    };
    assert_eq!(128, fuse.prompt_rows(2048));
    let wide = Geometry {
        shared_prefix: false,
        fuse_chain: false,
        wide_prompt: true,
        ..Geometry::default()
    };
    assert_eq!(128, wide.prompt_rows(2048));

    let chain: Vec<i32> = (0..crate::gdn_plan::MAX_ROWS)
        .map(|r| r as i32 - 1)
        .collect();
    let p = Plan::init(
        &[Window {
            parents: &chain,
            start: 0,
            capacity: 4096,
        }],
        g_m3,
    )
    .unwrap();
    assert_eq!(2048, p.rows);
    assert!(!p.fused);

    let tree: Vec<i32> = (0..129).map(|r| if r == 0 { -1 } else { 0 }).collect();
    assert_eq!(
        Plan::init(
            &[Window {
                parents: &tree,
                start: 0,
                capacity: 4096,
            }],
            g_m3,
        )
        .err(),
        Some(planning::Error::AttentionCapacity)
    );

    let lim_m3 = Limits {
        rows: 2048,
        streams: 1,
        keys: 32768,
        shared_prefix: false,
        geometry: g_m3,
    };
    let lay_m3 = Layout::init(&lim_m3);
    let pob_idx = Field::Pob as usize;
    let old_b = g_m3.kv_heads as usize
        * lay_m3.tail_chunks as usize
        * lim_m3.rows
        * 16
        * g_m3.dim as usize
        * 4;
    assert!(lay_m3.sizes[pob_idx] < old_b / 2);
    assert!(
        lay_m3.sizes[pob_idx]
            >= g_m3.kv_heads as usize
                * lay_m3.chunks as usize
                * p.tiles as usize
                * 16
                * g_m3.dim as usize
                * 4
    );

    let lim_m5 = Limits {
        rows: 2048,
        streams: 1,
        keys: 32768,
        shared_prefix: true,
        geometry: Geometry {
            heads: 16,
            kv_heads: 4,
            wide_prompt: true,
            ..Geometry::default()
        },
    };
    let lay_m5 = Layout::init(&lim_m5);
    let expected_m5_b = 4 * 3 * lim_m5.rows * 16 * 256 * 4;
    assert_eq!(expected_m5_b, lay_m5.sizes[pob_idx]);

    let lim_default = Limits {
        rows: 2048,
        streams: 1,
        keys: 32768,
        shared_prefix: true,
        geometry: Geometry {
            heads: 16,
            kv_heads: 4,
            ..Geometry::default()
        },
    };
    assert_eq!(
        4 * 3 * 2048 * 16 * 256 * 4,
        Layout::init(&lim_default).sizes[pob_idx]
    );
}
