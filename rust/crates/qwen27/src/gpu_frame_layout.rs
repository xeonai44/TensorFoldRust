//! Host allocation tables for the aggregate row frame and its `frameBytes`
//! walk.
//!
//! Port of the pure-host slices `zig/src/families/qwen27/gpu_frame.zig`
//! (`allocationSizes` :18, `small_rows` :47, `scratch_fields` :48,
//! `decodeSizes` :50, `slotsOf` :91) and `prompt_memory.zig`'s `frameBytes`
//! :24. The Metal frame, standby bank and their uploads stay device gaps; the
//! existing macOS-gated `gpu_frame.rs` carries an older 33-field frame and is
//! left untouched.

use crate::config::Config;
use tensorfold_core::tree_slots::Step;

/// The buffer fields upstream sizes (`gpu_frame.zig:7  Field`), in enum order.
///
/// The first 33 are the fields the older macOS `gpu_frame.rs` names; the
/// remaining 18 are the routed block, the prompt tail's dims, the looped
/// stream planes and the flow row.
pub const FIELD_COUNT: usize = 51;

/// The prompt pass's rows at most (upstream `gpu_frame.zig:10  max_rows`).
pub const MAX_ROWS: u32 = 2048;
/// The logits rows a frame keeps (upstream `gpu_frame.zig:16  logit_rows`).
pub const LOGIT_ROWS: u32 = 128;
/// Rows up to which no standby decode bank is kept
/// (upstream `gpu_frame.zig:47  small_rows`).
pub const SMALL_ROWS: u32 = 512;

/// The buffer indices of `scratch_fields` (`gpu_frame.zig:48`), in order:
/// hidden, residual, input, sums, mixed, mixer_out, output, z, a, b, query,
/// key, value, norm_query, norm_key, q_gate, gate, up, activated, act_sums,
/// h_streams and mhc_coeff.
pub const SCRATCH_FIELDS: [usize; 22] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 48, 49,
];

/// The router matrix's padded rows (upstream `widths.zig:305  routerRows`),
/// or zero when the model is dense.
fn router_rows(c: &Config) -> usize {
    if c.moe() {
        crate::widths::router_rows(c.experts)
    } else {
        0
    }
}

/// The bytes of every one of the frame's 51 buffers for `capacity` rows.
///
/// Upstream: `gpu_frame.zig:18  pub fn allocationSizes`.
#[must_use]
pub fn allocation_sizes(c: &Config, capacity: u32) -> [usize; FIELD_COUNT] {
    let cap = capacity as usize;
    let mp = 16 * capacity.div_ceil(16) as usize;
    let slots = if c.moe() { cap * (c.top_k + 1) } else { 0 };
    let gdn_v = c.gdn_value_dim();
    let gdn_qkv = c.gdn_qkv_dim();
    let q = c.q_dim();
    let kv = c.kv_dim();
    let hidden = c.hidden;
    let inter = c.intermediate;
    let v_heads = c.v_heads;
    let experts = c.experts;
    let moe_inter = c.moe_intermediate;
    [
        // ids, dims, positions
        cap * 4,
        8 * 4,
        3 * cap * 4,
        // hidden, residual, input
        cap * hidden * 2,
        cap * hidden * 2,
        cap * hidden * 2,
        // sums
        mp * hidden.max(inter).max(gdn_v) / 64 * 4,
        // mixed
        cap * gdn_qkv.max(q).max(2 * inter).max(gdn_v + 2 * v_heads) * 2,
        // mixer_out, output
        cap * gdn_v * 2,
        cap * hidden * 2,
        // z, a, b
        cap * gdn_v * 2,
        cap * v_heads * 2,
        cap * v_heads * 2,
        // query, key, value, norm_query, norm_key, q_gate, gate, up,
        // activated, act_sums
        cap * c.heads * c.head_dim * 2,
        cap * kv * 2,
        cap * kv * 2,
        cap * c.heads * c.head_dim * 2,
        cap * kv * 2,
        cap * q * 2,
        cap * inter * 2,
        cap * inter * 2,
        cap * inter * 2,
        mp * inter / 64 * 4,
        // logits, drawn, eps, parents, windows, row_slots, segments, keeps,
        // kept_rows, rotated_key
        (capacity.min(LOGIT_ROWS) as usize) * c.vocab * 2,
        cap * 4,
        4,
        cap * 4,
        cap * c.conv_kernel * 4,
        cap * 4,
        cap * 16,
        cap * 16,
        cap * 4,
        cap * kv * 2,
        // takes, slot_steps, router
        cap * 4,
        cap * std::mem::size_of::<Step>(),
        cap * router_rows(c) * 2,
        // picks, route_weights, offsets, order, sorted_weights, sorted_rows,
        // expert_gate, expert_up, expert_act, expert_out, expert_sums
        slots * 4,
        slots * 4,
        (experts + 1) * 4,
        slots * 4,
        slots * 4,
        slots * hidden * 2,
        slots * moe_inter * 2,
        slots * moe_inter * 2,
        slots * moe_inter * 2,
        slots * hidden * 2,
        slots * hidden.max(moe_inter) / 64 * 4,
        // tail_dims, h_streams, mhc_coeff, flows
        8 * 4,
        if c.looped { cap * 2 * hidden * 2 } else { 0 },
        if c.looped { cap * 6 * 2 } else { 0 },
        cap * 4,
    ]
}

/// The standby decode bank's 22 buffer widths: the scratch fields' widths at
/// `min(capacity, SMALL_ROWS)`.
///
/// Upstream: `gpu_frame.zig:50  pub fn decodeSizes`.
#[must_use]
pub fn decode_sizes(c: &Config, capacity: u32) -> [usize; 22] {
    let widths = allocation_sizes(c, capacity.min(SMALL_ROWS));
    let mut result = [0usize; 22];
    for (out, field) in result.iter_mut().zip(SCRATCH_FIELDS) {
        *out = widths[field];
    }
    result
}

/// Slots a pass of `rows` makes: each row's top-k picks and its shared expert.
///
/// Upstream: `gpu_frame.zig:91  Frame.slotsOf`.
#[must_use]
pub fn slots_of(top_k: u32, rows: u32) -> u32 {
    rows * (top_k + 1)
}

/// Frame bytes: the 51 aligned buffers, plus for a frame wider than
/// `SMALL_ROWS` the 22 aligned buffers of its standby decode bank.
///
/// Upstream: `prompt_memory.zig:24  pub fn frameBytes`; `buffers` is
/// `prompt_memory.zig:18` (each width at least 16 bytes, rounded up to
/// 16 KiB).
#[must_use]
pub fn frame_bytes(c: &Config, rows: u32) -> usize {
    let mut total = crate::prompt_memory::buffers(&allocation_sizes(c, rows));
    if rows > SMALL_ROWS {
        total += crate::prompt_memory::buffers(&decode_sizes(c, rows));
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dense_27b() -> Config {
        Config::default()
    }

    fn routed_a3b() -> Config {
        Config {
            hidden: 2048,
            intermediate: 512,
            layers: 40,
            vocab: 248_320,
            heads: 16,
            kv_heads: 2,
            head_dim: 256,
            k_heads: 16,
            v_heads: 32,
            dk: 128,
            dv: 128,
            conv_kernel: 4,
            experts: 256,
            top_k: 8,
            moe_intermediate: 512,
            ..Config::default()
        }
    }

    /// Port-added: the 51-field layout's enum order, scratch indices and
    /// slots formula match `gpu_frame.zig:7/18/48/91`.
    #[test]
    fn field_count_scratch_indices_and_slots_match_upstream_order() {
        assert_eq!(FIELD_COUNT, 51);
        assert_eq!(MAX_ROWS, 2048);
        assert_eq!(LOGIT_ROWS, 128);
        assert_eq!(SMALL_ROWS, 512);
        assert_eq!(
            SCRATCH_FIELDS,
            [
                3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 48, 49
            ]
        );
        // hidden..act_sums are contiguous 3..=22; tail_dims is 47, h_streams 48, mhc_coeff 49
        assert_eq!(SCRATCH_FIELDS[0], 3);
        assert_eq!(SCRATCH_FIELDS[19], 22);
        assert_eq!(SCRATCH_FIELDS[20], 48);
        assert_eq!(SCRATCH_FIELDS[21], 49);
        assert_eq!(slots_of(8, 128), 128 * 9);
        assert_eq!(slots_of(0, 128), 128);
    }

    /// Port-added: the 27B dense frame's 51 sizes, aligned buffers and
    /// frameBytes with and without its standby decode bank.
    #[test]
    fn dense_27b_allocation_and_frame_bytes_match_the_formula() {
        let c = dense_27b();
        let a = allocation_sizes(&c, 128);
        assert_eq!(
            a,
            [
                512, 32, 1536, 1_310_720, 1_310_720, 1_310_720, 139_264, 8_912_896, 1_572_864,
                1_310_720, 1_572_864, 12_288, 12_288, 1_572_864, 262_144, 262_144, 1_572_864,
                262_144, 3_145_728, 4_456_448, 4_456_448, 4_456_448, 139_264, 63_569_920, 512, 4,
                512, 2_048, 512, 2_048, 2_048, 512, 262_144, 512, 1_536, 0, 0, 0, 4, 0, 0, 0, 0, 0,
                0, 0, 0, 32, 0, 0, 512
            ]
        );
        // 51 buffers aligned to 16 KiB; the widest is the logits row at 63,569,920.
        assert_eq!(crate::prompt_memory::buffers(&a), 102_383_616);
        assert_eq!(frame_bytes(&c, 128), 102_383_616);
        // capacity at most small_rows keeps no standby decode bank
        assert_eq!(frame_bytes(&c, 512), 217_300_992);
        // capacity 1024 adds the 22-buffer decode bank sized at 512 rows
        let decode = decode_sizes(&c, 1024);
        assert_eq!(
            decode,
            [
                5_242_880, 5_242_880, 5_242_880, 557_056, 35_651_584, 6_291_456, 5_242_880,
                6_291_456, 49_152, 49_152, 6_291_456, 1_048_576, 1_048_576, 6_291_456, 1_048_576,
                12_582_912, 17_825_792, 17_825_792, 17_825_792, 557_056, 0, 0
            ]
        );
        assert_eq!(frame_bytes(&c, 1024), 522_797_056);
        // logits rows cap at 128
        assert_eq!(allocation_sizes(&c, 1024)[23], 128 * 248_320 * 2);
        // slot_steps is one 12-byte core Step a row
        assert_eq!(std::mem::size_of::<Step>(), 12);
        assert_eq!(a[34], 128 * 12);
    }

    /// Port-added: the routed frame sizes its picks, expert rows and router
    /// padding from top_k and experts, while a dense frame leaves them zero.
    #[test]
    fn routed_a3b_allocation_uses_slots_router_and_expert_widths() {
        let c = routed_a3b();
        let a = allocation_sizes(&c, 128);
        assert_eq!(a.len(), 51);
        // slots = 128 * (8 + 1) = 1152; routerRows(256) = ceil(257/64)*64 = 320
        assert_eq!(a[35], 128 * 320 * 2);
        assert_eq!(a[36], 1_152 * 4);
        assert_eq!(a[38], 257 * 4);
        assert_eq!(a[41], 1_152 * 2048 * 2);
        assert_eq!(a[42], 1_152 * 512 * 2);
        assert_eq!(a[45], 1_152 * 2048 * 2);
        assert_eq!(a[46], 1_152 * 2048 / 64 * 4);
        assert_eq!(frame_bytes(&c, 128), 88_621_056);
        // the dense 27B has no routed slots
        let d = allocation_sizes(&dense_27b(), 128);
        assert_eq!((d[35], d[36], d[38], d[41], d[46]), (0, 0, 4, 0, 0));
        // looped model adds the two stream planes (h_streams, mhc_coeff) and keeps flows
        let looped = Config {
            looped: true,
            ..dense_27b()
        };
        let l = allocation_sizes(&looped, 128);
        assert_eq!(l[48], 128 * 2 * 5120 * 2);
        assert_eq!(l[49], 128 * 6 * 2);
        assert_eq!(l[50], 128 * 4);
        assert_eq!(l[47], 32);
        assert!(frame_bytes(&looped, 128) > frame_bytes(&dense_27b(), 128));
    }
}
