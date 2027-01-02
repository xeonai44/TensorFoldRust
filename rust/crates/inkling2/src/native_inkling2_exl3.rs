//! Inkling 2 Mini EXL3 on Metal: the host admission/profile/state-size policy
//! shared with `native_inkling2`, without loading a device.
//!
//! Port of `zig/src/native/inkling2_exl3.zig` (428 lines),
//! `inkling2_exl3_profile.zig` and the pure size functions of
//! `metal_exl3/state.zig` / `attention_plan.zig`. Live-checkpoint DSpark
//! release/unwind walks stay device/OS gaps.

use std::path::Path;

use crate::native_inkling2::{refusal, OpenPolicy};

// ---- metal_exl3/profile.zig

pub const GIB: u64 = 1 << 30;
pub const PROMPT_ROWS_32GB: u32 = 4096;
pub const PROMPT_ROWS_24GB: u32 = 512;
pub const PROMPT_ROWS_16GB: u32 = 128;
pub const PROMPT_ROWS_BARE: u32 = 512;

/// Chip-aware and RAM-aware execution profile (pure value struct).
#[derive(Clone, Debug, PartialEq)]
pub struct Profile {
    pub fast: bool,
    pub tensor_units: bool,
    pub prompt_rows: u32,
    pub split_cb: u32,
    pub router_wide: bool,
    pub attn_gqa3: bool,
    pub attn_gqa3_v2: bool,
    pub attn_gqa3_v2_direct: bool,
    pub fuse_ungated_norm: bool,
    pub fuse_rel_prep: bool,
    pub fuse_kv_conv_prep: bool,
    pub fuse_mlp_post: bool,
    pub prefill_loop_w7: bool,
    pub prefill_one_tg: bool,
    pub prefill_conv_fast: bool,
    pub decode_cb_batch: bool,
    pub loop_decode_w8: bool,
    pub exl3_aux_w9: bool,
    pub tree_conv_fuse_w10: bool,
    pub gnr_gated_w10: bool,
    pub prep_w10: bool,
    pub exl3_epi: bool,
    pub exl3_gu_par: bool,
    pub exl3_rot_hoist: bool,
    pub exl3_rot_row: bool,
    pub exl3_fuse_swiglu_rot: bool,
    pub units_const_cb: bool,
    pub df2_trim: bool,
    pub df2_from_clamp: bool,
    pub df2_one_cb: bool,
    pub df2_batch_attend: bool,
    pub df2_fast_topk: bool,
    pub df2_q4: bool,
    pub df2_q4_head: bool,
    pub df2_fast_hold: bool,
    pub df2_fuse_cb: bool,
    pub df2_fuse_ops: bool,
    pub prefill_warm_drafter: bool,
    pub draft_max_lanes: u32,
    pub shared_drafts: u32,
    pub df2_tree: bool,
    pub df2_tree_budget: u32,
    pub df2_floor: Option<f64>,
    pub k2_fast: bool,
    pub k3_fast: bool,
    pub k4_fast: bool,
    pub k6_fast: bool,
    pub units_per_halves: bool,
    pub par_reduce: bool,
    pub units_v3: bool,
    pub exl3_decode_small_m: bool,
    pub df2_q4_8kb: bool,
    pub prefill_attn_m5u: bool,
    pub prefill_attn_w4: bool,
    pub exl3_prefill_w6: bool,
    pub exl3_prefill_group_par: bool,
    pub exl3_prefill_epi_fast: bool,
}

impl Profile {
    /// The bare portable profile: all fast flags off, prompt rows 512.
    ///
    /// Upstream: `metal_exl3/profile.zig:74  pub fn bare`.
    #[must_use]
    pub fn bare() -> Profile {
        Profile {
            fast: false,
            tensor_units: false,
            prompt_rows: PROMPT_ROWS_BARE,
            split_cb: 0,
            router_wide: false,
            attn_gqa3: false,
            attn_gqa3_v2: false,
            attn_gqa3_v2_direct: false,
            fuse_ungated_norm: false,
            fuse_rel_prep: false,
            fuse_kv_conv_prep: false,
            fuse_mlp_post: false,
            prefill_loop_w7: false,
            prefill_one_tg: false,
            prefill_conv_fast: false,
            decode_cb_batch: false,
            loop_decode_w8: false,
            exl3_aux_w9: false,
            tree_conv_fuse_w10: false,
            gnr_gated_w10: false,
            prep_w10: false,
            exl3_epi: true,
            exl3_gu_par: false,
            exl3_rot_hoist: false,
            exl3_rot_row: false,
            exl3_fuse_swiglu_rot: false,
            units_const_cb: false,
            df2_trim: false,
            df2_from_clamp: false,
            df2_one_cb: false,
            df2_batch_attend: false,
            df2_fast_topk: false,
            df2_q4: false,
            df2_q4_head: false,
            df2_fast_hold: false,
            df2_fuse_cb: false,
            df2_fuse_ops: false,
            prefill_warm_drafter: false,
            draft_max_lanes: 0,
            shared_drafts: 3,
            df2_tree: false,
            df2_tree_budget: 8,
            df2_floor: None,
            k2_fast: false,
            k3_fast: false,
            k4_fast: false,
            k6_fast: false,
            units_per_halves: false,
            par_reduce: false,
            units_v3: false,
            exl3_decode_small_m: false,
            df2_q4_8kb: false,
            prefill_attn_m5u: false,
            prefill_attn_w4: false,
            exl3_prefill_w6: false,
            exl3_prefill_group_par: false,
            exl3_prefill_epi_fast: false,
        }
    }

    /// Prompt chunk width from host RAM.
    ///
    /// Upstream: `metal_exl3/profile.zig:123  pub fn promptRowsForRam`.
    #[must_use]
    pub fn prompt_rows_for_ram(fast_profile: bool, ram_bytes: u64) -> u32 {
        if !fast_profile {
            return PROMPT_ROWS_BARE;
        }
        if ram_bytes == 0 || ram_bytes >= 32 * GIB {
            return PROMPT_ROWS_32GB;
        }
        if ram_bytes >= 20 * GIB {
            return PROMPT_ROWS_24GB;
        }
        PROMPT_ROWS_16GB
    }

    /// Whether `rows` is a whole 128-row query tile choice.
    #[must_use]
    pub fn prompt_rows_choice(rows: u32) -> bool {
        matches!(rows, 128 | 512 | 1024 | 2048 | 4096)
    }

    /// Resolve the fast/tensor-unit profile at `ram_bytes`.
    ///
    /// Upstream: `metal_exl3/profile.zig:134  pub fn resolve`.
    #[must_use]
    pub fn resolve(fast_profile: bool, tensor_units: bool, ram_bytes: u64) -> Profile {
        if !fast_profile {
            return Profile::bare();
        }
        let mut p = Profile {
            fast: true,
            tensor_units,
            prompt_rows: Profile::prompt_rows_for_ram(true, ram_bytes),
            ..Profile::bare()
        };
        p.router_wide = true;
        p.attn_gqa3 = true;
        p.attn_gqa3_v2 = true;
        p.attn_gqa3_v2_direct = true;
        p.fuse_ungated_norm = true;
        p.fuse_rel_prep = true;
        p.fuse_kv_conv_prep = true;
        p.fuse_mlp_post = true;
        p.prefill_loop_w7 = true;
        p.prefill_one_tg = true;
        p.prefill_conv_fast = true;
        p.decode_cb_batch = true;
        p.loop_decode_w8 = true;
        p.exl3_aux_w9 = true;
        p.tree_conv_fuse_w10 = true;
        p.gnr_gated_w10 = true;
        p.prep_w10 = true;
        p.exl3_epi = true;
        p.exl3_gu_par = true;
        p.exl3_rot_hoist = true;
        p.exl3_rot_row = true;
        p.exl3_fuse_swiglu_rot = true;
        p.units_const_cb = true;
        p.df2_trim = true;
        p.df2_from_clamp = true;
        p.df2_one_cb = true;
        p.df2_batch_attend = true;
        p.df2_fast_topk = true;
        p.df2_q4 = true;
        p.df2_q4_head = true;
        p.df2_fast_hold = true;
        p.df2_fuse_cb = true;
        p.df2_fuse_ops = true;
        p.prefill_warm_drafter = true;
        p.draft_max_lanes = 12;
        p.shared_drafts = 7;
        p.df2_tree = true;
        p.df2_tree_budget = 8;
        p.df2_floor = Some(0.4);
        if tensor_units {
            p.k2_fast = true;
            p.k3_fast = true;
            p.k4_fast = true;
            p.k6_fast = true;
            p.units_per_halves = true;
            p.par_reduce = true;
            p.units_v3 = true;
            p.exl3_decode_small_m = true;
            p.df2_q4_8kb = true;
            p.prefill_attn_m5u = true;
            p.prefill_attn_w4 = true;
            p.exl3_prefill_w6 = true;
            p.exl3_prefill_group_par = true;
            p.exl3_prefill_epi_fast = true;
        }
        p
    }

    /// Resolver for hosts at or above 32 GiB (`ram_bytes = 0`).
    #[must_use]
    pub fn resolve_for_chip(fast_profile: bool, tensor_units: bool) -> Profile {
        Profile::resolve(fast_profile, tensor_units, 0)
    }
}

/// True when `dir` is an Inkling 2 Mini EXL3 or Block-FP8 checkpoint.
///
/// Upstream: `inkling2_exl3_profile.zig:11  pub fn shouldHandle`.
#[must_use]
pub fn should_handle(dir: &Path) -> bool {
    for name in ["exl3-layer-00.safetensors", "dense-00001.safetensors"] {
        if dir.join(name).exists() {
            return true;
        }
    }
    if let Ok(bytes) = std::fs::read(dir.join("checkpoint.json")) {
        if bytes.windows("inkling2-mini-exl3".len()).any(|w| w == b"inkling2-mini-exl3")
            || bytes.windows("exl3_modules".len()).any(|w| w == b"exl3_modules")
            || bytes.windows("block-fp8-e4m3".len()).any(|w| w == b"block-fp8-e4m3")
        {
            return true;
        }
    }
    let Ok(bytes) = std::fs::read(dir.join("config.json")) else {
        return false;
    };
    let Ok(doc) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
        return false;
    };
    let Some(root) = doc.as_object() else {
        return false;
    };
    let model_type = root.get("model_type").and_then(|v| v.as_str()).unwrap_or("");
    if model_type != "inkling2" {
        if let Some(qm) = root
            .get("quantization_config")
            .and_then(|qc| qc.as_object())
            .and_then(|qc| qc.get("quant_method"))
            .and_then(|qm| qm.as_str())
        {
            if qm.eq_ignore_ascii_case("exl3") {
                return true;
            }
        }
    }
    false
}

// ---- metal_exl3/state.zig + attention_plan.zig pure sizes

pub const VISIT_SLOTS: usize = 48;
pub const MAX_VISIT_SLOTS: usize = 72;
pub const BATCH_ROWS: usize = 64;
pub const PROMPT_ROWS: usize = 512;
pub const MAX_ROWS: usize = 4096;
pub const MAX_ATTENTION_STRIDE: usize = 64;
pub const WINDOW_ROWS: usize = 16;
pub const HIDDEN: usize = 2304;
pub const QUERY_WIDTH: usize = 3072;
pub const KV_WIDTH: usize = 1024;
pub const REL_WIDTH: usize = 384;
pub const INTERMEDIATE: usize = 1152;
pub const VOCABULARY: usize = 200_058;
pub const EXPERTS_PER_TOKEN: usize = 8;
pub const MESSAGE_ENTRIES: usize = 48;
pub const BLOCK_SLOTS: usize = 4;
pub const MAX_SEGMENTS: usize = 64;
const CONV_ROW_VALUES: usize = 1024 + 1024 + 2304 + 2304;
const TILE_KEYS: usize = 64;
const HEAD_DIM: usize = 128;
const EXTENT: usize = 1024;
const SEG_SIZE: usize = 24;
const CONV_SEG_SIZE: usize = 72;
const CONV_DYN_SEG_SIZE: usize = 32;
const TREE_SEG_SIZE: usize = 592;
const ARGMAX_PARTS: usize = VOCABULARY.div_ceil(8);

const fn align_forward(v: usize, to: usize) -> usize {
    v.div_ceil(to) * to
}

/// `attention_plan.ringFor`.
#[must_use]
pub const fn ring_for(window: usize, rows: usize) -> usize {
    align_forward(window + rows - 1, TILE_KEYS)
}

/// Upstream: `metal_exl3/state.zig:54  pub fn slidingRingFor`.
#[must_use]
pub const fn sliding_ring_for(chunk_rows: usize) -> usize {
    ring_for(1024, chunk_rows)
}

/// Fixed sliding ring at the 512-row prompt chunk.
#[must_use]
pub const fn sliding_ring() -> usize {
    sliding_ring_for(PROMPT_ROWS)
}

#[must_use]
pub const fn conv_bytes_for(visits: usize) -> usize {
    visits * 3 * CONV_ROW_VALUES * 2
}

#[must_use]
pub const fn taps_bytes_for(visits: usize) -> usize {
    visits * (3 + WINDOW_ROWS) * CONV_ROW_VALUES * 2
}

#[must_use]
pub const fn global_visits(visits: usize) -> usize {
    visits / 6
}

#[must_use]
pub const fn global_slots(capacity: usize) -> usize {
    align_forward(capacity, TILE_KEYS)
}

#[must_use]
pub const fn global_plane_bytes(ring_slots: usize) -> usize {
    ring_slots * KV_WIDTH * 2
}

#[must_use]
pub const fn kv_bytes_for_ring(
    capacity: usize,
    visits: usize,
    ring_slots: usize,
) -> usize {
    let row_bytes = KV_WIDTH * 2;
    let global = global_visits(visits);
    (visits - global) * ring_slots * 2 * row_bytes
        + global * 2 * global_plane_bytes(global_slots(capacity))
}

#[must_use]
pub const fn cache_bytes_for_ring(
    capacity: usize,
    visits: usize,
    ring_slots: usize,
) -> usize {
    kv_bytes_for_ring(capacity, visits, ring_slots)
        + conv_bytes_for(visits)
        + taps_bytes_for(visits)
        + conv_bytes_for(visits)
        + VOCABULARY * 4
}

#[must_use]
pub const fn cache_bytes_for(capacity: usize, visits: usize) -> usize {
    cache_bytes_for_ring(capacity, visits, sliding_ring())
}

#[must_use]
pub const fn cache_bytes(capacity: usize) -> usize {
    cache_bytes_for(capacity, VISIT_SLOTS)
}

/// Upstream: `metal_exl3/state.zig:406  pub fn sizesWith`.
#[must_use]
pub fn sizes_with(
    rows: usize,
    attn_stride: usize,
    visits: usize,
    otf_msg: bool,
    otf_rel: bool,
) -> [usize; 50] {
    let r = rows;
    let h = HIDDEN;
    let q = QUERY_WIDTH;
    let kv = KV_WIDTH;
    let bf = 2;
    let fp = 4;
    let batch_cap = r.min(BATCH_ROWS);
    let meta_mult = if r > BATCH_ROWS { 2 } else { 1 };
    let msg_bytes = if r > BATCH_ROWS && otf_msg {
        r * MESSAGE_ENTRIES * 2 * fp
    } else {
        r * MESSAGE_ENTRIES * h * fp
    };
    let rel_tab_bytes = if r > BATCH_ROWS && otf_rel {
        16
    } else {
        r * 24 * EXTENT * bf
    };
    [
        meta_mult * r * 4,
        meta_mult * r * 4,
        meta_mult * r * 4,
        meta_mult * MAX_SEGMENTS * SEG_SIZE,
        r * h * bf,
        r * h * bf,
        r * BLOCK_SLOTS * h * bf,
        r * h * bf,
        r * h * bf,
        msg_bytes,
        r * h * fp,
        3 * r * h * fp,
        3 * r * h * fp,
        r * h * fp,
        r * h * fp,
        r * h * bf,
        r * h * bf,
        r * h * bf,
        r * q * bf,
        r * kv * bf,
        r * kv * bf,
        r * REL_WIDTH * bf,
        r * 24 * bf,
        r * q * bf,
        r * kv * bf,
        r * kv * bf,
        (3 + r) * h * bf,
        r * q * bf,
        r * REL_WIDTH * bf,
        rel_tab_bytes,
        r * 24 * attn_stride * HEAD_DIM * fp,
        r * 24 * attn_stride * 2 * fp,
        r * q * bf,
        r * h * bf,
        r * h * bf,
        r * h * bf,
        r * EXPERTS_PER_TOKEN * 4,
        r * EXPERTS_PER_TOKEN * fp,
        r * 128 * fp,
        r * EXPERTS_PER_TOKEN * INTERMEDIATE * bf,
        r * EXPERTS_PER_TOKEN * h * bf,
        r * h * bf,
        r * h * bf,
        visits * 3 * MAX_SEGMENTS * CONV_SEG_SIZE,
        visits * 2 * MAX_SEGMENTS * CONV_DYN_SEG_SIZE,
        MAX_SEGMENTS * TREE_SEG_SIZE,
        batch_cap * VOCABULARY * fp,
        batch_cap * ARGMAX_PARTS * fp,
        batch_cap * ARGMAX_PARTS * 4,
        batch_cap * 4,
    ]
}

/// The scratch of a plan of `visits` visits with explicit OTF message and
/// relative-bias compaction flags.
///
/// Upstream: `metal_exl3/state.zig:438  pub fn scratchBytesWith`.
#[must_use]
pub fn scratch_bytes_with(
    rows: usize,
    attn_stride: usize,
    visits: usize,
    otf_msg: bool,
    otf_rel: bool,
) -> usize {
    sizes_with(rows, attn_stride, visits, otf_msg, otf_rel)
        .iter()
        .sum()
}

/// The scratch of a plan of `visits` visits: conservative full-size (no OTF
/// compaction).
///
/// Upstream: `metal_exl3/state.zig:445  pub fn scratchBytesFor`.
#[must_use]
pub fn scratch_bytes_for(rows: usize, attn_stride: usize, visits: usize) -> usize {
    scratch_bytes_with(rows, attn_stride, visits, false, false)
}

// ---- profile and exl3 open policy

/// EXL3's RAM-aware budget: on <=18 GiB Macs an unfixed budget also caps at
/// the device working set and the safety margin shrinks to 512 MiB.
///
/// Upstream: `inkling2_exl3.zig:343  pub fn cacheBudget`.
///
/// # Errors
/// [`crate::native_inkling2::BadLoadLimit`] for a non-positive or non-finite limit.
pub fn cache_budget(
    ram: u64,
    working_set: u64,
    text: Option<&str>,
    resident: u64,
) -> Result<u64, crate::native_inkling2::BadLoadLimit> {
    let gib = 1u64 << 30;
    let value = text.unwrap_or("").trim_matches([' ', '\t']);
    let auto_small = value.is_empty() && ram > 0 && ram <= 18 * gib;
    let mut limit = (ram as f64 * 0.75) as u64;
    if auto_small && working_set > 0 {
        limit = limit.min(working_set);
    }
    if !value.is_empty() {
        let gb: f64 = value
            .parse()
            .map_err(|_| crate::native_inkling2::BadLoadLimit)?;
        if !gb.is_finite() || gb <= 0.0 {
            return Err(crate::native_inkling2::BadLoadLimit);
        }
        let cap = ram.min(working_set);
        let bytes = gb * 1e9;
        limit = if bytes >= cap as f64 {
            cap
        } else {
            bytes as u64
        };
    }
    let margin: u64 = if auto_small { 512 << 20 } else { 2 << 30 };
    Ok(if limit > resident.saturating_add(margin) {
        limit - resident - margin
    } else {
        0
    })
}

/// The longest context whose state fits `bytes` for a plan of `visits` visits.
///
/// Upstream: `inkling2_exl3.zig:371  pub fn longest`.
#[must_use]
pub fn longest(
    bytes: u64,
    most: u32,
    streams: u64,
    draft_fixed: u64,
    draft_token: u64,
    draft_shared_token: u64,
) -> usize {
    longest_for(VISIT_SLOTS, bytes, most, streams, draft_fixed, draft_token, draft_shared_token)
}

/// The longest context for a plan of `visits` visits at the default ring.
///
/// Upstream: `inkling2_exl3.zig:379  pub fn longestFor`.
#[must_use]
pub fn longest_for(
    visits: usize,
    bytes: u64,
    most: u32,
    streams: u64,
    draft_fixed: u64,
    draft_token: u64,
    draft_shared_token: u64,
) -> usize {
    longest_for_ring(
        visits,
        sliding_ring(),
        bytes,
        most,
        streams,
        draft_fixed,
        draft_token,
        draft_shared_token,
    )
}

/// As `longest_for` with an explicit ring.
///
/// Upstream: `inkling2_exl3.zig:383  pub fn longestForRing`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn longest_for_ring(
    visits: usize,
    ring_slots: usize,
    bytes: u64,
    most: u32,
    streams: u64,
    draft_fixed: u64,
    draft_token: u64,
    draft_shared_token: u64,
) -> usize {
    let one = cache_bytes_for_ring(1, visits, ring_slots) as u64
        + streams * (draft_fixed + draft_token)
        + draft_shared_token;
    if one > bytes {
        return 0;
    }
    let mut lo: usize = 1;
    let mut hi: usize = most as usize;
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        let need = cache_bytes_for_ring(mid, visits, ring_slots) as u64
            + streams * (draft_fixed + draft_token * mid as u64)
            + draft_shared_token * mid as u64;
        if need <= bytes {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

/// Default unfixed lanes cap to 2 on <= 18 GiB Macs.
///
/// Upstream: `inkling2_exl3.zig:308  pub fn effectiveLanes`.
#[must_use]
pub fn effective_lanes(requested: u32, lanes_fixed: bool, ram_bytes: u64) -> u32 {
    let base = requested.max(1);
    if !lanes_fixed && ram_bytes > 0 && ram_bytes <= 18 * GIB {
        base.min(2)
    } else {
        base
    }
}

/// Per-lane short-request token budget for pool sizing.
pub const LANE_POOL_SIZING_TOKENS: usize = 1024;

/// Caps concurrent lanes to how many short streams fit `pool_budget`.
///
/// Upstream: `inkling2_exl3.zig:324  pub fn poolCappedLanes`.
#[must_use]
pub fn pool_capped_lanes(
    lanes_n: u32,
    pool_budget: u64,
    visits: usize,
    ring_slots: usize,
    window: usize,
) -> u32 {
    let base = lanes_n.max(1);
    let per_stream = cache_bytes_for_ring(
        window.clamp(1, LANE_POOL_SIZING_TOKENS),
        visits,
        ring_slots,
    ) as u64;
    if per_stream == 0 {
        return base;
    }
    let fit = base.min((pool_budget / per_stream) as u32);
    fit.max(1)
}

/// Why a draft gate width was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BadDraftGate;

/// The draft gate stream width: empty/0 closes; `n` gives `n + 1` (wrapping past u32 max refuses).
///
/// Upstream: `inkling2_exl3.zig:332  pub fn draftGateWidth`.
///
/// # Errors
/// [`BadDraftGate`] for a non-integer, non-positive or overflowing width.
pub fn draft_gate_width(text: &str) -> Result<u32, BadDraftGate> {
    let value = text.trim_matches([' ', '\t']);
    if value.is_empty() {
        return Ok(0);
    }
    let n: u32 = value.parse().map_err(|_| BadDraftGate)?;
    if n == 0 {
        return Ok(0);
    }
    n.checked_add(1).ok_or(BadDraftGate)
}

/// The EXL3 opener's pre-load admission refusal.
#[must_use]
pub fn open_problem(o: OpenPolicy) -> Option<&'static str> {
    refusal(o)
}

#[cfg(test)]
#[allow(clippy::field_reassign_with_default)]
mod tests {
    use super::*;
    use crate::native_inkling2::{context_problem, drafter_directory, load_problem};

    fn open() -> OpenPolicy {
        OpenPolicy::default()
    }

    /// Mirrors `inkling2_exl3_profile.zig:74  test "Profile splits portable Metal 3 defaults cleanly from M5 tensor-unit defaults and scales prompt_rows by RAM"`.
    #[test]
    fn profile_splits_portable_metal3_defaults_from_m5_tensor_units_and_scales_prompt_rows_by_ram() {
        let bare = Profile::bare();
        assert!(!bare.fast && !bare.units_v3 && !bare.attn_gqa3);
        assert_eq!(512, bare.prompt_rows);
        let portable = Profile::resolve_for_chip(true, false);
        assert!(portable.fast && !portable.tensor_units);
        assert_eq!(4096, portable.prompt_rows);
        assert!(portable.attn_gqa3 && portable.attn_gqa3_v2 && portable.attn_gqa3_v2_direct);
        assert!(portable.df2_q4 && portable.df2_q4_head && portable.df2_fuse_ops && portable.df2_fast_hold);
        assert!(portable.df2_tree && portable.exl3_rot_hoist && portable.units_const_cb);
        assert!(
            !portable.prefill_attn_m5u
                && !portable.prefill_attn_w4
                && !portable.exl3_prefill_w6
                && !portable.units_v3
        );
        let m5 = Profile::resolve_for_chip(true, true);
        assert!(m5.fast && m5.tensor_units);
        assert!(m5.prefill_attn_m5u && m5.prefill_attn_w4 && m5.exl3_prefill_w6 && m5.units_v3);
        assert_eq!(128, Profile::resolve(true, false, 16 * GIB).prompt_rows);
        assert_eq!(512, Profile::resolve(true, true, 24 * GIB).prompt_rows);
        assert_eq!(4096, Profile::resolve(true, true, 36 * GIB).prompt_rows);
        assert_eq!(4096, Profile::resolve(true, true, 96 * GIB).prompt_rows);
    }

    /// Mirrors `inkling2_exl3_profile.zig:99  test "Profile resolves bare, M1-M4 portable, M5+ tensor-unit, and RAM-aware prompt rows"`.
    #[test]
    fn profile_resolves_bare_m4_portable_m5_tensor_unit_and_ram_aware_prompt_rows() {
        let b = Profile::bare();
        assert!(!b.fast && !b.tensor_units);
        assert_eq!(512, b.prompt_rows);
        assert_eq!(0, b.split_cb);
        assert_eq!(0, b.draft_max_lanes);
        assert_eq!(3, b.shared_drafts);
        assert!(!b.df2_tree);
        assert!(b.df2_floor.is_none());
        assert!(b.exl3_epi && !b.units_v3);
        let m4 = Profile::resolve(true, false, 16 * GIB);
        assert!(m4.fast && !m4.tensor_units);
        assert_eq!(128, m4.prompt_rows);
        assert!(m4.attn_gqa3 && m4.attn_gqa3_v2 && m4.attn_gqa3_v2_direct);
        assert!(m4.df2_q4 && m4.df2_q4_head && m4.df2_fuse_ops && m4.df2_fast_hold);
        assert!(!m4.units_v3 && !m4.prefill_attn_m5u && !m4.exl3_prefill_w6 && !m4.df2_q4_8kb);
        let m5 = Profile::resolve(true, true, 24 * GIB);
        assert!(m5.fast && m5.tensor_units);
        assert_eq!(512, m5.prompt_rows);
        assert!(m5.units_v3 && m5.prefill_attn_m5u && m5.prefill_attn_w4 && m5.exl3_prefill_w6);
        assert!(m5.exl3_prefill_group_par && m5.exl3_prefill_epi_fast && m5.df2_q4_8kb);
        assert_eq!(4096, Profile::resolve(true, true, 36 * GIB).prompt_rows);
        assert_eq!(4096, Profile::resolve_for_chip(true, false).prompt_rows);
        assert_eq!(512, Profile::resolve(false, true, 16 * GIB).prompt_rows);
        for rows in [128u32, 512, 1024, 2048, 4096] {
            assert!(Profile::prompt_rows_choice(rows));
        }
        for rows in [0u32, 64, 256, 640, 3000, 8192] {
            assert!(!Profile::prompt_rows_choice(rows));
        }
    }

    /// Mirrors `inkling2_exl3_profile.zig:134  test "shouldHandle ignores --loops on non-EXL3 checkpoints and detects EXL3 Mini config.json without Small"`.
    #[test]
    fn should_handle_ignores_loops_and_detects_exl3_mini_without_small() {
        let root = std::env::temp_dir().join(format!(
            "tf-inkling-exl3-probe-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let plain = root.join("plain_mini");
        std::fs::create_dir_all(&plain).unwrap();
        std::fs::write(
            plain.join("config.json"),
            r#"{"model_type":"inkling2_loop","quantization_config":{"quant_method":"modelopt"}}"#,
        )
        .unwrap();
        assert!(!should_handle(&plain));
        let mini = root.join("exl3_mini");
        std::fs::create_dir_all(&mini).unwrap();
        std::fs::write(
            mini.join("config.json"),
            r#"{"model_type":"inkling2_loop","quantization_config":{"quant_method":"exl3","format":"inkling2-mini-exl3-v2"}}"#,
        )
        .unwrap();
        assert!(should_handle(&mini));
        let small = root.join("exl3_small");
        std::fs::create_dir_all(&small).unwrap();
        std::fs::write(
            small.join("config.json"),
            r#"{"model_type":"inkling2","quantization_config":{"quant_method":"exl3"}}"#,
        )
        .unwrap();
        assert!(!should_handle(&small));
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Mirrors `inkling2_exl3_test.zig:20  test "Inkling native admission keeps DSpark opt-in and refuses --loops and learned modes"`.
    #[test]
    fn exl3_native_admission_keeps_dspark_opt_in_and_refuses_loops_and_learned_modes() {
        let mut o = open();
        assert!(refusal(o).is_none());
        assert!(drafter_directory(o).is_none());
        o.drafter = Some("checkpoint");
        assert_eq!(Some("checkpoint"), drafter_directory(o));
        o.drafts = false;
        assert!(drafter_directory(o).is_none());
        o.speed_up = Some("distributed");
        assert!(refusal(o).is_some());
        o.speed_up = None;
        o.loops = Some(2);
        assert_eq!(
            Some("inkling2_loop: the model has exactly three core passes; --loops cannot override them"),
            refusal(o)
        );
        o.loops = None;
        o.vision = true;
        assert!(refusal(o).is_none());
        o.vision = false;
        o.cfg_enabled = true;
        assert!(refusal(o).is_some());
        o.cfg_enabled = false;
        o.learn = Some("learned");
        assert!(refusal(o).is_some());
        assert!(context_problem(0, 10).is_some());
        assert!(context_problem(-1, 10).is_some());
        assert!(context_problem(11, 10).is_some());
        assert!(context_problem(10, 10).is_none());
    }

    /// Mirrors `inkling2_exl3_test.zig:48  test "Inkling native open publishes the exact admission refusal for --learn and --loops"`.
    #[test]
    fn exl3_native_open_publishes_exact_admission_refusal_for_learn_and_loops() {
        let o = OpenPolicy {
            learn_conversations: true,
            ..open()
        };
        assert_eq!(
            Some("inkling2_loop: learned disk states are not implemented; serve without --learn and --learn-conversations"),
            open_problem(o)
        );
        let lo = OpenPolicy {
            loops: Some(2),
            ..open()
        };
        assert_eq!(
            Some("inkling2_loop: the model has exactly three core passes; --loops cannot override them"),
            open_problem(lo)
        );
        assert_eq!(
            "the native Inkling 2 Mini engine cannot load this checkpoint (FileNotFound)",
            load_problem("FileNotFound")
        );
    }

    /// Mirrors `inkling2_exl3_test.zig:116  test "Inkling native draft gate width refuses anything but a stream count"`.
    #[test]
    fn exl3_native_draft_gate_width_refuses_anything_but_a_stream_count() {
        assert_eq!(Ok(0), draft_gate_width(""));
        assert_eq!(Ok(0), draft_gate_width(" 0 "));
        assert_eq!(Ok(2), draft_gate_width("1"));
        assert_eq!(Ok(13), draft_gate_width("12"));
        assert_eq!(Ok(u32::MAX), draft_gate_width("4294967294"));
        for bad in ["-1", "1.5", "x", "4294967295"] {
            assert_eq!(Err(BadDraftGate), draft_gate_width(bad));
        }
    }

    /// Mirrors `inkling2_exl3_test.zig:127  test "Inkling native load limit clamps before integer conversion"`.
    #[test]
    fn exl3_native_load_limit_clamps_before_integer_conversion() {
        let gib: u64 = 1 << 30;
        assert_eq!(
            Ok(8_000_000_000 - 5 * gib),
            cache_budget(16 * gib, 14 * gib, Some("8"), 3 * gib)
        );
        assert_eq!(
            Ok(9 * gib),
            cache_budget(16 * gib, 14 * gib, Some("1e30"), 3 * gib)
        );
        assert_eq!(Ok(0), cache_budget(4 * gib, 4 * gib, None, 3 * gib));
        for text in ["0", "-1", "nan", "inf", "bad"] {
            assert!(cache_budget(16 * gib, 14 * gib, Some(text), 3 * gib).is_err());
        }
    }

    /// Mirrors `inkling2_exl3_test.zig:137  test "Inkling native RAM-aware profile and cacheBudget fit 16 GB, 24 GB, 36 GB, and 96 GB Macs cleanly"`.
    #[test]
    fn exl3_native_ram_aware_profile_and_cache_budget_fit_macs_cleanly() {
        let gib: u64 = 1 << 30;
        let mib: u64 = 1 << 20;
        let shards_bytes = 8_856 * mib;
        let fp8_prefill_bytes = 38 * mib;
        let df2_fixed = 565 * mib;
        let df2_lane = 42 * mib + 512 * 1024;
        let exl3_128 = 50 * mib;
        let exl3_512 = 120 * mib;
        let exl3_4096 = 890 * mib;

        assert_eq!(2, effective_lanes(8, false, 16 * gib));
        assert_eq!(1, effective_lanes(1, false, 16 * gib));
        assert_eq!(4, effective_lanes(4, true, 16 * gib));
        assert_eq!(8, effective_lanes(8, true, 16 * gib));
        assert_eq!(8, effective_lanes(8, false, 24 * gib));
        assert_eq!(8, effective_lanes(8, false, 96 * gib));

        let p16 = Profile::resolve(true, false, 16 * gib);
        assert_eq!(128, p16.prompt_rows);
        let scratch16 = scratch_bytes_for(BATCH_ROWS, MAX_ATTENTION_STRIDE, VISIT_SLOTS)
            + scratch_bytes_for(p16.prompt_rows as usize, MAX_ATTENTION_STRIDE, VISIT_SLOTS);
        let resident16_df2 = shards_bytes + fp8_prefill_bytes + exl3_128 + scratch16 as u64 + df2_fixed;
        let ws16_tight = (16 * gib * 2) / 3;
        let budget16_tight = cache_budget(16 * gib, ws16_tight, None, resident16_df2).unwrap();
        let ring16 = sliding_ring_for(p16.prompt_rows as usize);
        let lanes16_def = effective_lanes(8, false, 16 * gib);
        assert!(longest_for_ring(VISIT_SLOTS, ring16, budget16_tight, 1_048_576, lanes16_def as u64, df2_lane, 0, 0) >= 4096);
        assert!(longest_for_ring(VISIT_SLOTS, ring16, budget16_tight, 1_048_576, 1, df2_lane, 0, 0) >= 4096);
        assert!(longest_for_ring(VISIT_SLOTS, ring16, budget16_tight, 1_048_576, 4, df2_lane, 0, 0) >= 4096);
        let fits16_p8_df2 = longest_for_ring(VISIT_SLOTS, ring16, budget16_tight, 1_048_576, 8, df2_lane, 0, 0);
        assert!(fits16_p8_df2 < 4096);
        let budget16_plain = cache_budget(16 * gib, ws16_tight, None, resident16_df2 - df2_fixed).unwrap();
        assert!(longest_for_ring(VISIT_SLOTS, ring16, budget16_plain, 1_048_576, 8, 0, 0, 0) >= 24_000);
        let budget16_12 = cache_budget(16 * gib, 12 * gib, None, resident16_df2).unwrap();
        assert!(longest_for_ring(VISIT_SLOTS, ring16, budget16_12, 1_048_576, lanes16_def as u64, df2_lane, 0, 0) >= 32_768);

        let p24 = Profile::resolve(true, true, 24 * gib);
        assert_eq!(512, p24.prompt_rows);
        let scratch24 = scratch_bytes_for(BATCH_ROWS, MAX_ATTENTION_STRIDE, VISIT_SLOTS)
            + scratch_bytes_for(p24.prompt_rows as usize, MAX_ATTENTION_STRIDE, VISIT_SLOTS);
        let resident24 = shards_bytes + fp8_prefill_bytes + exl3_512 + scratch24 as u64 + df2_fixed;
        let budget24_16 = cache_budget(24 * gib, 16 * gib, None, resident24).unwrap();
        assert!(longest_for_ring(VISIT_SLOTS, sliding_ring_for(p24.prompt_rows as usize), budget24_16, 1_048_576, 8, df2_lane, 0, 0) >= 100_000);
        let budget24_18 = cache_budget(24 * gib, 18 * gib, None, resident24).unwrap();
        assert!(longest_for_ring(VISIT_SLOTS, sliding_ring_for(p24.prompt_rows as usize), budget24_18, 1_048_576, 8, df2_lane, 0, 0) >= 160_000);

        let p36 = Profile::resolve(true, false, 36 * gib);
        assert_eq!(4096, p36.prompt_rows);
        let scratch36 = scratch_bytes_for(BATCH_ROWS, MAX_ATTENTION_STRIDE, VISIT_SLOTS)
            + scratch_bytes_for(p36.prompt_rows as usize, MAX_ATTENTION_STRIDE, VISIT_SLOTS);
        let resident36 = shards_bytes + fp8_prefill_bytes + exl3_4096 + scratch36 as u64 + df2_fixed;
        let budget36 = cache_budget(36 * gib, 27 * gib, None, resident36).unwrap();
        assert!(longest_for_ring(VISIT_SLOTS, sliding_ring_for(p36.prompt_rows as usize), budget36, 1_048_576, 8, df2_lane, 0, 0) >= 150_000);

        let p96 = Profile::resolve(true, true, 96 * gib);
        assert_eq!(4096, p96.prompt_rows);
        let budget96 = cache_budget(96 * gib, 72 * gib, None, resident36).unwrap();
        assert_eq!(1_048_576, longest_for_ring(VISIT_SLOTS, sliding_ring_for(p96.prompt_rows as usize), budget96, 1_048_576, 8, df2_lane, 0, 0));
    }

    /// Mirrors `inkling2_exl3_test.zig:206  test "Inkling native longest context accounts target, streams and shared draft scores"`.
    #[test]
    fn exl3_native_longest_context_accounts_target_streams_and_shared_draft_scores() {
        let budget = cache_bytes(7) as u64 + 2 * (11 + 7 * 13) + 7 * 17;
        assert_eq!(7, longest(budget, 8, 2, 11, 13, 17));
        assert_eq!(0, longest(cache_bytes(1) as u64 - 1, 8, 1, 0, 0, 0));
        assert_eq!(
            4096,
            longest_for(VISIT_SLOTS, cache_bytes(4096) as u64, 1 << 20, 1, 0, 0, 0)
        );
        let token = crate::native_inkling2::dspark_token_bytes();
        let fixed = crate::native_inkling2::dspark_stream_bytes(0)
            + crate::native_inkling2::DSPARK_RING_SLACK * token;
        for n in [1usize, 127, 128, 129, 4096, 262_144] {
            let bound = fixed + n as u64 * token;
            assert!(bound >= crate::native_inkling2::dspark_stream_bytes(n));
            assert!(
                bound - crate::native_inkling2::dspark_stream_bytes(n)
                    <= crate::native_inkling2::DSPARK_RING_SLACK * token
            );
        }
        let shared = crate::native_inkling2::dspark_score_bytes(1, true)
            - crate::native_inkling2::dspark_score_bytes(0, true);
        assert_eq!(
            262_144,
            longest(36 << 30, 262_144, 8, fixed, token, shared)
        );
    }

    /// Mirrors `inkling2_exl3.zig:413  test "inkling2 poolCappedLanes caps explicit --parallel 8 on 16 GiB stream-state pool"`.
    #[test]
    fn exl3_pool_capped_lanes_caps_explicit_parallel_8_on_16gib_pool() {
        let gib: u64 = 1 << 30;
        let ring16 = sliding_ring_for(128);
        let pool_16g = (12 * gib) / 10;
        assert_eq!(5, pool_capped_lanes(8, pool_16g, VISIT_SLOTS, ring16, 24_000));
        assert_eq!(4, pool_capped_lanes(4, pool_16g, VISIT_SLOTS, ring16, 24_000));
        assert_eq!(1, pool_capped_lanes(8, 0, VISIT_SLOTS, ring16, 24_000));
        let ring24 = sliding_ring_for(512);
        assert_eq!(8, pool_capped_lanes(8, 4 * gib, VISIT_SLOTS, ring24, 100_000));
    }

    /// Mirrors `prefill_wave6_test.zig:317` test "inkling2 scratch sizesWith
    /// honors explicit otf_msg/otf_rel without env reads". Labelled
    /// adaptation: the loop pipeline handles become three booleans through
    /// [`crate::metal_wave_plan`]'s `can_otf`/`use_otf`.
    #[test]
    fn scratch_sizes_with_honors_explicit_otf_flags_without_env_reads() {
        use crate::metal_wave_plan::{can_otf, use_otf};
        let bare = Profile::bare();
        let r = bare.prompt_rows as usize;
        let msg_idx = 9;
        let rel_idx = 29;
        let full = sizes_with(
            r,
            MAX_ATTENTION_STRIDE,
            VISIT_SLOTS,
            bare.prefill_loop_w7,
            false,
        );
        assert_eq!(full[msg_idx], r * MESSAGE_ENTRIES * HIDDEN * 4);
        assert_eq!(full[rel_idx], r * 24 * EXTENT * 2);
        assert_eq!(
            scratch_bytes_with(r, MAX_ATTENTION_STRIDE, VISIT_SLOTS, false, false),
            scratch_bytes_for(r, MAX_ATTENTION_STRIDE, VISIT_SLOTS)
        );
        let otf_msg_only = sizes_with(
            r,
            MAX_ATTENTION_STRIDE,
            VISIT_SLOTS,
            true,
            false,
        );
        assert_eq!(otf_msg_only[msg_idx], r * MESSAGE_ENTRIES * 2 * 4);
        assert_eq!(otf_msg_only[rel_idx], r * 24 * EXTENT * 2);
        let otf_both = sizes_with(r, MAX_ATTENTION_STRIDE, VISIT_SLOTS, true, true);
        assert_eq!(otf_both[msg_idx], r * MESSAGE_ENTRIES * 2 * 4);
        assert_eq!(otf_both[rel_idx], 16);
        let dec = sizes_with(
            BATCH_ROWS,
            MAX_ATTENTION_STRIDE,
            VISIT_SLOTS,
            true,
            true,
        );
        assert_eq!(dec[msg_idx], BATCH_ROWS * MESSAGE_ENTRIES * HIDDEN * 4);
        assert_eq!(dec[rel_idx], BATCH_ROWS * 24 * EXTENT * 2);
        assert!(!can_otf(false, false, false));
        assert!(!can_otf(true, false, true));
        assert!(!use_otf(512, can_otf(false, false, false)));
        assert!(!use_otf(512, can_otf(true, false, true)));
        assert!(can_otf(true, true, true));
        assert!(!use_otf(64, can_otf(true, true, true)));
        assert!(use_otf(65, can_otf(true, true, true)));
    }

}
