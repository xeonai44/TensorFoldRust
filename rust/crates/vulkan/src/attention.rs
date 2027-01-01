//! Qwen3.5-2B Vulkan attention host plans: half-split RoPE, V scatter, causal SDPA
//! and gate geometry plus the view-kind checks.
//!
//! Port of the pure host planners of `zig/src/vulkan/attention.zig` (399 lines;
//! lines 243-386 planners/kinds, tests at 302-398). The `Attention` pipeline
//! owner, shader image table, `init`/`deinit`, command recording and the
//! embedded-shader-source mask walk stay hardware-only and are not ported.

use crate::dispatch;
use crate::ops;
use crate::tensor::{Kind, View};

/// Upstream: `attention.zig:15  pub const Error = dispatch.Error || error{ContextTooLong}`.
pub type Error = dispatch::Error;

/// Upstream: `attention.zig:22  pub const query_heads`.
pub const QUERY_HEADS: u64 = 8;
/// Upstream: `attention.zig:23  pub const kv_heads`.
pub const KV_HEADS: u64 = 2;
/// Upstream: `attention.zig:24  pub const head_dim`.
pub const HEAD_DIM: u64 = 256;
/// Upstream: `attention.zig:26  pub const rotary_pairs`.
pub const ROTARY_PAIRS: u64 = 32;
/// Upstream: `attention.zig:27  pub const theta`.
pub const THETA: f32 = 1e7;
/// Upstream: `attention.zig:29  pub const scale = 1.0 / 16.0`.
pub const SCALE: f32 = 1.0 / 16.0;
/// Upstream: `attention.zig:31  pub const max_visible_keys`.
pub const MAX_VISIBLE_KEYS: u64 = 7168;
/// Upstream: `attention.zig:33  const sdpa_shared_bytes`.
pub const SDPA_SHARED_BYTES: u64 = 30720;
/// Upstream: `attention.zig:53  const gate_row_elems`.
pub const GATE_ROW_ELEMS: u64 = QUERY_HEADS * HEAD_DIM; // 2048
/// Upstream: `attention.zig:54  const gate_row_words`.
pub const GATE_ROW_WORDS: u64 = GATE_ROW_ELEMS / 2;
/// Upstream: `attention.zig:233  const rope_flags`.
pub const ROPE_FLAGS: u32 = 1 | 8;
/// Upstream: `attention.zig:51  const gate_push_bytes`.
pub const GATE_PUSH_BYTES: u32 = 4;

/// Upstream: `attention.zig:242  pub const RopePlan`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RopePlan {
    pub rows: u32,
    pub heads: u32,
    pub words: u32,
    pub elements: u32,
}

/// Rope geometry: bf16 addresses packed words (two halves), f32 addresses elements.
///
/// Upstream: `attention.zig:245  pub fn ropePlan`.
pub fn rope_plan(
    out_elements: u64,
    in_elements: u64,
    rows: u64,
    heads: u64,
) -> Result<RopePlan, Error> {
    if rows == 0 || rows > u64::from(u32::MAX) {
        return Err(Error::Invalid);
    }
    let row_elems = heads.saturating_mul(HEAD_DIM);
    let total = rows.saturating_mul(row_elems);
    if in_elements != total || out_elements != total {
        return Err(Error::Invalid);
    }
    if heads != QUERY_HEADS && heads != KV_HEADS {
        return Err(Error::Invalid);
    }
    Ok(RopePlan {
        rows: rows as u32,
        heads: heads as u32,
        words: ops::cast32(total / 2)?, // one word per bf16 pair
        elements: ops::cast32(total)?,
    })
}

/// V scatter geometry (rows of 2*256 elements into a capacity cache).
///
/// Upstream: `attention.zig:262  pub const VCopyPlan`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VCopyPlan {
    pub elements: u32,
}

/// Upstream: `attention.zig:265  pub fn vCopyPlan`.
pub fn v_copy_plan(rows: u64, capacity: u64, v_elements: u64) -> Result<VCopyPlan, Error> {
    if rows == 0 || capacity == 0 || rows > capacity {
        return Err(Error::Invalid);
    }
    let row_elems = KV_HEADS * HEAD_DIM;
    let total = rows.saturating_mul(row_elems);
    if v_elements != total {
        return Err(Error::Invalid);
    }
    if capacity.saturating_mul(row_elems) > u64::from(u32::MAX) {
        return Err(Error::TooLarge); // output offsets stay u32
    }
    Ok(VCopyPlan {
        elements: ops::cast32(total)?,
    })
}

/// Causal SDPA row r sees prefix+r+1 keys, including its own; later keys are unread.
///
/// Upstream: `attention.zig:277  pub const AttendPlan`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttendPlan {
    pub rows: u32,
    pub total_keys: u32,
}

/// Upstream: `attention.zig:280  pub fn attendPlan`.
#[allow(clippy::too_many_arguments)]
pub fn attend_plan(
    prefix: u64,
    rows: u64,
    capacity: u64,
    q_elements: u64,
    y_elements: u64,
    k_elements: u64,
    v_elements: u64,
) -> Result<AttendPlan, Error> {
    if rows == 0 || rows > u64::from(u32::MAX) {
        return Err(Error::Invalid);
    }
    let total = prefix.checked_add(rows).ok_or(Error::TooLarge)?;
    if capacity == 0 || total > capacity {
        return Err(Error::OutOfRange);
    }
    if total > MAX_VISIBLE_KEYS {
        return Err(Error::ContextTooLong);
    }
    let row_elems = QUERY_HEADS * HEAD_DIM;
    if q_elements != rows.saturating_mul(row_elems) || y_elements != rows.saturating_mul(row_elems)
    {
        return Err(Error::Invalid);
    }
    let cache_elems = KV_HEADS.saturating_mul(capacity).saturating_mul(HEAD_DIM);
    if k_elements != cache_elems || v_elements != cache_elems {
        return Err(Error::Invalid);
    }
    if capacity.saturating_mul(HEAD_DIM) > u64::from(u32::MAX) {
        return Err(Error::TooLarge);
    }
    Ok(AttendPlan {
        rows: rows as u32,
        total_keys: ops::cast32(total)?,
    })
}

/// Gate geometry; words covers the bf16 pair count, elements the f32 count.
///
/// Upstream: `attention.zig:298  pub const GatePlan`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GatePlan {
    pub rows: u32,
    pub words: u32,
    pub elements: u32,
}

/// Upstream: `attention.zig:301  pub fn gatePlan`.
pub fn gate_plan(
    out_elements: u64,
    ctx_elements: u64,
    qraw_elements: u64,
    rows: u64,
) -> Result<GatePlan, Error> {
    if rows == 0 || rows > u64::from(u32::MAX) {
        return Err(Error::Invalid);
    }
    if ctx_elements != rows.saturating_mul(GATE_ROW_ELEMS)
        || out_elements != rows.saturating_mul(GATE_ROW_ELEMS)
    {
        return Err(Error::Invalid);
    }
    if qraw_elements != rows.saturating_mul(2 * GATE_ROW_ELEMS) {
        return Err(Error::Invalid);
    }
    Ok(GatePlan {
        rows: rows as u32,
        words: ops::cast32(rows * GATE_ROW_WORDS)?,
        elements: ops::cast32(rows * GATE_ROW_ELEMS)?,
    })
}

/// `attend`'s kinds: y and queries share bf16 (narrow) or f32 (wide); the K/V cache
/// views are always bf16 rows.
///
/// Upstream: `attention.zig:315  fn attendKinds`.
pub fn attend_kinds(
    y: &View,
    queries: &View,
    cache_keys: &View,
    cache_values: &View,
) -> Result<(), Error> {
    if y.kind != queries.kind || (queries.kind != Kind::Bf16 && queries.kind != Kind::F32) {
        return Err(Error::Invalid);
    }
    if cache_keys.kind != Kind::Bf16 || cache_values.kind != Kind::Bf16 {
        return Err(Error::Invalid);
    }
    Ok(())
}

/// `gateOutput`'s kinds: out, ctx and qraw share one kind and only bf16 or f32
/// selects a kernel.
///
/// Upstream: `attention.zig:323  fn gateKinds`.
pub fn gate_kinds(out: &View, ctx: &View, qraw: &View) -> Result<(), Error> {
    if out.kind != Kind::Bf16 && out.kind != Kind::F32 {
        return Err(Error::Invalid);
    }
    if ctx.kind != out.kind || qraw.kind != out.kind {
        return Err(Error::Invalid);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Device;
    use crate::memory::{Buffer, Kind as BufferKind};

    fn buffer(dev: &Device) -> Buffer {
        let words: u64 = 4096;
        Buffer {
            dev: dev as *const Device,
            handle: std::ptr::null_mut(),
            memory: std::ptr::null_mut(),
            len: words * 4,
            kind: BufferKind::Device,
            mapped: None,
            coherent: false,
        }
    }

    /// Mirrors attention.zig:302 "ropePlan derives the word count and refuses torn or foreign shapes".
    #[test]
    fn rope_plan_derives_the_word_count_and_refuses_torn_or_foreign_shapes() {
        let plan = rope_plan(4 * 8 * 256, 4 * 8 * 256, 4, QUERY_HEADS).unwrap();
        assert_eq!(plan.words, 4 * 8 * 128);
        assert_eq!(plan.elements, 4 * 8 * 256);
        let kv = rope_plan(3 * 2 * 256, 3 * 2 * 256, 3, KV_HEADS).unwrap();
        assert_eq!(kv.words, 3 * 2 * 128);
        assert_eq!(kv.elements, 3 * 2 * 256);
        assert_eq!(
            rope_plan(4 * 8 * 256 + 1, 4 * 8 * 256, 4, QUERY_HEADS),
            Err(Error::Invalid)
        );
        assert_eq!(
            rope_plan(4 * 8 * 256, 4 * 8 * 256, 4, 4),
            Err(Error::Invalid)
        ); // not the model's head count
        assert_eq!(rope_plan(0, 0, 0, QUERY_HEADS), Err(Error::Invalid));
        assert_eq!(
            rope_plan(1 << 35, 1 << 35, 1 << 24, QUERY_HEADS),
            Err(Error::TooLarge)
        ); // words past u32
    }

    /// Mirrors attention.zig:316 "attendPlan keeps the causal prefix and refuses long or torn contexts".
    #[test]
    fn attend_plan_keeps_the_causal_prefix_and_refuses_long_or_torn_contexts() {
        // rows > 1: each row's visible count is prefix + row + 1.
        let plan = attend_plan(
            100,
            3,
            128,
            3 * 8 * 256,
            3 * 8 * 256,
            2 * 128 * 256,
            2 * 128 * 256,
        )
        .unwrap();
        assert_eq!(plan.total_keys, 103);
        assert_eq!(plan.rows, 3);
        assert_eq!(
            attend_plan(
                126,
                3,
                128,
                3 * 2048,
                3 * 2048,
                2 * 128 * 256,
                2 * 128 * 256
            ),
            Err(Error::OutOfRange)
        );
        let cap = MAX_VISIBLE_KEYS + 1;
        assert_eq!(
            attend_plan(
                MAX_VISIBLE_KEYS,
                1,
                cap,
                2048,
                2048,
                2 * cap * 256,
                2 * cap * 256
            ),
            Err(Error::ContextTooLong)
        );
        assert_eq!(
            attend_plan(0, 3, 128, 2 * 2048, 3 * 2048, 2 * 128 * 256, 2 * 128 * 256),
            Err(Error::Invalid)
        );
        assert_eq!(
            attend_plan(0, 3, 128, 3 * 2048, 3 * 2048, 2 * 127 * 256, 2 * 128 * 256),
            Err(Error::Invalid)
        );
        assert_eq!(
            attend_plan(
                0,
                1,
                1 << 25,
                2048,
                2048,
                2 * (1 << 25) * 256,
                2 * (1 << 25) * 256
            ),
            Err(Error::TooLarge)
        );
    }

    /// Mirrors attention.zig:331 "vCopyPlan refuses rows past capacity and caches past u32 offsets".
    #[test]
    fn v_copy_plan_refuses_rows_past_capacity_and_caches_past_u32_offsets() {
        let plan = v_copy_plan(4, 16, 4 * 2 * 256).unwrap();
        assert_eq!(plan.elements, 4 * 2 * 256);
        assert_eq!(v_copy_plan(17, 16, 17 * 2 * 256), Err(Error::Invalid));
        assert_eq!(v_copy_plan(4, 16, 5 * 2 * 256), Err(Error::Invalid));
        assert_eq!(v_copy_plan(1, 1 << 24, 2 * 256), Err(Error::TooLarge));
    }

    /// Mirrors attention.zig:340 "gatePlan derives the word count and refuses torn rows".
    #[test]
    fn gate_plan_derives_the_word_count_and_refuses_torn_rows() {
        let plan = gate_plan(4 * 2048, 4 * 2048, 4 * 4096, 4).unwrap();
        assert_eq!(plan.words, 4 * 1024);
        assert_eq!(plan.elements, 4 * 2048);
        assert_eq!(
            gate_plan(4 * 2048, 4 * 2048 + 1, 4 * 4096, 4),
            Err(Error::Invalid)
        );
        assert_eq!(
            gate_plan(4 * 2048, 4 * 2048, 4 * 4095, 4),
            Err(Error::Invalid)
        );
        assert_eq!(gate_plan(0, 0, 0, 0), Err(Error::Invalid));
    }

    /// Mirrors attention.zig:351 "attendKinds accepts bf16 or f32 q/y and refuses every non-bf16 cache view".
    #[test]
    fn attend_kinds_accepts_bf16_or_f32_q_y_and_refuses_every_non_bf16_cache_view() {
        let dev = Device::default();
        let buf = buffer(&dev);
        let words: u64 = 4096;
        let bf = View::init(&buf, Kind::Bf16, 0, words / 2).unwrap();
        let f3 = View::init(&buf, Kind::F32, 0, words / 4).unwrap();
        assert_eq!(attend_kinds(&bf, &bf, &bf, &bf), Ok(()));
        assert_eq!(attend_kinds(&f3, &f3, &bf, &bf), Ok(()));
        assert_eq!(attend_kinds(&bf, &bf, &f3, &bf), Err(Error::Invalid)); // an f32 K view is not a cache row
        assert_eq!(attend_kinds(&f3, &f3, &bf, &f3), Err(Error::Invalid)); // and neither is an f32 V view
        let u16v = View::init(&buf, Kind::U16, 0, words / 2).unwrap();
        assert_eq!(attend_kinds(&bf, &bf, &u16v, &bf), Err(Error::Invalid)); // u16 matches bf16's extent
        assert_eq!(attend_kinds(&bf, &bf, &u16v, &u16v), Err(Error::Invalid)); // matching u16 K/V is still not a cache row
        assert_eq!(attend_kinds(&bf, &f3, &bf, &bf), Err(Error::Invalid)); // mixed q/y kinds still refuse
    }

    /// Mirrors attention.zig:369 "gateKinds accepts only the narrow and wide kinds on all three views".
    #[test]
    fn gate_kinds_accepts_only_the_narrow_and_wide_kinds_on_all_three_views() {
        let dev = Device::default();
        let buf = buffer(&dev);
        let words: u64 = 4096;
        let bf = View::init(&buf, Kind::Bf16, 0, words / 2).unwrap();
        let f3 = View::init(&buf, Kind::F32, 0, words / 4).unwrap();
        let u16v = View::init(&buf, Kind::U16, 0, words / 2).unwrap();
        assert_eq!(gate_kinds(&bf, &bf, &bf), Ok(()));
        assert_eq!(gate_kinds(&f3, &f3, &f3), Ok(()));
        assert_eq!(gate_kinds(&u16v, &u16v, &u16v), Err(Error::Invalid)); // matching integer views selected gate_bf16 before
        assert_eq!(gate_kinds(&f3, &bf, &f3), Err(Error::Invalid)); // a bf16 ctx on the f32 path
        assert_eq!(gate_kinds(&bf, &bf, &f3), Err(Error::Invalid)); // and an f32 qraw on the bf16 path
    }

    /// Mirrors attention.zig:388 "rope push flags match the masks the embedded rope shader actually tests",
    /// adapted: the Rust crate carries no embedded shader-source table, so only the
    /// host-side mask constants and push-block size are asserted.
    #[test]
    fn rope_push_flags_constants() {
        assert_eq!(ROPE_FLAGS, 1 | 8);
        assert_eq!(GATE_PUSH_BYTES, 4);
        assert_eq!(SDPA_SHARED_BYTES, 24 * 1024 + 6 * 1024);
        assert_eq!(THETA, 1e7);
        assert_eq!(SCALE, 1.0 / 16.0);
        assert_eq!(ROTARY_PAIRS, 32);
    }
}
