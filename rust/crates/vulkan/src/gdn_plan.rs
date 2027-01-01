//! The Vulkan GDN geometry plans: split, conv prefill and decode, the
//! prefill recurrence, decode and the gated norm.
//!
//! Port of the pure-host planner `zig/src/vulkan/gdn_plan.zig` (200 lines,
//! 7 walks). The `Model` constants mirror `gdn.zig:16-25`; the rest of
//! `gdn.zig` (pipelines, shaders and dispatch) stays a device gap.

use crate::dispatch::Error;

/// The fixed Qwen3.5 linear-layer geometry these primitives serve.
///
/// Upstream: `gdn.zig:16  pub const Model`.
pub struct Model;

impl Model {
    pub const LINEAR_LAYERS: usize = 18;
    pub const HEADS: usize = 16;
    pub const HEAD_DIM: usize = 128;
    pub const TAPS: usize = 4;
    pub const CONV_CHANNELS: usize = 6144;
    pub const CONV_STATE_ROWS: usize = Self::TAPS - 1;
    pub const LINEAR_DIM: usize = Self::HEADS * Self::HEAD_DIM; // 2048
    pub const STATE_ELEMENTS: usize = Self::HEADS * Self::HEAD_DIM * Self::HEAD_DIM; // 262144 f32
}

/// The gate split's derived geometry, or the named reason it cannot run.
///
/// Upstream: `gdn_plan.zig:10  pub const SplitPlan`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplitPlan {
    pub tokens: u32,
    pub conv_channels: u32,
    pub section_elements: u32,
}

fn mul(a: u64, b: u64) -> Result<u64, Error> {
    a.checked_mul(b).ok_or(Error::TooLarge)
}

fn add(a: u64, b: u64) -> Result<u64, Error> {
    a.checked_add(b).ok_or(Error::TooLarge)
}

fn cast32(v: u64) -> Result<u32, Error> {
    u32::try_from(v).map_err(|_| Error::TooLarge)
}

/// Upstream: `gdn_plan.zig:12  pub fn splitPlan`.
#[allow(clippy::too_many_arguments)]
pub fn split_plan(
    conv_out_elements: u64,
    soa_elements: u64,
    g_elements: u64,
    beta_elements: u64,
    a_elements: u64,
    b_elements: u64,
    a_log_elements: u64,
    dt_elements: u64,
    tokens: u64,
) -> Result<SplitPlan, Error> {
    if tokens == 0 {
        return Err(Error::Invalid);
    }
    let section = mul(tokens, Model::LINEAR_DIM as u64)?;
    let rows = mul(tokens, Model::HEADS as u64)?;
    let soa = mul(section, 3)?;
    let conv = mul(tokens, Model::CONV_CHANNELS as u64)?;
    if conv_out_elements != conv || soa_elements != soa {
        return Err(Error::Invalid);
    }
    if g_elements != rows || beta_elements != rows || a_elements != rows || b_elements != rows {
        return Err(Error::Invalid);
    }
    if a_log_elements != Model::HEADS as u64 || dt_elements != Model::HEADS as u64 {
        return Err(Error::Invalid);
    }
    Ok(SplitPlan {
        tokens: cast32(tokens)?,
        conv_channels: cast32(Model::CONV_CHANNELS as u64)?,
        section_elements: cast32(section)?,
    })
}

/// Upstream: `gdn_plan.zig:28  pub const ConvPrefillPlan`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConvPrefillPlan {
    pub tokens: u32,
    pub count: u32,
    pub l_in: u32,
    pub tokens_elements: u64,
    pub state_elements: u64,
}

/// Upstream: `gdn_plan.zig:30  pub fn convPrefillPlan`.
pub fn conv_prefill_plan(
    conv_input_elements: u64,
    conv_state_in_elements: u64,
    qkv_elements: u64,
    weight_elements: u64,
    conv_state_out_elements: u64,
    tokens: u64,
) -> Result<ConvPrefillPlan, Error> {
    if tokens == 0 {
        return Err(Error::Invalid);
    }
    let rows = mul(tokens, Model::CONV_CHANNELS as u64)?;
    let state = mul(Model::CONV_STATE_ROWS as u64, Model::CONV_CHANNELS as u64)?;
    let input = add(rows, state)?;
    if conv_input_elements != input {
        return Err(Error::Invalid);
    }
    if conv_state_in_elements != state || conv_state_out_elements != state {
        return Err(Error::Invalid);
    }
    if qkv_elements != rows {
        return Err(Error::Invalid);
    }
    if weight_elements != (Model::CONV_CHANNELS * Model::TAPS) as u64 {
        return Err(Error::Invalid);
    }
    Ok(ConvPrefillPlan {
        tokens: cast32(tokens)?,
        count: cast32(rows)?,
        l_in: cast32(add(tokens, Model::CONV_STATE_ROWS as u64)?)?,
        tokens_elements: rows,
        state_elements: state,
    })
}

/// Upstream: `gdn_plan.zig:48  pub const ConvDecodePlan`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConvDecodePlan {
    pub count: u32,
    pub conv_channels: u32,
}

/// Upstream: `gdn_plan.zig:50  pub fn convDecodePlan`.
#[allow(clippy::too_many_arguments)]
pub fn conv_decode_plan(
    conv_state_in_elements: u64,
    x_elements: u64,
    weight_elements: u64,
    activated_elements: u64,
    conv_state_out_elements: u64,
    soa_elements: u64,
    g_elements: u64,
    beta_elements: u64,
    a_elements: u64,
    b_elements: u64,
    a_log_elements: u64,
    dt_elements: u64,
) -> Result<ConvDecodePlan, Error> {
    let state = mul(Model::CONV_STATE_ROWS as u64, Model::CONV_CHANNELS as u64)?;
    let channels = Model::CONV_CHANNELS as u64;
    if conv_state_in_elements != state || conv_state_out_elements != state {
        return Err(Error::Invalid);
    }
    if x_elements != channels || activated_elements != channels {
        return Err(Error::Invalid);
    }
    if weight_elements != channels * Model::TAPS as u64 {
        return Err(Error::Invalid);
    }
    if soa_elements != 3 * Model::LINEAR_DIM as u64 {
        return Err(Error::Invalid);
    }
    let heads = Model::HEADS as u64;
    if g_elements != heads || beta_elements != heads {
        return Err(Error::Invalid);
    }
    if a_elements != heads || b_elements != heads {
        return Err(Error::Invalid);
    }
    if a_log_elements != heads || dt_elements != heads {
        return Err(Error::Invalid);
    }
    Ok(ConvDecodePlan {
        count: cast32(channels)?,
        conv_channels: cast32(channels)?,
    })
}

/// Upstream: `gdn_plan.zig:63  pub const PrefillPlan`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefillPlan {
    pub tokens: u32,
    pub chunk: u32,
    pub chunks: u32,
    pub section_elements: u32,
}

/// Upstream: `gdn_plan.zig:65  pub fn prefillPlan`.
#[allow(clippy::too_many_arguments)]
pub fn prefill_plan(
    soa_elements: u64,
    g_elements: u64,
    beta_elements: u64,
    h0_elements: u64,
    y_elements: u64,
    hf_elements: u64,
    snap_elements: u64,
    tokens: u64,
    chunk: u64,
) -> Result<PrefillPlan, Error> {
    if tokens == 0 || chunk == 0 {
        return Err(Error::Invalid);
    }
    let section = mul(tokens, Model::LINEAR_DIM as u64)?;
    let soa = mul(section, 3)?;
    let rows = mul(tokens, Model::HEADS as u64)?;
    if soa_elements != soa || g_elements != rows || beta_elements != rows {
        return Err(Error::Invalid);
    }
    let state = Model::STATE_ELEMENTS as u64;
    if h0_elements != state || hf_elements != state {
        return Err(Error::Invalid);
    }
    if y_elements != section {
        return Err(Error::Invalid);
    }
    let chunks = tokens.div_ceil(chunk);
    let snap = mul(chunks - 1, state)?;
    if snap_elements != snap {
        return Err(Error::Invalid);
    }
    Ok(PrefillPlan {
        tokens: cast32(tokens)?,
        chunk: cast32(chunk)?,
        chunks: cast32(chunks)?,
        section_elements: cast32(section)?,
    })
}

/// Upstream: `gdn_plan.zig:84  pub const DecodePlan`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodePlan {}

/// Upstream: `gdn_plan.zig:86  pub fn decodePlan`.
#[allow(clippy::too_many_arguments)]
pub fn decode_plan(
    soa_elements: u64,
    a_elements: u64,
    b_elements: u64,
    a_log_u16_elements: u64,
    dt_elements: u64,
    state_in_elements: u64,
    state_out_elements: u64,
    y_elements: u64,
) -> Result<DecodePlan, Error> {
    let heads = Model::HEADS as u64;
    if soa_elements != 3 * Model::LINEAR_DIM as u64 {
        return Err(Error::Invalid);
    }
    if a_elements != heads || b_elements != heads || dt_elements != heads {
        return Err(Error::Invalid);
    }
    // f32 A_log viewed as u16 pairs: heads * 2
    if a_log_u16_elements != 2 * heads {
        return Err(Error::Invalid);
    }
    let state = Model::STATE_ELEMENTS as u64;
    if state_in_elements != state || state_out_elements != state {
        return Err(Error::Invalid);
    }
    if y_elements != Model::LINEAR_DIM as u64 {
        return Err(Error::Invalid);
    }
    Ok(DecodePlan {})
}

/// Upstream: `gdn_plan.zig:96  pub const GatedNormPlan`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GatedNormPlan {
    pub rows: u32,
}

/// Upstream: `gdn_plan.zig:99  pub fn gatedNormPlan`.
pub fn gated_norm_plan(
    out_elements: u64,
    y_elements: u64,
    z_elements: u64,
    weight_elements: u64,
    rows: u64,
    eps: f32,
) -> Result<GatedNormPlan, Error> {
    if !eps.is_finite() || eps <= 0.0 {
        return Err(Error::Invalid);
    }
    if rows == 0 {
        return Err(Error::Invalid);
    }
    let total = mul(rows, Model::LINEAR_DIM as u64)?;
    if out_elements != total || y_elements != total || z_elements != total {
        return Err(Error::Invalid);
    }
    if weight_elements != Model::HEAD_DIM as u64 {
        return Err(Error::Invalid);
    }
    let head_rows = mul(rows, Model::HEADS as u64)?;
    Ok(GatedNormPlan {
        rows: cast32(head_rows)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `gdn_plan.zig:115`: splitPlan derives the geometry and refuses
    /// wrong shapes and overflow.
    #[test]
    fn split_plan_derives_the_geometry_and_refuses_wrong_shapes_and_overflow() {
        let t: u64 = 7;
        let section = t * Model::LINEAR_DIM as u64;
        let heads = Model::HEADS as u64;
        let ch = Model::CONV_CHANNELS as u64;
        let ok = split_plan(
            t * ch,
            3 * section,
            t * heads,
            t * heads,
            t * heads,
            t * heads,
            heads,
            heads,
            t,
        )
        .expect("split plan");
        assert_eq!(7, ok.tokens);
        assert_eq!(
            Err(Error::Invalid),
            split_plan(
                t * ch + 1,
                3 * section,
                t * heads,
                t * heads,
                t * heads,
                t * heads,
                heads,
                heads,
                t
            )
        );
        assert_eq!(
            Err(Error::Invalid),
            split_plan(
                t * ch,
                3 * section,
                t * heads,
                t * heads,
                t * heads,
                t * heads,
                heads + 1,
                heads,
                t
            )
        );
        assert_eq!(
            Err(Error::Invalid),
            split_plan(
                t * ch,
                3 * section,
                t * heads,
                t * heads,
                t * heads,
                t * heads,
                heads,
                heads,
                0
            )
        );
        // tokens=2^44 yields section=2^55; u64 geometry fits, but u32 casts return TooLarge.
        let big: u64 = 1 << 44;
        let big_section = big * Model::LINEAR_DIM as u64;
        assert_eq!(
            Err(Error::TooLarge),
            split_plan(
                big * ch,
                3 * big_section,
                big * heads,
                big * heads,
                big * heads,
                big * heads,
                heads,
                heads,
                big
            )
        );
    }

    /// Mirrors `gdn_plan.zig:128`: convPrefillPlan checks the conv input,
    /// state and weight geometry.
    #[test]
    fn conv_prefill_plan_checks_the_conv_input_state_and_weight_geometry() {
        let t: u64 = 5;
        let ch = Model::CONV_CHANNELS as u64;
        let state = Model::CONV_STATE_ROWS as u64 * ch;
        let plan = conv_prefill_plan((t + 3) * ch, state, t * ch, ch * 4, state, t).expect("plan");
        assert_eq!(8, plan.l_in);
        assert_eq!(
            Err(Error::Invalid),
            conv_prefill_plan((t + 2) * ch, state, t * ch, ch * 4, state, t)
        );
        assert_eq!(
            Err(Error::Invalid),
            conv_prefill_plan((t + 3) * ch, state, t * ch, ch * 5, state, t)
        );
        assert_eq!(
            Err(Error::Invalid),
            conv_prefill_plan((t + 3) * ch, state + ch, t * ch, ch * 4, state, t)
        );
    }

    /// Mirrors `gdn_plan.zig:138`: convDecodePlan refuses any torn decode
    /// geometry.
    #[test]
    fn conv_decode_plan_refuses_any_torn_decode_geometry() {
        let ch = Model::CONV_CHANNELS as u64;
        let state = Model::CONV_STATE_ROWS as u64 * ch;
        let heads = Model::HEADS as u64;
        let soa = 3 * Model::LINEAR_DIM as u64;
        let ok = conv_decode_plan(
            state,
            ch,
            ch * 4,
            ch,
            state,
            soa,
            heads,
            heads,
            heads,
            heads,
            heads,
            heads,
        )
        .expect("plan");
        assert_eq!(ok.count as u64, ch);
        assert_eq!(
            Err(Error::Invalid),
            conv_decode_plan(
                state,
                ch + 2,
                ch * 4,
                ch,
                state,
                soa,
                heads,
                heads,
                heads,
                heads,
                heads,
                heads
            )
        );
        assert_eq!(
            Err(Error::Invalid),
            conv_decode_plan(
                state,
                ch,
                ch * 4,
                ch,
                state,
                soa,
                heads,
                heads,
                heads,
                heads,
                heads,
                heads + 1
            )
        );
    }

    /// Mirrors `gdn_plan.zig:148`: prefillPlan derives chunks and the snapshot
    /// size, refusing snap mismatch.
    #[test]
    fn prefill_plan_derives_chunks_and_the_snapshot_size_refusing_snap_mismatch() {
        let t: u64 = 130;
        let chunk: u64 = 64;
        let section = t * Model::LINEAR_DIM as u64;
        let state = Model::STATE_ELEMENTS as u64;
        let rows = t * Model::HEADS as u64;
        // Three chunks need two interior snapshots; chunk c restores slot c-1, so size is (chunks-1)*state.
        let plan = prefill_plan(
            3 * section,
            rows,
            rows,
            state,
            section,
            state,
            2 * state,
            t,
            chunk,
        )
        .expect("plan");
        assert_eq!(3, plan.chunks);
        assert_eq!(64, plan.chunk);
        // the out-of-range slot counts: too many, too few, and an unsnapped zero (chunks > 1 needs a snap)
        assert_eq!(
            Err(Error::Invalid),
            prefill_plan(
                3 * section,
                rows,
                rows,
                state,
                section,
                state,
                3 * state,
                t,
                chunk
            )
        );
        assert_eq!(
            Err(Error::Invalid),
            prefill_plan(
                3 * section,
                rows,
                rows,
                state,
                section,
                state,
                state,
                t,
                chunk
            )
        );
        assert_eq!(
            Err(Error::Invalid),
            prefill_plan(3 * section, rows, rows, state, section, state, 0, t, chunk)
        );
        assert_eq!(
            Err(Error::Invalid),
            prefill_plan(3 * section, rows, rows, state, section, state, 0, t, 0)
        );
        let single =
            prefill_plan(3 * section, rows, rows, state, section, state, 0, t, t).expect("plan");
        assert_eq!(1, single.chunks);
        // Large chunk near u64 max must not overflow ceiling division; cast32 refuses cleanly with TooLarge.
        assert_eq!(
            Err(Error::TooLarge),
            prefill_plan(
                3 * section,
                rows,
                rows,
                state,
                section,
                state,
                0,
                t,
                u64::MAX
            )
        );
    }

    /// Mirrors `gdn_plan.zig:168`: the common prefill graph admits decode and
    /// full prompt chunks.
    #[test]
    fn the_common_prefill_graph_admits_decode_and_full_prompt_chunks() {
        let ch = Model::CONV_CHANNELS as u64;
        let conv_state = Model::CONV_STATE_ROWS as u64 * ch;
        let state = Model::STATE_ELEMENTS as u64;
        for tokens in [1u64, 31, 32] {
            let conv = conv_prefill_plan(
                (tokens + Model::CONV_STATE_ROWS as u64) * ch,
                conv_state,
                tokens * ch,
                ch * Model::TAPS as u64,
                conv_state,
                tokens,
            )
            .expect("conv plan");
            assert_eq!(tokens as u32, conv.tokens);
            assert_eq!((tokens + Model::CONV_STATE_ROWS as u64) as u32, conv.l_in);
            let section = tokens * Model::LINEAR_DIM as u64;
            let rows = tokens * Model::HEADS as u64;
            let recurrence = prefill_plan(
                3 * section,
                rows,
                rows,
                state,
                section,
                state,
                0,
                tokens,
                tokens,
            )
            .expect("prefill plan");
            assert_eq!(1, recurrence.chunks);
            assert_eq!(tokens as u32, recurrence.chunk);
        }
    }

    /// Mirrors `gdn_plan.zig:183`: decodePlan checks the u16 A_log window and
    /// the fixed decode shapes.
    #[test]
    fn decode_plan_checks_the_u16_a_log_window_and_the_fixed_decode_shapes() {
        let heads = Model::HEADS as u64;
        let linear = Model::LINEAR_DIM as u64;
        let state = Model::STATE_ELEMENTS as u64;
        assert_eq!(
            Ok(DecodePlan {}),
            decode_plan(
                3 * linear,
                heads,
                heads,
                2 * heads,
                heads,
                state,
                state,
                linear
            )
        );
        assert_eq!(
            Err(Error::Invalid),
            decode_plan(3 * linear, heads, heads, heads, heads, state, state, linear)
        );
        assert_eq!(
            Err(Error::Invalid),
            decode_plan(
                3 * linear,
                heads,
                heads,
                2 * heads,
                heads,
                state + 4,
                state,
                linear
            )
        );
    }

    /// Mirrors `gdn_plan.zig:190`: gatedNormPlan is the per-head 128 norm and
    /// refuses torn geometry.
    #[test]
    fn gated_norm_plan_is_the_per_head_128_norm_and_refuses_torn_geometry() {
        let rows: u64 = 3;
        let total = rows * Model::LINEAR_DIM as u64;
        // rows = tokens; the plan dispatches tokens*16 head-rows, weight [128]
        let plan =
            gated_norm_plan(total, total, total, Model::HEAD_DIM as u64, rows, 1e-6).expect("plan");
        assert_eq!((3 * Model::HEADS) as u32, plan.rows);
        // the old 2048 global-row weight is REFUSED
        assert_eq!(
            Err(Error::Invalid),
            gated_norm_plan(total, total, total, Model::LINEAR_DIM as u64, rows, 1e-6)
        );
        assert_eq!(
            Err(Error::Invalid),
            gated_norm_plan(total + 2, total, total, Model::HEAD_DIM as u64, rows, 1e-6)
        );
        assert_eq!(
            Err(Error::Invalid),
            gated_norm_plan(total, total, total, Model::HEAD_DIM as u64, rows, 0.0)
        );
        assert_eq!(
            Err(Error::Invalid),
            gated_norm_plan(total, total, total, Model::HEAD_DIM as u64, 0, 1e-6)
        );
    }
}
