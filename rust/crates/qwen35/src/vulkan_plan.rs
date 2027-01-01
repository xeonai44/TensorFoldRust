//! Host planning and refusal rules for the Qwen3.5-2B Vulkan engine/backend.
//!
//! Port of the host slices of
//! `zig/src/families/qwen3_5/backend/vulkan/{engine,forward,backend}.zig`:
//! `max_prefill_rows`/`chunkEnd`/`staging_bytes`/`arena_bytes`/`Error`/
//! `admitVendor`/`planFor`/`logitsReady`/`skipPostStateTail`/`persistentBytes`
//! (`engine.zig:12`–`:68`), `wide_layers`/`actKind`/`max_gdn_chunk`/
//! `ExtractQPlan`/`extractQPlan`/`useConvDecode` (`forward.zig:12`–`:22`,
//! `:182`–`:206`), and `max_prompt_rows`/`max_capacity`/`validPrompt`/
//! `samplingRefused`/`facts` plus the ownership/window/draft guards
//! (`backend.zig:11`–`:27`, `:46`–`:60`, `:85`–`:185`).
//!
//! The mirrored walks are `engine.zig:360`, `:370`, `:379`, `:393`, `:414`,
//! `:428`, `:435`, `:452`, `forward.zig:210`, `:217`, `backend.zig:197`,
//! `:209`, `:226`, `:239` and `:258`.
//!
//! Labelled adaptation: Vulkan device/pipeline/command/forward code,
//! `Engine.init`/`prefill*`/`draw` and the `Vulkan` backend vtable are
//! excluded (unported device runtime). The callback guards are pure functions
//! over opaque stream ids and plain window/draft descriptors instead of raw
//! Zig pointers; they encode the same pre-engine refusal order. `facts`
//! returns the safe `tensorfold_lanes::config::Model` directly.

use crate::config;
use crate::vulkan_state::{self, MAX_CAPACITY};
use crate::vulkan_weights::Kind;

/// Each prompt pass uses chunks of at most 64 rows (forward.zig:12).
pub const MAX_PREFILL_ROWS: usize = 64;
/// Layers 0..4 keep f32 activation stores (forward.zig:15 = state.wide_layers).
pub const WIDE_LAYERS: usize = vulkan_state::WIDE_LAYERS;
/// The GDN prefill scan's chunk cap (forward.zig:22).
pub const MAX_GDN_CHUNK: u64 = MAX_PREFILL_ROWS as u64;
/// The staged-transfer buffer (engine.zig:20).
pub const STAGING_BYTES: u64 = 8 << 20;
/// The scratch arena (engine.zig:22).
pub const ARENA_BYTES: u64 = 16 << 20;
/// Backend prompt cap (backend.zig:11).
pub const MAX_PROMPT_ROWS: usize = MAX_PREFILL_ROWS;
/// Backend capacity ceiling (backend.zig:14).
pub const BACKEND_MAX_CAPACITY: usize = MAX_CAPACITY;

/// The host refusals (engine.zig:25, `logitsReady`'s `Invalid`, and the lane
/// names backend.zig returns from its callbacks).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    ContextTooLong,
    UnsupportedPrompt,
    Poisoned,
    Invalid,
    WrongVendor,
    QwenStreamBusy,
    UnknownQwenStream,
    InvalidQwenPosition,
    InvalidQwenToken,
    UnsupportedQwenSampling,
    InvalidQwenPrompt,
    UnsupportedQwenWindow,
    InvalidQwenOutputs,
    UnsupportedQwenRewind,
    QwenCheckpointHasNoDraftHead,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::ContextTooLong => "ContextTooLong",
            Error::UnsupportedPrompt => "UnsupportedPrompt",
            Error::Poisoned => "Poisoned",
            Error::Invalid => "Invalid",
            Error::WrongVendor => "WrongVendor",
            Error::QwenStreamBusy => "QwenStreamBusy",
            Error::UnknownQwenStream => "UnknownQwenStream",
            Error::InvalidQwenPosition => "InvalidQwenPosition",
            Error::InvalidQwenToken => "InvalidQwenToken",
            Error::UnsupportedQwenSampling => "UnsupportedQwenSampling",
            Error::InvalidQwenPrompt => "InvalidQwenPrompt",
            Error::UnsupportedQwenWindow => "UnsupportedQwenWindow",
            Error::InvalidQwenOutputs => "InvalidQwenOutputs",
            Error::UnsupportedQwenRewind => "UnsupportedQwenRewind",
            Error::QwenCheckpointHasNoDraftHead => "QwenCheckpointHasNoDraftHead",
        })
    }
}

impl std::error::Error for Error {}

/// Chunk cut = min(done +| 64, total), with Zig's saturating add
/// (engine.zig:15 `chunkEnd`).
pub fn chunk_end(done: usize, total: usize) -> usize {
    done.saturating_add(MAX_PREFILL_ROWS).min(total)
}

/// Pure vendor admission predicate (engine.zig:30 `admitVendor`).
pub fn admit_vendor(got: u32, want: Option<u32>) -> Result<(), Error> {
    if let Some(expected) = want
        && got != expected
    {
        return Err(Error::WrongVendor);
    }
    Ok(())
}

/// The plan is checked before GPU work: `steps` draws need `rows + steps - 1`
/// positions; checked sums refuse overflow (engine.zig:44 `planFor`).
pub fn plan_for(capacity: usize, visible: u64, rows: usize, steps: usize) -> Result<(), Error> {
    if rows == 0 || steps == 0 {
        return Err(Error::UnsupportedPrompt);
    }
    if capacity > MAX_CAPACITY {
        return Err(Error::ContextTooLong);
    }
    let need = visible
        .checked_add(rows as u64)
        .ok_or(Error::ContextTooLong)?;
    let total = need
        .checked_add(steps as u64)
        .ok_or(Error::ContextTooLong)?;
    if total - 1 > capacity as u64 {
        return Err(Error::ContextTooLong);
    }
    Ok(())
}

/// Shared logits readiness: poison, zero prefix, or an intermediate prefill
/// chunk refuses draw/readback before GPU work (engine.zig:53
/// `logitsReady`).
pub fn logits_ready(poisoned: bool, visible: u64, ready: bool) -> Result<(), Error> {
    if poisoned {
        return Err(Error::Poisoned);
    }
    if visible == 0 || !ready {
        return Err(Error::Invalid);
    }
    Ok(())
}

/// Intermediate prefill chunks skip the final layer's post-state tail and
/// lm_head (engine.zig:59 `skipPostStateTail`).
pub fn skip_post_state_tail(layer_index: usize, layer_count: usize, want_logits: bool) -> bool {
    !want_logits && layer_index.checked_add(1) == Some(layer_count)
}

/// The arena's persistent windows: four f32 hidden rows, ids and full logits
/// (engine.zig:64 `persistentBytes`).
pub fn persistent_bytes() -> u64 {
    let rows = MAX_PREFILL_ROWS as u64;
    let hidden = config::HIDDEN as u64;
    4 * rows * hidden * 4 + rows * 4 + config::VOCAB as u64 * 2
}

/// The activation kind a layer's stores use (forward.zig:18 `actKind`).
pub fn act_kind(layer: usize) -> Kind {
    if layer < WIDE_LAYERS {
        Kind::F32
    } else {
        Kind::Bf16
    }
}

/// The `extractQueries` geometry (forward.zig:182 `ExtractQPlan`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExtractQPlan {
    pub count: u32,
    pub dim: u32,
    pub heads_rows: u32,
    pub in_head_stride: u32,
}

/// `extractQPlan` is `None` on torn views (forward.zig:188).
pub fn extract_q_plan(rows: usize, out_elements: u64, in_elements: u64) -> Option<ExtractQPlan> {
    if rows == 0 || rows > MAX_PREFILL_ROWS {
        return None;
    }
    let dim = config::HEAD_DIM as u64;
    let heads = config::QUERY_HEADS as u64;
    let per_row_out = heads * dim;
    let per_row_in = 2 * heads * dim;
    if out_elements != rows as u64 * per_row_out || in_elements != rows as u64 * per_row_in {
        return None;
    }
    Some(ExtractQPlan {
        count: u32::try_from(rows as u64 * per_row_out).ok()?,
        dim: u32::try_from(dim).ok()?,
        heads_rows: u32::try_from(rows as u64 * heads).ok()?,
        in_head_stride: u32::try_from(2 * dim).ok()?,
    })
}

/// Single-row bf16 GDN steps run the fused conv+shift decode kernel
/// (forward.zig:204 `useConvDecode`).
pub fn use_conv_decode(rows: usize, act: Kind) -> bool {
    rows == 1 && act == Kind::Bf16
}

/// A prompt accepts at most `max_capacity` real token ids (backend.zig:17
/// `validPrompt`).
pub fn valid_prompt(ids: &[u32]) -> bool {
    !ids.is_empty() && ids.len() <= MAX_CAPACITY && ids.iter().all(|&id| id < config::VOCAB as u32)
}

/// A stream's request must decode greedily; the host's `greedy_only` gate
/// refuses the rest first (backend.zig:24 `samplingRefused`).
pub fn sampling_refused(temperature: Option<f32>) -> bool {
    matches!(temperature, Some(t) if t > 0.0)
}

/// The serial one-row greedy facts (backend.zig:46 `facts`).
pub fn facts() -> tensorfold_lanes::config::Model<'static> {
    use tensorfold_lanes::config::Model;
    Model {
        exact_width: 1, // serial one-row exactness
        copy_drafts: false,
        gpu_tokens: false, // no pipelined rounds
        mtp: false,
        speculate: false, // no draft head
        speculate_early: false,
        drafts: 0,
        hidden_rows: false, // no multi-stream shared forwards
        streams_exact: true,
        max_streams: 1,
        batch_rows: 1,
        head_trees: false,
        draft_probabilities: false,
        ..Model::default()
    }
}

/// `prefill`'s busy guard fires before any engine access (backend.zig:85).
pub fn prefill_guard(owner: Option<u64>, stream: u64) -> Result<(), Error> {
    if let Some(owner) = owner
        && owner != stream
    {
        return Err(Error::QwenStreamBusy);
    }
    Ok(())
}

/// `cancelPrefill` refuses a stream that does not own the pass
/// (backend.zig:125).
pub fn cancel_guard(owner: Option<u64>, stream: u64) -> Result<(), Error> {
    if owner != Some(stream) {
        return Err(Error::UnknownQwenStream);
    }
    Ok(())
}

/// The backend advertises stepped prefill and fill reports (backend.zig:70
/// vtable `prefill_step`/`cancel_prefill` and `reports_fill = true`).
pub const HAS_STEPPED_CALLBACKS: bool = true;
pub const REPORTS_FILL: bool = true;

/// The draft request guard: any nonzero depth names the missing draft head;
/// depth-0 absorbs stay no-ops (backend.zig:183).
pub fn draft_guard(depths: &[u32]) -> Result<(), Error> {
    if depths.iter().any(|&depth| depth != 0) {
        return Err(Error::QwenCheckpointHasNoDraftHead);
    }
    Ok(())
}

/// The plain window shape the append-only engine verifies (backend.zig:158).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WindowShape {
    pub held: usize,
    pub tokens: usize,
    pub masks: usize,
    pub parents: bool,
    pub early: bool,
}

impl WindowShape {
    pub fn rows(&self) -> usize {
        1 + self.held + self.tokens
    }
}

/// A verify round takes exactly one window and one result in this engine
/// (backend.zig:158).
pub fn verify_round_guard(windows: usize, outputs: usize) -> Result<(), Error> {
    if windows != 1 || outputs != 1 {
        return Err(Error::UnsupportedQwenWindow);
    }
    Ok(())
}

/// The retained-state fields this engine cannot serve, then output shapes
/// (backend.zig:158–:171).
pub fn verify_shape_guard(
    shape: &WindowShape,
    sampled_len: usize,
    drafts_len: usize,
) -> Result<(), Error> {
    if shape.parents || shape.held != 0 || shape.tokens != 0 || shape.masks != 0 || shape.early {
        return Err(Error::UnsupportedQwenWindow);
    }
    if shape.rows() != 1 {
        return Err(Error::UnsupportedQwenWindow);
    }
    if sampled_len != 1 || drafts_len != 0 {
        return Err(Error::InvalidQwenOutputs);
    }
    Ok(())
}

/// The append-only keep: one window and one path, no parents/held rows,
/// and a one-row path only (backend.zig:173).
pub fn keep_guard(shape: &WindowShape, paths: usize, path_len: usize) -> Result<(), Error> {
    if shape.parents || shape.held != 0 {
        return Err(Error::UnsupportedQwenWindow);
    }
    if paths != 1 {
        return Err(Error::UnsupportedQwenWindow);
    }
    if path_len != 1 {
        return Err(Error::UnsupportedQwenRewind);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `engine.zig:360  test "logitsReady admits only a clean engine
    /// with a visible prefix and computed logits"`.
    #[test]
    fn logits_ready_admits_only_a_clean_engine_with_a_visible_prefix_and_computed_logits() {
        assert_eq!(logits_ready(false, 1, true), Ok(()));
        assert_eq!(logits_ready(false, 256, true), Ok(()));
        assert_eq!(logits_ready(false, 0, true), Err(Error::Invalid));
        assert_eq!(logits_ready(false, 32, false), Err(Error::Invalid));
        assert_eq!(logits_ready(true, 7, true), Err(Error::Poisoned));
        assert_eq!(logits_ready(true, 7, false), Err(Error::Poisoned));
        assert_eq!(logits_ready(true, 0, false), Err(Error::Poisoned));
    }

    /// Mirrors `engine.zig:370  test "skipPostStateTail fires only on the
    /// final layer of an intermediate prefill chunk"`.
    #[test]
    fn skip_post_state_tail_fires_only_on_the_final_layer_of_an_intermediate_prefill_chunk() {
        assert!(skip_post_state_tail(23, 24, false));
        assert!(!skip_post_state_tail(22, 24, false));
        assert!(!skip_post_state_tail(0, 24, false));
        assert!(!skip_post_state_tail(23, 24, true));
        assert!(!skip_post_state_tail(0, 1, true));
        assert!(skip_post_state_tail(0, 1, false));
    }

    /// Mirrors `engine.zig:379  test "the plan refuses empty, stepless and
    /// overflowing sequences before any GPU work"`.
    #[test]
    fn the_plan_refuses_empty_stepless_and_overflowing_sequences_before_any_gpu_work() {
        let cap = 256;
        assert_eq!(plan_for(cap, 0, 16, 16), Ok(()));
        assert_eq!(plan_for(cap, 240, 16, 1), Ok(()));
        assert_eq!(plan_for(cap, 0, 0, 1), Err(Error::UnsupportedPrompt));
        assert_eq!(plan_for(cap, 0, 1, 0), Err(Error::UnsupportedPrompt));
        assert_eq!(plan_for(cap, 241, 16, 1), Err(Error::ContextTooLong));
        assert_eq!(plan_for(0, 0, 1, 1), Err(Error::ContextTooLong));
        // checked sums: extreme caller inputs refuse instead of wrapping
        assert_eq!(plan_for(cap, u64::MAX, 1, 1), Err(Error::ContextTooLong));
        assert_eq!(plan_for(cap, 0, 1, usize::MAX), Err(Error::ContextTooLong));
        assert_eq!(
            plan_for(cap, u64::MAX - 1, 1, 3),
            Err(Error::ContextTooLong)
        );
    }

    /// Mirrors `engine.zig:393  test "the canonical cut ends every
    /// whole-request length at 64-row boundaries"`.
    #[test]
    fn the_canonical_cut_ends_every_whole_request_length_at_64_row_boundaries() {
        for (len, cuts) in [
            (1usize, &[1usize][..]),
            (63, &[63][..]),
            (64, &[64][..]),
            (65, &[64, 65][..]),
            (127, &[64, 127][..]),
            (128, &[64, 128][..]),
            (129, &[64, 128, 129][..]),
        ] {
            let mut done = 0usize;
            let mut at = 0usize;
            while done < len {
                let end = chunk_end(done, len);
                assert!(at < cuts.len() && end == cuts[at]);
                done = end;
                at += 1;
            }
            assert_eq!(cuts.len(), at);
        }
    }

    /// Mirrors `engine.zig:414  test "the plan admits whole requests up to
    /// the capacity ceiling and refuses one past"`.
    #[test]
    fn the_plan_admits_whole_requests_up_to_the_capacity_ceiling_and_refuses_one_past() {
        let cap = 7168usize;
        for len in [1usize, 31, 32, 33, 63, 64, 65, 7105, 7168] {
            assert_eq!(plan_for(cap, 0, len, 1), Ok(()));
        }
        assert_eq!(plan_for(cap, 0, 7169, 1), Err(Error::ContextTooLong));
        assert_eq!(plan_for(cap, 0, 7168, 1), Ok(()));
        assert_eq!(plan_for(cap, 0, 7168, 2), Err(Error::ContextTooLong));
        assert_eq!(plan_for(cap, 0, 7105, 64), Ok(()));
        assert_eq!(plan_for(cap, 0, 7106, 64), Err(Error::ContextTooLong));
        assert_eq!(plan_for(cap + 1, 0, 1, 1), Err(Error::ContextTooLong));
        assert_eq!(plan_for(cap, 0, 7167, 2), Ok(()));
    }

    /// Mirrors `engine.zig:428  test "the wide store policy covers exactly
    /// layers 0-3 of the 24-layer model"`.
    #[test]
    fn the_wide_store_policy_covers_exactly_layers_0_to_3_of_the_24_layer_model() {
        for i in 0..24 {
            let want = if i < 4 { Kind::F32 } else { Kind::Bf16 };
            assert_eq!(act_kind(i), want);
        }
    }

    /// Mirrors `engine.zig:435  test "the arena holds the persistent windows
    /// plus the worst transient layer"`.
    #[test]
    fn the_arena_holds_the_persistent_windows_plus_the_worst_transient_layer() {
        let rows = MAX_PREFILL_ROWS as u64;
        let conv = config::CONV_DIM as u64;
        let dim = (config::LINEAR_HEADS * config::LINEAR_DIM) as u64;
        // one linear layer at the cap in f32 activations:
        // qkv, z, a, b, soa, g, beta, conv_out, conv_in, y, mix
        let linear = 4
            * (rows * (5 * conv + 3 * dim + 4 * config::LINEAR_HEADS as u64)
                + (rows + vulkan_state::CONV_ROWS as u64) * conv);
        // one full-attention layer at the cap in f32:
        // qraw, q, qn, k, kn, v, queries, y, mix
        let full = 4 * rows * (2 * 8 * 256 + 5 * 8 * 256 + 3 * 2 * 256);
        // the MLP in f32: gate + up + act
        let mlp = 12 * config::INTERMEDIATE as u64 * rows;
        let worst = linear.max(full).max(mlp);
        assert!(worst > 0);
        assert_eq!(act_kind(0), Kind::F32);
        assert_eq!(act_kind(WIDE_LAYERS), Kind::Bf16);
        assert_eq!(
            persistent_bytes(),
            4 * rows * config::HIDDEN as u64 * 4 + rows * 4 + config::VOCAB as u64 * 2
        );
        assert!(ARENA_BYTES >= persistent_bytes() + worst + (1 << 20));
    }

    /// Mirrors `engine.zig:452  test "admitVendor accepts matching or
    /// unconstrained vendors and rejects mismatches before init"`.
    #[test]
    fn admit_vendor_accepts_matching_or_unconstrained_vendors_and_rejects_mismatches_before_init() {
        assert_eq!(admit_vendor(0x106b, None), Ok(()));
        assert_eq!(admit_vendor(0x106b, Some(0x106b)), Ok(()));
        assert_eq!(admit_vendor(0x106b, Some(0x1002)), Err(Error::WrongVendor));
    }

    /// Mirrors `forward.zig:210  test "useConvDecode selects fused conv
    /// decode only for single-row bf16 steps"`.
    #[test]
    fn use_conv_decode_selects_fused_conv_decode_only_for_single_row_bf16_steps() {
        assert!(use_conv_decode(1, Kind::Bf16));
        assert!(!use_conv_decode(1, Kind::F32));
        assert!(!use_conv_decode(2, Kind::Bf16));
        assert!(!use_conv_decode(32, Kind::Bf16));
        assert_eq!(MAX_GDN_CHUNK, 64);
    }

    /// Mirrors `forward.zig:217  test "extractQPlan derives the interleaved
    /// geometry and refuses torn views"`.
    #[test]
    fn extract_q_plan_derives_the_interleaved_geometry_and_refuses_torn_views() {
        let plan = extract_q_plan(3, 3 * 8 * 256, 3 * 4096).expect("valid geometry");
        assert_eq!(plan.count, 3 * 2048);
        assert_eq!(plan.dim, 256);
        assert_eq!(plan.heads_rows, 24);
        assert_eq!(plan.in_head_stride, 512);
        assert_eq!(extract_q_plan(0, 0, 0), None);
        let past = MAX_PREFILL_ROWS + 1;
        assert_eq!(
            extract_q_plan(past, past as u64 * 2048, past as u64 * 4096),
            None
        );
        assert_eq!(extract_q_plan(2, 2 * 2048, 2 * 4095), None);
        assert_eq!(extract_q_plan(2, 2 * 2047, 2 * 4096), None);
    }

    /// Mirrors `backend.zig:197  test "facts pin the serial one-row greedy
    /// engine"`.
    #[test]
    fn facts_pin_the_serial_one_row_greedy_engine() {
        let f = facts();
        let mut cfg = tensorfold_lanes::config::Config::new(&f, 1, 0).expect("facts admit");
        let _ = &mut cfg;
        assert_eq!(cfg.family_width, 1);
        assert_eq!(cfg.max_copy, 0);
        assert_eq!(cfg.most_drafts, 0);
        assert_eq!(cfg.batch_streams, 1);
        assert!(!cfg.family_streams);
        assert!(!cfg.pipelined);
    }

    /// Mirrors `backend.zig:209  test "prompt validation bounds: whole
    /// requests to the ceiling, never past, real ids only"`.
    #[test]
    fn prompt_validation_bounds_whole_requests_to_the_ceiling_never_past_real_ids_only() {
        assert!(!valid_prompt(&[]));
        assert!(valid_prompt(&[1]));
        assert!(!valid_prompt(&[config::VOCAB as u32])); // OOV
        let mut oov_last = [7u32; 65];
        oov_last[oov_last.len() - 1] = config::VOCAB as u32;
        assert!(!valid_prompt(&oov_last));
        let over = vec![7u32; MAX_CAPACITY + 1]; // 7169 ids: one past the ceiling
        assert!(!valid_prompt(&over));
        let at_cap = vec![7u32; MAX_CAPACITY]; // 7168 ids: exactly the ceiling
        assert!(valid_prompt(&at_cap));
        let buf = vec![7u32; 7168];
        for len in [1usize, 31, 32, 33, 63, 64, 65, 7105] {
            assert!(valid_prompt(&buf[..len]));
        }
        assert!(!sampling_refused(None));
        assert!(!sampling_refused(Some(0.0)));
        assert!(sampling_refused(Some(0.5)));
    }

    /// Mirrors `backend.zig:226  test "the whole-request plan gates exact fit
    /// and one past, with checked arithmetic"`.
    #[test]
    fn the_whole_request_plan_gates_exact_fit_and_one_past_with_checked_arithmetic() {
        let cap = MAX_CAPACITY;
        for len in [1usize, 31, 32, 33, 63, 64, 65, 7105, 7168] {
            plan_for(cap, 0, len, 1).expect("prompt-only fits");
        }
        plan_for(cap, 0, 7167, 2).expect("exact fit");
        assert_eq!(plan_for(cap, 0, 7168, 2), Err(Error::ContextTooLong));
        assert_eq!(plan_for(cap, 0, 7169, 1), Err(Error::ContextTooLong));
        assert_eq!(plan_for(cap, 0, 0, 1), Err(Error::UnsupportedPrompt));
        assert_eq!(plan_for(cap, 0, 1, 0), Err(Error::UnsupportedPrompt));
        assert_eq!(
            plan_for(cap, u64::MAX - 2, 2, 2),
            Err(Error::ContextTooLong)
        );
    }

    /// Mirrors `backend.zig:239  test "stepped and cancel callbacks exist and
    /// their ownership guards fire before any engine access"`.
    #[test]
    fn stepped_and_cancel_callbacks_exist_and_their_ownership_guards_fire_before_any_engine_access()
    {
        const {
            assert!(HAS_STEPPED_CALLBACKS);
            assert!(REPORTS_FILL);
        }
        // busy guard: a foreign stream while another owns the pass refuses first
        assert_eq!(prefill_guard(Some(1), 2), Err(Error::QwenStreamBusy));
        assert_eq!(prefill_guard(Some(1), 1), Ok(()));
        assert_eq!(prefill_guard(None, 2), Ok(()));
        // cancel guard: no owner, or a foreign stream, refuses first
        assert_eq!(cancel_guard(None, 2), Err(Error::UnknownQwenStream));
        assert_eq!(cancel_guard(Some(1), 2), Err(Error::UnknownQwenStream));
        assert_eq!(cancel_guard(Some(2), 2), Ok(()));
    }

    /// Mirrors `backend.zig:258  test "drafted, retained-state and
    /// multi-stream serving refuse by name before any engine access"`.
    #[test]
    fn drafted_retained_state_and_multi_stream_serving_refuse_by_name_before_any_engine_access() {
        // drafted serving: a nonzero depth names the missing draft head;
        // a depth-0 absorb stays a no-op.
        assert_eq!(draft_guard(&[1]), Err(Error::QwenCheckpointHasNoDraftHead));
        assert_eq!(draft_guard(&[0]), Ok(()));
        // retained-state windows: every retained field names the window shape
        // this engine cannot serve.
        let retained = [
            WindowShape {
                held: 1,
                ..WindowShape::default()
            },
            WindowShape {
                tokens: 1,
                ..WindowShape::default()
            },
            WindowShape {
                parents: true,
                ..WindowShape::default()
            },
            WindowShape {
                early: true,
                ..WindowShape::default()
            },
        ];
        for shape in retained {
            assert_eq!(
                verify_shape_guard(&shape, 1, 0),
                Err(Error::UnsupportedQwenWindow)
            );
        }
        assert_eq!(
            keep_guard(&retained[0], 1, 1),
            Err(Error::UnsupportedQwenWindow)
        );
        assert_eq!(
            keep_guard(&retained[2], 1, 1),
            Err(Error::UnsupportedQwenWindow)
        );
        // multi-stream serving: a shared verify round and a second owning
        // stream both name their refusal.
        assert_eq!(verify_round_guard(2, 2), Err(Error::UnsupportedQwenWindow));
        assert_eq!(verify_round_guard(1, 1), Ok(()));
        let plain = WindowShape::default();
        assert_eq!(verify_shape_guard(&plain, 1, 0), Ok(()));
        assert_eq!(keep_guard(&plain, 1, 1), Ok(()));
        // a rewind path the append-only state cannot take names its refusal too
        assert_eq!(keep_guard(&plain, 1, 2), Err(Error::UnsupportedQwenRewind));
        assert_eq!(MAX_PROMPT_ROWS, 64);
        assert_eq!(BACKEND_MAX_CAPACITY, 7168);
    }
}
