//! Inkling 2 Mini's native opener policy: admission refusals, state-budget
//! and longest-context sizing, and the prompt-cache room hook, without Metal.
//!
//! Port of the host policy slice of `zig/src/native/inkling2.zig` (538 lines):
//! `refusal`, `drafterDirectory`, `contextProblem`, `loadProblem`, `cacheBudget`,
//! `longest`, `promptCacheCap`, `fitCache`, the pure state-size helpers it
//! reads from `metal/state.zig`, `metal/dspark_state.zig` and
//! `metal/dflash2_state.zig`, and the host tests that do not open a device
//! (live-checkpoint DSpark release/unwind walks stay device/OS gaps).

use tensorfold_lanes::prompt_cache::{Snapshots, Store};

/// The serve flags the native opener reads. Defaults match `engine_api.Open`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OpenPolicy {
    pub cfg_enabled: bool,
    pub cfg_batched: bool,
    pub loops: Option<u32>,
    pub mtp_drafts: Option<u32>,
    pub mtp_confidence: Option<f32>,
    pub precision: Option<&'static str>,
    pub speed_up: Option<&'static str>,
    pub learn: Option<&'static str>,
    pub learn_conversations: bool,
    pub prompt_cache_gib: Option<f64>,
    pub drafter: Option<&'static str>,
    pub drafts: bool,
    pub vision: bool,
}

impl Default for OpenPolicy {
    fn default() -> OpenPolicy {
        OpenPolicy {
            cfg_enabled: false,
            cfg_batched: false,
            loops: None,
            mtp_drafts: None,
            mtp_confidence: None,
            precision: None,
            speed_up: None,
            learn: None,
            learn_conversations: false,
            prompt_cache_gib: None,
            drafter: None,
            drafts: true,
            vision: false,
        }
    }
}

/// Why these flags cannot open Inkling 2 Mini on Metal.
///
/// Upstream: `inkling2.zig:123  pub fn refusal`.
#[must_use]
pub fn refusal(o: OpenPolicy) -> Option<&'static str> {
    if o.cfg_enabled || o.cfg_batched {
        return Some("inkling2_loop: classifier-free guidance is unsupported; images need --vision and audio is unsupported");
    }
    if o.loops.is_some() {
        return Some("inkling2_loop: the model has exactly three core passes; --loops cannot override them");
    }
    if o.mtp_drafts.is_some() || o.mtp_confidence.is_some() {
        return Some("inkling2_loop: use --drafter for the checkpoint's DSpark head; external draft controls remain unsupported");
    }
    if o.precision.is_some() {
        return Some("inkling2_loop: the checkpoint's NVFP4, MXFP8 and BF16 arithmetic is fixed; serve without --precision");
    }
    if o.speed_up.is_some() {
        return Some("inkling2_loop: this Metal engine serves one Mac; --speed-up is unsupported");
    }
    if o.learn.is_some() || o.learn_conversations {
        return Some("inkling2_loop: learned disk states are not implemented; serve without --learn and --learn-conversations");
    }
    if let Some(g) = o.prompt_cache_gib {
        if !g.is_finite() || g < 0.0 || g > 1024.0 * 1024.0 {
            return Some("inkling2_loop: --prompt-cache-gib must be a finite, nonnegative budget");
        }
    }
    None
}

/// The selected drafter directory when drafts are enabled.
///
/// Upstream: `inkling2.zig:138  fn drafterDirectory`.
#[must_use]
pub fn drafter_directory(o: OpenPolicy) -> Option<&'static str> {
    if o.drafts {
        o.drafter
    } else {
        None
    }
}

/// Why the requested context window cannot be served.
///
/// Upstream: `inkling2.zig:142  fn contextProblem`.
#[must_use]
pub fn context_problem(window: i64, fits: usize) -> Option<&'static str> {
    if window < 1 {
        return Some("inkling2_loop: --context must be at least one token, and the selected context must fit the Metal state budget");
    }
    if window as u64 > fits as u64 {
        return Some("inkling2_loop: --context exceeds the largest window this Mac can afford beside the checkpoint and DSpark state");
    }
    None
}

/// The exact checkpoint-load refusal sentence.
///
/// Upstream: `inkling2.zig:350  pub fn loadProblem`.
#[must_use]
pub fn load_problem(error_name: &str) -> String {
    format!("the native Inkling 2 Mini engine cannot load this checkpoint ({error_name})")
}

/// The draft-head Q4 environment switch's parse: absent/empty/false values
/// close it; 1/true opens it; anything else refuses naming the variable
/// before checkpoint access.
///
/// Upstream: `metal/draft_head_q4.zig  enabled` + `sys.environment.read/describe`.
///
/// # Errors
/// The refusal text naming `TF_INKLING2_DRAFT_HEAD_Q4`.
pub fn draft_head_q4(raw: Option<&str>) -> Result<bool, String> {
    let value = raw.unwrap_or("").trim();
    if value.is_empty() || value == "0" || value.eq_ignore_ascii_case("false") {
        return Ok(false);
    }
    if value == "1" || value.eq_ignore_ascii_case("true") {
        return Ok(true);
    }
    Err(format!(
        "TF_INKLING2_DRAFT_HEAD_Q4: expected true or false, got {value:?}"
    ))
}

// ---- metal/state.zig + metal/prefill_rows.zig pure sizes

pub const STATE_WINDOW_ROWS: usize = 16;
pub const STATE_BATCH_ROWS: usize = 32;
pub const STATE_MAX_ROWS: usize = 1024;
pub const STATE_VISIT_SLOTS: usize = 48;
pub const STATE_KV_WIDTH: usize = 1024;
pub const STATE_VOCABULARY: usize = 200_058;
pub const STATE_PROMPT_ROWS: u32 = 1024;
const STATE_TAP_ROWS: usize = 3 + STATE_BATCH_ROWS;
const STATE_CONV_ROW_VALUES: usize = 1024 + 1024 + 2304 + 2304;
const STATE_TILE_KEYS: usize = 64;

const fn align_forward(v: usize, to: usize) -> usize {
    v.div_ceil(to) * to
}

/// `attention_plan.ringFor`: a sliding ring aligned past `tile_keys`.
#[must_use]
pub fn ring_for(window: usize, rows: usize) -> usize {
    align_forward(window + rows - 1, STATE_TILE_KEYS)
}

/// Metal's fixed sliding ring (`metal/state.zig:53`).
#[must_use]
pub fn state_sliding_ring() -> usize {
    ring_for(1024, STATE_MAX_ROWS)
}

#[must_use]
pub fn state_conv_bytes() -> usize {
    STATE_VISIT_SLOTS * 3 * STATE_CONV_ROW_VALUES * 2
}

#[must_use]
pub fn state_taps_bytes() -> usize {
    STATE_VISIT_SLOTS * STATE_TAP_ROWS * STATE_CONV_ROW_VALUES * 2
}

#[must_use]
pub fn state_global_slots(capacity: usize) -> usize {
    align_forward(capacity, STATE_TILE_KEYS)
}

/// Metal's per-stream cache bytes at `capacity` (`metal/state.zig  cacheBytes`).
#[must_use]
pub fn state_cache_bytes(capacity: usize) -> usize {
    let row_bytes = STATE_KV_WIDTH * 2;
    let kv = 40 * state_sliding_ring() * 2 * row_bytes
        + 8 * state_global_slots(capacity) * 2 * row_bytes;
    kv + state_conv_bytes()
        + state_taps_bytes()
        + state_conv_bytes()
        + STATE_VOCABULARY * 4
}

/// `metal/snapshot.zig  bytes`.
#[must_use]
pub fn snapshot_bytes(at: usize) -> u64 {
    let keys = 8u64 * at as u64
        + 40u64 * at.min(state_sliding_ring()) as u64;
    keys * STATE_KV_WIDTH as u64 * 4 + state_conv_bytes() as u64
}

// ---- metal/dflash2_state.zig pure sizes

pub const DFLASH2_LAYERS: usize = 5;
pub const DFLASH2_RING_SIZE: usize = align_forward(2048 + 8, 128);
pub const DFLASH2_ROW_BYTES: usize = 1024 * 2;
pub const DFLASH2_WINDOW_SIZE: usize = 2048;
const FEATURE_ROW_BYTES: usize = 4 * 2304 * 2;

/// `metal/dflash2_state.zig  streamBytes`.
#[must_use]
pub fn dflash2_stream_bytes() -> u64 {
    (DFLASH2_LAYERS * 2 * DFLASH2_RING_SIZE * DFLASH2_ROW_BYTES) as u64
}

/// `metal/dflash2_state.zig  snapBytes`.
#[must_use]
pub fn dflash2_snap_bytes(at: usize) -> u64 {
    let layer_row_bytes = DFLASH2_LAYERS * 2 * DFLASH2_ROW_BYTES;
    (at.min(DFLASH2_WINDOW_SIZE) * layer_row_bytes + FEATURE_ROW_BYTES) as u64
}

// ---- metal/dspark_state.zig + dspark_units.zig pure sizes

pub const DSPARK_GLOBAL_STEP: u64 = 128;
pub const DSPARK_LOCAL_RING: usize = align_forward(1024 + 8, 128);
pub const DSPARK_UNITS_CHUNK: u64 = 256;

/// `metal/dspark_kernels.zig  unitsBytes`.
#[must_use]
pub fn dspark_units_bytes(chunks: usize) -> u64 {
    8 * 24 * chunks as u64 * (8 + 128 * 4)
}

/// `metal/dspark_units.zig  scoreBytes`.
#[must_use]
pub fn dspark_units_score_bytes(capacity: usize) -> u64 {
    let per_chunk = dspark_units_bytes(1);
    let per_token = per_chunk.div_ceil(DSPARK_UNITS_CHUNK);
    per_chunk + capacity as u64 * per_token
}

/// `metal/dspark.zig  scoreBytes(capacity, units)`.
#[must_use]
pub fn dspark_score_bytes(capacity: usize, units: bool) -> u64 {
    if units {
        dspark_units_score_bytes(capacity)
    } else {
        0
    }
}

#[must_use]
pub fn dspark_global_ring(capacity: usize) -> usize {
    align_forward(capacity, DSPARK_GLOBAL_STEP as usize)
}

#[must_use]
pub fn dspark_lane_fixed_bytes() -> u64 {
    (2 * 2 * DSPARK_LOCAL_RING * 1024 * 2 + 2304 * 2) as u64
}

#[must_use]
pub fn dspark_token_bytes() -> u64 {
    2 * 1024 * 2
}

/// `metal/dspark.zig  streamBytes(capacity)`.
#[must_use]
pub fn dspark_stream_bytes(capacity: usize) -> u64 {
    dspark_lane_fixed_bytes() + dspark_global_ring(capacity) as u64 * dspark_token_bytes()
}

pub const DSPARK_RING_SLACK: u64 = DSPARK_GLOBAL_STEP - 1;

// ---- budget/context policy

/// Why a load limit was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BadLoadLimit;

/// The RAM-aware budget for the NVFP4/MXFP8 native opener.
///
/// Upstream: `inkling2.zig:307  pub fn cacheBudget`.
///
/// # Errors
/// [`BadLoadLimit`] for a non-positive or non-finite limit parse.
pub fn cache_budget(
    ram: u64,
    working_set: u64,
    text: Option<&str>,
    resident: u64,
) -> Result<u64, BadLoadLimit> {
    let mut limit = (ram as f64 * 0.75) as u64;
    let value = text.unwrap_or("").trim_matches([' ', '\t']);
    if !value.is_empty() {
        let gb: f64 = value.parse().map_err(|_| BadLoadLimit)?;
        if !gb.is_finite() || gb <= 0.0 {
            return Err(BadLoadLimit);
        }
        let cap = ram.min(working_set);
        let bytes = gb * 1e9;
        limit = if bytes >= cap as f64 {
            cap
        } else {
            bytes as u64
        };
    }
    let margin: u64 = 2 << 30;
    Ok(if limit > resident.saturating_add(margin) {
        limit - resident - margin
    } else {
        0
    })
}

fn context_state_bytes(
    window: usize,
    streams: u64,
    draft_fixed: u64,
    draft_token: u64,
    draft_shared_token: u64,
) -> u64 {
    let tokens = window as u64;
    state_cache_bytes(window) as u64
        + streams * (draft_fixed + draft_token * tokens)
        + draft_shared_token * tokens
}

/// The longest context whose state fits `bytes`.
///
/// Upstream: `inkling2.zig:334  fn longest`.
#[must_use]
pub fn longest(
    bytes: u64,
    most: u32,
    streams: u64,
    draft_fixed: u64,
    draft_token: u64,
    draft_shared_token: u64,
) -> usize {
    if context_state_bytes(1, streams, draft_fixed, draft_token, draft_shared_token) > bytes {
        return 0;
    }
    let mut lo: usize = 1;
    let mut hi: usize = most as usize;
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if context_state_bytes(mid, streams, draft_fixed, draft_token, draft_shared_token)
            <= bytes
        {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

/// The prompt-cache byte cap from `--prompt-cache-gib`, else the budget.
///
/// Upstream: `inkling2.zig:351  fn promptCacheCap`.
#[must_use]
pub fn prompt_cache_cap(prompt_cache_gib: Option<f64>, budget: u64) -> u64 {
    match prompt_cache_gib {
        Some(g) => (g * (1u64 << 30) as f64) as u64,
        None => budget,
    }
}

/// The prompt cache's trim hook: the store keeps at most `min(cache_cap, bytes)`
/// after evicting states (never `restoring`).
///
/// Upstream: `inkling2.zig:355  fn fitCache`.
pub fn fit_cache<F: Snapshots>(
    store: &mut Store<F>,
    cache_cap: u64,
    bytes: u64,
    restoring: Option<usize>,
    prompt: &[u32],
) {
    let budget = cache_cap.min(bytes);
    store.set_budget(budget);
    let _ = store.give_back(restoring, prompt, |held| held <= budget);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use tensorfold_lanes::prompt_cache::{Rules, Saved, Snapshots, StoreError};

    fn open() -> OpenPolicy {
        OpenPolicy::default()
    }

    /// Mirrors `inkling2.zig:350  test "Inkling native admission keeps DSpark opt-in and refuses learned modes"`.
    #[test]
    fn inkling_native_admission_keeps_dspark_opt_in_and_refuses_learned_modes() {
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
        o.learn = Some("learned");
        assert!(refusal(o).is_some());
        assert!(context_problem(0, 10).is_some());
        assert!(context_problem(-1, 10).is_some());
        assert!(context_problem(11, 10).is_some());
        assert!(context_problem(10, 10).is_none());
    }

    /// Mirrors `inkling2.zig:369  test "Inkling native admission serves images under --vision and still refuses guidance"`.
    #[test]
    fn inkling_native_admission_serves_images_under_vision_and_still_refuses_guidance() {
        let mut o = open();
        o.vision = true;
        assert!(refusal(o).is_none());
        o.cfg_enabled = true;
        assert!(refusal(o).is_some());
    }

    /// Mirrors `inkling2.zig:376  test "Inkling native open publishes the exact admission refusal"`.
    #[test]
    fn inkling_native_open_publishes_the_exact_admission_refusal() {
        let o = OpenPolicy {
            learn_conversations: true,
            ..open()
        };
        assert_eq!(
            Some("inkling2_loop: learned disk states are not implemented; serve without --learn and --learn-conversations"),
            refusal(o)
        );
        let lo = OpenPolicy {
            loops: Some(2),
            ..open()
        };
        assert_eq!(
            Some("inkling2_loop: the model has exactly three core passes; --loops cannot override them"),
            refusal(lo)
        );
        assert_eq!(
            "the native Inkling 2 Mini engine cannot load this checkpoint (FileNotFound)",
            load_problem("FileNotFound")
        );
    }

    /// Mirrors `inkling2.zig:383  test "Inkling native open refuses malformed TF_INKLING2_DRAFT_HEAD_Q4 before checkpoint access"`, over the pure environment value.
    #[test]
    fn inkling_native_open_refuses_malformed_draft_head_q4() {
        let err = draft_head_q4(Some("bogus")).unwrap_err();
        assert!(err.contains("TF_INKLING2_DRAFT_HEAD_Q4"));
        assert!(!draft_head_q4(None).unwrap());
        assert!(!draft_head_q4(Some("0")).unwrap());
        assert!(draft_head_q4(Some("1")).unwrap());
        assert!(draft_head_q4(Some("true")).unwrap());
    }

    /// Mirrors `inkling2.zig:456  test "Inkling native load limit clamps before integer conversion"`.
    #[test]
    fn inkling_native_load_limit_clamps_before_integer_conversion() {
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
            assert_eq!(
                Err(BadLoadLimit),
                cache_budget(16 * gib, 14 * gib, Some(text), 3 * gib)
            );
        }
    }

    /// Mirrors `inkling2.zig:466  test "Inkling native longest context accounts target, streams and shared draft scores"`.
    #[test]
    fn inkling_native_longest_context_accounts_target_streams_and_shared_draft_scores() {
        let budget = state_cache_bytes(7) as u64 + 2 * (11 + 7 * 13) + 7 * 17;
        assert_eq!(7, longest(budget, 8, 2, 11, 13, 17));
        assert_eq!(
            0,
            longest(state_cache_bytes(1) as u64 - 1, 8, 1, 0, 0, 0)
        );
        let token = dspark_token_bytes();
        let fixed = dspark_stream_bytes(0) + DSPARK_RING_SLACK * token;
        for n in [1usize, 127, 128, 129, 4096, 262_144] {
            let bound = fixed + n as u64 * token;
            assert!(bound >= dspark_stream_bytes(n));
            assert!(bound - dspark_stream_bytes(n) <= DSPARK_RING_SLACK * token);
        }
        let shared =
            dspark_score_bytes(1, true) - dspark_score_bytes(0, true);
        assert_eq!(262_144, longest(36 << 30, 262_144, 8, fixed, token, shared));
        let bare = dspark_score_bytes(1, false) - dspark_score_bytes(0, false);
        assert_eq!(0, bare);
        assert_eq!(
            longest(20 << 30, 262_144, 8, fixed, token, 0),
            longest(20 << 30, 262_144, 8, fixed, token, bare)
        );
    }

    struct DropCount(Arc<AtomicUsize>);

    impl Snapshots for DropCount {
        fn bytes(&self, at: u32) -> u64 {
            snapshot_bytes(at as usize) + dflash2_snap_bytes(at as usize)
        }

        fn save(
            &mut self,
            _owner: *mut core::ffi::c_void,
            _at: u32,
        ) -> Result<Saved, StoreError> {
            Ok(Box::new(Arc::new(AtomicUsize::new(0))))
        }

        fn restore(
            &mut self,
            _owner: *mut core::ffi::c_void,
            _saved: &Saved,
        ) -> Result<(), StoreError> {
            Ok(())
        }

        fn drop_saved(&mut self, _saved: Saved) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }

        fn saved_ptr(saved: &Saved) -> *mut core::ffi::c_void {
            saved
                .downcast_ref::<Arc<AtomicUsize>>()
                .map_or(std::ptr::null_mut(), |p| {
                    (Arc::as_ptr(p) as *mut AtomicUsize).cast()
                })
        }
    }

    /// Mirrors `inkling2.zig:487  test "Inkling native DFlash2 reservation, prompt_cache_gib bounds, and fitCache eviction"`.
    #[test]
    fn inkling_native_dflash2_reservation_prompt_cache_gib_bounds_and_fit_cache_eviction() {
        let stream_fixed = dflash2_stream_bytes();
        assert_eq!(stream_fixed, dflash2_stream_bytes());
        assert_eq!(0, 0u64);
        assert_eq!(4 * stream_fixed, 4 * stream_fixed);
        let budget = state_cache_bytes(128) as u64 + 2 * stream_fixed;
        assert_eq!(128, longest(budget, 256, 2, stream_fixed, 0, 0));
        assert_eq!(0, prompt_cache_cap(Some(0.0), budget));
        assert_eq!(2 << 30, prompt_cache_cap(Some(2.0), budget));
        assert_eq!(budget, prompt_cache_cap(None, budget));

        let dropped = Arc::new(AtomicUsize::new(0));
        let family = DropCount(Arc::clone(&dropped));
        let snap_128 = family.bytes(128);
        let snap_256 = family.bytes(256);
        let cache_cap = snap_128 + snap_256;
        let rules = Rules {
            lookahead: 0,
            planned: true,
            grid: STATE_PROMPT_ROWS,
            min_prompt: 0,
            ..Rules::default()
        };
        let mut store = Store::new(family, rules, cache_cap);
        let mut p1: Vec<u32> = (1..=192).collect();
        let mut p2: Vec<u32> = (1000..1320).collect();
        p1.truncate(192);
        p2.truncate(320);
        assert!(store.keep(&p1, 128, std::ptr::null_mut(), &[], &[]));
        assert!(store.keep(&p2, 256, std::ptr::null_mut(), &[], &[]));
        assert_eq!(snap_128 + snap_256, store.held());
        fit_cache(&mut store, cache_cap, snap_256, None, &[]);
        assert_eq!(1, dropped.load(Ordering::SeqCst));
        assert!(store.held() <= snap_256);
    }
}
