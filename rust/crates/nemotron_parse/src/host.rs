//! Nemotron Parse's device-free admission and host planning slices: the native
//! registry refusals and constants, the engine's byte budgets and lane
//! arithmetic, and the batched-decoder span check.
//!
//! Port of the pure-host pieces of
//! `zig/src/families/nemotron_parse/hip.zig` (constants `:12`-`:20`, `refusal`
//! `:23`, test `:103`), `engine.zig` (`scratch_bytes` `:8` through
//! `stateBytes` `:14`, the `open`/`laneRoom` budget checks `:46`-`:61`),
//! `backend.zig:16` (`max_window`) and `decoder.zig:97` (`rowsOf`).
//! The HIP engine, device buffers, kernels and lane loop stay device gaps.

use crate::config as c;

/// Parse's served model type.
///
/// Upstream: `hip.zig:12  pub const model_type`.
pub const MODEL_TYPE: &str = c::MODEL_TYPE;

/// Upstream: `hip.zig:13  pub const raw_text`.
pub const RAW_TEXT: bool = false;
/// OCR output has no reasoning block: every reply token is answer content.
///
/// Upstream: `hip.zig:15  pub const reasoning`.
pub const REASONING: bool = false;
/// Upstream: `hip.zig:16  pub const formats`.
pub const FORMATS: &[&str] = &["fp32"];
/// Upstream: `hip.zig:17  pub const default_context`.
pub const DEFAULT_CONTEXT: i64 = c::CONTEXT;
/// Upstream: `hip.zig:18  pub const prefill_step`.
pub const PREFILL_STEP: u32 = 512;
/// Upstream: `backend.zig:16  pub const max_window`.
pub const MAX_WINDOW: usize = 32;

/// Upstream: `hip.zig:19  pub const slide_refusal`.
pub const SLIDE_REFUSAL: &str = "--slide: Nemotron Parse has no native learner";
/// Upstream: `hip.zig:20  pub const confidence_refusal`.
pub const CONFIDENCE_REFUSAL: &str =
    "--mtp-confidence: Nemotron Parse uses its trained one-step proposal without a confidence cut";

/// The `api.Open` fields `refusal` reads. Labelled adaptation: the engine
/// crate's full `Open` is not a dependency of this host crate, so the subset is
/// carried here (with `vision: Some(())` standing for a supplied `--vision`).
///
/// Upstream: the fields read at `hip.zig:23`-`:28`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Open {
    pub tp: u32,
    pub rank: u32,
    pub vision: Option<()>,
    pub context: Option<i64>,
    pub mtp_drafts: Option<u32>,
}

/// Refuse unsupported combinations before GPU setup or a tensor-parallel join.
///
/// Upstream: `hip.zig:23  pub fn refusal`.
#[must_use]
pub fn refusal(o: Open) -> Option<&'static str> {
    if o.tp != 1 || o.rank != 0 {
        return Some("Nemotron Parse currently serves one HIP rank (--tp 1 --rank 0)");
    }
    if o.vision.is_none() {
        return Some("Nemotron Parse requires --vision and one image per request");
    }
    if let Some(n) = o.context {
        if n > c::CONTEXT {
            return Some("Nemotron Parse's visual prefix and text share a 16384-token context");
        }
    }
    if let Some(n) = o.mtp_drafts {
        if n > 1 {
            return Some("Nemotron Parse has one trained proposal head; use --mtp-drafts 0 or 1");
        }
    }
    None
}

/// Upstream: `engine.zig:8  pub const scratch_bytes`.
pub const SCRATCH_BYTES: usize = 1 << 30;
/// Upstream: `engine.zig:9  pub const weight_bytes`.
pub const WEIGHT_BYTES: usize = 1_261_601_004;
/// Upstream: `engine.zig:10  pub const max_image_rows`.
pub const MAX_IMAGE_ROWS: usize = 3329;
/// Upstream: `engine.zig:11  pub const max_raw_bytes`.
pub const MAX_RAW_BYTES: usize = 13312 * 768 * 4;
/// Upstream: `engine.zig:12  pub const prefix_bytes`.
pub const PREFIX_BYTES: usize = MAX_IMAGE_ROWS * c::HIDDEN as usize * 2;

/// Bytes of the shared decoder state for a window of `window` rows.
///
/// Upstream: `engine.zig:14  pub fn stateBytes`.
#[must_use]
pub fn state_bytes(window: usize) -> usize {
    window * (c::HIDDEN as usize + c::LAYERS as usize * 2 * c::KV_HEADS as usize * c::HEAD_DIM) * 2
}

/// The engine's fixed and per-lane byte requirements and the streams admitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Admission {
    pub streams: usize,
    pub base_bytes: usize,
    pub per_lane_bytes: usize,
}

/// The engine-admission refusals (`Engine.open`'s error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadParseAdmission,
    ParseDoesNotFit,
    ContextExceeded,
    DuplicateState,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::BadParseAdmission => "BadParseAdmission",
            Error::ParseDoesNotFit => "ParseDoesNotFit",
            Error::ContextExceeded => "ContextExceeded",
            Error::DuplicateState => "DuplicateState",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// The host budget and window admission of `Engine.open` (`engine.zig:46`-`:61`):
/// `window` in `1..=context`, `asked` in `1..=64`, then `base + one lane`
/// must fit in `room`, streams shrink to the room's fit and a fixed request
/// refuses rather than shrinking.
///
/// # Errors
/// [`Error::BadParseAdmission`] for an out-of-range window or stream request;
/// [`Error::ParseDoesNotFit`] when the fixed base plus one lane, or a fixed
/// stream count, exceeds `room`.
pub fn admit(room: usize, window: usize, asked: usize, fixed: bool) -> Result<Admission, Error> {
    if window == 0 || window > c::CONTEXT as usize || asked == 0 || asked > 64 {
        return Err(Error::BadParseAdmission);
    }
    let base = WEIGHT_BYTES + SCRATCH_BYTES + MAX_RAW_BYTES;
    let per = state_bytes(window) + PREFIX_BYTES;
    let streams = if room < base + per {
        return Err(Error::ParseDoesNotFit);
    } else {
        asked.min((room - base) / per)
    };
    if fixed && streams < asked {
        return Err(Error::ParseDoesNotFit);
    }
    Ok(Admission {
        streams,
        base_bytes: base,
        per_lane_bytes: per,
    })
}

/// `Engine.laneRoom`'s refill check (`engine.zig:81`): the unallocated room must
/// still cover one lane's state, prefix and raw image bytes.
///
/// Upstream: `engine.zig:81  pub fn laneRoom` (host comparison).
#[must_use]
pub fn lane_room_fits(room: usize, window: usize) -> bool {
    room >= state_bytes(window) + PREFIX_BYTES + MAX_RAW_BYTES
}

/// One span of a batched decoder forward: its state identity, current length,
/// total capacity and rows.
///
/// Upstream: `decoder.zig:8` `State` and `:62` `Span`, reduced to the fields
/// `rowsOf` reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub state: usize,
    pub len: usize,
    pub total: usize,
    pub rows: usize,
}

/// Check every context and duplicate state before a batch can enqueue any GPU
/// work.
///
/// Upstream: `decoder.zig:97  pub fn rowsOf`.
///
/// # Errors
/// [`Error::ContextExceeded`] for an empty batch, zero rows, or rows past a
/// state's total; [`Error::DuplicateState`] when two spans share a state.
pub fn rows_of(spans: &[Span]) -> Result<usize, Error> {
    let mut rows = 0usize;
    for (i, span) in spans.iter().enumerate() {
        if span.rows == 0 || span.len > span.total || span.rows > span.total - span.len {
            return Err(Error::ContextExceeded);
        }
        if spans[..i].iter().any(|prior| prior.state == span.state) {
            return Err(Error::DuplicateState);
        }
        rows = rows.checked_add(span.rows).ok_or(Error::ContextExceeded)?;
    }
    if rows == 0 {
        return Err(Error::ContextExceeded);
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `hip.zig:103`: missing image input, tensor parallelism and an
    /// unsupported trained-head depth refuse before GPU setup.
    #[test]
    fn parse_refuses_missing_image_input_tensor_parallelism_and_unsupported_trained_head_depth_before_gpu_setup()
     {
        assert!(
            refusal(Open {
                tp: 1,
                rank: 0,
                vision: None,
                context: None,
                mtp_drafts: None,
            })
            .is_some()
        );
        let base = Open {
            tp: 1,
            rank: 0,
            vision: Some(()),
            context: None,
            mtp_drafts: None,
        };
        assert_eq!(refusal(base), None);
        let mut other = base;
        other.tp = 2;
        assert!(refusal(other).is_some());
        other = base;
        other.mtp_drafts = Some(2);
        assert!(refusal(other).is_some());
        other = base;
        other.context = Some(16385);
        assert!(refusal(other).is_some());
    }

    /// Port-added: registry constants and the exact byte formulas of
    /// `engine.zig:8`-`:16`, plus the admission/lane-room boundaries.
    #[test]
    fn constants_and_engine_budgets_match_upstream_arithmetic() {
        assert_eq!(MODEL_TYPE, "nemotron_parse");
        assert_eq!((RAW_TEXT, REASONING), (false, false));
        assert_eq!(FORMATS, &["fp32"]);
        assert_eq!(DEFAULT_CONTEXT, 16_384);
        assert_eq!(PREFILL_STEP, 512);
        assert_eq!(MAX_WINDOW, 32);
        assert_eq!(SCRATCH_BYTES, 1_073_741_824);
        assert_eq!(WEIGHT_BYTES, 1_261_601_004);
        assert_eq!(MAX_IMAGE_ROWS, 3329);
        assert_eq!(MAX_RAW_BYTES, 40_894_464);
        assert_eq!(PREFIX_BYTES, 3329 * 1024 * 2);
        assert_eq!(state_bytes(1), (1024 + 10 * 2 * 8 * 64) * 2);
        assert_eq!(state_bytes(32), 32 * 11_264 * 2);

        let per = state_bytes(16) + PREFIX_BYTES;
        let base = WEIGHT_BYTES + SCRATCH_BYTES + MAX_RAW_BYTES;
        assert_eq!(
            admit(base + per - 1, 16, 1, false),
            Err(Error::ParseDoesNotFit)
        );
        let one = admit(base + per, 16, 4, false).expect("one lane room");
        assert_eq!(one.streams, 1);
        let three = admit(base + 3 * per, 16, 4, false).expect("three lanes");
        assert_eq!(three.streams, 3);
        assert_eq!(admit(base + per, 16, 4, true), Err(Error::ParseDoesNotFit));
        assert_eq!(
            admit(base + 4 * per, 16, 4, true).expect("fixed").streams,
            4
        );
        assert_eq!(
            admit(base + per, 0, 1, false),
            Err(Error::BadParseAdmission)
        );
        assert_eq!(
            admit(base + per, 16_385, 1, false),
            Err(Error::BadParseAdmission)
        );
        assert_eq!(
            admit(base + per, 16, 0, false),
            Err(Error::BadParseAdmission)
        );
        assert_eq!(
            admit(base + per, 16, 65, false),
            Err(Error::BadParseAdmission)
        );
        let lane = state_bytes(16) + PREFIX_BYTES + MAX_RAW_BYTES;
        assert!(lane_room_fits(lane, 16));
        assert!(!lane_room_fits(lane - 1, 16));
    }

    /// Port-added: the batched decoder's context and duplicate-state checks
    /// (`decoder.zig:97`).
    #[test]
    fn rows_of_checks_contexts_and_duplicate_states_before_enqueue() {
        let spans = [
            Span {
                state: 1,
                len: 4,
                total: 8,
                rows: 3,
            },
            Span {
                state: 2,
                len: 0,
                total: 8,
                rows: 2,
            },
        ];
        assert_eq!(rows_of(&spans), Ok(5));
        assert_eq!(rows_of(&[]), Err(Error::ContextExceeded));
        assert_eq!(
            rows_of(&[Span {
                state: 1,
                len: 0,
                total: 8,
                rows: 0
            }]),
            Err(Error::ContextExceeded)
        );
        assert_eq!(
            rows_of(&[Span {
                state: 1,
                len: 9,
                total: 8,
                rows: 1
            }]),
            Err(Error::ContextExceeded)
        );
        assert_eq!(
            rows_of(&[Span {
                state: 1,
                len: 7,
                total: 8,
                rows: 2
            }]),
            Err(Error::ContextExceeded)
        );
        assert_eq!(
            rows_of(&[
                Span {
                    state: 1,
                    len: 0,
                    total: 8,
                    rows: 1
                },
                Span {
                    state: 1,
                    len: 1,
                    total: 8,
                    rows: 1
                },
            ]),
            Err(Error::DuplicateState)
        );
        assert_eq!(
            rows_of(&[
                Span {
                    state: 1,
                    len: 0,
                    total: usize::MAX,
                    rows: usize::MAX
                },
                Span {
                    state: 2,
                    len: 0,
                    total: usize::MAX,
                    rows: 1
                },
            ]),
            Err(Error::ContextExceeded)
        );
    }
}
