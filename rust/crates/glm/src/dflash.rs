//! DFlash2 drafts (--drafter): incoai/GLM-5.3-Flash-DFlash2 (Apache-2.0,
//! read unmodified), after z-lab (MIT).
//!
//! Port of the host-testable parts of `zig/src/families/glm/dflash.zig`
//! (366 lines): the model constants, `mlpSplit`, `rawBytes`, `tapRows`,
//! `promptRun`, token-id checks and `uploadIds` over an injected uploader
//! seam. Its one upstream test (`GLM embedding: DFlash generated IDs are
//! checked before their upload`) is mirrored over that seam; the CUDA
//! kernels, rings, block passes and selection loop ride the device tape.

use crate::config::Config;

pub const BLOCK: usize = 8;
pub const MASK: u32 = 154856;
pub const WIN: i64 = 2048; // the context window (and a ring's slots)
pub const LAYERS: usize = 5;
pub const D: usize = 4096;
pub const KVW: usize = 1024;
pub const QKV: usize = 4096 + 2 * KVW;
pub const FF: usize = 12288;
pub const RANK: usize = 256;
pub const TOPK: usize = 16;
pub const THETA: f32 = 10000.0;
pub const EPS: f32 = 1e-5;
pub const SCALE: f32 = 0.088_388_35; // 128^-0.5
pub const VOCAB: usize = 154880;
pub const QH: usize = 32;
pub const HD: usize = 128;
pub const CH: usize = 16; // key chunks of the chunked attention (df_attn_part)
pub const CW: usize = 2 * TOPK; // a row's gathered ints: 16 ids, then 16 values' bits
pub const MAX_S: usize = 16; // streams one block pass drafts for
pub const MAX_M: usize = MAX_S * BLOCK; // block rows at most
pub const MAX_CTX: usize = 2048; // context rows one ingest takes (a prompt chunk's)
pub const STEP_ROWS: usize = 32; // a verify's tap rows (the shared windows' rows at most)
/// The target layers whose taps the drafter reads (`cuda_taps.zig:6`).
pub const TAP_LAYERS: [usize; 5] = [5, 14, 24, 33, 42];
/// Bytes of one row's taps (`dflash.zig:37`).
pub const TAP_ROW: usize = TAP_LAYERS.len() * D * 2;

/// Device bytes a stream's context ring takes (K and V of every layer).
///
/// Upstream: `dflash.zig:40  pub const ring_bytes`.
pub const RING_BYTES: u64 = LAYERS as u64 * 2 * WIN as u64 * KVW as u64 * 2;

/// The drafter's refusals on the host paths here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DflashError {
    BadTokenId,
    NotReady,
    TooManyStreams,
    BadPromptContext,
    DrafterContextTooWide,
}

impl std::fmt::Display for DflashError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            DflashError::BadTokenId => "BadTokenId",
            DflashError::NotReady => "NotReady",
            DflashError::TooManyStreams => "TooManyStreams",
            DflashError::BadPromptContext => "BadPromptContext",
            DflashError::DrafterContextTooWide => "DrafterContextTooWide",
        })
    }
}

impl std::error::Error for DflashError {}

/// taps_prefill's rows: a prompt pass's taps whole (TF_GLM_CHUNK_SOLO:
/// two chunks); an ingest keeps its window's.
///
/// Upstream: `dflash.zig:43  pub fn tapRows`.
#[must_use]
pub fn tap_rows(prompt_rows: usize) -> usize {
    MAX_CTX.max(prompt_rows)
}

/// `TF_GLM_DRAFT_CONFIDENCE`: where a DFlash2 chain's chance product stops
/// it (glm_cuda's 0.7).
///
/// Upstream: `dflash.zig:48  pub fn confidence`.
///
/// # Errors
/// [`DflashError::NotReady`] for malformed or non-finite text (the port's
/// equivalent of the environment reader's refusal).
pub fn confidence(raw: Option<&str>) -> Result<f64, DflashError> {
    let Some(text) = raw else { return Ok(0.7) };
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok(0.7);
    }
    let v: f64 = trimmed.parse().map_err(|_| DflashError::NotReady)?;
    if !v.is_finite() {
        return Err(DflashError::NotReady);
    }
    Ok(v)
}

/// The drafter MLP split: two ranks as before; three or more with `wide`
/// (Settings.draftWide) and 256-aligned shares.
///
/// Upstream: `dflash.zig:54  pub const MlpSplit`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MlpSplit {
    pub split: bool,
    pub ff: usize,
}

/// Upstream: `dflash.zig:55  pub fn mlpSplit`.
#[must_use]
pub fn mlp_split(world: usize, wide: bool) -> MlpSplit {
    if world < 2 || (world > 2 && !wide) || FF % world != 0 || (FF / world) % 256 != 0 {
        return MlpSplit {
            split: false,
            ff: FF,
        };
    }
    MlpSplit {
        split: true,
        ff: FF / world,
    }
}

/// Device bytes of the loader's raw scratch: a 4-bit linear's words,
/// scales and biases, for the largest at `world`.
///
/// Upstream: `dflash.zig:61  pub fn rawBytes`.
#[must_use]
pub fn raw_bytes(bits: u8, world: usize, wide: bool) -> usize {
    let ff = mlp_split(world, wide).ff; // the MLP width a rank holds, as dflash_load splits it
    let nk: usize = (5 * D * D).max(2 * ff * D); // fc, or gate and up stacked
    if bits == 4 {
        nk / 2 + 2 * nk / 32 + 1024
    } else {
        256
    }
}

/// The ids the drafter uploads must be in the vocabulary
/// (`cuda_forward.zig:189  checkTokenIds`).
///
/// # Errors
/// [`DflashError::BadTokenId`] for a negative id or one past `vocab`.
pub fn check_token_ids(ids: &[i32], vocab: u32) -> Result<(), DflashError> {
    for &id in ids {
        if id < 0 || id as u32 >= vocab {
            return Err(DflashError::BadTokenId);
        }
    }
    Ok(())
}

/// Check the ids, then upload their bytes through the caller's seam.
/// Upstream's `uploadIds` (`dflash.zig:323`) checks before the device
/// upload; the port's seam plays the device upload.
///
/// # Errors
/// [`DflashError::BadTokenId`] before any upload call, else the uploader's
/// error.
pub fn upload_ids<F>(ids: &[i32], vocab: u32, upload: &mut F) -> Result<(), DflashError>
where
    F: FnMut(&[i32]) -> Result<(), DflashError>,
{
    check_token_ids(ids, vocab)?;
    upload(ids)
}

/// Context runs: `n` tap rows at `taps` (consecutive), positions pos0..,
/// into `ring`.
///
/// Upstream: `dflash.zig:97  pub const Run`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Run {
    pub ring: u64,
    pub taps: u64,
    pub n: usize,
    pub pos0: i64,
}

/// Prompt context retained in the window; row0 is a tap-buffer offset, not
/// a position; cap is that buffer's rows.
///
/// Upstream: `dflash.zig:317  pub fn promptRun`.
///
/// # Errors
/// [`DflashError::BadPromptContext`] for a segment outside the prompt,
/// [`DflashError::DrafterContextTooWide`] past the tap buffer.
pub fn prompt_run(
    ring: u64,
    taps: u64,
    start: usize,
    rows: usize,
    len: usize,
    row0: usize,
    cap: usize,
) -> Result<Option<Run>, DflashError> {
    if start > len || rows > len - start {
        return Err(DflashError::BadPromptContext);
    }
    if rows > cap || row0 > cap - rows {
        return Err(DflashError::DrafterContextTooWide);
    }
    let keep_from = len.saturating_sub(WIN as usize);
    if start + rows <= keep_from {
        return Ok(None);
    }
    let lo = keep_from.saturating_sub(start);
    Ok(Some(Run {
        ring,
        taps: taps + ((row0 + lo) * TAP_ROW) as u64,
        n: rows - lo,
        pos0: (start + lo) as i64,
    }))
}

/// The drafter's host tables the block pass reads (upstream `Drafter`'s
/// host fields).
///
/// Upstream: `dflash.zig:104  pub const Drafter`.
#[derive(Clone, Debug, PartialEq)]
pub struct Drafter {
    pub world: usize,
    pub temp: f64,
    pub knobs: Knobs,
    pub cand: Vec<i32>,
    pub gh: Vec<f32>,
    pub pred: Vec<u16>,
    pub succ: Vec<u16>,
    /// Host table: each context row's position (`dflash.zig:145  h_cpos`).
    pub h_cpos: Vec<i64>,
    /// Host table: each context row's ring (`dflash.zig:146  h_crings`).
    pub h_crings: Vec<u64>,
}

/// The drafter's opt-in knobs (`dflash_draw.zig:15  Knobs`): sampled picks
/// keyed to the target's draw, and the chain cut.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Knobs {
    pub noise: f64,
    pub edge: f64,
    pub beta: Option<f64>,
}

impl Default for Knobs {
    fn default() -> Self {
        Knobs {
            noise: 0.0,
            edge: 1.0,
            beta: None,
        }
    }
}

/// The confidence setting's registered name (`dflash.zig:48`).
pub const CONFIDENCE_NAME: &str = "TF_GLM_DRAFT_CONFIDENCE";

/// The drafter's owning config: only `vocab` is read by `uploadIds`.
///
/// Upstream: `config.zig`'s `Config` (the `vocab` field).
#[must_use]
pub fn vocab_of(c: &Config) -> u32 {
    c.vocab
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glm_embedding_dflash_generated_ids_are_checked_before_their_upload() {
        // upstream dflash.zig:346
        use std::cell::Cell;
        let calls = Cell::new(0usize);
        let mut fake_upload = |_: &[i32]| -> Result<(), DflashError> {
            calls.set(calls.get() + 1);
            Err(DflashError::NotReady)
        };
        let vocab = 154880u32;
        for ids in [[154880, MASK as i32], [-1, MASK as i32], [0, 154880], [MASK as i32, -1]] {
            assert_eq!(upload_ids(&ids, vocab, &mut fake_upload), Err(DflashError::BadTokenId));
            assert_eq!(0, calls.get());
        }
        assert_eq!(
            upload_ids(&[127, MASK as i32], vocab, &mut fake_upload),
            Err(DflashError::NotReady)
        );
        assert!(calls.get() > 0);
    }

    #[test]
    fn host_constants_and_split_rules_pin_the_drafter_shape() {
        // port-added: pins mlpSplit/rawBytes/tapRows/promptRun/confidence.
        assert_eq!(mlp_split(1, true), MlpSplit { split: false, ff: FF });
        assert_eq!(mlp_split(2, false), MlpSplit { split: true, ff: FF / 2 });
        assert_eq!(mlp_split(3, false), MlpSplit { split: false, ff: FF });
        assert_eq!(mlp_split(3, true), MlpSplit { split: true, ff: FF / 3 });
        assert_eq!(2048, tap_rows(512));
        assert_eq!(4096, tap_rows(4096));
        assert_eq!(256, raw_bytes(0, 1, false));
        assert!(raw_bytes(4, 1, false) > 1024);
        assert_eq!(0.7, confidence(None).unwrap());
        assert_eq!(0.5, confidence(Some("0.5")).unwrap());
        assert!(confidence(Some("x")).is_err());
        // a segment entirely before the window is dropped
        assert_eq!(Ok(None), prompt_run(7, 100, 0, 2048, 4096, 0, 2048));
        // a segment crossing the window keeps only its tail from 1024 on
        let r = prompt_run(7, 100, 0, 2048, 3072, 0, 2048).unwrap();
        assert_eq!(
            r,
            Some(Run {
                ring: 7,
                taps: 100 + 1024 * TAP_ROW as u64,
                n: 1024,
                pos0: 1024
            })
        );
    }
}
