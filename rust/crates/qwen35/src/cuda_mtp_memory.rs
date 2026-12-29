//! The Qwen MTP layer's pure host memory sizing: ring, context area, scratch
//! rows and startup peaks, plus the host Engine sizing seam the drafter-open
//! final test drives (`cuda_mtp.zig`'s `initializeMemorySizes`, `taps`,
//! `kvWidth`, `areaBytes` and `cuda_engine.zig`'s `setTaps`, `tapRows`,
//! `tapBytes`, `streamBytesWithTaps`).
//!
//! Port of the host-visible parts of `zig/src/families/qwen3_5/cuda_mtp_memory.zig`
//! (160 lines), `cuda_mtp_types.zig` constants, `cuda_mtp_batch.zig`'s RingRow,
//! `cuda_mtp.zig` lines 32-232 and `cuda_engine.zig` lines 395-418. Device
//! buffers and kernel launches stay device-bound.

use tensorfold_lanes::config::Cost;

use crate::cuda_draft_config::TAP_WINDOW;
use crate::cuda_sm110::{Geometry, HEAD_DIM};
use crate::cuda_mtp_weights::{checked_add, checked_aligned, checked_mul, validate_geometry, MtpError};

/// Upstream: `cuda_mtp_types.zig:10  pub const head_dim`.
pub const HEAD_DIM_MTP: usize = HEAD_DIM;
/// Upstream: `cuda_mtp_types.zig:12  pub const max_rows` (engine.most_verify).
pub const MAX_ROWS: usize = 128;
/// Upstream: `cuda_mtp_types.zig:13  pub const most_window` (cuda_round).
pub const MOST_WINDOW: usize = 64;
/// Upstream: `cuda_mtp_types.zig:15  pub const default_depth`.
pub const DEFAULT_DEPTH: u32 = 3;
/// Upstream: `cuda_mtp_types.zig:16  pub const default_initial_prompt_rows`.
pub const DEFAULT_INITIAL_PROMPT_ROWS: u32 = 256;
/// Upstream: `cuda_mtp_types.zig:17  pub const max_drafts`.
pub const MAX_DRAFTS: u32 = (MOST_WINDOW - 1) as u32;
/// Upstream: `cuda_mtp_types.zig:18  pub const max_lanes`.
pub const MAX_LANES: usize = MOST_WINDOW;
/// Upstream: `cuda_mtp_types.zig:20  pub const lp_words`.
pub const LP_WORDS: usize = 3 + 2 * 20;
/// Upstream: `cuda_mtp_types.zig:11  pub const max_segs` (cuda_round).
pub const MAX_SEGS: usize = 128;
/// Upstream: `cuda_mtp_batch.zig:15  pub const most`.
pub const BATCHED_MOST: usize = 16;
/// Upstream: `cuda_round.zig:5  pub const grid_rows`.
pub const GRID_ROWS: usize = 4096;
/// Upstream: `cuda_round.zig:7  pub const most_verify`.
pub const MOST_VERIFY: usize = 128;
/// Upstream: `cuda_round.zig:8  pub const most_window`.
pub const MOST_WINDOW_ROWS: usize = 64;
/// Upstream: `cuda_mtp.zig:102  pub const max_chain_tokens` (max_lanes).
pub const MAX_CHAIN_TOKENS: usize = MAX_LANES;
/// Upstream: `cuda_cache.zig:14  pub const tap_window`.
pub const TAP_WINDOW_ROWS: usize = TAP_WINDOW;
/// Upstream: `cuda_cache.zig:18  pub const pend_cap`.
pub const PEND_CAP: usize = 48;

/// Upstream: `cuda_mtp_batch.zig:16  pub const RingRow`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RingRow {
    pub rk: u64,
    pub rv: u64,
    pub begin: i64,
    pub end: i64,
    pub seg: i32,
    pub w: i32,
}

/// The scratch field names in upstream's declaration order.
///
/// Upstream: `cuda_mtp_memory.zig:12  pub const scratch_fields`.
pub const SCRATCH_FIELDS: [&str; 28] = [
    "taps_in",
    "hin",
    "hn",
    "emb",
    "en",
    "h",
    "r",
    "x",
    "qraw",
    "q",
    "kraw",
    "kb",
    "vb",
    "att",
    "xs",
    "logits",
    "words",
    "picks",
    "lane_state",
    "lane_k",
    "lane_v",
    "anc",
    "ids",
    "tok",
    "rules",
    "meta",
    "chain_tok",
    "tab",
];

/// Upstream: `cuda_mtp_memory.zig:19  pub const ScratchLayout`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScratchLayout {
    pub bytes: usize,
    pub offsets: [usize; 28],
}

/// Upstream: `cuda_mtp_memory.zig:21  pub const MemorySizes`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemorySizes {
    pub ring_bytes: usize,
    pub area_bytes: usize,
    pub stream_bytes: usize,
    pub scratch_bytes: usize,
}

/// Upstream: `cuda_mtp_memory.zig:25  pub const Room` (the callback seam is
/// resolved by the caller; only the host check reads the bytes).
pub struct Room<'a> {
    pub read: &'a mut dyn FnMut() -> Option<u64>,
}

fn array_bytes(a: usize, b: usize, c: usize) -> Result<usize, MtpError> {
    checked_mul(checked_mul(a, b)?, c)
}

/// The MTP allocations for a target geometry and capacity, before any device
/// memory is allocated.
///
/// Upstream: `cuda_mtp_memory.zig:32  pub fn sizes`.
///
/// # Errors
/// [`MtpError::UnsupportedMtpGeometry`] or a size overflow.
pub fn sizes(
    g: &Geometry,
    capacity: usize,
    batch_rows: usize,
    batch_row_bytes: usize,
) -> Result<MemorySizes, MtpError> {
    validate_geometry(g)?;
    let max_c_int = i32::MAX as usize;
    if capacity == 0 || capacity > max_c_int {
        return Err(MtpError::UnsupportedMtpGeometry);
    }
    let hidden_bytes = checked_mul(g.hidden, 2)?;
    let kv_width = checked_mul(g.kv_heads, HEAD_DIM_MTP)?;
    let ring_bytes = array_bytes(checked_mul(2, capacity)?, kv_width, 2)?;
    let aligned_ring = checked_aligned(ring_bytes)?;
    let step_offset = checked_aligned(checked_add(aligned_ring, hidden_bytes)?)?;
    let mut area_bytes = checked_add(step_offset, hidden_bytes)?;
    area_bytes = checked_add(area_bytes, checked_mul(MAX_LANES, 4)?)?;
    let mut stream_bytes = checked_add(ring_bytes, checked_mul(2, hidden_bytes)?)?;
    stream_bytes = checked_add(stream_bytes, checked_mul(MAX_LANES, 4)?)?;
    Ok(MemorySizes {
        ring_bytes,
        area_bytes,
        stream_bytes,
        scratch_bytes: scratch_layout(g, batch_rows, batch_row_bytes)?.bytes,
    })
}

/// The scratch rows, measured before allocation or assigned later from the
/// scratch buffer.
///
/// Upstream: `cuda_mtp_memory.zig:49  pub fn scratchLayout`.
///
/// # Errors
/// A size overflow.
pub fn scratch_layout(
    g: &Geometry,
    batch_rows: usize,
    batch_row_bytes: usize,
) -> Result<ScratchLayout, MtpError> {
    let r = MAX_ROWS * 4;
    let l = MAX_LANES;
    let aw = g.attn_width();
    let kw = checked_mul(g.kv_heads, HEAD_DIM_MTP)?;
    let anc_stride = 1 + MAX_LANES;
    let absorb_id_rows = TAP_WINDOW;
    let field_sizes = [
        array_bytes(r, g.hidden, 2)?,
        array_bytes(r, g.hidden, 2)?,
        array_bytes(r, g.hidden, 2)?,
        array_bytes(r, g.hidden, 2)?,
        array_bytes(r, g.hidden, 2)?,
        array_bytes(r, g.hidden, 2)?,
        array_bytes(r, g.hidden, 2)?,
        array_bytes(r, g.hidden, 2)?,
        array_bytes(r, checked_mul(2, aw)?, 2)?,
        array_bytes(r, aw, 2)?,
        array_bytes(r, kw, 2)?,
        array_bytes(r, kw, 2)?,
        array_bytes(r, kw, 2)?,
        array_bytes(r, aw, 2)?,
        array_bytes(r, g.hidden.max(aw).max(g.intermediate) / 64, 4)?,
        array_bytes(l, g.vocab, 2)?,
        array_bytes(l, LP_WORDS, 4)?,
        array_bytes(l, 1, 4)?,
        array_bytes(l, g.hidden, 2)?,
        array_bytes(l, kw, 2)?,
        array_bytes(l, kw, 2)?,
        array_bytes(l, anc_stride, 4)?,
        array_bytes(absorb_id_rows, 1, 4)?,
        array_bytes(l, 1, 4)?,
        array_bytes(l, std::mem::size_of::<SampleRule>(), 1)?,
        array_bytes(l, 1, 4)?,
        array_bytes(l, 1, 4)?,
        array_bytes(batch_rows, batch_row_bytes, 1)?,
    ];
    let mut offsets = [0usize; 28];
    let mut total: usize = 0;
    for (size, index) in field_sizes.iter().zip(0..) {
        let at = checked_aligned(total)?;
        offsets[index] = at;
        total = checked_add(at, *size)?;
    }
    Ok(ScratchLayout {
        bytes: total,
        offsets,
    })
}

/// `cuda.sample.Rule`'s host size (the scratch field sizes the rules array;
/// the device struct packs an id, a keyed-rule word and a threshold).
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Default)]
struct SampleRule {
    words: [u64; 8],
}

fn add(a: usize, b: usize) -> Result<usize, MtpError> {
    a.checked_add(b).ok_or(MtpError::MtpMemorySizeOverflow)
}

/// Startup peak bytes: resident state, conversion staging and the target
/// calibration cache.
///
/// Upstream: `cuda_mtp_memory.zig:120  fn peakBytes`.
///
/// # Errors
/// A size overflow.
pub fn peak_bytes(
    resident_weights: usize,
    staging_weights: usize,
    scratch: usize,
    area: usize,
    calibration_cache: usize,
) -> Result<usize, MtpError> {
    let resident_state = add(scratch, area)?;
    let resident_peak = add(resident_weights, resident_state)?;
    let loading_peak = add(resident_weights, staging_weights)?;
    // Calibration follows warm-up release: target cache coexists with MTP
    // weights and scratch, not warm-up context.
    let calibration_state = add(scratch, calibration_cache)?;
    let calibration_peak = add(resident_weights, calibration_state)?;
    Ok(resident_peak.max(loading_peak).max(calibration_peak))
}

/// Admission's startup plan (weights + scratch + area, and the peak).
///
/// Upstream: `cuda_mtp_memory.zig:97  pub fn startupPlan` (with the weight
/// plan passed in by the caller).
///
/// # Errors
/// A size overflow.
pub fn startup_plan(
    plan_resident: usize,
    plan_staging: usize,
    scratch_bytes: usize,
    area_bytes: usize,
    calibration_cache_bytes: usize,
) -> Result<(usize, usize), MtpError> {
    let peak = peak_bytes(
        plan_resident,
        plan_staging,
        scratch_bytes,
        area_bytes,
        calibration_cache_bytes,
    )?;
    let resident = add(plan_resident, add(scratch_bytes, area_bytes)?)?;
    Ok((peak, resident))
}

/// The host engine fields the sizing rules read (upstream `Engine`'s `g`,
/// `kv8`, `scratch_rows`, `taps`, `n_taps`, `rollback_capable`).
#[derive(Clone, Debug)]
pub struct EngineSizing {
    pub g: Geometry,
    pub kv8: bool,
    pub scratch_rows: usize,
    pub taps: [u32; 8],
    pub n_taps: usize,
    pub rollback_capable: bool,
}

impl EngineSizing {
    /// Upstream: `cuda_engine.zig:407  pub const tapRows = S.tapRows`.
    #[must_use]
    pub fn tap_rows(&self) -> usize {
        TAP_WINDOW_ROWS + GRID_ROWS.max(self.scratch_rows)
    }

    /// A stream's tap ring: `tapRows()` rows of the tapped layers' residuals.
    ///
    /// Upstream: `cuda_engine.zig:405  pub fn tapBytes`.
    #[must_use]
    pub fn tap_bytes(&self) -> usize {
        self.tap_rows() * self.n_taps * self.g.hidden * 2
    }

    /// A stream's device bytes at a `cap`-token window, for a tap count known
    /// before `setTaps`.
    ///
    /// Upstream: `cuda_engine.zig:400  pub fn streamBytesWithTaps`.
    #[must_use]
    pub fn stream_bytes_with_taps(&self, cap: usize, taps: usize) -> usize {
        self.g.state_bytes()
            + crate::cuda_native_plan::scratch_bytes(self)
            + self.g.kv_bytes(cap, self.kv8)
            + self.tap_rows() * taps * self.g.hidden * 2
            + crate::cuda_native_plan::pend_bytes(&self.g)
    }

    /// Upstream: `cuda_engine.zig:396  pub fn streamBytes`.
    #[must_use]
    pub fn stream_bytes(&self, cap: usize) -> usize {
        self.stream_bytes_with_taps(cap, self.n_taps)
    }

    /// The layers a drafter taps, told before the streams' caches exist.
    ///
    /// Upstream: `cuda_engine.zig:409  pub fn setTaps`.
    ///
    /// # Errors
    /// `StageTaps`, `TooManyTaps`, `BadTap`, `LoopTapRepeated` or
    /// `LoopTapInsideMhc`.
    pub fn set_taps(&mut self, taps: &[u32]) -> Result<(), EngineTapError> {
        if self.g.whole != 0 && !taps.is_empty() {
            return Err(EngineTapError::StageTaps);
        }
        if taps.len() > self.taps.len() {
            return Err(EngineTapError::TooManyTaps);
        }
        let steps = if self.g.loop_.is_some() {
            Some(self.g.schedule().map_err(|_| EngineTapError::BadTap)?)
        } else {
            None
        };
        for &t in taps {
            if t as usize >= self.g.layers {
                return Err(EngineTapError::BadTap);
            }
            if let Some(s) = &steps {
                crate::loop_schedule::validate_tap(s.slice(), t as usize).map_err(|e| match e {
                    crate::loop_schedule::Error::LoopTapRepeated => {
                        EngineTapError::LoopTapRepeated
                    }
                    crate::loop_schedule::Error::LoopTapInsideMhc => {
                        EngineTapError::LoopTapInsideMhc
                    }
                    _ => EngineTapError::BadTap,
                })?;
            }
        }
        self.taps[..taps.len()].copy_from_slice(taps);
        self.n_taps = taps.len();
        Ok(())
    }
}

/// The refusals of `set_taps`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngineTapError {
    StageTaps,
    TooManyTaps,
    BadTap,
    LoopTapRepeated,
    LoopTapInsideMhc,
}

impl std::fmt::Display for EngineTapError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            EngineTapError::StageTaps => "StageTaps",
            EngineTapError::TooManyTaps => "TooManyTaps",
            EngineTapError::BadTap => "BadTap",
            EngineTapError::LoopTapRepeated => "LoopTapRepeated",
            EngineTapError::LoopTapInsideMhc => "LoopTapInsideMhc",
        })
    }
}

impl std::error::Error for EngineTapError {}

/// The host MTP sizing state: the fields `initializeMemorySizes`, `taps`,
/// `kvWidth`, `areaBytes` and `ringBytes` read and write.
///
/// Upstream: `cuda_mtp.zig:32  pub const Mtp` (the host sizing slice).
#[derive(Clone, Debug)]
pub struct MtpSizing {
    pub capacity: usize,
    pub depth: u32,
    pub trees: bool,
    pub tap: [u32; 1],
    pub ring_bytes: usize,
    pub step_offset: usize,
    pub area_bytes: usize,
    pub stream_bytes: usize,
    pub scratch_bytes: usize,
    /// One draft level's cost (timed at load): a chained row, or a tree's
    /// rows at one depth; only the first `n_costs` are initialized.
    /// Upstream: `cuda_mtp.zig:94-95  costs: [most_window]lanes.config.Cost`.
    pub costs: [Cost; MOST_WINDOW],
    pub step_ms: f64,
    pub n_costs: usize,
}

impl MtpSizing {
    /// Upstream: `cuda_mtp.zig:178  pub fn taps`.
    #[must_use]
    pub fn taps(&self) -> &[u32] {
        &self.tap
    }

    /// Upstream: `cuda_mtp.zig:204  pub fn kvWidth`.
    #[must_use]
    pub fn kv_width(&self, e: &EngineSizing) -> usize {
        e.g.kv_heads * HEAD_DIM_MTP
    }

    /// Upstream: `cuda_mtp.zig:208  pub fn ringBytes`.
    #[must_use]
    pub fn ring_bytes(&self) -> usize {
        self.ring_bytes
    }

    /// A pool lane's MTP area: ring, two aligned states, and its held draft
    /// tokens.
    ///
    /// Upstream: `cuda_mtp.zig:213  pub fn areaBytes`.
    #[must_use]
    pub fn area_bytes(&self) -> usize {
        self.area_bytes
    }

    /// Upstream: `cuda_mtp.zig:221  pub fn initializeMemorySizes`.
    ///
    /// # Errors
    /// [`MtpError::UnsupportedMtpGeometry`] or a size overflow.
    pub fn initialize_memory_sizes(&mut self, e: &EngineSizing) -> Result<(), MtpError> {
        let sizes = sizes(
            &e.g,
            self.capacity,
            BATCHED_MOST,
            std::mem::size_of::<RingRow>(),
        )?;
        self.ring_bytes = sizes.ring_bytes;
        self.area_bytes = sizes.area_bytes;
        self.stream_bytes = sizes.stream_bytes;
        self.scratch_bytes = sizes.scratch_bytes;
        let hidden_bytes = checked_mul(e.g.hidden, 2)?;
        let target_tap_bytes = checked_mul(
            checked_mul(self.taps().len(), e.tap_rows())?,
            hidden_bytes,
        )?;
        self.step_offset = checked_aligned(checked_add(
            checked_aligned(self.ring_bytes)?,
            hidden_bytes,
        )?)?;
        self.stream_bytes = checked_add(self.stream_bytes, target_tap_bytes)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny() -> Geometry {
        Geometry {
            hidden: 64,
            intermediate: 128,
            layers: 1,
            vocab: 256,
            k_heads: 1,
            v_heads: 1,
            q_heads: 1,
            kv_heads: 1,
            eps: 1e-6,
            tied: false,
            context: 128,
            ..Geometry::default()
        }
    }

    /// Mirrors `cuda_mtp_memory.zig:67  test "MTP startup peak counts resident state, conversion staging, and target calibration cache"`.
    #[test]
    fn mtp_startup_peak_counts_resident_state_conversion_staging_and_target_calibration_cache() {
        assert_eq!(Ok(158), peak_bytes(100, 40, 20, 38, 30));
        assert_eq!(Ok(300), peak_bytes(100, 200, 10, 18, 20));
        assert_eq!(Ok(230), peak_bytes(100, 20, 10, 18, 120));
    }

    /// Mirrors `cuda_mtp_memory.zig:77  test "MTP startup peak rejects allocation-size overflow"`.
    #[test]
    fn mtp_startup_peak_rejects_allocation_size_overflow() {
        assert_eq!(
            Err(MtpError::MtpMemorySizeOverflow),
            peak_bytes(usize::MAX, 1, 0, 0, 0)
        );
        assert_eq!(
            Err(MtpError::MtpMemorySizeOverflow),
            peak_bytes(0, 0, usize::MAX, 0, 1)
        );
        assert_eq!(
            Err(MtpError::MtpMemorySizeOverflow),
            peak_bytes(0, 0, 1, 0, usize::MAX)
        );
    }

    /// Mirrors `cuda_mtp_memory.zig:142  test "MTP admission sizes share the exact ring, context-area, and scratch geometry"`.
    #[test]
    fn mtp_admission_sizes_share_the_exact_ring_context_area_and_scratch_geometry() {
        let g = tiny();
        let capacity = 32;
        let result = sizes(&g, capacity, 16, 32).unwrap();
        let ring = 2 * capacity * g.kv_heads * HEAD_DIM_MTP * 2;
        let hidden_bytes = g.hidden * 2;
        let aligned_ring = checked_aligned(ring).unwrap();
        let area = checked_add(
            checked_aligned(aligned_ring + hidden_bytes).unwrap(),
            hidden_bytes + MAX_LANES * 4,
        )
        .unwrap();
        assert_eq!(ring, result.ring_bytes);
        assert_eq!(area, result.area_bytes);
        assert_eq!(
            ring + 2 * hidden_bytes + MAX_LANES * 4,
            result.stream_bytes
        );
        assert!(result.scratch_bytes > 0);
        assert_eq!(
            SCRATCH_FIELDS.len(),
            scratch_layout(&g, 16, 32).unwrap().offsets.len()
        );
        assert_eq!(
            Err(MtpError::UnsupportedMtpGeometry),
            sizes(&g, 0, 16, 32)
        );
    }

    /// Port-added: upstream's `cuda_mtp_types.zig` dense default and
    /// `cuda_mtp_batch.zig` RingRow size.
    #[test]
    fn port_added_mtp_defaults_and_ring_row_size() {
        assert_eq!(256, DEFAULT_INITIAL_PROMPT_ROWS);
        assert_eq!(std::mem::size_of::<RingRow>(), 40);
        assert_eq!(MAX_DRAFTS, 63);
        assert_eq!(MAX_CHAIN_TOKENS, 64);
    }
}
