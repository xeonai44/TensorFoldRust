//! GLM-OCR HIP admission and planning arithmetic, without any device call.
//!
//! Ports the pure host pieces of the HIP family:
//! - `hip_engine.zig:112  cacheBudget` and the lane budget arithmetic of `Engine.load`
//!   (`hip_engine.zig:34-46`);
//! - `hip_weights.zig:8  Layout` (aligned 526-tensor weight plan and its budget gate);
//! - `hip_snapshot.zig:11  Snapshot.bytes` / `take` / `restore` admission checks;
//! - `hip_input.zig:20  Input.initFrom` validation before any device allocation;
//! - `hip_native.zig` refusal wording and `open` admission before Engine.load;
//! - `hip_vision.zig:32  Vision.init` geometry/scratch admission.
//!
//! The HIP `DeviceBuffer` allocations, uploads, kernel launches and `serve` wiring
//! stay excluded; every function here refuses or plans before those calls.

use std::path::Path;

use crate::checkpoint;
use crate::config as c;
use crate::positions;
use crate::processor::{Geometry, Prepared};
use crate::schema;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Invalid,
    BadCacheBudget,
    GlmOcrPromptCacheDoesNotFit,
    GlmOcrModelDoesNotFit,
    GlmOcrParallelDoesNotFit,
    GlmOcrWeightsDoNotFit,
    GlmOcrSnapshotDoesNotFit,
    GlmOcrPromptShapeChanged,
    BadPromptSnapshot,
    GlmOcrInputDoesNotFit,
    BadImageSpan,
    GlmOcrVisionDoesNotFit,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::Invalid => "Invalid",
            Error::BadCacheBudget => "BadCacheBudget",
            Error::GlmOcrPromptCacheDoesNotFit => "GlmOcrPromptCacheDoesNotFit",
            Error::GlmOcrModelDoesNotFit => "GlmOcrModelDoesNotFit",
            Error::GlmOcrParallelDoesNotFit => "GlmOcrParallelDoesNotFit",
            Error::GlmOcrWeightsDoNotFit => "GlmOcrWeightsDoNotFit",
            Error::GlmOcrSnapshotDoesNotFit => "GlmOcrSnapshotDoesNotFit",
            Error::GlmOcrPromptShapeChanged => "GlmOcrPromptShapeChanged",
            Error::BadPromptSnapshot => "BadPromptSnapshot",
            Error::GlmOcrInputDoesNotFit => "GlmOcrInputDoesNotFit",
            Error::BadImageSpan => "BadImageSpan",
            Error::GlmOcrVisionDoesNotFit => "GlmOcrVisionDoesNotFit",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

// ===== hip_engine.zig =====

/// Prompt-cache bytes: a finite non-negative GiB request, or `min(room, 1 GiB)`;
/// zero slots admit no cache.
/// Upstream: `hip_engine.zig:112  pub fn cacheBudget`.
///
/// # Errors
/// [`Error::BadCacheBudget`] for a non-finite, negative or `>= 2^32` GiB request,
/// [`Error::GlmOcrPromptCacheDoesNotFit`] when the request exceeds `room`.
pub fn cache_budget(gib: Option<f64>, room: usize, slots: usize) -> Result<usize, Error> {
    let wanted = match gib {
        Some(g) => {
            if !g.is_finite() || g < 0.0 || g >= (1u64 << 32) as f64 {
                return Err(Error::BadCacheBudget);
            }
            (g * (1u64 << 30) as f64) as usize
        }
        None => room.min(1usize << 30),
    };
    if slots == 0 {
        return Ok(0);
    }
    if wanted > room {
        return Err(Error::GlmOcrPromptCacheDoesNotFit);
    }
    Ok(wanted)
}

/// Engine lane/cache admission arithmetic from `Engine.load`
/// (`hip_engine.zig:34-46`) over a caller-supplied pool `room`, `fixed_bytes`,
/// `lane_bytes` and device slot count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EnginePlan {
    pub streams: usize,
    pub cache_bytes: usize,
    pub cache_slots: usize,
}

/// Upstream: `hip_engine.zig:34-46`.
///
/// # Errors
/// [`Error::GlmOcrModelDoesNotFit`] when fixed + one lane exceeds `room`,
/// [`Error::GlmOcrParallelDoesNotFit`] for a fixed stream count that does not fit,
/// or the [`cache_budget`] refusals.
#[allow(clippy::too_many_arguments)]
pub fn engine_plan(
    room: usize,
    pool_free: usize,
    pool_reserve: usize,
    fixed_bytes: usize,
    lane_bytes: usize,
    streams: usize,
    fixed_streams: bool,
    cache_over_cap: bool,
    cache_gib: Option<f64>,
    slots: usize,
) -> Result<EnginePlan, Error> {
    if fixed_bytes >= room || room - fixed_bytes < lane_bytes || lane_bytes == 0 {
        return Err(Error::GlmOcrModelDoesNotFit);
    }
    let fits = room - fixed_bytes;
    let planned = streams.min(4).min(fits / lane_bytes);
    if fixed_streams && planned != streams {
        return Err(Error::GlmOcrParallelDoesNotFit);
    }
    let base = if cache_over_cap {
        pool_free.saturating_sub(pool_reserve)
    } else {
        room
    };
    let cache_room = base.saturating_sub(fixed_bytes + planned * lane_bytes);
    let cache_bytes = cache_budget(cache_gib, cache_room, slots)?;
    Ok(EnginePlan {
        streams: planned,
        cache_bytes,
        cache_slots: slots,
    })
}

// ===== hip_weights.zig =====

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Placement {
    pub offset: usize,
    pub bytes: usize,
}

/// One aligned allocation plan over the complete schema.
/// Upstream: `hip_weights.zig:8  pub const Layout`.
#[derive(Clone, Debug)]
pub struct Layout {
    pub tensors: Vec<(String, Placement)>,
    pub bytes: usize,
}

impl Layout {
    /// Upstream: `hip_weights.zig:13  Layout.init`.
    ///
    /// # Errors
    /// [`Error::Invalid`] on an overflow in a tensor's size or offset.
    pub fn init() -> Result<Layout, Error> {
        let mut l = Layout {
            tensors: Vec::new(),
            bytes: 0,
        };
        schema::each(&mut l).map_err(|_| Error::Invalid)?;
        Ok(l)
    }

    fn tensor(&mut self, name: &str, shape: &[usize]) -> Result<(), Error> {
        let mut size: usize = 2;
        for &dim in shape {
            size = size.checked_mul(dim).ok_or(Error::Invalid)?;
        }
        let offset = self.bytes.checked_add(255).ok_or(Error::Invalid)? & !255usize;
        let end = offset.checked_add(size).ok_or(Error::Invalid)?;
        self.tensors.push((
            name.to_string(),
            Placement {
                offset,
                bytes: size,
            },
        ));
        self.bytes = end;
        Ok(())
    }

    /// The budget gate in `hip_weights.zig:32` before any checkpoint or device access.
    ///
    /// # Errors
    /// [`Error::GlmOcrWeightsDoNotFit`] when the plan exceeds `budget`.
    pub fn check_budget(&self, budget: usize) -> Result<(), Error> {
        if self.bytes > budget {
            return Err(Error::GlmOcrWeightsDoNotFit);
        }
        Ok(())
    }

    #[must_use]
    pub fn count(&self) -> usize {
        self.tensors.len()
    }
}

impl schema::Sink for Layout {
    fn tensor(&mut self, name: &str, shape: &[usize]) -> Result<(), schema::Error> {
        Layout::tensor(self, name, shape).map_err(|_| schema::Error::BadGlmOcrTensor)
    }
}

// ===== hip_snapshot.zig =====

/// Bytes of the prompt snapshot after `at` tokens.
/// Upstream: `hip_snapshot.zig:11  Snapshot.bytes`.
#[must_use]
pub fn snapshot_bytes(at: u32) -> u64 {
    (u64::from(at) + 1) * c::LAYERS as u64 * c::KV as u64 * 4 + c::HIDDEN as u64 * 2
}

/// Admission checks of `Snapshot.take` before its cache copy and device alloc.
/// Upstream: `hip_snapshot.zig:14`.
///
/// # Errors
/// [`Error::BadPromptSnapshot`] for a mismatched shape or null source,
/// [`Error::GlmOcrSnapshotDoesNotFit`] when the snapshot exceeds `budget`.
pub fn snapshot_take_check(
    source_len: usize,
    normed: u64,
    at: u32,
    math_rows: usize,
    budget: usize,
) -> Result<(), Error> {
    if at as usize >= math_rows || source_len != math_rows || normed == 0 {
        return Err(Error::BadPromptSnapshot);
    }
    if snapshot_bytes(at) > budget as u64 {
        return Err(Error::GlmOcrSnapshotDoesNotFit);
    }
    Ok(())
}

/// Admission checks of `Snapshot.restore` before its cache copy.
/// Upstream: `hip_snapshot.zig:29`.
///
/// # Errors
/// [`Error::GlmOcrPromptShapeChanged`] when the snapshot's arithmetic shape
/// disagrees with the requesting `(at, math_rows)` or its cache length.
pub fn snapshot_restore_check(
    snap_at: u32,
    snap_math_rows: usize,
    snap_cache_len: usize,
    at: u32,
    math_rows: usize,
) -> Result<(), Error> {
    if snap_at != at
        || snap_math_rows != math_rows
        || at as usize >= math_rows
        || snap_cache_len != at as usize + 1
    {
        return Err(Error::GlmOcrPromptShapeChanged);
    }
    Ok(())
}

// ===== hip_input.zig =====

/// Validate tokens, image geometry/pixels and the row budget, then the image
/// spans and rotary coordinates, before any device allocation.
/// Upstream: `hip_input.zig:20  Input.initFrom`.
///
/// # Errors
/// [`Error::Invalid`] / [`Error::GlmOcrInputDoesNotFit`] / [`Error::BadImageSpan`].
pub fn validate_input(
    ids: &[u32],
    images: &[Prepared],
    skip: usize,
    budget: usize,
) -> Result<(usize, positions::FillResult), Error> {
    if ids.is_empty() || ids.len() > c::CONTEXT || skip > ids.len() {
        return Err(Error::Invalid);
    }
    if ids.iter().any(|&id| id as usize >= c::VOCAB) {
        return Err(Error::Invalid);
    }
    let bytes = ids
        .len()
        .checked_mul((c::HIDDEN as usize) * 2 + 12)
        .ok_or(Error::GlmOcrInputDoesNotFit)?;
    if bytes > budget {
        return Err(Error::GlmOcrInputDoesNotFit);
    }
    let mut geometry = Vec::with_capacity(images.len());
    for image in images {
        let g = image.geometry;
        if g.h == 0
            || g.w == 0
            || g.h > 16384
            || g.w > 16384
            || g.h % 28 != 0
            || g.w % 28 != 0
            || g.tokens() > 6144
            || image.pixels.len() != g.patches() * c::PATCH_VALUES
        {
            return Err(Error::Invalid);
        }
        if image.pixels.iter().any(|v| !v.is_finite()) {
            return Err(Error::Invalid);
        }
        if image.pixels.len() * 2 > budget - bytes {
            return Err(Error::GlmOcrInputDoesNotFit);
        }
        geometry.push(g);
    }
    let mut coordinates = vec![[0i32; 3]; ids.len()];
    let rope = positions::fill(ids, &geometry, &mut coordinates).map_err(|e| match e {
        positions::Error::BadImageSpan => Error::BadImageSpan,
        positions::Error::ContextExceeded => Error::Invalid,
    })?;
    Ok((bytes, rope))
}

/// Convenience for the prepared-geometry path with an empty image list.
///
/// # Errors
/// As [`validate_input`].
pub fn validate_tokens(ids: &[u32], budget: usize) -> Result<usize, Error> {
    validate_input(ids, &[], 0, budget).map(|(bytes, _)| bytes)
}

/// The malformed single-image geometry refusal checked by the HIP input walk.
#[must_use]
pub fn image_geometry_valid(g: Geometry, pixels: usize) -> bool {
    g.h > 0
        && g.w > 0
        && g.h <= 16384
        && g.w <= 16384
        && g.h % 28 == 0
        && g.w % 28 == 0
        && g.tokens() <= 6144
        && pixels == g.patches() * c::PATCH_VALUES
}

// ===== hip_native.zig =====

pub const MODEL_TYPE: &str = c::MODEL_TYPE;
pub const FORMATS: &[&str] = &["bf16"];
pub const DEFAULT_CONTEXT: i64 = 8192;
pub const PREFILL_STEP: u32 = 0;
pub const SLIDE_REFUSAL: &str = "--slide: GLM-OCR on HIP has no Sliding Weights learner";
pub const CONFIDENCE_REFUSAL: &str =
    "--mtp-confidence: GLM-OCR uses shared copy drafts; its MTP head is not qualified";
pub const MTP_REFUSAL: &str =
    "--mtp-drafts: GLM-OCR's MTP head is not qualified; shared copy drafts remain available";
pub const TP_REFUSAL: &str = "--tp: GLM-OCR currently runs on one HIP rank";
/// GLM-OCR writes no reasoning block.
pub const REASONING: bool = false;

/// Upstream: `hip_native.zig:26  pub fn refusal`.
#[must_use]
pub fn refusal(tp: usize, mtp_drafts: Option<u32>) -> Option<&'static str> {
    if tp != 1 {
        return Some(TP_REFUSAL);
    }
    if mtp_drafts.is_some_and(|n| n > 0) {
        return Some(MTP_REFUSAL);
    }
    None
}

/// The host-admission fields of `serve.Options` + device group.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OpenRequest {
    pub world: u32,
    pub rank: u32,
    pub grouped: bool,
    pub cache_gib: Option<f64>,
    pub fixed: bool,
    pub streams: usize,
    pub max_images: usize,
    pub image_tokens: usize,
}

impl Default for OpenRequest {
    fn default() -> OpenRequest {
        OpenRequest {
            world: 1,
            rank: 0,
            grouped: false,
            cache_gib: None,
            fixed: false,
            streams: 2,
            max_images: 1,
            image_tokens: 6144,
        }
    }
}

/// The host head of `hip_native.zig:70  pub fn open`: the admission refusals
/// before `checkpoint.open` and the checkpoint manifest status. `Engine.load`'s
/// HIP device path is not ported.
///
/// # Errors
/// The refusal wording, non-empty. The engine-load wording is never produced
/// here because no HIP runtime is opened.
pub fn open_admission(req: OpenRequest, dir: &Path) -> Result<(), String> {
    if req.world != 1 || req.rank != 0 || req.grouped {
        return Err("GLM-OCR currently runs on one HIP rank".to_string());
    }
    if cache_budget(req.cache_gib, usize::MAX, 1).is_err() {
        return Err("GLM-OCR prompt-cache budget must be finite and nonnegative".to_string());
    }
    if req.fixed && req.streams > 4 {
        return Err(
            "GLM-OCR currently admits at most four shared lanes; use --parallel 1 to 4".to_string(),
        );
    }
    if req.max_images == 0 || req.max_images > 16 || req.image_tokens == 0 {
        return Err(
            "GLM-OCR image limits need 1 to 16 images and a positive token budget".to_string(),
        );
    }
    if let Err(err) = checkpoint::Checkpoint::open(dir) {
        return Err(format!(
            "cannot read this GLM-OCR checkpoint ({})",
            err.name()
        ));
    }
    Ok(())
}

// ===== hip_vision.zig =====

/// Scratch layout and admission of `Vision.init` (`hip_vision.zig:32`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisionScratch {
    pub offsets: [usize; 11],
    pub lse: usize,
    pub counter: usize,
    pub inverse: usize,
    pub filter: usize,
    pub bytes: usize,
}

/// Upstream: `hip_vision.zig:32-56` before `DeviceBuffer.alloc`.
///
/// # Errors
/// [`Error::Invalid`] for bad rows/grid geometry or overflow,
/// [`Error::GlmOcrVisionDoesNotFit`] when the scratch exceeds `budget`.
pub fn vision_scratch(rows: usize, gw: usize, budget: usize) -> Result<VisionScratch, Error> {
    let max_grid = 16384 / 14;
    if rows == 0
        || rows > 24576
        || gw == 0
        || gw > max_grid
        || gw % 2 != 0
        || rows % (gw * 2) != 0
        || rows / gw > max_grid
    {
        return Err(Error::Invalid);
    }
    let widths = [
        1024usize, 1024, 3072, 1024, 1024, 1024, 1024, 4096, 4096, 1024, 1024,
    ];
    let mut offsets = [0usize; 11];
    let mut bytes: usize = 0;
    for (width, slot) in widths.iter().zip(offsets.iter_mut()) {
        *slot = bytes;
        let part = rows
            .checked_mul(*width)
            .and_then(|v| v.checked_mul(2))
            .ok_or(Error::Invalid)?;
        bytes = bytes.checked_add(part).ok_or(Error::Invalid)?;
    }
    let lse = bytes;
    bytes = bytes
        .checked_add(
            rows.checked_mul(16)
                .and_then(|v| v.checked_mul(4))
                .ok_or(Error::Invalid)?,
        )
        .ok_or(Error::Invalid)?;
    let counter = bytes;
    let inverse = bytes.checked_add(256).ok_or(Error::Invalid)?;
    bytes = bytes.checked_add(512).ok_or(Error::Invalid)?;
    let filter = bytes;
    let filter_bytes = 1536usize
        .checked_mul(1024)
        .and_then(|v| v.checked_mul(4))
        .and_then(|v| v.checked_mul(2))
        .ok_or(Error::Invalid)?;
    bytes = bytes.checked_add(filter_bytes).ok_or(Error::Invalid)?;
    if budget < bytes {
        return Err(Error::GlmOcrVisionDoesNotFit);
    }
    Ok(VisionScratch {
        offsets,
        lse,
        counter,
        inverse,
        filter,
        bytes,
    })
}
