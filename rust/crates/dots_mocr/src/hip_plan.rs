//! The persistent serving allocation plan, fitted inside the HIP admission pool before
//! weight upload, plus the pure byte formulas the HIP text/vision graph budgets use.
//!
//! Port of `zig/src/families/dots_mocr/hip_plan.zig` (133 lines), the pure
//! `Cache.bytes`/`scratchBytes` of `hip_text.zig` (137 lines, lines 13-16 and 119-124)
//! and `scratchBytes`/`patchBytes` of `hip_vision.zig` (86 lines, line 80) and
//! `hip_graph.zig` (lines 11-18).

use crate::config::Config;

pub const PROMPT_ROWS: usize = 256;
pub const MAX_WINDOW: usize = 8;
const GIB: usize = 1 << 30;
const MAX_PATCHES: usize = 57600;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanError {
    DotsContext,
    DotsImageBudget,
    BadCacheBudget,
    DotsVisionBudget,
    DotsStreamsDoNotFit,
    DotsMemoryBudget,
    Overflow,
}

impl std::fmt::Display for PlanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for PlanError {}

fn mul(a: usize, b: usize) -> Result<usize, PlanError> {
    a.checked_mul(b).ok_or(PlanError::Overflow)
}

fn add(a: usize, b: usize) -> Result<usize, PlanError> {
    a.checked_add(b).ok_or(PlanError::Overflow)
}

/// Bytes one stream's BF16 dense KV cache holds at `total` positions.
/// Upstream: `hip_text.zig:13  Cache.bytes`.
pub fn text_cache_bytes(c: &Config, total: usize) -> Result<usize, PlanError> {
    if total == 0 || total > c.context as usize {
        return Err(PlanError::DotsContext);
    }
    mul(
        total,
        c.layers as usize * 2 * c.kv_width() as usize * 2,
    )
}

/// Text scratch at `rows` rows and whether all rows' logits are kept.
/// Upstream: `hip_text.zig:119  pub fn scratchBytes`.
pub fn text_scratch_bytes(c: &Config, rows: usize, all_logits: bool) -> Result<usize, PlanError> {
    if rows == 0 || rows > c.context as usize {
        return Err(PlanError::DotsContext);
    }
    let hidden = mul(rows, c.hidden as usize)?;
    let ff = mul(rows, c.intermediate as usize)?;
    let up_to = mul(12, hidden)?;
    let up_to = add(up_to, mul(mul(2, hidden)?, 2)?)?;
    let up_to = add(up_to, mul(mul(2, ff)?, 2)?)?;
    let up_to = add(
        up_to,
        mul(if all_logits { rows } else { 1 }, mul(c.vocab as usize, 2)?)?,
    )?;
    add(up_to, 32 * 256)
}

/// Vision patch-transpose scratch: patches and projected rows.
/// Upstream: `hip_graph.zig:11  pub fn patchBytes`.
pub fn patch_bytes(c: &Config, rows: usize) -> Result<usize, PlanError> {
    if rows == 0 || rows > MAX_PATCHES {
        return Err(PlanError::DotsImageBudget);
    }
    let patch = mul(3 * c.vision.patch as usize, c.vision.patch as usize)?;
    let x = mul(rows, mul(patch, 2)?)?;
    let y = mul(rows, mul(c.vision.hidden as usize, 2)?)?;
    add(add(x, mul(3, y)?)?, 4 * 256)
}

/// Vision scratch at `rows` patch rows.
/// Upstream: `hip_vision.zig:80  pub fn scratchBytes`.
pub fn vision_scratch_bytes(c: &Config, rows: usize) -> Result<usize, PlanError> {
    patch_bytes(c, rows)?;
    let n = mul(rows, c.vision.hidden as usize)?;
    let ff = mul(rows, c.vision.intermediate as usize)?;
    let up_to = mul(mul(2 + 8, n)?, 2)?;
    let up_to = add(up_to, mul(mul(2, n)?, 4)?)?;
    let up_to = add(up_to, mul(mul(2, ff)?, 2)?)?;
    add(up_to, 32 * 256)
}

/// Upstream: `hip_plan.zig:11  pub const Options`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Options {
    pub window: usize,
    pub streams: usize,
    pub fixed: bool,
    pub image_tokens: usize,
    pub cache_gib: Option<f64>,
    /// The shared drawer reports its allocation size; the family does not duplicate that
    /// layout here.
    pub sampler_bytes: usize,
    pub sampler_host_bytes: usize,
    pub unified: bool,
}

impl Options {
    #[must_use]
    pub fn new(window: usize, streams: usize) -> Options {
        Options {
            window,
            streams,
            fixed: false,
            image_tokens: 0,
            cache_gib: None,
            sampler_bytes: 0,
            sampler_host_bytes: 0,
            unified: false,
        }
    }
}

/// Upstream: `hip_plan.zig:24  pub const Plan`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub window: usize,
    pub streams: usize,
    pub rows: usize,
    pub prompt_rows: usize,
    pub image_rows: usize,
    pub image_tokens: usize,
    pub scratch_bytes: usize,
    pub pixels_bytes: usize,
    pub positions_bytes: usize,
    pub ids_bytes: usize,
    pub lane_bytes: usize,
    pub feature_bytes: usize,
    pub cache_bytes: usize,
    pub fixed_bytes: usize,
    pub pinned_bytes: usize,
    pub planned_bytes: usize,
}

fn cache_bytes(requested: Option<f64>) -> Result<Option<usize>, PlanError> {
    let Some(value) = requested else {
        return Ok(None);
    };
    if !value.is_finite()
        || value < 0.0
        || value * GIB as f64 >= usize::MAX as f64
    {
        return Err(PlanError::BadCacheBudget);
    }
    Ok(Some((value * GIB as f64) as usize))
}

/// Upstream: `hip_plan.zig:52  pub fn make`.
pub fn make(
    c: &Config,
    room: usize,
    weight_bytes: usize,
    o: Options,
) -> Result<Plan, PlanError> {
    if o.window == 0 || o.window > c.context as usize {
        return Err(PlanError::DotsContext);
    }
    if o.streams == 0 {
        return Err(PlanError::DotsStreamsDoNotFit);
    }
    if o.image_tokens > c.context as usize {
        return Err(PlanError::DotsVisionBudget);
    }
    let chunk = o.window.min(PROMPT_ROWS);
    let width = o.window.min(MAX_WINDOW);
    let image_rows = mul(o.image_tokens.min(14400), 4)?;
    let scratch = text_scratch_bytes(c, chunk, false)?
        .max(text_scratch_bytes(c, width, true)?);
    let arena = if image_rows > 0 {
        scratch.max(vision_scratch_bytes(c, image_rows)?)
    } else {
        scratch
    };
    let pixels = mul(
        image_rows,
        mul(3 * c.vision.patch as usize, c.vision.patch as usize)
            .and_then(|x| mul(x, 4))?,
    )?;
    let positions = (chunk * 4).max(mul(image_rows, 8)?);
    let ids = chunk * 4;
    let features = mul(o.image_tokens, mul(c.hidden as usize, 2)?)?;
    let lane = add(
        text_cache_bytes(c, o.window)?,
        add(features, mul(c.vocab as usize, 2)?)?,
    )?;
    let mut fixed = add(weight_bytes, arena)?;
    for bytes in [pixels, positions, ids, o.sampler_bytes] {
        fixed = add(fixed, bytes)?;
    }
    let mut pinned = 0usize;
    for bytes in [pixels, positions, ids, o.sampler_host_bytes] {
        pinned = add(pinned, bytes)?;
    }
    if o.unified {
        fixed = add(fixed, pinned)?;
    }
    if fixed > room || lane > room - fixed {
        return Err(PlanError::DotsMemoryBudget);
    }
    let cache = match cache_bytes(o.cache_gib)? {
        Some(c) => c,
        None => (2 * GIB).min((room - fixed - lane) / 4),
    };
    if cache > room - fixed - lane {
        return Err(PlanError::DotsMemoryBudget);
    }
    let fits = (room - fixed - cache) / lane;
    let streams = o.streams.min(fits);
    if o.fixed && streams < o.streams {
        return Err(PlanError::DotsStreamsDoNotFit);
    }
    let rows = mul(streams, width)?;
    if rows > u32::MAX as usize {
        return Err(PlanError::DotsStreamsDoNotFit);
    }
    let total = add(add(fixed, cache)?, mul(streams, lane)?)?;
    Ok(Plan {
        window: o.window,
        streams,
        rows,
        prompt_rows: chunk,
        image_rows,
        image_tokens: o.image_tokens,
        scratch_bytes: arena,
        pixels_bytes: pixels,
        positions_bytes: positions,
        ids_bytes: ids,
        lane_bytes: lane,
        feature_bytes: features,
        cache_bytes: cache,
        fixed_bytes: fixed,
        pinned_bytes: pinned,
        planned_bytes: total,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{Config, GENERATION, SAMPLE};

    fn config() -> Config {
        Config::parse(SAMPLE, GENERATION).unwrap()
    }

    /// Mirrors hip_text.zig:127 "dots HIP graph: text cache and scratch reject out of
    /// context requests".
    #[test]
    fn text_cache_and_scratch_bytes_and_context_bounds() {
        let c = config();
        assert_eq!(text_cache_bytes(&c, c.context as usize).unwrap(), 3_758_096_384);
        assert_eq!(text_cache_bytes(&c, 0), Err(PlanError::DotsContext));
        assert_eq!(
            text_scratch_bytes(&c, c.context as usize + 1, false),
            Err(PlanError::DotsContext)
        );
    }

    /// Mirrors hip_plan.zig:80 "dots HIP plan: explicit lanes refuse while automatic
    /// lanes fit the same checked budget".
    #[test]
    fn explicit_lanes_refuse_while_automatic_lanes_fit() {
        let c = config();
        let mut options = Options::new(32768, 2);
        options.fixed = true;
        options.image_tokens = 14400;
        options.cache_gib = Some(0.0);
        let full = make(&c, 24 * GIB, 6_078_358_528, options).unwrap();
        let almost = full.fixed_bytes + 2 * full.lane_bytes - 1;
        assert_eq!(
            make(&c, almost, 6_078_358_528, options).unwrap_err(),
            PlanError::DotsStreamsDoNotFit
        );
        let mut auto = options;
        auto.fixed = false;
        let reduced = make(&c, almost, 6_078_358_528, auto).unwrap();
        assert_eq!(reduced.streams, 1);
        assert!(reduced.planned_bytes <= almost);
        assert_eq!(
            make(&c, full.fixed_bytes + full.lane_bytes - 1, 6_078_358_528, auto).unwrap_err(),
            PlanError::DotsMemoryBudget
        );
        assert_eq!(full.image_rows, 57600);
        assert_eq!(full.ids_bytes, 1024);
        assert_eq!(full.positions_bytes, 460800);
        assert_eq!(full.pixels_bytes, 135_475_200);
    }

    /// Mirrors hip_plan.zig:99 "dots HIP plan: cache and image budgets cannot bypass
    /// context or memory limits".
    #[test]
    fn cache_and_image_budgets_cannot_bypass_limits() {
        let c = config();
        let mut o = Options::new(32768, 2);
        o.cache_gib = Some(0.0);
        for g in [-1.0, f64::NAN, f64::INFINITY, 18_446_744_073_709_551_616.0] {
            o.cache_gib = Some(g);
            assert_eq!(
                make(&c, 24 * GIB, 6_078_358_528, o).unwrap_err(),
                PlanError::BadCacheBudget
            );
        }
        o.cache_gib = Some(24.0);
        assert_eq!(
            make(&c, 24 * GIB, 6_078_358_528, o).unwrap_err(),
            PlanError::DotsMemoryBudget
        );
        o.cache_gib = None;
        let default = make(&c, 24 * GIB, 6_078_358_528, o).unwrap();
        assert!(default.cache_bytes > 0 && default.cache_bytes <= 2 * GIB);
        assert!(default.planned_bytes <= 24 * GIB);
        assert_eq!(default.pixels_bytes, 0);
        assert_eq!(default.positions_bytes, 1024);
        o.image_tokens = c.context as usize + 1;
        assert_eq!(
            make(&c, 24 * GIB, 6_078_358_528, o).unwrap_err(),
            PlanError::DotsVisionBudget
        );
        o.image_tokens = 0;
        o.window = c.context as usize + 1;
        assert_eq!(
            make(&c, 24 * GIB, 6_078_358_528, o).unwrap_err(),
            PlanError::DotsContext
        );
    }

    /// Mirrors hip_plan.zig:122 "dots HIP plan: unified admission counts pinned staging
    /// and rejects overflow".
    #[test]
    fn unified_admission_counts_pinned_staging_and_rejects_overflow() {
        let c = config();
        let mut o = Options::new(32768, 1);
        o.fixed = true;
        o.image_tokens = 14400;
        o.cache_gib = Some(0.0);
        o.sampler_host_bytes = 1234;
        let discrete = make(&c, 24 * GIB, 6_078_358_528, o).unwrap();
        o.unified = true;
        let unified = make(&c, 24 * GIB, 6_078_358_528, o).unwrap();
        assert_eq!(
            discrete.planned_bytes + discrete.pinned_bytes,
            unified.planned_bytes
        );
        assert_eq!(
            make(&c, unified.planned_bytes - 1, 6_078_358_528, o).unwrap_err(),
            PlanError::DotsMemoryBudget
        );
        o.sampler_host_bytes = usize::MAX;
        assert_eq!(
            make(&c, 24 * GIB, 6_078_358_528, o).unwrap_err(),
            PlanError::Overflow
        );
    }
}
