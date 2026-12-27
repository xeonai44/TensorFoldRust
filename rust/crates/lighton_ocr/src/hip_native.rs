//! LightOnOCR-3-1B native HIP admission and memory plan.
//!
//! Host subset of `zig/src/families/lighton_ocr/backend/hip/native.zig`
//! (356 lines): public constants and refusals (the `Vision`/`Options` aliases
//! stay with the device/serve gaps), `Limits`/`ImageShare`, backend host
//! constants (`max_window`, `round_rows`, `prompt_rows`), `fixed_bytes`,
//! `slot_bytes`, `Plan` (`init`/`total`/`fit`), `Pool`, `Admission` and its
//! upstream display format, `cache_bytes`, and all five host tests from
//! `native.zig`. `open`/`load`/`follow`, device pools/weight upload and the
//! native graph entry stay device/runtime gaps.

use crate::config::Config;
use crate::hip_text;
use crate::hip_tower;

pub const MODEL_TYPE: &str = "mistral3";
pub const ALSO_MODEL_TYPES: &[&str] = &["lighton_ocr"];
pub const FORMATS: &[&str] = &["bf16"];
pub const DEFAULT_CONTEXT: i64 = 8192;
/// The 1B template has no thinking switch and its replies carry no reasoning
/// block: all text is answer content.
pub const REASONING: bool = false;
pub const SLIDE_REFUSAL: &str = "--slide: LightOnOCR does not learn on HIP";
pub const CONFIDENCE_REFUSAL: &str =
    "--mtp-confidence: LightOnOCR has no MTP head; it verifies copies from the shared lane core";
/// Upstream: `backend.zig:19  pub const max_window`.
pub const MAX_WINDOW: usize = 16;
/// Upstream: `backend.zig:20  pub const round_rows`.
pub const ROUND_ROWS: usize = 128;
/// Upstream: `backend.zig:21  pub const prompt_rows`.
pub const PROMPT_ROWS: usize = 128;
/// Upstream: `serve/draw.zig:9  pub const max_candidates`.
pub const MAX_CANDIDATES: usize = 512;
pub const PREFILL_STEP: u32 = PROMPT_ROWS as u32;

/// The image share policy (`engine_api.ImageShare` / `engine_vision.zig:27`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ImageShare {
    #[default]
    Request,
    Fixed,
}

/// Image limits (`vision.zig:10  pub const Limits`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub image_tokens: u32,
    pub max_images: u32,
    pub image_share: ImageShare,
}

impl Limits {
    /// Upstream: `vision.zig:15  pub fn check`.
    ///
    /// # Errors
    /// [`Error::BadImageLimits`] when image tokens/images are zero or past
    /// the context or 64 images.
    pub fn check(self, context: usize) -> Result<(), Error> {
        if self.image_tokens == 0
            || self.image_tokens as usize > context
            || self.max_images == 0
            || self.max_images > 64
        {
            return Err(Error::BadImageLimits);
        }
        Ok(())
    }
}

/// Why a plan, fit or cache budget was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    PastContext,
    BadImageLimits,
    BadCacheBudget,
    ParallelPastRows,
    ParallelPastMemory,
    NoStreamFits,
    Overflow,
    Text(hip_text::Error),
    Tower(hip_tower::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::PastContext => "PastContext",
            Error::BadImageLimits => "BadImageLimits",
            Error::BadCacheBudget => "BadCacheBudget",
            Error::ParallelPastRows => "ParallelPastRows",
            Error::ParallelPastMemory => "ParallelPastMemory",
            Error::NoStreamFits => "NoStreamFits",
            Error::Overflow => "Overflow",
            Error::Text(e) => {
                return std::fmt::Display::fmt(e, f);
            }
            Error::Tower(e) => {
                return std::fmt::Display::fmt(e, f);
            }
        })
    }
}

impl std::error::Error for Error {}

impl From<hip_text::Error> for Error {
    fn from(e: hip_text::Error) -> Self {
        Error::Text(e)
    }
}

impl From<hip_tower::Error> for Error {
    fn from(e: hip_tower::Error) -> Self {
        Error::Tower(e)
    }
}

/// A rank above 0 / non-single-rank refusal (`native.zig:31  pub fn refusal`).
#[must_use]
pub fn refusal(tp: usize) -> Option<&'static str> {
    if tp != 1 {
        Some("LightOnOCR on HIP currently needs --tp 1")
    } else {
        None
    }
}

/// Upstream: `serve/draw.zig:61  Drawer.deviceBytes`.
#[must_use]
pub fn drawer_device_bytes(rows: usize) -> usize {
    rows * (8 + MAX_CANDIDATES * 6)
}

/// Upstream: `backend.zig:56  fn sampleScratch`.
#[must_use]
pub fn sample_scratch(c: &Config) -> usize {
    ROUND_ROWS * (c.vocab as usize).div_ceil(1024) * 8 + 512
}

/// Upstream: `backend.zig:60  pub fn fixedBytes`.
#[must_use]
pub fn fixed_bytes(c: &Config) -> usize {
    drawer_device_bytes(ROUND_ROWS) + sample_scratch(c)
}

/// Upstream: `backend.zig:64  pub fn slotBytes`.
#[must_use]
pub fn slot_bytes(c: &Config, limits: Option<Limits>) -> usize {
    c.vocab as usize * 2
        + limits.map_or(0, |v| v.image_tokens as usize * c.hidden as usize * 2)
}

fn checked_add(a: usize, b: usize) -> Result<usize, Error> {
    a.checked_add(b).ok_or(Error::Overflow)
}

fn checked_mul(a: usize, b: usize) -> Result<usize, Error> {
    a.checked_mul(b).ok_or(Error::Overflow)
}

/// Pure memory plan: raw BF16 offsets double into an FP32 arena, preserving
/// every checkpoint value exactly (`native.zig:72  pub const Plan`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub weight_bytes: usize,
    pub fixed_bytes: usize,
    pub stream_bytes: usize,
    pub capacity: usize,
}

impl Plan {
    /// Upstream: `native.zig:78  pub fn init`.
    ///
    /// # Errors
    /// [`Error::PastContext`], [`Error::BadImageLimits`], or a text/tower
    /// shape refusal; arithmetic overflow maps to [`Error::Overflow`].
    pub fn init(
        c: Config,
        raw_bytes: usize,
        window: usize,
        limits: Option<Limits>,
    ) -> Result<Plan, Error> {
        if window == 0 || window > c.context as usize {
            return Err(Error::PastContext);
        }
        if let Some(v) = limits {
            v.check(window)?;
        }
        let capacity = checked_add(window, MAX_WINDOW)?;
        let mut fixed = checked_add(hip_text::scratch_bytes(&c, capacity)?, fixed_bytes(&c))?;
        if limits.is_some() {
            fixed = checked_add(fixed, hip_tower::scratch_bytes(&c)?)?;
        }
        Ok(Plan {
            weight_bytes: checked_mul(raw_bytes, 2)?,
            fixed_bytes: fixed,
            stream_bytes: checked_add(
                hip_text::stream_bytes(&c, capacity)?,
                slot_bytes(&c, limits),
            )?,
            capacity,
        })
    }

    /// Upstream: `native.zig:92  pub fn total`.
    ///
    /// # Errors
    /// [`Error::Overflow`] on overflow.
    pub fn total(self, streams: usize) -> Result<usize, Error> {
        checked_add(
            checked_add(self.weight_bytes, self.fixed_bytes)?,
            checked_mul(streams, self.stream_bytes)?,
        )
    }

    /// Upstream: `native.zig:96  pub fn fit`.
    ///
    /// # Errors
    /// [`Error::ParallelPastRows`], [`Error::NoStreamFits`] or
    /// [`Error::ParallelPastMemory`].
    pub fn fit(self, room: usize, asked: usize, fixed: bool) -> Result<usize, Error> {
        if fixed && asked > ROUND_ROWS {
            return Err(Error::ParallelPastRows);
        }
        let base = checked_add(self.weight_bytes, self.fixed_bytes)?;
        if room <= base || self.stream_bytes == 0 {
            return Err(Error::NoStreamFits);
        }
        let count = asked
            .clamp(1, ROUND_ROWS)
            .min((room - base) / self.stream_bytes);
        if count == 0 {
            return Err(Error::NoStreamFits);
        }
        if fixed && count < asked {
            return Err(Error::ParallelPastMemory);
        }
        Ok(count)
    }
}

/// The device memory pool figures the admission message prints.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pool {
    pub free: u64,
    pub total: u64,
    pub reserve: u64,
    pub limit: Option<u64>,
    pub unified: bool,
}

/// The measured pool and full proposed allocation, retained even when
/// admission refuses before allocation (`native.zig:108  const Admission`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Admission {
    pub device: i32,
    pub pool: Pool,
    pub held: u64,
    pub room: usize,
    pub plan: Plan,
    pub window: usize,
    pub streams: usize,
    pub fixed: bool,
}

impl std::fmt::Display for Admission {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let minimum = self.plan.total(1).unwrap_or(usize::MAX);
        let requested = self
            .plan
            .total(self.streams.max(1))
            .unwrap_or(usize::MAX);
        let limit = match self.pool.limit {
            Some(v) => v.to_string(),
            None => "null".to_owned(),
        };
        write!(
            f,
            "HIP device {} admission: free={} total={} reserve={} limit={} held={} room={} bytes; \
weights={} scratch={} per_stream={} minimum={} requested={} bytes; \
window={} physical={} streams={} fixed={} unified={}",
            self.device,
            self.pool.free,
            self.pool.total,
            self.pool.reserve,
            limit,
            self.held,
            self.room,
            self.plan.weight_bytes,
            self.plan.fixed_bytes,
            self.plan.stream_bytes,
            minimum,
            requested,
            self.window,
            self.plan.capacity,
            self.streams,
            self.fixed,
            self.pool.unified
        )
    }
}

/// Upstream: `native.zig:267  fn cacheBytes`.
///
/// # Errors
/// [`Error::BadCacheBudget`] for a non-finite, negative or out-of-range
/// requested GiB value.
pub fn cache_bytes(requested: Option<f64>, slots: u32) -> Result<usize, Error> {
    let value = requested.unwrap_or(2.0);
    if !value.is_finite()
        || value < 0.0
        || value * (1u64 << 30) as f64 >= usize::MAX as f64
    {
        return Err(Error::BadCacheBudget);
    }
    if slots == 0 {
        return Ok(0);
    }
    Ok((value * (1u64 << 30) as f64) as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = include_str!("../fixtures/config.json");

    fn sample() -> Config {
        Config::parse(SAMPLE.as_bytes()).unwrap()
    }

    /// Mirrors `native.zig:292` test "LightOnOCR HIP stream admission never
    /// silently lowers a fixed parallel count".
    #[test]
    fn stream_admission_never_lowers_fixed_parallel_count() {
        let plan = Plan {
            weight_bytes: 100,
            fixed_bytes: 20,
            stream_bytes: 40,
            capacity: 100,
        };
        assert_eq!(Ok(2), plan.fit(200, 8, false));
        assert_eq!(Ok(200), plan.total(2));
        assert_eq!(Err(Error::ParallelPastMemory), plan.fit(200, 8, true));
        assert_eq!(Err(Error::NoStreamFits), plan.fit(159, 1, false));
        assert_eq!(
            Err(Error::ParallelPastRows),
            plan.fit(10000, ROUND_ROWS + 1, true)
        );
    }

    /// Mirrors `native.zig:301` test "LightOnOCR HIP cache limits reject
    /// nonfinite sizes".
    #[test]
    fn cache_limits_reject_nonfinite_sizes() {
        assert_eq!(Ok(0), cache_bytes(Some(0.0), 8));
        assert_eq!(Ok(0), cache_bytes(Some(2.0), 0));
        assert_eq!(Err(Error::BadCacheBudget), cache_bytes(Some(f64::NAN), 8));
        assert_eq!(Err(Error::BadCacheBudget), cache_bytes(Some(-1.0), 8));
    }

    /// Mirrors `native.zig:308` test "LightOnOCR HIP memory plan includes
    /// widened weights and physical verify slack".
    #[test]
    fn memory_plan_includes_widened_weights_and_verify_slack() {
        let c = sample();
        let limits = Some(Limits {
            image_tokens: 4096,
            max_images: 4,
            image_share: ImageShare::Request,
        });
        let plan = Plan::init(c, 2011295744, 8192, limits).unwrap();
        assert_eq!(4022591488, plan.weight_bytes);
        assert_eq!(8208, plan.capacity);
        assert_eq!(
            28 * 2 * 8208 * 1024 * 2 + 151936 * 2 + 4096 * 1024 * 2,
            plan.stream_bytes
        );
        let room = plan.total(4).unwrap();
        assert_eq!(Ok(4), plan.fit(room, 8, false));
        assert_eq!(Ok(3), plan.fit(room - 1, 8, false));
        assert_eq!(Err(Error::ParallelPastMemory), plan.fit(room - 1, 4, true));
        assert_eq!(
            Err(Error::PastContext),
            Plan::init(c, 2011295744, 16385, None)
        );
    }

    /// Mirrors `native.zig:321` test "LightOnOCR HIP admission explains
    /// measured pool and complete requested allocation".
    #[test]
    fn admission_explains_pool_and_requested_allocation() {
        let d = Admission {
            device: 0,
            pool: Pool {
                free: 180,
                total: 1000,
                reserve: 20,
                limit: Some(150),
                unified: false,
            },
            held: 10,
            room: 140,
            plan: Plan {
                weight_bytes: 100,
                fixed_bytes: 20,
                stream_bytes: 40,
                capacity: 116,
            },
            window: 100,
            streams: 2,
            fixed: true,
        };
        let message = format!("{d}");
        assert_eq!(
            "HIP device 0 admission: free=180 total=1000 reserve=20 limit=150 held=10 room=140 bytes; weights=100 scratch=20 per_stream=40 minimum=160 requested=200 bytes; window=100 physical=116 streams=2 fixed=true unified=false",
            message
        );
        assert_eq!(Err(Error::NoStreamFits), d.plan.fit(d.room, d.streams, d.fixed));
    }

    /// Mirrors `native.zig:340` test "LightOnOCR HIP receipt server plan fits
    /// an idle 30 GiB card".
    #[test]
    fn receipt_server_plan_fits_idle_30gib_card() {
        let c = sample();
        let limits = Some(Limits {
            image_tokens: 4096,
            max_images: 4,
            image_share: ImageShare::Request,
        });
        let plan = Plan::init(c, 2011295744, 4096, limits).unwrap();
        assert!(plan.total(2).unwrap() < 6 << 30);
        assert_eq!(Ok(2), plan.fit(29 << 30, 2, true));
    }

    /// Port-added: single-rank refusal only names non-TP1 opens, and the
    /// limits check mirrors the four upstream refusal boundaries.
    #[test]
    fn refusal_and_limit_boundaries() {
        assert_eq!(None, refusal(1));
        assert!(refusal(2).unwrap().contains("--tp 1"));
        let ok = Limits {
            image_tokens: 4096,
            max_images: 4,
            image_share: ImageShare::Request,
        };
        assert_eq!(Ok(()), ok.check(8192));
        for bad in [
            Limits { image_tokens: 0, ..ok },
            Limits { image_tokens: 8193, ..ok },
            Limits { max_images: 0, ..ok },
            Limits { max_images: 65, ..ok },
        ] {
            assert_eq!(Err(Error::BadImageLimits), bad.check(8192));
        }
    }

    /// Port-added: default cache budget, upper-bound refusal, and the
    /// Admission display's null-limit / fixed=false branches.
    #[test]
    fn cache_default_upper_bound_and_null_limit_display() {
        assert_eq!(Ok(2usize << 30), cache_bytes(None, 8));
        assert_eq!(Err(Error::BadCacheBudget), cache_bytes(Some(f64::INFINITY), 8));
        assert_eq!(
            Err(Error::BadCacheBudget),
            cache_bytes(Some(usize::MAX as f64 / (1u64 << 30) as f64), 8)
        );
        let d = Admission {
            device: 1,
            pool: Pool { free: 1, total: 2, reserve: 0, limit: None, unified: true },
            held: 0,
            room: 10,
            plan: Plan { weight_bytes: 4, fixed_bytes: 2, stream_bytes: 2, capacity: 16 },
            window: 4,
            streams: 0,
            fixed: false,
        };
        let text = format!("{d}");
        assert!(text.contains("limit=null"), "{text}");
        assert!(text.contains("fixed=false unified=true"), "{text}");
        assert!(text.contains("requested=8 bytes"), "{text}");
    }
}
