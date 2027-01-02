//! Startup reserves every target slot and the shared prompt slabs before
//! selecting a frame width.
//!
//! Port of the host memory policy of
//! `zig/src/families/qwen27/prompt_memory.zig` (194 lines): `margin`,
//! `least_rows`, `buffers`, `frameBytes` (in `gpu_frame_layout.rs`),
//! `tapRowBytes`, `runnerBytes`/`runnerBytesTaps`, `Fit` (`cost`/`choose`/
//! `streams`/`warning`), the `Warning` record, `workingSet`, `room`,
//! `wiredRaise`, `Advice` and `advice`.

use crate::attention_memory::{Layout, Limits};
use crate::attention_plan::{self as planning, Geometry};
use crate::config::Config;
use crate::gdn_contract::{self, Shape};
use crate::gdn_plan::Budget;
use crate::gpu_frame_layout::frame_bytes;

/// What a working set keeps free beside the model: an eighth, 1 GiB on the
/// smallest Macs and 8 GiB from 64 GiB.
///
/// Upstream: `prompt_memory.zig:9  pub fn margin`.
#[must_use]
pub fn margin(set: usize) -> usize {
    (set / 8).clamp(1 << 30, 8 << 30)
}

/// The narrowest prompt frame startup steps down to before it refuses.
///
/// Upstream: `prompt_memory.zig:14  pub const least_rows`.
pub const LEAST_ROWS: u32 = 128;
/// RAM a suggested wired limit leaves outside the GPU for macOS and other
/// processes.
const FLOOR: usize = 4 << 30;

/// Upstream: `prompt_memory.zig:18  pub fn buffers`.
#[must_use]
pub fn buffers(sizes: &[usize]) -> usize {
    sizes
        .iter()
        .map(|&size| align_up(size.max(16), 16384))
        .sum()
}

fn align_up(v: usize, to: usize) -> usize {
    v.div_ceil(to) * to
}

/// A prompt row's tap bytes: `planes` raw planes, plus a fusing drafter's
/// row-major copy, fc rows and fused row.
///
/// Upstream: `prompt_memory.zig:28  pub fn tapRowBytes`.
#[must_use]
pub fn tap_row_bytes(hidden: usize, planes: usize, fused: bool) -> usize {
    (planes + if fused { planes + 2 } else { 0 }) * hidden * 2
}

/// Why a working-set cap, runner fit or wire raise refused (upstream's
/// `error` set over `prompt_memory.zig` and its GDN/attention dependencies).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadWorkingSetCap,
    TooManyStreams,
    TargetAttentionShape,
    UnsupportedGdnShape,
    BadGdnPool,
    Overflow,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadWorkingSetCap => "BadWorkingSetCap",
            Error::TooManyStreams => "TooManyStreams",
            Error::TargetAttentionShape => "TargetAttentionShape",
            Error::UnsupportedGdnShape => "UnsupportedGdnShape",
            Error::BadGdnPool => "BadGdnPool",
            Error::Overflow => "Overflow",
        })
    }
}

impl std::error::Error for Error {}

/// A development cap can only reduce the device's reported working set.
///
/// Upstream: `prompt_memory.zig:149  pub fn workingSet`.
///
/// # Errors
/// [`Error::BadWorkingSetCap`] for a non-numeric, zero or overflowing cap.
pub fn working_set(real: usize, text: Option<&str>) -> Result<usize, Error> {
    let Some(text) = text else {
        return Ok(real);
    };
    let cap: usize = text.parse().map_err(|_| Error::BadWorkingSetCap)?;
    if cap == 0 {
        return Err(Error::BadWorkingSetCap);
    }
    Ok(real.min(cap))
}

/// The same margin guards startup, cache growth and the first use of a later
/// slot.
///
/// Upstream: `prompt_memory.zig:157  pub fn room`.
///
/// # Errors
/// [`Error::BadWorkingSetCap`] for an invalid cap.
pub fn room(real: usize, used: usize, cap: Option<&str>) -> Result<usize, Error> {
    let set = working_set(real, cap)?;
    Ok(set.saturating_sub(used).saturating_sub(margin(set)))
}

/// The `iogpu.wired_limit_mb` that fits `need` beside `used` and the margin
/// while leaving the floor; None if RAM cannot.
///
/// Upstream: `prompt_memory.zig:163  pub fn wiredRaise`.
#[must_use]
pub fn wired_raise(used: usize, need: usize, ram: usize) -> Option<usize> {
    let total = used
        .saturating_add(need)
        .saturating_add(margin(ram.saturating_sub(FLOOR)));
    let mb = total.div_ceil(1 << 20);
    if mb.saturating_mul(1 << 20) <= ram.saturating_sub(FLOOR) {
        Some(mb)
    } else {
        None
    }
}

/// The tail of a startup refusal: the one change that fits a stream beside
/// the weights and the margin.
///
/// Upstream: `prompt_memory.zig:170  pub const Advice`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Advice {
    Lower,
    Raise { set: usize, mb: usize },
    NoRaise(Option<usize>),
}

impl std::fmt::Display for Advice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Advice::Lower => f.write_str(": lower --parallel or --context"),
            Advice::Raise { set, mb } => write!(
                f,
                ": Metal lets this Mac use {:.1} GiB; sudo sysctl iogpu.wired_limit_mb={mb} raises that limit enough for one stream at this context until reboot (or lower --context)",
                gibs(*set)
            ),
            Advice::NoRaise(Some(bytes)) => write!(
                f,
                ": no wired-limit raise fits one stream and leaves {} GiB of this Mac's {:.1} GiB of RAM to the system: lower --context",
                FLOOR >> 30,
                gibs(*bytes)
            ),
            Advice::NoRaise(None) => {
                f.write_str(": no wired-limit raise is known to fit one stream: lower --context")
            }
        }
    }
}

/// What a refusal should advise for one stream, from the set and margin the
/// startup room counted.
///
/// Upstream: `prompt_memory.zig:185  pub fn advice`.
#[must_use]
pub fn advice(
    real: usize,
    used: usize,
    cap: Option<&str>,
    one: usize,
    ram: Option<usize>,
) -> Advice {
    let Ok(set) = working_set(real, cap) else {
        return Advice::Lower;
    };
    if set != real || one <= set.saturating_sub(used).saturating_sub(margin(set)) {
        return Advice::Lower;
    }
    if let Some(r) = ram {
        if let Some(mb) = wired_raise(used, one, r) {
            return Advice::Raise { set, mb };
        }
    }
    Advice::NoRaise(ram)
}

/// Frame bytes already belong to the model; these are the runner's future
/// bytes at its peak (upstream `prompt_memory.zig:38  runnerBytes`).
///
/// `planes` is the runner's tap-plane count; the drafter's own tap row is
/// `runner_bytes_taps`.
///
/// # Errors
/// Any refusal of the attention geometry or the GDN shape/budget.
pub fn runner_bytes(
    c: &Config,
    context: u32,
    slots: u32,
    rows: u32,
    shared: bool,
    ring: usize,
    planes: usize,
) -> Result<usize, Error> {
    runner_bytes_taps(
        c,
        context,
        slots,
        rows,
        shared,
        ring,
        tap_row_bytes(c.hidden, planes, false),
    )
}

/// `runner_bytes` with the drafter's own tap row bytes (`tap_row_bytes`)
/// (upstream `prompt_memory.zig:42  runnerBytesTaps`).
///
/// # Errors
/// Any refusal of the attention geometry or the GDN shape/budget.
pub fn runner_bytes_taps(
    c: &Config,
    context: u32,
    slots: u32,
    rows: u32,
    shared: bool,
    ring: usize,
    tap_row: usize,
) -> Result<usize, Error> {
    let mut attention: usize = 0;
    for i in 0..c.layers {
        attention += usize::from(c.kind(i) == crate::config::Kind::Attention);
    }
    let linear = c.layers - attention;
    let g = Geometry::from_config(c, shared).map_err(|_| Error::TargetAttentionShape)?;
    let limits = Limits {
        geometry: g,
        rows: rows as usize,
        streams: slots as usize,
        keys: context as usize,
        shared_prefix: shared,
    };
    let scratch = Layout::init(&limits);
    let budget = Budget::init(
        Shape::init(c.clone()).map_err(|e| match e {
            gdn_contract::Error::Overflow => Error::Overflow,
            _ => Error::UnsupportedGdnShape,
        })?,
        linear,
        slots as usize,
        rows as usize,
    )
    .map_err(|_| Error::BadGdnPool)?;
    let kv = attention
        * slots as usize
        * buffers(&[
            context as usize * c.kv_dim() * 2,
            context as usize * c.kv_dim() * 2,
        ]);
    let bindings = attention
        * buffers(&[
            (planning::GLOBAL_WORDS + planning::MAX_STREAMS * planning::STREAM_WORDS) * 4,
            planning::MAX_STREAMS * 16,
            rows as usize * 16,
        ]);
    let before = if slots > 1 {
        buffers(&[budget.state])
    } else {
        0
    };
    let taps = buffers(&[rows as usize * tap_row]);
    Ok(kv
        + bindings
        + before
        + taps
        + buffers(&scratch.sizes)
        + buffers(&budget.allocation_sizes())
        + slots as usize * (ring + (256 << 20)))
}

/// The runner's fit against the room left beside the model
/// (upstream `prompt_memory.zig:57  Fit`).
#[derive(Clone, Debug)]
pub struct Fit {
    pub config: Config,
    pub context: u32,
    pub slots: u32,
    pub shared: bool,
    pub ring: usize,
    /// The runner's tap planes: the 27B's five, or the drafter's own count.
    pub planes: usize,
    /// `tap_row_bytes` for the drafter's taps; 0: five raw planes.
    pub tap_row: usize,
    pub current_rows: u32,
    pub left: usize,
}

impl Fit {
    /// Runner plus frame-growth bytes for `rows` and `slots`
    /// (upstream `prompt_memory.zig:69  cost`).
    ///
    /// # Errors
    /// Any refusal of [`runner_bytes_taps`].
    pub fn cost(&self, rows: u32, slots: u32) -> Result<usize, Error> {
        let tap_row = if self.tap_row > 0 {
            self.tap_row
        } else {
            tap_row_bytes(self.config.hidden, self.planes, false)
        };
        let runner = runner_bytes_taps(
            &self.config,
            self.context,
            slots,
            rows,
            self.shared,
            self.ring,
            tap_row,
        )?;
        let growth = frame_bytes(&self.config, rows)
            .saturating_sub(frame_bytes(&self.config, self.current_rows));
        Ok(runner + growth)
    }

    /// The frame rows that fit: an explicit request is taken as is, else step
    /// down from `requested` (512 above it) to `LEAST_ROWS`
    /// (upstream `prompt_memory.zig:73  choose`).
    ///
    /// # Errors
    /// Any refusal of [`Fit::cost`].
    pub fn choose(&self, requested: u32, explicit: bool) -> Result<u32, Error> {
        if explicit {
            return Ok(requested);
        }
        let mut rows = if requested <= 512 || self.cost(requested, self.slots)? <= self.left {
            requested
        } else {
            512
        };
        while rows > LEAST_ROWS && self.cost(rows, self.slots)? > self.left {
            rows /= 2;
        }
        Ok(rows.max(requested.min(LEAST_ROWS)))
    }

    /// The streams (parallel slots) that fit at `rows`: step down from
    /// `slots`, or only try `slots` when `fixed`
    /// (upstream `prompt_memory.zig:80  streams`).
    ///
    /// # Errors
    /// [`Error::TooManyStreams`] when none fits, or any refusal of
    /// [`Fit::cost`].
    pub fn streams(&self, rows: u32, fixed: bool) -> Result<u32, Error> {
        let mut n = self.slots;
        while n > 0 {
            if self.cost(rows, n)? <= self.left {
                return Ok(n);
            }
            if fixed {
                break;
            }
            n -= 1;
        }
        Err(Error::TooManyStreams)
    }

    /// Advisory live-memory warning and smaller settings, priced with the
    /// startup's actual rows and drafter
    /// (upstream `prompt_memory.zig:90  warning`).
    ///
    /// # Errors
    /// Any refusal of [`Fit::cost`].
    pub fn warning(
        &self,
        rows: u32,
        slots: u32,
        window: u32,
        available: Option<usize>,
        pressure: Option<u32>,
    ) -> Result<Option<Warning>, Error> {
        let reserve = self.cost(rows, slots)?;
        if available.is_none_or(|bytes| reserve <= bytes) && pressure.unwrap_or(1) < 2 {
            return Ok(None);
        }
        let mut out = Warning {
            reserve,
            available,
            pressure,
            streams: None,
            context: None,
        };
        if let Some(bytes) = available {
            let mut fit = self.clone();
            fit.slots = slots;
            fit.left = self.left.min(bytes);
            let fitting_streams = fit.streams(rows, false).unwrap_or(0);
            if fitting_streams < slots {
                out.streams = Some(fitting_streams);
            }
            let mut lo: u32 = 0;
            let mut hi = self.context.saturating_sub(window);
            while lo < hi {
                let mid = lo + (hi - lo) / 2 + 1;
                fit.context = mid + window;
                if fit.cost(rows, slots)? <= fit.left {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            if lo < self.context.saturating_sub(window) {
                out.context = Some(lo);
            }
        }
        Ok(Some(out))
    }
}

/// A snapshot of live memory is advice only; the fixed working-set budget
/// still determines admission.
///
/// Upstream: `prompt_memory.zig:114  pub const Warning`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Warning {
    pub reserve: usize,
    pub available: Option<usize>,
    pub pressure: Option<u32>,
    pub streams: Option<u32>,
    pub context: Option<u32>,
}

impl std::fmt::Display for Warning {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "stream and scratch reservation is {:.1} GiB. macOS reports ",
            gibs(self.reserve)
        )?;
        match self.available {
            Some(bytes) => write!(f, "{:.1} GiB available", gibs(bytes))?,
            None => f.write_str("available memory is unknown")?,
        }
        match self.pressure {
            Some(p) => {
                let word = if p >= 4 {
                    "critical"
                } else if p >= 2 {
                    "warning"
                } else {
                    "normal"
                };
                write!(f, " and {word} memory pressure")?;
            }
            None => f.write_str(" and memory pressure unavailable")?,
        }
        f.write_str(". ")?;
        let Some(bytes) = self.available else {
            return f.write_str("Wait for memory pressure to ease before starting.");
        };
        if self.reserve <= bytes {
            return f.write_str(
                "The current settings fit available memory. This warning is about memory pressure.",
            );
        }
        if let Some(n) = self.streams {
            if n > 0 {
                write!(f, "An estimated --parallel {n} fits at this context. ")?;
            }
        }
        if let Some(n) = self.context {
            if n > 0 {
                write!(f, "An estimated --context {n} fits at this parallelism. ")?;
            }
            if n == 0 {
                f.write_str("Even the minimum context exceeds current available memory. ")?;
            }
        }
        f.write_str(
            "Consider a smaller --context or --parallel, or make memory available before starting.",
        )
    }
}

fn gibs(bytes: usize) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors prompt_memory.zig:32: qwen27 memory: an eight-tap fusing
    /// drafter's prompt taps cost what its planes and fusion buffers hold.
    #[test]
    fn an_eight_tap_fusing_drafters_prompt_taps_cost_planes_and_fusion_buffers() {
        assert_eq!(5 * 5120 * 2, tap_row_bytes(5120, 5, false));
        assert_eq!(18 * 4096 * 2, tap_row_bytes(4096, 8, true));
    }

    /// Port-added: the host memory policy formulas (margin, alignment,
    /// working-set cap, room, wired raise and advice).
    #[test]
    fn port_added_margin_buffers_room_wired_raise_and_advice() {
        assert_eq!(1 << 30, margin(1 << 30));
        assert_eq!(1 << 30, margin(8 << 30));
        assert_eq!(8 << 30, margin(64 << 30));
        assert_eq!(8 << 30, margin(144 << 30));
        assert_eq!(128, LEAST_ROWS);
        assert_eq!(16384, buffers(&[0]));
        assert_eq!(16384, buffers(&[16]));
        assert_eq!(32768, buffers(&[20000]));
        assert_eq!(16384 + 32768, buffers(&[1, 20000]));
        assert_eq!(Ok(64 << 30), working_set(64 << 30, None));
        assert_eq!(Ok(2 << 30), working_set(64 << 30, Some("2147483648")));
        assert_eq!(
            Err(Error::BadWorkingSetCap),
            working_set(64 << 30, Some("0"))
        );
        assert_eq!(
            Err(Error::BadWorkingSetCap),
            working_set(64 << 30, Some("abc"))
        );
        assert_eq!(
            Ok((16 << 30) - (4 << 30) - (2 << 30)),
            room(16 << 30, 4 << 30, None)
        );
        // saturating subtraction floors room at zero
        assert_eq!(Ok(6 << 30), room(16 << 30, 8 << 30, None));
        let tiny = 4 << 30;
        assert_eq!(Ok(0), room(tiny, 4 << 30, None));
        assert!(wired_raise(0, 1 << 30, 64 << 30).is_some());
        assert_eq!(None, wired_raise(64 << 30, 1 << 30, 64 << 30));
        assert_eq!(
            Advice::Lower,
            advice(16 << 30, 4 << 30, None, 1 << 30, Some(64 << 30))
        );
        let raised = advice(16 << 30, 14 << 30, None, 8 << 30, Some(64 << 30));
        assert!(matches!(raised, Advice::Raise { .. }));
        let none = advice(16 << 30, 14 << 30, None, 8 << 30, None);
        assert_eq!(Advice::NoRaise(None), none);
        let w = Warning {
            reserve: 4 << 30,
            available: Some(8 << 30),
            pressure: None,
            streams: None,
            context: None,
        };
        assert!(
            w.to_string()
                .contains("The current settings fit available memory.")
        );
    }

    fn two_attention_config() -> Config {
        let mut kinds = vec![crate::config::Kind::Linear; crate::config::MAX_LAYERS];
        kinds[1] = crate::config::Kind::Attention;
        kinds[3] = crate::config::Kind::Attention;
        Config {
            layers: 8,
            kinds,
            ..Config::default()
        }
    }

    #[test]
    fn port_added_runner_bytes_prices_attention_slabs_fit_and_taps() {
        let c = two_attention_config();
        assert_eq!(
            1_006_403_584,
            runner_bytes(&c, 4096, 1, 128, true, 0, 5).unwrap()
        );
        assert_eq!(
            1_370_064_896,
            runner_bytes(&c, 4096, 2, 128, true, 1024, 5).unwrap()
        );
        assert_eq!(
            2_360_623_104,
            runner_bytes(&c, 4096, 4, 128, false, 0, 5).unwrap()
        );
        assert_eq!(
            1_267_220_480,
            runner_bytes(&c, 2048, 1, 256, true, 0, 5).unwrap()
        );
        // runner_bytes delegates to runner_bytes_taps with the raw tap row
        assert_eq!(
            runner_bytes(&c, 4096, 2, 128, true, 1024, 5).unwrap(),
            runner_bytes_taps(
                &c,
                4096,
                2,
                128,
                true,
                1024,
                tap_row_bytes(c.hidden, 5, false)
            )
            .unwrap()
        );
        // a drafter's own tap row replaces the five-plane row and adds exactly
        // its aligned slab delta
        let raw = runner_bytes_taps(&c, 4096, 2, 128, true, 1024, 0).unwrap();
        let drafter = runner_bytes_taps(&c, 4096, 2, 128, true, 1024, 51_200).unwrap();
        assert_eq!(6_537_216, drafter - raw);
        // geometry/GDN refusals surface by name
        let mut bad_geometry = c.clone();
        bad_geometry.heads = 20;
        assert_eq!(
            Err(Error::TargetAttentionShape),
            runner_bytes(&bad_geometry, 4096, 1, 128, true, 0, 5)
        );
        let mut bad_gdn = c.clone();
        bad_gdn.k_heads = 0;
        assert_eq!(
            Err(Error::UnsupportedGdnShape),
            runner_bytes(&bad_gdn, 4096, 1, 128, true, 0, 5)
        );
        let mut all_attention = c;
        all_attention.layers = 2;
        all_attention.kinds[0] = crate::config::Kind::Attention;
        all_attention.kinds[1] = crate::config::Kind::Attention;
        assert_eq!(
            Err(Error::BadGdnPool),
            runner_bytes(&all_attention, 4096, 1, 128, true, 0, 5)
        );
    }

    #[test]
    fn port_added_fit_choose_streams_and_warning() {
        let c = two_attention_config();
        let mut fit = Fit {
            config: c,
            context: 4096,
            slots: 2,
            shared: true,
            ring: 1024,
            planes: 5,
            tap_row: 0,
            current_rows: 128,
            left: 8 << 30,
        };
        assert_eq!(1_370_064_896, fit.cost(128, 2).unwrap());
        // frame growth from 128 to 256 rows adds the wider frame's bytes plus
        // the runner's own larger slabs
        let runner_delta = runner_bytes(&fit.config, 4096, 2, 256, true, 1024, 5).unwrap()
            - runner_bytes(&fit.config, 4096, 2, 128, true, 1024, 5).unwrap();
        assert_eq!(
            fit.cost(256, 2).unwrap() - fit.cost(128, 2).unwrap(),
            runner_delta + crate::gpu_frame_layout::frame_bytes(&fit.config, 256)
                - crate::gpu_frame_layout::frame_bytes(&fit.config, 128)
        );
        assert_eq!(1_006_404_608, fit.cost(128, 1).unwrap());
        assert_eq!(512, fit.choose(512, false).unwrap());
        assert_eq!(999, fit.choose(999, true).unwrap());
        assert_eq!(2, fit.streams(128, false).unwrap());
        assert_eq!(2, fit.streams(128, true).unwrap());
        assert_eq!(Ok(None), fit.warning(128, 2, 128, Some(8 << 30), Some(1)));

        // A tighter room steps rows down to the least frame and lowers streams.
        fit.left = 1 << 30;
        assert_eq!(128, fit.choose(512, false).unwrap());
        assert_eq!(128, fit.choose(1024, false).unwrap());
        assert_eq!(1, fit.streams(128, false).unwrap());
        fit.left = 1 << 29;
        assert_eq!(Err(Error::TooManyStreams), fit.streams(128, false));
        assert_eq!(Err(Error::TooManyStreams), fit.streams(128, true));

        // A warning reports the reservation, the fitting parallel count and
        // the minimum-context refusal, and formats like upstream.
        fit.left = 1 << 30;
        let warning = fit
            .warning(128, 2, 128, Some(1 << 30), Some(2))
            .unwrap()
            .unwrap();
        assert_eq!(
            Warning {
                reserve: 1_370_064_896,
                available: Some(1 << 30),
                pressure: Some(2),
                streams: Some(1),
                context: Some(0),
            },
            warning
        );
        let text = warning.to_string();
        assert!(text.contains("1.3 GiB"));
        assert!(text.contains("macOS reports 1.0 GiB available and warning memory pressure. "));
        assert!(text.contains("An estimated --parallel 1 fits at this context. "));
        assert!(text.contains("Even the minimum context exceeds current available memory. "));
        assert!(text.contains("Consider a smaller --context or --parallel"));

        fit.left = 8 << 30;
        assert_eq!(None, fit.warning(128, 2, 128, None, None).unwrap());
        let pressure_only = fit
            .warning(128, 2, 128, Some(8 << 30), Some(4))
            .unwrap()
            .unwrap();
        assert_eq!(None, pressure_only.streams);
        assert_eq!(None, pressure_only.context);
        assert!(
            pressure_only
                .to_string()
                .contains("critical memory pressure. The current settings fit available memory.")
        );

        let unknown = fit.warning(128, 2, 128, None, Some(4)).unwrap().unwrap();
        assert_eq!(None, unknown.available);
        assert_eq!(None, unknown.streams);
        assert_eq!(None, unknown.context);
        assert!(unknown
            .to_string()
            .contains("available memory is unknown and critical memory pressure. Wait for memory pressure to ease before starting."));
    }

    /// Mirrors the bounded top-level walks of `qwen27_memory_test.zig`: the
    /// live warning readings' edge cases (`:77`), pressure-only text (`:101`),
    /// recommendation fit (`:119`), known/unavailable warning text (`:143`),
    /// override fits (`:157`), the 32 GB Mac fit and wired raise (`:240`) and
    /// every exact refusal-advice text (`:252`).
    #[test]
    fn qwen27_memory_test_exact_warning_and_refusal_advice_walks() {
        let mib = 1usize << 20;
        let g = 1usize << 30;
        let real = 22_870_000_000usize;
        let used = 11_381_000_000usize;
        let one = 4_617_000_000usize;
        let big = 10_000_000_000usize;
        assert!(one <= room(real, used, None).unwrap());
        assert!(big > room(real, used, None).unwrap());
        assert_eq!(wired_raise(used, big, 32 * g), Some(23975));
        assert_eq!(wired_raise(used, big, 16 * g), None);
        let sixty = 60 * g;
        let five = 5 * g;
        let total = sixty + five + 8 * g;
        let least = total + 4 * g;
        assert_eq!(wired_raise(sixty, five, least), Some(total / mib));
        assert_eq!(wired_raise(sixty, five, least - 1), None);
        assert_eq!(wired_raise(sixty, five, total + g), None);
        assert_eq!(
            wired_raise(sixty, five + 1, least + mib),
            Some(total / mib + 1)
        );
        let cases = [
            (
                advice(real, used, None, one, Some(32 * g)),
                ": lower --parallel or --context",
            ),
            (
                advice(real, used, None, big, Some(32 * g)),
                ": Metal lets this Mac use 21.3 GiB; sudo sysctl iogpu.wired_limit_mb=23975 raises that limit enough for one stream at this context until reboot (or lower --context)",
            ),
            (
                advice(real, used, None, big, Some(16 * g)),
                ": no wired-limit raise fits one stream and leaves 4 GiB of this Mac's 16.0 GiB of RAM to the system: lower --context",
            ),
            (
                advice(real, used, None, big, Some(26 * g)),
                ": no wired-limit raise fits one stream and leaves 4 GiB of this Mac's 26.0 GiB of RAM to the system: lower --context",
            ),
            (
                advice(real, used, Some("10737418240"), big, Some(32 * g)),
                ": lower --parallel or --context",
            ),
            (
                advice(real, used, Some("1.5"), big, Some(32 * g)),
                ": lower --parallel or --context",
            ),
            (
                advice(real, used, Some("274877906944"), big, Some(32 * g)),
                ": Metal lets this Mac use 21.3 GiB; sudo sysctl iogpu.wired_limit_mb=23975 raises that limit enough for one stream at this context until reboot (or lower --context)",
            ),
            (
                advice(real, used, None, big, None),
                ": no wired-limit raise is known to fit one stream: lower --context",
            ),
        ];
        for (a, text) in cases {
            assert_eq!(a.to_string(), text);
        }
        let warning_cases = [
            (
                Warning {
                    reserve: 8 * g,
                    available: Some(4 * g),
                    pressure: Some(1),
                    streams: Some(1),
                    context: Some(8192),
                },
                ["4.0 GiB available", "8.0 GiB"],
            ),
            (
                Warning {
                    reserve: 8 * g,
                    available: None,
                    pressure: Some(4),
                    streams: None,
                    context: None,
                },
                ["8.0 GiB", "available memory is unknown"],
            ),
            (
                Warning {
                    reserve: 8 * g,
                    available: Some(0),
                    pressure: None,
                    streams: Some(0),
                    context: Some(0),
                },
                ["8.0 GiB", "make memory available before starting"],
            ),
        ];
        for (warning, needles) in warning_cases {
            let message = warning.to_string();
            for needle in needles {
                assert!(message.contains(needle), "{message}");
            }
        }
        // :77 live startup readings warn only past available memory or pressure.
        let c = two_attention_config();
        let mut fit = Fit {
            config: c,
            context: 4096,
            slots: 2,
            shared: true,
            ring: 0,
            planes: 5,
            tap_row: 0,
            current_rows: 128,
            left: 0,
        };
        fit.left = fit.cost(128, 2).unwrap();
        let page_size = 16384usize;
        let pages = fit.left.div_ceil(page_size);
        let reclaimed =
            tensorfold_core::memory_policy::available_bytes(1, pages - 1, page_size).unwrap();
        assert!(fit.left > page_size);
        assert_eq!(
            fit.warning(128, 2, 128, Some(reclaimed), Some(1)).unwrap(),
            None
        );
        assert_eq!(
            fit.warning(128, 2, 128, Some(fit.left), Some(1)).unwrap(),
            None
        );
        assert_eq!(fit.warning(128, 2, 128, None, None).unwrap(), None);
        let short = fit
            .warning(128, 2, 128, Some(fit.left - 1), Some(1))
            .unwrap()
            .unwrap();
        assert_eq!(short.reserve, fit.left);
        assert_eq!(short.streams, Some(1));
        assert!(short.context.unwrap() < fit.context - 128);
        for pressure in [2u32, 4] {
            let pressured = fit
                .warning(128, 2, 128, Some(fit.left), Some(pressure))
                .unwrap()
                .unwrap();
            assert_eq!(pressured.streams, None);
            assert_eq!(pressured.context, None);
        }
        let unknown = fit.warning(128, 2, 128, None, Some(4)).unwrap().unwrap();
        assert_eq!(unknown.context, None);
        assert_eq!(unknown.streams, None);
        // :101 pressure-only warnings omit --parallel/--context recommendations.
        for pressure in [2u32, 4] {
            for available in [fit.left, fit.left + g] {
                let warning = fit
                    .warning(128, 2, 128, Some(available), Some(pressure))
                    .unwrap()
                    .unwrap();
                assert_eq!(warning.streams, None);
                assert_eq!(warning.context, None);
                let message = warning.to_string();
                assert!(!message.contains("--parallel"), "{message}");
                assert!(!message.contains("--context"), "{message}");
                assert!(message.contains("settings fit available memory"));
                assert!(message.contains("about memory pressure"));
            }
        }
        // :157 overrides keep their width and still refuse an unaffordable startup.
        fit.left = fit.cost(512, 2).unwrap();
        for (text, width) in [("16", 16u32), ("512", 512), ("1024", 1024), ("2048", 2048)] {
            let requested = crate::prompt_rows::requested(17, false, Some(text));
            let explicit = crate::prompt_rows::override_rows(Some(text)).is_some();
            assert_eq!(fit.choose(requested, explicit).unwrap(), width);
        }
        let invalid = crate::prompt_rows::requested(17, false, Some("invalid"));
        let explicit = crate::prompt_rows::override_rows(Some("invalid")).is_some();
        assert_eq!(fit.choose(invalid, explicit).unwrap(), 512);
        assert_eq!(fit.streams(2048, true), Err(Error::TooManyStreams));
    }
}
