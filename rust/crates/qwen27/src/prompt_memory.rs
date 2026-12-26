//! Startup reserves every target slot and the shared prompt slabs before
//! selecting a frame width.
//!
//! Port of the host memory policy of `zig/src/families/qwen27/
//! prompt_memory.zig` (194 lines): `margin`, `buffers`, `tapRowBytes`,
//! `workingSet`, `room`, `wiredRaise`, `advice` and the warning record. The
//! frame/runner byte walks (`frameBytes`, `runnerBytes`, `Fit`) need the
//! full `gpu_frame` allocation tables and `attention_plan.Geometry.fromConfig`
//! plus the GDN pool budget and stay gaps.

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

/// Why a working-set cap or wire raise refused (upstream's `error` set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadWorkingSetCap,
    TooManyStreams,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadWorkingSetCap => "BadWorkingSetCap",
            Error::TooManyStreams => "TooManyStreams",
        })
    }
}

impl std::error::Error for Error {}

/// A development cap can only reduce the device's reported working set.
///
/// Upstream: `prompt_memory.zig:155  pub fn workingSet`.
///
/// # Errors
/// [`Error::BadWorkingSetCap`] for a non-numeric, zero or overflowing cap.
pub fn working_set(real: usize, text: Option<&str>) -> Result<usize, Error> {
    let Some(text) = text else {
        return Ok(real);
    };
    let cap: usize = text
        .parse()
        .map_err(|_| Error::BadWorkingSetCap)?;
    if cap == 0 {
        return Err(Error::BadWorkingSetCap);
    }
    Ok(real.min(cap))
}

/// The same margin guards startup, cache growth and the first use of a later
/// slot.
///
/// Upstream: `prompt_memory.zig:164  pub fn room`.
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
/// Upstream: `prompt_memory.zig:170  pub fn wiredRaise`.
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
/// Upstream: `prompt_memory.zig:179  pub const Advice`.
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
            Advice::NoRaise(None) => f.write_str(
                ": no wired-limit raise is known to fit one stream: lower --context",
            ),
        }
    }
}

/// What a refusal should advise for one stream, from the set and margin the
/// startup room counted.
///
/// Upstream: `prompt_memory.zig:198  pub fn advice`.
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

/// A snapshot of live memory is advice only; the fixed working-set budget
/// still determines admission.
///
/// Upstream: `prompt_memory.zig:130  pub const Warning`.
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
        assert_eq!(Err(Error::BadWorkingSetCap), working_set(64 << 30, Some("0")));
        assert_eq!(
            Err(Error::BadWorkingSetCap),
            working_set(64 << 30, Some("abc"))
        );
        assert_eq!(Ok((16 << 30) - (4 << 30) - (2 << 30)), room(16 << 30, 4 << 30, None));
        // saturating subtraction floors room at zero
        assert_eq!(Ok(6 << 30), room(16 << 30, 8 << 30, None));
        let tiny = 4 << 30;
        assert_eq!(Ok(0), room(tiny, 4 << 30, None));
        assert!(wired_raise(0, 1 << 30, 64 << 30).is_some());
        assert_eq!(None, wired_raise(64 << 30, 1 << 30, 64 << 30));
        assert_eq!(Advice::Lower, advice(16 << 30, 4 << 30, None, 1 << 30, Some(64 << 30)));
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
        assert!(w
            .to_string()
            .contains("The current settings fit available memory."));
    }
}
