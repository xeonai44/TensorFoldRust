//! Exact Metal residency options, parsed before the native adapter checks
//! family and backend support.
//!
//! Port of `zig/src/server/cli_fsr.zig` (15 lines). Upstream writes through an
//! `anytype`; the port names the shape.

/// The FSR residency options a serve flag sets.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Options {
    pub ssd_experts_gib: f64,
    pub ple_on_ssd: bool,
    pub fsr_trace: String,
}

/// Why a flag's value is refused (cli_fsr.zig's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    ExpectedPositiveExpertGiB,
    ExpectedLocalRouteTracePath,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::ExpectedPositiveExpertGiB => "ExpectedPositiveExpertGiB",
            Error::ExpectedLocalRouteTracePath => "ExpectedLocalRouteTracePath",
        })
    }
}

impl std::error::Error for Error {}

/// Applies one `--ssd-experts`, `--ple-on-ssd` or `--fsr-route-trace` flag;
/// false for any other name (cli_fsr.zig:3).
///
/// # Errors
/// A non-finite, non-positive or too-large expert size, or an empty or
/// NUL-bearing trace path.
pub fn apply(out: &mut Options, name: &str, value: &str) -> Result<bool, Error> {
    match name {
        "--ssd-experts" => {
            let g: f64 = value
                .parse()
                .map_err(|_| Error::ExpectedPositiveExpertGiB)?;
            if !g.is_finite() || g <= 0.0 || g >= (1u64 << 33) as f64 {
                return Err(Error::ExpectedPositiveExpertGiB);
            }
            out.ssd_experts_gib = g;
        }
        "--ple-on-ssd" => out.ple_on_ssd = true,
        "--fsr-route-trace" => {
            if value.is_empty() || value.contains('\0') {
                return Err(Error::ExpectedLocalRouteTracePath);
            }
            out.fsr_trace = value.to_owned();
        }
        _ => return Ok(false),
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The three flags set their fields and anything else is not theirs
    /// (cli_fsr.zig:3).
    #[test]
    fn the_flags_set_their_fields() {
        let mut o = Options::default();
        assert_eq!(apply(&mut o, "--ssd-experts", "16.5"), Ok(true));
        assert_eq!(o.ssd_experts_gib, 16.5);
        assert_eq!(apply(&mut o, "--ple-on-ssd", ""), Ok(true));
        assert!(o.ple_on_ssd);
        assert_eq!(apply(&mut o, "--fsr-route-trace", "/tmp/route"), Ok(true));
        assert_eq!(o.fsr_trace, "/tmp/route");
        assert_eq!(apply(&mut o, "--unknown", "x"), Ok(false));
    }

    /// A bad expert size or trace path refuses by name (cli_fsr.zig:7-13).
    #[test]
    fn a_bad_value_refuses_by_name() {
        let mut o = Options::default();
        for bad in ["0", "-1", "inf", "nan", "8589934592"] {
            assert_eq!(
                apply(&mut o, "--ssd-experts", bad),
                Err(Error::ExpectedPositiveExpertGiB),
                "{bad}"
            );
        }
        assert_eq!(
            apply(&mut o, "--fsr-route-trace", ""),
            Err(Error::ExpectedLocalRouteTracePath)
        );
        assert_eq!(
            apply(&mut o, "--fsr-route-trace", "a\u{0}b"),
            Err(Error::ExpectedLocalRouteTracePath)
        );
    }
}
