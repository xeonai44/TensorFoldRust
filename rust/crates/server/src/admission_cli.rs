//! The opt-in admission flags, parsed beside the serve parser's own flag
//! dispatch.
//!
//! Port of `zig/src/server/admission_cli.zig` (52 lines).

use crate::cli_args::{Usage, UsageError, fail};
use crate::cli_flag::{Flag, Kind};
use crate::request_admission::{Limits, MAX_LIMIT, MAX_RATE};

/// Upstream: `admission_cli.zig:5  pub const flags`.
pub const FLAGS: [Flag<'static>; 4] = [
    Flag { name: "--max-inflight", kind: Kind::Value, choices: &[], native: true, advertised: true, native_values: None, path: false },
    Flag { name: "--max-inflight-per-key", kind: Kind::Value, choices: &[], native: true, advertised: true, native_values: None, path: false },
    Flag { name: "--requests-per-second", kind: Kind::Value, choices: &[], native: true, advertised: true, native_values: None, path: false },
    Flag { name: "--request-burst", kind: Kind::Value, choices: &[], native: true, advertised: true, native_values: None, path: false },
];

/// True when `name` is an admission flag and `value` an integer in its range;
/// false for any other flag.
///
/// Upstream: `admission_cli.zig:14  pub fn apply`.
///
/// # Errors
/// [`UsageError::Usage`] for a value past the flag's limit.
pub fn apply(
    limits: &mut Limits,
    name: &str,
    value: &str,
    usage: &mut Usage,
) -> Result<bool, UsageError> {
    let global = name == "--max-inflight";
    let per_key = name == "--max-inflight-per-key";
    let rate = name == "--requests-per-second";
    let burst = name == "--request-burst";
    if !global && !per_key && !rate && !burst {
        return Ok(false);
    }
    let maximum: u32 = if global || per_key { MAX_LIMIT } else { MAX_RATE };
    let parsed = value.parse::<u32>().unwrap_or(maximum + 1);
    if parsed > maximum {
        return fail(
            usage,
            format!("argument {name}: expected 0 through {maximum}: '{value}'"),
        );
    }
    if global {
        limits.max_inflight = parsed;
    } else if per_key {
        limits.max_inflight_per_key = parsed;
    } else if rate {
        limits.requests_per_second = parsed;
    } else {
        limits.request_burst = parsed;
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `admission_cli.zig:30  test "admission CLI: the flags default off, take bounded integers and are advertised"`.
    #[test]
    fn admission_cli_the_flags_default_off_take_bounded_integers_and_are_advertised() {
        let mut u = Usage::default();
        let mut limits = Limits::default();
        assert!(!limits.enabled());
        fn parse(
            args: &[(&str, &str)],
            limits: &mut Limits,
            u: &mut Usage,
        ) -> Result<(), UsageError> {
            for (name, value) in args {
                assert!(apply(limits, name, value, u)?);
            }
            Ok(())
        }
        parse(&[("--max-inflight", "12"), ("--max-inflight-per-key", "3")], &mut limits, &mut u).unwrap();
        assert_eq!(limits, Limits { max_inflight: 12, max_inflight_per_key: 3, requests_per_second: 0, request_burst: 0 });
        for flag in &FLAGS[0..2] {
            for value in ["0", "1", "128"] {
                let mut l = Limits::default();
                assert_eq!(apply(&mut l, flag.name, value, &mut u), Ok(true));
            }
            for value in ["-1", "129", "65536", "4294967296", "nan", "1.5", ""] {
                let mut l = Limits::default();
                assert_eq!(
                    apply(&mut l, flag.name, value, &mut u),
                    Err(UsageError::Usage),
                    "{value}"
                );
            }
        }
        for flag in &FLAGS {
            assert!(flag.native);
        }
        let mut rate = Limits::default();
        parse(&[("--requests-per-second", "7"), ("--request-burst", "2")], &mut rate, &mut u).unwrap();
        assert_eq!(rate.requests_per_second, 7);
        assert_eq!(rate.request_burst, 2);
        let mut burst_only = Limits::default();
        parse(&[("--request-burst", "5")], &mut burst_only, &mut u).unwrap();
        assert!(!burst_only.enabled());
        for flag in &FLAGS[2..] {
            for value in ["0", "1", "128", "100000"] {
                let mut l = Limits::default();
                assert_eq!(apply(&mut l, flag.name, value, &mut u), Ok(true));
            }
            for value in ["-1", "100001", "4294967296", "nan", "1.5", ""] {
                let mut l = Limits::default();
                assert_eq!(apply(&mut l, flag.name, value, &mut u), Err(UsageError::Usage));
            }
        }
    }
}
