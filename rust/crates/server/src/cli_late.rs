//! Serve flag checks of one flag's own values that run once every flag is
//! read; a config file runs them on its own.
//!
//! Port of `zig/src/server/cli_late.zig` (18 lines).

use crate::cli_args::{Args, Repeated, Usage, fail, UsageError};

/// Upstream: `cli_late.zig:5  pub fn check`.
///
/// # Errors
/// [`UsageError::Usage`] for an out-of-range idle unload, malformed
/// name-priority entry or oversized host/origin/CORS list.
pub fn check(out: &Args, repeated: &Repeated, u: &mut Usage) -> Result<(), UsageError> {
    let max = i64::MAX / 1_000_000_000;
    if out.idle_unload < 0 || out.idle_unload > max {
        return fail(
            u,
            format!(
                "argument --idle-unload: expected a seconds count from 0 (off) under {max}: '{}'",
                out.idle_unload
            ),
        );
    }
    for entry in &repeated.priorities {
        let Some(eq) = entry.find('=') else {
            return fail(
                u,
                format!("argument --name-priority: takes ID=background, not '{entry}'"),
            );
        };
        let id = entry[..eq].trim_matches([' ', '\t']);
        let word = entry[eq + 1..].trim_matches([' ', '\t']);
        if id.is_empty() || !word.eq_ignore_ascii_case("background") {
            return fail(
                u,
                format!("argument --name-priority: takes ID=background, not '{entry}'"),
            );
        }
    }
    if repeated.hosts.len() > 64 || repeated.origins.len() > 64 {
        return fail(
            u,
            "at most 64 --allowed-host and 64 --allowed-origin entries are allowed".into(),
        );
    }
    if repeated.cors.len() > 64 {
        return fail(u, "at most 64 --cors-origin entries are allowed".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(idle_unload: i64) -> Args {
        Args {
            idle_unload,
            ..Args::default()
        }
    }

    /// Port-added (upstream has no test in cli_late.zig): ranges and
    /// name-priority forms refuse with upstream's messages.
    #[test]
    fn late_checks_refuse_out_of_range_idle_unload_and_malformed_priorities() {
        let mut u = Usage::default();
        assert_eq!(check(&args(0), &Repeated::default(), &mut u), Ok(()));
        assert_eq!(check(&args(-1), &Repeated::default(), &mut u), Err(UsageError::Usage));
        assert_eq!(
            u.message,
            "argument --idle-unload: expected a seconds count from 0 (off) under 9223372036: '-1'"
        );
        let mut r = Repeated::default();
        r.priorities.push("org/model=background".into());
        assert_eq!(check(&args(0), &r, &mut u), Ok(()));
        r.priorities = vec!["org/model".into()];
        assert_eq!(check(&args(0), &r, &mut u), Err(UsageError::Usage));
        assert_eq!(
            u.message,
            "argument --name-priority: takes ID=background, not 'org/model'"
        );
        r.priorities = vec![" =background".into()];
        assert_eq!(check(&args(0), &r, &mut u), Err(UsageError::Usage));
        r.priorities.clear();
        r.hosts = vec!["a".into(); 65];
        assert_eq!(check(&args(0), &r, &mut u), Err(UsageError::Usage));
        assert_eq!(
            u.message,
            "at most 64 --allowed-host and 64 --allowed-origin entries are allowed"
        );
        r.hosts.clear();
        r.cors = vec!["a".into(); 65];
        assert_eq!(check(&args(0), &r, &mut u), Err(UsageError::Usage));
        assert_eq!(u.message, "at most 64 --cors-origin entries are allowed");
    }
}
