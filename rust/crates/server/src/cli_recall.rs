//! The --recall, --recall-dir, --recall-gib and --recall-read-only flags.
//!
//! Port of `zig/src/server/cli_recall.zig` (19 lines).

use crate::cli_args::{Args, Usage, UsageError, fail, gib};

/// --recall and the flags that imply it; false for any other flag.
///
/// Upstream: `cli_recall.zig:7  pub fn flag`.
///
/// # Errors
/// [`UsageError::Usage`] for a bad or too-small --recall-gib.
pub fn flag(
    out: &mut Args,
    name: &str,
    v: &str,
    u: &mut Usage,
) -> Result<bool, UsageError> {
    if name == "--recall-dir" {
        out.recall_dir = Some(v.to_string());
    } else if name == "--recall-gib" {
        out.recall_gib = gib(u, name, v)?;
        if out.recall_gib < 1.0 / 128.0 {
            return fail(
                u,
                format!(
                    "argument --recall-gib: at least 1/128 GiB (two 4 MiB chunks): '{v}'"
                ),
            );
        }
    } else if name == "--recall-read-only" {
        out.recall_read_only = true;
    } else if name != "--recall" {
        return Ok(false);
    }
    out.recall = true;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added (upstream has no test in cli_recall.zig): the flags imply
    /// recall and the GiB floor refuses.
    #[test]
    fn recall_flags_imply_recall_and_enforce_the_gib_floor() {
        let mut o = Args::default();
        let mut u = Usage::default();
        assert!(!o.recall);
        assert_eq!(flag(&mut o, "--recall-dir", "/tmp/r", &mut u), Ok(true));
        assert!(o.recall && o.recall_dir.as_deref() == Some("/tmp/r"));
        assert_eq!(flag(&mut o, "--recall-gib", "0.0078", &mut u), Err(UsageError::Usage));
        assert_eq!(
            u.message,
            "argument --recall-gib: at least 1/128 GiB (two 4 MiB chunks): '0.0078'"
        );
        assert_eq!(flag(&mut o, "--recall-gib", "1", &mut u), Ok(true));
        assert_eq!(o.recall_gib, 1.0);
        assert_eq!(flag(&mut o, "--recall-read-only", "", &mut u), Ok(true));
        assert!(o.recall_read_only);
        assert_eq!(flag(&mut o, "--other", "x", &mut u), Ok(false));
        assert_eq!(flag(&mut o, "--recall-gib", "x", &mut u), Err(UsageError::Usage));
        assert_eq!(u.message, "argument --recall-gib: invalid float value: 'x'");
    }
}
