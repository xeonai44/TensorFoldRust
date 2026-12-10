//! Source/output alias and existing-output preflight for TFQ3 conversion.
//!
//! Port of `zig/src/cli/tfq3_cli_output.zig` (70 lines).

use std::io::Write;
use std::path::{Path, PathBuf};

/// Zero when conversion may proceed, one after printing a refusal
/// (tfq3_cli_output.zig:5 check).
///
/// # Errors
/// The refusal write's failure.
pub fn check(
    err: &mut dyn Write,
    src_dir: &Path,
    out_dir: &Path,
    allow_nonempty: bool,
) -> std::io::Result<u8> {
    let src_real = match canonical(src_dir) {
        Ok(p) => p,
        Err(e) => {
            writeln!(
                err,
                "tensorfold tfq3: cannot resolve source {}: {e}",
                src_dir.display()
            )?;
            return Ok(1);
        }
    };
    let out_real = match canonical(out_dir) {
        Ok(p) => p,
        Err(e) => {
            writeln!(
                err,
                "tensorfold tfq3: cannot resolve output {}: {e}",
                out_dir.display()
            )?;
            return Ok(1);
        }
    };
    if src_real == out_real || contains(&src_real, &out_real) || contains(&out_real, &src_real) {
        writeln!(
            err,
            "tensorfold tfq3: source and output overlap ({}, {}); refusing conversion that could destroy the source",
            src_real.display(),
            out_real.display()
        )?;
        return Ok(1);
    }

    let mut entries = match std::fs::read_dir(out_dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(0),
        Err(e) => {
            writeln!(
                err,
                "tensorfold tfq3: output {} is not a usable directory: {e}",
                out_dir.display()
            )?;
            return Ok(1);
        }
    };
    let first = match entries.next() {
        None => None,
        Some(Ok(entry)) => Some(entry),
        Some(Err(e)) => {
            writeln!(
                err,
                "tensorfold tfq3: cannot inspect output {}: {e}",
                out_dir.display()
            )?;
            return Ok(1);
        }
    };
    if first.is_some() && !allow_nonempty {
        writeln!(
            err,
            "tensorfold tfq3: output directory {} is not empty; use --skip-existing to allow existing external-converter output",
            out_dir.display()
        )?;
        return Ok(1);
    }
    Ok(0)
}

/// Direct encoder callers receive the same canonical containment check as CLI
/// callers (tfq3_cli_output.zig:44).
///
/// # Errors
/// A path that cannot be resolved.
pub fn overlaps(src_dir: &Path, out_dir: &Path) -> std::io::Result<bool> {
    let src_real = canonical(src_dir)?;
    let out_real = canonical(out_dir)?;
    Ok(src_real == out_real || contains(&src_real, &out_real) || contains(&out_real, &src_real))
}

/// Existing paths resolve symlinks directly; only missing basenames recurse
/// through a real parent (tfq3_cli_output.zig:53).
///
/// # Errors
/// A path with no resolvable ancestor.
pub fn canonical(path: &Path) -> std::io::Result<PathBuf> {
    match std::fs::canonicalize(path) {
        Ok(p) => Ok(p),
        Err(e)
            if e.kind() == std::io::ErrorKind::NotFound
                || e.kind() == std::io::ErrorKind::NotADirectory =>
        {
            let parent = path.parent().unwrap_or(Path::new("."));
            if parent == path {
                return Err(e);
            }
            let real_parent = canonical(parent)?;
            let base = path.file_name().map(Path::new);
            match base {
                Some(base) if !base.as_os_str().is_empty() => Ok(real_parent.join(base)),
                _ => Err(e),
            }
        }
        Err(e) => Err(e),
    }
}

/// Whether `child` lies strictly under `parent`, by whole path components
/// (tfq3_cli_output.zig:65 contains).
fn contains(parent: &Path, child: &Path) -> bool {
    child.starts_with(parent) && child != parent
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("fz-tfq3-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// An existing output may be absent or empty, a non-empty one only with
    /// the flag, and an overlapping source/output always refuses
    /// (tfq3_cli_output.zig:5).
    #[test]
    fn the_output_preflight_refuses_overlap_and_a_full_directory() {
        let d = temp_dir("out");
        let src = d.join("src");
        std::fs::create_dir_all(&src).unwrap();
        let out = d.join("out");
        let mut err = Vec::new();
        // absent output: fine
        assert_eq!(check(&mut err, &src, &out, false).unwrap(), 0);
        // empty output: fine
        std::fs::create_dir_all(&out).unwrap();
        assert_eq!(check(&mut err, &src, &out, false).unwrap(), 0);
        // non-empty: refused unless allowed
        std::fs::write(out.join("file"), b"x").unwrap();
        let mut err = Vec::new();
        assert_eq!(check(&mut err, &src, &out, false).unwrap(), 1);
        let text = String::from_utf8(err).unwrap();
        assert!(text.contains("is not empty"), "{text}");
        assert_eq!(check(&mut Vec::new(), &src, &out, true).unwrap(), 0);
        // the same directory, either way round, overlaps
        for (a, b) in [(&src, &src), (&d, &out), (&out, &d)] {
            let mut err = Vec::new();
            assert_eq!(check(&mut err, a, b, true).unwrap(), 1);
            let text = String::from_utf8(err).unwrap();
            assert!(text.contains("source and output overlap"), "{text}");
        }
        assert!(overlaps(&d, &out).unwrap());
        assert!(!overlaps(&src, &out).unwrap());
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// A missing basename resolves through its real parent, and containment is
    /// by whole components (tfq3_cli_output.zig:53-65).
    #[test]
    fn a_missing_basename_resolves_and_containment_is_by_component() {
        let d = temp_dir("canon");
        let real = std::fs::canonicalize(&d).unwrap();
        assert_eq!(canonical(&d.join("missing")).unwrap(), real.join("missing"));
        assert!(contains(Path::new("/a/b"), Path::new("/a/b/c")));
        assert!(!contains(Path::new("/a/b"), Path::new("/a/bc")));
        assert!(!contains(Path::new("/a/b"), Path::new("/a/b")));
        std::fs::remove_dir_all(&d).unwrap();
    }
}
