//! Host pieces of `zig/src/cli/cuda_segments.zig`: prompt id files and the
//! median used by the `segments` benchmark. The live CUDA prefill/decode
//! interleave and event profiling stay with the CUDA host.

use std::path::Path;

/// Token ids from a file: integers separated by commas, spaces or newlines,
/// optionally in brackets. Upstream: `cuda_segments.zig:159  pub fn readIds`.
///
/// # Errors
/// An unreadable file, a bad integer, or an empty prompt (`NoPromptTokens`).
pub fn read_ids_file(path: &Path) -> Result<Vec<u32>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    read_ids(&text)
}

/// Upstream: `cuda_segments.zig:159  pub fn readIds` over text.
///
/// # Errors
/// A malformed token, or `NoPromptTokens` when nothing was read.
pub fn read_ids(text: &str) -> Result<Vec<u32>, String> {
    let mut out = Vec::new();
    for t in text.split([',', ' ', '\t', '\r', '\n', '[', ']']) {
        if t.is_empty() {
            continue;
        }
        out.push(t.parse::<u32>().map_err(|e| e.to_string())?);
    }
    if out.is_empty() {
        return Err("NoPromptTokens".into());
    }
    Ok(out)
}

/// The median of at most 16 samples; even counts average the middle pair.
/// Upstream: `cuda_segments.zig:146  fn median`.
#[must_use]
pub fn median(xs: &[f64]) -> f64 {
    let mut s = xs.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    if s.len() % 2 == 1 {
        s[s.len() / 2]
    } else {
        (s[s.len() / 2 - 1] + s[s.len() / 2]) / 2.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: id files accept upstream's separators and brackets, and
    /// refuse empty prompts.
    #[test]
    fn read_ids_accepts_separators_brackets_and_refuses_empty() {
        assert_eq!(read_ids("[1, 2 3]\n4\t5").unwrap(), vec![1, 2, 3, 4, 5]);
        assert_eq!(read_ids("7").unwrap(), vec![7]);
        assert_eq!(read_ids("  \n"), Err("NoPromptTokens".into()));
        assert!(read_ids("1,x").is_err());
        let dir = std::env::temp_dir().join(format!(
            "tf-cuda-segments-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("ids.txt");
        std::fs::write(&file, "10, 20\n30").unwrap();
        assert_eq!(read_ids_file(&file).unwrap(), vec![10, 20, 30]);
        assert!(read_ids_file(&dir.join("missing.txt")).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Port-added: median of odd/even sorted and unsorted samples.
    #[test]
    fn median_averages_the_middle_pair() {
        assert_eq!(median(&[3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(&[4.0, 1.0, 3.0, 2.0]), 2.5);
        assert_eq!(median(&[0.5]), 0.5);
    }
}
