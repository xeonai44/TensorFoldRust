//! Muse Spark's prompt chunk planning.
//!
//! Port of the host constants and `planChunks` from
//! `zig/src/families/muse_spark/prompt.zig`. The prompt device path (`Prompt`
//! buffers, launches and expert windows) needs CUDA and is not part of this
//! slice.

/// Rows a chunk.
pub const CAP: usize = 1024;
/// Rows an experts window: each expert's trellis read once a window instead of once per 128 rows.
pub const EWIN: usize = 512;
/// The shortest prompt (from the pass's start) on this path; shorter ones run as decode windows.
pub const MIN: usize = 33;

/// The chunks of a prompt of `len` tokens: `cap` rows each, the rest last.
///
/// Upstream: `prompt.zig:288  pub fn planChunks`.
#[must_use]
pub fn plan_chunks(len: usize, cap: usize) -> Vec<usize> {
    let mut out = Vec::new();
    let mut at: usize = 0;
    while at < len {
        let n = cap.min(len - at);
        out.push(n);
        at += n;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `prompt.zig:297  test "prompt chunks"`.
    #[test]
    fn prompt_chunks() {
        assert_eq!(plan_chunks(40, 1024), vec![40]);
        assert_eq!(plan_chunks(2500, 1024), vec![1024, 1024, 452]);
        assert_eq!(plan_chunks(2048, 1024), vec![1024, 1024]);
        assert_eq!(plan_chunks(0, 1024), Vec::<usize>::new());
    }
}
