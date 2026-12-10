//! The rows one Metal routed block takes, with no Metal here, so host tests
//! check the rule serve's frame meets.
//!
//! Port of `families/hy4_flash/route_window.zig` (22 lines; the source-grep
//! half of its walk is not ported).

/// A decode or verify pass's core-select window; a prompt chunk past it takes
/// the row-wise selects, on every GPU.
pub const MAX_ROWS: u32 = 16;
/// A prompt chunk's rows: serve_metal's frame and the tensor QKV's
/// prompt_rows.
pub const PROMPT_ROWS: u32 = 512;

/// Whether a routed scratch of `rows` serves: the row-wise selects and the
/// per-pair portable experts take any chunk.
pub fn fits(rows: u32) -> bool {
    rows != 0 && rows <= PROMPT_ROWS
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Serve's prompt frame fits, as do the decode window and a single row;
    /// no frame past a chunk or empty does (route_window.zig:14).
    #[test]
    fn the_prompt_frame_fits_and_nothing_past_it() {
        assert!(fits(PROMPT_ROWS) && fits(MAX_ROWS) && fits(1));
        assert!(!fits(0) && !fits(PROMPT_ROWS + 1));
    }
}
