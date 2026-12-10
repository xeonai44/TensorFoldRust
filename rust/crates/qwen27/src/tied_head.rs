//! A tied head: the output projection reads the embedding's tensors and
//! format, never a stored `lm_head`.
//!
//! Port of `zig/src/families/qwen27/tied_head.zig` (18 lines).

pub const FLAG: &str = "TF_QWEN27_TIED_HEAD";
pub const EMBEDDING: &str = "model.embed_tokens";
pub const STORED_HEAD: &str = "lm_head";

/// Why a tied config with its own `lm_head` is refused
/// (tied_head.zig:9).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TiedHeadInCheckpoint;

impl std::fmt::Display for TiedHeadInCheckpoint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("TiedHeadInCheckpoint")
    }
}

impl std::error::Error for TiedHeadInCheckpoint {}

/// The module the head loads from; a tied config with its own `lm_head` is
/// ambiguous and refused (tied_head.zig:9).
///
/// # Errors
/// [`TiedHeadInCheckpoint`] for a tied head stored twice.
pub fn module(tied: bool, stored: bool) -> Result<&'static str, TiedHeadInCheckpoint> {
    if !tied {
        return Ok(STORED_HEAD);
    }
    if stored {
        return Err(TiedHeadInCheckpoint);
    }
    Ok(EMBEDDING)
}

/// Bytes of the head's load-time repack, which a tied checkpoint's files do
/// not count (tied_head.zig:15).
pub fn bytes(vocab: usize, hidden: usize, bits: usize, group: usize) -> usize {
    vocab * (hidden * bits / 8 + hidden / group * 4)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The head's module follows the tiedness, a stored head beside a tied one
    /// refused (tied_head.zig:9).
    #[test]
    fn the_head_reads_the_embedding_only_when_tied() {
        assert_eq!(module(false, false).unwrap(), STORED_HEAD);
        assert_eq!(module(false, true).unwrap(), STORED_HEAD);
        assert_eq!(module(true, false).unwrap(), EMBEDDING);
        assert_eq!(module(true, true), Err(TiedHeadInCheckpoint));
    }

    /// The repack's bytes are the codes plus a scale and bias a group
    /// (tied_head.zig:15).
    #[test]
    fn the_repack_counts_codes_and_group_tables() {
        // 1000 words of 4-bit 2048-wide weights: 1024 code bytes + 128 table bytes a word
        assert_eq!(bytes(1000, 2048, 4, 64), 1000 * (1024 + 128));
    }
}
