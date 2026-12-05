//! MCDMA link daemon protocol 1 (`docs/link-daemon.md`): mailbox
//! offsets, words, half sizes and link names.
//!
//! Port of `zig/src/fabric/layout.zig` (~90 lines). The fabric's lowest
//! layer: the two halves of a shared mailbox, each a whole number of
//! 4 MiB segments, the control words at their fixed offsets, and the
//! request/reply words' packing (a sequence over a length).

/// The protocol version (upstream layout.zig:6 protocol).
pub const PROTOCOL: u32 = 1;
/// Each half starts with a 4 KiB control page; payloads follow it.
pub const CTRL: usize = 4096;
/// The Mac's per-MR unit and the mailbox size unit.
pub const SEGMENT: usize = 4 << 20;
pub const MAX_HALF: usize = 64 * SEGMENT;

/// Request half: the request word (both ends).
pub const REQUEST_WORD: usize = 0;
/// Request half, connect end: 1 while the daemon's link to the peer is up.
pub const LINK_UP: usize = 64;
/// Request half, connect end: bumped each time the link comes up.
pub const GENERATION: usize = 72;
/// Request half: the two half sizes as little-endian u64 values.
pub const SIZES: usize = 256;
/// Reply half, connect end: the peer's ready word (pull mode).
pub const READY_WORD: usize = 0;
/// Reply half, connect end: the service's reply has landed.
pub const DONE_WORD: usize = 64;
/// Reply half, listen end: a reply is staged for the daemon to send.
pub const STAGED_WORD: usize = 128;

/// The request/reply word: a sequence over a length (upstream
/// layout.zig:38 word).
pub fn word(seq: u32, len: u32) -> u64 {
    ((seq as u64) << 32) | len as u64
}

/// The word's sequence (upstream layout.zig:42 seqOf).
pub fn seq_of(w: u64) -> u32 {
    (w >> 32) as u32
}

/// The word's length (upstream layout.zig:46 lenOf).
pub fn len_of(w: u64) -> u32 {
    w as u32
}

/// A half is a whole number of 4 MiB segments, from 4 to 256 MiB, the
/// same on both ends (upstream layout.zig:50 validHalf).
pub fn valid_half(n: u64) -> bool {
    n >= SEGMENT as u64 && n <= MAX_HALF as u64 && n.is_multiple_of(SEGMENT as u64)
}

/// 1-20 characters of [A-Za-z0-9_-], as mcdma-rpcd's valid_name
/// (upstream layout.zig:55 validName).
pub fn valid_name(name: &str) -> bool {
    if name.is_empty() || name.len() > 20 {
        return false;
    }
    name.bytes()
        .all(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'-')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_pack_a_sequence_over_a_length() {
        let w = word(9, 5);
        assert_eq!(w, (9u64 << 32) | 5);
        assert_eq!(seq_of(w), 9);
        assert_eq!(len_of(w), 5);
    }

    #[test]
    fn halves_and_names_follow_mcdma_rpcd() {
        assert!(valid_half(4 << 20) && valid_half(256 << 20) && valid_half(64 << 20));
        assert!(
            !valid_half(0)
                && !valid_half(2 << 20)
                && !valid_half(260 << 20)
                && !valid_half((4 << 20) + 1)
        );
        assert!(valid_name("worker-a") && valid_name("a_1") && valid_name("xxxxxxxxxxxxxxxxxxxx"));
        assert!(
            !valid_name("")
                && !valid_name("xxxxxxxxxxxxxxxxxxxxx")
                && !valid_name("a.b")
                && !valid_name("a/b")
        );
    }
}
