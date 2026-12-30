//! GLM's DFlash2 chains accepted as the lane core accepts them on the host.
//!
//! Port of `zig/src/families/glm/metal_dflash_accept.zig` (58 lines): the
//! host [`accept`] rule and its inline walk (`:53`). The Metal pipeline and
//! its `encode` launch are device-bound and stay unported (`threads` is kept
//! as the kernel's threadgroup size).

/// Threads a threadgroup: one a stream.
///
/// Upstream: `metal_dflash_accept.zig:9  pub const threads`.
pub const THREADS: u32 = 32;

/// Rows `tokens` (pending, then drafts) against `picks`: drafts kept and the
/// next pending token, as the host accepts.
///
/// Upstream: `metal_dflash_accept.zig:12  pub fn accept`.
#[must_use]
pub fn accept(tokens: &[u32], picks: &[u32]) -> [u32; 2] {
    let mut kept: usize = 0;
    while kept + 1 < tokens.len() && tokens[kept + 1] == picks[kept] {
        kept += 1;
    }
    [kept as u32, picks[kept]]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `metal_dflash_accept.zig:53` test "host acceptance: drafts kept
    /// to the first differing pick, the next pending token the pick after them".
    #[test]
    fn host_acceptance_drafts_kept_to_the_first_differing_pick_the_next_pending_token_the_pick_after_them()
     {
        assert_eq!([0, 9], accept(&[5, 7, 8], &[9, 1, 2])); // the first draft missed
        assert_eq!([2, 4], accept(&[5, 7, 8], &[7, 8, 4])); // every draft kept
        assert_eq!([1, 3], accept(&[5, 7, 8], &[7, 3, 8]));
        assert_eq!([0, 6], accept(&[5], &[6])); // no drafts: the pick is the next token
    }
}
