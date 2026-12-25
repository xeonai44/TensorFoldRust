//! The card top-k of a sampled row: the candidates a forward keeps beside
//! its greedy tokens, and the host's view.
//!
//! Port of `zig/src/xpu/cand.zig` (48 lines). The card-side buffer is a safe
//! owned `State`; the host view `candidates` and `mode` follow upstream.

use crate::qwen27_config as shape;

/// Candidates a row keeps on the card (a sampled row with a larger top_k
/// draws on the host).
///
/// Upstream: `cand.zig:6  pub const TOPK_MAX`.
pub const TOPK_MAX: usize = 64;
/// A row's words: TOPK_MAX values (fp32 bits), TOPK_MAX ids, the
/// not-finite flag, padding.
///
/// Upstream: `cand.zig:7  pub const CAND_WORDS`.
pub const CAND_WORDS: usize = 132;
/// topk_part's groups a row, one per 1024 ids.
///
/// Upstream: `cand.zig:8  pub const TOPK_PARTS`.
pub const TOPK_PARTS: usize = shape::VOCAB.div_ceil(1024);

const _: () = assert!(TOPK_PARTS <= 256);

/// Chain rows and their inclusive prefix depths, uploaded once for non-tree
/// attention verification.
///
/// Upstream: `cand.zig:11  pub fn chainTable`.
pub fn chain_table() -> [i32; 16 * 17] {
    let mut t = [0i32; 16 * 17];
    for r in 0..16 {
        t[r * 17] = r as i32;
        for dd in 0..=r {
            t[r * 17 + 1 + dd] = dd as i32;
        }
    }
    t
}

/// A row's card top-k: values and ids by value, then lower id; `bad`: the
/// row holds a value that is not finite.
///
/// Upstream: `cand.zig:28  pub const Cand`.
#[derive(Clone, Debug, PartialEq)]
pub struct Cand {
    pub vals: Vec<f32>,
    pub ids: Vec<u32>,
    pub bad: bool,
}

/// What the host sets and the last forward left: `k` wanted next (0: none),
/// the rows and candidates held, their words.
///
/// Upstream: `cand.zig:31  pub const State`.
#[derive(Clone)]
pub struct State {
    pub k: u32,
    pub rows: u32,
    pub have: u32,
    pub words: Box<[u32; 16 * CAND_WORDS]>,
}

impl Default for State {
    fn default() -> Self {
        State {
            k: 0,
            rows: 0,
            have: 0,
            words: Box::new([0u32; 16 * CAND_WORDS]),
        }
    }
}

impl State {
    /// Row `row`'s `k` best logits and their ids from the last forward's card
    /// top-k; None when it did not keep that many.
    ///
    /// Upstream: `cand.zig:34  pub fn candidates`.
    pub fn candidates(&self, row: u32, k: u32) -> Option<Cand> {
        if row >= self.rows || k == 0 || k as usize > self.have as usize {
            return None;
        }
        let w = &self.words[row as usize * CAND_WORDS..][..CAND_WORDS];
        let vals = w[..k as usize]
            .iter()
            .map(|bits| f32::from_bits(*bits))
            .collect();
        let ids = w[TOPK_MAX..TOPK_MAX + k as usize].to_vec();
        let bad = w[2 * TOPK_MAX] != 0;
        Some(Cand { vals, ids, bad })
    }

    /// The card top-k a forward keeps (None when none is wanted); the forward
    /// notes its rows after its sync.
    ///
    /// Upstream: `cand.zig:42  pub fn mode`.
    pub fn mode(&mut self) -> Option<Mode> {
        self.rows = 0;
        if self.k == 0 {
            return None;
        }
        self.have = self.k.min(TOPK_MAX as u32);
        Some(Mode { k: self.have })
    }
}

/// The card top-k to keep: `k` candidates a row; the caller reads
/// `State::words`/`State::rows` after the forward.
///
/// Upstream: `cand.zig:25  pub const Mode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mode {
    pub k: u32,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: the chain table, top-k mode cap and candidate view follow
    /// upstream's row layout.
    #[test]
    fn the_chain_table_topk_mode_cap_and_candidate_view_follow_the_row_layout() {
        let table = chain_table();
        assert_eq!(table[0], 0);
        assert_eq!(&table[17..17 + 3], &[1, 0, 1]);
        assert_eq!(TOPK_PARTS, 243);
        let mut s = State::default();
        assert!(s.mode().is_none());
        s.k = 100;
        let m = s.mode().expect("mode");
        assert_eq!(m.k, TOPK_MAX as u32);
        assert_eq!(s.have, TOPK_MAX as u32);
        s.rows = 1;
        s.words[0] = 1.5f32.to_bits();
        s.words[1] = 2.5f32.to_bits();
        s.words[TOPK_MAX] = 7;
        s.words[TOPK_MAX + 1] = 8;
        let c = s.candidates(0, 2).expect("candidates");
        assert_eq!(c.vals, vec![1.5, 2.5]);
        assert_eq!(c.ids, vec![7, 8]);
        assert!(!c.bad);
        assert!(s.candidates(0, 0).is_none());
        assert!(s.candidates(0, 65).is_none());
    }
}
