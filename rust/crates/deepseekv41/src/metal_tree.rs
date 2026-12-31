//! Host tree-window planning of the DeepSeek V4.1 Metal target: whether a
//! verify segment branches and how a tree's rows split into chains.
//!
//! Host subset of `zig/src/families/deepseek_v41/metal/tree.zig` (`branched`
//! `:20`, `Open`/`Chain` `:30`–`:94`, `unrun` `:16`), mirroring its inline
//! walk (`:401`). `Shadow`, `Tree::{deinit, pending, map, close, forget,
//! window}`, `copyRows`, the snaps/blits, Metal target writes, kernels and
//! round-profiler booking remain device-bound; `Open::mapChain` is kept as the
//! host taps-map helper it is upstream. Safe owned arrays replace the fixed
//! Zig arrays and raw `anytype`/target pointer (labelled adaptation).

use crate::draft_iface::Segment;

/// The most tree rows a launch carries (`pipelines.zig:25  max_rows`, reused
/// by `tree.zig:15`).
pub const MAX_ROWS: usize = 16;

/// A tree row with no taps row (`tree.zig:16  pub const unrun`).
pub const UNRUN: u32 = u32::MAX;

const NONE: u8 = u8::MAX;

/// The tree-window refusals (`tree.zig:54`/`:57`/`:59`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    TreeRows,
    TreeParents,
    TreeDraws,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::TreeRows => "TreeRows",
            Error::TreeParents => "TreeParents",
            Error::TreeDraws => "TreeDraws",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// True when `g`'s rows are not one chain from row 0
/// (`tree.zig:20  pub fn branched`).
#[must_use]
pub fn branched(g: &Segment<'_>) -> bool {
    let Some(ps) = g.parents else {
        return false;
    };
    ps.iter().enumerate().any(|(r, &q)| q != r as i32 - 1)
}

/// One branch: tree rows root first (a path, then first children), its ids,
/// and its shadow (null: the main slot) (`tree.zig:30  Chain`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Chain {
    pub rows: [u8; MAX_ROWS],
    pub ids: [u32; MAX_ROWS],
    pub n: u8,
    pub shadow: Option<u8>,
}

impl Default for Chain {
    fn default() -> Self {
        Chain {
            rows: [0; MAX_ROWS],
            ids: [0; MAX_ROWS],
            n: 0,
            shadow: None,
        }
    }
}

impl Chain {
    /// This chain's rows in order (`ch.rows[0..ch.n]` upstream).
    #[must_use]
    pub fn rows(&self) -> &[u8] {
        &self.rows[..usize::from(self.n)]
    }

    /// This chain's token ids in row order.
    #[must_use]
    pub fn ids(&self) -> &[u32] {
        &self.ids[..usize::from(self.n)]
    }
}

/// One slot's tree window: its chains, each tree row's chain and taps row;
/// `pending` until its keep (`tree.zig:33  pub const Open`).
///
/// Labelled adaptation: `draws`/`sampling`/`out` (the launch phase's borrows)
/// stay outside this host planning record; `done`/`rowmap` are owned arrays.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Open {
    pub live: bool,
    pub pending: bool,
    pub start: u64,
    pub rows: u8,
    pub chains: [Chain; MAX_ROWS],
    pub n_chains: u8,
    /// tree row -> the chain it was run for (its other copies are duplicates)
    pub home: [u8; MAX_ROWS],
    /// tree row -> its row in the slot's taps (unrun: not in them)
    pub rowmap: [u32; MAX_ROWS],
    /// tree rows whose choice is in (the launch phase)
    pub done: [bool; MAX_ROWS],
}

impl Default for Open {
    fn default() -> Self {
        Open {
            live: false,
            pending: false,
            start: 0,
            rows: 0,
            chains: std::array::from_fn(|_| Chain::default()),
            n_chains: 0,
            home: [0; MAX_ROWS],
            rowmap: [0; MAX_ROWS],
            done: [false; MAX_ROWS],
        }
    }
}

impl Open {
    /// Chains of the tree: one from row 0, one from each row that is not its
    /// parent's first child (`tree.zig:51  Open.split`).
    ///
    /// # Errors
    /// `TreeRows` for zero/too many rows, mismatched draws or a root parent
    /// other than -1; `TreeParents` for a parent outside `[-1, r)`;
    /// `TreeDraws` when a child's draw is not its parent's plus one.
    pub fn split(&mut self, g: &Segment<'_>) -> Result<(), Error> {
        let ps = g.parents.ok_or(Error::TreeRows)?;
        let n = ps.len();
        if n == 0 || n > MAX_ROWS || g.draws.len() != n || ps[0] != -1 {
            return Err(Error::TreeRows);
        }
        let mut first = [NONE; MAX_ROWS];
        for (r, &q) in ps.iter().enumerate().skip(1) {
            if q < 0 || q >= r as i32 {
                return Err(Error::TreeParents);
            }
            let p = q as usize;
            if g.draws[r] != g.draws[p] + 1 {
                return Err(Error::TreeDraws);
            }
            if first[p] == NONE {
                first[p] = r as u8;
            }
        }
        self.n_chains = 0;
        for r in 0..n {
            if r > 0 && first[ps[r] as usize] == r as u8 {
                continue;
            }
            let mut ch = Chain::default();
            let mut path = [0u8; MAX_ROWS];
            let mut d = 0usize;
            let mut at = ps[r];
            while at >= 0 {
                path[d] = at as u8;
                d += 1;
                at = ps[at as usize];
            }
            for i in 0..d {
                ch.rows[i] = path[d - 1 - i];
            }
            ch.n = d as u8;
            let mut x = r as u8;
            while x != NONE {
                ch.rows[usize::from(ch.n)] = x;
                ch.n += 1;
                self.home[usize::from(x)] = self.n_chains;
                x = first[usize::from(x)];
            }
            for i in 0..usize::from(ch.n) {
                ch.ids[i] = g.tokens[usize::from(ch.rows[i])];
            }
            self.chains[usize::from(self.n_chains)] = ch;
            self.n_chains += 1;
        }
        self.rows = n as u8;
        Ok(())
    }

    /// The taps map of chain `k`: its rows in order, every other tree row
    /// unrun (`tree.zig:89  Open.mapChain`).
    pub fn map_chain(&mut self, k: usize) {
        let rows = usize::from(self.rows).min(MAX_ROWS);
        self.rowmap[..rows].fill(UNRUN);
        let ch = &self.chains[k];
        for (i, &row) in ch.rows().iter().enumerate() {
            self.rowmap[usize::from(row)] = i as u32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_lanes::LogprobRow;

    fn segment<'a>(
        tokens: &'a [u32],
        parents: Option<&'a [i32]>,
        draws: &'a [u64],
        logrows: &'a mut [LogprobRow],
    ) -> Segment<'a> {
        Segment {
            slot: 0,
            start: 4,
            tokens,
            parents,
            draws,
            sampling: None,
            masks: &[],
            logprobs: None,
            logrows,
        }
    }

    /// Mirrors `metal/tree.zig:401` test "chains of a tree: one from row 0,
    /// one a later sibling, each with the path before it".
    #[test]
    fn chains_of_a_tree_one_from_row_0_one_a_later_sibling_each_with_the_path_before_it() {
        let mut o = Open::default();
        let parents = [-1i32, 0, 1, 0, 3, 0, 2];
        let draws = [5u64, 6, 7, 6, 7, 6, 8];
        let toks = [10u32, 11, 12, 13, 14, 15, 16];
        let mut empty: [LogprobRow; 0] = [];
        let g = segment(&toks, Some(&parents), &draws, &mut empty);
        o.split(&g).unwrap();
        assert_eq!(o.n_chains, 3);
        assert_eq!(o.chains[0].rows(), [0, 1, 2, 6]);
        assert_eq!(o.chains[1].rows(), [0, 3, 4]);
        assert_eq!(o.chains[2].rows(), [0, 5]);
        assert_eq!(o.chains[1].ids(), [10, 13, 14]);
        assert_eq!(o.home[..7], [0, 0, 0, 1, 1, 2, 0]);
        let bad = [5u64, 6, 8, 6, 7, 6, 8];
        let g = segment(&toks, Some(&parents), &bad, &mut empty);
        assert_eq!(o.split(&g), Err(Error::TreeDraws));
    }

    /// Port-added: pins `branched` (`tree.zig:20`), `Open::map_chain` (`:89`)
    /// and the `TreeRows`/`TreeParents` refusals.
    #[test]
    fn port_added_branched_and_rowmap_follow_the_chain_split() {
        let chain = [-1i32, 0, 1, 2];
        let tree = [-1i32, 0, 1, 0];
        let draws = [5u64, 6, 7, 6];
        let toks = [3u32, 4, 5, 6];
        let mut empty: [LogprobRow; 0] = [];
        assert!(!branched(&segment(&toks, Some(&chain), &draws, &mut empty)));
        assert!(branched(&segment(&toks, Some(&tree), &draws, &mut empty)));
        assert!(!branched(&segment(&toks, None, &draws, &mut empty)));
        let mut o = Open::default();
        let g = segment(&toks, Some(&tree), &draws, &mut empty);
        o.split(&g).unwrap();
        assert_eq!(o.rows, 4);
        assert_eq!(o.n_chains, 2);
        o.map_chain(0);
        assert_eq!(o.rowmap[..4], [0, 1, 2, UNRUN]);
        o.map_chain(1);
        assert_eq!(o.rowmap[..4], [0, UNRUN, UNRUN, 1]);

        let no_parents = segment(&toks, None, &draws, &mut empty);
        assert_eq!(Open::default().split(&no_parents), Err(Error::TreeRows));
        let parent_past = [-1i32, 0, 3, 0];
        let g = segment(&toks, Some(&parent_past), &draws, &mut empty);
        assert_eq!(Open::default().split(&g), Err(Error::TreeParents));
        let bad_draws = [5u64, 6, 7, 8];
        let g = segment(&toks, Some(&tree), &bad_draws, &mut empty);
        assert_eq!(Open::default().split(&g), Err(Error::TreeDraws));
        let root_not_minus_one = [0i32, 0, 1, 0];
        let g = segment(&toks, Some(&root_not_minus_one), &draws, &mut empty);
        assert_eq!(Open::default().split(&g), Err(Error::TreeRows));
    }
}
