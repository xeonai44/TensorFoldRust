//! Tree verify windows on a chain-only target: siblings run lazily as fresh
//! chain windows on the slot itself, exact.
//!
//! Port of `zig/src/families/deepseek_v41/draft/branches.zig` (132 lines).
//! The raw-pointer vtable becomes the `Chains` trait and `iface.Segment` the
//! host `Segment`; `lanes_test`/`branches_test` integration through the twin
//! and lanes engine stays a runtime gap. Host tests below mirror the resolver
//! algorithm and error surface over a deterministic chain oracle.

use tensorfold_lanes::{LogprobRow, Sampling};

/// Tree rows at most (`branches.zig:6  pub const max_rows`).
pub const MAX_ROWS: usize = 64;
/// A choice not produced by the last chain (`branches.zig:7  pub const unrun`).
pub const UNRUN: u32 = u32::MAX;
const NONE: u8 = u8::MAX;

/// Why a tree window or keep was refused (`branches.zig:9  pub const Error`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BranchError {
    TreeRows,
    TreeParents,
    TreeDraws,
    BranchUnstable,
    NotResolved,
    NoTree,
    LogprobRow,
    LogprobsUnsupported,
}

impl std::fmt::Display for BranchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            BranchError::TreeRows => "TreeRows",
            BranchError::TreeParents => "TreeParents",
            BranchError::TreeDraws => "TreeDraws",
            BranchError::BranchUnstable => "BranchUnstable",
            BranchError::NotResolved => "NotResolved",
            BranchError::NoTree => "NoTree",
            BranchError::LogprobRow => "LogprobRow",
            BranchError::LogprobsUnsupported => "LogprobsUnsupported",
        })
    }
}

impl std::error::Error for BranchError {}

/// A target's chain operations on one slot (`branches.zig:14  pub const Chains`).
pub trait Chains {
    /// Chain window: `tokens` at `start` (row r at start + r, choice keyed at
    /// `draws[r]`); unresolved keeps all rows.
    ///
    /// # Errors
    /// The target's refusal.
    fn run(
        &mut self,
        slot: u32,
        start: u64,
        tokens: &[u32],
        draws: &[u64],
        sampling: Option<Sampling>,
        choices: &mut [u32],
    ) -> Result<(), BranchError>;

    /// Drop the slot's pending chain window without committing a row.
    ///
    /// # Errors
    /// The target's refusal.
    fn drop(&mut self, slot: u32) -> Result<(), BranchError>;

    /// A chain window that also returns scored rows; default refuses
    /// (`LogprobsUnsupported`), matching a null `scored` vtable slot.
    ///
    /// # Errors
    /// The target's refusal or [`BranchError::LogprobsUnsupported`].
    fn scored(
        &mut self,
        _segment: ScoredSegment<'_>,
        _choices: &mut [u32],
    ) -> Result<(), BranchError> {
        Err(BranchError::LogprobsUnsupported)
    }
}

/// The segment a [`Chains::scored`] call receives (`iface.Segment`'s chain,
/// logprob subset).
pub struct ScoredSegment<'a> {
    pub slot: u32,
    pub start: u64,
    pub tokens: &'a [u32],
    pub draws: &'a [u64],
    pub sampling: Option<Sampling>,
    pub logprobs: u8,
    pub logrows: &'a mut [LogprobRow],
}

/// One tree window as the resolver reads it (`iface.Segment` host subset).
pub struct Segment<'a> {
    pub slot: u32,
    pub start: u64,
    pub tokens: &'a [u32],
    pub parents: Option<&'a [i32]>,
    pub draws: &'a [u64],
    pub sampling: Option<Sampling>,
    pub logprobs: Option<u8>,
    pub logrows: &'a mut [LogprobRow],
}

/// Resolver statistics (`branches.zig:36  Stats`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub trees: u64,
    pub chains: u64,
    pub rerun_rows: u64,
    pub deep: u64,
}

/// One slot's resolved tree window: the last chain's rows (tree row ids) and
/// each tree row's row in it (`branches.zig:27  pub const Resolver`).
#[derive(Clone, Debug)]
pub struct Resolver {
    pub live: bool,
    /// the last chain: rows[i] is the tree row at chain row i
    pub rows: [u8; MAX_ROWS],
    pub n: u8,
    /// tree row -> its row in the last chain (none: not in it)
    pub of: [u32; MAX_ROWS],
    pub tree_rows: u8,
    pub stats: Stats,
}

impl Default for Resolver {
    fn default() -> Resolver {
        Resolver {
            live: false,
            rows: [0; MAX_ROWS],
            n: 0,
            of: [UNRUN; MAX_ROWS],
            tree_rows: 0,
            stats: Stats::default(),
        }
    }
}

impl Resolver {
    /// Resolve tree window `s` (parents set) through `ch` into `choices`; the
    /// accepted path's chain stays pending (`branches.zig:43  pub fn window`).
    ///
    /// # Errors
    /// [`BranchError::NoTree`], `TreeRows`, `TreeParents`, `TreeDraws`,
    /// `LogprobRow`, `LogprobsUnsupported` or `BranchUnstable`.
    #[allow(clippy::needless_range_loop, reason = "parallel row/pick tables mirror upstream")]
    pub fn window(
        &mut self,
        ch: &mut dyn Chains,
        s: &mut Segment<'_>,
        choices: &mut [u32],
    ) -> Result<(), BranchError> {
        let n = s.tokens.len();
        let slot = s.slot;
        let start = s.start;
        let tokens = s.tokens;
        let parents = s.parents.ok_or(BranchError::NoTree)?;
        let draws_s = s.draws;
        let sampling = s.sampling;
        let logprobs = s.logprobs;
        let logrows = &mut *s.logrows;
        if n == 0 || n > MAX_ROWS || parents.len() != n || draws_s.len() != n || choices.len() < n {
            return Err(BranchError::TreeRows);
        }
        // each row's children in row order (a linked list: first child, next
        // sibling), parents before children
        let mut first = [NONE; MAX_ROWS];
        let mut next = [NONE; MAX_ROWS];
        let mut last = [0u8; MAX_ROWS];
        if parents[0] != -1 {
            return Err(BranchError::TreeParents);
        }
        for row in 1..n {
            let q = parents[row];
            if q < 0 || q >= row as i32 {
                return Err(BranchError::TreeParents);
            }
            let p = q as usize;
            if draws_s[row] != draws_s[p] + 1 {
                return Err(BranchError::TreeDraws); // a child sits one position after its parent
            }
            if first[p] == NONE {
                first[p] = row as u8;
            } else {
                next[last[p] as usize] = row as u8;
            }
            last[p] = row as u8;
        }
        choices[..n].fill(UNRUN);
        self.live = false;
        self.stats.trees += 1;
        let mut tok = [0u32; MAX_ROWS];
        let mut draws = [0u64; MAX_ROWS];
        let mut picks = [0u32; MAX_ROWS];
        let mut scores = [LogprobRow::default(); MAX_ROWS];
        if logrows.len() != if logprobs.is_some() { n } else { 0 } {
            return Err(BranchError::LogprobRow);
        }
        let mut held: usize = 0; // chain rows already on the path (re-run in front of a branch)
        let mut head: u8 = 0;
        let mut runs: usize = 0;
        loop {
            // the chain: the path so far, then `head` and its first children
            let mut m = held;
            let mut at = head;
            while at != NONE {
                self.rows[m] = at;
                m += 1;
                at = first[at as usize];
            }
            for i in 0..m {
                let row = self.rows[i] as usize;
                tok[i] = tokens[row];
                draws[i] = draws_s[row];
            }
            if runs > 0 {
                ch.drop(slot)?;
            }
            if let Some(k) = logprobs {
                let segment = ScoredSegment {
                    slot,
                    start,
                    tokens: &tok[..m],
                    draws: &draws[..m],
                    sampling,
                    logprobs: k,
                    logrows: &mut scores[..m],
                };
                ch.scored(segment, &mut picks[..m])?;
                for i in 0..m {
                    logrows[self.rows[i] as usize] = scores[i];
                }
            } else {
                ch.run(
                    slot,
                    start,
                    &tok[..m],
                    &draws[..m],
                    sampling,
                    &mut picks[..m],
                )?;
            }
            runs += 1;
            self.stats.chains += 1;
            self.stats.rerun_rows += held as u64;
            for i in 0..held {
                if choices[self.rows[i] as usize] != picks[i] {
                    return Err(BranchError::BranchUnstable);
                }
            }
            for i in 0..m {
                choices[self.rows[i] as usize] = picks[i];
            }
            // follow the choices from the head: the first child by row whose
            // token is the row's choice
            let mut i = held;
            let mut branch: Option<u8> = None;
            while i < m {
                let mut c = first[self.rows[i] as usize];
                while c != NONE && tokens[c as usize] != picks[i] {
                    c = next[c as usize];
                }
                if c == NONE {
                    branch = None;
                    break; // the path ends at chain row i
                }
                if i + 1 < m && self.rows[i + 1] == c {
                    i += 1;
                    continue;
                }
                branch = Some(c); // a later sibling: its chain runs behind the path so far
                break;
            }
            let Some(b) = branch else {
                self.n = m as u8;
                break;
            };
            held = i + 1;
            head = b;
            self.stats.deep += u64::from(held > 1); // a branch below row 0
        }
        self.of[..n].fill(UNRUN);
        for i in 0..self.n as usize {
            let row = self.rows[i] as usize;
            self.of[row] = i as u32;
        }
        self.tree_rows = n as u8;
        self.live = true;
        Ok(())
    }

    /// The kept path (tree rows, row 0 first) as the last chain's accepted
    /// count; the map stays until the next window
    /// (`branches.zig:106  pub fn keep`).
    ///
    /// # Errors
    /// [`BranchError::NoTree`] or [`BranchError::NotResolved`].
    pub fn keep(&self, path: &[u32]) -> Result<u32, BranchError> {
        if !self.live {
            return Err(BranchError::NoTree);
        }
        if path.is_empty() || path.len() > self.n as usize {
            return Err(BranchError::NotResolved);
        }
        for (i, &row) in path.iter().enumerate() {
            if row >= u32::from(self.tree_rows) || self.of[row as usize] != i as u32 {
                return Err(BranchError::NotResolved);
            }
        }
        Ok(path.len() as u32 - 1)
    }

    /// Tree row -> taps row of the last chain (unrun: not in it), while the
    /// tree is the slot's last window (`branches.zig:117  pub fn map`).
    #[must_use]
    pub fn map(&self) -> Option<&[u32]> {
        if self.live {
            Some(&self.of[..self.tree_rows as usize])
        } else {
            None
        }
    }

    /// The slot moved on (a chain window, a prefill, a release): its taps are
    /// no longer the tree's (`branches.zig:122  pub fn clear`).
    pub fn clear(&mut self) {
        self.live = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deterministic chain oracle: each row's choice depends only on its
    /// path tokens and draws, so a chain-only run equals a direct tree pass.
    struct OracleChains {
        vocab: u32,
        drops: usize,
        runs: usize,
        unstable_second: bool,
        unstable_seen: bool,
    }

    impl OracleChains {
        fn pick_for(tokens: &[u32], draws: &[u64], i: usize, vocab: u32) -> u32 {
            let mut acc = u64::from(tokens[i]).wrapping_mul(3) ^ draws[i];
            for &t in &tokens[..i] {
                acc = acc.wrapping_add(u64::from(t)).rotate_left(5);
            }
            (acc % u64::from(vocab)) as u32
        }
    }

    impl Chains for OracleChains {
        fn run(
            &mut self,
            _slot: u32,
            _start: u64,
            tokens: &[u32],
            draws: &[u64],
            _sampling: Option<Sampling>,
            choices: &mut [u32],
        ) -> Result<(), BranchError> {
            self.runs += 1;
            for (i, slot) in choices.iter_mut().enumerate().take(tokens.len()) {
                let mut p = Self::pick_for(tokens, draws, i, self.vocab);
                if self.unstable_second && self.unstable_seen && i == 0 {
                    p = (p + 1) % self.vocab;
                }
                *slot = p;
            }
            self.unstable_seen = true;
            Ok(())
        }

        fn drop(&mut self, _slot: u32) -> Result<(), BranchError> {
            self.drops += 1;
            Ok(())
        }
    }

    fn tree_shape(start: u64) -> (Vec<u32>, Vec<i32>, Vec<u64>, Vec<u32>) {
        // parents: root 0 with children 1,2,5; 1 with children 3,4; 3 with 6; 2 with 7; 5 with 8
        let parents = vec![-1i32, 0, 0, 1, 1, 0, 3, 2, 5];
        let mut depth = vec![0u32; parents.len()];
        let mut draws = vec![start + 1; parents.len()];
        for row in 1..parents.len() {
            depth[row] = depth[parents[row] as usize] + 1;
            draws[row] = start + u64::from(depth[row]) + 1;
        }
        let mut tokens = vec![4, 0, 2, 7, 0, 3, 9, 5, 6];
        let choices = vec![0u32; parents.len()];
        // make the root choose its first child 1 and row 1 choose its later
        // sibling 4, so a second chain runs behind held=2 (a deep branch)
        let root_pick = direct_tree_choice(&tokens, &parents, &draws, 0, 11);
        tokens[1] = root_pick;
        let row1_pick = direct_tree_choice(&tokens, &parents, &draws, 1, 11);
        tokens[4] = row1_pick;
        (tokens, parents, draws, choices)
    }

    fn direct_tree_choice(
        tokens: &[u32],
        parents: &[i32],
        draws: &[u64],
        row: usize,
        vocab: u32,
    ) -> u32 {
        let mut path = Vec::new();
        let mut cur = row as i32;
        while cur >= 0 {
            path.push(cur as usize);
            cur = parents[cur as usize];
        }
        path.reverse();
        let path_tokens: Vec<u32> = path.iter().map(|&r| tokens[r]).collect();
        let path_draws: Vec<u64> = path.iter().map(|&r| draws[r]).collect();
        OracleChains::pick_for(&path_tokens, &path_draws, path.len() - 1, vocab)
    }

    /// Mirrors `branches_test.zig:180` resolver path/choices/map equivalence,
    /// with a deterministic chain oracle standing in for the CPU twin.
    #[test]
    fn tree_resolution_matches_direct_tree_choices_and_maps_taps() {
        let vocab = 11u32;
        let start = 8u64;
        let (tokens, parents, draws, mut choices) = tree_shape(start);
        let mut ch = OracleChains {
            vocab,
            drops: 0,
            runs: 0,
            unstable_second: false,
            unstable_seen: false,
        };
        let mut res = Resolver::default();
        let mut logrows = Vec::new();
        let mut seg = Segment {
            slot: 0,
            start,
            tokens: &tokens,
            parents: Some(&parents),
            draws: &draws,
            sampling: None,
            logprobs: None,
            logrows: &mut logrows,
        };
        res.window(&mut ch, &mut seg, &mut choices).unwrap();
        // chains > 1 and drops = chains - 1; the accepted path is root..leaf
        assert!(res.stats.chains > 1);
        assert_eq!(res.stats.chains as usize - 1, ch.drops);
        assert_eq!(res.stats.chains, ch.runs as u64);
        // derive the accepted path from resolved choices, as the resolver did
        let mut path = vec![0u32];
        loop {
            let cur = *path.last().unwrap() as usize;
            let child = (1..tokens.len()).find(|&r| {
                parents[r] as usize == cur && tokens[r] == choices[cur]
            });
            match child {
                Some(c) if path.len() < res.n as usize => path.push(c as u32),
                _ => break,
            }
        }
        assert_eq!(res.n as usize, path.len());
        // the accepted path's rows got the direct tree pass's choices
        for &row in &path {
            let want = direct_tree_choice(&tokens, &parents, &draws, row as usize, vocab);
            assert_eq!(want, choices[row as usize], "row {row}");
        }
        assert_eq!(res.tree_rows as usize, tokens.len());
        for (i, &row) in path.iter().enumerate() {
            assert_eq!(i as u32, res.map().unwrap()[row as usize]);
        }
        assert_eq!(Ok(path.len() as u32 - 1), res.keep(&path));
        // drop the slot and the resolver map is gone
        res.clear();
        assert_eq!(Err(BranchError::NoTree), res.keep(&path));
        assert_eq!(None, res.map());
    }

    /// Port-added from `branches.zig`'s error surface and logprob path.
    #[test]
    fn resolver_errors_logprobs_and_unstable_branches() {
        let vocab = 11u32;
        let start = 8u64;
        let (tokens, parents, draws, mut choices) = tree_shape(start);
        let mut res = Resolver::default();
        let mut ch = OracleChains {
            vocab,
            drops: 0,
            runs: 0,
            unstable_second: false,
            unstable_seen: false,
        };
        let mut logrows = Vec::new();
        let mut no_tree = Segment {
            slot: 0,
            start,
            tokens: &tokens,
            parents: None,
            draws: &draws,
            sampling: None,
            logprobs: None,
            logrows: &mut logrows,
        };
        assert_eq!(
            Err(BranchError::NoTree),
            res.window(&mut ch, &mut no_tree, &mut choices)
        );
        // bad rows: empty, wrong parents length, short choices
        let empty_tokens: Vec<u32> = Vec::new();
        let mut empty_rows = Vec::new();
        let mut bad_rows = Segment {
            slot: 0,
            start,
            tokens: &empty_tokens,
            parents: Some(&parents),
            draws: &draws,
            sampling: None,
            logprobs: None,
            logrows: &mut empty_rows,
        };
        assert_eq!(
            Err(BranchError::TreeRows),
            res.window(&mut ch, &mut bad_rows, &mut choices)
        );
        // bad parents: root parent not -1, and child parent >= row
        for bad in [
            vec![-1i32, 0, 0, 1, 1, 0, 3, 2, 8],
            vec![-1i32, 0, 2, 1, 1, 0, 3, 2, 5],
            vec![0i32, 0, 0, 1, 1, 0, 3, 2, 5],
            vec![-1i32, 1, 0, 1, 1, 0, 3, 2, 5],
        ] {
            let seg = Segment {
                slot: 0,
                start,
                tokens: &tokens,
                parents: Some(&bad),
                draws: &draws,
                sampling: None,
                logprobs: None,
                logrows: &mut logrows,
            };
            assert_eq!(
                Err(BranchError::TreeParents),
                res.window(&mut ch, &mut { seg }, &mut choices)
            );
        }
        // bad draws: child is not exactly parent draw + 1
        let mut bad_draws = draws.clone();
        bad_draws[3] += 1;
        let seg = Segment {
            slot: 0,
            start,
            tokens: &tokens,
            parents: Some(&parents),
            draws: &bad_draws,
            sampling: None,
            logprobs: None,
            logrows: &mut logrows,
        };
        assert_eq!(
            Err(BranchError::TreeDraws),
            res.window(&mut ch, &mut { seg }, &mut choices)
        );
        // logprob row length mismatch and unsupported scored callback
        let seg = Segment {
            slot: 0,
            start,
            tokens: &tokens,
            parents: Some(&parents),
            draws: &draws,
            sampling: None,
            logprobs: Some(5),
            logrows: &mut logrows,
        };
        assert_eq!(
            Err(BranchError::LogprobRow),
            res.window(&mut ch, &mut { seg }, &mut choices)
        );
        let mut scored_logrows = vec![LogprobRow::default(); tokens.len()];
        let seg = Segment {
            slot: 0,
            start,
            tokens: &tokens,
            parents: Some(&parents),
            draws: &draws,
            sampling: None,
            logprobs: Some(5),
            logrows: &mut scored_logrows,
        };
        assert_eq!(
            Err(BranchError::LogprobsUnsupported),
            res.window(&mut ch, &mut { seg }, &mut choices)
        );
        // a stable window then a changed re-run of held rows refuses BranchUnstable
        let mut ok_ch = OracleChains {
            vocab,
            drops: 0,
            runs: 0,
            unstable_second: false,
            unstable_seen: false,
        };
        let seg = Segment {
            slot: 0,
            start,
            tokens: &tokens,
            parents: Some(&parents),
            draws: &draws,
            sampling: None,
            logprobs: None,
            logrows: &mut logrows,
        };
        res.window(&mut ok_ch, &mut { seg }, &mut choices).unwrap();
        assert_eq!(Err(BranchError::NotResolved), res.keep(&[]));
        let mut bad_path = vec![0u32, 2];
        if res.of[2] == 1 {
            bad_path = vec![0, 5];
        }
        assert_eq!(Err(BranchError::NotResolved), res.keep(&bad_path));
        // the tree shape branches behind held=2, so a changed root choice on
        // the second chain refuses BranchUnstable
        let branchy_tokens = tokens.clone();
        let mut branchy = Resolver::default();
        let mut stable = OracleChains {
            vocab,
            drops: 0,
            runs: 0,
            unstable_second: false,
            unstable_seen: false,
        };
        let mut bc = vec![0u32; tokens.len()];
        let seg = Segment {
            slot: 0,
            start,
            tokens: &branchy_tokens,
            parents: Some(&parents),
            draws: &draws,
            sampling: None,
            logprobs: None,
            logrows: &mut logrows,
        };
        branchy.window(&mut stable, &mut { seg }, &mut bc).unwrap();
        assert!(branchy.stats.chains > 1 && branchy.stats.deep > 0);
        assert_eq!(branchy.map().unwrap()[4], 2);
        let mut unstable = OracleChains {
            vocab,
            drops: 0,
            runs: 0,
            unstable_second: true,
            unstable_seen: false,
        };
        let mut un = vec![0u32; tokens.len()];
        let seg = Segment {
            slot: 0,
            start,
            tokens: &branchy_tokens,
            parents: Some(&parents),
            draws: &draws,
            sampling: None,
            logprobs: None,
            logrows: &mut logrows,
        };
        assert_eq!(
            Err(BranchError::BranchUnstable),
            branchy.window(&mut unstable, &mut { seg }, &mut un)
        );
    }
}
