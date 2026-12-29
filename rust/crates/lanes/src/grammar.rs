//! Structured output: a stream's grammar walk over the matcher's mask words.
//!
//! Port of `zig/src/core/lanes/grammar.zig` (596 lines): the `Rules` a matcher
//! serves, the reply `Constraint` with its budget and window walk, the
//! `libtfgrammar` compiler/matcher FFI, and the `Sequence` test grammar. The
//! optional timing profile (`grammar_time.zig`) is not ported; it only records
//! durations.

/// The grammar walk's refusals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// The library refused, or a test grammar lost its place.
    Grammar,
    /// The next row allows nothing: a dead grammar, never a draw.
    GrammarDeadEnd,
    /// The matcher has no budget support.
    GrammarBudgetUnsupported,
    /// The libtfgrammar library was not found.
    NoGrammarLibrary,
    /// The library refused the tokenizer or the compiler handle.
    GrammarSetup,
    /// A test matcher's injected failure, carried by its upstream error name.
    Other(&'static str),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::Grammar => "Grammar",
            Error::GrammarDeadEnd => "GrammarDeadEnd",
            Error::GrammarBudgetUnsupported => "GrammarBudgetUnsupported",
            Error::NoGrammarLibrary => "NoGrammarLibrary",
            Error::GrammarSetup => "GrammarSetup",
            Error::Other(name) => name,
        })
    }
}

impl std::error::Error for Error {}

/// A grammar matcher as the round loop drives it: xgrammar's, or a test's.
///
/// Upstream: `grammar.zig:202  pub const Rules` (its vtable at
/// `grammar.zig:208`). The port keeps the same operations as a trait; the
/// matcher stays behind it.
pub trait Rules {
    /// Whether the grammar takes `token` next (it then has); a rejected token
    /// leaves it where it was.
    fn accept(&mut self, token: u32) -> Result<bool, Error>;
    /// Undo the last `n` accepted tokens.
    fn rollback(&mut self, n: usize) -> Result<(), Error>;
    /// The grammar has taken its stop token.
    fn terminated(&self) -> bool;
    /// The next token's allowed bits (token t: bit t % 32 of word t / 32).
    fn fill(&mut self, words: &mut [u32]) -> Result<(), Error>;
    /// Tokens spelling the text the grammar forces from here (none where it
    /// branches); the matcher stays put.
    fn drafts(&mut self, out: &mut [u32]) -> Result<usize, Error>;
    /// Clear bits after which no reply completes in `left` draws (empty
    /// `words`: arm); false where not covered.
    fn budget(&mut self, _words: &mut [u32], _left: u32) -> Result<bool, Error> {
        Ok(false)
    }
    /// Distinct matchers can be walked concurrently, including accept,
    /// rollback, drafts and budget (upstream `Rules.parallel_walk`).
    fn parallel_walk(&self) -> bool {
        false
    }
    /// An identity for `Rules.ptr` aliasing checks (0: no key exposed).
    fn rules_key(&self) -> usize {
        0
    }
}

/// A window as the grammar keeps it: the rows an accepted path can use, in
/// window order, and their bits.
///
/// Upstream: `grammar.zig:225  pub const Window`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Window {
    /// The kept rows' indices in the planned window (row 0, the pending token,
    /// always).
    pub rows: Vec<u32>,
    /// Each kept row's parent among the kept rows (row 0: -1).
    pub parents: Vec<i32>,
    /// Each row's allowed bits, kept rows then `extra` (all set where
    /// unconstrained); empty: none.
    pub masks: Vec<u32>,
    /// The grammar's own drafts after a chain's last kept row.
    pub extra: Vec<u32>,
}

/// One reply's grammar at its committed tokens.
///
/// Upstream: `grammar.zig:235  pub const Constraint`. The optional timing
/// profile (`grammar_time.zig`) is not ported; it only records durations.
pub struct Constraint {
    /// A borrowed timing profile while a constraining walk runs (upstream
    /// `Constraint.profile`); null outside `grammar_time::window`.
    pub(crate) profile: Option<*mut crate::grammar_time::Profile>,
    rules: Box<dyn Rules>,
    words: usize,
    /// With thinking on, the grammar starts at the token after this one.
    after: Option<u32>,
    active: bool,
    budget: Option<Budget>,
}

/// The reply's token limits as the stream counts them, and the tokens it has
/// committed.
///
/// Upstream: `grammar.zig:243  pub const Budget`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Budget {
    pub max_new: u32,
    /// Tokens after think_end at most (0: max_new alone).
    pub answer_max: u32,
    pub think_end: i64,
    pub followed: u32,
    /// `followed` just after the first think_end.
    pub answer_from: Option<u32>,
}

impl Constraint {
    /// A constraint at `rules`, whose rows hold `words` mask words; `after` is
    /// the think-end token when thinking is on.
    ///
    /// Upstream: `grammar.zig:252  pub fn init`.
    pub fn init(rules: Box<dyn Rules>, words: usize, after: Option<u32>) -> Constraint {
        Constraint {
            profile: None,
            rules,
            words,
            after,
            active: after.is_none(),
            budget: None,
        }
    }

    /// Turn the budget on before the first token (the stream then sets the
    /// limits); refused where not covered.
    ///
    /// Upstream: `grammar.zig:257  pub fn arm`.
    ///
    /// # Errors
    /// [`Error::GrammarBudgetUnsupported`] when the matcher has no budget.
    pub fn arm(&mut self) -> Result<(), Error> {
        if !self.rules.budget(&mut [], 0)? {
            return Err(Error::GrammarBudgetUnsupported);
        }
        self.budget = Some(Budget::default());
        Ok(())
    }

    /// The reply's token limits, for the stream to set after arming.
    pub fn budget_mut(&mut self) -> Option<&mut Budget> {
        self.budget.as_mut()
    }

    /// The think-end token the grammar waits for, when thinking is on
    /// (stream.zig:306 reads it).
    #[must_use]
    pub fn after(&self) -> Option<u32> {
        self.after
    }

    /// Whether a timing profile is currently borrowed.
    #[must_use]
    pub fn profile_active(&self) -> bool {
        self.profile.is_some()
    }

    /// Upstream `Rules.parallel_walk`.
    #[must_use]
    pub fn parallel_walk(&self) -> bool {
        self.rules.parallel_walk()
    }

    /// Upstream `Rules.ptr` identity.
    #[must_use]
    pub fn rules_key(&self) -> usize {
        self.rules.rules_key()
    }

    /// Draws the reply may still make at the row `depth` past the matcher,
    /// itself included; None without a budget.
    ///
    /// Upstream: `grammar.zig:264  fn leftAt`.
    fn left_at(&self, depth: usize, opened: Option<usize>) -> Option<u32> {
        let b = self.budget?;
        let at = i64::from(b.followed) + depth as i64;
        let mut left = i64::from(b.max_new) - at;
        let from: Option<i64> = b
            .answer_from
            .map(i64::from)
            .or_else(|| opened.map(|o| i64::from(b.followed) + o as i64));
        if b.answer_max > 0 {
            if let Some(f) = from {
                left = left.min(i64::from(b.answer_max) - (at - f));
            }
        }
        Some(left.clamp(0, i64::from(i32::MAX)) as u32)
    }

    /// A planned row's token closes the think block for the budget's answer
    /// limit (once, before it has closed).
    ///
    /// Upstream: `grammar.zig:276  fn opens`.
    fn opens(&self, token: u32) -> bool {
        match self.budget {
            Some(b) => b.answer_from.is_none() && i64::from(token) == b.think_end,
            None => false,
        }
    }

    /// Whether the grammar is following tokens (upstream's public `active`
    /// field).
    pub fn active(&self) -> bool {
        self.active
    }

    /// Set the active state (upstream's public `active` field).
    pub fn set_active(&mut self, active: bool) {
        self.active = active;
    }

    /// Undo the last `n` accepted tokens (the matcher's rollback).
    ///
    /// # Errors
    /// The matcher's refusal.
    pub fn rollback(&mut self, n: usize) -> Result<(), Error> {
        self.rules.rollback(n)
    }

    /// The grammar has taken its stop token: the reply is complete.
    ///
    /// Upstream: `grammar.zig:287  pub fn finished`.
    pub fn finished(&self) -> bool {
        self.active && self.rules.terminated()
    }

    /// Follow a committed token; false when the grammar rejects it (each is
    /// chosen under its mask, forced ones aside).
    ///
    /// Upstream: `grammar.zig:292  pub fn follow`.
    ///
    /// # Errors
    /// The matcher's refusal.
    pub fn follow(&mut self, token: u32) -> Result<bool, Error> {
        let ok = self.take(token)?;
        if ok {
            if let Some(b) = &mut self.budget {
                b.followed += 1;
                if b.answer_from.is_none() && i64::from(token) == b.think_end {
                    b.answer_from = Some(b.followed);
                }
            }
        }
        Ok(ok)
    }

    fn take(&mut self, token: u32) -> Result<bool, Error> {
        if !self.active {
            self.active = token == self.after.expect("an inactive grammar has a think end");
            return Ok(true);
        }
        if self.rules.terminated() {
            return Ok(true);
        }
        self.rules.accept(token)
    }

    /// The next token's bits on its own (a first token, or a one-row window);
    /// None when unconstrained.
    ///
    /// Upstream: `grammar.zig:311  pub fn next`.
    ///
    /// # Errors
    /// The matcher's refusal, or [`Error::GrammarDeadEnd`].
    #[expect(
        clippy::should_implement_trait,
        reason = "mirrors upstream Constraint.next; it is fallible and allocates, not an Iterator"
    )]
    pub fn next(&mut self) -> Result<Option<Vec<u32>>, Error> {
        if !self.active || self.finished() {
            return Ok(None);
        }
        let mut bits = vec![0u32; self.words];
        let left = self.left_at(0, None);
        self.fill(&mut bits, left)?;
        Ok(Some(bits))
    }

    /// The next token's bits at the matcher's place; a row that allows nothing
    /// is a dead grammar, never a draw.
    ///
    /// Upstream: `grammar.zig:323  fn fill`.
    fn fill(&mut self, bits: &mut [u32], left: Option<u32>) -> Result<(), Error> {
        let began = match self.profile {
            // Safety: the profile pointer is set by `grammar_time::window` for
            // the duration of this walk and cleared before it returns.
            Some(p) => unsafe { (*p).now() },
            None => 0,
        };
        let result = (|| {
            self.rules.fill(bits)?;
            if let Some(l) = left {
                self.rules.budget(bits, l)?;
            }
            if bits.iter().any(|&w| w != 0) {
                return Ok(());
            }
            Err(Error::GrammarDeadEnd)
        })();
        if let Some(p) = self.profile {
            // Safety: as above; fill runs on the constraint's own walk.
            let p = unsafe { &mut *p };
            p.total.fills += 1;
            p.total.fill_ns += p.since(began);
        }
        result
    }

    /// Rows of `tokens` (row 0 pending) an accepted path can use, with bits;
    /// `forced` keeps rows, unmasked past a miss.
    ///
    /// Upstream: `grammar.zig:333  pub fn window`.
    ///
    /// # Errors
    /// The matcher's refusal, or [`Error::GrammarDeadEnd`].
    pub fn window(
        &mut self,
        tokens: &[u32],
        parents: &[i32],
        forced: bool,
        room: usize,
    ) -> Result<Window, Error> {
        let n = tokens.len();
        let all: Vec<u32> = (0..n as u32).collect();
        let unreached = !self.active
            && self
                .after
                .is_some_and(|after| !tokens[1..].contains(&after));
        if self.finished() || unreached {
            // the reply has ended, or no row reaches the grammar
            return Ok(Window {
                rows: all,
                parents: parents.to_vec(),
                masks: Vec::new(),
                extra: Vec::new(),
            });
        }
        if parents[1..].iter().enumerate().all(|(i, &p)| p == i as i32) {
            return self.chain(tokens, forced, room);
        }
        let mut bits = vec![u32::MAX; n * self.words];
        let mut kept = vec![forced; n];
        kept[0] = true;
        let mut filled = false;
        let active = self.active;
        visit(
            self,
            tokens,
            parents,
            &mut bits,
            &mut kept,
            &mut filled,
            0,
            active,
            0,
            None,
        )?;
        let count = kept.iter().filter(|&&k| k).count();
        let mut rows = Vec::with_capacity(count);
        let mut index = vec![-1i32; n];
        for (r, &k) in kept.iter().enumerate() {
            if !k {
                continue;
            }
            index[r] = rows.len() as i32;
            rows.push(r as u32);
        }
        let out_parents: Vec<i32> = rows
            .iter()
            .map(|&r| {
                if r == 0 {
                    -1
                } else {
                    index[parents[r as usize] as usize]
                }
            })
            .collect();
        let masks = if filled {
            rows.iter()
                .flat_map(|&r| {
                    bits[r as usize * self.words..][..self.words]
                        .iter()
                        .copied()
                })
                .collect()
        } else {
            Vec::new()
        };
        Ok(Window {
            rows,
            parents: out_parents,
            masks,
            extra: Vec::new(),
        })
    }

    /// A chain walked in order, then grown past its last kept row by the
    /// grammar's own drafts up to `room` rows.
    ///
    /// Upstream: `grammar.zig:369  fn chain`.
    fn chain(&mut self, tokens: &[u32], forced: bool, room: usize) -> Result<Window, Error> {
        let mut masks: Vec<u32> = Vec::new();
        let mut taken: usize = 0; // tokens the matcher took for this walk, all rolled back before returning
        let mut active = self.active;
        let mut free = false; // a forced row the grammar rejected: it and the rows after it stay unconstrained
        let mut ended = false; // a planned draft was the stop token: nothing after it is verified
        let mut filled = false;
        let mut opened: Option<usize> = None; // the row whose token closed the think block
        let mut kept: usize = 0;
        while kept < tokens.len() {
            let t = tokens[kept];
            if kept > 0 {
                if opened.is_none() && self.opens(t) {
                    opened = Some(kept);
                }
                if !active {
                    active = Some(t) == self.after;
                } else if !free && self.rules.accept(t)? {
                    taken += 1;
                    if self.rules.terminated() {
                        ended = true;
                        break;
                    }
                } else if forced {
                    free = true;
                } else {
                    break;
                }
            }
            let left = self.left_at(kept, opened);
            masks.resize(masks.len() + self.words, 0);
            let at = masks.len() - self.words;
            if active && !free {
                self.fill(&mut masks[at..], left)?;
                filled = true;
            } else {
                masks[at..].fill(u32::MAX);
            }
            kept += 1;
        }
        let mut extra: Vec<u32> = Vec::new();
        if !forced && !free && !ended && active && room > kept {
            let mut drafts = vec![0u32; room - kept];
            let n = self.rules.drafts(&mut drafts)?;
            for &t in &drafts[..n] {
                if !self.rules.accept(t)? {
                    break;
                }
                taken += 1;
                let left = self.left_at(kept + extra.len(), opened);
                masks.resize(masks.len() + self.words, 0);
                let at = masks.len() - self.words;
                self.fill(&mut masks[at..], left)?;
                extra.push(t);
            }
        }
        self.rules.rollback(taken)?;
        Ok(Window {
            rows: (0..kept as u32).collect(),
            parents: (0..kept as i32).map(|i| i - 1).collect(),
            masks: if filled { masks } else { Vec::new() },
            extra,
        })
    }
}

/// The tree walk: the matcher has taken row r's path (when `active`): fill its
/// bits, then each child's.
///
/// Upstream: `grammar.zig:428  const Walk.visit`.
#[allow(clippy::too_many_arguments)]
fn visit(
    c: &mut Constraint,
    tokens: &[u32],
    parents: &[i32],
    bits: &mut [u32],
    kept: &mut [bool],
    filled: &mut bool,
    r: usize,
    active: bool,
    depth: usize,
    opened: Option<usize>,
) -> Result<(), Error> {
    if active {
        let left = c.left_at(depth, opened);
        let words = c.words;
        c.fill(&mut bits[r * words..][..words], left)?;
        *filled = true;
    }
    for child in 1..parents.len() {
        if parents[child] != r as i32 {
            continue;
        }
        let below = if opened.is_none() && c.opens(tokens[child]) {
            Some(depth + 1)
        } else {
            opened
        };
        if !active {
            kept[child] = true;
            visit(
                c,
                tokens,
                parents,
                bits,
                kept,
                filled,
                child,
                Some(tokens[child]) == c.after,
                depth + 1,
                below,
            )?;
        } else if c.rules.accept(tokens[child])? {
            if !c.rules.terminated() {
                kept[child] = true;
                visit(
                    c,
                    tokens,
                    parents,
                    bits,
                    kept,
                    filled,
                    child,
                    true,
                    depth + 1,
                    below,
                )?;
            }
            c.rules.rollback(1)?;
        } // rejected: forced rows stay, unconstrained (kept and all set from the start)
    }
    Ok(())
}

/// Whether `token` is allowed by a row's bits.
///
/// Upstream: `grammar.zig:455  pub fn allows`.
pub fn allows(bits: &[u32], token: usize) -> bool {
    let word = token / 32;
    word < bits.len() && (bits[word] >> (token % 32)) & 1 == 1
}

/// A test grammar over small ids: the tokens of `want` in order, then `stop`;
/// its drafts are the rest of `want`.
///
/// Upstream: `grammar.zig:458  pub const Sequence`.
#[derive(Debug, Default)]
pub struct Sequence {
    pub want: Vec<u32>,
    pub stop: u32,
    pub at: usize,
    /// `at` before each accepted token, for rollback.
    pub log: Vec<usize>,
}

impl Sequence {
    fn expected(&self) -> Option<u32> {
        if self.at < self.want.len() {
            Some(self.want[self.at])
        } else if self.at == self.want.len() {
            Some(self.stop)
        } else {
            None
        }
    }
}

impl Rules for Sequence {
    fn accept(&mut self, token: u32) -> Result<bool, Error> {
        if self.expected() != Some(token) {
            return Ok(false);
        }
        self.log.push(self.at);
        self.at += 1;
        Ok(true)
    }

    fn rollback(&mut self, n: usize) -> Result<(), Error> {
        for _ in 0..n {
            self.at = self.log.pop().ok_or(Error::Grammar)?;
        }
        Ok(())
    }

    fn terminated(&self) -> bool {
        self.at > self.want.len()
    }

    fn fill(&mut self, words: &mut [u32]) -> Result<(), Error> {
        words.fill(0);
        if let Some(t) = self.expected() {
            words[t as usize / 32] |= 1 << (t % 32);
        }
        Ok(())
    }

    fn drafts(&mut self, out: &mut [u32]) -> Result<usize, Error> {
        let rest = &self.want[self.at.min(self.want.len())..];
        let n = out.len().min(rest.len());
        out[..n].copy_from_slice(&rest[..n]);
        Ok(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    /// The shared handle a walk can inspect after the constraint took the grammar.
    impl Rules for Rc<RefCell<Sequence>> {
        fn accept(&mut self, token: u32) -> Result<bool, Error> {
            self.borrow_mut().accept(token)
        }
        fn rollback(&mut self, n: usize) -> Result<(), Error> {
            self.borrow_mut().rollback(n)
        }
        fn terminated(&self) -> bool {
            self.borrow().terminated()
        }
        fn fill(&mut self, words: &mut [u32]) -> Result<(), Error> {
            self.borrow_mut().fill(words)
        }
        fn drafts(&mut self, out: &mut [u32]) -> Result<usize, Error> {
            self.borrow_mut().drafts(out)
        }
    }

    /// Mirrors grammar.zig:518: a window keeps the drafts the grammar takes,
    /// masks each kept row, and stops after the stop token.
    #[test]
    fn a_window_keeps_taken_drafts_and_stops_after_the_stop_token() {
        let seq = Rc::new(RefCell::new(Sequence {
            want: vec![5, 6, 7],
            stop: 2,
            ..Sequence::default()
        }));
        let mut c = Constraint::init(Box::new(seq.clone()), 1, None);
        // a chain: pending 9 (already followed: the grammar is at 5), drafts 5 6 8 (8 rejected) 7
        let w = c
            .window(&[9, 5, 6, 8, 7], &[-1, 0, 1, 2, 3], false, 1)
            .expect("a chain");
        assert_eq!(w.rows, [0, 1, 2]);
        assert_eq!(w.parents, [-1, 0, 1]);
        assert_eq!(w.masks, [1 << 5, 1 << 6, 1 << 7]);
        assert_eq!(seq.borrow().at, 0); // the walk rolled back
        // a tree: two branches from the pending row, one taken; the stop token's row is not verified
        assert!(c.follow(5).expect("accepted"));
        assert!(c.follow(6).expect("accepted"));
        let t = c
            .window(&[9, 4, 7, 2, 3], &[-1, 0, 0, 2, 3], false, 1)
            .expect("a tree");
        assert_eq!(t.rows, [0, 2]);
        assert_eq!(t.masks, [1 << 7, 1 << 2]);
        // forced rows all stay; the row after a rejected forced token is unconstrained
        let f = c.window(&[9, 4, 3], &[-1, 0, 1], true, 8).expect("forced");
        assert_eq!(f.rows, [0, 1, 2]);
        assert_eq!(f.masks, [1 << 7, u32::MAX, u32::MAX]);
    }

    /// Mirrors grammar.zig:543: with thinking on the grammar starts after the
    /// think end, and rows before it are unconstrained.
    #[test]
    fn thinking_starts_the_grammar_after_the_think_end() {
        let seq = Rc::new(RefCell::new(Sequence {
            want: vec![5],
            stop: 2,
            ..Sequence::default()
        }));
        let mut c = Constraint::init(Box::new(seq), 1, Some(30));
        assert_eq!(c.next().expect("no bits"), None);
        let none = c
            .window(&[9, 10, 11], &[-1, 0, 1], false, 1)
            .expect("unreached");
        assert_eq!(none.masks.len(), 0);
        // drafts 30 (the think end), then 5 and 4 (rejected)
        let w = c
            .window(&[9, 30, 5, 4], &[-1, 0, 1, 2], false, 1)
            .expect("a chain");
        assert_eq!(w.rows, [0, 1, 2]);
        assert_eq!(w.masks, [u32::MAX, 1 << 5, 1 << 2]);
        assert!(c.follow(30).expect("the think end"));
        assert!(c.active);
        assert!(!c.follow(4).expect("rejected"));
        assert!(c.follow(5).expect("accepted"));
        assert!(c.follow(2).expect("stop"));
        assert!(c.finished());
    }

    /// Mirrors grammar.zig:565: a chain grows past its last kept row with the
    /// grammar's own drafts, never past the stop token or the room.
    #[test]
    fn a_chain_grows_with_the_grammars_drafts() {
        let seq = Rc::new(RefCell::new(Sequence {
            want: vec![5, 6, 7, 8],
            stop: 2,
            ..Sequence::default()
        }));
        let mut c = Constraint::init(Box::new(seq.clone()), 1, None);
        // the head's 5 is kept and its 4 cut: the grammar drafts 6 and 7 in the four rows of room
        let w = c
            .window(&[9, 5, 4], &[-1, 0, 1], false, 4)
            .expect("a chain");
        assert_eq!(w.rows, [0, 1]);
        assert_eq!(w.extra, [6, 7]);
        assert_eq!(w.masks, [1 << 5, 1 << 6, 1 << 7, 1 << 8]);
        assert_eq!(seq.borrow().at, 0);
        // with no drafts at all the grammar drafts the rest of its text; its stop token is the last row's draw, not a row
        let g = c.window(&[9], &[-1], false, 16).expect("a chain");
        assert_eq!(g.extra, [5, 6, 7, 8]);
        assert_eq!(g.masks, [1 << 5, 1 << 6, 1 << 7, 1 << 8, 1 << 2]);
        // forced rows never grow
        let f = c.window(&[9, 5], &[-1, 0], true, 16).expect("forced");
        assert_eq!(f.extra.len(), 0);
    }

    /// A mask's word bounds the token.
    #[test]
    fn allows_reads_the_tokens_word_and_bit() {
        assert!(allows(&[1 << 5], 5));
        assert!(!allows(&[1 << 5], 6));
        assert!(!allows(&[], 0));
        assert!(!allows(&[u32::MAX], 32));
        assert!(allows(&[0, 1], 32));
    }
}

// ---- the libtfgrammar half (grammar.zig:1-160) ----

use crate::grammar_readiness::{self, Status};
use std::ffi::{c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// libtfgrammar's entry points (grammar.zig:8 Fns).
#[derive(Clone, Copy)]
struct Fns {
    open: OpenFn,
    close: CloseFn,
    words: WordsFn,
    compile: CompileFn,
    free: FreeFn,
    matcher: MatcherFn,
    matcher_free: MatcherFreeFn,
    accept: AcceptFn,
    rollback: RollbackFn,
    terminated: TerminatedFn,
    fill: FillFn,
    drafts: DraftsFn,
    // grammar_budget's entries: optional, so a library built before them still serves everything else
    budget: Option<BudgetFn>,
    budget_ready: Option<StatusFn>,
    budget_status: Option<StatusFn>,
}

type OpenFn =
    unsafe extern "C" fn(*const u8, usize, c_int, *const i32, c_int, *mut u8, usize) -> *mut c_void;
type CloseFn = unsafe extern "C" fn(*mut c_void);
type WordsFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type CompileFn =
    unsafe extern "C" fn(*mut c_void, c_int, *const u8, usize, *mut u8, usize) -> *mut c_void;
type FreeFn = unsafe extern "C" fn(*mut c_void);
type MatcherFn = unsafe extern "C" fn(*mut c_void) -> *mut c_void;
type MatcherFreeFn = unsafe extern "C" fn(*mut c_void);
type AcceptFn = unsafe extern "C" fn(*mut c_void, i32) -> c_int;
type RollbackFn = unsafe extern "C" fn(*mut c_void, c_int) -> c_int;
type TerminatedFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type FillFn = unsafe extern "C" fn(*mut c_void, *mut i32, c_int) -> c_int;
type DraftsFn = unsafe extern "C" fn(*mut c_void, *mut i32, c_int) -> c_int;
type BudgetFn = unsafe extern "C" fn(*mut c_void, *mut i32, c_int, c_int) -> c_int;
type StatusFn = unsafe extern "C" fn(*mut c_void) -> c_int;

/// The library's file name, for the refusal when it cannot be loaded.
///
/// Upstream: `grammar.zig:72  pub const library`.
#[cfg(target_os = "macos")]
pub const LIBRARY: &str = "libtfgrammar.dylib";
#[cfg(target_os = "windows")]
pub const LIBRARY: &str = "tfgrammar.dll";
#[cfg(not(any(target_os = "macos", target_os = "windows")))]
pub const LIBRARY: &str = "libtfgrammar.so";

/// libtfgrammar's kinds in order: structural_tag is xgrammar's JSON form (a
/// tool call's markup around its arguments).
///
/// Upstream: `grammar.zig:78  pub const Kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Kind {
    Json,
    JsonSchema,
    Regex,
    Choice,
    Grammar,
    StructuralTag,
}

impl Kind {
    /// The library kind a request's structure names (upstream
    /// `lane_host.zig:456`'s `@fromBackingInt` over `engine_api.Structure.kind`;
    /// both enums keep the same order).
    #[must_use]
    pub fn from_structure(kind: tensorfold_engine::StructureKind) -> Kind {
        match kind {
            tensorfold_engine::StructureKind::Json => Kind::Json,
            tensorfold_engine::StructureKind::JsonSchema => Kind::JsonSchema,
            tensorfold_engine::StructureKind::Regex => Kind::Regex,
            tensorfold_engine::StructureKind::Choice => Kind::Choice,
            tensorfold_engine::StructureKind::Grammar => Kind::Grammar,
            tensorfold_engine::StructureKind::StructuralTag => Kind::StructuralTag,
        }
    }
}

struct LibState {
    lib: Option<Fns>,
    failed: bool,
}

/// The library from the server's ../lib (an archive's lib, zig build
/// grammar's), beside it, else the loader's path.
///
/// Upstream: `grammar.zig:37  fn load`.
fn load() -> Option<Fns> {
    static LIB: Mutex<LibState> = Mutex::new(LibState {
        lib: None,
        failed: false,
    });
    let mut state = LIB.lock().expect("the grammar library lock");
    if let Some(l) = state.lib {
        return Some(l);
    }
    if state.failed {
        return None;
    }
    state.failed = true;
    let mut names: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            names.push(dir.join("..").join("lib").join(LIBRARY));
            names.push(dir.join(LIBRARY));
        }
    }
    names.push(PathBuf::from(LIBRARY));
    for name in names {
        if let Some(f) = open_library(&name) {
            state.failed = false;
            state.lib = Some(f);
            return Some(f);
        }
    }
    None
}

#[cfg(unix)]
unsafe extern "C" {
    fn dlopen(path: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
}

/// The platform loader's `RTLD_NOW` (2 on Unix).
#[cfg(unix)]
const RTLD_NOW: c_int = 2;

/// One library's table, every `tfg_<field>` entry resolved.
#[cfg(unix)]
fn open_library(path: &Path) -> Option<Fns> {
    let name = std::ffi::CString::new(path.to_str()?).ok()?;
    // SAFETY: `name` is a live NUL-terminated path; dlopen returns a handle or null.
    let lib = unsafe { dlopen(name.as_ptr(), RTLD_NOW) };
    if lib.is_null() {
        return None;
    }
    let sym = |field: &str| -> Option<*mut c_void> {
        let field = std::ffi::CString::new(format!("tfg_{field}")).ok()?;
        // SAFETY: lib is the live handle dlopen returned and field is NUL-terminated.
        let raw = unsafe { dlsym(lib, field.as_ptr()) };
        if raw.is_null() { None } else { Some(raw) }
    };
    macro_rules! required {
        ($name:literal, $ty:ty) => {{
            let raw = sym($name)?;
            // SAFETY: dlsym returned the library's non-null `tfg_<name>` export, whose C
            // signature is the one this type spells (the library's own header).
            unsafe { std::mem::transmute::<*mut c_void, $ty>(raw) }
        }};
    }
    macro_rules! optional {
        ($name:literal, $ty:ty) => {
            sym($name).map(|raw| {
                // SAFETY: as `required`: a non-null export of this exact C signature.
                unsafe { std::mem::transmute::<*mut c_void, $ty>(raw) }
            })
        };
    }
    Some(Fns {
        open: required!("open", OpenFn),
        close: required!("close", CloseFn),
        words: required!("words", WordsFn),
        compile: required!("compile", CompileFn),
        free: required!("free", FreeFn),
        matcher: required!("matcher", MatcherFn),
        matcher_free: required!("matcher_free", MatcherFreeFn),
        accept: required!("accept", AcceptFn),
        rollback: required!("rollback", RollbackFn),
        terminated: required!("terminated", TerminatedFn),
        fill: required!("fill", FillFn),
        drafts: required!("drafts", DraftsFn),
        budget: optional!("budget", BudgetFn),
        budget_ready: optional!("budget_ready", StatusFn),
        budget_status: optional!("budget_status", StatusFn),
    })
}

/// The loader is not ported past Unix: elsewhere there is no library.
#[cfg(not(unix))]
fn open_library(_path: &Path) -> Option<Fns> {
    None
}

/// One tokenizer's grammar compiler; compiled grammars are cached by their
/// text (xgrammar's cache).
///
/// Upstream: `grammar.zig:81  pub const Compiler`. The library handle closes
/// when the compiler drops (upstream's `defer c.close()`).
pub struct Compiler {
    f: Fns,
    h: *mut c_void,
    words: usize,
}

impl Compiler {
    /// `tokenizer_json`: tokenizer.json's text; `vocab`: the logits' width;
    /// `stops`: the model's eos ids.
    ///
    /// Upstream: `grammar.zig:87  pub fn open`.
    ///
    /// # Errors
    /// [`Error::NoGrammarLibrary`] without the library, and
    /// [`Error::GrammarSetup`] when it refuses the tokenizer.
    pub fn open(
        tokenizer_json: &[u8],
        vocab: u32,
        stops: &[u32],
        err: &mut [u8; 512],
    ) -> Result<Compiler, Error> {
        let f = load().ok_or(Error::NoGrammarLibrary)?;
        err[0] = 0;
        // SAFETY: the entry takes the tokenizer text, the vocabulary width, the
        // stop ids and an error buffer it writes at most `err.len()` bytes to;
        // every pointer is to a live slice for the call and `f` is the loaded table.
        let h = unsafe {
            (f.open)(
                tokenizer_json.as_ptr(),
                tokenizer_json.len(),
                vocab as c_int,
                stops.as_ptr().cast(),
                stops.len() as c_int,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if h.is_null() {
            return Err(Error::GrammarSetup);
        }
        // SAFETY: h is a live compiler handle from this library, and `words`
        // only reads it.
        let words = unsafe { (f.words)(h) };
        let words = usize::try_from(words).map_err(|_| Error::GrammarSetup)?;
        Ok(Compiler { f, h, words })
    }

    /// The compiled grammar, or [`Error::Grammar`] with xgrammar's words in
    /// `err`; no lock: the library bounds the wait.
    ///
    /// Upstream: `grammar.zig:99  pub fn compile`.
    ///
    /// # Errors
    /// [`Error::Grammar`] when the library refuses the text.
    pub fn compile(&self, kind: Kind, text: &[u8], err: &mut [u8; 512]) -> Result<Compiled, Error> {
        err[0] = 0;
        // SAFETY: h is live; text is a borrowed slice valid for the call; err is
        // a writable buffer of the length passed.
        let g = unsafe {
            (self.f.compile)(
                self.h,
                kind as c_int,
                text.as_ptr(),
                text.len(),
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if g.is_null() {
            return Err(Error::Grammar);
        }
        Ok(Compiled { f: self.f, h: g })
    }

    /// A fresh reply's grammar over `text`, starting after `after` when
    /// thinking is on.
    ///
    /// Upstream: `grammar.zig:107  pub fn constraint`.
    ///
    /// # Errors
    /// [`Error::Grammar`] when the library refuses the text.
    pub fn constraint(
        &self,
        kind: Kind,
        text: &[u8],
        after: Option<u32>,
    ) -> Result<Constraint, Error> {
        let mut err = [0u8; 512];
        let g = self.compile(kind, text, &mut err)?;
        self.constrained(&g, after)
    }

    /// A fresh reply's grammar from one compiled already: no compile and no
    /// lock; `g` stays the caller's.
    ///
    /// Upstream: `grammar.zig:115  pub fn constrained`.
    ///
    /// # Errors
    /// [`Error::Grammar`] when the library cannot make a matcher.
    pub fn constrained(&self, g: &Compiled, after: Option<u32>) -> Result<Constraint, Error> {
        let m = g.matcher()?;
        Ok(Constraint::init(Box::new(m), self.words, after))
    }
}

impl Drop for Compiler {
    fn drop(&mut self) {
        // SAFETY: h is the live compiler handle this Compiler owns, closed once.
        unsafe { (self.f.close)(self.h) }
    }
}

/// One compiled grammar.
///
/// Upstream: `grammar.zig:124  pub const Compiled`. The handle frees on drop
/// (upstream's `defer g.free()`).
pub struct Compiled {
    f: Fns,
    h: *mut c_void,
}

impl Compiled {
    /// A fresh matcher over this grammar.
    ///
    /// Upstream: `grammar.zig:135  pub fn matcher`.
    ///
    /// # Errors
    /// [`Error::Grammar`] when the library cannot make one.
    pub fn matcher(&self) -> Result<LibMatcher, Error> {
        // SAFETY: h is a live compiled grammar; matcher returns a new handle or null.
        let m = unsafe { (self.f.matcher)(self.h) };
        if m.is_null() {
            return Err(Error::Grammar);
        }
        Ok(LibMatcher { f: self.f, h: m })
    }

    /// grammar_budget's tables explored for this grammar (once, the library
    /// keeps them): false where not covered.
    ///
    /// Upstream: `grammar.zig:140  pub fn budgetReady`.
    ///
    /// # Errors
    /// [`Error::Grammar`] for an unknown readiness code.
    pub fn budget_ready(&self) -> Result<bool, Error> {
        Ok(self.budget_readiness()? == Status::Ready)
    }

    /// Whether the loaded library exposes either budget readiness hook (the
    /// current `budget_status` or the older `budget_ready`).
    ///
    /// Upstream: `grammar_budget.zig:5  if (g.f.budget_ready == null and g.f.budget_status == null)`.
    pub fn has_budget_hook(&self) -> bool {
        self.f.budget_status.is_some() || self.f.budget_ready.is_some()
    }

    /// The same, retaining extended resource, deadline and slot causes when
    /// the runtime supports them.
    ///
    /// Upstream: `grammar.zig:145  pub fn budgetReadiness`.
    ///
    /// # Errors
    /// [`Error::Grammar`] for an unknown readiness code.
    pub fn budget_readiness(&self) -> Result<Status, Error> {
        let Some(status) = self.f.budget_status.or(self.f.budget_ready) else {
            return Ok(Status::Uncovered);
        };
        // SAFETY: h is a live compiled grammar and `status` only reads it.
        grammar_readiness::decode(unsafe { status(self.h) }).map_err(|_| Error::Grammar)
    }
}

impl Drop for Compiled {
    fn drop(&mut self) {
        // SAFETY: h is the live compiled handle this Compiled owns, freed once.
        unsafe { (self.f.free)(self.h) }
    }
}

/// A library matcher as the round loop drives it.
///
/// Upstream: `grammar.zig:149  pub const Matcher`. The handle frees on drop.
pub struct LibMatcher {
    f: Fns,
    h: *mut c_void,
}

impl Drop for LibMatcher {
    fn drop(&mut self) {
        // SAFETY: h is the live matcher handle this LibMatcher owns, freed once.
        unsafe { (self.f.matcher_free)(self.h) }
    }
}

impl Rules for LibMatcher {
    fn accept(&mut self, token: u32) -> Result<bool, Error> {
        // SAFETY: h is a live matcher handle; accept takes one token id.
        match unsafe { (self.f.accept)(self.h, token as c_int) } {
            1 => Ok(true),
            0 => Ok(false),
            _ => Err(Error::Grammar),
        }
    }

    fn rollback(&mut self, n: usize) -> Result<(), Error> {
        if n == 0 {
            return Ok(());
        }
        let n = c_int::try_from(n).map_err(|_| Error::Grammar)?;
        // SAFETY: h is a live matcher handle; rollback takes how many accepted tokens to undo.
        if unsafe { (self.f.rollback)(self.h, n) } != 0 {
            return Err(Error::Grammar);
        }
        Ok(())
    }

    fn terminated(&self) -> bool {
        // SAFETY: h is a live matcher handle; terminated only reads it.
        unsafe { (self.f.terminated)(self.h) == 1 }
    }

    fn fill(&mut self, words: &mut [u32]) -> Result<(), Error> {
        let n = c_int::try_from(words.len()).map_err(|_| Error::Grammar)?;
        // SAFETY: h is live and the library writes at most `n` i32 words into
        // the buffer; the mask's words are u32 bit patterns of the same width.
        if unsafe { (self.f.fill)(self.h, words.as_mut_ptr().cast(), n) } != 0 {
            return Err(Error::Grammar);
        }
        Ok(())
    }

    fn drafts(&mut self, out: &mut [u32]) -> Result<usize, Error> {
        let n = c_int::try_from(out.len()).map_err(|_| Error::Grammar)?;
        // SAFETY: h is live and the library writes at most `n` i32 words into
        // the buffer; the drafts are u32 ids of the same width.
        let got = unsafe { (self.f.drafts)(self.h, out.as_mut_ptr().cast(), n) };
        usize::try_from(got).map_err(|_| Error::Grammar)
    }

    fn parallel_walk(&self) -> bool {
        true
    }

    fn rules_key(&self) -> usize {
        self.h as usize
    }

    fn budget(&mut self, words: &mut [u32], left: u32) -> Result<bool, Error> {
        let Some(budget) = self.f.budget else {
            return Ok(false);
        };
        let n = c_int::try_from(words.len()).map_err(|_| Error::Grammar)?;
        let left = c_int::try_from(left).unwrap_or(c_int::MAX);
        // SAFETY: h is live and the library writes at most `n` i32 words into
        // the buffer; `left` is a bounded draw count.
        match unsafe { budget(self.h, words.as_mut_ptr().cast(), n, left) } {
            0 => Ok(true),
            1 => Ok(false),
            _ => Err(Error::Grammar),
        }
    }
}

#[cfg(test)]
pub(crate) mod ffi_tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    // The stand-in libtfgrammar (grammar_fake.zig): each grammar allows its own
    // token pattern, and compiles and frees are counted. The tests that read the
    // counters take FAKE_LOCK, since Rust runs tests in parallel while upstream's
    // runner is sequential.
    static FAKE_LOCK: Mutex<()> = Mutex::new(());
    static COMPILES: AtomicUsize = AtomicUsize::new(0);
    static FREES: AtomicUsize = AtomicUsize::new(0);

    /// Grammar `g` at step `k` allows token t when (t + g + k) % 3 == 0.
    #[derive(Clone, Copy)]
    struct State {
        g: usize,
        k: usize,
    }

    unsafe extern "C" fn fake_compile(
        _: *mut c_void,
        kind: c_int,
        text: *const u8,
        len: usize,
        err: *mut u8,
        _: usize,
    ) -> *mut c_void {
        // SAFETY: the FFI contract passes `len` readable bytes and a writable error buffer.
        let text = unsafe { std::slice::from_raw_parts(text, len) };
        if text == b"bad" {
            // SAFETY: the error buffer holds at least one byte.
            unsafe { *err = 0 };
            return std::ptr::null_mut();
        }
        COMPILES.fetch_add(1, Ordering::Relaxed);
        (1 + kind as usize * 1000 + len) as *mut c_void
    }

    unsafe extern "C" fn fake_free(_: *mut c_void) {
        FREES.fetch_add(1, Ordering::Relaxed);
    }

    unsafe extern "C" fn fake_matcher(g: *mut c_void) -> *mut c_void {
        Box::into_raw(Box::new(State {
            g: g as usize,
            k: 0,
        })) as *mut c_void
    }

    unsafe extern "C" fn fake_matcher_free(m: *mut c_void) {
        // SAFETY: m came from fake_matcher's Box::into_raw and is freed once.
        drop(unsafe { Box::from_raw(m as *mut State) });
    }

    unsafe extern "C" fn fake_accept(p: *mut c_void, token: i32) -> c_int {
        // SAFETY: p is a live State from fake_matcher.
        let m = unsafe { &mut *(p as *mut State) };
        if (token as usize + m.g + m.k) % 3 != 0 {
            return 0;
        }
        m.k += 1;
        1
    }

    unsafe extern "C" fn fake_rollback(p: *mut c_void, n: c_int) -> c_int {
        // SAFETY: p is a live State from fake_matcher.
        let m = unsafe { &mut *(p as *mut State) };
        m.k -= n as usize;
        0
    }

    unsafe extern "C" fn fake_terminated(_: *mut c_void) -> c_int {
        0
    }

    unsafe extern "C" fn fake_fill(p: *mut c_void, words: *mut i32, n: c_int) -> c_int {
        // SAFETY: p is a live State and the library writes at most `n` words.
        let m = unsafe { &*(p as *const State) };
        for w in 0..n as usize {
            let mut bits: u32 = 0;
            for b in 0..32 {
                if (w * 32 + b + m.g + m.k) % 3 == 0 {
                    bits |= 1 << b;
                }
            }
            // SAFETY: w is below the `n` words the caller passed.
            unsafe { *words.add(w) = bits as i32 };
        }
        0
    }

    unsafe extern "C" fn fake_drafts(_: *mut c_void, _: *mut i32, _: c_int) -> c_int {
        0
    }

    unsafe extern "C" fn fake_budget(_: *mut c_void, _: *mut i32, _: c_int, _: c_int) -> c_int {
        0
    }

    unsafe extern "C" fn fake_budget_ready(_: *mut c_void) -> c_int {
        1
    }

    unsafe extern "C" fn fake_unused(_: *mut c_void) {}

    unsafe extern "C" fn fake_open(
        _: *const u8,
        _: usize,
        _: c_int,
        _: *const i32,
        _: c_int,
        _: *mut u8,
        _: usize,
    ) -> *mut c_void {
        std::ptr::null_mut()
    }

    unsafe extern "C" fn fake_word_count(_: *mut c_void) -> c_int {
        2
    }

    fn library() -> Fns {
        Fns {
            open: fake_open,
            close: fake_unused,
            words: fake_word_count,
            compile: fake_compile,
            free: fake_free,
            matcher: fake_matcher,
            matcher_free: fake_matcher_free,
            accept: fake_accept,
            rollback: fake_rollback,
            terminated: fake_terminated,
            fill: fake_fill,
            drafts: fake_drafts,
            budget: Some(fake_budget),
            budget_ready: Some(fake_budget_ready),
            budget_status: None,
        }
    }

    /// A two-word compiler over the stand-in library (grammar_fake.zig:115).
    pub(crate) fn compiler() -> Compiler {
        Compiler {
            f: library(),
            h: 8 as *mut c_void,
            words: 2,
        }
    }

    pub(crate) fn reset() {
        COMPILES.store(0, Ordering::Relaxed);
        FREES.store(0, Ordering::Relaxed);
    }

    pub(crate) fn compiles() -> usize {
        COMPILES.load(Ordering::Relaxed)
    }

    /// A compiled grammar over the stand-in library for host grammar tests
    /// (refuses the text `bad`, as the fake compiler does).
    pub(crate) fn compile(c: &Compiler, kind: Kind, text: &[u8]) -> Option<Compiled> {
        let mut err = [0u8; 512];
        c.compile(kind, text, &mut err).ok()
    }

    /// The masks of `steps` tokens, each step following the first token its
    /// mask allows (grammar_handoff_test.zig:7).
    fn walk(c: &mut Constraint, steps: usize) -> Vec<u32> {
        let mut out = Vec::new();
        for _ in 0..steps {
            let bits = c.next().expect("bits").expect("a row");
            let t = (0..64u32)
                .find(|&t| bits[t as usize / 32] >> (t % 32) & 1 == 1)
                .expect("an allowed token");
            out.extend_from_slice(&bits);
            assert!(c.follow(t).expect("followed"));
        }
        out
    }

    /// Mirrors grammar_compile_test.zig:41: a small request finishes while
    /// another caller is still compiling. Each thread makes its own `Compiler`
    /// value over the shared backend handle; the port does not claim the raw
    /// handle is `Send`/`Sync`.
    #[test]
    fn a_small_request_finishes_while_another_caller_compiles() {
        struct Backend {
            entered: AtomicBool,
            release: AtomicBool,
        }
        unsafe extern "C" fn backend_compile(
            ctx: *mut c_void,
            _: c_int,
            text: *const u8,
            len: usize,
            _: *mut u8,
            _: usize,
        ) -> *mut c_void {
            // SAFETY: the test passes &Backend as the compiler handle, and it outlives the threads.
            let b = unsafe { &*(ctx as *const Backend) };
            // SAFETY: the FFI contract passes `len` readable bytes.
            let text = unsafe { std::slice::from_raw_parts(text, len) };
            if text == b"slow" {
                b.entered.store(true, Ordering::Release);
                while !b.release.load(Ordering::Acquire) {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
            }
            17 as *mut c_void
        }
        unsafe extern "C" fn backend_free(_: *mut c_void) {}
        fn within(flag: &AtomicBool, ms: u64) -> bool {
            for _ in 0..ms {
                if flag.load(Ordering::Acquire) {
                    return true;
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            flag.load(Ordering::Acquire)
        }
        let run = |backend: &Backend, text: &[u8]| -> bool {
            let mut c = Compiler {
                f: library(),
                h: backend as *const Backend as *mut c_void,
                words: 2,
            };
            c.f.compile = backend_compile;
            c.f.free = backend_free;
            let mut err = [0u8; 512];
            c.compile(Kind::JsonSchema, text, &mut err).is_ok()
        };
        let backend = Backend {
            entered: AtomicBool::new(false),
            release: AtomicBool::new(false),
        };
        let small_done = AtomicBool::new(false);
        std::thread::scope(|scope| {
            let large = scope.spawn(|| run(&backend, b"slow"));
            assert!(within(&backend.entered, 2000));
            let small = scope.spawn(|| {
                let ok = run(&backend, b"small");
                small_done.store(true, Ordering::Release);
                ok
            });
            let passed = within(&small_done, 2000);
            let running = !large.is_finished();
            backend.release.store(true, Ordering::Release);
            let small_result = small.join().expect("the small thread");
            let large_result = large.join().expect("the large thread");
            assert!(passed && small_result && running && large_result);
        });
    }

    /// Mirrors grammar_error_test.zig:51: a failed or dead matcher fill releases
    /// its whole mask on every attempt, and an inactive grammar allocates
    /// nothing. (The allocator accounting is not portable: Rust allocation
    /// failure aborts.)
    #[test]
    fn a_failed_or_dead_matcher_fill_releases_its_mask() {
        #[derive(Clone, Copy)]
        enum Mode {
            Failure,
            Empty,
            Success,
        }
        struct FillRules(Mode);
        impl Rules for FillRules {
            fn accept(&mut self, _: u32) -> Result<bool, Error> {
                Ok(false)
            }
            fn rollback(&mut self, _: usize) -> Result<(), Error> {
                Ok(())
            }
            fn terminated(&self) -> bool {
                false
            }
            fn fill(&mut self, bits: &mut [u32]) -> Result<(), Error> {
                match self.0 {
                    Mode::Failure => {
                        bits.fill(1);
                        Err(Error::Grammar)
                    }
                    Mode::Empty => {
                        bits.fill(0);
                        Ok(())
                    }
                    Mode::Success => {
                        bits.fill(1);
                        Ok(())
                    }
                }
            }
            fn drafts(&mut self, _: &mut [u32]) -> Result<usize, Error> {
                Ok(0)
            }
        }
        const WORDS: usize = 7760;
        for mode in [Mode::Failure, Mode::Empty, Mode::Success] {
            let mut c = Constraint::init(Box::new(FillRules(mode)), WORDS, None);
            for _ in 0..4 {
                match mode {
                    Mode::Failure => assert_eq!(c.next(), Err(Error::Grammar)),
                    Mode::Empty => assert_eq!(c.next(), Err(Error::GrammarDeadEnd)),
                    Mode::Success => {
                        let bits = c.next().expect("bits").expect("a row");
                        assert_eq!(bits.len(), WORDS);
                    }
                }
            }
            c.active = false;
            assert_eq!(c.next(), Ok(None));
        }
    }

    /// Mirrors grammar_handoff_test.zig:20: a compiled grammar's constraint
    /// compiles nothing and walks the same masks as a fresh compile.
    #[test]
    fn a_compiled_grammars_constraint_compiles_nothing_and_walks_the_same_masks() {
        let _guard = FAKE_LOCK.lock().expect("the fake lock");
        reset();
        let c = compiler();
        let mut err = [0u8; 512];
        let g = c
            .compile(Kind::JsonSchema, b"{\"type\":\"object\"}", &mut err)
            .expect("compiled");
        assert_eq!(COMPILES.load(Ordering::Relaxed), 1);
        let mut handed = c.constrained(&g, None).expect("handed");
        assert_eq!(COMPILES.load(Ordering::Relaxed), 1); // no second compile, so no lock either
        let mut fresh = c
            .constraint(Kind::JsonSchema, b"{\"type\":\"object\"}", None)
            .expect("fresh");
        assert_eq!(COMPILES.load(Ordering::Relaxed), 2);
        assert_eq!(FREES.load(Ordering::Relaxed), 1); // the fresh compile is freed, the handed one stays the caller's
        assert_eq!(walk(&mut fresh, 7), walk(&mut handed, 7));
        drop(g);
    }

    /// Mirrors grammar_handoff_test.zig:41: another grammar's masks differ, so
    /// equal walks are not vacuous.
    #[test]
    fn another_grammars_masks_differ() {
        let _guard = FAKE_LOCK.lock().expect("the fake lock");
        let c = compiler();
        let mut x = c.constraint(Kind::Regex, b"a+", None).expect("x");
        let mut y = c.constraint(Kind::Regex, b"ab+", None).expect("y");
        assert_ne!(walk(&mut x, 3), walk(&mut y, 3));
    }

    /// A bad grammar text is the library's refusal.
    #[test]
    fn a_bad_text_is_refused() {
        let c = compiler();
        let mut err = [0u8; 512];
        assert_eq!(
            c.compile(Kind::Json, b"bad", &mut err).map(|_| ()),
            Err(Error::Grammar)
        );
    }
}

#[cfg(test)]
mod budget_tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    /// (fake.zig:12 vocab = 97 + 31) / 32 mask words.
    const WORDS: usize = 4;
    const VOCAB: usize = 97;
    const STOP: u32 = 96;

    /// A tool call as a DFA (opening 10..15, argument 20..79, `"` `}` `}` or
    /// `"}}`, close 84); its budget hook is exact.
    ///
    /// Upstream: `grammar_budget_test.zig:16  const Call`.
    struct Call {
        /// The states after each taken token.
        path: Vec<u8>,
        /// false: no budget hook at all (the grammar before grammar_budget).
        budgeted: bool,
        consulted: usize,
    }

    impl Default for Call {
        fn default() -> Self {
            Call {
                path: Vec::new(),
                budgeted: true,
                consulted: 0,
            }
        }
    }

    impl Call {
        const OPEN: u8 = 6;
        const CONTENT: u8 = 6;
        const QUOTE: u8 = 7;
        const BRACE: u8 = 8;
        const BRACES: u8 = 9;
        const CLOSED: u8 = 10;
        const ENDED: u8 = 11; // its stop token taken

        fn at(&self) -> u8 {
            self.path.last().copied().unwrap_or(0)
        }

        /// The state after `t` from `s`, None when refused.
        fn step(s: u8, t: u32) -> Option<u8> {
            if s < Self::OPEN {
                return if t == 10 + u32::from(s) {
                    Some(s + 1)
                } else {
                    None
                };
            }
            match s {
                Self::CONTENT => {
                    if (20..80).contains(&t) {
                        Some(Self::CONTENT)
                    } else if t == 81 {
                        Some(Self::QUOTE)
                    } else if t == 82 {
                        Some(Self::BRACES)
                    } else {
                        None
                    }
                }
                Self::QUOTE => (t == 83).then_some(Self::BRACE),
                Self::BRACE => (t == 83).then_some(Self::BRACES),
                Self::BRACES => (t == 84).then_some(Self::CLOSED),
                Self::CLOSED => {
                    if t == 85 {
                        Some(Self::CLOSED)
                    } else if t == STOP {
                        Some(Self::ENDED)
                    } else {
                        None
                    }
                }
                _ => None,
            }
        }

        /// Fewest tokens from `s` to a complete call (the stop token then allowed).
        fn need(s: u8) -> u32 {
            if s < Self::OPEN {
                return u32::from(Self::OPEN - s) + 2;
            }
            match s {
                Self::CONTENT => 2,
                Self::QUOTE => 3,
                Self::BRACE => 2,
                Self::BRACES => 1,
                _ => 0,
            }
        }

        fn accept(&mut self, t: u32) -> Result<bool, Error> {
            match Self::step(self.at(), t) {
                Some(next) => {
                    self.path.push(next);
                    Ok(true)
                }
                None => Ok(false),
            }
        }

        fn rollback(&mut self, n: usize) {
            self.path.truncate(self.path.len() - n);
        }

        fn terminated(&self) -> bool {
            self.at() == Self::ENDED
        }

        fn fill_row(&self, bits: &mut [u32]) {
            bits.fill(0);
            for t in 0..VOCAB as u32 {
                if Self::step(self.at(), t).is_some() {
                    bits[t as usize / 32] |= 1 << (t % 32);
                }
            }
        }

        /// The forced text: each state with one way on, up to the argument or the end.
        fn drafts_into(&mut self, out: &mut [u32]) -> usize {
            let mut s = self.at();
            let mut n = 0;
            while n < out.len() {
                let t: u32 = if s < Self::OPEN {
                    10 + u32::from(s)
                } else {
                    match s {
                        Self::QUOTE | Self::BRACE => 83,
                        Self::BRACES => 84,
                        _ => break,
                    }
                };
                out[n] = t;
                s = Self::step(s, t).expect("the forced step");
                n += 1;
            }
            n
        }

        fn budget_hook(&mut self, bits: &mut [u32], left: u32) -> Result<bool, Error> {
            if bits.is_empty() || left == 0 {
                return Ok(true);
            }
            self.consulted += 1;
            let mut keep = [0u32; WORDS];
            keep.copy_from_slice(bits);
            let mut any = allows(bits, STOP as usize);
            for t in 0..STOP {
                if allows(bits, t as usize) {
                    let next = Self::step(self.at(), t).expect("an allowed step");
                    if Self::need(next) > left - 1 {
                        keep[t as usize / 32] &= !(1 << (t % 32));
                    } else {
                        any = true;
                    }
                }
            }
            if any {
                bits.copy_from_slice(&keep);
            }
            Ok(true)
        }
    }

    impl Rules for Rc<RefCell<Call>> {
        fn accept(&mut self, token: u32) -> Result<bool, Error> {
            self.borrow_mut().accept(token)
        }
        fn rollback(&mut self, n: usize) -> Result<(), Error> {
            self.borrow_mut().rollback(n);
            Ok(())
        }
        fn terminated(&self) -> bool {
            self.borrow().terminated()
        }
        fn fill(&mut self, words: &mut [u32]) -> Result<(), Error> {
            self.borrow().fill_row(words);
            Ok(())
        }
        fn drafts(&mut self, out: &mut [u32]) -> Result<usize, Error> {
            Ok(self.borrow_mut().drafts_into(out))
        }
        fn budget(&mut self, words: &mut [u32], left: u32) -> Result<bool, Error> {
            let mut c = self.borrow_mut();
            if !c.budgeted {
                return Ok(false);
            }
            c.budget_hook(words, left)
        }
    }

    /// A fresh constraint after `pending` and `path`, with thinking on and the
    /// answer limit: its next bits (None: none).
    ///
    /// Upstream: `grammar_budget_test.zig:255  fn plainBits`.
    fn plain_bits(
        g: &Rc<RefCell<Call>>,
        pending: u32,
        path: &[u32],
        answer: u32,
    ) -> Option<Vec<u32>> {
        let mut k = Constraint::init(Box::new(g.clone()), WORDS, Some(91));
        k.arm().expect("armed");
        if let Some(b) = k.budget_mut() {
            b.max_new = 50;
            b.answer_max = answer;
            b.think_end = 91;
        }
        let _ = k.follow(pending).expect("pending");
        for &t in path {
            assert!(k.follow(t).expect("followed"));
        }
        k.next().expect("no error")
    }

    /// Mirrors grammar_budget_test.zig:264: a window crossing the think end
    /// masks each row as its plain step does, chain or tree.
    #[test]
    fn a_window_crossing_the_think_end_masks_each_row_as_its_plain_step_does() {
        let tokens = [5u32, 91, 10, 11, 12, 13, 14, 15, 20, 82, 81];
        let chain = [-1i32, 0, 1, 2, 3, 4, 5, 6, 7, 8];
        let tree = [-1i32, 0, 1, 2, 3, 4, 5, 6, 7, 8, 8];
        for parents in [&chain[..], &tree[..]] {
            for answer in [9u32, 10, 30] {
                let call = Rc::new(RefCell::new(Call::default()));
                let mut k = Constraint::init(Box::new(call.clone()), WORDS, Some(91));
                k.arm().expect("armed");
                if let Some(b) = k.budget_mut() {
                    b.max_new = 50;
                    b.answer_max = answer;
                    b.think_end = 91;
                }
                let _ = k.follow(tokens[0]).expect("pending");
                let w = k
                    .window(&tokens[..parents.len()], parents, false, parents.len())
                    .expect("a window");
                assert_eq!(w.rows.len(), parents.len());
                let mut narrowed = false;
                for (i, &r) in w.rows.iter().enumerate() {
                    let mut path = Vec::new();
                    let mut at = r as i32;
                    while at > 0 {
                        path.insert(0, tokens[at as usize]);
                        at = parents[at as usize];
                    }
                    let h = Rc::new(RefCell::new(Call::default()));
                    let row = &w.masks[i * WORDS..][..WORDS];
                    if let Some(bits) = plain_bits(&h, tokens[0], &path, answer) {
                        assert_eq!(bits, row);
                        let mut raw = [0u32; WORDS];
                        h.borrow().fill_row(&mut raw);
                        narrowed = narrowed || raw != row;
                    } else {
                        assert!(row.iter().all(|&x| x == u32::MAX));
                    }
                }
                assert_eq!(answer < 30, narrowed); // a tight answer limit binds inside the window
            }
        }
    }

    /// Mirrors grammar_budget_test.zig:299: a grammar without the hook refuses
    /// to arm.
    #[test]
    fn a_grammar_without_the_hook_refuses_to_arm() {
        let call = Rc::new(RefCell::new(Call {
            budgeted: false,
            ..Call::default()
        }));
        let mut k = Constraint::init(Box::new(call), WORDS, None);
        assert_eq!(k.arm(), Err(Error::GrammarBudgetUnsupported));
        assert!(k.budget.is_none());
    }
}
