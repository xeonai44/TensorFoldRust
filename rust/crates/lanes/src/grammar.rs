//! Structured output: a stream's grammar walk over the matcher's mask words.
//!
//! Port of `zig/src/core/lanes/grammar.zig` (596 lines), the host half: the
//! `Rules` a matcher serves, the reply `Constraint` with its budget and window
//! walk, and the `Sequence` test grammar. The library half (`Fns`, `load`,
//! `Compiler`, `Compiled`, `Matcher`, and the xgrammar-backed `Rules`) is not
//! ported yet: it loads `libtfgrammar` at run time and waits on the device and
//! server track.

/// The grammar walk's refusals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// The library refused, or a test grammar lost its place.
    Grammar,
    /// The next row allows nothing: a dead grammar, never a draw.
    GrammarDeadEnd,
    /// The matcher has no budget support.
    GrammarBudgetUnsupported,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::Grammar => "Grammar",
            Error::GrammarDeadEnd => "GrammarDeadEnd",
            Error::GrammarBudgetUnsupported => "GrammarBudgetUnsupported",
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
        self.rules.fill(bits)?;
        if let Some(l) = left {
            self.rules.budget(bits, l)?;
        }
        if bits.iter().any(|&w| w != 0) {
            return Ok(());
        }
        Err(Error::GrammarDeadEnd)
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
