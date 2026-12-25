//! Presence and frequency penalties as `(row, token, amount)` entries, applied as
//! CUDA's `sample_penalties.cuh` does.
//!
//! Port of `zig/src/core/lanes/penalty_rows.zig` (248 lines). The upstream
//! `AutoArrayHashMap` (insertion-ordered counts) is an owned `Vec<(u32, u32)>`
//! preserving the first-seen order.

use crate::backend::Window;
use crate::sampling::Penalties;
use crate::stream::Stream;

/// A window's rows at most here: its pending row and its drafts.
///
/// Upstream: `penalty_rows.zig:7  pub const most_rows = 256`.
pub const MOST_ROWS: usize = 256;

/// The penalty entry refusals (upstream error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    PenaltyPositionOutOfStep,
    PenaltyWindowOutOfStep,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::PenaltyPositionOutOfStep => "PenaltyPositionOutOfStep",
            Error::PenaltyWindowOutOfStep => "PenaltyWindowOutOfStep",
        })
    }
}

impl std::error::Error for Error {}

/// One forward's entries; a `(row, token)` pair appears once, so a kernel thread
/// an entry never races another.
///
/// Upstream: `penalty_rows.zig:10  pub const Entries`.
#[derive(Default)]
pub struct Entries {
    pub rows: Vec<u32>,
    pub toks: Vec<u32>,
    pub subs: Vec<f32>,
    /// The current window's counts: the reply's tokens before it, then its pending token.
    counts: Vec<(u32, u32)>,
}

impl Entries {
    /// Upstream: `penalty_rows.zig:25  pub fn len`.
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// Upstream: `penalty_rows.zig:29  pub fn clear`.
    pub fn clear(&mut self) {
        self.rows.clear();
        self.toks.clear();
        self.subs.clear();
    }

    /// Upstream: `penalty_rows.zig:35  pub fn window`.
    pub fn window(
        &mut self,
        stream: &Stream<'_>,
        cache_len: usize,
        next: u32,
    ) -> Result<(), Error> {
        self.counts.clear();
        let context = &stream.context;
        if cache_len < stream.prompt_len || cache_len > context.len() {
            return Err(Error::PenaltyPositionOutOfStep);
        }
        for &t in &context[stream.prompt_len..cache_len] {
            self.bump(t, 1);
        }
        self.bump(next, 1);
        Ok(())
    }

    fn bump(&mut self, token: u32, by: i32) {
        if let Some((_, count)) = self.counts.iter_mut().find(|(t, _)| *t == token) {
            if by > 0 {
                *count += by as u32;
            } else {
                *count -= (-by) as u32;
            }
        } else {
            self.counts.push((token, by.max(0) as u32));
        }
    }

    /// Row `at`'s entries under `p`: the window's counts with `path` (the drafts
    /// from the window's first row to it).
    ///
    /// Upstream: `penalty_rows.zig:46  pub fn row`.
    pub fn row(&mut self, at: u32, p: Penalties, path: &[u32]) -> Result<(), Error> {
        for &t in path {
            self.bump(t, 1);
        }
        for &(t, c) in &self.counts {
            if c > 0 {
                self.rows.push(at);
                self.toks.push(t);
                self.subs.push(p.of(c));
            }
        }
        for &t in path {
            self.bump(t, -1);
        }
        Ok(())
    }

    /// A verify window's rows from row `first`: `drafts` are its rows 1.. (held
    /// or host), drawn at `w.positions`.
    ///
    /// Upstream: `penalty_rows.zig:61  pub fn stageWindow`.
    pub fn stage_window(
        &mut self,
        w: Window<'_>,
        drafts: &[u32],
        first: usize,
    ) -> Result<(), Error> {
        // Safety: the window's stream pointer is live under the crate invariants.
        let stream = unsafe { &*w.stream };
        if !stream.penalties.active() {
            return Ok(());
        }
        let rows = w.rows();
        if rows > MOST_ROWS || drafts.len() + 1 != rows || w.positions.len() != rows {
            return Err(Error::PenaltyWindowOutOfStep);
        }
        // a row's draw is keyed one past the cache it reads: row 0's cache is the reply before the pending token
        if w.positions[0] == 0 {
            return Err(Error::PenaltyPositionOutOfStep);
        }
        self.window(stream, (w.positions[0] - 1) as usize, w.pending)?;
        let mut buf = [0u32; MOST_ROWS];
        for r in 0..rows {
            let path = path_of(&mut buf, drafts, w.parents, r);
            self.row((first + r) as u32, stream.penalties, path)?;
        }
        Ok(())
    }

    /// A one-token round's row `at`: the reply before `cache_len`, then `fed`, the
    /// token the round feeds.
    ///
    /// Upstream: `penalty_rows.zig:78  pub fn stageOne`.
    pub fn stage_one(
        &mut self,
        stream: &Stream<'_>,
        cache_len: usize,
        fed: u32,
        at: u32,
    ) -> Result<(), Error> {
        if !stream.penalties.active() {
            return Ok(());
        }
        self.window(stream, cache_len, fed)?;
        self.row(at, stream.penalties, &[])
    }

    /// Every entry of row `at` taken from `logits` (that row's bf16 words), as the
    /// GPU kernels do.
    ///
    /// Upstream: `penalty_rows.zig:86  pub fn applyRow`.
    pub fn apply_row(&self, at: u32, logits: &mut [u16]) {
        for (&r, (&t, &s)) in self.rows.iter().zip(self.toks.iter().zip(self.subs.iter())) {
            if r == at {
                let at_t = t as usize;
                logits[at_t] = lower(logits[at_t], s);
            }
        }
    }
}

/// Row `r`'s path in a window of `drafts` (row r > 0 feeds `drafts[r - 1]`)
/// under `parents` (null: a chain).
///
/// Upstream: `penalty_rows.zig:95  pub fn pathOf`.
pub fn path_of<'a>(
    out: &'a mut [u32],
    drafts: &[u32],
    parents: Option<&[i32]>,
    r: usize,
) -> &'a [u32] {
    let mut n: usize = 0;
    let mut x = r;
    while x > 0 {
        out[n] = drafts[x - 1];
        n += 1;
        x = match parents {
            Some(ps) => ps[x] as usize,
            None => x - 1,
        };
    }
    out[..n].reverse();
    &out[..n]
}

/// A bf16 logit less `amount` in fp32, rounded once to nearest even:
/// `__float2bfloat16` and Metal's `bfloat(float)`.
///
/// Upstream: `penalty_rows.zig:109  pub fn lower`.
pub fn lower(word: u16, amount: f32) -> u16 {
    let x = f32::from_bits((word as u32) << 16) - amount;
    if x.is_nan() {
        return 0x7fc0;
    }
    let b = x.to_bits();
    (b.wrapping_add(0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stream::{Spec, Stream};

    fn fake_stream(context: &[u32], prompt_len: usize, p: Penalties) -> Stream<'static> {
        let leaked: &'static [u32] = Box::leak(context.to_vec().into_boxed_slice());
        let mut s = Stream::init(Spec::new("p", leaked, 64));
        s.prompt_len = prompt_len;
        s.penalties = p;
        s
    }

    fn window<'a>(
        s: *mut Stream<'_>,
        pending: u32,
        drafts: &'a [u32],
        parents: Option<&'a [i32]>,
        positions: &'a [u64],
    ) -> Window<'a> {
        // Safety: the window only points at the stream for this test's scope.
        let stream = unsafe { std::mem::transmute::<*mut Stream<'_>, *mut Stream<'a>>(s) };
        Window {
            stream,
            pending,
            held: 0,
            tokens: drafts,
            parents,
            positions,
            early: false,
            masks: &[],
        }
    }

    fn value(word: u16) -> f64 {
        f64::from(f32::from_bits((word as u32) << 16))
    }

    /// Mirrors `penalty_rows.zig:118` test "penalty rows: a row counts the reply,
    /// the pending token and its own path once each".
    #[test]
    fn a_row_counts_the_reply_the_pending_token_and_its_own_path_once_each() {
        let mut e = Entries::default();
        let p = Penalties { presence: 1.0, frequency: 0.5 };
        let s = fake_stream(&[9, 9, 5, 7, 5, 7], 2, p);
        e.window(&s, 5, 7).unwrap();
        e.row(0, p, &[]).unwrap();
        e.row(1, p, &[5, 3]).unwrap();
        assert_eq!(e.rows, [0, 0, 1, 1, 1]);
        assert_eq!(e.toks, [5, 7, 5, 7, 3]);
        assert_eq!(e.subs, [2.0, 2.0, 2.5, 2.0, 1.5]);
    }

    /// Mirrors `penalty_rows.zig:131` test "penalty rows: a verify window keys row 0
    /// one past its cache, and a tree row follows its parents".
    #[test]
    fn a_verify_window_keys_row_zero_one_past_its_cache_and_a_tree_row_follows_its_parents() {
        let mut e = Entries::default();
        let p = Penalties { frequency: 1.0, ..Penalties::default() };
        let mut s = fake_stream(&[1, 4, 6], 1, p);
        let drafts = [8u32, 9, 4];
        let parents = [-1i32, 0, 0, 2];
        let positions = [3u64, 4, 4, 5];
        let w = window(&mut s as *mut Stream<'_>, 6, &drafts, Some(&parents), &positions);
        e.stage_window(w, &drafts, 10).unwrap();
        assert_eq!(e.rows, [10, 10, 11, 11, 11, 12, 12, 12, 13, 13, 13]);
        assert_eq!(e.toks, [4, 6, 4, 6, 8, 4, 6, 9, 4, 6, 9]);
        assert_eq!(e.subs, [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 1.0, 1.0]);
        e.clear();
        s.penalties = Penalties::default();
        let w = window(&mut s as *mut Stream<'_>, 6, &drafts, Some(&parents), &positions);
        e.stage_window(w, &drafts, 0).unwrap();
        e.stage_one(&s, 2, 6, 0).unwrap();
        assert_eq!(e.len(), 0);
    }

    /// Mirrors `penalty_rows.zig:151` test "penalty rows: a position before the reply
    /// or past the committed tokens is refused".
    #[test]
    fn a_position_before_the_reply_or_past_the_committed_tokens_is_refused() {
        let mut e = Entries::default();
        let s = fake_stream(&[1, 2, 3], 2, Penalties { presence: 1.0, frequency: 0.0 });
        assert_eq!(e.window(&s, 1, 0), Err(Error::PenaltyPositionOutOfStep));
        assert_eq!(e.window(&s, 4, 0), Err(Error::PenaltyPositionOutOfStep));
    }

    /// Mirrors `penalty_rows.zig:159` test "penalty rows: lower rounds fp32 to the
    /// nearest bf16, ties to even, and keeps -inf".
    #[test]
    fn lower_rounds_fp32_to_the_nearest_bf16_ties_to_even() {
        let mut state: u64 = 11;
        for _ in 0..20000 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let word = ((state >> 16) as u16 & 0x7f7f)
                | if state & 1 != 0 { 0x8000 } else { 0 };
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let amount = (((state >> 33) as f64 / (1u64 << 31) as f64) - 0.25) * 6.0;
            let amount = amount as f32;
            let exact = value(word) - f64::from(amount);
            let got = lower(word, amount);
            if got & 0x7fff == 0 {
                continue;
            }
            for step in [-1i32, 1] {
                let other = (got as i32 + step) as u16;
                if other & 0x7f80 == 0x7f80 {
                    continue;
                }
                let d0 = (value(got) - exact).abs();
                let d1 = (value(other) - exact).abs();
                assert!(d0 < d1 || (d0 == d1 && got & 1 == 0));
            }
        }
        assert_eq!(lower(0xff80, 1.5), 0xff80);
        assert_eq!(lower(0x3f80, 0.0), 0x3f80);
        assert_eq!(lower(0x3f80, 1.5), 0xbf00);
    }

    /// Mirrors `penalty_rows.zig:182` test "penalty rows: applyRow takes each of its
    /// row's entries once".
    #[test]
    fn apply_row_takes_each_of_its_rows_entries_once() {
        let mut e = Entries::default();
        let p = Penalties { presence: 1.5, frequency: 0.5 };
        let s = fake_stream(&[0, 2, 2], 1, p);
        e.stage_one(&s, 2, 2, 3).unwrap();
        let mut logits = [0x4000u16, 0x4000, 0x4000, 0x4000];
        e.apply_row(4, &mut logits);
        assert_eq!(logits, [0x4000, 0x4000, 0x4000, 0x4000]);
        e.apply_row(3, &mut logits);
        assert_eq!(logits, [0x4000, 0x4000, 0xbf00, 0x4000]);
    }

    /// Mirrors `penalty_rows.zig:203` test "penalty rows: a verify row stages what
    /// the one-token round at its position stages, chain or tree".
    #[test]
    fn a_verify_row_stages_what_the_one_token_round_at_its_position_stages() {
        let p = Penalties { presence: 0.75, frequency: 0.25 };
        let committed = [9u32, 5, 7];
        let mut s = fake_stream(&committed, 1, p);
        let drafts = [7u32, 3, 4];
        let parents = [-1i32, 0, 1, 0];
        let positions = [4u64, 5, 6, 5];
        let w = window(&mut s as *mut Stream<'_>, 5, &drafts, Some(&parents), &positions);
        let mut drafted = Entries::default();
        drafted.stage_window(w, &drafts, 0).unwrap();
        let mut buf = [0u32; MOST_ROWS];
        for r in 0..4 {
            let mut ctx: Vec<u32> = committed.to_vec();
            ctx.push(5);
            ctx.extend_from_slice(path_of(&mut buf, &drafts, Some(&parents), r));
            let fed = ctx.pop().unwrap();
            let alone = fake_stream(&ctx, 1, p);
            let mut plain = Entries::default();
            plain
                .stage_one(&alone, ctx.len(), fed, r as u32)
                .unwrap();
            let mut want: Vec<u64> = Vec::new();
            for i in 0..plain.rows.len() {
                if plain.rows[i] == r as u32 {
                    want.push(
                        (u64::from(plain.toks[i]) << 32)
                            | u64::from(plain.subs[i].to_bits()),
                    );
                }
            }
            let mut got: Vec<u64> = Vec::new();
            for i in 0..drafted.rows.len() {
                if drafted.rows[i] == r as u32 {
                    got.push(
                        (u64::from(drafted.toks[i]) << 32)
                            | u64::from(drafted.subs[i].to_bits()),
                    );
                }
            }
            want.sort_unstable();
            got.sort_unstable();
            assert!(!want.is_empty());
            assert_eq!(want, got);
        }
    }
}
