//! What the 27B's slot 0 stands after when its stream leaves, and whether a later prompt resumes there, nothing copied.
//!
//! Port of `zig/src/native/qwen27_resume.zig` (463 lines). Upstream's
//! allocator arguments become owned `Vec`s; `prompt_cache.Store`'s fields
//! are read through the lanes crate's safe accessors.

use tensorfold_lanes::cache_modes::{self, Span};
use tensorfold_lanes::prompt_cache::{Entry, Snapshots, Store};

/// A stream with no separate salt identity may use standing slot state.
///
/// Upstream: `qwen27_resume.zig:5  pub fn plain`.
#[must_use]
pub fn plain(salt: Option<u64>) -> bool {
    salt.is_none()
}

/// Where a prompt resumes in slot 0: where the slot stands (`here`), back at its rewind point (`back`), or not.
///
/// Upstream: `qwen27_resume.zig:8  pub const Resume`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Resume {
    #[default]
    None,
    Here(u32),
    Back(u32),
}

/// A stream leaving slot 0: the slot's position, its prompt and context lengths, its landed prompt rows and its end.
///
/// Upstream: `qwen27_resume.zig:11  pub const Leaving`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Leaving {
    pub at: u32,
    pub prompt_len: u32,
    pub context_len: u32,
    pub fill_at: u32,
    /// finished as a reply does (not cancelled, not failed)
    pub ended: bool,
}

impl Leaving {
    /// Whether the slot stands where a fresh pass would: a landed prompt chunk's end, or a reply's end or one short.
    ///
    /// Upstream: `qwen27_resume.zig:18  pub fn kept`.
    #[must_use]
    pub fn kept(&self) -> bool {
        if self.at == 0 {
            return false;
        }
        if self.at <= self.prompt_len {
            return self.at == self.fill_at;
        }
        self.ended && self.at <= self.context_len && self.at + 1 >= self.context_len
    }
}

/// Cancellation may retain landed prompt state, or rewind advanced recurrence to a completed history cut.
///
/// Upstream: `qwen27_resume.zig:27  pub fn cancelPoint`.
#[must_use]
pub fn cancel_point(at: u32, filled: u32, rewind: u32) -> u32 {
    if at <= filled {
        return at;
    }
    if rewind > 0 && rewind <= filled { rewind } else { 0 }
}

/// The tokens slot 0 stands after, their rows' canonical decoded spans, and a rewind point inside them.
///
/// Upstream: `qwen27_resume.zig:34  pub const Standing`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Standing {
    pub tokens: Vec<u32>,
    pub spans: Vec<Span>,
    /// where the rewind buffer holds slot 0's DeltaNet states and taps (0: none)
    pub rewind_at: u32,
    /// rows of a reply these tokens hold exactly as it was generated (empty: none)
    pub reply: Span,
    /// the prompt cache keeps two full-context states: it holds a reply's end beside slot 0
    pub wide: bool,
}

impl Standing {
    /// Frees the record; `wide`, the cache's size, stays.
    ///
    /// Upstream: `qwen27_resume.zig:42  pub fn deinit`.
    pub fn deinit(&mut self) {
        self.tokens.clear();
        self.spans.clear();
        self.rewind_at = 0;
        self.reply = [0, 0];
    }

    /// What `l` left in slot 0 of `context` (its rows' spans `spans`), when a later prompt may resume it; else nothing.
    ///
    /// Upstream: `qwen27_resume.zig:49  pub fn leave`.
    pub fn leave(&mut self, l: Leaving, context: &[u32], spans: &[Span]) {
        let rewind = self.rewind_at;
        let reply = self.reply;
        self.deinit();
        if !l.kept() || l.at as usize > context.len() {
            return;
        }
        let canonical = if l.at <= l.prompt_len {
            cache_modes::prefix(spans, l.at)
        } else {
            cache_modes::reply(spans, l.prompt_len, l.at)
        };
        let tokens = context[..l.at as usize].to_vec();
        let own: Span = if l.at > l.prompt_len {
            [l.prompt_len, l.at]
        } else if reply[1] <= l.at {
            reply
        } else {
            [0, 0]
        };
        *self = Standing {
            tokens,
            spans: canonical,
            rewind_at: if rewind < l.at { rewind } else { 0 },
            reply: own,
            wide: self.wide,
        };
    }

    /// The rewind point a pass resuming slot 0 at `n` keeps while it only extends the slot (0: none).
    ///
    /// Upstream: `qwen27_resume.zig:65  pub fn carry`.
    #[must_use]
    pub fn carry(&self, n: u32) -> u32 {
        if self.rewind_at > 0 && self.rewind_at <= n {
            self.rewind_at
        } else {
            0
        }
    }

    /// The rewind point a pass that `r` resumes in slot 0 carries through it (0: none, or it does not resume there).
    ///
    /// Upstream: `qwen27_resume.zig:70  pub fn carried`.
    #[must_use]
    pub fn carried(&self, r: Resume) -> u32 {
        match r {
            Resume::None => 0,
            Resume::Here(n) | Resume::Back(n) => self.carry(n),
        }
    }

    /// Uses up the record for a pass that `r` resumes in slot 0, keeping the rewind point and reply it carries.
    ///
    /// Upstream: `qwen27_resume.zig:77  pub fn take`.
    pub fn take(&mut self, r: Resume) {
        let kept = self.carried(r);
        let reply: Span = match r {
            Resume::Here(n) if self.reply[1] <= n => self.reply,
            _ => [0, 0],
        };
        self.deinit();
        self.rewind_at = kept;
        self.reply = reply;
    }

    /// Before `take`: where `ids` (spans `spans`) sends back the reply these tokens hold, as it was generated.
    ///
    /// Upstream: `qwen27_resume.zig:86  pub fn replayed`.
    #[must_use]
    pub fn replayed(&self, ids: &[u32], spans: &[Span]) -> Replay {
        let (from, end) = (self.reply[0], self.reply[1]);
        if end <= from || end as usize > self.tokens.len() {
            return Replay::default();
        }
        let same = find_diff(&self.tokens[..end as usize], ids).unwrap_or(end);
        if same <= from || !cache_modes::equal(&self.spans, spans, same) {
            return Replay::default();
        }
        Replay {
            from,
            to: if same == end { u32::MAX } else { same },
        }
    }

    /// Whether a warm pass over slot 0 (`own`) yields: not if the cache keeps its end, nor `wide` with `from` carrying.
    ///
    /// Upstream: `qwen27_resume.zig:96  pub fn warmYields`.
    #[must_use]
    pub fn warm_yields(&self, keeps_end: bool, own: Resume, from: Resume) -> bool {
        !keeps_end && own != Resume::None && (!self.wide || self.carried(from) == 0)
    }

    /// How `ids` (its rows' spans `spans`) resumes, past the cache's own restore point `kept_at`, by the cache's rule.
    ///
    /// Upstream: `qwen27_resume.zig:101  pub fn plan`.
    #[must_use]
    pub fn plan(&self, ids: &[u32], spans: &[Span], kept_at: u32) -> Resume {
        let n = self.tokens.len() as u32;
        if n == 0 {
            return Resume::None;
        }
        let same = find_diff(&self.tokens, ids).unwrap_or(n);
        if same == n && n < ids.len() as u32 && n > kept_at && cache_modes::equal(&self.spans, spans, n) {
            return Resume::Here(n);
        }
        let h = self.rewind_at;
        if h > 0
            && h <= same
            && h < ids.len() as u32
            && h > kept_at
            && cache_modes::equal(&self.spans, spans, h)
        {
            return Resume::Back(h);
        }
        Resume::None
    }
}

/// Zig `std.mem.findDiff`: the first differing index, `min(a.len, b.len)` when one is a prefix, None when equal.
fn find_diff(a: &[u32], b: &[u32]) -> Option<u32> {
    let n = a.len().min(b.len());
    for i in 0..n {
        if a[i] != b[i] {
            return Some(i as u32);
        }
    }
    if a.len() == b.len() {
        None
    } else {
        Some(n as u32)
    }
}

/// Message-start states a request keeps at most when TF_QWEN27_MESSAGE_STARTS=1 (read at start; unset or 0: none).
///
/// Upstream: `qwen27_resume.zig:117  pub const MESSAGE_STARTS`.
pub const MESSAGE_STARTS: u8 = 4;

/// The switch's starts for this checkpoint: a looped (SenseNova-Loop) one keeps main's plan.
///
/// Upstream: `qwen27_resume.zig:120  pub fn messageStarts`.
///
/// # Errors
/// The environment's refusal for a value the switch does not take.
pub fn message_starts(looped: bool) -> Result<u8, tensorfold_core::environment::Error> {
    let on = tensorfold_core::environment_read::read::<bool>("TF_QWEN27_MESSAGE_STARTS", false)?;
    Ok(starts_for(on, looped))
}

fn starts_for(on: bool, looped: bool) -> u8 {
    if on && !looped { MESSAGE_STARTS } else { 0 }
}

/// Slot 0 needs its smaller history copy unless the cache can keep both full snapshots.
///
/// Upstream: `qwen27_resume.zig:128  pub fn needsRewind`.
#[must_use]
pub fn needs_rewind(cache: u64, snapshot: u64) -> bool {
    cache < snapshot.saturating_add(snapshot)
}

/// Only the actual user-end state gets an optional pin, without taking room from required states or promises.
///
/// Upstream: `qwen27_resume.zig:133  pub fn pinReplyHistory`.
#[must_use]
pub fn pin_reply_history<F: Snapshots>(
    store: &Store<F>,
    entry: &Entry,
    history: u32,
    at: u32,
) -> bool {
    if entry.at != history {
        return false;
    }
    let mut bytes = entry.bytes.saturating_add(store.bytes(at));
    let mut slots: usize = 2;
    if let Some(g) = store.reservation_guard() {
        bytes = bytes.saturating_add(g.promised.bytes);
        slots = slots.saturating_add(g.promised.slots);
    }
    for other in store.entries() {
        if other.id == entry.id {
            continue;
        }
        let protected = store
            .reservation_guard()
            .is_some_and(|g| g.protects(store, other));
        // With own-only eviction, conservatively leave every other state in place.
        if other.borrowers == 0 && !protected && !store.keep_others() {
            continue;
        }
        bytes = bytes.saturating_add(other.bytes);
        slots = slots.saturating_add(1);
    }
    bytes <= store.budget() && slots <= store.most()
}

/// The history rewind copies live recurrent rows, so its cut must land even when a bank captures other marks.
///
/// Upstream: `qwen27_resume.zig:155  pub fn rewindEnd`.
#[must_use]
pub fn rewind_end(at: usize, end: usize, rewind: u32) -> usize {
    if rewind as usize > at && (rewind as usize) < end {
        rewind as usize
    } else {
        end
    }
}

/// Slot 0's `need`-byte history rewind: none, a `tight` one, or a `wide` one beside a cache that keeps two of them.
///
/// Upstream: `qwen27_resume.zig:160  pub const Rewind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rewind {
    None,
    Tight,
    Wide,
}

/// Slot 0 makes its rewind wherever `room` holds it: a `cache` keeping two `full`-byte states may still evict it.
///
/// Upstream: `qwen27_resume.zig:163  pub fn makesRewind`.
#[must_use]
pub fn makes_rewind(need: u64, room: u64, cache: u64, full: u64) -> Rewind {
    if need > room {
        return Rewind::None;
    }
    if needs_rewind(cache, full) {
        Rewind::Tight
    } else {
        Rewind::Wide
    }
}

/// Resume rows (from, to] past a reply's prompt whose reply rows before them a prompt sends back as generated.
///
/// Upstream: `qwen27_resume.zig:169  pub const Replay`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Replay {
    pub from: u32,
    pub to: u32,
}

impl Replay {
    /// A pass from `at` (slot or cache) resumed in a reply sent back as generated: it makes no point (unused there).
    ///
    /// Upstream: `qwen27_resume.zig:173  pub fn holds`.
    #[must_use]
    pub fn holds(&self, at: usize) -> bool {
        at > self.from as usize && at <= self.to as usize
    }
}

/// A prompt's next physical chunk end, before cache marks or the slot's rewind point cut it further.
///
/// Upstream: `qwen27_resume.zig:180  pub fn chunkEnd`.
#[must_use]
pub fn chunk_end(
    at: usize,
    chunk: usize,
    len: usize,
    starts: &[u32],
    spans: &[Span],
) -> usize {
    let mut end = len.min(at.saturating_add(chunk));
    for &cut in starts {
        let cut = cut as usize;
        if cut > at && cut < end {
            end = cut;
        }
    }
    for span in spans {
        for &cut in span {
            let cut = cut as usize;
            if cut > at && cut < end {
                end = cut;
            }
        }
    }
    end
}

/// A skipped warm pass must still leave its first checkpoint when the cache cannot keep the history's end.
///
/// Upstream: `qwen27_resume.zig:191  pub fn cachePoint`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn cache_point(
    enabled: bool,
    at: usize,
    chunk: usize,
    len: usize,
    history: u32,
    marks: &[u32],
    starts: &[u32],
    spans: &[Span],
) -> u32 {
    if !enabled || history == 0 || marks.contains(&history) {
        return 0;
    }
    let end = chunk_end(at, chunk, len, starts, spans);
    if end > at && end < history as usize && end < len {
        end as u32
    } else {
        0
    }
}

/// An extra checkpoint uses only unclaimed room, including every later planned mark and spare buffer.
///
/// Upstream: `qwen27_resume.zig:198  pub fn checkpointFits`.
#[must_use]
pub fn checkpoint_fits<F: Snapshots>(
    store: &mut Store<F>,
    prompt: &[u32],
    at: u32,
    marks: &[u32],
    spans: &[Span],
) -> bool {
    if store.hold() || at == 0 || at as usize >= prompt.len() {
        return false;
    }
    let mut need = store.bytes(at);
    let mut slots: usize = 1;
    for e in store.entries() {
        if !e.expired
            && e.at == at
            && store.would_serve(prompt, &[], spans, &e.tokens, &e.decode_spans, at)
        {
            return false;
        }
    }
    for &mark in marks {
        if mark <= at {
            continue;
        }
        let exists = store.entries().iter().any(|e| {
            !e.expired
                && e.at == mark
                && store.would_serve(
                    prompt,
                    &[],
                    spans,
                    &e.tokens,
                    &e.decode_spans,
                    mark,
                )
        });
        if !exists {
            need = need.saturating_add(store.bytes(mark));
            slots = slots.saturating_add(1);
        }
    }
    let room = store.room();
    need <= room && slots <= store.most().saturating_sub(store.entries().len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};
    use tensorfold_lanes::prompt_cache::{self, Saved, StoreError};
    use tensorfold_lanes::prompt_cache_reserve::{Guard, Room as ReserveRoom};

    /// Upstream: `qwen27_resume.zig` "a prompt extending what slot 0 stands after resumes there, past the cache's own restore only".
    #[test]
    fn a_prompt_extending_what_slot_0_stands_after_resumes_there_past_the_caches_own_restore_only() {
        let mut st = Standing::default();
        let context = [1u32, 2, 3, 4, 5, 6, 7, 8];
        st.leave(
            Leaving { at: 8, prompt_len: 5, context_len: 8, fill_at: 5, ended: true },
            &context,
            &[],
        );
        assert_eq!(st.tokens, context);
        assert_eq!(st.spans, vec![[5, 8]]);
        let mut next = context.to_vec();
        next.extend_from_slice(&[9, 10]);
        let decoded = [[5u32, 9]];
        assert_eq!(st.plan(&next, &decoded, 0), Resume::Here(8));
        assert_eq!(st.plan(&next, &decoded, 7), Resume::Here(8));
        assert_eq!(st.plan(&next, &decoded, 8), Resume::None);
        assert_eq!(st.plan(&next, &[], 0), Resume::None);
        assert_eq!(st.plan(&[1, 2, 3, 4, 5, 6, 7, 9, 10], &decoded, 0), Resume::None);
        assert_eq!(st.plan(&context, &decoded, 0), Resume::None);
        assert_eq!(st.plan(&[1, 2, 3], &[], 0), Resume::None);
    }

    /// Upstream: `qwen27_resume.zig` "a next turn without the reply's reasoning goes back to the rewind point inside the standing tokens".
    #[test]
    fn a_next_turn_without_the_replys_reasoning_goes_back_to_the_rewind_point_inside_the_standing_tokens() {
        let mut st = Standing { rewind_at: 4, ..Standing::default() };
        let context = [1u32, 2, 3, 4, 20, 21, 22, 23];
        st.leave(
            Leaving { at: 7, prompt_len: 5, context_len: 8, fill_at: 5, ended: true },
            &context,
            &[],
        );
        assert_eq!(st.rewind_at, 4);
        let next = [1u32, 2, 3, 4, 30, 23, 31];
        assert_eq!(st.plan(&next, &[[5, 6]], 0), Resume::Back(4));
        assert_eq!(st.plan(&next, &[[5, 6]], 4), Resume::None);
        assert_eq!(st.plan(&[1, 2, 9, 4, 30], &[], 0), Resume::None);
        assert_eq!(st.plan(&[1, 2, 3, 4], &[], 0), Resume::None);
        assert_eq!(st.plan(&next, &[[2, 3]], 0), Resume::None);
    }

    /// Upstream: `qwen27_resume.zig` "slot 0 keeps what a fresh pass would stand at, and the point a stream's pass saved".
    #[test]
    fn slot_0_keeps_what_a_fresh_pass_would_stand_at_and_the_point_a_streams_pass_saved() {
        let mut st = Standing::default();
        let context = [1u32, 2, 3, 4, 5, 6, 7, 8];
        let ok = Leaving { at: 8, prompt_len: 5, context_len: 8, fill_at: 5, ended: true };
        for l in [
            Leaving { at: 0, prompt_len: 5, context_len: 5, fill_at: 0, ended: true },
            Leaving { at: 3, prompt_len: 5, context_len: 5, fill_at: 2, ended: false },
            Leaving { at: 6, prompt_len: 5, context_len: 8, fill_at: 5, ended: true },
            Leaving { at: 8, prompt_len: 5, context_len: 8, fill_at: 5, ended: false },
        ] {
            st.leave(ok, &context, &[]);
            st.leave(l, &context, &[]);
            assert_eq!(st.tokens.len(), 0);
            let mut next = context.to_vec();
            next.push(9);
            assert_eq!(st.plan(&next, &[], 0), Resume::None);
        }
        st.rewind_at = 2;
        st.leave(
            Leaving { at: 3, prompt_len: 5, context_len: 5, fill_at: 3, ended: false },
            &context,
            &[[1, 4]],
        );
        assert_eq!(st.tokens, context[..3]);
        assert_eq!(st.spans, vec![[1, 3]]);
        assert_eq!(st.rewind_at, 2);
        st.rewind_at = 3;
        st.leave(
            Leaving { at: 3, prompt_len: 5, context_len: 5, fill_at: 3, ended: false },
            &context,
            &[],
        );
        assert_eq!(st.rewind_at, 0);
    }

    /// Upstream: `qwen27_resume.zig` "a warm pass that only extends slot 0 keeps the reply's rewind point for a diverging next turn".
    #[test]
    fn a_warm_pass_that_only_extends_slot_0_keeps_the_replys_rewind_point_for_a_diverging_next_turn() {
        let mut st = Standing { rewind_at: 4, ..Standing::default() };
        let context = [1u32, 2, 3, 4, 20, 21, 22, 23];
        st.leave(
            Leaving { at: 7, prompt_len: 5, context_len: 8, fill_at: 5, ended: true },
            &context,
            &[],
        );
        let warm = [1u32, 2, 3, 4, 20, 21, 22, 24, 25, 26];
        let n = match st.plan(&warm, &[[5, 7]], 0) {
            Resume::Here(x) => x,
            other => panic!("unexpected {other:?}"),
        };
        assert_eq!(n, 7);
        st.take(Resume::Here(n));
        st.leave(
            Leaving { at: 9, prompt_len: 10, context_len: 10, fill_at: 9, ended: false },
            &warm,
            &[[5, 7]],
        );
        assert_eq!(st.rewind_at, 4);
        st.leave(
            Leaving { at: 10, prompt_len: 10, context_len: 10, fill_at: 10, ended: true },
            &warm,
            &[[5, 7]],
        );
        assert_eq!(st.tokens, warm);
        assert_eq!(st.rewind_at, 4);
        let next = [1u32, 2, 3, 4, 30, 23, 31];
        assert_eq!(st.plan(&next, &[[5, 6]], 0), Resume::Back(4));
        let mut extended = warm.to_vec();
        extended.push(32);
        assert_eq!(st.plan(&extended, &[[5, 7]], 0), Resume::Here(10));
    }

    /// Upstream: `qwen27_resume.zig` "a rewind point past where the pass resumes, or none, is not carried".
    #[test]
    fn a_rewind_point_past_where_the_pass_resumes_or_none_is_not_carried() {
        let st = Standing { rewind_at: 4, ..Standing::default() };
        assert_eq!(st.carry(4), 4);
        assert_eq!(st.carry(9), 4);
        assert_eq!(st.carry(3), 0);
        assert_eq!(st.carry(0), 0);
        assert_eq!(Standing::default().carry(9), 0);
    }

    /// Upstream: `qwen27_resume.zig` "a warm pass over slot 0's conversation runs where it carries the rewind point, else steps aside".
    #[test]
    fn a_warm_pass_over_slot_0s_conversation_runs_where_it_carries_the_rewind_point_else_steps_aside() {
        let mut st = Standing { rewind_at: 4, ..Standing::default() };
        let context = [1u32, 2, 3, 4, 20, 21, 22, 23];
        st.leave(
            Leaving { at: 7, prompt_len: 5, context_len: 8, fill_at: 5, ended: true },
            &context,
            &[],
        );
        let warm = [1u32, 2, 3, 4, 30, 23, 31];
        assert_eq!(st.plan(&warm, &[[5, 6]], 0), Resume::Back(4));
        assert_eq!(st.carried(st.plan(&warm, &[[5, 6]], 0)), 4);
        assert_eq!(st.carried(st.plan(&warm, &[[5, 6]], 4)), 0);
        let plan = st.plan(&warm, &[[5, 6]], 0);
        st.take(plan);
        st.leave(
            Leaving { at: 7, prompt_len: 7, context_len: 7, fill_at: 7, ended: true },
            &warm,
            &[[5, 6]],
        );
        let mut extended = warm.to_vec();
        extended.push(40);
        assert_eq!(st.plan(&extended, &[[5, 6]], 0), Resume::Here(7));
        assert_eq!(
            st.plan(&[1, 2, 3, 4, 20, 21, 22, 23, 40], &[], 0),
            Resume::Back(4)
        );
        st.rewind_at = 0;
        assert_eq!(st.carried(st.plan(&extended, &[[5, 6]], 0)), 0);
        assert_eq!(st.carried(Resume::None), 0);
    }

    /// Upstream: `qwen27_resume.zig` "rule a, a warm pass carrying slot 0's rewind point runs beside a wide cache, else it yields".
    #[test]
    fn rule_a_a_warm_pass_carrying_slot_0s_rewind_point_runs_beside_a_wide_cache_else_it_yields() {
        let mut st = Standing { rewind_at: 4, ..Standing::default() };
        let context = [1u32, 2, 3, 4, 20, 21, 22, 23];
        st.leave(
            Leaving { at: 7, prompt_len: 5, context_len: 8, fill_at: 5, ended: true },
            &context,
            &[],
        );
        let warm = [1u32, 2, 3, 4, 30, 23, 31];
        let own = st.plan(&warm, &[[5, 6]], 0);
        assert!(st.warm_yields(false, own, own));
        st.wide = true;
        assert!(!st.warm_yields(false, own, own));
        assert!(st.warm_yields(false, own, st.plan(&warm, &[[5, 6]], 4)));
        assert!(!st.warm_yields(true, own, Resume::None));
        assert!(!st.warm_yields(false, Resume::None, Resume::None));
        st.rewind_at = 0;
        assert!(st.warm_yields(false, own, own));
        st.deinit();
        assert!(st.wide);
    }

    /// Upstream: `qwen27_resume.zig` "rule b, taking slot 0's record for a pass that extends it keeps the rewind point".
    #[test]
    fn rule_b_taking_slot_0s_record_for_a_pass_that_extends_it_keeps_the_rewind_point() {
        let mut st = Standing { rewind_at: 4, ..Standing::default() };
        let context = [1u32, 2, 3, 4, 20, 21, 22, 23];
        st.leave(
            Leaving { at: 7, prompt_len: 5, context_len: 8, fill_at: 5, ended: true },
            &context,
            &[],
        );
        st.take(st.plan(&[1, 2, 3, 4, 20, 21, 22, 24], &[[5, 7]], 0));
        assert_eq!(st.tokens.len(), 0);
        assert_eq!(st.rewind_at, 4);
        st.take(Resume::None);
        assert_eq!(st.rewind_at, 0);
    }

    /// Upstream: `qwen27_resume.zig` "rule c, slot 0 makes its rewind buffer where room holds it, even beside a cache with two states".
    #[test]
    fn rule_c_slot_0_makes_its_rewind_buffer_where_room_holds_it_even_beside_a_cache_with_two_states() {
        let full: u64 = 2496 << 20;
        assert_eq!(makes_rewind(1 << 30, 2 << 30, 5 << 30, full), Rewind::Wide);
        assert_eq!(makes_rewind(1 << 30, 2 << 30, 8 << 30, full), Rewind::Wide);
        assert_eq!(makes_rewind(1 << 30, 2 << 30, 4 << 30, full), Rewind::Tight);
        assert_eq!(makes_rewind(1 << 30, 1 << 30, full, full), Rewind::Tight);
        assert_eq!(makes_rewind(1 << 30, 2 << 30, 0, full), Rewind::Tight);
        assert_eq!(makes_rewind(2 << 30, 1 << 30, 0, full), Rewind::None);
        assert_eq!(makes_rewind(2 << 30, 1 << 30, 8 << 30, full), Rewind::None);
    }

    /// Upstream: `qwen27_resume.zig` "a follow-up sending the reply back as generated, restored at the cache's reply end, makes no point".
    #[test]
    fn a_followup_sending_the_reply_back_as_generated_restored_at_the_caches_reply_end_makes_no_point() {
        let mut st = Standing { rewind_at: 4, ..Standing::default() };
        let context = [1u32, 2, 3, 4, 20, 21, 22, 23];
        st.leave(
            Leaving { at: 7, prompt_len: 5, context_len: 8, fill_at: 5, ended: true },
            &context,
            &[],
        );
        assert_eq!(st.reply, [5, 7]);
        let mut next = context.to_vec();
        next.extend_from_slice(&[30, 31]);
        let spans = [[5u32, 8]];
        assert_eq!(st.plan(&next, &spans, 7), Resume::None);
        let replay = st.replayed(&next, &spans);
        st.take(Resume::None);
        assert_eq!(st.rewind_at, 0);
        assert!(replay.holds(7));
        assert!(!replay.holds(4));
        assert!(!replay.holds(0));
        let mut turn = next.clone();
        turn.extend_from_slice(&[40, 41, 42]);
        st.leave(
            Leaving { at: 12, prompt_len: 10, context_len: 13, fill_at: 10, ended: true },
            &turn,
            &spans,
        );
        assert_eq!(st.reply, [10, 12]);
        let again = [[5u32, 8], [10, 13]];
        let mut follow = turn.clone();
        follow.push(50);
        assert!(st.replayed(&follow, &again).holds(12));
        let mut diverging = next.clone();
        diverging.extend_from_slice(&[60, 42, 61]);
        let cut = [[5u32, 8], [10, 12]];
        assert_eq!(st.plan(&diverging, &cut, 9), Resume::None);
        assert!(!st.replayed(&diverging, &cut).holds(9));
        assert_eq!(st.replayed(&diverging, &[]), Replay::default());
    }

    /// Upstream: `qwen27_resume.zig` "a follow-up resuming in slot 0 past a reply kept as generated makes no point, carrying the old one".
    #[test]
    fn a_followup_resuming_in_slot_0_past_a_reply_kept_as_generated_makes_no_point_carrying_the_old_one() {
        let mut st = Standing { rewind_at: 4, ..Standing::default() };
        let context = [1u32, 2, 3, 4, 20, 21, 22, 23];
        st.leave(
            Leaving { at: 7, prompt_len: 5, context_len: 8, fill_at: 5, ended: true },
            &context,
            &[],
        );
        let mut warm = context.to_vec();
        warm.extend_from_slice(&[30, 31]);
        let plan = st.plan(&warm, &[[5, 8]], 0);
        st.take(plan);
        st.leave(
            Leaving { at: 9, prompt_len: 10, context_len: 10, fill_at: 9, ended: false },
            &warm,
            &[[5, 8]],
        );
        assert_eq!(st.reply, [5, 7]);
        st.leave(
            Leaving { at: 10, prompt_len: 10, context_len: 10, fill_at: 10, ended: true },
            &warm,
            &[[5, 8]],
        );
        assert_eq!(st.reply, [5, 7]);
        let mut follow = warm.clone();
        follow.push(32);
        assert_eq!(st.plan(&follow, &[[5, 8]], 0), Resume::Here(10));
        let replay = st.replayed(&follow, &[[5, 8]]);
        assert!(replay.holds(10));
        assert_eq!(st.plan(&[1, 2, 3, 4, 50, 23, 51], &[[5, 6]], 0), Resume::Back(4));
        st.take(Resume::Here(10));
        assert_eq!(st.rewind_at, 4);
        st.leave(
            Leaving { at: 3, prompt_len: 5, context_len: 5, fill_at: 3, ended: false },
            &context,
            &[],
        );
        assert_eq!(st.reply, [0, 0]);
    }

    /// Upstream: `qwen27_resume.zig` "a client dropping the reasoning, a cold turn or a pass that resumes nowhere makes a fresh point".
    #[test]
    fn a_client_dropping_the_reasoning_a_cold_turn_or_a_pass_that_resumes_nowhere_makes_a_fresh_point() {
        let mut st = Standing { rewind_at: 4, ..Standing::default() };
        assert!(!st.replayed(&[1, 2, 3], &[]).holds(0));
        let context = [1u32, 2, 3, 4, 20, 21, 22, 23];
        let reply = Leaving { at: 7, prompt_len: 5, context_len: 8, fill_at: 5, ended: true };
        st.leave(reply, &context, &[]);
        let warm = [1u32, 2, 3, 4, 30, 23, 31];
        let mut with_follow = warm.to_vec();
        with_follow.push(32);
        assert!(!st.replayed(&with_follow, &[[5, 6]]).holds(4));
        let back = st.plan(&warm, &[[5, 6]], 0);
        assert_eq!(back, Resume::Back(4));
        st.take(back);
        assert_eq!(st.reply, [0, 0]);
        st.leave(
            Leaving { at: 7, prompt_len: 7, context_len: 7, fill_at: 7, ended: true },
            &warm,
            &[[5, 6]],
        );
        let follow = [1u32, 2, 3, 4, 30, 23, 31, 32, 33];
        assert_eq!(st.plan(&follow, &[[5, 6]], 0), Resume::Here(7));
        assert!(!st.replayed(&follow, &[[5, 6]]).holds(7));
        st.leave(reply, &context, &[]);
        st.take(Resume::None);
        assert_eq!(st.reply, [0, 0]);
        assert_eq!(st.rewind_at, 0);
    }

    /// Upstream: `qwen27_resume.zig` "the history rewind is needed until two rounded full-context states fit".
    #[test]
    fn the_history_rewind_is_needed_until_two_rounded_full_context_states_fit() {
        let full: u64 = 4800 << 20;
        assert!(needs_rewind(5 << 30, full));
        assert!(needs_rewind(full, full));
        assert!(needs_rewind(2 * full - 1, full));
        assert!(!needs_rewind(2 * full, full));
        assert!(!needs_rewind(2 * full + 1, full));
        assert_eq!(rewind_end(33792, 34083, 34078), 34078);
        assert_eq!(rewind_end(33792, 34083, 0), 34083);
        assert_eq!(rewind_end(33792, 34083, 33792), 34083);
    }

    /// Upstream: `qwen27_resume.zig` "message starts reach Qwen3.8-27B under the switch, never a looped checkpoint".
    #[test]
    fn message_starts_reach_qwen38_27b_under_the_switch_never_a_looped_checkpoint() {
        assert_eq!(starts_for(true, false), MESSAGE_STARTS);
        assert_eq!(starts_for(true, true), 0);
        assert_eq!(starts_for(false, false), 0);
        assert_eq!(starts_for(false, true), 0);
    }

    /// Upstream: `qwen27_resume.zig` "a salted stream never uses standing slot state".
    #[test]
    fn a_salted_stream_never_uses_standing_slot_state() {
        assert!(plain(None));
        assert!(!plain(Some(1)));
    }

    // -- qwen27_resume_cache_test.zig --

    #[derive(Clone, Copy, Default)]
    struct Family {
        at: u32,
        sum: u64,
        spare_bytes: u64,
    }

    #[derive(Clone, Copy)]
    struct State {
        at: u32,
        sum: u64,
    }

    fn family_bytes(at: u32) -> u64 {
        let raw = (146u64 << 20) + u64::from(at) * (64 << 10);
        let aligned = raw + raw / 8;
        aligned.div_ceil(32 << 20) * (32 << 20)
    }

    /// Owned snapshot family: `save` and `restore` move the shared fixture state.
    #[derive(Clone, Default)]
    struct FamilyCell(Arc<Mutex<Family>>);

    struct OwnedFamily(FamilyCell);

    impl Snapshots for OwnedFamily {
        fn bytes(&self, at: u32) -> u64 {
            family_bytes(at)
        }

        fn save(
            &mut self,
            _owner: *mut core::ffi::c_void,
            at: u32,
        ) -> Result<Saved, StoreError> {
            let f = self.0.0.lock().unwrap();
            if f.at != at {
                return Err(StoreError::NotAtMark);
            }
            Ok(Box::new(State { at, sum: f.sum }))
        }

        fn restore(
            &mut self,
            _owner: *mut core::ffi::c_void,
            saved: &Saved,
        ) -> Result<(), StoreError> {
            let state = *saved
                .downcast_ref::<State>()
                .ok_or(StoreError::RestoreRejected)?;
            *self.0.0.lock().unwrap() = Family { at: state.at, sum: state.sum, spare_bytes: 0 };
            Ok(())
        }

        fn drop_saved(&mut self, _saved: Saved) {}

        fn saved_ptr(saved: &Saved) -> *mut core::ffi::c_void {
            saved
                .downcast_ref::<State>()
                .map_or(std::ptr::null_mut(), |s| s as *const State as *mut core::ffi::c_void)
        }

        fn spare(&mut self) -> u64 {
            self.0.0.lock().unwrap().spare_bytes
        }

        fn has_spare(&self) -> bool {
            true
        }
    }

    fn fresh(ids: &[u32]) -> u64 {
        let mut sum: u64 = 0;
        for &id in ids {
            sum = sum.wrapping_mul(31).wrapping_add(u64::from(id));
        }
        sum
    }

    fn point(from: u32, ids: &[u32], history: u32, marks: &[u32]) -> u32 {
        cache_point(true, from as usize, 2048, ids.len(), history, marks, &[], &[])
    }

    fn only_other(e: &Entry) -> bool {
        e.tokens.first() == Some(&2)
    }

    fn store_of(cell: &FamilyCell, rules: prompt_cache::Rules, budget: u64) -> Store<OwnedFamily> {
        Store::new(OwnedFamily(cell.clone()), rules, budget)
    }

    /// Upstream `Family.pass`: advance the family's running sum from the plan's resume point to the end.
    fn pass(
        cell: &FamilyCell,
        store: &mut Store<OwnedFamily>,
        ids: &[u32],
        from: u32,
        spans: &[Span],
        checkpoint: u32,
        marks: &[u32],
    ) -> u64 {
        if from == 0 {
            *cell.0.lock().unwrap() = Family::default();
        }
        let mut f = *cell.0.lock().unwrap();
        for &token in &ids[from as usize..] {
            f.sum = f.sum.wrapping_mul(31).wrapping_add(u64::from(token));
            f.at += 1;
            *cell.0.lock().unwrap() = f;
            if marks.contains(&f.at)
                || (f.at == checkpoint && checkpoint_fits(store, ids, f.at, marks, spans))
            {
                let _ = store.keep(ids, f.at, std::ptr::null_mut(), &[], spans);
            }
        }
        f.sum
    }

    /// Upstream: `qwen27_resume_cache_test.zig` "an optional history pin counts immovable states and promised room".
    #[test]
    fn an_optional_history_pin_counts_immovable_states_and_promised_room() {
        let cell = FamilyCell::default();
        cell.0.lock().unwrap().at = 5000;
        let mut store = store_of(
            &cell,
            prompt_cache::Rules { warm: tensorfold_core::prompt_rules::Warm::On, ..Default::default() },
            8 << 30,
        );
        let prompt = vec![1u32; 5108];
        let other = vec![2u32; 5001];
        assert!(store.keep(&prompt, 5000, std::ptr::null_mut(), &[], &[]));
        assert!(store.keep(&other, 5000, std::ptr::null_mut(), &[], &[]));
        let history_id = store.find(&prompt, &[], &[]).unwrap();
        let other_id = store.find(&other, &[], &[]).unwrap();
        let history_bytes = store.entry(history_id).bytes;
        let required = history_bytes + family_bytes(5107);
        let all = store.held() + family_bytes(5107);

        store.set_budget(required - 1);
        store.set_most(2);
        assert!(!pin_reply_history(&store, store.entry(history_id), 5000, 5107));
        store.set_budget(required);
        assert!(pin_reply_history(&store, store.entry(history_id), 5000, 5107));
        store.set_most(1);
        assert!(!pin_reply_history(&store, store.entry(history_id), 5000, 5107));

        store.set_keep_others(true);
        store.set_budget(all - 1);
        store.set_most(3);
        assert!(!pin_reply_history(&store, store.entry(history_id), 5000, 5107));
        store.set_budget(all);
        assert!(pin_reply_history(&store, store.entry(history_id), 5000, 5107));
        store.set_most(2);
        assert!(!pin_reply_history(&store, store.entry(history_id), 5000, 5107));
        store.set_keep_others(false);

        let serial = store.entry(other_id).serial;
        let borrowed_id = store.reborrow(serial).unwrap();
        store.set_budget(all - 1);
        store.set_most(3);
        assert!(!pin_reply_history(&store, store.entry(history_id), 5000, 5107));
        store.set_budget(all);
        assert!(pin_reply_history(&store, store.entry(history_id), 5000, 5107));
        store.release(borrowed_id);

        store.set_reservation_guard(Some(Guard {
            needed: Arc::new(only_other),
            exact: true,
            promised: ReserveRoom::default(),
            promise: None,
        }));
        store.set_budget(all - 1);
        assert!(!pin_reply_history(&store, store.entry(history_id), 5000, 5107));
        store.set_budget(all);
        assert!(pin_reply_history(&store, store.entry(history_id), 5000, 5107));
        store.set_most(2);
        assert!(!pin_reply_history(&store, store.entry(history_id), 5000, 5107));

        store.set_reservation_guard(Some(Guard {
            needed: Arc::new(|_| false),
            exact: false,
            promised: ReserveRoom { bytes: 1, slots: 0 },
            promise: None,
        }));
        store.set_budget(required);
        assert!(!pin_reply_history(&store, store.entry(history_id), 5000, 5107));
        store.set_budget(required + 1);
        assert!(pin_reply_history(&store, store.entry(history_id), 5000, 5107));
        store.set_reservation_guard(Some(Guard {
            needed: Arc::new(|_| false),
            exact: false,
            promised: ReserveRoom { bytes: 0, slots: 1 },
            promise: None,
        }));
        store.set_most(2);
        assert!(!pin_reply_history(&store, store.entry(history_id), 5000, 5107));
        store.set_most(3);
        assert!(pin_reply_history(&store, store.entry(history_id), 5000, 5107));
        assert!(!pin_reply_history(&store, store.entry(history_id), 4999, 5107));
    }

    /// Upstream: `qwen27_resume_cache_test.zig` "three reasoning-free turns resume with a full 16 GiB cache".
    #[test]
    fn three_reasoning_free_turns_resume_with_a_full_16_gib_cache() {
        let cell = FamilyCell::default();
        let mut store = store_of(
            &cell,
            prompt_cache::Rules {
                warm: tensorfold_core::prompt_rules::Warm::On,
                chunk: 512,
                chunk_marks: false,
                ..Default::default()
            },
            16 << 30,
        );
        let mut filler = vec![0u32; 8193];
        let mut seed: u32 = 900000;
        while store.held() + family_bytes(8192) <= store.budget() {
            for (i, id) in filler.iter_mut().enumerate() {
                *id = seed + i as u32;
            }
            *cell.0.lock().unwrap() = Family { at: 8192, sum: fresh(&filler[..8192]), spare_bytes: 0 };
            assert!(store.keep(&filler, 8192, std::ptr::null_mut(), &[], &[]));
            seed += filler.len() as u32;
        }
        assert!(store.held() > 15 << 30);
        let lengths = [34083usize, 34114, 34135];
        let mut prompt: Vec<u32> = (0..lengths[0]).map(|i| i as u32 + 1).collect();
        let mut previous_history: u32 = 0;
        for (turn, &n) in lengths.iter().enumerate() {
            let history = (n - 5) as u32;
            if turn > 0 {
                let plan = store.begin_rewind(&prompt, history, 3, &[], &[], std::ptr::null_mut(), &[]);
                assert_eq!(previous_history, plan.from);
                assert_eq!(plan.from, cell.0.lock().unwrap().at);
                assert_eq!(fresh(&prompt[..plan.from as usize]), cell.0.lock().unwrap().sum);
            }
            *cell.0.lock().unwrap() = Family { at: history, sum: fresh(&prompt[..history as usize]), spare_bytes: 0 };
            assert!(store.keep(&prompt, history, std::ptr::null_mut(), &[], &[]));
            let mut context = prompt.clone();
            context.resize(n + 256, 0);
            for (i, id) in context[n..].iter_mut().enumerate() {
                *id = 50000 + (turn as u32) * 300 + i as u32;
            }
            let stands = (context.len() - 1) as u32;
            *cell.0.lock().unwrap() = Family { at: stands, sum: fresh(&context[..stands as usize]), spare_bytes: 0 };
            let found = store.find(&context[..history as usize + 1], &[], &[]);
            let pin = found.and_then(|id| {
                let e = store.entry(id);
                if pin_reply_history(&store, e, history, stands) { Some(id) } else { None }
            });
            let borrowed = pin.and_then(|id| store.reborrow(store.entry(id).serial));
            let _ = store.keep_born(&context, n as u32, stands, std::ptr::null_mut(), &[], &[]);
            if let Some(id) = borrowed {
                store.release(id);
            }
            let kept = store
                .find(&prompt[..history as usize + 1], &[], &[])
                .expect("history evicted");
            assert_eq!(store.entry(kept).at, history);
            let reply = store.find(&context, &[], &[]).expect("reply end missing");
            assert_eq!(store.entry(reply).at, stands);
            assert!(store.held() <= store.budget());
            previous_history = history;
            if turn + 1 == lengths.len() {
                break;
            }
            let mut next: Vec<u32> = prompt.clone();
            next.resize(lengths[turn + 1], 0);
            next[..n + 14].copy_from_slice(&context[..n + 14]);
            for (i, id) in next[n + 14..].iter_mut().enumerate() {
                *id = 70000 + (turn as u32) * 100 + i as u32;
            }
            prompt = next;
        }
    }

    /// Upstream: `qwen27_resume_cache_test.zig` "A then B then A restores 2048 with a cache too small for the history".
    #[test]
    fn a_then_b_then_a_restores_2048_with_a_cache_too_small_for_the_history() {
        let cell = FamilyCell::default();
        let mut store = store_of(
            &cell,
            prompt_cache::Rules {
                warm: tensorfold_core::prompt_rules::Warm::On,
                chunk: 2048,
                chunk_marks: false,
                ..Default::default()
            },
            819 << 20,
        );
        let first: Vec<u32> = (1..=16000).collect();
        let other: Vec<u32> = (0..18000).map(|i| if i < 3 { i as u32 + 1 } else { 100000 + i as u32 }).collect();
        let mut next = first.clone();
        next.extend(std::iter::repeat_n(7u32, 12));
        let p = store.begin_rewind(&first, 15993, 3, &[], &[], std::ptr::null_mut(), &[]);
        assert_eq!(p.marks, vec![3]);
        assert_eq!(
            fresh(&first),
            pass(&cell, &mut store, &first, p.from, &[], point(p.from, &first, 15993, &p.marks), &p.marks)
        );
        assert!(!store.keep(&first, 15993, std::ptr::null_mut(), &[], &[]));
        let saved = OwnedFamily::saved_ptr(&store.entry(store.find(&next, &[], &[]).unwrap()).saved);
        let b = store.begin_rewind(&other, 17993, 3, &[], &[], std::ptr::null_mut(), &[]);
        assert_eq!(b.from, 3);
        assert_eq!(
            fresh(&other),
            pass(&cell, &mut store, &other, b.from, &[], point(b.from, &other, 17993, &b.marks), &b.marks)
        );
        let saved_b = OwnedFamily::saved_ptr(&store.entry(store.find(&next, &[], &[]).unwrap()).saved);
        assert_eq!(saved, saved_b);
        assert_eq!(store.counts.evicted, 0);
        let resumed = store.begin_rewind(&next, 16005, 15999, &[], &[], std::ptr::null_mut(), &[]);
        assert_eq!(resumed.from, 2048);
        assert_eq!(
            fresh(&next),
            pass(&cell, &mut store, &next, resumed.from, &[], point(resumed.from, &next, 16005, &resumed.marks), &resumed.marks)
        );
        assert!(store.held() <= store.budget());
    }

    /// Upstream: `qwen27_resume_cache_test.zig` "the cache checkpoint leaves the live slot available for an immediate next turn".
    #[test]
    fn the_cache_checkpoint_leaves_the_live_slot_available_for_an_immediate_next_turn() {
        let mut st = Standing::default();
        let context: Vec<u32> = (1..=16000).collect();
        st.leave(
            Leaving { at: 16000, prompt_len: 16000, context_len: 16000, fill_at: 16000, ended: true },
            &context,
            &[],
        );
        let mut next = context.clone();
        next.extend_from_slice(&[9, 10]);
        assert_eq!(point(0, &context, 15993, &[3]), 2048);
        assert_eq!(st.plan(&next, &[], 512), Resume::Here(16000));
        assert_eq!(st.plan(&[1, 2, 3, 999, 1000], &[], 3), Resume::None);
    }

    /// Upstream: `qwen27_resume_cache_test.zig` "fallback respects physical cuts, spans and already planned history states".
    #[test]
    fn fallback_respects_physical_cuts_spans_and_already_planned_history_states() {
        assert_eq!(cache_point(false, 0, 512, 16000, 15993, &[3], &[], &[]), 0);
        assert_eq!(cache_point(true, 0, 512, 16000, 15993, &[15993], &[], &[]), 0);
        assert_eq!(cache_point(true, 0, 512, 100, 93, &[], &[], &[]), 0);
        assert_eq!(cache_point(true, 15900, 512, 16000, 15993, &[], &[], &[]), 0);
        assert_eq!(cache_point(true, 0, 512, 16000, 15993, &[3], &[256], &[]), 256);
        assert_eq!(cache_point(true, 0, 512, 16000, 15993, &[3], &[], &[[128, 200]]), 128);
    }

    /// Upstream: `qwen27_resume_cache_test.zig` "fallback admission reserves future marks, spare buffers and state slots".
    #[test]
    fn fallback_admission_reserves_future_marks_spare_buffers_and_state_slots() {
        let cell = FamilyCell::default();
        let mut store = store_of(&cell, prompt_cache::Rules::default(), 512 << 20);
        let ids = vec![1u32; 5000];
        assert!(checkpoint_fits(&mut store, &ids, 2048, &[], &[]));
        assert!(!checkpoint_fits(&mut store, &ids, 2048, &[4096], &[]));
        store.set_budget(320 << 20);
        cell.0.lock().unwrap().spare_bytes = 32 << 20;
        assert!(!checkpoint_fits(&mut store, &ids, 2048, &[], &[]));
        cell.0.lock().unwrap().spare_bytes = 0;
        assert!(checkpoint_fits(&mut store, &ids, 2048, &[], &[]));
        store.set_budget(512 << 20);
        store.set_most(0);
        assert!(!checkpoint_fits(&mut store, &ids, 2048, &[], &[]));
        store.set_most(1);
        assert!(!checkpoint_fits(&mut store, &ids, 512, &[1024], &[]));
        store.set_hold(true);
        assert!(!checkpoint_fits(&mut store, &ids, 2048, &[], &[]));
        store.set_hold(false);
        *cell.0.lock().unwrap() = Family { at: 2048, sum: fresh(&ids[..2048]), spare_bytes: 0 };
        assert!(store.keep(&ids, 2048, std::ptr::null_mut(), &[], &[]));
        let clock = store.clock();
        assert!(!checkpoint_fits(&mut store, &ids, 2048, &[], &[]));
        assert_eq!(clock, store.clock());
        assert!(!checkpoint_fits(&mut store, &ids, 2051, &[], &[]));
        assert_eq!(store.counts.evicted, 0);
        assert_eq!(family_bytes(3), 192 << 20);
        assert_eq!(family_bytes(2048), 320 << 20);
        assert_eq!(family_bytes(15650), 1280 << 20);
        store.set_budget(544 << 20);
        store.set_most(2);
        assert!(checkpoint_fits(&mut store, &ids, 512, &[2048], &[]));
        assert!(!checkpoint_fits(&mut store, &ids, 512, &[2048], &[[1000, 2000]]));
        let other_key = vec![2u32; 5000];
        assert!(!checkpoint_fits(&mut store, &other_key, 512, &[2048], &[]));
    }

    /// Upstream: `qwen27_resume_cache_test.zig` "a 2048 checkpoint stays reachable beside 512 row decoding chunks".
    #[test]
    fn a_2048_checkpoint_stays_reachable_beside_512_row_decoding_chunks() {
        for from in [0usize, 3] {
            let checkpoint = cache_point(true, from, 2048, 16000, 15993, &[3], &[], &[]);
            assert_eq!(checkpoint, (from + 2048) as u32);
            let mut at = from;
            while at < checkpoint as usize {
                let end = chunk_end(at, 512, 16000, &[], &[]);
                at = end.min(checkpoint as usize);
            }
            assert_eq!(at, checkpoint as usize);
        }
    }
}
