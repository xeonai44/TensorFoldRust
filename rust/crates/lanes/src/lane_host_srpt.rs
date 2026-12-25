//! TENSORFOLD_PREFILL_ORDER=srpt: the side with less estimated work left
//! takes the next round.
//!
//! Port of `zig/src/core/lane_host_srpt.zig` (302 lines). The Zig module is a
//! plain struct plus stream-list helpers; the Rust port keeps the same fields
//! and arithmetic, reads the environment through a supplied closure so tests
//! never mutate the process environment, and takes `&Stream` slices.

use crate::lane_host_fill::process_env;
use crate::stream::Stream;

/// Upstream: `lane_host_srpt.zig:5  pub const Srpt`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Srpt {
    /// TENSORFOLD_PREFILL_ORDER=srpt; off keeps the fixed share and main's order.
    pub on: bool,
    /// the long prompt's least share of wall time beside replies: it always makes progress
    pub floor: f64,
    /// EMA of a prompt row's fill time; 0 until a step is timed
    pub fill_ns_row: f64,
    /// a decode round's time, averaged over `round_alpha`; 0 until a round is timed
    pub round_ns: f64,
    /// the tokens a round commits, all streams together, averaged with it
    pub round_tokens: f64,
    /// rounds sampled: their plain mean until `round_alpha` takes over
    pub rounds: u32,
    /// EMA of the think blocks this server has seen close, in tokens; 0 until one has
    pub think_ema: f64,
}

impl Default for Srpt {
    fn default() -> Srpt {
        Srpt::default_with_floor()
    }
}

impl Srpt {
    /// the weight a new fill sample carries
    pub const ALPHA: f64 = 0.25;
    /// drafts land in bursts: a round's tokens swing threefold, a stretch of them doesn't
    pub const ROUND_ALPHA: f64 = 1.0 / 32.0;
    /// a reply goes first when it would end within this part of the fill left; near a tie the prompt keeps its lead
    pub const MARGIN: f64 = 0.25;

    fn default_with_floor() -> Srpt {
        Srpt {
            on: false,
            floor: 0.1,
            fill_ns_row: 0.0,
            round_ns: 0.0,
            round_tokens: 0.0,
            rounds: 0,
            think_ema: 0.0,
        }
    }

    /// Upstream: `lane_host_srpt.zig:18  pub fn fromEnv`.
    pub fn from_env() -> Srpt {
        Srpt::from_env_with(&process_env)
    }

    /// `fromEnv` over a supplied environment reader (the safe seam for tests).
    pub fn from_env_with(get: &dyn Fn(&str) -> Option<String>) -> Srpt {
        match get("TENSORFOLD_PREFILL_ORDER") {
            Some(text) => Srpt::from_text(&text),
            None => Srpt::default_with_floor(),
        }
    }

    /// A family's default order: `on` unless the env names one.
    ///
    /// Upstream: `lane_host_srpt.zig:23  pub fn withDefault`.
    pub fn with_default(on: bool) -> Srpt {
        Srpt::with_default_with(on, &process_env)
    }

    /// `withDefault` over a supplied environment reader.
    pub fn with_default_with(on: bool, get: &dyn Fn(&str) -> Option<String>) -> Srpt {
        match get("TENSORFOLD_PREFILL_ORDER") {
            Some(text) => Srpt::from_text(&text),
            None => Srpt {
                on,
                ..Srpt::default_with_floor()
            },
        }
    }

    /// `srpt`; anything else is off.
    ///
    /// Upstream: `lane_host_srpt.zig:28  pub fn fromText`.
    pub fn from_text(text: &str) -> Srpt {
        Srpt {
            on: text.trim_matches(|c| c == ' ' || c == '\t') == "srpt",
            ..Srpt::default_with_floor()
        }
    }

    /// A prompt step that filled `rows` in `ns`: its rows' fill time. No rows
    /// shown is no sample.
    ///
    /// Upstream: `lane_host_srpt.zig:33  pub fn filled`.
    pub fn filled(&mut self, rows: u64, ns: i64) {
        if rows == 0 || ns <= 0 {
            return;
        }
        self.fill_ns_row = ema(self.fill_ns_row, ns as f64 / rows as f64);
    }

    /// A decode round of `ns` that committed `tokens` over every live stream.
    ///
    /// Upstream: `lane_host_srpt.zig:39  pub fn rounded`.
    pub fn rounded(&mut self, ns: i64, tokens: u64) {
        if ns <= 0 || tokens == 0 {
            return;
        }
        self.rounds = self.rounds.saturating_add(1);
        let w = Srpt::ROUND_ALPHA.max(1.0 / f64::from(self.rounds));
        self.round_ns += w * (ns as f64 - self.round_ns);
        self.round_tokens += w * (tokens as f64 - self.round_tokens);
    }

    /// A think block of `len` tokens has closed: reasoning replies are
    /// estimated by it from here on.
    ///
    /// Upstream: `lane_host_srpt.zig:48  pub fn thought`.
    pub fn thought(&mut self, len: usize) {
        self.think_ema = ema(self.think_ema, len as f64);
    }

    /// A stream whose think block has closed joins the average once, also when
    /// its reply ended in that round.
    ///
    /// Upstream: `lane_host_srpt.zig:53  pub fn seen`.
    pub fn seen(&mut self, stream: &mut Stream<'_>) {
        let Some(at) = stream.answer_from else {
            return;
        };
        if stream.think_seen {
            return;
        }
        stream.think_seen = true;
        self.thought(at);
    }

    /// A reasoning reply's work left: its answer quota plus the reasoning left
    /// by the think blocks seen, else `left`.
    ///
    /// Upstream: `lane_host_srpt.zig:61  pub fn estimate`.
    pub fn estimate(
        &self,
        left: i64,
        answer_max: u32,
        answer_from: Option<usize>,
        emitted_len: usize,
    ) -> i64 {
        if answer_max == 0 || answer_from.is_some() || self.think_ema <= 0.0 {
            return left;
        }
        let done = emitted_len as f64;
        let reasoning_left = if done < self.think_ema {
            self.think_ema - done
        } else {
            done
        };
        let work = answer_max as f64 + reasoning_left;
        left.min(work.min(9.0e15) as i64)
    }

    /// Whether a reply would end within `margin` of the long prompt's estimated
    /// time left; false before both samples.
    ///
    /// Upstream: `lane_host_srpt.zig:74  pub fn decodeFirst`.
    pub fn decode_first(&self, fill_rows_left: u64, reply_tokens_left: &[i64]) -> bool {
        if !self.on
            || self.fill_ns_row <= 0.0
            || self.round_ns <= 0.0
            || self.round_tokens <= 0.0
        {
            return false;
        }
        let runnable = reply_tokens_left.iter().filter(|&&t| t > 0).count();
        if runnable == 0 {
            return false;
        }
        let per_round = (self.round_tokens / runnable as f64).max(1e-9);
        let fill_ns = fill_rows_left as f64 * self.fill_ns_row;
        for &t in reply_tokens_left {
            if t <= 0 {
                continue;
            }
            if t as f64 * self.round_ns / per_round < fill_ns * Srpt::MARGIN {
                return true;
            }
        }
        false
    }

    /// Whether a prompt of `rows` rows to fill can lend replies more: `lent_ns`
    /// so far, `margin` of its time at most.
    ///
    /// Upstream: `lane_host_srpt.zig:89  pub fn lends`.
    pub fn lends(&self, rows: u64, lent_ns: f64) -> bool {
        lent_ns < rows as f64 * self.fill_ns_row * Srpt::MARGIN
    }

    /// The prompt's share of a step: `p`, at most the floor when a reply goes
    /// first; a whole prompt stays whole.
    ///
    /// Upstream: `lane_host_srpt.zig:94  pub fn share`.
    pub fn share(&self, decode_first: bool, p: f64, whole: bool) -> f64 {
        if decode_first && !whole {
            p.min(self.floor)
        } else {
            p
        }
    }
}

fn ema(old: f64, sample: f64) -> f64 {
    if old > 0.0 {
        old + Srpt::ALPHA * (sample - old)
    } else {
        sample
    }
}

/// The runnable replies' tokens left (a reasoning one's by `Srpt::estimate`)
/// into `buf`; later replies are left out.
///
/// Upstream: `lane_host_srpt.zig:100  pub fn replyTokens`.
pub fn reply_tokens<'a>(
    srpt: &Srpt,
    live: &[&Stream<'_>],
    buf: &'a mut [i64],
) -> &'a [i64] {
    let mut n = 0usize;
    for s in live {
        if n == buf.len() {
            break;
        }
        if s.finished || s.paused {
            continue;
        }
        buf[n] = srpt.estimate(
            s.budget_left(),
            s.answer_max,
            s.answer_from,
            s.emitted().len(),
        );
        n += 1;
    }
    &buf[..n]
}

/// `reply_tokens` over the core's live stream pointers.
///
/// Upstream: `lane_host_srpt.zig:100  pub fn replyTokens` over `h.core.live.items`.
///
/// # Safety
///
/// Every pointer in `live` is a live boxed stream under the crate's invariants
/// (lib.rs), and the caller holds the core lock.
pub unsafe fn reply_tokens_ptrs<'a>(
    srpt: &Srpt,
    live: &[*mut Stream<'_>],
    buf: &'a mut [i64],
) -> &'a [i64] {
    let mut n = 0usize;
    for &s in live {
        if n == buf.len() {
            break;
        }
        // SAFETY: the caller owns the core and each pointer is live.
        let stream = unsafe { &*s };
        if stream.finished || stream.paused {
            continue;
        }
        buf[n] = srpt.estimate(
            stream.budget_left(),
            stream.answer_max,
            stream.answer_from,
            stream.emitted().len(),
        );
        n += 1;
    }
    &buf[..n]
}

/// The tokens every live stream has emitted: a round's committed tokens are
/// the difference across it.
///
/// Upstream: `lane_host_srpt.zig:112  pub fn emittedTotal`.
pub fn emitted_total(live: &[&Stream<'_>]) -> u64 {
    let mut n: u64 = 0;
    for s in live {
        n = n.saturating_add(s.emitted().len() as u64);
    }
    n
}

/// A decode round of `ns` that ran over `live`, `before` being `emitted_total`
/// taken before it.
///
/// Upstream: `lane_host_srpt.zig:119  pub fn round`.
pub fn round(srpt: &mut Srpt, ns: i64, live: &mut [&mut Stream<'_>], before: u64) {
    let after = live
        .iter()
        .fold(0u64, |n, s| n.saturating_add(s.emitted().len() as u64));
    srpt.rounded(ns, after.saturating_sub(before));
    for t in live {
        srpt.seen(t);
    }
}

/// A decode round over the core's live stream pointers: the host's engine
/// thread owns them for the round.
///
/// Upstream: `lane_host_srpt.zig:119` over `h.core.live.items`.
///
/// # Safety
///
/// Every pointer in `live` is a live boxed stream owned by the engine under
/// the crate's invariants (lib.rs), and the caller holds the core lock.
pub unsafe fn round_ptrs(srpt: &mut Srpt, ns: i64, live: &[*mut Stream<'_>], before: u64) {
    let after = live
        .iter()
        .fold(0u64, |n, &s| {
            // SAFETY: the caller owns the core and each pointer is live.
            let len = unsafe { (*s).emitted().len() as u64 };
            n.saturating_add(len)
        });
    srpt.rounded(ns, after.saturating_sub(before));
    for &s in live {
        // SAFETY: the caller owns the core and each pointer is live.
        let stream = unsafe { &mut *s };
        srpt.seen(stream);
    }
}

/// `emitted_total` over the core's live stream pointers.
///
/// # Safety
///
/// Every pointer in `live` is live under the crate's invariants and the caller
/// holds the core lock.
pub unsafe fn emitted_total_ptrs(live: &[*mut Stream<'_>]) -> u64 {
    let mut n: u64 = 0;
    for &s in live {
        // SAFETY: the caller owns the core and each pointer is live.
        n = n.saturating_add(unsafe { (*s).emitted().len() as u64 });
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lane_host; // for `test_host`
    use crate::lane_host_fill::Share;

    fn env<'a>(vars: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |name| {
            vars.iter()
                .find(|(k, _)| *k == name)
                .map(|(_, v)| (*v).to_string())
        }
    }

    /// Upstream: `lane_host_srpt.zig:124  test "TENSORFOLD_PREFILL_ORDER: srpt is on, anything else or unset is off"`.
    #[test]
    fn tensorfold_prefill_order_srpt_is_on_anything_else_or_unset_is_off() {
        let none = env(&[]);
        assert!(!Srpt::from_env_with(&none).on);
        assert!(Srpt::from_env_with(&env(&[("TENSORFOLD_PREFILL_ORDER", "srpt")])).on);
        for text in ["", "SRPT", "fcfs", "1", "srpt2"] {
            assert!(!Srpt::from_text(text).on, "{text:?}");
        }
        assert!(Srpt::from_text(" srpt\t").on);
    }

    /// Upstream: `lane_host_srpt.zig:136  test "TENSORFOLD_PREFILL_ORDER: a family's default stands until the env names an order"`.
    #[test]
    fn a_familys_default_stands_until_the_env_names_an_order() {
        let none = env(&[]);
        assert!(Srpt::with_default_with(true, &none).on);
        assert!(!Srpt::with_default_with(false, &none).on);
        let fifo = env(&[("TENSORFOLD_PREFILL_ORDER", "fifo")]);
        assert!(!Srpt::with_default_with(true, &fifo).on);
        let srpt = env(&[("TENSORFOLD_PREFILL_ORDER", "srpt")]);
        assert!(Srpt::with_default_with(false, &srpt).on);
    }

    /// Upstream: `lane_host_srpt.zig:149  test "srpt: no sample yet is no order; a short reply goes first, a long one does not"`.
    #[test]
    fn no_sample_yet_is_no_order_a_short_reply_goes_first_a_long_one_does_not() {
        let mut s = Srpt {
            on: true,
            ..Srpt::default_with_floor()
        };
        assert!(!s.decode_first(900_000, &[200]));
        s.filled(1000, 500_000_000); // 0.5 ms a row
        assert!(!s.decode_first(900_000, &[200]));
        s.rounded(60_000_000, 2);
        s.rounded(60_000_000, 4);
        assert_eq!(s.round_tokens, 3.0);
        assert!(s.decode_first(900_000, &[200]));
        assert!(!s.decode_first(1_000, &[1_000_000]));
        assert!(!s.decode_first(900_000, &[6_000]));
        assert!(s.decode_first(900_000, &[5_000]));
        assert!(!s.decode_first(900_000, &[0, -1]));
        assert_eq!(s.share(true, 1.0, false), 0.1);
        assert_eq!(s.share(false, 1.0, false), 1.0);
    }

    /// Upstream: `lane_host_srpt.zig:166  test "srpt: a burst of landed drafts doesn't swing the estimate"`.
    #[test]
    fn a_burst_of_landed_drafts_doesnt_swing_the_estimate() {
        let mut s = Srpt {
            on: true,
            ..Srpt::default_with_floor()
        };
        s.filled(1000, 3_000_000_000);
        for i in 0..64 {
            s.rounded(40_000_000, if i % 2 == 0 { 1 } else { 5 });
        }
        let before = s.round_tokens;
        s.rounded(40_000_000, 5);
        s.rounded(40_000_000, 5);
        assert!((s.round_tokens - before).abs() < 0.2);
        for _ in 0..8 {
            s.rounded(40_000_000, 1);
            s.rounded(40_000_000, 5);
            assert!(!s.decode_first(32_000, &[8_000]));
            assert!(s.decode_first(32_000, &[1_000]));
        }
    }

    /// Upstream: `lane_host_srpt.zig:182  test "srpt: a prompt lends at most a quarter of its own time, however many replies keep coming"`.
    #[test]
    fn a_prompt_lends_at_most_a_quarter_of_its_own_time_however_many_replies_keep_coming() {
        let mut s = Srpt {
            on: true,
            ..Srpt::default_with_floor()
        };
        s.filled(1000, 3_000_000_000);
        assert!(s.lends(8_000, 0.0));
        assert!(s.lends(8_000, 5_999_000_000.0));
        assert!(!s.lends(8_000, 6_000_000_000.0));
        assert!(!s.lends(0, 0.0));
    }

    /// Upstream: `lane_host_srpt.zig:191  test "srpt: a step at the floor owes nine times its time; a whole step owes nothing"`.
    #[test]
    fn a_step_at_the_floor_owes_nine_times_its_time_a_whole_step_owes_nothing() {
        let s = Srpt {
            on: true,
            ..Srpt::default_with_floor()
        };
        let mut share = Share::default();
        share.stepped_at(1000, true, s.share(true, 1.0, false));
        assert_eq!(share.debt_ns, 9000);
        share.stepped_at(1000, true, s.share(false, 1.0, false));
        assert_eq!(share.debt_ns, 9000);
        let mut whole = Share::default();
        whole.stepped_at(1000, true, 1.0);
        assert_eq!(whole.debt_ns, 0);
        whole.stepped_at(1000, false, 0.1);
        assert_eq!(whole.debt_ns, 0);
    }

    /// Upstream: `lane_host_srpt.zig:205  test "srpt honours --decode-share: its share when the prompt goes first, the floor at most otherwise, 0 whole"`.
    #[test]
    fn srpt_honours_decode_share_its_share_when_the_prompt_goes_first_the_floor_at_most_otherwise_zero_whole() {
        let s = Srpt {
            on: true,
            ..Srpt::default_with_floor()
        };
        assert_eq!(s.share(false, 0.5, false), 0.5);
        assert_eq!(s.share(true, 0.5, false), 0.1);
        assert_eq!(s.share(true, 0.05, false), 0.05);
        assert_eq!(s.share(true, 1.0, true), 1.0);
        assert_eq!(s.share(false, 1.0, true), 1.0);
    }

    /// Upstream: `lane_host_srpt.zig:214  test "srpt off: the host's share and debt are main's"`.
    #[test]
    fn srpt_off_the_hosts_share_and_debt_are_mains() {
        let host = lane_host::LaneHost::test_host(2);
        assert!(!host.srpt().on);
        assert_eq!(host.share().p, 1.0);
    }

    /// Upstream: `lane_host_srpt.zig:230  test "srpt: a reply that reasons is its answer quota plus the reasoning left, once a think block has been seen"`.
    #[test]
    fn a_reply_that_reasons_is_its_answer_quota_plus_the_reasoning_left_once_a_think_block_has_been_seen() {
        let mut s = Srpt {
            on: true,
            ..Srpt::default_with_floor()
        };
        assert_eq!(s.estimate(262_000, 2_000, None, 100), 262_000);
        s.thought(1_000);
        assert_eq!(s.estimate(262_000, 2_000, None, 100), 2_900);
        assert_eq!(s.estimate(262_000, 2_000, None, 3_000), 5_000);
        assert_eq!(s.estimate(1_500, 2_000, None, 100), 1_500);
        assert_eq!(s.estimate(262_000, 0, None, 100), 262_000);
        assert_eq!(s.estimate(1_200, 2_000, Some(700), 900), 1_200);
    }

    /// Upstream: `lane_host_srpt.zig:241  test "srpt: a reasoning reply with a short think block goes first beside a long prompt, a long one does not"`.
    #[test]
    fn a_reasoning_reply_with_a_short_think_block_goes_first_beside_a_long_prompt_a_long_one_does_not() {
        let mut s = Srpt {
            on: true,
            ..Srpt::default_with_floor()
        };
        s.filled(1000, 1_000_000_000);
        s.rounded(30_000_000, 3);
        assert!(!s.decode_first(110_000, &[262_000]));
        s.thought(500);
        assert!(s.decode_first(110_000, &[s.estimate(262_000, 1_000, None, 100)]));
        s.thought(20_000);
        s.thought(20_000);
        s.thought(20_000);
        assert!(!s.decode_first(110_000, &[s.estimate(262_000, 1_000, None, 100)]));
    }

    fn stream(
        id: &'static str,
        max_new: u32,
        think_end: Option<u32>,
        answer_max: u32,
    ) -> Stream<'static> {
        Stream::init(crate::stream::Spec {
            id,
            answer_max,
            think_end: think_end.map(|t| t as i64).unwrap_or(-1),
            ..crate::stream::Spec::new(id, &[1], max_new)
        })
    }

    /// Upstream: `lane_host_srpt.zig:254  test "srpt: a reasoning stream under a reserve counts as main before the first think block, then goes first"`.
    #[test]
    fn a_reasoning_stream_under_a_reserve_counts_as_main_before_the_first_think_block_then_goes_first() {
        let mut s = Srpt {
            on: true,
            ..Srpt::default_with_floor()
        };
        s.filled(1000, 1_000_000_000);
        s.rounded(30_000_000, 3);
        let mut reply = stream("r", 262_444, Some(91), 300);
        reply.commit(&[5, 6, 7], &[]).unwrap();
        let mut buf = [0i64; 4];
        {
            let live = [&reply];
            assert_eq!(reply_tokens(&s, &live, &mut buf)[0], 262_441);
            assert!(!s.decode_first(110_000, reply_tokens(&s, &live, &mut buf)));
        }
        s.thought(500);
        {
            let live = [&reply];
            assert_eq!(reply_tokens(&s, &live, &mut buf)[0], 797);
            assert!(s.decode_first(110_000, reply_tokens(&s, &live, &mut buf)));
        }
        reply.commit(&[8, 91], &[]).unwrap();
        let live = [&reply];
        assert_eq!(reply_tokens(&s, &live, &mut buf)[0], 300);
    }

    /// Upstream: `lane_host_srpt.zig:273  test "srpt: a think block's length joins the average once, when its reply has closed it"`.
    #[test]
    fn a_think_blocks_length_joins_the_average_once_when_its_reply_has_closed_it() {
        let mut s = Srpt {
            on: true,
            ..Srpt::default_with_floor()
        };
        let mut a = stream("a", 100, Some(91), 10);
        let mut b = stream("b", 100, Some(91), 10);
        a.commit(&[5, 6, 7, 91], &[]).unwrap();
        round(&mut s, 1_000_000, &mut [&mut a, &mut b], 0);
        assert_eq!(s.think_ema, 4.0);
        round(&mut s, 1_000_000, &mut [&mut a, &mut b], 0);
        assert_eq!(s.think_ema, 4.0);
        b.commit(&[5, 6, 7, 8, 9, 10, 11, 91], &[]).unwrap();
        round(&mut s, 1_000_000, &mut [&mut a, &mut b], 0);
        assert_eq!(s.think_ema, 5.0); // 4 + (8 - 4) / 4
    }

    /// Upstream: `lane_host_srpt.zig:291  test "srpt: a think block that closes in the round that ends its reply joins the average"`.
    #[test]
    fn a_think_block_that_closes_in_the_round_that_ends_its_reply_joins_the_average() {
        let mut s = Srpt {
            on: true,
            ..Srpt::default_with_floor()
        };
        let mut r = stream("r", 5, Some(91), 2);
        r.commit(&[5, 6, 7, 91, 8], &[]).unwrap();
        assert!(r.finished);
        s.seen(&mut r);
        assert_eq!(s.think_ema, 4.0);
        s.seen(&mut r);
        assert_eq!(s.think_ema, 4.0);
    }
}
