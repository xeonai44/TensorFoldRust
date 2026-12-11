//! Which draft source a GLM stream's next round uses: DFlash2 or the MTP
//! head, by each one's measured tokens a millisecond.
//!
//! Port of `zig/src/families/glm/metal_dflash_source.zig` (356 lines).

/// The two draft sources (metal_dflash_source.zig:4 Source).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Dflash,
    Mtp,
}

impl Source {
    fn index(self) -> usize {
        match self {
            Source::Dflash => 0,
            Source::Mtp => 1,
        }
    }

    fn other(self) -> Source {
        match self {
            Source::Dflash => Source::Mtp,
            Source::Mtp => Source::Dflash,
        }
    }
}

/// The rule's constants (metal_dflash_source.zig:7 Rule).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rule {
    /// DFlash2 rounds a stream runs before its first choice.
    pub first_dflash: u32,
    /// DFlash2 stays, unprobed, at this many tokens a round times its
    /// rounds' ms over the head's.
    pub keep_tokens: f64,
    /// MTP head rounds that settle a choice the drafter's tokens did not.
    pub probe_mtp: u32,
    /// Rounds between probes of the head while on DFlash2.
    pub probe_every: u32,
    /// Rounds between probes of DFlash2 while on the head.
    pub back_every: u32,
    pub probe_len: u32,
    /// The latest rounds each source's yield averages (at most
    /// [`Yield::MOST`]).
    pub watch: u32,
    /// A periodic probe back from MTP must beat it by this ratio.
    pub reprobe_margin: f64,
}

/// The production rule's constants.
pub const DEFAULT_RULE: Rule = Rule {
    first_dflash: 8,
    keep_tokens: 2.3,
    probe_mtp: 5,
    probe_every: 128,
    back_every: 64,
    probe_len: 2,
    watch: 8,
    reprobe_margin: 1.0,
};

impl Default for Rule {
    fn default() -> Self {
        DEFAULT_RULE
    }
}

/// The shared-window rule: faster settling, fewer noisy re-probes
/// (metal_dflash_source.zig:19 shared_rule).
pub const SHARED_RULE: Rule = Rule {
    first_dflash: 4,
    probe_mtp: 4,
    back_every: 256,
    watch: 6,
    reprobe_margin: 1.05,
    ..DEFAULT_RULE
};

/// A source's latest rounds: tokens and ms, the newest `MOST` of them
/// (metal_dflash_source.zig:28 Yield).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Yield {
    tokens: [f64; Yield::MOST],
    ms: [f64; Yield::MOST],
    n: u32,
}

impl Yield {
    /// The rounds kept.
    pub const MOST: usize = 16;
}

impl Default for Yield {
    fn default() -> Self {
        Yield {
            tokens: [0f64; Self::MOST],
            ms: [0f64; Self::MOST],
            n: 0,
        }
    }
}

impl Yield {
    /// One round's tokens and ms, replacing the oldest.
    pub fn add(&mut self, tokens: f64, ms: f64) {
        let at = self.n as usize % Self::MOST;
        self.tokens[at] = tokens;
        self.ms[at] = ms;
        self.n += 1;
    }

    fn sum(xs: &[f64; Self::MOST], n: u32, k: u32) -> f64 {
        let mut total = 0f64;
        let mut i = 0u32;
        while i < k.min(n).min(Self::MOST as u32) {
            total += xs[(n - 1 - i) as usize % Self::MOST];
            i += 1;
        }
        total
    }

    /// Tokens a round over the latest `k` rounds (0 before any).
    pub fn per_round(&self, k: u32) -> f64 {
        let c = k.min(self.n).min(Self::MOST as u32);
        if c == 0 {
            0.0
        } else {
            Self::sum(&self.tokens, self.n, k) / f64::from(c)
        }
    }

    /// Ms a round over the latest `k` rounds (0 before any).
    pub fn ms_round(&self, k: u32) -> f64 {
        let c = k.min(self.n).min(Self::MOST as u32);
        if c == 0 {
            0.0
        } else {
            Self::sum(&self.ms, self.n, k) / f64::from(c)
        }
    }

    /// Tokens a ms over the latest `k` rounds (0 before any).
    pub fn per_ms(&self, k: u32) -> f64 {
        let ms = Self::sum(&self.ms, self.n, k);
        if ms <= 0.0 {
            0.0
        } else {
            Self::sum(&self.tokens, self.n, k) / ms
        }
    }
}

/// One stream's choice (metal_dflash_source.zig:71 Chooser).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Chooser {
    pub current: Source,
    yields: [Yield; 2],
    pub chosen: bool,
    probed: bool,
    since: u32,
    probing: u32,
    probe: Source,
    settle: bool,
}

impl Default for Chooser {
    fn default() -> Self {
        Chooser {
            current: Source::Dflash,
            yields: [Yield::default(); 2],
            chosen: false,
            probed: false,
            since: 0,
            probing: 0,
            probe: Source::Mtp,
            settle: false,
        }
    }
}

impl Chooser {
    /// The round that ran on `used` gained `tokens` in `ms`.
    pub fn observe(&mut self, used: Source, tokens: f64, ms: f64) {
        if ms <= 0.0 {
            return;
        }
        self.yields[used.index()].add(tokens, ms);
    }

    fn y(&self, s: Source) -> &Yield {
        &self.yields[s.index()]
    }

    fn drafter_keeps(&self, rule: Rule, k: u32) -> bool {
        let d = self.y(Source::Dflash);
        let m = self.y(Source::Mtp);
        if m.n == 0 || m.ms_round(rule.watch) <= 0.0 {
            return false;
        }
        d.per_round(k) >= rule.keep_tokens * d.ms_round(rule.watch) / m.ms_round(rule.watch)
    }

    fn probe_of(&mut self, s: Source, rounds: u32) -> Source {
        self.probe = s;
        self.probing = rounds.saturating_sub(1);
        self.settle = true;
        s
    }

    /// What `next` returns for a finished round, without mutating.
    pub fn peek(&self, rule: Rule, dflash_ok: bool) -> Source {
        if !dflash_ok {
            return Source::Mtp;
        }
        if self.probing > 0 {
            return self.probe;
        }
        if !self.chosen {
            if self.y(Source::Dflash).n < rule.first_dflash {
                return Source::Dflash;
            }
            if !self.probed && !self.drafter_keeps(rule, rule.first_dflash) {
                return Source::Mtp;
            }
            let d = self.y(Source::Dflash);
            let m = self.y(Source::Mtp);
            let cur = if !self.probed || d.per_ms(rule.watch) >= m.per_ms(rule.watch) {
                Source::Dflash
            } else {
                Source::Mtp
            };
            return if rule.probe_len > 0
                && self.since + 1
                    >= (if cur == Source::Mtp {
                        rule.back_every
                    } else {
                        rule.probe_every
                    })
            {
                cur.other()
            } else {
                cur
            };
        }
        let mut cur = self.current;
        if self.settle {
            if self.probe == Source::Dflash
                && self.y(Source::Dflash).per_ms(rule.probe_len)
                    > self.y(Source::Mtp).per_ms(rule.watch) * rule.reprobe_margin
            {
                cur = Source::Dflash;
            }
            if self.probe == Source::Mtp
                && self.y(Source::Mtp).per_ms(rule.probe_len)
                    > self.y(Source::Dflash).per_ms(rule.watch)
            {
                cur = Source::Mtp;
            }
        }
        if cur == Source::Dflash
            && self.since >= rule.watch
            && self.y(Source::Mtp).n >= rule.probe_len
            && self.y(Source::Dflash).n >= rule.watch
            && self.y(Source::Mtp).per_ms(rule.watch) > self.y(Source::Dflash).per_ms(rule.watch)
        {
            cur = Source::Mtp;
        }
        if self.since + 1
            >= (if cur == Source::Mtp {
                rule.back_every
            } else {
                rule.probe_every
            })
            && rule.probe_len > 0
        {
            return cur.other();
        }
        cur
    }

    /// True when settled on MTP at least two rounds from probing DFlash2.
    pub fn settled_mtp(&self, rule: Rule) -> bool {
        self.chosen
            && self.current == Source::Mtp
            && self.probing == 0
            && rule.back_every > 2
            && self.since + 2 < rule.back_every
    }

    /// The source the stream's next round uses; `dflash_ok`: the caps let
    /// it draft with DFlash2 at all (metal_dflash_source.zig:134 next).
    pub fn next(&mut self, rule: Rule, dflash_ok: bool) -> Source {
        if !dflash_ok {
            return Source::Mtp;
        }
        if self.probing > 0 {
            self.probing -= 1;
            return self.probe;
        }
        if !self.chosen {
            if self.y(Source::Dflash).n < rule.first_dflash {
                return Source::Dflash;
            }
            if !self.probed && !self.drafter_keeps(rule, rule.first_dflash) {
                self.probed = true;
                return self.probe_of(Source::Mtp, rule.probe_mtp);
            }
            self.chosen = true;
            self.settle = false;
            self.current = if !self.probed
                || self.y(Source::Dflash).per_ms(rule.watch)
                    >= self.y(Source::Mtp).per_ms(rule.watch)
            {
                Source::Dflash
            } else {
                Source::Mtp
            };
        }
        if self.settle {
            // a periodic probe ended: the source that yielded more tokens a
            // ms takes the rounds
            self.settle = false;
            if self.probe == Source::Dflash
                && self.y(Source::Dflash).per_ms(rule.probe_len)
                    > self.y(Source::Mtp).per_ms(rule.watch) * rule.reprobe_margin
            {
                self.current = Source::Dflash;
            }
            if self.probe == Source::Mtp
                && self.y(Source::Mtp).per_ms(rule.probe_len)
                    > self.y(Source::Dflash).per_ms(rule.watch)
            {
                self.current = Source::Mtp;
            }
        }
        if self.current == Source::Dflash
            && self.since >= rule.watch
            && self.y(Source::Mtp).n >= rule.probe_len
            && self.y(Source::Dflash).n >= rule.watch
            && self.y(Source::Mtp).per_ms(rule.watch) > self.y(Source::Dflash).per_ms(rule.watch)
        {
            self.current = Source::Mtp;
        }
        self.since += 1;
        if self.since
            >= (if self.current == Source::Mtp {
                rule.back_every
            } else {
                rule.probe_every
            })
            && rule.probe_len > 0
        {
            self.since = 0;
            return self.probe_of(self.current.other(), rule.probe_len);
        }
        self.current
    }
}

/// The multi-stream shared window tracker (metal_dflash_source.zig:168
/// Shared).
#[derive(Clone, Debug, PartialEq)]
pub struct Shared {
    pub choosers: [Chooser; 16],
    pub last: u64,
    pub used: Option<Source>,
    pub bucket: usize,
    pub n: usize,
}

impl Default for Shared {
    fn default() -> Self {
        Shared {
            choosers: std::array::from_fn(|_| Chooser::default()),
            last: 0,
            used: None,
            bucket: 0,
            n: 0,
        }
    }
}

impl Shared {
    /// Forget every chooser.
    pub fn reset(&mut self) {
        *self = Shared::default();
    }

    /// The source a shared round expects (sampled rounds use MTP).
    pub fn expect(&self, rule: Rule, streams: usize, sampled: bool) -> Source {
        if sampled {
            return Source::Mtp;
        }
        let b = (streams - 1).min(self.choosers.len() - 1);
        self.choosers[b].peek(rule, true)
    }

    /// True when shared rounds are sampled-locked or settled on MTP.
    pub fn settled_mtp(&self, rule: Rule, streams: usize, sampled: bool) -> bool {
        if sampled {
            return true;
        }
        if streams == 0 {
            return false;
        }
        let b = (streams - 1).min(self.choosers.len() - 1);
        self.choosers[b].settled_mtp(rule)
    }

    /// One shared round at `t`, observing the last one when it was complete
    /// (metal_dflash_source.zig:193 step).
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        rule: Rule,
        streams: usize,
        eligible: usize,
        decode_n: usize,
        tokens: usize,
        sampled: bool,
        t: u64,
    ) -> Source {
        if sampled {
            self.used = Some(Source::Mtp);
            self.last = 0;
            return Source::Mtp;
        }
        let b = (streams - 1).min(self.choosers.len() - 1);
        if decode_n == eligible
            && self.last > 0
            && t > self.last
            && self.bucket == b
            && self.n == eligible
        {
            if let Some(used) = self.used {
                let ms = (t - self.last) as f64 / 24e3;
                let nf = eligible as f64;
                self.choosers[b].observe(used, tokens as f64 / nf, ms / nf);
            }
        }
        let chosen = if decode_n == 0 {
            Source::Mtp
        } else if decode_n == eligible {
            self.choosers[b].next(rule, true)
        } else {
            self.choosers[b].peek(rule, true)
        };
        self.used = Some(chosen);
        self.last = if decode_n == eligible { t } else { 0 };
        self.bucket = b;
        self.n = eligible;
        chosen
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The sources used by a stream yielding `tokens` a round in `ms`, its
    /// first round on the head (metal_dflash_source.zig:220 run).
    fn run(
        rule: Rule,
        ok: bool,
        tokens: [u32; 2],
        ms: [f64; 2],
        rounds: usize,
        out: &mut [Source],
    ) {
        let mut c = Chooser::default();
        for (i, slot) in out.iter_mut().take(rounds).enumerate() {
            *slot = if i == 0 {
                Source::Mtp
            } else {
                c.next(rule, ok)
            };
            let s = *slot;
            c.observe(s, f64::from(tokens[s.index()]), ms[s.index()]);
        }
    }

    fn count(xs: &[Source], s: Source) -> usize {
        xs.iter().filter(|x| **x == s).count()
    }

    /// Upstream's first walk (metal_dflash_source.zig:234): a chat-like
    /// stream moves to the MTP head within its first probe.
    #[test]
    fn a_chat_like_stream_moves_to_the_head_within_its_first_probe() {
        let mut used = [Source::Dflash; 130];
        run(Rule::default(), true, [2, 2], [32.3, 24.7], 130, &mut used);
        assert!(count(&used[0..20], Source::Dflash) <= 9);
        // only the periodic probes return
        assert!(count(&used[20..], Source::Dflash) <= 2 * (110 / 64 + 1));
    }

    /// Upstream's second walk (metal_dflash_source.zig:241): prefill-only
    /// rounds do not pollute the next decode round's timing.
    #[test]
    fn prefill_only_rounds_do_not_pollute_the_next_decode_timing() {
        let mut s = Shared::default();
        assert_eq!(
            s.step(SHARED_RULE, 2, 2, 0, 0, false, 1_000_000),
            Source::Mtp
        );
        assert_eq!(s.last, 0);
        let _ = s.step(SHARED_RULE, 2, 2, 2, 4, false, 10_000_000);
        assert_eq!(s.choosers[1].y(Source::Mtp).n, 0);
    }

    /// Upstream's third walk (metal_dflash_source.zig:249): a code-like
    /// stream keeps DFlash2 without an MTP probe.
    #[test]
    fn a_code_like_stream_keeps_dflash2() {
        let mut used = [Source::Dflash; 100];
        run(Rule::default(), true, [5, 2], [43.7, 26.9], 100, &mut used);
        // the prompt's first round: no probe within 128
        assert_eq!(count(&used, Source::Mtp), 1);
        assert_eq!(used[99], Source::Dflash);
    }

    /// Upstream's fourth walk (metal_dflash_source.zig:256): a sampled code
    /// stream that leaves DFlash2 on a poor start returns at its next probe.
    #[test]
    fn a_poor_start_returns_at_the_next_probe() {
        let mut c = Chooser::default();
        let rule = Rule::default();
        let mut on_dflash = 0usize;
        let mut dflash_rounds = 0usize;
        for i in 0..200 {
            let s = if i == 0 {
                Source::Mtp
            } else {
                c.next(rule, true)
            };
            dflash_rounds += usize::from(s == Source::Dflash);
            let tokens: u32 = if s == Source::Mtp {
                2
            } else if dflash_rounds <= 8 {
                1
            } else {
                4
            };
            c.observe(
                s,
                f64::from(tokens),
                if s == Source::Mtp { 27.1 } else { 40.5 },
            );
            if i >= 100 && s == Source::Dflash {
                on_dflash += 1;
            }
        }
        assert!(on_dflash >= 90);
    }

    /// Upstream's fifth walk (metal_dflash_source.zig:271): a stream on the
    /// head returns to DFlash2 when a probe finds the drafter's tokens.
    #[test]
    fn a_head_stream_returns_when_a_probe_finds_the_drafter() {
        let mut c = Chooser::default();
        let rule = Rule::default();
        let mut on_dflash = 0usize;
        for i in 0..400 {
            let s = if i == 0 {
                Source::Mtp
            } else {
                c.next(rule, true)
            };
            let code = i >= 150;
            let tokens: u32 = if s == Source::Mtp {
                2
            } else if code {
                5
            } else {
                2
            };
            c.observe(
                s,
                f64::from(tokens),
                if s == Source::Mtp { 24.7 } else { 32.3 },
            );
            if i >= 300 && s == Source::Dflash {
                on_dflash += 1;
            }
        }
        assert!(on_dflash >= 90);
    }

    /// Upstream's sixth walk (metal_dflash_source.zig:285): a stream on
    /// DFlash2 leaves it when the head out-yields it.
    #[test]
    fn a_dflash_stream_leaves_when_the_head_out_yields_it() {
        let mut c = Chooser::default();
        let rule = Rule::default();
        let mut on_mtp = 0usize;
        for i in 0..400 {
            let s = if i == 0 {
                Source::Mtp
            } else {
                c.next(rule, true)
            };
            let tokens: u32 = if s == Source::Mtp {
                2
            } else if i < 150 {
                5
            } else {
                2
            };
            c.observe(
                s,
                f64::from(tokens),
                if s == Source::Mtp { 24.7 } else { 32.3 },
            );
            if i >= 300 && s == Source::Mtp {
                on_mtp += 1;
            }
        }
        assert!(on_mtp >= 90);
    }

    /// Upstream's seventh walk (metal_dflash_source.zig:298): `dflash_ok`
    /// false keeps the head regardless of yield.
    #[test]
    fn no_dflash_capability_keeps_the_head() {
        let mut used = [Source::Dflash; 64];
        run(Rule::default(), false, [9, 1], [30.0, 30.0], 64, &mut used);
        assert_eq!(count(&used, Source::Mtp), 64);
    }

    /// Upstream's eighth walk (metal_dflash_source.zig:304): the shared
    /// chooser adapts per stream count and resets on a new burst.
    #[test]
    fn the_shared_chooser_adapts_and_resets() {
        let mut s = Shared::default();
        let rule = Rule::default();
        assert_eq!(s.expect(rule, 3, true), Source::Mtp);
        assert_eq!(s.step(rule, 3, 3, 0, 0, true, 24000), Source::Mtp);
        let mut mtp_rounds = 0usize;
        let mut t: u64 = 48000;
        for i in 0..30 {
            let dt: u64 = if s.used == Some(Source::Mtp) {
                24000 * 40
            } else {
                24000 * 60
            };
            t += dt;
            let src = if i == 0 {
                s.step(rule, 3, 3, 0, 0, false, t)
            } else {
                s.step(rule, 3, 3, 3, 6, false, t)
            };
            if i > 0 && src == Source::Mtp {
                mtp_rounds += 1;
            }
            if i > rule.first_dflash as usize + rule.probe_mtp as usize + 2 {
                assert_eq!(src, s.expect(rule, 3, false));
            }
        }
        assert!(mtp_rounds > 0);
        assert_eq!(s.expect(rule, 3, true), Source::Mtp);
        assert_eq!(s.step(rule, 3, 3, 3, 6, true, t + 24000), Source::Mtp);
        s.reset();
        assert_eq!(s.expect(rule, 3, false), Source::Dflash);
    }

    /// Upstream's ninth walk (metal_dflash_source.zig:325): a source's
    /// yield averages its latest rounds only.
    #[test]
    fn a_yield_averages_its_latest_rounds() {
        let mut y = Yield::default();
        for _ in 0..20 {
            y.add(1.0, 10.0);
        }
        for _ in 0..4 {
            y.add(5.0, 10.0);
        }
        assert!((y.per_round(4) - 5.0).abs() < 1e-9);
        // 4 x 5 and 12 x 1 over 16
        assert!((y.per_round(16) - 2.0).abs() < 1e-9);
        assert!((y.per_ms(16) - 0.2).abs() < 1e-9);
    }

    /// Upstream's tenth walk (metal_dflash_source.zig:334): the shared rule
    /// switches to MTP after four losing rounds and the margin suppresses a
    /// noisy switch back.
    #[test]
    fn the_shared_rule_switches_and_the_margin_suppresses_noise() {
        let mut used = [Source::Dflash; 32];
        run(SHARED_RULE, true, [1, 1], [35.0, 19.2], 32, &mut used);
        assert_eq!(count(&used[1..], Source::Dflash), 4);
        assert_eq!(used[31], Source::Mtp);

        let mut c = Chooser::default();
        for _ in 0..10 {
            let _ = c.next(SHARED_RULE, true);
            c.observe(Source::Dflash, 1.0, 35.0);
            c.observe(Source::Mtp, 1.0, 19.2);
        }
        let mut back = 0usize;
        for _ in 0..SHARED_RULE.back_every + 4 {
            let s = c.next(SHARED_RULE, true);
            if s == Source::Dflash {
                back += 1;
                // 1.01x does not clear the 1.05x margin
                c.observe(Source::Dflash, 1.0, 19.0);
            } else {
                c.observe(Source::Mtp, 1.0, 19.2);
            }
        }
        assert_eq!(back, SHARED_RULE.probe_len as usize);
        assert_eq!(c.current, Source::Mtp);
    }
}
