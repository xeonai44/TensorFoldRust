//! Recall: drafts copied from a record of what a server read and wrote (not
//! the prompt cache's learned states).
//!
//! Port of `zig/src/core/lanes/recall.zig` (205 lines). Upstream's raw `Shared`
//! pointer is a shared reference here, and its mutex a `MutexGuard`.

use crate::fill::Proposal;
use crate::recall_record::{self as record, Found, Record};

/// The record and what its copies landed, shared by every stream; the lock
/// guards both.
///
/// Upstream: `recall.zig:9  pub const Shared`.
pub struct Shared {
    pub state: std::sync::Mutex<State>,
}

/// What one lock holds.
pub struct State {
    pub record: Record,
    pub rates: Rates,
}

impl Shared {
    /// A record of `2^bucket_bits` key buckets.
    pub fn new(bucket_bits: u32) -> Shared {
        Shared {
            state: std::sync::Mutex::new(State { record: Record::init(bucket_bits), rates: Rates::default() }),
        }
    }

    /// The shared state, locked (upstream's `lock`/`unlock` pair).
    ///
    /// Upstream: `recall.zig:15  pub fn lock`.
    pub fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// Match lengths that open each band: a band's copies land at their own
/// learned rate.
pub const BANDS: [u32; 3] = [16, 32, 64];
/// The longest wait between probes of a band whose copies lose.
const PROBE_MOST: u32 = 1024;

/// Every stream's Recall copies by band: what landed, so a cold or noisy
/// record stops proposing by itself.
///
/// Upstream: `recall.zig:30  pub const Rates`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rates {
    pub landed: [f64; BANDS.len()],
    pub missed: [f64; BANDS.len()],
    /// Unpriced lookups between probes.
    pub probe_every: u32,
    pub since: u32,
    pub proposals: u64,
    pub proposed: u64,
    pub accepted: u64,
}

impl Default for Rates {
    fn default() -> Rates {
        Rates {
            // priors: 0.6, 0.8 and 0.9 a copied id, worth half a miss each
            landed: [0.75, 2.0, 4.5],
            missed: [0.5; BANDS.len()],
            probe_every: 32,
            since: 0,
            proposals: 0,
            proposed: 0,
            accepted: 0,
        }
    }
}

impl Rates {
    /// The band a match of `len` ids falls in.
    ///
    /// Upstream: `recall.zig:39  pub fn band`.
    pub fn band(len: u32) -> usize {
        let mut b = 0;
        while b + 1 < BANDS.len() && len >= BANDS[b + 1] {
            b += 1;
        }
        b
    }

    /// A band's chance that a copied id lands when the ids before it did.
    ///
    /// Upstream: `recall.zig:46  pub fn rate`.
    pub fn rate(&self, b: usize) -> f64 {
        self.landed[b] / (self.landed[b] + self.missed[b])
    }

    /// A copy of `proposed` ids landed `accepted`; a probe that landed half or
    /// more ends the backoff, else doubles it.
    ///
    /// Upstream: `recall.zig:51  pub fn observe`.
    pub fn observe(&mut self, b: usize, proposed: u64, accepted: u64, probing: bool) {
        self.landed[b] = 0.95 * self.landed[b] + accepted as f64;
        self.missed[b] = 0.95 * self.missed[b] + f64::from(u8::from(accepted < proposed));
        self.proposals += 1;
        self.proposed += proposed;
        self.accepted += accepted;
        if probing {
            self.probe_every = if 2 * accepted >= proposed { 32 } else { PROBE_MOST.min(2 * self.probe_every) };
        }
    }

    /// Whether some band's copy of `n` ids is expected to land more than
    /// `head` tokens a round.
    ///
    /// Upstream: `recall.zig:61  pub fn pays`.
    pub fn pays(&self, n: usize, head: f64) -> bool {
        (0..BANDS.len()).any(|b| expected(self.rate(b), n) > head)
    }

    /// Whether this ask, priced out, is the next probe.
    ///
    /// Upstream: `recall.zig:67  fn probe`.
    fn probe(&mut self) -> bool {
        self.since += 1;
        if self.since < self.probe_every {
            return false;
        }
        self.since = 0;
        true
    }
}

/// Tokens a round with a copy of `n` ids is expected to land at `q` an id, its
/// own token included.
///
/// Upstream: `recall.zig:76  pub fn expected`.
pub fn expected(q: f64, n: usize) -> f64 {
    let mut total: f64 = 1.0;
    let mut reach: f64 = 1.0;
    for _ in 0..n {
        reach *= q;
        total += reach;
    }
    total
}

/// A Recall reader's bounds.
///
/// Upstream: `recall.zig:86  pub const Params`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Params {
    /// Matched ids a Recall copy or graft needs.
    pub min_match: u32,
    /// Rounds a stream leaves Recall after a copy that landed nothing.
    pub quiet: u64,
}

impl Default for Params {
    fn default() -> Self {
        Params { min_match: BANDS[0], quiet: 4 }
    }
}

/// A stream's reads of the record: copies priced against its own rounds, and
/// candidates for its grafts.
///
/// Upstream: `recall.zig:92  pub const Reader` (its `Shared` pointer is a
/// shared reference).
pub struct Reader {
    pub shared: std::sync::Arc<Shared>,
    pub params: Params,
    out: Vec<u32>,
    /// Tokens the stream's own rounds landed lately: the bar a copy's expected
    /// tokens must pass.
    head: f64,
    /// The last copy's band.
    band: usize,
    /// The last copy was a probe.
    probing: bool,
    quiet_until: u64,
    /// The last ask's context and width, hashed: the same ask again in its
    /// round gets the same answer.
    memo: Option<u64>,
    pub lookups: u64,
    pub proposals: u64,
    pub proposed: u64,
    pub accepted: u64,
}

impl Reader {
    /// A reader over `shared` (a clone: the record outlives the host's raw pointer upstream).
    pub fn new(shared: std::sync::Arc<Shared>) -> Reader {
        Reader {
            shared,
            params: Params::default(),
            out: Vec::new(),
            head: 2.0,
            band: 0,
            probing: false,
            quiet_until: 0,
            memo: None,
            lookups: 0,
            proposals: 0,
            proposed: 0,
            accepted: 0,
        }
    }

    /// The record's continuation of `ctx` (owned until the next call), or
    /// empty when it is not expected to pay.
    ///
    /// Upstream: `recall.zig:112  pub fn propose`.
    pub fn propose(&mut self, ctx: &[u32], most: usize, round: u64) -> &[u32] {
        if ctx.is_empty() || most < 2 || round < self.quiet_until {
            return &[];
        }
        let key = Self::memo_key(ctx, most);
        if self.memo == Some(key) {
            return &self.out;
        }
        self.out.clear();
        self.out.resize(most, 0);
        self.memo = Some(key);
        self.lookups += 1;
        let mut probing = false; // the price comes first: the record is walked only when a copy can pay, or for a probe
        let (band, got_len) = {
            let mut st = self.shared.lock();
            if !st.rates.pays(most, self.head) {
                probing = st.rates.probe();
                if !probing {
                    return &[];
                }
            }
            let m = st.record.longest(ctx);
            if m.len < self.params.min_match {
                return &[];
            }
            let b = Rates::band(m.len);
            let got_len = st.record.copy(m.at, &mut self.out[..most]).len();
            if got_len < 2 {
                return &[];
            }
            if !probing && expected(st.rates.rate(b), got_len) <= self.head {
                probing = st.rates.probe();
                if !probing {
                    return &[];
                }
            }
            (b, got_len)
        };
        self.out.truncate(got_len);
        self.band = band;
        self.probing = probing;
        self.proposals += 1;
        self.proposed += got_len as u64;
        &self.out
    }

    /// What a lookup reads of `ctx` (its last max_match ids) and the width
    /// asked, hashed.
    ///
    /// Upstream: `recall.zig:146  fn memoKey`.
    fn memo_key(ctx: &[u32], most: usize) -> u64 {
        let from = ctx.len().saturating_sub(record::MAX_MATCH as usize);
        let mut h = tensorfold_core::wyhash::Wyhash::init(most as u64);
        for t in &ctx[from..] {
            h.update(&t.to_ne_bytes());
        }
        h.final_()
    }

    /// The last copy landed `accepted` of its `proposed` ids; none landed
    /// keeps the stream off a few rounds.
    ///
    /// Upstream: `recall.zig:151  pub fn observe`.
    pub fn observe(&mut self, proposed: i64, accepted: i64, round: u64) {
        self.memo = None;
        if proposed <= 0 {
            return;
        }
        let p = proposed as u64;
        let a = accepted.clamp(0, proposed) as u64;
        self.accepted += a;
        if a == 0 {
            self.quiet_until = round + 1 + self.params.quiet;
        }
        let mut st = self.shared.lock();
        st.rates.observe(self.band, p, a, self.probing);
    }

    /// A round of the stream's own drafts (a head, a tree or none) landed
    /// `tokens`.
    ///
    /// Upstream: `recall.zig:164  pub fn noteHead`.
    pub fn note_head(&mut self, tokens: usize) {
        self.memo = None;
        self.head += 0.25 * (tokens as f64 - self.head);
    }

    /// Up to `most` distinct continuations of `ctx` as graft proposals of
    /// `span` ids, weighed by match up to `longest`.
    ///
    /// Upstream: `recall.zig:170  pub fn candidates`.
    pub fn candidates(&mut self, ctx: &[u32], span: usize, most: usize, longest: u32) -> Vec<Proposal> {
        if span == 0 || most == 0 {
            return Vec::new();
        }
        let mut found = [Found::default(); 8];
        let mut scratch = vec![0u32; span];
        self.lookups += 1;
        let st = self.shared.lock();
        let width = most.min(found.len());
        let n = {
            let room = &mut found[..width];
            st.record.continuations(ctx, self.params.min_match, span, &mut scratch, room)
        };
        let mut out = Vec::with_capacity(n);
        for f in &found[..n] {
            let mut tokens = vec![0u32; span];
            let got = st.record.copy(f.at, &mut tokens).len();
            tokens.truncate(got);
            out.push(Proposal { tokens, weight: f64::from(f.len.min(longest)), recalled: true });
        }
        out
    }

    /// The stream's counters as the reply's telemetry: `{"recall": {...}}`.
    ///
    /// Upstream: `recall.zig:196  pub fn telemetry` (its buffer is the port's
    /// owned string).
    pub fn telemetry(&self) -> String {
        format!(
            "{{\"recall\": {{\"lookups\": {}, \"proposals\": {}, \"proposed\": {}, \"accepted\": {}}}}}",
            self.lookups, self.proposals, self.proposed, self.accepted
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `recall_test.zig`: a reader proposes a continuation that pays,
    /// remembers the same ask, and backs off after a copy that lands nothing.
    #[test]
    fn a_reader_proposes_pays_and_backs_off() {
        let shared = std::sync::Arc::new(Shared::new(16));
        {
            let mut st = shared.lock();
            let mut seg: Vec<u32> = (1..=20).collect();
            seg.extend(21..=30);
            st.record.add(&seg);
        }
        let mut x = Reader::new(shared.clone());
        x.head = 1.0;
        let ctx: Vec<u32> = (1..=20).collect();
        let got = x.propose(&ctx, 8, 0).to_vec();
        assert_eq!(got.len(), 8);
        assert_eq!(x.lookups, 1);
        // the same ask in its round is memoized
        let again = x.propose(&ctx, 8, 0).to_vec();
        assert_eq!(again, got);
        assert_eq!(x.lookups, 1);
        // a copy that landed nothing quiets the stream
        x.observe(got.len() as i64, 0, 5);
        assert_eq!(x.quiet_until, 10);
        assert!(x.propose(&ctx, 8, 9).is_empty());
    }

    /// A match of `n` ids is worth its own token and the ones before it.
    #[test]
    fn the_expected_tokens_follow_the_chance() {
        assert_eq!(expected(0.5, 0), 1.0);
        assert_eq!(expected(0.5, 2), 1.75);
        assert_eq!(expected(1.0, 3), 4.0);
        assert_eq!(Rates::band(15), 0);
        assert_eq!(Rates::band(16), 0);
        assert_eq!(Rates::band(32), 1);
        assert_eq!(Rates::band(100), 2);
    }
}
