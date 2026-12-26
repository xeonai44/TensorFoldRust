//! Priced per-request lookup drafting (`TF_DSV41_LOOKUP_PLAN=1`,
//! `TF_DSV41_COPY_DRAFTER=1`): suffix matches that pay.
//!
//! Port of `zig/src/families/deepseek_v41/draft/lookup.zig` (455 lines) and
//! its host tests (`lookup_test.zig`, excluding the Twin/Lanes integration
//! that needs the unported Twin runtime): suffix index, planner with adaptive
//! copy-drafter offers and the stream proposer.

use std::collections::HashMap;

use crate::draft_costs::Costs;
use crate::draft_depth;
use crate::draft_joint::PySum;

/// `(shortest match of the band, prior p)`
///
/// Upstream: `lookup.zig:8  pub const bands`.
pub const BANDS: [(i64, f64); 4] = [
    (0, 0.45),
    (8, 0.7),
    (16, 0.8),
    (32, 0.9),
];
pub const PRIOR_WEIGHT: f64 = 2.0;
pub const DECAY: f64 = 0.85;
pub const PROBE_EVERY: u8 = 8;
pub const COPY_PROBE_EVERY: u8 = 2;
pub const PROBE_MATCH: i64 = 16;
pub const ALT_WINDOW: usize = 8;
pub const CANDIDATES: usize = 64;
pub const EXTEND_TO: usize = 64;
pub const INITIAL_OFFER: usize = 8;
/// Conditional per-step continuation floor and slope for active
/// `copy_drafter` span matches (`b >= 1`).
pub const COPY_SPAN_BASE: f64 = 0.75;
pub const COPY_SPAN_SLOPE: f64 = 0.25;
/// An image row's virtual id base: never a token to draft.
pub const VBASE: u32 = 1 << 24;
/// `depth.slot_rows`
pub const MAX_ROWS: usize = draft_depth::SLOT_ROWS;

/// Upstream: `lookup.zig:28  pub fn bandOf`.
#[must_use]
pub fn band_of(length: i64) -> usize {
    let mut b = 0;
    for (i, &(least, _)) in BANDS.iter().enumerate() {
        if length >= least {
            b = i;
        }
    }
    b
}

/// Why settings or lookup refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LookupError {
    InvalidEnvironment,
    BadBool,
}

impl std::fmt::Display for LookupError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            LookupError::InvalidEnvironment => "InvalidEnvironment",
            LookupError::BadBool => "BadBool",
        })
    }
}

impl std::error::Error for LookupError {}

fn parse_bool(raw: &str) -> Result<bool, LookupError> {
    match raw.trim() {
        "1" | "true" | "TRUE" | "True" | "yes" => Ok(true),
        "0" | "false" | "FALSE" | "False" | "no" => Ok(false),
        "" => Err(LookupError::BadBool),
        _ => Err(LookupError::BadBool),
    }
}

/// The planner switches.
///
/// Upstream: `lookup.zig:38  pub const Settings`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    pub plan: bool,
    pub copy_drafter: bool,
    pub lookup: bool,
    pub min_match: i64,
    pub max_rows: i64,
}

impl Default for Settings {
    fn default() -> Settings {
        Settings {
            plan: false,
            copy_drafter: false,
            lookup: true,
            min_match: 4,
            max_rows: MAX_ROWS as i64,
        }
    }
}

impl Settings {
    pub const COPY_DRAFTER_LOOKUP_REFUSAL: &'static str =
        "TF_DSV41_COPY_DRAFTER=1 requires TF_DSV41_LOOKUP to be enabled";

    /// Whether `TF_DSV41_LOOKUP` is enabled (`None` defaults to true; blank
    /// turns lookup drafts off).
    ///
    /// Upstream: `lookup.zig:50  lookupEnabled`.
    ///
    /// # Errors
    /// [`LookupError::BadBool`] when `raw` is neither blank nor a boolean.
    pub fn lookup_enabled(raw: Option<&str>) -> Result<bool, LookupError> {
        let blank_off = raw.is_some_and(|v| v.trim().is_empty());
        if blank_off {
            return Ok(false);
        }
        match raw {
            None => Ok(true),
            Some(v) => parse_bool(v),
        }
    }

    /// Refuses `TF_DSV41_COPY_DRAFTER=1` when `TF_DSV41_LOOKUP` is off or
    /// blank, returning the parsed switches.
    ///
    /// Upstream: `lookup.zig:56  checkCopyDrafter`.
    ///
    /// # Errors
    /// [`LookupError::InvalidEnvironment`] on that refusal.
    pub fn check_copy_drafter(
        raw_copy: Option<&str>,
        raw_lookup: Option<&str>,
    ) -> Result<(bool, bool), LookupError> {
        let copy_drafter = match raw_copy {
            Some(v) if !v.trim().is_empty() => parse_bool(v)?,
            _ => false,
        };
        let lookup = Self::lookup_enabled(raw_lookup)?;
        if copy_drafter && !lookup {
            return Err(LookupError::InvalidEnvironment);
        }
        Ok((copy_drafter, lookup))
    }
}

/// Where every n-gram of a growing history ends.
///
/// Upstream: `lookup.zig:75  pub const SuffixIndex`.
#[derive(Debug)]
pub struct SuffixIndex {
    pub n: usize,
    pub tokens: Vec<u32>,
    ends: HashMap<[u32; 3], Vec<u32>>,
    indexed: usize,
}

fn key3(tokens: &[u32], n: usize, end: usize) -> [u32; 3] {
    let mut k = [0u32; 3];
    k[..n].copy_from_slice(&tokens[end - n..end]);
    k
}

/// One suffix match: its length and the end of the match in the history.
///
/// Upstream: `lookup.zig:105  pub const Match`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Match {
    pub len: i64,
    pub end: i64,
}

impl SuffixIndex {
    /// Upstream: `lookup.zig:82  init`.
    ///
    /// # Panics
    /// When `n` is outside `1..=3`.
    #[must_use]
    pub fn new(n: usize) -> SuffixIndex {
        assert!((1..=3).contains(&n));
        SuffixIndex {
            n,
            tokens: Vec::new(),
            ends: HashMap::new(),
            indexed: 0,
        }
    }

    /// Upstream: `lookup.zig:89  extend`.
    pub fn extend(&mut self, tokens: &[u32]) {
        self.tokens.extend_from_slice(tokens);
    }

    fn key(&self, end: usize) -> [u32; 3] {
        key3(&self.tokens, self.n, end)
    }

    /// The n-grams ending at `indexed .. len - 1` (the one ending at the
    /// history's end joins once a token follows it).
    fn index(&mut self) {
        let last = self.tokens.len();
        let mut end = self.indexed.max(self.n);
        while end < last {
            let k = key3(&self.tokens, self.n, end);
            self.ends.entry(k).or_default().push(end as u32);
            end += 1;
        }
        self.indexed = self.indexed.max(last);
    }

    /// The longest match of the history's suffix ending before its end (ties
    /// to the most recent), `(0, -1)` for none.
    ///
    /// Upstream: `lookup.zig:108  pub fn match`.
    #[must_use]
    pub fn match_len(&mut self) -> Match {
        let l = self.tokens.len();
        if l <= self.n {
            return Match { len: 0, end: -1 };
        }
        self.index();
        let key = self.key(l);
        let Some(ends) = self.ends.get(&key) else {
            return Match { len: 0, end: -1 };
        };
        let reach = EXTEND_TO.max(self.n);
        let mut best = Match { len: 0, end: -1 };
        let from = ends.len().saturating_sub(CANDIDATES);
        let mut i = ends.len();
        while i > from {
            i -= 1;
            let end = ends[i] as usize;
            let mut length = self.n;
            let limit = reach.min(end);
            while length < limit
                && self.tokens[end - 1 - length] == self.tokens[l - 1 - length]
            {
                length += 1;
            }
            if length as i64 > best.len {
                best = Match { len: length as i64, end: end as i64 };
                if length >= reach {
                    break;
                }
            }
        }
        best
    }

    /// Up to `count` drafts (into `out`) from the longest match of at least
    /// `min_match` tokens, and its length.
    ///
    /// Upstream: `lookup.zig:133  pub fn propose`.
    pub fn propose(
        &mut self,
        count: usize,
        min_match: i64,
        out: &mut Vec<u32>,
    ) -> i64 {
        out.clear();
        let m = self.match_len();
        if m.end < 0 || m.len < min_match || count == 0 {
            return m.len;
        }
        let end = m.end as usize;
        for i in 0..count {
            let j = end + i;
            let d = if j < self.tokens.len() {
                self.tokens[j]
            } else {
                out[j - self.tokens.len()]
            };
            if d >= VBASE {
                break;
            }
            out.push(d);
        }
        m.len
    }

    /// In the highest matched band (`>= min_match`), prefer continuation up
    /// to `want`, then length, then recency.
    ///
    /// Upstream: `lookup.zig:149  pub fn matchRanked`.
    #[must_use]
    pub fn match_ranked(&mut self, want: usize, min_match: i64) -> Match {
        let l = self.tokens.len();
        if l <= self.n {
            return Match { len: 0, end: -1 };
        }
        self.index();
        let key = self.key(l);
        let Some(ends) = self.ends.get(&key) else {
            return Match { len: 0, end: -1 };
        };
        let reach = EXTEND_TO.max(self.n);
        let mut best = Match { len: 0, end: -1 };
        let mut best_band = 0usize;
        let mut best_avail = 0usize;
        let from = ends.len().saturating_sub(CANDIDATES);
        let mut i = ends.len();
        while i > from {
            i -= 1;
            let end = ends[i] as usize;
            let mut length = self.n;
            let limit = reach.min(end);
            while length < limit
                && self.tokens[end - 1 - length] == self.tokens[l - 1 - length]
            {
                length += 1;
            }
            let len = length as i64;
            if len < min_match {
                if best.len < min_match && len > best.len {
                    best = Match { len, end: end as i64 };
                }
                continue;
            }
            let b = band_of(len);
            let cap = want.min((l.saturating_sub(length)).saturating_sub(end));
            let mut avail = 0usize;
            while avail < cap && self.tokens[end + avail] < VBASE {
                avail += 1;
            }
            if avail == 0 {
                continue;
            }
            let take = best.len < min_match
                || b > best_band
                || (b == best_band
                    && (avail > best_avail
                        || (avail == best_avail && len > best.len)));
            if take {
                best = Match { len, end: end as i64 };
                best_band = b;
                best_avail = avail;
            }
        }
        best
    }

    /// Up to `count` non-overlapping drafts from `match_ranked`, stopping
    /// before the suffix tail or any image row.
    ///
    /// Upstream: `lookup.zig:190  pub fn proposeRanked`.
    pub fn propose_ranked(
        &mut self,
        count: usize,
        min_match: i64,
        out: &mut Vec<u32>,
    ) -> i64 {
        out.clear();
        let m = self.match_ranked(count, min_match);
        if m.end < 0 || m.len < min_match || count == 0 {
            return m.len;
        }
        let end = m.end as usize;
        let tail = self.tokens.len().saturating_sub(m.len as usize);
        let limit = count.min(tail.saturating_sub(end));
        for &d in &self.tokens[end..end + limit] {
            if d >= VBASE {
                break;
            }
            out.push(d);
        }
        m.len
    }
}

/// The planner's round kind.
///
/// Upstream: `lookup.zig:216  pub const Kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Serial,
    Dspark,
    Lookup,
}

/// One request's drafting state (the lookup part).
///
/// Upstream: `lookup.zig:219  pub const Request`.
#[derive(Debug)]
pub struct Request {
    pub index: SuffixIndex,
    pub acc: [f64; 4],
    pub tri: [f64; 4],
    pub skipped: [u8; 4],
    alt: [[f64; 2]; ALT_WINDOW],
    alt_len: usize,
    alt_head: usize,
    pub doubled: bool,
    pub kind: Kind,
    pub band: usize,
    pub out: Vec<u32>,
}

impl Request {
    fn new(n: usize) -> Request {
        Request {
            index: SuffixIndex::new(n),
            acc: [0.0; 4],
            tri: [0.0; 4],
            skipped: [0; 4],
            alt: [[0.0; 2]; ALT_WINDOW],
            alt_len: 0,
            alt_head: 0,
            doubled: false,
            kind: Kind::Serial,
            band: 0,
            out: Vec::new(),
        }
    }

    fn push_alt(&mut self, tokens: f64, ms: f64) {
        let at = (self.alt_head + self.alt_len) % ALT_WINDOW;
        self.alt[at] = [tokens, ms];
        if self.alt_len < ALT_WINDOW {
            self.alt_len += 1;
        } else {
            self.alt_head = (self.alt_head + 1) % ALT_WINDOW;
        }
    }
}

/// The batcher's lookup decisions: `start`, `window`, `observe`.
///
/// Upstream: `lookup.zig:243  pub const Planner`.
pub struct Planner<'a> {
    pub set: Settings,
    pub costs: &'a Costs,
    pub dspark: bool,
    pub n: usize,
}

impl<'a> Planner<'a> {
    /// Upstream: `lookup.zig:249  init`.
    #[must_use]
    pub fn new(set: Settings, costs: &'a Costs, dspark: bool) -> Planner<'a> {
        Planner {
            set,
            costs,
            dspark,
            n: set.min_match.clamp(1, 3) as usize,
        }
    }

    /// Upstream: `lookup.zig:253  start`.
    #[must_use]
    pub fn start(&self, prompt: &[u32]) -> Request {
        let mut r = Request::new(self.n);
        if self.set.lookup {
            r.index.extend(prompt);
        }
        r
    }

    /// Upstream: `lookup.zig:259  pOf`.
    #[must_use]
    pub fn p_of(r: &Request, b: usize) -> f64 {
        (r.acc[b] + BANDS[b].1 * PRIOR_WEIGHT) / (r.tri[b] + PRIOR_WEIGHT)
    }

    /// Expected accepted drafts of a non-lookup round from the trailing alt
    /// window (1.0 for DSpark before any).
    ///
    /// Upstream: `lookup.zig:264  altYield`.
    #[must_use]
    pub fn alt_yield(&self, r: &Request) -> f64 {
        if r.alt_len > 0 {
            let mut drafts = 0.0;
            for i in 0..r.alt_len {
                drafts += (r.alt[(r.alt_head + i) % ALT_WINDOW][0] - 1.0).max(0.0);
            }
            return drafts / r.alt_len as f64;
        }
        if self.dspark {
            1.0
        } else {
            0.0
        }
    }

    /// Tokens a modelled ms of recent non-lookup rounds (before any: a
    /// one-draft DSpark round, or a serial step).
    ///
    /// Upstream: `lookup.zig:274  altRate`.
    #[must_use]
    pub fn alt_rate(&self, r: &Request) -> f64 {
        if r.alt_len > 0 {
            let mut tokens = 0.0;
            let mut ms = PySum::default();
            for i in 0..r.alt_len {
                let x = r.alt[(r.alt_head + i) % ALT_WINDOW];
                tokens += x[0];
                ms.add(x[1]);
            }
            return tokens / ms.total();
        }
        let c = self.costs;
        if self.dspark {
            2.0 / (c.window_ms(2) + c.draft)
        } else {
            1.0 / c.window_ms(1)
        }
    }

    /// This round's lookup drafts (empty: none); `left`: tokens still allowed;
    /// `eos`: cut at the first end token.
    ///
    /// Upstream: `lookup.zig:291  pub fn window`.
    pub fn window<'r>(
        &self,
        r: &'r mut Request,
        left: i64,
        drafts: bool,
        eos: &[u32],
    ) -> &'r [u32] {
        let room = (left - 1).max(0);
        r.kind = Kind::Serial;
        r.out.clear();
        if !drafts || room <= 0 {
            return &[];
        }
        if self.set.lookup {
            let cap = ((self.set.max_rows - 1).min(room)) as usize;
            let count = if self.set.copy_drafter && !r.doubled {
                cap.min(INITIAL_OFFER)
            } else {
                cap
            };
            let length = if self.set.copy_drafter {
                r.index.propose_ranked(count, self.set.min_match, &mut r.out)
            } else {
                r.index.propose(count, self.set.min_match, &mut r.out)
            };
            let mut ds_len = r.out.len();
            if let Some(at) = r.out.iter().position(|d| eos.contains(d)) {
                ds_len = at;
            }
            if ds_len > 0 {
                let b = band_of(length);
                let q = Self::p_of(r, b).min(0.995);
                let probe = if self.set.copy_drafter {
                    b >= 1 && r.skipped[b] + 1 >= COPY_PROBE_EVERY
                } else {
                    BANDS[b].0 >= PROBE_MATCH && r.skipped[b] + 1 >= PROBE_EVERY
                };
                let q_eff = if self.set.copy_drafter
                    && b >= 1
                    && (q >= BANDS[1].1 || probe)
                {
                    (COPY_SPAN_BASE + COPY_SPAN_SLOPE * q.max(BANDS[b].1)).min(0.995)
                } else {
                    q
                };
                let mut qs = [0.0f64; MAX_ROWS];
                for x in qs[..ds_len].iter_mut() {
                    *x = q_eff;
                }
                let rate = self.alt_rate(r);
                let best = draft_depth::best_k(&qs[..ds_len], &self.costs.verify, rate, 1);
                let copy_yield =
                    best.surplus + rate * self.costs.verify[best.k] - 1.0;
                let yield_ok = !self.set.copy_drafter || copy_yield >= self.alt_yield(r);
                let mut go = best.k > 0 && best.surplus > 0.0 && yield_ok;
                if !go {
                    r.skipped[b] += 1;
                    go = best.k > 0 && probe && yield_ok;
                }
                if go {
                    r.skipped[b] = 0;
                    r.kind = Kind::Lookup;
                    r.band = b;
                    return &r.out[..best.k];
                }
                r.doubled = false;
            }
        }
        if self.dspark {
            r.kind = Kind::Dspark;
        }
        &[]
    }

    /// After the round: `rows` the window's rows, `kept` its drafts kept,
    /// `emitted` the tokens it added.
    ///
    /// Upstream: `lookup.zig:345  pub fn observe`.
    pub fn observe(&self, r: &mut Request, rows: usize, kept: usize, emitted: &[u32]) {
        let drafts = rows.saturating_sub(1);
        let k = kept as f64;
        if r.kind == Kind::Lookup {
            let b = r.band;
            r.acc[b] = r.acc[b] * DECAY + k;
            r.tri[b] = r.tri[b] * DECAY + k + if kept < drafts { 1.0 } else { 0.0 };
            r.doubled = self.set.copy_drafter && drafts > 0 && kept >= drafts;
        } else {
            r.doubled = false;
            let ms = self.costs.window_ms(rows as i64)
                + if r.kind == Kind::Dspark { self.costs.draft } else { 0.0 };
            r.push_alt(k + 1.0, ms);
        }
        if self.set.lookup {
            r.index.extend(emitted);
        }
    }
}

/// The planner as a stream's lanes proposer (`priced`): one decision per
/// history length, `round` feeds outcomes back.
///
/// Upstream: `lookup.zig:368  pub const Proposer`.
pub struct Proposer<'a, 'b> {
    pub planner: &'a Planner<'b>,
    pub req: Request,
    pub eos: Vec<u32>,
    /// the history length the planner's index holds (grows by committed tokens)
    pub synced: usize,
    /// the round's ask (history length, room) and its drafts: a second ask
    /// reads them back
    asked: Option<(usize, i64)>,
    kept_k: usize,
}

impl<'a, 'b> Proposer<'a, 'b> {
    /// Upstream: `lookup.zig:381  pub fn init`.
    #[must_use]
    pub fn new(planner: &'a Planner<'b>, prompt: &[u32], eos: &[u32]) -> Proposer<'a, 'b> {
        Proposer {
            planner,
            req: planner.start(prompt),
            eos: eos.to_vec(),
            synced: prompt.len(),
            asked: None,
            kept_k: 0,
        }
    }

    /// The proposer's drafts for `context`, at most `max_draft`.
    ///
    /// Upstream: `lookup.zig:397  propose`.
    pub fn propose(&mut self, context: &[u32], max_draft: i64) -> Vec<u32> {
        if let Some((len, room)) = self.asked {
            if len == context.len() && room == max_draft {
                return self.req.out[..self.kept_k].to_vec();
            }
        }
        let Proposer { planner, req, eos, synced, kept_k, asked } = self;
        if context.len() > *synced && planner.set.lookup {
            req.index.extend(&context[*synced..]);
        }
        *synced = (*synced).max(context.len());
        let len = {
            let ds = planner.window(req, max_draft + 1, true, eos);
            ds.len()
        };
        *kept_k = len;
        *asked = Some((context.len(), max_draft));
        self.req.out[..self.kept_k].to_vec()
    }

    /// Upstream: `lookup.zig:412  lastMatch`.
    #[must_use]
    pub fn last_match(&self) -> i64 {
        0
    }

    /// Feeds a round's outcome back to the planner.
    ///
    /// Upstream: `lookup.zig:416  round`.
    pub fn round(&mut self, rows: u32, kept: u32) {
        if self.asked.is_none() {
            self.req.kind = Kind::Serial; // not asked this round: a stream that does not draft
        }
        self.asked = None;
        self.planner.observe(&mut self.req, rows as usize, kept as usize, &[]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    const GOLDEN: &str = include_str!("../fixtures/lookup-golden.json");

    fn ints(v: &Value) -> Vec<u32> {
        v.as_array()
            .expect("array")
            .iter()
            .map(|x| x.as_i64().expect("integer") as u32)
            .collect()
    }

    fn num(v: &Value) -> f64 {
        match v {
            Value::Number(n) => n.as_f64().expect("number"),
            _ => panic!("not a number"),
        }
    }

    struct Scenario {
        costs: Costs,
        set: Settings,
        eos: Vec<u32>,
        prompt: Vec<u32>,
        rounds: Vec<Value>,
    }

    fn scenario(s: &Value) -> Scenario {
        let o = s.as_object().expect("scenario object");
        let verify: Vec<f64> = o["costs"]["verify"]
            .as_array()
            .expect("verify")
            .iter()
            .map(num)
            .collect();
        Scenario {
            costs: Costs {
                verify,
                draft: num(&o["costs"]["draft"]),
                slot: 0.0,
            },
            set: Settings {
                plan: true,
                min_match: o["min_match"].as_i64().expect("min_match"),
                max_rows: o["max_rows"].as_i64().expect("max_rows"),
                ..Settings::default()
            },
            eos: ints(&o["eos"]),
            prompt: ints(&o["prompt"]),
            rounds: o["rounds"].as_array().expect("rounds").clone(),
        }
    }

    fn kind_of(k: &str) -> Kind {
        match k {
            "l" => Kind::Lookup,
            "d" => Kind::Dspark,
            _ => Kind::Serial,
        }
    }

    fn verify_costs() -> Costs {
        Costs {
            verify: vec![
                42.0, 47.0, 52.0, 57.0, 62.0, 67.0, 72.0, 77.0, 82.0, 87.0, 92.0, 97.0, 102.0,
                107.0, 112.0, 117.0,
            ],
            draft: 5.6,
            slot: 0.0,
        }
    }

    /// Mirrors `lookup_test.zig:44  test "the lookup plan replays Python's Planner round for round"`.
    #[test]
    fn the_lookup_plan_replays_pythons_planner_round_for_round() {
        let parsed: Value = serde_json::from_str(GOLDEN).expect("golden json");
        let mut rounds = 0usize;
        let mut lookups = 0usize;
        for sv in parsed["scenarios"].as_array().expect("scenarios") {
            let sc = scenario(sv);
            let pl = Planner::new(sc.set, &sc.costs, true);
            let mut r = pl.start(&sc.prompt);
            for rv in &sc.rounds {
                let o = rv.as_object().expect("round");
                let want = ints(&o["drafts"]);
                let got = pl.window(&mut r, o["left"].as_i64().expect("left"), true, &sc.eos).to_vec();
                assert_eq!(kind_of(o["kind"].as_str().expect("kind")), r.kind);
                assert_eq!(want, got);
                pl.observe(
                    &mut r,
                    o["rows"].as_u64().expect("rows") as usize,
                    o["kept"].as_u64().expect("kept") as usize,
                    &ints(&o["emitted"]),
                );
                rounds += 1;
                lookups += usize::from(r.kind == Kind::Lookup);
            }
        }
        assert!(rounds > 3000 && lookups > 400, "{rounds} {lookups}");
    }

    /// Mirrors `lookup_test.zig:71  test "the lanes proposer gives the Planner's drafts from the stream's context"`.
    #[test]
    fn the_lanes_proposer_gives_the_planners_drafts_from_the_streams_context() {
        let parsed: Value = serde_json::from_str(GOLDEN).expect("golden json");
        for sv in parsed["scenarios"].as_array().expect("scenarios") {
            let sc = scenario(sv);
            let pl = Planner::new(sc.set, &sc.costs, true);
            let mut x = Proposer::new(&pl, &sc.prompt, &sc.eos);
            let mut context = sc.prompt.clone();
            for rv in &sc.rounds {
                let o = rv.as_object().expect("round");
                let want = ints(&o["drafts"]);
                let room = o["left"].as_i64().expect("left") - 1;
                let got = x.propose(&context, room);
                assert_eq!(want, got);
                // a second ask in the same round reads the decision back (no second count of a skipped band)
                assert_eq!(want, x.propose(&context, room));
                x.round(
                    o["rows"].as_u64().expect("rows") as u32,
                    o["kept"].as_u64().expect("kept") as u32,
                );
                context.extend(ints(&o["emitted"]));
            }
            let _ = x.last_match();
        }
    }

    /// Mirrors `lookup_test.zig:100  test "copy drafter: continuation-ranked band matching prefers full continuation in the same band and avoids tail wrap"`.
    #[test]
    fn copy_drafter_continuation_ranked_band_matching_prefers_full_continuation_in_the_same_band_and_avoids_tail_wrap() {
        let c = verify_costs();
        let span = [10u32, 11, 12, 13, 14, 15, 16, 17, 18];
        let cont = [100u32, 101, 102, 103, 104, 105, 106, 107];
        let mut prompt = Vec::new();
        prompt.extend_from_slice(&span);
        prompt.extend_from_slice(&cont);
        prompt.push(9);
        prompt.extend_from_slice(&span);
        prompt.push(999);
        prompt.push(9);
        prompt.extend_from_slice(&span);

        let pl_base = Planner::new(Settings { plan: true, ..Settings::default() }, &c, true);
        let mut r_base = pl_base.start(&prompt);
        let ds_base = pl_base.window(&mut r_base, 100, true, &[]);
        assert!(!ds_base.is_empty() && ds_base[0] == 999);

        let pl_copy = Planner::new(
            Settings { plan: true, copy_drafter: true, ..Settings::default() },
            &c,
            true,
        );
        let mut r_copy = pl_copy.start(&prompt);
        let ds_copy = pl_copy.window(&mut r_copy, 100, true, &[]).to_vec();
        assert_eq!(Kind::Lookup, r_copy.kind);
        assert_eq!(8, ds_copy.len());
        assert_eq!(&cont[..], ds_copy.as_slice());
    }

    /// Mirrors `lookup_test.zig:134  test "copy drafter: matchRanked counts only non-image continuation tokens below vbase"`.
    #[test]
    fn copy_drafter_match_ranked_counts_only_non_image_continuation_tokens_below_vbase() {
        let mut idx = SuffixIndex::new(3);
        let span = [7u32, 8, 9, 10, 11, 12, 13, 14];
        idx.extend(&[0]);
        idx.extend(&span);
        idx.extend(&[31, 32, 33, 34, 35]);
        idx.extend(&[1]);
        idx.extend(&span);
        idx.extend(&[VBASE, 41, 42, 43, 44]);
        idx.extend(&[2]);
        idx.extend(&span);

        let mut out = Vec::new();
        let len = idx.propose_ranked(4, 4, &mut out);
        assert_eq!(8, len);
        assert_eq!(&[31, 32, 33, 34], out.as_slice());
    }

    /// Mirrors `lookup_test.zig:154  test "copy drafter: adaptive doubling grows offer width 8 -> 15 on full acceptance and resets on partial rejection"`.
    #[test]
    fn copy_drafter_adaptive_doubling_grows_offer_width_8_to_15_on_full_acceptance_and_resets_on_partial_rejection() {
        let c = Costs {
            verify: vec![
                22.317, 26.801, 31.5, 36.072, 40.663, 45.0, 47.801, 51.334, 57.002, 59.882,
                60.79, 62.123, 68.0, 70.001, 70.5, 72.25,
            ],
            draft: 3.614,
            slot: 0.0,
        };
        let pl = Planner::new(
            Settings { plan: true, copy_drafter: true, ..Settings::default() },
            &c,
            true,
        );
        let mut prompt = Vec::new();
        for i in 0..32u32 {
            prompt.push(10 + i);
        }
        for i in 0..20u32 {
            prompt.push(200 + i);
        }
        for i in 0..32u32 {
            prompt.push(10 + i);
        }
        let mut r = pl.start(&prompt);
        r.kind = Kind::Dspark;
        pl.observe(&mut r, 6, 3, &[]);
        let d1 = pl.window(&mut r, 100, true, &[]).to_vec();
        assert_eq!(8, d1.len());
        for (i, tok) in d1.iter().enumerate() {
            assert_eq!(200 + i as u32, *tok);
        }
        let mut emitted = vec![200, 201, 202, 203, 204, 205, 206, 207, 10];
        pl.observe(&mut r, 9, 8, &emitted);
        assert!(r.doubled);
        let rest: Vec<u32> = (11..42).collect();
        r.index.extend(&rest);
        let d2 = pl.window(&mut r, 100, true, &[]).to_vec();
        assert_eq!(15, d2.len());
        emitted.clear();
        emitted.extend_from_slice(&[200, 201, 202, 999]);
        pl.observe(&mut r, 16, 3, &emitted);
        assert!(!r.doubled);
    }

    /// Mirrors `lookup_test.zig:186  test "copy drafter: geometric copy_yield and altYield gate short cold matches and high-yield DSpark rounds"`.
    #[test]
    fn copy_drafter_geometric_copy_yield_and_alt_yield_gate_short_cold_matches_and_high_yield_dspark_rounds() {
        let c = verify_costs();
        let pl = Planner::new(
            Settings { plan: true, copy_drafter: true, ..Settings::default() },
            &c,
            true,
        );
        let cont = [30u32, 31, 32, 33, 34, 35, 36, 37];
        let short_span = [10u32, 11, 12, 13, 14];
        let mut short_prompt = Vec::new();
        short_prompt.extend_from_slice(&short_span);
        short_prompt.extend_from_slice(&cont);
        short_prompt.extend_from_slice(&short_span);
        let mut r_short = pl.start(&short_prompt);
        let short_ds = pl.window(&mut r_short, 100, true, &[]);
        assert_eq!(0, short_ds.len());
        assert_eq!(Kind::Dspark, r_short.kind);

        let span = [10u32, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21];
        let mut prompt = Vec::new();
        prompt.extend_from_slice(&span);
        prompt.extend_from_slice(&cont);
        prompt.extend_from_slice(&span);
        let mut r = pl.start(&prompt);
        let open = pl.window(&mut r, 100, true, &[]).to_vec();
        assert_eq!(8, open.len());
        assert_eq!(Kind::Lookup, r.kind);

        r.doubled = true;
        pl.observe(&mut r, open.len() + 1, 0, &span);
        assert!(!r.doubled);
        let after_miss = pl.window(&mut r, 100, true, &[]);
        assert_eq!(0, after_miss.len());
        assert_eq!(Kind::Dspark, r.kind);

        pl.observe(&mut r, 4, 2, &span);
        let reprobe = pl.window(&mut r, 100, true, &[]).to_vec();
        assert_eq!(8, reprobe.len());
        assert_eq!(Kind::Lookup, r.kind);

        let mut r_mid = pl.start(&prompt);
        r_mid.kind = Kind::Dspark;
        pl.observe(&mut r_mid, 6, 3, &span);
        let mid_open = pl.window(&mut r_mid, 100, true, &[]).to_vec();
        assert_eq!(8, mid_open.len());
        assert_eq!(Kind::Lookup, r_mid.kind);

        let mut r2 = pl.start(&prompt);
        r2.kind = Kind::Dspark;
        pl.observe(&mut r2, 7, 6, &span);
        r2.doubled = true;
        let gated = pl.window(&mut r2, 100, true, &[]);
        assert_eq!(0, gated.len());
        assert_eq!(Kind::Dspark, r2.kind);
        assert!(!r2.doubled);
    }

    /// Mirrors `lookup.zig:429  test "lookup plan: a repeated span is drafted when its band pays, priced against the request's own rate"`.
    #[test]
    fn lookup_plan_a_repeated_span_is_drafted_when_its_band_pays_priced_against_the_requests_own_rate() {
        let c = verify_costs();
        let pl = Planner::new(Settings { plan: true, ..Settings::default() }, &c, true);
        let span = [10u32, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29];
        let mut prompt = Vec::new();
        prompt.extend_from_slice(&span);
        prompt.extend_from_slice(&[1, 2]);
        prompt.extend_from_slice(&span[..12]);
        let mut r = pl.start(&prompt);
        let ds = pl.window(&mut r, 100, true, &[]).to_vec();
        assert!(r.kind == Kind::Lookup && !ds.is_empty() && ds[0] == 22);
        let mut r2 = pl.start(&[1, 2, 3, 4, 5]);
        assert_eq!(0, pl.window(&mut r2, 100, true, &[]).len());
        assert_eq!(Kind::Dspark, r2.kind);
    }

    /// Port-added: covers the blank/off lookup and copy-drafter refusal rules.
    #[test]
    fn port_added_lookup_settings_parse_blank_and_refuse_copy_without_lookup() {
        assert_eq!(Settings::lookup_enabled(None), Ok(true));
        assert_eq!(Settings::lookup_enabled(Some("  ")), Ok(false));
        assert_eq!(Settings::lookup_enabled(Some("0")), Ok(false));
        assert_eq!(Settings::check_copy_drafter(Some("1"), Some("0")), Err(LookupError::InvalidEnvironment));
        assert_eq!(Settings::check_copy_drafter(Some("1"), Some("1")), Ok((true, true)));
        assert_eq!(Settings::check_copy_drafter(None, None), Ok((false, true)));
    }
}
