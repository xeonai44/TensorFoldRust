//! Flash Next's verdict behaviour under thinking budgets on a fake target:
//! plain and drafted rounds against the lane core.
//!
//! Port of `zig/src/families/flashnext/think_check.zig:1-195` with the Metal
//! `Rig` replaced by host ports of the record's `fz_force`, `fz_span` and
//! `fz_accept` semantics (`verdict.rs` carries the Metal source). The three
//! kernels are still the device's in serving; the host walk here proves the
//! budget arithmetic and the `think.Watch` arm against `lanes::Stream`.

use tensorfold_core::wyhash::Wyhash;
use tensorfold_lanes::stream::{Spec, Stream};

use crate::think::{Watch, AR_SPAN};

const EOS: u32 = 999;
const END: u32 = 901;
const CLOSE: [u32; 3] = [900, END, 902]; // "\n", the think end, "\n\n"
const HIST: usize = 8192;

/// Why the host check refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThinkCheckError {
    NotClosed,
    Mismatch,
    ArenaOutOfStep,
    HistoryOutOfStep,
}

impl std::fmt::Display for ThinkCheckError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            ThinkCheckError::NotClosed => "NotClosed",
            ThinkCheckError::Mismatch => "Mismatch",
            ThinkCheckError::ArenaOutOfStep => "ArenaOutOfStep",
            ThinkCheckError::HistoryOutOfStep => "HistoryOutOfStep",
        })
    }
}

impl std::error::Error for ThinkCheckError {}

/// The fake target's next token after `seq`: a hash of the whole prefix; now
/// and then a newline, the think end or EOS (think_check.zig:15 target).
#[must_use]
pub fn target(seq: &[u32]) -> u32 {
    let mut bytes = Vec::with_capacity(seq.len() * 4);
    for t in seq {
        bytes.extend_from_slice(&t.to_le_bytes());
    }
    let mut h = Wyhash::init(7);
    h.update(&bytes);
    let x = h.final_();
    match x % 128 {
        0 => END,
        1..=3 => CLOSE[0],
        4 => EOS,
        _ => ((x >> 8) % 40) as u32,
    }
}

/// A small deterministic SplitMix64 for the host walk (upstream uses
/// `std.Random.DefaultPrng`).
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed)
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[must_use]
    pub fn less_than(&mut self, bound: u32) -> u32 {
        (self.next() % u64::from(bound)) as u32
    }

    #[must_use]
    pub fn range(&mut self, lo: u32, hi: u32) -> u32 {
        lo + self.less_than(hi - lo + 1)
    }

    #[must_use]
    pub fn boolean(&mut self) -> bool {
        self.next() & 1 == 1
    }
}

/// A wrong draft, sometimes one of the close's tokens (think_check.zig:26
/// stray).
#[must_use]
pub fn stray(rng: &mut Rng) -> u32 {
    let specials = [CLOSE[0], END, CLOSE[2], EOS];
    let k = rng.less_than(48);
    if k < 40 { k } else { specials[(k % 4) as usize] }
}

/// The lane core's reply, one token a step (stream.zig: the budget's cut, its
/// forced close, the think end before it; think_check.zig:33 reference).
///
/// # Errors
/// Opaque commit failure (never for empty rows).
pub fn reference(
    prompt: &[u32],
    max: u32,
    budget: u32,
) -> Result<Vec<u32>, ThinkCheckError> {
    let spec = Spec {
        eos: &[EOS],
        think_budget: budget,
        think_close: &CLOSE,
        think_end: i64::from(END),
        ..Spec::new("ref", prompt, max)
    };
    let mut s = Stream::init(spec);
    while !s.finished {
        let t = match s.pop_force() {
            Some(t) => t,
            None => {
                if s.cuts_next() {
                    s.start_close()
                } else {
                    target(&s.context)
                }
            }
        };
        s.commit(&[t], &[]).map_err(|_| ThinkCheckError::Mismatch)?;
    }
    Ok(s.emitted().to_vec())
}

/// Host port of `fz_force` (verdict.zig:76): a forced span at `ar + AR_SPAN`.
pub fn force(wids: &mut [u32], ar: &mut [i32], hist: &[u32], rows: usize) {
    let c = [rows as u32, AR_SPAN as u32];
    let f = AR_SPAN;
    if ar[f] <= 0 {
        return;
    }
    let mut p = ar[f + 3] + 1;
    while p <= ar[1] {
        let at = p - ar[f];
        if at + 1 >= ar[f + 2] || (at < 0 && i32::try_from(hist[p as usize]).unwrap_or(i32::MAX) == ar[f + 1]) {
            ar[f] = 0;
            return;
        }
        p += 1;
    }
    ar[f + 3] = ar[1];
    for (j, slot) in wids.iter_mut().enumerate().take(c[0] as usize).skip(1) {
        let at = ar[1] + j as i32 - ar[f];
        if at >= 0 && at < ar[f + 2] {
            *slot = ar[f + 4 + at as usize] as u32;
        }
    }
}

/// Host port of `fz_span` (verdict.zig:94): the target's picks take the
/// close's tokens at its positions.
pub fn span(picks: &mut [u32], ar: &[i32], rows: usize) {
    let f = AR_SPAN;
    if ar[f] <= 0 {
        return;
    }
    for (i, pick) in picks.iter_mut().enumerate().take(rows) {
        let at = ar[1] + 1 + i as i32 - ar[f];
        if at >= 0 && at < ar[f + 2] {
            *pick = ar[f + 4 + at as usize] as u32;
        } else if at < 0 && i32::try_from(*pick).unwrap_or(i32::MAX) == ar[f + 1] {
            return;
        }
    }
}

/// Host port of `fz_accept` (verdict.zig:10) without the gated-clamp.
pub fn accept(
    wids: &mut [u32],
    picks: &[u32],
    ar: &mut [i32],
    ring: &mut [u32],
    hist: &mut [u32],
    cfg: [u32; 4],
) {
    let w = cfg[0] as usize;
    let w_next = cfg[1] as usize;
    let cap = cfg[2] as i32;
    let mut keep = 1usize;
    while keep < w && wids[keep] == picks[keep - 1] {
        keep += 1;
    }
    let round = ar[2];
    let slot = ((round & 511) * 20) as usize;
    ring[slot] = keep as u32;
    ring[slot + 1] = ar[801] as u32;
    ring[slot + 2] = ar[802] as u32;
    for i in 0..keep {
        ring[slot + 3 + i] = picks[i];
    }
    ring[slot + 19] = w as u32;
    let hl = ar[800] as usize;
    hist[hl..hl + keep].copy_from_slice(&picks[..keep]);
    ar[800] = (hl + keep) as i32;
    let t_old = ar[1];
    let t_new = t_old + keep as i32;
    ar[0] = keep as i32;
    ar[1] = t_new;
    ar[2] = round + 1;
    for i in 0..16 {
        ar[4 + i] = if i < w_next { t_new + i as i32 } else { 0 };
        ar[20 + i] = if i < w_next { t_new + i as i32 + 1 } else { 0 };
        ar[40 + i] = if i < w { t_old + i as i32 } else { 0 };
        ar[56 + i] = if i < w { t_old + i as i32 + 1 } else { 0 };
    }
    ar[36] = t_new;
    ar[37] = cap;
    ar[38] = w_next as i32;
    ar[72] = t_old;
    ar[73] = cap;
    ar[74] = w as i32;
    for j in 1..w_next.saturating_sub(1) {
        let b = 76 + (j - 1) * 36;
        for i in 0..16 {
            ar[b + i] = 0;
            ar[b + 16 + i] = 0;
        }
        ar[b] = t_new + j as i32 - 1;
        ar[b + 16] = t_new + j as i32;
        ar[b + 32] = t_new + j as i32 - 1;
        ar[b + 33] = cap;
        ar[b + 34] = 1;
    }
    wids[0] = picks[keep - 1];
}

/// One reply through the host kernels: windows of 1..16 rows when `wide`
/// (drafts right three times in four), else 1 (think_check.zig:88 rounds).
///
/// # Errors
/// [`ThinkCheckError`] when the arena or history drifts out of step.
pub fn rounds(
    rng: &mut Rng,
    prompt: &[u32],
    max: u32,
    budget: u32,
    wide: bool,
) -> Result<Vec<u32>, ThinkCheckError> {
    let mut seq: Vec<u32> = Vec::new(); // the prompt and every landed token
    let mut reply: Vec<u32> = Vec::new();
    let think = crate::think::Think {
        budget,
        close: CLOSE.to_vec(),
        end: Some(END),
    };
    let mut watch = Watch::init(&think).map_err(|_| ThinkCheckError::NotClosed)?;
    let pick = watch.first(target(prompt));
    seq.extend_from_slice(prompt);
    seq.push(pick);
    reply.push(pick);
    if pick == EOS || max <= 1 {
        return Ok(reply);
    }
    let mut wids = [0u32; 16];
    let mut picks = [0u32; 16];
    let mut ar = [0i32; 1024];
    let mut ring = vec![0u32; crate::replay_buffers::RING_WORDS * 512];
    let mut hist = [0u32; HIST];
    ar[1] = prompt.len() as i32;
    ar[crate::replay_buffers::AR_HLEN] = seq.len() as i32;
    hist[..seq.len()].copy_from_slice(&seq);
    watch.arm(&mut ar, prompt.len());
    wids[0] = pick;
    let mut round: usize = 0;
    loop {
        let w = if wide { rng.range(1, 16) as usize } else { 1 };
        let at = seq.len();
        for slot in wids.iter_mut().take(w).skip(1) {
            let t = if rng.less_than(4) != 0 {
                target(&seq)
            } else {
                stray(rng)
            };
            *slot = t;
            seq.push(t);
        }
        seq.truncate(at);
        let span_on = watch.armed || rng.boolean(); // the engine's view lags the GPU's: span kernels past its end are inert
        if span_on {
            force(&mut wids[..w], &mut ar, &hist, w);
        }
        for i in 0..w {
            picks[i] = target(&seq);
            if i + 1 < w {
                seq.push(wids[i + 1]);
            }
        }
        seq.truncate(at);
        if span_on {
            span(&mut picks[..w], &ar, w);
        }
        accept(&mut wids[..w], &picks[..w], &mut ar, &mut ring, &mut hist, [w as u32, 16, HIST as u32, 0]);
        let slot = (round % 512) * crate::replay_buffers::RING_WORDS;
        let keep = ring[slot] as usize;
        let got = ring[slot + 3..slot + 3 + keep].to_vec();
        watch.read(&got);
        seq.extend_from_slice(&got);
        if wids[0] != got[keep - 1]
            || ar[1] + 1 != seq.len() as i32
            || ar[crate::replay_buffers::AR_HLEN] != seq.len() as i32
        {
            return Err(ThinkCheckError::ArenaOutOfStep);
        }
        for t in got {
            reply.push(t);
            if t != EOS && reply.len() < max as usize {
                continue;
            }
            if hist[..seq.len()] != seq[..] {
                return Err(ThinkCheckError::HistoryOutOfStep);
            }
            return Ok(reply);
        }
        round += 1;
    }
}

/// Whether the budget closed `reply`: no think end before its last token,
/// then the close from there on (think_check.zig:145 closedAt).
#[must_use]
pub fn closed_at(reply: &[u32], budget: u32) -> bool {
    if budget == 0 || reply.len() < budget as usize {
        return false;
    }
    if reply[..budget as usize - 1].contains(&END) {
        return false;
    }
    let n = CLOSE.len().min(reply.len() - (budget as usize - 1));
    reply[budget as usize - 1..][..n] == CLOSE[..n]
}

/// Counts of the walk (think_check.zig:152 Summary).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Summary {
    pub cases: usize,
    pub closed: usize,
    pub ended_first: usize,
}

/// `cases` random replies, each plain and drafted, against the lane core's;
/// [`ThinkCheckError::Mismatch`] at the first that differs
/// (think_check.zig:155 run's host walk).
///
/// # Errors
/// [`ThinkCheckError`] on the first invariant or reply mismatch.
pub fn run_host(cases: usize, seed: u64) -> Result<Summary, ThinkCheckError> {
    let mut rng = Rng::new(seed);
    let mut sum = Summary::default();
    let budgets = [0u32, 1, 2, 3, 5, 9, 17, 40, 100, 300];
    let maxes = [1u32, 2, 8, 60, 200, 400];
    for c in 0..cases {
        let plen = rng.range(2, 24) as usize;
        let prompt: Vec<u32> = (0..plen).map(|_| rng.less_than(40)).collect();
        let budget = budgets[rng.less_than(budgets.len() as u32) as usize];
        let max = maxes[rng.less_than(maxes.len() as u32) as usize];
        let want = reference(&prompt, max, budget)?;
        let thought = &want[..want.len().min(budget.saturating_sub(1) as usize)];
        let ended = thought.contains(&END) || thought.contains(&EOS);
        if budget > 0 && want.len() >= budget as usize && !ended && !closed_at(&want, budget) {
            return Err(ThinkCheckError::NotClosed);
        }
        for wide in [false, true] {
            let got = rounds(&mut rng, &prompt, max, budget, wide)?;
            if want != got {
                let _ = c;
                return Err(ThinkCheckError::Mismatch);
            }
        }
        sum.cases += 1;
        if closed_at(&want, budget) {
            sum.closed += 1;
        }
        if budget > 0 && thought.contains(&END) {
            sum.ended_first += 1;
        }
    }
    Ok(sum)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors think_check.zig:186 (port-added host walk): the host port of
    /// the verdict kernels in place of the Metal rig.
    #[test]
    fn the_verdict_close_the_thinking_at_the_budget_plain_and_drafted_as_the_lane_core_does() {
        let sum = run_host(80, 11).unwrap();
        assert!(sum.closed >= 10 && sum.ended_first >= 1, "{sum:?}");
    }
}
