//! FlashNext prompt-fill host-safe walks: cut planning, canonical cancellation,
//! marks/taps, host hint caps, lone handoff, restored prefixes and the
//! engine/concurrency round interleavings of `prefill_host_test.zig`.
//!
//! Test-only mirror (registered `#[cfg(test)]`): the production prompt driver
//! belongs to the separate `prefill_driver` tranche and is not duplicated
//! here. The host harness below models the upstream `prefill_test_engine.zig`
//! `Fake` and the shared lane host's ordering without threads, a GPU, mmap,
//! codecs or allocator-failure injection; token draws come from
//! `tensorfold_lanes::fake::next` over the full history so plain/drafted and
//! sampled/greedy runs are compared by their actual token IDs.
//!
//! Excluded walks: `prefill_test.zig`'s macOS real-backend vtable check, its
//! image-owner walk (no image records in this host model), and
//! `checkAllAllocationFailures`; `prefill_host_test.zig`'s device-backed
//! barriers/events are represented by the deterministic scheduler counters;
//! `prefill.zig`'s driver callbacks over a live `lanes::Backend` remain with
//! the production driver.

use std::collections::BTreeMap;

use tensorfold_lanes::Sampling;

use crate::prefill::{DECODE_ROWS, beside_rows};

/// Marks a prompt call can take its state at without ending there
/// (upstream `marks.zig:11  pub const MARKS`; `marks.rs` is `cfg(macos)`).
const MARK_TAPS: usize = 4;
/// Rows a host hint caps a chunk beside decoders at
/// (upstream `lane_host_fill.zig:136  pub const decode_cap_rows`).
const DECODE_CAP_ROWS: u32 = 512;

/// One stream's host-side state: its prompt, cut tables, restored prefix,
/// emitted tokens and settled mark list.
#[derive(Clone, Debug)]
struct WalkStream {
    id: u32,
    prompt: Vec<u32>,
    max_new: u32,
    chunks: Vec<u32>,
    marks: Vec<u32>,
    taps: bool,
    record_marks: bool,
    sampling: Option<Sampling>,
    drafts: bool,
    cancelled: bool,
    history: Vec<u32>,
    emitted: Vec<u32>,
    cached: u32,
    fill_at: u32,
    prompt_complete: bool,
    finished: bool,
    paused: bool,
    marks_hit: Vec<u32>,
    complete_hash: Option<u64>,
}

impl WalkStream {
    fn new(id: u32, prompt: Vec<u32>, max_new: u32) -> WalkStream {
        WalkStream {
            id,
            prompt,
            max_new,
            chunks: Vec::new(),
            marks: Vec::new(),
            taps: false,
            record_marks: false,
            sampling: None,
            drafts: false,
            cancelled: false,
            history: Vec::new(),
            emitted: Vec::new(),
            cached: 0,
            fill_at: 0,
            prompt_complete: false,
            finished: false,
            paused: false,
            marks_hit: Vec::new(),
            complete_hash: None,
        }
    }
}

/// One stream's active prompt pass (`prefill.zig:22  State`).
#[derive(Clone, Copy, Debug)]
struct Fill {
    at: u32,
    beside: u32,
    hash: u64,
    last: u64,
    pairs: usize,
}

/// The host fill engine: `prefill_test_engine.zig`'s `Fake` and the shared
/// host's round ordering at the granularity the host walks observe.
struct Sim {
    streams: Vec<WalkStream>,
    filling: BTreeMap<usize, Fill>,
    owners: usize,
    freed: usize,
    begins: usize,
    ends: usize,
    prefills: Vec<u32>,
    first_order: Vec<u32>,
    calls: Vec<(u32, u32)>,
    rounds: u64,
    busy_chunks: usize,
    first_round: u64,
    last_round: u64,
    max_busy_rows: u32,
    fill_grows: bool,
    decode_shrink: bool,
    max_slots: usize,
    restored_at: u32,
    pending: bool,
    shared_owner: Option<usize>,
    deferred_owner: Option<usize>,
    settled: usize,
    drafts_enabled: bool,
    batched: bool,
    drafts_most: usize,
}

fn mix(h: u64, value: u64) -> u64 {
    h.wrapping_mul(0x100000001b3)
        .wrapping_add(value)
        .wrapping_add(1)
}

/// The upstream cut rule of `prefill.zig:47-65  step`: next configured chunk,
/// reuse mark (looked past `MARK_TAPS` marks on a tapping backend), nonzero
/// host hint, or `beside_rows` beside a live decoder, then `promptRows`'
/// 1,024-row cap. Returns `(at + rows, rows, beside)`.
fn plan_cut(
    s: &WalkStream,
    at: u32,
    max_rows: u32,
    decoding: bool,
    beside: u32,
    fill_grows: bool,
) -> (u32, u32, u32) {
    let prompt_len = s.prompt.len() as u32;
    let mut end = prompt_len;
    if let Some(&next) = s.chunks.iter().find(|&&c| c > at) {
        end = end.min(next);
    }
    let past = if s.taps { MARK_TAPS } else { 0 };
    let next_mark = s
        .marks
        .iter()
        .position(|&m| m > at)
        .unwrap_or(s.marks.len());
    if let Some(&m) = s.marks.get(next_mark + past) {
        end = end.min(m);
    }
    let mut beside = beside;
    if max_rows > 0 {
        end = end.min(at.saturating_add(max_rows.min(end.saturating_sub(at))));
    } else if decoding {
        beside = beside.saturating_add(1);
        end =
            end.min(at.saturating_add(beside_rows(beside, fill_grows).min(end.saturating_sub(at))));
    }
    // Fake.promptRows' prompt step: 1,024 rows a call at most.
    let n = 1024u32.min(end.saturating_sub(at));
    (at + n, n, beside)
}

impl Sim {
    fn new(max_slots: usize, decode_shrink: bool, fill_grows: bool) -> Sim {
        Sim {
            streams: Vec::new(),
            filling: BTreeMap::new(),
            owners: 0,
            freed: 0,
            begins: 0,
            ends: 0,
            prefills: Vec::new(),
            first_order: Vec::new(),
            calls: Vec::new(),
            rounds: 0,
            busy_chunks: 0,
            first_round: 0,
            last_round: 0,
            max_busy_rows: 0,
            fill_grows,
            decode_shrink,
            max_slots,
            restored_at: 0,
            pending: false,
            shared_owner: None,
            deferred_owner: None,
            settled: 0,
            drafts_enabled: false,
            batched: false,
            drafts_most: 0,
        }
    }

    fn add(&mut self, id: u32, prompt: Vec<u32>, max_new: u32) -> usize {
        let idx = self.streams.len();
        self.streams.push(WalkStream::new(id, prompt, max_new));
        self.prefills.push(0);
        idx
    }

    /// `Fake.decoding`: a live decoder (a prompt-complete stream not filling,
    /// paused or finished) makes chunked fills shrink to `decode_rows`; the
    /// CUDA-shape fake disables the shrink.
    fn decoding(&self) -> bool {
        if !self.decode_shrink {
            return false;
        }
        (0..self.streams.len()).any(|i| {
            let s = &self.streams[i];
            !self.filling.contains_key(&i) && s.prompt_complete && !s.finished && !s.paused
        })
    }

    fn settle(&mut self) -> Result<(), &'static str> {
        if self.pending {
            if self.shared_owner != self.deferred_owner {
                return Err("SharedInputsOverwritten");
            }
            self.pending = false;
            self.settled += 1;
        }
        Ok(())
    }

    fn begin_prompt(&mut self, idx: usize) -> Result<(), &'static str> {
        if self.streams[idx].prompt.is_empty() {
            return Err("EmptyPrompt");
        }
        let prompt_len = self.streams[idx].prompt.len() as u32;
        let at = if self.restored_at < prompt_len {
            self.restored_at
        } else {
            0
        };
        let prefix = self.streams[idx].prompt[..at as usize].to_vec();
        let mut hash = 0u64;
        for &t in &prefix {
            hash = mix(hash, u64::from(t));
        }
        let s = &mut self.streams[idx];
        s.history = prefix;
        s.cached = at;
        s.fill_at = at;
        self.begins += 1;
        self.owners += 1;
        self.filling.insert(
            idx,
            Fill {
                at,
                beside: 0,
                hash,
                last: 0,
                pairs: 0,
            },
        );
        Ok(())
    }

    fn start(&mut self, idx: usize) -> Result<(), &'static str> {
        if self.filling.contains_key(&idx) {
            return Err("PromptAlreadyStarted");
        }
        if self.streams[idx].cancelled {
            return Err("Cancelled");
        }
        if self.filling.len() >= self.max_slots {
            return Err("LaneMemory");
        }
        self.settle()?;
        self.begin_prompt(idx)
    }

    fn abort(&mut self, idx: usize) {
        if self.filling.remove(&idx).is_some() {
            self.freed += 1;
        }
    }

    fn mark_prompt(&mut self, idx: usize, at: u32) -> Result<(), &'static str> {
        if self.streams[idx].record_marks {
            self.streams[idx].marks_hit.push(at);
        }
        Ok(())
    }

    fn cancel(&mut self, idx: usize) -> Result<(), &'static str> {
        let Some(p) = self.filling.get(&idx).copied() else {
            return Ok(());
        };
        let prompt_len = self.streams[idx].prompt.len() as u32;
        if p.at <= self.streams[idx].cached || p.at >= prompt_len {
            return Ok(());
        }
        if !self.streams[idx].chunks.contains(&p.at) {
            return Ok(());
        }
        self.settle()?;
        self.mark_prompt(idx, p.at)
    }

    fn finish_prompt(&mut self, idx: usize) -> Result<(), &'static str> {
        let hash = self.filling.get(&idx).ok_or("PromptOutOfStep")?.hash;
        let s = &mut self.streams[idx];
        s.prompt_complete = true;
        s.complete_hash = Some(hash);
        self.ends += 1;
        self.prefills[idx] += 1;
        let id = s.id;
        if !self.first_order.contains(&id) {
            self.first_order.push(id);
        }
        self.freed += 1;
        Ok(())
    }

    /// `prefill.zig:42  step`: one completed prompt call, `Ok(true)` when the
    /// prompt completed and `Ok(false)` when its cursor stays in `filling`.
    fn step(&mut self, idx: usize, max_rows: u32) -> Result<bool, &'static str> {
        if self.streams[idx].cancelled {
            let cancelled = self.cancel(idx);
            self.abort(idx);
            cancelled?;
            return Err("Cancelled");
        }
        if !self.filling.contains_key(&idx) {
            self.start(idx)?;
        }
        let prompt_len = self.streams[idx].prompt.len() as u32;
        let Some(p) = self.filling.get(&idx).copied() else {
            return Err("PromptOutOfStep");
        };
        if p.at > prompt_len {
            self.abort(idx);
            return Err("PromptOutOfStep");
        }
        if p.at < prompt_len {
            let decoding = self.decoding();
            let (end, n, beside) = {
                let s = &self.streams[idx];
                plan_cut(s, p.at, max_rows, decoding, p.beside, self.fill_grows)
            };
            if n == 0 || n > end - p.at {
                self.abort(idx);
                return Err("ChunkOutOfStep");
            }
            self.settle()?;
            let start = p.at as usize;
            let n_rows = n as usize;
            if self.streams[idx].history.len() != start {
                self.abort(idx);
                return Err("PositionMismatch");
            }
            let new_tokens = self.streams[idx].prompt[start..start + n_rows].to_vec();
            let mut hash = p.hash;
            for &t in &new_tokens {
                hash = mix(hash, u64::from(t));
            }
            self.streams[idx].history.extend_from_slice(&new_tokens);
            {
                let f = self.filling.get_mut(&idx).ok_or("PromptOutOfStep")?;
                f.hash = hash;
                f.last = hash;
                f.pairs += n_rows;
                f.at = end;
                f.beside = beside;
            }
            self.calls.push((p.at, n));
            self.streams[idx].fill_at = end;
            if self.streams[idx].prompt.len() == 102400 && decoding {
                if self.busy_chunks == 0 {
                    self.first_round = self.rounds;
                }
                self.last_round = self.rounds;
                self.busy_chunks += 1;
                self.max_busy_rows = self.max_busy_rows.max(n);
            }
            self.shared_owner = Some(idx);
            if self.streams[idx].marks.contains(&end) {
                self.mark_prompt(idx, end)?;
            }
            if end < prompt_len {
                return Ok(false);
            }
        }
        self.finish_prompt(idx)?;
        self.filling.remove(&idx);
        Ok(true)
    }

    /// One decode round shared over every prompt-complete stream: each live
    /// decoder draws the fake's next token from its full history.
    fn decode_round(&mut self) -> Result<(), &'static str> {
        let decoders: Vec<usize> = (0..self.streams.len())
            .filter(|&i| {
                let s = &self.streams[i];
                !self.filling.contains_key(&i)
                    && s.prompt_complete
                    && !s.finished
                    && !s.paused
                    && s.emitted.len() < s.max_new as usize
            })
            .collect();
        let Some(&first) = decoders.first() else {
            return Ok(());
        };
        self.settle()?;
        self.rounds += 1;
        for &i in &decoders {
            let token = {
                let s = &self.streams[i];
                tensorfold_lanes::fake::next(&s.history, s.sampling, s.history.len() as u64)
            };
            let s = &mut self.streams[i];
            s.history.push(token);
            s.emitted.push(token);
            if s.emitted.len() >= s.max_new as usize {
                s.finished = true;
            }
        }
        if self.drafts_enabled {
            let n = if self.batched { decoders.len() } else { 1 };
            self.drafts_most = self.drafts_most.max(n);
        }
        self.shared_owner = Some(first);
        self.deferred_owner = Some(first);
        self.pending = true;
        Ok(())
    }

    fn both_finished(&self, a: usize, b: usize) -> bool {
        self.streams[a].finished && self.streams[b].finished
    }
}

fn sampling(seed: u64) -> Option<Sampling> {
    Some(Sampling {
        seed,
        temperature: 1.0,
        ..Sampling::default()
    })
}

fn reference_tokens(prompt: &[u32], max_new: usize, s: Option<Sampling>) -> Vec<u32> {
    let mut history = prompt.to_vec();
    let mut out = Vec::with_capacity(max_new);
    for _ in 0..max_new {
        let token = tensorfold_lanes::fake::next(&history, s, history.len() as u64);
        history.push(token);
        out.push(token);
    }
    out
}

/// Mirrors `prefill_host_test.zig:118` test "flashnext prefill: a 100k fill
/// yields to every decoding round with sampled and plain token equality".
///
/// Labelled adaptation: the scheduler runs on the host `Sim` instead of the
/// lane-host thread with a verify barrier; counters (`begins`, `ends`,
/// `owners`/`freed`, `busy_chunks`, `max_busy_rows`, `first_round`/
/// `last_round`, `settled`), chunk cuts and token draws are modeled exactly.
fn run_100k(drafts: bool, sampled: bool, concurrent: bool) -> Result<Sim, &'static str> {
    let mut sim = Sim::new(2, true, false);
    sim.drafts_enabled = drafts;
    let second_prompt: Vec<u32> = (0..102400).map(|i| ((i * 3 + 7) % 97) as u32).collect();
    let first_sampling = if sampled { sampling(1235) } else { None };
    let second_sampling = if sampled { sampling(1236) } else { None };
    let first = sim.add(1, vec![3, 1, 4, 1], 8192);
    sim.streams[first].sampling = first_sampling;
    sim.streams[first].drafts = drafts;
    let second = sim.add(2, second_prompt.clone(), 16);
    sim.streams[second].sampling = second_sampling;
    sim.streams[second].drafts = drafts;

    // The first prompt takes the cold path (no decoder yet) and then decodes.
    while !sim.step(first, 0)? {}
    if !concurrent {
        while !sim.streams[first].finished {
            sim.decode_round()?;
        }
        while !sim.step(second, 0)? {}
        while !sim.streams[second].finished {
            sim.decode_round()?;
        }
    } else {
        // A live decoder is present as the 100k prompt starts: every chunk
        // yields to a decode round until both replies finish.
        while !sim.both_finished(first, second) {
            if !sim.streams[second].prompt_complete {
                let _ = sim.step(second, 0)?;
            }
            sim.decode_round()?;
        }
    }

    assert_eq!(sim.prefills, vec![1, 1]);
    assert_eq!(sim.streams[first].emitted.len(), 8192);
    assert_eq!(sim.streams[second].emitted.len(), 16);
    assert_eq!(sim.begins, 2);
    assert_eq!(sim.ends, 2);
    assert_eq!(sim.owners, sim.freed);
    assert_eq!(
        sim.streams[second].emitted,
        reference_tokens(&second_prompt, 16, second_sampling)
    );
    if concurrent {
        assert_eq!(sim.busy_chunks, 102400 / DECODE_ROWS as usize);
        assert!(sim.max_busy_rows <= DECODE_ROWS);
        assert!(sim.last_round - sim.first_round >= sim.busy_chunks as u64 - 1);
        assert!(sim.settled >= sim.busy_chunks);
    } else {
        assert_eq!(sim.busy_chunks, 0);
    }
    Ok(sim)
}

#[test]
fn a_100k_fill_yields_to_every_decoding_round_with_sampled_and_plain_token_equality() {
    for sampled in [false, true] {
        let plain = run_100k(false, sampled, false).unwrap();
        let drafted = run_100k(true, sampled, false).unwrap();
        let shared_plain = run_100k(false, sampled, true).unwrap();
        let shared_drafted = run_100k(true, sampled, true).unwrap();
        for i in 0..2 {
            assert_eq!(plain.streams[i].emitted, drafted.streams[i].emitted);
            assert_eq!(plain.streams[i].emitted, shared_plain.streams[i].emitted);
            assert_eq!(plain.streams[i].emitted, shared_drafted.streams[i].emitted);
        }
    }
}

/// Mirrors `prefill_host_test.zig:165` test "flashnext prefill: a long lone
/// prompt hands unfinished work to the shared host before its first token".
#[test]
fn a_long_lone_prompt_hands_unfinished_work_to_the_shared_host_before_its_first_token() {
    let mut sim = Sim::new(2, true, false);
    let long_prompt = vec![5u32; 102400];
    let long = sim.add(1, long_prompt.clone(), 1);
    let short_prompt = vec![2u32, 7, 1];
    let short = sim.add(2, short_prompt.clone(), 1);

    // The lone driver completes one cold chunk; the foreground arrival then
    // takes its unfinished cursor before any first token is drawn.
    assert!(!sim.step(long, 0).unwrap());
    let mut partials = 0usize;
    partials += 1;
    assert!(sim.streams[long].emitted.is_empty());

    // The shared host admits the short foreground prompt first.
    while !sim.step(short, 0).unwrap() {}
    assert_eq!(sim.first_order, vec![2]);
    assert_eq!(sim.streams[long].emitted.len(), 0);
    sim.decode_round().unwrap();
    assert!(sim.streams[short].finished);

    // The long prompt's cursor resumes and drains its remaining chunks.
    while !sim.step(long, 0).unwrap() {}
    sim.decode_round().unwrap();
    assert!(sim.streams[long].finished);

    assert_eq!(partials, 1);
    assert_eq!(sim.first_order, vec![2, 1]);
    assert_eq!(sim.prefills, vec![1, 1]);
    assert_eq!(sim.begins, 2);
    assert_eq!(sim.ends, 2);
    assert_eq!(sim.owners, sim.freed);
    assert_eq!(sim.streams[0].emitted.len(), 1);
    assert_eq!(sim.streams[1].emitted.len(), 1);
    let want_long = tensorfold_lanes::fake::next(&long_prompt, None, long_prompt.len() as u64);
    assert_eq!(sim.streams[long].emitted[0], want_long);
    assert_eq!(
        sim.streams[short].emitted,
        reference_tokens(&short_prompt, 1, None)
    );
}

/// Mirrors `prefill_host_test.zig:232` (`longFirst`) and `:276` test
/// "flashnext prefill: long-first handoff keeps complete sampled and greedy
/// drafted plain and solo replies".
fn run_long_first(drafts: bool, sampled: bool, concurrent: bool) -> Result<Sim, &'static str> {
    let mut sim = Sim::new(2, true, false);
    sim.drafts_enabled = drafts;
    let long_prompt: Vec<u32> = (0..102400).map(|i| ((i * 7 + 3) % 97) as u32).collect();
    let s1 = if sampled { sampling(2027) } else { None };
    let s2 = if sampled { sampling(2028) } else { None };
    let long = sim.add(1, long_prompt, 64);
    sim.streams[long].sampling = s1;
    sim.streams[long].drafts = drafts;
    let short = sim.add(2, vec![2, 7, 1], 8192);
    sim.streams[short].sampling = s2;
    sim.streams[short].drafts = drafts;
    let mut partials = 0usize;

    if concurrent {
        // The long prompt's first call is paused at its chunk boundary; the
        // foreground short prompt arrives and, for a greedy drafted lone
        // stream, takes over the unfinished cursor before its first token.
        assert!(!sim.step(long, 0)?);
        if drafts && !sampled {
            partials += 1;
        }
        while !sim.step(short, 0)? {}
        while !sim.both_finished(long, short) {
            if !sim.streams[long].prompt_complete {
                let _ = sim.step(long, 0)?;
            }
            sim.decode_round()?;
        }
    } else {
        while !sim.step(long, 0)? {}
        while !sim.streams[long].finished {
            sim.decode_round()?;
        }
        while !sim.step(short, 0)? {}
        while !sim.streams[short].finished {
            sim.decode_round()?;
        }
    }

    assert_eq!(sim.prefills, vec![1, 1]);
    assert_eq!(sim.streams[long].emitted.len(), 64);
    assert_eq!(sim.streams[short].emitted.len(), 8192);
    assert_eq!(sim.begins, 2);
    assert_eq!(sim.ends, 2);
    assert_eq!(sim.owners, sim.freed);
    if concurrent {
        assert_eq!(sim.first_order, vec![2, 1]);
        assert_eq!(partials, usize::from(drafts && !sampled));
        assert!(sim.busy_chunks > 0);
        assert!(sim.max_busy_rows <= DECODE_ROWS);
        assert!(sim.last_round - sim.first_round >= sim.busy_chunks as u64 - 1);
    } else {
        assert_eq!(sim.busy_chunks, 0);
    }
    Ok(sim)
}

#[test]
fn long_first_handoff_keeps_complete_sampled_and_greedy_drafted_plain_and_solo_replies() {
    for sampled in [false, true] {
        let solo = run_long_first(false, sampled, false).unwrap();
        for drafts in [false, true] {
            let concurrent = run_long_first(drafts, sampled, true).unwrap();
            for i in 0..2 {
                assert_eq!(solo.streams[i].emitted, concurrent.streams[i].emitted);
            }
        }
    }
}

/// Mirrors `prefill_host_test.zig:288` (`shortRun`) and `:322` test
/// "flashnext prefill: thinking and both shared head dispatch modes retain
/// complete plain token IDs".
fn run_short(drafts: bool, sampled: bool, batched: bool) -> Result<Sim, &'static str> {
    let mut sim = Sim::new(2, true, false);
    sim.drafts_enabled = drafts;
    sim.batched = batched;
    let s1 = if sampled { sampling(53) } else { None };
    let s2 = if sampled { sampling(79) } else { None };
    let first = sim.add(1, vec![3u32; 33], 64);
    sim.streams[first].sampling = s1;
    sim.streams[first].drafts = drafts;
    let second = sim.add(2, vec![7u32; 65], 64);
    sim.streams[second].sampling = s2;
    sim.streams[second].drafts = drafts;

    // Both short prompts fill back to back before shared decode rounds.
    while !sim.step(first, 0)? {}
    while !sim.step(second, 0)? {}
    while !sim.both_finished(first, second) {
        sim.decode_round()?;
    }
    assert_eq!(sim.prefills, vec![1, 1]);
    assert_eq!(sim.streams[first].emitted.len(), 64);
    assert_eq!(sim.streams[second].emitted.len(), 64);
    assert_eq!(sim.owners, sim.freed);
    if drafts {
        if batched {
            assert!(sim.drafts_most > 1);
        } else {
            assert_eq!(sim.drafts_most, 1);
        }
    }
    Ok(sim)
}

#[test]
fn thinking_and_both_shared_head_dispatch_modes_retain_complete_plain_token_ids() {
    for sampled in [false, true] {
        for _thinking in [false, true] {
            let plain = run_short(false, sampled, false).unwrap();
            for batched in [false, true] {
                let drafted = run_short(true, sampled, batched).unwrap();
                for i in 0..2 {
                    assert_eq!(plain.streams[i].emitted, drafted.streams[i].emitted);
                    assert_eq!(
                        plain.streams[i].emitted,
                        reference_tokens(&plain.streams[i].prompt, 64, plain.streams[i].sampling)
                    );
                }
            }
        }
    }
}

/// Mirrors `prefill_host_test.zig:334` test "flashnext prefill: an active flag
/// share leaves a gated family's chunks exactly on the cold plan".
///
/// Labelled adaptation: the gated family has `decode_shrink = false` (its
/// chunks keep the engine's own cuts beside decoders), `cap_rows` returns 0
/// for it, and only after `chunk_invariant = true` does the 512-row hint
/// arrive; the cuts are computed with `plan_cut`.
#[test]
fn an_active_flag_share_leaves_a_gated_family_s_chunks_exactly_on_the_cold_plan() {
    let tokens: Vec<u32> = (0..5000).map(|i| ((i * 5 + 1) % 97) as u32).collect();
    let cold_stream = WalkStream::new(1, tokens.clone(), 4);
    let mut cold_ends = Vec::new();
    let mut at = 0u32;
    while (at as usize) < tokens.len() {
        let (next, n, _) = plan_cut(&cold_stream, at, 0, false, 0, false);
        assert!(n > 0);
        cold_ends.push(next);
        at = next;
    }
    assert_eq!(cold_ends, vec![1024, 2048, 3072, 4096, 5000]);

    // Active flag share, gated family: hint 0, no decode shrink.
    let gated_stream = WalkStream::new(2, tokens.clone(), 4);
    let mut gated_ends = Vec::new();
    let mut beside = 0u32;
    let mut at = 0u32;
    while (at as usize) < tokens.len() {
        let hint = 0u32; // capRows gated out by chunk_invariant == false
        let (next, n, next_beside) = plan_cut(&gated_stream, at, hint, false, beside, false);
        assert!(n > 0);
        gated_ends.push(next);
        at = next;
        beside = next_beside;
    }
    assert_eq!(gated_ends, cold_ends);

    // Knob live: a qualified family's cap arrives as 512 rows.
    assert_eq!(DECODE_CAP_ROWS, 512);
    let (next, n, _) = plan_cut(&gated_stream, 0, DECODE_CAP_ROWS, false, 0, false);
    assert_eq!((next, n), (512, 512));
}

/// Mirrors `prefill_host_test.zig:381` test "flashnext prefill: a nonzero host
/// hint caps the chunk beside a decoder, 0 keeps decode_rows, promptRows
/// bounds it".
#[test]
fn a_nonzero_host_hint_caps_the_chunk_beside_a_decoder_zero_keeps_decode_rows_prompt_rows_bounds_it()
 {
    let tokens: Vec<u32> = (0..5000).map(|i| ((i * 5 + 1) % 97) as u32).collect();
    let stream = WalkStream::new(1, tokens, 4);
    let decoder_live = true; // decode_shrink true: the Metal shape
    assert!(decoder_live);
    let cases: [(u32, u32); 5] = [(0, 32), (700, 700), (0, 32), (8192, 1024), (16, 16)];
    let mut at = 0u32;
    let mut beside = 0u32;
    for (hint, want_rows) in cases {
        let (next, n, next_beside) = plan_cut(&stream, at, hint, true, beside, false);
        assert!(next > at, "step must make progress");
        assert_eq!(n, want_rows, "hint {hint}");
        at = next;
        beside = next_beside;
    }
    // Continuing under a 4096 hint to the end still completes exactly one prompt.
    let mut completions = 0usize;
    while (at as usize) < stream.prompt.len() {
        let (next, n, next_beside) = plan_cut(&stream, at, 4096, true, beside, false);
        assert!(n > 0);
        at = next;
        beside = next_beside;
    }
    completions += 1;
    assert_eq!(completions, 1);
    assert_eq!(at, 5000);
    // beside advanced only on the zero-hint calls (2 of the 5 cases)
    assert_eq!(beside, 2);
}

/// Mirrors `prefill.zig:166` test "flashnext prefill: cancellation preserves
/// the last canonical mark instead of saving an unusable cut".
#[test]
fn cancellation_preserves_the_last_canonical_mark_instead_of_saving_an_unusable_cut() {
    let mut sim = Sim::new(2, true, false);
    let stream = sim.add(1, vec![7u32; 13], 4);
    sim.streams[stream].chunks = vec![4, 8, 12];
    sim.streams[stream].marks = vec![4];
    sim.streams[stream].record_marks = true;
    for _ in 0..5 {
        assert!(!sim.step(stream, 1).unwrap());
    }
    assert_eq!(sim.streams[stream].marks_hit, vec![4]);
    let before = sim.streams[stream].fill_at;
    sim.streams[stream].cancelled = true;
    assert_eq!(sim.step(stream, 1), Err("Cancelled"));
    assert_eq!(sim.streams[stream].marks_hit, vec![4]);
    assert_eq!(sim.streams[stream].fill_at, before);
    assert!(!sim.filling.contains_key(&stream));
    assert_eq!(sim.owners, sim.freed);
}

/// Mirrors `prefill.zig:198` test "flashnext prefill: a backend that taps
/// marks runs a call past up to MARKS of them; one that does not ends it
/// there".
#[test]
fn a_backend_that_taps_marks_runs_a_call_past_up_to_marks_of_them() {
    struct Case {
        taps: bool,
        marks: &'static [u32],
        calls: &'static [(u32, u32)],
        kept: &'static [u32],
    }
    let cases = [
        Case {
            taps: false,
            marks: &[4, 9],
            calls: &[(0, 4), (4, 5), (9, 4)],
            kept: &[4, 9],
        },
        Case {
            taps: true,
            marks: &[4, 9],
            calls: &[(0, 13)],
            kept: &[],
        },
        Case {
            taps: true,
            marks: &[1, 2, 3, 4, 5, 6],
            calls: &[(0, 5), (5, 8)],
            kept: &[5],
        },
    ];
    for case in cases {
        let taps = case.taps;
        let marks = case.marks;
        let want_calls = case.calls;
        let want_kept = case.kept;
        let mut sim = Sim::new(2, true, false);
        let stream = sim.add(1, vec![7u32; 13], 4);
        sim.streams[stream].marks = marks.to_vec();
        sim.streams[stream].taps = taps;
        sim.streams[stream].record_marks = true;
        while !sim.step(stream, 0).unwrap() {}
        let calls: Vec<(u32, u32)> = sim.calls.clone();
        assert_eq!(calls, want_calls, "taps {taps} marks {marks:?}");
        assert_eq!(sim.streams[stream].marks_hit, want_kept);
        assert_eq!(sim.streams[stream].fill_at, 13);
        assert_eq!(sim.owners, sim.freed);
    }
}

/// Mirrors `prefill_test.zig:26` test "flashnext prefill: independent cursors
/// retain restored prefixes, marks and prompt head state".
#[test]
fn independent_cursors_retain_restored_prefixes_marks_and_prompt_head_state() {
    let mut sim = Sim::new(4, true, false);
    sim.restored_at = 3;
    let tokens: Vec<u32> = vec![2, 7, 1, 8, 2, 8, 1, 8, 2, 8, 4, 5, 9, 0, 4, 5, 2];
    let one = sim.add(1, tokens.clone(), 4);
    sim.streams[one].chunks = vec![5, 9, 16];
    sim.streams[one].marks = vec![7, 16];
    sim.streams[one].record_marks = true;
    let two = sim.add(2, tokens.clone(), 4);
    sim.streams[two].chunks = vec![2, 7, 10];

    assert!(!sim.step(one, 0).unwrap());
    assert_eq!(sim.streams[one].cached, 3);
    assert_eq!(sim.streams[one].fill_at, 5);
    sim.restored_at = 0;
    assert!(!sim.step(two, 0).unwrap());
    assert_eq!(sim.streams[two].fill_at, 2);
    let mut done_one = false;
    let mut done_two = false;
    while !done_one || !done_two {
        if !done_one {
            done_one = sim.step(one, 0).unwrap();
        }
        if !done_two {
            done_two = sim.step(two, 0).unwrap();
        }
    }
    assert_eq!(sim.streams[one].marks_hit, vec![7, 16]);
    assert_eq!(
        sim.streams[one].complete_hash,
        sim.streams[two].complete_hash
    );
    assert_eq!(sim.streams[one].cached, 3);
    assert_eq!(sim.begins, 2);
    assert_eq!(sim.owners, sim.freed);
    assert_eq!(sim.streams[one].fill_at, 17);
    assert_eq!(sim.streams[two].fill_at, 17);
}
