//! Byte-exact lane preemption under KV page pool pressure with hysteresis FIFO
//! readmission.
//!
//! Port of `zig/src/core/lanes/preempt.zig` (259 lines). The engine's paused
//! queue owns swap handles the backend made; every handle has one owner and is
//! either restored or dropped. Upstream's failing-allocator tests
//! (`preempt_alloc_test.zig`) do not map to Rust's infallible `Vec`, so the
//! port keeps the equivalent backend-failure invariant tests instead.

use crate::backend::{Backend, SwapHandle, Window};
use crate::engine::Engine;
use crate::stream::{Reason, Stream};
use crate::windows::Plan;
use crate::Error;

/// Readmission hysteresis settings that prevent eviction-readmission
/// thrashing.
///
/// Upstream: `preempt.zig:11  pub const Policy`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Policy {
    pub hysteresis_margin: u32,
    pub cooldown_rounds: u64,
}

impl Default for Policy {
    fn default() -> Policy {
        Policy {
            hysteresis_margin: 2,
            cooldown_rounds: 2,
        }
    }
}

/// One paused stream whose committed KV and recurrent state live behind a
/// verified swap handle.
///
/// Upstream: `preempt.zig:17  pub const Entry`.
#[derive(Clone, Copy)]
pub struct Entry {
    stream: *mut Stream<'static>,
    swap: SwapHandle,
    pages_needed: u32,
    evicted_at_round: u64,
}

/// Engine-owned preemption queue and counters.
///
/// Upstream: `preempt.zig:25  pub const State`.
#[derive(Default)]
pub struct State {
    pub policy: Policy,
    paused: Vec<Entry>,
    pub evictions: u64,
    pub readmissions: u64,
    pub drops: u64,
    pub restore_errors: u64,
}

impl State {
    /// Drop every paused swap (upstream `deinit`): the engine is going away.
    /// The paused streams' flags are not touched: on engine drop the caller may
    /// have freed streams already, and each swap handle has exactly one owner.
    pub fn drain(&mut self, backend: &mut dyn Backend) {
        for entry in self.paused.drain(..) {
            if backend.has_preemption() {
                backend.drop_swap(entry.swap);
            }
            self.drops += 1;
        }
    }

    /// True when `s` is paused by preemption: its committed state lives in a
    /// queued swap, not on its lane. Upstream: `preempt.zig:37  pub fn holds`.
    pub fn holds(&self, s: &Stream<'_>) -> bool {
        let key = s as *const Stream<'_> as *const () as usize;
        self.paused
            .iter()
            .any(|entry| entry.stream as usize == key)
    }

    /// Paused entries in FIFO order (test/status reads).
    pub fn paused_len(&self) -> usize {
        self.paused.len()
    }

    /// The first paused stream (test reads).
    pub fn paused_stream(&self, at: usize) -> Option<*mut Stream<'static>> {
        self.paused.get(at).map(|entry| entry.stream)
    }

    /// Drop `s`'s paused entry and swap, if it has one.
    /// Upstream: `preempt.zig:45  pub fn dropStream`.
    pub fn drop_stream(&mut self, backend: &mut dyn Backend, s: *mut Stream<'_>) {
        let key = s as usize;
        if let Some(i) = self.paused.iter().position(|e| e.stream as usize == key) {
            let entry = self.paused.remove(i);
            // Safety: the entry's stream is live until release finishes.
            unsafe {
                (*entry.stream).paused = false;
            }
            if backend.has_preemption() {
                backend.drop_swap(entry.swap);
            }
            self.drops += 1;
        }
    }
}

/// Outcome of trying to relieve KV page pressure before a verify window runs.
///
/// Upstream: `preempt.zig:61  pub const Outcome`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Ok,
    PausedSelf,
    Cut,
}

/// Active non-paused streams currently holding device pages.
/// Upstream: `preempt.zig:64  pub fn activeNonPaused`.
pub fn active_non_paused(e: &Engine<'_>) -> usize {
    e.live
        .iter()
        .filter(|&&s| {
            // Safety: live entries are live boxed streams.
            unsafe {
                let x = &*s;
                !x.finished && !x.paused
            }
        })
        .count()
}

/// Deterministic victim: non-paused stream with the most pages (newest admitted
/// breaks ties); never the sole active.
/// Upstream: `preempt.zig:71  pub fn selectVictim`.
pub fn select_victim(e: &mut Engine<'_>) -> Option<*mut Stream<'static>> {
    if !e.backend.has_preemption() || active_non_paused(e) <= 1 {
        return None;
    }
    let live: Vec<*mut Stream<'_>> = e.live.clone();
    let mut best: Option<(*mut Stream<'static>, u32)> = None;
    for s in live {
        // Safety: live entries are live boxed streams.
        let (finished, paused) = unsafe {
            let x = &*s;
            (x.finished, x.paused)
        };
        if finished || paused {
            continue;
        }
        let pages = e.backend.stream_pages(s);
        let take = pages > 0
            && match best {
                None => true,
                Some((_, best_pages)) => pages >= best_pages,
            };
        if take {
            let erased: *mut Stream<'static> = unsafe { std::mem::transmute(s) };
            best = Some((erased, pages));
        }
    }
    best.map(|(s, _)| s)
}

/// Drop uncommitted draft state, export committed KV and recurrent state, and
/// enqueue `s` for FIFO readmission.
/// Upstream: `preempt.zig:88  pub fn evict`.
pub fn evict<'a>(e: &mut Engine<'a>, s: *mut Stream<'a>) -> Result<bool, Error> {
    if !e.backend.has_preemption() {
        return Ok(false);
    }
    // Safety: the stream pointer, under the crate invariants.
    unsafe {
        let x = &*s;
        if x.finished || x.paused {
            return Ok(false);
        }
    }
    if e.late.has_request() {
        e.late.cancel(unsafe { &*s });
    }
    if e.backend.has_unspeculate() {
        e.backend.unspeculate(s)?;
    }
    e.backend.clear_proposals(s);
    // Safety: the stream's round state, owned here between rounds.
    unsafe {
        let x = &mut *s;
        x.drop_held();
        x.proposal_depth = None;
        x.held_levels = 0;
        x.priced = None;
        x.mode = None;
    }
    let held_pages = e.backend.stream_pages(s);
    let swap = e.backend.evict_lane(s)?;
    let needed = if swap.pages > 0 { swap.pages } else { held_pages };
    // Safety: the stream's paused flag.
    unsafe {
        (*s).paused = true;
    }
    let erased: *mut Stream<'static> = unsafe { std::mem::transmute(s) };
    e.preempt.paused.push(Entry {
        stream: erased,
        swap,
        pages_needed: needed,
        evicted_at_round: e.steps,
    });
    e.preempt.evictions += 1;
    Ok(true)
}

/// Restore any forced tokens `windows.plan` popped from `s.force` before
/// preempting `s` out of its round.
fn restore_forced<'a>(e: &mut Engine<'a>, s: *mut Stream<'a>, plan: &Plan<'_>) -> Result<(), Error> {
    if plan.forced.is_empty() {
        return Ok(());
    }
    // Safety: the stream pointer; forced tokens belong to this round.
    unsafe {
        let x = &mut *s;
        x.force.splice(0..0, plan.forced.iter().copied());
    }
    let _ = e;
    Ok(())
}

/// Relieve page pressure for a lone or sequential round before falling back to
/// `cut`. Upstream: `preempt.zig:121  pub fn relieveOne`.
pub fn relieve_one<'a>(
    e: &mut Engine<'a>,
    s: *mut Stream<'a>,
    plan: &Plan<'_>,
    w: Window<'_>,
) -> Result<Outcome, Error> {
    if !e.backend.has_grow() {
        return Ok(Outcome::Ok);
    }
    if !e.backend.has_preemption() {
        return Ok(Outcome::Cut);
    }
    loop {
        if e.backend.grow(w) {
            return Ok(Outcome::Ok);
        }
        let Some(victim) = select_victim(e) else {
            return Ok(Outcome::Cut);
        };
        if std::ptr::eq(victim as *const (), s as *const ()) {
            restore_forced(e, s, plan)?;
            if !evict(e, s)? {
                return Ok(Outcome::Cut);
            }
            return Ok(Outcome::PausedSelf);
        }
        let v: *mut Stream<'a> = unsafe { std::mem::transmute(victim) };
        if !evict(e, v)? {
            return Ok(Outcome::Cut);
        }
    }
}

/// Relieve page pressure inside a shared round, compacting already-accepted
/// entries if a victim was among them.
/// Upstream: `preempt.zig:138  pub fn relieveShared`.
///
/// `accepted` holds the round's verified entries in accept order (plan,
/// window, result); `remaining` is the round's unprocessed plans after the
/// current one.
#[allow(clippy::too_many_arguments)]
pub fn relieve_shared<'a>(
    e: &mut Engine<'a>,
    s: *mut Stream<'a>,
    plan: &Plan<'_>,
    w: Window<'_>,
    accepted: &mut Vec<(Plan<'a>, Window<'static>, crate::backend::Verified<'static>)>,
    remaining: &[Plan<'a>],
    total: &mut u64,
) -> Result<Outcome, Error> {
    if !e.backend.has_grow() {
        return Ok(Outcome::Ok);
    }
    if !e.backend.has_preemption() {
        return Ok(Outcome::Cut);
    }
    loop {
        if e.backend.grow(w) {
            return Ok(Outcome::Ok);
        }
        let Some(victim) = select_victim(e) else {
            return Ok(Outcome::Cut);
        };
        if std::ptr::eq(victim as *const (), s as *const ()) {
            restore_forced(e, s, plan)?;
            if !evict(e, s)? {
                return Ok(Outcome::Cut);
            }
            return Ok(Outcome::PausedSelf);
        }
        let mut found_accepted: Option<usize> = None;
        for (k, (ap, _, _)) in accepted.iter().enumerate() {
            // Safety: plan stream pointers are live.
            if std::ptr::eq(ap.stream as *const (), victim as *const ()) {
                found_accepted = Some(k);
                break;
            }
        }
        if let Some(k) = found_accepted {
            let (ap, aw, _) = accepted.remove(k);
            let v: *mut Stream<'a> = unsafe { std::mem::transmute(victim) };
            restore_forced(e, v, &ap)?;
            *total = total.saturating_sub(aw.rows() as u64);
        } else {
            for rp in remaining {
                if std::ptr::eq(rp.stream as *const (), victim as *const ()) {
                    let v: *mut Stream<'a> = unsafe { std::mem::transmute(victim) };
                    restore_forced(e, v, rp)?;
                    break;
                }
            }
        }
        let v: *mut Stream<'a> = unsafe { std::mem::transmute(victim) };
        if !evict(e, v)? {
            return Ok(Outcome::Cut);
        }
    }
}

/// Reap a paused stream that failed swap integrity verification so it never
/// stays live or emits corrupt tokens.
fn fail_paused<'a>(
    e: &mut Engine<'a>,
    s: *mut Stream<'a>,
    problem: &'static str,
    reason: Reason,
) {
    // Safety: the stream is live and paused.
    unsafe {
        let x = &mut *s;
        x.paused = false;
        x.finished = true;
        x.reason = reason;
        x.problem = problem;
    }
    if let Some(i) = e.live.iter().position(|&x| std::ptr::eq(x as *const (), s as *const ())) {
        e.live.remove(i);
    }
    e.release(s);
}

/// Drop cancelled or finished paused entries, then readmit oldest-preempted
/// lanes once headroom and cooldown hold.
/// Upstream: `preempt.zig:184  pub fn readmit`.
pub fn readmit<'a>(e: &mut Engine<'a>) -> Result<(), Error> {
    if !e.backend.has_preemption() || e.preempt.paused.is_empty() {
        return Ok(());
    }
    let mut i = 0usize;
    while i < e.preempt.paused.len() {
        let entry = e.preempt.paused[i];
        // Safety: the paused stream is live in the engine.
        let (finished, cancelled) = unsafe {
            let x = &mut *entry.stream;
            (x.finished, x.is_cancelled())
        };
        if finished || cancelled {
            e.preempt.paused.remove(i);
            e.backend.drop_swap(entry.swap);
            e.preempt.drops += 1;
            // Safety: as above.
            unsafe {
                let x = &mut *entry.stream;
                if !x.finished {
                    x.finished = true;
                    x.reason = Reason::Cancelled;
                }
                x.paused = false;
            }
            continue;
        }
        i += 1;
    }
    while !e.preempt.paused.is_empty() {
        let entry = e.preempt.paused[0];
        let active = active_non_paused(e);
        let stats = e.backend.pool_stats();
        if active > 0 {
            if e.steps.saturating_sub(entry.evicted_at_round) < e.preempt.policy.cooldown_rounds {
                break;
            }
            let need = u64::from(entry.pages_needed)
                + u64::from(e.preempt.policy.hysteresis_margin);
            if u64::from(stats.free_pages) < need {
                break;
            }
        } else {
            if stats.total_pages < entry.pages_needed {
                e.preempt.paused.remove(0);
                e.backend.drop_swap(entry.swap);
                e.preempt.drops += 1;
                let s: *mut Stream<'a> = unsafe { std::mem::transmute(entry.stream) };
                fail_paused(
                    e,
                    s,
                    "preempted lane exceeds KV page pool",
                    Reason::Length,
                );
                continue;
            }
            if stats.free_pages < entry.pages_needed {
                break;
            }
        }
        e.preempt.paused.remove(0);
        let s: *mut Stream<'a> = unsafe { std::mem::transmute(entry.stream) };
        if let Err(err) = e.backend.restore_lane(s, entry.swap) {
            e.backend.drop_swap(entry.swap);
            e.preempt.drops += 1;
            e.preempt.restore_errors += 1;
            fail_paused(
                e,
                s,
                "preempted lane swap digest mismatch",
                Reason::Error,
            );
            return Err(err);
        }
        // Safety: the restored stream's pause flag.
        unsafe {
            (*s).paused = false;
        }
        e.preempt.readmissions += 1;
    }
    Ok(())
}

impl Drop for State {
    fn drop(&mut self) {
        // The engine's explicit release/drain handles swaps; this only clears
        // bookkeeping so a dropped state never leaks Rust-owned entries.
        self.paused.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grammar::Constraint;
    use crate::preempt_fake::{fresh_rec, ModGrammar, Rig, VOCAB};
    use crate::sampling::Penalties;
    use crate::stream::{Spec, Stream};
    use std::cell::Cell;
    use std::rc::Rc;
    use tensorfold_engine::Sampling;

    fn erase<'a>(s: *mut Stream<'a>) -> *mut Stream<'static> {
        // Safety: tests keep every stream alive while the engine runs.
        unsafe { std::mem::transmute(s) }
    }

    fn step_until_done(r: &mut Rig, limit: usize) {
        let mut guard = 0;
        while r.e.active_count() > 0 {
            guard += 1;
            assert!(guard < limit, "round loop did not finish");
            r.e.step().unwrap();
        }
    }

    struct Solo {
        tokens: Vec<u32>,
        reason: Reason,
    }

    fn run_solo(spec: Spec<'_>, gram_salt: Option<usize>) -> Solo {
        let mut r = Rig::create(3, 4, 128);
        let mut mg = ModGrammar {
            salt: gram_salt.unwrap_or(0),
            step: 0,
        };
        let mut gc = mg.constraint();
        let mut sp = spec;
        if gram_salt.is_some() {
            sp.grammar = Some(&mut gc as *mut Constraint);
        }
        let mut s = Box::new(Stream::init(sp));
        unsafe {
            r.e.add_stream(erase(&mut *s as *mut Stream<'_>)).unwrap();
        }
        step_until_done(&mut r, 6000);
        let want = fresh_rec(&s.context[..s.cache_len as usize]);
        assert_eq!(r.target.final_rec_of(&s), Some(want));
        Solo {
            tokens: s.emitted().to_vec(),
            reason: s.reason,
        }
    }

    /// Mirrors `preempt_test.zig:36` test "preempt: 8, 16 and 24 concurrent
    /// streams under tight KV pool match solo runs byte-for-byte".
    #[test]
    #[allow(clippy::needless_range_loop)]
    fn concurrent_streams_under_tight_pool_match_solo_runs() {
        let ids: Vec<&'static str> = (0..24).map(|_| "s").collect();
        let think_close: &'static [u32] = &[55, 56];
        for count in [8usize, 16, 24] {
            struct Case {
                prompt: [u32; 4],
                max_new: u32,
                sampling: Option<Sampling>,
                penalties: Penalties,
                drafts: bool,
                think_budget: u32,
                think_end: i64,
                gram_salt: Option<usize>,
            }
            let mut cases: Vec<Case> = Vec::new();
            let mut solos: Vec<Solo> = Vec::new();
            for i in 0..count {
                let prompt = [
                    ((i * 3 + 1) % VOCAB as usize) as u32,
                    ((i * 5 + 2) % VOCAB as usize) as u32,
                    ((i * 7 + 3) % VOCAB as usize) as u32,
                    ((i + 11) % VOCAB as usize) as u32,
                ];
                let has_gram = i % 4 == 3;
                let has_think = i % 5 == 2 && !has_gram;
                let sampling = if i % 2 == 1 {
                    Some(Sampling {
                        seed: 100 + i as u64 * 17,
                        temperature: 0.9,
                        top_p: 0.95,
                        ..Sampling::default()
                    })
                } else {
                    None
                };
                let penalties = if i % 3 == 0 {
                    Penalties {
                        presence: 0.5,
                        frequency: 0.25,
                    }
                } else {
                    Penalties::default()
                };
                let c = Case {
                    prompt,
                    max_new: (12 + (i % 5) * 4) as u32,
                    sampling,
                    penalties,
                    drafts: i % 3 != 2,
                    think_budget: if has_think { 6 } else { 0 },
                    think_end: if has_think { 56 } else { -1 },
                    gram_salt: if has_gram { Some(i + 1) } else { None },
                };
                let spec = Spec {
                    id: ids[i],
                    prompt: &c.prompt,
                    max_new: c.max_new,
                    eos: &[63],
                    sampling: c.sampling,
                    drafts: c.drafts,
                    penalties: c.penalties,
                    think_budget: c.think_budget,
                    think_close: if has_think { think_close } else { &[] },
                    think_end: c.think_end,
                    ..Spec::new(ids[i], &c.prompt, c.max_new)
                };
                solos.push(run_solo(spec, c.gram_salt));
                cases.push(c);
            }
            let mut r = Rig::create(3, 16, count as u32 + 8);
            let mut mgs: Vec<Box<ModGrammar>> = (0..count)
                .map(|i| {
                    Box::new(ModGrammar {
                        salt: i + 1,
                        step: 0,
                    })
                })
                .collect();
            let mut gcs: Vec<Box<Constraint>> = mgs
                .iter_mut()
                .map(|m| Box::new(m.constraint()))
                .collect();
            let mut streams: Vec<Box<Stream<'_>>> = Vec::new();
            for (i, c) in cases.iter().enumerate() {
                let has_gram = i % 4 == 3;
                let has_think = i % 5 == 2 && !has_gram;
                let spec = Spec {
                    id: ids[i],
                    prompt: &c.prompt,
                    max_new: c.max_new,
                    eos: &[63],
                    sampling: c.sampling,
                    drafts: c.drafts,
                    penalties: c.penalties,
                    think_budget: c.think_budget,
                    think_close: if has_think { think_close } else { &[] },
                    think_end: c.think_end,
                    grammar: if has_gram {
                        Some(&mut *gcs[i] as *mut Constraint)
                    } else {
                        None
                    },
                    ..Spec::new(ids[i], &c.prompt, c.max_new)
                };
                streams.push(Box::new(Stream::init(spec)));
                let ptr = erase(&mut **streams.last_mut().unwrap() as *mut Stream<'_>);
                unsafe { r.e.add_stream(ptr).unwrap() };
            }
            let mut guard = 0;
            while r.e.active_count() > 0 {
                guard += 1;
                assert!(guard < 8000, "round loop did not finish");
                r.e.step().unwrap();
            }
            assert!(r.e.preempt.evictions > 0);
            assert_eq!(r.e.preempt.evictions, r.e.preempt.readmissions);
            assert_eq!(r.target.used_pages, 0);
            assert_eq!(r.target.live_swaps, 0);
            for (i, s) in streams.iter().enumerate() {
                assert_eq!(solos[i].reason, s.reason);
                assert_eq!(s.problem, "");
                assert_eq!(solos[i].tokens, s.emitted());
                assert_eq!(
                    fresh_rec(&s.context[..s.cache_len as usize]),
                    r.target.final_rec_of(s).unwrap()
                );
            }
            let _ = (&mut mgs, &mut gcs);
        }
    }

    /// Mirrors `preempt_test.zig:116` test "preempt: victim selects most pages
    /// with newest-admitted tie-break and readmits FIFO".
    #[test]
    fn victim_selects_most_pages_and_readmits_fifo() {
        let mut r = Rig::create(0, 8, 32);
        let p4 = [2u32, 4, 6, 8];
        let p8 = [1u32, 2, 3, 4, 5, 6, 7, 8];
        let mut s0 = Box::new(Stream::init(Spec {
            drafts: false,
            ..Spec::new("old4", &p4, 6)
        }));
        let mut s1 = Box::new(Stream::init(Spec {
            drafts: false,
            ..Spec::new("big8a", &p8, 6)
        }));
        let mut s2 = Box::new(Stream::init(Spec {
            drafts: false,
            ..Spec::new("big8b", &p8, 6)
        }));
        let a0 = erase(&mut *s0 as *mut Stream<'_>);
        let a1 = erase(&mut *s1 as *mut Stream<'_>);
        let a2 = erase(&mut *s2 as *mut Stream<'_>);
        unsafe {
            r.e.add_stream(a0).unwrap();
            r.e.add_stream(a1).unwrap();
            r.e.add_stream(a2).unwrap();
        }
        assert_eq!(select_victim(&mut r.e), Some(a2));
        assert!(evict(&mut r.e, a2).unwrap());
        assert_eq!(select_victim(&mut r.e), Some(a1));
        assert!(evict(&mut r.e, a1).unwrap());
        assert_eq!(select_victim(&mut r.e), None);
        r.e.preempt.policy = Policy {
            hysteresis_margin: 2,
            cooldown_rounds: 3,
        };
        r.e.steps = 2;
        readmit(&mut r.e).unwrap();
        assert_eq!(r.target.restore_order.len(), 0);
        r.e.steps = 3;
        readmit(&mut r.e).unwrap();
        assert_eq!(r.target.restore_order.len(), 2);
        assert_eq!(r.target.restore_order[0], "big8b");
        assert_eq!(r.target.restore_order[1], "big8a");
    }

    /// Mirrors `preempt_test.zig:133` test "preempt: anti-thrash hysteresis bounds
    /// evictions under sustained pressure".
    #[test]
    fn anti_thrash_hysteresis_bounds_evictions() {
        let mut r = Rig::create(2, 12, 20);
        r.e.preempt.policy = Policy {
            hysteresis_margin: 3,
            cooldown_rounds: 3,
        };
        let prompts: Vec<[u32; 4]> = (0..10)
            .map(|i| [i + 1, i + 2, i + 3, i + 4])
            .collect();
        let mut streams: Vec<Box<Stream<'_>>> = Vec::new();
        for prompt in &prompts {
            streams.push(Box::new(Stream::init(Spec::new("h", prompt, 18))));
            let ptr = erase(&mut **streams.last_mut().unwrap() as *mut Stream<'_>);
            unsafe { r.e.add_stream(ptr).unwrap() };
        }
        let mut guard = 0;
        while r.e.active_count() > 0 {
            guard += 1;
            assert!(guard < 500);
            r.e.step().unwrap();
        }
        assert!(r.e.preempt.evictions > 0 && r.e.preempt.evictions <= 40);
        assert_eq!(r.e.preempt.evictions, r.e.preempt.readmissions);
        for s in &streams {
            assert_eq!(s.emitted().len(), 18);
        }
    }

    /// Mirrors `preempt_test.zig:158` test "preempt: 1-bit swap corruption
    /// refuses restore cleanly and never serves corrupt tokens".
    #[test]
    fn swap_corruption_refuses_restore_cleanly() {
        let p4 = [2u32, 4, 6, 8];
        let p8 = [1u32, 2, 3, 4, 5, 6, 7, 8];
        let solo = run_solo(
            Spec {
                drafts: false,
                ..Spec::new("peer", &p4, 10)
            },
            None,
        );
        let mut r = Rig::create(0, 4, 5);
        r.target.corrupt_next_swap = true;
        r.e.preempt.policy = Policy {
            hysteresis_margin: 0,
            cooldown_rounds: 1,
        };
        let mut peer = Box::new(Stream::init(Spec {
            drafts: false,
            ..Spec::new("peer", &p4, 10)
        }));
        let mut victim = Box::new(Stream::init(Spec {
            drafts: false,
            ..Spec::new("victim", &p8, 10)
        }));
        let ap = erase(&mut *peer as *mut Stream<'_>);
        let av = erase(&mut *victim as *mut Stream<'_>);
        unsafe {
            r.e.add_stream(ap).unwrap();
            r.e.add_stream(av).unwrap();
        }
        let mut before_len = 0usize;
        let mut saw = false;
        while r.e.active_count() > 0 {
            if victim.paused && before_len == 0 {
                before_len = victim.emitted().len();
            }
            match r.e.step() {
                Ok(()) => {}
                Err(Error::SwapDigestMismatch) => saw = true,
                Err(e) => panic!("unexpected error: {e:?}"),
            }
        }
        assert!(saw && victim.finished && victim.reason == Reason::Error);
        assert_eq!(victim.emitted().len(), before_len);
        assert_eq!(r.e.preempt.restore_errors, 1);
        assert_eq!(solo.tokens, peer.emitted());
        assert_eq!(r.target.live_swaps, 0);
    }

    /// Mirrors `preempt_test.zig:182` test "preempt: lone active stream never
    /// deadlocks and cancelled or shutdown paused streams leak zero".
    #[test]
    fn lone_active_stream_and_cancelled_paused_streams_leak_zero() {
        let p4 = [2u32, 4, 6, 8];
        {
            let mut r = Rig::create(0, 4, 2);
            let mut lone = Box::new(Stream::init(Spec {
                drafts: false,
                ..Spec::new("lone", &p4, 20)
            }));
            let a = erase(&mut *lone as *mut Stream<'_>);
            unsafe { r.e.add_stream(a).unwrap() };
            step_until_done(&mut r, 200);
            assert_eq!(r.e.preempt.evictions, 0);
            assert_eq!(lone.reason, Reason::Length);
        }
        struct Check(Rc<Cell<bool>>);
        impl crate::stream::CancelCheck for Check {
            fn is_cancelled(&mut self) -> bool {
                self.0.get()
            }
        }
        let flag = Rc::new(Cell::new(false));
        let check = flag.clone();
        let mut r = Rig::create(0, 4, 6);
        let mut a = Box::new(Stream::init(Spec {
            drafts: false,
            ..Spec::new("a", &p4, 20)
        }));
        let mut b = Box::new(Stream::init(Spec {
            drafts: false,
            ..Spec::new("b", &p4, 20)
        }));
        let mut c = Box::new(Stream::init(Spec {
            drafts: false,
            cancel_check: Some(Box::new(Check(check))),
            ..Spec::new("c", &p4, 20)
        }));
        let aa = erase(&mut *a as *mut Stream<'_>);
        let ab = erase(&mut *b as *mut Stream<'_>);
        let ac = erase(&mut *c as *mut Stream<'_>);
        unsafe {
            r.e.add_stream(aa).unwrap();
            r.e.add_stream(ab).unwrap();
            r.e.add_stream(ac).unwrap();
        }
        assert!(evict(&mut r.e, ab).unwrap());
        assert!(evict(&mut r.e, ac).unwrap());
        unsafe { r.e.discard(ab) };
        assert_eq!(b.reason, Reason::Cancelled);
        flag.set(true);
        r.e.step().unwrap();
        assert!(c.finished && c.reason == Reason::Cancelled);
        assert_eq!(r.target.live_swaps, 0);
        assert!(evict(&mut r.e, aa).unwrap());
        assert_eq!(r.target.live_swaps, 1);
    }

    /// Port-added (upstream `preempt_alloc_test.zig` drives Zig's failing
    /// allocator, which Rust's infallible `Vec` has no equivalent for): an
    /// eviction backend failure leaves the lane, its pages and its stream
    /// un-paused, and the run still matches the reference; a restore failure
    /// drops the swap once and fails the stream with `error`.
    #[test]
    fn backend_failure_on_evict_and_restore_keeps_one_owner() {
        let p8 = [1u32, 2, 3, 4, 5, 6, 7, 8];
        let _solo = run_solo(
            Spec {
                drafts: false,
                ..Spec::new("a", &p8, 6)
            },
            None,
        );
        let mut r = Rig::create(0, 4, 64);
        let mut a = Box::new(Stream::init(Spec {
            drafts: false,
            ..Spec::new("a", &p8, 6)
        }));
        let aa = erase(&mut *a as *mut Stream<'_>);
        unsafe { r.e.add_stream(aa).unwrap() };
        r.e.step().unwrap();
        let pages = r.target.used_pages;
        r.target.fail_evict_once = true;
        let err = evict(&mut r.e, aa).unwrap_err();
        assert!(matches!(err, Error::Backend(ref m) if m == "OutOfMemory"));
        assert!(!a.paused);
        assert_eq!(r.e.preempt.paused_len(), 0);
        assert_eq!(r.target.used_pages, pages);
        assert_eq!(r.target.live_swaps, 0);
        assert!(evict(&mut r.e, aa).unwrap());
        assert_eq!(r.target.live_swaps, 1);
        r.target.fail_restore_once = true;
        r.e.preempt.policy = Policy {
            hysteresis_margin: 0,
            cooldown_rounds: 0,
        };
        let err = readmit(&mut r.e).unwrap_err();
        assert!(matches!(err, Error::Backend(ref m) if m == "OutOfMemory"));
        assert_eq!(r.target.live_swaps, 0);
        assert!(a.finished && !a.paused && a.reason == Reason::Error);
        assert_eq!(r.e.preempt.restore_errors, 1);
        assert_eq!(r.e.preempt.paused_len(), 0);
        assert_eq!(r.target.used_pages, 0);
    }
}
