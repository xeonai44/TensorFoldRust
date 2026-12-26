//! Nemotron Metal's prompt pass, whole or a chunk a call (#3021): today's
//! cuts, the MTP head's rows in each chunk.
//!
//! Port of the host planning/orchestration of `zig/src/families/nemotron/
//! prefill_steps.zig` (95 lines). Upstream drives a `lanes.Stream` and the
//! backend's command-buffer queue directly; the port keeps the same chunk
//! algorithm over an owned [`HostStream`] and a [`PrefillOps`] trait so the
//! cut, absorb, cancel and mark rules are host-testable. Device queues and
//! Metal encoding are gaps.

use std::collections::HashMap;

/// Streams whose prompt passes run a chunk a call (`prefill_step`): each one's
/// next prompt row.
///
/// Upstream: `prefill_steps.zig:8  pub const Steps`.
#[derive(Clone, Debug, Default)]
pub struct Steps {
    pub at: HashMap<usize, usize>,
    pub ids: Option<usize>,
}

/// The host stream fields the pass reads and writes (upstream
/// `lanes.Stream`'s prompt, chunks, fill_at and reuse hook).
#[derive(Clone, Debug, Default)]
pub struct HostStream {
    pub key: usize,
    pub prompt_len: usize,
    pub chunks: Vec<u32>,
    pub fill_at: u32,
    pub cancelled: bool,
    /// Whether a reuse-mark hook is installed.
    pub mark_hook: bool,
    pub reuse_marks: Vec<u32>,
    pub kept_row: Option<u32>,
    pub kept_published: Option<u32>,
    pub prefill_widths: Vec<u32>,
}

impl HostStream {
    pub fn new(key: usize, prompt_len: usize, chunks: Vec<u32>) -> HostStream {
        HostStream {
            key,
            prompt_len,
            chunks,
            ..Default::default()
        }
    }

    /// Upstream `lanes.Stream.keepInterruptedPrefill`: keep a completed
    /// resumable prefix, calling the reuse hook.
    fn keep_interrupted(&mut self, at: usize) {
        if at == 0 || at >= self.prompt_len {
            return;
        }
        if self.mark_hook {
            self.kept_row = Some(at as u32);
            self.kept_published = Some(self.fill_at);
        }
    }
}

/// Upstream's `anyerror` over the pass (`error.Cancelled`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillError {
    Cancelled,
}

impl std::fmt::Display for PrefillError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Cancelled")
    }
}

impl std::error::Error for PrefillError {}

/// The backend/ops surface the pass drives (upstream `prefill_steps_test`'s
/// `Ops` and `prefill_metal.zig`'s Ops).
pub trait PrefillOps {
    fn cap(&self) -> usize;
    fn decision(&self, key: usize) -> Option<usize>;
    fn marks(&self, key: usize) -> Vec<u32>;
    fn open(&mut self, s: &mut HostStream) -> Result<usize, PrefillError>;
    fn grow(&mut self, s: &mut HostStream, to: usize) -> Result<(), PrefillError>;
    fn submit_body(&mut self, s: &mut HostStream, at: usize, rows: usize);
    fn landed(&mut self, s: &mut HostStream, rows: usize) -> Result<(), PrefillError>;
    fn load(&mut self, s: &HostStream);
    fn drain(&mut self, s: &mut HostStream) -> Result<(), PrefillError>;
    fn mark(&mut self, key: usize, at: usize);
    fn finish(&mut self, s: &mut HostStream) -> Result<(), PrefillError>;
    fn end(&mut self, s: &mut HostStream, ok: bool);
    fn steps(&self) -> &Steps;
    fn steps_mut(&mut self) -> &mut Steps;
}

/// A retired stream cannot remain the shared prompt buffer's owner, even if
/// its address is reused; its pass ends.
///
/// Upstream: `prefill_steps.zig:14  pub fn forget`.
pub fn forget(ops: &mut impl PrefillOps, s: &mut HostStream) {
    ops.end(s, false);
    let steps = ops.steps_mut();
    steps.at.remove(&s.key);
    if steps.ids == Some(s.key) {
        steps.ids = None;
    }
}

/// Rows of a chunk from `at` whose next token the prompt holds (`n` tokens):
/// the MTP head absorbs these.
///
/// Upstream: `prefill_steps.zig:24  pub fn absorbed`.
#[must_use]
pub fn absorbed(at: usize, rows: usize, n: usize) -> usize {
    if n == 0 {
        return 0;
    }
    (at + rows).min(n - 1).saturating_sub(at)
}

/// The prompt cuts: requested boundaries, the decision row, TF_KV_SHARE's
/// store marks, and the configured row cap.
///
/// Upstream: `prompt_flight.zig:6  pub fn rows`.
#[must_use]
pub fn cut_rows(
    prompt_len: usize,
    at: usize,
    cap: usize,
    chunks: &[u32],
    decision: Option<usize>,
    marks: &[u32],
    next: &mut usize,
) -> usize {
    while *next < chunks.len() && chunks[*next] as usize <= at {
        *next += 1;
    }
    let mut end = if *next < chunks.len() {
        (chunks[*next] as usize).min(prompt_len)
    } else {
        prompt_len
    };
    if let Some(d) = decision {
        if d >= at && d + 1 < end {
            end = d + 1;
        }
    }
    for &m in marks {
        let m = m as usize;
        if m > at {
            end = end.min(m);
        }
    }
    cap.min(end.saturating_sub(at))
}

/// One chunk from `at` at today's cut, submitted on `ops`; the row after it.
///
/// Upstream: `prefill_steps.zig:29  pub fn chunk`.
///
/// # Errors
/// [`PrefillError::Cancelled`] when the stream is cancelled before submit.
pub fn chunk(
    ops: &mut impl PrefillOps,
    s: &mut HostStream,
    at: usize,
    next: &mut usize,
) -> Result<usize, PrefillError> {
    let marks = ops.marks(s.key);
    let rows = cut_rows(
        s.prompt_len,
        at,
        ops.cap(),
        &s.chunks,
        ops.decision(s.key),
        &marks,
        next,
    );
    if s.cancelled {
        return Err(PrefillError::Cancelled);
    }
    ops.grow(s, at + rows)?;
    ops.submit_body(s, at, rows);
    ops.landed(s, rows)?;
    let end = at + rows;
    s.fill_at = at as u32; // landed tokens only: the newest chunk is still queued
    if s.mark_hook && s.reuse_marks.contains(&(end as u32)) {
        s.kept_row = Some(end as u32);
        s.kept_published = Some(s.fill_at);
    }
    ops.mark(s.key, end);
    Ok(end)
}

/// The whole pass (the vtable's `prefill`), as before: one chunk queued while
/// the next is encoded.
///
/// Upstream: `prefill_steps.zig:48  pub fn whole`.
///
/// # Errors
/// [`PrefillError::Cancelled`] after retaining the completed prefix.
pub fn whole(ops: &mut impl PrefillOps, s: &mut HostStream) -> Result<(), PrefillError> {
    let mut at = ops.open(s)?;
    let mut next = 0usize;
    while at < s.prompt_len {
        match chunk(ops, s, at, &mut next) {
            Ok(e) => at = e,
            Err(e) => {
                ops.end(s, false);
                if e == PrefillError::Cancelled {
                    retain(ops, s, at)?;
                }
                return Err(e);
            }
        }
    }
    ops.finish(s)
}

/// One chunk a call (prefill_step) at the whole pass's cuts; true once the
/// prompt's last chunk is submitted.
///
/// Upstream: `prefill_steps.zig:60  pub fn step`.
///
/// # Errors
/// [`PrefillError::Cancelled`] cancels/retains the in-progress pass.
pub fn step(ops: &mut impl PrefillOps, s: &mut HostStream) -> Result<bool, PrefillError> {
    let key = s.key;
    let at = match ops.steps().at.get(&key).copied() {
        Some(a) => a,
        None => match ops.open(s) {
            Ok(a) => {
                ops.steps_mut().at.insert(key, a);
                a
            }
            Err(e) => {
                ops.end(s, false);
                return Err(e);
            }
        },
    };
    // Another prompt's ids may replace the shared buffer only after all its
    // readers have landed.
    if ops.steps().ids != Some(key) {
        ops.drain(s)?;
        ops.load(s);
    }
    let mut next = 0usize;
    let end = match chunk(ops, s, at, &mut next) {
        Ok(e) => e,
        Err(e) => {
            if e == PrefillError::Cancelled {
                cancel(ops, s)?;
            }
            ops.steps_mut().at.remove(&key);
            ops.end(s, false);
            return Err(e);
        }
    };
    if end < s.prompt_len {
        ops.steps_mut().at.insert(key, end);
        return Ok(false);
    }
    ops.steps_mut().at.remove(&key);
    ops.finish(s)?;
    Ok(true)
}

/// The host cancels between chunks: once the queue lands, the state at the
/// pass's last chunk end is kept.
///
/// Upstream: `prefill_steps.zig:85  pub fn cancel`.
///
/// # Errors
/// The queue drain's failure, if any.
pub fn cancel(ops: &mut impl PrefillOps, s: &mut HostStream) -> Result<(), PrefillError> {
    let Some(at) = ops.steps().at.get(&s.key).copied() else {
        return Ok(());
    };
    retain(ops, s, at)
}

fn retain(
    ops: &mut impl PrefillOps,
    s: &mut HostStream,
    at: usize,
) -> Result<(), PrefillError> {
    ops.drain(s)?;
    ops.end(s, false); // adopted pages the lane never took go back, the marks are freed
    s.fill_at = at as u32;
    s.keep_interrupted(at);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Debug, PartialEq, Eq)]
    enum Event {
        Chunk { id: usize, at: usize, rows: usize },
        Load(usize),
        Mark(usize),
    }

    #[derive(Default)]
    struct TestStore {
        marks: Vec<u32>,
        adopted: usize,
        held: usize,
        open: bool,
        ends: usize,
        ok: Option<bool>,
    }

    struct TestOps {
        log: Vec<Event>,
        steps: Steps,
        queue: Vec<usize>,
        drains: usize,
        cap_rows: usize,
        decide: Option<usize>,
        head: Option<Vec<[usize; 2]>>,
        loads_on_empty: bool,
        usage_enabled: bool,
        store: Option<TestStore>,
        finish_ok: Option<bool>,
    }

    impl Default for TestOps {
        fn default() -> TestOps {
            TestOps {
                log: Vec::new(),
                steps: Steps::default(),
                queue: Vec::new(),
                drains: 0,
                cap_rows: 8,
                decide: None,
                head: None,
                loads_on_empty: true,
                usage_enabled: false,
                store: None,
                finish_ok: None,
            }
        }
    }

    impl TestOps {
        fn land(&mut self, s: &mut HostStream) {
            if !self.queue.is_empty() {
                let rows = self.queue.remove(0);
                s.prefill_widths.push(rows as u32);
            }
        }

        fn drain_queue(&mut self, s: &mut HostStream) {
            self.drains += 1;
            while !self.queue.is_empty() {
                self.land(s);
            }
        }
    }

    impl PrefillOps for TestOps {
        fn cap(&self) -> usize {
            self.cap_rows
        }
        fn decision(&self, _key: usize) -> Option<usize> {
            self.decide
        }
        fn marks(&self, _key: usize) -> Vec<u32> {
            match &self.store {
                Some(x) if x.open => x.marks.clone(),
                _ => Vec::new(),
            }
        }
        fn open(&mut self, s: &mut HostStream) -> Result<usize, PrefillError> {
            if s.cancelled {
                return Err(PrefillError::Cancelled);
            }
            self.drain_queue(s);
            self.load(s);
            if let Some(x) = &mut self.store {
                x.open = true;
                x.held = x.adopted;
            }
            Ok(0)
        }
        fn grow(&mut self, _s: &mut HostStream, _to: usize) -> Result<(), PrefillError> {
            Ok(())
        }
        fn submit_body(&mut self, s: &mut HostStream, at: usize, rows: usize) {
            self.log.push(Event::Chunk {
                id: s.key,
                at,
                rows,
            });
            if let Some(h) = &mut self.head {
                h.push([at, at + absorbed(at, rows, s.prompt_len)]);
            }
            self.queue.push(rows);
            while self.queue.len() > 1 {
                self.land(s);
            }
        }
        fn landed(&mut self, s: &mut HostStream, _rows: usize) -> Result<(), PrefillError> {
            if self.usage_enabled {
                self.drain_queue(s);
            }
            Ok(())
        }
        fn load(&mut self, s: &HostStream) {
            if !self.queue.is_empty() {
                self.loads_on_empty = false;
            }
            self.steps.ids = Some(s.key);
            self.log.push(Event::Load(s.key));
        }
        fn drain(&mut self, s: &mut HostStream) -> Result<(), PrefillError> {
            self.drain_queue(s);
            Ok(())
        }
        fn mark(&mut self, _key: usize, at: usize) {
            if let Some(x) = &self.store {
                if x.open && x.marks.contains(&(at as u32)) {
                    self.log.push(Event::Mark(at));
                }
            }
        }
        fn finish(&mut self, s: &mut HostStream) -> Result<(), PrefillError> {
            self.end(s, true);
            Ok(())
        }
        fn end(&mut self, _s: &mut HostStream, ok: bool) {
            if let Some(x) = &mut self.store {
                if !x.open {
                    return;
                }
                x.open = false;
                x.held = 0;
                x.ends += 1;
                x.ok = Some(ok);
            }
            if let Some(ok) = self.finish_ok {
                self.finish_ok = Some(ok);
            }
        }
        fn steps(&self) -> &Steps {
            &self.steps
        }
        fn steps_mut(&mut self) -> &mut Steps {
            &mut self.steps
        }
    }

    fn chunks_of(log: &[Event]) -> Vec<[usize; 2]> {
        log.iter()
            .filter_map(|e| match e {
                Event::Chunk { at, rows, .. } => Some([*at, *rows]),
                _ => None,
            })
            .collect()
    }

    const WANT: [[usize; 2]; 6] = [
        [0, 3],
        [3, 8],
        [11, 2],
        [13, 7],
        [20, 8],
        [28, 1],
    ];

    /// Mirrors prefill_steps_test.zig:134: one call submits one chunk at
    /// today's cut, and the calls' chunks are the whole pass's.
    #[test]
    fn one_call_submits_one_chunk_at_todays_cut_and_the_calls_chunks_are_the_whole_passs() {
        for stepped in [false, true] {
            let mut s = HostStream::new(1, 29, vec![3, 20]);
            let mut ops = TestOps {
                decide: Some(12),
                ..Default::default()
            };
            if stepped {
                for (i, w) in WANT.iter().enumerate() {
                    let before = ops.log.len();
                    assert_eq!(i + 1 == WANT.len(), step(&mut ops, &mut s).unwrap());
                    let got = chunks_of(&ops.log[before..]);
                    assert_eq!(vec![*w], got);
                    assert_eq!(w[0] as u32, s.fill_at);
                }
                assert!(ops.loads_on_empty);
                assert_eq!(0, ops.steps.at.len());
            } else {
                whole(&mut ops, &mut s).unwrap();
            }
            assert_eq!(WANT.to_vec(), chunks_of(&ops.log));
            ops.drain_queue(&mut s);
            assert_eq!(vec![3, 8, 2, 7, 8, 1], s.prefill_widths);
        }
    }

    /// Mirrors prefill_steps_test.zig:167: folded-default cold multi-chunk
    /// usage submits without observation drains.
    #[test]
    fn folded_default_cold_multi_chunk_usage_submits_without_observation_drains() {
        // folded default: backendEnabled(true, true, false) is false; the
        // legacy observation pass drains on landed
        let mut s = HostStream::new(2, 29, Vec::new());
        let mut ops = TestOps::default();
        assert!(!step(&mut ops, &mut s).unwrap());
        let opened = ops.drains;
        let mut chunks = 1;
        while !step(&mut ops, &mut s).unwrap() {
            chunks += 1;
        }
        assert!(chunks > 2);
        assert_eq!(opened, ops.drains);
        assert_eq!(0, ops.steps.at.len());
        let mut legacy_s = HostStream::new(3, 29, Vec::new());
        let mut legacy = TestOps {
            usage_enabled: true,
            ..Default::default()
        };
        assert!(!step(&mut legacy, &mut legacy_s).unwrap());
        let legacy_opened = legacy.drains;
        assert!(!step(&mut legacy, &mut legacy_s).unwrap());
        assert!(legacy.drains > legacy_opened);
    }

    /// Mirrors prefill_steps_test.zig:203: the MTP head absorbs every prompt
    /// row but the last, once, chunk by chunk.
    #[test]
    fn the_mtp_head_absorbs_every_prompt_row_but_the_last_once_chunk_by_chunk() {
        let mut s = HostStream::new(4, 29, vec![3, 20]);
        let mut ops = TestOps {
            decide: Some(12),
            head: Some(Vec::new()),
            ..Default::default()
        };
        while !step(&mut ops, &mut s).unwrap() {}
        let head = ops.head.unwrap();
        let mut at = 0usize;
        for h in &head {
            assert_eq!(at, h[0]);
            at = h[1];
        }
        assert_eq!(28, at);
        assert_eq!(WANT.len(), head.len());
    }

    /// Mirrors prefill_steps_test.zig:238: a cancel between chunks lands the
    /// queue and keeps the state at the last chunk's end.
    #[test]
    fn a_cancel_between_chunks_lands_the_queue_and_keeps_the_last_chunks_end() {
        let mut s = HostStream::new(5, 29, vec![3, 20]);
        s.mark_hook = true;
        let mut ops = TestOps {
            decide: Some(12),
            ..Default::default()
        };
        assert!(!step(&mut ops, &mut s).unwrap());
        assert!(!step(&mut ops, &mut s).unwrap());
        assert_eq!(1, ops.queue.len());
        cancel(&mut ops, &mut s).unwrap();
        assert_eq!(0, ops.queue.len());
        assert_eq!(Some(11), s.kept_row);
        assert_eq!(Some(11), s.kept_published);
        assert_eq!(11, s.fill_at);
    }

    /// Mirrors prefill_steps_test.zig:260: consecutive chunks retain the
    /// prompt ids and one queued chunk.
    #[test]
    fn consecutive_chunks_retain_the_prompt_ids_and_one_queued_chunk() {
        let mut s = HostStream::new(6, 29, Vec::new());
        let mut ops = TestOps::default();
        assert!(!step(&mut ops, &mut s).unwrap());
        let drains = ops.drains;
        for _ in 0..2 {
            assert!(!step(&mut ops, &mut s).unwrap());
            assert_eq!(drains, ops.drains);
            assert_eq!(1, ops.queue.len());
        }
        let loads = ops
            .log
            .iter()
            .filter(|e| matches!(e, Event::Load(_)))
            .count();
        assert_eq!(1, loads);
        assert_eq!(vec![8, 8], s.prefill_widths);
        assert!(ops.loads_on_empty);
    }

    /// Mirrors prefill_steps_test.zig:288: changing the prompt owner drains
    /// before each id reload.
    #[test]
    fn changing_the_prompt_owner_drains_before_each_id_reload() {
        let mut a = HostStream::new(1, 29, Vec::new());
        let mut b = HostStream::new(2, 29, Vec::new());
        let mut ops = TestOps::default();
        assert!(!step(&mut ops, &mut a).unwrap());
        assert!(!step(&mut ops, &mut a).unwrap());
        assert!(!step(&mut ops, &mut b).unwrap());
        assert!(!step(&mut ops, &mut a).unwrap());
        let loaded: Vec<usize> = ops
            .log
            .iter()
            .filter_map(|e| match e {
                Event::Load(k) => Some(*k),
                _ => None,
            })
            .collect();
        assert_eq!(vec![1, 2, 1], loaded);
        assert_eq!(3, ops.drains);
        assert!(ops.loads_on_empty);
    }

    /// Mirrors prefill_steps_test.zig:313: cancellation inside a step
    /// publishes and keeps its landed tail.
    #[test]
    fn cancellation_inside_a_step_publishes_and_keeps_its_landed_tail() {
        let mut s = HostStream::new(3, 29, Vec::new());
        s.mark_hook = true;
        let mut ops = TestOps::default();
        for _ in 0..2 {
            assert!(!step(&mut ops, &mut s).unwrap());
        }
        s.cancelled = true;
        assert_eq!(Err(PrefillError::Cancelled), step(&mut ops, &mut s));
        assert_eq!(Some(16), s.kept_published);
        assert_eq!(16, s.fill_at);
        assert_eq!(0, ops.queue.len());
        assert_eq!(0, ops.steps.at.len());
        forget(&mut ops, &mut s);
        assert_eq!(None, ops.steps.ids);
    }

    /// Mirrors prefill_steps_test.zig:343: a stepped pass ends a chunk at each
    /// store mark and gives adopted pages back on cancel.
    #[test]
    fn a_stepped_pass_ends_a_chunk_at_each_store_mark_and_returns_adopted_pages_on_cancel() {
        let mut s = HostStream::new(4, 29, vec![3, 20]);
        let mut ops = TestOps {
            decide: Some(12),
            store: Some(TestStore {
                marks: vec![24, 16],
                adopted: 2,
                ..Default::default()
            }),
            ..Default::default()
        };
        while !step(&mut ops, &mut s).unwrap() {}
        assert_eq!(
            vec![
                [0, 3],
                [3, 8],
                [11, 2],
                [13, 3],
                [16, 4],
                [20, 4],
                [24, 5]
            ],
            chunks_of(&ops.log)
        );
        let marked: Vec<usize> = ops
            .log
            .iter()
            .filter_map(|e| match e {
                Event::Mark(m) => Some(*m),
                _ => None,
            })
            .collect();
        assert_eq!(vec![16, 24], marked);
        assert_eq!(Some(true), ops.store.as_ref().unwrap().ok);
        assert_eq!(1, ops.store.as_ref().unwrap().ends);
        let mut c = HostStream::new(5, 29, vec![3, 20]);
        ops.store = Some(TestStore {
            marks: vec![24, 16],
            adopted: 2,
            ..Default::default()
        });
        for _ in 0..2 {
            assert!(!step(&mut ops, &mut c).unwrap());
        }
        assert_eq!(2, ops.store.as_ref().unwrap().held);
        cancel(&mut ops, &mut c).unwrap();
        assert_eq!(0, ops.store.as_ref().unwrap().held);
        assert_eq!(Some(false), ops.store.as_ref().unwrap().ok);
        forget(&mut ops, &mut c);
        assert_eq!(1, ops.store.as_ref().unwrap().ends);
    }

    /// Mirrors prefill_steps_test.zig:379: Bolt's 16-row chunks with the
    /// store's marks on the 256-row grid cut as a cold pass.
    #[test]
    fn bolts_16_row_chunks_with_store_marks_on_the_256_row_grid_cut_as_a_cold_pass() {
        let mut cold = TestOps {
            cap_rows: 16,
            ..Default::default()
        };
        let mut a = HostStream::new(1, 600, Vec::new());
        while !step(&mut cold, &mut a).unwrap() {}
        let want = chunks_of(&cold.log);
        for c in &want {
            assert!(c[1] <= 16);
        }
        let mut ops = TestOps {
            cap_rows: 16,
            store: Some(TestStore {
                marks: vec![256, 512],
                ..Default::default()
            }),
            ..Default::default()
        };
        let mut s = HostStream::new(2, 600, Vec::new());
        while !step(&mut ops, &mut s).unwrap() {}
        assert_eq!(want, chunks_of(&ops.log));
        let marked: Vec<usize> = ops
            .log
            .iter()
            .filter_map(|e| match e {
                Event::Mark(m) => Some(*m),
                _ => None,
            })
            .collect();
        assert_eq!(vec![256, 512], marked);
    }

    /// Mirrors prefill_steps_test.zig:415: a shifted schedule's store marks are
    /// its own seams, so the share pass cuts as cold.
    #[test]
    fn a_shifted_schedules_store_marks_are_its_own_seams() {
        fn cuts(store: Option<TestStore>) -> Vec<[usize; 2]> {
            let mut ops = TestOps {
                cap_rows: 2048,
                store,
                ..Default::default()
            };
            let mut s = HostStream::new(1, 5000, vec![100, 2148, 4196]);
            while !step(&mut ops, &mut s).unwrap() {}
            chunks_of(&ops.log)
        }
        let cold = cuts(None);
        let own = cuts(Some(TestStore::default()));
        assert_eq!(cold, own);
        // control: a grid that ends chunks at 2048 and 4096 differs
        let grid = cuts(Some(TestStore {
            marks: vec![2048, 4096],
            ..Default::default()
        }));
        assert_ne!(cold, grid);
    }

    /// Mirrors prefill_steps_test.zig:535: a whole-pass cancellation keeps its
    /// completed chunks before release (adapted: cancel on the third check,
    /// retaining the 16-row cut upstream pins).
    #[test]
    fn a_whole_pass_cancellation_keeps_its_completed_chunks_before_release() {
        let mut s = HostStream::new(7, 29, Vec::new());
        s.mark_hook = true;
        let mut ops = TestOps::default();
        // cancel at the third chunk (at = 16), as upstream's retained row pins
        let mut at = 0usize;
        let mut checks = 0usize;
        let mut next = 0usize;
        while at < s.prompt_len {
            checks += 1;
            if checks == 3 {
                s.cancelled = true;
            }
            match chunk(&mut ops, &mut s, at, &mut next) {
                Ok(e) => {
                    at = e;
                }
                Err(e) => {
                    ops.end(&mut s, false);
                    assert_eq!(PrefillError::Cancelled, e);
                    retain(&mut ops, &mut s, at).unwrap();
                    break;
                }
            }
        }
        assert_eq!(Some(16), s.kept_published);
        assert_eq!(16, s.fill_at);
        assert_eq!(0, ops.queue.len());
    }
}
