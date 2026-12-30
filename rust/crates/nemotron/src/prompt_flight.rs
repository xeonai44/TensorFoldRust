//! Nemotron's existing pipelined completion boundary; a prompt observation
//! lives until its flight lands.
//!
//! Port of `zig/src/families/nemotron/prompt_flight.zig` (48 lines): the
//! prompt cuts (`rows`, reusing [`crate::prefill_steps::cut_rows`]), the
//! one-chunk-lookahead `submit`, the shared real/recording `land` path and
//! `forget` for a failed drain. Upstream's `anytype` backend with inline
//! fields becomes the [`FlightHost`] trait; its command buffer methods become
//! [`CommandBuffer`]; a stream pointer in an observation is the stream's key
//! ([`Prompt::stream`]) and completion records widths through the host, as
//! `lanes.prefill_widths.completed` does upstream.

use crate::prefill_steps::cut_rows;

/// A prompt observation: the stream it belongs to and its chunk's rows.
///
/// Upstream: `prompt_flight.zig:4  pub const Prompt`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Prompt {
    /// The stream's key (upstream: `*lanes.Stream`).
    pub stream: usize,
    pub rows: usize,
}

/// The prompt cuts: requested boundaries, the decision row, TF_KV_SHARE's
/// store marks, and the configured row cap.
///
/// Upstream: `prompt_flight.zig:6  pub inline fn rows`.
#[must_use]
pub fn rows(
    prompt_len: usize,
    chunks: &[u32],
    at: usize,
    cap: usize,
    decision: Option<usize>,
    marks: &[u32],
    next: &mut usize,
) -> usize {
    cut_rows(prompt_len, at, cap, chunks, decision, marks, next)
}

/// The kinds of flight a backend queues (upstream `enum(u2)` whose backing
/// integer indexes the timing table).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Prefill = 0,
    Step = 1,
    Verify = 2,
    Draft = 3,
}

impl Kind {
    /// Its index in the timing table (`@backingInt(f.kind)` upstream).
    #[must_use]
    pub fn index(self) -> usize {
        self as usize
    }
}

/// What a flight's command buffer reports (upstream's recording and real Metal
/// command buffers share these four calls).
pub trait CommandBuffer {
    fn wait(&mut self);
    fn release(&mut self);
    fn failure(&self) -> Option<String>;
    fn gpu_seconds(&self) -> f64;
}

/// A queued flight.
///
/// Upstream: the backend's `Flight` record (`end`, `cb`, `kind`, `prompt`).
pub struct Flight<B> {
    pub end: u64,
    pub cb: B,
    pub kind: Kind,
    pub prompt: Option<Prompt>,
}

/// Per-kind timing sums (upstream `timing.ms` and `timing.count`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Timing {
    pub ms: [f64; 4],
    pub count: [usize; 4],
}

/// The delivery/submit refusals (`error.SubmitFailed`, `error.GpuFailed`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlightError {
    SubmitFailed,
    GpuFailed,
}

impl std::fmt::Display for FlightError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FlightError::SubmitFailed => f.write_str("SubmitFailed"),
            FlightError::GpuFailed => f.write_str("GpuFailed"),
        }
    }
}

impl std::error::Error for FlightError {}

/// The backend fields `submit`, `land` and `forget` read (upstream's `anytype`
/// backend with `next`, `flights`, `landed`, `last_ms`, `gpu_ms` and `timing`).
pub trait FlightHost {
    type Buffer: CommandBuffer;

    /// The handle the next submission's completion is keyed by (`b.next`).
    fn next(&mut self) -> u64;

    /// Queue a flight on the backend; on failure nothing is appended.
    fn submit_raw(&mut self, kind: Kind, end: u64, rows: usize) -> Result<(), FlightError>;

    fn flights(&self) -> &[Flight<Self::Buffer>];
    fn flights_mut(&mut self) -> &mut Vec<Flight<Self::Buffer>>;
    fn landed_mut(&mut self) -> &mut u64;
    fn last_ms_mut(&mut self) -> &mut f64;
    fn gpu_ms_mut(&mut self) -> &mut f64;
    fn timing_mut(&mut self) -> &mut Timing;

    /// `lanes.prefill_widths.completed`: record a landed prompt chunk.
    fn completed(&mut self, prompt: &Prompt);
}

/// Keep the existing one-chunk lookahead. Submission is not completion.
///
/// Upstream: `prompt_flight.zig:19  pub inline fn submit`.
///
/// # Errors
/// The backend's submission or landing failure.
pub fn submit<H: FlightHost>(b: &mut H, stream: usize, rows: usize) -> Result<(), FlightError> {
    let end = b.next();
    b.submit_raw(Kind::Prefill, end, rows)?;
    let last = b
        .flights_mut()
        .last_mut()
        .expect("a successful submit appended a flight");
    last.prompt = Some(Prompt { stream, rows });
    while b.flights().len() > 1 {
        land(b)?;
    }
    Ok(())
}

/// The real backend and recording command buffers use precisely the same wait,
/// error and timing path.
///
/// Upstream: `prompt_flight.zig:27  pub inline fn land`.
///
/// # Errors
/// [`FlightError::GpuFailed`] when the landed command buffer reports failure.
pub fn land<H: FlightHost>(b: &mut H) -> Result<(), FlightError> {
    let f = b.flights_mut().remove(0);
    let Flight {
        end,
        mut cb,
        kind,
        prompt,
    } = f;
    cb.wait();
    if let Some(text) = cb.failure() {
        cb.release();
        eprintln!("command buffer failed: {text}");
        return Err(FlightError::GpuFailed);
    }
    let ms = cb.gpu_seconds() * 1e3;
    {
        let landed = b.landed_mut();
        *landed = (*landed).max(end);
    }
    *b.last_ms_mut() = ms;
    *b.gpu_ms_mut() += ms;
    {
        let timing = b.timing_mut();
        timing.ms[kind.index()] += ms;
        timing.count[kind.index()] += 1;
    }
    if let Some(p) = prompt {
        b.completed(&p);
    }
    cb.release();
    Ok(())
}

/// An existing failed drain may leave flights queued after release; none may
/// keep the freed request pointer.
///
/// Upstream: `prompt_flight.zig:43  pub inline fn forget`.
pub fn forget<H: FlightHost>(b: &mut H, stream: usize) {
    for f in b.flights_mut() {
        if let Some(p) = f.prompt
            && p.stream == stream
        {
            f.prompt = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::rc::Rc;

    #[derive(Default)]
    struct State {
        waits: usize,
        releases: usize,
    }

    struct RecBuffer {
        state: Rc<RefCell<State>>,
    }

    impl CommandBuffer for RecBuffer {
        fn wait(&mut self) {
            self.state.borrow_mut().waits += 1;
        }
        fn release(&mut self) {
            self.state.borrow_mut().releases += 1;
        }
        fn failure(&self) -> Option<String> {
            None
        }
        fn gpu_seconds(&self) -> f64 {
            0.002
        }
    }

    struct TestStream {
        key: usize,
        prompt_len: usize,
        chunks: Vec<u32>,
    }

    impl TestStream {
        fn new(key: usize, prompt_len: usize, chunks: Vec<u32>) -> TestStream {
            TestStream {
                key,
                prompt_len,
                chunks,
            }
        }
    }

    struct Fake {
        next: u64,
        landed: u64,
        last_ms: f64,
        gpu_ms: f64,
        timing: Timing,
        states: Vec<Rc<RefCell<State>>>,
        widths: HashMap<usize, Vec<u32>>,
        submitted: usize,
        flights: Vec<Flight<RecBuffer>>,
        fail_submit: bool,
    }

    impl Default for Fake {
        fn default() -> Fake {
            Fake {
                next: 1,
                landed: 0,
                last_ms: 0.0,
                gpu_ms: 0.0,
                timing: Timing::default(),
                states: (0..32)
                    .map(|_| Rc::new(RefCell::new(State::default())))
                    .collect(),
                widths: HashMap::new(),
                submitted: 0,
                flights: Vec::new(),
                fail_submit: false,
            }
        }
    }

    impl Fake {
        fn submit(&mut self, kind: Kind, end: u64, rows: usize) -> Result<(), FlightError> {
            self.submit_raw(kind, end, rows)
        }

        fn land(&mut self) -> Result<(), FlightError> {
            land(self)
        }

        fn drain(&mut self) -> Result<(), FlightError> {
            while !self.flights.is_empty() {
                self.land()?;
            }
            Ok(())
        }

        fn widths(&self, key: usize) -> &[u32] {
            self.widths.get(&key).map_or(&[], Vec::as_slice)
        }
    }

    impl FlightHost for Fake {
        type Buffer = RecBuffer;

        fn next(&mut self) -> u64 {
            self.next
        }

        fn submit_raw(&mut self, kind: Kind, end: u64, _rows: usize) -> Result<(), FlightError> {
            if self.fail_submit {
                return Err(FlightError::SubmitFailed);
            }
            let state = self.states[self.submitted].clone();
            self.flights.push(Flight {
                end,
                cb: RecBuffer { state },
                kind,
                prompt: None,
            });
            self.submitted += 1;
            Ok(())
        }

        fn flights(&self) -> &[Flight<RecBuffer>] {
            &self.flights
        }

        fn flights_mut(&mut self) -> &mut Vec<Flight<RecBuffer>> {
            &mut self.flights
        }

        fn landed_mut(&mut self) -> &mut u64 {
            &mut self.landed
        }

        fn last_ms_mut(&mut self) -> &mut f64 {
            &mut self.last_ms
        }

        fn gpu_ms_mut(&mut self) -> &mut f64 {
            &mut self.gpu_ms
        }

        fn timing_mut(&mut self) -> &mut Timing {
            &mut self.timing
        }

        fn completed(&mut self, prompt: &Prompt) {
            self.widths
                .entry(prompt.stream)
                .or_default()
                .push(prompt.rows as u32);
        }
    }

    fn fill(
        f: &mut Fake,
        s: &TestStream,
        cap: usize,
        decision: Option<usize>,
    ) -> Result<(), FlightError> {
        fill_at(f, s, cap, decision, &[])
    }

    fn fill_at(
        f: &mut Fake,
        s: &TestStream,
        cap: usize,
        decision: Option<usize>,
        marks: &[u32],
    ) -> Result<(), FlightError> {
        let mut at = 0usize;
        let mut next = 0usize;
        while at < s.prompt_len {
            let n = rows(s.prompt_len, &s.chunks, at, cap, decision, marks, &mut next);
            submit(f, s.key, n)?;
            at += n;
        }
        Ok(())
    }

    /// Mirrors `prompt_flight_test.zig:66  test "Nemotron prefill widths: actual requested cuts, decision row and cap land in order with one chunk ahead"`.
    #[test]
    fn actual_requested_cuts_decision_row_and_cap_land_in_order_with_one_chunk_ahead() {
        let s = TestStream::new(1, 29, vec![3, 20]);
        let mut f = Fake::default();
        fill(&mut f, &s, 8, Some(12)).unwrap();
        assert_eq!(f.widths(s.key), &[3, 8, 2, 7, 8]);
        assert_eq!(f.flights.len(), 1);
        assert_eq!(f.states[5].borrow().waits, 0);
        f.drain().unwrap();
        assert_eq!(f.widths(s.key), &[3, 8, 2, 7, 8, 1]);
        for cb in &f.states[0..6] {
            assert_eq!(cb.borrow().waits, 1);
            assert_eq!(cb.borrow().releases, 1);
        }
        assert_eq!(f.timing.count[0], 6);
        assert_eq!(f.gpu_ms, 12.0);
    }

    /// Mirrors `prompt_flight_test.zig:86  test "Nemotron prefill widths: a chunk ends at every TF_KV_SHARE store mark, in any order, beside the other cuts"`.
    #[test]
    fn a_chunk_ends_at_every_tf_kv_share_store_mark_in_any_order_beside_the_other_cuts() {
        let s = TestStream::new(2, 29, vec![3, 20]);
        let mut f = Fake::default();
        fill_at(&mut f, &s, 8, Some(12), &[24, 16, 29, 40]).unwrap();
        f.drain().unwrap();
        assert_eq!(f.widths(s.key), &[3, 8, 2, 3, 4, 4, 5]);
        let mut ends = [0u32; 8];
        let mut end = 0u32;
        for (&w, slot) in f.widths(s.key).iter().zip(ends.iter_mut()) {
            end += w;
            *slot = end;
        }
        for m in [16u32, 24, 29] {
            assert!(ends[..f.widths(s.key).len()].contains(&m));
        }
    }

    /// Mirrors `prompt_flight_test.zig:104  test "Nemotron prefill widths: one pass waits once; verify and draft buffers never count as prompt passes"`.
    #[test]
    fn one_pass_waits_once_verify_and_draft_buffers_never_count_as_prompt_passes() {
        let s = TestStream::new(3, 7, Vec::new());
        let mut f = Fake::default();
        fill(&mut f, &s, 2048, None).unwrap();
        assert!(f.widths(s.key).is_empty());
        f.submit(Kind::Verify, 9, 0).unwrap();
        f.submit(Kind::Draft, 10, 0).unwrap();
        f.drain().unwrap();
        assert_eq!(f.widths(s.key), &[7]);
        assert_eq!(f.timing.count, [1, 0, 1, 1]);
        assert_eq!(f.landed, 10);
        for cb in &f.states[0..3] {
            assert_eq!(cb.borrow().waits, 1);
        }
    }

    /// Mirrors `prompt_flight_test.zig:120  test "Nemotron prefill widths: interleaved flights retain their request owner and failed submission appends nothing"`.
    #[test]
    fn interleaved_flights_retain_their_request_owner_and_failed_submission_appends_nothing() {
        let first = TestStream::new(1, 3, Vec::new());
        let second = TestStream::new(2, 2, Vec::new());
        let mut f = Fake::default();
        submit(&mut f, first.key, 3).unwrap();
        submit(&mut f, second.key, 2).unwrap();
        assert_eq!(f.widths(first.key), &[3]);
        assert!(f.widths(second.key).is_empty());
        f.fail_submit = true;
        assert_eq!(
            submit(&mut f, second.key, 1),
            Err(FlightError::SubmitFailed)
        );
        assert_eq!(f.flights.len(), 1);
        f.drain().unwrap();
        assert_eq!(f.widths(first.key), &[3]);
        assert_eq!(f.widths(second.key), &[2]);
    }

    /// Mirrors `prompt_flight_test.zig:139  test "Nemotron prefill widths: failed release drain forgets only its owner before the stream can be freed"`.
    #[test]
    fn failed_release_drain_forgets_only_its_owner_before_the_stream_can_be_freed() {
        let first = TestStream::new(1, 3, Vec::new());
        let second = TestStream::new(2, 2, Vec::new());
        let mut f = Fake::default();
        f.submit(Kind::Prefill, 1, 0).unwrap();
        f.flights[0].prompt = Some(Prompt {
            stream: first.key,
            rows: 3,
        });
        f.submit(Kind::Prefill, 2, 0).unwrap();
        f.flights[1].prompt = Some(Prompt {
            stream: second.key,
            rows: 2,
        });
        forget(&mut f, first.key);
        assert!(f.flights[0].prompt.is_none());
        assert_eq!(f.flights[1].prompt.unwrap().stream, second.key);
        assert_eq!(f.states[0].borrow().waits, 0);
        f.drain().unwrap();
        assert!(f.widths(first.key).is_empty());
        assert_eq!(f.widths(second.key), &[2]);
    }
}
