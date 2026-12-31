//! Ordered forward submissions and their retained completion set.
//!
//! Port of `zig/src/families/inkling2/metal/commit.zig` (host-only:
//! `checkedVisits`, `visitsFromEnv`, `pieceBoundary`, `pieceCount`, `Set` and
//! `submit`). The Metal command-buffer/encoder handles are represented by
//! safe traits; no device calls are made here.

use tensorfold_core::environment_read;

pub const ENV_NAME: &str = "TF_INKLING2_COMMIT_VISITS";
pub const DEFAULT_VISITS: u8 = 8;
pub const MAX_PIECES: usize = 12;

/// Errors from the commit helpers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// Upstream `error.InvalidInkling2CommitVisits`.
    InvalidInkling2CommitVisits,
    /// Upstream `error.Inkling2CommitPieces`.
    Inkling2CommitPieces,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::InvalidInkling2CommitVisits => "InvalidInkling2CommitVisits",
            Error::Inkling2CommitPieces => "Inkling2CommitPieces",
        })
    }
}

impl std::error::Error for Error {}

/// The completion state a queued command buffer reports.
///
/// Upstream `M.CommandBuffer.status` in `metal/prefill_chunks_test.zig:63`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Committed,
    Completed,
    Error,
}

/// A retained command-buffer handle.
///
/// Mirrors the methods `commit.zig` reads from `M.CommandBuffer`; `retain`
/// and `release` replace the ownership of the upstream `retain`/`release`
/// pair, and `failure` returns the first failure text instead of a C string.
pub trait CommandBuffer: Sized {
    /// Upstream `CommandBuffer.retain`.
    fn retain(&self) -> Self;
    /// Upstream `CommandBuffer.wait`.
    fn wait(&mut self);
    /// Upstream `CommandBuffer.failure`.
    fn failure(&self) -> Option<String>;
    /// Upstream `CommandBuffer.release`.
    fn release(&mut self);
    /// Upstream `CommandBuffer.status` (read by `metal/prefill_chunks.zig:28`).
    fn status(&self) -> Status;
}

/// A command-buffer type that can also be submitted and reopened on a queue.
///
/// Mirrors the `M.CommandBuffer`, `M.Queue` and `M.ComputeEncoder` methods
/// used by `commit.zig:60 submit`.
pub trait Command: CommandBuffer {
    type Queue;
    type Encoder;

    /// Upstream `Queue.commandBuffer`.
    fn command_buffer(queue: &Self::Queue) -> Self;
    /// Upstream `CommandBuffer.compute(.serial)`.
    fn compute_serial(&self) -> Self::Encoder;
    /// Upstream `ComputeEncoder.end`.
    fn end(encoder: &mut Self::Encoder);
    /// Upstream `CommandBuffer.commit`.
    fn commit(&mut self);
}

/// Loop visits accepted by the commit cadence (`commit.zig:8 checkedVisits`).
///
/// # Errors
/// [`Error::InvalidInkling2CommitVisits`] for values other than 0/4/8/16/48.
pub fn checked_visits(raw: u8) -> Result<u8, Error> {
    match raw {
        0 | 4 | 8 | 16 | 48 => Ok(raw),
        _ => Err(Error::InvalidInkling2CommitVisits),
    }
}

/// Check one raw `TF_INKLING2_COMMIT_VISITS` value (`commit.zig:15 visitsFromEnv`).
///
/// # Errors
/// [`Error::InvalidInkling2CommitVisits`] for unregistered, malformed or
/// unaccepted text.
pub fn visits_value(raw: Option<&str>) -> Result<u8, Error> {
    let n = environment_read::value::<u32>(ENV_NAME, raw, u32::from(DEFAULT_VISITS))
        .map_err(|_| Error::InvalidInkling2CommitVisits)?;
    let raw = u8::try_from(n).map_err(|_| Error::InvalidInkling2CommitVisits)?;
    checked_visits(raw)
}

/// `TF_INKLING2_COMMIT_VISITS` from the environment (`commit.zig:15 visitsFromEnv`).
///
/// # Errors
/// [`Error::InvalidInkling2CommitVisits`] for malformed or unaccepted text.
pub fn visits_from_env() -> Result<u8, Error> {
    visits_value(environment_read::raw_text(ENV_NAME).as_deref())
}

/// Whether a submitted piece ends at `index` (`commit.zig:20 pieceBoundary`).
#[must_use]
pub fn piece_boundary(index: usize, visits: usize, piece: u8) -> bool {
    piece != 0 && index + 1 < visits && (index + 1) % usize::from(piece) == 0
}

/// Buffers a run of `visits` loop visits uses (`commit.zig:24 pieceCount`).
#[must_use]
pub fn piece_count(visits: usize, piece: u8) -> usize {
    if piece == 0 {
        1
    } else {
        visits.div_ceil(usize::from(piece))
    }
}

/// Ordered forward submissions and their retained handles (`commit.zig:28 Set`).
///
/// Labelled adaptation: upstream's fixed `[max_pieces]M.CommandBuffer` is
/// `[Option<C>; MAX_PIECES]` because Rust values need an empty slot.
pub struct Set<C: CommandBuffer> {
    buffers: [Option<C>; MAX_PIECES],
    len: usize,
}

impl<C: CommandBuffer> Default for Set<C> {
    fn default() -> Self {
        Set {
            buffers: std::array::from_fn(|_| None),
            len: 0,
        }
    }
}

impl<C: CommandBuffer> Set<C> {
    /// Live handles in submission order.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether no handles are retained.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Retain `cb` as the next piece (`commit.zig:35 append`).
    ///
    /// # Errors
    /// [`Error::Inkling2CommitPieces`] when `MAX_PIECES` are already held.
    pub fn append(&mut self, cb: &C) -> Result<(), Error> {
        if self.len == MAX_PIECES {
            return Err(Error::Inkling2CommitPieces);
        }
        self.buffers[self.len] = Some(cb.retain());
        self.len += 1;
        Ok(())
    }

    /// Move only live handles into flight ownership; `self` becomes empty
    /// (`commit.zig:42 moveTo`).
    pub fn move_to(&mut self, out: &mut Set<C>) {
        debug_assert!(out.len == 0);
        for i in 0..self.len {
            out.buffers[i] = self.buffers[i].take();
        }
        out.len = self.len;
        self.len = 0;
    }

    /// Waits in queue order, reports the first failure, and releases every
    /// retained piece once (`commit.zig:50 wait`).
    pub fn wait(&mut self) -> Option<String> {
        let mut failure = None;
        for i in 0..self.len {
            let Some(cb) = self.buffers[i].as_mut() else {
                continue;
            };
            cb.wait();
            if failure.is_none() {
                failure = cb.failure();
            }
        }
        for i in 0..self.len {
            if let Some(cb) = self.buffers[i].as_mut() {
                cb.release();
            }
            self.buffers[i] = None;
        }
        self.len = 0;
        failure
    }

    /// An encode error after earlier submissions must not leave their work or
    /// handles untracked (`commit.zig:62 abort`).
    pub fn abort(&mut self) {
        let _ = self.wait();
    }

    /// Completion state of the newest retained piece, if any
    /// (`metal/prefill_chunks.zig:28`).
    #[must_use]
    pub fn last_status(&self) -> Option<Status> {
        self.len
            .checked_sub(1)
            .and_then(|i| self.buffers[i].as_ref())
            .map(CommandBuffer::status)
    }

    /// Waits for the newest retained piece without releasing it
    /// (`metal/prefill_chunks.zig:77 drain`).
    pub fn wait_last(&mut self) {
        if let Some(cb) = self
            .len
            .checked_sub(1)
            .and_then(|i| self.buffers[i].as_mut())
        {
            cb.wait();
        }
    }

    /// Releases every retained piece without waiting and reports the first
    /// failure (`metal/prefill_chunks.zig:23 poll`).
    pub fn release_pieces(&mut self) -> Option<String> {
        let mut failure = None;
        for cb in self.buffers.iter().take(self.len).flatten() {
            if failure.is_none() {
                failure = cb.failure();
            }
        }
        for i in 0..self.len {
            if let Some(cb) = self.buffers[i].as_mut() {
                cb.release();
            }
            self.buffers[i] = None;
        }
        self.len = 0;
        failure
    }
}

/// Ends and submits the current buffer, optionally opening the next serial
/// encoder on the same queue (`commit.zig:69 submit`).
///
/// # Errors
/// [`Error::Inkling2CommitPieces`] when the committed set is full.
pub fn submit<M: Command>(
    committed: &mut Set<M>,
    cb: &mut M,
    encoder: &mut M::Encoder,
    queue: &M::Queue,
    reopen: bool,
) -> Result<(), Error> {
    M::end(encoder);
    committed.append(cb)?;
    cb.commit();
    if reopen {
        *cb = M::command_buffer(queue);
        *encoder = cb.compute_serial();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Event {
        Op { cb: usize, value: u16 },
        End(usize),
        Submit(usize),
        Wait(usize),
    }

    #[derive(Clone, Copy, Default)]
    struct BufferRec {
        ended: bool,
        committed: bool,
        fail: bool,
        waits: u8,
        releases: u8,
    }

    #[derive(Default)]
    struct State {
        buffers: [BufferRec; MAX_PIECES],
        used: usize,
        events: Vec<Event>,
    }

    #[derive(Clone)]
    struct FakeQueue {
        state: Rc<RefCell<State>>,
    }

    struct FakeEncoder {
        state: Rc<RefCell<State>>,
        index: usize,
    }

    #[derive(Clone)]
    struct FakeBuffer {
        state: Rc<RefCell<State>>,
        index: usize,
    }

    impl CommandBuffer for FakeBuffer {
        fn retain(&self) -> Self {
            self.clone()
        }

        fn wait(&mut self) {
            let mut s = self.state.borrow_mut();
            s.buffers[self.index].waits += 1;
            s.events.push(Event::Wait(self.index));
        }

        fn failure(&self) -> Option<String> {
            let s = self.state.borrow();
            if s.buffers[self.index].fail {
                Some("injected piece failure".to_string())
            } else {
                None
            }
        }

        fn release(&mut self) {
            let mut s = self.state.borrow_mut();
            s.buffers[self.index].releases += 1;
        }

        fn status(&self) -> Status {
            let s = self.state.borrow();
            let b = s.buffers[self.index];
            if !b.committed {
                Status::Committed
            } else if b.fail {
                Status::Error
            } else {
                Status::Completed
            }
        }
    }

    impl Command for FakeBuffer {
        type Queue = FakeQueue;
        type Encoder = FakeEncoder;

        fn command_buffer(queue: &FakeQueue) -> Self {
            let mut s = queue.state.borrow_mut();
            let index = s.used;
            s.used += 1;
            FakeBuffer {
                state: queue.state.clone(),
                index,
            }
        }

        fn compute_serial(&self) -> FakeEncoder {
            FakeEncoder {
                state: self.state.clone(),
                index: self.index,
            }
        }

        fn end(encoder: &mut FakeEncoder) {
            let mut s = encoder.state.borrow_mut();
            s.buffers[encoder.index].ended = true;
            s.events.push(Event::End(encoder.index));
        }

        fn commit(&mut self) {
            let mut s = self.state.borrow_mut();
            assert!(s.buffers[self.index].ended && !s.buffers[self.index].committed);
            s.buffers[self.index].committed = true;
            s.events.push(Event::Submit(self.index));
        }
    }

    impl FakeEncoder {
        fn op(&mut self, value: u16) {
            let mut s = self.state.borrow_mut();
            s.events.push(Event::Op {
                cb: self.index,
                value,
            });
        }
    }

    const TAIL: u16 = 48;

    fn encode_forward(
        state: &Rc<RefCell<State>>,
        piece: u8,
        fail_piece: Option<usize>,
    ) -> Option<String> {
        let q = FakeQueue {
            state: state.clone(),
        };
        let mut committed = Set::<FakeBuffer>::default();
        let mut cb = FakeBuffer::command_buffer(&q);
        if fail_piece == Some(0) {
            state.borrow_mut().buffers[cb.index].fail = true;
        }
        let mut enc = cb.compute_serial();
        for i in 0..48 {
            enc.op(i as u16);
            if piece_boundary(i, 48, piece) {
                submit(&mut committed, &mut cb, &mut enc, &q, true).unwrap();
                if fail_piece == Some(committed.len()) {
                    state.borrow_mut().buffers[cb.index].fail = true;
                }
            }
        }
        enc.op(TAIL);
        if fail_piece == Some(committed.len()) {
            state.borrow_mut().buffers[cb.index].fail = true;
        }
        submit(&mut committed, &mut cb, &mut enc, &q, false).unwrap();
        committed.wait()
    }

    fn expect_clean(state: &Rc<RefCell<State>>) {
        let s = state.borrow();
        for b in &s.buffers[..s.used] {
            assert!(b.ended && b.committed);
            assert_eq!(b.waits, 1);
            assert_eq!(b.releases, 1);
        }
    }

    fn ops_in(state: &Rc<RefCell<State>>, cb: usize) -> usize {
        state
            .borrow()
            .events
            .iter()
            .filter(|e| matches!(e, Event::Op { cb: c, .. } if *c == cb))
            .count()
    }

    fn expect_same_operations(a: &Rc<RefCell<State>>, b: &Rc<RefCell<State>>) {
        let av: Vec<u16> = a
            .borrow()
            .events
            .iter()
            .filter_map(|e| match e {
                Event::Op { value, .. } => Some(*value),
                _ => None,
            })
            .collect();
        let bv: Vec<u16> = b
            .borrow()
            .events
            .iter()
            .filter_map(|e| match e {
                Event::Op { value, .. } => Some(*value),
                _ => None,
            })
            .collect();
        assert_eq!(av, bv);
    }

    /// Mirrors `metal/commit_test.zig:121`: one encoder's operations and the
    /// configured boundaries survive piece commits.
    #[test]
    fn piece_commits_preserve_the_single_encoder_operation_sequence_and_configured_boundaries() {
        let single = Rc::new(RefCell::new(State::default()));
        assert_eq!(encode_forward(&single, 0, None), None);
        expect_clean(&single);
        assert_eq!(single.borrow().used, 1);
        assert_eq!(ops_in(&single, 0), 49);

        let pieces = Rc::new(RefCell::new(State::default()));
        assert_eq!(encode_forward(&pieces, 8, None), None);
        expect_clean(&pieces);
        assert_eq!(pieces.borrow().used, 6);
        expect_same_operations(&single, &pieces);
        for i in 0..6 {
            assert_eq!(ops_in(&pieces, i), if i == 5 { 9 } else { 8 });
        }

        let s = pieces.borrow();
        let last_submit = s.events.iter().rposition(|e| matches!(e, Event::Submit(_)));
        let first_wait = s.events.iter().position(|e| matches!(e, Event::Wait(_)));
        assert!(first_wait.is_some() && last_submit.is_some());
        assert!(first_wait.unwrap() > last_submit.unwrap());
    }

    /// Mirrors `metal/commit_test.zig:147`: supported cadences split 48 visits
    /// without a separate tail-only buffer; bad cadences refuse.
    #[test]
    fn supported_cadences_split_48_visits_without_a_separate_tail_only_buffer() {
        for (piece, count) in [(0u8, 1usize), (4, 12), (8, 6), (16, 3), (48, 1)] {
            let s = Rc::new(RefCell::new(State::default()));
            assert_eq!(encode_forward(&s, piece, None), None);
            assert_eq!(s.borrow().used, count);
            assert_eq!(piece_count(48, piece), count);
            expect_clean(&s);
        }
        for bad in [1u8, 2, 12, 32, 49, 255] {
            assert_eq!(checked_visits(bad), Err(Error::InvalidInkling2CommitVisits));
        }
    }

    /// Mirrors `metal/commit_test.zig:158`: a middle-piece failure is returned
    /// after every piece waits and releases.
    #[test]
    fn a_middle_piece_failure_is_returned_after_every_piece_waits_and_releases() {
        let s = Rc::new(RefCell::new(State::default()));
        let failure = encode_forward(&s, 8, Some(2));
        assert_eq!(failure.as_deref(), Some("injected piece failure"));
        expect_clean(&s);
    }

    /// Port-added (labelled): the registered environment row accepts only the
    /// five cadences and reports malformed text as the upstream error.
    #[test]
    fn port_added_visits_value_and_env_row_accept_only_the_five_cadences() {
        assert_eq!(visits_value(None), Ok(8));
        for (raw, want) in [("0", 0), ("4", 4), ("8", 8), ("16", 16), ("48", 48)] {
            assert_eq!(visits_value(Some(raw)), Ok(want));
            assert_eq!(
                environment_read::parse(ENV_NAME, Some(raw)),
                Ok(Some(u64::from(want)))
            );
        }
        for bad in ["1", "2", "12", "on", "-4"] {
            assert_eq!(
                visits_value(Some(bad)),
                Err(Error::InvalidInkling2CommitVisits)
            );
            assert!(environment_read::parse(ENV_NAME, Some(bad)).is_err());
        }
    }

    /// Port-added: `Set` refuses a thirteenth piece, moves handles without
    /// copying, and `abort` drains the same way `wait` does.
    #[test]
    fn port_added_set_bounds_move_and_abort() {
        let state = Rc::new(RefCell::new(State::default()));
        let q = FakeQueue {
            state: state.clone(),
        };
        let mut set = Set::<FakeBuffer>::default();
        for _ in 0..MAX_PIECES {
            set.append(&FakeBuffer::command_buffer(&q)).unwrap();
        }
        assert_eq!(set.len(), MAX_PIECES);
        assert_eq!(
            set.append(&FakeBuffer::command_buffer(&q)),
            Err(Error::Inkling2CommitPieces)
        );
        let mut out = Set::<FakeBuffer>::default();
        set.move_to(&mut out);
        assert!(set.is_empty());
        assert_eq!(out.len(), MAX_PIECES);
        out.abort();
        assert!(out.is_empty());
        assert!(
            state
                .borrow()
                .buffers
                .iter()
                .all(|b| b.waits == 1 && b.releases == 1)
        );
    }
}
