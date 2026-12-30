//! One stream owns its KV prefix and recurrent frames; queue-ordered copies
//! commit exactly the accepted row.
//!
//! Port of `zig/src/families/qwen4/state.zig` (152 lines): the frame owner
//! over the checked [`Layout`], with every buffer operation delegated to the
//! [`Backend`] trait (upstream `comptime B: type`). The frame phase machine,
//! keep/abort/rewind rules, token history and range checks are exact.
//!
//! Labelled adaptations: the backend is a shared `Rc<RefCell<B>>` handle so
//! two streams (and snapshots) share one recorder without aliasing
//! references; the backend error is wrapped in [`Error::Backend`]; upstream's
//! allocator arguments are owned `Vec`s and `deinitDrained` releases the
//! buffer handle once.

use std::cell::RefCell;
use std::rc::Rc;

use crate::config::{Config, MAX_LAYERS};
use crate::state_layout::{Layout, LayoutError, Range};

/// The stream-state backend (upstream's `comptime B` declarations).
pub trait Backend {
    /// The backend's buffer handle; cheap to clone as a handle.
    type Buffer: Clone;
    /// The backend's failure.
    type Error;

    /// The device bytes an allocation of `n` really takes.
    fn allocation_bytes(n: usize) -> u64;
    /// Allocate `n` bytes.
    fn allocate(&mut self, n: usize) -> Result<Self::Buffer, Self::Error>;
    /// Release a buffer.
    fn release(&mut self, buffer: Self::Buffer);
    /// Zero `n` bytes at `offset`.
    fn zero(&mut self, buffer: &Self::Buffer, offset: usize, n: usize) -> Result<(), Self::Error>;
    /// Copy `n` bytes from `from_offset` to `to_offset`.
    fn copy(
        &mut self,
        to: &Self::Buffer,
        to_offset: usize,
        from: &Self::Buffer,
        from_offset: usize,
        n: usize,
    ) -> Result<(), Self::Error>;
    /// Wait for queued work.
    fn drain(&mut self) -> Result<(), Self::Error>;
}

/// The frame phases (upstream `state.zig:10 Phase`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Phase {
    #[default]
    Empty,
    Ready,
    Working,
    Verified,
    Poisoned,
}

/// The state and snapshot refusals (upstream's state/snapshot error sets).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error<E> {
    Qwen4StateBudget,
    Qwen4StateRange,
    Qwen4StateRow,
    Qwen4StatePhase,
    Qwen4StateCapacity,
    Qwen4StateMissingRow,
    Qwen4StateMissingBase,
    Qwen4Window,
    TokenOutOfRange,
    Qwen4SnapshotBudget,
    Qwen4SnapshotCapacity,
    Qwen4SnapshotIdentity,
    Qwen4SnapshotLayout,
    Qwen4SnapshotLogits,
    Qwen4SnapshotPhase,
    Overflow,
    Backend(E),
}

impl<E: std::fmt::Display> std::fmt::Display for Error<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Qwen4StateBudget => f.write_str("Qwen4StateBudget"),
            Error::Qwen4StateRange => f.write_str("Qwen4StateRange"),
            Error::Qwen4StateRow => f.write_str("Qwen4StateRow"),
            Error::Qwen4StatePhase => f.write_str("Qwen4StatePhase"),
            Error::Qwen4StateCapacity => f.write_str("Qwen4StateCapacity"),
            Error::Qwen4StateMissingRow => f.write_str("Qwen4StateMissingRow"),
            Error::Qwen4StateMissingBase => f.write_str("Qwen4StateMissingBase"),
            Error::Qwen4Window => f.write_str("Qwen4Window"),
            Error::TokenOutOfRange => f.write_str("TokenOutOfRange"),
            Error::Qwen4SnapshotBudget => f.write_str("Qwen4SnapshotBudget"),
            Error::Qwen4SnapshotCapacity => f.write_str("Qwen4SnapshotCapacity"),
            Error::Qwen4SnapshotIdentity => f.write_str("Qwen4SnapshotIdentity"),
            Error::Qwen4SnapshotLayout => f.write_str("Qwen4SnapshotLayout"),
            Error::Qwen4SnapshotLogits => f.write_str("Qwen4SnapshotLogits"),
            Error::Qwen4SnapshotPhase => f.write_str("Qwen4SnapshotPhase"),
            Error::Overflow => f.write_str("Overflow"),
            Error::Backend(e) => e.fmt(f),
        }
    }
}

impl<E: std::fmt::Debug + std::fmt::Display> std::error::Error for Error<E> {}

/// A checked view into one of the stream's buffers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct View<Buf> {
    pub buffer: Buf,
    pub offset: usize,
    pub len: usize,
}

fn layout_error<E>(e: LayoutError) -> Error<E> {
    match e {
        LayoutError::Qwen4StateCapacity => Error::Qwen4StateCapacity,
        LayoutError::Qwen4Window => Error::Qwen4Window,
        LayoutError::Overflow => Error::Overflow,
    }
}

/// One stream's frame owner (upstream `state.zig:7 State`).
pub struct State<'a, B: Backend> {
    pub backend: Rc<RefCell<B>>,
    pub c: &'a Config,
    pub layout: Layout,
    pub buffer: B::Buffer,
    pub tokens: Vec<u32>,
    pub window: usize,
    pub bytes: usize,
    pub pos: usize,
    pub base_pos: usize,
    pub rows: usize,
    pub phase: Phase,
    pub base_valid: bool,
    pub recorded: [bool; MAX_LAYERS],
    released: bool,
}

impl<'a, B: Backend> State<'a, B> {
    /// Open a stream of `capacity` positions and `window` speculative rows
    /// within `budget`; allocation queues no writes.
    ///
    /// Upstream: `state.zig:31  pub fn open`.
    ///
    /// # Errors
    /// The layout refusal, [`Error::Qwen4StateBudget`] or the backend's
    /// allocation failure.
    pub fn open(
        backend: Rc<RefCell<B>>,
        c: &'a Config,
        capacity: usize,
        window: usize,
        budget: u64,
    ) -> Result<Self, Error<B::Error>> {
        let layout = Layout::of(c, capacity).map_err(layout_error)?;
        let n = layout.device_bytes(window).map_err(layout_error)?;
        if B::allocation_bytes(n) > budget {
            return Err(Error::Qwen4StateBudget);
        }
        let tokens = vec![0u32; capacity];
        let buffer = backend.borrow_mut().allocate(n).map_err(Error::Backend)?;
        Ok(State {
            backend,
            c,
            layout,
            buffer,
            tokens,
            window,
            bytes: n,
            pos: 0,
            base_pos: 0,
            rows: 0,
            phase: Phase::Empty,
            base_valid: false,
            recorded: [false; MAX_LAYERS],
            released: false,
        })
    }

    /// Drain and release.
    ///
    /// Upstream: `state.zig:44  pub fn close`.
    ///
    /// # Errors
    /// The backend's drain refusal (resources stay owned).
    pub fn close(&mut self) -> Result<(), Error<B::Error>> {
        self.backend.borrow_mut().drain().map_err(Error::Backend)?;
        self.deinit_drained();
        Ok(())
    }

    /// Release after the owner drained every slot.
    ///
    /// Upstream: `state.zig:49  pub fn deinitDrained`.
    pub fn deinit_drained(&mut self) {
        if !self.released {
            self.released = true;
            self.backend.borrow_mut().release(self.buffer.clone());
            self.tokens.clear();
        }
    }

    /// A failed queued write poisons this stream while retaining every
    /// resource until a successful drain.
    ///
    /// Upstream: `state.zig:57  pub fn poison`.
    pub fn poison(&mut self) {
        self.phase = Phase::Poisoned;
    }

    /// Zero the base frame and ready the stream.
    ///
    /// Upstream: `state.zig:60  pub fn reset`.
    ///
    /// # Errors
    /// The backend's zero refusal.
    pub fn reset(&mut self) -> Result<(), Error<B::Error>> {
        self.poison();
        self.backend
            .borrow_mut()
            .zero(&self.buffer, 0, self.bytes)
            .map_err(Error::Backend)?;
        self.pos = 0;
        self.base_pos = 0;
        self.rows = 0;
        self.base_valid = false;
        self.phase = Phase::Ready;
        Ok(())
    }

    /// The layout's layer count.
    ///
    /// Upstream: `state.zig:73  pub fn layers`.
    #[must_use]
    pub fn layers(&self) -> usize {
        self.layout.count
    }

    /// The kept token history.
    ///
    /// Upstream: `state.zig:76  pub fn history`.
    #[must_use]
    pub fn history(&self) -> &[u32] {
        &self.tokens[..self.pos]
    }

    fn frame(&self, slot: usize, range: Range) -> Result<View<B::Buffer>, Error<B::Error>> {
        if slot > self.window + 1
            || range.offset > self.layout.state_bytes
            || range.bytes > self.layout.state_bytes - range.offset
        {
            return Err(Error::Qwen4StateRange);
        }
        Ok(View {
            buffer: self.buffer.clone(),
            offset: self.layout.kv_bytes + slot * self.layout.state_bytes + range.offset,
            len: range.bytes,
        })
    }

    /// The mutable frame (slot 0).
    ///
    /// Upstream: `state.zig:82  pub fn current`.
    pub fn current(&self, range: Range) -> Result<View<B::Buffer>, Error<B::Error>> {
        self.frame(0, range)
    }

    /// The base frame (slot 1).
    ///
    /// Upstream: `state.zig:85  pub fn base`.
    pub fn base(&self, range: Range) -> Result<View<B::Buffer>, Error<B::Error>> {
        self.frame(1, range)
    }

    /// One kept candidate row (slots 2..).
    ///
    /// Upstream: `state.zig:88  pub fn row`.
    pub fn row(&self, index: usize, range: Range) -> Result<View<B::Buffer>, Error<B::Error>> {
        if (self.phase != Phase::Working && self.phase != Phase::Verified) || index >= self.rows {
            return Err(Error::Qwen4StateRow);
        }
        self.frame(index + 2, range)
    }

    /// One layer's outputs over every complete kept frame.
    ///
    /// Upstream: `state.zig:94  pub fn rowSpan`.
    pub fn row_span(&self, range: Range) -> Result<View<B::Buffer>, Error<B::Error>> {
        let mut out = self.row(0, range)?;
        out.len = (self.rows - 1)
            .checked_mul(self.layout.state_bytes)
            .and_then(|v| v.checked_add(range.bytes))
            .ok_or(Error::Overflow)?;
        if out.offset > self.bytes || out.len > self.bytes - out.offset {
            return Err(Error::Qwen4StateRange);
        }
        Ok(out)
    }

    /// The shared KV prefix range.
    ///
    /// Upstream: `state.zig:101  pub fn kv`.
    pub fn kv(&self, range: Range) -> Result<View<B::Buffer>, Error<B::Error>> {
        if range.offset > self.layout.kv_bytes || range.bytes > self.layout.kv_bytes - range.offset
        {
            return Err(Error::Qwen4StateRange);
        }
        Ok(View {
            buffer: self.buffer.clone(),
            offset: range.offset,
            len: range.bytes,
        })
    }

    /// A drafter's cache goes back to `to` rows; later writes replace rows
    /// and pooled blocks past it.
    ///
    /// Upstream: `state.zig:108  pub fn rewind`.
    ///
    /// # Errors
    /// [`Error::Qwen4StatePhase`] unless ready, or `to > pos`.
    pub fn rewind(&mut self, to: usize) -> Result<(), Error<B::Error>> {
        if self.phase != Phase::Ready || to > self.pos {
            return Err(Error::Qwen4StatePhase);
        }
        self.pos = to;
        Ok(())
    }

    /// Whether `rows` may begin now.
    ///
    /// Upstream: `state.zig:114  pub fn canBegin`.
    ///
    /// # Errors
    /// The phase, zero/oversized rows or context capacity refusal.
    pub fn can_begin(&self, rows: usize) -> Result<(), Error<B::Error>> {
        if self.phase != Phase::Ready {
            return Err(Error::Qwen4StatePhase);
        }
        if rows == 0 || rows > self.window || rows > self.layout.capacity - self.pos {
            return Err(Error::Qwen4StateCapacity);
        }
        Ok(())
    }

    /// Begin a `rows`-row forward, copying the base frame.
    ///
    /// Upstream: `state.zig:120  pub fn begin`.
    ///
    /// # Errors
    /// [`can_begin`](Self::can_begin)'s or the backend's copy refusal.
    pub fn begin(&mut self, rows: usize) -> Result<(), Error<B::Error>> {
        self.can_begin(rows)?;
        self.base_valid = false;
        self.poison();
        self.backend
            .borrow_mut()
            .copy(
                &self.buffer,
                self.layout.kv_bytes + self.layout.state_bytes,
                &self.buffer,
                self.layout.kv_bytes,
                self.layout.state_bytes,
            )
            .map_err(Error::Backend)?;
        self.base_pos = self.pos;
        self.rows = rows;
        self.base_valid = true;
        self.recorded = [false; MAX_LAYERS];
        self.phase = Phase::Working;
        Ok(())
    }

    /// Check that `rows` is this working forward's admitted row count.
    ///
    /// Upstream: `state.zig:132  pub fn admit`.
    ///
    /// # Errors
    /// [`Error::Qwen4StatePhase`] outside a matching working forward.
    pub fn admit(&self, rows: usize) -> Result<(), Error<B::Error>> {
        if self.phase != Phase::Working
            || rows != self.rows
            || rows > self.layout.capacity - self.base_pos
        {
            return Err(Error::Qwen4StatePhase);
        }
        Ok(())
    }

    /// Record that layer `layer` queued its row writes.
    ///
    /// Upstream: `state.zig:136  pub fn captured`.
    ///
    /// # Errors
    /// [`Error::Qwen4StatePhase`] outside a working forward, for an
    /// out-of-range layer or a repeated capture.
    pub fn captured(&mut self, layer: usize) -> Result<(), Error<B::Error>> {
        if self.phase != Phase::Working || layer >= self.layout.count || self.recorded[layer] {
            return Err(Error::Qwen4StatePhase);
        }
        self.recorded[layer] = true;
        Ok(())
    }

    /// Commit the accepted `tokens` and mark the stream verified.
    ///
    /// Upstream: `state.zig:141  pub fn advanced`.
    ///
    /// # Errors
    /// The admission, missing-row or token-range refusal.
    pub fn advanced(&mut self, tokens: &[u32]) -> Result<(), Error<B::Error>> {
        self.admit(tokens.len())?;
        for (i, layer) in self.layout.layers[..self.layout.count].iter().enumerate() {
            if (layer.conv.bytes != 0 || layer.ple.bytes != 0) && !self.recorded[i] {
                return Err(Error::Qwen4StateMissingRow);
            }
        }
        for &token in tokens {
            if u64::from(token) >= self.c.vocab as u64 {
                return Err(Error::TokenOutOfRange);
            }
        }
        self.tokens[self.base_pos..self.base_pos + tokens.len()].copy_from_slice(tokens);
        self.pos = self.base_pos + tokens.len();
        self.phase = Phase::Verified;
        Ok(())
    }

    /// Keep the first `count` rows of the verified forward, replaying no
    /// discarded row.
    ///
    /// Upstream: `state.zig:150  pub fn keep`.
    ///
    /// # Errors
    /// The phase/count refusal or the backend's copy refusal.
    pub fn keep(&mut self, count: usize) -> Result<(), Error<B::Error>> {
        if self.phase != Phase::Verified || count > self.rows {
            return Err(Error::Qwen4StatePhase);
        }
        let source = if count == 0 { 1 } else { count + 1 };
        self.poison();
        self.backend
            .borrow_mut()
            .copy(
                &self.buffer,
                self.layout.kv_bytes,
                &self.buffer,
                self.layout.kv_bytes + source * self.layout.state_bytes,
                self.layout.state_bytes,
            )
            .map_err(Error::Backend)?;
        self.pos = self.base_pos + count;
        self.rows = 0;
        self.base_valid = false;
        self.phase = Phase::Ready;
        Ok(())
    }

    /// Roll an interrupted forward back to its untouched base.
    ///
    /// Upstream: `state.zig:162  pub fn abort`.
    ///
    /// # Errors
    /// [`Error::Qwen4StateMissingBase`] without a begun forward, or the
    /// backend's copy refusal.
    pub fn abort(&mut self) -> Result<(), Error<B::Error>> {
        if !self.base_valid {
            return Err(Error::Qwen4StateMissingBase);
        }
        self.poison();
        self.backend
            .borrow_mut()
            .copy(
                &self.buffer,
                self.layout.kv_bytes,
                &self.buffer,
                self.layout.kv_bytes + self.layout.state_bytes,
                self.layout.state_bytes,
            )
            .map_err(Error::Backend)?;
        self.pos = self.base_pos;
        self.rows = 0;
        self.base_valid = false;
        self.phase = Phase::Ready;
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod test_support {
    use super::*;

    /// The test recorder's only plantable failures.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum TestError {
        PlantedCopy,
        PlantedDrain,
    }

    impl std::fmt::Display for TestError {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str(match self {
                TestError::PlantedCopy => "PlantedCopy",
                TestError::PlantedDrain => "PlantedDrain",
            })
        }
    }

    impl std::error::Error for TestError {}

    /// A queued-copy recorder over owned memory (upstream `state_test.zig:5 Backend`).
    #[derive(Default)]
    pub struct Recorder {
        pub live: usize,
        pub allocs: usize,
        pub copies: usize,
        pub fail_copy: bool,
        pub fail_drain: bool,
        pub buffers: Vec<Option<Vec<u8>>>,
    }

    impl Backend for Recorder {
        type Buffer = usize;
        type Error = TestError;

        fn allocation_bytes(n: usize) -> u64 {
            n as u64
        }

        fn allocate(&mut self, n: usize) -> Result<usize, TestError> {
            let fresh = vec![0xcc; n];
            let id = self.buffers.len();
            self.buffers.push(Some(fresh));
            self.live += 1;
            self.allocs += 1;
            Ok(id)
        }

        fn release(&mut self, buffer: usize) {
            self.buffers[buffer] = None;
            self.live -= 1;
        }

        fn zero(&mut self, buffer: &usize, offset: usize, n: usize) -> Result<(), TestError> {
            self.buffers[*buffer].as_mut().unwrap()[offset..offset + n].fill(0);
            Ok(())
        }

        fn copy(
            &mut self,
            to: &usize,
            to_offset: usize,
            from: &usize,
            from_offset: usize,
            n: usize,
        ) -> Result<(), TestError> {
            self.copies += 1;
            if self.fail_copy {
                return Err(TestError::PlantedCopy);
            }
            let source =
                self.buffers[*from].as_ref().unwrap()[from_offset..from_offset + n].to_vec();
            self.buffers[*to].as_mut().unwrap()[to_offset..to_offset + n].copy_from_slice(&source);
            Ok(())
        }

        fn drain(&mut self) -> Result<(), TestError> {
            if self.fail_drain {
                return Err(TestError::PlantedDrain);
            }
            Ok(())
        }
    }

    pub fn open_recorder() -> Rc<RefCell<Recorder>> {
        Rc::new(RefCell::new(Recorder::default()))
    }

    pub fn read_view(backend: &Rc<RefCell<Recorder>>, view: &View<usize>) -> Vec<u8> {
        backend.borrow().buffers[view.buffer].as_ref().unwrap()[view.offset..view.offset + view.len]
            .to_vec()
    }

    pub fn write_view(backend: &Rc<RefCell<Recorder>>, view: &View<usize>, value: u8) {
        backend.borrow_mut().buffers[view.buffer].as_mut().unwrap()
            [view.offset..view.offset + view.len]
            .fill(value);
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::test_support::{Recorder, open_recorder, read_view, write_view};
    use super::*;
    use crate::fields::Problem;

    type TestError = super::test_support::TestError;

    fn tiny() -> Config {
        crate::config::parse(
            include_bytes!("../tests/fixtures/tiny-dense.json"),
            &mut Problem::new(),
        )
        .expect("the fixture admits")
    }

    pub(crate) fn complete(
        s: &mut State<'_, Recorder>,
        tokens: &[u32],
    ) -> Result<(), Error<TestError>> {
        for row in 0..s.rows {
            let view = s.row(
                row,
                Range {
                    offset: 0,
                    bytes: s.layout.state_bytes,
                },
            )?;
            write_view(&s.backend, &view, 17 + row as u8);
        }
        let layers = s.layers();
        for layer in 0..layers {
            s.captured(layer)?;
        }
        s.advanced(tokens)
    }

    fn state_is(s: &State<'_, Recorder>, value: u8) -> bool {
        let view = s
            .current(Range {
                offset: 0,
                bytes: s.layout.state_bytes,
            })
            .unwrap();
        read_view(&s.backend, &view).iter().all(|&b| b == value)
    }

    /// Mirrors `state_test.zig:96  test "Qwen4 frames: every partial keep and rejection picks its exact frame; another stream remains unchanged"`.
    #[test]
    fn every_partial_keep_and_rejection_picks_its_exact_frame_other_stream_unchanged() {
        let c = tiny();
        let b = open_recorder();
        let mut s = State::open(b.clone(), &c, 32, 4, u64::MAX).unwrap();
        let mut other = State::open(b.clone(), &c, 32, 4, u64::MAX).unwrap();
        other.reset().unwrap();
        for keep in 0..5 {
            s.reset().unwrap();
            assert!(state_is(&s, 0));
            s.begin(4).unwrap();
            complete(&mut s, &[1, 2, 3, 4]).unwrap();
            s.keep(keep).unwrap();
            assert_eq!(s.pos, keep);
            assert!(state_is(&s, if keep == 0 { 0 } else { 16 + keep as u8 }));
            assert_eq!(s.history(), &[1, 2, 3, 4][..keep]);
            assert!(state_is(&other, 0));
            assert_eq!(other.pos, 0);
        }
        s.begin(2).unwrap();
        complete(&mut s, &[5, 6]).unwrap();
        s.abort().unwrap();
        assert_eq!(s.pos, 4);
        assert!(state_is(&s, 20));
        s.close().unwrap();
        other.close().unwrap();
    }

    /// Mirrors `state_test.zig:132  test "Qwen4 frames: missing rows, cancellation, phase, capacity and failed drains preserve ownership"`.
    #[test]
    fn missing_rows_cancellation_phase_capacity_and_failed_drains_preserve_ownership() {
        let c = tiny();
        let b = open_recorder();
        assert_eq!(
            State::open(b.clone(), &c, 32, 4, 0).err(),
            Some(Error::Qwen4StateBudget)
        );
        assert_eq!(b.borrow().allocs, 0);
        let mut s = State::open(b.clone(), &c, 32, 4, u64::MAX).unwrap();
        assert_eq!(s.begin(1).err(), Some(Error::Qwen4StatePhase));
        s.reset().unwrap();
        let n = b.borrow().copies;
        assert_eq!(s.begin(5).err(), Some(Error::Qwen4StateCapacity));
        assert_eq!(b.borrow().copies, n);
        s.begin(1).unwrap();
        assert_eq!(s.advanced(&[1]).err(), Some(Error::Qwen4StateMissingRow));
        assert_eq!(s.pos, 0);
        s.poison();
        s.abort().unwrap();
        assert!(state_is(&s, 0));
        b.borrow_mut().fail_copy = true;
        assert_eq!(
            s.begin(1).err(),
            Some(Error::Backend(TestError::PlantedCopy))
        );
        assert_eq!(s.abort().err(), Some(Error::Qwen4StateMissingBase));
        b.borrow_mut().fail_copy = false;
        s.reset().unwrap();
        s.begin(1).unwrap();
        complete(&mut s, &[7]).unwrap();
        b.borrow_mut().fail_copy = true;
        assert_eq!(
            s.keep(1).err(),
            Some(Error::Backend(TestError::PlantedCopy))
        );
        assert_eq!(s.begin(1).err(), Some(Error::Qwen4StatePhase));
        b.borrow_mut().fail_copy = false;
        s.abort().unwrap();
        assert!(state_is(&s, 0));
        b.borrow_mut().fail_drain = true;
        assert_eq!(
            s.close().err(),
            Some(Error::Backend(TestError::PlantedDrain))
        );
        assert_eq!(b.borrow().live, 1);
        b.borrow_mut().fail_drain = false;
        s.close().unwrap();
        assert_eq!(b.borrow().live, 0);
    }
}
