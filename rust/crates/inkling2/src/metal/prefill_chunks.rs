//! Stable CPU-written inputs and retained completions for an ordered queue of
//! prompt chunks.
//!
//! Port of `zig/src/families/inkling2/metal/prefill_chunks.zig` (100 lines).
//! The queue bookkeeping is host-only; the Metal device/buffer/command-buffer
//! handles are represented by the safe [`ChunkDevice`], [`ChunkScratch`] and
//! [`commit::CommandBuffer`] traits. The allocator-failure-only walk of
//! `metal/prefill_chunks_test.zig:197` is excluded (no Rust failing allocator).

use crate::metal::commit::{self, CommandBuffer, Set};

/// The six host-written fields, in upstream order (`prefill_chunks.zig:4`).
pub const INPUT_FIELDS: [&str; 6] = ["ids", "pos", "seg_of", "segs", "conv_segs", "conv_dyn_segs"];

/// One host-written scratch field (`input_fields`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Field {
    Ids = 0,
    Pos = 1,
    SegOf = 2,
    Segs = 3,
    ConvSegs = 4,
    ConvDynSegs = 5,
}

impl Field {
    pub const ALL: [Field; 6] = [
        Field::Ids,
        Field::Pos,
        Field::SegOf,
        Field::Segs,
        Field::ConvSegs,
        Field::ConvDynSegs,
    ];
}

/// Refusals of the chunk queue (`prefill_chunks.zig:42,91`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// Upstream `error.GpuFailed`.
    GpuFailed,
    /// Upstream `error.OutOfMemory`.
    OutOfMemory,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::GpuFailed => "GpuFailed",
            Error::OutOfMemory => "OutOfMemory",
        })
    }
}

impl std::error::Error for Error {}

/// `needsLogits`: whether a chunk asks for logits (`prefill_chunks.zig:6`).
#[must_use]
pub fn needs_logits(last: bool, all: bool, draw: bool) -> bool {
    last || all || draw
}

/// `needsRead`: whether a chunk's completion must be drained before reading
/// (`prefill_chunks.zig:10`).
#[must_use]
pub fn needs_read(last: bool, sink: bool, cache_hook: bool) -> bool {
    last || sink || cache_hook
}

/// A host-written scratch buffer (`M.Buffer` in `prefill_chunks.zig`).
pub trait ChunkBuffer: Clone {
    /// Upstream `Buffer.length`.
    fn length(&self) -> usize;
}

/// A chunk device that allocates shared buffers (`M.Device.buffer`).
pub trait ChunkDevice {
    type Buffer: ChunkBuffer;
    /// Upstream `device.buffer(bytes, .shared)`.
    ///
    /// # Errors
    /// [`Error::OutOfMemory`] when the allocation fails.
    fn buffer(&self, bytes: usize) -> Result<Self::Buffer, Error>;
}

/// The six host-written fields of a scratch layout (`Scratch` in upstream);
/// GPU-only fields are ordinary Rust data cloned with `Clone`.
pub trait ChunkScratch: Clone {
    type Buffer: ChunkBuffer;

    /// Length of one host-written field.
    fn field_len(&self, field: Field) -> usize;

    /// Replace one host-written field (dropping the previous handle).
    fn set_field(&mut self, field: Field, buffer: Self::Buffer);

    /// Exchange one host-written field between two scratch layouts.
    fn swap_fields(&mut self, other: &mut Self, field: Field);
}

/// One queued chunk (`prefill_chunks.zig:17 Entry`).
pub struct Entry<S: ChunkScratch, C: CommandBuffer> {
    pub scratch: S,
    pub pieces: Set<C>,
    pub active: bool,
    pub index: usize,
}

/// Ordered prompt-chunk queue with immutable inputs and retained completions
/// (`prefill_chunks.zig:14 Batch`).
///
/// Labelled adaptation: upstream's `prepare` returns an entry pointer while
/// the caller later records it through the same batch; the safe Rust `prepare`
/// returns the entry index and `submitted(index)` marks it active.
pub struct Batch<S: ChunkScratch, C: CommandBuffer> {
    pub entries: Vec<Entry<S, C>>,
    pub last: Option<usize>,
    pub failed: bool,
}

impl<S: ChunkScratch, C: CommandBuffer> Default for Batch<S, C> {
    fn default() -> Self {
        Batch {
            entries: Vec::new(),
            last: None,
            failed: false,
        }
    }
}

impl<S: ChunkScratch, C: CommandBuffer> Batch<S, C> {
    fn poll(&mut self) {
        let mut failed = self.failed;
        let mut last = self.last;
        for e in &mut self.entries {
            if !e.active {
                continue;
            }
            if let Some(status) = e.pieces.last_status() {
                if status != commit::Status::Completed && status != commit::Status::Error {
                    continue;
                }
            }
            if e.pieces.release_pieces().is_some() {
                failed = true;
            }
            e.active = false;
            if last == Some(e.index) {
                last = None;
            }
        }
        self.failed = failed;
        self.last = last;
    }

    /// Reuses an inactive entry's host inputs or appends a fresh one
    /// (`prefill_chunks.zig:41 prepare`).
    ///
    /// # Errors
    /// [`Error::GpuFailed`] when an earlier piece failed, or
    /// [`Error::OutOfMemory`] when growing/allocating a field fails.
    pub fn prepare<D: ChunkDevice<Buffer = S::Buffer>>(
        &mut self,
        device: &D,
        source: &S,
    ) -> Result<usize, Error> {
        self.poll();
        if self.failed {
            return Err(Error::GpuFailed);
        }
        for i in 0..self.entries.len() {
            if self.entries[i].active {
                continue;
            }
            // Copy the GPU-only fields from `source` and the six private input
            // fields from the old layout; then grow any field shorter than the
            // source's requirement.
            let mut old = std::mem::replace(&mut self.entries[i].scratch, source.clone());
            for field in Field::ALL {
                self.entries[i].scratch.swap_fields(&mut old, field);
            }
            drop(old);
            for field in Field::ALL {
                let need = source.field_len(field);
                if self.entries[i].scratch.field_len(field) < need {
                    let grown = device.buffer(need)?;
                    self.entries[i].scratch.set_field(field, grown);
                }
            }
            return Ok(i);
        }
        let mut s = source.clone();
        for field in Field::ALL {
            let buffer = device.buffer(source.field_len(field))?;
            s.set_field(field, buffer);
        }
        let index = self.entries.len();
        self.entries.push(Entry {
            scratch: s,
            pieces: Set::default(),
            active: false,
            index,
        });
        Ok(index)
    }

    /// The forward retained its pieces before its autorelease pool ended
    /// (`prefill_chunks.zig:71 submitted`).
    pub fn submitted(&mut self, index: usize) {
        self.entries[index].active = true;
        self.last = Some(index);
    }

    /// Waiting on the tail completes earlier buffers; inspect all of their
    /// failures before releasing inputs (`prefill_chunks.zig:77 drain`).
    ///
    /// # Errors
    /// [`Error::GpuFailed`] when any released piece reported a failure.
    pub fn drain(&mut self) -> Result<(), Error> {
        if let Some(i) = self.last {
            self.entries[i].pieces.wait_last();
        }
        let mut failed = self.failed;
        for e in &mut self.entries {
            if !e.active {
                continue;
            }
            if e.pieces.release_pieces().is_some() {
                failed = true;
            }
            e.active = false;
        }
        self.last = None;
        self.failed = failed;
        if self.failed {
            return Err(Error::GpuFailed);
        }
        Ok(())
    }

    /// Drains (ignoring failures) and drops every queued scratch layout
    /// (`prefill_chunks.zig:94 deinit`).
    pub fn deinit(&mut self) {
        let _ = self.drain();
        self.entries.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metal::commit::{Command, CommandBuffer, Status};
    use std::cell::{Cell, RefCell};
    use std::rc::{Rc, Weak};

    #[derive(Default)]
    struct Storage {
        bytes: usize,
        value: Cell<usize>,
        freed: Rc<Cell<bool>>,
    }

    impl Drop for Storage {
        fn drop(&mut self) {
            self.freed.set(true);
        }
    }

    #[derive(Clone)]
    struct TestBuffer(Rc<Storage>);

    impl ChunkBuffer for TestBuffer {
        fn length(&self) -> usize {
            self.0.bytes
        }
    }

    struct Job {
        inputs: [Weak<Storage>; 6],
        value: usize,
        completed: bool,
        bad: bool,
        releases: usize,
    }

    #[derive(Default)]
    struct TestState {
        flags: Vec<Rc<Cell<bool>>>,
        jobs: Vec<Job>,
        n: usize,
        waits: usize,
        allocations: usize,
        fail_alloc: usize,
        heads: usize,
        sum: usize,
    }

    impl TestState {
        fn complete(&mut self, last: usize) {
            for index in 0..=last {
                let mut bad = false;
                let mut all_live = true;
                let value;
                {
                    let job = &self.jobs[index];
                    if job.completed {
                        continue;
                    }
                    value = job.value;
                    for (i, w) in job.inputs.iter().enumerate() {
                        let Some(p) = w.upgrade() else {
                            all_live = false;
                            break;
                        };
                        if p.freed.get() || p.value.get() != job.value + i {
                            bad = true;
                        }
                    }
                }
                assert!(all_live, "input freed before completion");
                self.sum += value;
                let job = &mut self.jobs[index];
                job.bad = job.bad || bad;
                job.completed = true;
            }
        }
    }

    #[derive(Clone)]
    struct TestCommand {
        state: Rc<RefCell<TestState>>,
        index: usize,
    }

    impl CommandBuffer for TestCommand {
        fn retain(&self) -> Self {
            self.clone()
        }

        fn wait(&mut self) {
            let mut s = self.state.borrow_mut();
            s.waits += 1;
            s.complete(self.index);
        }

        fn failure(&self) -> Option<String> {
            let s = self.state.borrow();
            let j = &s.jobs[self.index];
            assert!(j.completed);
            if j.bad {
                Some("injected or overwritten input".to_string())
            } else {
                None
            }
        }

        fn release(&mut self) {
            let mut s = self.state.borrow_mut();
            s.jobs[self.index].releases += 1;
            assert_eq!(s.jobs[self.index].releases, 1);
        }

        fn status(&self) -> Status {
            let s = self.state.borrow();
            let j = &s.jobs[self.index];
            if !j.completed {
                Status::Committed
            } else if j.bad {
                Status::Error
            } else {
                Status::Completed
            }
        }
    }

    impl Command for TestCommand {
        type Queue = ();
        type Encoder = ();

        fn command_buffer(_queue: &()) -> Self {
            unreachable!("queue command buffers are created directly by the fake enqueue")
        }

        fn compute_serial(&self) {}

        fn end(_encoder: &mut ()) {}

        fn commit(&mut self) {}
    }

    struct TestDevice {
        state: Rc<RefCell<TestState>>,
    }

    impl ChunkDevice for TestDevice {
        type Buffer = TestBuffer;

        fn buffer(&self, bytes: usize) -> Result<TestBuffer, Error> {
            let mut s = self.state.borrow_mut();
            s.allocations += 1;
            if s.allocations == s.fail_alloc {
                return Err(Error::OutOfMemory);
            }
            let freed = Rc::new(Cell::new(false));
            s.flags.push(freed.clone());
            Ok(TestBuffer(Rc::new(Storage {
                bytes,
                value: Cell::new(0),
                freed,
            })))
        }
    }

    #[derive(Clone)]
    struct Scratch {
        fields: [TestBuffer; 6],
        gpu: usize,
    }

    impl Scratch {
        fn field(&self, f: Field) -> &TestBuffer {
            &self.fields[f as usize]
        }

        fn field_mut(&mut self, f: Field) -> &mut TestBuffer {
            &mut self.fields[f as usize]
        }
    }

    impl ChunkScratch for Scratch {
        type Buffer = TestBuffer;

        fn field_len(&self, field: Field) -> usize {
            self.field(field).length()
        }

        fn set_field(&mut self, field: Field, buffer: TestBuffer) {
            *self.field_mut(field) = buffer;
        }

        fn swap_fields(&mut self, other: &mut Self, field: Field) {
            std::mem::swap(self.field_mut(field), other.field_mut(field));
        }
    }

    fn source(d: &TestDevice, bytes: usize) -> Result<Scratch, Error> {
        let mut s = Scratch {
            fields: [
                d.buffer(bytes)?,
                d.buffer(bytes)?,
                d.buffer(bytes)?,
                d.buffer(bytes)?,
                d.buffer(bytes)?,
                d.buffer(bytes)?,
            ],
            gpu: 123,
        };
        // keep the local mutable binding without a lazy unused warning
        let _ = &mut s;
        Ok(s)
    }

    type B = Batch<Scratch, TestCommand>;

    fn enqueue(
        batch: &mut B,
        d: &TestDevice,
        s: &Scratch,
        value: usize,
        last: bool,
        bad: bool,
    ) -> Result<(), Error> {
        let idx = batch.prepare(d, s)?;
        let index = batch.entries[idx].index;
        {
            let entry = &mut batch.entries[idx];
            assert_eq!(entry.scratch.gpu, s.gpu);
            let mut inputs = Vec::with_capacity(6);
            for (i, field) in Field::ALL.iter().enumerate() {
                let b = entry.scratch.field_mut(*field);
                assert!(!Rc::ptr_eq(&b.0, &s.field(*field).0));
                b.0.value.set(value + i);
                inputs.push(Rc::downgrade(&b.0));
            }
            let state = d.state.clone();
            let index = {
                let mut st = state.borrow_mut();
                let jidx = st.n;
                st.jobs.push(Job {
                    inputs: inputs.try_into().expect("six inputs"),
                    value,
                    completed: false,
                    bad,
                    releases: 0,
                });
                st.n += 1;
                if needs_logits(last, false, false) {
                    st.heads += 1;
                }
                jidx
            };
            entry
                .pieces
                .append(&TestCommand { state, index })
                .expect("a chunk piece fits");
        }
        // suppress the unused `index` shim from upstream naming
        let _ = index;
        batch.submitted(idx);
        Ok(())
    }

    /// Mirrors `metal/prefill_chunks_test.zig:118`: sixteen queued chunks keep
    /// immutable inputs and need one head and one final wait.
    #[test]
    fn sixteen_queued_chunks_keep_immutable_inputs_and_need_one_head_and_one_final_wait() {
        for count in [1usize, 2, 16, 17, 64, 128] {
            let state = Rc::new(RefCell::new(TestState::default()));
            let d = TestDevice {
                state: state.clone(),
            };
            let s = source(&d, 16).unwrap();
            let mut batch = B::default();
            for i in 0..count {
                enqueue(&mut batch, &d, &s, i + 1, i + 1 == count, false).unwrap();
            }
            assert_eq!(state.borrow().waits, 0);
            batch.drain().unwrap();
            assert_eq!(state.borrow().waits, 1);
            assert_eq!(state.borrow().heads, 1);
            assert_eq!(state.borrow().sum, count * (count + 1) / 2);
            batch.deinit();
            assert_eq!(state.borrow().waits, 1);
            let st = state.borrow();
            assert!(st.jobs[..st.n].iter().all(|j| j.releases == 1));
            drop(st);
            drop(s);
            assert!(state.borrow().flags.iter().all(|f| f.get()));
        }
    }

    /// Mirrors `metal/prefill_chunks_test.zig:140`: feature and cache
    /// callbacks read only completed chunks.
    #[test]
    fn feature_and_cache_callbacks_read_only_completed_chunks() {
        let state = Rc::new(RefCell::new(TestState::default()));
        let d = TestDevice {
            state: state.clone(),
        };
        let s = source(&d, 16).unwrap();
        let mut batch = B::default();
        for i in 0..16usize {
            enqueue(&mut batch, &d, &s, i + 1, i == 15, false).unwrap();
            if needs_read(i == 15, i == 3, i == 9) {
                batch.drain().unwrap();
                let st = state.borrow();
                assert!(st.jobs[..st.n].iter().all(|j| j.completed));
            }
        }
        assert_eq!(state.borrow().waits, 3);
        assert_eq!(state.borrow().heads, 1);
        assert!(needs_logits(false, true, false) && needs_logits(false, false, true));
        batch.deinit();
        drop(s);
        assert!(state.borrow().flags.iter().all(|f| f.get()));
    }

    /// Mirrors `metal/prefill_chunks_test.zig:159`: cancellation and encoder
    /// errors drain before freeing any input.
    #[test]
    fn cancellation_and_encoder_errors_drain_before_freeing_any_input() {
        let state = Rc::new(RefCell::new(TestState::default()));
        let d = TestDevice {
            state: state.clone(),
        };
        let s = source(&d, 16).unwrap();
        let mut batch = B::default();
        enqueue(&mut batch, &d, &s, 1, false, false).unwrap();
        enqueue(&mut batch, &d, &s, 2, false, false).unwrap();
        let _ = batch.prepare(&d, &s).unwrap();
        batch.deinit();
        assert_eq!(state.borrow().waits, 1);
        assert_eq!(state.borrow().sum, 3);
        {
            let st = state.borrow();
            assert!(
                st.jobs[..st.n]
                    .iter()
                    .all(|j| j.completed && j.releases == 1)
            );
        }
        drop(s);
        assert!(state.borrow().flags.iter().all(|f| f.get()));
    }

    /// Mirrors `metal/prefill_chunks_test.zig:177`: early device failure stays
    /// sticky even when the last command succeeds.
    #[test]
    fn early_device_failure_stays_sticky_even_when_the_last_command_succeeds() {
        for poll in [false, true] {
            let state = Rc::new(RefCell::new(TestState::default()));
            let d = TestDevice {
                state: state.clone(),
            };
            let s = source(&d, 16).unwrap();
            let mut batch = B::default();
            enqueue(&mut batch, &d, &s, 1, false, true).unwrap();
            enqueue(&mut batch, &d, &s, 2, true, false).unwrap();
            if poll {
                state.borrow_mut().complete(0);
                assert_eq!(batch.prepare(&d, &s).err(), Some(Error::GpuFailed));
            } else {
                assert_eq!(batch.drain().err(), Some(Error::GpuFailed));
            }
            assert_eq!(batch.prepare(&d, &s).err(), Some(Error::GpuFailed));
            batch.deinit();
            {
                let st = state.borrow();
                assert!(
                    st.jobs[..st.n]
                        .iter()
                        .all(|j| j.completed && j.releases == 1)
                );
            }
            drop(s);
            assert!(state.borrow().flags.iter().all(|f| f.get()));
        }
    }

    /// Mirrors `metal/prefill_chunks_test.zig:216`: completed metadata is
    /// reused and grown without another wait.
    #[test]
    fn completed_metadata_is_reused_and_grown_without_another_wait() {
        let state = Rc::new(RefCell::new(TestState::default()));
        let d = TestDevice {
            state: state.clone(),
        };
        let small = source(&d, 16).unwrap();
        let large = source(&d, 64).unwrap();
        let mut batch = B::default();
        enqueue(&mut batch, &d, &small, 1, false, false).unwrap();
        state.borrow_mut().complete(0);
        enqueue(&mut batch, &d, &large, 2, true, false).unwrap();
        assert_eq!(batch.entries.len(), 1);
        for field in Field::ALL {
            assert_eq!(batch.entries[0].scratch.field_len(field), 64);
        }
        assert_eq!(state.borrow().waits, 0);
        batch.drain().unwrap();
        assert_eq!(state.borrow().waits, 1);
        batch.deinit();
        drop(small);
        drop(large);
        assert!(state.borrow().flags.iter().all(|f| f.get()));
    }

    /// Port-added (labelled): `needs_logits`/`needs_read` truth tables and the
    /// upstream six-field order.
    #[test]
    fn port_added_field_order_and_needs_truth_tables() {
        assert_eq!(
            INPUT_FIELDS,
            ["ids", "pos", "seg_of", "segs", "conv_segs", "conv_dyn_segs"]
        );
        for (last, all, draw) in [(false, false, false), (true, false, false)] {
            assert_eq!(needs_logits(last, all, draw), last);
        }
        assert!(needs_logits(false, true, false));
        assert!(needs_logits(false, false, true));
        assert!(!needs_read(false, false, false));
        assert!(needs_read(true, false, false));
        assert!(needs_read(false, true, false));
        assert!(needs_read(false, false, true));
    }
}
