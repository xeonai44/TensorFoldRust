//! Inference scratch has one stable device allocation; slices are checked
//! before a kernel can see them.
//!
//! Port of `zig/src/families/qwen4/arena.zig` (148 lines). The arena is
//! generic over the device backend through the [`Backend`] trait (upstream's
//! `comptime B: type` with its `B.Buffer` / `B.allocate` / ... declarations;
//! the optional `scratchAlignment` is the trait's default method).

/// Head rows are selected before allocating logits; all keeps
/// verification and prompt-logprob callers unchanged (upstream
/// arena.zig:4 HeadRows).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeadRows {
    All,
    Last,
    Window(Range),
}

/// A row span (upstream `HeadRows.Range`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Range {
    pub start: usize,
    pub count: usize,
}

impl HeadRows {
    /// The rows the selection names, checked against the reply's rows
    /// (upstream arena.zig:9 range).
    pub fn range(self, rows: usize) -> Result<Range, ArenaError> {
        if rows == 0 {
            return Err(ArenaError::Qwen4HeadRows);
        }
        let r = match self {
            HeadRows::All => Range { start: 0, count: rows },
            HeadRows::Last => Range {
                start: rows - 1,
                count: 1,
            },
            HeadRows::Window(r) => r,
        };
        if r.count == 0 || r.start > rows || r.count > rows - r.start {
            return Err(ArenaError::Qwen4HeadRows);
        }
        Ok(r)
    }
}

/// An arena tensor's element kind (upstream arena.zig:20 Kind).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Bf16,
    F32,
    I32,
}

impl Kind {
    /// The bytes an element takes.
    pub fn bytes(self) -> usize {
        match self {
            Kind::Bf16 => 2,
            Kind::F32 | Kind::I32 => 4,
        }
    }
}

/// The arena's refusals (upstream's per-call error sets, one enum).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArenaError {
    Qwen4HeadRows,
    Qwen4RouterExtent,
    Qwen4TensorRow,
    Qwen4ScratchEmpty,
    Qwen4ScratchBudget,
    Qwen4ScratchAlignment,
    Qwen4TensorShape,
    Qwen4ScratchFull,
    Qwen4ScratchMark,
    /// A size arithmetic overflow (upstream's `error.Overflow` from the
    /// checked multiplies).
    Overflow,
}

impl std::fmt::Display for ArenaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            ArenaError::Qwen4HeadRows => "Qwen4HeadRows",
            ArenaError::Qwen4RouterExtent => "Qwen4RouterExtent",
            ArenaError::Qwen4TensorRow => "Qwen4TensorRow",
            ArenaError::Qwen4ScratchEmpty => "Qwen4ScratchEmpty",
            ArenaError::Qwen4ScratchBudget => "Qwen4ScratchBudget",
            ArenaError::Qwen4ScratchAlignment => "Qwen4ScratchAlignment",
            ArenaError::Qwen4TensorShape => "Qwen4TensorShape",
            ArenaError::Qwen4ScratchFull => "Qwen4ScratchFull",
            ArenaError::Qwen4ScratchMark => "Qwen4ScratchMark",
            ArenaError::Overflow => "Overflow",
        })
    }
}

impl std::error::Error for ArenaError {}

/// The device the arena allocates from (upstream's `comptime B: type` and
/// the declarations it must carry).
pub trait Backend {
    /// The backend's buffer handle (upstream `B.Buffer`).
    type Buffer: Clone;

    /// The backend's failure (a drain's, say).
    type Error;

    /// The device bytes an allocation of `n` really takes (upstream
    /// `B.allocationBytes`).
    fn allocation_bytes(n: usize) -> u64;

    /// Allocate `n` bytes.
    fn allocate(&mut self, n: usize) -> Self::Buffer;

    /// The scratch descriptor's alignment, when the backend declares one
    /// (upstream's optional `scratchAlignment`; 16 otherwise).
    fn scratch_alignment(&self) -> Option<usize> {
        None
    }

    /// Wait for every in-flight use to finish.
    fn drain(&mut self) -> Result<(), Self::Error>;

    /// Free the buffer.
    fn release(&mut self, buffer: Self::Buffer);
}

/// One checked slice of the arena's allocation (upstream arena.zig:31
/// Tensor).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tensor<Buf> {
    pub buffer: Buf,
    pub offset: usize,
    pub rows: usize,
    pub width: usize,
    pub kind: Kind,
    /// Independent byte extent of an arena allocation, including narrowed
    /// row views.
    pub allocation_bytes: usize,
}

impl<Buf: Clone> Tensor<Buf> {
    /// The tensor's own byte extent.
    pub fn bytes(&self) -> Result<usize, ArenaError> {
        self.rows
            .checked_mul(self.width)
            .and_then(|n| n.checked_mul(self.kind.bytes()))
            .ok_or(ArenaError::Overflow)
    }

    /// The element count the allocation holds, if it matches the tensor's
    /// logical extent inside the buffer (upstream arena.zig:42
    /// allocatedElements).
    pub fn allocated_elements(&self, buffer_bytes: usize) -> Result<u32, ArenaError> {
        if self.offset > buffer_bytes
            || self.allocation_bytes > buffer_bytes - self.offset
            || self.bytes()? != self.allocation_bytes
        {
            return Err(ArenaError::Qwen4RouterExtent);
        }
        if self.allocation_bytes % self.kind.bytes() != 0 {
            return Err(ArenaError::Qwen4RouterExtent);
        }
        u32::try_from(self.allocation_bytes / self.kind.bytes())
            .map_err(|_| ArenaError::Qwen4RouterExtent)
    }

    /// One row (upstream arena.zig:46 row).
    pub fn row(&self, index: usize) -> Result<Tensor<Buf>, ArenaError> {
        self.sub_rows(index, 1)
    }

    /// A row range (upstream arena.zig:49 subRows): the offsets multiply
    /// checked, the extent narrowed when the tensor owns one.
    pub fn sub_rows(&self, start: usize, count: usize) -> Result<Tensor<Buf>, ArenaError> {
        if count == 0 || start > self.rows || count > self.rows - start {
            return Err(ArenaError::Qwen4TensorRow);
        }
        let stride = self
            .width
            .checked_mul(self.kind.bytes())
            .ok_or(ArenaError::Overflow)?;
        let skip = start.checked_mul(stride).ok_or(ArenaError::Overflow)?;
        let len = count.checked_mul(stride).ok_or(ArenaError::Overflow)?;
        if self.allocation_bytes != 0
            && (skip > self.allocation_bytes || len > self.allocation_bytes - skip)
        {
            return Err(ArenaError::Qwen4RouterExtent);
        }
        let mut out = self.clone();
        out.offset = self
            .offset
            .checked_add(skip)
            .ok_or(ArenaError::Overflow)?;
        out.rows = count;
        if self.allocation_bytes != 0 {
            out.allocation_bytes = len;
        }
        Ok(out)
    }
}

/// The one scratch allocation the round carves (upstream arena.zig:28
/// Arena).
pub struct Arena<'a, B: Backend> {
    pub backend: &'a mut B,
    pub buffer: B::Buffer,
    pub capacity: usize,
    pub alignment: usize,
    pub used: usize,
    pub peak: usize,
}

impl<'a, B: Backend> Arena<'a, B> {
    /// Open the arena over a fresh allocation, refusing an empty one, a
    /// budget overrun and a bad alignment (upstream arena.zig:68 open).
    pub fn open(backend: &'a mut B, bytes: usize, budget: u64) -> Result<Arena<'a, B>, ArenaError> {
        if bytes == 0 {
            return Err(ArenaError::Qwen4ScratchEmpty);
        }
        if B::allocation_bytes(bytes) > budget {
            return Err(ArenaError::Qwen4ScratchBudget);
        }
        let alignment = backend.scratch_alignment().unwrap_or(16);
        if !alignment.is_power_of_two() || alignment < 16 {
            return Err(ArenaError::Qwen4ScratchAlignment);
        }
        let buffer = backend.allocate(bytes);
        Ok(Arena {
            backend,
            buffer,
            capacity: bytes,
            alignment,
            used: 0,
            peak: 0,
        })
    }

    /// Drain the device, then release (upstream arena.zig:75 close). A
    /// failed drain keeps the buffer live for a retry.
    pub fn close(&mut self) -> Result<(), B::Error> {
        self.backend.drain()?;
        self.backend.release(self.buffer.clone());
        Ok(())
    }

    /// Carve `rows` x `width` elements, aligned (upstream arena.zig:80
    /// take).
    pub fn take(&mut self, rows: usize, width: usize, kind: Kind) -> Result<Tensor<B::Buffer>, ArenaError> {
        if rows == 0 || width == 0 {
            return Err(ArenaError::Qwen4TensorShape);
        }
        let n = rows
            .checked_mul(width)
            .and_then(|n| n.checked_mul(kind.bytes()))
            .ok_or(ArenaError::Overflow)?;
        let mask = self.alignment - 1;
        let start = self
            .used
            .checked_add(mask)
            .ok_or(ArenaError::Overflow)?
            & !mask;
        if start > self.capacity || n > self.capacity - start {
            return Err(ArenaError::Qwen4ScratchFull);
        }
        self.used = start + n;
        self.peak = self.peak.max(self.used);
        Ok(Tensor {
            buffer: self.buffer.clone(),
            offset: start,
            rows,
            width,
            kind,
            allocation_bytes: n,
        })
    }

    /// All earlier users must already be encoded on this owner's queue
    /// before their ranges are reused (upstream arena.zig:91 rewind).
    pub fn rewind(&mut self, mark: usize) -> Result<(), ArenaError> {
        if mark > self.used {
            return Err(ArenaError::Qwen4ScratchMark);
        }
        self.used = mark;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The minimal backend the upstream walks use: the buffer is a usize.
    #[derive(Default)]
    struct Plain {
        alignment: Option<usize>,
    }

    impl Backend for Plain {
        type Buffer = usize;
        type Error = std::convert::Infallible;
        fn allocation_bytes(n: usize) -> u64 {
            n as u64
        }
        fn allocate(&mut self, n: usize) -> usize {
            n
        }
        fn scratch_alignment(&self) -> Option<usize> {
            self.alignment
        }
        fn drain(&mut self) -> Result<(), Self::Error> {
            Ok(())
        }
        fn release(&mut self, _buffer: usize) {}
    }

    #[test]
    fn router_bindings_check_logical_slices_separately_from_the_allocation() {
        // upstream arena.zig:98's test
        let valid: Tensor<u8> = Tensor {
            buffer: 0,
            offset: 32,
            rows: 2,
            width: 256,
            kind: Kind::Bf16,
            allocation_bytes: 1024,
        };
        assert_eq!(valid.allocated_elements(1056), Ok(512));
        assert_eq!(valid.allocated_elements(1055), Err(ArenaError::Qwen4RouterExtent));
        let mut short = valid.clone();
        short.allocation_bytes -= 2;
        assert_eq!(short.allocated_elements(4096), Err(ArenaError::Qwen4RouterExtent));
        assert_eq!(short.sub_rows(1, 1), Err(ArenaError::Qwen4RouterExtent));
        let last = valid.row(1).unwrap();
        assert_eq!(last.allocated_elements(1056), Ok(256));
        assert_eq!(last.allocation_bytes, 512);
    }

    #[test]
    fn routed_element_counts_use_the_tensor_dtype_and_reject_partial_elements() {
        // upstream arena.zig:114's test
        let mut pick: Tensor<u8> = Tensor {
            buffer: 0,
            offset: 16,
            rows: 3,
            width: 8,
            kind: Kind::I32,
            allocation_bytes: 96,
        };
        assert_eq!(pick.allocated_elements(112), Ok(24));
        pick.allocation_bytes -= 1;
        assert_eq!(pick.allocated_elements(112), Err(ArenaError::Qwen4RouterExtent));
    }

    #[test]
    fn scratch_ranges_respect_an_explicit_backend_descriptor_alignment_when_allocation_rewinds() {
        // upstream arena.zig:124's test
        let mut backend = Plain {
            alignment: Some(256),
        };
        let mut a = Arena::open(&mut backend, 512, 512).unwrap();
        assert_eq!(a.take(1, 4, Kind::Bf16).unwrap().offset, 0);
        let mark = a.used;
        assert_eq!(a.take(1, 2, Kind::F32).unwrap().offset, 256);
        assert_eq!(a.take(1, 1, Kind::F32), Err(ArenaError::Qwen4ScratchFull));
        a.rewind(mark).unwrap();
        assert_eq!(a.take(1, 1, Kind::Bf16).unwrap().offset, 256);
    }

    #[test]
    fn the_selection_and_open_gates_refuse_their_bad_shapes() {
        assert_eq!(HeadRows::All.range(4), Ok(Range { start: 0, count: 4 }));
        assert_eq!(HeadRows::Last.range(4), Ok(Range { start: 3, count: 1 }));
        assert_eq!(
            HeadRows::Window(Range { start: 1, count: 2 }).range(4),
            Ok(Range { start: 1, count: 2 })
        );
        assert_eq!(HeadRows::All.range(0), Err(ArenaError::Qwen4HeadRows));
        assert_eq!(
            HeadRows::Window(Range { start: 3, count: 2 }).range(4),
            Err(ArenaError::Qwen4HeadRows)
        );
        let mut backend = Plain::default();
        assert_eq!(
            Arena::open(&mut backend, 0, 1).err(),
            Some(ArenaError::Qwen4ScratchEmpty)
        );
        assert_eq!(
            Arena::open(&mut backend, 8, 7).err(),
            Some(ArenaError::Qwen4ScratchBudget)
        );
        let mut small = Plain {
            alignment: Some(8),
        };
        assert_eq!(
            Arena::open(&mut small, 8, 8).err(),
            Some(ArenaError::Qwen4ScratchAlignment)
        );
    }

    /// The upstream fixture's backend: allocation and liveness counters and a
    /// plantable drain failure (shared cells, since the arena holds the
    /// backend mutably for its life where upstream's pointer aliases it).
    #[derive(Default, Clone)]
    struct Counters {
        allocs: std::rc::Rc<std::cell::Cell<usize>>,
        live: std::rc::Rc<std::cell::Cell<usize>>,
        fail_drain: std::rc::Rc<std::cell::Cell<bool>>,
    }

    #[derive(Default)]
    struct Fixture {
        c: Counters,
    }

    #[derive(Debug, PartialEq, Eq)]
    enum DrainError {
        PlantedDrain,
    }

    impl Backend for Fixture {
        type Buffer = usize;
        type Error = DrainError;
        fn allocation_bytes(n: usize) -> u64 {
            n as u64
        }
        fn allocate(&mut self, n: usize) -> usize {
            self.c.allocs.set(self.c.allocs.get() + 1);
            self.c.live.set(self.c.live.get() + 1);
            n
        }
        fn drain(&mut self) -> Result<(), DrainError> {
            if self.c.fail_drain.get() {
                Err(DrainError::PlantedDrain)
            } else {
                Ok(())
            }
        }
        fn release(&mut self, _buffer: usize) {
            self.c.live.set(self.c.live.get() - 1);
        }
    }

    #[test]
    fn requested_head_rows_logits_allocate_only_the_selected_window_and_reject_overflow() {
        // upstream arena_test.zig:6's test
        let mut backend = Fixture::default();
        let mut scratch = Arena::open(&mut backend, 16 * 32 * 2, 16 * 32 * 2).unwrap();
        let window = HeadRows::Window(Range { start: 5, count: 2 }).range(16).unwrap();
        let logits = scratch.take(window.count, 32, Kind::Bf16).unwrap();
        assert_eq!(logits.bytes(), Ok(128));
        assert_eq!(scratch.used, 128);
        assert_eq!(HeadRows::Last.range(16).unwrap().count, 1);
        assert_eq!(HeadRows::All.range(0), Err(ArenaError::Qwen4HeadRows));
        assert_eq!(
            HeadRows::Window(Range { start: 1, count: usize::MAX }).range(16),
            Err(ArenaError::Qwen4HeadRows)
        );
        scratch.close().unwrap();
    }

    #[test]
    fn scratch_checked_slices_row_offsets_refused_requests_and_queue_ordered_reuse() {
        // upstream arena_test.zig:19's test
        let mut backend = Fixture::default();
        let counters = backend.c.clone();
        assert_eq!(
            Arena::open(&mut backend, 256, 0).err(),
            Some(ArenaError::Qwen4ScratchBudget)
        );
        assert_eq!(counters.allocs.get(), 0);
        let mut scratch = Arena::open(&mut backend, 256, 256).unwrap();
        let first = scratch.take(3, 7, Kind::Bf16).unwrap();
        let second = scratch.take(2, 5, Kind::F32).unwrap();
        assert_eq!(first.offset, 0);
        assert_eq!(second.offset, 48);
        assert!(first.offset + first.bytes().unwrap() <= second.offset);
        assert_eq!(first.row(2).unwrap().offset, 28);
        assert_eq!(first.row(2).unwrap().rows, 1);
        assert_eq!(first.row(3), Err(ArenaError::Qwen4TensorRow));
        let before = scratch.used;
        assert_eq!(
            scratch.take(128, 5120, Kind::Bf16),
            Err(ArenaError::Qwen4ScratchFull)
        );
        assert_eq!(scratch.used, before);
        assert_eq!(
            scratch.take(usize::MAX, 2, Kind::Bf16),
            Err(ArenaError::Overflow)
        );
        assert_eq!(scratch.used, before);
        assert_eq!(scratch.rewind(before + 1), Err(ArenaError::Qwen4ScratchMark));
        scratch.rewind(0).unwrap();
        let reused = scratch.take(4, 32, Kind::Bf16).unwrap();
        assert_eq!(reused.offset, 0);
        assert_eq!(scratch.peak, 256);
        counters.fail_drain.set(true);
        assert_eq!(scratch.close(), Err(DrainError::PlantedDrain));
        assert_eq!(counters.live.get(), 1);
        counters.fail_drain.set(false);
        scratch.close().unwrap();
        assert_eq!(counters.live.get(), 0);
    }
}
