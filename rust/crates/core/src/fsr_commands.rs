//! Command ownership for cold-storage cuts. Every submitted consumer drains
//! before its storage is reused.
//!
//! Port of `zig/src/core/fsr/commands.zig` (90 lines). Upstream's `M` is the
//! Metal module; the port is generic over [`Metal`] and [`Fence`], and the
//! metal crate's instantiation waits on an owning command-pass redesign (its
//! encoders borrow their command buffer, where upstream reassigns the encoder
//! to a new buffer inside `pause`/`overlap`; ADR-034).

/// The Metal declarations the command owner uses (upstream's `M`).
///
/// `CommandBuffer`'s `Clone` is Metal's `retain` and its drop is `release`;
/// `SERIAL` is upstream's `.serial` dispatch type.
pub trait Metal {
    type CommandBuffer: Clone;
    type Encoder;
    type Queue;
    type Dispatch: Copy;

    const SERIAL: Self::Dispatch;

    fn command_buffer(queue: &Self::Queue) -> Self::CommandBuffer;
    fn compute(buffer: &Self::CommandBuffer, mode: Self::Dispatch) -> Self::Encoder;
    fn commit(buffer: &Self::CommandBuffer);
    fn wait(buffer: &Self::CommandBuffer);
    fn gpu_seconds(buffer: &Self::CommandBuffer) -> f64;
    /// The buffer's failure message, if any (upstream's `?anyerror`).
    fn failure(buffer: &Self::CommandBuffer) -> Option<String>;
    fn end(encoder: &mut Self::Encoder);
}

/// A GPU fence the overlap orders around the cut (upstream's `fence:
/// anytype`).
pub trait Fence<E> {
    fn update(&self, encoder: &E);
    fn wait(&self, encoder: &E);
}

/// The command owner's refusals (upstream's inferred set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommandsError {
    NoActiveCommandBuffer,
    ForecastStillInFlight,
    GpuFailed,
}

impl std::fmt::Display for CommandsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            CommandsError::NoActiveCommandBuffer => "NoActiveCommandBuffer",
            CommandsError::ForecastStillInFlight => "ForecastStillInFlight",
            CommandsError::GpuFailed => "GpuFailed",
        })
    }
}

impl std::error::Error for CommandsError {}

/// The active and pending command buffers of one encode (commands.zig:7).
pub struct Commands<M: Metal> {
    active: Option<M::CommandBuffer>,
    pending: Option<M::CommandBuffer>,
    mode: M::Dispatch,
    seconds: f64,
    waits: usize,
}

impl<M: Metal> Default for Commands<M> {
    fn default() -> Self {
        Commands {
            active: None,
            pending: None,
            mode: M::SERIAL,
            seconds: 0.0,
            waits: 0,
        }
    }
}

impl<M: Metal> Commands<M> {
    pub fn new() -> Self {
        Self::default()
    }

    /// Open the encoder on `buffer` (commands.zig:13 begin).
    ///
    /// # Panics
    /// When a command buffer is already active.
    pub fn begin(&mut self, buffer: M::CommandBuffer, mode: M::Dispatch) -> M::Encoder {
        assert!(self.active.is_none(), "one active command buffer at a time");
        let encoder = M::compute(&buffer, mode);
        self.active = Some(buffer);
        self.mode = mode;
        encoder
    }

    /// Wait one buffer and charge its GPU span (commands.zig:20 wait).
    fn wait(&mut self, buffer: &M::CommandBuffer) -> Result<(), CommandsError> {
        M::wait(buffer);
        self.waits += 1;
        self.seconds += M::gpu_seconds(buffer);
        if M::failure(buffer).is_some() {
            return Err(CommandsError::GpuFailed);
        }
        Ok(())
    }

    /// Join the pending buffer (commands.zig:27 join); its release is the
    /// owned buffer's drop.
    fn join(&mut self) -> Result<(), CommandsError> {
        if let Some(buffer) = self.pending.take() {
            self.wait(&buffer)?;
        }
        Ok(())
    }

    /// Close the active encoder, wait for both buffers and reopen on a fresh
    /// one. Joining both detects an earlier asynchronous failure even when
    /// the last buffer succeeded (commands.zig:36 pause).
    ///
    /// # Errors
    /// [`CommandsError::NoActiveCommandBuffer`] with nothing active, or the
    /// first GPU failure.
    pub fn pause(
        &mut self,
        queue: &M::Queue,
        encoder: &mut M::Encoder,
    ) -> Result<(), CommandsError> {
        let buffer = self
            .active
            .take()
            .ok_or(CommandsError::NoActiveCommandBuffer)?;
        M::end(encoder);
        M::commit(&buffer);
        let mut failure = self.join().err();
        if let Err(err) = self.wait(&buffer) {
            failure.get_or_insert(err);
        }
        if let Some(err) = failure {
            return Err(err);
        }
        *encoder = self.begin(M::command_buffer(queue), self.mode);
        Ok(())
    }

    /// Submit the active buffer before starting a forecast reader in
    /// disjoint, unleased slots (commands.zig:53 overlap).
    ///
    /// # Errors
    /// [`CommandsError::ForecastStillInFlight`] with an unsettled pending
    /// buffer, or [`CommandsError::NoActiveCommandBuffer`].
    pub fn overlap(
        &mut self,
        queue: &M::Queue,
        encoder: &mut M::Encoder,
        fence: &impl Fence<M::Encoder>,
    ) -> Result<(), CommandsError> {
        if self.pending.is_some() {
            return Err(CommandsError::ForecastStillInFlight);
        }
        let buffer = self
            .active
            .take()
            .ok_or(CommandsError::NoActiveCommandBuffer)?;
        fence.update(encoder);
        M::end(encoder);
        self.pending = Some(buffer.clone());
        M::commit(&buffer);
        *encoder = self.begin(M::command_buffer(queue), self.mode);
        fence.wait(encoder);
        Ok(())
    }

    /// End the encoder and return the actual active buffer, which can differ
    /// from the one opened before a cut (commands.zig:67 end).
    ///
    /// # Errors
    /// [`CommandsError::NoActiveCommandBuffer`].
    pub fn end(&mut self, encoder: M::Encoder) -> Result<M::CommandBuffer, CommandsError> {
        let buffer = self
            .active
            .take()
            .ok_or(CommandsError::NoActiveCommandBuffer)?;
        let mut encoder = encoder;
        M::end(&mut encoder);
        Ok(buffer)
    }

    /// Drop the unsubmitted encoder and join every submitted reader
    /// (commands.zig:75 abort).
    pub fn abort(&mut self, encoder: M::Encoder) {
        if self.active.is_some() {
            self.active = None;
            let mut encoder = encoder;
            M::end(&mut encoder);
        }
        let _ = self.join();
    }

    /// The waited GPU seconds since the last call, after joining
    /// (commands.zig:83 completed).
    ///
    /// # Errors
    /// The first GPU failure while joining.
    pub fn completed(&mut self) -> Result<f64, CommandsError> {
        self.join()?;
        let seconds = self.seconds;
        self.seconds = 0.0;
        Ok(seconds)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    /// Upstream's Fake records (commands_test.zig:5): one entry per buffer.
    #[derive(Clone, Default)]
    struct Record {
        opened: bool,
        ended: bool,
        committed: bool,
        waited: bool,
        failed: bool,
        refs: i32,
        fence_update: bool,
        fence_wait: bool,
    }

    struct Gpu {
        records: Vec<Record>,
        used: usize,
    }

    impl Default for Gpu {
        fn default() -> Self {
            Gpu {
                records: vec![Record::default(); 12],
                used: 0,
            }
        }
    }

    /// A command buffer handle: a reference count over the shared records
    /// (upstream's retain/release pair).
    struct FakeBuffer(Rc<RefCell<Gpu>>, usize);

    impl Clone for FakeBuffer {
        fn clone(&self) -> Self {
            self.0.borrow_mut().records[self.1].refs += 1;
            FakeBuffer(self.0.clone(), self.1)
        }
    }

    impl Drop for FakeBuffer {
        fn drop(&mut self) {
            self.0.borrow_mut().records[self.1].refs -= 1;
        }
    }

    struct FakeQueue(Rc<RefCell<Gpu>>);

    struct FakeEncoder(Rc<RefCell<Gpu>>, usize);

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Dispatch {
        Serial,
        Concurrent,
    }

    struct FakeFence;

    struct FakeMetal;

    impl Metal for FakeMetal {
        type CommandBuffer = FakeBuffer;
        type Encoder = FakeEncoder;
        type Queue = FakeQueue;
        type Dispatch = Dispatch;
        const SERIAL: Dispatch = Dispatch::Serial;

        fn command_buffer(queue: &FakeQueue) -> FakeBuffer {
            let mut gpu = queue.0.borrow_mut();
            let id = gpu.used;
            gpu.used += 1;
            gpu.records[id].refs = 1;
            FakeBuffer(queue.0.clone(), id)
        }
        fn compute(buffer: &FakeBuffer, _mode: Dispatch) -> FakeEncoder {
            let mut gpu = buffer.0.borrow_mut();
            assert!(!gpu.records[buffer.1].opened);
            gpu.records[buffer.1].opened = true;
            FakeEncoder(buffer.0.clone(), buffer.1)
        }
        fn commit(buffer: &FakeBuffer) {
            let mut gpu = buffer.0.borrow_mut();
            assert!(gpu.records[buffer.1].ended && !gpu.records[buffer.1].committed);
            gpu.records[buffer.1].committed = true;
        }
        fn wait(buffer: &FakeBuffer) {
            let mut gpu = buffer.0.borrow_mut();
            assert!(gpu.records[buffer.1].committed);
            gpu.records[buffer.1].waited = true;
        }
        fn gpu_seconds(_buffer: &FakeBuffer) -> f64 {
            1.0
        }
        fn failure(buffer: &FakeBuffer) -> Option<String> {
            buffer.0.borrow().records[buffer.1]
                .failed
                .then(|| "failed".to_owned())
        }
        fn end(encoder: &mut FakeEncoder) {
            let mut gpu = encoder.0.borrow_mut();
            assert!(gpu.records[encoder.1].opened && !gpu.records[encoder.1].ended);
            gpu.records[encoder.1].ended = true;
        }
    }

    impl Fence<FakeEncoder> for FakeFence {
        fn update(&self, encoder: &FakeEncoder) {
            let mut gpu = encoder.0.borrow_mut();
            assert!(gpu.records[encoder.1].opened && !gpu.records[encoder.1].ended);
            gpu.records[encoder.1].fence_update = true;
        }
        fn wait(&self, encoder: &FakeEncoder) {
            let mut gpu = encoder.0.borrow_mut();
            assert!(gpu.records[encoder.1].opened && !gpu.records[encoder.1].ended);
            gpu.records[encoder.1].fence_wait = true;
        }
    }

    /// Upstream's walk (commands_test.zig:64): cuts end the actual buffer,
    /// preserve order and surface an earlier asynchronous failure.
    #[test]
    fn cuts_end_the_actual_buffer_preserve_order_and_surface_an_earlier_asynchronous_failure() {
        let gpu = Rc::new(RefCell::new(Gpu::default()));
        let queue = FakeQueue(gpu.clone());
        let mut commands = Commands::<FakeMetal>::new();
        let mut enc = commands.begin(FakeMetal::command_buffer(&queue), Dispatch::Serial);
        commands.pause(&queue, &mut enc).unwrap();
        assert!(gpu.borrow().records[0].waited);
        commands.overlap(&queue, &mut enc, &FakeFence).unwrap();
        assert!(gpu.borrow().records[1].fence_update);
        assert!(gpu.borrow().records[2].fence_wait);
        assert!(gpu.borrow().records[1].committed && !gpu.borrow().records[1].waited);
        gpu.borrow_mut().records[1].failed = true;
        assert_eq!(
            commands.pause(&queue, &mut enc),
            Err(CommandsError::GpuFailed)
        );
        assert!(gpu.borrow().records[1].waited && gpu.borrow().records[2].waited);
        assert_eq!(gpu.borrow().records[1].refs, 0);
        commands.abort(enc);
        let mut enc = commands.begin(FakeMetal::command_buffer(&queue), Dispatch::Concurrent);
        commands.pause(&queue, &mut enc).unwrap();
        let last = commands.end(enc).unwrap();
        assert_eq!(last.1, 4);
        FakeMetal::commit(&last);
        FakeMetal::wait(&last);
        assert_eq!(commands.completed().unwrap(), 4.0);
        let enc = commands.begin(FakeMetal::command_buffer(&queue), Dispatch::Serial);
        commands.abort(enc);
        assert!(gpu.borrow().records[5].ended && !gpu.borrow().records[5].committed);
    }

    /// One unwritten-encoder walk: no active buffer refuses.
    #[test]
    fn pause_overlap_and_end_need_an_active_buffer() {
        let gpu = Rc::new(RefCell::new(Gpu::default()));
        let queue = FakeQueue(gpu.clone());
        let mut commands = Commands::<FakeMetal>::new();
        let mut encoder = FakeEncoder(gpu.clone(), 0);
        assert_eq!(
            commands.pause(&queue, &mut encoder),
            Err(CommandsError::NoActiveCommandBuffer)
        );
        assert_eq!(
            commands.overlap(&queue, &mut encoder, &FakeFence),
            Err(CommandsError::NoActiveCommandBuffer)
        );
        assert!(matches!(
            commands.end(encoder),
            Err(CommandsError::NoActiveCommandBuffer)
        ));
    }

    /// Overlap keeps the cut buffer pending until a pause drains it, and a
    /// second overlap refuses while it is in flight.
    #[test]
    fn an_overlap_holds_the_cut_buffer_until_it_is_joined() {
        let gpu = Rc::new(RefCell::new(Gpu::default()));
        let queue = FakeQueue(gpu.clone());
        let mut commands = Commands::<FakeMetal>::new();
        let mut encoder = commands.begin(FakeMetal::command_buffer(&queue), Dispatch::Serial);
        commands.overlap(&queue, &mut encoder, &FakeFence).unwrap();
        assert_eq!(
            commands.overlap(&queue, &mut encoder, &FakeFence),
            Err(CommandsError::ForecastStillInFlight)
        );
        // the pause joins the pending 0 before waiting the active 1
        commands.pause(&queue, &mut encoder).unwrap();
        assert_eq!(commands.waits, 2);
        assert!(gpu.borrow().records[0].waited && gpu.borrow().records[1].waited);
        assert_eq!(gpu.borrow().records[0].refs, 0);
    }
}
