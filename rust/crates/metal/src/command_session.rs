//! Queue compute/blit order, retained command buffers, nonblocking
//! retirement, faults and epoch recovery.
//!
//! Port of `zig/src/metal/command_session.zig` (264 lines). Upstream's `M`
//! is the Metal module; the port is generic over [`Metal`], and the metal
//! crate's instantiation rides the owning-pass design (ADR-034/035).

use crate::queue_epoch::{Config, EpochTracker, FaultRecord, QueueEpochError, State, monotonic_ns};

/// How long a buffer may take before its wait is a timeout
/// (command.zig:15 wait_ms).
pub const WAIT_MS: u64 = 600_000;

/// A command buffer's status (MTLCommandBufferStatus).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    NotEnqueued,
    Enqueued,
    Committed,
    Scheduled,
    Completed,
    Error,
}

/// The Metal declarations the command session drives (upstream's `M`).
pub trait Metal {
    type Buffer: Clone;
    type Queue: Clone;
    type CommandBuffer: Clone;
    type ComputeEncoder;
    type Blit;
    type Pool;

    /// A queue-owned command buffer (autoreleased upstream; a [`Self::retain`]
    /// follows when the session keeps it).
    fn command_buffer(queue: &Self::Queue) -> Self::CommandBuffer;
    /// One more reference to a buffer (upstream `.retain()`).
    fn retain(buffer: &Self::CommandBuffer) -> Self::CommandBuffer;
    fn compute(buffer: &Self::CommandBuffer) -> Self::ComputeEncoder;
    fn blit(buffer: &Self::CommandBuffer) -> Self::Blit;
    fn end_compute(encoder: &mut Self::ComputeEncoder);
    fn commit(buffer: &Self::CommandBuffer);
    fn wait_within(buffer: &Self::CommandBuffer, ms: u64) -> Result<(), SessionError>;
    fn status(buffer: &Self::CommandBuffer) -> Status;
    fn failure(buffer: &Self::CommandBuffer) -> Option<String>;
    fn gpu_seconds(buffer: &Self::CommandBuffer) -> f64;
    fn pool_push() -> Self::Pool;
    fn pool_pop(pool: Self::Pool);
    fn blit_copy(
        blit: &Self::Blit,
        to: &Self::Buffer,
        to_offset: usize,
        from: &Self::Buffer,
        from_offset: usize,
        n: usize,
    );
    fn blit_fill(blit: &Self::Blit, buffer: &Self::Buffer, offset: usize, n: usize, value: u8);
    fn blit_end(blit: Self::Blit);
}

/// The session's refusals (upstream's inferred error sets).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SessionError {
    MetalCommandActive,
    MetalCommandMissing,
    MetalQueueQuarantined,
    MetalDeviceFailed,
    MetalQueueEpochStale,
    MetalCommandTimeout,
    MetalCommandUnsubmitted,
    MetalCommandIncomplete,
    MetalQueueNotFaulted,
}

impl std::fmt::Display for SessionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            SessionError::MetalCommandActive => "MetalCommandActive",
            SessionError::MetalCommandMissing => "MetalCommandMissing",
            SessionError::MetalQueueQuarantined => "MetalQueueQuarantined",
            SessionError::MetalDeviceFailed => "MetalDeviceFailed",
            SessionError::MetalQueueEpochStale => "MetalQueueEpochStale",
            SessionError::MetalCommandTimeout => "MetalCommandTimeout",
            SessionError::MetalCommandUnsubmitted => "MetalCommandUnsubmitted",
            SessionError::MetalCommandIncomplete => "MetalCommandIncomplete",
            SessionError::MetalQueueNotFaulted => "MetalQueueNotFaulted",
        })
    }
}

impl std::error::Error for SessionError {}

impl From<QueueEpochError> for SessionError {
    fn from(e: QueueEpochError) -> Self {
        match e {
            QueueEpochError::MetalQueueEpochStale => SessionError::MetalQueueEpochStale,
            QueueEpochError::MetalQueueQuarantined => SessionError::MetalQueueQuarantined,
        }
    }
}

/// Callback pair detaching residency sets from a faulted queue and attaching
/// them to its replacement (command_session.zig:22 RebindHook).
pub trait RebindHook<Q> {
    fn detach(&mut self, old_queue: &Q);
    fn attach(&mut self, new_queue: &Q);
}

/// A committed buffer the session still owns (command_session.zig:9
/// Pending).
#[derive(Clone, Debug)]
pub struct Pending<Cb> {
    pub cb: Cb,
    pub epoch: u64,
}

/// A caller-held submission token bound to the queue epoch active when
/// opened (command_session.zig:15 Submission).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Submission {
    pub epoch: u64,
    pub seq: u64,
}

/// One queue's command session (command_session.zig:5 Session).
pub struct Session<M: Metal> {
    pub queue: M::Queue,
    active: Option<M::CommandBuffer>,
    encoding: Option<M::ComputeEncoder>,
    pool: Option<M::Pool>,
    pub pending: Vec<Pending<M::CommandBuffer>>,
    pub failed: bool,
    pub epochs: EpochTracker,
    active_epoch: u64,
    next_seq: u64,
    label: String,
}

impl<M: Metal> Session<M> {
    /// A session over `queue` with the default epoch policy
    /// (command_session.zig:39 init).
    pub fn init(queue: M::Queue) -> Session<M> {
        Session {
            queue,
            active: None,
            encoding: None,
            pool: None,
            pending: Vec::new(),
            failed: false,
            epochs: EpochTracker::default(),
            active_epoch: 0,
            next_seq: 0,
            label: "metal-queue".to_owned(),
        }
    }

    /// A session with an explicit breaker policy and label
    /// (command_session.zig:43 initWithConfig).
    pub fn init_with_config(queue: M::Queue, config: Config, label: &str) -> Session<M> {
        Session {
            epochs: EpochTracker::init(config),
            label: label.to_owned(),
            ..Session::init(queue)
        }
    }

    /// The active epoch (command_session.zig:47 currentEpoch).
    pub fn current_epoch(&self) -> u64 {
        self.epochs.current_epoch()
    }

    /// The queue's health (command_session.zig:51 epochState).
    pub fn epoch_state(&self) -> State {
        self.epochs.state
    }

    /// The last fault's snapshot (command_session.zig:55 lastFault).
    pub fn last_fault(&self) -> Option<FaultRecord> {
        self.epochs.last_fault()
    }

    /// The epoch must be current and the queue healthy
    /// (command_session.zig:59 checkEpoch).
    pub fn check_epoch(&self, epoch: u64) -> Result<(), SessionError> {
        self.epochs.require_epoch(epoch)?;
        self.ensure_healthy()
    }

    fn ensure_healthy(&self) -> Result<(), SessionError> {
        if self.epochs.is_quarantined() {
            return Err(SessionError::MetalQueueQuarantined);
        }
        if self.failed || self.epochs.state == State::Faulted {
            return Err(SessionError::MetalDeviceFailed);
        }
        Ok(())
    }

    /// Open the command buffer and its pool (command_session.zig:69 begin).
    pub fn begin(&mut self) -> Result<(), SessionError> {
        if self.active.is_some() {
            return Err(SessionError::MetalCommandActive);
        }
        self.poll()?;
        self.ensure_healthy()?;
        self.pool = Some(M::pool_push());
        let opened = M::command_buffer(&self.queue);
        self.active = Some(M::retain(&opened));
        self.active_epoch = self.epochs.current_epoch();
        Ok(())
    }

    /// Open and return an epoch-tagged submission handle
    /// (command_session.zig:79 beginTagged).
    pub fn begin_tagged(&mut self) -> Result<Submission, SessionError> {
        self.begin()?;
        let seq = self.next_seq;
        self.next_seq += 1;
        Ok(Submission {
            epoch: self.active_epoch,
            seq,
        })
    }

    fn end_compute(&mut self) {
        if let Some(mut e) = self.encoding.take() {
            M::end_compute(&mut e);
        }
    }

    /// The compute encoder, opened once per active buffer
    /// (command_session.zig:93 encoder).
    pub fn encoder(&mut self) -> Result<&M::ComputeEncoder, SessionError> {
        self.ensure_healthy()?;
        let cb = self
            .active
            .as_ref()
            .ok_or(SessionError::MetalCommandMissing)?;
        self.check_epoch(self.active_epoch)?;
        if self.encoding.is_none() {
            self.encoding = Some(M::compute(cb));
        }
        Ok(self
            .encoding
            .as_ref()
            .expect("the encoder was just opened"))
    }

    /// The encoder for a submission's epoch
    /// (command_session.zig:101 encoderFor).
    pub fn encoder_for(&mut self, handle: Submission) -> Result<&M::ComputeEncoder, SessionError> {
        self.check_epoch(handle.epoch)?;
        if self.active.is_some() && self.active_epoch != handle.epoch {
            return Err(SessionError::MetalQueueEpochStale);
        }
        self.encoder()
    }

    /// Commit the active buffer into the pending list
    /// (command_session.zig:108 submit).
    pub fn submit(&mut self) -> Result<(), SessionError> {
        self.ensure_healthy()?;
        let cb = self
            .active
            .take()
            .ok_or(SessionError::MetalCommandMissing)?;
        self.check_epoch(self.active_epoch)?;
        self.end_compute();
        self.pending.push(Pending {
            cb,
            epoch: self.active_epoch,
        });
        M::commit(&self.pending.last().expect("just pushed").cb);
        if let Some(pool) = self.pool.take() {
            M::pool_pop(pool);
        }
        Ok(())
    }

    /// The submission's commit
    /// (command_session.zig:121 submitFor).
    pub fn submit_for(&mut self, handle: Submission) -> Result<(), SessionError> {
        self.check_epoch(handle.epoch)?;
        if self.active.is_some() && self.active_epoch != handle.epoch {
            return Err(SessionError::MetalQueueEpochStale);
        }
        self.submit()
    }

    /// Commit, wait, and reopen for the next span, returning the waited
    /// buffer's GPU seconds (command_session.zig:128 cut).
    pub fn cut(&mut self) -> Result<f64, SessionError> {
        let cb = self
            .active
            .clone()
            .ok_or(SessionError::MetalCommandMissing)?;
        self.submit()?;
        self.drain()?;
        let seconds = M::gpu_seconds(&cb);
        self.begin()?;
        Ok(seconds)
    }

    /// Drop the open encoder and pool without submitting
    /// (command_session.zig:138 discard).
    pub fn discard(&mut self) {
        self.end_compute();
        self.active = None;
        if let Some(pool) = self.pool.take() {
            M::pool_pop(pool);
        }
    }

    /// Copy `n` bytes between buffers, opening and submitting a buffer when
    /// none is active (command_session.zig:146 copy).
    pub fn copy(
        &mut self,
        to: &M::Buffer,
        to_offset: usize,
        from: &M::Buffer,
        from_offset: usize,
        n: usize,
    ) -> Result<(), SessionError> {
        self.ensure_healthy()?;
        if n == 0 {
            return Ok(());
        }
        let own = self.active.is_none();
        if own {
            self.begin()?;
        }
        self.end_compute();
        let blit = M::blit(self.active.as_ref().expect("opened above"));
        M::blit_copy(&blit, to, to_offset, from, from_offset, n);
        M::blit_end(blit);
        if own {
            if let Err(e) = self.submit() {
                self.discard();
                return Err(e);
            }
        }
        Ok(())
    }

    /// The submission's copy (command_session.zig:159 copyFor).
    pub fn copy_for(
        &mut self,
        handle: Submission,
        to: &M::Buffer,
        to_offset: usize,
        from: &M::Buffer,
        from_offset: usize,
        n: usize,
    ) -> Result<(), SessionError> {
        self.check_epoch(handle.epoch)?;
        self.copy(to, to_offset, from, from_offset, n)
    }

    /// Fill `n` bytes, opening and submitting a buffer when none is active
    /// (command_session.zig:164 zero).
    pub fn zero(&mut self, b: &M::Buffer, offset: usize, n: usize) -> Result<(), SessionError> {
        self.ensure_healthy()?;
        if n == 0 {
            return Ok(());
        }
        let own = self.active.is_none();
        if own {
            self.begin()?;
        }
        self.end_compute();
        let blit = M::blit(self.active.as_ref().expect("opened above"));
        M::blit_fill(&blit, b, offset, n, 0);
        M::blit_end(blit);
        if own {
            if let Err(e) = self.submit() {
                self.discard();
                return Err(e);
            }
        }
        Ok(())
    }

    /// The submission's fill (command_session.zig:177 zeroFor).
    pub fn zero_for(
        &mut self,
        handle: Submission,
        b: &M::Buffer,
        offset: usize,
        n: usize,
    ) -> Result<(), SessionError> {
        self.check_epoch(handle.epoch)?;
        self.zero(b, offset, n)
    }

    /// Retire terminal pending buffers; a wait blocks on each in order
    /// (command_session.zig:182 retire).
    fn retire(&mut self, wait: bool) -> Result<(), SessionError> {
        let mut bad = false;
        while !self.pending.is_empty() {
            let epoch = self.pending[0].epoch;
            if wait {
                if let Err(e) = M::wait_within(&self.pending[0].cb, WAIT_MS) {
                    self.failed = true;
                    self.epochs.record_fault(
                        epoch,
                        monotonic_ns(),
                        e.to_string().as_bytes(),
                        self.label.as_bytes(),
                    );
                    return Err(e);
                }
            }
            let status = M::status(&self.pending[0].cb);
            if status != Status::Completed && status != Status::Error {
                break;
            }
            let reason = M::failure(&self.pending[0].cb);
            if status == Status::Error || reason.is_some() {
                if !bad {
                    let text = reason.unwrap_or_else(|| "Metal command buffer failed".to_owned());
                    self.epochs.record_fault(
                        epoch,
                        monotonic_ns(),
                        text.as_bytes(),
                        self.label.as_bytes(),
                    );
                }
                bad = true;
            }
            drop(self.pending.remove(0));
        }
        if bad {
            self.failed = true;
            return Err(SessionError::MetalDeviceFailed);
        }
        Ok(())
    }

    /// Retire what is already terminal (command_session.zig:211 poll).
    pub fn poll(&mut self) -> Result<(), SessionError> {
        self.retire(false)
    }

    /// Wait for every buffer, then require health
    /// (command_session.zig:215 drain).
    pub fn drain(&mut self) -> Result<(), SessionError> {
        self.drain_retained()?;
        self.ensure_healthy()
    }

    fn drain_retained(&mut self) -> Result<(), SessionError> {
        if self.active.is_some() {
            return Err(SessionError::MetalCommandUnsubmitted);
        }
        self.retire(true)?;
        if !self.pending.is_empty() {
            return Err(SessionError::MetalCommandIncomplete);
        }
        Ok(())
    }

    /// Recover onto `new_queue` at the host clock
    /// (command_session.zig:227 recover).
    pub fn recover(
        &mut self,
        new_queue: M::Queue,
        hook: Option<&mut dyn RebindHook<M::Queue>>,
    ) -> Result<u64, SessionError> {
        self.recover_at(new_queue, hook, monotonic_ns())
    }

    /// As recover, with an explicit timestamp for deterministic breaker
    /// tests (command_session.zig:232 recoverAt).
    pub fn recover_at(
        &mut self,
        new_queue: M::Queue,
        mut hook: Option<&mut dyn RebindHook<M::Queue>>,
        now_ns: u64,
    ) -> Result<u64, SessionError> {
        if self.epochs.state == State::Active {
            return Err(SessionError::MetalQueueNotFaulted);
        }
        self.epochs.check_recovery_allowed(now_ns)?;
        self.discard();
        match self.retire(true) {
            Err(SessionError::MetalDeviceFailed) => {}
            Err(e) => {
                self.epochs.record_recovery_attempt(now_ns);
                return Err(e);
            }
            Ok(()) => {}
        }
        if !self.pending.is_empty() {
            self.epochs.record_recovery_attempt(now_ns);
            return Err(SessionError::MetalCommandIncomplete);
        }
        let old_queue = self.queue.clone();
        if let Some(hook) = hook.as_mut() {
            hook.detach(&old_queue);
        }
        self.queue = new_queue;
        if let Some(hook) = hook.as_mut() {
            hook.attach(&self.queue);
        }
        let next_epoch = self.epochs.complete_recovery(now_ns)?;
        self.failed = false;
        self.active_epoch = next_epoch;
        Ok(next_epoch)
    }

    /// Retire every buffer; a completed fault permits teardown on retry
    /// (command_session.zig:258 deinit).
    pub fn deinit(&mut self) -> Result<(), SessionError> {
        self.drain_retained()?;
        self.pending.clear();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    const SEC: u64 = 1_000_000_000;
    const SLOTS: usize = 32;

    /// Upstream's Fake records (queue_epoch_test.zig:8), one slot per buffer.
    struct Records {
        made: usize,
        pools: usize,
        waits: usize,
        refs: [usize; SLOTS],
        done: [bool; SLOTS],
        bad: [bool; SLOTS],
        cb_queue: [usize; SLOTS],
        rebinds: Vec<(bool, usize)>,
        attached_queue: Option<usize>,
        timeout: bool,
        hide_reason: bool,
        poison_reason: bool,
        reason: String,
    }

    impl Default for Records {
        fn default() -> Self {
            Records {
                made: 0,
                pools: 0,
                waits: 0,
                refs: [0; SLOTS],
                done: [false; SLOTS],
                bad: [false; SLOTS],
                cb_queue: [0; SLOTS],
                rebinds: Vec::new(),
                attached_queue: Some(0),
                timeout: false,
                hide_reason: false,
                poison_reason: false,
                reason: "gpu-fault".to_owned(),
            }
        }
    }

    thread_local! {
        static STATE: RefCell<Records> = RefCell::new(Records::default());
    }

    fn with<R>(f: impl FnOnce(&mut Records) -> R) -> R {
        STATE.with(|s| f(&mut s.borrow_mut()))
    }

    fn reset() {
        STATE.with(|s| *s.borrow_mut() = Records::default());
    }

    /// A retained command-buffer handle: a reference count over the records.
    struct FakeBuffer {
        index: usize,
    }

    impl Clone for FakeBuffer {
        fn clone(&self) -> Self {
            with(|st| st.refs[self.index] += 1);
            FakeBuffer { index: self.index }
        }
    }

    impl Drop for FakeBuffer {
        fn drop(&mut self) {
            with(|st| {
                assert!(st.refs[self.index] > 0);
                st.refs[self.index] -= 1;
                if st.refs[self.index] == 0 && st.poison_reason {
                    st.reason = "released!".to_owned();
                }
            });
        }
    }

    #[derive(Clone)]
    struct FakeQueue {
        id: usize,
    }

    #[derive(Clone, Copy)]
    struct FakeEncoder;

    struct FakeBlit;

    struct FakePool;

    struct FakeMetal;

    impl Metal for FakeMetal {
        type Buffer = ();
        type Queue = FakeQueue;
        type CommandBuffer = FakeBuffer;
        type ComputeEncoder = FakeEncoder;
        type Blit = FakeBlit;
        type Pool = FakePool;

        fn command_buffer(q: &FakeQueue) -> FakeBuffer {
            with(|st| {
                let i = st.made;
                st.made += 1;
                st.refs[i] = 1;
                st.cb_queue[i] = q.id;
                FakeBuffer { index: i }
            })
        }
        fn retain(buffer: &FakeBuffer) -> FakeBuffer {
            buffer.clone()
        }
        fn compute(_: &FakeBuffer) -> FakeEncoder {
            FakeEncoder
        }
        fn blit(_: &FakeBuffer) -> FakeBlit {
            FakeBlit
        }
        fn end_compute(_: &mut FakeEncoder) {}
        fn commit(_: &FakeBuffer) {}
        fn wait_within(b: &FakeBuffer, _: u64) -> Result<(), SessionError> {
            with(|st| {
                st.waits += 1;
                if st.timeout {
                    return Err(SessionError::MetalCommandTimeout);
                }
                st.done[b.index] = true;
                Ok(())
            })
        }
        fn status(b: &FakeBuffer) -> Status {
            with(|st| {
                if !st.done[b.index] {
                    Status::Committed
                } else if st.bad[b.index] {
                    Status::Error
                } else {
                    Status::Completed
                }
            })
        }
        fn failure(b: &FakeBuffer) -> Option<String> {
            with(|st| {
                if st.bad[b.index] && !st.hide_reason {
                    Some(st.reason.clone())
                } else {
                    None
                }
            })
        }
        fn gpu_seconds(_: &FakeBuffer) -> f64 {
            0.1
        }
        fn pool_push() -> FakePool {
            with(|st| st.pools += 1);
            FakePool
        }
        fn pool_pop(_: FakePool) {
            with(|st| st.pools -= 1);
        }
        fn blit_copy(_: &FakeBlit, _: &(), _: usize, _: &(), _: usize, _: usize) {}
        fn blit_fill(_: &FakeBlit, _: &(), _: usize, _: usize, _: u8) {}
        fn blit_end(_: FakeBlit) {}
    }

    type S = Session<FakeMetal>;

    struct RebindRecorder;

    impl RebindHook<FakeQueue> for RebindRecorder {
        fn detach(&mut self, old: &FakeQueue) {
            with(|st| {
                st.rebinds.push((false, old.id));
                st.attached_queue = None;
            });
        }
        fn attach(&mut self, new: &FakeQueue) {
            with(|st| {
                st.rebinds.push((true, new.id));
                st.attached_queue = Some(new.id);
            });
        }
    }

    /// Open, encode, submit, then mark the buffer failed and poll it
    /// (queue_epoch_test.zig:120).
    fn inject_fault(s: &mut S) -> Result<(), SessionError> {
        let idx = with(|st| st.made);
        s.begin()?;
        let _ = s.encoder()?;
        s.submit()?;
        with(|st| {
            st.done[idx] = true;
            st.bad[idx] = true;
        });
        assert_eq!(s.poll(), Err(SessionError::MetalDeviceFailed));
        Ok(())
    }

    /// Upstream's first walk (queue_epoch_test.zig:130): a fault poisons,
    /// recovery rebinds residency and bumps the epoch, stale handles are
    /// rejected, and fresh work runs on the new queue.
    #[test]
    fn fault_poison_recover_rebind_stale_rejection_then_healthy_work() {
        reset();
        let mut rec = RebindRecorder;
        let mut s = S::init_with_config(FakeQueue { id: 0 }, Config::default(), "decode-q");
        let sub0 = s.begin_tagged().unwrap();
        assert_eq!(sub0.epoch, 0);
        let _ = s.encoder_for(sub0).unwrap();
        s.submit_for(sub0).unwrap();
        s.copy(&(), 0, &(), 0, 64).unwrap();
        with(|st| {
            st.done[0] = true;
            st.bad[0] = true;
        });
        assert_eq!(s.poll(), Err(SessionError::MetalDeviceFailed));
        assert!(s.failed && s.epoch_state() == State::Faulted && s.pending.len() == 1);
        let fault = s.last_fault().unwrap();
        assert_eq!(fault.epoch, 0);
        assert_eq!(fault.reason_text(), b"gpu-fault");
        assert_eq!(fault.label_text(), b"decode-q");
        assert_eq!(s.begin(), Err(SessionError::MetalDeviceFailed));
        let e1 = s
            .recover_at(FakeQueue { id: 1 }, Some(&mut rec), 10 * SEC)
            .unwrap();
        assert_eq!(e1, 1);
        assert!(s.current_epoch() == 1 && s.epoch_state() == State::Active && !s.failed);
        assert!(s.pending.is_empty());
        with(|st| {
            assert_eq!(st.refs[0], 0);
            assert_eq!(st.refs[1], 0);
            assert_eq!(st.pools, 0);
            assert_eq!(st.rebinds, [(false, 0), (true, 1)]);
            assert_eq!(st.attached_queue, Some(1));
        });
        assert_eq!(
            s.check_epoch(sub0.epoch),
            Err(SessionError::MetalQueueEpochStale)
        );
        assert_eq!(
            s.encoder_for(sub0).err(),
            Some(SessionError::MetalQueueEpochStale)
        );
        assert_eq!(s.submit_for(sub0), Err(SessionError::MetalQueueEpochStale));
        assert_eq!(
            s.copy_for(sub0, &(), 0, &(), 0, 32),
            Err(SessionError::MetalQueueEpochStale)
        );
        assert_eq!(
            s.zero_for(sub0, &(), 0, 32),
            Err(SessionError::MetalQueueEpochStale)
        );
        let sub1 = s.begin_tagged().unwrap();
        assert_eq!(sub1.epoch, 1);
        let _ = s.encoder_for(sub1).unwrap();
        s.submit_for(sub1).unwrap();
        with(|st| assert_eq!(st.cb_queue[2], 1));
        s.drain().unwrap();
        with(|st| assert_eq!(st.refs[2], 0));
    }

    /// Upstream's breaker walk (queue_epoch_test.zig:171): three rapid
    /// recoveries quarantine for good, with no further rebind.
    #[test]
    fn the_breaker_quarantines_after_three_rapid_recoveries() {
        reset();
        let mut rec = RebindRecorder;
        let mut s = S::init_with_config(
            FakeQueue { id: 0 },
            Config {
                max_recoveries: 3,
                window_ns: 60 * SEC,
            },
            "q-cb",
        );
        for (ts, qid) in [(10 * SEC, 1), (20 * SEC, 2), (30 * SEC, 3)] {
            inject_fault(&mut s).unwrap();
            assert_eq!(
                s.recover_at(FakeQueue { id: qid }, Some(&mut rec), ts),
                Ok(qid as u64)
            );
        }
        inject_fault(&mut s).unwrap();
        let rebinds = with(|st| st.rebinds.len());
        assert_eq!(
            s.recover_at(FakeQueue { id: 4 }, Some(&mut rec), 40 * SEC),
            Err(SessionError::MetalQueueQuarantined)
        );
        assert!(s.epoch_state() == State::Quarantined && s.failed && s.current_epoch() == 3);
        assert_eq!(with(|st| st.rebinds.len()), rebinds);
        assert_eq!(s.begin(), Err(SessionError::MetalQueueQuarantined));
        assert_eq!(
            s.recover_at(FakeQueue { id: 5 }, Some(&mut rec), 200 * SEC),
            Err(SessionError::MetalQueueQuarantined)
        );
    }

    /// Upstream's window walk (queue_epoch_test.zig:191): the window slides
    /// and a recovery past it succeeds.
    #[test]
    fn the_window_slides_and_a_late_recovery_is_allowed() {
        reset();
        let mut rec = RebindRecorder;
        let mut s = S::init_with_config(
            FakeQueue { id: 0 },
            Config {
                max_recoveries: 3,
                window_ns: 60 * SEC,
            },
            "q-win",
        );
        for (ts, qid) in [(10 * SEC, 1), (20 * SEC, 2), (30 * SEC, 3)] {
            inject_fault(&mut s).unwrap();
            s.recover_at(FakeQueue { id: qid }, Some(&mut rec), ts)
                .unwrap();
        }
        assert_eq!(s.epochs.recoveries_in_window(35 * SEC), 3);
        assert_eq!(s.epochs.recoveries_in_window(95 * SEC), 0);
        inject_fault(&mut s).unwrap();
        assert_eq!(
            s.recover_at(FakeQueue { id: 4 }, Some(&mut rec), 95 * SEC),
            Ok(4)
        );
        assert!(s.epoch_state() == State::Active && !s.failed);
        let sub4 = s.begin_tagged().unwrap();
        assert_eq!(sub4.epoch, 4);
        s.submit_for(sub4).unwrap();
        s.drain().unwrap();
    }

    /// Upstream's timeout walk (queue_epoch_test.zig:213): a timed-out wait
    /// poisons the session; its open and future work refuse until recovery.
    #[test]
    fn a_timeout_poisons_open_and_future_submissions_until_recovery() {
        reset();
        let mut s = S::init(FakeQueue { id: 0 });
        s.copy(&(), 0, &(), 0, 64).unwrap();
        with(|st| st.timeout = true);
        assert_eq!(s.drain(), Err(SessionError::MetalCommandTimeout));
        with(|st| st.timeout = false);
        let begin = s.begin();
        s.discard();
        assert_eq!(begin, Err(SessionError::MetalDeviceFailed));
        assert_eq!(s.epoch_state(), State::Faulted);
        assert_eq!(with(|st| st.made), 1);
    }

    /// Upstream's telemetry walk (queue_epoch_test.zig:228): the fault owns
    /// its reason before the command buffer is released.
    #[test]
    fn the_fault_owns_its_reason_before_the_buffer_is_released() {
        reset();
        let mut s = S::init(FakeQueue { id: 0 });
        with(|st| st.poison_reason = true);
        inject_fault(&mut s).unwrap();
        assert_eq!(s.last_fault().unwrap().reason_text(), b"gpu-fault");
        assert_eq!(with(|st| st.reason.clone()), "released!");
    }

    /// Upstream's hidden-reason walk (queue_epoch_test.zig:239): an error
    /// status fails even without optional error text.
    #[test]
    fn an_error_status_fails_even_without_error_text() {
        reset();
        let mut s = S::init(FakeQueue { id: 0 });
        with(|st| st.hide_reason = true);
        inject_fault(&mut s).unwrap();
        assert_eq!(
            s.last_fault().unwrap().reason_text(),
            b"Metal command buffer failed"
        );
    }

    /// Upstream's drain walk (queue_epoch_test.zig:249): a successful drain
    /// cannot hide a previously polled fault.
    #[test]
    fn a_successful_drain_cannot_hide_a_polled_fault() {
        reset();
        let mut s = S::init(FakeQueue { id: 0 });
        inject_fault(&mut s).unwrap();
        assert_eq!(s.drain(), Err(SessionError::MetalDeviceFailed));
    }

    /// Upstream's timeout-recovery walk (queue_epoch_test.zig:257): failed
    /// waits count against the breaker without advancing the epoch.
    #[test]
    fn timeout_attempts_exhaust_the_breaker_without_advancing_the_epoch() {
        reset();
        let mut s = S::init(FakeQueue { id: 0 });
        s.copy(&(), 0, &(), 0, 64).unwrap();
        with(|st| st.timeout = true);
        assert_eq!(s.drain(), Err(SessionError::MetalCommandTimeout));
        for i in 1..=3u64 {
            assert_eq!(
                s.recover_at(FakeQueue { id: i as usize }, None, i * SEC),
                Err(SessionError::MetalCommandTimeout)
            );
            assert_eq!(s.current_epoch(), 0);
        }
        assert_eq!(
            s.recover_at(FakeQueue { id: 4 }, None, 4 * SEC),
            Err(SessionError::MetalQueueQuarantined)
        );
        assert_eq!(s.pending.len(), 1);
        assert_eq!(with(|st| st.rebinds.len()), 0);
    }

    /// Upstream's read-authorization walk (queue_epoch_test.zig:276): a
    /// faulted current epoch cannot authorize output reads.
    #[test]
    fn a_faulted_epoch_cannot_authorize_output_reads() {
        reset();
        let mut s = S::init(FakeQueue { id: 0 });
        let epoch = s.current_epoch();
        inject_fault(&mut s).unwrap();
        assert_eq!(s.check_epoch(epoch), Err(SessionError::MetalDeviceFailed));
    }

    /// Upstream's healthy-recovery walk (queue_epoch_test.zig:285): recovery
    /// refuses without discarding active work.
    #[test]
    fn a_healthy_recovery_refuses_without_discarding_active_work() {
        reset();
        let mut s = S::init(FakeQueue { id: 0 });
        s.begin().unwrap();
        assert_eq!(
            s.recover_at(FakeQueue { id: 1 }, None, 1),
            Err(SessionError::MetalQueueNotFaulted)
        );
        assert!(s.active.is_some());
        s.discard();
        s.deinit().unwrap();
    }
}
