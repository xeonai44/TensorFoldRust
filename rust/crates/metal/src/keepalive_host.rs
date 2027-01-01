//! The idle keepalive's Metal target semantics over a host-recordable
//! driver seam.
//!
//! Host port of `zig/src/metal/keepalive.zig` (161 lines): `TargetFor`
//! (`:5`) with its flush hook, owner hold, scratch buffer and startup
//! drain, plus the two CPU walks (`:130` busy/idle probe order, `:147`
//! startup drain including a planted GPU failure). The safe
//! [`KeepaliveMetal`] trait replaces the comptime `Metal` struct and its
//! raw `*anyopaque` callbacks; the existing macOS `keepalive::Target` and
//! its live-GPU walk are left untouched.

/// One step a keepalive target asks of its Metal, in order (upstream
/// keepalive.zig:56 `Recorded.Step`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    Flush,
    Lock,
    Unlock,
    Use,
    Copy,
    Commit,
    Wait,
}

/// The Metal operations `Target` records. Upstream's `TargetFor(comptime
/// Metal)` calls these on the generic `Metal` type.
pub trait KeepaliveMetal {
    type Queue;
    type ResidencySet;
    type Buffer;
    type CommandBuffer;

    fn command_buffer(queue: &Self::Queue) -> Self::CommandBuffer;
    fn use_residency_set(cmd: &Self::CommandBuffer, set: &Self::ResidencySet);
    /// The scratch blit: `blit.copy(b, 0, b, 32, 16); blit.end();`
    /// (upstream keepalive.zig:37).
    fn blit_copy(
        cmd: &Self::CommandBuffer,
        src: &Self::Buffer,
        src_offset: usize,
        dst: &Self::Buffer,
        dst_offset: usize,
        len: usize,
    );
    fn commit(cmd: &Self::CommandBuffer);
    fn wait(cmd: &Self::CommandBuffer);
    fn failure(cmd: &Self::CommandBuffer) -> Option<String>;
}

/// The owner's lock over the residency sets (upstream keepalive.zig:12
/// `Hold`).
pub trait Hold {
    fn lock(&mut self);
    fn unlock(&mut self);
}

/// Startup drain's refusal (upstream `error.GpuFailed`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeepaliveError {
    GpuFailed,
}

impl std::fmt::Display for KeepaliveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("metal: startup residency probe failed")
    }
}

impl std::error::Error for KeepaliveError {}

/// A queue and the residency sets one commit keeps wired, with the
/// optional flush, owner hold and scratch buffer (upstream
/// keepalive.zig:5 `TargetFor`).
pub struct Target<M: KeepaliveMetal> {
    pub queue: M::Queue,
    pub sets: Vec<M::ResidencySet>,
    pub scratch: Option<M::Buffer>,
    pub flush: Option<Box<dyn FnMut()>>,
    pub hold: Option<Box<dyn Hold>>,
}

impl<M: KeepaliveMetal> Target<M> {
    /// The core ticker's tick: the sets' waiting changes, then the probe
    /// (upstream keepalive.zig:13 tick). The host port takes `&mut self`
    /// because the flush and hold callbacks are owned closures.
    pub fn tick(&mut self) {
        if let Some(f) = self.flush.as_deref_mut() {
            f();
        }
        let _ = self.probe();
    }

    /// The ticker's probe while a request runs: the sets stay in use and
    /// their waiting changes stay waiting (upstream keepalive.zig:21 busy).
    pub fn busy(&mut self) {
        if let Some(h) = self.hold.as_deref_mut() {
            h.lock();
        }
        let _ = self.probe();
        if let Some(h) = self.hold.as_deref_mut() {
            h.unlock();
        }
    }

    /// One committed command buffer that touches every set, without the
    /// flush; a request may wait for it (upstream keepalive.zig:30 probe).
    pub fn probe(&self) -> M::CommandBuffer {
        let cmd = M::command_buffer(&self.queue);
        for set in &self.sets {
            M::use_residency_set(&cmd, set);
        }
        if let Some(b) = &self.scratch {
            // An empty command buffer need not reach the GPU, and then its
            // sets stay as they were.
            M::blit_copy(&cmd, b, 0, b, 32, 16);
        }
        M::commit(&cmd);
        cmd
    }

    /// Startup: staged set changes, then one probe waited to completion
    /// before readiness (upstream keepalive.zig:43 drain).
    pub fn drain(&mut self) -> Result<(), KeepaliveError> {
        if let Some(f) = self.flush.as_deref_mut() {
            f();
        }
        let cmd = self.probe();
        M::wait(&cmd);
        if let Some(msg) = M::failure(&cmd) {
            if !cfg!(test) {
                eprintln!("metal: startup residency probe failed: {msg}");
            }
            return Err(KeepaliveError::GpuFailed);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Mutex, OnceLock};

    #[derive(Default)]
    struct RecordedState {
        steps: Vec<Step>,
        failed: Option<String>,
    }

    fn state() -> &'static Mutex<RecordedState> {
        static STATE: OnceLock<Mutex<RecordedState>> = OnceLock::new();
        STATE.get_or_init(|| Mutex::new(RecordedState::default()))
    }

    fn note(step: Step) {
        state().lock().unwrap().steps.push(step);
    }

    fn reset(failed: Option<&str>) {
        let mut s = state().lock().unwrap();
        s.steps.clear();
        s.failed = failed.map(str::to_string);
    }

    fn steps() -> Vec<Step> {
        state().lock().unwrap().steps.clone()
    }

    /// A Metal that records what one target asks of it, in order: the CPU
    /// tests' stand-in (upstream keepalive.zig:56 `Recorded`).
    struct Recorded;

    struct RQueue;
    struct RSet;
    struct RBuffer;
    struct RCmd;

    impl KeepaliveMetal for Recorded {
        type Queue = RQueue;
        type ResidencySet = RSet;
        type Buffer = RBuffer;
        type CommandBuffer = RCmd;

        fn command_buffer(_: &RQueue) -> RCmd {
            RCmd
        }

        fn use_residency_set(_: &RCmd, _: &RSet) {
            note(Step::Use);
        }

        fn blit_copy(_: &RCmd, _: &RBuffer, _: usize, _: &RBuffer, _: usize, _: usize) {
            note(Step::Copy);
        }

        fn commit(_: &RCmd) {
            note(Step::Commit);
        }

        fn wait(_: &RCmd) {
            note(Step::Wait);
        }

        fn failure(_: &RCmd) -> Option<String> {
            state().lock().unwrap().failed.clone()
        }
    }

    struct RecordedHold;

    impl Hold for RecordedHold {
        fn lock(&mut self) {
            note(Step::Lock);
        }

        fn unlock(&mut self) {
            note(Step::Unlock);
        }
    }

    fn target(scratch: bool, hold: bool, flush: bool) -> Target<Recorded> {
        Target {
            queue: RQueue,
            sets: vec![RSet],
            scratch: scratch.then_some(RBuffer),
            flush: flush.then(|| Box::new(|| note(Step::Flush)) as Box<dyn FnMut()>),
            hold: hold.then(|| Box::new(RecordedHold) as Box<dyn Hold>),
        }
    }

    #[test]
    fn the_busy_probe_commits_under_the_owners_hold_and_never_flushes_the_idle_tick_flushes_first()
    {
        // upstream keepalive.zig:130
        let mut t = target(true, true, true);
        reset(None);
        t.busy();
        assert_eq!(
            steps(),
            [
                Step::Lock,
                Step::Use,
                Step::Copy,
                Step::Commit,
                Step::Unlock
            ]
        );
        reset(None);
        t.tick();
        assert_eq!(steps(), [Step::Flush, Step::Use, Step::Copy, Step::Commit]);
        t.hold = None; // a bare queue has no owner: the probe alone
        reset(None);
        t.busy();
        assert_eq!(steps(), [Step::Use, Step::Copy, Step::Commit]);
    }

    #[test]
    fn startup_drain_flushes_residency_joins_and_waits_before_readiness_including_on_gpu_failure() {
        // upstream keepalive.zig:147
        let mut t = target(true, false, true);
        reset(None);
        assert_eq!(t.drain(), Ok(()));
        assert_eq!(
            steps(),
            [Step::Flush, Step::Use, Step::Copy, Step::Commit, Step::Wait]
        );
        reset(Some("planted GPU failure"));
        assert_eq!(t.drain(), Err(KeepaliveError::GpuFailed));
        assert_eq!(
            steps(),
            [Step::Flush, Step::Use, Step::Copy, Step::Commit, Step::Wait]
        );
        reset(None);
    }
}
