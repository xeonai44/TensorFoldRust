//! Host-only exchange at a completed producer boundary, using the
//! transport's existing ordered writes.
//!
//! Port of `zig/src/families/flashnext/tp_sync_exchange.zig` (107 lines): the
//! whole ordering contract of `cut`/`cutInner`, the mode handshake of
//! `negotiate`, the retention/teardown rule of `prepareDrop`/
//! `prepareDropInner` and the fast-path rule of `sendNow`. The file carries no
//! inline tests; port-added host walks pin every branch over a scripted
//! [`ExchangeHost`].
//!
//! Labelled adaptations:
//! - Zig's `anytype` transport (`t`, `enc`, `job`, `queue`, `writes`) is the
//!   [`ExchangeHost`] trait with the same operations in the same order; the
//!   Metal command-buffer/encoder/queue and Fabric relay/rdma wait on the
//!   unported device transport, so this module owns only the host ordering,
//!   the atomic mode handshake and the failure/abandon/retention state.
//! - The session's transport errors become the named [`Error`] variants (the
//!   upstream error names where they exist, plus the mock's relay/flush/
//!   submit/resume/write refusals); a missing `sync_queue` returns
//!   [`Error::MissingSyncQueue`] where upstream would trap on `.?`.
//! - `Clock` is [`HostClock`], a process monotonic nanosecond clock standing in
//!   for `fabric.words.checkedNowNs`, so [`Span`] timing still records through
//!   the ported `tp_sync_stats` table.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

use crate::tp_sync_stats::{Kind, Span, Stats};

/// The exchange's transport/session refusals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    TpPeerFailed,
    TpStopping,
    TpPeerDown,
    TpPeerSilent,
    TpSyncModeMismatch,
    RelayFailed,
    FlushFailed,
    SubmitFailed,
    ResumeFailed,
    WriteFailed,
    DrainFailed,
    MissingSyncQueue,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::TpPeerFailed => "TpPeerFailed",
            Error::TpStopping => "TpStopping",
            Error::TpPeerDown => "TpPeerDown",
            Error::TpPeerSilent => "TpPeerSilent",
            Error::TpSyncModeMismatch => "TpSyncModeMismatch",
            Error::RelayFailed => "RelayFailed",
            Error::FlushFailed => "FlushFailed",
            Error::SubmitFailed => "SubmitFailed",
            Error::ResumeFailed => "ResumeFailed",
            Error::WriteFailed => "WriteFailed",
            Error::DrainFailed => "DrainFailed",
            Error::MissingSyncQueue => "MissingSyncQueue",
        })
    }
}

impl std::error::Error for Error {}

/// The host stand-in clock for `tp_sync_stats::Clock`.
pub struct HostClock;

static EPOCH: OnceLock<Instant> = OnceLock::new();

impl crate::tp_sync_stats::Clock for HostClock {
    fn now() -> Option<u64> {
        Some(EPOCH.get_or_init(Instant::now).elapsed().as_nanos() as u64)
    }
}

/// The guard a session keeps over the peer's failure state (upstream
/// `tp_host_wait.State`; here just the flags `checkFlags` reads).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Guard {
    pub failed: bool,
    pub stopping: bool,
}

impl Guard {
    fn check_flags(self) -> Result<(), Error> {
        if self.failed {
            return Err(Error::TpPeerFailed);
        }
        if self.stopping {
            return Err(Error::TpStopping);
        }
        Ok(())
    }
}

/// The host mirror of `tp_sync.Session`'s state fields the exchange touches.
#[derive(Debug, Default)]
pub struct Session {
    pub event: Option<u64>,
    pub abandoned: bool,
    pub drop_ready: bool,
    pub failure: Option<Error>,
    pub guard: Option<Guard>,
    pub metrics: Stats,
    pub stats: bool,
    pub sync_queue: Option<u32>,
    pub rank: u32,
}


impl Session {
    /// Upstream `Session.check`: own failure/abandoned first, then the guard's
    /// failed/stopping flags.
    ///
    /// # Errors
    /// The recorded failure, [`Error::TpStopping`] when abandoned, or the
    /// guard's flag refusal.
    pub fn check(&self) -> Result<(), Error> {
        self.check_own()?;
        if let Some(guard) = self.guard {
            guard.check_flags()?;
        }
        Ok(())
    }

    fn check_own(&self) -> Result<(), Error> {
        if let Some(err) = self.failure {
            return Err(err);
        }
        if self.abandoned {
            return Err(Error::TpStopping);
        }
        Ok(())
    }
}

/// The transport, encoder, job and queue surface the exchange drives.
/// Every method maps one upstream `t`/`enc`/`job`/`writes` call in order.
pub trait ExchangeHost {
    type Encoder;
    type Job: Copy;
    type Queue: Copy;
    type Writes;

    /// `failure.checkFailed(t)`.
    fn check_failed(&self) -> Result<(), Error>;
    /// Records `failure.note(t, err)` in the host's failure words.
    fn note_failure(&mut self, err: Error);
    /// The session state.
    fn session(&self) -> &Session;
    fn session_mut(&mut self) -> &mut Session;
    /// `enc.dispatchType()`.
    fn dispatch_type(&mut self, enc: &Self::Encoder) -> u64;
    /// `enc.commandBuffer()`.
    fn command_buffer(&self, enc: &Self::Encoder) -> u32;
    /// `t.sync.end(enc.*)`.
    fn end_encoder(&mut self, enc: &Self::Encoder);
    /// `t.sync.submit(cb)`.
    fn submit(&mut self, cb: u32) -> Result<(), Error>;
    /// `t.relay(job)`.
    fn relay(&mut self, job: Self::Job) -> Result<(), Error>;
    /// The job kind recorded in the stats (`tp_job.zig` kind).
    fn job_kind(&self, job: &Self::Job) -> Kind;
    /// `t.rd.flush()`.
    fn flush(&mut self) -> Result<(), Error>;
    /// `t.hostWait(flag, value)`.
    fn host_wait(&mut self, flag: usize, value: u64) -> Result<(), Error>;
    /// `t.sync.resumeAfterPublication(queue, mode)`.
    fn resume_after_publication(
        &mut self,
        queue: u32,
        mode: u64,
    ) -> Result<Self::Encoder, Error>;
    /// `t.rd.signal(t.peer, offset, mode)`.
    fn signal(&mut self, peer: u32, offset: usize, mode: u64) -> Result<(), Error>;
    /// `t.peer`.
    fn peer(&self) -> u32;
    /// The window's atomic 64-bit word at `offset`.
    fn window_word(&self, offset: usize) -> &AtomicU64;
    /// `failure.retained`.
    fn retained(&self) -> &AtomicBool;
    /// `t.writeNow(writes, flag, value)`.
    fn write_now(&mut self, writes: Self::Writes, flag: usize, value: u64) -> Result<(), Error>;
    /// `objects.drainUsing(&t.sync)`.
    fn drain_using(&mut self) -> Result<(), Error>;
    /// `queue.commandBuffer()`.
    fn queue_command_buffer(&self, queue: Self::Queue) -> u32;
}

/// Upstream: `tp_sync_exchange.zig:12  pub fn cut`.
///
/// # Errors
/// The inner exchange refusal, recorded on the session and the failure words
/// before returning.
pub fn cut<H: ExchangeHost>(
    t: &mut H,
    enc: &mut H::Encoder,
    job: Option<H::Job>,
    flag: usize,
    value: u64,
) -> Result<(), Error> {
    match cut_inner(t, enc, job, flag, value) {
        Ok(()) => Ok(()),
        Err(err) => {
            t.session_mut().failure = Some(err);
            t.note_failure(err);
            eprintln!("TP host synchronization refused: {err}");
            Err(err)
        }
    }
}

fn cut_inner<H: ExchangeHost>(
    t: &mut H,
    enc: &mut H::Encoder,
    job: Option<H::Job>,
    flag: usize,
    value: u64,
) -> Result<(), Error> {
    t.check_failed()?;
    t.session().check()?;
    let stats_on = t.session().stats;
    let mut span = Span::begin::<HostClock>(stats_on);
    let mode = t.dispatch_type(enc);
    let cb = t.command_buffer(enc);
    t.end_encoder(enc);
    t.submit(cb)?;
    span.mark::<HostClock>(0);
    if let Some(job) = job {
        if let Err(err) = t.relay(job) {
            t.session_mut().abandoned = true;
            return Err(err);
        }
        if let Err(err) = t.flush() {
            t.session_mut().abandoned = true;
            return Err(err);
        }
    }
    span.mark::<HostClock>(1);
    if flag != 0 {
        t.host_wait(flag, value)?;
    }
    span.mark::<HostClock>(2);
    let queue = t.session().sync_queue.ok_or(Error::MissingSyncQueue)?;
    let next = t.resume_after_publication(queue, mode)?;
    *enc = next;
    span.mark::<HostClock>(3);
    let kind = match job {
        Some(job) => t.job_kind(&job),
        None => Kind::Wait,
    };
    t.session_mut().metrics.record(kind, span);
    if t.session().stats {
        let rank = t.session().rank;
        let metrics = t.session().metrics;
        metrics.report(rank);
    }
    Ok(())
}

/// Upstream: `tp_sync_exchange.zig:46  pub fn negotiate`.
///
/// # Errors
/// [`Error::TpSyncModeMismatch`] when the peer's word disagrees with the
/// negotiated mode, or the signal/wait refusal.
pub fn negotiate<H: ExchangeHost>(
    t: &mut H,
    offset: usize,
    enabled: bool,
) -> Result<(), Error> {
    let mode: u64 = if enabled { 2 } else { 1 };
    let peer = t.peer();
    t.signal(peer, offset, mode)?;
    if !enabled {
        if t.window_word(offset).load(Ordering::Acquire) == 2 {
            return Err(Error::TpSyncModeMismatch);
        }
        return Ok(());
    }
    t.host_wait(offset, 1)?;
    if t.window_word(offset).load(Ordering::Acquire) != mode {
        return Err(Error::TpSyncModeMismatch);
    }
    Ok(())
}

/// False keeps the GPU's backing for good: the process is marked to exit
/// without freeing it (upstream `failure.retained`).
///
/// Upstream: `tp_sync_exchange.zig:59  pub fn prepareDrop`.
pub fn prepare_drop<H: ExchangeHost>(t: &mut H, queue: H::Queue) -> bool {
    let ready = prepare_drop_inner(t, queue);
    if !ready {
        t.retained().store(true, Ordering::Release);
    }
    ready
}

fn prepare_drop_inner<H: ExchangeHost>(t: &mut H, queue: H::Queue) -> bool {
    if t.session().abandoned {
        return false;
    }
    if t.session().drop_ready {
        return true;
    }
    // Teardown may drain a failed session, but it may never release an
    // incomplete producer or registered source.
    let guard = t.session().guard;
    t.session_mut().failure = None;
    t.session_mut().guard = None;
    let ready = drain_and_submit(t, queue);
    t.session_mut().guard = guard;
    ready
}

fn drain_and_submit<H: ExchangeHost>(t: &mut H, queue: H::Queue) -> bool {
    if t.drain_using().is_err() {
        t.session_mut().abandoned = true;
        return false;
    }
    let cb = t.queue_command_buffer(queue);
    if t.submit(cb).is_err() {
        t.session_mut().abandoned = true;
        return false;
    }
    if t.flush().is_err() {
        t.session_mut().abandoned = true;
        return false;
    }
    t.session_mut().drop_ready = true;
    true
}

/// Upstream: `tp_sync_exchange.zig:83  pub fn sendNow`.
///
/// # Errors
/// The session check, or the write/flush refusal, which marks the session
/// abandoned and records the failure.
pub fn send_now<H: ExchangeHost>(
    t: &mut H,
    writes: H::Writes,
    flag: usize,
    value: u64,
) -> Result<(), Error> {
    if t.session().event.is_none() {
        return t.write_now(writes, flag, value);
    }
    t.session().check()?;
    if let Err(err) = t.write_now(writes, flag, value) {
        let s = t.session_mut();
        s.abandoned = true;
        s.failure = Some(err);
        return Err(err);
    }
    if let Err(err) = t.flush() {
        let s = t.session_mut();
        s.abandoned = true;
        s.failure = Some(err);
        return Err(err);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;

    #[derive(Default)]
    struct Mock {
        session: Session,
        failed: bool,
        note: Option<Error>,
        events: Vec<String>,
        signals: Vec<(u32, usize, u64)>,
        waits: Vec<(usize, u64)>,
        writes: Vec<(u32, usize, u64)>,
        relay_fails: bool,
        flush_fails: bool,
        submit_fails: bool,
        resume_fails: bool,
        write_fails: bool,
        drain_fails: bool,
        retained: AtomicBool,
        win: Vec<AtomicU64>,
        next_enc: VecDeque<u32>,
    }

    impl Mock {
        fn new(win_words: usize) -> Mock {
            let mut m = Mock {
                win: (0..win_words).map(|_| AtomicU64::new(0)).collect(),
                ..Mock::default()
            };
            m.session.event = Some(1);
            m.session.sync_queue = Some(77);
            m
        }
    }

    impl ExchangeHost for Mock {
        type Encoder = u32;
        type Job = (u32, Kind);
        type Queue = u32;
        type Writes = u32;

        fn check_failed(&self) -> Result<(), Error> {
            if self.failed {
                Err(Error::TpPeerFailed)
            } else {
                Ok(())
            }
        }

        fn note_failure(&mut self, err: Error) {
            self.note = Some(err);
        }

        fn session(&self) -> &Session {
            &self.session
        }

        fn session_mut(&mut self) -> &mut Session {
            &mut self.session
        }

        fn dispatch_type(&mut self, _enc: &u32) -> u64 {
            self.events.push("dispatch".to_string());
            3
        }

        fn command_buffer(&self, _enc: &u32) -> u32 {
            9
        }

        fn end_encoder(&mut self, _enc: &u32) {
            self.events.push("end".to_string());
        }

        fn submit(&mut self, cb: u32) -> Result<(), Error> {
            self.events.push(format!("submit:{cb}"));
            if self.submit_fails {
                Err(Error::SubmitFailed)
            } else {
                Ok(())
            }
        }

        fn relay(&mut self, job: Self::Job) -> Result<(), Error> {
            self.events.push(format!("relay:{}", job.0));
            if self.relay_fails {
                Err(Error::RelayFailed)
            } else {
                Ok(())
            }
        }

        fn job_kind(&self, job: &Self::Job) -> Kind {
            job.1
        }

        fn flush(&mut self) -> Result<(), Error> {
            self.events.push("flush".to_string());
            if self.flush_fails {
                Err(Error::FlushFailed)
            } else {
                Ok(())
            }
        }

        fn host_wait(&mut self, flag: usize, value: u64) -> Result<(), Error> {
            self.events.push(format!("wait:{flag}:{value}"));
            self.waits.push((flag, value));
            Ok(())
        }

        fn resume_after_publication(&mut self, queue: u32, mode: u64) -> Result<u32, Error> {
            self.events.push(format!("resume:{queue}:{mode}"));
            if self.resume_fails {
                Err(Error::ResumeFailed)
            } else {
                Ok(self.next_enc.pop_front().unwrap_or(42))
            }
        }

        fn signal(&mut self, peer: u32, offset: usize, mode: u64) -> Result<(), Error> {
            self.signals.push((peer, offset, mode));
            Ok(())
        }

        fn peer(&self) -> u32 {
            1
        }

        fn window_word(&self, offset: usize) -> &AtomicU64 {
            &self.win[offset]
        }

        fn retained(&self) -> &AtomicBool {
            &self.retained
        }

        fn write_now(&mut self, writes: u32, flag: usize, value: u64) -> Result<(), Error> {
            self.events.push(format!("write:{writes}:{flag}:{value}"));
            if self.write_fails {
                Err(Error::WriteFailed)
            } else {
                self.writes.push((writes, flag, value));
                Ok(())
            }
        }

        fn drain_using(&mut self) -> Result<(), Error> {
            self.events.push("drain".to_string());
            if self.drain_fails {
                Err(Error::DrainFailed)
            } else {
                Ok(())
            }
        }

        fn queue_command_buffer(&self, queue: u32) -> u32 {
            queue + 1
        }
    }

    /// Port-added: `cut` ends, submits, relays and flushes a job, waits on the
    /// flag, resumes the next encoder with the saved dispatch mode, records the
    /// job kind through the ported stats table and leaves the session healthy.
    #[test]
    fn cut_orders_the_producer_relay_wait_and_resume() {
        let mut m = Mock::new(4);
        m.session.stats = true;
        m.session.rank = 1;
        m.next_enc.push_back(100);
        let mut enc = 5u32;
        cut(&mut m, &mut enc, Some((3, Kind::Pick)), 4, 9).unwrap();
        assert_eq!(enc, 100);
        assert_eq!(
            m.events,
            [
                "dispatch",
                "end",
                "submit:9",
                "relay:3",
                "flush",
                "wait:4:9",
                "resume:77:3"
            ]
        );
        assert_eq!(m.session.metrics.kinds[2].calls, 1);
        assert_eq!(m.session.metrics.calls, 1);
        assert!(m.session.guard.is_none());
        assert!(!m.session.abandoned);

        // no job and flag 0: no relay/flush/wait, Wait kind recorded
        let mut m = Mock::new(1);
        let mut enc = 1u32;
        cut(&mut m, &mut enc, None, 0, 0).unwrap();
        assert_eq!(m.events, ["dispatch", "end", "submit:9", "resume:77:3"]);
        assert_eq!(enc, 42);
        // stats off: the span is not counted (begin disabled -> last None)
        assert_eq!(m.session.metrics.calls, 0);
    }

    /// Port-added: relay or flush failure marks the session abandoned; the cut
    /// wrapper records the error as failure and notes it; a pre-failed host and
    /// a failed guard refuse before any encoder work.
    #[test]
    fn cut_refusals_record_and_abandon() {
        let mut m = Mock::new(1);
        m.relay_fails = true;
        let mut enc = 5u32;
        assert_eq!(cut(&mut m, &mut enc, Some((1, Kind::Send)), 0, 0), Err(Error::RelayFailed));
        assert!(m.session.abandoned);
        assert_eq!(m.session.failure, Some(Error::RelayFailed));
        assert_eq!(m.note, Some(Error::RelayFailed));
        assert_eq!(enc, 5);
        assert_eq!(m.events, ["dispatch", "end", "submit:9", "relay:1"]);
        // second call refuses from the recorded failure, without events
        let mut m = Mock::new(1);
        m.session.failure = Some(Error::TpPeerSilent);
        let mut enc = 5u32;
        assert_eq!(cut(&mut m, &mut enc, None, 0, 0), Err(Error::TpPeerSilent));
        assert!(m.events.is_empty());

        let mut m = Mock::new(1);
        m.flush_fails = true;
        let mut enc = 5u32;
        assert_eq!(cut(&mut m, &mut enc, Some((2, Kind::Reduce)), 0, 0), Err(Error::FlushFailed));
        assert!(m.session.abandoned);

        let mut m = Mock::new(1);
        m.failed = true;
        let mut enc = 5u32;
        assert_eq!(cut(&mut m, &mut enc, None, 0, 0), Err(Error::TpPeerFailed));
        assert!(m.events.is_empty());

        let mut m = Mock::new(1);
        m.session.guard = Some(Guard { failed: false, stopping: true });
        let mut enc = 5u32;
        assert_eq!(cut(&mut m, &mut enc, None, 0, 0), Err(Error::TpStopping));
        assert!(m.events.is_empty());
    }

    /// Port-added: `negotiate` signals mode 1/2 and compares the peer's window
    /// word; a mismatch in either direction is `TpSyncModeMismatch`.
    #[test]
    fn negotiate_checks_the_peer_mode_word() {
        // disabled: peer word 0/1 is fine, 2 mismatches
        let mut m = Mock::new(2);
        negotiate(&mut m, 1, false).unwrap();
        assert_eq!(m.signals, [(1, 1, 1)]);
        assert!(m.waits.is_empty());
        m.win[1].store(2, Ordering::Release);
        assert_eq!(negotiate(&mut m, 1, false), Err(Error::TpSyncModeMismatch));

        // enabled: waits offset 1, then requires word == 2
        let mut m = Mock::new(2);
        m.win[0].store(2, Ordering::Release);
        negotiate(&mut m, 0, true).unwrap();
        assert_eq!(m.signals, [(1, 0, 2)]);
        assert_eq!(m.waits, [(0, 1)]);
        m.win[0].store(3, Ordering::Release);
        assert_eq!(negotiate(&mut m, 0, true), Err(Error::TpSyncModeMismatch));
    }

    /// Port-added: `prepareDrop` succeeds once (drain, submit queue cb, flush,
    /// clears the prior failure, restores the guard, sets drop_ready); every
    /// failure path marks abandoned + retained; an abandoned or already-ready
    /// session short-circuits.
    #[test]
    fn prepare_drop_retains_unless_the_teardown_completes() {
        let mut m = Mock::new(1);
        m.session.failure = Some(Error::FlushFailed);
        m.session.guard = Some(Guard { failed: true, stopping: false });
        assert!(prepare_drop(&mut m, 50));
        assert_eq!(m.events, ["drain", "submit:51", "flush"]);
        assert!(m.session.drop_ready);
        assert_eq!(m.session.guard, Some(Guard { failed: true, stopping: false }));
        assert!(!m.retained.load(Ordering::Acquire));
        // already ready: true, no calls
        m.events.clear();
        assert!(prepare_drop(&mut m, 50));
        assert!(m.events.is_empty());

        for (setup, label) in [
            ("drain_fails", "drain"),
            ("submit_fails", "submit"),
            ("flush_fails", "flush"),
        ] {
            let mut m = Mock::new(1);
            m.session.guard = Some(Guard { failed: true, stopping: false });
            match setup {
                "drain_fails" => m.drain_fails = true,
                "submit_fails" => m.submit_fails = true,
                _ => m.flush_fails = true,
            }
            assert!(!prepare_drop(&mut m, 50), "{label}");
            assert!(m.session.abandoned, "{label}");
            assert!(m.retained.load(Ordering::Acquire), "{label}");
            assert!(!m.session.drop_ready, "{label}");
            assert_eq!(
                m.session.guard,
                Some(Guard { failed: true, stopping: false }),
                "{label}"
            );
        }
        let mut m = Mock::new(1);
        m.session.abandoned = true;
        assert!(!prepare_drop(&mut m, 50));
        assert!(m.retained.load(Ordering::Acquire));
        assert!(m.events.is_empty());
    }

    /// Port-added: `sendNow` without an event writes immediately; with an
    /// event it checks the session first, then writes and flushes, marking
    /// abandonment and recording the failure on either refusal.
    #[test]
    fn send_now_uses_the_direct_write_or_the_event_fast_path() {
        let mut m = Mock::new(1);
        m.session.event = None;
        send_now(&mut m, 7, 2, 3).unwrap();
        assert_eq!(m.writes, [(7, 2, 3)]);
        assert!(!m.session.abandoned);

        let mut m = Mock::new(1);
        send_now(&mut m, 7, 2, 3).unwrap();
        assert_eq!(m.events, ["write:7:2:3", "flush"]);
        assert_eq!(m.writes, [(7, 2, 3)]);

        let mut m = Mock::new(1);
        m.session.abandoned = true;
        assert_eq!(send_now(&mut m, 7, 2, 3), Err(Error::TpStopping));
        assert!(m.writes.is_empty());

        let mut m = Mock::new(1);
        m.write_fails = true;
        assert_eq!(send_now(&mut m, 7, 2, 3), Err(Error::WriteFailed));
        assert!(m.session.abandoned);
        assert_eq!(m.session.failure, Some(Error::WriteFailed));

        let mut m = Mock::new(1);
        m.flush_fails = true;
        assert_eq!(send_now(&mut m, 7, 2, 3), Err(Error::FlushFailed));
        assert!(m.session.abandoned);
        assert_eq!(m.session.failure, Some(Error::FlushFailed));
    }
}
