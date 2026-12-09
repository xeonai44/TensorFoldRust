//! A bounded rolling asynchronous read queue over uncached descriptors,
//! drained before any slot can be published.
//!
//! Port of `zig/src/core/fsr/io_macos.zig` (114 lines). The `Aio` trait is
//! upstream's comptime `Aio`: the wait takes the controls and which of them
//! are in flight (upstream passes a list of pointers). The Darwin control is
//! the libc `aiocb`; the queue's file source is any [`Source`].

use crate::fsr_file::File;
use crate::fsr_reader::{self as reader, ReadError, Request, Span};

/// The queue's own failure beside the read contract's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IoError {
    Read(ReadError),
    ReadFailed,
    /// The mock source's: a fallback read before the queue drained.
    FallbackBeforeDrain,
}

impl std::fmt::Display for IoError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            IoError::Read(e) => e.fmt(f),
            IoError::ReadFailed => f.write_str("ReadFailed"),
            IoError::FallbackBeforeDrain => f.write_str("FallbackBeforeDrain"),
        }
    }
}

impl std::error::Error for IoError {}

impl From<ReadError> for IoError {
    fn from(e: ReadError) -> Self {
        IoError::Read(e)
    }
}

/// One descriptor source the queue reads: its descriptor for the
/// asynchronous path and the positional read the fallback drains with.
pub trait Source {
    type Error;
    fn fd(&self) -> libc::c_int;
    fn read_at(
        &mut self,
        which: usize,
        destination: &mut [u8],
        offset: u64,
    ) -> Result<usize, Self::Error>;
}

/// The asynchronous IO one platform provides (upstream's comptime `Aio`).
pub trait Aio {
    type Control: Default;

    /// Set the control up for one request (no read yet).
    fn prepare(control: &mut Self::Control, fd: libc::c_int, span: Span, destination: &mut [u8]);
    /// Start the read; false when the platform refuses it.
    fn submit(control: &mut Self::Control) -> bool;
    /// The read's status: `EINPROGRESS`, 0, or an error number.
    fn status(control: &Self::Control) -> libc::c_int;
    /// The completed read's result (`-1` on a status error); `destination`
    /// is the buffer it was prepared with, which the Darwin aio already
    /// filled and a mock fills here.
    fn result(control: &mut Self::Control, destination: &mut [u8]) -> isize;
    /// Suspend until one in-flight control completes; `waiting[i]` is the
    /// request index of control `i`, or none.
    fn wait(controls: &mut [Self::Control], waiting: &[Option<usize>]);
}

/// The entry: the Darwin aio queue over uncached descriptors (io_macos.zig:7
/// readMany).
///
/// # Errors
/// The group's, as the source reports them (io_macos.zig:40 group).
pub fn read_many<S: Source>(
    files: &mut [S],
    requests: &mut [Request<'_>],
    stats: &mut reader::Stats,
) -> Result<(), S::Error>
where
    S::Error: From<IoError>,
{
    group::<Darwin, S>(files, requests, stats)
}

/// The Darwin aio binding (io_macos.zig:12 Darwin): the libc `aiocb` is
/// upstream's hand-written extern `Control`.
pub struct Darwin;

/// The Darwin control: the system `aiocb`, zeroed before each prepare as
/// upstream does.
#[derive(Debug)]
pub struct DarwinControl(libc::aiocb);

impl Default for DarwinControl {
    fn default() -> Self {
        // SAFETY: `aiocb` is plain C data (integers, pointers and a sigevent);
        // all-zero is its valid empty state, exactly upstream's
        // `std.mem.zeroes(Control)` before the fields aio_read needs are set.
        DarwinControl(unsafe { std::mem::zeroed() })
    }
}

impl Aio for Darwin {
    type Control = DarwinControl;

    fn prepare(control: &mut DarwinControl, fd: libc::c_int, span: Span, destination: &mut [u8]) {
        *control = DarwinControl::default();
        control.0.aio_fildes = fd;
        control.0.aio_offset = span.offset as libc::off_t;
        control.0.aio_buf = destination.as_mut_ptr().cast();
        control.0.aio_nbytes = destination.len();
    }

    fn submit(control: &mut DarwinControl) -> bool {
        // SAFETY: the aiocb is fully prepared and lives until its result is
        // read; the destination outlives the queue call.
        unsafe { libc::aio_read(&mut control.0) == 0 }
    }

    fn status(control: &DarwinControl) -> libc::c_int {
        // SAFETY: a live aiocb, submitted or not.
        unsafe { libc::aio_error(&control.0) }
    }

    fn result(control: &mut DarwinControl, _destination: &mut [u8]) -> isize {
        // SAFETY: called once for a completed aiocb.
        unsafe { libc::aio_return(&mut control.0) }
    }

    fn wait(controls: &mut [DarwinControl], waiting: &[Option<usize>]) {
        let list: Vec<*const libc::aiocb> = waiting
            .iter()
            .zip(controls.iter())
            .filter_map(|(slot, control)| slot.map(|_| &control.0 as *const libc::aiocb))
            .collect();
        // SAFETY: every pointer names a live aiocb in `controls`; aio_suspend
        // only waits on them.
        unsafe {
            libc::aio_suspend(list.as_ptr(), list.len() as libc::c_int, std::ptr::null());
        }
    }
}

/// The rolling queue (io_macos.zig:40 group): submit into free controls until
/// the bounded window is full, complete what finished, and fall back to
/// positional reads once the platform refuses a submission.
///
/// # Errors
/// [`IoError::Read`] for a group wider than the batch or an invalid request,
/// [`IoError::ReadFailed`] for a failed read (after every submitted read
/// drains), or the source's own error from the fallback drain.
pub fn group<A: Aio, S: Source>(
    files: &mut [S],
    requests: &mut [Request<'_>],
    stats: &mut reader::Stats,
) -> Result<(), S::Error>
where
    S::Error: From<IoError>,
{
    if requests.len() > reader::BATCH_WIDTH {
        return Err(IoError::Read(ReadError::InvalidExpertComponents).into());
    }
    for request in requests.iter() {
        if request.span.file >= files.len() {
            return Err(IoError::Read(ReadError::NoFile).into());
        }
        if request.span.length != request.destination.len() || request.span.offset > i64::MAX as u64
        {
            return Err(IoError::Read(ReadError::InvalidTensorSpan).into());
        }
    }
    let mut controls: [A::Control; reader::WIDTH] = std::array::from_fn(|_| A::Control::default());
    let mut slots: [Option<usize>; reader::WIDTH] = [None; reader::WIDTH];
    let mut next = 0;
    let mut pending = 0;
    let mut fallback = false;
    let mut failure: Option<S::Error> = None;
    loop {
        for i in 0..reader::WIDTH {
            if slots[i].is_some() || next == requests.len() || fallback || failure.is_some() {
                continue;
            }
            let request = &mut requests[next];
            A::prepare(
                &mut controls[i],
                files[request.span.file].fd(),
                request.span,
                &mut *request.destination,
            );
            if !A::submit(&mut controls[i]) {
                fallback = true;
                break;
            }
            slots[i] = Some(next);
            stats.calls += 1;
            next += 1;
            pending += 1;
        }
        if pending == 0 {
            break;
        }
        let mut completed = 0;
        for i in 0..reader::WIDTH {
            let Some(index) = slots[i] else {
                continue;
            };
            let status = A::status(&controls[i]);
            if status == libc::EINPROGRESS {
                continue;
            }
            let request = &mut requests[index];
            let got = A::result(&mut controls[i], &mut *request.destination);
            slots[i] = None;
            pending -= 1;
            completed += 1;
            if status != 0 || got < 0 {
                failure.get_or_insert(IoError::ReadFailed.into());
                continue;
            }
            let n = got as usize;
            if n > request.destination.len() {
                failure.get_or_insert(IoError::Read(ReadError::InvalidReadCount).into());
                continue;
            }
            stats.bytes += n as u64;
            if n != request.destination.len()
                && let Err(err) = finish(files, request, n, stats)
            {
                failure.get_or_insert(err);
            }
        }
        if completed == 0 {
            A::wait(&mut controls, &slots);
        }
    }
    if let Some(err) = failure {
        return Err(err);
    }
    // Resource pressure or unsupported asynchronous reads fall back after
    // every submitted request drains (io_macos.zig:100).
    for request in &mut requests[next..] {
        finish(files, request, 0, stats)?;
    }
    Ok(())
}

/// The fallback positional read of the rest of one request (io_macos.zig:104
/// finish).
fn finish<S: Source>(
    files: &mut [S],
    request: &mut Request<'_>,
    start: usize,
    stats: &mut reader::Stats,
) -> Result<(), S::Error>
where
    S::Error: From<IoError>,
{
    let mut at = start;
    while at < request.destination.len() {
        let n = files[request.span.file].read_at(
            0,
            &mut request.destination[at..],
            request.span.offset + at as u64,
        )?;
        stats.calls += 1;
        if n == 0 {
            return Err(IoError::Read(ReadError::ShortRead).into());
        }
        if n > request.destination.len() - at {
            return Err(IoError::Read(ReadError::InvalidReadCount).into());
        }
        stats.bytes += n as u64;
        at += n;
    }
    Ok(())
}

impl Source for File {
    type Error = crate::fsr_file::FileError;

    fn fd(&self) -> libc::c_int {
        self.descriptor()
    }

    fn read_at(
        &mut self,
        which: usize,
        destination: &mut [u8],
        offset: u64,
    ) -> Result<usize, Self::Error> {
        crate::fsr_reader::FsrReader::read_at(self, which, destination, offset)
    }
}

impl From<IoError> for crate::fsr_file::FileError {
    fn from(e: IoError) -> Self {
        match e {
            IoError::Read(e) => crate::fsr_file::FileError::Reader(e),
            IoError::ReadFailed | IoError::FallbackBeforeDrain => {
                crate::fsr_file::FileError::ReadFailed
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    const DATA: &[u8] = b"abcdefghijklmnopqrstuvwxyz0123456789";

    /// Upstream's Mock (io_macos_test.zig:12), its counters in a thread-local.
    #[derive(Default)]
    struct MockState {
        prepared: usize,
        submitted: usize,
        finished: usize,
        fallback: usize,
        active: usize,
        peak: usize,
        first_finished: bool,
        refilled_before_first: bool,
        reverse_completion: bool,
        fail_submit: usize,
        fail_result: usize,
        short_first: bool,
        require_drained: bool,
        all_queued_before_wait: bool,
    }

    thread_local! {
        static MOCK: RefCell<MockState> = RefCell::new(MockState {
            fail_submit: 99,
            fail_result: 99,
            all_queued_before_wait: true,
            ..MockState::default()
        });
    }

    fn mock<T>(f: impl FnOnce(&mut MockState) -> T) -> T {
        MOCK.with(|m| f(&mut m.borrow_mut()))
    }

    fn reset() {
        MOCK.with(|m| {
            *m.borrow_mut() = MockState {
                fail_submit: 99,
                fail_result: 99,
                all_queued_before_wait: true,
                ..MockState::default()
            };
        });
    }

    #[derive(Default)]
    struct MockControl {
        id: usize,
        ready: bool,
        span: Span,
        len: usize,
    }

    struct Mock;

    impl Aio for Mock {
        type Control = MockControl;

        fn prepare(control: &mut MockControl, fd: libc::c_int, span: Span, destination: &mut [u8]) {
            assert_eq!(fd, 7);
            mock(|m| {
                control.id = m.prepared;
                m.prepared += 1;
            });
            control.span = span;
            control.len = destination.len();
            control.ready = false;
        }

        fn submit(control: &mut MockControl) -> bool {
            let _ = control;
            mock(|m| {
                if m.submitted == m.fail_submit {
                    return false;
                }
                if m.submitted >= reader::WIDTH && !m.first_finished {
                    m.refilled_before_first = true;
                }
                m.submitted += 1;
                m.active += 1;
                m.peak = m.peak.max(m.active);
                true
            })
        }

        fn status(control: &MockControl) -> libc::c_int {
            if !control.ready {
                return libc::EINPROGRESS;
            }
            mock(|m| {
                if control.id == m.fail_result {
                    libc::EIO
                } else {
                    0
                }
            })
        }

        fn result(control: &mut MockControl, destination: &mut [u8]) -> isize {
            assert!(control.ready, "a result is read only after completion");
            mock(|m| {
                m.finished += 1;
                m.active -= 1;
                if control.id == 0 {
                    m.first_finished = true;
                }
                if control.id == m.fail_result {
                    return -1;
                }
                let n = control.len
                    - if m.short_first && control.id == 0 {
                        2
                    } else {
                        0
                    };
                destination[..n].copy_from_slice(&DATA[control.span.offset as usize..][..n]);
                n as isize
            })
        }

        fn wait(controls: &mut [MockControl], waiting: &[Option<usize>]) {
            mock(|m| {
                if m.submitted < 9.min(m.fail_submit) {
                    m.all_queued_before_wait = false;
                }
                for j in 0..waiting.len() {
                    let at = if m.reverse_completion {
                        waiting.len() - 1 - j
                    } else {
                        j
                    };
                    if waiting[at].is_some() {
                        controls[at].ready = true;
                        break;
                    }
                }
            });
        }
    }

    struct MockFile;

    impl Source for MockFile {
        type Error = IoError;

        fn fd(&self) -> libc::c_int {
            7
        }

        fn read_at(
            &mut self,
            _which: usize,
            destination: &mut [u8],
            offset: u64,
        ) -> Result<usize, IoError> {
            mock(|m| {
                if m.require_drained && m.finished != m.submitted {
                    return Err(IoError::FallbackBeforeDrain);
                }
                m.fallback += 1;
                destination.copy_from_slice(&DATA[offset as usize..][..destination.len()]);
                Ok(destination.len())
            })
        }
    }

    fn requests<const N: usize>(memory: &mut [[u8; 4]; N]) -> Vec<Request<'_>> {
        memory
            .iter_mut()
            .enumerate()
            .map(|(i, destination)| Request {
                span: Span {
                    file: 0,
                    offset: (i % 9) as u64 * 4,
                    length: 4,
                },
                destination,
            })
            .collect()
    }

    /// Upstream's first Mock walk (io_macos_test.zig:99): the bounded group is
    /// queued before waiting and a short read is finished synchronously.
    #[test]
    fn queues_the_bounded_component_group_before_waiting_and_restores_short_reads() {
        reset();
        mock(|m| m.short_first = true);
        let mut memory = [[0u8; 4]; 9];
        let mut work = requests(&mut memory);
        let mut stats = reader::Stats::default();
        group::<Mock, _>(&mut [MockFile], &mut work, &mut stats).unwrap();
        assert!(mock(|m| m.all_queued_before_wait));
        assert_eq!(mock(|m| m.finished), 9);
        assert_eq!(mock(|m| m.fallback), 1);
        assert_eq!(stats.calls, 10);
        assert_eq!(stats.bytes, 36);
        drop(work);
        for (i, bytes) in memory.iter().enumerate() {
            assert_eq!(bytes, &DATA[i * 4..][..4]);
        }
    }

    /// Upstream's second Mock walk (io_macos_test.zig:114): a refused submit
    /// falls back only after the submitted reads drain, and a failed result
    /// refuses the group.
    #[test]
    fn resource_fallback_and_failures_drain_every_submitted_read_before_return() {
        reset();
        mock(|m| m.fail_submit = 2);
        mock(|m| m.require_drained = true);
        let mut memory = [[0u8; 4]; 9];
        let mut work = requests(&mut memory);
        let mut stats = reader::Stats::default();
        group::<Mock, _>(&mut [MockFile], &mut work, &mut stats).unwrap();
        assert_eq!(mock(|m| m.finished), 2);
        assert_eq!(mock(|m| m.fallback), 7);
        drop(work);
        for (i, bytes) in memory.iter().enumerate() {
            assert_eq!(bytes, &DATA[i * 4..][..4]);
        }

        reset();
        mock(|m| m.fail_result = 0);
        let mut work = requests(&mut memory);
        let mut stats = reader::Stats::default();
        assert_eq!(
            group::<Mock, _>(&mut [MockFile], &mut work, &mut stats),
            Err(IoError::ReadFailed)
        );
        assert_eq!(mock(|m| m.finished), 9);
        assert_eq!(mock(|m| m.fallback), 0);
    }

    /// Upstream's third walk (io_macos_test.zig:133): the whole group is
    /// validated before the first submit.
    #[test]
    fn validates_the_entire_group_before_submitting_its_first_read() {
        reset();
        let mut memory = [[0u8; 4]; 9];
        let mut work = requests(&mut memory);
        work[8].span.file = 1;
        let mut stats = reader::Stats::default();
        assert_eq!(
            group::<Mock, _>(&mut [MockFile], &mut work, &mut stats),
            Err(IoError::Read(ReadError::NoFile))
        );
        assert_eq!(mock(|m| m.submitted), 0);
    }

    /// Upstream's fourth walk (io_macos_test.zig:143): a completed slot is
    /// refilled while an earlier request is still in flight.
    #[test]
    fn refills_completed_slots_while_an_earlier_request_remains_in_flight() {
        reset();
        mock(|m| m.reverse_completion = true);
        let mut memory = [[0u8; 4]; reader::BATCH_WIDTH];
        let mut work = requests(&mut memory);
        let count = work.len();
        let mut stats = reader::Stats::default();
        group::<Mock, _>(&mut [MockFile], &mut work, &mut stats).unwrap();
        assert!(mock(|m| m.refilled_before_first));
        assert_eq!(mock(|m| m.peak), reader::WIDTH);
        assert_eq!(mock(|m| m.finished), count);
        assert_eq!(mock(|m| m.active), 0);
        assert_eq!(stats.calls, count as u64);
        assert_eq!(stats.bytes, count as u64 * 4);
        drop(work);
        for (i, bytes) in memory.iter().enumerate() {
            assert_eq!(bytes, &DATA[(i % 9) * 4..][..4]);
        }
    }

    /// Upstream's fifth walk (io_macos_test.zig:161): the rolling queue
    /// drains active reads after later submission and completion failures.
    #[test]
    fn rolling_io_drains_active_reads_after_later_submission_and_completion_failures() {
        reset();
        mock(|m| m.reverse_completion = true);
        mock(|m| m.fail_submit = 12);
        mock(|m| m.require_drained = true);
        let mut memory = [[0u8; 4]; reader::BATCH_WIDTH];
        let mut work = requests(&mut memory);
        let count = work.len();
        let mut stats = reader::Stats::default();
        group::<Mock, _>(&mut [MockFile], &mut work, &mut stats).unwrap();
        assert_eq!(mock(|m| m.finished), 12);
        assert_eq!(mock(|m| m.fallback), count - 12);
        assert_eq!(mock(|m| m.active), 0);
        drop(work);
        for (i, bytes) in memory.iter().enumerate() {
            assert_eq!(bytes, &DATA[(i % 9) * 4..][..4]);
        }

        reset();
        mock(|m| m.reverse_completion = true);
        mock(|m| m.fail_result = 12);
        let mut work = requests(&mut memory);
        let mut stats = reader::Stats::default();
        assert_eq!(
            group::<Mock, _>(&mut [MockFile], &mut work, &mut stats),
            Err(IoError::ReadFailed)
        );
        let (submitted, finished) = mock(|m| (m.submitted, m.finished));
        assert!(submitted > reader::WIDTH && submitted < count);
        assert_eq!(submitted, finished);
        assert_eq!(mock(|m| m.active), 0);
    }

    fn temp_path(name: &str) -> std::path::PathBuf {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        std::env::temp_dir().join(format!(
            "tensorfold-fsr-aio-{}-{}-{name}",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ))
    }

    /// Upstream's real fixture walk (io_macos_test.zig:187): exact bytes
    /// through uncached macOS descriptors. The ABI walk is not ported: the
    /// control is the libc crate's `aiocb`, the system header's own binding.
    #[test]
    fn rolling_io_reads_exact_fixture_bytes_through_uncached_macos_descriptors() {
        let path = temp_path("weights");
        std::fs::write(&path, DATA).unwrap();
        let mut file = File::open(&path).unwrap();
        let mut memory = [[0u8; 4]; 18];
        let mut work = requests(&mut memory);
        let mut stats = reader::Stats::default();
        read_many(std::slice::from_mut(&mut file), &mut work, &mut stats).unwrap();
        assert_eq!(stats.bytes, 72);
        drop(work);
        for (i, bytes) in memory.iter().enumerate() {
            assert_eq!(bytes, &DATA[(i % 9) * 4..][..4]);
        }
        drop(file);
        std::fs::remove_file(&path).unwrap();
    }
}
