//! Host-fenced first-touch page residency for mmapped weights before Metal
//! GPU command buffers read them.
//!
//! Port of `zig/src/metal/first_touch.zig` (154 lines). The comptime `Ops`
//! type becomes the [`Ops`] trait and `FirstTouch<Ops>`; the cancellation
//! callback is an owned [`Cancel`] closure.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Instant;

/// Upstream: `first_touch.zig:5  pub const default_chunk_bytes`.
pub const DEFAULT_CHUNK_BYTES: usize = 16 * 1024 * 1024;
/// Upstream: `first_touch.zig:6  pub const default_slow_mb_per_sec`.
pub const DEFAULT_SLOW_MB_PER_SEC: f64 = 150.0;
/// Upstream: `first_touch.zig:7  pub const default_min_measure_bytes`.
pub const DEFAULT_MIN_MEASURE_BYTES: usize = 1024 * 1024;

/// Optional cancellation probe polled before each chunk and page stride
/// during a first-touch walk.
///
/// Upstream: `first_touch.zig:10  pub const Cancel`.
pub struct Cancel {
    probe: Box<dyn Fn() -> bool + Send + Sync>,
}

impl Cancel {
    pub fn new(probe: impl Fn() -> bool + Send + Sync + 'static) -> Cancel {
        Cancel {
            probe: Box::new(probe),
        }
    }

    /// Upstream: `first_touch.zig:15  pub fn isCancelled`.
    pub fn is_cancelled(&self) -> bool {
        (self.probe)()
    }
}

/// Tuning knobs for bounded-chunk madvise and volatile page-stride
/// residency warming.
///
/// Upstream: `first_touch.zig:20  pub const Options`.
pub struct Options {
    pub chunk_bytes: usize,
    pub slow_mb_per_sec: f64,
    pub min_measure_bytes: usize,
    pub label: String,
    pub cancel: Option<Cancel>,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            chunk_bytes: DEFAULT_CHUNK_BYTES,
            slow_mb_per_sec: DEFAULT_SLOW_MB_PER_SEC,
            min_measure_bytes: DEFAULT_MIN_MEASURE_BYTES,
            label: "weights".to_string(),
            cancel: None,
        }
    }
}

/// Telemetry returned by a host-fenced first-touch residency pass.
///
/// Upstream: `first_touch.zig:29  pub const Report`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Report {
    pub bytes_touched: usize,
    pub pages_touched: usize,
    pub chunks_advised: usize,
    pub elapsed_ns: u64,
    pub mb_per_sec: f64,
    pub cancelled: bool,
    pub slow_disk: bool,
    pub fenced: bool,
    pub checksum: u8,
}

/// The host operations the first-touch walk needs (upstream's comptime
/// `Ops` parameter).
pub trait Ops {
    fn page_size() -> usize;
    fn advise_will_need(ptr: *const u8, len: usize);
    fn touch_byte(byte: &u8) -> u8;
    fn fence();
    fn monotonic_ns() -> u64;
    fn warn_slow_disk(label: &str, bytes_touched: usize, mb_per_sec: f64, threshold_mb_per_sec: f64);
}

/// Cross-platform POSIX host operations for page-stride weight residency on
/// macOS and Linux.
///
/// Upstream: `first_touch.zig:57  pub const PosixOps`.
pub struct PosixOps;

#[cfg(unix)]
mod posix {
    use std::ffi::{c_int, c_void};

    unsafe extern "C" {
        fn getpagesize() -> c_int;
        fn madvise(addr: *mut c_void, len: usize, advice: c_int) -> c_int;
    }

    #[cfg(target_os = "macos")]
    const MADV_WILLNEED: c_int = 2;
    #[cfg(not(target_os = "macos"))]
    const MADV_WILLNEED: c_int = 3;

    pub fn page_size() -> usize {
        // SAFETY: getpagesize has no arguments and returns a positive page
        // size on Unix.
        let size = unsafe { getpagesize() };
        if size <= 0 { 4096 } else { size as usize }
    }

    pub fn advise_will_need(ptr: *const u8, len: usize) {
        if len == 0 {
            return;
        }
        let page = page_size();
        let addr = ptr as usize;
        let start = addr & !(page - 1);
        let end = addr
            .saturating_add(len)
            .saturating_add(page - 1)
            & !(page - 1);
        // SAFETY: the aligned range covers only the pages of `ptr[..len]`,
        // which the caller keeps mapped for the call; madvise is advisory and
        // its return value is ignored upstream.
        unsafe {
            let _ = madvise(start as *mut c_void, end.saturating_sub(start), MADV_WILLNEED);
        }
    }
}

#[cfg(not(unix))]
mod posix {
    pub fn page_size() -> usize {
        4096
    }

    pub fn advise_will_need(_ptr: *const u8, _len: usize) {}
}

impl Ops for PosixOps {
    fn page_size() -> usize {
        posix::page_size()
    }

    fn advise_will_need(ptr: *const u8, len: usize) {
        #[cfg(not(windows))]
        posix::advise_will_need(ptr, len);
        #[cfg(windows)]
        let _ = (ptr, len);
    }

    fn touch_byte(byte: &u8) -> u8 {
        // SAFETY: `byte` is a live byte of the mapped weight slice; the
        // volatile read is the first-touch load upstream performs.
        unsafe { (byte as *const u8).read_volatile() }
    }

    fn fence() {
        static FENCE_WORD: AtomicU32 = AtomicU32::new(0);
        let _ = FENCE_WORD.fetch_add(1, Ordering::SeqCst);
    }

    fn monotonic_ns() -> u64 {
        static START: OnceLock<Instant> = OnceLock::new();
        let start = START.get_or_init(Instant::now);
        u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX)
    }

    fn warn_slow_disk(label: &str, bytes_touched: usize, mb_per_sec: f64, threshold_mb_per_sec: f64) {
        eprintln!(
            "{label}: slow weight first-touch ({mb_per_sec:.1} MB/s < {threshold_mb_per_sec:.1} MB/s over {bytes_touched} B); storage may bottleneck load"
        );
    }
}

/// Parameterized host-fenced first-touch walker over a read-only weight byte
/// slice.
///
/// Upstream: `first_touch.zig:90  pub fn FirstTouch(comptime Ops: type)`.
pub struct FirstTouch<O: Ops>(std::marker::PhantomData<O>);

impl<O: Ops> FirstTouch<O> {
    /// Keep bytes mapped until return; cancellation polls between page
    /// faults and cannot interrupt blocked I/O.
    ///
    /// Upstream: `first_touch.zig:94  touch`.
    pub fn touch(bytes: &[u8], opts: &Options) -> Report {
        if bytes.is_empty() {
            return Report::default();
        }
        let raw_page = O::page_size();
        let page = if raw_page == 0 { 4096 } else { raw_page };
        let raw_chunk = if opts.chunk_bytes == 0 {
            DEFAULT_CHUNK_BYTES
        } else {
            opts.chunk_bytes
        };
        let chunk_step = raw_chunk
            .max(page)
            .div_ceil(page)
            .saturating_mul(page);
        let t0 = O::monotonic_ns();
        let mut report = Report::default();
        let mut checksum: u8 = 0;
        let base = bytes.as_ptr() as usize;
        let mut chunk_start = 0usize;
        let cancelled = |opts: &Options| {
            opts.cancel
                .as_ref()
                .is_some_and(Cancel::is_cancelled)
        };
        while chunk_start < bytes.len() {
            if cancelled(opts) {
                report.cancelled = true;
                break;
            }
            let rem = (base + chunk_start) % page;
            let chunk_cap = chunk_step - rem;
            let chunk_end = chunk_start + chunk_cap.min(bytes.len() - chunk_start);
            // SAFETY: `chunk_start` is within `bytes` and the range stays
            // inside the slice until `chunk_end`.
            let chunk_ptr = unsafe { bytes.as_ptr().add(chunk_start) };
            O::advise_will_need(chunk_ptr, chunk_end - chunk_start);
            report.chunks_advised += 1;
            let mut off = chunk_start;
            while off < chunk_end {
                if cancelled(opts) {
                    report.cancelled = true;
                    break;
                }
                // SAFETY: `off` is within the live slice.
                let byte = unsafe { &*bytes.as_ptr().add(off) };
                checksum ^= O::touch_byte(byte);
                report.pages_touched += 1;
                let step = if off == chunk_start && rem != 0 {
                    page - rem
                } else {
                    page
                };
                let page_end = off + step.min(chunk_end - off);
                report.bytes_touched += page_end - off;
                if page_end >= chunk_end {
                    break;
                }
                off = page_end;
            }
            if report.cancelled {
                break;
            }
            chunk_start = chunk_end;
        }
        if report.pages_touched > 0 {
            O::fence();
            report.fenced = true;
        }
        std::hint::black_box(checksum);
        report.checksum = checksum;
        let t1 = O::monotonic_ns();
        report.elapsed_ns = t1.saturating_sub(t0);
        if report.elapsed_ns > 0 && report.bytes_touched > 0 {
            let bytes_f = report.bytes_touched as f64;
            let ns_f = report.elapsed_ns as f64;
            report.mb_per_sec = (bytes_f * 1000.0) / ns_f;
            let slow = report.bytes_touched >= opts.min_measure_bytes
                && opts.slow_mb_per_sec > 0.0
                && report.mb_per_sec < opts.slow_mb_per_sec;
            if !report.cancelled && slow {
                report.slow_disk = true;
                O::warn_slow_disk(
                    &opts.label,
                    report.bytes_touched,
                    report.mb_per_sec,
                    opts.slow_mb_per_sec,
                );
            }
        }
        report
    }
}

/// The active host operations' walker (upstream: `first_touch.zig:146 Host`).
pub type Host = FirstTouch<PosixOps>;

/// Convenience entry point for host-fenced first-touch weight residency on
/// the active OS.
///
/// Upstream: `first_touch.zig:150  pub fn touch`.
pub fn touch(bytes: &[u8], opts: &Options) -> Report {
    Host::touch(bytes, opts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resident::{
        ReserveBuffer, ResidentFor, ResidencyRuntime, ResidencyTarget,
    };
    use std::sync::{Mutex, MutexGuard, OnceLock};

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Event {
        Advise,
        Touch,
        Fence,
        Warn,
    }

    struct State {
        page_size: usize,
        clock_ns: u64,
        clock_step_ns: u64,
        events: Vec<Event>,
        touched_addrs: Vec<usize>,
        advise_bytes: usize,
        fence_count: usize,
        warn_count: usize,
    }

    const fn initial_state(page_size: usize, clock_step_ns: u64) -> State {
        State {
            page_size,
            clock_ns: 1_000_000,
            clock_step_ns,
            events: Vec::new(),
            touched_addrs: Vec::new(),
            advise_bytes: 0,
            fence_count: 0,
            warn_count: 0,
        }
    }

    static MOCK: Mutex<State> = Mutex::new(initial_state(4096, 1000));

    fn mock() -> MutexGuard<'static, State> {
        MOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn reset_mock(page_size: usize, clock_step_ns: u64) {
        *mock() = initial_state(page_size, clock_step_ns);
    }

    fn test_lock() -> MutexGuard<'static, ()> {
        static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        LOCK.get_or_init(|| Mutex::new(()))
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    struct MockOps;

    impl Ops for MockOps {
        fn page_size() -> usize {
            mock().page_size
        }

        fn advise_will_need(_ptr: *const u8, len: usize) {
            let mut s = mock();
            s.advise_bytes += len;
            s.events.push(Event::Advise);
        }

        fn touch_byte(byte: &u8) -> u8 {
            let value = *byte;
            let mut s = mock();
            s.touched_addrs.push(byte as *const u8 as usize);
            s.events.push(Event::Touch);
            value
        }

        fn fence() {
            let mut s = mock();
            s.fence_count += 1;
            s.events.push(Event::Fence);
        }

        fn monotonic_ns() -> u64 {
            let mut s = mock();
            let now = s.clock_ns;
            s.clock_ns += s.clock_step_ns;
            now
        }

        fn warn_slow_disk(_label: &str, _bytes: usize, _mb: f64, _threshold: f64) {
            let mut s = mock();
            s.warn_count += 1;
            s.events.push(Event::Warn);
        }
    }

    type MockTouch = FirstTouch<MockOps>;

    fn touched_len() -> usize {
        mock().touched_addrs.len()
    }

    #[repr(align(16384))]
    struct Aligned16k([u8; 64 * 1024]);

    #[repr(align(4096))]
    struct Aligned4k([u8; 16384]);

    #[repr(align(4096))]
    struct Aligned32k([u8; 32 * 1024]);

    /// Upstream: `first_touch_test.zig:130  test "first touch: full
    /// page-stride coverage and strict advise -> touch -> fence sequencing"`.
    #[test]
    fn full_page_stride_coverage_and_advise_touch_fence_sequencing() {
        let _guard = test_lock();
        let mut aligned = Aligned16k([0; 64 * 1024]);
        for (i, b) in aligned.0.iter_mut().enumerate() {
            *b = ((i * 31 + 7) & 0xff) as u8;
        }
        for pg in [4096usize, 16384] {
            reset_mock(pg, 10_000);
            let rep = MockTouch::touch(
                &aligned.0,
                &Options {
                    chunk_bytes: pg * 2,
                    min_measure_bytes: 1,
                    slow_mb_per_sec: 0.0,
                    ..Options::default()
                },
            );
            let want = aligned.0.len() / pg;
            assert!(
                rep.bytes_touched == aligned.0.len()
                    && rep.pages_touched == want
                    && rep.chunks_advised == want / 2
            );
            {
                let s = mock();
                assert_eq!(s.advise_bytes, aligned.0.len());
                assert_eq!(s.fence_count, 1);
                assert_eq!(s.events[0], Event::Advise);
                assert_eq!(s.events[s.events.len() - 1], Event::Fence);
                let mut xsum: u8 = 0;
                for p in 0..want {
                    assert_eq!(
                        &aligned.0[p * pg] as *const u8 as usize,
                        s.touched_addrs[p]
                    );
                    xsum ^= aligned.0[p * pg];
                }
                assert_eq!(xsum, rep.checksum);
            }
            assert!(rep.fenced && !rep.cancelled && !rep.slow_disk);
        }
    }

    /// Upstream: `first_touch_test.zig:148  test "first touch: unaligned
    /// start/tail bytes and zero-length slices"`.
    #[test]
    fn unaligned_start_tail_bytes_and_zero_length_slices() {
        let _guard = test_lock();
        let backing = Aligned4k([0x5a; 16384]);
        let slice = &backing.0[4090..4096 * 2 + 13];
        reset_mock(4096, 1000);
        let rep = MockTouch::touch(
            slice,
            &Options {
                chunk_bytes: 8192,
                slow_mb_per_sec: 0.0,
                ..Options::default()
            },
        );
        assert!(
            rep.bytes_touched == slice.len()
                && rep.pages_touched == 3
                && rep.chunks_advised == 2
                && rep.fenced
        );
        {
            let s = mock();
            assert_eq!(
                &s.touched_addrs[..3],
                &[
                    &backing.0[4090] as *const u8 as usize,
                    &backing.0[4096] as *const u8 as usize,
                    &backing.0[8192] as *const u8 as usize,
                ]
            );
        }
        reset_mock(4096, 1000);
        let empty = MockTouch::touch(&[], &Options::default());
        assert!(
            empty.bytes_touched == 0
                && empty.pages_touched == 0
                && !empty.fenced
                && mock().events.is_empty()
        );
    }

    /// Upstream: `first_touch_test.zig:162  test "first touch: mid-touch
    /// cancellation and slow-disk warning threshold"`.
    #[test]
    fn mid_touch_cancellation_and_slow_disk_warning_threshold() {
        let _guard = test_lock();
        let aligned = Aligned32k([0x3c; 32 * 1024]);
        let buf = &aligned.0;
        reset_mock(4096, 10_000_000_000);
        let c_rep = MockTouch::touch(
            buf,
            &Options {
                chunk_bytes: 8192,
                min_measure_bytes: 1,
                slow_mb_per_sec: 500.0,
                cancel: Some(Cancel::new(move || touched_len() >= 3)),
                ..Options::default()
            },
        );
        {
            let s = mock();
            assert!(c_rep.cancelled && c_rep.fenced && !c_rep.slow_disk);
            assert_eq!(s.warn_count, 0);
        }
        assert!(c_rep.pages_touched == 3 && c_rep.bytes_touched == 3 * 4096);
        reset_mock(4096, 1_000_000);
        let slow = MockTouch::touch(
            &buf[..16384],
            &Options {
                min_measure_bytes: 1,
                slow_mb_per_sec: 100.0,
                label: "shard0".to_string(),
                ..Options::default()
            },
        );
        assert!(slow.slow_disk && slow.mb_per_sec < 100.0 && mock().warn_count == 1);
        reset_mock(4096, 10_000);
        let fast = MockTouch::touch(
            &buf[..16384],
            &Options {
                min_measure_bytes: 1,
                slow_mb_per_sec: 100.0,
                label: "shard0".to_string(),
                ..Options::default()
            },
        );
        assert!(!fast.slow_disk && fast.mb_per_sec > 100.0 && mock().warn_count == 0);
    }

    // ----- FakeResidency: the CPU stand-in for the Metal residency runtime -----

    static FAKE_STEPS: Mutex<Vec<u8>> = Mutex::new(Vec::new());

    fn push_step(step: u8) {
        FAKE_STEPS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(step);
    }

    #[derive(Clone)]
    struct FakeSet;

    #[derive(Clone)]
    struct FakeBuffer {
        id: usize,
        len: u64,
    }

    impl ReserveBuffer for FakeBuffer {
        fn key(&self) -> usize {
            self.id
        }

        fn length(&self) -> u64 {
            self.len
        }
    }

    impl ResidencyTarget<FakeBuffer> for FakeSet {
        fn add(&self, _buffer: &FakeBuffer) {}

        fn remove(&self, _buffer: &FakeBuffer) {}

        fn commit(&self) {}
    }

    struct FakeResidency;

    impl ResidencyRuntime for FakeResidency {
        type Device = ();
        type Queue = ();
        type Buffer = FakeBuffer;
        type Set = FakeSet;

        fn residency_set(_device: &(), _capacity: usize) -> Result<FakeSet, String> {
            Ok(FakeSet)
        }

        fn buffer(_device: &(), _len: usize) -> Result<FakeBuffer, String> {
            Ok(FakeBuffer { id: 7, len: 4096 })
        }

        fn set_request_residency(_set: &FakeSet) {
            push_step(2);
        }

        fn queue_add(_queue: &(), _set: &FakeSet) {
            push_step(3);
        }

        fn queue_remove(_queue: &(), _set: &FakeSet) {}

        fn total_ram() -> Option<u64> {
            Some(64 * (1 << 30))
        }
    }

    /// Upstream: `first_touch_test.zig:173  test "first touch: real temp mmap
    /// preserves bytes and Resident pre-touch precedes requestResidency"`.
    #[test]
    fn real_temp_mmap_preserves_bytes_and_pretouch_precedes_request_residency() {
        let _guard = test_lock();
        let page = posix::page_size();
        let data: Vec<u8> = (0..page * 2 + 137)
            .map(|i| ((i * 17 + 3) & 0xff) as u8)
            .collect();
        let path = std::env::temp_dir().join(format!(
            "tf-first-touch-{}-{}.bin",
            std::process::id(),
            line!()
        ));
        std::fs::write(&path, &data).expect("write temp");
        let mut mapped = crate::device::MappedFile::open(&path).expect("map");
        let rep = mapped.touch_resident(&Options {
            chunk_bytes: page,
            slow_mb_per_sec: 0.0,
            ..Options::default()
        });
        assert!(
            rep.bytes_touched == data.len()
                && rep.pages_touched == 3
                && rep.fenced
                && !rep.cancelled
        );
        assert_eq!(mapped.as_slice(), &data[..]);
        mapped.deinit();
        let _ = std::fs::remove_file(&path);

        FAKE_STEPS.lock().unwrap_or_else(|e| e.into_inner()).clear();
        let hook = || push_step(1);
        let buffers = [FakeBuffer { id: 9, len: 4096 }];
        let mut owner = ResidentFor::<FakeResidency>::hold_under_with_pre_touch(
            &(),
            (),
            &buffers,
            "ft",
            None,
            Some(&hook),
        )
        .expect("set")
        .expect("held");
        owner.deinit();
        assert_eq!(
            *FAKE_STEPS.lock().unwrap_or_else(|e| e.into_inner()),
            vec![1, 2, 3]
        );
    }
}
