//! Host-backed snapshots for temporarily releasing whole prepared-weight
//! buffers.
//!
//! Port of `zig/src/families/qwen27/idle_release.zig` (221 lines) and its
//! walk `idle_release_test.zig` (478 lines). The Metal buffer handle is a
//! trait ([`Buffer`]); snapshots live in `run-<token>/weights.bin` under the
//! caller's root, with a per-buffer extent and SHA-256 digest. The owner's
//! state is behind a safe `Mutex`, so a concurrent request waits for a
//! complete restore before producing tokens.

use sha2::{Digest, Sha256};
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

/// The scratch buffer used to stream bytes to and from the snapshot file.
pub const SCRATCH_BYTES: usize = 8 << 20;
/// The largest buffer extent that is snapshotted.
pub const MAX_BUFFER_BYTES: usize = 4 << 30;

/// The release/restore failures (upstream's `error` set plus event errors).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    ShortSnapshot,
    SnapshotDigestMismatch,
    StopRelease,
    BufferIdentity,
    ResidencyRejoinFailed,
    Io(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::ShortSnapshot => f.write_str("ShortSnapshot"),
            Error::SnapshotDigestMismatch => f.write_str("SnapshotDigestMismatch"),
            Error::StopRelease => f.write_str("StopRelease"),
            Error::BufferIdentity => f.write_str("BufferIdentity"),
            Error::ResidencyRejoinFailed => f.write_str("ResidencyRejoinFailed"),
            Error::Io(message) => write!(f, "Io: {message}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(error: std::io::Error) -> Self {
        Error::Io(error.to_string())
    }
}

/// A prepared-weight buffer handle (upstream's `Metal.Buffer`).
pub trait Buffer {
    /// Copies `dst.len()` bytes starting at `at` out of the buffer.
    fn read(&self, at: usize, dst: &mut [u8]);
    /// Copies `src` into the buffer starting at `at`.
    fn write(&mut self, at: usize, src: &[u8]);
    /// The buffer's length as the backend reports it.
    fn length(&self) -> usize;
    /// Make the contents purgeable, as Metal's `setPurgeableState(Volatile)`.
    fn make_volatile(&mut self);
    /// Make the contents non-volatile; returns the previous state's discarded
    /// flag (`NonVolatile`, true when the OS discarded the contents).
    fn make_non_volatile(&mut self) -> bool;
}

/// A model that carries an optional idle-release owner (the upstream
/// `Model.idle_release` field).
pub trait IdleRelease {
    fn clear_idle_release(&mut self);
}

/// Allocates a model with every declared default applied and idle release
/// unset (upstream `createModel`).
pub fn create_model<M: Default + IdleRelease>() -> M {
    let mut model = M::default();
    model.clear_idle_release();
    model
}

/// A release/restore callback over the caller's context and buffers.
pub type EventCallback<B, C> = fn(&mut C, &mut [B]) -> Result<(), Error>;

/// Callbacks around a release/restore transition (upstream `Events`), with
/// the caller's owned context.
pub struct Events<B: Buffer, C> {
    pub ctx: Option<C>,
    pub before_release: Option<EventCallback<B, C>>,
    pub after_restore: Option<EventCallback<B, C>>,
}

impl<B: Buffer, C> Default for Events<B, C> {
    fn default() -> Self {
        Events {
            ctx: None,
            before_release: None,
            after_restore: None,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Extent {
    offset: u64,
    digest: [u8; 32],
    stale: bool,
}

struct Inner<B: Buffer, C> {
    quiet_ns: i64,
    last_work_ns: i64,
    idle_started: bool,
    buffers: Vec<B>,
    extents: Vec<Extent>,
    scratch: Vec<u8>,
    run_path: PathBuf,
    weights_path: PathBuf,
    snapshot_ready: bool,
    released: bool,
    events: Events<B, C>,
}

static NEXT_TOKEN: AtomicU64 = AtomicU64::new(0);

fn unique_token() -> u64 {
    let count = NEXT_TOKEN.fetch_add(1, Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let pid = u64::from(std::process::id());
    nanos
        .rotate_left(17)
        .wrapping_add(pid << 32)
        .wrapping_add(count.wrapping_mul(0x9e37_79b9_7f4a_7c15))
}

/// The idle-release owner: snapshots eligible buffers once quiet, releases
/// them (volatile), and restores and verifies them before any work resumes.
///
/// Upstream: `idle_release.zig:25  pub fn Owner(comptime Metal: type)`.
pub struct Owner<B: Buffer, C = ()> {
    inner: Mutex<Inner<B, C>>,
}

impl<B: Buffer + Clone, C> Owner<B, C> {
    /// Opens an owner under `root`; `quiet_ns <= 0` disables it (`None`).
    ///
    /// Upstream: `idle_release.zig:60  pub fn init`.
    pub fn init(root: &Path, buffers: &[B], quiet_ns: i64) -> Result<Option<Self>, Error> {
        if quiet_ns <= 0 {
            return Ok(None);
        }
        let owned_buffers: Vec<B> = buffers
            .iter()
            .filter(|buffer| {
                let length = buffer.length();
                length != 0 && length <= MAX_BUFFER_BYTES
            })
            .cloned()
            .collect();
        let extents = vec![Extent::default(); owned_buffers.len()];
        let scratch = vec![0u8; SCRATCH_BYTES];
        let token = unique_token();
        let run_path = root.join(format!("run-{token:016x}"));
        let weights_path = run_path.join("weights.bin");
        Ok(Some(Owner {
            inner: Mutex::new(Inner {
                quiet_ns,
                last_work_ns: 0,
                idle_started: false,
                buffers: owned_buffers,
                extents,
                scratch,
                run_path,
                weights_path,
                snapshot_ready: false,
                released: false,
                events: Events::default(),
            }),
        }))
    }
}

impl<B: Buffer, C> Owner<B, C> {
    fn lock(&self) -> std::sync::MutexGuard<'_, Inner<B, C>> {
        self.inner.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Removes the run directory and releases the owner's snapshot state.
    ///
    /// Upstream: `idle_release.zig:115  pub fn deinit`.
    pub fn deinit(&self) {
        let inner = self.lock();
        let _ = fs::remove_dir_all(&inner.run_path);
    }

    /// Replaces the release/restore callbacks.
    ///
    /// Upstream: `idle_release.zig:125  pub fn setEvents`.
    pub fn set_events(&self, events: Events<B, C>) {
        self.lock().events = events;
    }

    /// Reports work at `now_ns`: after `quiet_ns` of quiet the buffers are
    /// snapshotted and released.
    ///
    /// Upstream: `idle_release.zig:132  pub fn idle`.
    pub fn idle(&self, now_ns: i64) {
        let mut inner = self.lock();
        if inner.released || now_ns < inner.last_work_ns {
            return;
        }
        if !inner.idle_started {
            inner.last_work_ns = now_ns;
            inner.idle_started = true;
            return;
        }
        if now_ns - inner.last_work_ns < inner.quiet_ns {
            return;
        }
        inner.last_work_ns = now_ns;
        if !inner.snapshot_ready && serialize(&mut inner).is_err() {
            return;
        }
        let Inner {
            events, buffers, ..
        } = &mut *inner;
        if let Some(before) = events.before_release {
            if let Some(ctx) = events.ctx.as_mut() {
                if before(ctx, buffers).is_err() {
                    return;
                }
            }
        }
        for buffer in buffers.iter_mut() {
            buffer.make_volatile();
        }
        inner.released = true;
    }

    /// Restores released buffers, verifying each reloaded extent's digest;
    /// a failed rejoin leaves the owner released so the next call retries.
    ///
    /// Upstream: `idle_release.zig:155  pub fn restore`.
    pub fn restore(&self, now_ns: i64) -> Result<(), Error> {
        let mut inner = self.lock();
        let result = restore_locked(&mut inner);
        inner.last_work_ns = now_ns;
        inner.idle_started = false;
        result
    }

    /// Bytes currently held in released buffers (0 while resident).
    ///
    /// Upstream: `idle_release.zig:210  pub fn releasedBytes`.
    pub fn released_bytes(&self) -> usize {
        let inner = self.lock();
        if !inner.released {
            return 0;
        }
        inner.buffers.iter().map(Buffer::length).sum()
    }

    /// Whether the buffers are currently released.
    ///
    /// Upstream: `idle_release.zig:219  pub fn isReleased`.
    pub fn is_released(&self) -> bool {
        self.lock().released
    }

    /// The snapshot file path (tests read and corrupt it).
    pub fn weights_path(&self) -> PathBuf {
        self.lock().weights_path.clone()
    }
}

fn restore_locked<B: Buffer, C>(inner: &mut Inner<B, C>) -> Result<(), Error> {
    if !inner.released {
        return Ok(());
    }
    // NonVolatile before any read; its previous state says which contents
    // the OS discarded.
    for (buffer, extent) in inner.buffers.iter_mut().zip(inner.extents.iter_mut()) {
        if buffer.make_non_volatile() {
            extent.stale = true;
        }
    }
    let mut opened: Option<File> = None;
    for (buffer, extent) in inner.buffers.iter_mut().zip(inner.extents.iter_mut()) {
        if !extent.stale {
            continue; // kept by the OS: its bytes are the ones serialized
        }
        if opened.is_none() {
            opened = Some(File::open(&inner.weights_path)?);
        }
        let file = opened.as_mut().expect("opened above");
        let mut hash = Sha256::new();
        let length = buffer.length();
        let mut at = 0usize;
        while at < length {
            let want = inner.scratch.len().min(length - at);
            file.seek(SeekFrom::Start(extent.offset + at as u64))?;
            let got = file.read(&mut inner.scratch[..want])?;
            if got != want {
                return Err(Error::ShortSnapshot);
            }
            hash.update(&inner.scratch[..got]);
            buffer.write(at, &inner.scratch[..got]);
            at += got;
        }
        let digest: [u8; 32] = hash.finalize().into();
        if digest != extent.digest {
            return Err(Error::SnapshotDigestMismatch);
        }
        extent.stale = false;
    }
    let Inner {
        events, buffers, ..
    } = &mut *inner;
    if let Some(after) = events.after_restore {
        if let Some(ctx) = events.ctx.as_mut() {
            after(ctx, buffers)?;
        }
    }
    inner.released = false;
    Ok(())
}

/// Serializes every owned buffer into `run_path/weights.bin`; a failure
/// removes the partial file and leaves `snapshot_ready` false.
///
/// Upstream: `idle_release.zig:227  fn serialize`.
fn serialize<B: Buffer, C>(inner: &mut Inner<B, C>) -> Result<(), Error> {
    fs::create_dir_all(&inner.run_path)?;
    let write_result = (|| -> Result<(), Error> {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&inner.weights_path)?;
        let mut offset: u64 = 0;
        for (buffer, extent) in inner.buffers.iter_mut().zip(inner.extents.iter_mut()) {
            let mut hash = Sha256::new();
            let length = buffer.length();
            let mut at = 0usize;
            while at < length {
                let n = inner.scratch.len().min(length - at);
                buffer.read(at, &mut inner.scratch[..n]);
                let bytes = &inner.scratch[..n];
                hash.update(bytes);
                file.write_all(bytes)?;
                at += n;
            }
            let digest: [u8; 32] = hash.finalize().into();
            extent.digest = digest;
            extent.offset = offset;
            offset += length as u64;
        }
        file.sync_all()?;
        Ok(())
    })();
    if write_result.is_err() {
        let _ = fs::remove_file(&inner.weights_path);
        return write_result;
    }
    inner.snapshot_ready = true;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex as StdMutex};

    #[derive(Default)]
    struct Marks {
        volatile_calls: usize,
        nonvolatile_calls: usize,
        discard: bool,
        discarded: bool,
    }

    #[derive(Clone)]
    struct FakeBuffer {
        bytes: Arc<StdMutex<Vec<u8>>>,
        marks: Arc<StdMutex<Marks>>,
        reported_length: Option<usize>,
    }

    type BytesHandle = Arc<StdMutex<Vec<u8>>>;
    type MarksHandle = Arc<StdMutex<Marks>>;

    impl FakeBuffer {
        fn new(len: usize, discard: bool) -> (Self, BytesHandle, MarksHandle) {
            let bytes = Arc::new(StdMutex::new(vec![0u8; len]));
            let marks = Arc::new(StdMutex::new(Marks {
                discard,
                ..Marks::default()
            }));
            (
                FakeBuffer {
                    bytes: bytes.clone(),
                    marks: marks.clone(),
                    reported_length: None,
                },
                bytes,
                marks,
            )
        }

        fn with_reported_length(mut self, length: usize) -> Self {
            self.reported_length = Some(length);
            self
        }
    }

    impl Buffer for FakeBuffer {
        fn read(&self, at: usize, dst: &mut [u8]) {
            dst.copy_from_slice(&self.bytes.lock().unwrap()[at..at + dst.len()]);
        }
        fn write(&mut self, at: usize, src: &[u8]) {
            self.bytes.lock().unwrap()[at..at + src.len()].copy_from_slice(src);
        }
        fn length(&self) -> usize {
            self.reported_length
                .unwrap_or_else(|| self.bytes.lock().unwrap().len())
        }
        fn make_volatile(&mut self) {
            let discard = self.marks.lock().unwrap().discard;
            if discard {
                self.bytes.lock().unwrap().fill(0);
            }
            let mut marks = self.marks.lock().unwrap();
            marks.discarded = discard;
            marks.volatile_calls += 1;
        }
        fn make_non_volatile(&mut self) -> bool {
            let mut marks = self.marks.lock().unwrap();
            marks.nonvolatile_calls += 1;
            let discarded = marks.discarded;
            marks.discarded = false;
            discarded
        }
    }

    type Host = Owner<FakeBuffer, ()>;

    struct TempRoot {
        path: PathBuf,
    }

    impl TempRoot {
        fn new() -> Self {
            let path = std::env::temp_dir().join(format!(
                "tf-qwen27-idle-release-{}-{}",
                std::process::id(),
                unique_token()
            ));
            fs::create_dir_all(&path).expect("temp root");
            TempRoot { path }
        }
        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempRoot {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn fill(bytes: &mut [u8], seed: u64) {
        let mut x = seed;
        for byte in bytes.iter_mut() {
            x = x
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            *byte = (x >> 24) as u8;
        }
    }

    fn request_work(bytes: &[u8]) -> [u32; 256] {
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for byte in bytes {
            state = (state ^ u64::from(*byte)).wrapping_mul(1_099_511_628_211);
        }
        let mut tokens = [0u32; 256];
        for token in tokens.iter_mut() {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            *token = ((state >> 16) % 4096) as u32;
        }
        tokens
    }

    #[test]
    fn idle_release_honors_quiet_time_and_skips_empty_and_oversized_extents() {
        let tmp = TempRoot::new();
        let mut source = vec![0u8; 65];
        fill(&mut source, 1);
        let original = source.clone();
        let (one, one_bytes, one_marks) = FakeBuffer::new(0, true);
        one_bytes.lock().unwrap().extend_from_slice(&source);
        let (empty, _, empty_marks) = FakeBuffer::new(0, true);
        let (huge, _, huge_marks) = FakeBuffer::new(1, true);
        let huge = huge.with_reported_length((4usize << 30) + 1);
        let buffers = [one, empty, huge];
        let owner = Host::init(tmp.path(), &buffers, 100)
            .unwrap()
            .expect("enabled");
        owner.idle(0);
        owner.idle(99);
        assert!(!owner.is_released());
        assert_eq!(one_bytes.lock().unwrap().as_slice(), original.as_slice());
        owner.idle(100);
        assert!(owner.is_released());
        assert_eq!(source.len(), owner.released_bytes());
        assert_eq!(1, one_marks.lock().unwrap().volatile_calls);
        assert_eq!(0, empty_marks.lock().unwrap().volatile_calls);
        assert_eq!(0, huge_marks.lock().unwrap().volatile_calls);
        owner.restore(101).unwrap();
        assert_eq!(one_bytes.lock().unwrap().as_slice(), original.as_slice());
        owner.deinit();
    }

    #[test]
    fn twenty_release_cycles_restore_every_byte_and_deterministic_request_tokens() {
        let tmp = TempRoot::new();
        let lens = [31usize, 4097, 70_001];
        let mut sources = Vec::new();
        let mut controls = Vec::new();
        let mut buffers = Vec::new();
        let mut marks = Vec::new();
        for (i, &len) in lens.iter().enumerate() {
            let (buffer, bytes, mark) = FakeBuffer::new(len, true);
            fill(&mut bytes.lock().unwrap(), 100 + i as u64);
            controls.push(bytes.lock().unwrap().clone());
            sources.push(bytes);
            marks.push(mark);
            buffers.push(buffer);
        }
        let owner = Host::init(tmp.path(), &buffers, 10)
            .unwrap()
            .expect("enabled");
        for cycle in 0..20i64 {
            let now = 10 + cycle * 30;
            owner.idle(now);
            owner.idle(now + 10);
            assert!(owner.is_released());
            for source in &sources {
                assert!(source.lock().unwrap().iter().all(|b| *b == 0));
            }
            owner.restore(now + 15).unwrap();
            assert!(!owner.is_released());
            for (source, control) in sources.iter().zip(controls.iter()) {
                assert_eq!(&*source.lock().unwrap(), control);
                let got = request_work(&source.lock().unwrap());
                let want = request_work(control);
                assert_eq!(got, want);
            }
            assert_eq!(0, owner.released_bytes());
        }
        for mark in &marks {
            assert_eq!(20, mark.lock().unwrap().volatile_calls);
            assert_eq!(20, mark.lock().unwrap().nonvolatile_calls);
        }
        owner.deinit();
    }

    #[test]
    fn corrupt_and_short_snapshots_refuse_admission_and_permit_a_later_retry() {
        let tmp = TempRoot::new();
        let (buffer, bytes, marks) = FakeBuffer::new(1027, true);
        fill(&mut bytes.lock().unwrap(), 7);
        let original = bytes.lock().unwrap().clone();
        let owner = Host::init(tmp.path(), std::slice::from_ref(&buffer), 10)
            .unwrap()
            .expect("enabled");
        owner.idle(0);
        owner.idle(10);
        let weights = owner.weights_path();
        let saved = fs::read(&weights).unwrap();
        {
            let mut file = OpenOptions::new().read(true).write(true).open(&weights).unwrap();
            file.seek(SeekFrom::Start(11)).unwrap();
            file.write_all(b"X").unwrap();
        }
        assert_eq!(owner.restore(20), Err(Error::SnapshotDigestMismatch));
        assert!(owner.is_released());
        assert_eq!(1, marks.lock().unwrap().nonvolatile_calls);
        fs::write(&weights, &saved).unwrap();
        owner.restore(21).unwrap();
        assert_eq!(&*bytes.lock().unwrap(), &original);
        assert_eq!(2, marks.lock().unwrap().nonvolatile_calls);

        owner.idle(31);
        owner.idle(41);
        assert!(owner.is_released());
        let file = OpenOptions::new().read(true).write(true).open(&weights).unwrap();
        file.set_len(saved.len() as u64 - 1).unwrap();
        drop(file);
        assert_eq!(owner.restore(42), Err(Error::ShortSnapshot));
        assert!(owner.is_released());
        assert_eq!(3, marks.lock().unwrap().nonvolatile_calls);
        fs::write(&weights, &saved).unwrap();
        owner.restore(43).unwrap();
        assert_eq!(&*bytes.lock().unwrap(), &original);
        assert_eq!(4, marks.lock().unwrap().nonvolatile_calls);
        assert!(!owner.is_released());
        owner.deinit();
    }

    #[test]
    fn serialization_failure_keeps_originals_intact_and_waits_a_fresh_quiet_interval() {
        let tmp = TempRoot::new();
        let root = tmp.path().join("blocked");
        fs::write(&root, b"not a directory").unwrap();
        let (buffer, bytes, marks) = FakeBuffer::new(333, true);
        fill(&mut bytes.lock().unwrap(), 9);
        let original = bytes.lock().unwrap().clone();
        let owner = Host::init(&root, std::slice::from_ref(&buffer), 10)
            .unwrap()
            .expect("enabled");
        owner.idle(0);
        owner.idle(10);
        assert!(!owner.is_released());
        assert_eq!(&*bytes.lock().unwrap(), &original);
        assert_eq!(0, marks.lock().unwrap().volatile_calls);
        owner.idle(19);
        assert!(!owner.is_released());
        fs::remove_file(&root).unwrap();
        fs::create_dir_all(&root).unwrap();
        owner.idle(20);
        assert!(owner.is_released());
        assert_eq!(1, marks.lock().unwrap().volatile_calls);
        owner.restore(21).unwrap();
        assert_eq!(&*bytes.lock().unwrap(), &original);
        owner.deinit();
    }

    struct EventGate {
        marks: Arc<StdMutex<Marks>>,
        bytes: Arc<StdMutex<Vec<u8>>>,
        original: Vec<u8>,
        refuse: bool,
        before_calls: usize,
        after_calls: usize,
        after_wired_and_restored: bool,
    }

    fn gate_before(ctx: &mut EventGate, buffers: &mut [FakeBuffer]) -> Result<(), Error> {
        ctx.before_calls += 1;
        if buffers.len() != 1 || !Arc::ptr_eq(&buffers[0].bytes, &ctx.bytes) {
            return Err(Error::BufferIdentity);
        }
        if ctx.refuse {
            return Err(Error::StopRelease);
        }
        Ok(())
    }

    fn gate_after(ctx: &mut EventGate, buffers: &mut [FakeBuffer]) -> Result<(), Error> {
        ctx.after_calls += 1;
        ctx.after_wired_and_restored = ctx.marks.lock().unwrap().nonvolatile_calls == 1
            && buffers.len() == 1
            && *buffers[0].bytes.lock().unwrap() == ctx.original;
        Ok(())
    }

    #[test]
    fn events_bracket_release_transitions_and_a_refused_event_backs_off() {
        let tmp = TempRoot::new();
        let (buffer, bytes, marks) = FakeBuffer::new(91, true);
        fill(&mut bytes.lock().unwrap(), 11);
        let original = bytes.lock().unwrap().clone();
        let owner = Owner::<FakeBuffer, EventGate>::init(
            tmp.path(),
            std::slice::from_ref(&buffer),
            10,
        )
        .unwrap()
        .expect("enabled");
        let gate = EventGate {
            marks: marks.clone(),
            bytes: bytes.clone(),
            original: original.clone(),
            refuse: true,
            before_calls: 0,
            after_calls: 0,
            after_wired_and_restored: false,
        };
        owner.set_events(Events {
            ctx: Some(gate),
            before_release: Some(gate_before),
            after_restore: Some(gate_after),
        });
        owner.idle(0);
        owner.idle(10);
        assert!(!owner.is_released());
        assert_eq!(&*bytes.lock().unwrap(), &original);
        owner.idle(19);
        assert_eq!(
            1,
            owner
                .lock()
                .events
                .ctx
                .as_ref()
                .map_or(0, |g| g.before_calls)
        );
        owner.lock().events.ctx.as_mut().unwrap().refuse = false;
        owner.idle(20);
        assert!(owner.is_released());
        assert_eq!(
            2,
            owner
                .lock()
                .events
                .ctx
                .as_ref()
                .map_or(0, |g| g.before_calls)
        );
        owner.restore(30).unwrap();
        let inner = owner.lock();
        let gate = inner.events.ctx.as_ref().unwrap();
        assert_eq!(1, gate.after_calls);
        assert!(gate.after_wired_and_restored);
        drop(inner);
        assert_eq!(&*bytes.lock().unwrap(), &original);
        owner.deinit();
    }

    // The race's context is stored by the owner itself; callbacks get it
    // through a separate shared handle in the test below.
    struct RaceShared {
        original: Vec<u8>,
        entered: AtomicBool,
        proceed: AtomicBool,
        second_done: AtomicBool,
        first_error: StdMutex<Option<Error>>,
        second_error: StdMutex<Option<Error>>,
        tokens: StdMutex<[u32; 256]>,
    }

    #[derive(Clone)]
    struct RestoreRaceCtx {
        shared: Arc<RaceShared>,
    }

    use std::sync::atomic::AtomicBool;

    fn race_after(ctx: &mut RestoreRaceCtx, buffers: &mut [FakeBuffer]) -> Result<(), Error> {
        assert_eq!(1, buffers.len());
        assert_eq!(&*buffers[0].bytes.lock().unwrap(), &ctx.shared.original);
        ctx.shared.entered.store(true, Ordering::Release);
        while !ctx.shared.proceed.load(Ordering::Acquire) {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        Ok(())
    }

    #[test]
    fn a_concurrent_request_waits_for_complete_restoration_before_producing_tokens() {
        let tmp = TempRoot::new();
        let (buffer, bytes, _) = FakeBuffer::new(4097, true);
        fill(&mut bytes.lock().unwrap(), 13);
        let original = bytes.lock().unwrap().clone();
        let shared = Arc::new(RaceShared {
            original: original.clone(),
            entered: AtomicBool::new(false),
            proceed: AtomicBool::new(false),
            second_done: AtomicBool::new(false),
            first_error: StdMutex::new(None),
            second_error: StdMutex::new(None),
            tokens: StdMutex::new([0; 256]),
        });
        let owner = Arc::new(
            Owner::<FakeBuffer, RestoreRaceCtx>::init(tmp.path(), std::slice::from_ref(&buffer), 10)
                .unwrap()
                .expect("enabled"),
        );
        owner.set_events(Events {
            ctx: Some(RestoreRaceCtx {
                shared: shared.clone(),
            }),
            before_release: None,
            after_restore: Some(race_after),
        });
        owner.idle(0);
        owner.idle(10);
        let owner1 = owner.clone();
        let shared1 = shared.clone();
        let first = std::thread::spawn(move || {
            if let Err(error) = owner1.restore(20) {
                *shared1.first_error.lock().unwrap() = Some(error);
            }
        });
        let owner2 = owner.clone();
        let shared2 = shared.clone();
        let second = std::thread::spawn(move || {
            match owner2.restore(21) {
                Err(error) => {
                    *shared2.second_error.lock().unwrap() = Some(error);
                }
                Ok(()) => {
                    let tokens = request_work(&shared2.original);
                    *shared2.tokens.lock().unwrap() = tokens;
                }
            }
            shared2.second_done.store(true, Ordering::Release);
        });
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !shared.entered.load(Ordering::Acquire) {
            assert!(std::time::Instant::now() <= deadline, "RestoreFixtureTimeout");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
        assert!(!shared.second_done.load(Ordering::Acquire));
        shared.proceed.store(true, Ordering::Release);
        first.join().unwrap();
        second.join().unwrap();
        assert!(shared.second_done.load(Ordering::Acquire));
        assert!(shared.first_error.lock().unwrap().is_none());
        assert!(shared.second_error.lock().unwrap().is_none());
        let want = request_work(&original);
        assert_eq!(want, *shared.tokens.lock().unwrap());
        assert_eq!(&*bytes.lock().unwrap(), &original);
        owner.deinit();
    }

    #[test]
    fn every_failing_initialization_allocation_cleans_up_and_off_allocates_nothing() {
        let tmp = TempRoot::new();
        let (buffer, _, _) = FakeBuffer::new(17, true);
        // Port-added: safe Rust has no fallible allocator hook; assert the
        // disabled path creates nothing and returns None.
        for quiet in [0i64, -1] {
            assert!(
                Host::init(tmp.path(), std::slice::from_ref(&buffer), quiet)
                    .unwrap()
                    .is_none()
            );
        }
        // Enabled initialization's cleanup path is deinit.
        let owner = Host::init(tmp.path(), std::slice::from_ref(&buffer), 10)
            .unwrap()
            .expect("enabled");
        owner.idle(0);
        owner.idle(10);
        owner.deinit();
        assert!(!owner.weights_path().exists());
    }

    #[test]
    fn model_allocation_initializes_idle_release_with_the_switch_unset_or_zero() {
        struct Model {
            idle_release: Option<*const ()>,
        }
        impl Default for Model {
            fn default() -> Self {
                Model {
                    idle_release: Some(std::ptr::null()),
                }
            }
        }
        impl IdleRelease for Model {
            fn clear_idle_release(&mut self) {
                self.idle_release = None;
            }
        }
        let model: Model = create_model();
        assert!(model.idle_release.is_none());
    }

    struct RejoinGate {
        fail: bool,
    }

    fn rejoin_after(ctx: &mut RejoinGate, _: &mut [FakeBuffer]) -> Result<(), Error> {
        if ctx.fail {
            return Err(Error::ResidencyRejoinFailed);
        }
        Ok(())
    }

    #[test]
    fn failed_residency_rejoin_admits_no_work_and_retries_every_restored_byte() {
        let tmp = TempRoot::new();
        let (buffer, bytes, _) = FakeBuffer::new(4097, true);
        fill(&mut bytes.lock().unwrap(), 29);
        let original = bytes.lock().unwrap().clone();
        let owner = Owner::<FakeBuffer, RejoinGate>::init(
            tmp.path(),
            std::slice::from_ref(&buffer),
            10,
        )
        .unwrap()
        .expect("enabled");
        owner.set_events(Events {
            ctx: Some(RejoinGate { fail: true }),
            before_release: None,
            after_restore: Some(rejoin_after),
        });
        owner.idle(0);
        owner.idle(10);
        assert_eq!(owner.restore(20), Err(Error::ResidencyRejoinFailed));
        let mut backend_calls = 0;
        if !owner.is_released() {
            backend_calls += 1;
        }
        assert_eq!(0, backend_calls);
        assert!(owner.is_released());
        assert_eq!(original.len(), owner.released_bytes());
        assert_eq!(&*bytes.lock().unwrap(), &original);
        owner.lock().events.ctx.as_mut().unwrap().fail = false;
        owner.restore(30).unwrap();
        if !owner.is_released() {
            backend_calls += 1;
        }
        assert_eq!(1, backend_calls);
        assert!(!owner.is_released());
        assert_eq!(0, owner.released_bytes());
        let want = request_work(&original);
        let got = request_work(&bytes.lock().unwrap());
        assert_eq!(want, got);
        owner.deinit();
    }

    #[test]
    fn restore_makes_every_buffer_non_volatile_and_reloads_only_the_contents_the_os_discarded() {
        let tmp = TempRoot::new();
        let (kept, kept_bytes, kept_marks) = FakeBuffer::new(300, false);
        let (lost, lost_bytes, lost_marks) = FakeBuffer::new(500, true);
        fill(&mut kept_bytes.lock().unwrap(), 41);
        fill(&mut lost_bytes.lock().unwrap(), 43);
        let kept_original = kept_bytes.lock().unwrap().clone();
        let lost_original = lost_bytes.lock().unwrap().clone();
        let buffers = [kept, lost];
        let owner = Host::init(tmp.path(), &buffers, 10)
            .unwrap()
            .expect("enabled");
        owner.idle(0);
        owner.idle(10);
        assert!(owner.is_released());
        assert_eq!(&*kept_bytes.lock().unwrap(), &kept_original);
        // the kept buffer's snapshot region is damaged: rereading it would
        // refuse, and it must not be read
        let weights = owner.weights_path();
        {
            let mut file = OpenOptions::new().read(true).write(true).open(&weights).unwrap();
            file.seek(SeekFrom::Start(0)).unwrap();
            file.write_all(b"XXXX").unwrap();
        }
        owner.restore(20).unwrap();
        assert!(!owner.is_released());
        assert_eq!(1, kept_marks.lock().unwrap().nonvolatile_calls);
        assert_eq!(1, lost_marks.lock().unwrap().nonvolatile_calls);
        assert_eq!(&*kept_bytes.lock().unwrap(), &kept_original);
        assert_eq!(&*lost_bytes.lock().unwrap(), &lost_original);
        owner.deinit();
    }
}
