//! libtfvideo (`tf_video.c` over FFmpeg 9.0.2), loaded on the first video:
//! stream facts as PyAV reads them, RGB frames.
//!
//! Port of `zig/src/core/tfvideo.zig` (143 lines). The Zig function-pointer
//! table becomes an owned [`Library`] with owned function pointers; the C
//! frame callback turns into the safe [`FrameSink`] trait. The library is kept
//! loaded for the process lifetime, as upstream's static `lib`/`fns` are.

use std::ffi::c_void;
use std::fmt;
use std::sync::OnceLock;

/// The stream facts libtfvideo reports, matching `tf_video_info` in C.
///
/// Upstream: `tfvideo.zig:6  pub const Info = extern struct`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Info {
    pub frames: i64,
    pub rate_num: i32,
    pub rate_den: i32,
    pub width: i32,
    pub height: i32,
    pub counted: i32,
}

/// Why libtfvideo refused or failed, one variant per C result code.
///
/// Upstream: `tfvideo.zig:75  pub const Error`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    NoLibrary,
    Invalid,
    NoStream,
    NoDecoder,
    OutOfMemory,
    Decode,
    Short,
    Stopped,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Error::NoLibrary => "NoLibrary",
            Error::Invalid => "Invalid",
            Error::NoStream => "NoStream",
            Error::NoDecoder => "NoDecoder",
            Error::OutOfMemory => "OutOfMemory",
            Error::Decode => "Decode",
            Error::Short => "Short",
            Error::Stopped => "Stopped",
        })
    }
}

impl std::error::Error for Error {}

/// The C result code's refusal (`tfvideo.zig:77  fn err`).
pub fn from_rc(rc: i32) -> Error {
    match rc {
        -2 => Error::NoStream,
        -3 => Error::NoDecoder,
        -4 => Error::OutOfMemory,
        -5 => Error::Decode,
        -6 => Error::Short,
        -7 => Error::Stopped,
        _ => Error::Invalid,
    }
}

/// A boxed frame sink error, matching upstream's `anyerror` from `sink.take`.
pub type SinkError = Box<dyn std::error::Error + Send + Sync>;

/// Where decoded RGB frames go: `rgb` holds `height` rows of `width * 3`
/// bytes, `stride` bytes apart. `k` is the frame's position in the requested
/// indices (counting from zero).
///
/// Upstream: `tfvideo.zig:95  sink.take` (its `anyerror` is [`SinkError`],
/// matching [`crate::picture`] / `tensorfold_engine::vision::FrameSink`).
pub trait FrameSink {
    fn take(
        &mut self,
        k: usize,
        rgb: &[u8],
        width: u32,
        height: u32,
        stride: usize,
    ) -> Result<(), SinkError>;
}

impl<F> FrameSink for F
where
    F: FnMut(usize, &[u8], u32, u32, usize) -> Result<(), SinkError>,
{
    fn take(
        &mut self,
        k: usize,
        rgb: &[u8],
        width: u32,
        height: u32,
        stride: usize,
    ) -> Result<(), SinkError> {
        self(k, rgb, width, height, stride)
    }
}

/// A frame decode's refusal: the library's error or the sink's own.
pub enum FramesError {
    Video(Error),
    Sink(SinkError),
}

impl fmt::Debug for FramesError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FramesError::Video(e) => f.debug_tuple("Video").field(e).finish(),
            FramesError::Sink(e) => f.debug_tuple("Sink").field(e).finish(),
        }
    }
}

impl fmt::Display for FramesError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FramesError::Video(e) => fmt::Display::fmt(e, f),
            FramesError::Sink(e) => fmt::Display::fmt(e, f),
        }
    }
}

impl std::error::Error for FramesError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            FramesError::Video(e) => Some(e),
            FramesError::Sink(e) => Some(e.as_ref()),
        }
    }
}

type FrameFn = unsafe extern "C" fn(
    ctx: *mut c_void,
    k: i32,
    index: i32,
    rgb: *const u8,
    width: i32,
    height: i32,
    stride: i32,
) -> i32;
type OpenFn =
    unsafe extern "C" fn(bytes: *const u8, len: usize, handle: *mut *mut c_void, info: *mut Info) -> i32;
type FramesFn = unsafe extern "C" fn(
    handle: *mut c_void,
    indices: *const i32,
    n: i32,
    take: FrameFn,
    ctx: *mut c_void,
) -> i32;
type CloseFn = unsafe extern "C" fn(handle: *mut c_void);
type VersionFn = unsafe extern "C" fn() -> *const std::ffi::c_char;

/// The loaded library's entry points.
struct Library {
    open: OpenFn,
    frames: FramesFn,
    close: CloseFn,
    version: VersionFn,
}

// SAFETY: every field is an `extern "C"` function pointer (Send + Sync), and
// the library is immutable once loaded.
unsafe impl Send for Library {}
unsafe impl Sync for Library {}

static LIB: OnceLock<Option<Library>> = OnceLock::new();

#[cfg(unix)]
fn candidate_paths() -> Vec<std::path::PathBuf> {
    use std::path::PathBuf;
    let mut out = Vec::new();
    #[cfg(target_os = "macos")]
    {
        out.push(PathBuf::from("@executable_path/../lib/libtfvideo.dylib"));
        out.push(PathBuf::from("libtfvideo.dylib"));
    }
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        if let Ok(exe) = std::fs::read_link("/proc/self/exe") {
            if let Some(dir) = exe.parent() {
                out.push(dir.join("..").join("lib").join("libtfvideo.so"));
                out.push(dir.join("libtfvideo.so"));
            }
        }
        out.push(PathBuf::from("libtfvideo.so"));
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "android")))]
    {
        out.push(PathBuf::from("libtfvideo.so"));
    }
    out
}

#[cfg(unix)]
fn load_once() -> Option<Library> {
    use std::ffi::{CString, c_char, c_void};
    use std::os::unix::ffi::OsStrExt;

    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: std::ffi::c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> std::ffi::c_int;
    }

    let flags = libc::RTLD_NOW | libc::RTLD_LOCAL;
    for path in candidate_paths() {
        let Ok(cpath) = CString::new(path.as_os_str().as_bytes()) else {
            continue;
        };
        // SAFETY: `cpath` is a NUL-terminated path that stays alive for the
        // call; dlopen returns a handle owned by this loader or null.
        let handle = unsafe { dlopen(cpath.as_ptr(), flags) };
        if handle.is_null() {
            continue;
        }
        let lookup = |name: &[u8]| -> Option<*mut c_void> {
            let cname = CString::new(name).ok()?;
            // SAFETY: the handle came from dlopen above; `cname` is a
            // NUL-terminated symbol name alive through the call.
            let sym = unsafe { dlsym(handle, cname.as_ptr()) };
            if sym.is_null() { None } else { Some(sym) }
        };
        let loaded = (|| -> Option<Library> {
            // SAFETY: dlsym returns the address of the named C symbol; the C
            // ABI signatures below are the ones exported by tf_video.c and
            // checked by `zig build test-video-exports-linux`.
            let open = lookup(b"tf_video_open")?;
            let frames = lookup(b"tf_video_frames")?;
            let close = lookup(b"tf_video_close")?;
            let version = lookup(b"tf_video_version")?;
            Some(Library {
                open: unsafe { std::mem::transmute::<*mut c_void, OpenFn>(open) },
                frames: unsafe { std::mem::transmute::<*mut c_void, FramesFn>(frames) },
                close: unsafe { std::mem::transmute::<*mut c_void, CloseFn>(close) },
                version: unsafe { std::mem::transmute::<*mut c_void, VersionFn>(version) },
            })
        })();
        if loaded.is_none() {
            // SAFETY: `handle` came from dlopen and the library is not in use.
            unsafe { dlclose(handle) };
            return None;
        }
        return loaded;
    }
    None
}

#[cfg(not(unix))]
fn load_once() -> Option<Library> {
    None
}

/// The loaded entry points, or None when the library can't be loaded (only
/// unix dynamic loading is ported; Windows keeps the upstream `tfvideo.dll`
/// name but no loader yet).
fn load() -> Option<&'static Library> {
    LIB.get_or_init(load_once).as_ref()
}

/// The FFmpeg release the loaded library was built against, or None when it
/// can't be loaded.
///
/// Upstream: `tfvideo.zig:68  pub fn version`.
pub fn version() -> Option<&'static str> {
    let f = load()?;
    // SAFETY: loaded tf_video_version returns a static NUL-terminated C string
    // (the FFMPEG_VERSION macro), live as long as the process-loaded library.
    let ptr = unsafe { (f.version)() };
    if ptr.is_null() {
        return None;
    }
    // SAFETY: `ptr` is a valid NUL-terminated string from the C library and
    // the library stays loaded for the process lifetime.
    unsafe { std::ffi::CStr::from_ptr(ptr).to_str().ok() }
}

/// An open container over bytes the caller keeps alive until `close`.
///
/// Upstream: `tfvideo.zig:89  pub const Video`.
pub struct Video {
    handle: Option<*mut c_void>,
    pub info: Info,
    fns: &'static Library,
}

impl Video {
    /// Open a container from its bytes.
    ///
    /// # Errors
    /// [`Error::NoLibrary`] when libtfvideo is unavailable, or the C open
    /// result's refusal ([`Error::Invalid`], [`Error::NoStream`],
    /// [`Error::NoDecoder`], [`Error::OutOfMemory`]).
    pub fn open(bytes: &[u8]) -> Result<Video, Error> {
        let f = load().ok_or(Error::NoLibrary)?;
        let mut handle: *mut c_void = std::ptr::null_mut();
        let mut info = Info::default();
        // SAFETY: `bytes` is valid for `bytes.len()` bytes during the call;
        // `handle` and `info` are valid out-pointers. Open allocates the
        // decoder state and returns 0 on success.
        let rc = unsafe { (f.open)(bytes.as_ptr(), bytes.len(), &mut handle, &mut info) };
        if rc != 0 {
            return Err(from_rc(rc));
        }
        if handle.is_null() {
            return Err(Error::Invalid);
        }
        Ok(Video {
            handle: Some(handle),
            info,
            fns: f,
        })
    }

    /// Close the container now; dropping does the same once.
    ///
    /// Upstream: `tfvideo.zig:98  pub fn close`.
    pub fn close(&mut self) {
        if let Some(handle) = self.handle.take() {
            // SAFETY: `handle` came from tf_video_open and is closed once.
            unsafe { (self.fns.close)(handle) };
        }
    }

    /// The frames at `indices` (ascending, distinct), each to `sink.take(k,
    /// rgb, width, height, stride)` in order.
    ///
    /// # Errors
    /// [`FramesError::Video`] for a library refusal or a short stream (rc !=
    /// `indices.len()`), [`FramesError::Sink`] when the sink refuses a frame.
    pub fn frames<S: FrameSink + ?Sized>(
        &self,
        indices: &[u32],
        sink: &mut S,
    ) -> Result<(), FramesError> {
        let Some(handle) = self.handle else {
            return Err(FramesError::Video(Error::Invalid));
        };
        let n = i32::try_from(indices.len()).map_err(|_| FramesError::Video(Error::Invalid))?;
        let mut idx = Vec::with_capacity(indices.len());
        for &i in indices {
            idx.push(i32::try_from(i).map_err(|_| FramesError::Video(Error::Invalid))?);
        }
        struct Ctx<'a, S: FrameSink + ?Sized> {
            sink: &'a mut S,
            failure: Option<SinkError>,
        }
        unsafe extern "C" fn take<S: FrameSink + ?Sized>(
            p: *mut c_void,
            k: i32,
            _index: i32,
            rgb: *const u8,
            w: i32,
            h: i32,
            stride: i32,
        ) -> i32 {
            // SAFETY: the callback context is the `&mut Ctx` passed to
            // tf_video_frames below and lives for the call.
            let c = unsafe { &mut *(p as *mut Ctx<'_, S>) };
            if w < 0 || h < 0 || stride < 0 {
                return 1;
            }
            let len = (stride as usize).saturating_mul(h as usize);
            // SAFETY: tf_video.c guarantees `rgb` points to `height` rows of
            // `stride` bytes (the frame's RGB rows) for the duration of this
            // callback.
            let bytes = unsafe { std::slice::from_raw_parts(rgb, len) };
            match c.sink.take(k as usize, bytes, w as u32, h as u32, stride as usize) {
                Ok(()) => 0,
                Err(e) => {
                    c.failure = Some(e);
                    1
                }
            }
        }
        let mut ctx = Ctx { sink, failure: None };
        // SAFETY: `handle` is open; `idx` is valid for `n` entries; the
        // callback and its context are valid for the synchronous call. The C
        // function only reads `indices` and calls `take` on this thread.
        let rc = unsafe {
            (self.fns.frames)(
                handle,
                idx.as_ptr(),
                n,
                take::<S>,
                (&mut ctx as *mut Ctx<'_, S>).cast(),
            )
        };
        if let Some(e) = ctx.failure {
            return Err(FramesError::Sink(e));
        }
        if rc < 0 {
            return Err(FramesError::Video(from_rc(rc)));
        }
        if rc != n {
            return Err(FramesError::Video(Error::Short));
        }
        Ok(())
    }
}

impl Drop for Video {
    fn drop(&mut self) {
        self.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn info_layout_matches_the_c_struct_and_error_codes_map() {
        assert_eq!(std::mem::size_of::<Info>(), 32);
        assert_eq!(std::mem::align_of::<Info>(), 8);
        assert_eq!(from_rc(-2), Error::NoStream);
        assert_eq!(from_rc(-3), Error::NoDecoder);
        assert_eq!(from_rc(-4), Error::OutOfMemory);
        assert_eq!(from_rc(-5), Error::Decode);
        assert_eq!(from_rc(-6), Error::Short);
        assert_eq!(from_rc(-7), Error::Stopped);
        assert_eq!(from_rc(-1), Error::Invalid);
        assert_eq!(from_rc(0), Error::Invalid);
        assert_eq!(from_rc(99), Error::Invalid);
    }

    #[test]
    fn open_without_the_library_reports_nolibrary_or_validates_invalid_bytes() {
        // Depending on the host libtfvideo may or may not be installed; both
        // paths are safe and well-defined.
        match Video::open(b"not a container") {
            Ok(_) => panic!("random bytes must not open"),
            Err(Error::NoLibrary) => assert!(version().is_none()),
            Err(Error::Invalid) | Err(Error::NoStream) | Err(Error::NoDecoder) => {
                assert!(version().is_some());
            }
            Err(other) => panic!("unexpected error {other:?}"),
        }
    }
}
