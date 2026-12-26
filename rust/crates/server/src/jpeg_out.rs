//! JPEG output via libjpeg-turbo, loaded on first use: PDF page images
//! (`pdf.zig`) and OCR image crops (`encodeRgb`).
//!
//! Port of `zig/src/server/jpeg_out.zig` (101 lines). Upstream's
//! `optional_libraries.open` + field-table lookup becomes libc `dlopen`/
//! `dlsym` here because the core library handle deliberately hides its
//! symbols; the load policy (`tensorfold_core::platform::load_policy`) is
//! checked for every candidate path.

use std::ffi::{c_void, CString};
use std::sync::Mutex;

/// The TurboJPEG 3 entry points the encoders call.
///
/// Upstream: `Fns` (jpeg_out.zig:8).
#[derive(Clone, Copy)]
pub struct Fns {
    pub tj3_init: unsafe extern "C" fn(i32) -> *mut c_void,
    pub tj3_destroy: unsafe extern "C" fn(*mut c_void),
    pub tj3_set: unsafe extern "C" fn(*mut c_void, i32, i32) -> i32,
    pub tj3_compress8: unsafe extern "C" fn(
        *mut c_void,
        *const u8,
        i32,
        i32,
        i32,
        i32,
        *mut *mut u8,
        *mut usize,
    ) -> i32,
    pub tj3_free: unsafe extern "C" fn(*mut c_void),
}

/// Upstream: `Error` (jpeg_out.zig:16).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    OutOfMemory,
    EncodeFailed,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::OutOfMemory => "OutOfMemory",
            Error::EncodeFailed => "EncodeFailed",
        })
    }
}

impl std::error::Error for Error {}

/// `encodeRgb`'s error set: an encode failure or the missing library.
///
/// Upstream: `(Error || error{NoLibrary})`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RgbError {
    OutOfMemory,
    EncodeFailed,
    NoLibrary,
}

impl std::fmt::Display for RgbError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            RgbError::OutOfMemory => "OutOfMemory",
            RgbError::EncodeFailed => "EncodeFailed",
            RgbError::NoLibrary => "NoLibrary",
        })
    }
}

impl std::error::Error for RgbError {}

#[derive(Default)]
struct Loaded {
    tried: bool,
    fns: Option<Fns>,
}

static STATE: Mutex<Loaded> = Mutex::new(Loaded {
    tried: false,
    fns: None,
});

#[cfg(unix)]
fn candidates() -> Vec<String> {
    let mut out = Vec::new();
    if let Ok(value) = std::env::var("TENSORFOLD_LIBTURBOJPEG") {
        if !value.is_empty() {
            out.push(value);
        }
    }
    if cfg!(target_os = "macos") {
        for root in ["/opt/homebrew/opt", "/usr/local/opt"] {
            out.push(format!(
                "{root}/jpeg-turbo/lib/libturbojpeg.0.dylib"
            ));
        }
        out.push("libturbojpeg.0.dylib".to_string());
    } else {
        out.push("libturbojpeg.so.0".to_string());
    }
    out
}

#[cfg(unix)]
fn load_fns() -> Option<Fns> {
    for path in candidates() {
        if !tensorfold_core::platform::load_policy::allows(&path) {
            continue;
        }
        let Ok(cpath) = CString::new(path.clone()) else {
            continue;
        };
        // SAFETY: `cpath` is a live NUL-terminated path; `dlopen` either
        // returns a library handle that stays open for the process lifetime
        // (never closed here) or null.
        let handle = unsafe { libc::dlopen(cpath.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if handle.is_null() {
            continue;
        }
        let lookup = |name: &str| -> Option<*mut c_void> {
            let cname = CString::new(name).ok()?;
            // SAFETY: `handle` is a live dlopen handle and `cname` a live
            // NUL-terminated symbol name; dlsym returns the symbol address
            // or null.
            let ptr = unsafe { libc::dlsym(handle, cname.as_ptr()) };
            if ptr.is_null() {
                None
            } else {
                Some(ptr)
            }
        };
        // Each dlsym result is cast to the exact TurboJPEG 3 C signature
        // the header declares; the pointers are only invoked through these
        // typed slots.
        let Some(tj3_init) = lookup("tj3Init") else { continue };
        let Some(tj3_destroy) = lookup("tj3Destroy") else { continue };
        let Some(tj3_set) = lookup("tj3Set") else { continue };
        let Some(tj3_compress8) = lookup("tj3Compress8") else { continue };
        let Some(tj3_free) = lookup("tj3Free") else { continue };
        // SAFETY: C function pointers obtained from `dlsym` are transmuted
        // to their declared signatures; non-null was checked just above.
        let fns = unsafe {
            Fns {
                tj3_init: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(i32) -> *mut c_void>(
                    tj3_init,
                ),
                tj3_destroy:
                    std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut c_void)>(
                        tj3_destroy,
                    ),
                tj3_set: std::mem::transmute::<
                    *mut c_void,
                    unsafe extern "C" fn(*mut c_void, i32, i32) -> i32,
                >(tj3_set),
                tj3_compress8: std::mem::transmute::<
                    *mut c_void,
                    unsafe extern "C" fn(
                        *mut c_void,
                        *const u8,
                        i32,
                        i32,
                        i32,
                        i32,
                        *mut *mut u8,
                        *mut usize,
                    ) -> i32,
                >(tj3_compress8),
                tj3_free: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut c_void)>(
                    tj3_free,
                ),
            }
        };
        return Some(fns);
    }
    None
}

#[cfg(not(unix))]
fn load_fns() -> Option<Fns> {
    None
}

/// libjpeg-turbo's entry points, or null when the library is missing; the
/// first call loads it.
///
/// Upstream: `get` (jpeg_out.zig:44).
#[must_use]
pub fn get() -> Option<Fns> {
    let mut state = STATE.lock().expect("jpeg loader lock");
    if !state.tried {
        state.tried = true;
        state.fns = load_fns();
    }
    state.fns
}

/// Encodes PDFium's BGRx bitmap (rows `stride` bytes apart) as a 4:2:0 JPEG
/// at quality 85.
///
/// Upstream: `encodeBgra` (jpeg_out.zig:53).
///
/// # Errors
/// [`Error::EncodeFailed`] for an empty or oversized image or a bad buffer.
pub fn encode_bgra(
    jf: Fns,
    bgra: &[u8],
    width: usize,
    height: usize,
    stride: usize,
) -> Result<Vec<u8>, Error> {
    let need = stride.saturating_mul(height);
    if width == 0 || height == 0 || stride < width.saturating_mul(4) || bgra.len() < need {
        return Err(Error::EncodeFailed);
    }
    encode(jf, bgra, width, height, stride, 8, 85) // 8: TJPF_BGRA, PDFium's BGRx bitmap
}

/// Encodes packed RGB rows as a 4:2:0 JPEG at `quality`; NoLibrary when
/// libjpeg-turbo is missing.
///
/// Upstream: `encodeRgb` (jpeg_out.zig:58).
///
/// # Errors
/// [`RgbError::NoLibrary`] when the library is missing,
/// [`RgbError::EncodeFailed`] for a bad image or buffer.
pub fn encode_rgb(
    rgb: &[u8],
    width: usize,
    height: usize,
    quality: u8,
) -> Result<Vec<u8>, RgbError> {
    let jf = get().ok_or(RgbError::NoLibrary)?;
    let pitch = width.checked_mul(3).ok_or(RgbError::EncodeFailed)?;
    if pitch == 0 || rgb.len() / pitch < height {
        return Err(RgbError::EncodeFailed);
    }
    encode(jf, rgb, width, height, pitch, 0, quality).map_err(|e| match e {
        Error::OutOfMemory => RgbError::OutOfMemory,
        Error::EncodeFailed => RgbError::EncodeFailed,
    })
}

fn encode(
    jf: Fns,
    pixels: &[u8],
    width: usize,
    height: usize,
    pitch: usize,
    format: i32,
    quality: u8,
) -> Result<Vec<u8>, Error> {
    let max: usize = i32::MAX as usize;
    if width == 0 || height == 0 || width > max || height > max || pitch > max {
        return Err(Error::EncodeFailed);
    }
    let need = pitch.checked_mul(height).ok_or(Error::EncodeFailed)?;
    if pixels.len() < need {
        return Err(Error::EncodeFailed);
    }
    // SAFETY: `tj3Init` takes the compress init flag and returns an opaque
    // TurboJPEG handle or null; the handle is destroyed below.
    let handle = unsafe { (jf.tj3_init)(0) };
    if handle.is_null() {
        return Err(Error::EncodeFailed); // 0 = TJINIT_COMPRESS
    }
    struct Destroy<'a> {
        jf: &'a Fns,
        handle: *mut c_void,
    }
    impl Drop for Destroy<'_> {
        fn drop(&mut self) {
            // SAFETY: `handle` came from tj3Init and is destroyed once here.
            unsafe { (self.jf.tj3_destroy)(self.handle) };
        }
    }
    let _destroy = Destroy {
        jf: &jf,
        handle,
    };
    // SAFETY: `handle` is live; tj3Set takes integer parameter/value pairs.
    unsafe {
        let _ = (jf.tj3_set)(handle, 3, i32::from(quality)); // TJPARAM_QUALITY = 3
        let _ = (jf.tj3_set)(handle, 4, 2); // TJPARAM_SUBSAMP = 4, TJSAMP_420 = 2
    }
    let mut out_buf: *mut u8 = std::ptr::null_mut();
    let mut out_size: usize = 0;
    // SAFETY: `pixels` has at least `pitch * height` bytes (checked above);
    // `out_buf`/`out_size` are valid out-pointers; tj3Compress8 writes a
    // newly allocated buffer on success.
    let rc = unsafe {
        (jf.tj3_compress8)(
            handle,
            pixels.as_ptr(),
            width as i32,
            pitch as i32,
            height as i32,
            format,
            &mut out_buf,
            &mut out_size,
        )
    };
    struct Free<'a> {
        jf: &'a Fns,
        buf: *mut u8,
    }
    impl Drop for Free<'_> {
        fn drop(&mut self) {
            if !self.buf.is_null() {
                // SAFETY: `buf` was allocated by tj3Compress8 and is freed
                // once here.
                unsafe { (self.jf.tj3_free)(self.buf.cast()) };
            }
        }
    }
    let _free = Free { jf: &jf, buf: out_buf };
    if rc != 0 || out_buf.is_null() || out_size == 0 {
        return Err(Error::EncodeFailed);
    }
    // SAFETY: `out_buf` is valid for `out_size` bytes from tj3Compress8.
    let bytes = unsafe { std::slice::from_raw_parts(out_buf, out_size) };
    Ok(bytes.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `jpeg_out.zig:80  test "jpeg out: encodeRgb round-trips a
    /// small image through core.picture"`.
    ///
    /// Adaptation: core's picture decoder is behind the refused codec seam,
    /// so the round-trip checks the JPEG signature and the SOF dimensions
    /// through `pdf::jpeg_size` rather than decoding pixels; when
    /// libjpeg-turbo is missing (and on non-Unix hosts) the test skips as
    /// upstream's does.
    #[test]
    fn jpeg_out_encode_rgb_round_trips_a_small_image() {
        let w = 24;
        let h = 10;
        let rgb: Vec<u8> = (0..w * h * 3).map(|i| (i * 7) as u8).collect();
        let bytes = match encode_rgb(&rgb, w, h, 90) {
            Ok(b) => b,
            Err(RgbError::NoLibrary) => return,
            Err(e) => panic!("encode: {e}"),
        };
        assert_eq!(tensorfold_core::picture::sniff(&bytes), tensorfold_core::picture::Format::Jpeg);
        assert_eq!(crate::pdf::jpeg_size(&bytes), Some([w as u32, h as u32]));
        assert_eq!(
            encode_rgb(&rgb[..rgb.len() - 1], w, h, 90),
            Err(RgbError::EncodeFailed)
        );
        assert_eq!(encode_rgb(&[], 0, 0, 90), Err(RgbError::EncodeFailed));
    }
}
