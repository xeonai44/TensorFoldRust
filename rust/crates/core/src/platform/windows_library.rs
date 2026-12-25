//! Windows DLL names keep the system search without the working directory;
//! paths are normalized and resolved first.
//!
//! Port of `zig/src/platform/windows_library.zig` (24 lines) and
//! `windows_library_test.zig` (95 lines).

/// Why a Windows library could not be opened.
///
/// Upstream: `windows_library.zig:3  pub const Error`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    FileNotFound,
    NameTooLong,
    InvalidWtf8,
}

impl Error {
    pub fn as_str(self) -> &'static str {
        match self {
            Error::FileNotFound => "FileNotFound",
            Error::NameTooLong => "NameTooLong",
            Error::InvalidWtf8 => "InvalidWtf8",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::error::Error for Error {}

/// The Win32 calls the resolver needs, injectable for host tests (upstream's
/// `comptime Api` type).
///
/// Upstream: `windows_library.zig:4  pub fn open(comptime Api: type, ...)`.
pub trait Api {
    type Handle;

    /// Takes the working directory out of this process's default DLL search.
    fn without_working_directory(&mut self);

    /// Writes the full path of `path` into `out` and returns its length (the
    /// needed length when `out` is too small).
    fn full_path(&mut self, path: &[u16], out: &mut [u16]) -> usize;

    /// Loads the DLL at `path` (without its trailing NUL).
    fn load(&mut self, path: &[u16]) -> Option<Self::Handle>;
}

/// Opens `path` through `api`: the working directory leaves the search first,
/// then a path (with `/` or `\`) is converted to WTF-16 LE and resolved to
/// its full path before loading; a bare name loads as given.
///
/// Upstream: `windows_library.zig:4  pub fn open`.
///
/// # Errors
/// [`Error::InvalidWtf8`] for bytes that are not UTF-8/WTF-8,
/// [`Error::NameTooLong`] past 1023 UTF-16 units, or
/// [`Error::FileNotFound`] when the loader returns nothing.
pub fn open<A: Api>(api: &mut A, path: &[u8]) -> Result<A::Handle, Error> {
    api.without_working_directory();
    let text = std::str::from_utf8(path).map_err(|_| Error::InvalidWtf8)?;
    let wide: Vec<u16> = text.encode_utf16().collect();
    if wide.len() >= 1024 {
        return Err(Error::NameTooLong);
    }
    if path.contains(&b'/') || path.contains(&b'\\') {
        let converted: Vec<u16> = wide
            .iter()
            .map(|&unit| if unit == u16::from(b'/') { u16::from(b'\\') } else { unit })
            .collect();
        let mut full = vec![0u16; 1024];
        let count = api.full_path(&converted, &mut full);
        if count > 0 && count < full.len() {
            return api.load(&full[..count]).ok_or(Error::FileNotFound);
        }
        return api.load(&converted).ok_or(Error::FileNotFound);
    }
    api.load(&wide).ok_or(Error::FileNotFound)
}

/// The production Win32 API: `SetDllDirectoryW("")`, `GetFullPathNameW`, and
/// `LoadLibraryW`.
///
/// Upstream: `sys.zig:96  const Kernel`.
#[cfg(windows)]
pub struct Kernel;

#[cfg(windows)]
mod win32 {
    use std::ffi::c_void;

    pub type Handle = *mut c_void;

    unsafe extern "system" {
        pub fn SetDllDirectoryW(path: *const u16) -> i32;
        pub fn GetFullPathNameW(
            name: *const u16,
            len: u32,
            buf: *mut u16,
            part: *mut *mut u16,
        ) -> u32;
        pub fn LoadLibraryW(name: *const u16) -> Handle;
        pub fn LoadLibraryExW(name: *const u16, file: Handle, flags: u32) -> Handle;
    }
}

#[cfg(windows)]
impl Api for Kernel {
    type Handle = *mut std::ffi::c_void;

    fn without_working_directory(&mut self) {
        let empty = [0u16];
        // SAFETY: an empty NUL-terminated wide string is a valid path argument;
        // the call only clears the process's DLL directory.
        unsafe {
            win32::SetDllDirectoryW(empty.as_ptr());
        }
    }

    fn full_path(&mut self, path: &[u16], out: &mut [u16]) -> usize {
        if out.is_empty() {
            return 0;
        }
        let mut name = Vec::with_capacity(path.len() + 1);
        name.extend_from_slice(path);
        name.push(0);
        // SAFETY: `name` is a live NUL-terminated wide path and `out` is
        // writable for `out.len()` units.
        let n = unsafe {
            win32::GetFullPathNameW(name.as_ptr(), out.len() as u32, out.as_mut_ptr(), std::ptr::null_mut())
        };
        n as usize
    }

    fn load(&mut self, path: &[u16]) -> Option<Self::Handle> {
        let mut name = Vec::with_capacity(path.len() + 1);
        name.extend_from_slice(path);
        name.push(0);
        // SAFETY: `name` is a live NUL-terminated wide path; LoadLibraryW
        // returns a module handle or null.
        let handle = unsafe { win32::LoadLibraryW(name.as_ptr()) };
        (!handle.is_null()).then_some(handle)
    }
}

/// The restricted Win32 API: paths load with LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR,
/// APPLICATION_DIR and SYSTEM32, so the working directory is excluded.
///
/// Upstream: `sys.zig:111  const RestrictedKernel`.
#[cfg(windows)]
pub struct RestrictedKernel;

#[cfg(windows)]
impl Api for RestrictedKernel {
    type Handle = *mut std::ffi::c_void;

    fn without_working_directory(&mut self) {
        let mut kernel = Kernel;
        kernel.without_working_directory();
    }

    fn full_path(&mut self, path: &[u16], out: &mut [u16]) -> usize {
        let mut kernel = Kernel;
        kernel.full_path(path, out)
    }

    fn load(&mut self, path: &[u16]) -> Option<Self::Handle> {
        let mut name = Vec::with_capacity(path.len() + 1);
        name.extend_from_slice(path);
        name.push(0);
        // LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | APPLICATION_DIR | SYSTEM32.
        const DLL_LOAD_DIR: u32 = 0x0000_0100;
        const APPLICATION_DIR: u32 = 0x0000_0200;
        const SYSTEM32: u32 = 0x0000_0800;
        let flags = if path.contains(&u16::from(b'\\')) {
            DLL_LOAD_DIR | APPLICATION_DIR | SYSTEM32
        } else {
            APPLICATION_DIR | SYSTEM32
        };
        // SAFETY: `name` is a live NUL-terminated wide path; the call opens
        // an optional DLL with explicit search flags.
        let handle = unsafe { win32::LoadLibraryExW(name.as_ptr(), std::ptr::null_mut(), flags) };
        (!handle.is_null()).then_some(handle)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Mutex, MutexGuard, OnceLock};

    /// Upstream's `Fake` records every call (windows_library_test.zig:5). The
    /// Rust shape owns the records on the fake instead of static globals.
    #[derive(Default)]
    struct Fake {
        result: Option<usize>,
        full: Vec<u16>,
        fail_load: bool,
        resolves: usize,
        loads: usize,
        asked: Vec<u16>,
        loaded: Vec<u16>,
        dropped: usize,
        loads_before_drop: usize,
    }

    impl Api for Fake {
        type Handle = usize;

        fn without_working_directory(&mut self) {
            self.dropped += 1;
        }

        fn full_path(&mut self, path: &[u16], out: &mut [u16]) -> usize {
            self.resolves += 1;
            self.asked = path.to_vec();
            let n = self.result.unwrap_or(self.full.len());
            if n > 0 && n < out.len() {
                out[..n].copy_from_slice(&self.full[..n]);
            }
            n
        }

        fn load(&mut self, path: &[u16]) -> Option<usize> {
            if self.dropped == 0 {
                self.loads_before_drop += 1;
            }
            self.loads += 1;
            self.loaded = path.to_vec();
            if self.fail_load { None } else { Some(7) }
        }
    }

    fn test_lock() -> MutexGuard<'static, ()> {
        static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        LOCK.get_or_init(|| Mutex::new(())).lock().expect("lock")
    }

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().collect()
    }

    /// Upstream: `windows_library_test.zig:47  test "Windows DLL: relative,
    /// absolute and Unicode paths use the production resolver"`.
    #[test]
    fn relative_absolute_and_unicode_paths_use_the_production_resolver() {
        let _guard = test_lock();
        let cases = [
            (
                "runtime/cublasLt.dll",
                wide("runtime\\cublasLt.dll"),
                wide("C:\\project\\runtime\\cublasLt.dll"),
            ),
            (
                "C:\\CUDA\\cublas.dll",
                wide("C:\\CUDA\\cublas.dll"),
                wide("C:\\CUDA\\cublas.dll"),
            ),
            (
                "runtime/音𝄞.dll",
                wide("runtime\\音𝄞.dll"),
                wide("C:\\project\\runtime\\音𝄞.dll"),
            ),
        ];
        for (path, asked, resolved) in cases {
            let mut fake = Fake {
                full: resolved.clone(),
                ..Fake::default()
            };
            assert_eq!(Ok(7), open(&mut fake, path.as_bytes()));
            assert_eq!(1, fake.resolves);
            assert_eq!(1, fake.loads);
            assert_eq!(asked, fake.asked);
            assert_eq!(resolved, fake.loaded);
        }
    }

    /// Upstream: `windows_library_test.zig:63  test "Windows DLL: bare names,
    /// failed resolution, bounds and failed loads"`.
    #[test]
    fn bare_names_failed_resolution_bounds_and_failed_loads() {
        let _guard = test_lock();
        let mut fake = Fake::default();
        let _ = open(&mut fake, b"nvcuda.dll");
        assert_eq!(0, fake.resolves);
        assert_eq!(wide("nvcuda.dll"), fake.loaded);

        for n in [0usize, 1024, 2048] {
            let mut fake = Fake {
                result: Some(n),
                ..Fake::default()
            };
            let _ = open(&mut fake, b"runtime/cublas.dll");
            assert_eq!(1, fake.resolves);
            assert_eq!(wide("runtime\\cublas.dll"), fake.loaded);
        }

        let mut fake = Fake {
            full: wide("C:\\runtime\\missing.dll"),
            fail_load: true,
            ..Fake::default()
        };
        assert_eq!(
            Err(Error::FileNotFound),
            open(&mut fake, b"runtime/missing.dll")
        );
        assert_eq!(1, fake.loads);

        let mut fake = Fake::default();
        let too_long = vec![b'a'; 1024];
        assert_eq!(Err(Error::NameTooLong), open(&mut fake, &too_long));
        assert_eq!(Err(Error::InvalidWtf8), open(&mut fake, &[0xff]));
        assert_eq!(0, fake.loads);
        assert_eq!(0, fake.resolves);
    }

    /// Upstream: `windows_library_test.zig:86  test "security: the working
    /// directory is out of the DLL search before any name or path is
    /// loaded"`.
    #[test]
    fn working_directory_leaves_the_dll_search_before_any_load() {
        let _guard = test_lock();
        for path in [
            "turbojpeg.dll",
            "runtime/cublasLt.dll",
            "C:\\CUDA\\cublas.dll",
        ] {
            let mut fake = Fake {
                full: wide("C:\\project\\runtime\\cublasLt.dll"),
                ..Fake::default()
            };
            let _ = open(&mut fake, path.as_bytes());
            assert_eq!(1, fake.loads);
            assert!(fake.dropped >= 1);
            assert_eq!(0, fake.loads_before_drop);
        }
    }
}
