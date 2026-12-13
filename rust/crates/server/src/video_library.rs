//! Linux video loading and capability discovery use the same
//! executable-relative candidates.
//!
//! Port of `zig/src/platform/video_library.zig` (90 lines). The comptime
//! `Sys` type becomes a trait with a value receiver, so the recorder owns its
//! paths instead of using Zig globals.

use std::path::{Path, PathBuf};

/// The shared library's name.
///
/// Upstream: `video_library.zig:4  pub const soname`.
pub const SONAME: &str = "libtfvideo.so";

/// A dynamic library loader (the port's `Sys.DynLib`).
pub trait Sys {
    /// The loaded library.
    type Handle;
    /// Why it did not load.
    type Error;

    /// Opens the library at `path`.
    ///
    /// # Errors
    /// The loader's refusal.
    fn open(&mut self, path: &Path) -> Result<Self::Handle, Self::Error>;
}

/// The Linux executable's directory, as discovery reads it.
///
/// Upstream: `video_library.zig:7  pub fn executableDir` (the caller's
/// buffer becomes the owned path).
pub fn executable_dir() -> Option<PathBuf> {
    let exe = std::fs::read_link("/proc/self/exe").ok()?;
    exe.parent().map(Path::to_path_buf)
}

/// Opens `../lib` first, then beside the executable, then the loader's
/// search path; a successful handle stays alive.
///
/// Upstream: `video_library.zig:14  pub fn open`.
pub fn open<S: Sys>(sys: &mut S, exe: Option<&Path>) -> Option<S::Handle> {
    if let Some(dir) = exe {
        for path in [dir.join("..").join("lib").join(SONAME), dir.join(SONAME)] {
            if let Ok(handle) = sys.open(&path) {
                return Some(handle);
            }
        }
    }
    sys.open(Path::new(SONAME)).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The loader recorder: the paths tried, of which one may succeed.
    struct Recorder {
        paths: Vec<PathBuf>,
        accept: Option<usize>,
    }

    impl Recorder {
        fn new(accept: Option<usize>) -> Recorder {
            Recorder {
                paths: Vec::new(),
                accept,
            }
        }
    }

    impl Sys for Recorder {
        type Handle = ();
        type Error = std::io::Error;

        fn open(&mut self, path: &Path) -> Result<(), std::io::Error> {
            let index = self.paths.len();
            self.paths.push(path.to_path_buf());
            if self.accept == Some(index) {
                Ok(())
            } else {
                Err(std::io::Error::from(std::io::ErrorKind::NotFound))
            }
        }
    }

    /// Upstream: `video_library.zig:50  test "video library: candidates
    /// retain order, stop on success and share the loader fallback"`.
    #[test]
    fn candidates_retain_order_and_stop_on_success() {
        let sep = std::path::MAIN_SEPARATOR;
        let expected = [
            format!("/fixture/bin{sep}..{sep}lib{sep}{SONAME}"),
            format!("/fixture/bin{sep}{SONAME}"),
            SONAME.to_string(),
        ];
        for at in 0..4 {
            let mut r = Recorder::new(if at < 3 { Some(at) } else { None });
            assert_eq!(
                open(&mut r, Some(Path::new("/fixture/bin"))).is_some(),
                at < 3
            );
            assert_eq!(r.paths.len(), (at + 1).min(3));
            for (path, want) in r.paths.iter().zip(&expected) {
                assert_eq!(path.to_str().expect("UTF-8"), want);
            }
        }
    }

    /// Upstream: `video_library.zig:60  test "video library: unavailable
    /// executable directory still tries the bare soname"`.
    #[test]
    fn an_unavailable_executable_dir_still_tries_the_soname() {
        let mut r = Recorder::new(Some(0));
        assert!(open(&mut r, None).is_some());
        assert_eq!(r.paths.len(), 1);
        assert_eq!(r.paths[0], Path::new(SONAME));
    }

    // Upstream's allocation-failure walk (video_library.zig:69) has no Rust
    // counterpart: a failed allocation aborts.

    /// Upstream: `video_library.zig:77  test "video library: discovery
    /// adapters may return the underlying library handle"`.
    #[test]
    fn discovery_adapters_may_return_the_underlying_handle() {
        struct Adapter<'r>(&'r mut Recorder);

        impl Sys for Adapter<'_> {
            type Handle = ();
            type Error = std::io::Error;

            fn open(&mut self, path: &Path) -> Result<(), std::io::Error> {
                self.0.open(path)
            }
        }

        let mut r = Recorder::new(Some(2));
        let handle = {
            let mut adapter = Adapter(&mut r);
            open(&mut adapter, Some(Path::new("/fixture/bin")))
        };
        assert!(handle.is_some());
        assert_eq!(r.paths.len(), 3);
    }
}
