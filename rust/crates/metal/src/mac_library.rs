//! macOS library names: dyld searches the working directory for a bare name,
//! so one is resolved to full paths here.
//!
//! Port of `zig/src/platform/mac_library.zig` (72 lines), in the macOS host
//! crate.

/// dyld's default folder for a bare name (`man dyld`), without
/// /usr/local/lib, which Homebrew writes to on Intel Macs.
const FALLBACK: &str = "/usr/lib";

/// The platform's loader, as the caller supplies it (upstream takes it as a
/// `comptime` type).
pub trait Api {
    /// A loaded library.
    type Handle;

    /// Loads `path`, or none.
    fn load(path: &str) -> Option<Self::Handle>;

    /// The environment variable's value, or none.
    fn variable(name: &str) -> Option<String>;
}

/// `name` loaded: a path as given, a bare name from DYLD_LIBRARY_PATH's
/// folders, then the fallback's, never from here.
///
/// Upstream: `mac_library.zig:8  pub fn open`.
pub fn open<A: Api>(name: &str) -> Option<A::Handle> {
    if name.contains('/') {
        return A::load(name);
    }
    let lists = [
        A::variable("DYLD_LIBRARY_PATH"),
        A::variable("DYLD_FALLBACK_LIBRARY_PATH").or_else(|| Some(FALLBACK.to_string())),
    ];
    for list in lists {
        let Some(list) = list else {
            continue;
        };
        for folder in list.split(':') {
            // A folder that is no full path would be read from the working
            // directory, which is what this leaves out.
            if !folder.starts_with('/') {
                continue;
            }
            let path = format!("{folder}/{name}");
            if let Some(handle) = A::load(&path) {
                return Some(handle);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    struct Fake;

    static LIBRARY_PATH: Mutex<Option<String>> = Mutex::new(None);
    static FALLBACK_PATH: Mutex<Option<String>> = Mutex::new(None);
    /// The one path that loads; every path tried is kept in order.
    static PRESENT: Mutex<Option<String>> = Mutex::new(None);
    static TRIED: Mutex<Vec<String>> = Mutex::new(Vec::new());

    impl Fake {
        fn reset(library: Option<&str>, fall: Option<&str>, there: Option<&str>) {
            *LIBRARY_PATH.lock().expect("lock") = library.map(str::to_string);
            *FALLBACK_PATH.lock().expect("lock") = fall.map(str::to_string);
            *PRESENT.lock().expect("lock") = there.map(str::to_string);
            TRIED.lock().expect("lock").clear();
        }

        fn tried() -> Vec<String> {
            TRIED.lock().expect("lock").clone()
        }
    }

    impl Api for Fake {
        type Handle = usize;

        fn variable(name: &str) -> Option<String> {
            match name {
                "DYLD_LIBRARY_PATH" => LIBRARY_PATH.lock().expect("lock").clone(),
                "DYLD_FALLBACK_LIBRARY_PATH" => FALLBACK_PATH.lock().expect("lock").clone(),
                _ => None,
            }
        }

        fn load(path: &str) -> Option<usize> {
            TRIED.lock().expect("lock").push(path.to_string());
            let present = PRESENT.lock().expect("lock").clone();
            if present.as_deref() == Some(path) {
                Some(7)
            } else {
                None
            }
        }
    }

    /// Mirrors mac_library.zig:54: a bare library name is never tried in the
    /// working directory, only in full-path folders.
    #[test]
    fn a_bare_name_is_never_tried_in_the_working_directory() {
        // With nothing set: dyld's default folder only, and the name alone is
        // never handed to the loader.
        Fake::reset(None, None, None);
        assert_eq!(open::<Fake>("libturbojpeg.0.dylib"), None);
        assert_eq!(Fake::tried(), ["/usr/lib/libturbojpeg.0.dylib"]);

        // The user's folders come first and replace the default; a relative,
        // empty or `.` one is skipped here, not by dyld.
        Fake::reset(
            Some("relative/lib:.::/opt/mine"),
            Some("/opt/fall:lib"),
            Some("/opt/fall/libwebpdecoder.3.dylib"),
        );
        assert_eq!(open::<Fake>("libwebpdecoder.3.dylib"), Some(7));
        assert_eq!(
            Fake::tried(),
            [
                "/opt/mine/libwebpdecoder.3.dylib",
                "/opt/fall/libwebpdecoder.3.dylib"
            ]
        );
        assert!(Fake::tried().iter().all(|path| path.starts_with('/')));

        // A path, full or relative, is the caller's own choice and goes to
        // the loader as given.
        Fake::reset(None, None, Some("../lib/libtfgrammar.dylib"));
        assert_eq!(open::<Fake>("../lib/libtfgrammar.dylib"), Some(7));
        assert_eq!(Fake::tried(), ["../lib/libtfgrammar.dylib"]);
    }
}
