//! The platform shims' host-independent pieces (upstream `zig/src/platform/`).

pub mod isolate;
pub mod machine;
pub mod optional_libraries;
pub mod tune_catalog;
pub mod windows_library;

pub mod grammar_library {
    //! The optional grammar runtime's source pin and source-build
    //! instruction.
    //!
    //! Port of `zig/src/platform/grammar_library.zig` (3 lines).

    pub const PINNED: &str = "v0.2.8";
    pub const CLONE: &str = concat!(
        "git clone --branch ",
        "v0.2.8",
        " --recurse-submodules https://github.com/mlc-ai/xgrammar"
    );
}

pub mod working_set {
    //! Windows: a released checkpoint step's pages leave the working set;
    //! the standby list keeps them for a refault.
    //!
    //! Port of `zig/src/platform/working_set.zig` (14 lines).

    /// Trim the process's working set once, best effort: Windows has no
    /// per-range advice, so a step's pages go together (upstream
    /// working_set.zig:8 release). Everywhere else it does nothing.
    pub fn release() {
        #[cfg(windows)]
        {
            // both bounds (SIZE_T)-1: the system takes out as many pages as
            // it can, and takes none that are in use
            #[link(name = "kernel32")]
            extern "system" {
                fn GetCurrentProcess() -> *mut core::ffi::c_void;
                fn SetProcessWorkingSetSize(
                    process: *mut core::ffi::c_void,
                    min: usize,
                    max: usize,
                ) -> i32;
            }
            // SAFETY: both handles are the current process and the call only
            // trims its working set; failure is ignored best-effort.
            unsafe {
                SetProcessWorkingSetSize(GetCurrentProcess(), usize::MAX, usize::MAX);
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// Upstream: `working_set_test.zig:6  test "release trims the process
        /// working set and leaves every byte it was given as it was"`.
        /// Runs on every host: off Windows `release` is a no-op and the bytes
        /// must still be unchanged.
        #[test]
        fn release_trims_the_process_working_set_and_leaves_every_byte_it_was_given_as_it_was() {
            let page = 4096usize;
            let mut bytes: Vec<u8> = (0..4 * page)
                .map(|i| (i.wrapping_mul(37).wrapping_add(11) & 0xff) as u8)
                .collect();
            let kept = bytes.clone();
            release();
            release();
            assert_eq!(kept, bytes);
            bytes.clear();
        }
    }
}

pub mod experimental {
    //! Whole-model release gates remain separate from host compilation and
    //! kernel availability.
    //!
    //! Port of `zig/src/platform/experimental.zig` (10 lines).

    pub const DEEPSEEK_MESSAGE: &str = "DeepSeek-V4.1 CUDA is experimental in 1.1.1 while whole-model gate #827 is pending; set TF_EXPERIMENTAL=deepseek to opt in";

    /// The refusal a gated family's serve carries, or None when it is not
    /// gated or was opted in (upstream experimental.zig:4 refusal).
    pub fn refusal(model_type: &str, value: Option<&str>) -> Option<&'static str> {
        let deepseek = model_type == "deepseek_v4" || model_type == "deepseek_v41";
        if !deepseek {
            return None;
        }
        if value == Some("deepseek") {
            return None;
        }
        Some(DEEPSEEK_MESSAGE)
    }
}

pub mod load_policy {
    //! The --confidential loader policy: once confined, libraries load from
    //! the engine's folder, system folders or a list.
    //!
    //! Port of `zig/src/platform/load_policy.zig` (122 lines). Zig reaches
    //! libc's `realpath` and `_NSGetExecutablePath` directly; the port uses
    //! `std::fs::canonicalize` and `std::env::current_exe`, the safe std
    //! equivalents (ADR-061), and keeps the policy's global state in atomics
    //! and a `OnceLock`.

    use std::path::{Path, PathBuf};
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

    /// The fixed system folders a confined macOS process loads from; Linux
    /// has none, only [`RUNTIME_NAMES`].
    ///
    /// Upstream: `load_policy.zig:6  pub const system_folders`.
    #[cfg(target_os = "macos")]
    pub const SYSTEM_FOLDERS: &[&str] = &["/usr/lib/", "/System/Library/"];
    /// The fixed system folders a confined macOS process loads from; Linux
    /// has none, only [`RUNTIME_NAMES`].
    #[cfg(not(target_os = "macos"))]
    pub const SYSTEM_FOLDERS: &[&str] = &[];

    /// The bare names a confined Linux process may hand the loader: libc,
    /// and the CUDA driver, NVML, NCCL and cuBLAS.
    ///
    /// Upstream: `load_policy.zig:9  pub const runtime_names`.
    pub const RUNTIME_NAMES: [&str; 8] = [
        "libc.so.6",
        "libcuda.so.1",
        "libnvidia-ml.so.1",
        "libnccl.so.2",
        "libcublas.so.13",
        "libcublasLt.so.13",
        "libcublas.so",
        "libcublasLt.so",
    ];

    static CONFINED: AtomicBool = AtomicBool::new(false);

    /// How many loads the policy has refused, so a test sees a load it never
    /// reached the loader for.
    ///
    /// Upstream: `load_policy.zig:16  pub var refusals`.
    pub static REFUSALS: AtomicU32 = AtomicU32::new(0);

    /// The engine's folders: the executable's, and ../lib beside it.
    static FOLDERS: OnceLock<Vec<String>> = OnceLock::new();

    /// From here on every load goes through [`allows`]: the engine's folder
    /// is the executable's, and ../lib beside it.
    ///
    /// Upstream: `load_policy.zig:21  pub fn confine`.
    pub fn confine() {
        if let Some(dir) = executable_dir() {
            let mut list = vec![dir.to_string_lossy().into_owned()];
            if let Some(path) = resolve(&[list[0].as_str(), "..", "lib"]) {
                let path = target(&path).unwrap_or_else(|| PathBuf::from(path));
                list.push(path.to_string_lossy().into_owned());
            }
            let _ = FOLDERS.set(list);
        }
        CONFINED.store(true, Ordering::Release);
    }

    /// Tests only: back to unconfined, so one test's confinement doesn't
    /// refuse the next test's loads.
    ///
    /// Upstream: `load_policy.zig:38  pub fn release`.
    pub fn release() {
        CONFINED.store(false, Ordering::Release);
    }

    /// Upstream: `load_policy.zig:42  pub fn isConfined`.
    pub fn is_confined() -> bool {
        CONFINED.load(Ordering::Acquire)
    }

    /// Whether `path` may load now: always outside confidential mode, else as
    /// [`allowed_in`] the engine's folders says.
    ///
    /// Upstream: `load_policy.zig:47  pub fn allows`.
    pub fn allows(path: &str) -> bool {
        if !is_confined() {
            return true;
        }
        let folders = FOLDERS.get().map(Vec::as_slice).unwrap_or(&[]);
        if allowed_in(folders, path) {
            return true;
        }
        REFUSALS.fetch_add(1, Ordering::Relaxed);
        eprintln!(
            "--confidential loads no library from outside the engine's folder: refused {path}"
        );
        false
    }

    /// A bare name only from [`RUNTIME_NAMES`]; a path by the file its own
    /// spelling opens, inside a listed folder.
    ///
    /// Upstream: `load_policy.zig:56  pub fn allowedIn`.
    pub fn allowed_in(engine: &[String], path: &str) -> bool {
        if !path.contains('/') {
            return RUNTIME_NAMES.contains(&path);
        }
        const AT_EXE: &str = "@executable_path/";
        let spelled: String = if let Some(rest) = path.strip_prefix(AT_EXE) {
            match engine.first() {
                Some(dir) => format!("{dir}/{rest}"),
                None => return false,
            }
        } else if path.starts_with('/') {
            path.to_string()
        } else {
            return false; // a relative path: read from the working dir
        };
        let Some(p) = target(&spelled) else {
            // no such file on disk: only dyld's shared cache serves one, by
            // its exact spelling in a system folder
            if dotted(&spelled) {
                return false;
            }
            return SYSTEM_FOLDERS
                .iter()
                .any(|folder| spelled.starts_with(folder));
        };
        if engine
            .iter()
            .any(|folder| folder.len() > 1 && inside(folder, &p))
        {
            return true;
        }
        SYSTEM_FOLDERS
            .iter()
            .any(|folder| p.starts_with(Path::new(folder)))
    }

    /// Whether a path has a `.` or `..` part or an empty one, whose meaning
    /// depends on the folders on disk.
    ///
    /// Upstream: `load_policy.zig:79  fn dotted`.
    fn dotted(path: &str) -> bool {
        path[1..]
            .split('/')
            .any(|part| part.is_empty() || part == "." || part == "..")
    }

    /// The file `path` names after every symlink is followed; none: no such
    /// file, which the loader cannot open either.
    ///
    /// Upstream: `load_policy.zig:86  fn target` (libc's `realpath`).
    #[cfg(windows)]
    fn target(path: &str) -> Option<PathBuf> {
        let _ = path;
        None
    }

    /// The file `path` names after every symlink is followed; none: no such
    /// file, which the loader cannot open either.
    ///
    /// Upstream: `load_policy.zig:86  fn target` (libc's `realpath`).
    #[cfg(not(windows))]
    fn target(path: &str) -> Option<PathBuf> {
        std::fs::canonicalize(path).ok()
    }

    /// Whether `path` is strictly under `folder`.
    ///
    /// Upstream: `load_policy.zig:96  fn inside`.
    fn inside(folder: &str, path: &Path) -> bool {
        let folder = Path::new(folder);
        path != folder && path.starts_with(folder)
    }

    /// The parts joined with `..` and `.` resolved in text, as one absolute
    /// path; none: no absolute first part.
    ///
    /// Upstream: `load_policy.zig:101  fn resolve` (std.fs.path.resolvePosix).
    fn resolve(parts: &[&str]) -> Option<String> {
        if parts.is_empty() || parts[0].is_empty() || !parts[0].starts_with('/') {
            return None;
        }
        let mut out: Vec<&str> = Vec::new();
        for part in parts {
            for piece in part.split('/') {
                match piece {
                    "" | "." => {}
                    ".." => {
                        out.pop();
                    }
                    x => out.push(x),
                }
            }
        }
        Some(format!("/{}", out.join("/")))
    }

    /// The executable's folder, as the platform names it.
    ///
    /// Upstream: `load_policy.zig:109  fn executableDir`.
    #[cfg(target_os = "linux")]
    fn executable_dir() -> Option<PathBuf> {
        std::fs::read_link("/proc/self/exe")
            .ok()?
            .parent()
            .map(Path::to_path_buf)
    }

    /// The executable's folder, as the platform names it.
    ///
    /// Upstream: `load_policy.zig:109  fn executableDir`.
    #[cfg(target_os = "macos")]
    fn executable_dir() -> Option<PathBuf> {
        std::fs::canonicalize(std::env::current_exe().ok()?)
            .ok()?
            .parent()
            .map(Path::to_path_buf)
    }

    /// The executable's folder, as the platform names it.
    ///
    /// Upstream: `load_policy.zig:109  fn executableDir`.
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    fn executable_dir() -> Option<PathBuf> {
        None
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::sync::Mutex;

        /// The policy's confinement is process-global; the walks that set it
        /// take turns.
        static POLICY: Mutex<()> = Mutex::new(());

        /// A real folder tree under the temporary directory, removed on
        /// drop. Upstream's `t.tmpDir`.
        struct Tree {
            root: PathBuf,
        }

        impl Tree {
            fn new(name: &str) -> Tree {
                let root = std::env::temp_dir()
                    .join(format!("tf-load-policy-{}-{name}", std::process::id()));
                let _ = std::fs::remove_dir_all(&root);
                std::fs::create_dir_all(&root).expect("temp root");
                Tree {
                    root: std::fs::canonicalize(root).expect("real root"),
                }
            }

            fn at(&self, rest: &str) -> String {
                self.root.join(rest).to_string_lossy().into_owned()
            }

            fn dir(&self, rest: &str) {
                std::fs::create_dir_all(self.root.join(rest)).expect("dir");
            }

            fn file(&self, rest: &str) {
                let path = self.root.join(rest);
                std::fs::create_dir_all(path.parent().expect("parent")).expect("parent");
                std::fs::write(path, rest).expect("file");
            }

            #[cfg(unix)]
            fn link(&self, to: &Path, rest: &str) {
                let path = self.root.join(rest);
                std::fs::create_dir_all(path.parent().expect("parent")).expect("parent");
                std::os::unix::fs::symlink(to, path).expect("symlink");
            }
        }

        impl Drop for Tree {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.root);
            }
        }

        /// Upstream: `confidential_libraries_test.zig:31  test "confidential:
        /// a library loads from the engine's folder, never from Homebrew, a
        /// relative path or a .. escape"`.
        #[cfg(unix)]
        #[test]
        fn a_library_loads_from_the_engines_folder_only() {
            let x = Tree::new("engine");
            for d in ["engine/bin", "engine/lib", "engine/libx", "outside/sub"] {
                x.dir(d);
            }
            for f in [
                "engine/lib/libtfgrammar.so",
                "engine/lib/libtfvideo.dylib",
                "engine/libx/libtfgrammar.so",
                "outside/libtfgrammar.so",
            ] {
                x.file(f);
            }
            let folders = vec![x.at("engine/bin"), x.at("engine/lib")];
            for rest in [
                "engine/lib/libtfgrammar.so",
                "engine/bin/../lib/libtfgrammar.so",
            ] {
                assert!(allowed_in(&folders, &x.at(rest)), "{rest}");
            }
            assert!(allowed_in(
                &folders,
                "@executable_path/../lib/libtfvideo.dylib"
            ));
            for rest in [
                "engine/lib/../../outside/libtfgrammar.so",
                "engine/libx/libtfgrammar.so",
                "engine/lib",
            ] {
                assert!(!allowed_in(&folders, &x.at(rest)), "{rest}"); // libx only starts like the engine's lib
            }
            for path in [
                "/opt/homebrew/opt/jpeg-turbo/lib/libturbojpeg.0.dylib",
                "/usr/local/opt/webp/lib/libwebpdecoder.3.dylib",
                "/usr/local/lib/libmcdma-rpc.dylib",
                "@executable_path/../../outside/libtfgrammar.so",
                "lib/libtfgrammar.so",
                "./libtfgrammar.so",
                "",
            ] {
                assert!(!allowed_in(&folders, path), "{path}");
            }
        }

        /// Upstream: `confidential_libraries_test.zig:62  test "confidential:
        /// a bare name loads only when it is a listed GPU runtime, a codec's
        /// never"`.
        #[test]
        fn a_bare_name_loads_only_when_it_is_a_listed_runtime() {
            let engine = vec!["/opt/tf/bin".to_string(), "/opt/tf/lib".to_string()];
            for name in [
                "libcuda.so.1",
                "libnvidia-ml.so.1",
                "libnccl.so.2",
                "libcublas.so.13",
                "libcublasLt.so.13",
                "libc.so.6",
            ] {
                assert!(allowed_in(&engine, name), "{name}");
            }
            for name in [
                "libturbojpeg.so.0",
                "libwebpdecoder.so.3",
                "libpdfium.so",
                "libtfvideo.so",
                "libtfgrammar.so",
                "librocblas.so.5",
                "libm.so.6",
            ] {
                assert!(!allowed_in(&engine, name), "{name}");
            }
        }

        /// Upstream: `confidential_libraries_test.zig:72  test "confidential:
        /// macOS system libraries load from their fixed folders, Linux has
        /// none"`.
        #[test]
        fn system_libraries_load_from_their_fixed_folders() {
            let engine = vec!["/opt/tf/bin".to_string(), "/opt/tf/lib".to_string()];
            let darwin = cfg!(target_os = "macos");
            assert_eq!(darwin, allowed_in(&engine, "/usr/lib/libSystem.B.dylib"));
            assert_eq!(
                darwin,
                allowed_in(&engine, "/System/Library/PrivateFrameworks/X.framework/X")
            );
            assert!(!allowed_in(
                &engine,
                "/usr/lib/../local/lib/libturbojpeg.0.dylib"
            ));
        }

        /// Upstream: `confidential_libraries_test.zig:82  test "confidential:
        /// without the flag every load is the loader's, as before"`.
        #[test]
        fn without_the_flag_every_load_passes() {
            let _turn = POLICY.lock().expect("policy");
            release();
            assert!(!is_confined());
            assert!(allows(
                "/opt/homebrew/opt/jpeg-turbo/lib/libturbojpeg.0.dylib"
            ));
            assert!(allows("libm.so.6"));
        }

        /// Upstream: `confidential_libraries_test.zig:91  test "confidential:
        /// once confined, the real loader refuses a library it would
        /// otherwise open"` -- its policy half: the refusal is counted and a
        /// listed runtime still passes (there is no loader to open).
        #[test]
        fn once_confined_the_policy_refuses_and_counts() {
            let _turn = POLICY.lock().expect("policy");
            confine();
            let before = REFUSALS.load(Ordering::Relaxed);
            assert!(!allows(
                "/opt/homebrew/opt/jpeg-turbo/lib/libturbojpeg.0.dylib"
            ));
            assert!(REFUSALS.load(Ordering::Relaxed) > before);
            assert!(allows("libc.so.6"));
            release();
        }

        /// Upstream: `confidential_libraries_test.zig:130  test
        /// "confidential: a symlink inside the engine's folder is judged by
        /// its target, so one pointing out is refused"`.
        #[cfg(unix)]
        #[test]
        fn a_symlink_is_judged_by_its_target() {
            let x = Tree::new("links");
            x.dir("engine/lib");
            x.dir("outside/sub");
            x.file("engine/lib/libtfgrammar.so");
            x.file("outside/libevil.so");
            let outside = x.root.join("outside/libevil.so");
            x.link(&outside, "engine/lib/libescape.so");
            x.link(Path::new("libtfgrammar.so"), "engine/lib/libalias.so");
            let folder = x.at("engine/lib");
            let here = vec![folder.clone()];
            assert!(allowed_in(&here, &format!("{folder}/libtfgrammar.so")));
            assert!(allowed_in(&here, &format!("{folder}/libalias.so"))); // a link that stays inside
            assert!(!allowed_in(&here, &format!("{folder}/libescape.so")));
            // a folder link then `..`: the text says lib/libtfgrammar.so,
            // the loader opens outside/libtfgrammar.so
            x.file("outside/libtfgrammar.so");
            let sub = x.root.join("outside/sub");
            x.link(&sub, "engine/lib/door");
            assert!(!allowed_in(
                &here,
                &format!("{folder}/door/../libtfgrammar.so")
            ));
        }
    }
}

pub mod process_resident {
    //! Linux resident set readings from /proc/self/status; neither a
    //! physical footprint nor device memory.
    //!
    //! Port of `zig/src/platform/process_resident.zig` (120 lines): the
    //! parser is portable and the sample reads the kernel's file on Linux,
    //! nothing elsewhere.

    /// Bytes, each null when the file has no such line or its value does not
    /// read as kB.
    ///
    /// Upstream: `process_resident.zig:6  pub const Snapshot`.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct Snapshot {
        /// VmRSS.
        pub resident_bytes: Option<u64>,
        /// RssAnon: heap, stacks and private maps.
        pub anon_bytes: Option<u64>,
        /// RssFile: the binary, libraries and mapped files.
        pub file_bytes: Option<u64>,
        /// RssShmem: System V shared memory, tmpfs maps and shared anonymous
        /// maps.
        pub shmem_bytes: Option<u64>,
        /// VmHWM: the kernel's lifetime peak of VmRSS.
        pub peak_bytes: Option<u64>,
    }

    /// The five counts in `text`; none when it has none of them. A repeated
    /// line keeps its first value.
    ///
    /// Upstream: `process_resident.zig:24  pub fn parse`.
    pub fn parse(text: &str) -> Option<Snapshot> {
        let mut out = Snapshot::default();
        let mut found = false;
        for line in text.split('\n') {
            let Some(colon) = line.find(':') else {
                continue;
            };
            let (key, rest) = (&line[..colon], &line[colon + 1..]);
            let field = match key {
                "VmRSS" => &mut out.resident_bytes,
                "RssAnon" => &mut out.anon_bytes,
                "RssFile" => &mut out.file_bytes,
                "RssShmem" => &mut out.shmem_bytes,
                "VmHWM" => &mut out.peak_bytes,
                _ => continue,
            };
            if field.is_none() {
                *field = kib(rest);
                if field.is_some() {
                    found = true;
                }
            }
        }
        if found { Some(out) } else { None }
    }

    /// "   2032 kB" in bytes; any other unit, a missing number or an
    /// overflow is none.
    ///
    /// Upstream: `process_resident.zig:42  fn kib`.
    fn kib(value: &str) -> Option<u64> {
        let mut words = value.split([' ', '\t']).filter(|word| !word.is_empty());
        let number = words.next()?;
        let unit = words.next()?;
        if unit != "kB" || words.next().is_some() {
            return None;
        }
        let n: u64 = number.parse().ok()?;
        n.checked_mul(1024)
    }

    /// The longest /proc/self/status read; the five lines sit in its first
    /// kilobyte.
    ///
    /// Upstream: `process_resident.zig:48  const max_bytes`.
    #[cfg(target_os = "linux")]
    const MAX_BYTES: usize = 4096;

    /// One kernel sample; none off Linux or when the file does not read.
    /// Procfs reports size 0.
    ///
    /// Upstream: `process_resident.zig:51  pub fn read`.
    #[cfg(target_os = "linux")]
    pub fn read() -> Option<Snapshot> {
        use std::io::Read;

        let mut file = std::fs::File::open("/proc/self/status").ok()?;
        let mut text = [0u8; MAX_BYTES];
        let mut n = 0usize;
        while n < text.len() {
            match file.read(&mut text[n..]) {
                Ok(0) => break,
                Ok(got) => n += got,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(_) => return None,
            }
        }
        // a read cut at MAX_BYTES ends inside a line: parse only whole lines
        let whole = if n < text.len() {
            n
        } else {
            text.iter().rposition(|b| *b == b'\n')? + 1
        };
        parse(std::str::from_utf8(&text[..whole]).ok()?)
    }

    /// One kernel sample; none off Linux or when the file does not read.
    ///
    /// Upstream: `process_resident.zig:51  pub fn read`.
    #[cfg(not(target_os = "linux"))]
    pub fn read() -> Option<Snapshot> {
        None
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// Upstream: `process_resident.zig:70  test "status lines parse to
        /// bytes"`.
        #[test]
        fn status_lines_parse_to_bytes() {
            let text = "Name:\ttensorfold\nVmPeak:\t 9437184 kB\nVmHWM:\t 4508876 kB\nVmRSS:\t 4194304 kB\n\
                        RssAnon:\t 3145728 kB\nRssFile:\t  786432 kB\nRssShmem:\t  262144 kB\nVmData:\t 3500000 kB\nThreads:\t42\n";
            let s = parse(text).expect("parsed");
            assert_eq!(s.resident_bytes, Some(4194304 * 1024));
            assert_eq!(s.anon_bytes, Some(3145728 * 1024));
            assert_eq!(s.file_bytes, Some(786432 * 1024));
            assert_eq!(s.shmem_bytes, Some(262144 * 1024));
            assert_eq!(s.peak_bytes, Some(4508876 * 1024));
        }

        /// Upstream: `process_resident.zig:81  test "a 64 KiB-page kernel
        /// still counts in kB"`.
        #[test]
        fn a_64_kib_page_kernel_still_counts_in_kb() {
            let s = parse("VmHWM:\t  131136 kB\nVmRSS:\t  131072 kB\nRssAnon:\t   65536 kB\nRssFile:\t   65472 kB\nRssShmem:\t      64 kB\n").expect("parsed");
            assert_eq!(s.resident_bytes, Some(131072 << 10));
            assert_eq!(s.shmem_bytes, Some(64 << 10));
            assert_eq!(s.peak_bytes, Some(131136 << 10));
        }

        /// Upstream: `process_resident.zig:88  test "missing lines, other
        /// units and bad numbers are unknown, not zero"`.
        #[test]
        fn missing_lines_other_units_and_bad_numbers_are_unknown() {
            // kernels before 4.5 have no RssAnon, RssFile or RssShmem
            let old =
                parse("VmHWM:\t 2048 kB\nVmRSS:\t 1024 kB\nVmData:\t 9 kB\n").expect("parsed");
            assert_eq!(old.resident_bytes, Some(1024 << 10));
            assert_eq!(old.peak_bytes, Some(2048 << 10));
            assert_eq!(old.anon_bytes, None);
            assert_eq!(old.file_bytes, None);
            assert_eq!(old.shmem_bytes, None);
            let bad = parse(
                "VmRSS:\t 1024 MB\nRssAnon:\t kB\nRssFile:\t 12x kB\nRssShmem:\t 99999999999999999999 kB\nVmHWM:\t 4 kB extra\n",
            );
            assert_eq!(bad, None);
            // 2^54 kB is 2^64 bytes
            let overflow =
                parse("VmRSS:\t 18014398509481984 kB\nRssAnon:\t 1 kB\n").expect("parsed");
            assert_eq!(overflow.resident_bytes, None);
            assert_eq!(overflow.anon_bytes, Some(1024));
            assert_eq!(parse(""), None);
            assert_eq!(parse("MemTotal:\t 1 kB\nVmRSSX:\t 1 kB\n"), None);
        }

        /// Upstream: `process_resident.zig:105  test "a repeated line keeps
        /// its first value"`.
        #[test]
        fn a_repeated_line_keeps_its_first_value() {
            let s = parse("VmRSS:\t 1 kB\nVmRSS:\t 2 kB\n").expect("parsed");
            assert_eq!(s.resident_bytes, Some(1024));
        }

        /// Upstream: `process_resident.zig:110  test "this process's status
        /// reads whole and parses (Linux)"`.
        #[test]
        fn this_process_status_reads_whole_and_parses() {
            if !cfg!(target_os = "linux") {
                assert_eq!(read(), None);
                return;
            }
            let s = read().expect("readable");
            let resident = s.resident_bytes.expect("resident");
            assert!(resident > 0);
            assert!(s.peak_bytes.expect("peak") >= resident);
            if let Some(anon) = s.anon_bytes {
                // Linux 4.5 and later
                assert!(anon > 0 && anon <= s.peak_bytes.expect("peak"));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::experimental;

    #[test]
    fn the_gated_family_refuses_unless_opted_in() {
        // upstream carries no test in the file; the walk pins the gate
        assert_eq!(experimental::refusal("qwen3_5", None), None);
        assert_eq!(
            experimental::refusal("deepseek_v4", None),
            Some(experimental::DEEPSEEK_MESSAGE)
        );
        assert_eq!(
            experimental::refusal("deepseek_v41", Some("other")),
            Some(experimental::DEEPSEEK_MESSAGE)
        );
        assert_eq!(
            experimental::refusal("deepseek_v41", Some("deepseek")),
            None
        );
    }
}
