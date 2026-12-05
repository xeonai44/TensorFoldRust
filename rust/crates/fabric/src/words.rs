//! Ordered mailbox words: MCDMA's libmcdma-rpc (ABI 1,
//! `rpc/mcdma_rpc.h`) by dlopen, or its same rules in this process.
//!
//! Port of `zig/src/fabric/words.zig` (175 lines), all three shapes:
//! **`Words`** — the vtable every walk takes (a release store and an
//! acquire wait; wait returns the word, or 0 at the timeout),
//! **`Native`** — the library's rules in this process (what the fakes
//! and the in-process walks use; upstream's `native` instance, also
//! reachable as a vtable through `native_words`), and the dlopen'd
//! **`Library`** (the real NIC daemon's helper), whose Metal wrap
//! functions stay optional as the header says. The Library's open
//! refuses any ABI but 1 — a missing library is reported, never guessed.

use crate::layout;
use std::ffi::{c_char, c_int, c_void, CString};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

pub const ABI: u32 = 1;

/// The words' failures (upstream words.zig:7's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WordsError {
    LibraryUnavailable,
    MissingSymbol,
    WrongAbi,
}

/// The vtable's store step: the library handle first, then the word
/// (upstream words.zig:13's `store_fn` — the port's walks hold atomic
/// cells, so the word rides as a reference; the C ABI boundary casts).
pub type StoreFn = fn(ptr: *mut c_void, w: &AtomicU64, value: u64);

/// The vtable's wait step: returns the word, or 0 at the timeout
/// (upstream words.zig:14's `wait_fn`).
pub type WaitFn = fn(
    ptr: *mut c_void,
    w: &AtomicU64,
    seq: u32,
    equal: bool,
    spin_ns: u64,
    timeout_ns: u64,
) -> u64;

/// A release store and an acquire wait on a mailbox word; wait returns
/// the word, or 0 at the timeout (upstream words.zig:11 Words). The
/// `ptr` rides each call — null for the native rules, the Library for
/// the dlopen'd ones (upstream words.zig:129 sets `.ptr = l`).
#[derive(Clone, Copy)]
pub struct Words {
    pub ptr: *mut c_void,
    store_fn: StoreFn,
    wait_fn: WaitFn,
}

impl Words {
    pub fn store(&self, w: &AtomicU64, value: u64) {
        (self.store_fn)(self.ptr, w, value);
    }

    /// Wait until the word's sequence equals `seq` (equal) or is
    /// non-zero and differs from it (not equal) (upstream words.zig:21).
    pub fn wait(
        &self,
        w: &AtomicU64,
        seq: u32,
        equal: bool,
        spin_ns: u64,
        timeout_ns: u64,
    ) -> u64 {
        (self.wait_fn)(self.ptr, w, seq, equal, spin_ns, timeout_ns)
    }
}

/// An acquire load; the library has none, and applications that can
/// order loads themselves need none (upstream words.zig:26 load).
pub fn load(w: &AtomicU64) -> u64 {
    w.load(Ordering::Acquire)
}

/// CLOCK_MONOTONIC in nanoseconds, the clock libmcdma-rpc waits on
/// (upstream words.zig:31 nowNs — the port's monotonic read is the
/// process-start Instant, the keepalive's established clock).
pub fn now_ns() -> u64 {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    START.get_or_init(Instant::now)
        .elapsed()
        .as_nanos()
        .min(u64::MAX as u128) as u64
}

/// Sleep about `ns` nanoseconds (the library's short step between
/// polls) (upstream words.zig:38 pause).
pub fn pause(ns: u64) {
    std::thread::sleep(std::time::Duration::from_nanos(ns));
}

/// The library's rules in this process, for in-process fakes and for
/// checking the dlopen'd library against them (upstream words.zig:50's
/// comment and words.zig:53/57 nativeStore/nativeWait — the port's
/// walks call the associated functions directly, as the mailbox
/// tranche established; `native_words` is the same rules as a vtable).
pub struct Native;

impl Native {
    /// A release store (upstream words.zig:53 nativeStore).
    pub fn store(w: &AtomicU64, value: u64) {
        w.store(value, Ordering::Release);
    }

    /// Wait until the word's sequence equals `seq` (equal) or is
    /// non-zero and differs from it (not equal); returns the word, or 0
    /// at the timeout (upstream words.zig:57 nativeWait).
    pub fn wait(w: &AtomicU64, seq: u32, equal: bool, spin_ns: u64, timeout_ns: u64) -> u64 {
        let start = Instant::now();
        loop {
            let value = load(w);
            let current = layout::seq_of(value);
            if if equal {
                current == seq
            } else {
                current != 0 && current != seq
            } {
                return value;
            }
            let elapsed = start.elapsed().as_nanos() as u64;
            if elapsed >= timeout_ns {
                return 0;
            }
            if elapsed < spin_ns {
                std::hint::spin_loop();
            } else {
                pause(20_000);
            }
        }
    }

    /// The vtable's steps (upstream's ptr-first signatures, the native
    /// rules ignoring the handle).
    fn vtable_store(_: *mut c_void, w: &AtomicU64, value: u64) {
        Self::store(w, value);
    }

    fn vtable_wait(
        _: *mut c_void,
        w: &AtomicU64,
        seq: u32,
        equal: bool,
        spin_ns: u64,
        timeout_ns: u64,
    ) -> u64 {
        Self::wait(w, seq, equal, spin_ns, timeout_ns)
    }
}

/// The library's rules as a `Words` vtable (upstream words.zig:51
/// native — the ptr null, the native steps behind it).
pub fn native_words() -> Words {
    Words {
        ptr: std::ptr::null_mut(),
        store_fn: Native::vtable_store,
        wait_fn: Native::vtable_wait,
    }
}

// The library's C ABI (upstream words.zig:69-74 — the header's volatile
// pointers; the release/acquire discipline rides the callers).
type CAbiFn = unsafe extern "C" fn() -> u32;
type CWaitFn = unsafe extern "C" fn(
    w: *const u64,
    seq: u32,
    want_equal: c_int,
    spin_ns: u64,
    timeout_ns: u64,
) -> u64;
type CStoreFn = unsafe extern "C" fn(w: *mut u64, value: u64);
type CWrapFn = unsafe extern "C" fn(memory: *mut c_void, length: usize) -> *mut c_void;
type CContentsFn = unsafe extern "C" fn(buffer: *mut c_void) -> *mut c_void;
type CReleaseFn = unsafe extern "C" fn(buffer: *mut c_void);

unsafe extern "C" {
    fn dlopen(path: *const c_char, mode: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

/// RTLD_NOW (the DynLib open's mode).
const RTLD_NOW: c_int = 2;

/// Where MCDMA installs the helper (rpc/Makefile PREFIX=/usr/local),
/// after MCDMA_RPC_LIBRARY (upstream words.zig:76-80 default_paths).
fn default_paths() -> Vec<&'static str> {
    if cfg!(target_os = "macos") {
        vec!["/usr/local/lib/libmcdma-rpc.dylib"]
    } else {
        vec!["/usr/local/lib/libmcdma-rpc.so", "/usr/lib/libmcdma-rpc.so"]
    }
}

/// libmcdma-rpc opened at run time; the three Metal functions are
/// optional, as the header says (upstream words.zig:82-90 Library).
pub struct Library {
    pub path: CString,
    handle: *mut c_void,
    /// upstream words.zig:85 keeps the looked-up step in the struct;
    /// the port's ABI check runs inside `symbols` before construction
    #[allow(dead_code)]
    abi_fn: CAbiFn,
    wait_word: CWaitFn,
    store_word: CStoreFn,
    metal_wrap_fn: Option<CWrapFn>,
    metal_contents_fn: Option<CContentsFn>,
    metal_release_fn: Option<CReleaseFn>,
}

impl Library {
    /// Open `path`, else MCDMA_RPC_LIBRARY, else the install prefix;
    /// refuse any ABI but 1 (upstream words.zig:92-104 open — a set,
    /// non-empty env path is opened alone, its refusal not falling
    /// through to the prefix; a candidate's LibraryUnavailable skips
    /// only that shape, any other refusal stops the walk).
    pub fn open(path: Option<&str>) -> Result<Library, WordsError> {
        if let Some(p) = path {
            return Self::open_path(p);
        }
        if let Ok(env) = std::env::var("MCDMA_RPC_LIBRARY")
            && !env.is_empty()
        {
            return Self::open_path(&env);
        }
        for p in default_paths() {
            match Self::open_path(p) {
                Ok(l) => return Ok(l),
                Err(WordsError::LibraryUnavailable) => continue,
                Err(e) => return Err(e),
            }
        }
        Err(WordsError::LibraryUnavailable)
    }

    /// Open one path: the dlopen, the three required symbols, the ABI's
    /// check, and the optional Metal functions on a Mac (upstream
    /// words.zig:106-122 openPath — every refusal past the dlopen closes
    /// the library first, upstream's errdefer).
    pub fn open_path(path: &str) -> Result<Library, WordsError> {
        let cpath = CString::new(path).map_err(|_| WordsError::LibraryUnavailable)?;
        let handle = unsafe { dlopen(cpath.as_ptr(), RTLD_NOW) };
        if handle.is_null() {
            return Err(WordsError::LibraryUnavailable);
        }
        match unsafe { symbols(handle) } {
            Ok(mut l) => {
                l.path = cpath;
                Ok(l)
            }
            Err(e) => {
                unsafe { dlclose(handle) };
                Err(e)
            }
        }
    }

    /// The library's words (upstream words.zig:128-130 words — the
    /// vtable's ptr is this Library, and the steps cast it back). The
    /// Library must keep this address for the Words' life (upstream
    /// passes `l: *Library`; the host wiring keeps the Library in a
    /// stable box).
    pub fn words(&self) -> Words {
        Words {
            ptr: self as *const Library as *mut c_void,
            store_fn: lib_store,
            wait_fn: lib_wait,
        }
    }

    /// A Metal buffer aliasing page-aligned `memory`, so the GPU reads
    /// what the NIC wrote; None without one (upstream words.zig:132-142
    /// metalWrap — the contents must be the memory's own pointer, and a
    /// failed wrap releases the buffer).
    pub fn metal_wrap(&self, memory: &mut [u8]) -> Option<*mut c_void> {
        let wrap = self.metal_wrap_fn?;
        let contents = self.metal_contents_fn?;
        let buffer = unsafe { wrap(memory.as_mut_ptr() as *mut c_void, memory.len()) };
        if buffer.is_null() {
            return None;
        }
        if unsafe { contents(buffer) } != memory.as_ptr() as *mut c_void {
            // the buffer is the wrap's own (words.zig:138 metalRelease
            // on the contents mismatch)
            unsafe { self.metal_release(buffer) };
            return None;
        }
        Some(buffer)
    }

    /// Release a buffer from metal_wrap; the memory stays mapped
    /// (upstream words.zig:144-147 metalRelease — upstream's Zig takes
    /// the pointer bare; Rust marks the deref unsafe).
    ///
    /// # Safety
    ///
    /// The caller guarantees `buffer` came from this library's
    /// `metal_wrap` and has not been released before.
    pub unsafe fn metal_release(&self, buffer: *mut c_void) {
        if let Some(release) = self.metal_release_fn {
            unsafe { release(buffer) };
        }
    }
}

impl Drop for Library {
    /// Upstream's explicit close (words.zig:124-126 close) becomes the
    /// port's Drop — the close happens exactly once.
    fn drop(&mut self) {
        unsafe { dlclose(self.handle) };
    }
}

/// The lookups past the dlopen (upstream words.zig:109-121 — the three
/// required symbols in order, then the ABI's check, then the Metal
/// functions looked up only on a Mac).
unsafe fn symbols(handle: *mut c_void) -> Result<Library, WordsError> {
    // the closure's body keeps its own unsafe blocks: a closure inside
    // an unsafe fn does not inherit the context (Rust 2024's
    // unsafe_op_in_unsafe_fn)
    let sym = |name: &str| -> Option<*mut c_void> {
        let Ok(c) = CString::new(name) else {
            return None;
        };
        let p = unsafe { dlsym(handle, c.as_ptr()) };
        if p.is_null() {
            None
        } else {
            Some(p)
        }
    };
    let missing = |p: Option<*mut c_void>| p.ok_or(WordsError::MissingSymbol);
    let abi_fn: CAbiFn = unsafe { std::mem::transmute(missing(sym("mcdma_rpc_abi"))?) };
    let wait_word: CWaitFn = unsafe { std::mem::transmute(missing(sym("mcdma_rpc_wait_word"))?) };
    let store_word: CStoreFn = unsafe { std::mem::transmute(missing(sym("mcdma_rpc_store_word"))?) };
    if unsafe { abi_fn() } != ABI {
        return Err(WordsError::WrongAbi);
    }
    let (metal_wrap_fn, metal_contents_fn, metal_release_fn) = if cfg!(target_os = "macos") {
        (
            sym("mcdma_rpc_metal_wrap")
                .map(|p| unsafe { std::mem::transmute::<*mut c_void, CWrapFn>(p) }),
            sym("mcdma_rpc_metal_contents")
                .map(|p| unsafe { std::mem::transmute::<*mut c_void, CContentsFn>(p) }),
            sym("mcdma_rpc_metal_release")
                .map(|p| unsafe { std::mem::transmute::<*mut c_void, CReleaseFn>(p) }),
        )
    } else {
        (None, None, None)
    };
    Ok(Library {
        path: CString::new("").expect("the open_path fills the path"),
        handle,
        abi_fn,
        wait_word,
        store_word,
        metal_wrap_fn,
        metal_contents_fn,
        metal_release_fn,
    })
}

/// The vtable's store through the Library (upstream words.zig:149-152
/// libStore — the ptr casts back, the C step stores).
fn lib_store(ptr: *mut c_void, w: &AtomicU64, value: u64) {
    let l = unsafe { &*(ptr as *const Library) };
    unsafe { (l.store_word)(w as *const AtomicU64 as *mut u64, value) };
}

/// The vtable's wait through the Library (upstream words.zig:154-157
/// libWait — the bool rides the C ABI as 0/1).
fn lib_wait(
    ptr: *mut c_void,
    w: &AtomicU64,
    seq: u32,
    equal: bool,
    spin_ns: u64,
    timeout_ns: u64,
) -> u64 {
    let l = unsafe { &*(ptr as *const Library) };
    unsafe {
        (l.wait_word)(
            w as *const AtomicU64 as *const u64,
            seq,
            equal as c_int,
            spin_ns,
            timeout_ns,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn native_waits_follow_the_librarys_sequence_rule() {
        // upstream words.zig:160's test, against the native vtable too
        let ws = native_words();
        let w = AtomicU64::new(0);
        assert_eq!(ws.wait(&w, 7, true, 1000, 2_000_000), 0);
        assert_eq!(ws.wait(&w, 7, false, 1000, 2_000_000), 0);
        ws.store(&w, layout::word(7, 12));
        assert_eq!(
            ws.wait(&w, 7, true, 1000, 2_000_000),
            layout::word(7, 12)
        );
        assert_eq!(ws.wait(&w, 7, false, 1000, 2_000_000), 0);
        assert_eq!(
            ws.wait(&w, 6, false, 1000, 2_000_000),
            layout::word(7, 12)
        );
        let began = now_ns();
        assert_eq!(ws.wait(&w, 9, true, 0, 30_000_000), 0);
        assert!(now_ns() - began >= 30_000_000);
    }

    #[test]
    fn a_missing_library_is_reported_not_guessed() {
        // upstream words.zig:173's test
        assert!(matches!(
            Library::open_path("/nonexistent/libmcdma-rpc.dylib"),
            Err(WordsError::LibraryUnavailable)
        ));
    }

    /// A fake libmcdma-rpc built at test time: the exact C ABI of
    /// upstream words.zig:69-74, the native rules as the steps' bodies
    /// (upstream words.zig:50's purpose — checking a library against
    /// them). None when no C compiler is present; the callers skip.
    fn build_dylib(tag: &str, abi: u32, omit_store: bool) -> Option<PathBuf> {
        let header = "\
#include <stdint.h>
#include <time.h>

uint32_t mcdma_rpc_abi(void) {
    return ABI_VALUE;
}
";
        let store = if omit_store {
            ""
        } else {
            "void mcdma_rpc_store_word(uint64_t *w, uint64_t value) {
    __atomic_store_n(w, value, __ATOMIC_RELEASE);
}
"
        };
        let wait = "\
uint64_t mcdma_rpc_wait_word(const uint64_t *w, uint32_t seq, int want_equal,
                             uint64_t spin_ns, uint64_t timeout_ns) {
    struct timespec start, now, step = {0, 20000};
    clock_gettime(CLOCK_MONOTONIC, &start);
    for (;;) {
        uint64_t value = __atomic_load_n(w, __ATOMIC_ACQUIRE);
        uint32_t current = (uint32_t)(value >> 32);
        int done = want_equal ? current == seq : (current != 0 && current != seq);
        if (done) return value;
        clock_gettime(CLOCK_MONOTONIC, &now);
        uint64_t elapsed = (uint64_t)(now.tv_sec - start.tv_sec) * 1000000000ull
                         + (uint64_t)(now.tv_nsec - start.tv_nsec);
        if (elapsed >= timeout_ns) return 0;
        if (elapsed < spin_ns) {
            for (volatile int i = 0; i < 50; i++) { }
        } else {
            nanosleep(&step, NULL);
        }
    }
}
";
        let source = header.replacen("ABI_VALUE", &abi.to_string(), 1) + store + wait;
        let dir = std::env::temp_dir()
            .join(format!("mcdma-fake-{}-{tag}", std::process::id()));
        std::fs::create_dir_all(&dir).ok()?;
        let src = dir.join("lib.c");
        std::fs::write(&src, source).ok()?;
        let out = dir.join("libfake.dylib");
        let flags: &[&str] = if cfg!(target_os = "macos") {
            &["-dynamiclib"]
        } else {
            &["-shared", "-fPIC"]
        };
        let status = std::process::Command::new("cc")
            .args(flags)
            .arg("-O2")
            .arg("-o")
            .arg(&out)
            .arg(&src)
            .status()
            .ok()?;
        if !status.success() {
            return None;
        }
        Some(out)
    }

    #[test]
    fn a_fake_library_walks_the_words_vtable() {
        // the dlopen, the symbol lookups, the ABI's gate, and the
        // vtable's ptr-cast plumbing against a real loaded library
        let Some(path) = build_dylib("good", ABI, false) else {
            eprintln!("no cc: the fake-library walk skips");
            return;
        };
        let lib = Library::open_path(path.to_str().unwrap()).unwrap();
        // the fake offers no Metal functions: the wrap reports None
        // (upstream words.zig:134's orelse)
        assert!(lib.metal_wrap(&mut [0u8; 16]).is_none());
        let ws = lib.words();
        let w = AtomicU64::new(0);
        assert_eq!(ws.wait(&w, 7, true, 1000, 2_000_000), 0);
        assert_eq!(ws.wait(&w, 7, false, 1000, 2_000_000), 0);
        ws.store(&w, layout::word(7, 12));
        assert_eq!(
            ws.wait(&w, 7, true, 1000, 2_000_000),
            layout::word(7, 12)
        );
        assert_eq!(ws.wait(&w, 7, false, 1000, 2_000_000), 0);
        assert_eq!(
            ws.wait(&w, 6, false, 1000, 2_000_000),
            layout::word(7, 12)
        );
        let began = now_ns();
        assert_eq!(ws.wait(&w, 9, true, 0, 30_000_000), 0);
        assert!(now_ns() - began >= 30_000_000);
    }

    #[test]
    fn a_wrong_abi_is_refused() {
        let Some(path) = build_dylib("wrongabi", 2, false) else {
            eprintln!("no cc: the wrong-abi refusal skips");
            return;
        };
        assert!(matches!(
            Library::open_path(path.to_str().unwrap()),
            Err(WordsError::WrongAbi)
        ));
    }

    #[test]
    fn a_missing_symbol_is_refused() {
        let Some(path) = build_dylib("nostore", ABI, true) else {
            eprintln!("no cc: the missing-symbol refusal skips");
            return;
        };
        assert!(matches!(
            Library::open_path(path.to_str().unwrap()),
            Err(WordsError::MissingSymbol)
        ));
    }

    #[test]
    fn the_open_walks_the_env_then_the_install_prefix() {
        // an empty env value falls through to the install prefix
        // (upstream words.zig:97's len check); a set, non-empty env
        // path is opened alone (words.zig:95-98 — its refusal does not
        // fall through); no candidate on this machine reports
        // LibraryUnavailable, never a guess (words.zig:99-103). A
        // machine with the daemon installed opens it — the ABI's gate
        // already ran inside the open.
        // the env calls are unsafe in Rust 2024: this test is the only
        // reader of the variable, and the tests run before any walk
        // spawns threads that would race it
        unsafe {
            std::env::set_var("MCDMA_RPC_LIBRARY", "");
            let empty = Library::open(None);
            std::env::set_var("MCDMA_RPC_LIBRARY", "/nonexistent/libmcdma-rpc.dylib");
            let missing = Library::open(None);
            std::env::remove_var("MCDMA_RPC_LIBRARY");
            for result in [empty, missing] {
                match result {
                    Err(WordsError::LibraryUnavailable) => {}
                    Ok(_) => {}
                    Err(e) => panic!("the open refused with an unexpected shape: {e:?}"),
                }
            }
        }
    }
}
