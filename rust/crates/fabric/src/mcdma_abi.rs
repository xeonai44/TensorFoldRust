//! First-party libmcdma-fabric ABI 1, loaded only from an explicit
//! absolute library path.
//!
//! Port of `zig/src/fabric/mcdma_abi.zig` (52 lines). The dlopen walk
//! mirrors the words tranche's Library; no install-path or loader-search
//! fallback exists — the caller supplies the inspected user-directory
//! library. The explicit close becomes the port's Drop.

use std::ffi::{c_char, c_int, c_uint, c_void, CString};

/// The progress context (upstream mcdma_abi.zig:4 Context — opaque).
pub enum Context {}

/// One connected peer (upstream mcdma_abi.zig:5 Peer — opaque).
pub enum Peer {}

/// The progress thread rides the library (upstream mcdma_abi.zig:6).
pub const PROGRESS_THREAD: u32 = 1;

/// The link kind the fabric refuses everything but (upstream
/// mcdma_abi.zig:7 thunderbolt).
pub const THUNDERBOLT: c_int = 2;

/// The ABI's failures (upstream mcdma_abi.zig:8's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AbiError {
    LibraryUnavailable,
    MissingSymbol,
    WrongAbi,
    InvalidPath,
}

/// The entry points' signatures (upstream declares them inside the Api
/// struct; the aliases name them for the casts).
type AbiFn = unsafe extern "C" fn() -> u32;
type OpenFn = unsafe extern "C" fn(
    device: *const c_char,
    gid_index: c_int,
    flags: c_int,
    memory: *mut c_void,
    memory_len: usize,
    access: c_int,
    timeout_ns: u64,
    progress: u32,
    context: *mut *mut Context,
) -> c_int;
type ConnectFn = unsafe extern "C" fn(
    context: *mut Context,
    via: *const c_char,
    port: c_int,
    peer_port: c_int,
    name: *const c_char,
    timeout_ns: u64,
    peer: *mut *mut Peer,
) -> c_int;
type LinkFn = unsafe extern "C" fn(peer: *const Peer) -> c_int;
type PeerLengthFn = unsafe extern "C" fn(peer: *const Peer) -> u64;
type WriteFn =
    unsafe extern "C" fn(peer: *mut Peer, local: u64, offset: u64, len: u64) -> c_int;
type SignalFn = unsafe extern "C" fn(peer: *mut Peer, offset: u64, value: u64) -> c_int;
type FlushFn = unsafe extern "C" fn(peer: *mut Peer, timeout_ns: u64) -> c_int;
type DisconnectFn = unsafe extern "C" fn(peer: *mut *mut Peer);
type CloseFn = unsafe extern "C" fn(context: *mut *mut Context);

/// The entry points (upstream mcdma_abi.zig:10 Api — the header's exact
/// signatures).
#[derive(Clone, Copy)]
pub struct Api {
    pub abi: unsafe extern "C" fn() -> u32,
    pub open: unsafe extern "C" fn(
        device: *const c_char,
        gid_index: c_int,
        flags: c_int,
        memory: *mut c_void,
        memory_len: usize,
        access: c_int,
        timeout_ns: u64,
        progress: u32,
        context: *mut *mut Context,
    ) -> c_int,
    pub connect: unsafe extern "C" fn(
        context: *mut Context,
        via: *const c_char,
        port: c_int,
        peer_port: c_int,
        name: *const c_char,
        timeout_ns: u64,
        peer: *mut *mut Peer,
    ) -> c_int,
    pub link: unsafe extern "C" fn(peer: *const Peer) -> c_int,
    pub peer_length: unsafe extern "C" fn(peer: *const Peer) -> u64,
    pub write: unsafe extern "C" fn(peer: *mut Peer, local: u64, offset: u64, len: u64) -> c_int,
    pub signal: unsafe extern "C" fn(peer: *mut Peer, offset: u64, value: u64) -> c_int,
    pub flush: unsafe extern "C" fn(peer: *mut Peer, timeout_ns: u64) -> c_int,
    pub disconnect: unsafe extern "C" fn(peer: *mut *mut Peer),
    pub close: unsafe extern "C" fn(context: *mut *mut Context),
}

/// A write and its signal as one message, where the library has it
/// (upstream mcdma_abi.zig:24 WriteSignal).
pub type WriteSignal =
    unsafe extern "C" fn(peer: *mut Peer, local: u64, offset: u64, len: u64, flag: u64, value: u64) -> c_int;

/// One connect over N device members, where the library has it
/// (upstream mcdma_abi.zig:25 ConnectLinks).
pub type ConnectLinks = unsafe extern "C" fn(
    context: *mut Context,
    via: *const c_char,
    local_ports: *const u16,
    peer_ports: *const u16,
    n: c_uint,
    name: *const c_char,
    timeout_ns: u64,
    peer: *mut *mut Peer,
) -> c_int;

/// The device members one context serves (upstream mcdma_abi.zig:26
/// MaxLinks).
pub type MaxLinks = unsafe extern "C" fn() -> c_uint;

/// MCDMA's first reason a peer went down into a buffer (additive ABI 1
/// `mcdma_fabric_peer_status`; upstream mcdma.zig:21 PeerStatus).
pub type PeerStatus =
    unsafe extern "C" fn(peer: *const Peer, buf: *mut c_char, buf_len: usize) -> c_int;

/// The room the library takes just before a write-and-signal's local
/// bytes for its head (upstream mcdma_abi.zig:27 ws_room).
pub const WS_ROOM: usize = 64;

/// The opened library and its resolved API (upstream mcdma_abi.zig:29
/// Library).
pub struct Library {
    pub path: CString,
    handle: *mut c_void,
    pub api: Api,
    pub write_signal: Option<WriteSignal>,
    pub connect_links: Option<ConnectLinks>,
    pub max_links: Option<MaxLinks>,
    pub peer_status: Option<PeerStatus>,
}

unsafe extern "C" {
    fn dlopen(path: *const c_char, mode: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

/// RTLD_NOW (the DynLib open's mode, as the words tranche).
const RTLD_NOW: c_int = 2;

// SAFETY: the handle is a process-wide library reference (dlclose's
// contract), and the entry points serve concurrent contexts — the
// connect threads call them, as upstream's threads do.
unsafe impl Send for Library {}
unsafe impl Sync for Library {}

impl Library {
    /// No install-path or loader-search fallback; the caller supplies
    /// the inspected user-directory library (upstream mcdma_abi.zig:37
    /// open — an absolute path only, every Api symbol by its exact
    /// name, the ABI's check, the three optional symbols when present).
    pub fn open(path: &str) -> Result<Library, AbiError> {
        if !std::path::Path::new(path).is_absolute() {
            return Err(AbiError::InvalidPath);
        }
        let Ok(cpath) = CString::new(path) else {
            return Err(AbiError::InvalidPath);
        };
        let handle = unsafe { dlopen(cpath.as_ptr(), RTLD_NOW) };
        if handle.is_null() {
            return Err(AbiError::LibraryUnavailable);
        }
        // upstream's errdefer handle.close(): every refusal past the
        // open closes first
        match unsafe { resolve(handle) } {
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
}

impl Drop for Library {
    /// Upstream's explicit close (mcdma_abi.zig:49 close) becomes the
    /// port's Drop — the close happens exactly once.
    fn drop(&mut self) {
        unsafe { dlclose(self.handle) };
    }
}

/// The lookups past the dlopen (upstream mcdma_abi.zig:41-46 — the
/// Api's fields by their exact names, then the ABI's check, then the
/// optional symbols).
unsafe fn resolve(handle: *mut c_void) -> Result<Library, AbiError> {
    let sym = |name: &str| -> Option<*mut c_void> {
        let Ok(c) = CString::new(name) else {
            return None;
        };
        // SAFETY: `handle` is the live dlopen handle and `c` is NUL-terminated.
        let p = unsafe { dlsym(handle, c.as_ptr()) };
        if p.is_null() {
            None
        } else {
            Some(p)
        }
    };
    let named = |name: &str| sym(&format!("mcdma_fabric_{name}"));
    let missing = |p: Option<*mut c_void>| p.ok_or(AbiError::MissingSymbol);
    let t = |name: &str, f: fn(Option<*mut c_void>) -> Result<*mut c_void, AbiError>| {
        f(named(name))
    };
    let _ = t;
    // each dlsym'd address becomes its typed entry point (upstream's
    // lib.lookup infers the signature)
    let e = |name: &str| missing(named(name));
    // SAFETY: every address is a dlsym'd entry point of this library, whose
    // signatures are the extern declarations above; the abi check below
    // refuses a library of another ABI.
    let api = unsafe {
        Api {
            abi: std::mem::transmute::<*mut c_void, AbiFn>(e("abi")?),
            open: std::mem::transmute::<*mut c_void, OpenFn>(e("open")?),
            connect: std::mem::transmute::<*mut c_void, ConnectFn>(e("connect")?),
            link: std::mem::transmute::<*mut c_void, LinkFn>(e("link")?),
            peer_length: std::mem::transmute::<*mut c_void, PeerLengthFn>(e("peer_length")?),
            write: std::mem::transmute::<*mut c_void, WriteFn>(e("write")?),
            signal: std::mem::transmute::<*mut c_void, SignalFn>(e("signal")?),
            flush: std::mem::transmute::<*mut c_void, FlushFn>(e("flush")?),
            disconnect: std::mem::transmute::<*mut c_void, DisconnectFn>(e("disconnect")?),
            close: std::mem::transmute::<*mut c_void, CloseFn>(e("close")?),
        }
    };
    // SAFETY: the abi entry point is called once on a loaded library.
    if unsafe { (api.abi)() } != 1 {
        return Err(AbiError::WrongAbi);
    }
    Ok(Library {
        path: CString::new("").expect("the open fills the path"),
        handle,
        api,
        // SAFETY: the optional symbols' signatures are the extern
        // declarations above, present only in a library that exports them.
        write_signal: named("write_signal")
            .map(|p| unsafe { std::mem::transmute::<*mut c_void, WriteSignal>(p) }),
        connect_links: named("connect_links")
            .map(|p| unsafe { std::mem::transmute::<*mut c_void, ConnectLinks>(p) }),
        max_links: named("max_links")
            .map(|p| unsafe { std::mem::transmute::<*mut c_void, MaxLinks>(p) }),
        // upstream mcdma.zig:159 looks `mcdma_fabric_peer_status` up beside
        // the optional symbols; absent, the endpoint reports no reason.
        peer_status: named("peer_status")
            .map(|p| unsafe { std::mem::transmute::<*mut c_void, PeerStatus>(p) }),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_missing_library_is_reported_and_a_relative_path_refuses() {
        // the open's gates: an absolute path that does not exist
        // reports LibraryUnavailable, a relative one InvalidPath — no
        // fallback guesses (upstream mcdma_abi.zig:37-38)
        assert!(matches!(
            Library::open("/nonexistent/libmcdma-fabric.dylib"),
            Err(AbiError::LibraryUnavailable)
        ));
        assert!(matches!(
            Library::open("libmcdma-fabric.dylib"),
            Err(AbiError::InvalidPath)
        ));
        assert_eq!(PROGRESS_THREAD, 1);
        assert_eq!(THUNDERBOLT, 2);
        assert_eq!(WS_ROOM, 64);
    }
}
