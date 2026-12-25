//! RCCL opened at run time: the tensor-parallel forward's collectives on our
//! streams, as hand-declared exports.
//!
//! Port of `zig/src/hip/comm/rccl.zig` (134 lines).

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::fmt;

/// The library's refusals (upstream `rccl.zig:5  pub const Error`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    RcclUnavailable,
    MissingSymbol,
    RcclFailed,
    Invalid,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Error::RcclUnavailable => "RcclUnavailable",
            Error::MissingSymbol => "MissingSymbol",
            Error::RcclFailed => "RcclFailed",
            Error::Invalid => "Invalid",
        })
    }
}

impl std::error::Error for Error {}

/// ncclUniqueId: the opaque 128 bytes rank 0 makes and every rank passes to
/// its init.
///
/// Upstream: `rccl.zig:8  pub const UniqueId`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UniqueId {
    pub internal: [u8; 128],
}

impl Default for UniqueId {
    fn default() -> UniqueId {
        UniqueId {
            internal: [0; 128],
        }
    }
}

/// Upstream: `collective.zig:45  pub const Dtype` (enum(c_int), RCCL's
/// numbering).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum Dtype {
    U8 = 1,
    I32 = 2,
    I64 = 4,
    F16 = 6,
    F32 = 7,
    Bf16 = 9,
}

/// The stream handle; `0` is upstream's null default stream.
pub type Stream = usize;

type Handle = *mut c_void;
type P = *mut c_void;

/// Each field is the library's exact export.
///
/// Upstream: `rccl.zig:19  const Api`.
#[allow(non_snake_case, clippy::type_complexity)]
struct Api {
    ncclGetErrorString: unsafe extern "C" fn(c_int) -> *const c_char,
    ncclGetVersion: unsafe extern "C" fn(*mut c_int) -> c_int,
    ncclGetUniqueId: unsafe extern "C" fn(*mut UniqueId) -> c_int,
    ncclCommInitRank: unsafe extern "C" fn(*mut Handle, c_int, UniqueId, c_int) -> c_int,
    ncclCommDestroy: unsafe extern "C" fn(Handle) -> c_int,
    ncclAllReduce: unsafe extern "C" fn(P, P, usize, c_int, c_int, Handle, Stream) -> c_int,
    ncclAllGather: unsafe extern "C" fn(P, P, usize, c_int, Handle, Stream) -> c_int,
    ncclBroadcast: unsafe extern "C" fn(P, P, usize, c_int, c_int, Handle, Stream) -> c_int,
}

const PATHS: [&str; 3] = ["librccl.so.1", "librccl.so", "/opt/rocm/lib/librccl.so.1"];

/// ncclSum: the only reduction the forward uses.
const SUM_OP: c_int = 0;

/// The stream `counting` launches nothing on (upstream `launches/util.zig`).
pub const COUNTING_STREAM: Stream = 1;

const RTLD_NOW: c_int = 2;

unsafe extern "C" {
    fn dlopen(path: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

/// Upstream: `rccl.zig:31  pub const Rccl`.
pub struct Rccl {
    lib: *mut c_void,
    api: Api,
}

impl Rccl {
    /// `first` (the policy's `rccl_lib`) is tried before the usual places.
    ///
    /// Upstream: `rccl.zig:36  pub fn open`.
    #[allow(clippy::missing_transmute_annotations)]
    pub fn open(first: Option<&str>) -> Result<Rccl, Error> {
        let mut candidates: Vec<&str> = Vec::with_capacity(PATHS.len() + 1);
        if let Some(p) = first {
            candidates.push(p);
        }
        candidates.extend_from_slice(&PATHS);
        for path in candidates {
            let name = match CString::new(path) {
                Ok(n) => n,
                Err(_) => continue,
            };
            // SAFETY: the NUL-terminated path is valid for the call.
            let lib = unsafe { dlopen(name.as_ptr(), RTLD_NOW) };
            if lib.is_null() {
                continue;
            }
            let lookup = |symbol: &str| -> Option<*mut c_void> {
                let n = CString::new(symbol).ok()?;
                // SAFETY: `lib` is open and the name is NUL-terminated.
                let p = unsafe { dlsym(lib, n.as_ptr()) };
                (!p.is_null()).then_some(p)
            };
            macro_rules! sym {
                ($name:ident) => {{
                    let raw = match lookup(stringify!($name)) {
                        Some(p) => p,
                        None => {
                            eprintln!("{path} has no {}", stringify!($name));
                            // SAFETY: closing this handle we opened.
                            unsafe {
                                dlclose(lib);
                            }
                            return Err(Error::MissingSymbol);
                        }
                    };
                    // SAFETY: the symbol is the library's exported entry.
                    unsafe { std::mem::transmute(raw) }
                }};
            }
            let api = Api {
                ncclGetErrorString: sym!(ncclGetErrorString),
                ncclGetVersion: sym!(ncclGetVersion),
                ncclGetUniqueId: sym!(ncclGetUniqueId),
                ncclCommInitRank: sym!(ncclCommInitRank),
                ncclCommDestroy: sym!(ncclCommDestroy),
                ncclAllReduce: sym!(ncclAllReduce),
                ncclAllGather: sym!(ncclAllGather),
                ncclBroadcast: sym!(ncclBroadcast),
            };
            return Ok(Rccl { lib, api });
        }
        warn_rccl();
        Err(Error::RcclUnavailable)
    }

    /// Upstream: `rccl.zig:60  pub fn close`.
    pub fn close(&mut self) {
        if !self.lib.is_null() {
            // SAFETY: the handle was opened by `open` and closes once.
            unsafe {
                dlclose(self.lib);
            }
            self.lib = std::ptr::null_mut();
        }
    }

    fn check(&self, code: c_int, what: &str) -> Result<(), Error> {
        if code == 0 {
            return Ok(());
        }
        // SAFETY: the library returns a NUL-terminated error string.
        let text = unsafe { CStr::from_ptr((self.api.ncclGetErrorString)(code)) };
        eprintln!(
            "{what}: RCCL error {code}: {}",
            text.to_string_lossy()
        );
        Err(Error::RcclFailed)
    }

    /// The library's version (RCCL 2.22.3 is 22203): every rank of a group
    /// runs the same one.
    ///
    /// Upstream: `rccl.zig:68  pub fn version`.
    pub fn version(&self) -> Result<u32, Error> {
        let mut v: c_int = 0;
        // SAFETY: the out pointer is valid for the call.
        self.check(unsafe { (self.api.ncclGetVersion)(&mut v) }, "ncclGetVersion")?;
        Ok(v as u32)
    }

    /// A fresh id; rank 0 makes it and hands it to the others.
    ///
    /// Upstream: `rccl.zig:75  pub fn uniqueId`.
    pub fn unique_id(&self) -> Result<UniqueId, Error> {
        let mut id = UniqueId::default();
        // SAFETY: the out pointer is valid for the call.
        self.check(
            unsafe { (self.api.ncclGetUniqueId)(&mut id) },
            "ncclGetUniqueId",
        )?;
        Ok(id)
    }
}

impl Drop for Rccl {
    fn drop(&mut self) {
        self.close();
    }
}

fn warn_rccl() {
    if cfg!(not(test)) {
        eprintln!("[tensorfold] no RCCL library found (librccl.so.1, librccl.so, /opt/rocm/lib/librccl.so.1)");
    }
}

/// One rank's communicator. Collectives queue on the stream they are given
/// and wait for every rank's matching call.
///
/// Upstream: `rccl.zig:82  pub const Comm`.
pub struct Comm {
    rccl: *const Rccl,
    handle: Handle,
    rank: usize,
    world: usize,
}

impl Comm {
    /// Joins the ranks; blocks until all `world` have called it with the
    /// same `id`. The device is current already.
    ///
    /// Upstream: `rccl.zig:89  pub fn init`.
    pub fn init(rccl: &Rccl, id: UniqueId, rank: usize, world: usize) -> Result<Comm, Error> {
        if world < 2 || rank >= world {
            return Err(Error::Invalid);
        }
        let mut h: Handle = std::ptr::null_mut();
        // SAFETY: the out handle and id are valid for the call.
        rccl.check(
            unsafe {
                (rccl.api.ncclCommInitRank)(
                    &mut h,
                    world as c_int,
                    id,
                    rank as c_int,
                )
            },
            "ncclCommInitRank",
        )?;
        Ok(Comm {
            rccl: rccl as *const Rccl,
            handle: h,
            rank,
            world,
        })
    }

    /// Upstream: `rccl.zig:97  pub fn deinit`.
    pub fn deinit(&mut self) {
        // SAFETY: the communicator was created by init and destroys once.
        unsafe {
            ((*self.rccl).api.ncclCommDestroy)(self.handle);
        }
        self.handle = std::ptr::null_mut();
    }

    /// `recv` = the ranks' `send` summed, `n` values of `dtype`.
    ///
    /// Upstream: `rccl.zig:103  pub fn allReduce`.
    pub fn all_reduce(
        &self,
        send: u64,
        recv: u64,
        n: usize,
        dtype: Dtype,
        stream: Stream,
    ) -> Result<(), Error> {
        if stream == COUNTING_STREAM {
            return Ok(());
        }
        // SAFETY: device pointers and stream are the caller's handles.
        let code = unsafe {
            ((*self.rccl).api.ncclAllReduce)(
                send as usize as P,
                recv as usize as P,
                n,
                dtype as c_int,
                SUM_OP,
                self.handle,
                stream,
            )
        };
        // SAFETY: self.rccl outlives the communicator (the group owns both).
        unsafe { (*self.rccl).check(code, "ncclAllReduce") }
    }

    /// `recv` (world * n values) = every rank's `send` (n values) in rank order.
    ///
    /// Upstream: `rccl.zig:110  pub fn allGather`.
    pub fn all_gather(
        &self,
        send: u64,
        recv: u64,
        n: usize,
        dtype: Dtype,
        stream: Stream,
    ) -> Result<(), Error> {
        if stream == COUNTING_STREAM {
            return Ok(());
        }
        // SAFETY: device pointers and stream are the caller's handles.
        let code = unsafe {
            ((*self.rccl).api.ncclAllGather)(
                send as usize as P,
                recv as usize as P,
                n,
                dtype as c_int,
                self.handle,
                stream,
            )
        };
        // SAFETY: self.rccl outlives the communicator.
        unsafe { (*self.rccl).check(code, "ncclAllGather") }
    }

    /// `root`'s `send` into every rank's `recv`, `n` values.
    ///
    /// Upstream: `rccl.zig:117  pub fn broadcast`.
    pub fn broadcast(
        &self,
        send: u64,
        recv: u64,
        n: usize,
        dtype: Dtype,
        root: usize,
        stream: Stream,
    ) -> Result<(), Error> {
        if stream == COUNTING_STREAM {
            return Ok(());
        }
        // SAFETY: device pointers and stream are the caller's handles.
        let code = unsafe {
            ((*self.rccl).api.ncclBroadcast)(
                send as usize as P,
                recv as usize as P,
                n,
                dtype as c_int,
                root as c_int,
                self.handle,
                stream,
            )
        };
        // SAFETY: self.rccl outlives the communicator.
        unsafe { (*self.rccl).check(code, "ncclBroadcast") }
    }

    pub fn rank(&self) -> usize {
        self.rank
    }

    pub fn world(&self) -> usize {
        self.world
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `rccl.zig:130  test "the unique id is the 128 bytes RCCL passes by value"`.
    #[test]
    fn the_unique_id_is_the_128_bytes_rccl_passes_by_value() {
        assert_eq!(128, std::mem::size_of::<UniqueId>());
    }
}
