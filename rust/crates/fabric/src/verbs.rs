//! The system's verbs library by dlopen (Apple's librdma, Linux
//! libibverbs): every entry point resolved by name.
//!
//! Port of `zig/src/fabric/verbs.zig` (209 lines). The dlopen walk
//! mirrors the words tranche's Library (upstream uses `std.DynLib`;
//! every symbol is resolved by its exact name, a missing one refuses
//! the library), the explicit close becomes the port's Drop.

use crate::verbs_abi as abi;
use std::ffi::{c_char, c_int, c_void, CString};

/// The verbs layer's failures (upstream verbs.zig:6's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VerbsError {
    LibraryUnavailable,
    MissingSymbol,
    NoDeviceList,
    NoSuchDevice,
    VerbsFailed,
    BadDeviceList,
    NoUsableGid,
    VerbsUnavailable,
}

/// Bond lists' ceiling (upstream verbs.zig:7 max_links).
pub const MAX_LINKS: usize = 8;

/// Physical devices in bond order; a duplicate or empty component
/// cannot name an independent link (upstream verbs.zig:10 deviceParts —
/// the port's parts borrow the caller's text where upstream owns its
/// copies; the consumer only counts them).
pub fn device_parts(text: &str) -> Result<Vec<&str>, VerbsError> {
    let mut parts: Vec<&str> = Vec::new();
    for part in text.split('+') {
        if part.is_empty() || part.len() >= 64 || parts.len() == MAX_LINKS {
            return Err(VerbsError::BadDeviceList);
        }
        for c in part.chars() {
            if c <= ' ' || c == '\u{7f}' {
                return Err(VerbsError::BadDeviceList);
            }
        }
        if parts.contains(&part) {
            return Err(VerbsError::BadDeviceList);
        }
        parts.push(part);
    }
    Ok(parts)
}

/// macOS 26.2 and later ship librdma (Thunderbolt RDMA, and MCDMA's
/// provider when installed); Linux has rdma-core (upstream verbs.zig:24
/// default_path).
pub const DEFAULT_PATH: &str = if cfg!(target_os = "macos") {
    "/usr/lib/librdma.dylib"
} else {
    "libibverbs.so.1"
};

unsafe extern "C" {
    fn dlopen(path: *const c_char, mode: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

/// RTLD_NOW (the DynLib open's mode, as the words tranche).
const RTLD_NOW: c_int = 2;

type Ctx = *mut abi::Context;

/// The entry points' signatures (upstream declares them inside the Api
/// struct; the aliases name them for the casts).
type GetDeviceList = unsafe extern "C" fn(num: *mut c_int) -> *mut *mut abi::Device;
type FreeDeviceList = unsafe extern "C" fn(list: *mut *mut abi::Device);
type GetDeviceName = unsafe extern "C" fn(dev: *mut abi::Device) -> *const c_char;
type OpenDevice = unsafe extern "C" fn(dev: *mut abi::Device) -> Ctx;
type CloseDevice = unsafe extern "C" fn(ctx: Ctx) -> c_int;
type QueryDevice = unsafe extern "C" fn(ctx: Ctx, attr: *mut abi::DeviceAttr) -> c_int;
type QueryPort = unsafe extern "C" fn(ctx: Ctx, port: u8, attr: *mut abi::PortAttr) -> c_int;
type QueryGid = unsafe extern "C" fn(ctx: Ctx, port: u8, index: c_int, gid: *mut abi::Gid) -> c_int;
type AllocPd = unsafe extern "C" fn(ctx: Ctx) -> *mut abi::Pd;
type DeallocPd = unsafe extern "C" fn(pd: *mut abi::Pd) -> c_int;
type RegMr =
    unsafe extern "C" fn(pd: *mut abi::Pd, addr: *mut c_void, len: usize, access: c_int) -> *mut abi::Mr;
type DeregMr = unsafe extern "C" fn(mr: *mut abi::Mr) -> c_int;
type CreateCq = unsafe extern "C" fn(
    ctx: Ctx,
    cqe: c_int,
    user: *mut c_void,
    channel: *mut c_void,
    vector: c_int,
) -> *mut abi::Cq;
type DestroyCq = unsafe extern "C" fn(cq: *mut abi::Cq) -> c_int;
type CreateQp = unsafe extern "C" fn(pd: *mut abi::Pd, attr: *mut abi::QpInitAttr) -> *mut abi::Qp;
type ModifyQp = unsafe extern "C" fn(qp: *mut abi::Qp, attr: *mut abi::QpAttr, mask: c_int) -> c_int;
type DestroyQp = unsafe extern "C" fn(qp: *mut abi::Qp) -> c_int;
type WcStatusStr = unsafe extern "C" fn(status: c_int) -> *const c_char;

/// Every field is resolved by its exact name; a missing one refuses the
/// library (upstream verbs.zig:29 Api).
#[derive(Clone, Copy)]
pub struct Api {
    pub ibv_get_device_list: GetDeviceList,
    pub ibv_free_device_list: FreeDeviceList,
    pub ibv_get_device_name: GetDeviceName,
    pub ibv_open_device: OpenDevice,
    pub ibv_close_device: CloseDevice,
    pub ibv_query_device: QueryDevice,
    pub ibv_query_port: QueryPort,
    pub ibv_query_gid: QueryGid,
    pub ibv_alloc_pd: AllocPd,
    pub ibv_dealloc_pd: DeallocPd,
    pub ibv_reg_mr: RegMr,
    pub ibv_dereg_mr: DeregMr,
    pub ibv_create_cq: CreateCq,
    pub ibv_destroy_cq: DestroyCq,
    pub ibv_create_qp: CreateQp,
    pub ibv_modify_qp: ModifyQp,
    pub ibv_destroy_qp: DestroyQp,
    pub ibv_wc_status_str: WcStatusStr,
}

/// Exported by rdma-core 34+ but not in every header; used only when
/// present (upstream verbs.zig:51-52).
type GidEx = unsafe extern "C" fn(
    ctx: Ctx,
    port: u32,
    index: u32,
    entry: *mut abi::GidEntry,
    flags: u32,
    size: usize,
) -> c_int;
pub(crate) type InOrder =
    unsafe extern "C" fn(qp: *mut abi::Qp, op: c_int, flags: u32) -> c_int;

/// The opened library and its resolved API (upstream verbs.zig:54
/// Verbs).
pub struct Verbs {
    handle: *mut c_void,
    pub api: Api,
    gid_ex: Option<GidEx>,
    /// upstream verbs.zig:58 keeps the ordered-reads query beside the
    /// API; the verbs_qp tranche's walks consume it
    pub(crate) in_order: Option<InOrder>,
}

impl Verbs {
    /// Open `path`, else the platform's default; every required symbol
    /// by name, the two optional ones when present (upstream verbs.zig:60
    /// open — no install-prefix walk, the caller's path is the library).
    pub fn open(path: Option<&str>) -> Result<Verbs, VerbsError> {
        let chosen = path.unwrap_or(DEFAULT_PATH);
        let Ok(cpath) = CString::new(chosen) else {
            return Err(VerbsError::LibraryUnavailable);
        };
        let handle = unsafe { dlopen(cpath.as_ptr(), RTLD_NOW) };
        if handle.is_null() {
            return Err(VerbsError::LibraryUnavailable);
        }
        // upstream's errdefer lib.close(): every refusal past the open
        // closes first
        match unsafe { resolve(handle) } {
            Ok(v) => Ok(v),
            Err(e) => {
                unsafe { dlclose(handle) };
                Err(e)
            }
        }
    }

    /// Copy every device name and free the list; opens no device
    /// (upstream verbs.zig:79 deviceNames — the port's owned Strings
    /// where upstream prints into the caller's writer).
    pub fn device_names(&self) -> Result<Vec<String>, VerbsError> {
        let mut n: c_int = 0;
        let list = unsafe { (self.api.ibv_get_device_list)(&mut n) };
        if list.is_null() {
            return Err(VerbsError::NoDeviceList);
        }
        let mut names = Vec::new();
        let mut i = 0usize;
        loop {
            let dev = unsafe { *list.add(i) };
            if dev.is_null() {
                break;
            }
            let name = unsafe { (self.api.ibv_get_device_name)(dev) };
            if !name.is_null() {
                let bytes = unsafe { std::ffi::CStr::from_ptr(name) };
                names.push(bytes.to_string_lossy().into_owned());
            }
            i += 1;
        }
        unsafe { (self.api.ibv_free_device_list)(list) };
        Ok(names)
    }

    /// Open the device called `name`; the list is freed before
    /// returning, as verbs allows once opened (upstream verbs.zig:92
    /// openDevice).
    pub fn open_device(&self, name: &str) -> Result<Ctx, VerbsError> {
        let mut n: c_int = 0;
        let list = unsafe { (self.api.ibv_get_device_list)(&mut n) };
        if list.is_null() {
            return Err(VerbsError::NoDeviceList);
        }
        let mut i = 0usize;
        loop {
            let dev = unsafe { *list.add(i) };
            if dev.is_null() {
                break;
            }
            let got = unsafe { (self.api.ibv_get_device_name)(dev) };
            if !got.is_null() {
                let bytes = unsafe { std::ffi::CStr::from_ptr(got) };
                if bytes.to_bytes() == name.as_bytes() {
                    let ctx = unsafe { (self.api.ibv_open_device)(dev) };
                    unsafe { (self.api.ibv_free_device_list)(list) };
                    return if ctx.is_null() {
                        Err(VerbsError::VerbsFailed)
                    } else {
                        Ok(ctx)
                    };
                }
            }
            i += 1;
        }
        unsafe { (self.api.ibv_free_device_list)(list) };
        Err(VerbsError::NoSuchDevice)
    }

    /// The port's attributes (upstream verbs.zig:104 port — upstream's
    /// Zig takes the context pointer bare; Rust marks the deref unsafe).
    ///
    /// # Safety
    ///
    /// `ctx` must be an open device's context from `open_device`.
    pub unsafe fn port(&self, ctx: Ctx, num: u8) -> Result<abi::PortAttr, VerbsError> {
        let mut attr: abi::PortAttr = unsafe { std::mem::zeroed() };
        if unsafe { (self.api.ibv_query_port)(ctx, num, &mut attr) } != 0 {
            return Err(VerbsError::VerbsFailed);
        }
        Ok(attr)
    }

    /// The device's attributes (upstream verbs.zig:110 device).
    ///
    /// # Safety
    ///
    /// `ctx` must be an open device's context from `open_device`.
    pub unsafe fn device(&self, ctx: Ctx) -> Result<abi::DeviceAttr, VerbsError> {
        let mut attr: abi::DeviceAttr = unsafe { std::mem::zeroed() };
        if unsafe { (self.api.ibv_query_device)(ctx, &mut attr) } != 0 {
            return Err(VerbsError::VerbsFailed);
        }
        Ok(attr)
    }

    /// One GID (upstream verbs.zig:116 gid).
    ///
    /// # Safety
    ///
    /// `ctx` must be an open device's context from `open_device`.
    pub unsafe fn gid(&self, ctx: Ctx, num: u8, index: u32) -> Result<abi::Gid, VerbsError> {
        let mut g = abi::Gid::zeroed();
        if unsafe { (self.api.ibv_query_gid)(ctx, num, index as c_int, &mut g) } != 0 {
            return Err(VerbsError::VerbsFailed);
        }
        Ok(g)
    }

    /// A nonzero GID from this data device's table, preferring IPv6
    /// link-local independently of the meeting IP (upstream verbs.zig:123
    /// usableGid).
    ///
    /// # Safety
    ///
    /// `ctx` must be an open device's context from `open_device`.
    pub unsafe fn usable_gid(&self, ctx: Ctx, num: u8) -> Result<(u32, abi::Gid), VerbsError> {
        let p = unsafe { self.port(ctx, num) }?;
        let mut first: Option<(u32, abi::Gid)> = None;
        let table = p.gid_tbl_len.clamp(0, 256) as u32;
        for i in 0..table {
            let Ok(g) = (unsafe { self.gid(ctx, num, i) }) else {
                continue;
            };
            let raw = unsafe { g.raw };
            if raw.iter().all(|b| *b == 0) {
                continue;
            }
            if first.is_none() {
                first = Some((i, g));
            }
            if raw[0] == 0xfe && raw[1] & 0xc0 == 0x80 {
                return Ok((i, g));
            }
        }
        first.ok_or(VerbsError::NoUsableGid)
    }

    /// The GID's type (0 IB, 1 RoCE v1, 2 RoCE v2), or None when the
    /// library cannot say (upstream verbs.zig:140 gidType).
    ///
    /// # Safety
    ///
    /// `ctx` must be an open device's context from `open_device`.
    pub unsafe fn gid_type(&self, ctx: Ctx, num: u8, index: u32) -> Option<u32> {
        let f = self.gid_ex?;
        let mut e: abi::GidEntry = unsafe { std::mem::zeroed() };
        if unsafe { f(ctx, num as u32, index, &mut e, 0, std::mem::size_of::<abi::GidEntry>()) } != 0 {
            return None;
        }
        Some(e.gid_type)
    }

    /// The completion's status text (upstream verbs.zig:147
    /// statusText).
    pub fn status_text(&self, status: c_int) -> String {
        let p = unsafe { (self.api.ibv_wc_status_str)(status) };
        if p.is_null() {
            return String::new();
        }
        unsafe { std::ffi::CStr::from_ptr(p) }.to_string_lossy().into_owned()
    }

    /// A probe's Verbs: the caller's API with no library behind it
    /// (upstream's `undefined` Verbs in the GID-scan test).
    #[cfg(test)]
    fn probe(api: Api) -> Verbs {
        Verbs {
            handle: std::ptr::null_mut(),
            api,
            gid_ex: None,
            in_order: None,
        }
    }
}

impl Drop for Verbs {
    /// Upstream's explicit close (verbs.zig:74 close) becomes the
    /// port's Drop; the probe's null handle closes nothing.
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { dlclose(self.handle) };
        }
    }
}

/// The lookups past the dlopen (upstream verbs.zig:60-71 — every
/// required symbol in order, then the two optional ones).
unsafe fn resolve(handle: *mut c_void) -> Result<Verbs, VerbsError> {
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
    let missing = |p: Option<*mut c_void>| p.ok_or(VerbsError::MissingSymbol);
    // the dlsym'd address becomes the entry point with its type
    // annotated (upstream's lib.lookup infers it)
    let entry = |name: &str, t: *const ()| -> Result<*mut c_void, VerbsError> {
        let _ = name;
        Ok(t as *mut c_void)
    };
    let _ = entry;
    let fn_of = |p: Result<*mut c_void, VerbsError>| p;
    let _ = fn_of;
    Ok(Verbs {
        handle,
        api: Api {
            ibv_get_device_list: unsafe {
                std::mem::transmute::<*mut c_void, GetDeviceList>(missing(sym("ibv_get_device_list"))?)
            },
            ibv_free_device_list: unsafe {
                std::mem::transmute::<*mut c_void, FreeDeviceList>(missing(sym("ibv_free_device_list"))?)
            },
            ibv_get_device_name: unsafe {
                std::mem::transmute::<*mut c_void, GetDeviceName>(missing(sym("ibv_get_device_name"))?)
            },
            ibv_open_device: unsafe {
                std::mem::transmute::<*mut c_void, OpenDevice>(missing(sym("ibv_open_device"))?)
            },
            ibv_close_device: unsafe {
                std::mem::transmute::<*mut c_void, CloseDevice>(missing(sym("ibv_close_device"))?)
            },
            ibv_query_device: unsafe {
                std::mem::transmute::<*mut c_void, QueryDevice>(missing(sym("ibv_query_device"))?)
            },
            ibv_query_port: unsafe {
                std::mem::transmute::<*mut c_void, QueryPort>(missing(sym("ibv_query_port"))?)
            },
            ibv_query_gid: unsafe {
                std::mem::transmute::<*mut c_void, QueryGid>(missing(sym("ibv_query_gid"))?)
            },
            ibv_alloc_pd: unsafe {
                std::mem::transmute::<*mut c_void, AllocPd>(missing(sym("ibv_alloc_pd"))?)
            },
            ibv_dealloc_pd: unsafe {
                std::mem::transmute::<*mut c_void, DeallocPd>(missing(sym("ibv_dealloc_pd"))?)
            },
            ibv_reg_mr: unsafe {
                std::mem::transmute::<*mut c_void, RegMr>(missing(sym("ibv_reg_mr"))?)
            },
            ibv_dereg_mr: unsafe {
                std::mem::transmute::<*mut c_void, DeregMr>(missing(sym("ibv_dereg_mr"))?)
            },
            ibv_create_cq: unsafe {
                std::mem::transmute::<*mut c_void, CreateCq>(missing(sym("ibv_create_cq"))?)
            },
            ibv_destroy_cq: unsafe {
                std::mem::transmute::<*mut c_void, DestroyCq>(missing(sym("ibv_destroy_cq"))?)
            },
            ibv_create_qp: unsafe {
                std::mem::transmute::<*mut c_void, CreateQp>(missing(sym("ibv_create_qp"))?)
            },
            ibv_modify_qp: unsafe {
                std::mem::transmute::<*mut c_void, ModifyQp>(missing(sym("ibv_modify_qp"))?)
            },
            ibv_destroy_qp: unsafe {
                std::mem::transmute::<*mut c_void, DestroyQp>(missing(sym("ibv_destroy_qp"))?)
            },
            ibv_wc_status_str: unsafe {
                std::mem::transmute::<*mut c_void, WcStatusStr>(missing(sym("ibv_wc_status_str"))?)
            },
        },
        gid_ex: sym("_ibv_query_gid_ex")
            .map(|p| unsafe { std::mem::transmute::<*mut c_void, GidEx>(p) }),
        in_order: sym("ibv_query_qp_data_in_order")
            .map(|p| unsafe { std::mem::transmute::<*mut c_void, InOrder>(p) }),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bond_device_lists_accept_n_distinct_devices_and_reject_malformed_or_oversized_lists() {
        // upstream verbs.zig:152's test
        let parts = device_parts("rdma_en4+rdma_en3+rdma_en2+rdma_en13").unwrap();
        assert_eq!(parts.len(), 4);
        for bad in ["", "a+", "+a", "a++b", "a+a", "a+ b", "a+b+c+d+e+f+g+h+i"] {
            assert_eq!(device_parts(bad), Err(VerbsError::BadDeviceList));
        }
    }

    #[test]
    fn a_data_device_gid_scan_skips_zero_entries_and_prefers_link_local_over_an_ip_meeting_address()
    {
        // upstream verbs.zig:161's test — the probe answers only the
        // port and GID queries (upstream's `undefined` Verbs becomes
        // the port's probed constructor; the stubs keep every field
        // initialized)
        unsafe extern "C" fn stub() -> c_int {
            panic!("the probe does not call this")
        }
        unsafe extern "C" fn probe_port(
            _: Ctx,
            _: u8,
            p: *mut abi::PortAttr,
        ) -> c_int {
            unsafe {
                *p = std::mem::zeroed();
                (*p).gid_tbl_len = 3;
            }
            0
        }
        unsafe extern "C" fn probe_gid(_: Ctx, _: u8, index: c_int, g: *mut abi::Gid) -> c_int {
            unsafe {
                *g = abi::Gid::zeroed();
                if index == 1 {
                    (*g).raw[10] = 255;
                    (*g).raw[11] = 255;
                    (*g).raw[15] = 2;
                }
                if index == 2 {
                    (*g).raw[0] = 0xfe;
                    (*g).raw[1] = 0x80;
                    (*g).raw[15] = 3;
                }
            }
            0
        }
        unsafe extern "C" fn probe_zero(_: Ctx, _: u8, _: c_int, g: *mut abi::Gid) -> c_int {
            unsafe { *g = abi::Gid::zeroed() };
            0
        }
        let mut api = unsafe {
            Api {
                ibv_get_device_list: std::mem::transmute::<*const (), GetDeviceList>(stub as *const ()),
                ibv_free_device_list: std::mem::transmute::<*const (), FreeDeviceList>(stub as *const ()),
                ibv_get_device_name: std::mem::transmute::<*const (), GetDeviceName>(stub as *const ()),
                ibv_open_device: std::mem::transmute::<*const (), OpenDevice>(stub as *const ()),
                ibv_close_device: std::mem::transmute::<*const (), CloseDevice>(stub as *const ()),
                ibv_query_device: std::mem::transmute::<*const (), QueryDevice>(stub as *const ()),
                ibv_query_port: std::mem::transmute::<*const (), QueryPort>(probe_port as *const ()),
                ibv_query_gid: std::mem::transmute::<*const (), QueryGid>(probe_gid as *const ()),
                ibv_alloc_pd: std::mem::transmute::<*const (), AllocPd>(stub as *const ()),
                ibv_dealloc_pd: std::mem::transmute::<*const (), DeallocPd>(stub as *const ()),
                ibv_reg_mr: std::mem::transmute::<*const (), RegMr>(stub as *const ()),
                ibv_dereg_mr: std::mem::transmute::<*const (), DeregMr>(stub as *const ()),
                ibv_create_cq: std::mem::transmute::<*const (), CreateCq>(stub as *const ()),
                ibv_destroy_cq: std::mem::transmute::<*const (), DestroyCq>(stub as *const ()),
                ibv_create_qp: std::mem::transmute::<*const (), CreateQp>(stub as *const ()),
                ibv_modify_qp: std::mem::transmute::<*const (), ModifyQp>(stub as *const ()),
                ibv_destroy_qp: std::mem::transmute::<*const (), DestroyQp>(stub as *const ()),
                ibv_wc_status_str: std::mem::transmute::<*const (), WcStatusStr>(stub as *const ()),
            }
        };
        let v = Verbs::probe(api);
        let selected = unsafe { v.usable_gid(4096 as Ctx, 1).unwrap() };
        assert_eq!(selected.0, 2);
        assert_eq!(unsafe { selected.1.raw[0] }, 0xfe);
        drop(v);
        api.ibv_query_gid = unsafe { std::mem::transmute::<*const (), QueryGid>(probe_zero as *const ()) };
        let v = Verbs::probe(api);
        assert!(matches!(
            unsafe { v.usable_gid(4096 as Ctx, 1) },
            Err(VerbsError::NoUsableGid)
        ));
    }

    #[test]
    fn verbs_smoke_open_the_device_list_and_close_it() {
        // upstream verbs.zig:197's test, gated on TF_FABRIC_VERBS=1
        let Ok(flag) = std::env::var("TF_FABRIC_VERBS") else {
            return;
        };
        if flag != "1" {
            return;
        }
        let Ok(v) = Verbs::open(None) else {
            eprintln!("verbs: {DEFAULT_PATH} unavailable");
            return;
        };
        match v.device_names() {
            Ok(names) => eprintln!("verbs: {} devices from {DEFAULT_PATH}\n{names:?}", names.len()),
            Err(e) => eprintln!("verbs: the device list refused: {e:?}"),
        }
    }
}
