//! Level Zero's host-visible types, constants and checked results.
//!
//! Port of `zig/src/xpu/ze.zig` (559 lines). The dynamic loader and `Gpu`'s
//! device/context creation/launch walks are hardware-only FFI (the XPU
//! backend has no Rust runtime yet); the descriptor layouts, error names,
//! `check`, and the safe `release_peer` teardown order are ported with the
//! upstream test.

use core::ffi::c_void;

/// An opaque Level Zero handle (`null` is the null handle).
///
/// Upstream: `ze.zig:4  pub const H = ?*anyopaque`.
pub type H = *mut c_void;

/// Upstream: `ze.zig:5  pub const Error`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    LoaderUnavailable,
    MissingSymbol,
    ZeFailed,
    NoDevice,
    OutOfMemory,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for Error {}

/// The entries `release_peer` calls; upstream `Api` has every entry the
/// backend uses (see the JSON structs below for the rest of the ABI).
///
/// Upstream: `ze.zig:7  pub const Api`.
#[derive(Clone, Copy, Default)]
pub struct Api {
    pub ze_command_list_host_synchronize:
        Option<unsafe extern "C" fn(H, u64) -> u32>,
    pub ze_event_destroy: Option<unsafe extern "C" fn(H) -> u32>,
    pub ze_event_pool_destroy: Option<unsafe extern "C" fn(H) -> u32>,
    pub ze_kernel_destroy: Option<unsafe extern "C" fn(H) -> u32>,
    pub ze_module_destroy: Option<unsafe extern "C" fn(H) -> u32>,
    pub ze_command_list_destroy: Option<unsafe extern "C" fn(H) -> u32>,
    pub ze_mem_free: Option<unsafe extern "C" fn(H, H) -> u32>,
    pub ze_context_destroy: Option<unsafe extern "C" fn(H) -> u32>,
}

/// The core memory table, Gpu.memory's fallback where Sysman cannot run.
///
/// Upstream: `ze.zig:52  pub const MemApi`.
#[derive(Clone, Copy, Default)]
pub struct MemApi {
    pub ze_device_get_memory_properties:
        Option<unsafe extern "C" fn(H, *mut u32, *mut DeviceMemoryProperties) -> u32>,
}

/// `ze_device_memory_properties_t`.
///
/// Upstream: `ze.zig:56  pub const DeviceMemoryProperties`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DeviceMemoryProperties {
    pub stype: u32,
    pub p_next: *mut c_void,
    pub flags: u32,
    pub max_clock_rate: u32,
    pub max_bus_width: u32,
    pub total_size: u64,
    pub name: [u8; 256],
}

impl Default for DeviceMemoryProperties {
    fn default() -> Self {
        DeviceMemoryProperties {
            stype: 0x5, // ZE_STRUCTURE_TYPE_DEVICE_MEMORY_PROPERTIES
            p_next: std::ptr::null_mut(),
            flags: 0,
            max_clock_rate: 0,
            max_bus_width: 0,
            total_size: 0,
            name: [0; 256],
        }
    }
}

/// Sysman needs DRM: under WSL2 (/dev/dxg, no /dev/dri) NEO 23.43's
/// `zesInit` faults in libze_intel_gpu (C2 receipt).
///
/// Upstream: `ze.zig:67  fn sysmanUsable`.
pub fn sysman_usable() -> bool {
    std::path::Path::new("/dev/dri").exists() || !std::path::Path::new("/dev/dxg").exists()
}

/// Sysman, for the free memory of the device's own memory modules.
///
/// Upstream: `ze.zig:72  pub const SysApi`.
#[derive(Clone, Copy, Default)]
pub struct SysApi {
    pub zes_init: Option<unsafe extern "C" fn(u32) -> u32>,
    pub zes_driver_get: Option<unsafe extern "C" fn(*mut u32, *mut H) -> u32>,
    pub zes_device_get: Option<unsafe extern "C" fn(H, *mut u32, *mut H) -> u32>,
    pub zes_device_get_properties:
        Option<unsafe extern "C" fn(H, *mut SysDeviceProperties) -> u32>,
    pub zes_device_enum_memory_modules:
        Option<unsafe extern "C" fn(H, *mut u32, *mut H) -> u32>,
    pub zes_memory_get_properties: Option<unsafe extern "C" fn(H, *mut MemProperties) -> u32>,
    pub zes_memory_get_state: Option<unsafe extern "C" fn(H, *mut MemState) -> u32>,
}

/// `zes_device_properties_t`: the core properties, then strings this backend
/// does not read.
///
/// Upstream: `ze.zig:82  pub const SysDeviceProperties`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SysDeviceProperties {
    pub stype: u32,
    pub p_next: *mut c_void,
    pub core: DeviceProperties,
    pub num_subdevices: u32,
    pub strings: [[u8; 64]; 6],
}

impl Default for SysDeviceProperties {
    fn default() -> Self {
        SysDeviceProperties {
            stype: 0x1,
            p_next: std::ptr::null_mut(),
            core: DeviceProperties {
                stype: 0x3,
                ..Default::default()
            },
            num_subdevices: 0,
            strings: [[0; 64]; 6],
        }
    }
}

/// Upstream: `ze.zig:89  pub const MemProperties`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct MemProperties {
    pub stype: u32,
    pub p_next: *mut c_void,
    pub kind: u32,
    pub on_subdevice: u8,
    pub subdevice_id: u32,
    pub location: u32,
    pub physical_size: u64,
    pub bus_width: i32,
    pub channels: i32,
}

/// Upstream: `ze.zig:100  pub const MemState`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MemState {
    pub stype: u32,
    pub p_next: *const c_void,
    pub health: u32,
    pub free: u64,
    pub size: u64,
}

impl Default for MemState {
    fn default() -> Self {
        MemState {
            stype: 0x1e,
            p_next: std::ptr::null(),
            health: 0,
            free: 0,
            size: 0,
        }
    }
}

/// `ZE_extension_record_replay_graph`: capture an immediate list into a
/// graph, then replay it.
///
/// Upstream: `ze.zig:109  pub const GraphApi`.
#[derive(Clone, Copy, Default)]
pub struct GraphApi {
    pub ze_command_list_begin_graph_capture_ext:
        Option<unsafe extern "C" fn(H, *const c_void) -> u32>,
    pub ze_command_list_end_graph_capture_ext:
        Option<unsafe extern "C" fn(H, *const c_void, *mut H) -> u32>,
    pub ze_graph_instantiate_ext: Option<unsafe extern "C" fn(H, *const c_void, *mut H) -> u32>,
    pub ze_command_list_append_graph_ext:
        Option<unsafe extern "C" fn(H, H, *const c_void, H, u32, *mut H) -> u32>,
}

/// Upstream: `ze.zig:116  pub const DeviceProperties`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DeviceProperties {
    pub stype: u32,
    pub p_next: *mut c_void,
    pub kind: u32,
    pub vendor_id: u32,
    pub device_id: u32,
    pub flags: u32,
    pub subdevice_id: u32,
    pub core_clock_rate: u32,
    pub max_mem_alloc_size: u64,
    pub max_hardware_contexts: u32,
    pub max_command_queue_priority: u32,
    pub num_threads_per_eu: u32,
    pub physical_eu_simd_width: u32,
    pub num_eus_per_subslice: u32,
    pub num_subslices_per_slice: u32,
    pub num_slices: u32,
    pub timer_resolution: u64,
    pub timestamp_valid_bits: u32,
    pub kernel_timestamp_valid_bits: u32,
    pub uuid: [u8; 16],
    pub name: [u8; 256],
}

impl Default for DeviceProperties {
    fn default() -> Self {
        DeviceProperties {
            stype: 0x0002_0006, // ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2
            p_next: std::ptr::null_mut(),
            kind: 0,
            vendor_id: 0,
            device_id: 0,
            flags: 0,
            subdevice_id: 0,
            core_clock_rate: 0,
            max_mem_alloc_size: 0,
            max_hardware_contexts: 0,
            max_command_queue_priority: 0,
            num_threads_per_eu: 0,
            physical_eu_simd_width: 0,
            num_eus_per_subslice: 0,
            num_subslices_per_slice: 0,
            num_slices: 0,
            timer_resolution: 0,
            timestamp_valid_bits: 0,
            kernel_timestamp_valid_bits: 0,
            uuid: [0; 16],
            name: [0; 256],
        }
    }
}

/// Upstream: `ze.zig:139  pub const ContextDesc`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ContextDesc {
    pub stype: u32,
    pub p_next: *const c_void,
    pub flags: u32,
}

impl Default for ContextDesc {
    fn default() -> Self {
        ContextDesc {
            stype: 0xd,
            p_next: std::ptr::null(),
            flags: 0,
        }
    }
}

/// Upstream: `ze.zig:140  pub const QueueDesc`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct QueueDesc {
    pub stype: u32,
    pub p_next: *const c_void,
    pub ordinal: u32,
    pub index: u32,
    pub flags: u32,
    pub mode: u32,
    pub priority: u32,
}

impl Default for QueueDesc {
    fn default() -> Self {
        QueueDesc {
            stype: 0xe,
            p_next: std::ptr::null(),
            ordinal: 0,
            index: 0,
            flags: 0,
            mode: 0,
            priority: 0,
        }
    }
}

/// Upstream: `ze.zig:149  pub const queue_in_order`.
pub const QUEUE_IN_ORDER: u32 = 1 << 1;

/// Upstream: `ze.zig:150  pub const ListDesc`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ListDesc {
    pub stype: u32,
    pub p_next: *const c_void,
    pub ordinal: u32,
    pub flags: u32,
}

impl Default for ListDesc {
    fn default() -> Self {
        ListDesc {
            stype: 0xf,
            p_next: std::ptr::null(),
            ordinal: 0,
            flags: 0,
        }
    }
}

/// Upstream: `ze.zig:151  pub const list_in_order`.
pub const LIST_IN_ORDER: u32 = 1 << 3;

/// Upstream: `ze.zig:152  pub const DeviceAllocDesc`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DeviceAllocDesc {
    pub stype: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub ordinal: u32,
}

impl Default for DeviceAllocDesc {
    fn default() -> Self {
        DeviceAllocDesc {
            stype: 0x15,
            p_next: std::ptr::null(),
            flags: 0,
            ordinal: 0,
        }
    }
}

/// Upstream: `ze.zig:153  pub const HostAllocDesc`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct HostAllocDesc {
    pub stype: u32,
    pub p_next: *const c_void,
    pub flags: u32,
}

impl Default for HostAllocDesc {
    fn default() -> Self {
        HostAllocDesc {
            stype: 0x16,
            p_next: std::ptr::null(),
            flags: 0,
        }
    }
}

/// Upstream: `ze.zig:154  pub const ModuleDesc`.
#[repr(C)]
pub struct ModuleDesc<'a> {
    pub stype: u32,
    pub p_next: *const c_void,
    pub format: u32,
    pub input_size: usize,
    pub input_module: *const u8,
    pub build_flags: Option<&'a [u8]>,
    pub constants: *const c_void,
}

/// Upstream: `ze.zig:163  pub const KernelDesc`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct KernelDesc {
    pub stype: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub kernel_name: *const i8,
}

impl Default for KernelDesc {
    fn default() -> Self {
        KernelDesc {
            stype: 0x1d,
            p_next: std::ptr::null(),
            flags: 0,
            kernel_name: std::ptr::null(),
        }
    }
}

/// Upstream: `ze.zig:164  pub const KernelProperties`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct KernelProperties {
    pub stype: u32,
    pub p_next: *mut c_void,
    pub num_kernel_args: u32,
    pub required_group_size: [u32; 3],
    pub required_num_sub_groups: u32,
    pub required_subgroup_size: u32,
    pub max_subgroup_size: u32,
    pub max_num_subgroups: u32,
    pub local_mem_size: u32,
    pub private_mem_size: u32,
    pub spill_mem_size: u32,
    pub uuid: [u8; 32],
}

impl Default for KernelProperties {
    fn default() -> Self {
        KernelProperties {
            stype: 0x1e,
            p_next: std::ptr::null_mut(),
            num_kernel_args: 0,
            required_group_size: [0; 3],
            required_num_sub_groups: 0,
            required_subgroup_size: 0,
            max_subgroup_size: 0,
            max_num_subgroups: 0,
            local_mem_size: 0,
            private_mem_size: 0,
            spill_mem_size: 0,
            uuid: [0; 32],
        }
    }
}

/// Upstream: `ze.zig:178  pub const GroupCount`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GroupCount {
    pub x: u32,
    pub y: u32,
    pub z: u32,
}

impl GroupCount {
    pub const fn new(x: u32, y: u32, z: u32) -> GroupCount {
        GroupCount { x, y, z }
    }
}

/// Upstream: `ze.zig:179  pub const EventPoolDesc`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct EventPoolDesc {
    pub stype: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub count: u32,
}

/// Upstream: `ze.zig:180  pub const pool_host_visible`.
pub const POOL_HOST_VISIBLE: u32 = 1 << 0;
/// Upstream: `ze.zig:181  pub const pool_kernel_timestamp`.
pub const POOL_KERNEL_TIMESTAMP: u32 = 1 << 2;

/// Upstream: `ze.zig:182  pub const EventDesc`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct EventDesc {
    pub stype: u32,
    pub p_next: *const c_void,
    pub index: u32,
    pub signal: u32,
    pub wait: u32,
}

impl Default for EventDesc {
    fn default() -> Self {
        EventDesc {
            stype: 0x11,
            p_next: std::ptr::null(),
            index: 0,
            signal: 1 << 2,
            wait: 1 << 2,
        }
    }
}

/// Upstream: `ze.zig:183  pub const KernelTimestampResult`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct KernelTimestampResult {
    pub global_start: u64,
    pub global_end: u64,
    pub context_start: u64,
    pub context_end: u64,
}

/// Upstream: `ze.zig:185  pub fn check`.
pub fn check(r: u32) -> Result<(), Error> {
    if r != 0 {
        if !cfg!(test) {
            eprintln!("Level Zero : 0x{r:x}");
        }
        return Err(Error::ZeFailed);
    }
    Ok(())
}

/// Everything a `Gpu` created (upstream's `Gpu.Owned`), as safe owned lists.
///
/// Upstream: `ze.zig:217  const Owned`.
#[derive(Default)]
pub struct Owned {
    pub mems: Vec<H>,
    pub kernels: Vec<H>,
    pub modules: Vec<H>,
    pub lists: Vec<H>,
    pub events: Vec<H>,
    pub pools: Vec<H>,
}

/// Drains every list first, then destroys resources; returns false with
/// nothing destroyed when a list does not drain (it may still run).
///
/// Upstream: `ze.zig:335  fn releasePeer`.
pub fn release_peer(api: &Api, context: H, o: &mut Owned, destroy_ctx: bool) -> bool {
    if let Some(sync) = api.ze_command_list_host_synchronize {
        for &l in &o.lists {
            // SAFETY: the handle belongs to this runtime's command list; the
            // entry point is the driver's own synchronize call.
            if unsafe { sync(l, u64::MAX) } != 0 {
                if !cfg!(test) {
                    eprintln!(
                        "XPU: a command list did not drain at close; its memory and context stay until the process ends"
                    );
                }
                return false;
            }
        }
    }
    if let Some(f) = api.ze_event_destroy {
        for &e in &o.events {
            // SAFETY: handles were created by this runtime and are destroyed once.
            unsafe { f(e) };
        }
    }
    if let Some(f) = api.ze_event_pool_destroy {
        for &p in &o.pools {
            // SAFETY: handles were created by this runtime and are destroyed once.
            unsafe { f(p) };
        }
    }
    if let Some(f) = api.ze_kernel_destroy {
        for &k in &o.kernels {
            // SAFETY: handles were created by this runtime and are destroyed once.
            unsafe { f(k) };
        }
    }
    if let Some(f) = api.ze_module_destroy {
        for &m in &o.modules {
            // SAFETY: handles were created by this runtime and are destroyed once.
            unsafe { f(m) };
        }
    }
    if let Some(f) = api.ze_command_list_destroy {
        for &l in &o.lists {
            // SAFETY: handles were created by this runtime and are destroyed once.
            unsafe { f(l) };
        }
    }
    if let Some(f) = api.ze_mem_free {
        for &p in &o.mems {
            // SAFETY: the allocation belongs to this context and is freed once.
            unsafe { f(context, p) };
        }
    }
    o.mems.clear();
    o.kernels.clear();
    o.modules.clear();
    o.lists.clear();
    o.events.clear();
    o.pools.clear();
    if destroy_ctx
        && let Some(f) = api.ze_context_destroy
    {
        // SAFETY: the context belongs to this runtime and is destroyed once.
        unsafe { f(context) };
    }
    true
}

/// Level Zero's loader file; `--confidential`'s loader policy does not list
/// it, so a confined process never opens it.
///
/// Upstream: `ze.zig:553  pub const loader`.
pub const LOADER: &str = "libze_loader.so.1";

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr::without_provenance_mut;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    static CALLS: Mutex<Vec<u8>> = Mutex::new(Vec::new());
    static STUCK: AtomicBool = AtomicBool::new(true);
    static COUNT: AtomicUsize = AtomicUsize::new(0);

    fn note(c: u8) {
        CALLS.lock().expect("calls").push(c);
    }

    unsafe extern "C" fn sync(_: H, _: u64) -> u32 {
        note(b's');
        u32::from(STUCK.load(Ordering::Relaxed))
    }

    unsafe extern "C" fn destroy(_: H) -> u32 {
        note(b'd');
        0
    }

    unsafe extern "C" fn free(_: H, _: H) -> u32 {
        note(b'f');
        0
    }

    /// Mirrors ze.zig:509: close drains every list before it destroys
    /// anything, and destroys nothing while one will not drain.
    #[test]
    fn close_drains_every_list_before_it_destroys_anything_and_destroys_nothing_while_one_will_not_drain()
    {
        CALLS.lock().expect("calls").clear();
        STUCK.store(true, Ordering::Relaxed);
        COUNT.store(0, Ordering::Relaxed);
        let api = Api {
            ze_command_list_host_synchronize: Some(sync),
            ze_event_destroy: Some(destroy),
            ze_event_pool_destroy: Some(destroy),
            ze_kernel_destroy: Some(destroy),
            ze_module_destroy: Some(destroy),
            ze_command_list_destroy: Some(destroy),
            ze_mem_free: Some(free),
            ze_context_destroy: Some(destroy),
        };
        let mut o = Owned {
            lists: vec![without_provenance_mut(0x10), without_provenance_mut(0x18)],
            kernels: vec![without_provenance_mut(0x20)],
            mems: vec![without_provenance_mut(0x30)],
            ..Default::default()
        };
        // a queued fill that never completes: the first list's wait fails, and
        // the kernel, the memory and the context stay
        assert!(!release_peer(&api, std::ptr::null_mut(), &mut o, true));
        assert_eq!(CALLS.lock().expect("calls").as_slice(), b"s");
        CALLS.lock().expect("calls").clear();
        STUCK.store(false, Ordering::Relaxed);
        assert!(release_peer(&api, std::ptr::null_mut(), &mut o, true));
        // both lists drained, then the kernel, both lists, the memory and the
        // context
        assert_eq!(CALLS.lock().expect("calls").as_slice(), b"ssdddfd");
    }

    /// Port-added: a nonzero Level Zero result maps to `ZeFailed` and zero to
    /// success.
    #[test]
    fn check_maps_zero_to_ok_and_nonzero_to_ze_failed() {
        assert_eq!(check(0), Ok(()));
        assert_eq!(check(0x7000_0002), Err(Error::ZeFailed));
    }
}
