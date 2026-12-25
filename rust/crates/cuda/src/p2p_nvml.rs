//! NVML (libnvidia-ml.so.1) opened at run time: the host's GPUs, each pair's
//! P2P read/write status and PCIe path.
//!
//! Port of `zig/src/cuda/p2p_nvml.zig` (220 lines): the API table, survey
//! and pure name/bus helpers. Opening the library itself stays with the
//! recorded device walks.

use std::ffi::{c_int, c_uint};

/// Upstream: `p2p_nvml.zig:6  pub const Device`.
pub type Device = *mut core::ffi::c_void;
/// Upstream: `p2p_nvml.zig:7  const R`.
pub type R = c_int;

/// nvmlPciInfo_t: the legacy bus id, four ids, the subsystem id, then the
/// full bus id (NVML 11 and later).
///
/// Upstream: `p2p_nvml.zig:10  pub const PciInfo`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PciInfo {
    pub bus_id_legacy: [u8; 16],
    pub domain: c_uint,
    pub bus: c_uint,
    pub device: c_uint,
    pub pci_device_id: c_uint,
    pub pci_subsystem_id: c_uint,
    pub bus_id: [u8; 32],
}


/// NVML_P2P_CAPS_INDEX_READ and NVML_P2P_CAPS_INDEX_WRITE.
///
/// Upstream: `p2p_nvml.zig:22  pub const caps_read` / `caps_write`.
pub const CAPS_READ: c_int = 0;
pub const CAPS_WRITE: c_int = 1;

/// Each field is the exact exported symbol of libnvidia-ml.so.1.
///
/// Upstream: `p2p_nvml.zig:26  pub const Api`.
#[allow(non_snake_case, clippy::type_complexity)]
pub struct Api {
    pub nvmlInit_v2: unsafe extern "C" fn() -> R,
    pub nvmlShutdown: unsafe extern "C" fn() -> R,
    pub nvmlSystemGetDriverVersion: unsafe extern "C" fn(*mut u8, c_uint) -> R,
    pub nvmlDeviceGetCount_v2: unsafe extern "C" fn(*mut c_uint) -> R,
    pub nvmlDeviceGetHandleByIndex_v2: unsafe extern "C" fn(c_uint, *mut Device) -> R,
    pub nvmlDeviceGetName: unsafe extern "C" fn(Device, *mut u8, c_uint) -> R,
    pub nvmlDeviceGetPciInfo_v3: unsafe extern "C" fn(Device, *mut PciInfo) -> R,
    pub nvmlDeviceGetP2PStatus: unsafe extern "C" fn(Device, Device, c_int, *mut c_int) -> R,
    pub nvmlDeviceGetTopologyCommonAncestor:
        unsafe extern "C" fn(Device, Device, *mut c_int) -> R,
}

/// nvmlGpuP2PStatus_t by its NVML name.
///
/// Upstream: `p2p_nvml.zig:48  pub fn statusName`.
pub fn status_name(s: c_int) -> &'static str {
    match s {
        0 => "OK",
        1 => "CHIPSET_NOT_SUPPORTED",
        2 => "GPU_NOT_SUPPORTED",
        3 => "IOH_TOPOLOGY_NOT_SUPPORTED",
        4 => "DISABLED_BY_REGKEY",
        5 => "NOT_SUPPORTED",
        6 => "UNKNOWN",
        _ => "UNRECOGNIZED",
    }
}

/// nvmlGpuTopologyLevel_t by `nvidia-smi topo -m`'s names (INTERNAL: two
/// GPUs on one board).
///
/// Upstream: `p2p_nvml.zig:62  pub fn levelName`.
pub fn level_name(l: c_int) -> &'static str {
    match l {
        0 => "INTERNAL",
        10 => "PIX",
        20 => "PXB",
        30 => "PHB",
        40 => "NODE",
        50 => "SYS",
        _ => "UNRECOGNIZED",
    }
}

/// A short NUL-free string kept by value.
///
/// Upstream: `p2p_nvml.zig:78  pub fn Text`.
#[derive(Clone, Copy, Debug)]
pub struct Text<const N: usize> {
    buf: [u8; N],
    len: usize,
}

impl<const N: usize> Default for Text<N> {
    fn default() -> Text<N> {
        Text {
            buf: [0; N],
            len: 0,
        }
    }
}

impl<const N: usize> PartialEq for Text<N> {
    fn eq(&self, other: &Text<N>) -> bool {
        self.slice() == other.slice()
    }
}

impl<const N: usize> Eq for Text<N> {}

impl<const N: usize> Text<N> {
    /// Upstream: `p2p_nvml.zig:83  pub fn of`.
    pub fn of(s: &[u8]) -> Text<N> {
        let len = s.len().min(N);
        let mut buf = [0u8; N];
        buf[..len].copy_from_slice(&s[..len]);
        Text { buf, len }
    }

    /// The text up to its first NUL, trimmed of spaces.
    ///
    /// Upstream: `p2p_nvml.zig:90  pub fn ofC`.
    pub fn of_c(raw: &[u8]) -> Text<N> {
        let end = raw.iter().position(|b| *b == 0).unwrap_or(raw.len());
        let mut s = &raw[..end];
        while let Some(first) = s.first() {
            if *first == b' ' {
                s = &s[1..];
            } else {
                break;
            }
        }
        while let Some(last) = s.last() {
            if *last == b' ' {
                s = &s[..s.len() - 1];
            } else {
                break;
            }
        }
        Text::of(s)
    }

    /// Upstream: `p2p_nvml.zig:96  pub fn slice`.
    pub fn slice(&self) -> &[u8] {
        &self.buf[..self.len]
    }

    /// The text as UTF-8, lossy for diagnostics that only print it.
    pub fn as_str(&self) -> std::borrow::Cow<'_, str> {
        String::from_utf8_lossy(self.slice())
    }
}

/// A PCI bus id ("0000:01:00.0" from CUDA, "00000000:01:00.0" from NVML) as
/// one comparable number.
///
/// Upstream: `p2p_nvml.zig:105  pub fn busKey`.
pub fn bus_key(text: &[u8]) -> Option<u64> {
    let end = text.iter().position(|b| *b == 0).unwrap_or(text.len());
    let mut t = &text[..end];
    while let Some(first) = t.first() {
        if *first == b' ' {
            t = &t[1..];
        } else {
            break;
        }
    }
    while let Some(last) = t.last() {
        if *last == b' ' {
            t = &t[..t.len() - 1];
        } else {
            break;
        }
    }
    let text = std::str::from_utf8(t).ok()?;
    let colon2 = text.rfind(':')?;
    let colon1 = text[..colon2].rfind(':')?;
    let dot = text.rfind('.')?;
    if dot < colon2 {
        return None;
    }
    let domain = u32::from_str_radix(&text[..colon1], 16).ok()?;
    let bus = u8::from_str_radix(&text[colon1 + 1..colon2], 16).ok()?;
    let device = u8::from_str_radix(&text[colon2 + 1..dot], 16).ok()?;
    let function = u8::from_str_radix(&text[dot + 1..], 16).ok()?;
    Some(
        (u64::from(domain) << 32)
            | (u64::from(bus) << 16)
            | (u64::from(device) << 8)
            | u64::from(function),
    )
}

/// Upstream: `p2p_nvml.zig:123  pub const max_gpus`.
pub const MAX_GPUS: usize = 16;

/// One GPU NVML lists; `read`, `write` and `path` are against this rank's
/// GPU (None: not asked or the call failed).
///
/// Upstream: `p2p_nvml.zig:126  pub const Gpu`.
#[derive(Clone, Copy, Debug)]
pub struct Gpu {
    pub index: u32,
    pub handle: Device,
    pub name: Text<96>,
    pub bus: Text<32>,
    pub key: Option<u64>,
    pub read: Option<c_int>,
    pub write: Option<c_int>,
    pub path: Option<c_int>,
}

impl Default for Gpu {
    fn default() -> Gpu {
        Gpu {
            index: 0,
            handle: std::ptr::null_mut(),
            name: Text::default(),
            bus: Text::default(),
            key: None,
            read: None,
            write: None,
            path: None,
        }
    }
}

/// What NVML says about this host: the driver, every GPU, which is this
/// rank's, or why it said nothing.
///
/// Upstream: `p2p_nvml.zig:141  pub const Survey`.
#[derive(Clone, Debug)]
pub struct Survey {
    pub driver: Text<80>,
    pub gpus: Vec<Gpu>,
    pub mine: Option<usize>,
    pub pair_count: usize,
    /// The NVML call that failed (with its code), when the survey stopped
    /// early.
    pub failed: Option<&'static str>,
    pub code: c_int,
}

impl Default for Survey {
    fn default() -> Survey {
        Survey {
            driver: Text::default(),
            gpus: Vec::with_capacity(MAX_GPUS),
            mine: None,
            pair_count: 0,
            failed: None,
            code: 0,
        }
    }
}

impl Survey {
    /// Upstream: `p2p_nvml.zig:153  pub fn list`.
    pub fn list(&self) -> &[Gpu] {
        &self.gpus
    }

    fn fail(&mut self, what: &'static str, code: c_int) {
        self.failed = Some(what);
        self.code = code;
    }
}

/// One pair's statuses (read, write, path; None where NVML would not say),
/// GPUs by NVML index.
///
/// Upstream: `p2p_nvml.zig:194  pub const Pair`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Pair {
    pub a: u32,
    pub b: u32,
    pub read: Option<c_int>,
    pub write: Option<c_int>,
    pub path: Option<c_int>,
}

fn pair(api: &Api, a: Gpu, b: Gpu) -> Pair {
    let mut p = Pair {
        a: a.index,
        b: b.index,
        ..Pair::default()
    };
    let mut s: c_int = 0;
    // SAFETY: `api` is the caller's NVML table; each call passes the two
    // device handles and an out-pointer for one capability.
    unsafe {
        if (api.nvmlDeviceGetP2PStatus)(a.handle, b.handle, CAPS_READ, &mut s) == 0 {
            p.read = Some(s);
        }
        if (api.nvmlDeviceGetP2PStatus)(a.handle, b.handle, CAPS_WRITE, &mut s) == 0 {
            p.write = Some(s);
        }
        if (api.nvmlDeviceGetTopologyCommonAncestor)(a.handle, b.handle, &mut s) == 0 {
            p.path = Some(s);
        }
    }
    p
}

/// The host's GPUs (CUDA_VISIBLE_DEVICES does not narrow NVML) against
/// `mine`'s bus id; every pair into `all`.
///
/// Upstream: `p2p_nvml.zig:164  pub fn survey`.
pub fn survey(api: &Api, mine: Option<u64>, out: &mut Survey, all: &mut [Pair]) {
    *out = Survey::default();
    // SAFETY: the caller's NVML table initialized/shut down around the
    // survey calls.
    let init = unsafe { (api.nvmlInit_v2)() };
    if init != 0 {
        out.fail("nvmlInit_v2", init);
        return;
    }
    struct Shutdown<'a>(&'a Api);
    impl Drop for Shutdown<'_> {
        fn drop(&mut self) {
            // SAFETY: matching shutdown for the successful init above.
            unsafe {
                let _ = (self.0.nvmlShutdown)();
            }
        }
    }
    let _shutdown = Shutdown(api);
    let mut driver = [0u8; 80];
    // SAFETY: buffer and length match the NVML call.
    if unsafe { (api.nvmlSystemGetDriverVersion)(driver.as_mut_ptr(), driver.len() as c_uint) }
        == 0
    {
        out.driver = Text::of_c(&driver);
    }
    let mut n: c_uint = 0;
    // SAFETY: out-pointer for the count.
    let counted = unsafe { (api.nvmlDeviceGetCount_v2)(&mut n) };
    if counted != 0 {
        out.fail("nvmlDeviceGetCount_v2", counted);
        return;
    }
    for i in 0..n.min(MAX_GPUS as c_uint) {
        let mut g = Gpu {
            index: i,
            ..Gpu::default()
        };
        // SAFETY: device handle for index i.
        let got = unsafe { (api.nvmlDeviceGetHandleByIndex_v2)(i, &mut g.handle) };
        if got != 0 {
            out.fail("nvmlDeviceGetHandleByIndex_v2", got);
            return;
        }
        let mut name = [0u8; 96];
        // SAFETY: device handle and name buffer.
        if unsafe { (api.nvmlDeviceGetName)(g.handle, name.as_mut_ptr(), name.len() as c_uint) }
            == 0
        {
            g.name = Text::of_c(&name);
        }
        let mut pci = PciInfo::default();
        // SAFETY: device handle and PCI info out-struct.
        if unsafe { (api.nvmlDeviceGetPciInfo_v3)(g.handle, &mut pci) } == 0 {
            g.bus = Text::of_c(&pci.bus_id);
            g.key = bus_key(g.bus.slice());
        }
        if mine.is_some() && g.key == mine {
            out.mine = Some(out.gpus.len());
        }
        out.gpus.push(g);
    }
    if let Some(m) = out.mine {
        let me = out.gpus[m];
        for i in 0..out.gpus.len() {
            if i == m {
                continue;
            }
            let p = pair(api, me, out.gpus[i]);
            out.gpus[i].read = p.read;
            out.gpus[i].write = p.write;
            out.gpus[i].path = p.path;
        }
    }
    for i in 0..out.gpus.len() {
        for j in i + 1..out.gpus.len() {
            if out.pair_count == all.len() {
                return;
            }
            all[out.pair_count] = pair(api, out.gpus[i], out.gpus[j]);
            out.pair_count += 1;
        }
    }
}

const _: () = assert!(std::mem::size_of::<PciInfo>() == 68);
const _: () = assert!(std::mem::offset_of!(PciInfo, bus_id) == 36);

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors p2p_nvml.zig:207: nvmlPciInfo_t keeps NVML's layout: the full
    /// bus id after five ids.
    #[test]
    fn nvml_pci_info_t_keeps_nvmls_layout_the_full_bus_id_after_five_ids() {
        assert_eq!(std::mem::size_of::<PciInfo>(), 68);
        assert_eq!(std::mem::offset_of!(PciInfo, bus_id), 36);
    }

    /// Mirrors p2p_nvml.zig:213: bus ids from CUDA and NVML compare equal;
    /// malformed ids do not parse.
    #[test]
    fn bus_ids_from_cuda_and_nvml_compare_equal_malformed_ids_do_not_parse() {
        assert_eq!(
            bus_key(b"0000:01:00.0").expect("cuda"),
            bus_key(b"00000000:01:00.0").expect("nvml")
        );
        assert_ne!(
            bus_key(b"0000:C1:00.0").expect("c1"),
            bus_key(b"0000:01:00.0").expect("01")
        );
        assert_eq!(bus_key(b"01:00"), None);
        assert_eq!(bus_key(b""), None);
    }

    /// Port-added: status and topology names keep NVML's spellings and
    /// `Text` trims NUL/spaces.
    #[test]
    fn port_added_names_and_text_trimming() {
        assert_eq!(status_name(0), "OK");
        assert_eq!(status_name(4), "DISABLED_BY_REGKEY");
        assert_eq!(status_name(99), "UNRECOGNIZED");
        assert_eq!(level_name(30), "PHB");
        assert_eq!(level_name(99), "UNRECOGNIZED");
        assert_eq!(Text::<16>::of_c(b"  abc\0junk").as_str(), "abc");
        assert_eq!(Text::<8>::of(b"0123456789").slice(), b"01234567");
    }
}
