//! The CUDA driver's peer queries for P2P diagnostics: visible devices, bus
//! ids, peer access and P2P attributes.
//!
//! Port of `zig/src/cuda/p2p_cuda.zig` (114 lines): the API table and
//! survey. Opening the driver table from libcuda stays with the recorded
//! device walks.

use crate::p2p_nvml::{self, Text};
use std::ffi::c_int;

/// CU_DEVICE_P2P_ATTRIBUTE_* (cuda.h).
///
/// Upstream: `p2p_cuda.zig:10-12`.
pub const ATTR_PERFORMANCE_RANK: c_int = 1;
pub const ATTR_ACCESS_SUPPORTED: c_int = 2;
pub const ATTR_NATIVE_ATOMIC_SUPPORTED: c_int = 3;

pub type R = c_int;

/// Looked up apart from `abi.Api`, so a driver without one of these still
/// opens for inference.
///
/// Upstream: `p2p_cuda.zig:15  pub const Api`.
#[allow(non_snake_case, clippy::type_complexity)]
pub struct Api {
    pub cuDriverGetVersion: unsafe extern "C" fn(*mut c_int) -> R,
    pub cuCtxGetDevice: unsafe extern "C" fn(*mut c_int) -> R,
    pub cuDeviceGetCount: unsafe extern "C" fn(*mut c_int) -> R,
    pub cuDeviceGet: unsafe extern "C" fn(*mut c_int, c_int) -> R,
    pub cuDeviceGetName: unsafe extern "C" fn(*mut u8, c_int, c_int) -> R,
    pub cuDeviceGetPCIBusId: unsafe extern "C" fn(*mut u8, c_int, c_int) -> R,
    pub cuDeviceCanAccessPeer: unsafe extern "C" fn(*mut c_int, c_int, c_int) -> R,
    pub cuDeviceGetP2PAttribute: unsafe extern "C" fn(*mut c_int, c_int, c_int, c_int) -> R,
}

/// Upstream: `p2p_cuda.zig:30  pub const max_devices`.
pub const MAX_DEVICES: usize = 16;

/// A device this process sees; the peer fields are from this rank's device
/// to it (None: not asked or failed).
///
/// Upstream: `p2p_cuda.zig:33  pub const Dev`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Dev {
    pub ordinal: u32,
    pub handle: c_int,
    pub name: Text<96>,
    pub bus: Text<32>,
    pub key: Option<u64>,
    pub can_access: Option<c_int>,
    pub access_supported: Option<c_int>,
    pub atomics: Option<c_int>,
    pub performance_rank: Option<c_int>,
}

/// The driver's CUDA version, the visible devices and which one is current
/// on this thread.
///
/// Upstream: `p2p_cuda.zig:48  pub const Survey`.
#[derive(Clone, Debug, Default)]
pub struct Survey {
    pub driver_api: Option<c_int>,
    pub devs: Vec<Dev>,
    pub mine: Option<usize>,
}

impl Survey {
    /// Upstream: `p2p_cuda.zig:55  pub fn list`.
    pub fn list(&self) -> &[Dev] {
        &self.devs
    }

    /// Upstream: `p2p_cuda.zig:59  pub fn current`.
    pub fn current(&self) -> Option<&Dev> {
        self.mine.and_then(|m| self.devs.get(m))
    }

    /// The visible device on the bus `key` names, if this process sees it.
    ///
    /// Upstream: `p2p_cuda.zig:63  pub fn onBus`.
    pub fn on_bus(&self, key: Option<u64>) -> Option<&Dev> {
        let k = key?;
        self.devs.iter().find(|d| d.key == Some(k))
    }
}

/// Visible devices and, with more than one, peer access from the current
/// context's device to each other.
///
/// Upstream: `p2p_cuda.zig:71  pub fn survey`.
pub fn survey(api: &Api, out: &mut Survey) {
    *out = Survey::default();
    let mut v: c_int = 0;
    // SAFETY: the caller's CUDA driver table; version out-pointer.
    if unsafe { (api.cuDriverGetVersion)(&mut v) } == 0 {
        out.driver_api = Some(v);
    }
    let mut current: c_int = -1;
    // SAFETY: current-context device out-pointer.
    if unsafe { (api.cuCtxGetDevice)(&mut current) } != 0 {
        current = -1;
    }
    let mut n: c_int = 0;
    // SAFETY: count out-pointer.
    if unsafe { (api.cuDeviceGetCount)(&mut n) } != 0 {
        return;
    }
    let count = n.max(0) as usize;
    for i in 0..count.min(MAX_DEVICES) {
        let mut d = Dev {
            ordinal: i as u32,
            ..Dev::default()
        };
        // SAFETY: device handle for ordinal i.
        if unsafe { (api.cuDeviceGet)(&mut d.handle, i as c_int) } != 0 {
            continue;
        }
        let mut name = [0u8; 96];
        // SAFETY: device handle and name buffer.
        if unsafe { (api.cuDeviceGetName)(name.as_mut_ptr(), name.len() as c_int, d.handle) }
            == 0
        {
            d.name = Text::of_c(&name);
        }
        let mut bus = [0u8; 32];
        // SAFETY: device handle and bus-id buffer.
        if unsafe {
            (api.cuDeviceGetPCIBusId)(bus.as_mut_ptr(), bus.len() as c_int, d.handle)
        } == 0
        {
            d.bus = Text::of_c(&bus);
            d.key = p2p_nvml::bus_key(d.bus.slice());
        }
        if d.handle == current {
            out.mine = Some(out.devs.len());
        }
        out.devs.push(d);
    }
    let Some(m) = out.mine else {
        return;
    };
    let me = out.devs[m].handle;
    for i in 0..out.devs.len() {
        if i == m {
            continue;
        }
        let mut x: c_int = 0;
        // SAFETY: peer query between this rank's handle and device i.
        unsafe {
            if (api.cuDeviceCanAccessPeer)(&mut x, me, out.devs[i].handle) == 0 {
                out.devs[i].can_access = Some(x);
            }
            if (api.cuDeviceGetP2PAttribute)(&mut x, ATTR_ACCESS_SUPPORTED, me, out.devs[i].handle)
                == 0
            {
                out.devs[i].access_supported = Some(x);
            }
            if (api.cuDeviceGetP2PAttribute)(
                &mut x,
                ATTR_NATIVE_ATOMIC_SUPPORTED,
                me,
                out.devs[i].handle,
            ) == 0
            {
                out.devs[i].atomics = Some(x);
            }
            if (api.cuDeviceGetP2PAttribute)(&mut x, ATTR_PERFORMANCE_RANK, me, out.devs[i].handle)
                == 0
            {
                out.devs[i].performance_rank = Some(x);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: current/on_bus selection keeps device indices and bus
    /// keys, and the API table's attribute constants are cuda.h's.
    #[test]
    fn port_added_survey_helpers_pick_current_and_bus_keyed_device() {
        let s = Survey {
            driver_api: Some(13000),
            devs: vec![
                Dev {
                    ordinal: 0,
                    handle: 0,
                    key: p2p_nvml::bus_key(b"0000:01:00.0"),
                    can_access: Some(1),
                    ..Dev::default()
                },
                Dev {
                    ordinal: 1,
                    handle: 1,
                    key: p2p_nvml::bus_key(b"0000:C1:00.0"),
                    ..Dev::default()
                },
            ],
            mine: Some(0),
        };
        assert_eq!(s.list().len(), 2);
        assert_eq!(s.current().map(|d| d.ordinal), Some(0));
        assert_eq!(s.on_bus(s.devs[1].key).map(|d| d.ordinal), Some(1));
        assert!(s.on_bus(Some(0xdead)).is_none());
        assert_eq!(
            (
                ATTR_PERFORMANCE_RANK,
                ATTR_ACCESS_SUPPORTED,
                ATTR_NATIVE_ATOMIC_SUPPORTED
            ),
            (1, 2, 3)
        );
    }
}
