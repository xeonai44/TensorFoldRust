//! MTLResidencySet (macOS 15+): keeps a fixed set of allocations (weights,
//! KV pages) resident for a queue.
//!
//! Port of `zig/src/metal/residency.zig` (38 lines). macOS-gated.

#![cfg(target_os = "macos")]

use objc::runtime::Object;
use objc::{msg_send, sel, sel_impl};

use crate::device::Buffer;

type Id = *mut Object;

/// The residency set (upstream residency.zig:6  ResidencySet; the retained
/// id drops with the struct).
pub struct ResidencySet {
    id: Id,
}

impl Clone for ResidencySet {
    fn clone(&self) -> ResidencySet {
        // Safety: a live set; one more retained reference, dropped by the
        // clone's Drop.
        let id: Id = unsafe { msg_send![self.id, retain] };
        ResidencySet { id }
    }
}

/// One GiB in bytes.
///
/// Upstream: `residency.zig:11  pub const GiB`.
pub const GIB: u64 = 1 << 30;

/// The share of RAM, in percent, a process's sets may wire: the rest stays
/// with macOS and other processes.
///
/// Upstream: `residency.zig:21  pub const share_percent`.
pub const SHARE_PERCENT: u64 = 70;

/// Kept back inside that share for buffers that grow with long prompts.
///
/// Upstream: `residency.zig:24  pub const margin` — `sys.memory_policy.margin`
/// (2 GiB; see `tensorfold-core`'s `memory_policy::MARGIN`).
pub const MARGIN: u64 = 2 << 30;

/// Total system memory, none when unreadable.
///
/// Upstream: `residency.zig:13  pub fn totalRam`.
pub fn total_ram() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        use std::ffi::{c_char, c_int, c_void};
        unsafe extern "C" {
            fn sysctlbyname(
                name: *const c_char,
                oldp: *mut c_void,
                oldlenp: *mut usize,
                newp: *mut c_void,
                newlen: usize,
            ) -> c_int;
        }
        let name = std::ffi::CString::new("hw.memsize").ok()?;
        let mut value: u64 = 0;
        let mut len = std::mem::size_of::<u64>();
        // SAFETY: `name` is a live NUL-terminated sysctl name and `value` is
        // writable for `len` bytes; the new-value arguments are null.
        let rc = unsafe {
            sysctlbyname(
                name.as_ptr(),
                (&mut value as *mut u64).cast::<c_void>(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        (rc == 0).then_some(value)
    }
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        for line in text.lines() {
            let rest = line.strip_prefix("MemTotal:")?;
            let mut words = rest.split_whitespace();
            let kib: u64 = words.next()?.parse().ok()?;
            if words.next()? != "kB" {
                return None;
            }
            return kib.checked_mul(1024);
        }
        None
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        None
    }
}

/// Bytes as GiB (upstream: `residency.zig:17  pub fn gibs`).
pub fn gibs(bytes: u64) -> f64 {
    bytes as f64 / GIB as f64
}

/// Whether a set holding `held` bytes may take `added` more, the margin
/// inside the share of `ram` (none: never).
///
/// Upstream: `residency.zig:27  pub fn fits`.
pub fn fits(held: u64, added: u64, ram: Option<u64>) -> bool {
    fits_under(held, added, ram, None)
}

/// As [`fits`], under a validated load limit when supplied; the margin stays
/// inside it and RAM must be known.
///
/// Upstream: `residency.zig:32  pub fn fitsUnder`.
pub fn fits_under(held: u64, added: u64, ram: Option<u64>, limit: Option<u64>) -> bool {
    let Some(total) = ram else {
        return false;
    };
    let cap = match limit {
        Some(n) => n.min(total),
        None => total / 100 * SHARE_PERCENT,
    };
    held <= cap
        && added <= cap - held
        && MARGIN <= cap - held - added
}

/// Why [`fits`] said no, logged for `name`: RAM that could not be read, or
/// the bytes past the share.
///
/// Upstream: `residency.zig:41  pub fn refused`.
pub fn refused(name: &str, held: u64, added: u64, ram: Option<u64>) {
    let Some(total) = ram else {
        eprintln!(
            "{name}: no residency set: this Mac's RAM could not be read, so its 70% load limit is unknown"
        );
        return;
    };
    if held == 0 {
        eprintln!(
            "{name}: no residency set: its {:.1} GiB and a {} GiB margin pass 70% of {:.0} GiB of RAM",
            gibs(added),
            MARGIN >> 30,
            gibs(total)
        );
    } else {
        eprintln!(
            "{name}: {:.1} GiB more would take its residency set past 70% of {:.0} GiB of RAM: it stays out",
            gibs(added),
            gibs(total)
        );
    }
}

/// [`fits`] on this Mac's RAM, read now; a refusal is logged for `name`.
///
/// Upstream: `residency.zig:57  pub fn within`.
pub fn within(name: &str, held: u64, added: u64) -> bool {
    within_under(name, held, added, None)
}

/// As [`within`], using the family's already validated load limit rather
/// than parsing its environment again.
///
/// Upstream: `residency.zig:62  pub fn withinUnder`.
pub fn within_under(name: &str, held: u64, added: u64, limit: Option<u64>) -> bool {
    let ram = total_ram();
    if fits_under(held, added, ram, limit) {
        return true;
    }
    refused_under(name, held, added, ram, limit);
    false
}

/// A refusal against the selected bound; the default keeps its existing
/// RAM-share diagnostic.
///
/// Upstream: `residency.zig:70  pub fn refusedUnder`.
pub fn refused_under(name: &str, held: u64, added: u64, ram: Option<u64>, limit: Option<u64>) {
    let Some(n) = limit else {
        refused(name, held, added, ram);
        return;
    };
    let Some(total) = ram else {
        refused(name, held, added, ram);
        return;
    };
    let cap = n.min(total);
    if held == 0 {
        eprintln!(
            "{name}: no residency set: its {:.1} GiB and a {} GiB margin pass the {:.1} GiB load limit",
            gibs(added),
            MARGIN >> 30,
            gibs(cap)
        );
    } else {
        eprintln!(
            "{name}: {:.1} GiB more would take its residency set past the {:.1} GiB load limit: it stays out",
            gibs(added),
            gibs(cap)
        );
    }
}

impl ResidencySet {
    pub(crate) fn from_id(id: Id) -> ResidencySet {
        ResidencySet { id }
    }

    pub(crate) fn id(&self) -> Id {
        self.id
    }

    pub fn add(&self, buffer: &Buffer) {
        // Safety: a live set and buffer.
        unsafe {
            let _: () = msg_send![self.id, addAllocation: buffer.id()];
        }
    }

    pub fn remove(&self, buffer: &Buffer) {
        // Safety: a live set and buffer.
        unsafe {
            let _: () = msg_send![self.id, removeAllocation: buffer.id()];
        }
    }

    /// Apply the adds and removes since the last commit (upstream
    /// residency.zig:17  commit).
    pub fn commit(&self) {
        // Safety: a live set.
        unsafe {
            let _: () = msg_send![self.id, commit];
        }
    }

    pub fn request_residency(&self) {
        // Safety: a live set.
        unsafe {
            let _: () = msg_send![self.id, requestResidency];
        }
    }

    pub fn allocated_size(&self) -> u64 {
        // Safety: a live set.
        unsafe { msg_send![self.id, allocatedSize] }
    }

    pub fn count(&self) -> usize {
        // Safety: a live set.
        unsafe { msg_send![self.id, allocationCount] }
    }
}

impl Drop for ResidencySet {
    fn drop(&mut self) {
        // Safety: one retained reference from the device's new set.
        unsafe {
            let _: () = msg_send![self.id, release];
        }
    }
}

/// Where buffers a model makes or frees after its set was built report, so
/// the set follows them.
///
/// Upstream: `residency.zig:78  pub const Follow`.
pub trait Follow {
    /// A buffer was made.
    fn join(&mut self, buffer: &Buffer);

    /// A buffer is freed.
    fn leave(&mut self, buffer: &Buffer);
}
