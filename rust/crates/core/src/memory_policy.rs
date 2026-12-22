//! The shared reserve inside a Metal residency or preflight bound.
//!
//! Port of `zig/src/platform/memory_policy.zig` (53 lines).

/// The reserve kept inside a bound: 2 GiB.
///
/// Upstream: `memory_policy.zig:3  pub const margin`.
pub const MARGIN: u64 = 2 << 30;

/// Free pages already include speculative pages; inactive pages add memory the
/// kernel can reclaim.
///
/// Upstream: `memory_policy.zig:13  pub fn availableBytes`.
#[must_use]
pub fn available_bytes(free_pages: usize, inactive_pages: usize, page_size: usize) -> Option<usize> {
    if page_size == 0 {
        return None;
    }
    free_pages.checked_add(inactive_pages)?.checked_mul(page_size)
}

/// macOS free plus reclaimable inactive memory, in bytes; None where the
/// kernel gives no reading.
///
/// Upstream: `memory_policy.zig:20  pub fn available`.
#[must_use]
pub fn available() -> Option<usize> {
    #[cfg(target_os = "macos")]
    {
        macos::available()
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

/// The kernel's memory pressure level (1 normal, 2 warning, 4 critical); None
/// where the OS gives none.
///
/// Upstream: `memory_policy.zig:32  pub fn pressure`.
#[must_use]
pub fn pressure() -> Option<u32> {
    #[cfg(target_os = "linux")]
    {
        crate::memory_pressure_linux::pressure()
    }
    #[cfg(target_os = "macos")]
    {
        macos::pressure()
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        None
    }
}

/// The process physical footprint, including Metal buffers; None when the OS
/// has no reading.
///
/// Upstream: `memory_policy.zig:40  pub fn footprint`.
#[must_use]
pub fn footprint() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        macos::footprint()
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

/// Growth across one owned load; a failed reading stays unknown and a falling
/// footprint counts as no growth.
///
/// Upstream: `memory_policy.zig:49  pub fn growth`.
#[must_use]
pub fn growth(before: Option<u64>, after: Option<u64>) -> Option<u64> {
    let first = before?;
    let last = after?;
    if first == 0 || last == 0 {
        return None;
    }
    Some(last.saturating_sub(first))
}

#[cfg(target_os = "macos")]
mod macos {
    use std::ffi::c_int;

    unsafe extern "C" {
        fn mach_port_deallocate(task: libc::mach_port_t, name: libc::mach_port_t)
        -> libc::kern_return_t;
    }

    /// The host's free plus inactive pages as bytes.
    #[expect(
        deprecated,
        reason = "libc points at the mach2 crate, which the port does not depend on; upstream calls the same Mach functions"
    )]
    pub fn available() -> Option<usize> {
        // Safety: the Mach calls only read the host's VM statistics; the host
        // port is deallocated right after.
        unsafe {
            let host = libc::mach_host_self();
            let mut info: libc::vm_statistics64 = std::mem::zeroed();
            let mut count: libc::mach_msg_type_number_t = libc::HOST_VM_INFO64_COUNT;
            let rc = libc::host_statistics64(
                host,
                libc::HOST_VM_INFO64,
                std::ptr::from_mut(&mut info).cast(),
                &mut count,
            );
            mach_port_deallocate(libc::mach_task_self(), host);
            if rc != 0 || (count as usize) < 3 {
                return None;
            }
            let page = libc::sysconf(libc::_SC_PAGESIZE);
            if page <= 0 {
                return None;
            }
            super::available_bytes(
                info.free_count as usize,
                info.inactive_count as usize,
                page as usize,
            )
        }
    }

    pub fn pressure() -> Option<u32> {
        let mut level: u32 = 0;
        let mut len = std::mem::size_of::<u32>();
        // Safety: the sysctl writes one u32 into `level`; the name is
        // NUL-terminated and the new value is absent.
        let rc = unsafe {
            libc::sysctlbyname(
                c"kern.memorystatus_vm_pressure_level".as_ptr(),
                std::ptr::from_mut(&mut level).cast(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        if rc != 0 || len != std::mem::size_of::<u32>() {
            return None;
        }
        Some(level)
    }

    pub fn footprint() -> Option<u64> {
        let mut info = [0u64; 43];
        // Safety: proc_pid_rusage fills the caller's buffer for this process.
        let rc = unsafe {
            libc::proc_pid_rusage(
                std::process::id() as c_int,
                libc::RUSAGE_INFO_V4,
                info.as_mut_ptr().cast(),
            )
        };
        if rc != 0 {
            return None;
        }
        Some(info[9])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The port adds this walk (upstream has none): the page arithmetic and
    /// the growth rule, with their overflow and unknown cases.
    #[test]
    fn the_page_arithmetic_and_growth_keep_their_edges() {
        assert_eq!(available_bytes(3, 2, 4096), Some(5 * 4096));
        assert_eq!(available_bytes(0, 0, 4096), Some(0));
        assert_eq!(available_bytes(1, 0, 0), None);
        assert_eq!(available_bytes(usize::MAX, 1, 1), None);
        assert_eq!(available_bytes(1, 1, usize::MAX), None);
        assert_eq!(growth(Some(10), Some(12)), Some(2));
        assert_eq!(growth(Some(12), Some(10)), Some(0));
        assert_eq!(growth(Some(0), Some(12)), None);
        assert_eq!(growth(None, Some(12)), None);
        assert_eq!(growth(Some(10), None), None);
    }

    /// The platform reads answer on a real macOS host (upstream has no walk;
    /// the values are the machine's, so only their presence is pinned).
    #[cfg(target_os = "macos")]
    #[test]
    fn the_platform_reads_answer_on_this_host() {
        assert!(available().is_some());
        assert!(pressure().is_some());
        assert!(footprint().is_some());
    }
}
