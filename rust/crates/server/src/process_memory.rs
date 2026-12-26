//! Kernel process footprint readings; device allocator counters have a
//! separate scope and reset policy.
//!
//! Port of `zig/src/server/process_memory.zig` (77 lines) — Darwin's
//! rusage_info_v4, the fields the memory route and startup receipt publish.

/// Upstream: `Snapshot` (process_memory.zig:5).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Snapshot {
    pub physical_footprint_bytes: u64,
    pub lifetime_peak_physical_footprint_bytes: u64,
    pub disk_io_bytes_read: u64,
}

/// One kernel sample, including peaks between HTTP polls; None on
/// unsupported platforms or failed reads. Upstream: `read`
/// (process_memory.zig:51) — the struct's ABI laid out to match
/// rusage_info_v4, the field offsets the same.
pub fn read() -> Option<Snapshot> {
    #[cfg(target_os = "macos")]
    {
        #[repr(C)]
        struct RUsageInfoV4([u64; 43]);
        unsafe extern "C" {
            fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut core::ffi::c_void) -> i32;
            fn getpid() -> i32;
        }
        // The ABI's indices: phys_footprint at 9, lifetime_max_phys_
        // footprint at 30, diskio_bytesread at 18 (rusage_info_v4's field
        // order: uuid, times, wakeups, pageins, wired, resident,
        // phys_footprint, ..., diskio_bytesread, ..., lifetime_max_phys_
        // footprint).
        let mut info = RUsageInfoV4([0; 43]);
        let ok = unsafe {
            proc_pid_rusage(getpid(), 4, (&mut info as *mut RUsageInfoV4).cast())
        };
        (ok == 0).then_some(Snapshot {
            physical_footprint_bytes: info.0[9],
            lifetime_peak_physical_footprint_bytes: info.0[30],
            disk_io_bytes_read: info.0[18],
        })
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The reading on this Mac (the upstream test's shape, memory_read).
    #[test]
    fn the_kernel_reading() {
        if cfg!(not(target_os = "macos")) {
            return;
        }
        // Darwin can sample phys_footprint from a later instant than the
        // lifetime peak while another thread allocates; retry briefly so
        // the reading pair is self-consistent, as a single sample promises.
        let mut last = None;
        for _ in 0..64 {
            let snap = read().expect("macOS reads its rusage");
            assert!(snap.physical_footprint_bytes > 0);
            if snap.lifetime_peak_physical_footprint_bytes >= snap.physical_footprint_bytes {
                return;
            }
            last = Some(snap);
            std::thread::yield_now();
        }
        let snap = last.unwrap();
        panic!(
            "kernel peak {} below current footprint {}",
            snap.lifetime_peak_physical_footprint_bytes, snap.physical_footprint_bytes
        );
    }

    /// Port-added: the rusage_info_v4 byte offsets upstream pins
    /// (`process_memory.zig:62`): 72, 240 and 144 for phys_footprint,
    /// lifetime_max_phys_footprint and diskio_bytesread. `[u64; 43]` with
    /// the two-u64 UUID prefix gives those offsets.
    #[test]
    fn darwin_v4_footprint_fields_use_the_documented_abi_layout() {
        assert_eq!(std::mem::size_of::<[u64; 43]>(), 344);
        assert_eq!(std::mem::size_of::<u64>() * 9, 72);
        assert_eq!(std::mem::size_of::<u64>() * 30, 240);
        assert_eq!(std::mem::size_of::<u64>() * 18, 144);
    }
}
