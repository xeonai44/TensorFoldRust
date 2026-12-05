//! The prompt cache's budget from memory: what 70% of RAM leaves past the
//! server's footprint once loaded, less a margin.
//!
//! Port of `zig/src/native/cache_fit.zig` (99 lines) — the budget fit, the
//! macOS memory readings, and the plan's log lines. Host math; the
//! readings are macOS-only.

/// The GiB (upstream cache_fit.zig:7).
pub const GIB: u64 = 1 << 30;
/// The share of RAM a served model may hold: the rest stays with macOS and
/// other processes (upstream cache_fit.zig:8).
pub const SHARE_PERCENT: u64 = 70;
/// Kept back from the cache for buffers that grow with long prompts
/// (upstream cache_fit.zig:9).
pub const MARGIN: u64 = 2 * GIB;

/// Why a budget refused (upstream cache_fit.zig's error set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    CacheOverCap,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CacheOverCap")
    }
}

impl std::error::Error for Error {}

/// The cache's budget, what fits under the cap, and the cap itself (bytes)
/// (upstream cache_fit.zig:12  Fit).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fit {
    pub budget: u64,
    pub room: u64,
    pub cap: u64,
}

/// The budget for `total` bytes of RAM and a footprint of `ready` bytes
/// once loaded: `gib` when given and it fits (or `over`), else all that
/// fits; a given budget past the room is refused (upstream cache_fit.zig
/// :16  fit).
pub fn fit(total: u64, ready: u64, gib: Option<f64>, over: bool) -> Result<Fit, Error> {
    let cap = total / 100 * SHARE_PERCENT;
    let room = cap.saturating_sub(ready).saturating_sub(MARGIN);
    // no `gib`: the whole room (upstream's `else room`); gib <= 0: 0
    let want = match gib {
        Some(g) if g > 0.0 => (g * GIB as f64) as u64,
        Some(_) => 0,
        None => room,
    };
    if want > room && !over {
        return Err(Error::CacheOverCap);
    }
    Ok(Fit {
        budget: want,
        room,
        cap,
    })
}

/// This machine's RAM (0 where the OS does not say) (upstream cache_fit.zig
/// :22  ram).
pub fn ram() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        // Safety: sysctlbyname("hw.memsize").
        unsafe {
            let mut value: u64 = 0;
            let mut size = std::mem::size_of::<u64>();
            let name = b"hw.memsize\0";
            let rc = sysctlbyname(
                name.as_ptr() as *const core::ffi::c_char,
                &mut value as *mut u64 as *mut core::ffi::c_void,
                &mut size,
                std::ptr::null_mut(),
                0,
            );
            if rc == 0 && value > 0 {
                Some(value)
            } else {
                None
            }
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

// Safety: the OS's own accounting calls.
#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn sysctlbyname(
        name: *const core::ffi::c_char,
        oldp: *mut core::ffi::c_void,
        oldlenp: *mut usize,
        newp: *mut core::ffi::c_void,
        newlen: usize,
    ) -> i32;
    fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut core::ffi::c_void) -> i32;
    fn getpid() -> i32;
}

/// This process's physical footprint as macOS counts it, Metal buffers
/// included (rusage_info_v4; None elsewhere) (upstream cache_fit.zig:29
/// footprint).
pub fn footprint() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        // Safety: rusage_info_v4's 43 u64 words; word 9 is the physical
        // footprint.
        unsafe {
            let mut info = [0u64; 43];
            if proc_pid_rusage(
                getpid(),
                4,
                info.as_mut_ptr() as *mut core::ffi::c_void,
            ) != 0
            {
                return None;
            }
            Some(info[9])
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

/// GiB with one decimal, for log lines and messages (upstream cache_fit.zig
/// :74  gibs).
pub fn gibs(bytes: u64) -> f64 {
    bytes as f64 / GIB as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The default budget is what 70% of RAM leaves past the footprint at
    /// ready and the margin (upstream cache_fit.zig's first test).
    #[test]
    fn the_default_budget_is_what_70_percent_leaves() {
        let ram256: u64 = 256 * GIB;
        let f = fit(ram256, 172 * GIB, None, false).unwrap();
        assert_eq!(ram256 / 100 * 70, f.cap);
        assert_eq!(f.cap - 174 * GIB, f.budget);
        assert!(gibs(f.budget) > 5.0 && gibs(f.budget) < 5.3);
        assert_eq!(0u64, fit(ram256, 179 * GIB, None, false).unwrap().budget);
        assert_eq!(0u64, fit(192 * GIB, 172 * GIB, None, false).unwrap().budget);
    }

    /// A given budget that fits is kept, a larger one is refused unless the
    /// override is set (upstream cache_fit.zig's second test).
    #[test]
    fn a_given_budget_that_fits_is_kept() {
        let ram256: u64 = 256 * GIB;
        assert_eq!(4 * GIB, fit(ram256, 172 * GIB, Some(4.0), false).unwrap().budget);
        assert_eq!(0u64, fit(ram256, 172 * GIB, Some(0.0), false).unwrap().budget);
        assert_eq!(Err(Error::CacheOverCap), fit(ram256, 172 * GIB, Some(8.0), false));
        assert_eq!(Err(Error::CacheOverCap), fit(ram256, 172 * GIB, Some(16.0), false));
        assert_eq!(
            16 * GIB,
            fit(ram256, 172 * GIB, Some(16.0), true).unwrap().budget
        );
        assert_eq!(64 * GIB, fit(512 * GIB, 172 * GIB, Some(64.0), false).unwrap().budget);
    }

    /// The OS readings: RAM and this process's footprint (upstream
    /// cache_fit.zig's third test; macOS-only).
    #[test]
    fn the_os_readings_answer() {
        let Some(r) = ram() else {
            eprintln!("skipping: no RAM reading on this OS");
            return;
        };
        let Some(p) = footprint() else {
            eprintln!("skipping: no footprint reading on this OS");
            return;
        };
        assert!(r >= 8 * GIB && p > 0 && p < r);
    }
}
