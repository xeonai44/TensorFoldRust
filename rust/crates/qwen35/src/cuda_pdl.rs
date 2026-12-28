//! Qwen3.8's launches as dependent launches (`TF_QWEN_PDL`, unset: on for
//! sm_12x): glue opens with `qwen_pdl::enter()`.
//!
//! Host subset of `zig/src/families/qwen3_5/cuda_pdl.zig` (156 lines):
//! process-wide policy state (`bindMajor`/`bind`), `on`, `config` (pdl bit),
//! `rope8Safe` (FP8 RoPE identity exception) and the host-side tests. The
//! launch-time `forwardEx`/`Engine.runPdl` driver hooks and kernel glue stay
//! device gaps.

use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

use tensorfold_core::{environment_read, profile};
use tensorfold_cuda::{Context, Function, abi};

/// 0 unread, 1 off, 2 on, 3 unset (the bound GPU's default).
static STATE: AtomicU8 = AtomicU8::new(0);
static SUPPORTED: AtomicBool = AtomicBool::new(true);
/// sm_12x (GB10, RTX 50): unset launches dependent.
static BY_DEFAULT: AtomicBool = AtomicBool::new(false);

/// Why binding the PDL policy failed (`cuda_pdl.zig:14  pub fn bind`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PdlError {
    Context(String),
}

impl std::fmt::Display for PdlError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PdlError::Context(e) => f.write_str(e),
        }
    }
}

impl std::error::Error for PdlError {}

fn bind_major(major: i32) {
    SUPPORTED.store(major >= 9, Ordering::Release);
    BY_DEFAULT.store(major == 12, Ordering::Release);
}

/// Bind the process-wide launch policy to a context before loading any Qwen
/// modules (`cuda_pdl.zig:15  pub fn bind`).
///
/// # Errors
/// [`PdlError::Context`] when the compute-capability attribute read fails.
pub fn bind(ctx: &Context) -> Result<(), PdlError> {
    let major = ctx
        .attribute(abi::DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
        .map_err(|e| PdlError::Context(e.to_string()))?;
    bind_major(major);
    Ok(())
}

/// `TF_QWEN_PDL`, read once: 0 launches Qwen's kernels plain, 1 dependent
/// from sm_90, unset dependent on sm_12x alone (`cuda_pdl.zig:22  pub fn on`).
pub fn on() -> bool {
    let mut v = STATE.load(Ordering::Relaxed);
    if v == 0 {
        let profile_raw = profile::lookup("TF_QWEN_PDL");
        let set = environment_read::value::<Option<bool>>(
            "TF_QWEN_PDL",
            profile_raw.as_deref(),
            None,
        )
        .ok()
        .flatten();
        v = match set {
            Some(true) => 2,
            Some(false) => 1,
            None => 3,
        };
        STATE.store(v, Ordering::Relaxed);
    }
    match v {
        2 => SUPPORTED.load(Ordering::Acquire),
        3 => BY_DEFAULT.load(Ordering::Acquire),
        _ => false,
    }
}

/// `cfg` as a Qwen launch makes it: dependent when `pdl` (`cuda_pdl.zig:38
/// pub fn config`).
#[must_use]
pub fn config(mut cfg: tensorfold_cuda::launch::Config, pdl: bool) -> tensorfold_cuda::launch::Config {
    cfg.pdl = pdl;
    cfg
}

fn rope8_safe_parts(kv8: bool, same_driver: bool, same_handle: bool) -> bool {
    !(kv8 && same_driver && same_handle)
}

/// FP8 RoPE is dependent only outside KV8 mode with a different function
/// identity (`cuda_pdl.zig:45  pub fn rope8Safe`).
#[must_use]
pub fn rope8_safe(kv8: bool, f: &Function<'_>, rope: &Function<'_>) -> bool {
    rope8_safe_parts(
        kv8,
        std::ptr::eq(f.d, rope.d),
        f.handle == rope.handle,
    )
}

// Upstream's test driver seam (`cuda_pdl.zig:77  pub fn forwardEx`) is device
// ABI plumbing and is not ported.

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;
    use tensorfold_cuda::launch::{Config, Dim3};

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    fn reset() {
        STATE.store(0, Ordering::Relaxed);
        SUPPORTED.store(true, Ordering::Release);
        BY_DEFAULT.store(false, Ordering::Release);
    }

    /// Mirrors `cuda_pdl.zig:91` test "a Qwen launch keeps its config and sets
    /// only pdl".
    #[test]
    fn launch_config_keeps_fields_and_sets_only_pdl() {
        let base = Config {
            grid: Dim3 { x: 7, y: 2, z: 1 },
            block: Dim3 { x: 128, y: 1, z: 1 },
            shared: 4096,
            ..Config::default()
        };
        let c = config(base, true);
        assert!(c.pdl && c.grid.x == 7 && c.grid.y == 2 && c.block.x == 128 && c.shared == 4096);
        assert!(!config(c, false).pdl);
    }

    /// Mirrors `cuda_pdl.zig:103` test "FP8 RoPE identity is the only
    /// dependent-launch exception" (through the pure identity parts; the
    /// driver/function pointers are device handles upstream).
    #[test]
    fn rope8_safe_identity_exception() {
        assert!(!rope8_safe_parts(true, true, true));
        assert!(rope8_safe_parts(false, true, true));
        assert!(rope8_safe_parts(true, false, true));
        assert!(rope8_safe_parts(true, true, false));
    }

    /// Mirrors `cuda_pdl.zig:118` test "Qwen PDL policy: unset is on for sm_12x
    /// alone, 1 from sm_90, 0 always off".
    #[test]
    fn pdl_policy_dispatch_by_major_and_forced_state() {
        let _guard = TEST_LOCK.lock().unwrap();
        reset();
        STATE.store(3, Ordering::Relaxed);
        for major in [7i32, 8, 9, 10, 11, 13] {
            bind_major(major);
            assert!(!on());
        }
        bind_major(12);
        assert!(on());
        STATE.store(2, Ordering::Relaxed);
        bind_major(8);
        assert!(!on());
        for major in [9i32, 10, 12] {
            bind_major(major);
            assert!(on());
        }
        STATE.store(1, Ordering::Relaxed);
        for major in [8i32, 9, 12] {
            bind_major(major);
            assert!(!on());
        }
        reset();
    }

    /// Mirrors `cuda_pdl.zig:142` test "Qwen PDL policy: the switch read once,
    /// unset taking the bound GPU's default".
    #[test]
    fn pdl_policy_switch_read_once_and_gpu_default() {
        let _guard = TEST_LOCK.lock().unwrap();
        reset();
        if profile::lookup("TF_QWEN_PDL").is_some() {
            return; // the test's own environment set it
        }
        bind_major(12);
        assert!(on());
        assert_eq!(3, STATE.load(Ordering::Relaxed));
        bind_major(9);
        assert!(!on());
        reset();
    }
}
