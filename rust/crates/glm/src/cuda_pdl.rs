//! GLM's launches as dependent launches (`TF_GLM_PDL`, default on): every
//! GLM kernel opens with `glm_pdl::enter()`.
//!
//! Port of the host launch policy of `zig/src/families/glm/cuda_pdl.zig`
//! (69 lines): process-wide policy state (`bind_major`/`bind`), `on`, `config`
//! and both inline tests. The launch-time `launch` wrapper and the test
//! driver `forwardEx` are CUDA ABI plumbing and stay device-bound gaps.

use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

use tensorfold_core::{environment_read, profile};
use tensorfold_cuda::{Context, abi};

/// 0 unread, 1 off, 2 on (`cuda_pdl.zig:5  var state`).
static STATE: AtomicU8 = AtomicU8::new(0);
static SUPPORTED: AtomicBool = AtomicBool::new(true);

/// Why binding the PDL policy failed (`cuda_pdl.zig:13  pub fn bind`).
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
}

/// Bind the process-wide launch policy to a context before loading any GLM
/// modules (`cuda_pdl.zig:13  pub fn bind`).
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

/// `TF_GLM_PDL`, read once: exact 0 launches GLM's kernels plain (the
/// environment refuses malformed values at startup) (`cuda_pdl.zig:18
/// pub fn on`).
#[must_use]
pub fn on() -> bool {
    let v = STATE.load(Ordering::Relaxed);
    if v != 0 {
        return v == 2 && SUPPORTED.load(Ordering::Acquire);
    }
    let profile_raw = profile::lookup("TF_GLM_PDL");
    let want =
        environment_read::value::<bool>("TF_GLM_PDL", profile_raw.as_deref(), true).unwrap_or(true);
    STATE.store(if want { 2 } else { 1 }, Ordering::Relaxed);
    want && SUPPORTED.load(Ordering::Acquire)
}

/// `cfg` as a GLM launch makes it: dependent when `pdl` (`cuda_pdl.zig:27
/// pub fn config`).
#[must_use]
pub fn config(
    mut cfg: tensorfold_cuda::launch::Config,
    pdl: bool,
) -> tensorfold_cuda::launch::Config {
    cfg.pdl = pdl;
    cfg
}

// Upstream's `launch` (`:34`) and test driver `forwardEx` (`:39`) are device
// ABI wrappers and stay gaps.

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;
    use tensorfold_core::environment_read::{Process, ReadEnvironment};
    use tensorfold_cuda::launch::{Config, Dim3};

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    fn reset() {
        STATE.store(0, Ordering::Relaxed);
        SUPPORTED.store(true, Ordering::Release);
    }

    /// Mirrors `cuda_pdl.zig:48` test "a GLM launch keeps its config and sets
    /// only pdl".
    #[test]
    fn glm_launch_keeps_config_and_sets_only_pdl() {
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

    /// Mirrors `cuda_pdl.zig:55` test "GLM PDL policy: pre-sm90 devices
    /// disable the default and sm90 retains it".
    #[test]
    fn glm_pdl_policy_pre_sm90_disables_default_and_sm90_retains_it() {
        let _guard = TEST_LOCK.lock().unwrap();
        STATE.store(2, Ordering::Relaxed);
        SUPPORTED.store(true, Ordering::Release);
        bind_major(8);
        assert!(!on());
        SUPPORTED.store(true, Ordering::Release);
        bind_major(9);
        assert!(on());
        STATE.store(1, Ordering::Relaxed);
        assert!(!on());
        reset();
    }

    /// Port-added: the unread state takes `TF_GLM_PDL`'s default (on) once,
    /// when the process/profile switch is absent.
    #[test]
    fn glm_pdl_policy_default_reads_on_once_when_unset() {
        let _guard = TEST_LOCK.lock().unwrap();
        reset();
        if profile::lookup("TF_GLM_PDL").is_some() || Process.get("TF_GLM_PDL").is_some() {
            return;
        }
        bind_major(9);
        assert!(on());
        assert_eq!(2, STATE.load(Ordering::Relaxed));
        bind_major(8);
        assert!(!on()); // state stays on, support is rechecked
        reset();
    }
}
