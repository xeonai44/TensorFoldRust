//! Streaming SHA256 selects optional compression instructions at runtime,
//! with an explicit scalar fallback.
//!
//! Port of `zig/src/core/runtime_sha256.zig` (122 lines). Upstream's
//! `sha256_blocks.zig` compression routines are not ported: the workspace's
//! `sha2` crate already dispatches SHA256 compression to SHA-NI/SHA2
//! instructions at runtime on x86_64 and aarch64, so [`Hash`] delegates to
//! `sha2::Sha256` on every backend while [`Backend`], [`available`] and
//! [`select`] keep upstream's selection surface and refusal.

use std::fmt;

use sha2::{Digest, Sha256};

/// Upstream: `runtime_sha256.zig:6  pub const Mode`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    #[default]
    Auto,
    Software,
    Hardware,
}

/// Upstream: `runtime_sha256.zig:7  pub const Backend`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Software,
    ArmSha2,
    X86Sha,
}

/// Why a selected hash backend is unavailable.
///
/// Upstream: `runtime_sha256.zig:45  return error.Sha256HardwareUnavailable`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelectError {
    Sha256HardwareUnavailable,
}

impl fmt::Display for SelectError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SelectError::Sha256HardwareUnavailable => f.write_str("Sha256HardwareUnavailable"),
        }
    }
}

impl std::error::Error for SelectError {}

/// The fastest SHA256 compression this CPU provides.
///
/// Upstream: `runtime_sha256.zig:25  pub fn available`.
pub fn available() -> Backend {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("sha2") {
            return Backend::ArmSha2;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("sha") {
            return Backend::X86Sha;
        }
    }
    Backend::Software
}

/// Resolve a mode against the CPU, refusing explicit hardware when absent.
///
/// Upstream: `runtime_sha256.zig:42  pub fn select`.
pub fn select(mode: Mode) -> Result<Backend, SelectError> {
    if mode == Mode::Software {
        return Ok(Backend::Software);
    }
    let backend = available();
    if mode == Mode::Hardware && backend == Backend::Software {
        return Err(SelectError::Sha256HardwareUnavailable);
    }
    Ok(backend)
}

/// A streaming SHA256 hash bound to a selected backend.
///
/// Upstream: `runtime_sha256.zig:49  pub const Hash`.
#[derive(Clone)]
pub struct Hash {
    pub backend: Backend,
    standard: Sha256,
}

impl Hash {
    /// Upstream: `runtime_sha256.zig:57  pub fn init`.
    pub fn init(backend: Backend) -> Hash {
        Hash {
            backend,
            standard: Sha256::new(),
        }
    }

    /// Upstream: `runtime_sha256.zig:75  pub fn update`.
    pub fn update(&mut self, input: &[u8]) {
        self.standard.update(input);
    }

    /// Upstream: `runtime_sha256.zig:95  pub fn finalResult`.
    pub fn final_result(self) -> [u8; 32] {
        self.standard.finalize().into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's `runtime_sha256.zig:112` walk only pins Linux auxv's entry
    /// point; this one pins the portable selection and hash semantics.
    #[test]
    fn runtime_sha256_selects_software_or_hardware_and_hashes_like_std() {
        assert_eq!(select(Mode::Software), Ok(Backend::Software));
        let auto = select(Mode::Auto).expect("auto selects a backend");
        assert_eq!(auto, available());
        match auto {
            Backend::Software => {
                assert_eq!(
                    select(Mode::Hardware),
                    Err(SelectError::Sha256HardwareUnavailable)
                );
                assert_eq!(
                    SelectError::Sha256HardwareUnavailable.to_string(),
                    "Sha256HardwareUnavailable"
                );
            }
            Backend::ArmSha2 | Backend::X86Sha => assert_eq!(select(Mode::Hardware), Ok(auto)),
        }
        let data = b"runtime SHA256 streaming input".repeat(20);
        let mut hash = Hash::init(auto);
        for chunk in data.chunks(37) {
            hash.update(chunk);
        }
        assert_eq!(hash.backend, auto);
        let want: [u8; 32] = <Sha256 as Digest>::digest(&data).into();
        assert_eq!(hash.final_result(), want);
        let mut software = Hash::init(Backend::Software);
        software.update(&data);
        assert_eq!(software.final_result(), want);
    }
}
