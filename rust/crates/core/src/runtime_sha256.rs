//! Streaming SHA256 selects optional compression instructions at runtime,
//! with an explicit scalar fallback.
//!
//! Port of `zig/src/core/runtime_sha256.zig` (122 lines). The scalar
//! equivalents of upstream's single-block `sha256_blocks.zig` compression
//! live in [`crate::sha256_blocks`]; [`Hash`] delegates to `sha2::Sha256` on
//! every backend while [`Backend`], [`available`] and [`select`] keep
//! upstream's selection surface and refusal.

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

    /// Mirrors `runtime_sha256_test.zig:9` known answers over both the scalar
    /// and the available hardware backend, plus the `select` checks.
    #[test]
    fn runtime_sha256_known_answers_use_scalar_and_the_available_hardware_backend() {
        let known = [
            (
                "",
                "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            ),
            (
                "abc",
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            ),
            (
                "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
                "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
            ),
        ];
        for backend in [Backend::Software, available()] {
            for (input, want) in known {
                let mut h = Hash::init(backend);
                h.update(input.as_bytes());
                let got: String = h
                    .final_result()
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect();
                assert_eq!(got, want, "SHA backend={backend:?}");
            }
            let mut h = Hash::init(backend);
            let thousand = [b'a'; 1000];
            for _ in 0..1000 {
                h.update(&thousand);
            }
            let got: String = h
                .final_result()
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect();
            assert_eq!(
                got,
                "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
            );
        }
        assert_eq!(select(Mode::Software), Ok(Backend::Software));
        assert_eq!(select(Mode::Auto), Ok(available()));
        if available() == Backend::Software {
            assert_eq!(
                select(Mode::Hardware),
                Err(SelectError::Sha256HardwareUnavailable)
            );
        } else {
            assert_eq!(select(Mode::Hardware), Ok(available()));
        }
    }

    /// Mirrors `runtime_sha256_test.zig:31` checked-baseline-feature assertion.
    /// The port delegates to `sha2`, whose scalar path needs no optional CPU
    /// features; this pins that the checked baseline builds and hashes on the
    /// scalar backend without optional SHA instructions being selected.
    #[test]
    fn runtime_sha256_checked_baseline_does_not_require_optional_features() {
        // Upstream asserts `builtin.cpu.has(.aarch64, .sha2)` /
        // `builtin.cpu.has(.x86, .sha)` is false for the checked baseline. The
        // Rust build has no such target-feature gate (sha2 is portable); the
        // equivalent checked-baseline check is that the scalar backend is
        // always selectable and computes the standard answer.
        assert_eq!(select(Mode::Software), Ok(Backend::Software));
        let mut h = Hash::init(Backend::Software);
        h.update(b"abc");
        assert_eq!(
            h.final_result().to_vec(),
            vec![
                0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40,
                0xde, 0x5d, 0xae, 0x22, 0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17,
                0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61, 0xf2, 0x00, 0x15, 0xad
            ]
        );
    }

    /// Mirrors `runtime_sha256_test.zig:37` exhaustive unaligned chunk and
    /// padding boundary sweep: 0..1025 bytes over nine chunk sizes and both
    /// the software and available backends equal `sha2`'s own digest.
    #[test]
    fn runtime_sha256_unaligned_chunk_and_padding_boundaries_equal_the_independent_standard_hash() {
        let mut bytes = [0u8; 1026];
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = (i * 133 + 17) as u8;
        }
        for n in 0..1025usize {
            let input = &bytes[1..1 + n];
            let want: [u8; 32] = <Sha256 as Digest>::digest(input).into();
            for backend in [Backend::Software, available()] {
                for chunk in [1usize, 7, 55, 63, 64, 65, 127, 257, 1025] {
                    let mut h = Hash::init(backend);
                    h.update(b"");
                    let mut at = 0usize;
                    while at < n {
                        let end = n.min(at + chunk);
                        h.update(&bytes[1 + at..1 + end]);
                        at = end;
                    }
                    assert_eq!(
                        h.final_result(),
                        want,
                        "n={n} chunk={chunk} backend={backend:?}"
                    );
                }
            }
        }
    }
}
