//! `TF_QMMF_HALF_BN=1`: 32-column half tiles for FP4, FP8 and FP8G too,
//! below two blocks an SM by default (opt-in).
//!
//! Host-only port of `zig/src/cuda/qmmf_half.zig:9-27`: the added modes, their
//! lookup index, the opt-in and threshold setting parsers. Loading the added
//! kernel instances and switching a `Lane` on the driver stay with the
//! unported CUDA runtime.

use tensorfold_core::environment::Error;
use tensorfold_core::environment_read::{self, raw_text, read};

use crate::qmmf::Mode;

/// The formats this adds; MXFP8 and BF16 keep their own half tiles
/// (`qmmf::half_mode_index`).
///
/// Upstream: `qmmf_half.zig:9  pub const modes`.
pub const MODES: [Mode; 3] = [Mode::Fp4, Mode::Fp8, Mode::Fp8g];

/// Upstream: `qmmf_half.zig:14  pub fn index`.
#[must_use]
pub fn index(mode: Mode) -> Option<usize> {
    MODES.iter().position(|m| *m == mode)
}

/// The switch; default off, which leaves every lane's tiles and threshold as
/// before.
///
/// Upstream: `qmmf_half.zig:19  pub fn on`.
///
/// # Errors
/// [`Error`] for a malformed `TF_QMMF_HALF_BN`.
pub fn on() -> Result<bool, Error> {
    read("TF_QMMF_HALF_BN", false)
}

/// `on` over an explicit raw value (the host-test seam replacing the process
/// environment).
///
/// # Errors
/// [`Error`] for a malformed value.
pub fn on_from(raw: Option<&str>) -> Result<bool, Error> {
    environment_read::value::<bool>("TF_QMMF_HALF_BN", raw, false)
}

/// The block count below which a 16-row call halves its tiles:
/// `TF_QMMF_HALF_BELOW` when set, else two blocks an SM.
///
/// Upstream: `qmmf_half.zig:24  pub fn below`.
///
/// # Errors
/// [`Error`] for a malformed `TF_QMMF_HALF_BELOW`.
pub fn below(sms: usize) -> Result<usize, Error> {
    below_from(sms, raw_text("TF_QMMF_HALF_BELOW").as_deref())
}

/// `below` over an explicit raw value.
///
/// # Errors
/// [`Error`] for a malformed value.
pub fn below_from(sms: usize, raw: Option<&str>) -> Result<usize, Error> {
    environment_read::value::<usize>("TF_QMMF_HALF_BELOW", raw, 2 * sms)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qmmf;

    /// Mirrors the host half of `qmmf_half.zig:51` "half tiles for FP4, FP8 and
    /// FP8G: qmmf.cu's names and shared bytes, and the 16-row calls that take
    /// them". The mock-driver launch assertions are a device walk and stay
    /// excluded.
    #[test]
    fn half_tiles_names_shared_bytes_and_added_modes() {
        assert_eq!(
            "_ZN7tf_qmmf11qmmf_kernelILi0ELi16ELi32ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
            qmmf::half_symbol(Mode::Fp4, false, false)
        );
        assert_eq!(
            "_ZN7tf_qmmf11qmmf_kernelILi3ELi16ELi32ELi1ELi4ELi4ELb1ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
            qmmf::half_symbol(Mode::Fp8g, true, true)
        );
        assert_eq!(12800, qmmf::half_shared(Mode::Fp4));
        assert_eq!(16384, qmmf::half_shared(Mode::Fp8));
        assert_eq!(16896, qmmf::half_shared(Mode::Fp8g));
        assert_eq!(16896, qmmf::half_shared(Mode::Mxfp8));
        assert_eq!(24576, qmmf::half_shared(Mode::Bf16));
        assert_eq!(Some(0), index(Mode::Fp4));
        assert_eq!(Some(2), index(Mode::Fp8g));
        assert_eq!(None, index(Mode::Mxfp8));
        assert_eq!(None, index(Mode::Bf16));
    }

    /// Port-added: the opt-in switch and threshold parsers with their
    /// defaults, explicit values and refusals.
    #[test]
    fn half_switch_and_threshold_parse_with_defaults_and_refusals() {
        assert!(!on_from(None).unwrap());
        assert!(!on_from(Some("0")).unwrap());
        assert!(on_from(Some("1")).unwrap());
        assert!(on_from(Some("on")).is_err());
        assert_eq!(340, below_from(170, None).unwrap());
        assert_eq!(340, below_from(170, Some("")).unwrap());
        assert_eq!(0, below_from(170, Some("0")).unwrap());
        assert_eq!(12, below_from(170, Some("12")).unwrap());
        assert!(below_from(170, Some("-1")).is_err());
        assert!(below_from(170, Some("many")).is_err());
    }
}
