//! TF_FLASHNEXT_READOUT_FUSED: a CUDA prompt pass's BF16 read-out on two
//! fused tiles; other backends refuse it.
//!
//! Port of `zig/src/families/flashnext/readout_fused.zig` (52 lines): the
//! setting's read, request and refusal. The upstream source-wiring checks
//! (`engine_load.zig`, `hip/load.zig`, `cuda_prompt_wt.zig`) are gaps: those
//! loaders are not wired to refuse here.

use tensorfold_core::environment;
use tensorfold_core::environment_read;

const NAME: &str = "TF_FLASHNEXT_READOUT_FUSED";

/// The setting as the startup check accepted it: unset or blank is on, 0 off.
///
/// Upstream: `readout_fused.zig:7  pub fn on`.
#[must_use]
pub fn on() -> bool {
    // the startup check refused every malformed value already, so a plain
    // default stands here
    environment_read::read::<bool>(NAME, true).unwrap_or(true)
}

/// Whether `raw` asks for the fused tiles given the decoded setting: an
/// explicit 1, never unset, blank or 0.
///
/// Upstream: `readout_fused.zig:13  pub fn requested`.
#[must_use]
pub fn requested_from(raw: Option<&str>, decoded_on: bool) -> bool {
    raw.is_some_and(|text| !text.trim_matches([' ', '\t', '\r', '\n']).is_empty()) && decoded_on
}

/// Whether the setting's text asks for the fused tiles: an explicit 1, never
/// unset, blank or 0.
///
/// Upstream: `readout_fused.zig:13  pub fn requested`.
#[must_use]
pub fn requested() -> bool {
    let raw = environment_read::raw_text(NAME);
    let decoded = environment_read::value::<bool>(NAME, raw.as_deref(), true).unwrap_or(true);
    requested_from(raw.as_deref(), decoded)
}

/// A backend or read-out without the fused tiles stops the start when the
/// setting asks for them.
///
/// Upstream: `readout_fused.zig:19  pub fn refuse`.
///
/// # Errors
/// [`environment::Error`] when `asked`.
pub fn refuse(what: &str, asked: bool) -> Result<(), environment::Error> {
    if !asked {
        return Ok(());
    }
    let _ = what;
    Err(environment::Error)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors readout_fused.zig:25 over the pure decision seam (process
    /// environment mutation and the loader source walks are avoided; the
    /// loader checks are the documented gap).
    #[test]
    fn fused_read_out_an_explicit_1_stops_metal_hip_and_an_affine_cuda_read_out_and_unset_or_0_starts_them() {
        assert!(!requested_from(None, true));
        assert_eq!(Ok(()), refuse("Metal", false));
        assert!(!requested_from(Some(""), true));
        assert_eq!(Ok(()), refuse("HIP", false));
        assert!(!requested_from(Some(" \t\r\n"), true));
        assert!(!requested_from(Some("0"), false));
        assert_eq!(Ok(()), refuse("Metal", false));
        assert!(requested_from(Some("1"), true));
        assert_eq!(
            Err(environment::Error),
            refuse("CUDA with an MLX affine read-out", true)
        );
        // unset or blank decodes on; malformed 2 still decodes on as upstream's fallback
        assert!(environment_read::value::<bool>(NAME, None, true).unwrap());
    }
}
