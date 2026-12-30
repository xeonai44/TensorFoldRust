//! The CUDA engine's checkpoint format gate: its kernels run EXL3 trellises,
//! so a release FP8 pack is refused early.
//!
//! Port of `zig/src/families/deepseek_v41/cuda_format.zig` (22 lines,
//! inline walk `:14` mirrored).

use crate::config::{Config, Format};

/// Why a release FP8-block checkpoint cannot run on the CUDA engine, and
/// what to feed the engine instead.
///
/// Upstream: `cuda_format.zig:6  pub const release_fp8_problem`.
pub const RELEASE_FP8_PROBLEM: &str = "DeepSeek V4.1 CUDA: this checkpoint stores the release's own FP8 blocks and MXFP4 experts; the CUDA engine executes EXL3 trellises, so pack the checkpoint to EXL3 (or serve it on Metal) first";

/// The refusal's text for `c`, none when the checkpoint's format is one this
/// engine runs.
///
/// Upstream: `cuda_format.zig:10  pub fn problem`.
#[must_use]
pub fn problem(c: &Config) -> Option<&'static str> {
    if c.format == Format::ReleaseFp8 {
        Some(RELEASE_FP8_PROBLEM)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EXL3: &str = include_str!("../fixtures/config.json");
    const RELEASE: &str = include_str!("../fixtures/flash1017-config.json");

    /// Mirrors `cuda_format.zig:14` "the CUDA gate refuses a release
    /// checkpoint by name and admits the EXL3 one".
    #[test]
    fn cuda_gate_refuses_release_checkpoint_by_name_and_admits_exl3() {
        let exl3 = Config::parse(EXL3).expect("exl3 config");
        assert!(problem(&exl3).is_none());
        let release = Config::parse(RELEASE).expect("release config");
        let text = problem(&release).expect("release refused");
        assert!(text.contains("FP8"));
        assert!(text.contains("EXL3"));
    }
}
