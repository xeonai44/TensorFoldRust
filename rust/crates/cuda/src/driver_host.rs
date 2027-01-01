//! Host-only driver refusals and CUresult names: no driver library is opened.
//!
//! Port of the host-safe parts of `zig/src/cuda/driver.zig`: the driver floor
//! (`refusal` `:192`, `tooOld` `:54`), the CUresult fallback names
//! (`knownName` `:146`) and shutdown note (`shutdownNote` `:187`), and the
//! `-Dgpu` SM refusal (`gpuRefusal` `:200`), plus the walks at `:211`, `:222`,
//! `:229` and `zig/src/cuda/driver_sm110_host_test.zig:4`.
//!
//! Labelled adaptations: upstream's `buf: []u8` out-buffer becomes a byte
//! capacity (`*_within`) and an owned `String`; a formatted message longer than
//! the capacity falls back to the same short literal upstream returns when
//! `bufPrint` fails. `Driver::tooOld`'s `cuDriverGetVersion` call is modelled by
//! the `call_ok` flag of [`too_old`]; the live `Driver` methods stay in
//! `driver.rs` and are not wired to these helpers yet.

use std::ffi::c_int;

/// The oldest CUDA version (`cuDriverGetVersion`) the kernels load on.
/// Upstream: `driver.zig:12  pub const min_version`.
pub const MIN_VERSION: c_int = 13000;

/// The NVIDIA driver branch that first runs CUDA 13.0.
/// Upstream: `driver.zig:14  pub const min_branch`.
pub const MIN_BRANCH: &str = "R580";

/// CUresult names (cuda.h) for when `cuGetErrorName` cannot answer.
///
/// Upstream: `driver.zig:146  pub fn knownName`.
pub fn known_name(res: c_int) -> Option<&'static str> {
    Some(match res {
        1 => "CUDA_ERROR_INVALID_VALUE",
        2 => "CUDA_ERROR_OUT_OF_MEMORY",
        3 => "CUDA_ERROR_NOT_INITIALIZED",
        4 => "CUDA_ERROR_DEINITIALIZED",
        101 => "CUDA_ERROR_INVALID_DEVICE",
        200 => "CUDA_ERROR_INVALID_IMAGE",
        201 => "CUDA_ERROR_INVALID_CONTEXT",
        209 => "CUDA_ERROR_NO_BINARY_FOR_GPU",
        400 => "CUDA_ERROR_INVALID_HANDLE",
        500 => "CUDA_ERROR_NOT_FOUND",
        600 => "CUDA_ERROR_NOT_READY",
        700 => "CUDA_ERROR_ILLEGAL_ADDRESS",
        701 => "CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES",
        702 => "CUDA_ERROR_LAUNCH_TIMEOUT",
        709 => "CUDA_ERROR_CONTEXT_IS_DESTROYED",
        710 => "CUDA_ERROR_ASSERT",
        714 => "CUDA_ERROR_HARDWARE_STACK_ERROR",
        715 => "CUDA_ERROR_ILLEGAL_INSTRUCTION",
        716 => "CUDA_ERROR_MISALIGNED_ADDRESS",
        719 => "CUDA_ERROR_LAUNCH_FAILED",
        800 => "CUDA_ERROR_NOT_PERMITTED",
        999 => "CUDA_ERROR_UNKNOWN",
        _ => return None,
    })
}

/// `CUDA_ERROR_DEINITIALIZED`: the process is exiting while a thread still
/// calls the driver.
///
/// Upstream: `driver.zig:187  pub fn shutdownNote`.
pub fn shutdown_note(res: c_int) -> &'static str {
    if res == 4 {
        " (the CUDA driver is shutting down: the process is exiting)"
    } else {
        ""
    }
}

/// The driver requirement text naming both CUDA and the NVIDIA branch.
fn need() -> String {
    format!(
        "TensorFold's GPU kernels need CUDA {}.{}: install NVIDIA driver {} or newer",
        MIN_VERSION / 1000,
        MIN_VERSION % 1000 / 10,
        MIN_BRANCH
    )
}

/// The refusal for a driver running CUDA `v` (0 when it reports none), naming
/// the driver needed; `None` when it suffices. The formatted message falls back
/// to [`need`] when it does not fit `buf` bytes.
///
/// Upstream: `driver.zig:192  pub fn refusal`.
pub fn refusal_within(v: c_int, buf: usize) -> Option<String> {
    if v >= MIN_VERSION {
        return None;
    }
    let need = need();
    if v <= 0 {
        return Some(format!(
            "this NVIDIA driver reports no CUDA version, and {need}"
        ));
    }
    let text = format!(
        "this NVIDIA driver runs CUDA {}.{}, and {need}",
        v / 1000,
        (v % 1000) / 10
    );
    Some(if text.len() <= buf { text } else { need })
}

/// [`refusal_within`] with an unbounded buffer.
pub fn refusal(v: c_int) -> Option<String> {
    refusal_within(v, usize::MAX)
}

/// The driver floor check for `cuDriverGetVersion`: a failed call reports no
/// version (`v = 0`). Mirrors `Driver.tooOld` (`driver.zig:54`) with the
/// driver call's success passed as `call_ok`.
pub fn too_old(version: c_int, call_ok: bool, buf: usize) -> Option<String> {
    let v = if call_ok { version } else { 0 };
    refusal_within(v, buf)
}

/// The refusal for CUDA device `ordinal` of `capability` when every image is
/// for SM `built` (`-Dgpu`); `None` if it fits. A formatted message longer
/// than `buf` bytes falls back to the short literal.
///
/// Upstream: `driver.zig:200  pub fn gpuRefusal`.
pub fn gpu_refusal_within(
    built: Option<u32>,
    capability: u32,
    ordinal: c_int,
    buf: usize,
) -> Option<String> {
    let sm = built?;
    if sm == capability {
        return None;
    }
    let head = format!(
        "this server was built for sm_{sm} (-Dgpu=sm_{sm}), and CUDA device {ordinal} is sm_{capability}"
    );
    let text = if crate::gpu_builds::SMS.contains(&capability) {
        format!("{head}: build it with -Dgpu=sm_{capability}, or use the release server")
    } else {
        format!("{head}, which -Dgpu does not build a server for")
    };
    Some(if text.len() <= buf {
        text
    } else {
        "this server was built for another GPU (-Dgpu)".to_string()
    })
}

/// [`gpu_refusal_within`] with an unbounded buffer.
pub fn gpu_refusal(built: Option<u32>, capability: u32, ordinal: c_int) -> Option<String> {
    gpu_refusal_within(built, capability, ordinal, usize::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `driver.zig:211`: a `-Dgpu` server refuses a GPU of another SM
    /// naming both SMs, and names a `-Dgpu` only when it builds one.
    #[test]
    fn a_dgpu_server_a_gpu_of_another_sm_is_refused_naming_both_sms_and_a_dgpu_only_when_it_builds_one()
     {
        assert_eq!(
            gpu_refusal(Some(120), 121, 0).unwrap(),
            "this server was built for sm_120 (-Dgpu=sm_120), and CUDA device 0 is sm_121: build it with -Dgpu=sm_121, or use the release server"
        );
        assert_eq!(
            gpu_refusal(Some(121), 86, 2).unwrap(),
            "this server was built for sm_121 (-Dgpu=sm_121), and CUDA device 2 is sm_86: build it with -Dgpu=sm_86, or use the release server"
        );
        assert_eq!(
            gpu_refusal(Some(120), 90, 0).unwrap(),
            "this server was built for sm_120 (-Dgpu=sm_120), and CUDA device 0 is sm_90, which -Dgpu does not build a server for"
        );
        assert!(gpu_refusal(Some(120), 120, 0).is_none());
        assert!(gpu_refusal(None, 121, 0).is_none());
        assert_eq!(
            gpu_refusal_within(Some(80), 86, 0, 8).unwrap(),
            "this server was built for another GPU (-Dgpu)"
        );
    }

    /// Mirrors `driver.zig:222`: CUresult names without the driver;
    /// DEINITIALIZED is 4, unknown codes stay unknown.
    #[test]
    fn curesult_names_without_the_driver_deinitialized_is_4_unknown_codes_stay_unknown() {
        assert_eq!(known_name(4).unwrap(), "CUDA_ERROR_DEINITIALIZED");
        assert_eq!(known_name(700).unwrap(), "CUDA_ERROR_ILLEGAL_ADDRESS");
        assert!(known_name(12345).is_none());
        assert!(!shutdown_note(4).is_empty() && shutdown_note(1).is_empty());
    }

    /// Mirrors `driver.zig:229`: the driver floor refuses an older driver, or
    /// one reporting no version, with the driver needed.
    #[test]
    fn the_driver_floor_an_older_driver_or_one_reporting_no_version_is_refused_with_the_driver_needed()
     {
        let need =
            ", and TensorFold's GPU kernels need CUDA 13.0: install NVIDIA driver R580 or newer";
        for (version, ok, want) in [
            (
                12040,
                true,
                Some(format!("this NVIDIA driver runs CUDA 12.4{need}")),
            ),
            (
                12090,
                true,
                Some(format!("this NVIDIA driver runs CUDA 12.9{need}")),
            ),
            (13000, true, None),
            (13020, true, None),
            (
                0,
                true,
                Some(format!("this NVIDIA driver reports no CUDA version{need}")),
            ),
            (
                13000,
                false,
                Some(format!("this NVIDIA driver reports no CUDA version{need}")),
            ),
        ] {
            let got = too_old(version, ok, 256);
            assert_eq!(got, want, "version {version} ok {ok}");
        }
    }

    /// Mirrors `driver_sm110_host_test.zig:4`: a mismatched SM names both
    /// targets, while SM110 is admitted.
    #[test]
    fn sm110_cuda_driver_a_mismatched_sm_names_both_targets_while_sm110_is_admitted() {
        let expected = "this server was built for sm_110 (-Dgpu=sm_110), and CUDA device 0 is sm_121: build it with -Dgpu=sm_121, or use the release server";
        assert_eq!(
            gpu_refusal_within(Some(110), 121, 0, 256).unwrap(),
            expected
        );
        assert!(gpu_refusal_within(Some(110), 110, 0, 256).is_none());
    }
}
