//! Hy4-flash (`hy_v4_flash`) native CUDA family entry: host declaration,
//! admission and refusal messages.
//!
//! Port of the host pure half of
//! `zig/src/families/hy4_flash/fp8/native.zig` (333 lines). CUDA context
//! open/attach, snapshots, KV pools and the device-backed `Loaded` stay gaps;
//! [`admit`], [`explain`], the declaration constants and the two upstream
//! tests are complete.

/// Upstream: `native.zig:18  pub const model_type`.
pub const MODEL_TYPE: &str = "hy_v4_flash";
/// Upstream: `native.zig:19  pub const formats`.
pub const FORMATS: &[&str] = &["fp8-block128"];
/// Upstream: `native.zig:20  pub const default_context`.
pub const DEFAULT_CONTEXT: i64 = 32768;
/// Upstream: `native.zig:21  pub const default_image_tokens`.
pub const DEFAULT_IMAGE_TOKENS: u32 = 4224;
/// Upstream: `native.zig:22  pub const max_segments`.
pub const MAX_SEGMENTS: u32 = 1;
/// Upstream: `native.zig:23  pub const prompt_rows`.
pub const PROMPT_ROWS: u32 = 4096;
/// Upstream: `native.zig:24  pub const snap_grid`.
pub const SNAP_GRID: u32 = 4096;
/// Upstream: `native.zig:25  pub const snap_lookahead`.
pub const SNAP_LOOKAHEAD: u32 = 0;
/// Upstream: `native.zig:26  pub const share_grid` (`cuda_pages.page_tokens`).
pub const SHARE_GRID: u32 = 256;
/// Upstream: `native.zig:27  pub const warm_quiet`.
pub const WARM_QUIET_NS: u64 = 150 * 1_000_000;
/// Upstream: `native.zig:28  pub const warm_usable`.
pub const WARM_USABLE: bool = true;
/// Upstream: `native.zig:30  pub const window_rows`.
pub const WINDOW_ROWS: u32 = 16;
/// Upstream: `native.zig:31  pub const takes_drafter`.
pub const TAKES_DRAFTER: bool = false;
/// Upstream: `native.zig:32  pub const drafter_refusal`.
pub const DRAFTER_REFUSAL: &str =
    "--drafter: Hy4-flash on CUDA loads no external drafter; serve without --drafter";
/// Upstream: `native.zig:33  pub const explains_open`.
pub const EXPLAINS_OPEN: bool = true;

/// The family's errors whose explanations `native.zig` carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Hy4RequiresSm121,
    Hy4UnsupportedWorld,
    BadRank,
    Fp8EngramNeedsPack,
    MissingEngramPackDir,
    BadCheckpointDigest,
    RankIdentityMismatch,
    CapturedKernels,
    PromptTooLong,
    OutOfDeviceMemory,
    NoHy4Vision,
    UnsupportedHy4Vision,
    Hy4VisionRope2dPercent,
    Hy4VisionRope2dTheta,
    Hy4VisionFullAttention,
    Hy4VideoUnsupported,
    PastContext,
    KvShareWithoutPages,
    BadKvShare,
    InvalidPagesEnv,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::Hy4RequiresSm121 => "Hy4RequiresSm121",
            Error::Hy4UnsupportedWorld => "Hy4UnsupportedWorld",
            Error::BadRank => "BadRank",
            Error::Fp8EngramNeedsPack => "Fp8EngramNeedsPack",
            Error::MissingEngramPackDir => "MissingEngramPackDir",
            Error::BadCheckpointDigest => "BadCheckpointDigest",
            Error::RankIdentityMismatch => "RankIdentityMismatch",
            Error::CapturedKernels => "CapturedKernels",
            Error::PromptTooLong => "PromptTooLong",
            Error::OutOfDeviceMemory => "OutOfDeviceMemory",
            Error::NoHy4Vision => "NoHy4Vision",
            Error::UnsupportedHy4Vision => "UnsupportedHy4Vision",
            Error::Hy4VisionRope2dPercent => "Hy4VisionRope2dPercent",
            Error::Hy4VisionRope2dTheta => "Hy4VisionRope2dTheta",
            Error::Hy4VisionFullAttention => "Hy4VisionFullAttention",
            Error::Hy4VideoUnsupported => "Hy4VideoUnsupported",
            Error::PastContext => "PastContext",
            Error::KvShareWithoutPages => "KvShareWithoutPages",
            Error::BadKvShare => "BadKvShare",
            Error::InvalidPagesEnv => "InvalidPagesEnv",
        })
    }
}

impl std::error::Error for Error {}

/// Upstream: `native.zig:77  pub fn admit`.
///
/// # Errors
/// [`Error::Hy4RequiresSm121`], [`Error::Hy4UnsupportedWorld`], or
/// [`Error::BadRank`].
pub fn admit(sm: u32, world: usize, rank: usize) -> Result<(), Error> {
    if sm != 121 {
        return Err(Error::Hy4RequiresSm121);
    }
    if world != 1 && world != 2 && world != 4 {
        return Err(Error::Hy4UnsupportedWorld);
    }
    if rank >= world {
        return Err(Error::BadRank);
    }
    Ok(())
}

/// Upstream: `native.zig:291  pub fn explain` (`None` for other errors).
#[must_use]
pub fn explain(err: Error) -> Option<&'static str> {
    Some(match err {
        Error::Hy4RequiresSm121 => "Hy4-flash on CUDA targets GB10 (sm_121) only",
        Error::Hy4UnsupportedWorld => {
            "--tp: Hy4-flash on CUDA supports 1, 2 or 4 tensor-parallel ranks (--tp 2 or --tp 4)"
        }
        Error::Fp8EngramNeedsPack => {
            "this build's Engram tables are e4m3 rows (an NVFP4 build): pack them with tf-hy4-engram-pack and set TF_HY4_ENGRAM_DIR; engram_fp8_embedding false reads bf16 tables only"
        }
        Error::MissingEngramPackDir => {
            "Hy4-flash requires packed Engram files (engram_layer{1,11,21,31}.hy4e): build with zig build hy4-engram-pack, run tf-hy4-engram-pack pack, and set TF_HY4_ENGRAM_DIR"
        }
        Error::BadCheckpointDigest => {
            "TENSORFOLD_CHECKPOINT_SHA256 must be a 64-character hex SHA-256 digest"
        }
        Error::RankIdentityMismatch => {
            "Hy4-flash TP ranks disagree on checkpoint digest, config, binary, context, or Engram mode"
        }
        Error::CapturedKernels => {
            "TENSORFOLD_CUDA_KERNELS: Hy4-flash runs its own CUDA kernels only; serve with native or unset"
        }
        Error::PromptTooLong => {
            "the prompt and its reply exceed this server's context window: shorten it or lower max_tokens"
        }
        Error::OutOfDeviceMemory => {
            "insufficient device memory across ranks for this request's KV cache; retry when a stream finishes"
        }
        Error::NoHy4Vision => {
            "this Hy4-flash checkpoint carries no vision_config (or server was started without --vision)"
        }
        Error::UnsupportedHy4Vision => {
            "--vision: this checkpoint's vision_config differs from Hy4-flash's 27-layer 1152-wide ViT"
        }
        Error::Hy4VisionRope2dPercent => "--vision: vision_config.rope_2d_percent must be 1.0",
        Error::Hy4VisionRope2dTheta => "--vision: vision_config.rope_2d_theta must be 10000.0",
        Error::Hy4VisionFullAttention => {
            "--vision: vision_config.vision_full_attention must be false"
        }
        Error::Hy4VideoUnsupported => {
            "video inputs are not served on Hy4-flash CUDA yet; send images or text"
        }
        Error::PastContext => {
            "--context exceeds Hy4-flash's max_position_embeddings (1,048,576)"
        }
        Error::KvShareWithoutPages => {
            "TF_KV_SHARE keeps Hy4-flash's prompts as pool pages, and TF_HY4_KV_PAGES=0 turns pages off: unset one of the two"
        }
        Error::BadKvShare => "TF_KV_SHARE takes a nonnegative count of kept prompt states (0 or unset: copies)",
        Error::InvalidPagesEnv => "TF_HY4_KV_PAGES must be 0 or 1",
        Error::BadRank => return None,
    })
}

// `resolveEngramDir` lives in `fp8_model.rs` (`model.zig:83`); the native
// entry calls it before the device open, which is the CUDA gap.

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `native.zig:316` "admit enforces sm_121 and world in {1, 2, 4}".
    #[test]
    fn admit_enforces_sm_121_and_world_in_1_2_4() {
        admit(121, 1, 0).expect("sm_121 TP1");
        admit(121, 2, 1).expect("sm_121 TP2");
        admit(121, 4, 3).expect("sm_121 TP4");
        assert_eq!(admit(86, 2, 0), Err(Error::Hy4RequiresSm121));
        assert_eq!(admit(121, 3, 0), Err(Error::Hy4UnsupportedWorld));
        assert_eq!(admit(121, 2, 2), Err(Error::BadRank));
        assert_eq!(admit(121, 0, 0), Err(Error::Hy4UnsupportedWorld));
        assert_eq!(MODEL_TYPE, "hy_v4_flash");
        assert_eq!(FORMATS, &["fp8-block128"]);
        assert_eq!(DEFAULT_CONTEXT, 32768);
        assert_eq!(DEFAULT_IMAGE_TOKENS, 4224);
        assert_eq!(MAX_SEGMENTS, 1);
        assert_eq!(PROMPT_ROWS, 4096);
        assert_eq!(SNAP_GRID, 4096);
        assert_eq!(SNAP_LOOKAHEAD, 0);
        assert_eq!(SHARE_GRID, 256);
        assert_eq!(WARM_QUIET_NS, 150_000_000);
        const { assert!(WARM_USABLE) };
        assert_eq!(WINDOW_ROWS, 16);
        const { assert!(!TAKES_DRAFTER) };
        assert!(DRAFTER_REFUSAL.starts_with("--drafter:"));
        const { assert!(EXPLAINS_OPEN) };
    }

    /// Mirrors `native.zig:326` "a vision refusal's explanation names the field
    /// and the supported value".
    #[test]
    fn a_vision_refusals_explanation_names_the_field_and_supported_value() {
        assert_eq!(
            explain(Error::Hy4VisionRope2dPercent),
            Some("--vision: vision_config.rope_2d_percent must be 1.0")
        );
        assert_eq!(
            explain(Error::Hy4VisionRope2dTheta),
            Some("--vision: vision_config.rope_2d_theta must be 10000.0")
        );
        assert_eq!(
            explain(Error::Hy4VisionFullAttention),
            Some("--vision: vision_config.vision_full_attention must be false")
        );
        assert_eq!(
            explain(Error::UnsupportedHy4Vision),
            Some("--vision: this checkpoint's vision_config differs from Hy4-flash's 27-layer 1152-wide ViT")
        );
        assert_eq!(explain(Error::BadRank), None);
    }

}
