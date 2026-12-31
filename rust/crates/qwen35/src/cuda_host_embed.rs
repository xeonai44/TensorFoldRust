//! EXL3 or ModelOpt NVFP4 BF16 embeddings on host: the host residency policy,
//! format support and row-copy checks.
//!
//! Port of the host-portable decisions of
//! `zig/src/families/qwen3_5/cuda_host_embed.zig` (`Fit` `:11`, `fromRoom`
//! `:21`, `generic_overhead` `:27`, `shouldMap` `:30`, `supported` `:39`,
//! `requiredBytes` `:43`, `refusesUnsupportedOverride` `:51`,
//! `autoRoomUnknown` `:56`, `copyRows` `:258`) and its five non-allocator
//! walks (`:263`, `:272`, `:291`, `:310`, `:373`).
//!
//! Labelled adaptations: `Residency` is the already-ported
//! `tensorfold_engine::open::EmbeddingResidency`; `from_room` takes the
//! already-read `Option<u64>` room where upstream's `anytype` calls
//! `room.read(room.ctx)`. Gaps. the device arena measurement, pinned
//! `cuda::HostBuffer` allocation (`rows`/`allocateHost*`, including the two
//! allocator-failure walks `:319`/`:346`) and the checkpoint/drafter/MTP
//! measurements stay with the unported CUDA engine and its readers.

use crate::cuda_modelopt;
use crate::cuda_sm110::Geometry;

pub use tensorfold_engine::open::EmbeddingResidency as Residency;

/// Inputs for the load estimate: available device room, one context,
/// selected drafter and residency policy (`cuda_host_embed.zig:11 Fit`).
#[derive(Clone, Copy, Debug, Default)]
pub struct Fit<'a> {
    pub room: Option<u64>,
    pub context: usize,
    pub drafter: Option<&'a str>,
    pub mtp_drafts: Option<u32>,
    pub residency: Residency,
    pub explicit: bool,
    pub prompt_int8: bool,
}

/// The load estimate's `Fit` from the already-read room and flags
/// (`cuda_host_embed.zig:21 fromRoom`).
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn from_room<'a>(
    room: Option<u64>,
    context: usize,
    drafts: bool,
    drafter_dir: Option<&'a str>,
    mtp_drafts: Option<u32>,
    residency: Residency,
    explicit: bool,
    prompt_int8: bool,
) -> Fit<'a> {
    Fit {
        room,
        context,
        drafter: if drafts { drafter_dir } else { None },
        mtp_drafts: if drafts { mtp_drafts } else { None },
        residency,
        explicit,
        prompt_int8,
    }
}

/// Generic CUDA driver/kernel allowance; deterministic model and workspace
/// allocations are accounted separately (`cuda_host_embed.zig:27`).
#[allow(dead_code)] // consumed by the unported CUDA engine's arena measurement
const GENERIC_OVERHEAD: u64 = 96 << 20;

/// Decide host residency; auto uses a one-stream estimate, host also covers
/// multi-stream configurations (`cuda_host_embed.zig:30 shouldMap`).
#[must_use]
pub fn should_map(unified: bool, residency: Residency, room: Option<u64>, required: u64) -> bool {
    if unified {
        return false;
    }
    match residency {
        Residency::Device => false,
        Residency::Host => true,
        Residency::Auto => room.is_some_and(|available| required > available),
    }
}

/// Whether a geometry can place its embedding rows in mapped host memory:
/// EXL3, or ModelOpt/compressed-tensors with NVFP4 weights
/// (`cuda_host_embed.zig:39 supported`).
#[must_use]
pub fn supported(g: &Geometry) -> bool {
    g.embeds && (g.exl3 || (g.kinds.modelopt && cuda_modelopt::has_nvfp4(g)))
}

/// Peak device bytes across load, serve, MTP startup and MTP serve, summed
/// with Zig's saturating `+|` (`cuda_host_embed.zig:43 requiredBytes`).
#[allow(clippy::too_many_arguments, dead_code)] // consumed by the unported CUDA engine's arena measurement
fn required_bytes(
    device: u64,
    stage: u64,
    pending: u64,
    part: u64,
    stream: u64,
    beside: u64,
    mtp_peak: u64,
    mtp_resident: u64,
) -> u64 {
    let load = device
        .saturating_add(stage)
        .saturating_add(GENERIC_OVERHEAD);
    let serve = device
        .saturating_add(pending)
        .saturating_add(part)
        .saturating_add(GENERIC_OVERHEAD)
        .saturating_add(stream)
        .saturating_add(beside);
    let mtp_startup = device
        .saturating_add(pending)
        .saturating_add(part)
        .saturating_add(GENERIC_OVERHEAD)
        .saturating_add(mtp_peak);
    let mtp_serve = device
        .saturating_add(pending)
        .saturating_add(part)
        .saturating_add(GENERIC_OVERHEAD)
        .saturating_add(mtp_resident)
        .saturating_add(stream);
    load.max(serve).max(mtp_startup).max(mtp_serve)
}

/// Unsupported formats reject only explicit residency choices
/// (`cuda_host_embed.zig:51 refusesUnsupportedOverride`).
#[allow(dead_code)] // consumed by the unported CUDA engine's arena measurement
fn refuses_unsupported_override(supported_format: bool, fit: Option<Fit<'_>>) -> bool {
    if supported_format {
        return false;
    }
    fit.is_some_and(|f| f.explicit)
}

/// Whether auto residency was requested without a room reading
/// (`cuda_host_embed.zig:56 autoRoomUnknown`).
#[allow(dead_code)] // consumed by the unported CUDA engine's arena measurement
fn auto_room_unknown(fit: Fit<'_>) -> bool {
    fit.residency == Residency::Auto && fit.room.is_none()
}

/// The rows copied to host memory without interpreting or converting their
/// bits: the lengths must match (`cuda_host_embed.zig:258 copyRows`).
///
/// # Errors
/// [`Error::EmbeddingShape`] when the source and destination lengths differ.
pub fn copy_rows(destination: &mut [u8], bytes: &[u8]) -> Result<(), Error> {
    if bytes.len() != destination.len() {
        return Err(Error::EmbeddingShape);
    }
    destination.copy_from_slice(bytes);
    Ok(())
}

/// The row-copy refusal (`cuda_host_embed.zig:258`'s `error.EmbeddingShape`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    EmbeddingShape,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("EmbeddingShape")
    }
}

impl std::error::Error for Error {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_sm110::{Kind, Kinds, Slot};

    /// Mirrors `cuda_host_embed.zig:263  test "the rows stay on the card unless a discrete card's room is short of the device bytes and one stream"`.
    #[test]
    fn rows_stay_on_the_card_unless_discrete_room_is_short() {
        assert!(!should_map(false, Residency::Auto, Some(20), 20)); // exact-fit boundary
        assert!(should_map(false, Residency::Auto, Some(19), 20));
        assert!(!should_map(true, Residency::Auto, Some(0), 20)); // unified memory
        assert!(!should_map(false, Residency::Auto, None, 20)); // no room reading
        assert!(!should_map(false, Residency::Device, Some(0), 20));
        assert!(should_map(false, Residency::Host, None, 0));
    }

    /// Mirrors `cuda_host_embed.zig:272  test "unsupported formats reject only explicit residency choices; unknown auto room skips planning"`.
    #[test]
    fn unsupported_formats_reject_only_explicit_choices_and_unknown_auto_room_skips() {
        let mut fit = Fit {
            room: None,
            context: 1,
            drafter: None,
            ..Fit::default()
        };
        assert!(!refuses_unsupported_override(false, None));
        assert!(!refuses_unsupported_override(false, Some(fit))); // implicit auto
        for residency in [Residency::Auto, Residency::Device, Residency::Host] {
            fit.residency = residency;
            fit.explicit = true;
            assert!(refuses_unsupported_override(false, Some(fit)));
        }
        assert!(!refuses_unsupported_override(true, Some(fit)));
        fit = Fit {
            room: None,
            context: 1,
            drafter: None,
            ..Fit::default()
        };
        assert!(auto_room_unknown(fit));
        fit.room = Some(0);
        assert!(!auto_room_unknown(fit));
        fit.residency = Residency::Host;
        fit.room = None;
        assert!(!auto_room_unknown(fit));
    }

    /// Mirrors `cuda_host_embed.zig:291  test "mapped embedding support includes EXL3 and NVFP4 ModelOpt/Compressed Tensors only"`.
    #[test]
    fn mapped_embedding_support_includes_exl3_and_nvfp4_modelopt_compressed_only() {
        let mut g = Geometry {
            hidden: 64,
            intermediate: 128,
            layers: 1,
            vocab: 256,
            k_heads: 1,
            v_heads: 1,
            q_heads: 1,
            kv_heads: 1,
            eps: 1e-6,
            tied: false,
            context: 128,
            linear: [false; 128],
            kinds: Kinds {
                modelopt: true,
                head: Kind::Bf16,
                ..Kinds::default()
            },
            ..Geometry::default()
        };
        assert!(!supported(&g)); // plain BF16
        g.kinds.head = Kind::Fp8;
        g.kinds.proj[0][Slot::Down as usize] = Kind::Fp8;
        assert!(!supported(&g)); // FP8-only
        g.kinds.ct = true;
        g.kinds.proj[0][Slot::Down as usize] = Kind::Nvfp4;
        assert!(supported(&g)); // compressed-tensors exports including Unsloth NVFP4
        g.kinds.modelopt = false;
        assert!(!supported(&g));
        g.exl3 = true;
        assert!(supported(&g));
        g.embeds = false;
        assert!(!supported(&g));
    }

    /// Mirrors `cuda_host_embed.zig:310  test "mapped BF16 row preparation preserves the exact checkpoint bits"`.
    #[test]
    fn mapped_bf16_row_preparation_preserves_exact_checkpoint_bits() {
        let input: [u16; 10] = [
            0, 1, 0x8000, 0x7f80, 0xff80, 0x7fc1, 0x3f80, 0x0001, 0x7f7f, 0x3555,
        ];
        let source: Vec<u8> = input.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut destination = vec![0u8; source.len()];
        copy_rows(&mut destination, &source).expect("copy");
        assert_eq!(source, destination);
        let mut short = vec![0u8; destination.len() - 1];
        assert_eq!(copy_rows(&mut short, &source), Err(Error::EmbeddingShape));
    }

    /// Mirrors `cuda_host_embed.zig:373  test "automatic offload follows startup and speculative peaks even when offload cannot fit the whole request"`.
    #[test]
    fn automatic_offload_follows_startup_and_speculative_peaks() {
        let with_workspace = required_bytes(100, 10, 20, 30, 25, 0, 0, 0);
        assert!(with_workspace > 100 + 10 + 20 + 25 + GENERIC_OVERHEAD);
        assert!(should_map(
            false,
            Residency::Auto,
            Some(200),
            with_workspace
        ));
        let staging_peak = required_bytes(100, 200, 10, 30, 1, 0, 0, 0);
        assert_eq!(300 + GENERIC_OVERHEAD, staging_peak);
        assert!(should_map(
            false,
            Residency::Auto,
            Some(299 + GENERIC_OVERHEAD),
            staging_peak
        ));
        let mtp_peak = required_bytes(100, 10, 20, 0, 25, 0, 80, 60);
        assert!(mtp_peak > 100 + 10 + 20 + 25 + GENERIC_OVERHEAD);
        assert!(should_map(false, Residency::Auto, Some(200), mtp_peak));
        // host copy is useful even if this context still cannot fit
        assert!(should_map(false, Residency::Auto, Some(1), 1000));
    }

    /// Port-added: `from_room` carries the flags only when drafts are on.
    #[test]
    fn from_room_drops_drafter_fields_without_drafts() {
        let fit = from_room(
            Some(4096),
            8192,
            false,
            Some("/drafter"),
            Some(4),
            Residency::Host,
            true,
            false,
        );
        assert_eq!(fit.room, Some(4096));
        assert_eq!(fit.context, 8192);
        assert_eq!(fit.drafter, None);
        assert_eq!(fit.mtp_drafts, None);
        assert_eq!(fit.residency, Residency::Host);
        assert!(fit.explicit);
        let drafted = from_room(
            None,
            8192,
            true,
            Some("/drafter"),
            Some(4),
            Residency::Auto,
            false,
            true,
        );
        assert_eq!(drafted.drafter, Some("/drafter"));
        assert_eq!(drafted.mtp_drafts, Some(4));
        assert!(drafted.prompt_int8);
    }
}
