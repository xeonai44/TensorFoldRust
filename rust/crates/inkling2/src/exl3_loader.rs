//! The CUDA rank loader's host checks over an EXL3 pack manifest: the
//! published eight-expert shard layout and the whole-expert rank partition.
//!
//! Port of the host half of `zig/src/families/inkling2/exl3_weights.zig`
//! (`experts_per_shard` `:10`, `expertShardPath` `:215`,
//! `validateExpertShards` `:220`) and the walks
//! `zig/src/families/inkling2/exl3_loader_test.zig` (`:28`, `:55`).
//! The three remaining walks of `exl3_loader_test.zig` (`:10`, `:20`, `:67`)
//! are already mirrored in `crates/inkling2/src/exl3_pack.rs:1418`
//! (`exl3_config_source_admission_exl3_layer_plan_and_drift_refusal`), so
//! they are not duplicated here. Device loading, buffer allocation and the
//! CUDA family stay device-bound.

use crate::config;
use crate::exl3_pack;

/// Experts in one published expert shard.
///
/// Upstream: `exl3_weights.zig:10  const experts_per_shard`.
pub const EXPERTS_PER_SHARD: usize = 8;

/// Why an EXL3 manifest was refused by the loader's host check.
#[derive(Debug)]
pub enum Error {
    /// A batch is not an aligned whole eight-expert shard with the published
    /// path (`exl3_weights.zig:228`).
    InklingExpertShardLayout,
    /// The shared manifest parser refused the manifest first.
    Manifest(exl3_pack::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::InklingExpertShardLayout => f.write_str("InklingExpertShardLayout"),
            Error::Manifest(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::InklingExpertShardLayout => None,
            Error::Manifest(e) => Some(e),
        }
    }
}

/// The published path of the eight-expert shard starting at `first` in
/// `layer` (`exl3_weights.zig:215  fn expertShardPath`).
#[must_use]
pub fn expert_shard_path(layer: usize, first: usize) -> String {
    format!(
        "layers/{layer:02}/experts-{first:03}-{:03}.safetensors",
        first + EXPERTS_PER_SHARD - 1
    )
}

/// The CUDA rank cuts use the published eight-expert shard layout.
///
/// Upstream: `exl3_weights.zig:220  pub fn validateExpertShards`.
///
/// # Errors
/// The manifest parser's refusal wrapped in [`Error::Manifest`], or
/// [`Error::InklingExpertShardLayout`] when any batch starts off an
/// eight-expert boundary, spans another width, or names any path other than
/// [`expert_shard_path`].
pub fn validate_expert_shards(json: &str, text: &config::Text) -> Result<(), Error> {
    let mut why = config::Why::default();
    let manifest =
        exl3_pack::parse_manifest(json.as_bytes(), text, &mut why).map_err(Error::Manifest)?;
    for layer in &manifest.layers {
        for batch in &layer.batches {
            let start = batch.start as usize;
            if start % EXPERTS_PER_SHARD != 0
                || (batch.end - batch.start) as usize != EXPERTS_PER_SHARD
            {
                return Err(Error::InklingExpertShardLayout);
            }
            if batch.file != expert_shard_path(layer.layer as usize, start) {
                return Err(Error::InklingExpertShardLayout);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exl3_config::{self, EXPERTS, Share};

    const RELEASE: &[u8] = include_bytes!("../tests/fixtures/config.json");

    /// Mirrors `exl3_loader_test.zig:28`: the share partition owns every
    /// whole expert once and rejects extra ranks.
    #[test]
    fn the_exl3_rank_partition_owns_every_whole_expert_once_and_rejects_extra_ranks() {
        let left = Share::init(0, 2).unwrap();
        let right = Share::init(1, 2).unwrap();
        assert_eq!(
            left.expert_start() + left.expert_count(),
            right.expert_start()
        );
        assert_eq!(EXPERTS, right.expert_start() + right.expert_count());
        assert!(matches!(
            Share::init(0, 3),
            Err(exl3_config::Error::InklingRanks)
        ));
    }

    fn expert_manifest(batches: &str) -> String {
        format!(
            "{{\"format\":\"kortexa-inkling2-exl3-v1\",\"status\":\"complete\",\"layers\":{{\"0\":{{\"batches\":[{batches}]}}}}}}"
        )
    }

    /// Mirrors `exl3_loader_test.zig:55`: the CUDA loader requires aligned
    /// eight-expert batches with the published shard names.
    #[test]
    fn cuda_loader_requires_aligned_eight_expert_batches_with_the_published_shard_names() {
        let mut text = exl3_config::source(RELEASE).unwrap().text;
        text.layers = 1;
        text.experts = 16;
        let first = "{\"start\":0,\"end\":8,\"file\":\"layers/00/experts-000-007.safetensors\",\"bytes\":4}";
        let second = "{\"start\":8,\"end\":16,\"file\":\"layers/00/experts-008-015.safetensors\",\"bytes\":4}";
        let ordered = format!("{second},{first}");
        validate_expert_shards(&expert_manifest(&ordered), &text).unwrap();

        let renamed = "{\"start\":0,\"end\":8,\"file\":\"wrong.safetensors\",\"bytes\":4}";
        let renamed_manifest = expert_manifest(&format!("{renamed},{second}"));
        assert!(matches!(
            validate_expert_shards(&renamed_manifest, &text),
            Err(Error::InklingExpertShardLayout)
        ));
        let combined = "{\"start\":0,\"end\":16,\"file\":\"layers/00/experts-000-015.safetensors\",\"bytes\":4}";
        let combined_manifest = expert_manifest(combined);
        assert!(matches!(
            validate_expert_shards(&combined_manifest, &text),
            Err(Error::InklingExpertShardLayout)
        ));
        // A manifest parser refusal is surfaced as its own variant, never as
        // a layout mismatch.
        let missing = expert_manifest(first);
        assert!(matches!(
            validate_expert_shards(&missing, &text),
            Err(Error::Manifest(_))
        ));
    }

    #[test]
    fn expert_shard_paths_pad_layer_and_expert_bounds() {
        assert_eq!(
            "layers/00/experts-000-007.safetensors",
            expert_shard_path(0, 0)
        );
        assert_eq!(
            "layers/47/experts-376-383.safetensors",
            expert_shard_path(47, 376)
        );
    }
}
