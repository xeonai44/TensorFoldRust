//! Conservative rank-local checkpoint bytes: replicated dense operators,
//! partitioned routed weights, one shared branch.
//!
//! Port of `zig/src/families/flashnext/cuda_rank_memory.zig` (160 lines):
//! `estimate` (`:9`), `tensorBytes` (`:34`) and `centered` (`:65`), with all
//! five inline walks mirrored.
//!
//! Labelled adaptations: `estimate` takes a `&Path` over the safe
//! [`HeaderStore`] (headers only, no `std.Io`/allocator); padding uses
//! `tensorfold_cuda::{nvfp4,fp8}::padded`; checked arithmetic returns
//! [`Error::Overflow`] where upstream propagates `std.math` overflow.

use std::path::Path;

use tensorfold_cuda::{fp8, nvfp4};
use tensorfold_safetensors::DType;

use crate::cuda_dense_split::{self, Error as SplitError};
use crate::cuda_prompt_wt::{Entry, HeaderStore, StoreError, host_only};

/// The module's refusals (upstream's inline error names plus store/overflow).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadRank,
    MissingTensor,
    UnexpectedTensor,
    UnsupportedQuantization,
    UnevenHeadSplit,
    UnevenExpertSplit,
    BadIndex,
    BadSafetensors,
    Io,
    Overflow,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadRank => "BadRank",
            Error::MissingTensor => "MissingTensor",
            Error::UnexpectedTensor => "UnexpectedTensor",
            Error::UnsupportedQuantization => "UnsupportedQuantization",
            Error::UnevenHeadSplit => "UnevenHeadSplit",
            Error::UnevenExpertSplit => "UnevenExpertSplit",
            Error::BadIndex => "BadIndex",
            Error::BadSafetensors => "BadSafetensors",
            Error::Io => "Io",
            Error::Overflow => "Overflow",
        })
    }
}

impl std::error::Error for Error {}

impl From<SplitError> for Error {
    fn from(e: SplitError) -> Error {
        match e {
            SplitError::MissingTensor => Error::MissingTensor,
            SplitError::UnexpectedTensor => Error::UnexpectedTensor,
            SplitError::UnsupportedQuantization => Error::UnsupportedQuantization,
            SplitError::UnevenHeadSplit => Error::UnevenHeadSplit,
            SplitError::UnevenExpertSplit => Error::UnevenExpertSplit,
            SplitError::InvalidEnvironment => Error::UnexpectedTensor,
            SplitError::BadIndex => Error::BadIndex,
            SplitError::BadSafetensors => Error::BadSafetensors,
            SplitError::Io => Error::Io,
            SplitError::Overflow => Error::Overflow,
        }
    }
}

impl From<StoreError> for Error {
    fn from(e: StoreError) -> Error {
        match e {
            StoreError::MissingTensor => Error::MissingTensor,
            StoreError::BadIndex => Error::BadIndex,
            StoreError::BadSafetensors => Error::BadSafetensors,
            StoreError::Io => Error::Io,
            StoreError::Overflow => Error::Overflow,
        }
    }
}

fn mul(a: u64, b: u64) -> Result<u64, Error> {
    a.checked_mul(b).ok_or(Error::Overflow)
}

fn add(a: u64, b: u64) -> Result<u64, Error> {
    a.checked_add(b).ok_or(Error::Overflow)
}

fn u64_of(v: usize) -> Result<u64, Error> {
    u64::try_from(v).map_err(|_| Error::Overflow)
}

/// The rank-local bytes of the checkpoint at `dir`, every shard the index
/// names read for its header alone.
///
/// Upstream: `cuda_rank_memory.zig:9  pub fn estimate`.
///
/// # Errors
/// [`Error::BadRank`] for a world but 1 or 2 or a rank outside it; header
/// store refusals; tensor/format refusals from [`tensor_bytes`].
pub fn estimate(dir: &Path, world: usize, rank: usize) -> Result<u64, Error> {
    if (world != 1 && world != 2) || rank >= world {
        return Err(Error::BadRank);
    }
    let store = HeaderStore::open(dir)?;
    let split = cuda_dense_split::applies(&store, world)?;
    let mut total: u64 = 0;
    for rel in store.shard_files()? {
        for (name, entry) in store.shard_entries(&rel)? {
            let bytes = tensor_bytes(&name, &entry, world, rank, split)?;
            total = total.checked_add(bytes).ok_or(Error::Overflow)?;
        }
    }
    Ok(total)
}

/// One tensor's conservative bytes for `rank` of `world` (upstream
/// `cuda_rank_memory.zig:34  tensorBytes`).
///
/// # Errors
/// [`Error::UnexpectedTensor`] for a malformed routed-expert weight;
/// split/dtype/arithmetic refusals propagated from the dense/head split.
pub fn tensor_bytes(
    name: &str,
    e: &Entry,
    world: usize,
    rank: usize,
    split: bool,
) -> Result<u64, Error> {
    let bytes = u64_of(e.end.checked_sub(e.begin).ok_or(Error::UnexpectedTensor)?)?;
    if host_only(name) {
        return Ok(0);
    }
    if split && let Some(cut) = cuda_dense_split::head_bytes(name, e, world)? {
        return Ok(cut);
    }
    if split
        && (e.dtype == DType::BF16 || e.dtype == DType::F8E4M3 || e.dtype == DType::U8)
        && e.rank == 2
        && let Some(axis) = cuda_dense_split::axis_of(name)
    {
        return cuda_dense_split::resident_bytes_for(e.dtype, e.dim(0), e.dim(1), axis, world)
            .map_err(Error::from);
    }
    if rank != 0 && name.contains(".mlp.shared_expert.") {
        return Ok(0);
    }
    if name.contains(".mlp.experts.") {
        if name.ends_with(".weight_scale_2") {
            return Ok(bytes);
        }
        if !name.ends_with(".weight") {
            return Ok(0);
        }
        let denom = 8u64.checked_mul(u64_of(world)?).ok_or(Error::Overflow)?;
        if e.dtype != DType::U8 || e.rank != 2 || bytes % denom != 0 {
            return Err(Error::UnexpectedTensor);
        }
        // NVFP4 device blocks hold 128 code words and 16 scale words; a
        // rank's whole experts average bytes / world.
        return mul(bytes / denom, 9);
    }
    if name.contains(".weight_scale") || name.ends_with(".input_scale") {
        return Ok(0);
    }
    if e.dtype == DType::F8E4M3 && e.rank == 2 && name.ends_with(".weight") {
        let codes = mul(u64_of(fp8::padded(e.dim(0)))?, u64_of(e.dim(1))?)?;
        return add(codes, codes / 32);
    }
    if e.dtype == DType::U8 && e.rank == 2 && name.ends_with(".weight") {
        let codes = mul(u64_of(nvfp4::padded(e.dim(0)))?, u64_of(e.dim(1))?)?;
        return add(codes, codes / 8);
    }
    if e.dtype == DType::BF16 && e.rank == 2 && name.ends_with(".weight") {
        if name.contains(".mlp.gate.") || name.contains(".shared_expert_gate.") {
            return Ok(bytes);
        }
        let codes = mul(u64_of(nvfp4::padded(e.dim(0)))?, u64_of(e.dim(1))?)?;
        return mul(codes, 2);
    }
    if e.dtype == DType::BF16 && centered(name) {
        return mul(bytes, 2);
    }
    Ok(bytes)
}

fn centered(name: &str) -> bool {
    for suffix in [
        ".hc_norm.weight",
        ".q_norm.weight",
        ".k_norm.weight",
        ".q_layernorm.weight",
        ".k_layernorm.weight",
        ".norm_key.weight",
        ".norm_query.weight",
        ".norm_conv.weight",
    ] {
        if name.ends_with(suffix) {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn u8_entry(n: usize, cols: usize) -> Entry {
        Entry {
            dtype: DType::U8,
            rank: 2,
            shape: [n, cols, 1, 1, 1],
            begin: 0,
            end: n * cols,
        }
    }

    /// Mirrors `cuda_rank_memory.zig:72`.
    #[test]
    fn rank_estimates_partition_routed_storage_while_retaining_replicated_and_rank_zero_shared_operators()
     {
        let e = u8_entry(640, 1280);
        let name = "model.language_model.layers.0.mlp.experts.0.gate_proj.weight";
        assert_eq!(
            tensor_bytes(name, &e, 2, 0, false),
            Ok(crate::cuda_modelopt_threads::packed_bytes(1, 320, 2560, 1) as u64)
        );
        assert_eq!(
            tensor_bytes(name, &e, 2, 0, false),
            tensor_bytes(name, &e, 2, 1, false)
        );
        let mut shared = e.clone();
        shared.dtype = DType::F8E4M3;
        shared.shape = [640, 2560, 1, 1, 1];
        shared.end = 640 * 2560;
        let shared_name = "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight";
        assert_eq!(
            tensor_bytes(shared_name, &shared, 2, 0, false),
            Ok(640 * 2560 * 33 / 32)
        );
        assert_eq!(tensor_bytes(shared_name, &shared, 2, 1, false), Ok(0));
        let norm = Entry {
            dtype: DType::BF16,
            rank: 1,
            shape: [256, 1, 1, 1, 1],
            begin: 0,
            end: 512,
        };
        assert_eq!(
            tensor_bytes(
                "model.language_model.layers.3.self_attn.q_norm.weight",
                &norm,
                2,
                1,
                false
            ),
            Ok(1024)
        );
        assert_eq!(
            tensor_bytes(
                "model.language_model.layers.0.linear_attn.norm.weight",
                &norm,
                2,
                1,
                false
            ),
            Ok(512)
        );
    }

    /// Mirrors `cuda_rank_memory.zig:89`.
    #[test]
    fn rank_estimates_under_the_dense_split_count_each_ranks_out_projection_output_rows_padded_as_bf16_packing_pads()
     {
        let out = Entry {
            dtype: DType::BF16,
            rank: 2,
            shape: [2560, 6144, 1, 1, 1],
            begin: 0,
            end: 2560 * 6144 * 2,
        };
        let names = [
            "model.language_model.layers.0.linear_attn.out_proj.weight",
            "model.language_model.layers.3.self_attn.o_proj.weight",
        ];
        for name in names {
            for rank in 0..2 {
                assert_eq!(tensor_bytes(name, &out, 2, rank, true), Ok(2560 * 3072 * 2));
            }
            assert_eq!(tensor_bytes(name, &out, 2, 0, false), Ok(2560 * 6144 * 2));
            assert_eq!(tensor_bytes(name, &out, 1, 0, false), Ok(2560 * 6144 * 2));
        }
        assert_eq!(
            tensor_bytes("mtp.layers.0.self_attn.o_proj.weight", &out, 2, 0, true),
            Ok(0)
        );
    }

    /// Mirrors `cuda_rank_memory.zig:100`.
    #[test]
    fn rank_estimates_under_the_head_split_count_each_ranks_in_projection_rows_conv_channels_and_gate_values()
     {
        let k = 2560;
        struct Part {
            name: &'static str,
            n: usize,
            kept: usize,
        }
        let delta = [
            Part {
                name: "in_proj_qkv",
                n: 10_240,
                kept: 5120,
            },
            Part {
                name: "in_proj_z",
                n: 6144,
                kept: 3072,
            },
            Part {
                name: "in_proj_b",
                n: 48,
                kept: 24,
            },
            Part {
                name: "in_proj_a",
                n: 48,
                kept: 24,
            },
        ];
        let attn = [
            Part {
                name: "q_proj",
                n: 12_288,
                kept: 6144,
            },
            Part {
                name: "k_proj",
                n: 512,
                kept: 256,
            },
            Part {
                name: "v_proj",
                n: 512,
                kept: 256,
            },
            Part {
                name: "indexer.index_qk_proj",
                n: 640,
                kept: 640,
            },
        ];
        for (parts, class, packed_rows) in [
            (&delta[..], "0.linear_attn.", 8320u64),
            (&attn[..], "3.self_attn.", 7296u64),
        ] {
            let mut split = [0u64; 2];
            for p in parts {
                let name = format!("model.language_model.layers.{class}{}.weight", p.name);
                let e = Entry {
                    dtype: DType::BF16,
                    rank: 2,
                    shape: [p.n, k, 1, 1, 1],
                    begin: 0,
                    end: p.n * k * 2,
                };
                for (rank, sum) in split.iter_mut().enumerate() {
                    let b = tensor_bytes(&name, &e, 2, rank, true).unwrap();
                    *sum += b;
                }
                // unsplit, each part is the whole tensor on every rank, padded on its own as today
                assert_eq!(
                    tensor_bytes(&name, &e, 2, 1, false),
                    Ok((nvfp4::padded(p.n) * k * 2) as u64)
                );
                assert!(tensor_bytes(&name, &e, 2, 0, true).unwrap() >= (p.kept * k * 2) as u64);
            }
            // the parts' shares sum to the stitched cut as one BF16 pack pads it: 8,240 rows to 8,320, 7,296 to itself
            for sum in split {
                assert_eq!(sum, packed_rows * k as u64 * 2);
            }
        }
        let conv = Entry {
            dtype: DType::BF16,
            rank: 3,
            shape: [10_240, 1, 4, 1, 1],
            begin: 0,
            end: 10_240 * 4 * 2,
        };
        let conv_name = "model.language_model.layers.0.linear_attn.conv1d.weight";
        for rank in 0..2 {
            assert_eq!(
                tensor_bytes(conv_name, &conv, 2, rank, true),
                Ok(5120 * 4 * 2)
            );
        }
        assert_eq!(
            tensor_bytes(conv_name, &conv, 2, 1, false),
            Ok(10_240 * 4 * 2)
        );
        let gates = Entry {
            dtype: DType::F32,
            rank: 1,
            shape: [48, 1, 1, 1, 1],
            begin: 0,
            end: 48 * 4,
        };
        for name in [
            "model.language_model.layers.0.linear_attn.A_log",
            "model.language_model.layers.0.linear_attn.dt_bias",
        ] {
            for rank in 0..2 {
                assert_eq!(tensor_bytes(name, &gates, 2, rank, true), Ok(24 * 4));
            }
            assert_eq!(tensor_bytes(name, &gates, 2, 0, false), Ok(48 * 4));
        }
        // the norms stay whole on both ranks, and the MTP head's layer is the draft's to price
        let norm = Entry {
            dtype: DType::BF16,
            rank: 1,
            shape: [128, 1, 1, 1, 1],
            begin: 0,
            end: 256,
        };
        assert_eq!(
            tensor_bytes(
                "model.language_model.layers.0.linear_attn.norm.weight",
                &norm,
                2,
                1,
                true
            ),
            Ok(256)
        );
        let q = Entry {
            dtype: DType::BF16,
            rank: 2,
            shape: [12_288, k, 1, 1, 1],
            begin: 0,
            end: 12_288 * k * 2,
        };
        assert_eq!(
            tensor_bytes("mtp.layers.0.self_attn.q_proj.weight", &q, 2, 0, true),
            Ok(0)
        );
    }

    /// Mirrors `cuda_rank_memory.zig:135`.
    #[test]
    fn shared_output_row_cuts_include_padded_gate_up_rows_and_full_input_down_rows_on_both_ranks() {
        let up = Entry {
            dtype: DType::BF16,
            rank: 2,
            shape: [640, 2560, 1, 1, 1],
            begin: 0,
            end: 640 * 2560 * 2,
        };
        let down = Entry {
            dtype: DType::BF16,
            rank: 2,
            shape: [2560, 640, 1, 1, 1],
            begin: 0,
            end: 2560 * 640 * 2,
        };
        for rank in 0..2 {
            assert_eq!(
                tensor_bytes(
                    "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight",
                    &up,
                    2,
                    rank,
                    true
                ),
                Ok(384 * 2560 * 2)
            );
            assert_eq!(
                tensor_bytes(
                    "model.language_model.layers.0.mlp.shared_expert.down_proj.weight",
                    &down,
                    2,
                    rank,
                    true
                ),
                Ok(1280 * 640 * 2)
            );
        }
    }

    /// Mirrors `cuda_rank_memory.zig:144`.
    #[test]
    fn nvfp4_dense_head_and_split_estimates_include_block_scales_and_128_row_padding() {
        // 130 rows pads to 256; k=2560 -> codes [130, 1280], scales [256, 160] = codes/8
        let head = u8_entry(130, 1280);
        assert_eq!(
            tensor_bytes("language_model.lm_head.weight", &head, 1, 0, false),
            Ok(256 * 1280 * 9 / 8)
        );
        let scale = Entry {
            dtype: DType::F8E4M3,
            rank: 2,
            shape: [130, 160, 1, 1, 1],
            begin: 0,
            end: 130 * 160,
        };
        assert_eq!(
            tensor_bytes("language_model.lm_head.weight_scale", &scale, 1, 0, false),
            Ok(0)
        );
        let scale2 = Entry {
            dtype: DType::F32,
            rank: 0,
            shape: [1, 1, 1, 1, 1],
            begin: 0,
            end: 4,
        };
        assert_eq!(
            tensor_bytes(
                "language_model.lm_head.weight_scale_2",
                &scale2,
                1,
                0,
                false
            ),
            Ok(0)
        );
        // TP=2 dense split for NVFP4 shared gate_proj (640 -> 320 -> padded 384) and out_proj (2560 -> 1280)
        let up_fp4 = u8_entry(640, 1280);
        let out_fp4 = u8_entry(2560, 3072);
        for rank in 0..2 {
            assert_eq!(
                tensor_bytes(
                    "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight",
                    &up_fp4,
                    2,
                    rank,
                    true
                ),
                Ok(384 * 1280 * 9 / 8)
            );
            assert_eq!(
                tensor_bytes(
                    "model.language_model.layers.0.linear_attn.out_proj.weight",
                    &out_fp4,
                    2,
                    rank,
                    true
                ),
                Ok(1280 * 3072 * 9 / 8)
            );
        }
        assert_eq!(
            tensor_bytes(
                "model.language_model.layers.0.linear_attn.out_proj.weight",
                &out_fp4,
                1,
                0,
                false
            ),
            Ok(2560 * 3072 * 9 / 8)
        );
    }

    #[test]
    fn port_added_estimate_sums_header_entries_and_refuses_bad_ranks() {
        let root = std::env::temp_dir().join(format!(
            "tensorfold-flashnext-rank-memory-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let header = r#"{"model.language_model.layers.0.linear_attn.q_norm.weight":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]},"mtp.layers.0.weight":{"dtype":"BF16","shape":[2],"data_offsets":[4,8]}}"#;
        let mut image = Vec::new();
        image.extend_from_slice(&(header.len() as u64).to_le_bytes());
        image.extend_from_slice(header.as_bytes());
        image.extend_from_slice(&[0u8; 8]);
        std::fs::write(root.join("model.safetensors"), &image).unwrap();
        std::fs::write(
            root.join("model.safetensors.index.json"),
            r#"{"weight_map":{"model.language_model.layers.0.linear_attn.q_norm.weight":"model.safetensors","mtp.layers.0.weight":"model.safetensors"}}"#,
        )
        .unwrap();
        // norm is 4 stored bytes (centered -> doubled at rank 0/1) and mtp is host-only
        assert_eq!(estimate(&root, 1, 0), Ok(8));
        assert_eq!(estimate(&root, 1, 1), Err(Error::BadRank));
        assert_eq!(estimate(&root, 3, 0), Err(Error::BadRank));
        let _ = std::fs::remove_dir_all(&root);
    }
}
