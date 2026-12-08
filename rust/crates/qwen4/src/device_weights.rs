//! Backend-neutral placement keeps lexical tables mapped and uploads each
//! projection in its stored weight format.
//!
//! Port of `zig/src/families/qwen4/device_weights.zig` (330 lines) — the
//! pure head: the centered-norm naming and the packed-table shard math.
//! The `Placed` placement struct (device_weights.zig:35-330) rides the
//! device chain as its backend surface lands.

use tensorfold_safetensors::Tensor;

/// The refusals the shard math raises (upstream's error set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShardError {
    Qwen4MoeTableShardShape,
    Qwen4LookupShape,
    Overflow,
}

impl std::fmt::Display for ShardError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            ShardError::Qwen4MoeTableShardShape => "Qwen4MoeTableShardShape",
            ShardError::Qwen4LookupShape => "Qwen4LookupShape",
            ShardError::Overflow => "Overflow",
        })
    }
}

impl std::error::Error for ShardError {}

/// Whether the norm's weight is centered (HF's gamma minus one) by its
/// name (upstream device_weights.zig:11 centeredNorm).
pub fn centered_norm(name: &str) -> bool {
    [
        ".pre_fc_norm_embedding.weight",
        ".pre_fc_norm_hidden.weight",
        ".hc_norm.weight",
        ".q_norm.weight",
        ".k_norm.weight",
        ".q_layernorm.weight",
        ".k_layernorm.weight",
        ".norm_key.weight",
        ".norm_query.weight",
        ".norm_conv.weight",
    ]
    .iter()
    .any(|tail| name.ends_with(tail))
}

/// The shard of a packed table holding row `id`; `first` is shard_0, whose
/// row count every shard shares (upstream device_weights.zig:18
/// packedShard).
pub fn packed_shard(first: &Tensor<'_>, id: usize, len: usize, parts: usize) -> Result<usize, ShardError> {
    if first.shape.len() != 2 || first.shape[0] == 0 || first.shape[1] != len {
        return Err(ShardError::Qwen4MoeTableShardShape);
    }
    let shard_id = id / first.shape[0];
    if shard_id >= parts {
        return Err(ShardError::Qwen4LookupShape);
    }
    Ok(shard_id)
}

/// Row `id`'s stored bytes in `part`, the shard `packed_shard` named for
/// it (upstream device_weights.zig:26 shardRow).
pub fn shard_row<'a>(
    first: &Tensor<'_>,
    part: &'a Tensor<'_>,
    id: usize,
    len: usize,
) -> Result<&'a [u8], ShardError> {
    if part.shape.len() != 2 || part.shape[0] != first.shape[0] || part.shape[1] != len {
        return Err(ShardError::Qwen4MoeTableShardShape);
    }
    let width = len
        .checked_mul(part.dtype.size())
        .ok_or(ShardError::Overflow)?;
    let start = (id % first.shape[0])
        .checked_mul(width)
        .ok_or(ShardError::Overflow)?;
    if start > part.data.len() || width > part.data.len() - start {
        return Err(ShardError::Qwen4MoeTableShardShape);
    }
    Ok(&part.data[start..][..width])
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_safetensors::dtype::DType;

    #[test]
    fn the_centered_norm_tails_are_named() {
        // upstream carries no test in the head; the walk pins the list
        assert!(centered_norm("model.layers.0.self_attn.q_norm.weight"));
        assert!(centered_norm("model.layers.0.linear_attn.norm_conv.weight"));
        assert!(centered_norm("model.hyper_connection_mixer.hc_norm.weight"));
        assert!(!centered_norm("model.layers.0.mlp.down_proj.weight"));
        assert!(!centered_norm("model.norm.weight"));
    }

    #[test]
    fn the_packed_shard_math_divides_and_bounds() {
        let first = Tensor {
            dtype: DType::BF16,
            shape: &[32, 4],
            data: &[0u8; 32 * 4 * 2],
        };
        // row 33 lives in shard 1 of 4
        assert_eq!(packed_shard(&first, 33, 4, 4), Ok(1));
        // past the parts refuses
        assert_eq!(packed_shard(&first, 200, 4, 4), Err(ShardError::Qwen4LookupShape));
        // a wrong width refuses
        assert_eq!(packed_shard(&first, 0, 5, 4), Err(ShardError::Qwen4MoeTableShardShape));
        // the row's bytes are its shard-local index times the row width
        let part = Tensor {
            dtype: DType::BF16,
            shape: &[32, 4],
            data: &[7u8; 32 * 4 * 2],
        };
        let row = shard_row(&first, &part, 33, 4).unwrap();
        assert_eq!(row.len(), 4 * 2);
        let at = (33 % first.shape[0]) * 8;
        assert_eq!(row, &part.data[at..][..8]);
        // a short part refuses
        let short = Tensor {
            dtype: DType::BF16,
            shape: &[32, 4],
            data: &[0u8; 8],
        };
        assert_eq!(shard_row(&first, &short, 1, 4), Err(ShardError::Qwen4MoeTableShardShape));
    }
}
