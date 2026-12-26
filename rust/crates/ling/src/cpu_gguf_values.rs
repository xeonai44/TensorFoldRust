//! Small source views and MLA reconstruction; only the six split MLA tensors
//! may become cached F32 matrices.
//!
//! Port of `zig/src/families/ling/cpu_gguf_values.zig` (78 lines), including
//! its host test.

use tensorfold_core::gguf as g;

use crate::cpu_gguf_rows::{self as q, Error};
use crate::cpu_gguf_views::{self as views, View};
use crate::gguf_names::Role;

/// Decode a small F32 source view at its role's exact shape.
///
/// Upstream: `cpu_gguf_values.zig:7  pub fn small`.
///
/// # Errors
/// Unsupported role/kind, shape mismatch or the decoder refusal.
pub fn small(v: &View<'_>, shape: &[usize]) -> Result<Vec<f32>, Error> {
    if v.tensor.kind != g::TensorKind::F32 {
        return Err(Error::UnsupportedLingGgufValueView);
    }
    let mut expected = [1usize; 3];
    let mut rank = v.name.rank as usize;
    match v.name.role {
        Role::Vector => expected[0] = v.name.dims[0] as usize,
        Role::PositiveExpDecay => {
            expected[0] = 16;
            rank = 1;
        }
        Role::Convolution => {
            for i in 0..3 {
                expected[i] = v.name.dims[2 - i] as usize;
            }
        }
        _ => return Err(Error::UnsupportedLingGgufValueView),
    }
    if shape.len() != rank || shape != &expected[..rank] {
        return Err(Error::BadLingGgufTensorShape);
    }
    let count = v.tensor.bytes.len() / 4;
    let mut out = vec![0f32; count];
    q::decode_tensor(&v.tensor, &mut out)?;
    Ok(out)
}

/// Reconstruct a transposed key tensor and its value tensor into `[h, 256, 512]`.
///
/// Upstream: `cpu_gguf_values.zig:31  pub fn joinMla`.
///
/// # Errors
/// [`Error::BadLingGgufTensorShape`] for wrong source shapes, or the
/// decoder refusal.
pub fn join_mla(key: &g::Tensor<'_>, value: &g::Tensor<'_>) -> Result<Vec<f32>, Error> {
    if key.rank != 3
        || value.rank != 3
        || key.shape[..3] != [128, 512, 16]
        || value.shape[..3] != [512, 128, 16]
    {
        return Err(Error::BadLingGgufTensorShape);
    }
    let count = 16 * 512 * 128;
    let mut k = vec![0f32; count];
    let mut v = vec![0f32; count];
    q::decode_tensor(key, &mut k)?;
    q::decode_tensor(value, &mut v)?;
    let mut result = vec![0f32; 16 * 256 * 512];
    for h in 0..16 {
        for n in 0..128 {
            for j in 0..512 {
                result[(h * 256 + n) * 512 + j] = k[(h * 512 + j) * 128 + n];
                result[(h * 256 + 128 + n) * 512 + j] = v[(h * 128 + n) * 512 + j];
            }
        }
    }
    Ok(result)
}

/// Decode each token id's embedding row into `output`.
///
/// Upstream: `cpu_gguf_values.zig:49  pub fn embedding`.
///
/// # Errors
/// Missing embedding tensor, shape refusal, token-id refusal or decode error.
pub fn embedding(d: &g::Document<'_>, ids: &[u32], output: &mut [f32]) -> Result<(), Error> {
    let t = d
        .get_tensor(b"token_embd.weight")
        .ok_or(Error::MissingLingGgufTensor)?;
    if output.len() != ids.len().checked_mul(1536).ok_or(Error::BadLingGgufTensorShape)? {
        return Err(Error::BadLingGgufTensorShape);
    }
    for id in ids {
        if *id >= 157_184 {
            return Err(Error::InvalidToken);
        }
    }
    for (i, &id) in ids.iter().enumerate() {
        let one = views::row(t, id as usize)?;
        q::decode_tensor(&one, &mut output[i * 1536..][..1536])?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_core::gguf::TensorKind;

    fn raw_f32_bytes(xs: &[f32]) -> Vec<u8> {
        xs.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// Mirrors `cpu_gguf_values.zig:57  test "split MLA views reconstruct each head without mixing key and value coordinates"`.
    #[test]
    fn split_mla_views_reconstruct_each_head() {
        let count = 16 * 512 * 128;
        let k: Vec<f32> = (0..count).map(|i| i as f32).collect();
        let v: Vec<f32> = (0..count).map(|i| -(i as f32)).collect();
        let kb = raw_f32_bytes(&k);
        let vb = raw_f32_bytes(&v);
        let key = g::Tensor {
            name: b"key",
            kind: TensorKind::F32,
            rank: 3,
            shape: [128, 512, 16, 1],
            offset: 0,
            len: count * 4,
            bytes: &kb,
        };
        let value = g::Tensor {
            name: b"value",
            kind: TensorKind::F32,
            rank: 3,
            shape: [512, 128, 16, 1],
            offset: 0,
            len: count * 4,
            bytes: &vb,
        };
        let joined = join_mla(&key, &value).unwrap();
        for h in 0..16 {
            for n in 0..128 {
                for j in 0..512 {
                    assert_eq!(
                        k[(h * 512 + j) * 128 + n],
                        joined[(h * 256 + n) * 512 + j]
                    );
                    assert_eq!(
                        v[(h * 128 + n) * 512 + j],
                        joined[(h * 256 + 128 + n) * 512 + j]
                    );
                }
            }
        }
        let bad = g::Tensor {
            shape: [127, 512, 16, 1],
            ..key
        };
        assert_eq!(
            Err(Error::BadLingGgufTensorShape),
            join_mla(&bad, &value).map(|_| ())
        );
    }
}
