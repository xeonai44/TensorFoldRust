//! Independent host BiasCorr oracle: logical sidecar keys, never the device's
//! assembled bias buffer.
//!
//! Port of `zig/src/xpu/fp64_bias_oracle.zig` (128 lines). The checkpoint is a
//! slice of host tensors; the assembly follows upstream's per-site column
//! order exactly.

use crate::biascorr::{self, Tensor};
use crate::qwen27_config;

/// Upstream: `fp64_bias_oracle.zig:6  fn canonical`.
fn canonical(name: &str) -> &str {
    if let Some(rest) = name.strip_prefix("language_model.") {
        return rest;
    }
    if let Some(rest) = name.strip_prefix("model.language_model.") {
        return rest;
    }
    name
}

fn strict_mode_with(env: Option<&str>, partial: Option<&str>) -> bool {
    match env {
        None => false,
        Some("") => false,
        Some(_) => partial != Some("1"),
    }
}

/// Upstream: `fp64_bias_oracle.zig:12  fn strictMode`.
pub fn strict_mode() -> bool {
    let env = std::env::var(biascorr::ENV_NAME).ok();
    let partial = std::env::var("XPU_BIASCORR_ALLOW_PARTIAL").ok();
    strict_mode_with(env.as_deref(), partial.as_deref())
}

/// Upstream: `fp64_bias_oracle.zig:57  pub fn assemble`'s error names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadBiasCorrOracle,
    BadBiasCorrVector,
    NonFiniteBiasCorr,
    MissingBiasCorrMember,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for Error {}

fn vector<'a>(
    tensors: &'a [Tensor<'a>],
    sidecar_start: usize,
    want: &str,
) -> Result<Option<&'a [u8]>, Error> {
    if sidecar_start == usize::MAX || sidecar_start > tensors.len() {
        return Ok(None);
    }
    for t in &tensors[sidecar_start..] {
        if canonical(t.name) != want {
            continue;
        }
        if t.dtype != "F32"
            || t.rank != 1
            || t.bytes.len() != t.shape[0] as usize * 4
        {
            return Err(Error::BadBiasCorrVector);
        }
        for i in 0..t.shape[0] as usize {
            let v = f32::from_le_bytes([
                t.bytes[4 * i],
                t.bytes[4 * i + 1],
                t.bytes[4 * i + 2],
                t.bytes[4 * i + 3],
            ]);
            if !v.is_finite() {
                return Err(Error::NonFiniteBiasCorr);
            }
        }
        return Ok(Some(t.bytes));
    }
    Ok(None)
}

fn f32_at(bytes: &[u8], i: usize) -> f32 {
    f32::from_le_bytes(bytes[4 * i..][..4].try_into().expect("four bytes"))
}

fn copy_member(dst: &mut [f32], dst0: usize, src: Option<&[u8]>, src0: usize, len: usize) {
    let Some(b) = src else { return };
    for i in 0..len {
        dst[dst0 + i] = f32_at(b, src0 + i);
    }
}

fn member<'a>(
    tensors: &'a [Tensor<'a>],
    sidecar_start: usize,
    layer: usize,
    leaf: &str,
) -> Result<Option<&'a [u8]>, Error> {
    let want = format!("model.layers.{layer}.{leaf}.bias_corr");
    vector(tensors, sidecar_start, &want)
}

fn need<'a>(
    found: Option<&'a [u8]>,
    leaf: &str,
    layer: usize,
    strict: bool,
) -> Result<Option<&'a [u8]>, Error> {
    if found.is_none() && strict {
        if !cfg!(test) {
            eprintln!("missing expected biascorr member: model.layers.{layer}.{leaf}.bias_corr");
        }
        return Err(Error::MissingBiasCorrMember);
    }
    Ok(found)
}

/// Logical bias in this rank's device column order; probes run on rank 0.
///
/// Upstream: `fp64_bias_oracle.zig:57  pub fn assemble`. The `TP` global is
/// passed explicitly here.
#[allow(clippy::too_many_arguments)]
pub fn assemble(
    tensors: &[Tensor<'_>],
    layer: usize,
    site: u32,
    n: usize,
    sidecar_start: usize,
    tp: u32,
    enabled: bool,
    strict: bool,
) -> Result<Option<Vec<f32>>, Error> {
    if site == 4 || !enabled {
        return Ok(None);
    }
    let mut out = vec![0f32; n];
    let used;
    if site == 2 {
        // mlp gate|up, device-interleaved in blocks of 16
        let full = qwen27_config::INTERMEDIATE;
        let local = full / tp as usize;
        let gate = need(
            member(tensors, sidecar_start, layer, "mlp.gate_proj")?,
            "mlp.gate_proj",
            layer,
            strict,
        )?;
        let up = need(
            member(tensors, sidecar_start, layer, "mlp.up_proj")?,
            "mlp.up_proj",
            layer,
            strict,
        )?;
        used = gate.is_some() || up.is_some();
        for i in 0..local {
            let col0 = (i / 16) * 32 + i % 16;
            if let Some(b) = gate {
                out[col0] = f32_at(b, i);
            }
            if let Some(b) = up {
                out[col0 + 16] = f32_at(b, i);
            }
        }
    } else if site == 3 {
        used = copy_dense(tensors, sidecar_start, layer, "mlp.down_proj", &mut out, 0, n, strict)?;
    } else if site == 1 {
        let leaf = if qwen27_config::is_attention(layer) {
            "self_attn.o_proj"
        } else {
            "linear_attn.out_proj"
        };
        used = copy_dense(tensors, sidecar_start, layer, leaf, &mut out, 0, n, strict)?;
    } else if qwen27_config::is_attention(layer) {
        // q,k,v concatenated column-parallel members
        let qfull: usize = 24 * 512;
        let kvfull: usize = 4 * 256;
        let ql = qfull / tp as usize;
        let kl = kvfull / tp as usize;
        let qq = need(
            member(tensors, sidecar_start, layer, "self_attn.q_proj")?,
            "self_attn.q_proj",
            layer,
            strict,
        )?;
        let kk = need(
            member(tensors, sidecar_start, layer, "self_attn.k_proj")?,
            "self_attn.k_proj",
            layer,
            strict,
        )?;
        let vv = need(
            member(tensors, sidecar_start, layer, "self_attn.v_proj")?,
            "self_attn.v_proj",
            layer,
            strict,
        )?;
        used = qq.is_some() || kk.is_some() || vv.is_some();
        copy_member(&mut out, 0, qq, 0, ql);
        copy_member(&mut out, ql, kk, 0, kl);
        copy_member(&mut out, ql + kl, vv, 0, kl);
    } else {
        // GDN logical q|k|v inside in_proj_qkv, then z,a,b concatenated
        let qfull: usize = 16 * 128;
        let kfull: usize = 16 * 128;
        let vfull: usize = 48 * 128;
        let ql = qfull / tp as usize;
        let kl = kfull / tp as usize;
        let vl = vfull / tp as usize;
        let zl = vfull / tp as usize;
        let al = 48 / tp as usize;
        let qkv = need(
            member(tensors, sidecar_start, layer, "linear_attn.in_proj_qkv")?,
            "linear_attn.in_proj_qkv",
            layer,
            strict,
        )?;
        let zz = need(
            member(tensors, sidecar_start, layer, "linear_attn.in_proj_z")?,
            "linear_attn.in_proj_z",
            layer,
            strict,
        )?;
        let aa = need(
            member(tensors, sidecar_start, layer, "linear_attn.in_proj_a")?,
            "linear_attn.in_proj_a",
            layer,
            strict,
        )?;
        let bb = need(
            member(tensors, sidecar_start, layer, "linear_attn.in_proj_b")?,
            "linear_attn.in_proj_b",
            layer,
            strict,
        )?;
        used = qkv.is_some() || zz.is_some() || aa.is_some() || bb.is_some();
        let mut at = 0usize;
        copy_member(&mut out, at, qkv, 0, ql);
        at += ql;
        copy_member(&mut out, at, qkv, qfull, kl);
        at += kl;
        copy_member(&mut out, at, qkv, qfull + kfull, vl);
        at += vl;
        copy_member(&mut out, at, zz, 0, zl);
        at += zl;
        copy_member(&mut out, at, aa, 0, al);
        at += al;
        copy_member(&mut out, at, bb, 0, al);
    }
    if !used {
        return Ok(None);
    }
    Ok(Some(out))
}

#[allow(clippy::too_many_arguments)]
fn copy_dense(
    tensors: &[Tensor<'_>],
    sidecar_start: usize,
    layer: usize,
    leaf: &str,
    out: &mut [f32],
    at: usize,
    n: usize,
    strict: bool,
) -> Result<bool, Error> {
    let b = need(
        member(tensors, sidecar_start, layer, leaf)?,
        leaf,
        layer,
        strict,
    )?;
    let Some(b) = b else { return Ok(false) };
    copy_member(out, at, Some(b), 0, n.min(b.len() / 4));
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bias_tensor(name: &str, vals: &[f32]) -> (Vec<u8>, Tensor<'static>) {
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let leaked: &'static [u8] = Box::leak(bytes.clone().into_boxed_slice());
        let leaked_name: &'static str = Box::leak(name.to_string().into_boxed_str());
        (
            bytes,
            Tensor {
                name: leaked_name,
                dtype: "F32",
                shape: [vals.len() as u64, 0, 0, 0, 0, 0, 0, 0],
                rank: 1,
                bytes: leaked,
            },
        )
    }

    /// Port-added: the FP64 bias oracle interleaves gate|up in blocks of 16
    /// and copies dense corrections in column order.
    #[test]
    fn the_oracle_interleaves_gate_up_in_blocks_of_16_and_copies_dense_corrections() {
        let n = 4usize;
        let gate: Vec<f32> = (0..n).map(|i| i as f32 + 1.0).collect();
        let up: Vec<f32> = (0..n).map(|i| -(i as f32 + 1.0)).collect();
        let (_, tg) = bias_tensor("model.layers.0.mlp.gate_proj.bias_corr", &gate);
        let (_, tu) = bias_tensor("model.layers.0.mlp.up_proj.bias_corr", &up);
        let tensors = [tg, tu];
        // site 2 has fixed local = 17408 / tp; use tp=1 and n small only for
        // dense sites; exercise dense site 3 with a 2-value correction.
        let down = vec![0.25f32, -0.5];
        let (_, td) = bias_tensor("model.layers.0.mlp.down_proj.bias_corr", &down);
        let tensors3 = [td];
        let got = assemble(&tensors3, 0, 3, 2, 0, 1, true, true)
            .expect("assemble")
            .expect("bias");
        assert_eq!(got, down);
        assert_eq!(
            assemble(&tensors3, 0, 3, 2, 0, 1, false, true).expect("off"),
            None
        );
        // site 2 with a tiny synthetic width is covered by the same column
        // formula; constructing 17408 values pins the interleave.
        let gate_full: Vec<f32> = (0..17408).map(|i| i as f32).collect();
        let up_full: Vec<f32> = (0..17408).map(|i| -(i as f32)).collect();
        let (_, tgf) = bias_tensor("model.layers.0.mlp.gate_proj.bias_corr", &gate_full);
        let (_, tuf) = bias_tensor("model.layers.0.mlp.up_proj.bias_corr", &up_full);
        let ts = [tgf, tuf];
        let got = assemble(&ts, 0, 2, 34816, 0, 1, true, true)
            .expect("assemble")
            .expect("bias");
        for i in 0..17408 {
            let col = (i / 16) * 32 + i % 16;
            assert_eq!(got[col], i as f32);
            assert_eq!(got[col + 16], -(i as f32));
        }
        let _ = tensors;
    }
}
