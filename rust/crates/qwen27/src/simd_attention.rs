//! The tail attention before M5: results read in the simdgroup-matrix
//! layout, checked on the GPU first.
//!
//! Port of `zig/src/families/qwen27/simd_attention.zig` (123 lines) — the
//! source rewriter over the attention kernels and the live layout check.
//! macOS-gated.

#![cfg(target_os = "macos")]

use crate::runtime_sources as sources;
use tensorfold_metal::library::{CompileOptions, Library};
use tensorfold_metal::sync::{CommandBuffer, OwnedPass};
use tensorfold_metal::{Device, MTLResourceOptions, Queue};

/// Why the rewrite or the check refused (upstream simd_attention.zig's
/// error set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    AttentionSource,
    GpuFailed,
    AttentionLayout,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::AttentionSource => "the attention source does not fit the rewrite's marks",
            Error::GpuFailed => "the layout check's command buffer failed",
            Error::AttentionLayout => {
                "the tensor op's results are not in the simdgroup-matrix layout"
            }
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for Error {}

/// A lane's 16 x N results before M5: rows fm, fm + 8; columns
/// fn + (i & 1) + 8 ((i >> 1) % (N / 8)) (upstream simd_attention.zig:6
/// rewrites).
const REWRITES: [(&str, &str); 9] = [
    (
        "  const short fn = ((qid & 2) | (lane & 1)) * 4;\n",
        "  const short fn = ((lane & 8) >> 1) | ((lane & 1) << 1);\n",
    ),
    (
        "    for (int q = 0; q < 16; q++) {\n      const int row = fm + (q & 1) * 8;\n      if (row >= G) continue;\n      const auto src = POA + (baseA + row) * D + (q >> 1) * 16 + fn;\n      for (int j = 0; j < 4; j++) { Olo[4 * q + j] = src[j]; Ohi[4 * q + j] = src[128 + j]; }\n",
        "    for (int q = 0; q < 32; q++) {\n      const int row = fm + (q / 16) * 8;\n      if (row >= G) continue;\n      const auto src = POA + (baseA + row) * D + fn + 8 * (q % 16);\n      for (int j = 0; j < 2; j++) { Olo[2 * q + j] = src[j]; Ohi[2 * q + j] = src[128 + j]; }\n",
    ),
    (
        "      const int key = kt + (i >> 3) * 16 + fn + (i & 3);\n      s[i] = key < ((i & 4) ? n1 : n0) ? sraw[i] * scale[0] : -INFINITY;\n",
        "      const int key = kt + (i >> 4) * 32 + fn + (i & 1) + 8 * ((i >> 1) & 3);\n      s[i] = key < ((i & 8) ? n1 : n0) ? sraw[i] * scale[0] : -INFINITY;\n",
    ),
    (
        "{ if (i & 4) x1 = max(x1, s[i]); else x0 = max(x0, s[i]); }",
        "{ if (i & 8) x1 = max(x1, s[i]); else x0 = max(x0, s[i]); }",
    ),
    (
        "fast::exp(s[i] - ((i & 4) ? nm1 : nm0));",
        "fast::exp(s[i] - ((i & 8) ? nm1 : nm0));",
    ),
    (
        "      y0 += (p[b * 8] + p[b * 8 + 1]) + (p[b * 8 + 2] + p[b * 8 + 3]);\n      y1 += (p[b * 8 + 4] + p[b * 8 + 5]) + (p[b * 8 + 6] + p[b * 8 + 7]);\n",
        "      const int o = (b >> 1) * 16 + (b & 1) * 4;\n      y0 += (p[o] + p[o + 1]) + (p[o + 2] + p[o + 3]);\n      y1 += (p[o + 8] + p[o + 9]) + (p[o + 10] + p[o + 11]);\n",
    ),
    (
        "    for (int f = 0; f < TK / 16; f++)\n      for (int i = 0; i < 4; i++) {\n        myP[fm * TK + f * 16 + fn + i] = half(p[f * 8 + i]);\n        myP[(fm + 8) * TK + f * 16 + fn + i] = half(p[f * 8 + 4 + i]);\n      }\n",
        "    for (int i = 0; i < TK / 2; i++) myP[(fm + ((i & 8) ? 8 : 0)) * TK + (i >> 4) * 32 + fn + (i & 1) + 8 * ((i >> 1) & 3)] = half(p[i]);\n",
    ),
    (
        "{ const float f = (i & 4) ? f1 : f0; Olo[i] *= f; Ohi[i] *= f; }",
        "{ const float f = (i & 32) ? f1 : f0; Olo[i] *= f; Ohi[i] *= f; }",
    ),
    (
        "  for (int q = 0; q < 16; q++) {\n    device float* dst = PO + (base + fm + (q & 1) * 8) * D + (q >> 1) * 16 + fn;\n    *(device float4*)dst = float4(Olo[4 * q], Olo[4 * q + 1], Olo[4 * q + 2], Olo[4 * q + 3]);\n    *(device float4*)(dst + 128) = float4(Ohi[4 * q], Ohi[4 * q + 1], Ohi[4 * q + 2], Ohi[4 * q + 3]);\n",
        "  for (int q = 0; q < 32; q++) {\n    device float* dst = PO + (base + fm + (q / 16) * 8) * D + fn + 8 * (q % 16);\n    *(device float2*)dst = float2(Olo[2 * q], Olo[2 * q + 1]);\n    *(device float2*)(dst + 128) = float2(Ohi[2 * q], Ohi[2 * q + 1]);\n",
    ),
];

/// The attention source with the tail kernel's result indexing in the
/// simdgroup-matrix layout (upstream simd_attention.zig:40  rewrite).
pub fn rewrite(source: &str) -> Result<String, Error> {
    let begin = source
        .find("kernel void q27_attn_tail(")
        .ok_or(Error::AttentionSource)?;
    let end = begin
        + source[begin..]
            .find("kernel void q27_attn_merge(")
            .ok_or(Error::AttentionSource)?;
    let mut tail = source[begin..end].to_string();
    for (from, to) in REWRITES {
        if tail.matches(from).count() != 1 {
            return Err(Error::AttentionSource);
        }
        tail = tail.replacen(from, to, 1);
    }
    Ok(format!("{}{}{}", &source[..begin], tail, &source[end..]))
}

/// The tail kernel's ops (scores 16x32 over 256, outputs 16x128 over 64),
/// each element where it is read (upstream simd_attention.zig:49
/// check_source).
const CHECK_SOURCE: &str = r#"#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
[[kernel]] void tf_q27_attn_layout(const device bfloat* X [[buffer(0)]], device int* OK [[buffer(1)]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr int TK = 64, D = 256;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ((device bfloat*)X, dextents<int32_t, 2>(D, 16));
  threadgroup bfloat KV[32 * D];
  threadgroup half Ps[16 * TK];
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tK32(KV, dextents<int32_t, 2>(D, 32));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tVh(KV, dextents<int32_t, 2>(128, TK));
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP(Ps, dextents<int32_t, 2>(TK, 16));
  constexpr auto dS = matmul2d_descriptor(16, 32, D, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto dO = matmul2d_descriptor(16, 128, TK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<dS, execution_simdgroup> opS;
  matmul2d<dO, execution_simdgroup> opO;
  auto S = opS.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK32), float>();
  auto O = opO.template get_destination_cooperative_tensor<decltype(tP), decltype(tVh), float>();
  const int fm = ((lane & 16) >> 2) | ((lane >> 1) & 3), fn = ((lane & 8) >> 1) | ((lane & 1) << 1);
  bool ok = true;
  for (int i = 0; i < 16; i++) {
    auto at = S.get_multidimensional_index(i);
    ok = ok && at[1] == fm + ((i & 8) ? 8 : 0) && at[0] == fn + (i & 1) + 8 * ((i >> 1) & 3);
  }
  for (int i = 0; i < 64; i++) {
    auto at = O.get_multidimensional_index(i);
    ok = ok && at[1] == fm + ((i & 32) ? 8 : 0) && at[0] == fn + (i & 1) + 8 * ((i >> 1) % 16);
  }
  OK[lane] = ok ? 1 : 0;
}
"#;

/// The layout the rewrite reads, checked on this GPU:
/// Error::AttentionLayout when results lie otherwise (upstream
/// simd_attention.zig:93  check).
pub fn check(device: &Device, queue: &Queue) -> Result<(), Error> {
    tensorfold_metal::pool(|| {
        let lib = Library::from_source(device, CHECK_SOURCE, CompileOptions::mlx())
            .map_err(|_| Error::GpuFailed)?;
        let pipe = lib
            .pipeline(device, "tf_q27_attn_layout", false)
            .map_err(|_| Error::GpuFailed)?;
        let shared = MTLResourceOptions::StorageModeShared;
        let x = device.buffer_with_options(256 * 16 * 2, shared);
        let ok = device.buffer_with_options(32 * 4, shared);
        let cb = CommandBuffer::from_queue(queue);
        let pass = OwnedPass::compute(cb.clone());
        let enc = pass.encoder();
        enc.set_pipeline(&pipe);
        enc.set_buffer(&x, 0, 0);
        enc.set_buffer(&ok, 0, 1);
        enc.dispatch((32, 1, 1), (32, 1, 1));
        pass.end();
        cb.commit();
        cb.wait();
        if let Some(msg) = cb.failure() {
            eprintln!("qwen27 attention layout check failed: {msg}");
            return Err(Error::GpuFailed);
        }
        for chunk in ok.bytes().chunks_exact(4) {
            let v = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            if v != 1 {
                eprintln!(
                    "qwen27 attention: the tensor op's results are not in the simdgroup-matrix layout on {}",
                    device.name()
                );
                return Err(Error::AttentionLayout);
            }
        }
        Ok(())
    })
}

/// The attention library's text: the glue, kernel and io, the prompt part on
/// the tensor-unit path, the M5 rewrite otherwise (simd_attention.zig:82
/// library, as this port assembles it -- the paged and prompt-twin parts ride
/// the paging tranches).
///
/// # Errors
/// The rewrite's refusal.
pub fn library(units: bool) -> Result<String, Error> {
    if units {
        return Ok(format!(
            "{}{}{}{}",
            sources::GLUE,
            sources::ATTENTION_MPP,
            sources::ATTENTION_IO,
            sources::ATTENTION_PROMPT
        ));
    }
    rewrite(&format!(
        "{}{}{}",
        sources::GLUE,
        sources::ATTENTION_MPP,
        sources::ATTENTION_IO
    ))
}

/// `grouped` with Q27_JOIN: pack_b, the tail and the merges take a plan's
/// pairs (simd_attention.zig:106 joined).
///
/// # Errors
/// The library's.
pub fn joined(units: bool, group: u32, kv_heads: u32) -> Result<String, Error> {
    Ok(format!(
        "#define Q27_JOIN 1\n{}",
        grouped(&library(units)?, group, kv_heads)
    ))
}

/// The attention body behind the KV-group defines the kernel reads
/// (simd_attention.zig:98 grouped): the query heads a KV head and the KV
/// heads themselves.
pub fn grouped(body: &str, group: u32, kv_heads: u32) -> String {
    format!("#define Q27_G {group}\n#define Q27_KVH {kv_heads}\n{body}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime_sources as sources;

    /// The rewrite changes every M5-indexed line of the tail kernel once
    /// and leaves the other kernels alone (upstream simd_attention.zig's
    /// test).
    #[test]
    fn the_rewrite_changes_every_m5_indexed_line_once() {
        let source = sources::ATTENTION_MPP;
        let text = rewrite(source).unwrap();
        let begin = text.find("kernel void q27_attn_tail(").unwrap();
        let end = begin + text[begin..].find("kernel void q27_attn_merge(").unwrap();
        assert!(!text[begin..end].contains("(i & 4)"));
        assert!(!text[begin..end].contains("float4(Olo"));
        assert_eq!(&source[..begin], &text[..begin]);
        assert_eq!(&source[source.len() - (text.len() - end)..], &text[end..]);
    }

    /// The joined text is the join switch, the KV-group defines and the library.
    #[test]
    fn the_joined_text_leads_with_the_switches() {
        let text = joined(false, 6, 4).unwrap();
        assert!(text.starts_with("#define Q27_JOIN 1\n#define Q27_G 6\n#define Q27_KVH 4\n"));
        // the tensor-unit library keeps the prompt part
        let prompt = library(true).unwrap();
        assert!(prompt.contains("q27_attn_prompt"));
    }

    /// The KV-group defines precede the body, the geometry's own numbers.
    #[test]
    fn the_group_defines_precede_the_body() {
        let text = grouped("kernel void x() {}", 6, 4);
        assert!(text.starts_with("#define Q27_G 6\n#define Q27_KVH 4\nkernel void x"));
    }
}
