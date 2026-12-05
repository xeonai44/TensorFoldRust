//! The decode attention before M5: generated kernels rewritten to read the
//! simdgroup-matrix result layout, checked first.
//!
//! Port of `zig/src/families/nemotron/simd_attention.zig` (126 lines) — the
//! source rewriter over the generated attention kernels and the live layout
//! check. macOS-gated.

#![cfg(target_os = "macos")]

use tensorfold_metal::library::{CompileOptions, Library};
use tensorfold_metal::sync::{CommandBuffer, OwnedPass};
use tensorfold_metal::{Device, MTLResourceOptions, Queue};

/// Why the rewrite or the check refused (upstream simd_attention.zig's
/// error set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// The attention source does not fit the rewrite's marks.
    AttentionSource,
    /// The layout check's command buffer failed.
    GpuFailed,
    /// The tensor op's results are not in the simdgroup-matrix layout.
    AttentionLayout,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::AttentionSource => "the attention source does not fit the rewrite's marks",
            Error::GpuFailed => "the layout check's command buffer failed",
            Error::AttentionLayout => "the tensor op's results are not in the simdgroup-matrix layout",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for Error {}

/// A lane's results of a 16 x N op: rows fm and fm + 8 take the two halves,
/// columns fn + (i & 1) + 8 ((i >> 1) % (N / 8)) (upstream
/// simd_attention.zig:6  rewrites).
const REWRITES: [(&str, &str); 7] = [
    (
        "  const short fn = ((qid & 2) | (lane & 1)) * 4;\n",
        "  const short fn = ((lane & 8) >> 1) | ((lane & 1) << 1);\n",
    ),
    (
        "      const int key = kt + (i >> 3) * 16 + fn + (i & 3);\n      s[i] = key < ((i & 4) ? n1 : n0) ? S[i] * scale[0] : -INFINITY;\n",
        "      const int key = kt + fn + (i & 1) + 8 * ((i >> 1) % (TK / 8));\n      s[i] = key < ((i & (TK / 4)) ? n1 : n0) ? S[i] * scale[0] : -INFINITY;\n",
    ),
    (
        "{ if (i & 4) x1 = max(x1, s[i]); else x0 = max(x0, s[i]); }",
        "{ if (i & (TK / 4)) x1 = max(x1, s[i]); else x0 = max(x0, s[i]); }",
    ),
    (
        "fast::exp(s[i] - ((i & 4) ? nm1 : nm0));",
        "fast::exp(s[i] - ((i & (TK / 4)) ? nm1 : nm0));",
    ),
    (
        "      y0 += (p[b * 8] + p[b * 8 + 1]) + (p[b * 8 + 2] + p[b * 8 + 3]);\n      y1 += (p[b * 8 + 4] + p[b * 8 + 5]) + (p[b * 8 + 6] + p[b * 8 + 7]);\n",
        "      y0 += (p[b * 4] + p[b * 4 + 1]) + (p[b * 4 + 2] + p[b * 4 + 3]);\n      y1 += (p[TK / 4 + b * 4] + p[TK / 4 + b * 4 + 1]) + (p[TK / 4 + b * 4 + 2] + p[TK / 4 + b * 4 + 3]);\n",
    ),
    (
        "{ const float f = (i & 4) ? f1 : f0; Olo[i] *= f; }",
        "{ const float f = (i & (D / 4)) ? f1 : f0; Olo[i] *= f; }",
    ),
    (
        "  for (int q = 0; q < 16; q++) {\n    device float* dst = PO + (base + tile * 16 + fm + (q & 1) * 8) * D + (q >> 1) * 16 + fn;\n    *(device float4*)dst = float4(Olo[4 * q], Olo[4 * q + 1], Olo[4 * q + 2], Olo[4 * q + 3]);\n",
        "  for (int q = 0; q < D / 4; q++) {\n    device float* dst = PO + (base + tile * 16 + fm + (q / (D / 8)) * 8) * D + fn + 8 * (q % (D / 8));\n    *(device float2*)dst = float2(Olo[2 * q], Olo[2 * q + 1]);\n",
    ),
];

/// The attention source with its result indexing in the simdgroup-matrix
/// layout (upstream simd_attention.zig:34  rewrite).
pub fn rewrite(source: &str) -> Result<String, Error> {
    let mut text = source.to_string();
    for (from, to) in REWRITES {
        if text.matches(from).count() != 1 {
            return Err(Error::AttentionSource);
        }
        text = text.replacen(from, to, 1);
    }
    Ok(text)
}

/// The attention's score (16 x 64) and output (16 x 128) results, and the
/// tree tail's (16 x 32, threadgroup operands) (upstream
/// simd_attention.zig:37  check_source).
const CHECK_SOURCE: &str = r#"#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
[[kernel]] void tf_attn_layout(const device bfloat* X [[buffer(0)]], device int* OK [[buffer(1)]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr int TK = 64, D = 128;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ((device bfloat*)X, dextents<int32_t, 2>(D, 16));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK((device bfloat*)X, dextents<int32_t, 2>(D, TK));
  threadgroup half Ps[16 * TK];
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP(Ps, dextents<int32_t, 2>(TK, 16));
  constexpr auto dS = matmul2d_descriptor(16, TK, D, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto dO = matmul2d_descriptor(16, D, TK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<dS, execution_simdgroup> opS;
  matmul2d<dO, execution_simdgroup> opO;
  auto aQ = tQ.slice(0, 0);
  auto bK = tK.slice(0, 0);
  auto S = opS.template get_destination_cooperative_tensor<decltype(aQ), decltype(bK), float>();
  auto O = opO.template get_destination_cooperative_tensor<decltype(tP), decltype(bK), float>();
  const int fm = ((lane & 16) >> 2) | ((lane >> 1) & 3), fn = ((lane & 8) >> 1) | ((lane & 1) << 1);
  bool ok = true;
  for (int i = 0; i < TK / 2; i++) {
    auto at = S.get_multidimensional_index(i);
    ok = ok && at[1] == fm + ((i & (TK / 4)) ? 8 : 0) && at[0] == fn + (i & 1) + 8 * ((i >> 1) % (TK / 8));
  }
  for (int i = 0; i < D / 2; i++) {
    auto at = O.get_multidimensional_index(i);
    ok = ok && at[1] == fm + ((i & (D / 4)) ? 8 : 0) && at[0] == fn + (i & 1) + 8 * ((i >> 1) % (D / 8));
  }
  threadgroup bfloat KV[TK * D];
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tK32(KV, dextents<int32_t, 2>(D, 32));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tVh(KV, dextents<int32_t, 2>(D, TK));
  constexpr auto dS32 = matmul2d_descriptor(16, 32, D, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<dS32, execution_simdgroup> opS32;
  auto S32 = opS32.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK32), float>();
  for (int i = 0; i < 16; i++) {
    auto at = S32.get_multidimensional_index(i);
    ok = ok && at[1] == fm + ((i & 8) ? 8 : 0) && at[0] == fn + (i & 1) + 8 * ((i >> 1) % 4);
  }
  auto Ot = opO.template get_destination_cooperative_tensor<decltype(tP), decltype(tVh), float>();
  for (int i = 0; i < D / 2; i++) {
    auto at = Ot.get_multidimensional_index(i);
    ok = ok && at[1] == fm + ((i & (D / 4)) ? 8 : 0) && at[0] == fn + (i & 1) + 8 * ((i >> 1) % (D / 8));
  }
  OK[lane] = ok ? 1 : 0;
}
"#;

/// The layout the rewrite reads, checked on this GPU: Error::AttentionLayout
/// when its tensor ops lay results out otherwise (upstream
/// simd_attention.zig:93  check).
pub fn check(device: &Device, queue: &Queue) -> Result<(), Error> {
    tensorfold_metal::pool(|| {
        let lib = Library::from_source(device, CHECK_SOURCE, CompileOptions::mlx())
            .map_err(|_| Error::GpuFailed)?;
        let pipe = lib
            .pipeline(device, "tf_attn_layout", false)
            .map_err(|_| Error::GpuFailed)?;
        let shared = MTLResourceOptions::StorageModeShared;
        let x = device.buffer_with_options(128 * 64 * 2, shared);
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
            eprintln!("attention layout check failed: {msg}");
            return Err(Error::GpuFailed);
        }
        for chunk in ok.bytes().chunks_exact(4) {
            let v = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            if v != 1 {
                eprintln!(
                    "decode attention: the tensor op's results are not in the simdgroup-matrix layout on {}",
                    device.name()
                );
                return Err(Error::AttentionLayout);
            }
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel_sources;

    /// The rewrite finds every line it changes once in a generated attention
    /// kernel (upstream simd_attention.zig's test).
    #[test]
    fn the_rewrite_finds_every_line_it_changes_once() {
        for k in kernel_sources::ALL {
            if k.key.starts_with("attn_partial") {
                let text = rewrite(k.source).unwrap();
                assert!(!text.contains("(i & 4)"), "{}", k.key);
            }
        }
    }
}
