//! Parametric Metal 4 kernel synthesizer for TensorFold Myelin.
//!
//! Port of `zig/src/core/myelin/codegen.zig` (336 lines) and its upstream
//! codegen test: emits a specialized `tf_lane_reg` (+ `tf_lane_sums`) Metal
//! source for a layout and genome from the already-ported codegen templates.

use super::codegen_m1::{KERNEL_M1, KERNEL_M1_TN2, KERNEL_M1_TN4};
use super::codegen_mgt1::{KERNEL_SG_M_TN2, KERNEL_TN4};
use super::codegen_tiles::{KERNEL_RM2_TN2, KERNEL_RM_MULTI, KERNEL_SG_M, KERNEL_TN2};
use super::genome::Genome;
use crate::lane_projection::{Error as LayoutError, Layout, Output};

/// Error from `emitRegKernel` (`codegen.zig:12`).
#[derive(Debug, PartialEq)]
pub enum EmitError {
    Layout(LayoutError),
    UnsupportedMyelinLayout,
}

impl From<LayoutError> for EmitError {
    fn from(e: LayoutError) -> EmitError {
        EmitError::Layout(e)
    }
}

impl std::fmt::Display for EmitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EmitError::Layout(e) => write!(f, "layout error: {e}"),
            EmitError::UnsupportedMyelinLayout => write!(f, "unsupported myelin layout"),
        }
    }
}

impl std::error::Error for EmitError {}

/// Synthesizes a specialized `tf_lane_reg` (+ `tf_lane_sums`) Metal source for
/// layout `l` and genome `g` (`codegen.zig:11  pub fn emitRegKernel`).
pub fn emit_reg_kernel(l: &Layout<'_>, g: Genome) -> Result<String, EmitError> {
    l.validate()?;
    if !l.reg || (l.format.bits != 4 && l.format.bits != 8) || l.format.group != 64 {
        return Err(EmitError::UnsupportedMyelinLayout);
    }
    let cut = l.group_cut();
    let sk: usize = if g.sk_override > 0 {
        g.sk_override as usize
    } else {
        l.sk
    };
    let tiles = l.tiles();
    let mut out = String::new();
    out.push_str(
        "#include <metal_stdlib>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace metal;\nusing namespace mpp::tensor_ops;\n\n",
    );
    use std::fmt::Write as _;
    write!(
        out,
        "#define TF_N {}\n#define TF_K {}\n#define TF_BITS {}\n#define TF_GROUP 64\n#define TF_SK {}\n#define TF_G0 {}\n#define TF_GN {}\n#define TF_PF {}\n#define TF_RM {}\n#define TF_SGM {}\n#define TF_TN {}\n#define TF_SWIZZLE {}\n#define TF_TILES {}\n#define TF_YS {}\n#define TF_OUT {}\n\n",
        l.n,
        l.k,
        l.format.bits,
        sk,
        cut.0,
        cut.1,
        g.pf,
        g.rm,
        g.sg_m,
        g.tn,
        g.swizzle,
        tiles,
        l.y_stride.unwrap_or(l.n),
        if l.output == Output::F32 { "float" } else { "bfloat" },
    )
    .expect("write to String");
    if g.inline_sums {
        out.push_str("#define TF_INLINE_SUMS 1\n");
    }
    if g.compact_m1 {
        out.push_str("#define TF_COMPACT_M1 1\n");
    }
    if g.unroll > 1 {
        writeln!(out, "#define TF_UNROLL {}", g.unroll).expect("write to String");
    }
    if g.max_tg {
        writeln!(
            out,
            "#define TF_TG_ATTR [[max_total_threads_per_threadgroup({})]]",
            32 * sk * g.sg_m as usize
        )
        .expect("write to String");
    } else {
        out.push_str("#define TF_TG_ATTR\n");
    }

    out.push_str("inline int tf_tile(int j) {\n");
    let mut at: usize = 0;
    for &(r0, r1) in l.ranges {
        writeln!(out, "  if (j < {}) return {} + j - {};", at + r1, r0, at)
            .expect("write to String");
        at += r1;
    }
    out.push_str(if l.ranges.is_empty() {
        "  return j;\n}\n"
    } else {
        "  return 0;\n}\n"
    });

    out.push_str(COMMON_HELPERS);
    if g.sg_m > 1 && g.tn == 2 {
        out.push_str(KERNEL_SG_M_TN2);
    } else if g.sg_m > 1 {
        out.push_str(KERNEL_SG_M);
    } else if g.compact_m1 && g.tn == 4 {
        out.push_str(KERNEL_M1_TN4);
    } else if g.compact_m1 && g.tn == 2 {
        out.push_str(KERNEL_M1_TN2);
    } else if g.rm == 2 && g.tn == 2 {
        out.push_str(KERNEL_RM2_TN2);
    } else if g.tn == 4 {
        out.push_str(KERNEL_TN4);
    } else if g.tn == 2 {
        out.push_str(KERNEL_TN2);
    } else if g.rm > 1 {
        out.push_str(KERNEL_RM_MULTI);
    } else if g.compact_m1 {
        out.push_str(KERNEL_M1);
    } else {
        out.push_str(KERNEL_RM1);
    }
    out.push_str(SUMS_KERNEL);
    Ok(out)
}

const COMMON_HELPERS: &str = r##"constant constexpr int NT = 32, GS = 64, KG = TF_K / 64;
inline float tf_lane_xsum(const device bfloat* X, int m, int g, int M) {
  float acc = 0.0f;
  if (m < M) for (int i = 0; i < GS; i++) acc += float(X[(size_t)m * TF_K + g * GS + i]);
  return acc;
}
#if TF_BITS == 8
struct tf_reg_w { uint4 w[4]; uint4 q0, q1; };
constant constexpr int TF_REG_QUADS = 4;
inline tf_reg_w tf_fetch_w(const device uint4* wl, const device uint4* sbv, int g, int n) {
  return {{wl[(size_t)g * 128], wl[(size_t)g * 128 + 32], wl[(size_t)g * 128 + 64], wl[(size_t)g * 128 + 96]},
          sbv[((size_t)g * TF_N + n) / 4], sbv[((size_t)g * TF_N + n + 16) / 4]};
}
inline void tf_unpack_w(thread const tf_reg_w& cur, thread half2* b2, half2 bias) {
  #pragma unroll
  for (int w = 0; w < 8; w++) {
    const int e = 16 * (w & 1) + 2 * (w >> 1);
    const uint a = cur.w[w >> 1][2 * (w & 1)], c = cur.w[w >> 1][2 * (w & 1) + 1];
    b2[e] = as_type<half2>((a & 0xFFu) | ((a << 8) & 0x00FF0000u) | 0x64006400u) - bias;
    b2[e + 1] = as_type<half2>(((a >> 16) & 0xFFu) | ((a >> 8) & 0x00FF0000u) | 0x64006400u) - bias;
    b2[e + 8] = as_type<half2>((c & 0xFFu) | ((c << 8) & 0x00FF0000u) | 0x64006400u) - bias;
    b2[e + 9] = as_type<half2>(((c >> 16) & 0xFFu) | ((c >> 8) & 0x00FF0000u) | 0x64006400u) - bias;
  }
}
#else
struct tf_reg_w { uint4 w0, w1, q0, q1; };
constant constexpr int TF_REG_QUADS = 2;
inline tf_reg_w tf_fetch_w(const device uint4* wl, const device uint4* sbv, int g, int n) {
  return {wl[(size_t)g * 64], wl[(size_t)g * 64 + 32],
          sbv[((size_t)g * TF_N + n) / 4], sbv[((size_t)g * TF_N + n + 16) / 4]};
}
inline void tf_unpack_w(thread const tf_reg_w& cur, thread half2* b2, half2 bias) {
  #pragma unroll
  for (int w = 0; w < 8; w++) {
    const int e = 16 * (w & 1) + 2 * (w >> 1);
    const uint word = w < 4 ? cur.w0[w] : cur.w1[w - 4];
    const uint lo = word & 0x0F0F0F0Fu, hi = (word >> 4) & 0x0F0F0F0Fu;
    b2[e] = as_type<half2>((lo & 0x00FF00FFu) | 0x64006400u) - bias;
    b2[e + 1] = as_type<half2>((hi & 0x00FF00FFu) | 0x64006400u) - bias;
    b2[e + 8] = as_type<half2>(((lo >> 8) & 0x00FF00FFu) | 0x64006400u) - bias;
    b2[e + 9] = as_type<half2>(((hi >> 8) & 0x00FF00FFu) | 0x64006400u) - bias;
  }
}
#endif
inline uint2 tf_swizzle_tg(uint2 tg, uint2 ntg) {
#if TF_SWIZZLE > 1
  if (ntg.y <= 1) return tg;
  const uint linear = tg.y * ntg.x + tg.x;
  const uint S = (uint)TF_SWIZZLE;
  const uint band = linear / (ntg.x * S);
  const uint y0 = band * S;
  const uint bh = min(S, ntg.y - y0);
  const uint rem = linear - band * (ntg.x * S);
  return uint2(rem / bh, y0 + (rem % bh));
#else
  (void)ntg;
  return tg;
#endif
}
"##;

const KERNEL_RM1: &str = r##"#if TF_BITS == 8
struct tf_rm1_load { uint4 w[4]; uint4 q0, q1; float x0, x1; };
#define TF_RM1_CODES(wl, g) {wl[(size_t)(g) * 128], wl[(size_t)(g) * 128 + 32], wl[(size_t)(g) * 128 + 64], wl[(size_t)(g) * 128 + 96]}
#else
struct tf_rm1_load { uint4 w0, w1, q0, q1; float x0, x1; };
#define TF_RM1_CODES(wl, g) wl[(size_t)(g) * 64], wl[(size_t)(g) * 64 + 32]
#endif
inline tf_rm1_load tf_rm1_fetch(const device uint4* wl, const device uint4* sbv, const device float* XS, int g, int n, int m, int stride) {
  return {TF_RM1_CODES(wl, g), sbv[((size_t)g * TF_N + n) / 4], sbv[((size_t)g * TF_N + n + 16) / 4], XS[g * stride + m], XS[g * stride + m + 8]};
}
#ifdef TF_INLINE_SUMS
inline tf_rm1_load tf_rm1_fetch_tg(const device uint4* wl, const device uint4* sbv, const threadgroup float* XT, int g, int first, int n, int m) {
  return {TF_RM1_CODES(wl, g), sbv[((size_t)g * TF_N + n) / 4], sbv[((size_t)g * TF_N + n + 16) / 4], XT[(g - first) * 16 + m], XT[(g - first) * 16 + m + 8]};
}
#endif
TF_TG_ATTR
[[kernel]] void tf_lane_reg(const device bfloat* X [[buffer(0)]], const device uint4* W [[buffer(1)]],
    const device bfloat* SB [[buffer(2)]], const device int* mdims [[buffer(3)]], device TF_OUT* Y [[buffer(4)]],
    const device float* XS [[buffer(5)]], uint sgi [[simdgroup_index_in_threadgroup]],
    uint lanei [[thread_index_in_simdgroup]], uint2 tg_raw [[threadgroup_position_in_grid]]
#if TF_SWIZZLE > 1
    , uint2 ntg [[threadgroups_per_grid]]
#endif
    ) {
#if TF_SWIZZLE > 1
  const uint2 tg = tf_swizzle_tg(tg_raw, ntg);
#else
  const uint2 tg = tg_raw;
#endif
  const int r0 = int(tg.y) * 16, rows = mdims[0] - r0;
  if (rows <= 0) return;
  X += (size_t)r0 * TF_K;
  Y += (size_t)r0 * TF_YS;
  XS += r0;
  const int lane = int(lanei), ks = int(sgi), M = min(rows, 16), stride = mdims[1];
  const int tile = tf_tile(int(tg.x)), n0 = tile * NT;
  const int nb = 4 * (lane & 1) + 8 * ((lane >> 3) & 1), mb = ((lane >> 1) & 3) + 4 * ((lane >> 4) & 1);
  const int first = TF_G0 + (ks * TF_GN) / TF_SK, last = TF_G0 + ((ks + 1) * TF_GN) / TF_SK;
  constexpr auto desc = matmul2d_descriptor(16, NT, GS, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> a((device bfloat*)X, dextents<int32_t, 2>(TF_K, M));
  auto a0 = a.slice(0, 0);
  auto cb = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto P = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(cb)>, float>();
  thread half2* b2 = (thread half2*)&cb[0];
  const device uint4* wl = W + (size_t)tile * KG * 32 * TF_REG_QUADS + lane;
  const device uint4* sbv = (const device uint4*)SB;
  const half2 bias = half2(1024.0h);
  float C[16];
  for (int i = 0; i < 16; i++) C[i] = 0.0f;
#ifdef TF_INLINE_SUMS
  constexpr int TF_GPS = (TF_GN + TF_SK - 1) / TF_SK;
  threadgroup float xs_all[TF_SK * TF_GPS * 16];
  threadgroup float* XT = xs_all + ks * TF_GPS * 16;
  for (int p = lane; p < (last - first) * 16; p += 32) XT[p] = 0.0f;
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (int p = lane; p < (last - first) * M; p += 32) XT[(p / M) * 16 + p % M] = tf_lane_xsum(X, p % M, first + p / M, M);
  simdgroup_barrier(mem_flags::mem_threadgroup);
#define TF_RM1_FETCH(g) tf_rm1_fetch_tg(wl, sbv, XT, g, first, n0 + nb, mb)
#else
#define TF_RM1_FETCH(g) tf_rm1_fetch(wl, sbv, XS, g, n0 + nb, mb, stride)
#endif
#if TF_PF >= 1
  tf_rm1_load p0 = {};
  if (first < last) p0 = TF_RM1_FETCH(first);
#endif
#if TF_PF == 2
  tf_rm1_load p1 = {};
  if (first + 1 < last) p1 = TF_RM1_FETCH(first + 1);
#endif
#ifdef TF_UNROLL
  #pragma unroll(TF_UNROLL)
#endif
  for (int g = first; g < last; g++) {
#if TF_PF == 0
    const tf_rm1_load cur = TF_RM1_FETCH(g);
#else
    const tf_rm1_load cur = p0;
#endif
#if TF_BITS == 8
    for (int w = 0; w < 8; w++) {
      const int e = 16 * (w & 1) + 2 * (w >> 1);
      const uint wa = cur.w[w >> 1][2 * (w & 1)], wc = cur.w[w >> 1][2 * (w & 1) + 1];
      b2[e] = as_type<half2>((wa & 0xFFu) | ((wa << 8) & 0x00FF0000u) | 0x64006400u) - bias;
      b2[e + 1] = as_type<half2>(((wa >> 16) & 0xFFu) | ((wa >> 8) & 0x00FF0000u) | 0x64006400u) - bias;
      b2[e + 8] = as_type<half2>((wc & 0xFFu) | ((wc << 8) & 0x00FF0000u) | 0x64006400u) - bias;
      b2[e + 9] = as_type<half2>(((wc >> 16) & 0xFFu) | ((wc >> 8) & 0x00FF0000u) | 0x64006400u) - bias;
    }
#else
    for (int w = 0; w < 8; w++) {
      const int e = 16 * (w & 1) + 2 * (w >> 1);
      const uint word = w < 4 ? cur.w0[w] : cur.w1[w - 4], lo = word & 0x0F0F0F0Fu, hi = (word >> 4) & 0x0F0F0F0Fu;
      b2[e] = as_type<half2>((lo & 0x00FF00FFu) | 0x64006400u) - bias;
      b2[e + 1] = as_type<half2>((hi & 0x00FF00FFu) | 0x64006400u) - bias;
      b2[e + 8] = as_type<half2>(((lo >> 8) & 0x00FF00FFu) | 0x64006400u) - bias;
      b2[e + 9] = as_type<half2>(((hi >> 8) & 0x00FF00FFu) | 0x64006400u) - bias;
    }
#endif
#if TF_PF == 2
    p0 = p1;
    if (g + 2 < last) p1 = TF_RM1_FETCH(g + 2);
#elif TF_PF == 1
    if (g + 1 < last) p0 = TF_RM1_FETCH(g + 1);
#endif
    auto x = a.slice(g * GS, 0);
    op.run(x, cb, P);
    for (int j = 0; j < 4; j++) {
      const float s0 = as_type<float>(cur.q0[j] << 16), b0 = as_type<float>(cur.q0[j] & 0xFFFF0000u);
      const float s1 = as_type<float>(cur.q1[j] << 16), b1 = as_type<float>(cur.q1[j] & 0xFFFF0000u);
      C[j] = fma(s0, P[j], fma(b0, cur.x0, C[j]));
      C[4 + j] = fma(s0, P[4 + j], fma(b0, cur.x1, C[4 + j]));
      C[8 + j] = fma(s1, P[8 + j], fma(b1, cur.x0, C[8 + j]));
      C[12 + j] = fma(s1, P[12 + j], fma(b1, cur.x1, C[12 + j]));
    }
  }
#undef TF_RM1_FETCH
#if TF_SK > 1
  threadgroup float part[(TF_SK - 1) * 16 * 32];
  if (ks > 0) for (int i = 0; i < 16; i++) part[((ks - 1) * 16 + i) * 32 + lane] = C[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (ks == 0) for (int s2 = 1; s2 < TF_SK; s2++) for (int i = 0; i < 16; i++) C[i] += part[((s2 - 1) * 16 + i) * 32 + lane];
#endif
  if (ks == 0)
    for (int i = 0; i < 16; i++) {
      const int m = mb + 8 * ((i >> 2) & 1), n = n0 + nb + 16 * (i >> 3) + (i & 3);
      if (m < M && n < TF_N) Y[(size_t)m * TF_YS + n] = static_cast<TF_OUT>(C[i]);
    }
}
"##;

const SUMS_KERNEL: &str = r##"kernel void tf_lane_sums(const device bfloat* X [[buffer(0)]], constant int& rows [[buffer(1)]],
    device float* XS [[buffer(2)]], constant int& stride [[buffer(3)]], uint index [[thread_position_in_grid]]) {
  const int row = int(index) % stride, group = int(index) / stride;
  if (group >= KG) return;
  XS[index] = tf_lane_xsum(X, row, group, rows);
}
"##;


#[cfg(test)]
mod tests {
    use super::*;
    use crate::lane_projection::{Format, Layout};

    fn base_layout() -> Layout<'static> {
        Layout {
            n: 10240,
            k: 5120,
            format: Format { bits: 4, group: 64 },
            sk: 2,
            precompute_sums: true,
            reg: true,
            ..Layout::default()
        }
    }

    /// Mirrors `codegen.zig:310` test "myelin codegen emits valid Metal source
    /// for RM1, RM4, TN2, inline sums, and swizzle".
    #[test]
    fn myelin_codegen_emits_valid_metal_source_for_variants() {
        let base = base_layout();
        let s1 = emit_reg_kernel(
            &base,
            Genome {
                rm: 4,
                pf: 2,
                unroll: 2,
                swizzle: 4,
                max_tg: true,
                long_dispatch: true,
                ..Genome::default()
            },
        )
        .unwrap();
        assert!(s1.contains("#define TF_RM 4\n"));
        assert!(s1.contains("#define TF_SWIZZLE 4\n"));
        assert!(s1.contains("max_total_threads_per_threadgroup(64)"));
        assert!(s1.contains("float C[TF_RM][16];"));

        let s2 = emit_reg_kernel(
            &base,
            Genome {
                tn: 2,
                pf: 2,
                max_tg: true,
                ..Genome::default()
            },
        )
        .unwrap();
        assert!(s2.contains("#define TF_TN 2\n"));
        assert!(s2.contains("float C0[16], C1[16];"));

        let s3 = emit_reg_kernel(
            &base,
            Genome {
                inline_sums: true,
                ..Genome::default()
            },
        )
        .unwrap();
        assert!(s3.contains("#define TF_INLINE_SUMS 1\n"));

        let s4 = emit_reg_kernel(
            &base,
            Genome {
                sg_m: 2,
                tn: 2,
                pf: 1,
                swizzle: 4,
                ..Genome::default()
            },
        )
        .unwrap();
        assert!(s4.contains("w_shared[2][TF_SK * 32]"));

        let s5 = emit_reg_kernel(
            &base,
            Genome {
                tn: 4,
                pf: 1,
                ..Genome::default()
            },
        )
        .unwrap();
        assert!(s5.contains("float C[4][16];"));
    }

    /// Port-added: error handling, packed defines, tile ranges, template
    /// selection for every branch and float/output-stride options.
    #[test]
    fn myelin_codegen_layout_errors_and_branches() {
        let base = base_layout();
        let mut non_reg = base;
        non_reg.reg = false;
        assert_eq!(
            Err(EmitError::UnsupportedMyelinLayout),
            emit_reg_kernel(
                &non_reg,
                Genome {
                    ..Genome::default()
                }
            )
        );
        let mut bits5 = base;
        bits5.format.bits = 5;
        assert_eq!(
            Err(EmitError::UnsupportedMyelinLayout),
            emit_reg_kernel(
                &bits5,
                Genome {
                    ..Genome::default()
                }
            )
        );
        let mut grp = base;
        grp.format.group = 32;
        grp.k = 512;
        // Rust layout validation rejects reg layouts outside g64 before emit.
        assert!(matches!(
            emit_reg_kernel(
                &grp,
                Genome {
                    ..Genome::default()
                }
            ),
            Err(EmitError::Layout(_))
        ));
        let mut bad = base;
        bad.n = 100;
        assert!(matches!(
            emit_reg_kernel(
                &bad,
                Genome {
                    ..Genome::default()
                }
            ),
            Err(EmitError::Layout(_))
        ));

        // 8-bit plus compact_m1 selects m1_tn4/tn2 templates; fallthrough rm1.
        let mut b8 = base;
        b8.format.bits = 8;
        b8.output = Output::F32;
        b8.y_stride = Some(11264);
        let ranges = [(0usize, 2usize)];
        b8.ranges = &ranges;
        b8.groups = Some((1, 2));
        let s8 = emit_reg_kernel(
            &b8,
            Genome {
                compact_m1: true,
                tn: 4,
                unroll: 2,
                sk_override: 4,
                ..Genome::default()
            },
        )
        .unwrap();
        assert!(s8.contains("#define TF_BITS 8\n"));
        assert!(s8.contains("#define TF_SK 4\n"));
        assert!(s8.contains("#define TF_G0 1\n"));
        assert!(s8.contains("#define TF_GN 2\n"));
        assert!(s8.contains("#define TF_TILES 2\n"));
        assert!(s8.contains("#define TF_YS 11264\n"));
        assert!(s8.contains("#define TF_OUT float\n"));
        assert!(s8.contains("#define TF_COMPACT_M1 1\n"));
        assert!(s8.contains("#define TF_UNROLL 2\n"));
        assert!(s8.contains("  if (j < 2) return 0 + j - 0;\n  return 0;\n}\n"));
        assert!(s8.contains("#define TF_TG_ATTR\n"));
        assert!(s8.contains("tf_lane_sums"));

        let m1_tn2 = emit_reg_kernel(
            &base,
            Genome {
                compact_m1: true,
                tn: 2,
                ..Genome::default()
            },
        )
        .unwrap();
        let sg_m = emit_reg_kernel(
            &base,
            Genome {
                sg_m: 2,
                ..Genome::default()
            },
        )
        .unwrap();
        let rm2_tn2 = emit_reg_kernel(
            &base,
            Genome {
                rm: 2,
                tn: 2,
                ..Genome::default()
            },
        )
        .unwrap();
        let rm_multi = emit_reg_kernel(
            &base,
            Genome {
                rm: 4,
                ..Genome::default()
            },
        )
        .unwrap();
        assert_eq!(m1_tn2.matches("tf_lane_reg").count(), 1);
        assert_eq!(sg_m.matches("tf_lane_reg").count(), 1);
        assert_eq!(rm2_tn2.matches("tf_lane_reg").count(), 1);
        assert_eq!(rm_multi.matches("tf_lane_reg").count(), 1);
        assert_ne!(m1_tn2, sg_m);
        assert_ne!(sg_m, rm2_tn2);
    }
}
