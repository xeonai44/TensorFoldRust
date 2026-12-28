//! Live Metal 4 Op-Fusion Megakernel Synthesizer & 0-ULP Block-Oracle GPU
//! Verifier.
//!
//! Host subset of `zig/src/core/myelin/fusion.zig` (480 lines): `FusionPass`
//! names and width resolution, `FusionProof` record/note/deinit, proof JSON
//! rendering, deterministic BF16 input fill, 4-sample median, and the
//! four oracle/fused Metal source templates with width substitution. Device
//! `runFusionProof` compilation, GPU buffers, 0-ULP comparison and A-B-B-A
//! timing loops stay device gaps.

use super::policy::copy_trunc;
use super::policy::write_json_string;

/// `fusion.zig:8  pub const FusionPass`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum FusionPass {
    #[default]
    FuseAddNormXs = 0,
    FuseSiluMulXs = 1,
}

impl FusionPass {
    /// `fusion.zig:12  pub fn fromName`.
    #[must_use]
    pub fn from_name(s: &str) -> Option<FusionPass> {
        if s == "fuse_add_norm_xs" {
            Some(FusionPass::FuseAddNormXs)
        } else if s == "fuse_silu_mul_xs" {
            Some(FusionPass::FuseSiluMulXs)
        } else {
            None
        }
    }

    /// The pass's upstream id / enum tag name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            FusionPass::FuseAddNormXs => "fuse_add_norm_xs",
            FusionPass::FuseSiluMulXs => "fuse_silu_mul_xs",
        }
    }
}

/// Width fallback and multiple-of-64 gate used by `runFusionProof`
/// (`fusion.zig:52  pub fn runFusionProof`).
#[must_use]
pub fn run_width(pass: FusionPass, width: u32) -> u32 {
    let valid = width >= 64 && width % 64 == 0;
    match pass {
        FusionPass::FuseAddNormXs => {
            if valid {
                width
            } else {
                5120
            }
        }
        FusionPass::FuseSiluMulXs => {
            if valid {
                width
            } else {
                17408
            }
        }
    }
}

/// `fusion.zig:19  pub const FusionProof`.
#[derive(Clone, Debug)]
pub struct FusionProof {
    pub ok: bool,
    pub pass_id: &'static str,
    pub width: u32,
    pub compile_ms: f64,
    pub oracle_dispatches: u32,
    pub fused_dispatches: u32,
    pub oracle_us: f64,
    pub fused_us: f64,
    pub gain_pct: f64,
    pub bit_exact: bool,
    pub max_abs_err: f32,
    pub oracle_tgem: u32,
    pub fused_tgem: u32,
    pub fused_occ: u32,
    pub code_sha256: [u8; 64],
    pub tx_id: u64,
    pub source_owned: Option<String>,
    pub note_buf: [u8; 160],
    pub note_len: u8,
}

impl Default for FusionProof {
    fn default() -> FusionProof {
        FusionProof {
            ok: false,
            pass_id: "",
            width: 0,
            compile_ms: 0.0,
            oracle_dispatches: 0,
            fused_dispatches: 1,
            oracle_us: 0.0,
            fused_us: 0.0,
            gain_pct: 0.0,
            bit_exact: false,
            max_abs_err: 0.0,
            oracle_tgem: 0,
            fused_tgem: 0,
            fused_occ: 0,
            code_sha256: [b'0'; 64],
            tx_id: 0,
            source_owned: None,
            note_buf: [0; 160],
            note_len: 0,
        }
    }
}

impl FusionProof {
    /// `fusion.zig:42  pub fn deinit`.
    pub fn deinit(&mut self) {
        self.source_owned = None;
    }

    /// `fusion.zig:46  pub fn setNote`.
    pub fn set_note(&mut self, s: &str) {
        copy_trunc(&mut self.note_buf, &mut self.note_len, s.as_bytes());
    }

    #[must_use]
    pub fn note(&self) -> &[u8] {
        &self.note_buf[..usize::from(self.note_len).min(self.note_buf.len())]
    }
}

/// `fusion.zig:346  pub fn renderProofJson`.
#[must_use]
pub fn render_proof_json(p: &FusionProof) -> String {
    let mut o = format!(
        "{{\"ok\":{},\"pass_id\":\"{}\",\"width\":{},\"compile_ms\":{:.1},\"oracle_dispatches\":{},\"fused_dispatches\":{},\"oracle_us\":{:.2},\"fused_us\":{:.2},\"gain_pct\":{:.2},\"bit_exact\":{},\"oracle_tgem\":{},\"fused_tgem\":{},\"fused_occ\":{},\"tx_id\":{},\"code_sha256\":\"{}\",\"note\":",
        p.ok,
        p.pass_id,
        p.width,
        p.compile_ms,
        p.oracle_dispatches,
        p.fused_dispatches,
        p.oracle_us,
        p.fused_us,
        p.gain_pct,
        p.bit_exact,
        p.oracle_tgem,
        p.fused_tgem,
        p.fused_occ,
        p.tx_id,
        String::from_utf8_lossy(&p.code_sha256)
    );
    write_json_string(&mut o, p.note());
    o.push('}');
    o
}

/// `fusion.zig:360  fn fillBf16`.
pub fn fill_bf16(bytes: &mut [u8], seed: u64) {
    let mut s = seed;
    for chunk in bytes.chunks_exact_mut(2) {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let unit = ((((s >> 40) & 0xFFFF) as f32) / 32768.0) - 1.0;
        let bits = (unit * 0.75f32).to_bits();
        let v = (bits >> 16) as u16;
        chunk.copy_from_slice(&v.to_le_bytes());
    }
}

/// `fusion.zig:371  fn median4`.
#[must_use]
pub fn median4(v: [f64; 4]) -> f64 {
    let mut s = v;
    s.sort_by(|a, b| a.total_cmp(b));
    0.5 * (s[1] + s[2])
}

const ORACLE_ADD_NORM_TMPL: &str = r##"#include <metal_stdlib>
using namespace metal;
constant constexpr int K = {d};
kernel void oracle_add(const device bfloat* H [[buffer(0)]], const device bfloat* R [[buffer(1)]], device bfloat* HO [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  const int idx = int(gid.y) * K + int(gid.x);
  HO[idx] = bfloat(float(H[idx]) + float(R[idx]));
}
kernel void oracle_rms_norm(const device bfloat* HO [[buffer(0)]], const device bfloat* Wt [[buffer(1)]], const constant float* eps [[buffer(2)]], device bfloat* XO [[buffer(3)]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint3 tid [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]]) {
  constexpr int E = 16; constexpr int TPG = K / E;
  threadgroup float red[TPG / 32];
  const int base = int(tgid.y) * K + int(tid.x) * E;
  float hv[E]; float ss = 0.0f;
  for (int i = 0; i < E; i++) { hv[i] = float(HO[base + i]); ss = fma(hv[i], hv[i], ss); }
  ss = simd_sum(ss);
  if (lane == 0) red[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f; for (int i = 0; i < TPG / 32; i++) total += red[i];
  const float inv = metal::rsqrt(total / float(K) + eps[0]);
  for (int i = 0; i < E; i++) XO[base + i] = bfloat(float(Wt[int(tid.x) * E + i]) * (hv[i] * inv));
}
kernel void oracle_xsum(const device bfloat* X [[buffer(0)]], const device int32_t* dims [[buffer(1)]], device float* XS [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  const int M = dims[0], MP = dims[1];
  if (int(gid.y) >= M) { XS[int(gid.x) * MP + int(gid.y)] = 0.0f; return; }
  const int base = int(gid.y) * K + int(gid.x) * 64;
  float acc = 0.0f; for (int i = 0; i < 64; i++) acc += float(X[base + i]);
  XS[int(gid.x) * MP + int(gid.y)] = acc;
}"##;

const FUSED_ADD_NORM_TMPL: &str = r##"#include <metal_stdlib>
using namespace metal;
constant constexpr int K = {d};
kernel void myelin_fused_add_norm_xs(const device bfloat* H [[buffer(0)]], const device bfloat* R [[buffer(1)]], const device bfloat* Wt [[buffer(2)]], const constant float* eps [[buffer(3)]], const device int32_t* dims [[buffer(4)]], device bfloat* HO [[buffer(5)]], device bfloat* XO [[buffer(6)]], device float* XS [[buffer(7)]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint3 tid [[thread_position_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]]) {
  const uint t = tid.x, m = tgid.y;
  const int M = dims[0], MP = dims[1];
  constexpr int E = 16; constexpr int TPG = K / E;
  threadgroup float red[TPG / 32];
  if (int(m) >= M) { if ((t & 3) == 0) XS[(t >> 2) * MP + m] = 0.0f; return; }
  const int base = int(m) * K + int(t) * E;
  float hv[E]; float ss = 0.0f;
  for (int i = 0; i < E; i++) {
    bfloat h = bfloat(float(H[base + i]) + float(R[base + i]));
    HO[base + i] = h; hv[i] = float(h); ss = fma(hv[i], hv[i], ss);
  }
  ss = simd_sum(ss);
  if (lane == 0) red[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f; for (int i = 0; i < TPG / 32; i++) total += red[i];
  const float inv = metal::rsqrt(total / float(K) + eps[0]);
  float xv[E];
  for (int i = 0; i < E; i++) {
    const bfloat x = bfloat(float(Wt[int(t) * E + i]) * (hv[i] * inv));
    XO[base + i] = x; xv[i] = float(x);
  }
  float gs = 0.0f;
  for (uint turn = 0; turn < 4; turn++) {
    if ((t & 3) == turn) for (int i = 0; i < E; i++) gs += xv[i];
    gs = simd_shuffle(gs, ushort((lane & ~3u) | turn));
  }
  if ((t & 3) == 0) XS[(t >> 2) * MP + m] = gs;
}"##;

const ORACLE_SILU_TMPL: &str = r##"#include <metal_stdlib>
using namespace metal;
constant constexpr int N = {d};
kernel void oracle_silu_mul(const device bfloat* GATE [[buffer(0)]], const device bfloat* UP [[buffer(1)]], device bfloat* HOUT [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  const int e = int(gid.y) * N + int(gid.x);
  const int fused = int(gid.y) * 2 * N + int(gid.x);
  const float gf = float(GATE[fused]);
  HOUT[e] = bfloat(gf / (1.0f + metal::exp(-gf)) * float(UP[fused]));
}
kernel void oracle_silu_xs(const device bfloat* X [[buffer(0)]], const device int32_t* dims [[buffer(1)]], device float* XS [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  const int M = dims[0], MP = dims[1];
  if (int(gid.y) >= M) { XS[int(gid.x) * MP + int(gid.y)] = 0.0f; return; }
  const int base = int(gid.y) * N + int(gid.x) * 64;
  float acc = 0.0f; for (int i = 0; i < 64; i++) acc += float(X[base + i]);
  XS[int(gid.x) * MP + int(gid.y)] = acc;
}"##;

const FUSED_SILU_TMPL: &str = r##"#include <metal_stdlib>
using namespace metal;
constant constexpr int N = {d};
kernel void myelin_fused_silu_xs(const device bfloat* GATE [[buffer(0)]], const device bfloat* UP [[buffer(1)]], const device int32_t* dims [[buffer(2)]], device bfloat* HOUT [[buffer(3)]], device float* XS [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
  const int g = int(gid.x), m = int(gid.y);
  const int M = dims[0], MP = dims[1];
  if (m >= M) { XS[g * MP + m] = 0.0f; return; }
  const int base = m * N + g * 64;
  const int fbase = m * 2 * N + g * 64;
  float acc = 0.0f;
  for (int i = 0; i < 64; i++) {
    const float gf = float(GATE[fbase + i]);
    const bfloat h = bfloat(gf / (1.0f + metal::exp(-gf)) * float(UP[fbase + i]));
    HOUT[base + i] = h;
    acc += float(h);
  }
  XS[g * MP + m] = acc;
}"##;

/// Metal oracle source for the fused add+norm+xsum proof at `k_width`
/// (`fusion.zig:64  oracle_add_norm_tmpl`).
#[must_use]
pub fn oracle_add_norm_source(k_width: u32) -> String {
    ORACLE_ADD_NORM_TMPL.replace("{d}", &k_width.to_string())
}

/// Metal fused megakernel source for add+norm+xsum at `k_width`
/// (`fusion.zig:68  fused_add_norm_tmpl`).
#[must_use]
pub fn fused_add_norm_source(k_width: u32) -> String {
    FUSED_ADD_NORM_TMPL.replace("{d}", &k_width.to_string())
}

/// Metal oracle source for the silu-mul+xsum proof at `n_width`
/// (`fusion.zig:167  oracle_silu_tmpl`).
#[must_use]
pub fn oracle_silu_source(n_width: u32) -> String {
    ORACLE_SILU_TMPL.replace("{d}", &n_width.to_string())
}

/// Metal fused megakernel source for silu-mul+xsum at `n_width`
/// (`fusion.zig:174  fused_silu_tmpl`).
#[must_use]
pub fn fused_silu_source(n_width: u32) -> String {
    FUSED_SILU_TMPL.replace("{d}", &n_width.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    /// Port-added: pass parsing/width resolution, proof defaults/note/truncation
    /// and proof JSON validation.
    #[test]
    fn fusion_pass_width_and_proof_json() {
        assert_eq!(Some(FusionPass::FuseAddNormXs), FusionPass::from_name("fuse_add_norm_xs"));
        assert_eq!(Some(FusionPass::FuseSiluMulXs), FusionPass::from_name("fuse_silu_mul_xs"));
        assert_eq!(None, FusionPass::from_name("nope"));
        assert_eq!("fuse_add_norm_xs", FusionPass::FuseAddNormXs.name());
        assert_eq!(4096, run_width(FusionPass::FuseAddNormXs, 4096));
        assert_eq!(5120, run_width(FusionPass::FuseAddNormXs, 32));
        assert_eq!(17408, run_width(FusionPass::FuseSiluMulXs, 100));
        assert_eq!(64, run_width(FusionPass::FuseSiluMulXs, 64));

        let mut p = FusionProof::default();
        assert!(!p.ok);
        assert_eq!("", p.pass_id);
        assert_eq!(1, p.fused_dispatches);
        assert_eq!([b'0'; 64], p.code_sha256);
        assert_eq!(0, p.note().len());
        p.pass_id = "fuse_add_norm_xs";
        p.ok = true;
        p.width = 5120;
        p.compile_ms = 12.34;
        p.oracle_dispatches = 3;
        p.oracle_us = 100.25;
        p.fused_us = 80.5;
        p.gain_pct = 19.63;
        p.bit_exact = true;
        p.oracle_tgem = 4096;
        p.fused_tgem = 2048;
        p.fused_occ = 256;
        p.tx_id = 4;
        p.code_sha256 = [b'a'; 64];
        p.set_note("ok \"quoted\"\nline2");
        assert_eq!(b"ok \"quoted\"\nline2", p.note());
        let js = render_proof_json(&p);
        let v: Value = serde_json::from_str(&js).unwrap();
        assert_eq!(true, v["ok"]);
        assert_eq!("fuse_add_norm_xs", v["pass_id"]);
        assert_eq!(5120, v["width"]);
        assert_eq!(12.3, v["compile_ms"]);
        assert_eq!(3, v["oracle_dispatches"]);
        assert_eq!(1, v["fused_dispatches"]);
        assert_eq!(100.25, v["oracle_us"]);
        assert_eq!(80.5, v["fused_us"]);
        assert_eq!(19.63, v["gain_pct"]);
        assert_eq!(true, v["bit_exact"]);
        assert_eq!(4096, v["oracle_tgem"]);
        assert_eq!(2048, v["fused_tgem"]);
        assert_eq!(256, v["fused_occ"]);
        assert_eq!(4, v["tx_id"]);
        assert_eq!("ok \"quoted\"\nline2", v["note"]);
        p.set_note(&"z".repeat(300));
        assert_eq!(160, p.note().len());
        p.source_owned = Some("src".to_owned());
        p.deinit();
        assert_eq!(None, p.source_owned);
    }

    /// Port-added: deterministic BF16 fill vector, median4 sorting, and the
    /// four Metal templates substituted with widths.
    #[test]
    fn fusion_fill_median_and_templates() {
        let mut bytes = [0u8; 8];
        fill_bf16(&mut bytes, 0x1020_3040);
        let vals: Vec<u16> = bytes
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(vec![0x3eb9u16, 0x3f19u16, 0x3f03u16, 0x3e75u16], vals);
        let mut bytes2 = [0u8; 8];
        fill_bf16(&mut bytes2, 0x1020_3040);
        assert_eq!(bytes, bytes2);
        let mut odd = [7u8; 3];
        fill_bf16(&mut odd, 1);
        assert_eq!(7, odd[2]);

        assert_eq!(2.5, median4([4.0, 1.0, 3.0, 2.0]));
        assert_eq!(2.0, median4([1.0, 2.0, 2.0, 9.0]));

        let a = oracle_add_norm_source(5120);
        assert!(a.contains("constant constexpr int K = 5120;"));
        assert!(a.contains("kernel void oracle_add("));
        assert!(a.contains("kernel void oracle_rms_norm("));
        assert!(a.contains("kernel void oracle_xsum("));
        assert!(a.contains("threadgroup float red[TPG / 32];"));
        let fa = fused_add_norm_source(4096);
        assert!(fa.contains("constant constexpr int K = 4096;"));
        assert!(fa.contains("kernel void myelin_fused_add_norm_xs("));
        let o = oracle_silu_source(17408);
        assert!(o.contains("constant constexpr int N = 17408;"));
        assert!(o.contains("kernel void oracle_silu_mul("));
        assert!(o.contains("kernel void oracle_silu_xs("));
        let fs = fused_silu_source(1024);
        assert!(fs.contains("constant constexpr int N = 1024;"));
        assert!(fs.contains("kernel void myelin_fused_silu_xs("));
        assert!(!a.contains("{d}") && !fa.contains("{d}") && !o.contains("{d}") && !fs.contains("{d}"));
        for src in [&a, &fa, &o, &fs] {
            assert_eq!(src.matches('{').count(), src.matches('}').count());
        }
    }
}
