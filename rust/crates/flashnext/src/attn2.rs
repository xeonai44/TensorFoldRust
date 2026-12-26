//! The recorded q4_attn_parts with two query heads of one KV head a threadgroup:
//! each key's K and V loaded once.
//!
//! Port of `zig/src/families/flashnext/attn2.zig` (195 lines): the source edits
//! and their exact-once patch. The Metal variant compile/compare and `init`/
//! `call` launch stay gaps.

/// Query heads a threadgroup (the recorded grid's width divided by it).
///
/// Upstream: `attn2.zig:11  pub const heads`.
pub const HEADS: usize = 2;

/// Each head keeps its own scores, online softmax and combine in the recorded
/// order; only K and V loads are shared.
///
/// Upstream: `attn2.zig:14  pub const edits`.
pub const EDITS: [(&str, &str); 5] = [
    (
        "  constexpr int PER = D / 32;\n",
        "  constexpr int PER = D / 32, HPT = 2;\n",
    ),
    (
        "  const int h = int(threadgroup_position_in_grid.x);\n",
        "  const int h0 = int(threadgroup_position_in_grid.x) * HPT;\n",
    ),
    (
        "  const int kvh = h / (H / KVH);\n",
        "  const int kvh = h0 / (H / KVH);\n",
    ),
    (
        r#"  const device bfloat* qp = Q + (size_t(r) * H + h) * D + lane * PER;
  float q[PER], o[PER];
  for (int i = 0; i < PER; i++) { q[i] = SCALE[0] * float(qp[i]); o[i] = 0.0f; }
  float m = -INFINITY, l = 0.0f;
  for (int j = lo + int(g); j < hi; j += 8) {
    const size_t key = size_t(sparse ? ids[j] : j) * D;
    float sc = 0.0f;
    for (int i = 0; i < PER; i++) sc = fma(q[i], float(kb[key + i]), sc);
    sc = simd_sum(sc);
    const float mn = metal::max(m, sc);
    const float f = metal::exp(m - mn), e = metal::exp(sc - mn);
    l = fma(l, f, e);
    for (int i = 0; i < PER; i++) o[i] = fma(e, float(vb[key + i]), o[i] * f);
    m = mn;
  }
"#,
        r#"  float q[HPT][PER], o[HPT][PER], m[HPT], l[HPT];
  for (int hh = 0; hh < HPT; hh++) {
    const device bfloat* qp = Q + (size_t(r) * H + h0 + hh) * D + lane * PER;
    for (int i = 0; i < PER; i++) { q[hh][i] = SCALE[0] * float(qp[i]); o[hh][i] = 0.0f; }
    m[hh] = -INFINITY; l[hh] = 0.0f;
  }
  for (int j = lo + int(g); j < hi; j += 8) {
    const size_t key = size_t(sparse ? ids[j] : j) * D;
    float kv[PER], vv[PER];
    for (int i = 0; i < PER; i++) { kv[i] = float(kb[key + i]); vv[i] = float(vb[key + i]); }
    for (int hh = 0; hh < HPT; hh++) {
      float sc = 0.0f;
      for (int i = 0; i < PER; i++) sc = fma(q[hh][i], kv[i], sc);
      sc = simd_sum(sc);
      const float mn = metal::max(m[hh], sc);
      const float f = metal::exp(m[hh] - mn), e = metal::exp(sc - mn);
      l[hh] = fma(l[hh], f, e);
      for (int i = 0; i < PER; i++) o[hh][i] = fma(e, vv[i], o[hh][i] * f);
      m[hh] = mn;
    }
  }
"#,
    ),
    (
        r#"  if (lane == 0) { ms[g] = m; ls[g] = l; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float top = -INFINITY;
  for (int k = 0; k < 8; k++) top = metal::max(top, ms[k]);
  const float mine = m == -INFINITY ? 0.0f : metal::exp(m - top);
  for (int i = 0; i < PER; i++) tile[g][lane * PER + i] = o[i] * mine;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const size_t at = (size_t(r) * H + h) * P + part;
  for (int d = int(thread_position_in_threadgroup.x); d < D; d += 256) {
    float acc = 0.0f;
    for (int k = 0; k < 8; k++) acc += tile[k][d];
    PO[at * D + d] = acc;
  }
  if (thread_position_in_threadgroup.x == 0) {
    float total = 0.0f;
    for (int k = 0; k < 8; k++) total += ms[k] == -INFINITY ? 0.0f : ls[k] * metal::exp(ms[k] - top);
    PM[at * 2] = top;
    PM[at * 2 + 1] = total;
  }
"#,
        r#"  for (int hh = 0; hh < HPT; hh++) {
    if (hh > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) { ms[g] = m[hh]; ls[g] = l[hh]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float top = -INFINITY;
    for (int k = 0; k < 8; k++) top = metal::max(top, ms[k]);
    const float mine = m[hh] == -INFINITY ? 0.0f : metal::exp(m[hh] - top);
    for (int i = 0; i < PER; i++) tile[g][lane * PER + i] = o[hh][i] * mine;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const size_t at = (size_t(r) * H + h0 + hh) * P + part;
    for (int d = int(thread_position_in_threadgroup.x); d < D; d += 256) {
      float acc = 0.0f;
      for (int k = 0; k < 8; k++) acc += tile[k][d];
      PO[at * D + d] = acc;
    }
    if (thread_position_in_threadgroup.x == 0) {
      float total = 0.0f;
      for (int k = 0; k < 8; k++) total += ms[k] == -INFINITY ? 0.0f : ls[k] * metal::exp(ms[k] - top);
      PM[at * 2] = top;
      PM[at * 2 + 1] = total;
    }
  }
"#,
    ),
];

/// Why a patch refused (upstream's `error.KernelPatch`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PatchError {
    KernelPatch,
}

impl std::fmt::Display for PatchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("KernelPatch")
    }
}

impl std::error::Error for PatchError {}

/// Apply each edit exactly once in order (upstream `tree.zig:216  patch`).
///
/// # Errors
/// [`PatchError::KernelPatch`] when an edit occurs zero or several times.
pub fn patch(text: &str) -> Result<String, PatchError> {
    let mut out = text.to_string();
    for (old, new) in EDITS {
        if out.matches(old).count() != 1 {
            return Err(PatchError::KernelPatch);
        }
        out = out.replacen(old, new, 1);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generated_sources::SOURCES;

    /// Mirrors attn2.zig:183.
    #[test]
    fn the_two_head_edits_apply_once_each_to_the_recorded_attention_parts_kernel() {
        let mut seen: usize = 0;
        for src in SOURCES {
            if !src.name.starts_with("q4_attn_parts") {
                continue;
            }
            seen += 1;
            let out = patch(src.text).unwrap();
            assert!(out.contains("HPT"));
        }
        assert!(seen > 0);
    }
}
