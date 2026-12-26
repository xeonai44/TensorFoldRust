//! GPU-gated lanes: a chain step runs while the drafts' probability product
//! holds; the window verifies those rows.
//!
//! Port of `zig/src/families/flashnext/gate.zig` (151 lines): the host layout
//! words and gate kernel text. The Metal pipeline, encode dispatch and the
//! `FZ_GATE_STEPS` dev parser over a live run stay gaps.

use crate::replay::MAXR;

/// A gated reply's widest window, its rows (the host drafts the first window
/// to [`WMAX_FIRST`] rows, its narrowest).
///
/// Upstream: `gate.zig:9-10`.
pub const WMAX: usize = 4;
pub const WMAX_FIRST: usize = 3;

/// Words: rows, probability product, each draft's; chain step j's run flag and
/// dims at `STEP + (j - 1) * STRIDE`.
///
/// Upstream: `gate.zig:13-22`.
pub const ROWS: usize = 0;
pub const CUM: usize = 1;
pub const PROB: usize = 2;
pub const STEP: usize = 32;
pub const STRIDE: usize = 32;
pub const MD: usize = 8;
pub const MD4: usize = 16;
pub const MD1: usize = 24;
/// a window of MAXR rows: the absorb's draft, then this many chain steps
pub const STEPS: usize = MAXR - 2;
pub const WORDS: usize = STEP + STEPS * STRIDE;

/// The gate kernel's Metal source, verbatim.
///
/// Upstream: `gate.zig:24  pub const source`.
pub const SOURCE: &str = r#"#include <metal_stdlib>
using namespace metal;
// Chain step j's words: whether it runs and its row counts (dims, four streams, one row).
inline void fz_gate_open(device int* G, int j, int run) {
  device int* s = G + 32 + (j - 1) * 32;
  s[0] = run; s[8] = run; s[16] = 4 * run; s[17] = 16 * run; s[24] = run;
}
// A draft's probability over the head's draft vocabulary (the softmax's largest value), then the round's width:
// c = (draft rows, step, threshold bits, the window's rows). Step 0 is the absorb's draft, step j chain step j's
// (skipped unless it ran); a kept draft opens the next chain step while the window has a row for its draft.
kernel void fz_gate(device const bfloat* L [[buffer(0)]], device int* G [[buffer(1)]], constant uint4& c [[buffer(2)]],
    uint t [[thread_position_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const int step = int(c.y), W = int(c.w);
  if (step > 0 && G[32 + (step - 1) * 32] == 0) return;
  threadgroup float red[32];
  float m = -INFINITY;
  for (uint i = t; i < c.x; i += 1024) m = max(m, float(L[i]));
  m = simd_max(m);
  if (lane == 0) red[sg] = m;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  m = simd_max(red[lane]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float s = 0.0f;
  for (uint i = t; i < c.x; i += 1024) s += metal::exp(float(L[i]) - m);
  s = simd_sum(s);
  if (lane == 0) red[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t != 0) return;
  float total = 0.0f;
  for (int k = 0; k < 32; k++) total += red[k];
  const float p = 1.0f / total, cum = (step == 0 ? 1.0f : as_type<float>(G[1])) * p;
  const bool kept = cum >= as_type<float>(c.z);
  if (step == 0) {
    G[0] = kept ? 2 : 1;
    for (int j = 1; j <= W - 2; j++) fz_gate_open(G, j, j == 1 && kept ? 1 : 0);
  } else if (kept) {
    G[0] = step + 2;
    if (step + 1 <= W - 2) fz_gate_open(G, step + 1, 1);
  }
  G[1] = as_type<int>(cum);
  G[2 + step] = as_type<int>(p);
}
"#;

/// A gate over `n` draft rows keeping a chain while the probability product
/// stays at `tau`, windows to `width` rows. Host words only.
///
/// Upstream: `gate.zig:70  pub const Gate`.
#[derive(Clone, Debug, PartialEq)]
pub struct Gate {
    pub tau: f32,
    /// each draft step's threshold (dev FZ_GATE_STEPS; tau throughout by default)
    pub taus: [f32; STEPS + 1],
    /// the head's draft vocabulary
    pub n: usize,
    /// the host's window for a gated round, rows
    pub width: usize,
    pub words: [i32; WORDS],
}

impl Gate {
    /// Upstream: `gate.zig:125  pub fn init` host layout (without Metal):
    /// width check, zeroed words, dims second words 16, first window open.
    ///
    /// # Errors
    /// [`GateError::GateWidth`] when `width` is outside
    /// `WMAX_FIRST..=MAXR`.
    pub fn new(tau: f32, n: usize, width: usize) -> Result<Gate, GateError> {
        if !(WMAX_FIRST..=MAXR).contains(&width) {
            return Err(GateError::GateWidth);
        }
        let mut words = [0i32; WORDS];
        for j in 0..STEPS {
            words[STEP + j * STRIDE + MD + 1] = 16;
            words[STEP + j * STRIDE + MD1 + 1] = 16;
        }
        words[ROWS] = WMAX_FIRST as i32;
        Ok(Gate {
            tau,
            taus: [tau; STEPS + 1],
            n,
            width,
            words,
        })
    }

    /// Word offset of chain step `j`'s row count.
    ///
    /// Upstream: `gate.zig:88  pub fn run`.
    #[must_use]
    pub fn run_word(j: usize) -> usize {
        STEP + (j - 1) * STRIDE
    }
    /// Upstream: `gate.zig:91  pub fn md`.
    #[must_use]
    pub fn md_word(j: usize) -> usize {
        Self::run_word(j) + MD
    }
    /// Upstream: `gate.zig:94  pub fn md4`.
    #[must_use]
    pub fn md4_word(j: usize) -> usize {
        Self::run_word(j) + MD4
    }
    /// Upstream: `gate.zig:97  pub fn md1`.
    #[must_use]
    pub fn md1_word(j: usize) -> usize {
        Self::run_word(j) + MD1
    }
}

/// Why a gate refused (upstream's `error.GateWidth`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateError {
    GateWidth,
}

impl std::fmt::Display for GateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("GateWidth")
    }
}

impl std::error::Error for GateError {}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors gate.zig:148.
    #[test]
    fn gate_words_each_chain_steps_views_sit_where_the_kernel_writes_its_row_counts() {
        const {
            assert!(PROB + MAXR <= STEP);
            assert!(MD + 8 <= MD4);
            assert!(MD4 + 2 <= MD1);
            assert!(MD1 + 8 <= STRIDE);
            assert!(WMAX_FIRST <= WMAX);
            assert!(WMAX <= MAXR);
        }
        // port-added: the layout init and width refusal
        let g = Gate::new(0.9, 128, WMAX).unwrap();
        assert_eq!(WMAX_FIRST as i32, g.words[ROWS]);
        assert_eq!(16, g.words[STEP + MD + 1]);
        assert_eq!(16, g.words[STEP + MD1 + 1]);
        assert_eq!(Err(GateError::GateWidth), Gate::new(0.9, 128, WMAX_FIRST - 1));
    }
}
