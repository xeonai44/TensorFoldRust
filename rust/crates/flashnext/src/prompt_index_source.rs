//! qmmw_nax.metal's expert gathers reading scales and biases through the
//! scale index's index and table.
//!
//! Port of `zig/src/families/flashnext/prompt_index_source.zig` (37 lines).

use crate::fsr_source::{self, FsrError};

/// Each read of the two K loops and each gather's row pointers: the scale row
/// is the index row, the bias the table (prompt_index_source.zig:6).
const READS: [(&str, &str); 7] = [
    (
        r"  T sc = srow[hk / WG], bi = brow[hk / WG];
",
        r"  const device ushort* ixrow = (const device ushort*)srow;
  uint si = uint(ixrow[hk / WG]) * 2u;
  T sc = brow[si], bi = brow[si + 1];
",
    ),
    (
        r"      sc = srow[(hk + k + 64) / WG];
      bi = brow[(hk + k + 64) / WG];
",
        r"      si = uint(ixrow[(hk + k + 64) / WG]) * 2u;
      sc = brow[si];
      bi = brow[si + 1];
",
    ),
    (
        r"  T gs = sg[hk / WG], gbi = bg[hk / WG], us = su[hk / WG], ubi = bu[hk / WG];
",
        r"  const device ushort* ixg = (const device ushort*)sg;
  const device ushort* ixu = (const device ushort*)su;
  uint gi = uint(ixg[hk / WG]) * 2u, ui = uint(ixu[hk / WG]) * 2u;
  T gs = bg[gi], gbi = bg[gi + 1], us = bu[ui], ubi = bu[ui + 1];
",
    ),
    (
        r"      gs = sg[g];
      gbi = bg[g];
      us = su[g];
      ubi = bu[g];
",
        r"      gi = uint(ixg[g]) * 2u;
      ui = uint(ixu[g]) * 2u;
      gs = bg[gi];
      gbi = bg[gi + 1];
      us = bu[ui];
      ubi = bu[ui + 1];
",
    ),
    (
        r"W + wrow * WPR + WB * (t % 2), S + wrow * KG, B + wrow * KG, 0, tile, tn, uint(t),",
        r"W + wrow * WPR + WB * (t % 2), S + wrow * KG, B, 0, tile, tn, uint(t),",
    ),
    (
        r"WG_ + wrow * WPR + WB * (t % 2), SG + wrow * KG, BG + wrow * KG,",
        r"WG_ + wrow * WPR + WB * (t % 2), SG + wrow * KG, BG,",
    ),
    (
        r"WU + wrow * WPR + WB * (t % 2), SU + wrow * KG, BU + wrow * KG, tile_g, tile_u, tn,",
        r"WU + wrow * WPR + WB * (t % 2), SU + wrow * KG, BU, tile_g, tile_u, tn,",
    ),
];

/// `text` for the gather kernels alone: the dense kernels share the patched
/// loops, so they keep the unpatched text (prompt_index_source.zig:17).
///
/// # Errors
/// [`FsrError::FsrKernelPatch`] when a read is not exactly once, or the
/// kernel reservations refuse.
pub fn patch(text: &str) -> Result<String, FsrError> {
    let mut out = text.to_owned();
    for (from, to) in READS {
        if out.matches(from).count() != 1 {
            return Err(FsrError::FsrKernelPatch);
        }
        out = out.replace(from, to);
    }
    for name in ["tf_gather_qmmw_nax_##BM", "tf_gather_guw_nax_##BM"] {
        let marker = format!("[[kernel]] void {name}(");
        out = fsr_source::reserve(&out, &marker, 128)?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's walk (prompt_index_source.zig:30): every scale and bias read
    /// of the prompt gathers goes through the index once patched, never twice.
    #[test]
    fn every_scale_and_bias_read_of_the_prompt_gathers_goes_through_the_index() {
        const QMMW: &str = include_str!("../../../kernels/metal/prefill/qmmw_nax.metal");
        let out = patch(QMMW).unwrap();
        for direct in [
            "srow[", "sg[", "su[", "brow[hk", "bg[hk", "bu[hk]", "bg[g]", "bu[g]",
        ] {
            assert_eq!(out.matches(direct).count(), 0, "{direct}");
        }
        assert_eq!(patch(&out), Err(FsrError::FsrKernelPatch));
    }
}
