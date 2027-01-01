//! E4M3 codes with one UE8M0 byte per 32 inputs, repacked losslessly for
//! the lane matmul.
//!
//! Host-only port of `zig/src/cuda/mxfp8.zig` (41 lines, 1 inline walk):
//! `group` `:6`, `padded`/`packCodes` aliases `:7`-`:8`, `packScales`
//! `:11` and `weight` `:21`. The lane kernel and its launches stay device
//! gaps; the packed scale bytes and `qmmf::Weight` view are host-safe.

use crate::qmmf::{GROUP as QMMF_GROUP, Mode, Weight};

/// Inputs sharing one UE8M0 scale byte. Upstream: `group` (`mxfp8.zig:6`).
pub const GROUP: usize = 32;

/// Upstream: `packCodes` (`mxfp8.zig:8`) re-exporting `fp8.zig:54`.
pub use crate::fp8::pack_codes;
/// Upstream: `padded` (`mxfp8.zig:7`) re-exporting `fp8.zig:43`.
pub use crate::fp8::padded;

/// Row-major `[n, k/32]` bytes to `[npad/64][k/64][64][2]`; padded rows have
/// scale 1 (127, the UE8M0 byte for one).
///
/// Upstream: `packScales` (`mxfp8.zig:11`).
pub fn pack_scales(out: &mut [u8], scales: &[u8], n: usize, k: usize) {
    let npad = padded(n);
    let kg = k / QMMF_GROUP;
    debug_assert!(
        k % QMMF_GROUP == 0 && out.len() == npad * (k / GROUP) && scales.len() == n * (k / GROUP)
    );
    for t in 0..npad / 64 {
        for g in 0..kg {
            for r in 0..64 {
                for h in 0..2 {
                    let row = t * 64 + r;
                    out[((t * kg + g) * 64 + r) * 2 + h] = if row < n {
                        scales[row * (k / GROUP) + g * 2 + h]
                    } else {
                        127
                    };
                }
            }
        }
    }
}

/// The lane matmul's view of a packed MXFP8 projection.
///
/// Upstream: `weight` (`mxfp8.zig:21`).
#[must_use]
pub fn weight(codes: u64, scales: u64, n: usize, k: usize) -> Weight {
    Weight::new(
        Mode::Mxfp8,
        codes,
        scales,
        n as u32,
        k as u32,
        padded(n) as u32,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `mxfp8.zig:25`: every scale byte lands in its independent
    /// 32-input group, including padded rows.
    #[test]
    fn every_scale_byte_lands_in_its_independent_32_input_group_including_padded_rows() {
        let n = 130;
        let k = 256;
        let scales: Vec<u8> = (0..n * (k / GROUP)).map(|i| (i * 13 + 7) as u8).collect();
        let mut out = vec![0u8; padded(n) * (k / GROUP)];
        pack_scales(&mut out, &scales, n, k);
        for row in 0..padded(n) {
            for g in 0..k / GROUP {
                let at = (((row / 64) * (k / 64) + g / 2) * 64 + row % 64) * 2 + g % 2;
                assert_eq!(
                    if row < n {
                        scales[row * (k / GROUP) + g]
                    } else {
                        127
                    },
                    out[at]
                );
            }
        }
        let w = weight(1, 2, n, k);
        assert!(w.mode == Mode::Mxfp8 && w.npad == 256 && w.scale == 1.0);
    }
}
