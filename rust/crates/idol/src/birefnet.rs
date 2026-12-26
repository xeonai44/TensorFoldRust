//! BiRefNet on Metal in fp32 (Swin-L twice, ASPP-deformable decoder): the host
//! part of the geometry and the window maps.
//!
//! Port of `zig/src/families/idol/birefnet.zig` (315 lines). The Metal `Net`
//! (`load`, `deinit`, `forward`, `removeBackground`, `encode`, `layer`,
//! `conv`, `convWith`, `norm`), its kernels and scratch buffer views are
//! device-only and left out of this host crate.

use crate::birefnet_weights as wts;

/// The network's input side, and its two passes' patch grids (the full
/// picture's, then the half picture's).
pub const SIZE: usize = 1024;
pub const GRIDS: [usize; 2] = [SIZE / 4, SIZE / 8];
/// Pixels a deformable branch builds columns for at once.
pub const CHUNK: usize = 8192;

/// Upstream: `birefnet.zig:16  pub const Timing`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Timing {
    pub wall: f64,
    pub gpu: f64,
}

/// The padded side of a grid of `n` (a whole number of windows).
///
/// Upstream: `birefnet.zig:19  pub fn padded`.
#[must_use]
pub fn padded(n: usize) -> usize {
    n.div_ceil(wts::WINDOW) * wts::WINDOW
}

/// Grid h's window map shifted by `shift`: each slot (144 a window) to the
/// token `torch.roll` puts there, -1 padding.
///
/// Upstream: `birefnet.zig:281  pub fn fillMap`.
pub fn fill_map(out: &mut [i32], h: usize, shift: usize) {
    let hp = padded(h);
    assert!(out.len() == hp * hp);
    let per = hp / wts::WINDOW;
    for (slot, m) in out.iter_mut().enumerate() {
        let win = slot / 144;
        let t = slot % 144;
        let sy = (win / per) * wts::WINDOW + t / wts::WINDOW;
        let sx = (win % per) * wts::WINDOW + t % wts::WINDOW;
        let oy = (sy + shift) % hp;
        let ox = (sx + shift) % hp;
        *m = if oy < h && ox < h {
            (oy * h + ox) as i32
        } else {
            -1
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors birefnet.zig:295: a window map sends every token to one slot,
    /// the padding nowhere.
    #[test]
    fn a_window_map_sends_every_token_to_one_slot_the_padding_nowhere() {
        for shift in [0usize, 6] {
            let h = 16usize;
            let hp = padded(h);
            let mut m = vec![0i32; hp * hp];
            fill_map(&mut m, h, shift);
            let mut seen = vec![0u8; h * h];
            let mut pad = 0usize;
            for v in &m {
                if *v < 0 {
                    pad += 1;
                } else {
                    seen[*v as usize] += 1;
                }
            }
            assert_eq!(hp * hp - h * h, pad);
            for s in seen {
                assert_eq!(1u8, s);
            }
        }
        let mut m = [0i32; 24 * 24];
        fill_map(&mut m, 16, 6);
        // the first window's first slot holds token (6, 6) once rolled by -6
        assert_eq!(6 * 16 + 6, m[0]);
    }
}
