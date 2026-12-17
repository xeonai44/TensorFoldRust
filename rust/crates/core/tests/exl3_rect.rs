//! A rectangular trellis places every tile at its output-column stride.
//!
//! Port of `zig/src/core/exl3_rect_test.zig` (29 lines). The output is half
//! bits as `u16` (Rust's `f16` is unstable); the comparison is on bits, as
//! upstream bit-casts.

use tensorfold_core::exl3_format::{self as exl3, Codebook, Placement, Width};

#[test]
fn rectangular_trellis_places_every_tile_at_its_output_column_stride() {
    let width = Width { halves: 8 };
    for (tiles_k, tiles_n) in [(8usize, 16usize), (16, 8), (8, 24)] {
        let k = tiles_k * 16;
        let n = tiles_n * 16;
        let words = width.tile_words();
        let mut trellis = vec![0i16; tiles_k * tiles_n * words];
        for (i, v) in trellis.iter_mut().enumerate() {
            *v = (i.wrapping_mul(173).wrapping_add(37) as u16) as i16;
        }
        let mut out = vec![0u16; k * n];
        out.fill(u16::MAX); // upstream fills NaN halves; every entry must be overwritten
        exl3::unpack(width, Codebook::Mcg, &trellis, tiles_k, tiles_n, &mut out);
        let mut placement = [Placement { row: 0, col: 0 }; 256];
        exl3::tile_placement(&mut placement);
        for tk in 0..tiles_k {
            for tn in 0..tiles_n {
                let mut states = [0u32; 256];
                exl3::tile_states(
                    width,
                    &trellis[(tk * tiles_n + tn) * words..][..words],
                    &mut states,
                );
                for (state, at) in states.iter().zip(placement) {
                    let want: u16 = exl3::codebook_value(Codebook::Mcg, *state as u16);
                    assert_eq!(
                        want,
                        out[(tk * 16 + at.row as usize) * n + tn * 16 + at.col as usize],
                        "tile ({tk}, {tn}) at ({}, {})",
                        at.row,
                        at.col
                    );
                }
            }
        }
    }
}
