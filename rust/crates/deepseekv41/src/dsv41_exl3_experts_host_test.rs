//! Metal-free bit oracle for DeepSeek-V4.1's routed EXL3 slot mapping,
//! compensated dots and activation.
//!
//! Mirrors `zig/src/dsv41_exl3_experts_host_test.zig` (244 lines; five
//! walks) over the already-ported host modules: core
//! `exl3_projection_decode::{state, value}`, core
//! `exl3_projection_row_ref::dot` and `crate::experts_exl3_ref::{act, bf16}`.
//!
//! Labelled adaptations: Zig's `std.Random.DefaultPrng` draws are replaced
//! by the workspace's deterministic `contract::zig_random::Random` (the
//! same xoshiro256++ algorithm; no golden values are pinned — each walk
//! compares two independent implementations over the same generated
//! inputs). `f16` values are `u16` bit patterns through core
//! `exl3_format::f64_of_f16_bits`; the fixed `nw`/`rp` comptime loops
//! become ordinary Rust loops over owned matrices and row lists.

use tensorfold_core::contract::zig_random::Random;
use tensorfold_core::exl3_format as fmt;
use tensorfold_core::exl3_projection_decode as decode;
use tensorfold_core::exl3_projection_row_ref as row;

use crate::experts_exl3_ref as er;

fn word(tile: &[i16], i: usize) -> u32 {
    u32::from(tile[2 * i] as u16) | (u32::from(tile[2 * i + 1] as u16) << 16)
}

/// The Metal two-word extraction after tf_x3_maps has located one fragment's stream value.
fn mapped_state(tile: &[i16], map: u32) -> u16 {
    let wi = map & 63;
    let off = (map >> 6) & 31;
    let lo = word(tile, wi as usize);
    let hi = word(tile, (map >> 11) as usize);
    let carry: u32 = (hi >> ((32 - off) & 31)) & 0u32.wrapping_sub(u32::from(off != 0));
    (((lo << off) | carry) >> 16) as u16
}

fn fragment(col: u32, r: u32) -> u32 {
    8 * (4 * (col % 8) + (r % 8) / 2) + 4 * (col / 8) + 2 * (r / 8) + r % 2
}

fn maps(col: u32, halves: u32) -> [u32; 16] {
    let ring = 128 * halves;
    let mut out = [0u32; 16];
    for (r, map) in out.iter_mut().enumerate() {
        let p = fragment(col, r as u32);
        let odd = if halves & 1 != 0 { (p + 1) & 1 } else { 0 };
        let end = ((p + 1) * halves - odd) / 2;
        let start = (end + ring - 16) % ring;
        let wi = start / 32;
        let next = if wi + 1 == 4 * halves { 0 } else { wi + 1 };
        *map = wi | ((start % 32) << 6) | (next << 11);
    }
    out
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Dot {
    Compensated,
    Plain,
}

fn two_sum(dot: Dot, high: &mut f32, low: &mut f32, product: f32) {
    let next = *high + product;
    let part = next - *high;
    if dot == Dot::Compensated {
        *low += (*high - (next - part)) + (product - part);
    }
    *high = next;
}

fn f16_value(bits: u16) -> f32 {
    fmt::f64_of_f16_bits(bits) as f32
}

/// Host model of tf_x3_pass: NW matrices and RP rows, with each output's independent TwoSum chain.
#[expect(clippy::too_many_arguments, reason = "upstream test helper's shape")]
fn pass(
    dot: Dot,
    matrices: &[er::Matrix<'_>],
    x: &[u16],
    pairs: usize,
    rows: &[u32],
    col: u32,
    nb: usize,
    out: &mut [f32],
    k: usize,
    n: usize,
) {
    let nw = matrices.len();
    let rp = rows.len();
    let mut high = vec![vec![0f32; rp]; nw];
    let mut low = vec![vec![0f32; rp]; nw];
    for kb in 0..k / 16 {
        for t in 0..16 {
            for (v, m) in matrices.iter().enumerate() {
                let words = m.width.tile_words();
                let tile = &m.trellis[(kb * (n / 16) + nb / 16) * words..][..words];
                let ms = maps(col, u32::from(m.width.halves));
                let w = f16_value(decode::value(m.book, mapped_state(tile, ms[t])));
                for r in 0..rp {
                    let xv = f16_value(x[(v * pairs + rows[r] as usize) * k + kb * 16 + t]);
                    let product = xv * w;
                    two_sum(dot, &mut high[v][r], &mut low[v][r], product);
                }
            }
        }
    }
    for v in 0..nw {
        for r in 0..rp {
            out[(v * pairs + rows[r] as usize) * n + nb + col as usize] = high[v][r] + low[v][r];
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Fill {
    Random,
    Cancel,
}

#[allow(clippy::too_many_arguments)] // upstream test helper's shape
fn check_pass(
    nw: usize,
    rp: usize,
    dot: Dot,
    book: fmt::Codebook,
    halves: u16,
    k: usize,
    n: usize,
    fill: Fill,
    seed: u64,
) {
    let mut prng = Random::new(seed);
    let pairs = 9;
    let selected = if rp == 4 { 7 } else { rp };
    let order = [8u32, 0, 6, 2, 7, 1, 4];
    let rows = &order[..selected];
    let words: Vec<Vec<i16>> = (0..nw)
        .map(|v| {
            let vbook = if v == 0 {
                book
            } else {
                match book {
                    fmt::Codebook::Inst3 => fmt::Codebook::Mcg,
                    fmt::Codebook::Mcg => fmt::Codebook::Mul1,
                    fmt::Codebook::Mul1 => fmt::Codebook::Inst3,
                }
            };
            let vhalves: u16 = if v == 0 {
                halves
            } else if vbook == fmt::Codebook::Mul1 {
                5
            } else {
                6
            };
            let tiles = k / 16 * (n / 16);
            let tile_words = usize::from(vhalves) * 8;
            let mut w = vec![0i16; tiles * tile_words];
            for tn in 0..n / 16 {
                for x in &mut w[tn * tile_words..][..tile_words] {
                    *x = prng.next() as i16;
                }
                for tk in 1..k / 16 {
                    let at = (tk * (n / 16) + tn) * tile_words;
                    if fill == Fill::Cancel {
                        let prev = w[tn * tile_words..][..tile_words].to_vec();
                        w[at..][..tile_words].copy_from_slice(&prev);
                    } else {
                        for x in &mut w[at..][..tile_words] {
                            *x = prng.next() as i16;
                        }
                    }
                }
            }
            w
        })
        .collect();
    let matrices: Vec<er::Matrix<'_>> = (0..nw)
        .map(|v| {
            let vbook = if v == 0 {
                book
            } else {
                match book {
                    fmt::Codebook::Inst3 => fmt::Codebook::Mcg,
                    fmt::Codebook::Mcg => fmt::Codebook::Mul1,
                    fmt::Codebook::Mul1 => fmt::Codebook::Inst3,
                }
            };
            let vhalves: u16 = if v == 0 {
                halves
            } else if vbook == fmt::Codebook::Mul1 {
                5
            } else {
                6
            };
            er::Matrix {
                width: fmt::Width { halves: vhalves },
                book: vbook,
                trellis: &words[v],
                su: &[],
                sv: &[],
            }
        })
        .collect();
    let mut x = vec![0u16; nw * pairs * k];
    for v in &mut x {
        if fill == Fill::Cancel {
            *v = 0x0C00; // 0x1p-12 in fp16
        } else {
            let mut bits = prng.next() as u16;
            if bits & 0x7c00 == 0x7c00 {
                bits = 0x3c00;
            }
            *v = bits;
        }
    }
    if fill == Fill::Cancel {
        for r in 0..nw * pairs {
            x[r * k] = 0x6C00; // 4096.0 in fp16
            x[r * k + 48] = 0xEC00; // -4096.0 in fp16
        }
    }
    let special = [
        0x0000u16, 0x8000, 0x0001, 0x8001, 0x7e55, 0x7dff, 0x7c00, 0xfc00, 0x3c00, 0x3555,
    ];
    if fill == Fill::Random {
        for r in 0..nw * pairs {
            for (i, &bits) in special.iter().enumerate() {
                x[r * k + (i * 17) % k] = bits;
            }
        }
    }
    let mut got = vec![f32::from_bits(0x7fc1_2345); nw * pairs * n];
    let mut want = got.clone();
    for tn in 0..n / 16 {
        for col in 0..16 {
            if rp == 4 {
                pass(
                    dot,
                    &matrices,
                    &x,
                    pairs,
                    &rows[..4],
                    col as u32,
                    tn * 16,
                    &mut got,
                    k,
                    n,
                );
                pass(
                    dot,
                    &matrices,
                    &x,
                    pairs,
                    &rows[4..6],
                    col as u32,
                    tn * 16,
                    &mut got,
                    k,
                    n,
                );
                pass(
                    dot,
                    &matrices,
                    &x,
                    pairs,
                    &rows[6..7],
                    col as u32,
                    tn * 16,
                    &mut got,
                    k,
                    n,
                );
            } else {
                pass(
                    dot,
                    &matrices,
                    &x,
                    pairs,
                    rows,
                    col as u32,
                    tn * 16,
                    &mut got,
                    k,
                    n,
                );
            }
        }
    }
    for v in 0..nw {
        for &r in rows {
            let offset = (v * pairs + r as usize) * n;
            row::dot(
                matrices[v].width,
                matrices[v].book,
                matrices[v].trellis,
                n / 16,
                &x[(v * pairs + r as usize) * k..][..k],
                0,
                &mut want[offset..][..n],
            );
        }
    }
    let mut plain_differs = false;
    for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
        let same = g.to_bits() == w.to_bits();
        if dot == Dot::Plain {
            plain_differs |= !same;
            continue;
        }
        assert_eq!(w.to_bits(), g.to_bits(), "mismatch at flat output {i}");
    }
    if dot == Dot::Plain {
        assert!(plain_differs);
    }
}

fn ftz(v: f32) -> f32 {
    if v != 0.0 && v.abs() < f32::MIN_POSITIVE {
        0.0_f32.copysign(v)
    } else {
        v
    }
}

fn mul(a: f32, b: f32) -> f32 {
    ftz(ftz(a) * ftz(b))
}

fn bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    if v.is_nan() {
        return (bits >> 16) as u16;
    }
    (bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

fn from_bf16(h: u16) -> f32 {
    f32::from_bits(u32::from(h) << 16)
}

fn clip(x: f32, lo: f32, hi: f32) -> f32 {
    if x.is_nan() { x } else { x.clamp(lo, hi) }
}

/// Independent direct epilogue; the table isolates the Metal SiLU evaluation for the Mac contract.
fn act(g: u16, u: u16, w: f32, limit: f32, silu: &er::Silu) -> u16 {
    let gc = bf16(clip(from_bf16(g), f32::NEG_INFINITY, limit));
    bf16(mul(
        mul(silu[gc as usize], clip(from_bf16(u), -limit, limit)),
        w,
    ))
}

/// Mirrors `dsv41_exl3_experts_host_test.zig:176`.
#[test]
fn routed_exl3_fragment_maps_every_row_column_width_and_circular_boundary_agrees_with_the_scalar_decoder()
 {
    let mut prng = Random::new(0x4d41_5053);
    let mut tile = [0i16; 128];
    for (i, v) in tile.iter_mut().enumerate() {
        *v = if i % 3 == 0 {
            prng.next() as i16
        } else {
            (i.wrapping_mul(0x9e37) as u16) as i16
        };
    }
    for halves in 2..=16u32 {
        let words = halves as usize * 8;
        for col in 0..16u32 {
            let ms = maps(col, halves);
            for (r, &map) in ms.iter().enumerate() {
                let want = decode::state(
                    fmt::Width {
                        halves: halves as u16,
                    },
                    &tile[..words],
                    fragment(col, r as u32),
                );
                assert_eq!(
                    want,
                    mapped_state(&tile[..words], map),
                    "halves {halves} col {col} r {r}"
                );
            }
        }
    }
}

/// Mirrors `dsv41_exl3_experts_host_test.zig:194`.
#[test]
fn routed_exl3_host_model_random_exceptional_and_noncontiguous_slot_rows_match_the_scalar_decoder_bit_for_bit()
 {
    let forms = [
        (fmt::Codebook::Inst3, 4u16),
        (fmt::Codebook::Mcg, 4),
        (fmt::Codebook::Mul1, 5),
        (fmt::Codebook::Mul1, 8),
    ];
    for (fi, &(book, halves)) in forms.iter().enumerate() {
        for k in [128usize, 256] {
            for nw in 1..=2usize {
                for rp in [1usize, 2, 4] {
                    check_pass(
                        nw,
                        rp,
                        Dot::Compensated,
                        book,
                        halves,
                        k,
                        128,
                        Fill::Random,
                        0x0058_334d_4154 + fi as u64 * 97 + k as u64 + nw as u64 * 11 + rp as u64,
                    );
                }
            }
        }
    }
}

/// Mirrors `dsv41_exl3_experts_host_test.zig:211`.
#[test]
fn routed_exl3_host_model_large_cancelling_terms_cannot_hide_the_compensated_small_term_sum() {
    for nw in 1..=2usize {
        for rp in [1usize, 2, 4] {
            check_pass(
                nw,
                rp,
                Dot::Compensated,
                fmt::Codebook::Mul1,
                8,
                128,
                128,
                Fill::Cancel,
                0x5457_5953 + nw as u64 * 11 + rp as u64,
            );
        }
    }
}

/// Mirrors `dsv41_exl3_experts_host_test.zig:218`.
#[test]
fn routed_exl3_planted_control_removing_twosums_error_term_disagrees_with_the_scalar_oracle() {
    check_pass(
        1,
        1,
        Dot::Plain,
        fmt::Codebook::Mul1,
        8,
        128,
        128,
        Fill::Cancel,
        0x0005_04c4_1494_e544,
    );
}

/// Mirrors `dsv41_exl3_experts_host_test.zig:228`.
#[test]
fn routed_exl3_post_silu_table_activation_oracle_preserves_output_bits() {
    let mut silu: Box<[f32; 65536]> = vec![0f32; 65536]
        .into_boxed_slice()
        .try_into()
        .expect("65536 entries");
    for (i, v) in silu.iter_mut().enumerate() {
        *v = ((i % 257) as i32 - 128) as f32 / 32.0;
    }
    silu[0] = 0.0;
    silu[1] = f32::from_bits(1);
    silu[0x8000] = -0.0;
    silu[0x7f80] = f32::INFINITY;
    silu[0xff80] = f32::NAN;
    silu[0x7fc0] = f32::NAN;
    let ups = [
        0x0000u16, 0x8000, 0x0001, 0x8001, 0x7fc1, 0x7fa1, 0x7f80, 0xff80, 0x3f80, 0xbf80, 0x3f81,
        0xbf81,
    ];
    let weights = [
        0u32,
        0x8000_0000,
        0x3f80_0000,
        0xbf80_0000,
        0x3f00_0000,
        1,
        0x7f80_0000,
        0x7fc1_2345,
    ];
    let table: &er::Silu = &silu;
    for g in 0..65536u32 {
        for (ui, &u) in ups.iter().enumerate() {
            let w = f32::from_bits(weights[(g as usize + ui) % weights.len()]);
            let want = act(g as u16, u, w, 10.0, table);
            let got = er::act(g as u16, u, w, 10.0, table);
            assert_eq!(want, got, "gate {g} up {u}");
        }
    }
    // A NaN keeps its payload's high bits: 0x7fc10000 is bf16 0x7fc1, not the canonical 0x7fc0.
    assert_eq!(0x7fc1, er::bf16(f32::from_bits(0x7fc1_0000)));
    assert_eq!(0x7fc0, er::bf16(f32::from_bits(0x7fc0_0000)));
    assert_eq!(0xffc1, er::bf16(f32::from_bits(0xffc1_0000)));
    for bits in [
        0x3f80_8000u32,
        0x3f81_8000,
        0xbf80_8000,
        0xbf81_8000,
        0x0000_0001,
        0x8000_0001,
        0x0000_4000,
        0x0000_4001,
        0x8000_4000,
        0x8000_4001,
        0x7fc1_0000,
        0xffc1_0000,
    ] {
        let v = f32::from_bits(bits);
        assert_eq!(bf16(v), er::bf16(v), "bits {bits:#x}");
    }
}
