//! Host bitwise checks for EXL3 units V3 mirroring the Metal shader's half2
//! codebook add, constant-funnel 32-bit unpack and 4-SG reduction order.
//!
//! Upstream: `zig/src/families/inkling2/exl3_v3_test.zig` walks `:109`, `:125`
//! and `:161`. Walk `:201` inspects compiled Metal source needles
//! (`experts_exl3_units`) that are not present in this host crate, so it is
//! left as a documented device/source gap.
//!
//! Labelled adaptation: deterministic SplitMix64 replaces Zig's
//! `DefaultPrng` stream (no golden output is pinned; each check compares two
//! independent implementations over the same generated inputs).

use tensorfold_core::exl3_format::{self as format, Codebook};

fn frag_home(lane: u32) -> [u32; 2] {
    [
        (lane & 8) + ((lane & 1) << 2),
        ((lane & 16) >> 2) | ((lane >> 1) & 3),
    ]
}

fn units_maps(halves: u32, lane: u32) -> [u32; 8] {
    let h = frag_home(lane);
    let hx = h[0];
    let hy = h[1];
    let ring = 128 * halves;
    let mut maps = [0u32; 8];
    for (ei, slot) in maps.iter_mut().enumerate() {
        let e = ei as u32;
        let nl = hy + ((e >> 2) << 3);
        let kl = hx + (e & 3);
        let lp = 4 * (nl & 7) + ((kl & 7) >> 1);
        let jj = 4 * (nl >> 3) + 2 * (kl >> 3) + (kl & 1);
        let p = lp * 8 + jj;
        let odd = if halves & 1 != 0 { (p + 1) & 1 } else { 0 };
        let end = ((p + 1) * halves - odd) / 2;
        let start = (end + ring - 16) % ring;
        let wi = start / 32;
        let off = start % 32;
        let next = if wi + 1 == 4 * halves { 0 } else { wi + 1 };
        *slot = wi | (off << 6) | (next << 11);
    }
    maps
}

fn mapped_state_u32(tile: &[u32], m: u32) -> u16 {
    let wi = (m & 63) as usize;
    let off = (m >> 6) & 31;
    let lo = tile[wi];
    let hi = tile[(m >> 11) as usize];
    let rsh = (32 - off) & 31;
    let carry = if off != 0 { hi >> rsh } else { 0 };
    (((lo << off) | carry) >> 16) as u16
}

fn v3_const_funnel_h4(tile: &[u32], lane: u32, fault: u32) -> [u16; 8] {
    let hy = frag_home(lane)[1];
    let s = (2 * hy + (lane & 1) + 15) & 15;
    let s1 = (s + 1) & 15;
    let hi8 = (lane & 8) != 0;
    let a0 = tile[s as usize];
    let a1 = tile[s1 as usize];
    let ph = if hi8 {
        (a0 << 16) | (a1 >> 16)
    } else {
        (a0 << 12) | (a1 >> 20)
    };
    let pl = if hi8 { a1 } else { a1 >> 4 };
    [
        (ph >> (10 + fault)) as u16,
        (ph >> 8) as u16,
        (pl >> 10) as u16,
        (pl >> 8) as u16,
        (ph >> 2) as u16,
        ph as u16,
        (pl >> 2) as u16,
        pl as u16,
    ]
}

fn v3_const_funnel_h6(tile: &[u32], lane: u32, fault: u32) -> [u16; 8] {
    let hy = frag_home(lane)[1];
    let s = if (lane & 1) != 0 {
        3 * hy + 1
    } else if hy == 0 {
        23
    } else {
        3 * hy - 1
    };
    let s1 = if s == 23 { 0 } else { s + 1 };
    let s2 = if s1 == 23 { 0 } else { s1 + 1 };
    let b16 = (lane & 1) == 0;
    let hi8 = (lane & 8) != 0;
    let a0 = tile[s as usize];
    let a1 = tile[s1 as usize];
    let mut pm0 = a0;
    let mut pm1 = a1;
    if b16 {
        let a2 = tile[s2 as usize];
        pm0 = (a0 << 16) | (a1 >> 16);
        pm1 = (a1 << 16) | (a2 >> 16);
    }
    let r0 = if hi8 { pm0 } else { pm0 >> 6 };
    let r1 = if hi8 { pm1 } else { (pm0 << 26) | (pm1 >> 6) };
    let fu1 = (r0 << 14) | (r1 >> 18);
    let fu2 = (r0 << 20) | (r1 >> 12);
    [
        (r0 >> (7 + fault)) as u16,
        (r0 >> 4) as u16,
        (fu2 >> 3) as u16,
        fu2 as u16,
        (fu1 >> 9) as u16,
        (fu1 >> 6) as u16,
        (r1 >> 3) as u16,
        r1 as u16,
    ]
}

fn v3_const_funnel_h8(tile: &[u32], lane: u32, fault: u32) -> [u16; 8] {
    let hy = frag_home(lane)[1];
    let s = (4 * hy + 2 * (lane & 1) + 31) & 31;
    let s1 = (s + 1) & 31;
    let s2 = (s + 2) & 31;
    let hi8 = (lane & 8) != 0;
    let a0 = tile[s as usize];
    let a1 = tile[s1 as usize];
    let a2 = tile[s2 as usize];
    let p0h = if hi8 {
        (a0 << 16) | (a1 >> 16)
    } else {
        (a0 << 8) | (a1 >> 24)
    };
    let p0l = if hi8 { a1 } else { a1 >> 8 };
    let p1h = if hi8 {
        (a1 << 16) | (a2 >> 16)
    } else {
        (a1 << 8) | (a2 >> 24)
    };
    let p1l = if hi8 { a2 } else { a2 >> 8 };
    [
        (p0h >> (4 + fault)) as u16,
        p0h as u16,
        (p1h >> 4) as u16,
        p1h as u16,
        (p0l >> 4) as u16,
        p0l as u16,
        (p1l >> 4) as u16,
        p1l as u16,
    ]
}

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 32) as u32
    }

    fn next_f32(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 / (1u32 << 24) as f32
    }
}

/// Upstream: `exl3_v3_test.zig:109`. Native FP16 half2 codebook add is
/// bit-exact across all 65,536 states for inst3 and mcg.
#[test]
fn exl3_v3_native_fp16_half2_codebook_add_is_bit_exact_across_all_65536_states_for_inst3_and_mcg() {
    for book in [Codebook::Inst3, Codebook::Mcg] {
        let mul: u32 = if book == Codebook::Mcg {
            0xCBAC_1FED
        } else {
            89_226_354
        };
        let add: u32 = if book == Codebook::Inst3 {
            64_248_484
        } else {
            0
        };
        for si in 0..=u16::MAX {
            let reference = format::codebook_value(book, si);
            let x = (((si as u32).wrapping_mul(mul)).wrapping_add(add) & 0x8FFF_8FFF) ^ 0x3B60_3B60;
            let lo = (x & 0xFFFF) as u16;
            let hi = (x >> 16) as u16;
            let fast = format::f64_of_f16_rounded(
                format::f64_of_f16_bits(lo) + format::f64_of_f16_bits(hi),
            );
            assert_eq!(reference, fast, "book {book:?} state {si}");
        }
    }
}

/// Upstream: `exl3_v3_test.zig:125`. Constant-funnel 32-bit unpack is
/// bit-exact across all 32 lanes for h = 4, 6, 8 with negative controls.
#[test]
fn exl3_v3_constant_funnel_32bit_unpack_is_bit_exact_across_all_32_lanes_for_h4_h6_h8_with_negative_controls()
 {
    let mut rng = Rng::new(0x5EED_CAFE_0060);
    let mut tile = [0u32; 32];
    for _ in 0..64 {
        for w in &mut tile {
            *w = rng.next_u32();
        }
        for lane in 0..32u32 {
            for halves in [4u32, 6, 8] {
                let maps = units_maps(halves, lane);
                let got = match halves {
                    4 => v3_const_funnel_h4(&tile, lane, 0),
                    6 => v3_const_funnel_h6(&tile, lane, 0),
                    8 => v3_const_funnel_h8(&tile, lane, 0),
                    _ => unreachable!(),
                };
                for (ei, &m) in maps.iter().enumerate() {
                    let want = mapped_state_u32(&tile[..4 * halves as usize], m);
                    assert_eq!(want, got[ei], "halves {halves} lane {lane} e {ei}");
                }
            }
        }
    }
    for halves in [4u32, 6, 8] {
        let maps = units_maps(halves, 0);
        let bad = match halves {
            4 => v3_const_funnel_h4(&tile, 0, 1),
            6 => v3_const_funnel_h6(&tile, 0, 1),
            8 => v3_const_funnel_h8(&tile, 0, 1),
            _ => unreachable!(),
        };
        assert_ne!(
            bad[0],
            mapped_state_u32(&tile[..4 * halves as usize], maps[0])
        );
    }
}

/// Upstream: `exl3_v3_test.zig:161`. 4-SG 4KB reduction covers all 32
/// columns x 8 rows in exact o=0..3 order.
#[test]
fn exl3_v3_4_sg_4kb_reduction_covers_all_32_columns_8_rows_in_exact_o0_to_o3_order() {
    let mut rng = Rng::new(0xC0DE_4096_0060);
    let mut part = [0f32; 1024];
    let mut acc = [[[0f32; 8]; 32]; 4];
    for sg in 0..4usize {
        for lane in 0..32usize {
            for e in 0..8usize {
                let v = (rng.next_f32() - 0.5) * 4.0;
                acc[sg][lane][e] = v;
                part[(sg * 8 + e) * 32 + lane] = v;
            }
        }
    }
    let mut sums = [0f32; 8 * 32];
    let mut touched = [0u32; 8 * 32];
    for sg in 0..4usize {
        for lane in 0..32u32 {
            let h = frag_home(lane);
            let e0 = 2 * sg;
            let mut v0 = part[e0 * 32 + lane as usize];
            let mut v1 = part[(e0 + 1) * 32 + lane as usize];
            for o in 1..4usize {
                v0 += part[(o * 8 + e0) * 32 + lane as usize];
                v1 += part[(o * 8 + e0 + 1) * 32 + lane as usize];
            }
            let col = 16 * (sg >> 1) + h[0] as usize + 2 * (sg & 1);
            let base = h[1] as usize * 32;
            sums[base + col] = v0;
            sums[base + col + 1] = v1;
            touched[base + col] += 1;
            touched[base + col + 1] += 1;
        }
    }
    for &c in &touched {
        assert_eq!(1, c);
    }
    for lane in 0..32u32 {
        let h = frag_home(lane);
        for e in 0..8usize {
            let side = e >> 2;
            let c = e & 3;
            let mut want = acc[0][lane as usize][e];
            for layer in acc.iter().skip(1) {
                want += layer[lane as usize][e];
            }
            let idx = h[1] as usize * 32 + 16 * side + h[0] as usize + c;
            assert_eq!(want.to_bits(), sums[idx].to_bits());
        }
    }
}
