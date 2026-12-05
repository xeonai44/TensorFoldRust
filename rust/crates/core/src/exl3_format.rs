//! Scalar EXL3 reference decoding; bitstream and codebooks are specified
//! in docs/recipes/exl3.md.
//!
//! Port of `zig/src/core/exl3_format.zig` (338 lines) — the reference
//! decoder the GPU kernels' correctness rides: the codebooks' one-rounding
//! fp16 arithmetic, the circular bitstream's tile states, the mma fragment
//! placement, the su/sv signs, the Hadamard rotations, and the whole
//! dequantize. The FP64 sums stay FP64 — the exactness the format relies
//! on is the float64 multiply-add rounded once to fp16.

/// The three codebooks (upstream exl3_format.zig:5 Codebook).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Codebook {
    Inst3,
    Mcg,
    Mul1,
}

/// The fp16 bit patterns the mul1 codebook scales and biases with
/// (upstream exl3_format.zig:7-14's constants).
pub const INST3_MUL: u32 = 89_226_354;
pub const INST3_ADD: u32 = 64_248_484;
pub const MCG_MUL: u32 = 0xCBAC1FED;
pub const MUL1_MUL: u32 = 0x83DCD12D;
pub const MASK: u32 = 0x8FFF8FFF;
pub const FLIP: u32 = 0x3B603B60;
/// fp16 bit pattern
pub const MUL1_SCALE_BITS: u16 = 0x1EEE;
/// fp16 bit pattern
pub const MUL1_BIAS_BITS: u16 = 0xC931;
pub const HADAMARD_DIM: usize = 128;

/// Whole widths use twice the bit count; mul1 also admits odd half-bit
/// units (upstream exl3_format.zig:18 Width).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Width {
    pub halves: u16,
}

impl Width {
    /// int16 words per tile: 16 * bits.
    pub fn tile_words(self) -> usize {
        self.halves as usize * 8
    }

    pub fn is_half(self) -> bool {
        self.halves % 2 == 1
    }
}

/// The f64 value of an fp16 bit pattern (the exact value the bits name).
pub(crate) fn f64_of_f16_bits(bits: u16) -> f64 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = ((bits >> 10) & 0x1F) as i32;
    let frac = (bits & 0x03FF) as f64 / 1024.0;
    if exp == 0 {
        // subnormal (or zero)
        sign * frac * (2.0_f64).powi(-14)
    } else if exp == 31 && frac != 0.0 {
        f64::NAN
    } else if exp == 31 {
        f64::INFINITY.copysign(sign)
    } else {
        sign * (frac + 1.0) * (2.0_f64).powi(exp - 15)
    }
}

/// The IEEE half conversion: f64 rounded once to the nearest fp16 value
/// (ties to even), as bits. The format's contract: the f64 arithmetic is
/// exact enough that one rounding lands on the fp16 lattice.
pub(crate) fn f64_of_f16_rounded(v: f64) -> u16 {
    if v.is_nan() {
        return 0x7E00;
    }
    let sign = if v.is_sign_negative() { 0x8000u32 } else { 0 };
    let a = v.abs();
    if a >= 65520.0 {
        // overflow: the boundary rounds to the infinity
        return (sign | 0x7C00) as u16;
    }
    if a < 6.1035156e-5 {
        // subnormal f16: the lattice's spacing is 2^-24
        let scaled = (a * (1.0 / 5.960464477539063e-8)).round();
        return (sign | (scaled as u32).min(0x03FF)) as u16;
    }
    let bits = a.to_bits();
    let exp = ((bits >> 52) & 0x7FF) as i32 - 1023;
    // the f64 mantissa's top 23 bits: the fp16 rounding's 13 dropped
    // bits sit far below
    let frac: u32 = ((bits >> 29) & 0x007F_FFFF) as u32;
    let mut h_exp = ((exp + 15) as u32) << 10;
    let mut h_frac: u32 = frac >> 13;
    let rem: u32 = frac & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && h_frac & 1 == 1) {
        h_frac += 1;
        if h_frac > 0x3FF {
            h_frac = 0;
            h_exp += 1 << 10;
        }
    }
    (sign | h_exp | h_frac) as u16
}

/// The fp16 value of one 16-bit state under `codebook`; exactly one
/// rounding per state (upstream exl3_format.zig:36 codebookValue). The
/// port's values are fp16 bit patterns in u16 (the `f16` type is unstable
/// on this toolchain; the format's arithmetic is f64 rounded once, and the
/// rounding helper below is the IEEE half conversion).
pub fn codebook_value(codebook: Codebook, state: u16) -> u16 {
    f64_of_f16_rounded(codebook_value_f64(codebook, state))
}

/// The f64 value of one 16-bit state under `codebook` (the value the
/// format's one-rounding contract produces).
fn codebook_value_f64(codebook: Codebook, state: u16) -> f64 {
    let s = state as u64;
    let x: u32 = match codebook {
        Codebook::Mul1 => (s.wrapping_mul(MUL1_MUL as u64)) as u32,
        Codebook::Mcg => (s.wrapping_mul(MCG_MUL as u64)) as u32,
        Codebook::Inst3 => (s
            .wrapping_mul(INST3_MUL as u64)
            .wrapping_add(INST3_ADD as u64)) as u32,
    };
    if codebook == Codebook::Mul1 {
        let h = (1024
            + (x & 255)
            + ((x >> 8) & 255)
            + ((x >> 16) & 255)
            + ((x >> 24) & 255)) as f64;
        // float64 multiply-add, then one rounding to fp16 (the exactness
        // the format relies on)
        h * f64_of_f16_bits(MUL1_SCALE_BITS) + f64_of_f16_bits(MUL1_BIAS_BITS)
    } else {
        let masked = (x & MASK) ^ FLIP;
        let lo = f64_of_f16_bits((masked & 0xFFFF) as u16);
        let hi = f64_of_f16_bits((masked >> 16) as u16);
        // the float64 sum is exact: one fp16 rounding
        lo + hi
    }
}

/// E(p) for p = 0..255: where value p's 16-bit window ends in the tile's
/// bitstream (exclusive) (upstream exl3_format.zig:55 streamEnds).
pub fn stream_ends(w: Width, ends: &mut [u32; 256]) {
    if !w.is_half() {
        for (p1, end) in ends.iter_mut().enumerate() {
            *end = ((p1 + 1) * w.halves as usize / 2) as u32;
        }
    } else {
        let ka = (w.halves - 1) as u32 / 2;
        for (p1, end) in ends.iter_mut().enumerate() {
            *end = ((p1 + 1) as u32 * (2 * ka + 1) - ((p1 + 1) % 2) as u32) / 2;
        }
    }
}

/// Circular stream bits are MSB-first within little-endian pairs of int16
/// words (upstream exl3_format.zig:67 streamBit).
fn stream_bit(words: &[i16], index: u32) -> u32 {
    let w32_index = (index / 32) as usize;
    let within = 31 - (index % 32);
    let lo = words[w32_index * 2] as u16;
    let hi = words[w32_index * 2 + 1] as u16;
    let word = lo as u32 | ((hi as u32) << 16);
    (word >> within) & 1
}

/// The 16-bit state of each of a tile's 256 values, in stream order, from
/// the tile's words (upstream exl3_format.zig:77 tileStates).
pub fn tile_states(w: Width, tile: &[i16], states: &mut [u32; 256]) {
    debug_assert_eq!(tile.len(), w.tile_words());
    let mut ends = [0u32; 256];
    stream_ends(w, &mut ends);
    let ring = (256 * w.halves as u32) / 2;
    for (p, state) in states.iter_mut().enumerate() {
        let start = (ends[p] + ring - 16) % ring;
        let mut s: u32 = 0;
        for b in 0..16u32 {
            s = (s << 1) | stream_bit(tile, (start + b) % ring);
        }
        *state = s;
    }
}

/// One value's spot in the 16x16 tile (upstream exl3_format.zig:90
/// Placement).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Placement {
    pub row: u8,
    pub col: u8,
}

/// Stream values map from two mma.m16n8k16 fragments per warp lane into a
/// 16x16 tile (upstream exl3_format.zig:93 tilePlacement).
pub fn tile_placement(placement: &mut [Placement; 256]) {
    for (p, at) in placement.iter_mut().enumerate() {
        let lane = p / 8;
        let j = p % 8;
        *at = Placement {
            row: (2 * (lane % 4) + (j & 1) + 8 * ((j >> 1) & 1)) as u8,
            col: (lane / 4 + 8 * (j >> 2)) as u8,
        };
    }
}

/// W_q [K, N] fp16 in the rotated domain, from trellis int16
/// [K/16, N/16, 16 * bits] (upstream exl3_format.zig:105 unpack).
pub fn unpack(
    w: Width,
    codebook: Codebook,
    trellis: &[i16],
    tiles_k: usize,
    tiles_n: usize,
    out: &mut [u16],
) {
    let mut placement = [Placement { row: 0, col: 0 }; 256];
    tile_placement(&mut placement);
    let n = tiles_n * 16;
    let words = w.tile_words();
    for tk in 0..tiles_k {
        for tn in 0..tiles_n {
            let tile = &trellis[(tk * tiles_n + tn) * words..][..words];
            let mut states = [0u32; 256];
            tile_states(w, tile, &mut states);
            for (p, state) in states.iter().enumerate() {
                out[(tk * 16 + placement[p].row as usize) * n
                    + tn * 16
                    + placement[p].col as usize] =
                    codebook_value(codebook, *state as u16);
            }
        }
    }
}

/// su / sv int16 [n/16] -> fp16 [n] of +1 and -1: bit b of word w set
/// means element 16w + b is -1 (upstream exl3_format.zig:123
/// unpackSigns).
pub fn unpack_signs(packed_words: &[i16], out: &mut [u16]) {
    for (w, &word16) in packed_words.iter().enumerate() {
        let word = word16 as u16;
        for b in 0..16usize {
            let negative = (word >> b) & 1 == 1;
            // +1.0 / -1.0 as fp16 bits
            out[w * 16 + b] = if negative { 0xBF80 } else { 0x3F80 };
        }
    }
}

fn parity_of(v: usize) -> usize {
    v.count_ones() as usize & 1
}

/// Rotate each 128-value block along axis of the row-major [rows, cols]
/// FP64 matrix (upstream exl3_format.zig:135 rotate).
pub fn rotate(x: &mut [f64], rows: usize, cols: usize, axis: usize) {
    let inv = 1.0 / (HADAMARD_DIM as f64).sqrt();
    if axis == 0 {
        for c in 0..cols {
            for b in 0..rows / HADAMARD_DIM {
                rotate_block(x, cols, b * HADAMARD_DIM, c, axis, inv);
            }
        }
    } else {
        for r in 0..rows {
            for b in 0..cols / HADAMARD_DIM {
                rotate_block(x, cols, r, b * HADAMARD_DIM, axis, inv);
            }
        }
    }
}

fn rotate_block(x: &mut [f64], cols: usize, base_r: usize, base_c: usize, axis: usize, inv: f64) {
    let mut scratch = [0f64; HADAMARD_DIM];
    for (i, slot) in scratch.iter_mut().enumerate() {
        let mut sum = 0.0;
        for j in 0..HADAMARD_DIM {
            let h = if parity_of(i & j) == 1 { -1.0 } else { 1.0 } * inv;
            let v = if axis == 0 {
                x[(base_r + j) * cols + base_c]
            } else {
                x[base_r * cols + base_c + j]
            };
            sum += h * v;
        }
        *slot = sum;
    }
    for (i, &v) in scratch.iter().enumerate() {
        if axis == 0 {
            x[(base_r + i) * cols + base_c] = v;
        } else {
            x[base_r * cols + base_c + i] = v;
        }
    }
}

/// Decode W[K,N] as diag(suh) @ H_K @ W_q @ H_N @ diag(svh); scratch holds
/// 2*K*N FP64 values (upstream exl3_format.zig:158 dequantize).
#[allow(clippy::too_many_arguments)] // upstream exl3_format.zig:158's own signature
pub fn dequantize(
    w: Width,
    codebook: Codebook,
    trellis: &[i16],
    tiles_k: usize,
    tiles_n: usize,
    suh: &[u16],
    svh: &[u16],
    out: &mut [f64],
    scratch: &mut [f64],
) {
    let k = tiles_k * 16;
    let n = tiles_n * 16;
    let (wq_f64, wq_tail) = scratch.split_at_mut(k * n);
    let wq_bits: &mut [u16] = unsafe {
        std::slice::from_raw_parts_mut(wq_tail.as_mut_ptr() as *mut u16, k * n)
    };
    unpack(w, codebook, trellis, tiles_k, tiles_n, wq_bits);
    for (d, &s) in wq_f64.iter_mut().zip(wq_bits.iter()) {
        *d = f64_of_f16_bits(s);
    }
    rotate(wq_f64, k, n, 0);
    for (i, v) in wq_f64.iter_mut().enumerate() {
        *v *= f64_of_f16_bits(suh[i / n]);
    }
    rotate(wq_f64, k, n, 1);
    for (i, v) in wq_f64.iter_mut().enumerate() {
        *v *= f64_of_f16_bits(svh[i % n]);
    }
    out.copy_from_slice(wq_f64);
}

#[cfg(test)]
mod oracle_tests {
    //! Upstream exl3_format.zig's two oracle tests over
    //! `zig/tests/fixtures/exl3_oracle.bin` — the fixture the workspace
    //! carries at `crates/core/tests/fixtures/`.

    use super::*;
    use std::path::Path;

    fn load_oracle() -> Vec<u8> {
        std::fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/exl3_oracle.bin"))
            .expect("the oracle fixture")
    }

    fn u16_at(oracle: &[u8], at: usize) -> u16 {
        u16::from_le_bytes(oracle[at..at + 2].try_into().expect("2 bytes"))
    }

    fn u32_at(oracle: &[u8], at: usize) -> u32 {
        u32::from_le_bytes(oracle[at..at + 4].try_into().expect("4 bytes"))
    }

    fn u64_at(oracle: &[u8], at: usize) -> u64 {
        u64::from_le_bytes(oracle[at..at + 8].try_into().expect("8 bytes"))
    }

    struct Record {
        halves: u16,
        #[allow(dead_code)] // the fixture's own record; the states walk reads `w`
        codebook: Codebook,
        kt: u32,
        nt: u32,
        next: usize,
    }

    fn record_at(oracle: &[u8], start: usize) -> Record {
        let halves = u16_at(oracle, start);
        let codebook = match oracle[start + 2] {
            0 => Codebook::Inst3,
            1 => Codebook::Mcg,
            _ => Codebook::Mul1,
        };
        let kt = u32_at(oracle, start + 4);
        let nt = u32_at(oracle, start + 8);
        let w = Width { halves };
        // the fixture stores every tile's trellis words first (k-major),
        // then every tile's states
        Record {
            halves,
            codebook,
            kt,
            nt,
            next: start + 12 + kt as usize * nt as usize * (w.tile_words() * 2 + 256 * 4),
        }
    }

    #[test]
    fn the_reference_decoder_reproduces_the_numpy_oracle_on_every_codebook_and_width() {
        // upstream exl3_format.zig:218's test
        let oracle = load_oracle();
        assert_eq!(&oracle[0..8], b"EXL3ORAC");
        let count = u64_at(&oracle, 8);
        let mut at = 16usize;
        let mut tiles_checked = 0usize;
        for _ in 0..count {
            let rec = record_at(&oracle, at);
            let w = Width { halves: rec.halves };
            let words = w.tile_words();
            let trellis_base = at + 12;
            let states_base = trellis_base + rec.kt as usize * rec.nt as usize * words * 2;
            let mut tile = vec![0i16; 128]; // 8 bits is the widest: 128 words
            for tk in 0..rec.kt as usize {
                for tn in 0..rec.nt as usize {
                    let ti = tk * rec.nt as usize + tn;
                    let tile_at = trellis_base + ti * words * 2;
                    for (wi, chunk) in oracle[tile_at..tile_at + words * 2]
                        .chunks_exact(2)
                        .enumerate()
                    {
                        tile[wi] = i16::from_le_bytes(chunk.try_into().expect("2 bytes"));
                    }
                    let mut states = [0u32; 256];
                    tile_states(w, &tile[..words], &mut states);
                    let want_at = states_base + ti * 256 * 4;
                    for (p, state) in states.iter().enumerate() {
                        let want =
                            u32::from_le_bytes(oracle[want_at + p * 4..want_at + p * 4 + 4].try_into().expect("4 bytes"));
                        assert_eq!(want, *state);
                    }
                    tiles_checked += 1;
                }
            }
            at = rec.next;
        }
        assert_eq!(27 * 6, tiles_checked);

        let spots = u32_at(&oracle, at);
        at += 4;
        for _ in 0..spots {
            let codebook = match u16_at(&oracle, at) {
                0 => Codebook::Inst3,
                1 => Codebook::Mcg,
                _ => Codebook::Mul1,
            };
            let state = u16_at(&oracle, at + 2);
            let want_bits = u16_at(&oracle, at + 4);
            at += 6;
            let got = codebook_value(codebook, state);
            assert_eq!(want_bits, got);
        }
    }

    #[test]
    fn a_real_mcg_8_00_bpw_block_unpacks_and_dequantizes_to_the_oracles_values() {
        // upstream exl3_format.zig:265's test
        let oracle = load_oracle();
        let mut at = 16usize;
        let count = u64_at(&oracle, 8);
        for _ in 0..count {
            at = record_at(&oracle, at).next;
        }
        at += 4 + u32_at(&oracle, at) as usize * 6; // past the codebook spots

        let halves = u16_at(&oracle, at);
        let kt = u32_at(&oracle, at + 2) as usize;
        let nt = u32_at(&oracle, at + 6) as usize;
        let trellis_len = u32_at(&oracle, at + 10) as usize;
        at += 14;
        let w = Width { halves };
        assert_eq!(8, kt);
        assert_eq!(8, nt);

        let trellis: Vec<i16> = oracle[at..at + trellis_len]
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes(c.try_into().expect("2 bytes")))
            .collect();
        at += trellis_len;

        let suh_len = u32_at(&oracle, at) as usize;
        at += 4;
        let suh: Vec<u16> = oracle[at..at + suh_len]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes(c.try_into().expect("2 bytes")))
            .collect();
        at += suh_len;
        let svh_len = u32_at(&oracle, at) as usize;
        at += 4;
        let svh: Vec<u16> = oracle[at..at + svh_len]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes(c.try_into().expect("2 bytes")))
            .collect();
        at += svh_len;
        let wq_len = u32_at(&oracle, at) as usize;
        at += 4;
        let wq_want: Vec<u16> = oracle[at..at + wq_len]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes(c.try_into().expect("2 bytes")))
            .collect();
        at += wq_len;
        let dq_len = u32_at(&oracle, at) as usize;
        at += 4;
        let dq_want: Vec<f64> = oracle[at..at + dq_len]
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().expect("8 bytes")))
            .collect();

        let k = kt * 16;
        let n = nt * 16;
        let mut wq = vec![0u16; k * n];
        unpack(w, Codebook::Mcg, &trellis, kt, nt, &mut wq);
        assert_eq!(wq, wq_want);

        let mut scratch = vec![0f64; 2 * k * n];
        let mut dq = vec![0f64; k * n];
        dequantize(w, Codebook::Mcg, &trellis, kt, nt, &suh, &svh, &mut dq, &mut scratch);
        // The FP64 reference may sum Hadamard products in a different order.
        let mut max_diff = 0f64;
        let mut max_mag = 0f64;
        for (got, want) in dq.iter().zip(dq_want.iter()) {
            max_diff = max_diff.max((got - want).abs());
            max_mag = max_mag.max(want.abs());
        }
        assert!(max_diff <= 1e-9 * (1.0 + max_mag));
    }
}
