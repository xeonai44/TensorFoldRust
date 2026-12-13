//! bf16 helpers, and a 640 tile's resized tables in the release's own fp32
//! steps (measured bit for bit, black box).
//!
//! Port of `zig/src/families/uocr/resize.zig` (151 lines).

/// `v` as bf16 bits; a NaN is the quiet `0x7fc0`.
///
/// Upstream: `resize.zig:4  pub fn bf16`.
pub fn bf16(v: f32) -> u16 {
    let u = v.to_bits();
    if v.is_nan() {
        return 0x7fc0;
    }
    (u.wrapping_add(0x7fff).wrapping_add((u >> 16) & 1) >> 16) as u16
}

/// The f32 of bf16 bits.
///
/// Upstream: `resize.zig:10  pub fn widen`.
pub fn widen(h: u16) -> f32 {
    f32::from_bits(u32::from(h) << 16)
}

/// Keys' cubic kernel (a = -0.5) at x >= 0, in fp32 with fused steps, as the
/// release's resize rounds it.
fn cubic(x: f32) -> f32 {
    let a: f32 = -0.5;
    if x < 1.0 {
        return ((a + 2.0).mul_add(x, -(a + 3.0)) * x).mul_add(x, 1.0);
    }
    if x < 2.0 {
        return (a.mul_add(x, -(5.0 * a)).mul_add(x, 8.0 * a)).mul_add(x, -(4.0 * a));
    }
    0.0
}

/// One output's taps: inputs `lo .. lo + w.len` with their weights.
struct Taps {
    lo: usize,
    w: Vec<f32>,
}

/// Antialiased bicubic shrink taps, all in fp32: output i centred at
/// `(i + 0.5) scale`, weights divided by their sum.
fn bicubic_taps(n_in: usize, n_out: usize) -> Vec<Taps> {
    assert!(n_out <= n_in, "{n_out} outputs of {n_in} inputs");
    let scale = n_in as f32 / n_out as f32;
    let support = 2.0 * scale;
    let inv = 1.0 / scale;
    let mut out = Vec::with_capacity(n_out);
    for i in 0..n_out {
        let centre = scale * (i as f32 + 0.5);
        let lo: usize = ((centre - support + 0.5) as i64).max(0) as usize;
        let hi: usize = ((centre + support + 0.5) as i64).min(n_in as i64) as usize;
        let mut w = vec![0f32; hi - lo];
        let mut total: f32 = 0.0;
        for (j, weight) in (lo..).zip(w.iter_mut()) {
            *weight = cubic((j as f32 - centre).mul_add(inv, 0.5 * inv).abs());
            total += *weight;
        }
        for weight in &mut w {
            *weight /= total;
        }
        out.push(Taps { lo, w });
    }
    out
}

/// One output's fp32 sum over its taps, left to right, each tap after the
/// first fused: `at(j)` reads input j.
fn tap_sum(t: &Taps, at: impl Fn(usize) -> f32) -> f32 {
    let mut s = at(t.lo) * t.w[0];
    for (j, &w) in (t.lo + 1..).zip(&t.w[1..]) {
        s = at(j).mul_add(w, s);
    }
    s
}

/// Rows `[n_in^2, ch]` bf16 shrunk to fp32 `[n_out^2, ch]` by the bicubic
/// taps, along each row first, then down columns.
///
/// Upstream: `resize.zig:55  pub fn bicubicGrid32`.
pub fn bicubic_grid32(src: &[u16], n_in: usize, n_out: usize, ch: usize, out: &mut [f32]) {
    assert!(
        src.len() == n_in * n_in * ch && out.len() == n_out * n_out * ch,
        "a {n_in} grid of {ch} channels to {n_out}"
    );
    let taps = bicubic_taps(n_in, n_out);
    let mut mid = vec![0f32; n_in * n_out * ch];
    for y in 0..n_in {
        for (x, t) in taps.iter().enumerate() {
            for c in 0..ch {
                mid[(y * n_out + x) * ch + c] =
                    tap_sum(t, |j| widen(src[y * n_in * ch + c + j * ch]));
            }
        }
    }
    for (y, t) in taps.iter().enumerate() {
        for x in 0..n_out {
            for c in 0..ch {
                out[(y * n_out + x) * ch + c] = tap_sum(t, |j| mid[x * ch + c + j * (n_out * ch)]);
            }
        }
    }
}

/// [`bicubic_grid32`], each value then rounded to bf16 (the tables the
/// encoder adds).
///
/// Upstream: `resize.zig:85  pub fn bicubicGrid`.
pub fn bicubic_grid(src: &[u16], n_in: usize, n_out: usize, ch: usize, out: &mut [u16]) {
    let mut wide = vec![0f32; out.len()];
    bicubic_grid32(src, n_in, n_out, ch, &mut wide);
    for (o, v) in out.iter_mut().zip(wide) {
        *o = bf16(v);
    }
}

/// Rows `[n_in, ch]` bf16 resized linearly to fp32 `[n_out, ch]`: output i at
/// `max(fma(scale, i + 0.5, -0.5), 0)`, fused.
///
/// Upstream: `resize.zig:93  pub fn linearRows32`.
pub fn linear_rows32(src: &[u16], n_in: usize, n_out: usize, ch: usize, out: &mut [f32]) {
    assert!(
        src.len() == n_in * ch && out.len() == n_out * ch,
        "{n_in} rows of {ch} to {n_out}"
    );
    let scale = n_in as f32 / n_out as f32;
    for i in 0..n_out {
        let x = scale.mul_add(i as f32 + 0.5, -0.5).max(0.0);
        let lo = x as usize;
        let hi = if lo < n_in - 1 { lo + 1 } else { lo };
        let f1 = x - lo as f32;
        let f0 = 1.0 - f1;
        for c in 0..ch {
            out[i * ch + c] = widen(src[lo * ch + c]).mul_add(f0, widen(src[hi * ch + c]) * f1);
        }
    }
}

/// [`linear_rows32`], each value then rounded to bf16.
///
/// Upstream: `resize.zig:109  pub fn linearRows`.
pub fn linear_rows(src: &[u16], n_in: usize, n_out: usize, ch: usize, out: &mut [u16]) {
    let mut wide = vec![0f32; out.len()];
    linear_rows32(src, n_in, n_out, ch, &mut wide);
    for (o, v) in out.iter_mut().zip(wide) {
        *o = bf16(v);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The test inputs: bf16 bits of mixed signs and magnitudes (2^-7 to 2^8)
    /// from a fixed formula.
    fn probe(i: usize) -> u16 {
        ((((i * 7919) % 2) << 15) | ((120 + (i * 31) % 16) << 7) | ((i * 97) % 128)) as u16
    }

    /// Mirrors resize.zig:121: the tile resizes give the release's fp32 bits
    /// (outputs of its resize on these inputs).
    #[test]
    fn the_tile_resizes_give_the_releases_fp32_bits() {
        // A 9 x 9 grid of 2 channels shrunk to 5 x 5; rounding the float64
        // result once to fp32 misses 47 of these 50.
        const CUBIC_BITS: [u32; 50] = [
            0x42da1050, 0xc330c4d0, 0x42077b28, 0xc136b7e0, 0xbd89eb9f, 0x40c69083, 0xc0a210e3,
            0xc1399d6a, 0x42723fcf, 0xc35a83b9, 0x421b757f, 0xc11424d3, 0x3f69afdc, 0x40c5d996,
            0xc0e78ef1, 0xc1970b63, 0x423f2169, 0xc32323c4, 0x42d444b4, 0xc2797333, 0x3ed21167,
            0x410cca44, 0xc0d807ef, 0xc1b4f941, 0x42366ec4, 0xc33b1445, 0x428fb517, 0xc292637b,
            0x4094e1d6, 0x40615566, 0xc0c52b32, 0xc1f6e533, 0x424cf01c, 0xc34c55bb, 0x42a7d07c,
            0xc279521c, 0x40e8f5f0, 0x409e3179, 0xbf5466a4, 0x40a52bf4, 0x425e016a, 0xc380e610,
            0x42b32dff, 0xc29be992, 0x409ee987, 0x4098fa32, 0xbf727214, 0x40a0c01f, 0x3caa4021,
            0xc291bca3,
        ];
        let mut grid = [0u16; 9 * 9 * 2];
        for (i, v) in grid.iter_mut().enumerate() {
            *v = probe(i);
        }
        let mut got = [0f32; 5 * 5 * 2];
        bicubic_grid32(&grid, 9, 5, 2, &mut got);
        for (want, v) in CUBIC_BITS.iter().zip(got) {
            assert_eq!(*want, v.to_bits());
        }

        // 13 rows of 3 resized to 7; float64 rounded once misses 18 of these
        // 21.
        const LINEAR_BITS: [u32; 21] = [
            0x3ffa4001, 0xbf4c6db8, 0x3eac524a, 0xc2eecbdd, 0x424b60eb, 0xc1a7ea8d, 0x424e724a,
            0xc1b22493, 0x41182001, 0x3f3a0000, 0xbe9b0000, 0x3e7c0000, 0xbc0edba0, 0xc3c0da8f,
            0x43264869, 0xc1672484, 0x40b66dac, 0xc0d5248a, 0xbf33b6e4, 0x3e8b492d, 0xbdea4932,
        ];
        let mut line = [0u16; 13 * 3];
        for (i, v) in line.iter_mut().enumerate() {
            *v = probe(i + 1000);
        }
        let mut rows = [0f32; 7 * 3];
        linear_rows32(&line, 13, 7, 3, &mut rows);
        for (want, v) in LINEAR_BITS.iter().zip(rows) {
            assert_eq!(*want, v.to_bits());
        }

        // The bf16 entry points round those same values.
        let mut half = [0u16; 5 * 5 * 2];
        bicubic_grid(&grid, 9, 5, 2, &mut half);
        for (h, v) in half.iter().zip(got) {
            assert_eq!(*h, bf16(v));
        }
    }
}
