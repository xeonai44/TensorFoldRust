//! The Qwen3.5-2B affine projection and RMS norm on the host's cores: the
//! Metal kernels' rounding points and orders.
//!
//! Port of `zig/src/families/qwen3_5/cpu_kernels.zig` (339 lines), including
//! all three inline walks at `:236`, `:265` and `:283` and the portable
//! digest `0xae93e2f573b522de`.
//!
//! Labelled adaptations:
//! - Zig's `std.mem.Allocator` ownership (`pack` allocations and `free`) is
//!   owned `Vec` storage dropped on `Linear`'s drop; the `free` declaration
//!   has no Rust analogue.
//! - `std.Thread.spawn` error unions in `projectOn`/`rmsnormOn` surface as
//!   `std::io::Error` from safe scoped thread spawns; threads write disjoint
//!   column ranges into temporary buffers and the caller assembles `y`, so no
//!   raw pointers or `unsafe` are needed for the disjoint output writes.
//! - Float operations use Rust's strict IEEE `f32` arithmetic and
//!   `f32::mul_add` for Zig's `@mulAdd` (single-rounded FMA); `rsqrt` keeps
//!   the f64 intermediate rounded once to f32. The test-only Zig
//!   `DefaultPrng` extension (`int(u16)`, `float(f32)`, `floatNorm(f32)`,
//!   `std.math.pow(f32)`) and ziggurat table live under `#[cfg(test)]` so the
//!   sweep reproduces upstream's exact random inputs and digest.

pub use tensorfold_core::bf16_round::{bits as bf16_of, value as f32_of};

/// Inputs an affine group shares one scale and bias over.
/// Upstream: `cpu_kernels.zig:8  pub const group = 64`.
pub const GROUP: usize = 64;
/// Rows one `project` call takes at most (a prompt chunk).
/// Upstream: `cpu_kernels.zig:10  pub const max_rows = 128`.
pub const MAX_ROWS: usize = 128;
/// Threads `projectOn` and `rmsnormOn` split a call over at most.
/// Upstream: `cpu_kernels.zig:12  pub const max_threads = 64`.
pub const MAX_THREADS: usize = 64;

/// Affine words in tiles of eight columns: (tile, group, word j) holds the
/// eight columns' word j; tables likewise.
///
/// Upstream: `cpu_kernels.zig:17  pub const Linear`.
pub struct Linear {
    pub tiles: Vec<u32>,
    pub scales: Vec<u16>,
    pub biases: Vec<u16>,
    pub inputs: usize,
    pub outputs: usize,
    /// The accumulation chains the Metal kernel of this projection class runs
    /// (its `S`), reduced pairwise at the end.
    pub chains: usize,
}

impl Linear {
    /// Code `e` of output row `n` (the checkpoint's nibble), read through the
    /// tiles.
    ///
    /// Upstream: `cpu_kernels.zig:27  pub fn code`.
    #[must_use]
    pub fn code(&self, n: usize, e: usize) -> u32 {
        let groups = self.inputs / GROUP;
        let g = e / GROUP;
        let j = (e % GROUP) / 8;
        let word = self.tiles[((n / 8) * groups + g) * 8 * 8 + j * 8 + n % 8];
        (word >> (4 * (e % 8) as u32)) & 0xF
    }

    /// The group table entry of output row `n`, group `g`.
    ///
    /// Upstream: `cpu_kernels.zig:36  pub fn scale`.
    #[must_use]
    pub fn scale(&self, n: usize, g: usize) -> u16 {
        self.scales[((n / 8) * (self.inputs / GROUP) + g) * 8 + n % 8]
    }

    /// Upstream: `cpu_kernels.zig:40  pub fn bias`.
    #[must_use]
    pub fn bias(&self, n: usize, g: usize) -> u16 {
        self.biases[((n / 8) * (self.inputs / GROUP) + g) * 8 + n % 8]
    }
}

/// The checkpoint's row-major words [N][K/8] and tables [N][K/64] into the
/// tile order; N a multiple of eight.
///
/// Upstream: `cpu_kernels.zig:46  pub fn pack`.
///
/// # Errors
/// [`crate::Error::UnexpectedQwenTensor`] for an output count not divisible
/// by eight, input count not divisible by 64, chain count outside `1..=32`,
/// or mismatched source slice lengths.
pub fn pack(
    words: &[u32],
    scales: &[u16],
    biases: &[u16],
    outputs: usize,
    inputs: usize,
    chains: usize,
) -> Result<Linear, crate::Error> {
    if outputs % 8 != 0 || inputs % GROUP != 0 || chains == 0 || chains > 32 {
        return Err(crate::Error::UnexpectedQwenTensor);
    }
    let groups = inputs / GROUP;
    let words_row = inputs / 8;
    if words.len() != outputs * words_row
        || scales.len() != outputs * groups
        || biases.len() != outputs * groups
    {
        return Err(crate::Error::UnexpectedQwenTensor);
    }
    let mut tiles = vec![0u32; outputs * words_row];
    let mut ts = vec![0u16; outputs * groups];
    let mut tb = vec![0u16; outputs * groups];
    for t in 0..outputs / 8 {
        for g in 0..groups {
            for j in 0..8 {
                for col in 0..8 {
                    tiles[((t * groups + g) * 8 + j) * 8 + col] =
                        words[(t * 8 + col) * words_row + g * 8 + j];
                }
            }
            for col in 0..8 {
                ts[(t * groups + g) * 8 + col] = scales[(t * 8 + col) * groups + g];
                tb[(t * groups + g) * 8 + col] = biases[(t * 8 + col) * groups + g];
            }
        }
    }
    Ok(Linear {
        tiles,
        scales: ts,
        biases: tb,
        inputs,
        outputs,
        chains,
    })
}

/// A row for `project`: xf as fp32, xs each group's sum as qmm sums it
/// (eight blocks of eight, then the butterfly).
///
/// Upstream: `cpu_kernels.zig:69  pub fn prepareRow`.
pub fn prepare_row(x: &[u16], xf: &mut [f32], xs: &mut [f32]) {
    for (b, f) in x.iter().zip(xf.iter_mut()) {
        *f = f32_of(*b);
    }
    for g in 0..x.len() / GROUP {
        let src = &xf[g * GROUP..][..GROUP];
        let mut block = [0f32; 8];
        for (j, b) in block.iter_mut().enumerate() {
            let mut t = src[8 * j];
            for e in 1..8 {
                let sum = src[8 * j + e] + t;
                t = sum;
            }
            *b = t;
        }
        xs[g] = ((block[0] + block[1]) + (block[2] + block[3]))
            + ((block[4] + block[5]) + (block[6] + block[7]));
    }
}

/// The chains' pairwise reduction, `v[k] = v[k + w] + v[k]` for w = 1, 2,
/// 4, ... (simd_sum's order too).
///
/// Upstream: `cpu_kernels.zig:84  fn reduceChains`.
fn reduce_chains(v: &mut [[f32; 8]]) -> [f32; 8] {
    let mut width: usize = 1;
    while width < v.len() {
        let mut k: usize = 0;
        while k + width < v.len() {
            let next = v[k + width];
            for col in 0..8 {
                let sum = next[col] + v[k][col];
                v[k][col] = sum;
            }
            k += 2 * width;
        }
        width *= 2;
    }
    v[0]
}

/// `Out` is the output slice plus its row stride and the first global column
/// it holds. Upstream writes straight into `y` with stride `l.outputs`; the
/// threaded path writes each thread's disjoint column range into its own
/// contiguous buffer with `col_base` the range's first column.
struct Out<'a> {
    y: &'a mut [u16],
    stride: usize,
    col_base: usize,
}

/// TB tiles over RB rows: per group the MMA's own 64-term fma chain (step
/// outer, word inner), then qmm's chain update.
///
/// Upstream: `cpu_kernels.zig:94  fn tileRows`.
fn tile_rows<const TB: usize, const RB: usize>(
    l: &Linear,
    tile: usize,
    xf: &[f32],
    xs: &[f32],
    rb: usize,
    out: &mut Out<'_>,
) {
    let groups = l.inputs / GROUP;
    let chains = l.chains;
    let mut acc = [[[[0f32; 8]; 32]; RB]; TB];
    for g in 0..groups {
        let mut p = [[[0f32; 8]; RB]; TB];
        for s in 0..8 {
            let shift = 4 * s as u32;
            for j in 0..8 {
                for (t, pt) in p.iter_mut().enumerate() {
                    let base = (((tile + t) * groups + g) * 8 + j) * 8;
                    let mut codes = [0f32; 8];
                    for (code, word) in codes.iter_mut().zip(&l.tiles[base..][..8]) {
                        *code = ((*word >> shift) & 0xF) as f32;
                    }
                    for (r, pr) in pt.iter_mut().enumerate() {
                        let x = xf[(rb + r) * l.inputs + g * GROUP + 8 * j + s];
                        for (col, code) in codes.iter().enumerate() {
                            pr[col] = code.mul_add(x, pr[col]);
                        }
                    }
                }
            }
        }
        let chain = g % chains;
        for (t, (pt, ta)) in p.iter().zip(acc.iter_mut()).enumerate() {
            let at = ((tile + t) * groups + g) * 8;
            let mut sc = [0f32; 8];
            let mut bi = [0f32; 8];
            for (col, s) in sc.iter_mut().enumerate() {
                *s = f32_of(l.scales[at + col]);
            }
            for (col, b) in bi.iter_mut().enumerate() {
                *b = f32_of(l.biases[at + col]);
            }
            for (r, (pr, ar)) in pt.iter().zip(ta.iter_mut()).enumerate() {
                let xs_g = xs[(rb + r) * groups + g];
                for (col, p_col) in pr.iter().enumerate() {
                    let inner = sc[col].mul_add(*p_col, ar[chain][col]);
                    ar[chain][col] = bi[col].mul_add(xs_g, inner);
                }
            }
        }
    }
    for (t, ta) in acc.iter_mut().enumerate() {
        for (r, ar) in ta.iter_mut().enumerate() {
            let sum = reduce_chains(&mut ar[..chains]);
            let row = (rb + r) * out.stride;
            for (col, value) in sum.iter().enumerate() {
                let index = row + ((tile + t) * 8 - out.col_base) + col;
                out.y[index] = bf16_of(*value);
            }
        }
    }
}

/// Columns [n0, n1) of y = x · Wᵀ: eight rows a pass over one tile, then
/// single rows over four tiles (latency hidden).
///
/// Upstream: `cpu_kernels.zig:131  pub fn project`.
///
/// # Panics
/// When `rows > MAX_ROWS`, `n0`/`n1` are not multiples of eight, or `n1`
/// exceeds the projection's outputs (upstream's `std.debug.assert`).
pub fn project(
    l: &Linear,
    xf: &[f32],
    xs: &[f32],
    rows: usize,
    y: &mut [u16],
    n0: usize,
    n1: usize,
) {
    assert!(rows <= MAX_ROWS && n0 % 8 == 0 && n1 % 8 == 0 && n1 <= l.outputs);
    let mut out = Out {
        y,
        stride: l.outputs,
        col_base: 0,
    };
    project_into(l, xf, xs, rows, &mut out, n0, n1);
}

/// The tile loop of `project` over a borrowed row-strided output view.
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors upstream project's arguments plus the output view"
)]
fn project_into(
    l: &Linear,
    xf: &[f32],
    xs: &[f32],
    rows: usize,
    out: &mut Out<'_>,
    n0: usize,
    n1: usize,
) {
    let tiles = n1 / 8;
    let mut rb: usize = 0;
    while rb + 8 <= rows {
        let mut tile = n0 / 8;
        while tile < tiles {
            tile_rows::<1, 8>(l, tile, xf, xs, rb, out);
            tile += 1;
        }
        rb += 8;
    }
    while rb < rows {
        let mut tile = n0 / 8;
        while tile + 4 <= tiles {
            tile_rows::<4, 1>(l, tile, xf, xs, rb, out);
            tile += 4;
        }
        while tile < tiles {
            tile_rows::<1, 1>(l, tile, xf, xs, rb, out);
            tile += 1;
        }
        rb += 1;
    }
}

/// The same projection over `threads` threads, the caller one of them, each
/// over a run of whole tiles.
///
/// Upstream: `cpu_kernels.zig:147  pub fn projectOn`. Labelled adaptation:
/// each range writes to a temporary contiguous buffer and is copied into `y`
/// after joining, keeping the safe port free of raw-pointer output splits.
///
/// # Panics
/// When the projection/output shapes violate `project`'s assertion, or a
/// worker panics.
///
/// # Errors
/// A worker thread's start failure (upstream's `std.Thread.spawn` error).
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors upstream projectOn's arguments"
)]
pub fn project_on(
    l: &Linear,
    xf: &[f32],
    xs: &[f32],
    rows: usize,
    y: &mut [u16],
    threads: usize,
) -> Result<(), std::io::Error> {
    assert!(rows <= MAX_ROWS);
    let tiles = l.outputs / 8;
    // Upstream: `@max(1, @min(threads, tiles, max_threads))`.
    let n = threads.min(tiles).clamp(1, MAX_THREADS);
    if n <= 1 {
        project(l, xf, xs, rows, y, 0, 8 * tiles);
        return Ok(());
    }
    let ranges: Vec<(usize, usize)> = (0..n)
        .map(|t| {
            (
                8 * (t * tiles / n),
                8 * ((t + 1) * tiles / n),
            )
        })
        .collect();
    let parts = std::thread::scope(|scope| -> Result<Vec<(usize, usize, Vec<u16>)>, std::io::Error> {
        let mut handles = Vec::with_capacity(n - 1);
        for &(lo, hi) in &ranges[1..] {
            let width = hi - lo;
            let handle = std::thread::Builder::new().spawn_scoped(scope, move || {
                let mut buf = vec![0u16; rows * width];
                let mut out = Out {
                    y: &mut buf,
                    stride: width,
                    col_base: lo,
                };
                project_into(l, xf, xs, rows, &mut out, lo, hi);
                (lo, hi, buf)
            })?;
            handles.push(handle);
        }
        let (lo, hi) = ranges[0];
        let width = hi - lo;
        let mut buf = vec![0u16; rows * width];
        let mut out = Out {
            y: &mut buf,
            stride: width,
            col_base: lo,
        };
        project_into(l, xf, xs, rows, &mut out, lo, hi);
        let mut parts = Vec::with_capacity(n);
        parts.push((lo, hi, buf));
        for handle in handles {
            parts.push(handle.join().expect("CPU projection worker panicked"));
        }
        Ok(parts)
    })?;
    for (lo, hi, buf) in parts {
        let width = hi - lo;
        for r in 0..rows {
            y[r * l.outputs + lo..][..width].copy_from_slice(&buf[r * width..][..width]);
        }
    }
    Ok(())
}

/// Σ x² as the Metal norm sums it: 16 inputs a thread in an fma chain, 32
/// threads a simdgroup, groups of 512 in turn.
///
/// Upstream: `cpu_kernels.zig:161  fn sumSquares`.
fn sum_squares(x: &[u16]) -> f32 {
    let mut total: f32 = 0.0;
    let mut at: usize = 0;
    while at < x.len() {
        let mut lanes = [0f32; 32];
        for (t, lane) in lanes.iter_mut().enumerate() {
            let mut ss: f32 = 0.0;
            for &h in &x[at + 16 * t..][..16] {
                let v = f32_of(h);
                ss = v.mul_add(v, ss);
            }
            *lane = ss;
        }
        let mut width: usize = 1;
        while width < 32 {
            let mut k: usize = 0;
            while k + width < 32 {
                let sum = lanes[k + width] + lanes[k];
                lanes[k] = sum;
                k += 2 * width;
            }
            width *= 2;
        }
        total += lanes[0];
        at += 512;
    }
    total
}

/// `metal::rsqrt`'s portable form: 1 / sqrt(x) through float64, rounded once
/// to fp32.
///
/// Upstream: `cpu_kernels.zig:182  pub fn rsqrt`.
#[must_use]
pub fn rsqrt(x: f32) -> f32 {
    (1.0_f64 / f64::from(x).sqrt()) as f32
}

/// `qwen35_norm`'s row: out = bf16(w * (x * rsqrt(mean(x²) + eps))); the
/// row a multiple of 512 wide.
///
/// Upstream: `cpu_kernels.zig:187  pub fn rmsnorm`.
///
/// # Panics
/// When `x.len()` is not a multiple of 512 or `w`/`out` differ in length
/// (upstream's `std.debug.assert`).
pub fn rmsnorm(x: &[u16], w: &[u16], eps: f32, out: &mut [u16]) {
    assert!(x.len() % 512 == 0 && w.len() == x.len() && out.len() == x.len());
    let inv = rsqrt(sum_squares(x) / x.len() as f32 + eps);
    for ((o, &h), &ww) in out.iter_mut().zip(x).zip(w) {
        *o = bf16_of(f32_of(ww) * (f32_of(h) * inv));
    }
}

/// `rows` rows of the norm over `threads` threads, the caller one of them,
/// each over a run of whole rows.
///
/// Upstream: `cpu_kernels.zig:201  pub fn rmsnormOn`.
///
/// # Panics
/// When a row violates `rmsnorm`'s assertion, the output slice is too short,
/// or a worker panics.
///
/// # Errors
/// A worker thread's start failure (upstream's `std.Thread.spawn` error).
pub fn rmsnorm_on(
    x: &[u16],
    w: &[u16],
    eps: f32,
    rows: usize,
    out: &mut [u16],
    threads: usize,
) -> Result<(), std::io::Error> {
    // Upstream: `@max(1, @min(threads, rows, max_threads))`.
    let n = threads.min(rows).clamp(1, MAX_THREADS);
    let k = w.len();
    if n <= 1 {
        for r in 0..rows {
            rmsnorm(
                &x[r * k..][..k],
                w,
                eps,
                &mut out[r * k..][..k],
            );
        }
        return Ok(());
    }
    let ranges: Vec<(usize, usize)> = (0..n)
        .map(|t| (t * rows / n, (t + 1) * rows / n))
        .collect();
    std::thread::scope(|scope| -> Result<(), std::io::Error> {
        let (first0, end0) = ranges[0];
        let (chunk0, mut rest) = out.split_at_mut((end0 - first0) * k);
        let mut handles = Vec::with_capacity(n - 1);
        // Spawn rows 1.. first, keeping the caller's first range for this
        // thread, as upstream's caller-runs-range-zero order does.
        for &(first, end) in &ranges[1..] {
            let (chunk, tail) = rest.split_at_mut((end - first) * k);
            rest = tail;
            let handle = std::thread::Builder::new().spawn_scoped(scope, move || {
                for r in first..end {
                    let row = r - first;
                    rmsnorm(&x[r * k..][..k], w, eps, &mut chunk[row * k..][..k]);
                }
            })?;
            handles.push(handle);
        }
        for r in first0..end0 {
            let row = r - first0;
            rmsnorm(&x[r * k..][..k], w, eps, &mut chunk0[row * k..][..k]);
        }
        for h in handles {
            h.join().expect("CPU norm worker panicked");
        }
        Ok(())
    })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::OnceLock;
    use tensorfold_core::contract::zig_random::Random;
    use tensorfold_core::wyhash::Wyhash;

    /// Zig `std.Random`'s `int(u16)`, `float(f32)` and `floatNorm(f32)`
    /// over the existing byte-exact `DefaultPrng` (xoshiro256++).
    trait ZigRandomExt {
        fn u16(&mut self) -> u16;
        fn float_f32(&mut self) -> f32;
        fn float_norm_f32(&mut self) -> f32;
    }

    impl ZigRandomExt for Random {
        /// `int(u16)`: one two-byte fill draw of the low 16 bits.
        fn u16(&mut self) -> u16 {
            self.next() as u16
        }

        /// `float(f32)`: 23 mantissa bits and the leading-zero exponent
        /// (Random.zig f32 arm).
        fn float_f32(&mut self) -> f32 {
            let rand = self.next();
            let mut rand_lz = rand.leading_zeros();
            if rand_lz >= 41 {
                rand_lz = 41 + self.next().leading_zeros();
                if rand_lz == 41 + 64 {
                    rand_lz += ((self.next() as u32) | 0x7FF).leading_zeros();
                }
            }
            let mantissa = (rand as u32) & 0x7f_ffff;
            let exponent = (126 - rand_lz) << 23;
            f32::from_bits(exponent | mantissa)
        }

        /// `floatNorm(f32)`: ziggurat `NormDist` next_f64 cast to f32.
        fn float_norm_f32(&mut self) -> f32 {
            next_f64_norm(self) as f32
        }
    }

    const NORM_R: f64 = 3.654_152_885_361_009;
    const NORM_V: f64 = 0.00492867323399;

    fn norm_f(x: f64) -> f64 {
        (-x * x / 2.0).exp()
    }

    struct NormTable {
        x: [f64; 257],
        f: [f64; 257],
    }

    /// The compile-time `NormDist` table of Zig's `Random/ziggurat.zig`,
    /// generated with the same f64 `exp`/`log` formulas.
    fn norm_table() -> &'static NormTable {
        static TABLE: OnceLock<NormTable> = OnceLock::new();
        TABLE.get_or_init(|| {
            let mut x = [0f64; 257];
            let mut f = [0f64; 257];
            x[0] = NORM_V / norm_f(NORM_R);
            x[1] = NORM_R;
            for i in 0..254 {
                let last = x[2 + i - 1];
                x[2 + i] = (-2.0 * (NORM_V / last + norm_f(last)).ln()).sqrt();
            }
            x[256] = 0.0;
            for i in 0..257 {
                f[i] = norm_f(x[i]);
            }
            NormTable { x, f }
        })
    }

    fn norm_zero_case(rng: &mut Random, u: f64) -> f64 {
        let mut x: f64 = 1.0;
        let mut y: f64 = 0.0;
        while -2.0 * y < x * x {
            x = rng.float().ln() / NORM_R;
            y = rng.float().ln();
        }
        if u < 0.0 {
            x - NORM_R
        } else {
            NORM_R - x
        }
    }

    fn next_f64_norm(rng: &mut Random) -> f64 {
        let table = norm_table();
        loop {
            let bits = rng.next();
            let i = (bits & 0xFF) as usize;
            let repr = ((0x3ffu64 + 1) << 52) | (bits >> 12);
            let u = f64::from_bits(repr) - 3.0;
            let x = u * table.x[i];
            if x.abs() < table.x[i + 1] {
                return x;
            }
            if i == 0 {
                return norm_zero_case(rng, u);
            }
            if table.f[i + 1] + (table.f[i] - table.f[i + 1]) * rng.float()
                < norm_f(x)
            {
                return x;
            }
        }
    }

    /// Zig `std.math.pow(f32, 2, y)`'s Go-derived algorithm, exactly in f32.
    fn pow2_f32(y: f32) -> f32 {
        if y == 0.0 {
            return 1.0;
        }
        if y.is_nan() {
            return f32::NAN;
        }
        if y == 1.0 {
            return 2.0;
        }
        if y.is_infinite() {
            return if y > 0.0 { f32::INFINITY } else { 0.0 };
        }
        if y == 0.5 {
            return 2.0f32.sqrt();
        }
        if y == -0.5 {
            return 1.0 / 2.0f32.sqrt();
        }
        let abs = y.abs();
        let ipart = abs.trunc();
        let mut yi = ipart as i32;
        let mut yf = abs - ipart;
        let mut a1: f32 = 1.0;
        let mut ae: i32 = 0;
        if yf != 0.0 {
            if yf > 0.5 {
                yf -= 1.0;
                yi += 1;
            }
            a1 = (yf * 2.0f32.ln()).exp();
        }
        // frexp(2.0) = (0.5, 2)
        let mut x1: f32 = 0.5;
        let mut xe: i32 = 2;
        let mut i = yi;
        while i != 0 {
            if i & 1 == 1 {
                a1 *= x1;
                ae += xe;
            }
            x1 *= x1;
            xe <<= 1;
            if x1 < 0.5 {
                x1 += x1;
                xe -= 1;
            }
            i >>= 1;
        }
        if y < 0.0 {
            a1 = 1.0 / a1;
            ae = -ae;
        }
        let scale = f32::from_bits(((127 + ae) as u32) << 23);
        a1 * scale
    }

    /// Seeded weights of a projection class in the checkpoint's row-major
    /// order, packed.
    ///
    /// Upstream: `cpu_kernels.zig:221  fn synthetic`.
    fn synthetic(
        rnd: &mut Random,
        outputs: usize,
        inputs: usize,
        chains: usize,
    ) -> Result<Linear, crate::Error> {
        let mut words = vec![0u32; outputs * inputs / 8];
        let mut scales = vec![0u16; outputs * inputs / GROUP];
        let mut biases = vec![0u16; outputs * inputs / GROUP];
        for w in &mut words {
            *w = rnd.u32();
        }
        for (s, b) in scales.iter_mut().zip(biases.iter_mut()) {
            *s = bf16_of(rnd.float_f32() * 0.02 + 0.001);
            *b = bf16_of(-rnd.float_f32() * 0.2);
        }
        pack(&words, &scales, &biases, outputs, inputs, chains)
    }

    /// Mirrors `cpu_kernels.zig:236  test "pack reads every code, scale and
    /// bias of the row-major source through the tiles"`.
    #[test]
    fn pack_reads_every_code_scale_and_bias_of_the_row_major_source_through_the_tiles() {
        let mut rnd = Random::new(7);
        let n = 24;
        let kw = 192;
        let mut words = vec![0u32; n * kw / 8];
        let mut scales = vec![0u16; n * kw / GROUP];
        let mut biases = vec![0u16; n * kw / GROUP];
        for w in &mut words {
            *w = rnd.u32();
        }
        for (s, b) in scales.iter_mut().zip(biases.iter_mut()) {
            *s = rnd.u16();
            *b = rnd.u16();
        }
        let l = pack(&words, &scales, &biases, n, kw, 16).unwrap();
        for col in 0..n {
            for i in 0..kw {
                let want = (words[col * kw / 8 + i / 8] >> (4 * (i % 8) as u32)) & 15;
                assert_eq!(want, l.code(col, i));
            }
            for g in 0..kw / GROUP {
                assert_eq!(scales[col * (kw / GROUP) + g], l.scale(col, g));
                assert_eq!(biases[col * (kw / GROUP) + g], l.bias(col, g));
            }
        }
        assert!(matches!(
            pack(&words, &scales, &biases, n - 4, kw, 16),
            Err(crate::Error::UnexpectedQwenTensor)
        ));
    }

    /// Mirrors `cpu_kernels.zig:265  test "the correctly rounded rsqrt at
    /// exact points, and apart from 1 / sqrt(x) in fp32"`.
    #[test]
    fn the_correctly_rounded_rsqrt_at_exact_points_and_apart_from_1_over_sqrt_x_in_fp32() {
        assert_eq!(0.5f32, rsqrt(4.0));
        assert_eq!(0.125f32, rsqrt(64.0));
        assert_eq!(0.0f32, rsqrt(f32::INFINITY));
        assert!(rsqrt(-1.0).is_nan());
        let mut rnd = Random::new(5);
        let mut differs: usize = 0;
        for _ in 0..100_000 {
            let y = rnd.float_f32() * 100.0 + 1e-3;
            if 1.0 / y.sqrt() != rsqrt(y) {
                differs += 1;
            }
        }
        assert!(differs > 0);
    }

    /// Wyhash of every output byte of the sweep's fixed inputs: x86_64 and
    /// arm64 give these bytes, at any thread count.
    const PORTABLE_DIGEST: u64 = 0xae93_e2f5_73b5_22de;

    /// Mirrors `cpu_kernels.zig:283  test "the same bytes at 1 to 16 threads
    /// and at column splits every 8 columns to 256 and every 256 beyond, on
    /// every host"`.
    #[test]
    fn the_same_bytes_at_1_to_16_threads_and_at_column_splits_on_every_host() {
        let mut rnd = Random::new(11);
        let n = 2048;
        let kw = 2048;
        let rows = 128;
        let l = synthetic(&mut rnd, n, kw, 16).unwrap();
        let mut x = vec![0u16; rows * kw];
        for v in &mut x {
            let norm = rnd.float_norm_f32();
            let scale = pow2_f32(rnd.float_f32() * 16.0 - 8.0);
            *v = bf16_of(norm * scale);
        }
        let mut xf = vec![0f32; rows * kw];
        let mut xs = vec![0f32; rows * (kw / GROUP)];
        for r in 0..rows {
            prepare_row(
                &x[r * kw..][..kw],
                &mut xf[r * kw..][..kw],
                &mut xs[r * (kw / GROUP)..][..kw / GROUP],
            );
        }
        let mut want = vec![0u16; rows * n];
        project(&l, &xf, &xs, rows, &mut want, 0, n);
        let mut got = vec![0u16; rows * n];
        for threads in 1..17 {
            got.fill(0xffff);
            project_on(&l, &xf, &xs, rows, &mut got, threads).unwrap();
            assert_eq!(want, got, "threads {threads}");
        }
        let part = 9;
        let mut split: usize = 8;
        while split < n {
            got.fill(0xffff);
            project(&l, &xf, &xs, part, &mut got, 0, split);
            project(&l, &xf, &xs, part, &mut got, split, n);
            assert_eq!(
                want[0..part * n],
                got[0..part * n],
                "column split {split}"
            );
            split += if split < 256 { 8 } else { 256 };
        }
        let k = 1024;
        let mut h = vec![0u16; rows * k];
        for v in &mut h {
            *v = bf16_of(rnd.float_norm_f32() * 3.0);
        }
        let mut w = vec![0u16; k];
        for v in &mut w {
            *v = bf16_of(rnd.float_f32() + 0.5);
        }
        let mut want_norm = vec![0u16; rows * k];
        rmsnorm_on(&h, &w, 1e-6, rows, &mut want_norm, 1).unwrap();
        let mut got_norm = vec![0u16; rows * k];
        for threads in 2..17 {
            got_norm.fill(0xffff);
            rmsnorm_on(&h, &w, 1e-6, rows, &mut got_norm, threads).unwrap();
            assert_eq!(want_norm, got_norm, "norm threads {threads}");
        }
        let mut hash = Wyhash::init(0);
        let mut bytes = Vec::with_capacity(want.len() * 2);
        for v in &want {
            bytes.extend_from_slice(&v.to_ne_bytes());
        }
        hash.update(&bytes);
        bytes.clear();
        for v in &want_norm {
            bytes.extend_from_slice(&v.to_ne_bytes());
        }
        hash.update(&bytes);
        assert_eq!(PORTABLE_DIGEST, hash.final_());
    }
}
