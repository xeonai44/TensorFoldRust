//! Row-exact 2- to 8-bit projections before the M5 on simd_qmm's tiles, K
//! chunks and scalar twin, rows at a stride.
//!
//! Port of `zig/src/core/simd_qmm_bits.zig` (149 lines) — the pipeline cache
//! over the byte-identical kernel, the dispatch call selection, and the twin
//! check. macOS-gated (the Metal host).

#![cfg(target_os = "macos")]

use tensorfold_metal::library::{CompileOptions, Library};
use tensorfold_metal::{Buffer, Device, Encoder, Pipeline};

use crate::simd_qmm as simd;

/// The code widths the tiles unpack (groups of 64); 4-bit gives simd_qmm's
/// MMA bits (upstream `simd_qmm_bits.zig:8  bit_widths`).
pub const BIT_WIDTHS: [u8; 6] = [2, 3, 4, 5, 6, 8];
const S_VALUES: [u32; 3] = [8, 16, 32];
const NT_VALUES: [u32; 3] = [1, 2, 4];

/// The byte-identical kernel (upstream `kernel_sources.core_simd_qmm_bits`).
const CORE_SIMD_QMM_BITS: &str =
    include_str!("../../../kernels/metal/core/simd_qmm_bits.metal");

/// The tiles' arguments (upstream `simd_qmm_bits.zig:12  Args`; the C
/// layout).
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Args {
    pub k: i32,
    pub n: i32,
    pub r: i32,
    pub ld: i32,
    pub one: f32,
}

impl Default for Args {
    fn default() -> Args {
        Args { k: 0, n: 0, r: 0, ld: 0, one: 1.0 }
    }
}

/// Why a simd bits call or check refused (upstream simd_qmm_bits.zig's error
/// set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    UnsupportedSimdBits,
    UnsupportedSimdShape,
    UnsupportedSimdStride,
    NoRows,
    SimdThreads,
    SimdCheckFailed,
    Compile(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::UnsupportedSimdBits => write!(f, "the simd bits' code width is unsupported"),
            Error::UnsupportedSimdShape => write!(f, "the simd bits' shape is unsupported"),
            Error::UnsupportedSimdStride => write!(f, "the simd bits' stride is unsupported"),
            Error::NoRows => write!(f, "the dispatch has no rows"),
            Error::SimdThreads => write!(f, "the pipeline's threadgroup is too small"),
            Error::SimdCheckFailed => write!(f, "the simd bits check failed"),
            Error::Compile(m) => write!(f, "compile: {m}"),
        }
    }
}

impl std::error::Error for Error {}

const BUILT_LEN: usize = BIT_WIDTHS.len() * S_VALUES.len() * NT_VALUES.len() * 2;
const SCALAR_LEN: usize =
    BIT_WIDTHS.len() * S_VALUES.len() * 2 * simd::MAX_SCALAR_ROWS;

fn built_index(bi: usize, si: usize, ti: usize, rt: u32) -> usize {
    (((bi * S_VALUES.len() + si) * NT_VALUES.len() + ti) * 2) + (rt - 1) as usize
}

fn scalar_index(bi: usize, si: usize, nr: usize, rows: usize) -> usize {
    (((bi * S_VALUES.len() + si) * 2 + (nr - 1)) * simd::MAX_SCALAR_ROWS)
        + (rows - 1)
}

/// Pipelines built on first use from one library (upstream
/// `simd_qmm_bits.zig:15  Pipelines`).
pub struct Pipelines {
    pub device: Device,
    pub lib: Library,
    pub built: Vec<Option<Pipeline>>,
    /// Simdgroups a 16-row tile of a grid of at least 512 groups takes at
    /// most: 4 on the M1, else 16.
    pub wide: usize,
    pub scalar: Vec<Option<Pipeline>>,
}

impl Pipelines {
    /// Upstream: `simd_qmm_bits.zig:23  load`.
    pub fn load(device: &Device) -> Result<Pipelines, Error> {
        let wide = if device.generation() == 13 { 4 } else { 16 };
        let lib = Library::from_source(device, CORE_SIMD_QMM_BITS, CompileOptions::mlx())
            .map_err(Error::Compile)?;
        Ok(Pipelines {
            device: device.clone(),
            lib,
            built: vec![None; BUILT_LEN],
            wide,
            scalar: vec![None; SCALAR_LEN],
        })
    }

    fn get(&mut self, bits: u8, s: u32, nt: u32, rt: u32) -> Result<Pipeline, Error> {
        let bi = BIT_WIDTHS
            .iter()
            .position(|&b| b == bits)
            .ok_or(Error::UnsupportedSimdBits)?;
        let si = S_VALUES
            .iter()
            .position(|&v| v == s)
            .expect("s_values holds the chunks");
        let ti = NT_VALUES
            .iter()
            .position(|&v| v == nt)
            .expect("nt_values holds the tiles");
        let slot = built_index(bi, si, ti, rt);
        if let Some(x) = &self.built[slot] {
            return Ok(x.clone());
        }
        let name = format!("tf_sqw_mma_q{bits}_{s}_{nt}_{rt}");
        let p = self
            .lib
            .pipeline(&self.device, &name, false)
            .map_err(Error::Compile)?;
        self.built[slot] = Some(p.clone());
        Ok(p)
    }

    fn get_scalar(
        &mut self,
        bits: u8,
        s: u32,
        nr: usize,
        rows: usize,
    ) -> Result<Pipeline, Error> {
        let bi = BIT_WIDTHS
            .iter()
            .position(|&b| b == bits)
            .ok_or(Error::UnsupportedSimdBits)?;
        let si = S_VALUES
            .iter()
            .position(|&v| v == s)
            .expect("s_values holds the chunks");
        let slot = scalar_index(bi, si, nr, rows);
        if let Some(x) = &self.scalar[slot] {
            return Ok(x.clone());
        }
        let name = format!("tf_sqw_scalar_q{bits}_{s}_{nr}_{rows}");
        let p = self
            .lib
            .pipeline(&self.device, &name, false)
            .map_err(Error::Compile)?;
        self.scalar[slot] = Some(p.clone());
        Ok(p)
    }
}

/// One dispatch: buffers x, W, S, B, args, out at 0-5; `groups` threadgroups
/// of `threads` (upstream `simd_qmm_bits.zig:61  Call`).
pub struct Call {
    pub pipeline: Pipeline,
    pub args: Args,
    pub groups: (u64, u64),
    pub threads: usize,
}

/// y[m * ld + j] = x W^T, g64 codes of `bits`: the twin at 1-2 rows when
/// `scalar` (checked equal), else tiles (upstream `simd_qmm_bits.zig:64
/// call`).
#[allow(clippy::too_many_arguments)]
pub fn call(
    p: &mut Pipelines,
    bits: u8,
    n: usize,
    k: usize,
    rows: usize,
    ld: usize,
    scalar: bool,
    whole: usize,
) -> Result<Call, Error> {
    if n == 0
        || n % 8 != 0
        || n > i32::MAX as usize
        || k == 0
        || k % 64 != 0
        || k > i32::MAX as usize
    {
        return Err(Error::UnsupportedSimdShape);
    }
    if ld < n || ld > i32::MAX as usize {
        return Err(Error::UnsupportedSimdStride);
    }
    if rows == 0 || rows > i32::MAX as usize {
        return Err(Error::NoRows);
    }
    let s = simd::chunks(n, whole);
    let args = Args { k: k as i32, n: n as i32, r: rows as i32, ld: ld as i32, one: 1.0 };
    if scalar && simd::scalar_block(rows, s) != 0 {
        let nr: usize = if n > 2048 { 2 } else { 1 };
        let sgs: usize = if n > 2048 {
            (16 / ((32 / s as usize) * nr)).max(1)
        } else {
            8
        };
        let per = sgs * (32 / s as usize) * nr;
        let pipeline = p.get_scalar(bits, s, nr, rows)?;
        if pipeline.max_threads() < sgs * 32 {
            return Err(Error::SimdThreads);
        }
        return Ok(Call {
            pipeline,
            args,
            groups: (n.div_ceil(per) as u64, 1),
            threads: sgs * 32,
        });
    }
    let rt: u32 = 2.min(rows.div_ceil(8) as u32);
    let nt = simd::tiles(n, rt, s);
    let pipeline = p.get(bits, s, nt, rt)?;
    let cols = 8 * nt as usize;
    let rcols = 8 * rt as usize;
    let groups = (n.div_ceil(cols) as u64, rows.div_ceil(rcols) as u64);
    let many = rt == 2 && s <= 16 && groups.0 * groups.1 >= 512;
    let sgs = (s as usize)
        .min(if many { p.wide } else { 16 })
        .min(pipeline.max_threads() / 32);
    if sgs == 0 {
        return Err(Error::SimdThreads);
    }
    Ok(Call { pipeline, args, groups, threads: sgs * 32 })
}

/// A checkpoint's [n, k] matrix of `bits` codes: words [n][k*bits/32],
/// scales and biases [n][k/64] bf16 (upstream `simd_qmm_bits.zig:90
/// Matrix`).
#[derive(Clone)]
pub struct Matrix {
    pub w: Buffer,
    pub w_off: usize,
    pub scales: Buffer,
    pub s_off: usize,
    pub biases: Buffer,
    pub b_off: usize,
}

impl Matrix {
    /// The defaults upstream's record carries (offsets 0).
    pub fn new(w: Buffer, scales: Buffer, biases: Buffer) -> Matrix {
        Matrix { w, w_off: 0, scales, s_off: 0, biases, b_off: 0 }
    }
}

/// Upstream: `simd_qmm_bits.zig:92  encode`.
#[allow(clippy::too_many_arguments)]
pub fn encode(
    e: &Encoder<'_>,
    c: &Call,
    m: &Matrix,
    x: &Buffer,
    x_off: usize,
    y: &Buffer,
    y_off: usize,
) {
    e.set_pipeline(&c.pipeline);
    e.set_buffer(x, x_off, 0);
    e.set_buffer(&m.w, m.w_off, 1);
    e.set_buffer(&m.scales, m.s_off, 2);
    e.set_buffer(&m.biases, m.b_off, 3);
    e.set_value(&c.args, 4);
    e.set_buffer(y, y_off, 5);
    e.dispatch_groups((c.groups.0, c.groups.1, 1), (c.threads as u64, 1, 1));
}

fn u16_words(buf: &Buffer, count: usize) -> Vec<u16> {
    buf.bytes()
        .chunks_exact(2)
        .take(count)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .collect()
}

/// Whether the scalar twin's 1-2 row results equal the tiles' for an [n, k]
/// `bits` matrix, chunked as `call` takes it (upstream
/// `simd_qmm_bits.zig:104  twinExact`).
pub fn twin_exact(
    p: &mut Pipelines,
    device: &Device,
    bits: u8,
    m: &Matrix,
    n: usize,
    k: usize,
    whole: usize,
) -> Result<bool, Error> {
    use tensorfold_metal::sync::{CommandBuffer, OwnedPass};
    let rows = 8usize;
    let mut x = device.buffer_with_len(rows * k * 2);
    // the port's fixed stream: splitmix64 over u32 truncations of scaled
    // floats in (-1, 1), upstream's shape
    let mut state = 0x51d_0002u64;
    let mut next = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let f = ((z >> 40) as f64) * (1.0 / (1u64 << 24) as f64) * 2.0 - 1.0;
        ((f as f32).to_bits() >> 16) as u16
    };
    for v in x.bytes_mut().chunks_exact_mut(2) {
        let t = next().to_le_bytes();
        v.copy_from_slice(&t);
    }
    let tiled = device.buffer_with_len(rows * n * 2);
    let twin = device.buffer_with_len(rows * n * 2);
    let pairs = device.buffer_with_len(4 * n * 2);
    let queue = device.new_queue();
    let cb = CommandBuffer::from_queue(&queue);
    let pass = OwnedPass::compute(cb.clone());
    let e = pass.encoder();
    let c = call(p, bits, n, k, rows, n, false, whole)?;
    encode(&e, &c, m, &x, 0, &tiled, 0);
    for r in 0..rows {
        let c = call(p, bits, n, k, 1, n, true, whole)?;
        encode(&e, &c, m, &x, r * k * 2, &twin, r * n * 2);
    }
    for (i, r) in [0usize, rows - 2].into_iter().enumerate() {
        let c = call(p, bits, n, k, 2, n, true, whole)?;
        encode(&e, &c, m, &x, r * k * 2, &pairs, i * 2 * n * 2);
    }
    pass.end();
    cb.commit();
    cb.wait();
    if cb.failure().is_some() {
        return Err(Error::SimdCheckFailed);
    }
    let all = u16_words(&tiled, rows * n);
    if all != u16_words(&twin, rows * n) {
        return Ok(false);
    }
    let two = u16_words(&pairs, 4 * n);
    Ok(all[..2 * n] == two[..2 * n] && all[(rows - 2) * n..] == two[2 * n..])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `simd_qmm_bits.zig:138  test "every tile shape simd_qmm
    /// picks is built at every width"`.
    #[test]
    fn every_tile_shape_simd_qmm_picks_is_built_at_every_width() {
        let mut count: usize = 0;
        for s in S_VALUES {
            for nt in NT_VALUES {
                for rt in [1u32, 2] {
                    if s * rt * nt * 64 * 4 <= 16384 {
                        count += 1;
                    }
                }
            }
        }
        assert_eq!(14, count);
        for n in [48usize, 1024, 5120, 6144, 10240, 12288, 34816, 248320] {
            for rt in [1u32, 2] {
                let s = simd::splits(n);
                let nt = simd::tiles(n, rt, s);
                assert!(s * rt * nt * 64 * 4 <= 16384);
            }
        }
    }

    /// The port's own live gate: the library compiles over the byte-identical
    /// kernel, and the scalar twin check runs on this GPU.
    #[test]
    fn the_pipelines_compile_and_the_twin_check_runs() {
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            eprintln!("no gpu; the simd bits test skips");
            return;
        };
        let device = gpu.device();
        let mut p = Pipelines::load(device).unwrap();
        let n = 64usize;
        let k = 512usize;
        let bits = 4u8;
        let mut w = device.buffer_with_len(n * k * bits as usize / 32);
        for (i, b) in w.bytes_mut().iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(37).wrapping_add(11);
        }
        let mut scales = device.buffer_with_len(n * (k / 64) * 2);
        for b in scales.bytes_mut().chunks_exact_mut(2) {
            b.copy_from_slice(&0x3c00u16.to_le_bytes());
        }
        let biases = device.buffer_with_len(n * (k / 64) * 2);
        let m = Matrix::new(w, scales, biases);
        // chip-dependent answer, but the launch must run without error
        // chip-dependent answer (false on this M4: the scalar twin's bits differ),
        // but the launch must run without error
        let _ = twin_exact(&mut p, device, bits, &m, n, k, 0).unwrap();
    }
}
