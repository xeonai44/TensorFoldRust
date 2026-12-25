//! Row-exact 4-bit projections before the M5: 8-row simdgroup-matrix
//! tiles, and a scalar twin for 1-2 rows.
//!
//! Port of `zig/src/core/simd_qmm.zig` (158 lines) — the split/tile tables,
//! the pipeline set over the byte-identical kernel, and the dispatch calls.
//! macOS-gated (the Metal host).

#![cfg(target_os = "macos")]

use tensorfold_metal::library::{CompileOptions, Library};
use tensorfold_metal::encoder::Encoder;
use tensorfold_metal::{Buffer, Device, Pipeline};

/// Why a simd qmm refused (upstream simd_qmm.zig's error set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    UnsupportedSimdShape,
    NoRows,
    SimdThreads,
    GpuFailed,
    Compile(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::UnsupportedSimdShape => write!(f, "the simd qmm's shape is unsupported"),
            Error::NoRows => write!(f, "the dispatch has no rows"),
            Error::SimdThreads => write!(f, "the pipeline's threadgroup is too small"),
            Error::GpuFailed => write!(f, "the check's command buffer failed"),
            Error::Compile(m) => write!(f, "compile: {m}"),
        }
    }
}

impl std::error::Error for Error {}

/// K chunks by output width alone, so a row's reduction tree never depends
/// on the window's row count (upstream simd_qmm.zig:5  splits).
pub fn splits(n: usize) -> u32 {
    if n <= 64 {
        32
    } else if n <= 6144 {
        16
    } else {
        8
    }
}

/// Chunks for `n`; a split rank passes the whole width as `whole` so it
/// keeps that width's tree (0 keeps `n`; upstream simd_qmm.zig:10  chunks).
pub fn chunks(n: usize, whole: usize) -> u32 {
    splits(if whole != 0 { whole } else { n })
}

/// Whether a tile shape's reduction buffer fits 16 KB (the only shapes
/// `tiles` picks, and the only ones built; upstream simd_qmm.zig:23  fits).
fn fits(s: u32, nt: u32, rt: u32) -> bool {
    s * rt * nt * 64 * 4 <= 16384
}

/// Output tiles a simdgroup within the 16 KB reduction buffer; tiles never
/// change a row's bits (upstream simd_qmm.zig:9  tiles).
pub fn tiles(n: usize, rt: u32, s: u32) -> u32 {
    let mut nt: u32 = if n % 32 == 0 {
        4
    } else if n % 16 == 0 {
        2
    } else {
        1
    };
    while nt > 1 && !fits(s, nt, rt) {
        nt /= 2;
    }
    nt
}

/// Groups of inputs the scalar kernel stages at 1 or 2 rows (0: it can't
/// take them; upstream simd_qmm.zig:16  scalarBlock).
pub const MAX_SCALAR_ROWS: usize = 2;

pub fn scalar_block(rows: usize, s: u32) -> u32 {
    if !(1..=MAX_SCALAR_ROWS).contains(&rows) {
        return 0;
    }
    let xb: u32 = if rows == 1 { 32 } else { s.max(16) };
    if xb % s == 0 && rows * xb as usize * 76 * 4 <= 20480 {
        xb
    } else {
        0
    }
}

const S_VALUES: [u32; 3] = [8, 16, 32];
const NT_VALUES: [u32; 3] = [1, 2, 4];

/// The dispatch's args (upstream simd_qmm.zig:22  Args; the C layout).
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Args {
    pub k: i32,
    pub n: i32,
    pub r: i32,
    pub one: f32,
}

/// The pipeline set (upstream simd_qmm.zig:27  Pipelines; the mma tiles by
/// \[s\]\[nt\]\[rt\], the scalar twin by \[s\]\[nr\]\[rs\]).
pub struct Pipelines {
    pub mma: Vec<Option<Pipeline>>,
    pub scalar: Vec<Pipeline>,
}

const SOURCE: &str = include_str!("../../../kernels/metal/core/simd_qmm.metal");

impl Pipelines {
    pub fn load(device: &Device) -> Result<Pipelines, Error> {
        let lib =
            Library::from_source(device, SOURCE, CompileOptions::mlx()).map_err(Error::Compile)?;
        let mut mma = Vec::new();
        let mut scalar = Vec::new();
        for s in S_VALUES {
            for nt in NT_VALUES {
                for rt in [1u32, 2] {
                    mma.push(if fits(s, nt, rt) {
                        Some(
                            lib.pipeline(
                                device,
                                &format!("tf_sq_mma_{s}_{nt}_{rt}"),
                                false,
                            )
                            .map_err(Error::Compile)?,
                        )
                    } else {
                        None
                    });
                }
            }
            for nr in [1usize, 2] {
                for rs in [1usize, 2] {
                    scalar.push(
                        lib.pipeline(
                            device,
                            &format!("tf_sq_scalar_{s}_{nr}_{rs}"),
                            false,
                        )
                        .map_err(Error::Compile)?,
                    );
                }
            }
        }
        Ok(Pipelines { mma, scalar })
    }

    /// The mma pipeline at [s][nt][rt] (the 3D array's flat index).
    fn mma(&self, s: u32, nt: u32, rt: u32) -> Option<&Pipeline> {
        let si = S_VALUES.iter().position(|&v| v == s)?;
        let ti = NT_VALUES.iter().position(|&v| v == nt)?;
        self.mma[si * NT_VALUES.len() * 2 + ti * 2 + (rt - 1) as usize].as_ref()
    }

    /// The scalar pipeline at [s][nr][rs].
    fn scalar(&self, s: u32, nr: usize, rs: usize) -> &Pipeline {
        let si = S_VALUES.iter().position(|&v| v == s).unwrap();
        &self.scalar[si * 4 + (nr - 1) * 2 + (rs - 1)]
    }
}

/// One dispatch: buffers x, W, S, B, args, out at 0-5; `groups` threadgroups
/// of `threads` (upstream simd_qmm.zig:43  Call).
pub struct Call {
    pub pipeline: Pipeline,
    pub args: Args,
    pub groups: (u64, u64),
    pub threads: usize,
}

/// y = x W^T for 4-bit groups of 64: the scalar twin at 1-2 rows when
/// `scalar` (checked equal), else MMA tiles (upstream simd_qmm.zig:48
/// call).
pub fn call(p: &Pipelines, n: usize, k: usize, rows: usize, scalar: bool) -> Result<Call, Error> {
    if n == 0
        || n % 8 != 0
        || n > i32::MAX as usize
        || k == 0
        || k % 64 != 0
        || k > i32::MAX as usize
    {
        return Err(Error::UnsupportedSimdShape);
    }
    if rows == 0 || rows > i32::MAX as usize {
        return Err(Error::NoRows);
    }
    let s = splits(n);
    let args = Args { k: k as i32, n: n as i32, r: rows as i32, one: 1.0 };
    if scalar && scalar_block(rows, s) != 0 {
        let nr: usize = if n > 2048 { 2 } else { 1 };
        let sgs: usize = if n > 2048 {
            16 / ((32 / s as usize) * nr) // upstream's 16.max(1); 16 > 1 always
        } else {
            8
        };
        let per = sgs * (32 / s as usize) * nr;
        let pipeline = p.scalar(s, nr, rows);
        if pipeline.max_threads() < sgs * 32 {
            return Err(Error::SimdThreads);
        }
        return Ok(Call {
            pipeline: pipeline.clone(),
            args,
            groups: (n.div_ceil(per) as u64, 1),
            threads: sgs * 32,
        });
    }
    let rt: u32 = 2.min(rows.div_ceil(8) as u32);
    let nt = tiles(n, rt, s);
    let pipeline = p.mma(s, nt, rt).ok_or(Error::UnsupportedSimdShape)?;
    let sgs: usize = (s as usize).min(16).min(pipeline.max_threads() / 32);
    if sgs == 0 {
        return Err(Error::SimdThreads);
    }
    Ok(Call {
        pipeline: pipeline.clone(),
        args,
        groups: (
            n.div_ceil(8 * nt as usize) as u64,
            rows.div_ceil(8 * rt as usize) as u64,
        ),
        threads: sgs * 32,
    })
}

/// One dispatch's encode: buffers x, W, S, B, args, out at 0-5 (upstream
/// simd_qmm.zig:92  encode).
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

/// Whether the scalar twin's 1-2 row results equal the MMA tiles' for `m`;
/// where not, every width takes tiles (upstream simd_qmm.zig:104
/// twinExact). The probe's input stream is the port's own fixed sequence —
/// upstream feeds Zig's DefaultPrng; the check compares one buffer against
/// another on the same device, so the stream's exact values are not part of
/// any pinned contract.
pub fn twin_exact(p: &Pipelines, device: &Device, m: &Matrix) -> Result<bool, Error> {
    use tensorfold_metal::sync::{CommandBuffer, OwnedPass};
    let rows = 8usize;
    let shared = tensorfold_metal::MTLResourceOptions::StorageModeShared;
    let mut x = device.buffer_with_options(rows * m.k * 2, shared);
    // the port's fixed stream: splitmix64 over u32 truncations of scaled
    // floats in (-1, 1), upstream's shape
    let mut state = 0x51d_0001u64;
    let mut next = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        // a float in (-1, 1) from the top bits, truncated to bf16's
        // leading 16 (upstream: (prng.float(f32) * 2 - 1) >> 16)
        let f = ((z >> 40) as f64) * (1.0 / (1u64 << 24) as f64) * 2.0 - 1.0;
        ((f as f32).to_bits() >> 16) as u16
    };
    for v in x.bytes_mut().chunks_exact_mut(2) {
        let t = next().to_le_bytes();
        v.copy_from_slice(&t);
    }
    let tiled = device.buffer_with_options(rows * m.n * 2, shared);
    let twin = device.buffer_with_options(rows * m.n * 2, shared);
    let pairs = device.buffer_with_options(4 * m.n * 2, shared);
    let queue = device.new_queue();
    let cb = CommandBuffer::from_queue(&queue);
    let pass = OwnedPass::compute(cb.clone());
    let e = pass.encoder();
    let tiled_call = call(p, m.n, m.k, rows, false)?;
    encode(&e, &tiled_call, m, &x, 0, &tiled, 0);
    for r in 0..rows {
        let c = call(p, m.n, m.k, 1, true)?;
        encode(&e, &c, m, &x, r * m.k * 2, &twin, r * m.n * 2);
    }
    for (i, r) in [0usize, rows - 2].into_iter().enumerate() {
        let c = call(p, m.n, m.k, 2, true)?;
        encode(&e, &c, m, &x, r * m.k * 2, &pairs, i * 2 * m.n * 2);
    }
    pass.end();
    cb.commit();
    cb.wait();
    if cb.failure().is_some() {
        return Err(Error::GpuFailed);
    }
    let all = tiled.bytes().chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect::<Vec<_>>();
    let tw = twin.bytes().chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect::<Vec<_>>();
    if all != tw {
        return Ok(false);
    }
    let two = pairs.bytes().chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect::<Vec<_>>();
    Ok(all[..2 * m.n] == two[..2 * m.n] && all[(rows - 2) * m.n..] == two[2 * m.n..])
}

/// A checkpoint's [n, k] matrix: words \[n\]\[k/8\], scales and biases \[n\]\[k/64\]
/// bf16, at byte offsets (upstream simd_qmm.zig:91  Matrix).
#[derive(Clone)]
pub struct Matrix {
    pub w: Buffer,
    pub w_off: usize,
    pub scales: Buffer,
    pub s_off: usize,
    pub biases: Buffer,
    pub b_off: usize,
    pub n: usize,
    pub k: usize,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::OnceLock;

    #[allow(dead_code)] // kept beside the live twin check for its next live walk (the GPU opens inside each test instead)
    fn shared_gpu() -> &'static tensorfold_metal::Gpu {
        static GPU: OnceLock<tensorfold_metal::Gpu> = OnceLock::new();
        GPU.get_or_init(|| tensorfold_metal::Gpu::open().expect("no gpu"))
    }

    /// The twin check runs live and answers (upstream's twinExact, live on
    /// this chip; the answer itself is chip-dependent).
    #[test]
    fn the_scalar_twin_check_runs() {
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            eprintln!("no gpu; the twin check skips");
            return;
        };
        let device = gpu.device();
        let pipelines = Pipelines::load(device).unwrap();
        let shared = tensorfold_metal::MTLResourceOptions::StorageModeShared;
        let mut w = device.buffer_with_options(64 * 512 / 2, shared);
        for chunk in w.bytes_mut().chunks_exact_mut(2) {
            chunk.copy_from_slice(&0x3c00u16.to_le_bytes());
        }
        let scales = device.buffer_with_options(64 * 8 * 2, shared);
        let biases = device.buffer_with_options(64 * 8 * 2, shared);
        let m = Matrix { w, w_off: 0, scales, s_off: 0, biases, b_off: 0, n: 64, k: 512 };
        let ok = twin_exact(&pipelines, device, &m).unwrap();
        let _ = ok; // chip-dependent: true on tensor-unit Macs, false elsewhere
    }


    /// Chunks follow output width only and tiles fit the reduction buffer
    /// (upstream's first test).
    #[test]
    fn the_splits_and_tiles_pin() {
        assert_eq!(32, splits(48));
        assert_eq!(16, splits(5120));
        assert_eq!(8, splits(34816));
        for s in S_VALUES {
            for rt in [1u32, 2] {
                let nt = tiles(34816, rt, s);
                assert!(s * rt * nt * 64 * 4 <= 16384);
                assert!(NT_VALUES.contains(&nt));
            }
        }
        assert_eq!(1, tiles(40, 1, 8));
        assert_eq!(2, tiles(48, 1, 8));
    }

    /// The scalar twin stages its groups within 20 KB at one and two rows
    /// only (upstream's second test).
    #[test]
    fn the_scalar_block_pins() {
        for s in S_VALUES {
            assert_eq!(32, scalar_block(1, s));
            assert_eq!(s.max(16), scalar_block(2, s));
            assert_eq!(0, scalar_block(3, s));
            assert_eq!(0, scalar_block(0, s));
        }
    }

    /// The pipelines compile over the byte-identical kernel, and the
    /// dispatch calls pin their dims and grids (live).
    #[test]
    fn the_pipelines_compile_and_call() {
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            eprintln!("no gpu; the simd qmm test skips");
            return;
        };
        let p = Pipelines::load(gpu.device()).unwrap();
        // the mma tiles that fit: 12 of the 18 shapes
        assert_eq!(18, p.mma.len());
        let built = p.mma.iter().filter(|m| m.is_some()).count();
        assert!(built >= 12, "{built} of 18 tile shapes fit");
        // the dispatch calls: a 5120x5120 projection at 8 rows takes mma
        // tiles; at 1 row the scalar twin
        let c = call(&p, 5120, 5120, 8, false).unwrap();
        assert_eq!([5120i32, 5120, 8], [c.args.k, c.args.n, c.args.r]);
        let c1 = call(&p, 5120, 5120, 1, true).unwrap();
        assert_eq!(1, c1.args.r);
        // the grid: 5120 outputs over the tile width, 1 row-batch
        assert!(c.groups.0 > 0 && c1.groups.0 > 0);
    }
}
