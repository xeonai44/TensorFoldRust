//! Device qualification inputs and an independent ordered lane reference for
//! all v4 books at Qwen4 input widths.
//!
//! Port of `zig/src/core/exlr8_contract_cases.zig` (275 lines). The allocator
//! arguments become owned `Vec`s, `f16` arrays keep their bit patterns as
//! `u16`, and the comptime `Context(contract, Backend)` becomes
//! `Context<Backend>` over the ported contract gates and rows modules.

use tensorfold_safetensors::{DType, Tensor};

use crate::contract::gates::{Fail, Hooks, Kernel};
use crate::contract::rows::{sum_in, Fill, Order};
use crate::contract::zig_random::Random;
use crate::contract::{Accum, Elem, Gate, Shape, Spec, Sums, Tile};
use crate::exl3_format::{f64_of_f16_bits, f64_of_f16_rounded};
use crate::exlr8_codebooks::Trellis;
use crate::exlr8_dense::{self as dense, Format, Matrix, Record, Side};
use crate::exlr8_job::{DenseJob, Job};
use crate::exlr8_metadata::Store;
use crate::exlr8_native::Native;
use crate::exlr8_pack::{Linear, Pack};
use crate::xxhash64;

/// An fp16 1.0, as bits (`@memset(result.scales, 1)` upstream).
const F16_ONE: u16 = 0x3c00;

/// The contract fixture's refusals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnsupportedExlr8ContractFormat,
    InvalidReferenceRows,
    NoPreparedData,
    Codebooks(crate::exlr8_codebooks::Error),
    Dense(dense::Error),
    Native(crate::exlr8_native::BadExlr8NativeUnit),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::UnsupportedExlr8ContractFormat => {
                f.write_str("UnsupportedExlr8ContractFormat")
            }
            Error::InvalidReferenceRows => f.write_str("InvalidReferenceRows"),
            Error::NoPreparedData => f.write_str("NoPreparedData"),
            Error::Codebooks(e) => e.fmt(f),
            Error::Dense(e) => e.fmt(f),
            Error::Native(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

impl From<crate::exlr8_codebooks::Error> for Error {
    fn from(e: crate::exlr8_codebooks::Error) -> Self {
        Error::Codebooks(e)
    }
}

impl From<dense::Error> for Error {
    fn from(e: dense::Error) -> Self {
        Error::Dense(e)
    }
}

impl From<crate::exlr8_native::BadExlr8NativeUnit> for Error {
    fn from(e: crate::exlr8_native::BadExlr8NativeUnit) -> Self {
        Error::Native(e)
    }
}

/// One dense layout the contract calibrates (`exlr8_contract_cases.zig:8
/// DenseCase`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DenseCase {
    pub format: Format,
    pub group: u8,
    pub input: bool,
    pub native_mxfp4: bool,
}

impl DenseCase {
    const fn new(format: Format, group: u8, input: bool, native_mxfp4: bool) -> DenseCase {
        DenseCase {
            format,
            group,
            input,
            native_mxfp4,
        }
    }
}

/// The dense cases, in upstream's order (`exlr8_contract_cases.zig:9
/// dense_cases`).
pub const DENSE_CASES: [DenseCase; 13] = [
    DenseCase::new(Format::Int8, 16, false, false),
    DenseCase::new(Format::Int8, 32, false, false),
    DenseCase::new(Format::Int8, 64, false, false),
    DenseCase::new(Format::Int8, 128, false, false),
    DenseCase::new(Format::Int8, 16, true, false),
    DenseCase::new(Format::Int8, 32, true, false),
    DenseCase::new(Format::Int8, 64, true, false),
    DenseCase::new(Format::Int8, 128, true, false),
    DenseCase::new(Format::Fp8B32, 32, false, false),
    DenseCase::new(Format::Fp8B32, 32, true, false),
    DenseCase::new(Format::Bf16, 32, false, true),
    DenseCase::new(Format::RowTrellis, 32, false, false),
    DenseCase::new(Format::Mxfp8, 32, false, false),
];

/// A book's qualification inputs and materialized weights
/// (`exlr8_contract_cases.zig:20 Data`).
pub struct Data {
    pub t: Trellis,
    pub blocks: usize,
    pub bytes: Vec<u8>,
    pub bases: Vec<u64>,
    /// fp16 bit patterns.
    pub scales: Vec<u16>,
    pub x: Vec<f32>,
    pub values: Vec<f32>,
    pub dense_job: Option<DenseJob>,
}

/// A deterministic tensor borrowing its fixture bytes.
fn tensor<'a>(dtype: DType, shape: &'a [usize], data: &'a [u8]) -> Tensor<'a> {
    Tensor {
        dtype,
        shape,
        data,
    }
}

/// Check `m`, pack its one 128-row dense job and materialize its rows.
fn pack_rows(m: &Matrix<'_>, ins: usize) -> Result<(Vec<u8>, DenseJob, Vec<f32>), Error> {
    m.check()?;
    let mut p = Pack::init();
    let linear = p.linear(m, [0, 128], [0, ins])?;
    let Linear::Rows(rows) = linear else {
        return Err(Error::UnsupportedExlr8ContractFormat);
    };
    let mut weights = vec![0f32; ins * 128];
    m.rows(0, 128, &mut weights)?;
    let job = p.dense_jobs[rows.job as usize];
    Ok((std::mem::take(&mut p.bytes), job, weights))
}

impl Data {
    /// The base fixture: `bytes`, `bases`, scales, inputs and decoded values
    /// (`exlr8_contract_cases.zig:33 Data.init`).
    ///
    /// # Errors
    /// A tile that the book's width refuses.
    pub fn init(t: Trellis, blocks: usize) -> Result<Data, Error> {
        let tile_bytes = t.tile_bytes();
        let mut bytes = vec![0u8; blocks * 64 * tile_bytes];
        for (i, v) in bytes.iter_mut().enumerate() {
            *v = (37 * i + 11 + i / tile_bytes) as u8;
        }
        let mut bases = Vec::with_capacity(blocks);
        let mut scales = Vec::with_capacity(blocks);
        for i in 0..blocks {
            bases.push((i * 64 * tile_bytes) as u64);
            scales.push(f64_of_f16_rounded(
                0.25 + (i % 5) as f64 * 0.125,
            ));
        }
        let mut x = vec![0f32; 32 * blocks * 128];
        for (i, v) in x.iter_mut().enumerate() {
            let sign = if i & 1 == 0 { 1.0f32 } else { -1.0f32 };
            *v = sign / ((i % 37 + 3) as f32);
        }
        let mut values = vec![0f32; blocks * 16384];
        for b in 0..blocks {
            for tile in 0..64usize {
                let at = (b * 64 + tile) * tile_bytes;
                let dst = b * 16384 + tile / 8 * 16 * 128 + tile % 8 * 16;
                t.decode(&bytes[at..][..tile_bytes], &mut values[dst..], 128)?;
            }
        }
        Ok(Data {
            t,
            blocks,
            bytes,
            bases,
            scales,
            x,
            values,
            dense_job: None,
        })
    }

    /// The dense fixture for `kind`: pack one 128-row matrix and transpose its
    /// decoded weights into the block layout
    /// (`exlr8_contract_cases.zig:50 Data.initDense`).
    ///
    /// # Errors
    /// An unsupported format, a bad matrix layout or a pack refusal.
    pub fn init_dense(t: Trellis, blocks: usize, kind: DenseCase) -> Result<Data, Error> {
        let mut result = Data::init(t, blocks)?;
        let ins = blocks * 128;
        if kind.native_mxfp4 {
            let mut bytes = vec![0u8; 68 * ins];
            let code_bytes = 64 * ins;
            for (i, v) in bytes[..code_bytes].iter_mut().enumerate() {
                *v = (17 * i + 3) as u8;
            }
            for (i, v) in bytes[code_bytes..].iter_mut().enumerate() {
                *v = (125 + i % 5) as u8;
            }
            let checksum = xxhash64::hash(0, &bytes);
            let native = Native {
                store: Store::Mxfp4,
                hidden: ins,
                down: false,
                bytes: &bytes,
                checksum,
            };
            let mut p = Pack::init();
            let linear = p.native(&native)?;
            let mut values = vec![0f32; 128 * ins];
            native.decode(&mut values)?;
            let raw = std::mem::take(&mut p.bytes);
            let job = p.dense_jobs[linear.job as usize];
            result.bytes = raw;
            result.dense_job = Some(job);
            result.scales.fill(F16_ONE);
            for i in 0..ins {
                for o in 0..128 {
                    result.values[i / 128 * 16384 + i % 128 * 128 + o] =
                        values[o * ins + i];
                }
            }
            return Ok(result);
        }

        let codes_len = if kind.format == Format::RowTrellis {
            128 * ins / 256 * t.tile_bytes()
        } else {
            128 * ins
        };
        let mut codes = vec![0u8; codes_len];
        for (i, v) in codes.iter_mut().enumerate() {
            *v = if kind.format == Format::Int8 {
                (((i % 255) as i16 - 127) as i8) as u8
            } else {
                (37 * i + 11) as u8
            };
        }
        let group = usize::from(kind.group);
        let mut rec = Record {
            format: kind.format,
            out: 128,
            r#in: ins,
            k: 0,
            side: if kind.input {
                Side::Input
            } else {
                Side::Output
            },
            channels: 128,
            rotation: 0,
            solve: 0,
            halves: 0,
            group: kind.group,
        };
        if kind.format == Format::RowTrellis {
            rec.halves = t.halves;
            rec.channels = 1;
        }

        let (packed, job, weights) = if kind.format == Format::Int8 {
            let mut scales = vec![0u8; 128 * ins / group * 2];
            for i in 0..scales.len() / 2 {
                let bits = f64_of_f16_rounded(0.03125 * ((i % 7 + 1) as f64));
                scales[2 * i..][..2].copy_from_slice(&bits.to_le_bytes());
            }
            let code_in = [blocks, 128, 128];
            let code_out = [128, ins];
            let scale_in = [blocks, 128, 128 / group];
            let scale_out = [128, ins / group];
            let m = Matrix {
                record: rec,
                data: [
                    Some(tensor(
                        DType::I8,
                        if kind.input { &code_in } else { &code_out },
                        &codes,
                    )),
                    Some(tensor(
                        DType::F16,
                        if kind.input { &scale_in } else { &scale_out },
                        &scales,
                    )),
                    None,
                ],
                checksum: None,
                book: t.book,
                base_verified: false,
                source_file: false,
            };
            pack_rows(&m, ins)?
        } else if kind.format == Format::Fp8B32 || kind.format == Format::Mxfp8 {
            for (i, v) in codes.iter_mut().enumerate() {
                *v = (i % 120) as u8;
            }
            let mut scales = vec![
                0u8;
                (if kind.format == Format::Mxfp8 { 128 } else { 4 }) * ins / 32
            ];
            for (i, v) in scales.iter_mut().enumerate() {
                *v = (125 + i % 5) as u8;
            }
            if kind.format == Format::Mxfp8 {
                scales[0] = 0;
                scales[1] = 1;
                scales[2] = 2;
            }
            let code_in = [blocks, 128, 128];
            let code_out = [128, ins];
            let fp8_in = [blocks, 4, 4];
            let fp8_out = [4, ins / 32];
            let mxfp8 = [128, ins / 32];
            let scale_shape: &[usize] = if kind.format == Format::Mxfp8 {
                &mxfp8
            } else if kind.input {
                &fp8_in
            } else {
                &fp8_out
            };
            let m = Matrix {
                record: rec,
                data: [
                    Some(tensor(
                        DType::U8,
                        if kind.input { &code_in } else { &code_out },
                        &codes,
                    )),
                    Some(tensor(DType::U8, scale_shape, &scales)),
                    None,
                ],
                checksum: None,
                book: t.book,
                base_verified: false,
                source_file: false,
            };
            pack_rows(&m, ins)?
        } else if kind.format == Format::RowTrellis {
            let mut scales = vec![0u8; (ins + 128) * 2];
            for i in 0..scales.len() / 2 {
                scales[2 * i..][..2].copy_from_slice(&F16_ONE.to_le_bytes());
            }
            let code_shape = [128, ins / 256 * t.tile_bytes()];
            let su_shape = [ins];
            let sv_shape = [128];
            let m = Matrix {
                record: rec,
                data: [
                    Some(tensor(DType::U8, &code_shape, &codes)),
                    Some(tensor(DType::F16, &su_shape, &scales[..ins * 2])),
                    Some(tensor(DType::F16, &sv_shape, &scales[ins * 2..])),
                ],
                checksum: None,
                book: t.book,
                base_verified: false,
                source_file: false,
            };
            pack_rows(&m, ins)?
        } else {
            return Err(Error::UnsupportedExlr8ContractFormat);
        };

        result.bytes = packed;
        result.dense_job = Some(job);
        result.scales.fill(F16_ONE);
        for i in 0..ins {
            for o in 0..128 {
                result.values[i / 128 * 16384 + i % 128 * 128 + o] = weights[o * ins + i];
            }
        }
        Ok(result)
    }

    /// The trellis projection job over this fixture's bytes
    /// (`exlr8_contract_cases.zig:116 Data.job`).
    pub fn job(&self) -> Job {
        Job {
            k: self.t.gpu_tag(),
            blocks: self.blocks as u32,
            base: 0,
            in_scale: 0,
            raw: 1,
            ..Job::default()
        }
    }

    /// The ordered FP32 lane reference: 32 lanes with four terms each, reduced
    /// in halves for dense layouts; the trellis kernel's 4 partial sums over
    /// its eight r-groups otherwise (`exlr8_contract_cases.zig:120
    /// Data.reference`).
    ///
    /// # Errors
    /// [`Error::InvalidReferenceRows`] unless `out.len() == rows * 128`.
    pub fn reference(&self, rows: usize, out: &mut [f32]) -> Result<(), Error> {
        if out.len() != rows * 128 {
            return Err(Error::InvalidReferenceRows);
        }
        if self.dense_job.is_some() {
            for row in 0..rows {
                for col in 0..128 {
                    let mut lanes = [0f32; 32];
                    for ib in 0..self.blocks {
                        for lane in 0..32 {
                            for n in 0..4 {
                                let i = ib * 128 + 4 * lane + n;
                                let w = self.values
                                    [ib * 16384 + (4 * lane + n) * 128 + col];
                                let x = self.x[row * self.blocks * 128 + i];
                                lanes[lane] = w.mul_add(x, lanes[lane]);
                            }
                        }
                    }
                    let mut step = 16usize;
                    while step != 0 {
                        let old = lanes;
                        for lane in 0..32 {
                            lanes[lane] = old[lane] + old[lane ^ step];
                        }
                        step /= 2;
                    }
                    out[row * 128 + col] = lanes[0];
                }
            }
            return Ok(());
        }
        for row in 0..rows {
            for col in 0..128 {
                let mut total = [0f32; 4];
                for ib in 0..self.blocks {
                    let mut part = [0f32; 4];
                    for r in 0..8 {
                        for (q, slot) in part.iter_mut().enumerate() {
                            for n in 0..4 {
                                let idx = r * 16 + 2 * q + n % 2 + 8 * (n / 2);
                                let w = self.values[ib * 16384 + idx * 128 + col];
                                let i = row * self.blocks * 128 + ib * 128 + idx;
                                *slot = w.mul_add(self.x[i], *slot);
                            }
                        }
                    }
                    let scale = f64_of_f16_bits(self.scales[ib]) as f32;
                    for (q, slot) in total.iter_mut().enumerate() {
                        *slot = scale.mul_add(part[q], *slot);
                    }
                }
                out[row * 128 + col] =
                    (total[0] + total[1]) + (total[2] + total[3]);
            }
        }
        Ok(())
    }
}

/// A backend supplies guarded buffers and real launches; every contract hook
/// retains those actual device bindings (`exlr8_contract_cases.zig:157`).
pub trait Backend {
    fn reset(&mut self);
    fn prepare(
        &mut self,
        data: &Data,
        rows: usize,
        control: Option<Gate>,
    ) -> Result<(), Fail>;
    fn run(
        &mut self,
        data: &Data,
        rows: usize,
        control: Option<Gate>,
        calls: usize,
    ) -> Result<(), Fail>;
    fn output_bytes(&mut self) -> Result<&[u8], Fail>;
    fn input_bytes(&mut self) -> Result<&[u8], Fail>;
    fn intact(&mut self) -> Result<bool, Fail>;
    fn overlap(&mut self) -> bool;
}

const SERVED16: [Shape; 4] = [
    Shape {
        rows: 16,
        n: 128,
        k: 2048,
    },
    Shape {
        rows: 4,
        n: 128,
        k: 512,
    },
    Shape {
        rows: 1,
        n: 128,
        k: 6144,
    },
    Shape {
        rows: 1,
        n: 128,
        k: 8192,
    },
];
const SERVED32: [Shape; 4] = [
    Shape {
        rows: 32,
        n: 128,
        k: 2048,
    },
    Shape {
        rows: 4,
        n: 128,
        k: 512,
    },
    Shape {
        rows: 32,
        n: 128,
        k: 6144,
    },
    Shape {
        rows: 32,
        n: 128,
        k: 8192,
    },
];

fn trellis_depth(shape: Shape) -> usize {
    shape.k / 128 + 34
}

fn dense_depth(shape: Shape) -> usize {
    shape.k / 32 + 5
}

/// The contract fixture context over one backend
/// (`exlr8_contract_cases.zig:159 Context`).
pub struct Context<B: Backend + 'static> {
    pub rig: B,
    pub t: Trellis,
    pub name: String,
    pub data: Option<Data>,
    pub shape: Shape,
    pub control: Option<Gate>,
    pub dense: Option<DenseCase>,
    pub max_rows: usize,
    pub calls: usize,
    pub baseline: Vec<u8>,
}

impl<B: Backend + 'static> Context<B> {
    /// A context with upstream's defaults: no data, no dense case, no
    /// control, sixteen rows.
    pub fn new(rig: B, t: Trellis, name: impl Into<String>) -> Context<B> {
        Context {
            rig,
            t,
            name: name.into(),
            data: None,
            shape: Shape::default(),
            control: None,
            dense: None,
            max_rows: 16,
            calls: 0,
            baseline: Vec::new(),
        }
    }

    /// The registered kernel whose hooks are this context
    /// (`exlr8_contract_cases.zig:175 Context.kernel`).
    pub fn kernel(self) -> Kernel<'static> {
        let max_rows = self.max_rows;
        let dense = self.dense;
        let control = self.control;
        let served: &'static [Shape] = if max_rows == 32 {
            &SERVED32
        } else {
            &SERVED16
        };
        let depth: fn(Shape) -> usize = if dense.is_some() {
            dense_depth
        } else {
            trellis_depth
        };
        let mut spec = Spec::new(
            self.name.clone(),
            Accum::F32,
            depth,
            Elem::F32,
            served,
        );
        spec.ops = 2.0;
        spec.replaces = Some("EXLR8 ordered FP32 lane reference");
        spec.tiles = [
            Tile {
                size: if max_rows == 32 { 32 } else { 4 },
                ..Tile::default()
            },
            Tile::default(),
            if dense.is_some_and(|d| d.format == Format::RowTrellis) {
                Tile {
                    size: 256,
                    step: 256,
                    min: 256,
                }
            } else {
                Tile {
                    size: 128,
                    step: 128,
                    min: 128,
                }
            },
        ];
        spec.sums = Sums {
            f16: 4.0,
            bf16: 4.0,
            exact: false,
            why: "sixteen finite terms keep every FP32 simulation inside the live lane depth bound",
        };
        Kernel {
            spec,
            hooks: Box::new(self),
            control,
            input_group: None,
            init_error: None,
        }
    }

    fn prepare(
        &mut self,
        shape: Shape,
        fill: Fill,
        seed: u64,
    ) -> Result<bool, Fail> {
        if shape.rows == 0
            || shape.rows > self.max_rows
            || shape.n != 128
            || shape.k == 0
            || shape.k > 8192
            || shape.k % 128 != 0
        {
            return Ok(false);
        }
        self.rig.reset();
        self.data = None;
        let blocks = shape.k / 128;
        self.data = Some(if let Some(kind) = self.dense {
            Data::init_dense(self.t, blocks, kind)?
        } else {
            Data::init(self.t, blocks)?
        });
        self.shape = shape;
        self.calls = 0;
        let d = self.data.as_mut().expect("data just built");
        if fill == Fill::Stress {
            d.x.fill(0.0);
            // Sixteen finite terms need at most 48 product/sum roundings,
            // below either live lane depth.
            for row in 0..32 {
                for j in 0..16 {
                    let segment = shape.k / 16;
                    let i = j * segment + (37 * j + 11) % segment;
                    d.x[row * shape.k + i] =
                        (1u32 << 26) as f32 * (1.0 + j as f32 * 0.037139);
                }
            }
        } else {
            let mut random = Random::new(seed);
            for v in &mut d.x {
                let value = random.float() as f32;
                *v = value * 2.0 - 1.0;
            }
            if fill == Fill::Nonfinite {
                d.x[0] = f32::NAN;
                d.x[1] = f32::INFINITY;
                d.x[2] = f32::NEG_INFINITY;
            }
        }
        let rows = shape.rows;
        self.rig.prepare(
            self.data.as_ref().expect("data just built"),
            rows,
            self.control,
        )?;
        Ok(true)
    }

    fn run(&mut self) -> Result<(), Fail> {
        let rows = self.shape.rows;
        let control = self.control;
        let calls = self.calls;
        self.rig.run(
            self.data.as_ref().expect("prepared data"),
            rows,
            control,
            calls,
        )?;
        self.calls += 1;
        Ok(())
    }

    fn count(&self) -> usize {
        self.shape.rows * 128
    }

    fn reference(&self, want: &mut [f64], mag: &mut [f64]) -> Result<(), Fail> {
        let d = self.data.as_ref().ok_or(Error::NoPreparedData)?;
        for row in 0..self.shape.rows {
            for col in 0..128 {
                let mut sum: f64 = 0.0;
                let mut magnitude: f64 = 0.0;
                for i in 0..self.shape.k {
                    let w = f64::from(d.values[i / 128 * 16384 + i % 128 * 128 + col]);
                    let x = f64::from(d.x[row * self.shape.k + i]);
                    let s = f64_of_f16_bits(d.scales[i / 128]);
                    let term = (w * x) * s;
                    sum += term;
                    magnitude += term.abs();
                }
                want[row * 128 + col] = sum;
                mag[row * 128 + col] = magnitude;
            }
        }
        Ok(())
    }

    fn replaced(&mut self) -> Result<&[u8], Fail> {
        let n = self.count();
        let mut vals = vec![0f32; n];
        self.data
            .as_ref()
            .ok_or(Error::NoPreparedData)?
            .reference(self.shape.rows, &mut vals)?;
        self.baseline = Vec::with_capacity(4 * n);
        for v in vals {
            self.baseline.extend_from_slice(&v.to_le_bytes());
        }
        Ok(&self.baseline)
    }

    fn simulate(
        &mut self,
        acc: Accum,
        order: Order,
        out: &mut [f64],
    ) -> Result<(), Fail> {
        let shape = self.shape;
        let d = self.data.as_ref().ok_or(Error::NoPreparedData)?;
        let mut terms = vec![0f64; shape.k];
        for row in 0..shape.rows {
            for col in 0..128 {
                for (i, v) in terms.iter_mut().enumerate() {
                    let w = f64::from(d.values[i / 128 * 16384 + i % 128 * 128 + col]);
                    let x = f64::from(d.x[row * shape.k + i]);
                    let s = f64_of_f16_bits(d.scales[i / 128]);
                    *v = (w * x) * s;
                }
                out[row * 128 + col] = sum_in(acc, order, &terms);
            }
        }
        Ok(())
    }

    pub fn deinit(&mut self) {
        self.data = None;
        self.baseline.clear();
        self.rig.reset();
    }
}

impl<B: Backend + 'static> Hooks for Context<B> {
    fn prepare(
        &mut self,
        shape: Shape,
        fill: Fill,
        seed: u64,
    ) -> Result<bool, Fail> {
        Context::prepare(self, shape, fill, seed)
    }

    fn run(&mut self) -> Result<(), Fail> {
        Context::run(self)
    }

    fn output(&mut self) -> Result<&[u8], Fail> {
        self.rig.output_bytes()
    }

    fn inputs(&mut self) -> Result<&[u8], Fail> {
        self.rig.input_bytes()
    }

    fn intact(&mut self) -> Result<bool, Fail> {
        self.rig.intact()
    }

    fn overlap(&mut self) -> bool {
        self.rig.overlap()
    }

    fn count(&mut self) -> usize {
        Context::count(self)
    }

    fn reference(&mut self, want: &mut [f64], mag: &mut [f64]) -> Result<(), Fail> {
        Context::reference(self, want, mag)
    }

    fn has_simulate(&self) -> bool {
        true
    }

    fn simulate(
        &mut self,
        acc: Accum,
        order: Order,
        out: &mut [f64],
    ) -> Result<(), Fail> {
        Context::simulate(self, acc, order, out)
    }

    fn has_replaced(&self) -> bool {
        true
    }

    fn replaced(&mut self) -> Result<&[u8], Fail> {
        Context::replaced(self)
    }

    fn release(&mut self) {
        self.rig.reset();
    }
}
