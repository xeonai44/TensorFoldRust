//! EXLR8 matrices packed for the GPU: weight bytes, fp16 scales, signs,
//! tile-run offsets and jobs, a node's slice each.
//!
//! Port of `zig/src/core/exlr8_pack.zig` (266 lines).

use tensorfold_safetensors::Tensor;

use crate::exlr8_codebooks::Trellis as BookTrellis;
use crate::exlr8_codec;
use crate::exlr8_dense::{self as dense, Error, Format, Matrix, Side};
use crate::exlr8_experts::Half as ExpertHalf;
use crate::exlr8_job::{DenseJob, Job, NONE};
use crate::exlr8_native::Native;

/// Rows `[lo, hi)` of a list the pack holds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Range {
    pub lo: u32,
    pub hi: u32,
}

/// A trellis matrix as kernels run it: rotate the slice's inputs, then the
/// jobs (128 outputs each) on the rotated rows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Trellis {
    pub jobs: Range,
    /// The rotation's sign table (shared rotation) or per-channel scales (own
    /// rotation), as offsets.
    pub sign: u32,
    pub scale: u32,
    pub r#in: u32,
    pub out: u32,
}

/// A row-stored matrix as one dense job.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rows {
    pub job: u32,
    pub r#in: u32,
    pub out: u32,
}

/// A packed linear: rows or a trellis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Linear {
    Rows(Rows),
    Trellis(Trellis),
}

/// Where an expert half's bytes and side data went: its tiles, then its 128
/// channel scales and 48 block scales.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Half {
    pub at: u64,
    pub k: u32,
    pub chan: u32,
    pub block: u32,
}

/// The packed GPU operands of one node (exlr8_pack.zig:32 Pack; the allocator
/// is Rust's own).
#[derive(Default)]
pub struct Pack {
    pub bytes: Vec<u8>,
    /// fp16 bit patterns.
    pub halves: Vec<u16>,
    pub signs: Vec<i8>,
    pub bases: Vec<u64>,
    pub dense_jobs: Vec<DenseJob>,
    pub jobs: Vec<Job>,
}

impl Pack {
    pub fn init() -> Pack {
        Pack::default()
    }

    /// `data` at the next 64-byte boundary, its offset (exlr8_pack.zig:54
    /// put).
    fn put(&mut self, data: &[u8]) -> u64 {
        let at = self.bytes.len().next_multiple_of(64);
        self.bytes.resize(at + data.len(), 0);
        self.bytes[at..][..data.len()].copy_from_slice(data);
        at as u64
    }

    /// The fp16 values `t[lo..lo + n]` appended, their start
    /// (exlr8_pack.zig:61 f16s).
    fn f16s(&mut self, t: &Tensor<'_>, lo: usize, n: usize) -> u32 {
        let at = self.halves.len() as u32;
        for i in lo..lo + n {
            self.halves.push(u16::from_le_bytes(
                t.data[2 * i..][..2].try_into().expect("2 bytes"),
            ));
        }
        at
    }

    /// Matrix `m` at outputs `o`, inputs `i` (128-aligned; int8 gG and FP8 b32
    /// not sharded by input may end at `in`) (exlr8_pack.zig:68 linear).
    ///
    /// # Errors
    /// A failed checksum or a slice off the alignment.
    pub fn linear(
        &mut self,
        m: &Matrix<'_>,
        o: [usize; 2],
        i: [usize; 2],
    ) -> Result<Linear, Error> {
        let r = m.record;
        if m.source_file && !m.verify()? {
            return Err(Error::Exlr8ChecksumMismatch);
        }
        let tail = i[1] == r.r#in
            && matches!(r.format, Format::Int8 | Format::Fp8B32)
            && r.side != Side::Input;
        if o[1] > r.out
            || i[1] > r.r#in
            || o[0] >= o[1]
            || i[0] >= i[1]
            || i[0] % 128 != 0
            || (i[1] % 128 != 0 && !tail)
        {
            return Err(Error::BadExlr8Slice);
        }
        if r.format == Format::Trellis {
            return Ok(Linear::Trellis(self.trellis(m, o, i)?));
        }
        Ok(Linear::Rows(self.row_stored(m, o, i)?))
    }

    fn row_stored(
        &mut self,
        m: &Matrix<'_>,
        o: [usize; 2],
        i: [usize; 2],
    ) -> Result<Rows, Error> {
        let r = m.record;
        let outs = o[1] - o[0];
        let mut j = DenseJob {
            format: r.kernel_format()?,
            out0: 0,
            outs: outs as u32,
            in0: 0,
            ins: (i[1] - i[0]) as u32,
            out_total: outs as u32,
            in_total: r.r#in as u32,
            w: 0,
            ..DenseJob::default()
        };
        let d0 = m.part(0);
        match r.format {
            Format::Int4 => {
                if r.side == Side::Input {
                    // whole 128-input blocks of the [in/128, out, 64] layout
                    if o[0] != 0 || o[1] != r.out {
                        return Err(Error::BadExlr8Slice);
                    }
                    j.in_total = j.ins;
                    j.out_total = r.out as u32;
                    j.w = self.put(
                        &d0.data[i[0] / 128 * r.out * 64..][..(i[1] - i[0]) / 128 * r.out * 64],
                    );
                    j.s = self.put(
                        &m.part(1).data
                            [i[0] / 128 * r.out * 8..][..(i[1] - i[0]) / 128 * r.out * 8],
                    );
                } else {
                    j.in0 = i[0] as u32;
                    j.w = self.put(&d0.data[o[0] * r.r#in / 2..][..outs * r.r#in / 2]);
                    j.s = self.put(
                        &m.part(1).data[o[0] * r.r#in / 16..][..outs * r.r#in / 16],
                    );
                }
            }
            Format::Int8 | Format::Fp8B32 => {
                if r.side == Side::Input {
                    if o[0] != 0 || o[1] != r.out {
                        return Err(Error::BadExlr8Slice);
                    }
                    let ss = if r.format == Format::Int8 {
                        r.out * (128 / usize::from(r.group)) * 2
                    } else {
                        r.out.div_ceil(32) * 4
                    };
                    j.in_total = j.ins;
                    j.w = self.put(&d0.data[i[0] * r.out..][..(i[1] - i[0]) * r.out]);
                    j.s = self.put(
                        &m.part(1).data[i[0] / 128 * ss..][..(i[1] - i[0]) / 128 * ss],
                    );
                } else {
                    if r.format == Format::Fp8B32 && o[0] % 32 != 0 {
                        return Err(Error::BadExlr8Slice);
                    }
                    j.in0 = i[0] as u32;
                    j.w = self.put(&d0.data[o[0] * r.r#in..][..outs * r.r#in]);
                    let sc = if r.format == Format::Int8 {
                        r.r#in / usize::from(r.group) * 2
                    } else {
                        r.r#in.div_ceil(32)
                    };
                    let first = if r.format == Format::Int8 {
                        o[0]
                    } else {
                        o[0] / 32
                    };
                    let count = if r.format == Format::Int8 {
                        outs
                    } else {
                        outs.div_ceil(32)
                    };
                    j.s = self.put(&m.part(1).data[first * sc..][..count * sc]);
                }
            }
            Format::RowTrellis => {
                let t = BookTrellis::init(r.half_width(), m.book)?;
                j.pad0 = t.gpu_tag();
                j.in0 = i[0] as u32;
                j.w = self.put(&d0.data[o[0] * d0.shape[1]..][..outs * d0.shape[1]]);
                let mut scales = vec![0u8; (r.r#in + outs) * 2];
                scales[..r.r#in * 2].copy_from_slice(m.part(1).data);
                scales[r.r#in * 2..]
                    .copy_from_slice(&m.part(2).data[o[0] * 2..][..outs * 2]);
                j.s = self.put(&scales);
            }
            Format::Mxfp8 => {
                for exponent in m.part(1).data {
                    if *exponent < 3 || *exponent == 255 {
                        j.format = 131075;
                        break;
                    }
                }
                j.in0 = i[0] as u32;
                j.w = self.put(&d0.data[o[0] * r.r#in..][..outs * r.r#in]);
                j.s = self.put(
                    &m.part(1).data[o[0] * r.r#in / 32..][..outs * r.r#in / 32],
                );
            }
            Format::Fp8Block => {
                if o[0] % 128 != 0 {
                    return Err(Error::BadExlr8Slice);
                }
                let cols = r.r#in.div_ceil(128);
                j.in0 = i[0] as u32;
                j.w = self.put(&d0.data[o[0] * r.r#in..][..outs * r.r#in]);
                j.s = self.put(
                    &m.part(1).data[o[0] / 128 * cols * 4..][..outs.div_ceil(128) * cols * 4],
                );
            }
            Format::Fp8Row => {
                j.in0 = i[0] as u32;
                j.w = self.put(&d0.data[o[0] * r.r#in..][..outs * r.r#in]);
                j.s = self.put(&m.part(1).data[o[0] * 4..][..outs * 4]);
            }
            Format::Bf16 | Format::Fp32 => {
                let e: usize = if r.format == Format::Bf16 { 2 } else { 4 };
                j.in0 = i[0] as u32;
                j.w = self.put(&d0.data[o[0] * r.r#in * e..][..outs * r.r#in * e]);
            }
            Format::Trellis => unreachable!("handled by linear"),
        }
        let at = self.dense_jobs.len() as u32;
        self.dense_jobs.push(j);
        Ok(Rows {
            job: at,
            r#in: j.ins,
            out: j.outs,
        })
    }

    fn trellis(&mut self, m: &Matrix<'_>, o: [usize; 2], i: [usize; 2]) -> Result<Trellis, Error> {
        let r = m.record;
        if o[0] % 128 != 0 || o[1] % 128 != 0 {
            return Err(Error::BadExlr8Slice);
        }
        let tag = BookTrellis::init(r.half_width(), m.book)?.gpu_tag();
        let tb = 64 * exlr8_codec::tile_bytes(tag);
        let entry = m.part(0).shape[1];
        let shared = r.rotation != 0 && block_constant(&m.part(1), i);
        let mut t = Trellis {
            jobs: Range { lo: self.jobs.len() as u32, hi: 0 },
            sign: self.signs.len() as u32,
            scale: self.halves.len() as u32,
            r#in: (i[1] - i[0]) as u32,
            out: (o[1] - o[0]) as u32,
        };
        // the input side: a shared rotation's signs (|suh| constant a 128-block,
        // which a healed suh may break), else suh
        let mut block_at: u32 = 0;
        if shared {
            for c in i[0]..i[1] {
                self.signs.push(if f16_at(&m.part(1), c) < 0.0 { -1 } else { 1 });
            }
            block_at = self.halves.len() as u32;
            for b in 0..(i[1] - i[0]) / 128 {
                self.halves
                    .push(f16_of(f16_at(&m.part(1), i[0] + 128 * b).abs()));
            }
        } else {
            self.f16s(&m.part(1), i[0], i[1] - i[0]);
        }
        let svh = self.f16s(&m.part(2), o[0], o[1] - o[0]);
        let in_blocks = (i[1] - i[0]) / 128;
        if r.side == Side::Input {
            let first = self.put(&m.part(0).data[i[0] / 128 * entry..][..in_blocks * entry]);
            for ob in 0..(o[1] - o[0]) / 128 {
                let base = self.bases.len() as u32;
                for g in 0..in_blocks {
                    self.bases.push(first + (g * entry + (o[0] / 128 + ob) * tb) as u64);
                }
                self.jobs.push(Job {
                    k: tag,
                    blocks: in_blocks as u32,
                    base,
                    in_scale: if shared { block_at } else { NONE },
                    out_scale: svh + (ob * 128) as u32,
                    y_col: (ob * 128) as u32,
                    ..Job::default()
                });
            }
        } else {
            let first = self.put(&m.part(0).data[o[0] / 128 * entry..][..(o[1] - o[0]) / 128 * entry]);
            for g in 0..(o[1] - o[0]) / 128 {
                let base = self.bases.len() as u32;
                for b in 0..in_blocks {
                    self.bases.push(first + (g * entry + (i[0] / 128 + b) * tb) as u64);
                }
                self.jobs.push(Job {
                    k: tag,
                    blocks: in_blocks as u32,
                    base,
                    in_scale: if shared { block_at } else { NONE },
                    out_scale: svh + (g * 128) as u32,
                    y_col: (g * 128) as u32,
                    ..Job::default()
                });
            }
        }
        t.jobs.hi = self.jobs.len() as u32;
        if shared {
            t.scale = NONE;
        } else {
            t.sign = NONE;
        }
        Ok(t)
    }

    /// Native expert units stay byte for byte; the row operator decodes the
    /// original FP4/FP8 values (exlr8_pack.zig:193 native).
    ///
    /// # Errors
    /// A trellis store, a bad unit size or a failed checksum.
    pub fn native(&mut self, n: &Native<'_>) -> Result<Rows, Error> {
        use crate::exlr8_metadata::Store;
        if matches!(n.store, Store::Trellis(_))
            || n.bytes.len() != n.store.unit_bytes(n.hidden).map_err(|_| Error::BadExlr8Shape)?
        {
            return Err(Error::BadExlr8NativeUnit);
        }
        if !n.verify() {
            return Err(Error::Exlr8ChecksumMismatch);
        }
        let w = self.put(n.bytes);
        let fp4 = n.store == Store::Mxfp4;
        let j = DenseJob {
            format: if fp4 { 13 } else { 8 },
            out0: 0,
            outs: n.rows() as u32,
            in0: 0,
            ins: n.cols() as u32,
            out_total: n.rows() as u32,
            in_total: n.cols() as u32,
            w,
            s: w + (n.rows() * n.cols() / if fp4 { 2 } else { 1 }) as u64,
            ..DenseJob::default()
        };
        let at = self.dense_jobs.len() as u32;
        self.dense_jobs.push(j);
        Ok(Rows {
            job: at,
            r#in: j.ins,
            out: j.outs,
        })
    }

    /// One expert half's tiles and side data (exlr8_pack.zig:206 half).
    ///
    /// # Errors
    /// A bad unit size or a failed checksum.
    pub fn half(&mut self, h: &ExpertHalf<'_>) -> Result<Half, dense::Error> {
        use crate::exlr8_metadata::Store;
        let spec = h.spec()?;
        if h.trellis.len() != Store::Trellis(spec.halves).unit_bytes(h.dims).map_err(|_| Error::BadExlr8Shape)?
            || h.signs.len() != h.dims
            || h.chan.len() != 128
            || h.block.len() != h.dims / 128
        {
            return Err(Error::BadExlr8ExpertUnit);
        }
        if !h.verify() {
            return Err(Error::Exlr8ChecksumMismatch);
        }
        let at = self.put(h.trellis);
        let chan = self.halves.len() as u32;
        self.halves.extend_from_slice(h.chan);
        let block = self.halves.len() as u32;
        self.halves.extend_from_slice(h.block);
        Ok(Half {
            at,
            k: h.spec()?.gpu_tag(),
            chan,
            block,
        })
    }

    /// The layer's `signs.in` then `signs.out`; the start of `signs.in`
    /// (exlr8_pack.zig:220 layerSigns).
    pub fn layer_signs(&mut self, l: &crate::exlr8_layer::Layer<'_>) -> u32 {
        let at = self.signs.len() as u32;
        self.signs.extend_from_slice(&l.signs_in);
        self.signs.extend_from_slice(&l.signs_out);
        at
    }

    /// A plain bf16/f32 vector's bytes, 64-byte aligned
    /// (exlr8_pack.zig:228 vector).
    pub fn vector(&mut self, bytes: &[u8]) -> u64 {
        self.put(bytes)
    }
}

/// Whether `|suh|` is one value over each 128-input block of `i`
/// (exlr8_pack.zig:234 blockConstant).
fn block_constant(suh: &Tensor<'_>, i: [usize; 2]) -> bool {
    for b in 0..(i[1] - i[0]) / 128 {
        let mag = f16_at(suh, i[0] + 128 * b).abs();
        for c in 0..128 {
            if f16_at(suh, i[0] + 128 * b + c).abs() != mag {
                return false;
            }
        }
    }
    true
}

fn f16_at(t: &Tensor<'_>, i: usize) -> f32 {
    crate::exl3_format::f64_of_f16_bits(u16::from_le_bytes(
        t.data[2 * i..][..2].try_into().expect("2 bytes"),
    )) as f32
}

/// The fp16 bits of an f32 rounded to half.
fn f16_of(v: f32) -> u16 {
    crate::exl3_format::f64_of_f16_rounded(f64::from(v))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's walk: a trellis slice's jobs cover its outputs and a
    /// row-stored slice keeps its rows (exlr8_pack.zig:246).
    #[test]
    fn a_row_stored_slice_keeps_its_rows() {
        let mut p = Pack::init();
        let rec = crate::exlr8_fixture::record([3, 256, 256, 0, 1, 128, 0, 0]);
        let fp8: Vec<u8> = (0..256 * 256).map(|k| (k * 7) as u8).collect();
        let e8 = [127u8; 256 * 8];
        let m = Matrix {
            record: dense::Record::parse(&Tensor {
                dtype: tensorfold_safetensors::DType::I64,
                shape: &[8],
                data: &rec,
            })
            .unwrap(),
            data: [
                Some(Tensor {
                    dtype: tensorfold_safetensors::DType::U8,
                    shape: &[256, 256],
                    data: &fp8,
                }),
                Some(Tensor {
                    dtype: tensorfold_safetensors::DType::U8,
                    shape: &[256, 8],
                    data: &e8,
                }),
                None,
            ],
            checksum: None,
            book: crate::exlr8_codebooks::Codebook::Mcg,
            base_verified: false,
            source_file: false,
        };
        let l = p.linear(&m, [128, 256], [0, 256]).unwrap();
        let Linear::Rows(rows) = l else {
            panic!("a row-stored job")
        };
        let j = p.dense_jobs[rows.job as usize];
        assert_eq!(j.outs, 128);
        assert_eq!(fp8[128 * 256], p.bytes[j.w as usize]);
        assert_eq!(
            p.linear(&m, [0, 256], [64, 256]).err(),
            Some(Error::BadExlr8Slice)
        );
    }
}
