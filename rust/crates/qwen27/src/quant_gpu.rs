//! Runtime specialization preserves the original M5 group arithmetic and
//! GPU-resident argument buffers.
//!
//! Port of `zig/src/families/qwen27/quant_gpu.zig` (233 lines) — the
//! macOS-only kernel set: the runtime-compiled pipelines (the templates cut
//! at their Q27_SPECIALIZE marks), the projection quant walks (the lane
//! projections, the row kernels on a no-tensor-unit Mac, the simdgroup
//! twins), the xsum/norm/mlp launches, and the Neural Engine bridges.

#![cfg(target_os = "macos")]

use std::collections::HashMap;

use tensorfold_metal::library::{CompileOptions, Library};
use tensorfold_metal::{Encoder, Pipeline};

use crate::runtime_sources as sources;

/// Why a quant launch refused (upstream quant_gpu.zig's error set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    BadKernelSource,
    BadCoreProjectionRows,
    BadRowPipelines,
    BadSimdPipelines,
    BadSimdShape,
    SimdCheckFailed,
    BadLaneProjection,
    BadLaneRows,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::BadKernelSource => "the kernel source has no specialization mark",
            Error::BadCoreProjectionRows => "the projection's rows are wrong for the walk",
            Error::BadRowPipelines => "the row kernels refused to load or dispatch",
            Error::BadSimdPipelines => "the simdgroup tiles refused to load",
            Error::BadSimdShape => "the simdgroup tiles refuse this shape",
            Error::SimdCheckFailed => "the scalar twin's check failed on the GPU",
            Error::BadLaneProjection => "the lane projection refused this layout",
            Error::BadLaneRows => "the lane projection refused these rows",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for Error {}

/// The dispatch key (upstream quant_gpu.zig:10  Key; tmr and edge ride
/// upstream's struct but are never set).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Key {
    pub kind: Kind,
    pub n: u32,
    pub k: u32,
    pub slices: u32,
    pub tile: u32,
    pub tmr: u32,
    pub edge: bool,
    pub skip: u32,
    pub cut: [u32; 2],
}

impl Key {
    /// The plain launches' key (every walk field at its zero value).
    pub fn plain(kind: Kind, n: u32, k: u32) -> Key {
        Key { kind, n, k, slices: 0, tile: 0, tmr: 0, edge: false, skip: 0, cut: [0, 0] }
    }

    /// The ANE launches' key (the hidden/width/columns triple).
    pub fn ane(kind: Kind, k: u32, n: u32, tile: u32) -> Key {
        Key { kind, n, k, slices: 0, tile, tmr: 0, edge: false, skip: 0, cut: [0, 0] }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    Projection,
    Xsum,
    Norm,
    InputNorm,
    Mlp,
    AneInput,
    MlpAne,
    AddAne,
}

/// Group sums the input's producer wrote: XS[group * stride + row], in the
/// lane projection's order (upstream quant_gpu.zig:9  Sums).
#[derive(Clone)]
pub struct Sums {
    pub ref_: crate::glue_gpu::Ref,
    pub stride: u32,
}

/// The padded row count (upstream quant_gpu.zig:225  padded).
pub fn padded(rows: u32) -> u32 {
    16 * rows.div_ceil(16)
}

/// The template and definitions a key's pipeline compiles from (upstream
/// quant_gpu.zig:26  get).
pub fn specialize(key: &Key) -> Result<String, Error> {
    if key.kind == Kind::Projection {
        return Err(Error::BadKernelSource); // unreachable: the projection rides the lane/row kernels
    }
    let template = match key.kind {
        Kind::Projection => return Err(Error::BadKernelSource),
        Kind::Xsum => sources::XSUM,
        Kind::Norm => sources::NORM_XS,
        Kind::InputNorm => sources::NORM_INPUT,
        Kind::Mlp => sources::MLP_XS,
        Kind::AneInput | Kind::MlpAne | Kind::AddAne => sources::MLP_ANE,
    };
    let mark = template.find("Q27_SPECIALIZE").ok_or(Error::BadKernelSource)?;
    let definitions = match key.kind {
        Kind::Projection => unreachable!(),
        Kind::Xsum => format!("constexpr int K={}, GS=64;", key.k),
        Kind::Norm | Kind::InputNorm => format!("constexpr int K={};", key.k),
        Kind::Mlp => format!("constexpr int N={};", key.n),
        Kind::AneInput | Kind::MlpAne | Kind::AddAne => format!(
            "constant constexpr int H={}, N={}, A={};",
            key.k, key.n, key.tile
        ),
    };
    Ok(format!(
        "{}{definitions}{}",
        &template[..mark],
        &template[mark + "Q27_SPECIALIZE".len()..]
    ))
}

/// The compiled pipeline's name (upstream quant_gpu.zig:39  get's names).
pub fn kernel_name(key: &Key) -> &'static str {
    match key.kind {
        Kind::Projection => unreachable!(),
        Kind::Xsum => "custom_kernel_q27_xsum_bfloat16_t_int32_t_float",
        Kind::Norm => "custom_kernel_q27_norm_xs_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_t_bfloat16_t_bfloat16_t_float",
        Kind::InputNorm => "custom_kernel_q27_norm_input_bfloat16_t_bfloat16_t_floatc_int32_t_bfloat16_t_float",
        Kind::Mlp => "custom_kernel_q27_mlp_xs_bfloat16_t_bfloat16_t_int32_t_bfloat16_t_float",
        Kind::AneInput => "q27_ane_input",
        Kind::MlpAne => "q27_mlp_ane",
        Kind::AddAne => "q27_add_ane",
    }
}

/// The kernel set (upstream quant_gpu.zig:13  Kernels; the projection and
/// row walks ride the Metal tranches' lane/row types).
pub struct Kernels {
    device: tensorfold_metal::Device,
    row_pipelines: Option<tensorfold_core::row_projection::Pipelines>,
    simd: Option<tensorfold_core::simd_qmm::Pipelines>,
    /// per [n, k] shape: whether the scalar twin's 1-2 row bits equal the
    /// tiles' (checked once on this chip)
    twins: HashMap<(usize, usize), bool>,
    /// set around prompt chunks: prompt rows take projection.prompt_split,
    /// decoded rows the decode split
    pub prompt: bool,
    lanes: HashMap<Key, tensorfold_core::lane_projection::Projection>,
    cache: HashMap<Key, Pipeline>,
}

impl Kernels {
    pub fn init(device: tensorfold_metal::Device) -> Kernels {
        Kernels {
            device,
            row_pipelines: None,
            simd: None,
            twins: HashMap::new(),
            prompt: false,
            lanes: HashMap::new(),
            cache: HashMap::new(),
        }
    }

    /// Loads the tiles on first use and checks the scalar twin against them
    /// once per shape (upstream quant_gpu.zig:158  twin).
    fn twin(&mut self, m: &tensorfold_core::simd_qmm::Matrix) -> Result<bool, Error> {
        use tensorfold_core::simd_qmm as simd;
        if self.simd.is_none() {
            self.simd =
                Some(simd::Pipelines::load(&self.device).map_err(|_| Error::BadSimdPipelines)?);
        }
        if let Some(&ok) = self.twins.get(&(m.n, m.k)) {
            return Ok(ok);
        }
        let ok = simd::twin_exact(self.simd.as_ref().unwrap(), &self.device, m)
            .map_err(|_| Error::SimdCheckFailed)?;
        self.twins.insert((m.n, m.k), ok);
        Ok(ok)
    }

    /// The key's pipeline, compiled once (upstream quant_gpu.zig:26  get).
    pub fn get(&mut self, key: &Key) -> Result<Pipeline, Error> {
        if let Some(p) = self.cache.get(key) {
            return Ok(p.clone());
        }
        let source = specialize(key)?;
        let lib = Library::from_source(&self.device, &source, CompileOptions::mlx())
            .map_err(|_| Error::BadKernelSource)?;
        let p = lib
            .pipeline(&self.device, kernel_name(key), false)
            .map_err(|_| Error::BadKernelSource)?;
        self.cache.insert(*key, p.clone());
        Ok(p)
    }

    /// The norm launch: a width's rms norm with the residual and the sums
    /// (upstream quant_gpu.zig:180  norm; the input_norm variant when
    /// there is no residual — whose bindings shift down one slot).
    #[allow(clippy::too_many_arguments)]
    pub fn norm(
        &mut self,
        e: &Encoder<'_>,
        h: &crate::glue_gpu::Ref,
        residual: Option<&crate::glue_gpu::Ref>,
        weight: &crate::glue_gpu::Ref,
        eps: &crate::glue_gpu::Ref,
        dims: &crate::glue_gpu::Ref,
        combined: &crate::glue_gpu::Ref,
        out: &crate::glue_gpu::Ref,
        xs: &crate::glue_gpu::Ref,
        width: u32,
        rows: u32,
    ) -> Result<(), Error> {
        let key = Key::plain(
            if residual.is_some() { Kind::Norm } else { Kind::InputNorm },
            0,
            width,
        );
        let p = self.get(&key)?;
        e.set_pipeline(&p);
        e.set_buffer(&h.buffer, h.offset, 0);
        match residual {
            Some(r) => {
                e.set_buffer(&r.buffer, r.offset, 1);
                e.set_buffer(&weight.buffer, weight.offset, 2);
                e.set_buffer(&eps.buffer, eps.offset, 3);
                e.set_buffer(&dims.buffer, dims.offset, 4);
                e.set_buffer(&combined.buffer, combined.offset, 5);
                e.set_buffer(&out.buffer, out.offset, 6);
                e.set_buffer(&xs.buffer, xs.offset, 7);
            }
            None => {
                e.set_buffer(&weight.buffer, weight.offset, 1);
                e.set_buffer(&eps.buffer, eps.offset, 2);
                e.set_buffer(&dims.buffer, dims.offset, 3);
                e.set_buffer(&out.buffer, out.offset, 4);
                e.set_buffer(&xs.buffer, xs.offset, 5);
            }
        }
        e.dispatch_groups((1, padded(rows) as u64, 1), ((width / 16) as u64, 1, 1));
        Ok(())
    }

    /// The MLP's activation (upstream quant_gpu.zig:217  mlp).
    #[allow(clippy::too_many_arguments)]
    pub fn mlp(
        &mut self,
        e: &Encoder<'_>,
        gate: &crate::glue_gpu::Ref,
        up: &crate::glue_gpu::Ref,
        dims: &crate::glue_gpu::Ref,
        out: &crate::glue_gpu::Ref,
        xs: &crate::glue_gpu::Ref,
        width: u32,
        rows: u32,
    ) -> Result<(), Error> {
        let key = Key::plain(Kind::Mlp, width, width);
        let p = self.get(&key)?;
        e.set_pipeline(&p);
        e.set_buffer(&gate.buffer, gate.offset, 0);
        e.set_buffer(&up.buffer, up.offset, 1);
        e.set_buffer(&dims.buffer, dims.offset, 2);
        e.set_buffer(&out.buffer, out.offset, 3);
        e.set_buffer(&xs.buffer, xs.offset, 4);
        e.dispatch_groups(
            ((width / 64) as u64, padded(rows) as u64, 1),
            (64, 1, 1),
        );
        Ok(())
    }

    /// The projection quant walk (upstream quant_gpu.zig:68  quant).
    #[allow(clippy::too_many_arguments)] // upstream quant's own shape
    pub fn quant(
        &mut self,
        e: &Encoder<'_>,
        p: &crate::gpu_weights::Linear,
        x: &crate::glue_gpu::Ref,
        xs: Option<&Sums>,
        dims: &crate::glue_gpu::Ref,
        y: &crate::glue_gpu::Ref,
        rows: u32,
    ) -> Result<(), Error> {
        self.quant_impl(e, p, x, xs, dims, y, rows, 0, [0, 0])
    }

    /// `quant` over input groups [cut`[0]`, cut`[0]` + cut`[1]`) only, into fp32
    /// partial sums (upstream quant_gpu.zig:74  quantCut).
    #[allow(clippy::too_many_arguments)]
    pub fn quant_cut(
        &mut self,
        e: &Encoder<'_>,
        p: &crate::gpu_weights::Linear,
        x: &crate::glue_gpu::Ref,
        xs: &Sums,
        dims: &crate::glue_gpu::Ref,
        y: &crate::glue_gpu::Ref,
        rows: u32,
        cut: [u32; 2],
    ) -> Result<(), Error> {
        self.quant_impl(e, p, x, Some(xs), dims, y, rows, 0, cut)
    }

    /// `quant` over a fused two-half projection (the MLP's gate_up) without
    /// the first `skip` tiles of each half (upstream quant_gpu.zig:79
    /// quantSkip).
    #[allow(clippy::too_many_arguments)]
    pub fn quant_skip(
        &mut self,
        e: &Encoder<'_>,
        p: &crate::gpu_weights::Linear,
        x: &crate::glue_gpu::Ref,
        xs: Option<&Sums>,
        dims: &crate::glue_gpu::Ref,
        y: &crate::glue_gpu::Ref,
        rows: u32,
        skip: u32,
    ) -> Result<(), Error> {
        self.quant_impl(e, p, x, xs, dims, y, rows, skip, [0, 0])
    }

    /// The walk's body (upstream quant_gpu.zig:84  quantImpl): the
    /// simdgroup tiles, then the row kernels, then the lane projections —
    /// all over the same [n, k] bf16 x. The profile span rides upstream's
    /// gpu_profile (Phase 3; the port drops the observability layer).
    #[allow(clippy::too_many_arguments)]
    fn quant_impl(
        &mut self,
        e: &Encoder<'_>,
        p: &crate::gpu_weights::Linear,
        x: &crate::glue_gpu::Ref,
        xs: Option<&Sums>,
        _dims: &crate::glue_gpu::Ref,
        y: &crate::glue_gpu::Ref,
        rows: u32,
        skip: u32,
        cut: [u32; 2],
    ) -> Result<(), Error> {
        use tensorfold_core::lane_projection as lane;
        use tensorfold_core::row_projection as row;
        use tensorfold_core::simd_qmm as simd;
        if (skip > 0 || cut[1] > 0) && p.raw.is_some() {
            return Err(Error::BadCoreProjectionRows);
        }
        if skip > 0 && (p.raw.is_some() || skip >= p.n / 64) {
            return Err(Error::BadCoreProjectionRows);
        }
        let sk = if self.prompt {
            crate::projection::prompt_split(p.n as usize, p.k as usize).unwrap_or(p.slices)
        } else {
            p.slices
        };
        if rows == 0 || rows > 128 || p.tile != 32 {
            return Err(Error::BadCoreProjectionRows);
        }
        if let Some(raw) = &p.raw {
            if raw.bits == 4 && raw.group == 64 && raw.sum == row::Sum::F32 && raw.n % 8 == 0 {
                let m = simd::Matrix {
                    w: raw.w.clone(),
                    w_off: raw.w_off,
                    scales: raw.scales.clone(),
                    s_off: raw.s_off,
                    biases: raw.biases.clone(),
                    b_off: raw.b_off,
                    n: raw.n,
                    k: raw.k,
                };
                let scalar = self.twin(&m)?; // loads the tiles before they're read
                let pipelines = self.simd.as_ref().unwrap();
                let call = simd::call(pipelines, raw.n, raw.k, rows as usize, scalar)
                    .map_err(|_| Error::BadSimdShape)?;
                simd::encode(e, &call, &m, &x.buffer, x.offset, &y.buffer, y.offset);
                e.barrier();
                return Ok(());
            }
            if self.row_pipelines.is_none() {
                self.row_pipelines = Some(
                    row::Pipelines::load(&self.device).map_err(|_| Error::BadRowPipelines)?,
                );
            }
            let call = row::call(self.row_pipelines.as_ref().unwrap(), raw, rows as usize, false)
                .map_err(|_| Error::BadRowPipelines)?;
            e.set_pipeline(&call.pipeline);
            e.set_buffer(&x.buffer, x.offset, 0);
            e.set_buffer(&raw.w, raw.w_off, 1);
            e.set_buffer(&raw.scales, raw.s_off, 2);
            e.set_buffer(&raw.biases, raw.b_off, 3);
            e.set_value(&call.dims, 4);
            e.set_buffer(&y.buffer, y.offset, 5);
            e.dispatch_groups((call.groups as u64, 1, 1), (call.threads as u64, 1, 1));
            e.barrier();
            return Ok(());
        }
        let key = Key {
            kind: Kind::Projection,
            n: p.n,
            k: p.k,
            slices: sk,
            tile: 0,
            tmr: 0,
            edge: false,
            skip,
            cut,
        };
        let half = (p.n / 64) as usize;
        let ranges: [(usize, usize); 2] = [
            (skip as usize, half - skip as usize),
            (half + skip as usize, half - skip as usize),
        ];
        if !self.lanes.contains_key(&key) {
            let layout = lane::Layout {
                n: p.n as usize,
                k: p.k as usize,
                format: lane::Format { bits: 4, group: 64 },
                sk: sk as usize,
                pf: 1,
                ranges: if skip > 0 { &ranges[..] } else { &[] },
                groups: if cut[1] > 0 { Some((cut[0] as usize, cut[1] as usize)) } else { None },
                output: if cut[1] > 0 { lane::Output::F32 } else { lane::Output::Bf16 },
                precompute_sums: true,
                cooperative: false,
                reg: true,
                rows: lane::REG_ROWS,
                row_blocks: false,
                y_stride: None,
                inline_sums: false,
            };
            let projection = lane::Projection::init(&self.device, &layout)
                .map_err(|_| Error::BadLaneProjection)?;
            self.lanes.insert(key, projection);
        }
        let entry = self.lanes.get(&key).ok_or(Error::BadLaneProjection)?;
        let step: u32 = if entry.reg { lane::REG_ROWS as u32 } else { 16 };
        let mut first: u32 = 0;
        while first < rows {
            let take = (rows - first).min(step);
            let xr = lane::Ref {
                buf: &x.buffer,
                off: x.offset + first as usize * p.k as usize * 2,
            };
            let w = lane::Ref { buf: &p.words, off: 0 };
            let sb = lane::Ref { buf: &p.pairs, off: 0 };
            let yr = lane::Ref {
                buf: &y.buffer,
                off: y.offset
                    + first as usize * p.n as usize
                        * if cut[1] > 0 { 4 } else { 2 },
            };
            let encode = if let Some(s) = xs {
                entry
                    .encode_sums(
                        e,
                        xr,
                        w,
                        sb,
                        lane::Sums {
                            r: lane::Ref {
                                buf: &s.ref_.buffer,
                                off: s.ref_.offset + first as usize * 4,
                            },
                            stride: s.stride,
                        },
                        yr,
                        take,
                    )
                    .map_err(|_| Error::BadLaneRows)
            } else {
                entry
                    .encode(e, xr, w, sb, yr, take)
                    .map_err(|_| Error::BadLaneRows)
            };
            encode?;
            first += take;
        }
        Ok(())
    }

    /// Prompt rows into the Neural Engine's fp16 input planes `[hidden]``[128]`
    /// (upstream quant_gpu.zig:188  aneInput).
    #[allow(clippy::too_many_arguments)]
    pub fn ane_input(
        &mut self,
        e: &Encoder<'_>,
        x: &crate::glue_gpu::Ref,
        dims: &crate::glue_gpu::Ref,
        planes: &crate::glue_gpu::Ref,
        hidden: u32,
        width: u32,
        columns: u32,
    ) -> Result<(), Error> {
        let key = Key::ane(Kind::AneInput, hidden, width, columns);
        let p = self.get(&key)?;
        e.set_pipeline(&p);
        e.set_buffer(&x.buffer, x.offset, 0);
        e.set_buffer(&dims.buffer, dims.offset, 1);
        e.set_buffer(&planes.buffer, planes.offset, 2);
        e.dispatch((128, hidden as u64, 1), (128, 1, 1));
        Ok(())
    }

    /// `mlp` over 64-column groups from `first`; gate/up below `columns`
    /// come from the Neural Engine's planes (upstream quant_gpu.zig:198
    /// mlpAne).
    #[allow(clippy::too_many_arguments)]
    pub fn mlp_ane(
        &mut self,
        e: &Encoder<'_>,
        gate: &crate::glue_gpu::Ref,
        up: &crate::glue_gpu::Ref,
        dims: &crate::glue_gpu::Ref,
        out: &crate::glue_gpu::Ref,
        xs: &crate::glue_gpu::Ref,
        planes: &crate::glue_gpu::Ref,
        hidden: u32,
        width: u32,
        columns: u32,
        rows: u32,
        first: u32,
        groups: u32,
    ) -> Result<(), Error> {
        let key = Key::ane(Kind::MlpAne, hidden, width, columns);
        let p = self.get(&key)?;
        e.set_pipeline(&p);
        e.set_buffer(&gate.buffer, gate.offset, 0);
        e.set_buffer(&up.buffer, up.offset, 1);
        e.set_buffer(&dims.buffer, dims.offset, 2);
        e.set_buffer(&out.buffer, out.offset, 3);
        e.set_buffer(&xs.buffer, xs.offset, 4);
        e.set_buffer(&planes.buffer, planes.offset, 5);
        e.set_value(&first, 6);
        e.dispatch_groups((groups as u64, padded(rows) as u64, 1), (64, 1, 1));
        Ok(())
    }

    /// The down projection: bf16(fp32 partial + the Neural Engine's fp16
    /// partial planes `[hidden]``[128]`) for `rows` rows (upstream quant_gpu.zig
    /// :210  addAne).
    #[allow(clippy::too_many_arguments)]
    pub fn add_ane(
        &mut self,
        e: &Encoder<'_>,
        partial: &crate::glue_gpu::Ref,
        planes: &crate::glue_gpu::Ref,
        y: &crate::glue_gpu::Ref,
        hidden: u32,
        width: u32,
        columns: u32,
        rows: u32,
    ) -> Result<(), Error> {
        let key = Key::ane(Kind::AddAne, hidden, width, columns);
        let p = self.get(&key)?;
        e.set_pipeline(&p);
        e.set_buffer(&partial.buffer, partial.offset, 0);
        e.set_buffer(&planes.buffer, planes.offset, 1);
        e.set_buffer(&y.buffer, y.offset, 2);
        e.dispatch((hidden as u64, rows as u64, 1), (256, 1, 1));
        Ok(())
    }

    /// The xsum launch (upstream quant_gpu.zig:171  sum; whole-thread
    /// dispatch, at most 256 threads per group).
    #[allow(clippy::too_many_arguments)]
    pub fn sum(
        &mut self,
        e: &Encoder<'_>,
        key: &Key,
        x: &crate::glue_gpu::Ref,
        dims: &crate::glue_gpu::Ref,
        xs: &crate::glue_gpu::Ref,
        width: u32,
        rows: u32,
    ) -> Result<(), Error> {
        let p = self.get(key)?;
        e.set_pipeline(&p);
        e.set_buffer(&x.buffer, x.offset, 0);
        e.set_buffer(&dims.buffer, dims.offset, 1);
        e.set_buffer(&xs.buffer, xs.offset, 2);
        e.dispatch(
            ((width / 64) as u64, padded(rows) as u64, 1),
            ((width / 64).min(256) as u64, 1, 1),
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(kind: Kind, n: u32, k: u32) -> Key {
        Key { kind, n, k, slices: 1, tile: 0, tmr: 0, edge: false, skip: 0, cut: [0, 0] }
    }

    /// The specialization's definitions land exactly at the mark (the
    /// runtime-compile path's shape).
    #[test]
    fn the_specializations_pin() {
        let s = specialize(&key(Kind::Xsum, 0, 5120)).unwrap();
        assert!(s.contains("constexpr int K=5120, GS=64;"), "{s}");
        assert!(!s.contains("Q27_SPECIALIZE"));
        let s = specialize(&key(Kind::Norm, 0, 5120)).unwrap();
        assert!(s.contains("constexpr int K=5120;"));
        let s = specialize(&key(Kind::Mlp, 17408, 0)).unwrap();
        assert!(s.contains("constexpr int N=17408;"));
        let s = specialize(&key(Kind::AneInput, 17408, 5120)).unwrap();
        assert!(s.contains("constant constexpr int H=5120, N=17408, A=0;"));
    }

    /// The padded row count (upstream's padded arithmetic).
    #[test]
    fn the_padding_pins() {
        assert_eq!(16, padded(1));
        assert_eq!(16, padded(16));
        assert_eq!(32, padded(17));
        assert_eq!(128, padded(128));
    }

    /// The kernel names ride upstream's mangled forms.
    #[test]
    fn the_kernel_names_pin() {
        assert_eq!(
            "custom_kernel_q27_xsum_bfloat16_t_int32_t_float",
            kernel_name(&key(Kind::Xsum, 0, 0))
        );
        assert_eq!("q27_ane_input", kernel_name(&key(Kind::AneInput, 0, 0)));
    }

}
