//! Stage 1 Vulkan operators: cast, raw copy, gather and affine dequant, each
//! validated before any dispatch.
//!
//! Port of `zig/src/vulkan/ops.zig` (314 lines), including its five tests.
//! `Ops::init` (GPU pipeline creation) is hardware-only and left unported.

use crate::commands::Commands;
use crate::dispatch::{self, Error, Pipeline};
use crate::memory::Buffer;
use crate::params::{self, Params};
use crate::device::Device;
use crate::tensor::{Kind, View};

/// The compiled shader images Ops runs; every field is a real SPIR-V image
/// of the named variant.
///
/// Upstream: `ops.zig:14  pub const Shaders`.
pub struct Shaders<'a> {
    pub qmm_bf16: &'a [u8],
    pub qmm_q4_vec4: &'a [u8],
    pub qmm_f32: &'a [u8],
    pub qmm_q4_tile: &'a [u8],
    pub qmm_q4_tile_rows: &'a [u8],
    pub qmm_q4_tile_f32: &'a [u8],
    pub dequant_bf16: &'a [u8],
    pub gather_u32: &'a [u8],
    pub gather_u16: &'a [u8],
    pub cast_bf16_f32: &'a [u8],
    pub cast_f32_bf16: &'a [u8],
    pub copy_u32: &'a [u8],
    pub copy_u16: &'a [u8],
    pub copy_f32_bf16: &'a [u8],
}

const DUMMY_BYTES: u64 = 256;

/// Upstream: `ops.zig:35  pub fn cast32`.
pub fn cast32(v: u64) -> Result<u32, Error> {
    u32::try_from(v).map_err(|_| Error::TooLarge)
}

/// Upstream: `ops.zig:39  pub fn dispatchGroups`.
pub fn dispatch_groups(count: u32, local: u32) -> [u32; 3] {
    let n = (u64::from(count) + u64::from(local) - 1) / u64::from(local);
    [n as u32, 1, 1]
}

/// gather_take geometry: one index array over a row-major table, window
/// elements per row.
///
/// Upstream: `ops.zig:44  pub const GatherPlan`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GatherPlan {
    pub window: u64,
    pub count: u32,
    pub ids: u32,
    pub rows: u32,
    pub stride: u32,
}

/// The gather's derived geometry, or the named reason it cannot run; pure
/// and host-tested.
///
/// Upstream: `ops.zig:47  pub fn gatherPlan`.
pub fn gather_plan(
    out_elements: u64,
    table_elements: u64,
    ids_elements: u64,
    rows: u64,
) -> Result<GatherPlan, Error> {
    if ids_elements == 0 || rows == 0 {
        return Err(Error::Invalid);
    }
    if out_elements != ids_elements.saturating_mul(table_elements / rows) {
        return Err(Error::Invalid);
    }
    let window = table_elements / rows;
    if window * rows != table_elements || window == 0 {
        return Err(Error::Invalid);
    }
    Ok(GatherPlan {
        window,
        count: cast32(out_elements)?,
        ids: cast32(ids_elements)?,
        rows: cast32(rows)?,
        stride: cast32(window)?,
    })
}

/// dequant geometry: rows of k elements, k/group packed words and scale
/// groups per row.
///
/// Upstream: `ops.zig:65  pub const DequantPlan`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DequantPlan {
    pub rows: u64,
    pub words: u64,
    pub groups: u32,
    pub count: u32,
    pub group: u32,
}

/// The dequant's derived geometry, or the named reason it cannot run; pure
/// and host-tested.
///
/// Upstream: `ops.zig:68  pub fn dequantPlan`.
pub fn dequant_plan(
    out_elements: u64,
    w_elements: u64,
    scales_elements: u64,
    biases_elements: u64,
    k: u64,
    group: u64,
) -> Result<DequantPlan, Error> {
    if k == 0 || group == 0 || k % group != 0 || group % 8 != 0 {
        return Err(Error::Invalid);
    }
    let words = k / 8;
    let groups = k / group;
    if out_elements == 0 || out_elements % k != 0 {
        return Err(Error::Invalid);
    }
    let rows = out_elements / k;
    if w_elements != rows * words
        || scales_elements != rows * groups
        || biases_elements != rows * groups
    {
        return Err(Error::Invalid);
    }
    Ok(DequantPlan {
        rows,
        words,
        groups: cast32(groups)?,
        count: cast32(rows * words)?,
        group: cast32(group)?,
    })
}

/// The stage 1 pipeline set.
///
/// Upstream: `ops.zig:86  pub const Ops`. The pipeline construction and
/// teardown follow upstream; `init` is hardware-only and remains unported.
pub struct Ops {
    pub dev: *const Device,
    pub qmm_bf16: Pipeline,
    pub qmm_q4_vec4: Pipeline,
    pub qmm_f32: Pipeline,
    pub qmm_q4_tile: Pipeline,
    pub qmm_q4_tile_rows: Pipeline,
    pub qmm_q4_tile_f32: Pipeline,
    pub dequant_bf16: Pipeline,
    pub gather_u32: Pipeline,
    pub gather_u16: Pipeline,
    pub cast_bf16_f32: Pipeline,
    pub cast_f32_bf16: Pipeline,
    pub copy_u32: Pipeline,
    pub copy_u16: Pipeline,
    pub copy_f32_bf16: Pipeline,
    /// Read-only stand-in for declared bindings a kernel never touches
    /// (cast 1, copy 1 and 3).
    pub dummy: Buffer,
}

impl Ops {
    /// Destroys the pipelines and the dummy; call only after the last
    /// submission using them returned success.
    ///
    /// Upstream: `ops.zig:161  pub fn deinit`.
    pub fn deinit(&mut self) {
        self.qmm_bf16.deinit();
        self.qmm_q4_vec4.deinit();
        self.qmm_f32.deinit();
        self.qmm_q4_tile.deinit();
        self.qmm_q4_tile_rows.deinit();
        self.qmm_q4_tile_f32.deinit();
        self.dequant_bf16.deinit();
        self.gather_u32.deinit();
        self.gather_u16.deinit();
        self.cast_bf16_f32.deinit();
        self.cast_f32_bf16.deinit();
        self.copy_u32.deinit();
        self.copy_u16.deinit();
        self.copy_f32_bf16.deinit();
        self.dummy.deinit();
    }

    /// Upstream: `ops.zig:185  pub fn dummyBinding`.
    pub fn dummy_binding(&self) -> dispatch::Binding {
        dispatch::Binding {
            buffer: &self.dummy as *const Buffer,
            offset: 0,
            len: DUMMY_BYTES,
        }
    }

    /// bf16 -> f32 (RNE-free widening) or f32 -> bf16 (RNE with NaN quiet bit),
    /// one dispatch.
    ///
    /// Upstream: `ops.zig:190  pub fn cast`.
    fn cast_to(
        &mut self,
        to_bf16: bool,
        cmds: &mut Commands,
        out: View,
        src: View,
        timeout_ns: u64,
    ) -> Result<(), Error> {
        let src_kind = if to_bf16 { Kind::F32 } else { Kind::Bf16 };
        let out_kind = if to_bf16 { Kind::Bf16 } else { Kind::F32 };
        if src.kind != src_kind || out.kind != out_kind || src.elements != out.elements {
            return Err(Error::Invalid);
        }
        let dummy = self.dummy_binding();
        let bindings = [src.bind(), dummy, out.bind()];
        let pipe = if to_bf16 {
            &mut self.cast_f32_bf16
        } else {
            &mut self.cast_bf16_f32
        };
        pipe.bind(&bindings)?;
        let p = Params {
            count: src.elem_count32()?,
            ..Default::default()
        };
        // SAFETY: Params is repr(C) with the shader's exact 36-byte cast prefix.
        let bytes = unsafe {
            std::slice::from_raw_parts(
                (&p as *const Params).cast::<u8>(),
                params::CAST_PUSH_BYTES as usize,
            )
        };
        let local = pipe.local[0];
        pipe.run(cmds, bytes, dispatch_groups(p.count, local), timeout_ns)
    }

    /// Upstream: `ops.zig:204  pub fn castF32ToBf16`.
    pub fn cast_f32_to_bf16(
        &mut self,
        cmds: &mut Commands,
        out: View,
        src: View,
        timeout_ns: u64,
    ) -> Result<(), Error> {
        self.cast_to(true, cmds, out, src, timeout_ns)
    }

    /// Upstream: `ops.zig:208  pub fn castBf16ToF32`.
    pub fn cast_bf16_to_f32(
        &mut self,
        cmds: &mut Commands,
        out: View,
        src: View,
        timeout_ns: u64,
    ) -> Result<(), Error> {
        self.cast_to(false, cmds, out, src, timeout_ns)
    }

    /// Contiguous same-kind raw copy through copy_general (dims 1, unit
    /// strides); strided copies are refused.
    ///
    /// Upstream: `ops.zig:213  pub fn copy`.
    pub fn copy(
        &mut self,
        cmds: &mut Commands,
        out: View,
        src: View,
        timeout_ns: u64,
    ) -> Result<(), Error> {
        if out.kind != src.kind || out.elements != src.elements {
            return Err(Error::Invalid);
        }
        let dummy = self.dummy_binding();
        let bindings = [src.bind(), dummy, out.bind(), dummy];
        let pipe = match out.kind {
            Kind::F32 | Kind::U32 => &mut self.copy_u32,
            Kind::Bf16 | Kind::U16 => &mut self.copy_u16,
        };
        pipe.bind(&bindings)?;
        let count = src.elem_count32()?;
        let p = Params {
            count,
            dims: 1,
            shape: [count, 0, 0, 0],
            in_strides: [1, 0, 0, 0],
            out_strides: [1, 0, 0, 0],
            ..Default::default()
        };
        let local = pipe.local[0];
        // SAFETY: Params is repr(C), 120 bytes; every field is initialized.
        let bytes = unsafe {
            std::slice::from_raw_parts(
                (&p as *const Params).cast::<u8>(),
                params::PUSH_BYTES as usize,
            )
        };
        pipe.run(cmds, bytes, dispatch_groups(count, local), timeout_ns)
    }

    /// gather_take uses u32 ids: out[t] reads table[id*window+s]; out-of-range
    /// ids yield zero; see `ops_q4::check_ids`.
    ///
    /// Upstream: `ops.zig:220  pub fn gather`.
    pub fn gather(
        &mut self,
        cmds: &mut Commands,
        out: View,
        table: View,
        ids: View,
        rows: u64,
        timeout_ns: u64,
    ) -> Result<(), Error> {
        if ids.kind != Kind::U32 || table.kind != out.kind {
            return Err(Error::Invalid);
        }
        let plan = gather_plan(out.elements, table.elements, ids.elements, rows)?;
        let kind = out.kind;
        let bindings = [table.bind(), ids.bind(), out.bind()];
        let pipe = match kind {
            Kind::U32 => &mut self.gather_u32,
            Kind::Bf16 | Kind::U16 => &mut self.gather_u16,
            Kind::F32 => return Err(Error::Invalid),
        };
        pipe.bind(&bindings)?;
        let p = Params {
            count: plan.count,
            operation: 1, // raw u32 indices
            reduce_size: plan.rows,
            matrix_m: plan.stride,
            dims: 1,
            shape: [cast32(plan.window)?, 0, 0, 0],
            in_strides: [1, 0, 0, 0],
            out_strides: [plan.ids, 0, 0, 0],
            flags: 1, // one window axis after the gathered one
            ..Default::default()
        };
        let local = pipe.local[0];
        // SAFETY: Params is repr(C), 120 bytes.
        let bytes = unsafe {
            std::slice::from_raw_parts(
                (&p as *const Params).cast::<u8>(),
                params::PUSH_BYTES as usize,
            )
        };
        pipe.run(cmds, bytes, dispatch_groups(plan.count, local), timeout_ns)
    }

    /// Affine dequant: out = q * scale + bias per packed unit, bf16
    /// round-to-nearest-even output.
    ///
    /// Upstream: `ops.zig:238  pub fn dequant`.
    #[allow(clippy::too_many_arguments)]
    pub fn dequant(
        &mut self,
        cmds: &mut Commands,
        out: View,
        w: View,
        scales: View,
        biases: View,
        k: u64,
        group: u64,
        timeout_ns: u64,
    ) -> Result<(), Error> {
        if out.kind != Kind::Bf16
            || w.kind != Kind::U32
            || scales.kind != Kind::Bf16
            || biases.kind != Kind::Bf16
        {
            return Err(Error::Invalid);
        }
        let plan = dequant_plan(
            out.elements,
            w.elements,
            scales.elements,
            biases.elements,
            k,
            group,
        )?;
        let bindings = [w.bind(), scales.bind(), biases.bind(), out.bind()];
        self.dequant_bf16.bind(&bindings)?;
        let p = Params {
            count: plan.count,
            operation: 4, // 4-bit codes
            reduce_size: plan.group,
            matrix_n: cast32(plan.words)?,
            matrix_k: plan.groups,
            ..Default::default()
        };
        let local = self.dequant_bf16.local[0];
        // SAFETY: Params is repr(C), 120 bytes.
        let bytes = unsafe {
            std::slice::from_raw_parts(
                (&p as *const Params).cast::<u8>(),
                params::PUSH_BYTES as usize,
            )
        };
        self.dequant_bf16
            .run(cmds, bytes, dispatch_groups(plan.count, local), timeout_ns)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors ops.zig:261: deinit destroys every pipeline init builds exactly
    /// once. Upstream reads its source; the port does the same over this file.
    #[test]
    fn deinit_destroys_every_pipeline_init_builds_exactly_once() {
        let src = include_str!("ops.rs");
        let start = src.find("pub fn deinit(").expect("deinit");
        let end = src[start..].find("\n    }\n").expect("body end") + start;
        let body = &src[start..end];
        for name in [
            "qmm_bf16",
            "qmm_q4_vec4",
            "qmm_f32",
            "qmm_q4_tile",
            "qmm_q4_tile_rows",
            "qmm_q4_tile_f32",
            "dequant_bf16",
            "gather_u32",
            "gather_u16",
            "cast_bf16_f32",
            "cast_f32_bf16",
            "copy_u32",
            "copy_u16",
            "copy_f32_bf16",
        ] {
            let call = format!("self.{name}.deinit();");
            let first = body.find(&call).expect("each pipeline deinit");
            assert!(
                !body[first + call.len()..].contains(&call),
                "duplicate deinit of {name}"
            );
        }
    }

    /// Mirrors ops.zig:276: gather plans derive the window and refuse torn
    /// shapes.
    #[test]
    fn gather_plans_derive_the_window_and_refuse_torn_shapes() {
        let plan = gather_plan(6 * 128, 512 * 128, 6, 512).expect("plan");
        assert_eq!(plan.window, 128);
        assert_eq!(plan.count, 768);
        assert_eq!(plan.rows, 512);
        assert_eq!(plan.stride, 128);
        assert_eq!(gather_plan(0, 128, 1, 1), Err(Error::Invalid));
        assert_eq!(gather_plan(128, 128, 1, 0), Err(Error::Invalid));
        assert_eq!(gather_plan(768, 512, 6, 512), Err(Error::Invalid)); // torn window
        assert_eq!(gather_plan(768, 510 * 128, 6, 511), Err(Error::Invalid));
        assert_eq!(
            gather_plan((1 << 32) * 4, (1 << 32) * 4, 1 << 32, 1 << 32),
            Err(Error::TooLarge)
        );
    }

    /// Mirrors ops.zig:289: stage1 out-of-range gather uses one output row for
    /// one id.
    #[test]
    fn stage1_out_of_range_gather_uses_one_output_row_for_one_id() {
        assert!(gather_plan(40, 60, 4, 6).is_ok());
        assert_eq!(gather_plan(40, 60, 1, 6), Err(Error::Invalid));
        let one = gather_plan(10, 60, 1, 6).expect("one");
        assert_eq!(one.count, 10);
    }

    /// Mirrors ops.zig:296: dequant plans derive rows, words and groups and
    /// refuse torn geometry.
    #[test]
    fn dequant_plans_derive_rows_words_and_groups_and_refuse_torn_geometry() {
        let plan = dequant_plan(4 * 4096, 4 * 512, 4 * 64, 4 * 64, 4096, 64).expect("plan");
        assert_eq!(plan.rows, 4);
        assert_eq!(plan.words, 512);
        assert_eq!(plan.groups, 64);
        assert_eq!(plan.count, 2048);
        assert_eq!(
            dequant_plan(4096, 512, 64, 64, 4096, 65),
            Err(Error::Invalid)
        ); // k % group
        assert_eq!(
            dequant_plan(4096, 511, 64, 64, 4096, 64),
            Err(Error::Invalid)
        ); // torn words
        assert_eq!(
            dequant_plan(4096, 512, 63, 64, 4096, 64),
            Err(Error::Invalid)
        ); // torn scales
        assert_eq!(
            dequant_plan(4095, 511, 64, 64, 4096, 64),
            Err(Error::Invalid)
        ); // torn rows
        assert_eq!(
            dequant_plan(8 << 35, 8 << 32, 8 << 29, 8 << 29, 1 << 35, 64),
            Err(Error::TooLarge)
        );
    }

    /// Mirrors ops.zig:309: dispatch groups round up without wrapping.
    #[test]
    fn dispatch_groups_round_up_without_wrapping() {
        assert_eq!(dispatch_groups(1, 256), [1, 1, 1]);
        assert_eq!(dispatch_groups(256, 256), [1, 1, 1]);
        assert_eq!(dispatch_groups(257, 256), [2, 1, 1]);
        assert_eq!(
            dispatch_groups(u32::MAX, 256),
            [((1u64 << 32) / 256) as u32, 1, 1]
        );
    }
}
