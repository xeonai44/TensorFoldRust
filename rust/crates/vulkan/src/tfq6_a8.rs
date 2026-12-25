//! Native Vulkan dispatch for uniform TFP6 A8 projections.
//!
//! Port of `zig/src/vulkan/tfq6_a8.zig` (132 lines). The pipeline objects and
//! `Ops::init`/`deinit` are GPU object creation; the host-visible `Kind`,
//! `Region` binding and buffer descriptions are ported with a port-added test.

use crate::commands::Commands;
use crate::device::Device;
use crate::dispatch::{self, Error, Pipeline};
use crate::memory::{Buffer, Kind as BufferKind};
use crate::tfq6_abi;

pub use crate::tfq6_abi::{Prepare, Project};

/// Upstream: `tfq6_a8.zig:13  pub const Kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Bf16,
    F32,
}

impl Kind {
    fn bytes(self) -> u8 {
        if self == Kind::Bf16 { 2 } else { 4 }
    }

    fn index(self) -> usize {
        if self == Kind::Bf16 { 0 } else { 1 }
    }
}

/// An element slice starting at byte_offset. A binding's earlier aligned
/// bytes are never interpreted.
///
/// Upstream: `tfq6_a8.zig:24  pub const Region`.
pub struct Region<'a> {
    pub buffer: &'a Buffer,
    pub byte_offset: u64,
}

impl Region<'_> {
    /// Upstream: `tfq6_a8.zig:29  pub fn bind`.
    pub fn bind(
        &self,
        d: &Device,
        elements: u32,
        elem: u8,
    ) -> Result<(dispatch::Binding, u32), Error> {
        // SAFETY: the region borrows a live buffer and the device is live.
        let buf_dev = unsafe { &*self.buffer.dev };
        if !std::ptr::eq(buf_dev, d) || self.buffer.kind != BufferKind::Device {
            return Err(Error::BadBindings);
        }
        let w = tfq6_abi::window(
            self.byte_offset,
            elements,
            elem,
            d.properties.limits.min_storage_buffer_offset_alignment,
        )
        .map_err(|e| match e {
            tfq6_abi::Error::Invalid => Error::Invalid,
            tfq6_abi::Error::TooLarge => Error::TooLarge,
        })?;
        let b = dispatch::Binding {
            buffer: self.buffer as *const Buffer,
            offset: w.offset,
            len: w.bytes,
        };
        let _ = self.buffer.descriptor(b.offset, b.len)?;
        Ok((
            b,
            w.element_offset,
        ))
    }
}

/// The compiled shader images for the A8 prepare/project pair.
///
/// Upstream: `tfq6_a8.zig:39  pub const Shaders`.
pub struct Shaders<'a> {
    pub prepare_bf16: &'a [u8],
    pub prepare_f32: &'a [u8],
    pub project_bf16: &'a [u8],
    pub project_f32: &'a [u8],
}

/// Upstream: `tfq6_a8.zig:46  pub const PrepBuffers`.
pub struct PrepBuffers<'a> {
    pub input: Region<'a>,
    pub su: Option<Region<'a>>,
    pub quant: Region<'a>,
    pub scales: Region<'a>,
}

/// Upstream: `tfq6_a8.zig:47  pub const ProjectBuffers`.
pub struct ProjectBuffers<'a> {
    pub weights: Region<'a>,
    pub weight_scales: Region<'a>,
    pub sv: Option<Region<'a>>,
    pub quant: Region<'a>,
    pub quant_scales: Region<'a>,
    pub output: Region<'a>,
}

/// The A8 operator set; GPU pipeline creation is hardware-only.
///
/// Upstream: `tfq6_a8.zig:56  pub const Ops`.
pub struct Ops {
    pub dev: *const Device,
    pub prep: [Pipeline; 2],
    pub products: [Pipeline; 2],
    pub dummy: Buffer,
}

impl Ops {
    /// The caller fences its command stream before destroying the operators.
    ///
    /// Upstream: `tfq6_a8.zig:91  pub fn deinit`.
    pub fn deinit(&mut self) {
        for pipe in &mut self.prep {
            pipe.deinit();
        }
        for pipe in &mut self.products {
            pipe.deinit();
        }
        self.dummy.deinit();
    }

    /// Upstream: `tfq6_a8.zig:96  pub fn prepare`.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        &mut self,
        cmd: &mut Commands,
        shape: Prepare,
        b: PrepBuffers<'_>,
        src: Kind,
        timeout_ns: u64,
    ) -> Result<(), Error> {
        // SAFETY: the command stream and operator device pointers are live.
        let cmd_dev = unsafe { &*cmd.dev };
        let dev = unsafe { &*self.dev };
        if !std::ptr::eq(cmd_dev, dev) {
            return Err(Error::BadBindings);
        }
        let plan = shape.plan().map_err(|e| match e {
            tfq6_abi::Error::Invalid => Error::Invalid,
            tfq6_abi::Error::TooLarge => Error::TooLarge,
        })?;
        let has_su = shape.tensor_flags & 1 != 0;
        if has_su != b.su.is_some() {
            return Err(Error::BadBindings);
        }
        let a = b.input.bind(dev, plan.input, src.bytes())?;
        let dummy_region = Region {
            buffer: &self.dummy,
            byte_offset: 0,
        };
        let su = match b.su.as_ref() {
            Some(region) => region.bind(dev, shape.cols, 2)?,
            None => dummy_region.bind(dev, 2, 2)?,
        };
        let q = b.quant.bind(dev, plan.quant, 4)?;
        let sc = b.scales.bind(dev, plan.scale, 4)?;
        let mut push = shape;
        push.input_offset = a.1;
        push.su_offset = su.1;
        push.quant_offset = q.1;
        push.scale_offset = sc.1;
        let bindings = [a.0, su.0, q.0, sc.0];
        let pipe = &mut self.prep[src.index()];
        pipe.bind(&bindings)?;
        // SAFETY: Prepare is repr(C) and has the shader's exact 36-byte layout.
        let bytes = unsafe {
            std::slice::from_raw_parts(
                (&push as *const Prepare).cast::<u8>(),
                std::mem::size_of::<Prepare>(),
            )
        };
        pipe.run(cmd, bytes, plan.groups, timeout_ns)
    }

    /// Upstream: `tfq6_a8.zig:115  pub fn project`.
    #[allow(clippy::too_many_arguments)]
    pub fn project(
        &mut self,
        cmd: &mut Commands,
        shape: Project,
        b: ProjectBuffers<'_>,
        dst: Kind,
        timeout_ns: u64,
    ) -> Result<(), Error> {
        // SAFETY: the command stream and operator device pointers are live.
        let cmd_dev = unsafe { &*cmd.dev };
        let dev = unsafe { &*self.dev };
        if !std::ptr::eq(cmd_dev, dev) {
            return Err(Error::BadBindings);
        }
        let plan = shape.plan().map_err(|e| match e {
            tfq6_abi::Error::Invalid => Error::Invalid,
            tfq6_abi::Error::TooLarge => Error::TooLarge,
        })?;
        let has_sv = shape.tensor_flags & 2 != 0;
        if has_sv != b.sv.is_some() {
            return Err(Error::BadBindings);
        }
        let w = b.weights.bind(dev, plan.words, 4)?;
        let ws = b.weight_scales.bind(dev, plan.weight_scales, 2)?;
        let dummy_region = Region {
            buffer: &self.dummy,
            byte_offset: 0,
        };
        let sv = match b.sv.as_ref() {
            Some(region) => region.bind(dev, shape.out_cols, 2)?,
            None => dummy_region.bind(dev, 2, 2)?,
        };
        let q = b.quant.bind(dev, plan.quant, 4)?;
        let sc = b.quant_scales.bind(dev, plan.quant_scales, 4)?;
        let y = b.output.bind(dev, plan.output, dst.bytes())?;
        let mut push = shape;
        push.weight_offset = w.1;
        push.weight_scale_offset = ws.1;
        push.sv_offset = sv.1;
        push.quant_offset = q.1;
        push.quant_scale_offset = sc.1;
        push.output_offset = y.1;
        let bindings = [w.0, ws.0, sv.0, q.0, sc.0, y.0];
        let pipe = &mut self.products[dst.index()];
        pipe.bind(&bindings)?;
        // SAFETY: Project is repr(C) and has the shader's exact 52-byte layout.
        let bytes = unsafe {
            std::slice::from_raw_parts(
                (&push as *const Project).cast::<u8>(),
                std::mem::size_of::<Project>(),
            )
        };
        pipe.run(cmd, bytes, plan.groups, timeout_ns)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Device;
    use crate::memory::{Buffer, Kind as BufferKind};

    /// Port-added: the TFP6 A8 kind widths and aligned region binding keep
    /// upstream's element-offset arithmetic.
    #[test]
    fn the_a8_kind_widths_and_region_binding_keep_the_abi_window() {
        let mut dev = Device::default();
        dev.properties.limits.min_storage_buffer_offset_alignment = 128;
        dev.properties.limits.max_storage_buffer_range = 1 << 20;
        let buf = Buffer {
            dev: &dev as *const Device,
            handle: std::ptr::null_mut(),
            memory: std::ptr::null_mut(),
            len: 1 << 20,
            kind: BufferKind::Device,
            mapped: None,
            coherent: false,
        };
        let r = Region {
            buffer: &buf,
            byte_offset: 0x4006,
        };
        let (binding, offset) = r.bind(&dev, 2048, 2).expect("bind");
        assert_eq!(offset, 3);
        assert_eq!(binding.offset, 0x4000);
        assert_eq!(binding.len, 4104);
        assert_eq!(Kind::Bf16.bytes(), 2);
        assert_eq!(Kind::F32.bytes(), 4);
    }
}
