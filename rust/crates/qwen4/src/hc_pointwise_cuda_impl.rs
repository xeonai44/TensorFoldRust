//! Native CUDA branch and output gates share explicit policy parameters
//! and drain-owned module lifetime.
//!
//! Port of `zig/src/core/hc_pointwise_cuda_impl.zig` (55 lines) over the
//! port's own `tensorfold-cuda` crate.

use tensorfold_core::hc_pointwise::{self, HcPointwiseError, Params};
use tensorfold_core::weight_only::Range;
use tensorfold_cuda::abi::{self, Dim3};
use tensorfold_cuda::{Args, DeviceBuffer, Driver, Function, Module, Stream};

/// The planted controls the contract images expose (upstream
/// hc_pointwise_cuda_impl.zig:5 Control).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Control {
    Production,
    Nan,
    Repeat,
    Tail,
}

/// The kernel names, the control order.
pub const NAMES: [&str; 4] = [
    "qwen4_hc_pointwise",
    "qwen4_hc_pointwise_bad_nan",
    "qwen4_hc_pointwise_bad_repeat",
    "qwen4_hc_pointwise_bad_tail",
];

/// One bound view (upstream hc_pointwise_cuda_impl.zig:7 View).
#[derive(Clone, Copy)]
pub struct View<'d> {
    pub buffer: &'d DeviceBuffer<'d>,
    pub offset: usize,
    pub len: usize,
}

/// The loaded pointwise module and its functions (upstream
/// hc_pointwise_cuda_impl.zig:8 Kernels).
pub struct Kernels<'d> {
    pub module: Module<'d>,
    pub f: Vec<Function<'d>>,
    pub controls: bool,
}

impl<'d> Kernels<'d> {
    /// Load the image and resolve its functions, checking the thread bound
    /// (upstream's `load`).
    pub fn load(
        d: &'d Driver,
        image: &[u8],
        controls: bool,
    ) -> Result<Kernels<'d>, HcPointwiseError> {
        let module = Module::load(d, image).map_err(|_| HcPointwiseError::HcPointwiseContext)?;
        let mut f = Vec::new();
        for name in &NAMES[..if controls { 4 } else { 1 }] {
            let fun = module
                .function(name)
                .map_err(|_| HcPointwiseError::HcPointwiseContext)?;
            if fun
                .attribute(abi::FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK)
                .map_err(|_| HcPointwiseError::HcPointwiseContext)?
                < 256
            {
                return Err(HcPointwiseError::HcPointwiseThreads);
            }
            f.push(fun);
        }
        Ok(Kernels {
            module,
            f,
            controls,
        })
    }

    /// Drain, then free the module (upstream hc_pointwise_cuda_impl.zig:21
    /// close; the port consumes the kernels).
    pub fn close(self, s: &Stream<'_>) -> Result<(), HcPointwiseError> {
        if !std::ptr::eq(s.d, self.module.d) {
            return Err(HcPointwiseError::HcPointwiseContext);
        }
        s.synchronize()
            .map_err(|_| HcPointwiseError::HcPointwiseContext)?;
        drop(self);
        Ok(())
    }

    /// Encode the production dispatch (upstream's `encode`).
    pub fn encode(
        &self,
        s: &Stream<'_>,
        p: Params,
        v: [View<'_>; 4],
    ) -> Result<(), HcPointwiseError> {
        self.test_encode(s, p, v, Control::Production, 0)
    }

    /// Encode one control's dispatch, every view checked first (upstream
    /// hc_pointwise_cuda_impl.zig:30 testEncode).
    pub fn test_encode(
        &self,
        s: &Stream<'_>,
        p: Params,
        v: [View<'_>; 4],
        control: Control,
        repeat: i32,
    ) -> Result<(), HcPointwiseError> {
        if !std::ptr::eq(s.d, self.module.d) {
            return Err(HcPointwiseError::HcPointwiseContext);
        }
        if control != Control::Production && !self.controls {
            return Err(HcPointwiseError::HcPointwiseControl);
        }
        let mut ranges = [Range::default(); 4];
        let mut args = Args::default();
        for (view, range) in v.iter().zip(ranges.iter_mut()) {
            if !std::ptr::eq(view.buffer.d, s.d) {
                return Err(HcPointwiseError::HcPointwiseContext);
            }
            if view.offset > view.buffer.len || view.len > view.buffer.len - view.offset {
                return Err(HcPointwiseError::HcPointwiseBuffer);
            }
            let address = (view.buffer.ptr as usize)
                .checked_add(view.offset)
                .ok_or(HcPointwiseError::HcPointwiseBuffer)?;
            *range = Range {
                address,
                len: view.len,
            };
            args.add(address as u64);
        }
        let n = hc_pointwise::validate(p, ranges)?;
        args.add(p.rows);
        args.add(p.hidden);
        args.add(p.streams);
        args.add(p.op as i32);
        args.add(p.round_mid as i32);
        args.add(p.gate_stride);
        args.add(p.gate_dim);
        args.add(repeat);
        let at = match control {
            Control::Production => 0,
            Control::Nan => 1,
            Control::Repeat => 2,
            Control::Tail => 3,
        };
        let cfg = tensorfold_cuda::launch::Config {
            grid: Dim3 {
                x: n.div_ceil(256) as u32,
                y: 1,
                z: 1,
            },
            block: Dim3 { x: 256, y: 1, z: 1 },
            ..Default::default()
        };
        tensorfold_cuda::launch::launch(&self.f[at], cfg, s, &mut args)
            .map_err(|_| HcPointwiseError::HcPointwiseContext)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_names_are_the_four_gate_variants() {
        // upstream carries no test in the adapter; the names are the ABI
        assert_eq!(super::NAMES.len(), 4);
        assert!(super::NAMES[0].starts_with("qwen4_hc_pointwise"));
        assert!(super::NAMES[3].ends_with("bad_tail"));
    }
}
