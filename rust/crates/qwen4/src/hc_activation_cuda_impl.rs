//! Hyper-connection activation launches retain the consuming stream and
//! module ownership.
//!
//! Port of `zig/src/core/hc_activation_cuda_impl.zig` (57 lines) over the
//! port's own `tensorfold-cuda` crate.

use tensorfold_core::hc_activation::{self, HcActivationError, Params};
use tensorfold_core::weight_only::Range;
use tensorfold_cuda::abi::{self, Dim3};
use tensorfold_cuda::{Args, DeviceBuffer, Driver, Function, Module, Stream};

/// The planted controls the contract images expose (upstream
/// hc_activation_cuda_impl.zig:5 Control).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Control {
    Production,
    Nan,
    Repeat,
    Tail,
}

/// The kernel names, the control order.
pub const NAMES: [&str; 4] = [
    "qwen4_hc_activation",
    "qwen4_hc_activation_bad_nan",
    "qwen4_hc_activation_bad_repeat",
    "qwen4_hc_activation_bad_tail",
];

/// One bound view (upstream hc_activation_cuda_impl.zig:7 View).
#[derive(Clone, Copy)]
pub struct View<'d> {
    pub buffer: &'d DeviceBuffer<'d>,
    pub offset: usize,
    pub len: usize,
}

impl View<'_> {
    /// The view's range, checked against the buffer and the driver
    /// (upstream's `range`).
    fn range(&self, d: &Driver) -> Result<Range, HcActivationError> {
        if !std::ptr::eq(self.buffer.d, d) {
            return Err(HcActivationError::HcActivationContext);
        }
        if self.offset > self.buffer.len || self.len > self.buffer.len - self.offset {
            return Err(HcActivationError::HcActivationBuffer);
        }
        let address = (self.buffer.ptr as usize)
            .checked_add(self.offset)
            .ok_or(HcActivationError::HcActivationBuffer)?;
        Ok(Range {
            address,
            len: self.len,
        })
    }
}

/// The loaded activation module and its functions (upstream
/// hc_activation_cuda_impl.zig:17 Kernels).
pub struct Kernels<'d> {
    pub module: Module<'d>,
    pub fns: Vec<Function<'d>>,
    pub controls: bool,
}

impl<'d> Kernels<'d> {
    /// Load the image and resolve its functions, checking the thread bound
    /// (upstream's `load`).
    pub fn load(
        d: &'d Driver,
        image: &[u8],
        controls: bool,
    ) -> Result<Kernels<'d>, HcActivationError> {
        let module = Module::load(d, image).map_err(|_| HcActivationError::HcActivationContext)?;
        let mut fns = Vec::new();
        for name in &NAMES[..if controls { NAMES.len() } else { 1 }] {
            let f = module
                .function(name)
                .map_err(|_| HcActivationError::HcActivationContext)?;
            if f.attribute(abi::FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK)
                .map_err(|_| HcActivationError::HcActivationContext)?
                < 256
            {
                return Err(HcActivationError::HcActivationThreads);
            }
            fns.push(f);
        }
        Ok(Kernels {
            module,
            fns,
            controls,
        })
    }

    /// Drain, then free the module (upstream hc_activation_cuda_impl.zig:30
    /// close; the port consumes the kernels).
    pub fn close(self, stream: &Stream<'_>) -> Result<(), HcActivationError> {
        if !std::ptr::eq(stream.d, self.module.d) {
            return Err(HcActivationError::HcActivationContext);
        }
        stream
            .synchronize()
            .map_err(|_| HcActivationError::HcActivationContext)?;
        drop(self);
        Ok(())
    }

    /// Encode the production dispatch (upstream's `encode`).
    pub fn encode(
        &self,
        s: &Stream<'_>,
        p: Params,
        x: View<'_>,
        out: View<'_>,
    ) -> Result<(), HcActivationError> {
        self.test_encode(s, p, x, out, Control::Production, 0)
    }

    /// Encode one control's dispatch, the views checked first (upstream
    /// hc_activation_cuda_impl.zig:39 testEncode).
    pub fn test_encode(
        &self,
        s: &Stream<'_>,
        p: Params,
        x: View<'_>,
        out: View<'_>,
        control: Control,
        repeat: i32,
    ) -> Result<(), HcActivationError> {
        if control != Control::Production && !self.controls {
            return Err(HcActivationError::HcActivationControl);
        }
        if !std::ptr::eq(s.d, self.module.d) {
            return Err(HcActivationError::HcActivationContext);
        }
        let xr = x.range(s.d)?;
        let yr = out.range(s.d)?;
        let n = hc_activation::validate(p, xr, yr)?;
        let mut args = Args::default();
        args.add(xr.address as u64);
        args.add(yr.address as u64);
        args.add(p.rows);
        args.add(p.cols);
        args.add(p.streams);
        args.add(p.injection);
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
        tensorfold_cuda::launch::launch(&self.fns[at], cfg, s, &mut args)
            .map_err(|_| HcActivationError::HcActivationContext)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_names_are_the_four_activation_variants() {
        // upstream carries no test in the adapter; the names are the ABI
        assert_eq!(super::NAMES.len(), 4);
        assert!(super::NAMES[0].starts_with("qwen4_hc_activation"));
        assert!(super::NAMES[3].ends_with("bad_tail"));
    }
}
