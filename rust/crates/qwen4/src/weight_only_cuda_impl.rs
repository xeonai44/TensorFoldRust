//! Shared launch adapter instantiated in its owning core or native family
//! module.
//!
//! Port of `zig/src/core/weight_only_cuda_impl.zig` (61 lines) over the
//! port's own `tensorfold-cuda` crate.

use tensorfold_core::weight_only::{self, WeightOnlyError};
use tensorfold_cuda::abi::{self, Dim3};
use tensorfold_cuda::{Args, DeviceBuffer, Driver, Function, Module, Stream};

/// The planted controls the contract images expose (upstream
/// weight_only_cuda_impl.zig:5 Control).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Control {
    Production,
    Nan,
    Repeat,
    Tail,
    Sums,
}

/// The kernel names, the control order.
pub const NAMES: [&str; 5] = [
    "tf_qwen4_projection",
    "tf_qwen4_projection_bad_nan",
    "tf_qwen4_projection_bad_repeat",
    "tf_qwen4_projection_bad_tail",
    "tf_qwen4_projection_bad_sums",
];

/// One bound view (upstream weight_only_cuda_impl.zig:10 View).
#[derive(Clone, Copy)]
pub struct View<'d> {
    pub buffer: &'d DeviceBuffer<'d>,
    pub offset: usize,
    pub len: usize,
}

impl View<'_> {
    /// The view's range, checked against the buffer and the driver
    /// (upstream's `range`).
    fn range(&self, d: &Driver) -> Result<weight_only::Range, WeightOnlyError> {
        if !std::ptr::eq(self.buffer.d, d) {
            return Err(WeightOnlyError::WeightOnlyContext);
        }
        if self.offset > self.buffer.len || self.len > self.buffer.len - self.offset {
            return Err(WeightOnlyError::WeightOnlyBuffer);
        }
        let address = (self.buffer.ptr as usize)
            .checked_add(self.offset)
            .ok_or(WeightOnlyError::WeightOnlyBuffer)?;
        Ok(weight_only::Range {
            address,
            len: self.len,
        })
    }
}

/// The loaded projection module and its functions (upstream
/// weight_only_cuda_impl.zig:20 Kernels).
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
    ) -> Result<Kernels<'d>, WeightOnlyError> {
        let module = Module::load(d, image).map_err(|_| WeightOnlyError::WeightOnlyContext)?;
        let mut fns = Vec::new();
        for name in &NAMES[..if controls { NAMES.len() } else { 1 }] {
            let f = module
                .function(name)
                .map_err(|_| WeightOnlyError::WeightOnlyContext)?;
            if f.attribute(abi::FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK)
                .map_err(|_| WeightOnlyError::WeightOnlyContext)?
                < 128
            {
                return Err(WeightOnlyError::WeightOnlyThreads);
            }
            fns.push(f);
        }
        Ok(Kernels {
            module,
            fns,
            controls,
        })
    }

    /// A failed drain retains the module so queued functions cannot outlive
    /// it; the caller owns retry/teardown (upstream's `close`). The port's
    /// module frees with its owner's drop, so a successful close consumes
    /// the kernels.
    pub fn close(self, stream: &Stream<'_>) -> Result<(), WeightOnlyError> {
        if !std::ptr::eq(stream.d, self.module.d) {
            return Err(WeightOnlyError::WeightOnlyContext);
        }
        stream
            .synchronize()
            .map_err(|_| WeightOnlyError::WeightOnlyContext)?;
        drop(self);
        Ok(())
    }

    /// Encode the production dispatch (upstream's `encode`).
    #[allow(clippy::too_many_arguments)] // upstream's own signature
    pub fn encode(
        &self,
        stream: &Stream<'_>,
        p: weight_only::Params,
        x: View<'_>,
        w: View<'_>,
        s: View<'_>,
        b: View<'_>,
        out: View<'_>,
    ) -> Result<(), WeightOnlyError> {
        self.test_encode(stream, p, x, w, s, b, out, Control::Production, 0)
    }

    /// Encode one control's dispatch; contract images alone expose controls
    /// (upstream weight_only_cuda_impl.zig:44 testEncode).
    #[allow(clippy::too_many_arguments)] // upstream's own signature
    pub fn test_encode(
        &self,
        stream: &Stream<'_>,
        p: weight_only::Params,
        x: View<'_>,
        w: View<'_>,
        s: View<'_>,
        b: View<'_>,
        out: View<'_>,
        control: Control,
        repetition: i32,
    ) -> Result<(), WeightOnlyError> {
        if control != Control::Production && !self.controls {
            return Err(WeightOnlyError::WeightOnlyControl);
        }
        if !std::ptr::eq(stream.d, self.module.d) {
            return Err(WeightOnlyError::WeightOnlyContext);
        }
        let d = stream.d;
        let ranges = [
            x.range(d)?,
            w.range(d)?,
            s.range(d)?,
            b.range(d)?,
            out.range(d)?,
        ];
        weight_only::buffers(p, ranges[0], ranges[1], ranges[2], ranges[3], ranges[4])?;
        let mut args = Args::default();
        for v in ranges {
            args.add(v.address as u64);
        }
        args.add(p);
        args.add(repetition);
        let at = match control {
            Control::Production => 0,
            Control::Nan => 1,
            Control::Repeat => 2,
            Control::Tail => 3,
            Control::Sums => 4,
        };
        let cfg = tensorfold_cuda::launch::Config {
            grid: Dim3 {
                x: (p.n as usize).div_ceil(4) as u32,
                y: p.rows as u32,
                z: 1,
            },
            block: Dim3 { x: 128, y: 1, z: 1 },
            ..Default::default()
        };
        tensorfold_cuda::launch::launch(&self.fns[at], cfg, stream, &mut args)
            .map_err(|_| WeightOnlyError::WeightOnlyContext)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_names_are_the_five_controls() {
        // upstream carries no test in the adapter; the names are the ABI
        assert_eq!(super::NAMES.len(), 5);
        assert!(super::NAMES[0].ends_with("projection"));
        assert!(super::NAMES[4].ends_with("bad_sums"));
    }
}
