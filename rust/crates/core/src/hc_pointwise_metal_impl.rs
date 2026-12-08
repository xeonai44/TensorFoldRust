//! Native Metal branch and output gates validate all borrowed views before
//! recording their first binding.
//!
//! Port of `zig/src/core/hc_pointwise_metal_impl.zig` (54 lines) over the
//! port's own Metal crate, sharing the activation adapter's view and source
//! splice.

use crate::hc_activation_metal_impl::{Control, View};
use crate::hc_pointwise::{self, HcPointwiseError, Params};
use crate::weight_only::Range;
use tensorfold_metal::{CompileOptions, Device, Encoder, Library, Pipeline};

pub use crate::hc_activation_metal_impl::source;

/// The kernel names, the control order.
pub const NAMES: [&str; 4] = [
    "qwen4_hc_pointwise",
    "qwen4_hc_pointwise_bad_nan",
    "qwen4_hc_pointwise_bad_repeat",
    "qwen4_hc_pointwise_bad_tail",
];

/// The compiled pointwise kernels (upstream hc_pointwise_metal_impl.zig:11
/// Kernels).
pub struct Kernels {
    pub device: Device,
    pub pipes: Vec<Pipeline>,
}

impl Kernels {
    /// Compile the source and its pipelines, checking the thread bound
    /// (upstream's `load`).
    pub fn load(device: &Device, text: &str, controls: bool) -> Result<Kernels, HcPointwiseError> {
        let lib = Library::from_source(device, text, CompileOptions::mlx())
            .map_err(|_| HcPointwiseError::HcPointwiseShape)?;
        let mut pipes = Vec::new();
        for name in &NAMES[..if controls { NAMES.len() } else { 1 }] {
            let pipe = lib
                .pipeline(device, name, false)
                .map_err(|_| HcPointwiseError::HcPointwiseShape)?;
            if pipe.max_threads() < 256 {
                return Err(HcPointwiseError::HcPointwiseShape);
            }
            pipes.push(pipe);
        }
        Ok(Kernels {
            device: device.clone(),
            pipes,
        })
    }

    /// Encode the production dispatch (upstream's `encode`).
    pub fn encode(
        &self,
        e: &Encoder<'_>,
        p: Params,
        v: [View; 4],
    ) -> Result<(), HcPointwiseError> {
        self.test_encode(e, p, v, Control::Production, 0)
    }

    /// Encode one control's dispatch, every view checked before the first
    /// binding (upstream hc_pointwise_metal_impl.zig:31 testEncode).
    pub fn test_encode(
        &self,
        e: &Encoder<'_>,
        p: Params,
        v: [View; 4],
        control: Control,
        repeat: i32,
    ) -> Result<(), HcPointwiseError> {
        let at = match control {
            Control::Production => 0,
            Control::Nan => 1,
            Control::Repeat => 2,
            Control::Tail => 3,
        };
        if at >= self.pipes.len() {
            return Err(HcPointwiseError::HcPointwiseShape);
        }
        let mut ranges = [Range::default(); 4];
        for (view, range) in v.iter().zip(ranges.iter_mut()) {
            *range = view
                .range(&self.device)
                .map_err(|_| HcPointwiseError::HcPointwiseBuffer)?;
        }
        let n = hc_pointwise::validate(p, ranges)?;
        let params = Params { repeat, ..p };
        e.set_pipeline(&self.pipes[at]);
        for (view, i) in v.iter().zip(0..) {
            e.set_buffer(&view.buffer, view.offset, i);
        }
        e.set_value(&params, 4);
        e.dispatch_groups((n.div_ceil(256) as u64, 1, 1), (256, 1, 1));
        e.barrier();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_control_names_are_the_four_gate_variants() {
        // upstream carries no test in the adapter; the names are the ABI
        assert_eq!(NAMES.len(), 4);
        assert!(NAMES[0].starts_with("qwen4_hc_pointwise"));
        for (at, name) in NAMES.iter().enumerate().skip(1) {
            assert!(name.contains("bad_"));
            assert_eq!(at, at);
        }
    }
}
