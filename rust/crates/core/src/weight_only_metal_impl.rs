//! Shared launch adapter instantiated in its owning core or native family
//! module.
//!
//! Port of `zig/src/core/weight_only_metal_impl.zig` (76 lines) over the
//! port's own Metal crate.

use crate::weight_only::{self, WeightOnlyError};
use tensorfold_metal::{Buffer, CompileOptions, Device, Encoder, Library, Pipeline};

/// The planted controls the contract images expose (upstream
/// weight_only_metal_impl.zig:5 Control).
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
    "tf_weight_only_projection",
    "tf_weight_only_projection_bad_nan",
    "tf_weight_only_projection_bad_repeat",
    "tf_weight_only_projection_bad_tail",
    "tf_weight_only_projection_bad_sums",
];

/// One bound view (upstream weight_only_metal_impl.zig:10 View).
#[derive(Clone)]
pub struct View {
    pub buffer: Buffer,
    pub offset: usize,
    pub len: usize,
}

impl View {
    /// The view's range, checked against the buffer and the device
    /// (upstream's `range`).
    fn range(&self, device: &Device) -> Result<weight_only::Range, WeightOnlyError> {
        if !self.buffer.device().same(device) {
            return Err(WeightOnlyError::WeightOnlyBuffer);
        }
        if self.offset > self.buffer.len || self.len > self.buffer.len - self.offset {
            return Err(WeightOnlyError::WeightOnlyBuffer);
        }
        let address = (self.buffer.gpu_address() as usize)
            .checked_add(self.offset)
            .ok_or(WeightOnlyError::WeightOnlyBuffer)?;
        Ok(weight_only::Range {
            address,
            len: self.len,
        })
    }
}

/// The spliced source: the wrapper's header marker replaced by the
/// (contract-defined) header (upstream weight_only_metal_impl.zig:20
/// source).
pub fn source(
    header: &str,
    wrapper: &str,
    controls: bool,
) -> Result<String, WeightOnlyError> {
    const MARKER: &str = "// TF_WEIGHT_ONLY_HEADER";
    if wrapper.matches(MARKER).count() != 1 {
        return Err(WeightOnlyError::WeightOnlyBuffer);
    }
    let defined = format!(
        "{}{}",
        if controls { "#define TF_KERNEL_CONTRACT 1\n" } else { "" },
        header
    );
    Ok(wrapper.replace(MARKER, &defined))
}

/// The compiled projection kernels (upstream weight_only_metal_impl.zig:27
/// Kernels).
pub struct Kernels {
    pub device: Device,
    pub pipes: Vec<Pipeline>,
}

impl Kernels {
    /// Compile the source and its pipelines, checking the thread and SIMD
    /// bounds (upstream's `load`).
    pub fn load(device: &Device, text: &str, controls: bool) -> Result<Kernels, WeightOnlyError> {
        let lib = Library::from_source(device, text, CompileOptions::mlx())
            .map_err(|_| WeightOnlyError::WeightOnlyBuffer)?;
        let mut pipes = Vec::new();
        for name in &NAMES[..if controls { NAMES.len() } else { 1 }] {
            let pipe = lib
                .pipeline(device, name, false)
                .map_err(|_| WeightOnlyError::WeightOnlyBuffer)?;
            if pipe.max_threads() < 128 || pipe.simd_width() != 32 {
                return Err(WeightOnlyError::WeightOnlyBuffer);
            }
            pipes.push(pipe);
        }
        Ok(Kernels {
            device: device.clone(),
            pipes,
        })
    }

    /// Encode the production dispatch (upstream's `encode`).
    #[allow(clippy::too_many_arguments)] // upstream's own signature
    pub fn encode(
        &self,
        enc: &Encoder<'_>,
        p: weight_only::Params,
        x: View,
        w: View,
        s: View,
        b: View,
        out: View,
    ) -> Result<(), WeightOnlyError> {
        self.test_encode(enc, p, x, w, s, b, out, Control::Production, 0)
    }

    /// Encode one control's dispatch, every view and the five buffers checked
    /// first (upstream weight_only_metal_impl.zig:52 testEncode).
    #[allow(clippy::too_many_arguments)] // upstream's own signature
    pub fn test_encode(
        &self,
        enc: &Encoder<'_>,
        p: weight_only::Params,
        x: View,
        w: View,
        s: View,
        b: View,
        out: View,
        control: Control,
        repetition: i32,
    ) -> Result<(), WeightOnlyError> {
        let at = match control {
            Control::Production => 0,
            Control::Nan => 1,
            Control::Repeat => 2,
            Control::Tail => 3,
            Control::Sums => 4,
        };
        if at >= self.pipes.len() {
            return Err(WeightOnlyError::WeightOnlyBuffer);
        }
        let views = [x, w, s, b, out];
        let ranges = [
            views[0].range(&self.device)?,
            views[1].range(&self.device)?,
            views[2].range(&self.device)?,
            views[3].range(&self.device)?,
            views[4].range(&self.device)?,
        ];
        weight_only::buffers(p, ranges[0], ranges[1], ranges[2], ranges[3], ranges[4])?;
        enc.set_pipeline(&self.pipes[at]);
        for (v, i) in views.iter().zip(0..) {
            enc.set_buffer(&v.buffer, v.offset, i);
        }
        enc.set_value(&p, 5);
        enc.set_value(&repetition, 6);
        // Production grid: 8 cols decode, 16 cols x 4 rows prefill; controls
        // keep (ceil(n/4), rows).
        let n = p.n as usize;
        let gx = if control != Control::Production {
            n.div_ceil(4)
        } else if p.rows == 1 {
            n.div_ceil(8)
        } else {
            n.div_ceil(16)
        };
        let rows = p.rows as usize;
        let gy = if control == Control::Production && rows > 1 {
            rows.div_ceil(4)
        } else {
            rows
        };
        enc.dispatch_groups((gx as u64, gy as u64, 1), (128, 1, 1));
        enc.barrier();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_source_splice_defines_the_contract_when_controls_ride() {
        // upstream carries no test in the adapter; the walk pins the splice
        let wrapper = "a\n// TF_WEIGHT_ONLY_HEADER\nb\n";
        assert_eq!(source("H", wrapper, false).unwrap(), "a\nH\nb\n");
        assert_eq!(
            source("H", wrapper, true).unwrap(),
            "a\n#define TF_KERNEL_CONTRACT 1\nH\nb\n"
        );
        assert!(source("H", "no marker", false).is_err());
        assert!(source("H", "// TF_WEIGHT_ONLY_HEADER\n// TF_WEIGHT_ONLY_HEADER\n", false).is_err());
        assert_eq!(NAMES.len(), 5);
    }
}
