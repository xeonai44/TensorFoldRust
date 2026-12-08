//! Hyper-connection activations bind checked device views before recording
//! any command.
//!
//! Port of `zig/src/core/hc_activation_metal_impl.zig` (67 lines) over the
//! port's own Metal crate: the source splice, the kernel pipelines, and the
//! checked encode.

use crate::hc_activation::{self, HcActivationError, Params};
use crate::weight_only::Range;
use tensorfold_metal::{Buffer, CompileOptions, Device, Encoder, Library, Pipeline};

/// The planted controls the contract images expose (upstream
/// hc_activation_metal_impl.zig:5 Control).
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

/// One bound view of a device buffer (upstream hc_activation_metal_impl.zig:8
/// View).
#[derive(Clone)]
pub struct View {
    pub buffer: Buffer,
    pub offset: usize,
    pub len: usize,
}

impl View {
    /// The view's range, checked against the buffer and the device
    /// (upstream's `range`).
    pub(crate) fn range(&self, device: &Device) -> Result<Range, HcActivationError> {
        if !self.buffer.device().same(device) {
            return Err(HcActivationError::HcActivationBuffer);
        }
        if self.offset > self.buffer.len || self.len > self.buffer.len - self.offset {
            return Err(HcActivationError::HcActivationBuffer);
        }
        let address = (self.buffer.gpu_address() as usize)
            .checked_add(self.offset)
            .ok_or(HcActivationError::HcActivationBuffer)?;
        Ok(Range {
            address,
            len: self.len,
        })
    }
}

/// The spliced kernel source: the wrapper's two headers replaced by the raw
/// and activation text, the contract define when controls are wanted
/// (upstream hc_activation_metal_impl.zig:16 source).
pub fn source(
    raw: &str,
    activation: &str,
    wrapper: &str,
    controls: bool,
) -> Result<String, HcActivationError> {
    const FIRST: &str = "// TF_WEIGHT_ONLY_HEADER";
    const SECOND: &str = "// TF_HC_ACTIVATION_HEADER";
    if wrapper.matches(FIRST).count() != 1 || wrapper.matches(SECOND).count() != 1 {
        return Err(HcActivationError::HcActivationShape);
    }
    let body = wrapper.replace(FIRST, raw);
    let inserted = body.replace(SECOND, activation);
    Ok(format!(
        "{}{}",
        if controls { "#define TF_KERNEL_CONTRACT 1\n" } else { "" },
        inserted
    ))
}

/// The compiled activation kernels (upstream hc_activation_metal_impl.zig:24
/// Kernels).
pub struct Kernels {
    pub device: Device,
    pub pipes: Vec<Pipeline>,
}

impl Kernels {
    /// Compile the source and its pipelines, checking the thread bound
    /// (upstream's `load`).
    pub fn load(device: &Device, text: &str, controls: bool) -> Result<Kernels, HcActivationError> {
        let lib = Library::from_source(device, text, CompileOptions::mlx())
            .map_err(|_| HcActivationError::HcActivationShape)?;
        let mut pipes = Vec::new();
        for name in &NAMES[..if controls { NAMES.len() } else { 1 }] {
            let pipe = lib
                .pipeline(device, name, false)
                .map_err(|_| HcActivationError::HcActivationShape)?;
            if pipe.max_threads() < 256 {
                return Err(HcActivationError::HcActivationShape);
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
        x: &View,
        out: &View,
    ) -> Result<(), HcActivationError> {
        self.test_encode(e, p, x, out, Control::Production, 0)
    }

    /// Encode one control's dispatch, the views checked first (upstream
    /// hc_activation_metal_impl.zig:51 testEncode).
    pub fn test_encode(
        &self,
        e: &Encoder<'_>,
        p: Params,
        x: &View,
        out: &View,
        control: Control,
        repeat: i32,
    ) -> Result<(), HcActivationError> {
        let at = match control {
            Control::Production => 0,
            Control::Nan => 1,
            Control::Repeat => 2,
            Control::Tail => 3,
        };
        if at >= self.pipes.len() {
            return Err(HcActivationError::HcActivationShape);
        }
        let n = hc_activation::validate(p, x.range(&self.device)?, out.range(&self.device)?)?;
        let params = Params { repeat, ..p };
        e.set_pipeline(&self.pipes[at]);
        e.set_buffer(&x.buffer, x.offset, 0);
        e.set_buffer(&out.buffer, out.offset, 1);
        e.set_value(&params, 2);
        e.dispatch_groups(
            (n.div_ceil(256) as u64, 1, 1),
            (256, 1, 1),
        );
        e.barrier();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_source_splice_places_both_bodies_and_the_contract_define() {
        // upstream carries no test in the file; the walk pins the splice
        let wrapper = "a\n// TF_WEIGHT_ONLY_HEADER\nb\n// TF_HC_ACTIVATION_HEADER\nc\n";
        let got = source("RAW", "ACT", wrapper, false).unwrap();
        assert_eq!(got, "a\nRAW\nb\nACT\nc\n");
        let got = source("RAW", "ACT", wrapper, true).unwrap();
        assert!(got.starts_with("#define TF_KERNEL_CONTRACT 1\n"));
        // exactly one of each header is required
        assert!(source("r", "a", "no headers", false).is_err());
        assert!(source("r", "a", "// TF_WEIGHT_ONLY_HEADER\n// TF_WEIGHT_ONLY_HEADER\n// TF_HC_ACTIVATION_HEADER\n", false).is_err());
    }
}
