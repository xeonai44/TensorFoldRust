//! The shared Qwen4 BF16 weight-only projection's exact reduction schedule
//! on Vulkan.
//!
//! Port of `zig/src/vulkan/qwen4_dense.zig` (79 lines), including its host
//! test. `Projection` pipeline creation/dispatch is hardware-only and stays
//! unported.

use crate::commands::Commands;
use crate::dispatch::{Error, Pipeline};
use crate::tfq6_a8::Region;

/// The dense projection's push constants and derived plan.
///
/// Upstream: `qwen4_dense.zig:9  pub const Params`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Params {
    pub rows: u32,
    pub n: u32,
    pub k: u32,
    pub input_offset: u32,
    pub weight_offset: u32,
    pub output_offset: u32,
}

/// The projection's derived element counts and dispatch groups.
///
/// Upstream: `qwen4_dense.zig:17  pub fn plan`'s return struct.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub input: u32,
    pub weights: u32,
    pub output: u32,
    pub groups: [u32; 3],
}

fn count(n: u64) -> Result<u32, Error> {
    u32::try_from(n).map_err(|_| Error::TooLarge)
}

impl Params {
    /// Upstream: `qwen4_dense.zig:17  pub fn plan`.
    pub fn plan(&self) -> Result<Plan, Error> {
        if self.rows < 1
            || self.rows > 128
            || self.k == 0
            || self.n == 0
            || self.k > u32::MAX - 63
        {
            return Err(Error::Invalid);
        }
        Ok(Plan {
            input: count(u64::from(self.rows) * u64::from(self.k))?,
            weights: count(u64::from(self.n) * u64::from(self.k))?,
            output: count(u64::from(self.rows) * u64::from(self.n))?,
            groups: [u64::from(self.n).div_ceil(4) as u32, self.rows, 1],
        })
    }
}

/// One dense BF16 weight-only projection.
///
/// Upstream: `qwen4_dense.zig:35  pub const Projection`.
pub struct Projection {
    pub pipe: Pipeline,
}

impl Projection {
    /// Upstream: `qwen4_dense.zig:38  pub fn deinit`.
    pub fn deinit(&mut self) {
        self.pipe.deinit();
    }

    /// Upstream: `qwen4_dense.zig:42  pub fn run`.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &mut self,
        cmd: &mut Commands,
        params: Params,
        x: Region<'_>,
        w: Region<'_>,
        y: Region<'_>,
        timeout_ns: u64,
    ) -> Result<(), Error> {
        // SAFETY: the pipeline's device pointer is live for its life.
        let d = unsafe { &*self.pipe.dev };
        // SAFETY: the command stream's device pointer is live for its life.
        let cmd_dev = unsafe { &*cmd.dev };
        if !std::ptr::eq(cmd_dev, d) {
            return Err(Error::BadBindings);
        }
        let plan = params.plan()?;
        let x_b = x.bind(d, plan.input, 2)?;
        let w_b = w.bind(d, plan.weights, 2)?;
        let y_b = y.bind(d, plan.output, 2)?;
        let mut push = params;
        push.input_offset = x_b.1;
        push.weight_offset = w_b.1;
        push.output_offset = y_b.1;
        let bindings = [x_b.0, w_b.0, y_b.0];
        self.pipe.bind(&bindings)?;
        // SAFETY: Params is repr(C) and has the six-word shader layout.
        let bytes = unsafe {
            std::slice::from_raw_parts(
                (&push as *const Params).cast::<u8>(),
                std::mem::size_of::<Params>(),
            )
        };
        self.pipe.run(cmd, bytes, plan.groups, timeout_ns)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors qwen4_dense.zig:67: dense Vulkan weight-only shape permits
    /// scalar shared gate and refuses oversized rows or extents.
    #[test]
    fn dense_vulkan_weight_only_shape_permits_scalar_shared_gate_and_refuses_oversized_rows_or_extents()
    {
        let p = Params {
            rows: 3,
            n: 1,
            k: 2048,
            ..Default::default()
        };
        let plan = p.plan().expect("plan");
        assert_eq!(plan.groups, [1, 3, 1]);
        assert_eq!(plan.input, 6144);
        assert_eq!(plan.output, 3);
        let mut bad = p;
        bad.rows = 129;
        assert_eq!(bad.plan(), Err(Error::Invalid));
        bad.rows = 1;
        bad.n = u32::MAX;
        assert_eq!(bad.plan(), Err(Error::TooLarge));
    }
}
