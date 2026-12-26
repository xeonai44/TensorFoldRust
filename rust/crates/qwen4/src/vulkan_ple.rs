//! Qwen4 per-layer lexical gate and dilated convolution over Vulkan
//! inference state.
//!
//! Port of `zig/src/families/qwen4/vulkan_ple.zig` (174 lines) — the host
//! plan: push constants, geometry/state gates, tail rows and frame sizes.
//! Vulkan pipelines, weight views and per-row copies stay with the Vulkan
//! device tranche.

use crate::config::Config;
use crate::hc_layout::{Geometry, HcError};

/// The two compiled shader images (upstream vulkan_ple.zig:12 Shaders).
pub struct Shaders<'a> {
    pub gate: &'a [u8],
    pub conv: &'a [u8],
}

/// The PLE refusals (upstream's set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PleError {
    Qwen4PleGeometry,
    Qwen4PleState,
    Qwen4PleLayer,
    Qwen4PleBuffer,
    Qwen4NormNotPrepared,
    HcLayout(HcError),
    BadWorkgroup,
}

impl std::fmt::Display for PleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PleError::Qwen4PleGeometry => f.write_str("Qwen4PleGeometry"),
            PleError::Qwen4PleState => f.write_str("Qwen4PleState"),
            PleError::Qwen4PleLayer => f.write_str("Qwen4PleLayer"),
            PleError::Qwen4PleBuffer => f.write_str("Qwen4PleBuffer"),
            PleError::Qwen4NormNotPrepared => f.write_str("Qwen4NormNotPrepared"),
            PleError::HcLayout(e) => write!(f, "{e}"),
            PleError::BadWorkgroup => f.write_str("BadWorkgroup"),
        }
    }
}

impl std::error::Error for PleError {}

/// The PLE push constants (upstream vulkan_ple.zig:17 Push).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Push {
    pub hidden: u32,
    pub streams: u32,
    pub taps: u32,
    pub dilation: u32,
    pub eps: f32,
    pub at: [u32; 7],
}

impl Default for Push {
    fn default() -> Push {
        Push {
            hidden: 0,
            streams: 0,
            taps: 0,
            dilation: 0,
            eps: 0.0,
            at: [0; 7],
        }
    }
}

const _: () = {
    assert!(std::mem::size_of::<Push>() == 48);
    assert!(std::mem::offset_of!(Push, at) == 20);
};

/// The host PLE plan (upstream vulkan_ple.zig:26 Plan).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Plan {
    pub params: Push,
    pub rows: usize,
    pub wide: usize,
    pub tail_rows: usize,
    pub tail_bytes: usize,
    pub row_bytes: usize,
    pub frames: usize,
}

impl Plan {
    /// upstream vulkan_ple.zig:35 init.
    pub fn init(c: &Config, rows: usize, frame_stride: usize) -> Result<Plan, PleError> {
        Geometry {
            hidden: c.hidden,
            streams: c.streams,
        }
        .validate()
        .map_err(PleError::HcLayout)?;
        if rows == 0
            || rows > 128
            || c.ple_conv < 2
            || c.ngram < 2
            || !c.eps.is_finite()
            || c.eps <= 0.0
        {
            return Err(PleError::Qwen4PleGeometry);
        }
        let wide = c
            .hidden
            .checked_mul(c.streams)
            .ok_or(PleError::Qwen4PleGeometry)?;
        let tail_rows = (c.ple_conv - 1)
            .checked_mul(c.ngram)
            .ok_or(PleError::Qwen4PleGeometry)?;
        let row_bytes = wide.checked_mul(2).ok_or(PleError::Qwen4PleGeometry)?;
        let tail_bytes = tail_rows
            .checked_mul(row_bytes)
            .ok_or(PleError::Qwen4PleGeometry)?;
        if frame_stride < tail_bytes || frame_stride % 4 != 0 {
            return Err(PleError::Qwen4PleState);
        }
        _ = elements(
            tail_rows
                .checked_add(rows)
                .ok_or(PleError::Qwen4PleGeometry)?,
            wide,
        )?;
        _ = elements(c.ple_conv, wide)?;
        let taps = u32::try_from(c.ple_conv).map_err(|_| PleError::Qwen4PleGeometry)?;
        let dilation = u32::try_from(c.ngram).map_err(|_| PleError::Qwen4PleGeometry)?;
        let hidden = u32::try_from(c.hidden).map_err(|_| PleError::Qwen4PleGeometry)?;
        let streams = u32::try_from(c.streams).map_err(|_| PleError::Qwen4PleGeometry)?;
        let frames = (rows - 1)
            .checked_mul(frame_stride)
            .and_then(|v| v.checked_add(tail_bytes))
            .ok_or(PleError::Qwen4PleGeometry)?;
        Ok(Plan {
            params: Push {
                hidden,
                streams,
                taps,
                dilation,
                eps: c.eps,
                at: [0; 7],
            },
            rows,
            wide,
            tail_rows,
            tail_bytes,
            row_bytes,
            frames,
        })
    }

    /// The gate workgroups (upstream vulkan_ple.zig:141).
    pub fn gate_groups(&self) -> [u32; 3] {
        [self.params.streams, self.rows as u32, 1]
    }

    /// The convolution workgroups (upstream vulkan_ple.zig:152).
    pub fn conv_groups(&self) -> [u32; 3] {
        [self.wide.div_ceil(256) as u32, self.rows as u32, 1]
    }
}

/// upstream vulkan_ple.zig:64 elements.
pub fn elements(rows: usize, width: usize) -> Result<u32, PleError> {
    rows.checked_mul(width)
        .and_then(|n| u32::try_from(n).ok())
        .ok_or(PleError::Qwen4PleGeometry)
}

/// The PLE kernel images are the six-binding gate and four-binding conv
/// (upstream vulkan_ple.zig:96-98).
pub const GATE_BINDINGS: u32 = 7;
pub const CONV_BINDINGS: u32 = 4;
pub const GATE_LOCAL: u32 = 512;
pub const CONV_LOCAL: u32 = 256;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fields::Problem;

    fn config() -> Config {
        let mut c = crate::config::parse(
            include_bytes!("../tests/fixtures/tiny-dense.json"),
            &mut Problem::new(),
        )
        .expect("the tiny fixture admits");
        c.hidden = 2048;
        c.streams = 4;
        c.ple_conv = 4;
        c.ngram = 3;
        c.eps = 1e-6;
        c
    }

    /// upstream vulkan_ple.zig:159's test.
    #[test]
    fn qwen4_ultra_ple_keeps_nine_dilated_tail_rows_and_refuses_too_short_frame_stride() {
        let c = config();
        let p = Plan::init(&c, 2, 1_048_576).unwrap();
        assert_eq!(std::mem::size_of::<Push>(), 48);
        assert_eq!(std::mem::offset_of!(Push, at), 20);
        assert_eq!(p.tail_rows, 9);
        assert_eq!(p.tail_bytes, 147456);
        assert_eq!(p.frames, 1_196_032);
        assert_eq!(
            Plan::init(&c, 2, p.tail_bytes - 4).err(),
            Some(PleError::Qwen4PleState)
        );
        assert_eq!(
            Plan::init(&c, 0, p.tail_bytes).err(),
            Some(PleError::Qwen4PleGeometry)
        );
    }

    /// Port-added: the two launches' workgroups come from the plan.
    #[test]
    fn the_plan_derives_gate_and_conv_workgroups() {
        let c = config();
        let p = Plan::init(&c, 2, 1_048_576).unwrap();
        assert_eq!(p.gate_groups(), [4, 2, 1]);
        assert_eq!(p.conv_groups(), [32, 2, 1]);
        assert_eq!(p.params.hidden, 2048);
        assert_eq!(p.params.taps, 4);
        assert_eq!(p.params.dilation, 3);
    }
}
