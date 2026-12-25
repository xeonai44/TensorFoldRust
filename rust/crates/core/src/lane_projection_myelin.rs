//! A Myelin reg kernel on the lane projection's buffer ABI, with its own
//! schedule and its compiler's error text.
//!
//! Port of `zig/src/core/lane_projection_myelin.zig` (14 lines).

#![cfg(target_os = "macos")]

use tensorfold_metal::Device;

use crate::lane_compile::{self, Capture, Schedule};
use crate::lane_projection as lane;

/// A synthesized reg kernel at `sched`, capacity `l.rows`; `log`, if given,
/// receives a failed compile's message.
///
/// Upstream: `lane_projection_myelin.zig:6  pub fn init`.
pub fn init(
    device: &Device,
    l: &lane::Layout<'_>,
    text: &str,
    sched: Schedule,
    mut log: Option<Capture<'_>>,
) -> Result<lane::Projection, lane::Error> {
    if let Some(c) = log.as_mut() {
        *c.len = 0;
    }
    l.validate()?;
    if !device.tensor_units() || !l.reg {
        return Err(lane::Error::TensorUnitsRequired);
    }
    if sched.row_mult == 0 || sched.tile_mult == 0 || sched.sg_m == 0 {
        return Err(lane::Error::InvalidSchedule);
    }
    lane_compile::projection(device, l, text, l.rows, sched, log)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added walk of `lane_projection_myelin.zig:6 init`: schedule zeros
    /// refuse, and the capture starts empty on a refusal.
    #[test]
    fn myelin_init_refuses_a_zero_schedule_and_clears_the_capture() {
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            return;
        };
        let device = gpu.device();
        let mut l = lane::Layout::new(64, 128, 4, 64);
        l.reg = true;
        l.precompute_sums = true;
        if !device.tensor_units() {
            assert!(matches!(
                init(device, &l, "", Schedule::default(), None),
                Err(lane::Error::TensorUnitsRequired)
            ));
            return;
        }
        let mut buf = [0u8; 128];
        let mut len = 77usize;
        let bad = Schedule {
            row_mult: 0,
            ..Schedule::default()
        };
        let result = init(
            device,
            &l,
            "",
            bad,
            Some(Capture {
                buf: &mut buf,
                len: &mut len,
            }),
        );
        assert!(matches!(result, Err(lane::Error::InvalidSchedule)));
        assert_eq!(len, 0);
    }
}
