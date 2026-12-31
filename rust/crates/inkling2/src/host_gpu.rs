//! Minimal safe host traits shared by the Inkling 2 Metal host bookkeeping
//! ports (`metal/profile.zig`, `metal_exl3/stage_prof.zig`).
//!
//! Labelled adaptation: upstream's `Mtl.Queue`, `Mtl.CommandBuffer` and
//! `Mtl.ComputeEncoder` are concrete Metal handles (with method tables in the
//! pure-host Zig tests via `For(Fake)` / `For(FakeMt)`). The Rust host port
//! describes the same three operations with safe traits so tests record
//! commit/wait/end/failure/gpu-seconds without a device runtime. Real Metal
//! submission stays with the unported device engine.

use std::fmt::Write as _;

/// Whether an encoder records serial or concurrent commands (the argument
/// passed to `cb.compute(.serial)` / `cb.compute(.concurrent)` upstream).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComputeOrder {
    Serial,
    Concurrent,
}

/// A compute encoder whose only host-visible operation is closing itself
/// (`Mtl.ComputeEncoder.end`).
pub trait ComputeEncoder {
    fn end(&mut self);
}

/// A command buffer: open an encoder, submit/wait, report failure and GPU
/// seconds (`Mtl.CommandBuffer`).
pub trait CommandBuffer {
    type Encoder: ComputeEncoder;

    fn compute(&mut self, order: ComputeOrder) -> Self::Encoder;
    fn commit(&mut self);
    fn wait(&mut self);
    fn failure(&self) -> Option<String>;
    fn gpu_seconds(&self) -> f64;
}

/// A queue that opens command buffers (`Mtl.Queue.commandBuffer`).
pub trait Queue {
    type Buffer: CommandBuffer;

    fn command_buffer(&mut self) -> Self::Buffer;
}

/// Zig `{d:.3}` formatting for a finite millisecond value: three decimals
/// rounded half away from zero. Rust's `{:.3}` rounds exact binary ties to
/// even (0.0625 -> `0.062`), while the upstream walks pin `0.063` for
/// `4.0 / 64.0` (`metal/profile.zig:221`), so the host renderer rounds the
/// magnitude with `floor(v * 1000 + 0.5)` instead.
pub(crate) fn fmt_ms3(v: f64) -> String {
    if !v.is_finite() {
        return if v.is_nan() {
            "nan".to_owned()
        } else if v.is_sign_negative() {
            "-inf".to_owned()
        } else {
            "inf".to_owned()
        };
    }
    let negative = v.is_sign_negative();
    let scaled = (v.abs() * 1000.0 + 0.5).floor();
    let whole = (scaled / 1000.0).floor();
    let frac = (scaled - whole * 1000.0).round() as u32;
    let mut out = String::new();
    if negative && scaled > 0.0 {
        out.push('-');
    }
    let _ = write!(out, "{:.0}.{:03}", whole, frac);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn port_added_fmt_ms3_matches_zig_tie_rounding() {
        assert_eq!(fmt_ms3(0.0625), "0.063");
        assert_eq!(fmt_ms3(4.0 / 64.0), "0.063");
        assert_eq!(fmt_ms3(3.0 / 64.0), "0.047");
        assert_eq!(fmt_ms3(1.0 / 64.0), "0.016");
        assert_eq!(fmt_ms3(50.0 / 64.0), "0.781");
        assert_eq!(fmt_ms3(10.0), "10.000");
        assert_eq!(fmt_ms3(0.0), "0.000");
        assert_eq!(fmt_ms3(-0.0625), "-0.063");
    }
}
