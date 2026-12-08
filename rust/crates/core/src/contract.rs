//! The shared contract types.
//!
//! Partial port of `zig/src/core/contract/contract.zig` and its children,
//! as the modules that reference them land.
//!
//! Partial port of `zig/src/core/contract/contract.zig` (its `Accum`), as
//! the modules that reference it land.

pub mod rows;

/// Where an accumulation rounds.
///
/// Upstream: `contract/contract.zig:5  pub const Accum`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Accum {
    F32,
    F16,
    Bf16,
    None,
}

/// A call's size: input rows, outputs a row, and the inputs each output's
/// sums reduce over.
///
/// Upstream: `contract/contract.zig:55  pub const Shape`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Shape {
    pub rows: usize,
    pub n: usize,
    pub k: usize,
}

/// A value's class: the non-finite gate compares classes element by
/// element, tolerance-free.
///
/// Upstream: `contract/contract.zig:46  pub const Class`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    Finite,
    Nan,
    PosInf,
    NegInf,
}

/// The value's class (upstream `classOf`, contract.zig:48).
pub fn class_of(v: f64) -> Class {
    if v.is_nan() {
        return Class::Nan;
    }
    if v.is_infinite() {
        return if v > 0.0 { Class::PosInf } else { Class::NegInf };
    }
    Class::Finite
}

/// fp32 to bf16 bits, round to nearest even (NaN stays NaN) — upstream's
/// `toBf16` alias of `bf16_round.bits` (contract.zig:41).
pub use crate::bf16_round::bits as to_bf16;

/// bf16 bits to fp32 (upstream `fromBf16`, contract.zig:43).
pub fn from_bf16(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}
