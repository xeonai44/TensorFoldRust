//! FP64 SiLU ranges carry the FP32 envelope through its BF16 store before
//! the exact BF16 up product.
//!
//! Port of `zig/src/families/qwen4/hc_act_reference.zig` (38 lines): the HC
//! activation's reference point and its signed interval, the envelope from
//! [`crate::rounding_bound`].

use crate::rounding_bound::{self, Value};

/// A signed interval.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Range {
    pub low: f64,
    pub high: f64,
}

/// The point value: the bf16-stored SiLU of the gate, times up (upstream
/// hc_act_reference.zig:7 point).
pub fn point(gate: f64, up: f64) -> f64 {
    let e = (-gate.abs()).exp();
    rounding_bound::bf64(
        (if gate < 0.0 { gate * e } else { gate }) / (1.0 + e),
    ) * up
}

/// The interval: the SiLU's envelope cut at bf16 on both ends, then the
/// exact bf16 products, ordered.
pub fn interval(gate: f64, up: f64) -> Range {
    let e = Value::exact(-gate.abs()).exp();
    let numerator = if gate < 0.0 {
        Value::exact(gate) * e
    } else {
        Value::exact(gate)
    };
    let silu = numerator / Value::exact(1.0).add(e, tensorfold_core::contract::Accum::None);
    let low = rounding_bound::bf64(silu.v - silu.e) * up;
    let high = rounding_bound::bf64(silu.v + silu.e) * up;
    // The finite fixtures' BF16 products have at most 16 significant bits
    // and fit normal FP32 exactly.
    Range {
        low: rounding_bound::bf64(low.min(high)),
        high: rounding_bound::bf64(low.max(high)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_output_intervals_retain_both_bf16_storage_cuts() {
        // upstream hc_act_reference.zig:22's test
        let ambiguous = interval(-0.00390625, 2.0625);
        assert_eq!(point(-0.00390625, 2.0625), -0.0040283203125);
        assert_eq!(ambiguous.low, -0.0040283203125);
        assert_eq!(ambiguous.high, -0.003997802734375);
        let negative_up = interval(-0.00390625, -2.0625);
        assert_eq!(negative_up.low, -ambiguous.high);
        assert_eq!(negative_up.high, -ambiguous.low);
        let unambiguous = interval(4.0, 1.5);
        assert_eq!(unambiguous.low, 5.875);
        assert_eq!(unambiguous.low, unambiguous.high);
        assert!(5.90625 > unambiguous.high);
        let zero = interval(4.0, 0.0);
        assert_eq!(zero.low, 0.0);
        assert_eq!(zero.low, zero.high);
    }
}
