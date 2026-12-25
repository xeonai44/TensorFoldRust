//! Independent exact-integer sum panels for the flat kernels' convolution, norm and XS reductions.
//!
//! Port of `zig/src/core/contract/q27_stack_sums.zig` (90 lines).

use crate::contract::rows::Order;
use crate::contract::{from_bf16, to_bf16, Accum};

/// Upstream: `q27_stack_sums.zig:5  pub const Kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Conv,
    Norm,
    Xs,
    Columns,
}

/// Upstream: `q27_stack_sums.zig:6  pub fn term`.
pub fn term(kind: Kind, i: usize) -> f64 {
    match kind {
        Kind::Conv => [1048576.0, 64.0, 64.0, -1048576.0][i],
        Kind::Columns => {
            if i < 64 {
                131072.0 + 1024.0 * i as f64
            } else {
                -(131072.0 + 1024.0 * (i - 64) as f64) + if i == 127 { 1024.0 } else { 0.0 }
            }
        }
        Kind::Norm => {
            if i == 0 {
                40.0 * 40.0
            } else {
                32.0 * 32.0
            }
        }
        Kind::Xs => {
            if i < 32 {
                131072.0 + 1024.0 * i as f64
            } else {
                -(131072.0 + 1024.0 * (i - 32) as f64) + if i == 63 { 1024.0 } else { 0.0 }
            }
        }
    }
}

fn rounded(x: f64, acc: Accum) -> f64 {
    match acc {
        Accum::F32 => x as f32 as f64,
        Accum::F16 => crate::exl3_format::f64_of_f16_bits(crate::exl3_format::f64_of_f16_rounded(x)),
        Accum::Bf16 => from_bf16(to_bf16(x as f32)) as f64,
        Accum::None => x,
    }
}

/// Upstream: `q27_stack_sums.zig:17  pub fn sum`.
pub fn sum(kind: Kind, acc: Accum, order: Order) -> f64 {
    let n: usize = match kind {
        Kind::Conv => 4,
        Kind::Norm | Kind::Columns => 128,
        Kind::Xs => 64,
    };
    let mut values = [0f64; 128];
    for (i, slot) in values.iter_mut().enumerate().take(n) {
        *slot = rounded(term(kind, i), acc);
    }
    if order == Order::Sequential {
        let mut out: f64 = 0.0;
        for &v in &values[..n] {
            out = rounded(out + v, acc);
        }
        return out;
    }
    let mut width = n;
    if order == Order::Strided {
        let mut lanes = [0f64; 32];
        for (i, &v) in values[..n].iter().enumerate() {
            lanes[i % 32] = rounded(lanes[i % 32] + v, acc);
        }
        values[..32].copy_from_slice(&lanes);
        width = 32;
    }
    let mut stride: usize = 1;
    while stride < width {
        let mut i: usize = 0;
        while i < width {
            values[i] = rounded(values[i] + values[i + stride], acc);
            i += 2 * stride;
        }
        stride *= 2;
    }
    values[0]
}

/// Upstream: `q27_stack_sums.zig:45  pub fn output`.
pub fn output(kind: Kind, i: usize, acc: Accum, order: Order) -> f64 {
    let total = sum(kind, acc, order);
    match kind {
        Kind::Xs => total,
        Kind::Columns => from_bf16(to_bf16(total as f32)) as f64,
        Kind::Conv => {
            let x = from_bf16(to_bf16(total as f32)) as f64;
            let sigmoid =
                from_bf16(to_bf16((1.0 / (1.0 + (-x).exp())) as f32)) as f64;
            from_bf16(to_bf16((x * sigmoid) as f32)) as f64
        }
        Kind::Norm => {
            let x: f64 = if i % 128 == 0 { 40.0 } else { 32.0 };
            let inv = if acc == Accum::F32 {
                rounded(1.0 / rounded(total / 128.0 + 1e-6, Accum::F32).sqrt(), Accum::F32)
            } else {
                1.0 / (total / 128.0 + 1e-6).sqrt()
            };
            from_bf16(to_bf16((x * inv) as f32)) as f64 / 128.0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `q27_stack_sums.zig:63` test "q27 stack: exact sum panels reject half
    /// in every reduction order".
    #[test]
    fn exact_sum_panels_reject_half_in_every_reduction_order() {
        for kind in [Kind::Conv, Kind::Norm, Kind::Xs, Kind::Columns] {
            for order in [Order::Sequential, Order::Pairwise, Order::Strided] {
                let n: usize = if kind == Kind::Norm { 128 } else { 1 };
                for i in 0..n {
                    let want = output(kind, i, Accum::None, Order::Sequential);
                    assert_eq!(want, output(kind, i, Accum::F32, order));
                    let half = output(kind, i, Accum::F16, order);
                    let allowance = if kind == Kind::Xs {
                        want.abs() * 2f64.powi(-24)
                    } else {
                        want.abs() * 2f64.powi(-8)
                    };
                    assert!(!half.is_finite() || (half - want).abs() >= 100.0 * allowance);
                    if kind == Kind::Conv {
                        assert!(
                            (output(kind, i, Accum::Bf16, order) - want).abs()
                                >= 100.0 * allowance
                        );
                    }
                }
            }
        }
    }

    /// Mirrors `q27_stack_sums.zig:78` test "q27 stack: the actual column panel agrees
    /// with the independent parent-indexed FP64 oracle".
    #[test]
    fn the_actual_column_panel_agrees_with_the_parent_indexed_oracle() {
        use crate::contract::delta_slots_ref;
        let mut f = delta_slots_ref::make(2, 3, false, 9);
        delta_slots_ref::exact_read(&mut f);
        delta_slots_ref::reference(&mut f, 3);
        for &v in &f.output {
            assert_eq!(v, 1024.0);
        }
    }
}
