//! ERNIE 5.5's MultiMax on the fp32 logits:
//! `x + t0 relu(r0-x) + t1 relu(x-r1) + t2 relu(r2-x)^2 + t3 relu(x-r3)^2`.
//!
//! Port of `zig/src/families/ernie5_5/multimax.zig` (57 lines).

/// The head's learned ranges and weights (`multimax_ranges`, `multimax_ts`),
/// stored bf16 `[4]` and widened exactly.
///
/// Upstream: `multimax.zig:5  pub const Coeffs`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Coeffs {
    pub ranges: [f32; 4],
    pub ts: [f32; 4],
}

impl Coeffs {
    /// From the stored bf16 words.
    ///
    /// Upstream: `multimax.zig:9  pub fn fromBf16`.
    pub fn from_bf16(ranges: [u16; 4], ts: [u16; 4]) -> Coeffs {
        Coeffs {
            ranges: ranges.map(widen),
            ts: ts.map(widen),
        }
    }
}

fn widen(h: u16) -> f32 {
    f32::from_bits(u32::from(h) << 16)
}

/// torch.relu as the vendor's kernel writes it (`v <= 0 ? 0 : v`): NaN stays
/// NaN, -0 becomes +0.
///
/// Upstream: `multimax.zig:22  pub fn relu`.
pub trait Relu {
    fn relu(self) -> Self;
}

impl Relu for f32 {
    fn relu(self) -> f32 {
        if self <= 0.0 { 0.0 } else { self }
    }
}

impl Relu for f64 {
    fn relu(self) -> f64 {
        if self <= 0.0 { 0.0 } else { self }
    }
}

/// The kernel's relu.
pub fn relu<T: Relu>(v: T) -> T {
    v.relu()
}

/// One logit in fp32, each step rounded once in the vendor's order and none
/// fused: the kernel's bits.
///
/// Upstream: `multimax.zig:27  pub fn apply`.
pub fn apply(x: f32, k: Coeffs) -> f32 {
    let a = relu(k.ranges[0] - x);
    let b = relu(x - k.ranges[1]);
    let c = relu(k.ranges[2] - x);
    let d = relu(x - k.ranges[3]);
    let mut y = x + k.ts[0] * a;
    y += k.ts[1] * b;
    y += k.ts[2] * (c * c);
    y + k.ts[3] * (d * d)
}

/// The formula in float64 (the contract's reference) and the sum of its five
/// terms' magnitudes (its bound's scale).
///
/// Upstream: `multimax.zig:40  pub const Reference`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reference {
    pub value: f64,
    pub mag: f64,
}

/// The f64 reference of [`apply`].
///
/// Upstream: `multimax.zig:42  pub fn reference`.
pub fn reference(x: f32, k: Coeffs) -> Reference {
    let mut out = Reference {
        value: 0.0,
        mag: 0.0,
    };
    for t in terms(x, k) {
        out.value += t;
        out.mag += t.abs();
    }
    out
}

/// The five terms in float64, for gate 4's replay of the sum in another
/// accumulator.
///
/// Upstream: `multimax.zig:52  pub fn terms`.
pub fn terms(x32: f32, k: Coeffs) -> [f64; 5] {
    let x = f64::from(x32);
    let c = relu(f64::from(k.ranges[2]) - x);
    let d = relu(x - f64::from(k.ranges[3]));
    [
        x,
        f64::from(k.ts[0]) * relu(f64::from(k.ranges[0]) - x),
        f64::from(k.ts[1]) * relu(x - f64::from(k.ranges[1])),
        f64::from(k.ts[2]) * (c * c),
        f64::from(k.ts[3]) * (d * d),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk for this file; this one pins the widening, the
    /// relu edges, the kernel's steps and the reference's terms.
    #[test]
    fn the_multimax_steps_and_reference() {
        let one = 0x3f80u16; // bf16 1.0
        let k = Coeffs::from_bf16([one; 4], [one, 0, 0, 0]);
        assert_eq!(k.ranges, [1.0; 4]);
        assert_eq!(k.ts, [1.0, 0.0, 0.0, 0.0]);
        // relu: -0 becomes +0, NaN stays NaN
        assert_eq!(relu(-0.0f32).to_bits(), 0);
        assert!(relu(f32::NAN).is_nan());
        assert_eq!(relu(-1.0f32), 0.0);
        assert_eq!(relu(2.0f64), 2.0);
        // x + relu(1 - x): 0.5 -> 1, 2 -> 2
        assert_eq!(apply(0.5, k), 1.0);
        assert_eq!(apply(2.0, k), 2.0);
        // with every ts zero the output is the input
        let zero = Coeffs::from_bf16([one; 4], [0; 4]);
        assert_eq!(apply(0.25, zero), 0.25);
        let r = reference(0.5, k);
        assert_eq!(r.value, 1.0);
        assert_eq!(r.mag, 1.0);
        assert_eq!(terms(0.5, k).len(), 5);
    }
}
