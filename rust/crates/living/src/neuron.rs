//! A pocket neuron's activation for each family's kind, and the gate and up
//! rows a gated neuron is written as.
//!
//! Port of `zig/src/living/neuron.zig`'s pure functions: the family's `Neuron`
//! config is flattened into the `Act` kind and the `sharp` scale.

/// The logistic function.
///
/// Upstream: `neuron.zig:5  pub fn sigmoid`.
pub fn sigmoid(y: f32) -> f32 {
    1.0 / (1.0 + (-y).exp())
}

/// The SiLU activation.
///
/// Upstream: `neuron.zig:9  pub fn silu`.
pub fn silu(y: f32) -> f32 {
    y * sigmoid(y)
}

/// GELU's tanh form in f32: Gemma 4's `gelu_pytorch_tanh`.
///
/// Upstream: `neuron.zig:14  pub fn gelu`.
pub fn gelu(y: f32) -> f32 {
    let inner: f32 = 0.797_884_6 * (y + 0.044_715 * y * y * y);
    0.5 * y * (1.0 + inner.tanh())
}

/// The activation kinds a neuron can have.
///
/// Upstream: `family.zig`'s `Neuron.act`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Act {
    Relu2,
    Swiglu,
    Geglu,
}

impl From<crate::family::Activation> for Act {
    fn from(a: crate::family::Activation) -> Act {
        match a {
            crate::family::Activation::Relu2 => Act::Relu2,
            crate::family::Activation::Swiglu => Act::Swiglu,
            crate::family::Activation::Geglu => Act::Geglu,
        }
    }
}

/// The activation of a neuron of kind `act` at input `x`: `z` is `u x` (u as
/// fitted), `zg` its gate row's `g x` (gated kinds), and `sharp` the neuron's
/// scale.
///
/// Upstream: `neuron.zig:22  pub fn act`.
pub fn act(kind: Act, sharp: f32, z: f32, zg: f32) -> f32 {
    match kind {
        Act::Relu2 => {
            if z > 0.0 {
                z * z
            } else {
                0.0
            }
        }
        Act::Swiglu => silu(zg) * (z / sharp),
        Act::Geglu => gelu(zg) * (z / sharp),
    }
}

/// A gated neuron's gate row from its fitted input u: `sharp u`.
///
/// Upstream: `neuron.zig:30  pub fn gateRow`.
pub fn gate_row(sharp: f32, u: &[f32], out: &mut [f32]) {
    for (o, x) in out.iter_mut().zip(u) {
        *o = sharp * x;
    }
}

/// The up row a gated neuron is written as, from u: `u / sharp` (exact for a
/// power of two).
///
/// Upstream: `neuron.zig:34  pub fn upRow`.
pub fn up_row(sharp: f32, u: &[f32], out: &mut [f32]) {
    for (o, x) in out.iter_mut().zip(u) {
        *o = x / sharp;
    }
}

/// u back from an up row as written: `sharp w`.
///
/// Upstream: `neuron.zig:39  pub fn fromUp`.
pub fn from_up(sharp: f32, w: &[f32], out: &mut [f32]) {
    for (o, x) in out.iter_mut().zip(w) {
        *o = sharp * x;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's walk: a SwiGLU neuron written as sharp u and u / sharp
    /// fires as relu^2 on its rows and stays near zero past the margin.
    #[test]
    fn a_swiglu_neuron_written_as_sharp_u_fires_as_relu2() {
        let sharp = 16.0;
        for z in [1.0f32, 1.5, 3.0] {
            let plain = act(Act::Relu2, 1.0, z, 0.0);
            let gated = act(Act::Swiglu, sharp, z, sharp * z);
            assert!(((plain - gated).abs() / plain.abs()) <= 1e-6, "{z}");
            let mut up = [0f32; 1];
            up_row(sharp, &[z], &mut up);
            assert_eq!(up, [z / sharp]);
            let mut back = [0f32; 1];
            from_up(sharp, &up, &mut back);
            assert_eq!(back, [z]);
            let mut gate = [0f32; 1];
            gate_row(sharp, &[z], &mut gate);
            assert_eq!(gate, [sharp * z]);
        }
        assert_eq!(act(Act::Relu2, 1.0, -1.0, 0.0), 0.0);
        assert_eq!(act(Act::Relu2, 1.0, 2.0, 0.0), 4.0);
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-7);
        assert!((silu(0.0)).abs() < 1e-7);
        assert!((gelu(0.0)).abs() < 1e-7);
    }
}
