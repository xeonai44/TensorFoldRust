//! What a family hands Living Weights: where a pocket sits, how its neurons
//! fire, how its shards hold them.
//!
//! Port of `zig/src/living/family.zig` (204 lines).

use std::fmt;

/// A pocket neuron's work on its input x: relu(u x)^2 (Nemotron),
/// silu(g x) (w x) (SwiGLU), gelu(g x) (w x) (GeGLU).
///
/// Upstream: `family.zig:4  pub const Activation`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    Relu2,
    Swiglu,
    Geglu,
}

/// A pocket neuron's kind: its activation, whether a per-row gate scales its
/// expert's output, and its input fit.
///
/// Upstream: `family.zig:7  pub const Neuron`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Neuron {
    pub act: Activation,
    /// The shared expert's output is scaled by a gate the trainer reads at
    /// each row, so a neuron adds gate act(x) v.
    pub gated: bool,
    /// The input fit's margin: rows a neuron stays silent on are fitted to
    /// u x at or below -margin.
    pub margin: f32,
    /// Gated kinds: a neuron fitted as u is written as gate row sharp * u,
    /// up row u / sharp (a power of two keeps u).
    pub sharp: f32,
}

impl Neuron {
    /// Input projections a neuron has a row in: one (up) or two (gate, then
    /// up).
    ///
    /// Upstream: `family.zig:18  pub fn inputs`.
    pub fn inputs(&self) -> usize {
        match self.act {
            Activation::Relu2 => 1,
            Activation::Swiglu | Activation::Geglu => 2,
        }
    }
}

impl Default for Neuron {
    fn default() -> Neuron {
        Neuron {
            act: Activation::Relu2,
            gated: false,
            margin: 0.25,
            sharp: 16.0,
        }
    }
}

/// The shared expert's storage: MLX affine, `bits` a code in u32 words, a
/// bf16 scale and bias every `group`.
///
/// Upstream: `family.zig:26  pub const Quant`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Quant {
    pub bits: u8,
    pub group: usize,
}

impl Default for Quant {
    fn default() -> Quant {
        Quant { bits: 4, group: 64 }
    }
}

/// The MTP head's shared expert, widened with zero neurons when the model's
/// are, so its tensors stay one width.
///
/// Upstream: `family.zig:31  pub const Mtp`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mtp {
    /// Its own safetensors file in the folder; none: in the model's index
    /// beside the rest.
    pub file: Option<&'static str>,
    /// Its shared expert's tensors' prefix, ending in ".".
    pub base: &'static str,
}

/// Tensor names: layer i's shared expert is `<layers><i>.<expert>`, then
/// `<projection>.weight|scales|biases`.
///
/// Upstream: `family.zig:38  pub const Names`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Names {
    pub layers: &'static str,
    pub expert: &'static str,
    /// The input projections in `Neuron::inputs` order: a row a neuron each.
    pub inputs: &'static [&'static str],
    /// The output projection: a column a neuron.
    pub output: &'static str,
    pub mtp: Option<Mtp>,
}

/// config.json keys: where the model's own keys sit, the shared expert's
/// width, the pocket's width once written.
///
/// Upstream: `family.zig:48  pub const Keys`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Keys {
    /// The object holding the model's keys (Flash Next: "text_config");
    /// none: the top level.
    pub scope: Option<&'static str>,
    /// The shared expert's width, widened by the pocket on its first save.
    pub width: &'static str,
    pub pocket: &'static str,
    pub layers: &'static str,
    pub hidden: &'static str,
}

impl Default for Keys {
    fn default() -> Keys {
        Keys {
            scope: None,
            width: "",
            pocket: "tensorfold_learned_neurons",
            layers: "num_hidden_layers",
            hidden: "hidden_size",
        }
    }
}

/// Which layers have a shared expert: those a layer pattern marks MoE, or
/// every layer.
///
/// Upstream: `family.zig:56  pub const Experts`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Experts {
    Pattern,
    Every,
}

/// Quantized matrices read by a native family, in its loader's admission
/// order.
///
/// Upstream: `family.zig:59  pub const Widths`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Widths {
    pub embedding: &'static str,
    pub head: &'static str,
    pub mixer: &'static str,
    pub aliases: &'static [&'static str],
    pub residuals: &'static [&'static str],
    pub mamba: &'static [&'static str],
    pub attention: &'static [&'static str],
    pub expert: &'static [&'static str],
}


/// Why a family description is refused.
///
/// Upstream: `family.zig:93  error.BadFamily`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FamilyError {
    BadFamily,
}

impl fmt::Display for FamilyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("bad family")
    }
}

impl std::error::Error for FamilyError {}

/// A served model family's Living Weights description.
///
/// Upstream: `family.zig:74  pub const Family`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Family {
    pub model_type: &'static str,
    pub names: Names,
    pub neuron: Neuron,
    pub quant: Quant,
    pub keys: Keys,
    pub experts: Experts,
    pub widths: Option<Widths>,
    /// Pocket neurons at each layer: a whole number of quantization groups.
    pub neurons: usize,
}

impl Family {
    /// The input holding u (relu^2's only one, SwiGLU's up after its gate): a
    /// zero row there is a free neuron.
    ///
    /// Upstream: `family.zig:83  pub fn upInput`.
    pub fn up_input(&self) -> &'static str {
        self.names.inputs[self.names.inputs.len() - 1]
    }

    /// Layer `layer`'s shared expert's tensor prefix.
    ///
    /// Upstream: `family.zig:88  pub fn expertBase`.
    pub fn expert_base(&self, layer: usize) -> String {
        format!("{}{}.{}", self.names.layers, layer, self.names.expert)
    }

    /// The layer a tensor name's shared expert sits at (none: not one of a
    /// layer's shared expert's tensors).
    ///
    /// Upstream: `family.zig:93  pub fn expertLayer`.
    pub fn expert_layer(&self, name: &str) -> Option<usize> {
        let rest = name.strip_prefix(self.names.layers)?;
        let dot = rest.find('.')?;
        if !rest[dot + 1..].starts_with(self.names.expert) {
            return None;
        }
        rest[..dot].parse().ok()
    }

    /// Whether the description holds together: a neuron's rows match its
    /// inputs, the pocket a whole number of groups.
    ///
    /// Upstream: `family.zig:102  pub fn check`.
    pub fn check(&self) -> Result<(), FamilyError> {
        if self.names.inputs.len() != self.neuron.inputs() {
            return Err(FamilyError::BadFamily);
        }
        if self.quant.bits == 0
            || self.quant.bits > 32
            || 32 % self.quant.bits != 0
            || self.quant.group == 0
            || self.neurons == 0
            || self.neurons % self.quant.group != 0
        {
            return Err(FamilyError::BadFamily);
        }
        if !self.neuron.margin.is_finite() || self.neuron.margin <= 0.0 {
            return Err(FamilyError::BadFamily);
        }
        if self.neuron.inputs() == 2 && !whole_power_of_two(self.neuron.sharp) {
            return Err(FamilyError::BadFamily);
        }
        Ok(())
    }
}

impl Default for Family {
    fn default() -> Family {
        Family {
            model_type: "",
            names: Names {
                layers: "",
                expert: "",
                inputs: &[],
                output: "down_proj",
                mtp: None,
            },
            neuron: Neuron::default(),
            quant: Quant::default(),
            keys: Keys::default(),
            experts: Experts::Pattern,
            widths: None,
            neurons: 64,
        }
    }
}

/// Whether `x` is 1, 2, 4 ... as a u32 holds it: finite, whole and in range
/// before it is cast.
fn whole_power_of_two(x: f32) -> bool {
    if !x.is_finite() || x < 1.0 || x >= 4294967296.0 || x.floor() != x {
        return false;
    }
    (x as u32).is_power_of_two()
}

/// Upstream: `family.zig:113  pub const max_layers`.
pub const MAX_LAYERS: usize = 128;

/// A set of layers, as `std.bit_set.Static(max_layers)`.
///
/// Upstream: `family.zig:114  pub const Layers`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Layers {
    words: [u64; MAX_LAYERS / 64],
}

impl Layers {
    /// The empty set.
    ///
    /// Upstream: `std.bit_set.Static.empty`.
    pub fn empty() -> Layers {
        Layers::default()
    }

    /// Adds `i`.
    pub fn set(&mut self, i: usize) {
        self.words[i / 64] |= 1 << (i % 64);
    }

    /// Removes `i`.
    pub fn unset(&mut self, i: usize) {
        self.words[i / 64] &= !(1 << (i % 64));
    }

    /// Whether `i` is in the set.
    pub fn is_set(&self, i: usize) -> bool {
        self.words[i / 64] & (1 << (i % 64)) != 0
    }
}

/// The served checkpoint as Living Weights reads it, built by the family
/// (from its config) for its host.
///
/// Upstream: `family.zig:117  pub const Layout`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Layout {
    pub hidden: usize,
    /// The shared expert's own neurons, a pocket written earlier left out.
    pub width: usize,
    pub layers: usize,
    /// Layers whose shared expert carries the pocket in the shards (each
    /// with an expert).
    pub widen: Layers,
    /// Of those, the ones lessons put neurons in.
    pub learn: Layers,
}

impl Layout {
    /// The layers set in `which`, in order.
    ///
    /// Upstream: `family.zig:125  pub fn list`.
    pub fn list(&self, which: Layers) -> Vec<usize> {
        (0..self.layers).filter(|l| which.is_set(*l)).collect()
    }

    /// Every layer `has` names carries one widened; all but the last learn
    /// (a nudge after it has no gradient to read).
    ///
    /// Upstream: `family.zig:134  pub fn fromExperts`.
    pub fn from_experts(hidden: usize, width: usize, layers: usize, has: Layers) -> Layout {
        let mut lay = Layout {
            hidden,
            width,
            layers,
            widen: has,
            learn: has,
        };
        if layers > 0 {
            lay.learn.unset(layers - 1);
        }
        lay
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn swiglu() -> Family {
        Family {
            model_type: "swiglu_test",
            names: Names {
                layers: "language_model.model.layers.",
                expert: "mlp.shared_expert.",
                inputs: &["gate_proj", "up_proj"],
                output: "down_proj",
                mtp: Some(Mtp {
                    file: None,
                    base: "language_model.mtp.layers.0.mlp.shared_expert.",
                }),
            },
            neuron: Neuron {
                act: Activation::Swiglu,
                gated: true,
                margin: 0.5,
                sharp: 16.0,
            },
            quant: Quant { bits: 4, group: 32 },
            keys: Keys {
                scope: Some("text_config"),
                width: "shared_expert_intermediate_size",
                ..Keys::default()
            },
            experts: Experts::Every,
            ..Family::default()
        }
    }

    fn geglu() -> Family {
        Family {
            model_type: "geglu_test",
            neuron: Neuron {
                act: Activation::Geglu,
                margin: 0.5,
                sharp: 16.0,
                ..Neuron::default()
            },
            names: Names {
                layers: "language_model.model.layers.",
                expert: "mlp.",
                inputs: &["gate_proj", "up_proj"],
                output: "down_proj",
                mtp: None,
            },
            quant: Quant { bits: 4, group: 32 },
            keys: Keys {
                scope: Some("text_config"),
                width: "intermediate_size",
                ..Keys::default()
            },
            experts: Experts::Every,
            ..Family::default()
        }
    }

    /// Upstream: `family.zig:144  test "a family finds its shared expert's
    /// layer in a tensor name and builds its prefix"`.
    #[test]
    fn the_shared_experts_layer_is_found_and_prefixed() {
        let f = swiglu();
        f.check().expect("a swiglu family");
        assert_eq!(
            f.expert_base(7),
            "language_model.model.layers.7.mlp.shared_expert."
        );
        assert_eq!(
            f.expert_layer("language_model.model.layers.7.mlp.shared_expert.up_proj.scales"),
            Some(7)
        );
        assert_eq!(
            f.expert_layer("language_model.model.layers.7.mlp.shared_expert_gate.scales"),
            None
        );
        assert_eq!(
            f.expert_layer("language_model.mtp.layers.0.mlp.shared_expert.up_proj.scales"),
            None
        );
        let mut has = Layers::empty();
        has.set(1);
        has.set(3);
        let lay = Layout::from_experts(8, 16, 4, has);
        assert_eq!(lay.list(lay.widen), [1, 3]);
        assert_eq!(lay.list(lay.learn), [1]);
    }

    /// Upstream: `family.zig:168  test "a description with no code width, or
    /// a SwiGLU sharp that is not a whole power of two, is refused"`.
    #[test]
    fn a_bad_code_width_or_sharp_is_refused() {
        let base = swiglu();
        let mut f = base;
        f.quant.bits = 0;
        assert_eq!(f.check(), Err(FamilyError::BadFamily));
        for sharp in [f32::INFINITY, f32::NAN, 16.5, 0.0, -16.0, 3.0, 1099511627776.0] {
            f = base;
            f.neuron.sharp = sharp;
            assert_eq!(f.check(), Err(FamilyError::BadFamily), "sharp {sharp}");
        }
        f = base;
        f.neuron.sharp = 32.0;
        f.check().expect("a whole power of two");
    }

    /// Upstream: `family.zig:180  test "a GeGLU description takes two input
    /// rows and refuses a sharp that is not a whole power of two"`.
    #[test]
    fn a_geglu_description_takes_two_input_rows() {
        let base = geglu();
        base.check().expect("a geglu family");
        let mut f = base;
        f.names.inputs = &["up_proj"];
        assert_eq!(f.check(), Err(FamilyError::BadFamily));
        for sharp in [f32::INFINITY, f32::NAN, 16.5, 0.0, -16.0, 3.0, 1099511627776.0] {
            f = base;
            f.neuron.sharp = sharp;
            assert_eq!(f.check(), Err(FamilyError::BadFamily), "sharp {sharp}");
        }
    }

    /// Upstream: `family.zig:194  test "zero and oversized quantization bits
    /// are refused before arithmetic"`.
    #[test]
    fn zero_and_oversized_quantization_bits_are_refused() {
        let base = swiglu();
        for bits in [0u8, 3, 33, 255] {
            let mut f = base;
            f.quant.bits = bits;
            assert_eq!(f.check(), Err(FamilyError::BadFamily), "bits {bits}");
        }
    }
}
