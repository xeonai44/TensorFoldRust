//! Gemma 4's tensor plan: the names, shapes and widths a config's geometry
//! stores, and the ones it leaves unread.
//!
//! Port of `zig/src/families/gemma4/plan.zig` (322 lines).

use crate::config::{Config, VOCAB, cache_owner, global, head_dim};
use crate::widths::{Module, Width};

/// Where the language model's tensors sit in a converted checkpoint
/// (plan.zig:8 prefix).
pub const PREFIX: &str = "language_model.model.";

/// The data type a planned tensor has on the wire (plan.zig:137 DType).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    U32,
    Bf16,
}

/// Why the plan or its checkpoint refused: a stored linear whose width does
/// not divide it, a missing tensor, or one at another shape/type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanError {
    BadGemmaWeight,
    MissingTensor,
    UnexpectedTensor,
}

impl std::fmt::Display for PlanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            PlanError::BadGemmaWeight => "BadGemmaWeight",
            PlanError::MissingTensor => "MissingTensor",
            PlanError::UnexpectedTensor => "UnexpectedTensor",
        })
    }
}

impl std::error::Error for PlanError {}

/// A checkpoint as `check` sees it (upstream's `anytype ck`).
pub trait Checkpoint {
    fn expect(&mut self, name: &str, dtype: DType, shape: &[usize]) -> Result<(), PlanError>;
    fn skip(&mut self, name: &str) -> Result<(), PlanError>;
}

/// A linear as stored: `n` rows of `k` inputs, MLX affine at `width`, or
/// BF16 `.weight` `[n, k]` when none (plan.zig:13 Linear).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Linear {
    pub n: usize,
    pub k: usize,
    pub width: Option<Width>,
}

impl Linear {
    /// Its tensors under `name`, each expected at its shape
    /// (plan.zig:19 check).
    ///
    /// # Errors
    /// [`PlanError::BadGemmaWeight`] for a width that does not divide the
    /// inputs, or the checkpoint's own refusal.
    pub fn check(&self, ck: &mut impl Checkpoint, name: &str) -> Result<(), PlanError> {
        let Some(w) = self.width else {
            ck.expect(&format!("{name}.weight"), DType::Bf16, &[self.n, self.k])?;
            return Ok(());
        };
        if self.k % w.group as usize != 0 || self.k * w.bits as usize % 32 != 0 {
            return Err(PlanError::BadGemmaWeight);
        }
        ck.expect(
            &format!("{name}.weight"),
            DType::U32,
            &[self.n, self.k * w.bits as usize / 32],
        )?;
        ck.expect(
            &format!("{name}.scales"),
            DType::Bf16,
            &[self.n, self.k / w.group as usize],
        )?;
        ck.expect(
            &format!("{name}.biases"),
            DType::Bf16,
            &[self.n, self.k / w.group as usize],
        )?;
        Ok(())
    }
}

/// A layer's per-layer input pair (E-series): the gate from the hidden state,
/// and the projection back to it (plan.zig:33 LayerInput).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerInput {
    pub gate: Linear,
    pub project: Linear,
}

/// What a layer stores. A layer without `k` owns no cache and reads
/// `owner`'s; it stores no k_proj, v_proj or k_norm (plan.zig:36 Layer).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layer {
    pub q: Linear,
    pub o: Linear,
    pub gate: Linear,
    pub up: Linear,
    pub down: Linear,
    pub k: Option<Linear>,
    /// None on a layer with a cache when its values are its keys
    /// (plan.zig:43).
    pub v: Option<Linear>,
    pub head_dim: usize,
    pub layer_input: Option<LayerInput>,
    /// The layer whose cache this one reads (itself when it owns one).
    pub owner: usize,
}

/// What the model stores outside its layers (plan.zig:52 Model).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Model {
    pub embed: Linear,
    pub layer_table: Option<Linear>,
    pub model_project: Option<Linear>,
}

/// One layer's plan (plan.zig:58 layer).
///
/// # Panics
/// A layer index past the shared ones has no owner (the geometry's cache
/// count covers every layer).
pub fn layer(c: &Config, index: usize) -> Layer {
    let g = c.geo;
    let ws = &c.widths;
    let dh = head_dim(index);
    let q_out = g.query_heads * dh;
    let kv_out = g.kv_heads(index) * dh;
    let owns = index < g.cache_layers();
    let has_v = owns && (!global(index) || !g.keys_are_values);
    Layer {
        q: Linear {
            n: q_out,
            k: g.hidden,
            width: Some(ws.of(index, Module::Q)),
        },
        o: Linear {
            n: g.hidden,
            k: q_out,
            width: Some(ws.of(index, Module::O)),
        },
        gate: Linear {
            n: g.intermediate,
            k: g.hidden,
            width: Some(ws.of(index, Module::Gate)),
        },
        up: Linear {
            n: g.intermediate,
            k: g.hidden,
            width: Some(ws.of(index, Module::Up)),
        },
        down: Linear {
            n: g.hidden,
            k: g.intermediate,
            width: Some(ws.of(index, Module::Down)),
        },
        k: owns.then(|| Linear {
            n: kv_out,
            k: g.hidden,
            width: Some(ws.of(index, Module::K)),
        }),
        v: has_v.then(|| Linear {
            n: kv_out,
            k: g.hidden,
            width: Some(ws.of(index, Module::V)),
        }),
        head_dim: dh,
        layer_input: (g.layer_input != 0).then(|| LayerInput {
            gate: Linear {
                n: g.layer_input,
                k: g.hidden,
                width: ws.layer_gate[index],
            },
            project: Linear {
                n: g.hidden,
                k: g.layer_input,
                width: ws.layer_project[index],
            },
        }),
        owner: cache_owner(index, g.cache_layers()).expect("a layer has an owner"),
    }
}

/// The plan outside the layers (plan.zig:83 model).
pub fn model(c: &Config) -> Model {
    let g = c.geo;
    let stacked = g.layers * g.layer_input;
    Model {
        embed: Linear {
            n: VOCAB,
            k: g.hidden,
            width: Some(c.widths.embed),
        },
        layer_table: (g.layer_input != 0).then_some(Linear {
            n: VOCAB,
            k: stacked,
            width: c.widths.layer_table,
        }),
        model_project: (g.layer_input != 0).then_some(Linear {
            n: stacked,
            k: g.hidden,
            width: c.widths.model_project,
        }),
    }
}

fn vector(ck: &mut impl Checkpoint, name: &str, len: usize) -> Result<(), PlanError> {
    ck.expect(name, DType::Bf16, &[len])
}

/// Expects every tensor the geometry stores; skips the k and v a checkpoint
/// carries for cache-reading layers (plan.zig:99 check).
///
/// # Errors
/// The plan's or the checkpoint's refusal.
pub fn check(c: &Config, ck: &mut impl Checkpoint) -> Result<(), PlanError> {
    let g = c.geo;
    let m = model(c);
    m.embed.check(ck, &format!("{PREFIX}embed_tokens"))?;
    vector(ck, &format!("{PREFIX}norm.weight"), g.hidden)?;
    if let Some(t) = &m.layer_table {
        t.check(ck, &format!("{PREFIX}embed_tokens_per_layer"))?;
    }
    if let Some(p) = &m.model_project {
        p.check(ck, &format!("{PREFIX}per_layer_model_projection"))?;
    }
    if g.layer_input != 0 {
        vector(
            ck,
            &format!("{PREFIX}per_layer_projection_norm.weight"),
            g.layer_input,
        )?;
    }
    for i in 0..g.layers {
        let l = layer(c, i);
        let p = format!("{PREFIX}layers.{i}.");
        check_layer(&l, ck, &p, g.hidden)?;
        if l.k.is_none() {
            for t in ["self_attn.k_proj", "self_attn.v_proj", "self_attn.k_norm"] {
                ck.skip(&format!("{p}{t}"))?;
            }
        }
    }
    Ok(())
}

fn check_layer(
    l: &Layer,
    ck: &mut impl Checkpoint,
    p: &str,
    hidden: usize,
) -> Result<(), PlanError> {
    for (name, lin) in [
        ("self_attn.q_proj", &l.q),
        ("self_attn.o_proj", &l.o),
        ("mlp.gate_proj", &l.gate),
        ("mlp.up_proj", &l.up),
        ("mlp.down_proj", &l.down),
    ] {
        lin.check(ck, &format!("{p}{name}"))?;
    }
    if let Some(k) = &l.k {
        k.check(ck, &format!("{p}self_attn.k_proj"))?;
    }
    if let Some(v) = &l.v {
        v.check(ck, &format!("{p}self_attn.v_proj"))?;
    }
    vector(ck, &format!("{p}self_attn.q_norm.weight"), l.head_dim)?;
    if l.k.is_some() {
        vector(ck, &format!("{p}self_attn.k_norm.weight"), l.head_dim)?;
    }
    for t in [
        "input_layernorm",
        "post_attention_layernorm",
        "pre_feedforward_layernorm",
        "post_feedforward_layernorm",
    ] {
        vector(ck, &format!("{p}{t}.weight"), hidden)?;
    }
    vector(ck, &format!("{p}layer_scalar"), 1)?;
    if let Some(li) = &l.layer_input {
        li.gate.check(ck, &format!("{p}per_layer_input_gate"))?;
        li.project.check(ck, &format!("{p}per_layer_projection"))?;
        vector(ck, &format!("{p}post_per_layer_input_norm.weight"), hidden)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{DENSE31B, E4B, Geometry, UNIFIED12B};
    use crate::widths::{FAST, Widths};
    use std::collections::HashMap;

    /// A checkpoint as `check` sees it: tensors by name, the names asked for
    /// and the prefixes skipped (plan.zig:140 Fake).
    #[derive(Default)]
    struct Fake {
        tensors: HashMap<String, (DType, Vec<usize>)>,
        asked: Vec<String>,
        skipped: Vec<String>,
    }

    impl Fake {
        fn put(&mut self, name: String, dtype: DType, shape: &[usize]) {
            self.tensors.insert(name, (dtype, shape.to_vec()));
        }

        /// A linear stored as `bits` MLX affine groups of 64, or BF16 when
        /// `bits` is 0 (plan.zig:158 linear).
        fn linear(&mut self, name: &str, bits: usize, n: usize, k: usize) {
            if bits == 0 {
                return self.put(format!("{name}.weight"), DType::Bf16, &[n, k]);
            }
            self.put(format!("{name}.weight"), DType::U32, &[n, k * bits / 32]);
            self.put(format!("{name}.scales"), DType::Bf16, &[n, k / 64]);
            self.put(format!("{name}.biases"), DType::Bf16, &[n, k / 64]);
        }

        fn asks(&self, needle: &str) -> bool {
            self.asked.iter().any(|n| n.contains(needle))
        }
    }

    impl Checkpoint for Fake {
        fn expect(&mut self, name: &str, dtype: DType, shape: &[usize]) -> Result<(), PlanError> {
            self.asked.push(name.to_owned());
            let Some((t, s)) = self.tensors.get(name) else {
                return Err(PlanError::MissingTensor);
            };
            if *t != dtype || s.as_slice() != shape {
                return Err(PlanError::UnexpectedTensor);
            }
            Ok(())
        }

        fn skip(&mut self, name: &str) -> Result<(), PlanError> {
            self.skipped.push(name.to_owned());
            Ok(())
        }
    }

    /// Twelve layers (globals 5 and 11) of which the last four read a cache
    /// (plan.zig:182 tiny).
    const TINY: Geometry = Geometry {
        name: "tiny",
        hidden: 64,
        layers: 12,
        intermediate: 128,
        query_heads: 2,
        sliding_kv_heads: 1,
        global_kv_heads: 1,
        sliding_window: 512,
        layer_input: 64,
        shared_layers: 4,
        keys_are_values: false,
    };

    const NONE: usize = usize::MAX;

    /// The tiny checkpoint; layer `bf16_gate` stores its per_layer_input_gate
    /// in BF16, layer `q8` its q_proj at 8 bits (plan.zig:186).
    fn tiny_checkpoint(f: &mut Fake, bf16_gate: usize, q8: usize) {
        let pre = PREFIX;
        f.linear(&format!("{pre}embed_tokens"), 4, 262144, 64);
        f.put(format!("{pre}norm.weight"), DType::Bf16, &[64]);
        f.linear(&format!("{pre}embed_tokens_per_layer"), 4, 262144, 12 * 64);
        f.linear(&format!("{pre}per_layer_model_projection"), 0, 12 * 64, 64);
        f.put(
            format!("{pre}per_layer_projection_norm.weight"),
            DType::Bf16,
            &[64],
        );
        for i in 0..12 {
            let is_global = i == 5 || i == 11;
            let dh: usize = if is_global { 512 } else { 256 };
            let own = i < 8;
            f.linear(
                &format!("{pre}layers.{i}.self_attn.q_proj"),
                if i == q8 { 8 } else { 4 },
                2 * dh,
                64,
            );
            f.linear(&format!("{pre}layers.{i}.self_attn.o_proj"), 4, 64, 2 * dh);
            f.linear(&format!("{pre}layers.{i}.mlp.gate_proj"), 4, 128, 64);
            f.linear(&format!("{pre}layers.{i}.mlp.up_proj"), 4, 128, 64);
            f.linear(&format!("{pre}layers.{i}.mlp.down_proj"), 4, 64, 128);
            f.put(
                format!("{pre}layers.{i}.self_attn.q_norm.weight"),
                DType::Bf16,
                &[dh],
            );
            if own {
                f.linear(&format!("{pre}layers.{i}.self_attn.k_proj"), 4, dh, 64);
                f.linear(&format!("{pre}layers.{i}.self_attn.v_proj"), 4, dh, 64);
                f.put(
                    format!("{pre}layers.{i}.self_attn.k_norm.weight"),
                    DType::Bf16,
                    &[dh],
                );
            } else {
                // carried by the checkpoint, of a shape nothing reads
                f.put(
                    format!("{pre}layers.{i}.self_attn.k_proj.weight"),
                    DType::U32,
                    &[1, 1],
                );
                f.put(
                    format!("{pre}layers.{i}.self_attn.v_proj.weight"),
                    DType::U32,
                    &[1, 1],
                );
                f.put(
                    format!("{pre}layers.{i}.self_attn.k_norm.weight"),
                    DType::Bf16,
                    &[1],
                );
            }
            for n in [
                "input_layernorm",
                "post_attention_layernorm",
                "pre_feedforward_layernorm",
                "post_feedforward_layernorm",
                "post_per_layer_input_norm",
            ] {
                f.put(format!("{pre}layers.{i}.{n}.weight"), DType::Bf16, &[64]);
            }
            f.put(format!("{pre}layers.{i}.layer_scalar"), DType::Bf16, &[1]);
            f.linear(
                &format!("{pre}layers.{i}.per_layer_input_gate"),
                if i == bf16_gate { 0 } else { 4 },
                64,
                64,
            );
            f.linear(&format!("{pre}layers.{i}.per_layer_projection"), 4, 64, 64);
        }
    }

    fn tiny_config() -> Config {
        let mut c = Config {
            geo: TINY,
            widths: Widths::default(),
            context: 1,
            eos: [0; 4],
            eos_count: 0,
        };
        c.widths.model_project = None; // stored BF16
        c
    }

    /// Upstream's first walk (plan.zig:227): a checkpoint with per-layer
    /// inputs, separate global values and shared layers passes, and shared k
    /// and v are not read.
    #[test]
    fn a_full_tiny_checkpoint_passes_and_shared_kv_is_not_read() {
        let mut f = Fake::default();
        tiny_checkpoint(&mut f, NONE, NONE);
        check(&tiny_config(), &mut f).unwrap();
        for i in 8..12 {
            for t in ["self_attn.k_proj", "self_attn.v_proj", "self_attn.k_norm"] {
                let want = format!("{PREFIX}layers.{i}.{t}");
                assert!(!f.asks(&want));
                assert!(f.skipped.contains(&want));
            }
        }
        assert!(
            f.asks("layers.7.self_attn.k_proj.weight")
                && f.asks("layers.5.self_attn.v_proj.weight")
        );
        assert!(
            f.asks("layers.11.per_layer_projection.weight")
                && f.asks("layers.0.post_per_layer_input_norm.weight")
        );
        assert!(
            f.asks("embed_tokens_per_layer.weight") && f.asks("per_layer_model_projection.weight")
        );
    }

    /// Upstream's second walk (plan.zig:247): a BF16 per-layer gate and an
    /// 8-bit attention projection change only the widths read.
    #[test]
    fn a_bf16_gate_and_an_8_bit_projection_change_only_the_widths_read() {
        let mut f = Fake::default();
        tiny_checkpoint(&mut f, 2, 3);
        let mut c = tiny_config();
        c.widths.layer_gate[2] = None;
        c.widths.layers[3][Module::Q as usize] = Width { bits: 8, group: 64 };
        check(&c, &mut f).unwrap();
        assert!(f.asks("layers.2.per_layer_input_gate.weight"));
        assert!(!f.asks("layers.2.per_layer_input_gate.scales"));
        assert!(f.asks("layers.3.self_attn.q_proj.scales"));
        assert!(f.asks("layers.3.per_layer_input_gate.scales"));
        // the same checkpoint at the default widths: the planned widths are
        // not guessed
        let mut g = Fake::default();
        tiny_checkpoint(&mut g, NONE, NONE);
        assert_eq!(check(&c, &mut g).err(), Some(PlanError::UnexpectedTensor));
    }

    /// Upstream's third walk (plan.zig:263): a missing tensor or a wrong
    /// shape is refused by name.
    #[test]
    fn a_missing_tensor_or_a_wrong_shape_is_refused() {
        for name in [
            "layers.5.self_attn.v_proj.weight",
            "layers.11.post_per_layer_input_norm.weight",
            "embed_tokens_per_layer.scales",
            "per_layer_projection_norm.weight",
            "layers.7.self_attn.k_norm.weight",
        ] {
            let mut f = Fake::default();
            tiny_checkpoint(&mut f, NONE, NONE);
            assert!(f.tensors.remove(&format!("{PREFIX}{name}")).is_some());
            assert_eq!(
                check(&tiny_config(), &mut f).err(),
                Some(PlanError::MissingTensor)
            );
        }
        let mut f = Fake::default();
        tiny_checkpoint(&mut f, NONE, NONE);
        // words are 8 wide
        f.put(
            format!("{PREFIX}layers.4.per_layer_projection.weight"),
            DType::U32,
            &[64, 16],
        );
        assert_eq!(
            check(&tiny_config(), &mut f).err(),
            Some(PlanError::UnexpectedTensor)
        );
        tiny_checkpoint(&mut f, NONE, NONE);
        // global values are 512 wide
        f.put(
            format!("{PREFIX}layers.5.self_attn.v_proj.weight"),
            DType::U32,
            &[256, 8],
        );
        assert_eq!(
            check(&tiny_config(), &mut f).err(),
            Some(PlanError::UnexpectedTensor)
        );
        tiny_checkpoint(&mut f, NONE, NONE);
        // 11 layers' worth
        f.put(
            format!("{PREFIX}embed_tokens_per_layer.weight"),
            DType::U32,
            &[262144, 8 * 64],
        );
        assert_eq!(
            check(&tiny_config(), &mut f).err(),
            Some(PlanError::UnexpectedTensor)
        );
    }

    fn e4b_config() -> Config {
        Config {
            geo: E4B,
            widths: Widths::default(),
            context: 1,
            eos: [0; 4],
            eos_count: 0,
        }
    }

    /// Upstream's fourth walk (plan.zig:291): the E4B plan's per-layer
    /// shapes, which layers own K and V, and whose cache the others read.
    #[test]
    fn the_e4b_plan_owns_and_shares_its_caches() {
        let c = e4b_config();
        let m = model(&c);
        assert_eq!(
            m.layer_table,
            Some(Linear {
                n: 262144,
                k: 10752,
                width: Some(FAST)
            })
        );
        assert_eq!(
            m.model_project,
            Some(Linear {
                n: 10752,
                k: 2560,
                width: Some(FAST)
            })
        );
        let mut owners = 0;
        for i in 0..42 {
            let l = layer(&c, i);
            assert_eq!(
                l.layer_input.unwrap().gate,
                Linear {
                    n: 256,
                    k: 2560,
                    width: Some(FAST)
                }
            );
            assert_eq!(
                l.layer_input.unwrap().project,
                Linear {
                    n: 2560,
                    k: 256,
                    width: Some(FAST)
                }
            );
            assert_eq!(i < 24, l.k.is_some());
            assert_eq!(i < 24, l.v.is_some());
            if let Some(k) = l.k {
                assert_eq!(k.n, c.geo.kv_heads(i) * l.head_dim);
                owners += 1;
            }
            assert_eq!(
                l.owner,
                if i < 24 {
                    i
                } else if global(i) {
                    23
                } else {
                    22
                }
            );
        }
        assert_eq!(c.geo.cache_layers(), owners);
        assert_eq!(layer(&c, 5).v.unwrap().n, 1024);
        assert_eq!(layer(&c, 5).q.n, 4096);
    }

    /// Upstream's fifth walk (plan.zig:312): the dense geometries plan no
    /// per-layer input and no v_proj on global layers.
    #[test]
    fn the_dense_geometries_plan_no_per_layer_input() {
        for g in [DENSE31B, UNIFIED12B] {
            let c = Config {
                geo: g,
                widths: Widths::default(),
                context: 1,
                eos: [0; 4],
                eos_count: 0,
            };
            assert!(model(&c).layer_table.is_none() && model(&c).model_project.is_none());
            for i in 0..g.layers {
                let l = layer(&c, i);
                assert!(l.layer_input.is_none() && l.k.is_some() && l.owner == i);
                assert_eq!(!global(i), l.v.is_some());
            }
        }
    }

    /// The plan's refusal is its own error.
    #[test]
    fn a_width_that_does_not_divide_is_refused() {
        let mut f = Fake::default();
        tiny_checkpoint(&mut f, NONE, NONE);
        let mut c = tiny_config();
        c.widths.layers[0][Module::Q as usize] = Width { bits: 4, group: 48 };
        assert_eq!(check(&c, &mut f).err(), Some(PlanError::BadGemmaWeight));
        assert_eq!(VOCAB, 262144);
    }
}
