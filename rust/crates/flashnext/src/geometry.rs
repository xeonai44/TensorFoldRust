//! Flash Next's shape as a checkpoint config gives it. Today's compiled
//! kernel shapes are [`today`], the default.
//!
//! Port of `zig/src/families/flashnext/geometry.zig` (143 lines). The pure
//! host geometry only: kernels compare their compiled shape against [`today`].

use crate::config::{Config, Kind};
#[cfg(test)]
use serde_json::Value;

/// Upstream: `geometry.zig:5  pub const Geometry`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub layers: usize,
    /// gated DeltaNet layers
    pub linear: usize,
    /// sparse (QSA) attention layers
    pub attn: usize,
    pub dims: usize,
    pub streams: usize,
    /// hyper-connection low rank
    pub low: usize,
    pub experts: usize,
    /// routed picks plus the shared expert
    pub slots: usize,
    pub moe_w: usize,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub index_heads: usize,
    pub index_dim: usize,
    /// DeltaNet
    pub key_heads: usize,
    pub value_heads: usize,
    pub vocab: usize,
}

impl Geometry {
    /// Upstream: `geometry.zig:24  pub fn wide`.
    #[must_use]
    pub fn wide(self) -> usize {
        self.streams * self.dims
    }

    /// The fused attention projection: gated queries, keys, values, index
    /// queries and the index key.
    ///
    /// Upstream: `geometry.zig:28  pub fn projN`.
    #[must_use]
    pub fn proj_n(self) -> usize {
        2 * self.q_heads * self.head_dim
            + 2 * self.kv_heads * self.head_dim
            + (self.index_heads + 1) * self.index_dim
    }

    /// Upstream: `geometry.zig:31  pub fn outK`.
    #[must_use]
    pub fn out_k(self) -> usize {
        self.q_heads * self.head_dim
    }

    /// Upstream: `geometry.zig:34  pub fn eql`.
    #[must_use]
    pub fn eql(self, other: Geometry) -> bool {
        self == other
    }
}

/// The shapes every Flash Next kernel and host path is compiled for today.
///
/// Upstream: `geometry.zig:40  pub const today`.
pub const TODAY: Geometry = Geometry {
    layers: 48,
    linear: 36,
    attn: 12,
    dims: 2560,
    streams: 4,
    low: 320,
    experts: 512,
    slots: 11,
    moe_w: 640,
    q_heads: 24,
    kv_heads: 2,
    head_dim: 256,
    index_heads: 4,
    index_dim: 128,
    key_heads: 16,
    value_heads: 48,
    vocab: 248_320,
};

/// The geometry a parsed config describes. Nothing here refuses a config;
/// callers compare against [`TODAY`].
///
/// Upstream: `geometry.zig:61  pub fn of`.
#[must_use]
pub fn of(c: &Config) -> Geometry {
    let mut linear: usize = 0;
    for &k in &c.kinds[..c.layers] {
        linear += usize::from(k == Kind::LinearAttention);
    }
    Geometry {
        layers: c.layers,
        linear,
        attn: c.layers - linear,
        dims: c.hidden,
        streams: c.hc_count,
        low: c.hc_lowrank,
        experts: c.experts,
        slots: c.topk + 1,
        moe_w: c.expert_width,
        q_heads: c.heads,
        kv_heads: c.kv_heads,
        head_dim: c.head_dim,
        index_heads: c.index_heads,
        index_dim: c.index_dim,
        key_heads: c.key_heads,
        value_heads: c.value_heads,
        vocab: c.vocab,
    }
}

#[cfg(test)]
const FIXTURE: &str = include_str!("../fixtures/config.json");

/// The fixture with `edits` applied to its text config (and `quant` in place
/// of its quantization block, if given).
///
/// Upstream: `geometry.zig:88  fn edited`.
#[cfg(test)]
fn edited(
    edits: &[(&str, Value)],
    quant: Option<&str>,
) -> Result<Vec<u8>, serde_json::Error> {
    let mut doc: Value = serde_json::from_str(FIXTURE)?;
    let has_text = doc.as_object().expect("fixture root").contains_key("text_config");
    if has_text {
        let text = doc
            .get_mut("text_config")
            .and_then(Value::as_object_mut)
            .expect("text_config object");
        for (key, value) in edits {
            text.insert((*key).to_string(), value.clone());
        }
    } else {
        let root = doc.as_object_mut().expect("fixture root object");
        for (key, value) in edits {
            root.insert((*key).to_string(), value.clone());
        }
    }
    if let Some(q) = quant {
        let parsed: Value = serde_json::from_str(q)?;
        doc.as_object_mut()
            .expect("fixture root object")
            .insert("quantization".to_string(), parsed);
    }
    serde_json::to_vec(&doc)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors geometry.zig:100.
    #[test]
    fn flash_next_geometry_todays_config_resolves_to_the_shapes_every_kernel_is_compiled_for() {
        let c = crate::config::parse(FIXTURE.as_bytes()).unwrap();
        assert!(of(&c).eql(TODAY));
        assert_eq!(13_952, TODAY.proj_n());
        assert_eq!(6_144, TODAY.out_k());
        assert_eq!(10_240, TODAY.wide());
        // Other packs of the same model differ in their quantization block only;
        // the geometry reads none of it.
        for q in [
            r#"{"group_size": 64, "bits": 4}"#,
            r#"{"group_size": 32, "bits": 4}"#,
            r#"{"group_size": 64, "bits": 8}"#,
        ] {
            let bytes = edited(&[], Some(q)).unwrap();
            let other = crate::config::parse(&bytes).unwrap();
            assert!(of(&other).eql(TODAY));
        }
    }

    /// Mirrors geometry.zig:117.
    #[test]
    fn flash_next_geometry_the_35b_a3b_config_resolves_to_its_own_shapes_not_todays() {
        let mut kinds: Vec<Value> = Vec::new();
        for i in 0..40 {
            kinds.push(Value::String(
                if i % 4 == 3 {
                    "full_attention"
                } else {
                    "linear_attention"
                }
                .to_string(),
            ));
        }
        let bytes = edited(
            &[
                ("hidden_size", Value::from(2048)),
                ("num_hidden_layers", Value::from(40)),
                ("layer_types", Value::Array(kinds)),
                ("hc_lowrank", Value::from(256)),
                ("num_experts", Value::from(256)),
                ("num_experts_per_tok", Value::from(8)),
                ("moe_intermediate_size", Value::from(512)),
                ("shared_expert_intermediate_size", Value::from(512)),
                ("num_attention_heads", Value::from(16)),
                ("linear_num_value_heads", Value::from(32)),
            ],
            None,
        )
        .unwrap();
        let c = crate::config::parse(&bytes).unwrap();
        let g = of(&c);
        assert!(!g.eql(TODAY));
        assert!(g.eql(Geometry {
            layers: 40,
            linear: 30,
            attn: 10,
            dims: 2048,
            streams: 4,
            low: 256,
            experts: 256,
            slots: 9,
            moe_w: 512,
            q_heads: 16,
            kv_heads: 2,
            head_dim: 256,
            index_heads: 4,
            index_dim: 128,
            key_heads: 16,
            value_heads: 32,
            vocab: 248_320,
        }));
        assert_eq!(9_856, g.proj_n());
        assert_eq!(4_096, g.out_k());
    }
}
