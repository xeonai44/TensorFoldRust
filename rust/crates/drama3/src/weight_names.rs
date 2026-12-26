//! Drama 3's checkpoint tensors by name and shape, in load order, for both
//! backends; experts, lm_head per backend.
//!
//! Port of `zig/src/families/drama3/weight_names.zig` (154 lines) and its
//! walk `weight_names_test.zig`. Upstream's fixed-size name buffers become
//! owned `String`s; the fixture is copied byte for byte.

use crate::config as cfg;

pub const EMBED: &str = "model.language_model.embed_tokens.weight";
pub const CODEBOOK_EMBEDDINGS: &str = "audio_decoder.codebook_embeddings.weight";
pub const FINAL_NORM: &str = "model.language_model.norm.weight";
pub const LM_HEAD: &str = "lm_head.weight";
/// A routed expert's three projections, in the order both backends pack
/// them.
pub const PROJECTIONS: [&str; 3] = ["gate_proj", "up_proj", "down_proj"];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Gdn {
    pub proj: u64,
    pub conv: u64,
    pub a_log: u64,
    pub dt_bias: u64,
    pub norm: u64,
    pub out: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Attn {
    pub qkv: u64,
    pub q_norm: u64,
    pub k_norm: u64,
    pub o: u64,
}

/// A backbone layer's dense tensors; the backend's Layer has these fields by
/// the same names.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Dense {
    pub in_norm: u64,
    pub post_norm: u64,
    pub gdn: Gdn,
    pub attn: Attn,
    /// `[1288, 2048]`.
    pub moe_in: u64,
    /// `[2048, 512]`.
    pub shared_down: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TowerLayer {
    /// `[4096, 2048]` the code embedding (`semantic_embedding` /
    /// `codebook_embedding`).
    pub table: u64,
    pub enorm: u64,
    pub hnorm: u64,
    /// `[2048, 4096]`.
    pub eh: u64,
    pub attn_norm: u64,
    /// `[9216, 2048]`: q 4096 | gate 4096 | k 512 | v 512.
    pub qkv: u64,
    pub q_norm: u64,
    pub k_norm: u64,
    /// `[2048, 4096]`.
    pub wo: u64,
    pub ffn_norm: u64,
    /// `[12288, 2048]`.
    pub w13: u64,
    /// `[2048, 6144]`.
    pub w2: u64,
    pub final_norm: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Top {
    pub embed: u64,
    pub cb_emb: u64,
    pub final_norm: u64,
}

/// The loader binding both backends pass: one tensor by name and shape, or a
/// stacked projection (`weight_names.zig:55`'s `l.one`/`l.stack`).
pub trait Loader {
    type Error;
    fn one(&mut self, name: &str, shape: &[usize]) -> Result<u64, Self::Error>;
    fn stack(
        &mut self,
        parts: &[String],
        rows: &[usize],
        k: usize,
        total_rows: usize,
    ) -> Result<u64, Self::Error>;
}

/// Expert `e`'s projection `p` in layer `li`, with `suffix` after
/// `.weight` ("", "_scale", "_scale_2", "_scale_inv") (weight_names.zig:58
/// `expert`).
pub fn expert(li: usize, e: usize, p: &str, suffix: &str) -> String {
    format!("model.language_model.layers.{li}.mlp.experts.{e}.{p}.weight{suffix}")
}

/// The same projection's module name (no `.weight`), as the shared block-FP8
/// reader takes it (weight_names.zig:63 `expertModule`).
pub fn expert_module(li: usize, e: usize, p: &str) -> String {
    format!("model.language_model.layers.{li}.mlp.experts.{e}.{p}")
}

/// The token and codebook embeddings and the final norm, before lm_head
/// (weight_names.zig:68 `top`).
///
/// # Errors
/// The loader's error.
pub fn top<L: Loader>(l: &mut L) -> Result<Top, L::Error> {
    let h = cfg::HIDDEN;
    Ok(Top {
        embed: l.one(EMBED, &[cfg::VOCAB, h])?,
        cb_emb: l.one(CODEBOOK_EMBEDDINGS, &[cfg::CODEBOOKS * cfg::CODEBOOK_SIZE, h])?,
        final_norm: l.one(FINAL_NORM, &[h])?,
    })
}

/// Backbone layer `li`'s dense tensors: norms, full attention or GDN, the
/// shared expert and router (weight_names.75 `dense`).
///
/// # Errors
/// The loader's error.
pub fn dense<L: Loader>(l: &mut L, li: usize, full: bool) -> Result<Dense, L::Error> {
    let h = cfg::HIDDEN;
    let pre = format!("model.language_model.layers.{li}.");
    let mut d = Dense {
        in_norm: l.one(
            &format!("{pre}input_layernorm.weight"),
            &[h],
        )?,
        post_norm: l.one(
            &format!("{pre}post_attention_layernorm.weight"),
            &[h],
        )?,
        ..Dense::default()
    };
    if full {
        let q = format!("{pre}self_attn.q_proj.weight");
        let k = format!("{pre}self_attn.k_proj.weight");
        let v = format!("{pre}self_attn.v_proj.weight");
        let kv = cfg::KV_HEADS * cfg::HEAD_DIM;
        d.attn = Attn {
            qkv: l.stack(
                &[q, k, v],
                &[2 * cfg::HEADS * cfg::HEAD_DIM, kv, kv],
                h,
                cfg::ATTN_PROJ,
            )?,
            q_norm: l.one(
                &format!("{pre}self_attn.q_norm.weight"),
                &[cfg::HEAD_DIM],
            )?,
            k_norm: l.one(
                &format!("{pre}self_attn.k_norm.weight"),
                &[cfg::HEAD_DIM],
            )?,
            o: l.one(
                &format!("{pre}self_attn.o_proj.weight"),
                &[h, cfg::HEADS * cfg::HEAD_DIM],
            )?,
        };
    } else {
        let qkv = format!("{pre}linear_attn.in_proj_qkv.weight");
        let z = format!("{pre}linear_attn.in_proj_z.weight");
        let b = format!("{pre}linear_attn.in_proj_b.weight");
        let a = format!("{pre}linear_attn.in_proj_a.weight");
        d.gdn = Gdn {
            proj: l.stack(
                &[qkv, z, b, a],
                &[cfg::CONV_CHANNELS, 4096, 32, 32],
                h,
                cfg::GDN_PROJ,
            )?,
            conv: l.one(
                &format!("{pre}linear_attn.conv1d.weight"),
                &[cfg::CONV_CHANNELS, 1, cfg::CONV_KERNEL],
            )?,
            a_log: l.one(
                &format!("{pre}linear_attn.A_log"),
                &[cfg::LIN_V_HEADS],
            )?,
            dt_bias: l.one(
                &format!("{pre}linear_attn.dt_bias"),
                &[cfg::LIN_V_HEADS],
            )?,
            norm: l.one(
                &format!("{pre}linear_attn.norm.weight"),
                &[cfg::LIN_DIM],
            )?,
            out: l.one(
                &format!("{pre}linear_attn.out_proj.weight"),
                &[h, cfg::LIN_V_HEADS * cfg::LIN_DIM],
            )?,
        };
    }
    let sg = format!("{pre}mlp.shared_expert.gate_proj.weight");
    let su = format!("{pre}mlp.shared_expert.up_proj.weight");
    let router = format!("{pre}mlp.gate.weight");
    let sgate = format!("{pre}mlp.shared_expert_gate.weight");
    let moe_rows = [cfg::SHARED_WIDTH, cfg::SHARED_WIDTH, cfg::EXPERTS, 1];
    d.moe_in = l.stack(&[sg, su, router, sgate], &moe_rows, h, cfg::MOE_PROJ)?;
    let down = format!("{pre}mlp.shared_expert.down_proj.weight");
    d.shared_down = l.one(&down, &[h, cfg::SHARED_WIDTH])?;
    Ok(d)
}

/// The backend Layer's fields [`set_dense`] copies into.
pub trait DenseTarget {
    fn set_in_norm(&mut self, v: u64);
    fn set_post_norm(&mut self, v: u64);
    fn set_gdn(&mut self, v: Gdn);
    fn set_attn(&mut self, v: Attn);
    fn set_moe_in(&mut self, v: u64);
    fn set_shared_down(&mut self, v: u64);
}

/// Copies a layer's dense tensors into the backend's Layer, field by field
/// (weight_names.zig:124 `setDense`).
pub fn set_dense<L: DenseTarget>(layer: &mut L, d: Dense) {
    layer.set_in_norm(d.in_norm);
    layer.set_post_norm(d.post_norm);
    layer.set_gdn(d.gdn);
    layer.set_attn(d.attn);
    layer.set_moe_in(d.moe_in);
    layer.set_shared_down(d.shared_down);
}

/// Tower layer `ti`: 4 shared layers (semantic embedding), then 9 residual
/// ones (codebook embedding) (weight_names.zig:129 `tower`).
///
/// # Errors
/// The loader's error.
pub fn tower<L: Loader>(l: &mut L, ti: usize) -> Result<TowerLayer, L::Error> {
    let h = cfg::HIDDEN;
    let shared = ti < cfg::SHARED_LAYERS;
    let idx = if shared { ti } else { ti - cfg::SHARED_LAYERS };
    let p: &str = if shared {
        "audio_decoder_mtp_shared.layers."
    } else {
        "audio_decoder_mtp.layers."
    };
    let tn = |suffix: &str| format!("{p}{idx}.{suffix}");
    let table = if shared {
        "semantic_embedding.weight"
    } else {
        "codebook_embedding.weight"
    };
    let ff = "transformer_layer.feed_forward.";
    let w1 = tn(&format!("{ff}w1.weight"));
    let w3 = tn(&format!("{ff}w3.weight"));
    Ok(TowerLayer {
        table: l.one(&tn(table), &[cfg::CODEBOOK_SIZE, h])?,
        enorm: l.one(&tn("enorm.weight"), &[h])?,
        hnorm: l.one(&tn("hnorm.weight"), &[h])?,
        eh: l.one(&tn("eh_proj.weight"), &[h, 2 * h])?,
        attn_norm: l.one(&tn("transformer_layer.attention_norm.weight"), &[h])?,
        qkv: l.one(
            &tn("transformer_layer.attention.wqkv.weight"),
            &[cfg::ATTN_PROJ, h],
        )?,
        q_norm: l.one(
            &tn("transformer_layer.attention.q_norm.weight"),
            &[cfg::HEAD_DIM],
        )?,
        k_norm: l.one(
            &tn("transformer_layer.attention.k_norm.weight"),
            &[cfg::HEAD_DIM],
        )?,
        wo: l.one(
            &tn("transformer_layer.attention.wo.weight"),
            &[h, cfg::HEADS * cfg::HEAD_DIM],
        )?,
        ffn_norm: l.one(&tn("transformer_layer.ffn_norm.weight"), &[h])?,
        w13: l.stack(
            &[w1, w3],
            &[cfg::TOWER_FFN, cfg::TOWER_FFN],
            h,
            2 * cfg::TOWER_FFN,
        )?,
        w2: l.one(&tn(&format!("{ff}w2.weight")), &[h, cfg::TOWER_FFN])?,
        final_norm: l.one(&tn("final_layernorm.weight"), &[h])?,
    })
}

/// Codebook head `hi` (codebooks 1..9) (weight_names.zig:149 `head`).
///
/// # Errors
/// The loader's error.
pub fn head<L: Loader>(l: &mut L, hi: usize) -> Result<u64, L::Error> {
    l.one(
        &format!("audio_decoder_mtp.heads.{hi}.weight"),
        &[cfg::CODEBOOK_SIZE, cfg::HIDDEN],
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fmt::Write;

    const PINNED: &str = include_str!("../tests/fixtures/weight_names.txt");

    /// The loader binding both backends pass, one line a read; handles count
    /// from 1, `first` keeps each one's tensor name.
    #[derive(Default)]
    struct Rec {
        out: String,
        first: Vec<String>,
        next: u64,
    }

    impl Rec {
        fn handle(&mut self, name: &str) -> u64 {
            self.first.push(name.to_string());
            self.next += 1;
            self.next
        }

        fn expect_from(&self, h: u64, prefix: &str, suffix: &str) -> Result<(), String> {
            let n = &self.first[(h - 1) as usize];
            let want = format!("{prefix}{suffix}");
            if n != &want {
                return Err(format!("handle {h} holds '{n}', expected '{want}'"));
            }
            Ok(())
        }
    }

    impl Loader for Rec {
        type Error = String;

        fn one(&mut self, name: &str, shape: &[usize]) -> Result<u64, String> {
            write!(self.out, "one {name} {{ ").unwrap();
            for (i, d) in shape.iter().enumerate() {
                if i > 0 {
                    self.out.push_str(", ");
                }
                write!(self.out, "{d}").unwrap();
            }
            self.out.push_str(" }\n");
            Ok(self.handle(name))
        }

        fn stack(
            &mut self,
            parts: &[String],
            rows: &[usize],
            k: usize,
            total_rows: usize,
        ) -> Result<u64, String> {
            write!(self.out, "stack {total_rows}x{k}").unwrap();
            for (name, n) in parts.iter().zip(rows) {
                write!(self.out, " {name}:{n}").unwrap();
            }
            self.out.push('\n');
            Ok(self.handle(&parts[0]))
        }
    }

    fn full(li: usize) -> bool {
        li % 4 == 3
    }

    fn record() -> Result<Rec, String> {
        let mut r = Rec::default();
        let t = top(&mut r)?;
        r.expect_from(t.embed, EMBED, "")?;
        r.expect_from(t.cb_emb, CODEBOOK_EMBEDDINGS, "")?;
        r.expect_from(t.final_norm, FINAL_NORM, "")?;
        writeln!(r.out, "per-backend {LM_HEAD}").unwrap();
        struct Layer {
            in_norm: u64,
            post_norm: u64,
            gdn: Gdn,
            attn: Attn,
            moe_in: u64,
            shared_down: u64,
        }
        impl DenseTarget for Layer {
            fn set_in_norm(&mut self, v: u64) {
                self.in_norm = v;
            }
            fn set_post_norm(&mut self, v: u64) {
                self.post_norm = v;
            }
            fn set_gdn(&mut self, v: Gdn) {
                self.gdn = v;
            }
            fn set_attn(&mut self, v: Attn) {
                self.attn = v;
            }
            fn set_moe_in(&mut self, v: u64) {
                self.moe_in = v;
            }
            fn set_shared_down(&mut self, v: u64) {
                self.shared_down = v;
            }
        }
        for li in 0..cfg::LAYERS {
            let d = dense(&mut r, li, full(li))?;
            let mut l = Layer {
                in_norm: 0,
                post_norm: 0,
                gdn: Gdn::default(),
                attn: Attn::default(),
                moe_in: 0,
                shared_down: 0,
            };
            set_dense(&mut l, d);
            let pre = format!("model.language_model.layers.{li}.");
            r.expect_from(l.in_norm, &pre, "input_layernorm.weight")?;
            r.expect_from(l.post_norm, &pre, "post_attention_layernorm.weight")?;
            r.expect_from(l.moe_in, &pre, "mlp.shared_expert.gate_proj.weight")?;
            r.expect_from(l.shared_down, &pre, "mlp.shared_expert.down_proj.weight")?;
            if full(li) {
                r.expect_from(l.attn.qkv, &pre, "self_attn.q_proj.weight")?;
                r.expect_from(l.attn.q_norm, &pre, "self_attn.q_norm.weight")?;
                r.expect_from(l.attn.k_norm, &pre, "self_attn.k_norm.weight")?;
                r.expect_from(l.attn.o, &pre, "self_attn.o_proj.weight")?;
            } else {
                r.expect_from(l.gdn.proj, &pre, "linear_attn.in_proj_qkv.weight")?;
                r.expect_from(l.gdn.conv, &pre, "linear_attn.conv1d.weight")?;
                r.expect_from(l.gdn.a_log, &pre, "linear_attn.A_log")?;
                r.expect_from(l.gdn.dt_bias, &pre, "linear_attn.dt_bias")?;
                r.expect_from(l.gdn.norm, &pre, "linear_attn.norm.weight")?;
                r.expect_from(l.gdn.out, &pre, "linear_attn.out_proj.weight")?;
            }
        }
        for ti in 0..cfg::TOWER_LAYERS {
            let t = tower(&mut r, ti)?;
            let shared = ti < cfg::SHARED_LAYERS;
            let pre = if shared {
                format!("audio_decoder_mtp_shared.layers.{ti}.")
            } else {
                format!("audio_decoder_mtp.layers.{}.", ti - cfg::SHARED_LAYERS)
            };
            r.expect_from(t.enorm, &pre, "enorm.weight")?;
            r.expect_from(t.hnorm, &pre, "hnorm.weight")?;
            r.expect_from(t.eh, &pre, "eh_proj.weight")?;
            r.expect_from(t.attn_norm, &pre, "transformer_layer.attention_norm.weight")?;
            r.expect_from(t.qkv, &pre, "transformer_layer.attention.wqkv.weight")?;
            r.expect_from(t.q_norm, &pre, "transformer_layer.attention.q_norm.weight")?;
            r.expect_from(t.k_norm, &pre, "transformer_layer.attention.k_norm.weight")?;
            r.expect_from(t.wo, &pre, "transformer_layer.attention.wo.weight")?;
            r.expect_from(t.ffn_norm, &pre, "transformer_layer.ffn_norm.weight")?;
            r.expect_from(t.w13, &pre, "transformer_layer.feed_forward.w1.weight")?;
            r.expect_from(t.w2, &pre, "transformer_layer.feed_forward.w2.weight")?;
            r.expect_from(t.final_norm, &pre, "final_layernorm.weight")?;
            r.expect_from(
                t.table,
                &pre,
                if shared {
                    "semantic_embedding.weight"
                } else {
                    "codebook_embedding.weight"
                },
            )?;
        }
        for hi in 0..cfg::CODEBOOKS - 1 {
            let h = head(&mut r, hi)?;
            r.expect_from(h, &format!("audio_decoder_mtp.heads.{hi}."), "weight")?;
        }
        Ok(r)
    }

    /// Mirrors `weight_names_test.zig:130`: every tensor by name, shape and
    /// order, against the pinned list.
    #[test]
    fn drama_weight_names_every_tensor_by_name_shape_and_order_against_the_pinned_list() {
        let r = record().unwrap();
        assert_eq!(PINNED, r.out);
    }

    /// Mirrors `weight_names_test.zig:151`: expert names in every suffix both
    /// backends read.
    #[test]
    fn drama_weight_names_expert_names_in_every_suffix_both_backends_read() {
        let p = PROJECTIONS;
        assert_eq!(
            "model.language_model.layers.39.mlp.experts.255.down_proj.weight_scale_2",
            expert(39, 255, p[2], "_scale_2")
        );
        assert_eq!(
            "model.language_model.layers.0.mlp.experts.7.up_proj.weight_scale_inv",
            expert(0, 7, p[1], "_scale_inv")
        );
        assert_eq!(
            "model.language_model.layers.3.mlp.experts.1.gate_proj",
            expert_module(3, 1, p[0])
        );
    }
}
