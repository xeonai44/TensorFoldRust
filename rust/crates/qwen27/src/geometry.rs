//! Dense geometries use the existing runtime projections and fixed attention
//! and DeltaNet head arithmetic.
//!
//! Port of `zig/src/families/qwen27/geometry.zig` (38 lines) and the
//! host-only checks of `geometry_test.zig` (171 lines): the geometry shapes,
//! the full safetensors-header walk and the host `model.supported` size
//! qualification (`qualified_supported`). The tied-head `config.parseTied`
//! switch and `model.rs`'s Metal load path remain gaps.

use crate::config::{Config, Kind};

/// Upstream: `geometry.zig:5  pub const Shape`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub n: usize,
    pub k: usize,
}

/// The two refusals of geometry admission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnqualifiedQwenShape,
    UnqualifiedLayerSchedule,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::UnqualifiedQwenShape => "UnqualifiedQwenShape",
            Error::UnqualifiedLayerSchedule => "UnqualifiedLayerSchedule",
        })
    }
}

impl std::error::Error for Error {}

fn zba_dim(c: &Config) -> usize {
    let heads = if c.split_attention {
        c.ranks as usize * c.v_heads
    } else {
        c.v_heads
    };
    c.gdn_value_dim() + 2 * heads
}

/// The fused serving matrices, including the vocabulary head; no captured
/// per-model projection table is needed.
///
/// Upstream: `geometry.zig:8  pub fn projections`.
#[must_use]
pub fn projections(c: &Config) -> [Shape; 9] {
    [
        Shape {
            n: 2 * c.intermediate,
            k: c.hidden,
        },
        Shape {
            n: c.hidden,
            k: c.intermediate,
        },
        Shape {
            n: c.gdn_qkv_dim(),
            k: c.hidden,
        },
        Shape {
            n: zba_dim(c),
            k: c.hidden,
        },
        Shape {
            n: c.hidden,
            k: c.gdn_value_dim(),
        },
        Shape {
            n: c.q_dim(),
            k: c.hidden,
        },
        Shape {
            n: 2 * c.kv_dim(),
            k: c.hidden,
        },
        Shape {
            n: c.hidden,
            k: c.heads * c.head_dim,
        },
        Shape {
            n: c.vocab,
            k: c.hidden,
        },
    ]
}

/// Sizes are read from config; retain the kernel's head layouts, 64-value
/// input groups and 32-row fused tiles.
///
/// Upstream: `geometry.zig:25  pub fn supported`.
///
/// # Errors
/// [`Error::UnqualifiedQwenShape`] for a shape outside the fixed head
/// arithmetic or projection alignment; [`Error::UnqualifiedLayerSchedule`]
/// for a layer pattern other than every fourth attention.
pub fn supported(c: &Config) -> Result<(), Error> {
    if c.layers == 0
        || c.layers > crate::config::MAX_LAYERS
        || c.head_dim != 256
        || c.dk != 128
        || c.dv != 128
        || c.conv_kernel != 4
        || c.rope_dims != 64
        || c.k_heads == 0
        || c.kv_heads == 0
        || c.heads == 0
        || c.heads % c.kv_heads != 0
        || c.v_heads == 0
        || c.v_heads % c.k_heads != 0
    {
        return Err(Error::UnqualifiedQwenShape);
    }
    if c.hidden == 0
        || c.intermediate == 0
        || c.vocab == 0
        || c.hidden % 64 != 0
        || c.intermediate % 64 != 0
    {
        return Err(Error::UnqualifiedQwenShape);
    }
    for p in projections(c) {
        if p.n == 0
            || p.k == 0
            || p.n > u32::MAX as usize
            || p.k > u32::MAX as usize
            || p.n % 32 != 0
            || p.k % 64 != 0
        {
            return Err(Error::UnqualifiedQwenShape);
        }
    }
    for (i, &kind) in c.kinds[..c.layers].iter().enumerate() {
        let want = if (i + 1) % 4 == 0 {
            Kind::Attention
        } else {
            Kind::Linear
        };
        if kind != want {
            return Err(Error::UnqualifiedLayerSchedule);
        }
    }
    Ok(())
}

/// Qualified dense/routed sizes (upstream `model.zig:318  sizes` and
/// `model.zig:338  supported`): the 27B, 9B, tied 4B, Ornith-1.5-122B and
/// Qwen3.6-35B-A3B shapes before the geometry check.
///
/// Upstream: `model.zig:338  pub fn supported` (host shape half).
///
/// # Errors
/// [`Error::UnqualifiedQwenShape`] outside those qualified sizes,
/// [`Error::UnqualifiedLayerSchedule`] or shape refusals from [`supported`].
pub fn a3b(c: &Config) -> bool {
    c.hidden == 2048
        && c.intermediate == 512
        && c.layers == 40
        && c.heads == 16
        && c.kv_heads == 2
        && c.k_heads == 16
        && c.v_heads == 32
        && c.experts == 256
        && c.top_k == 8
        && c.moe_intermediate == 512
}

pub fn qualified_supported(c: &Config) -> Result<(), Error> {
    let layers = c.physical_layers();
    let dense = (c.hidden == 5120
        && c.intermediate == 17408
        && layers == 64
        && c.heads == 24
        && c.v_heads == 48
        && c.kv_heads == 4)
        || (c.hidden == 4096
            && c.intermediate == 12288
            && layers == 32
            && c.heads == 16
            && c.v_heads == 32
            && c.kv_heads == 4)
        || (c.hidden == 2560
            && c.intermediate == 9216
            && layers == 32
            && c.heads == 16
            && c.v_heads == 32
            && c.kv_heads == 4);
    let dense = dense && c.k_heads == 16 && c.experts == 0;
    let routed = c.hidden == 3072
        && c.intermediate == 1024
        && c.layers == 48
        && c.heads == 32
        && c.kv_heads == 2
        && c.k_heads == 16
        && c.v_heads == 64
        && c.experts == 256
        && c.top_k == 8
        && c.moe_intermediate == 1024;
    if !(dense || routed || a3b(c)) || c.vocab != 248320 {
        return Err(Error::UnqualifiedQwenShape);
    }
    supported(c)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config;
    use crate::projection;

    struct Case {
        h: usize,
        m: usize,
        layers: usize,
        heads: usize,
        vh: usize,
        qkv: usize,
        zba: usize,
        q: usize,
        kv: usize,
    }

    const CASES: [Case; 3] = [
        Case {
            h: 2048,
            m: 6144,
            layers: 24,
            heads: 8,
            vh: 16,
            qkv: 6144,
            zba: 2080,
            q: 4096,
            kv: 512,
        },
        Case {
            h: 4096,
            m: 12288,
            layers: 32,
            heads: 16,
            vh: 32,
            qkv: 8192,
            zba: 4160,
            q: 8192,
            kv: 1024,
        },
        Case {
            h: 5120,
            m: 17408,
            layers: 64,
            heads: 24,
            vh: 48,
            qkv: 10240,
            zba: 6240,
            q: 12288,
            kv: 1024,
        },
    ];

    struct Headers {
        text: String,
        end: usize,
    }

    impl Headers {
        fn tensor(&mut self, name: &str, dtype: &str, dims: &[usize]) {
            let first = self.end;
            let mut len: usize = if dtype == "U32" || dtype == "F32" {
                4
            } else {
                2
            };
            for &d in dims {
                len *= d;
            }
            self.end += len;
            let shape = serde_json::to_string(dims).unwrap();
            self.text.push_str(&format!(
                "{}\"language_model.{name}\":{{\"dtype\":\"{dtype}\",\"shape\":{shape},\"data_offsets\":[{first},{}]}}",
                if first == 0 { "{" } else { "," },
                self.end
            ));
        }

        fn linear(&mut self, name: &str, n: usize, k: usize) {
            for (i, leaf) in ["weight", "scales", "biases"].iter().enumerate() {
                self.tensor(
                    &format!("{name}.{leaf}"),
                    if i == 0 { "U32" } else { "BF16" },
                    &[n, if i == 0 { k / 8 } else { k / 64 }],
                );
            }
        }

        fn build(c: &Case) -> tensorfold_safetensors::Header {
            let mut h = Headers {
                text: String::new(),
                end: 0,
            };
            h.linear("model.embed_tokens", 248320, c.h);
            h.linear("lm_head", 248320, c.h);
            h.tensor("model.norm.weight", "BF16", &[c.h]);
            for i in 0..c.layers {
                let p = format!("model.layers.{i}.");
                for s in ["input_layernorm.weight", "post_attention_layernorm.weight"] {
                    h.tensor(&format!("{p}{s}"), "BF16", &[c.h]);
                }
                for (j, s) in ["gate_proj", "up_proj", "down_proj"].iter().enumerate() {
                    h.linear(
                        &format!("{p}mlp.{s}"),
                        if j == 2 { c.h } else { c.m },
                        if j == 2 { c.m } else { c.h },
                    );
                }
                if i % 4 != 3 {
                    for (j, (s, n)) in [
                        ("in_proj_qkv", c.qkv),
                        ("in_proj_z", c.vh * 128),
                        ("in_proj_b", c.vh),
                        ("in_proj_a", c.vh),
                        ("out_proj", c.h),
                    ]
                    .iter()
                    .enumerate()
                    {
                        h.linear(
                            &format!("{p}linear_attn.{s}"),
                            *n,
                            if j == 4 { c.vh * 128 } else { c.h },
                        );
                    }
                    h.tensor(
                        &format!("{p}linear_attn.conv1d.weight"),
                        "BF16",
                        &[c.qkv, 4, 1],
                    );
                    for s in ["A_log", "dt_bias"] {
                        h.tensor(&format!("{p}linear_attn.{s}"), "F32", &[c.vh]);
                    }
                    h.tensor(&format!("{p}linear_attn.norm.weight"), "BF16", &[128]);
                } else {
                    for (j, (s, n)) in [
                        ("q_proj", c.q),
                        ("k_proj", c.kv),
                        ("v_proj", c.kv),
                        ("o_proj", c.h),
                    ]
                    .iter()
                    .enumerate()
                    {
                        h.linear(
                            &format!("{p}self_attn.{s}"),
                            *n,
                            if j == 3 { c.q / 2 } else { c.h },
                        );
                    }
                    for s in ["q_norm", "k_norm"] {
                        h.tensor(&format!("{p}self_attn.{s}.weight"), "BF16", &[256]);
                    }
                }
            }
            h.text.push('}');
            tensorfold_safetensors::parse_header(&h.text, h.end).unwrap()
        }
    }

    fn check_packed(header: &tensorfold_safetensors::Header, name: &str, n: usize, k: usize) {
        for (i, leaf) in ["weight", "scales", "biases"].iter().enumerate() {
            let t = header
                .get(&format!("language_model.{name}.{leaf}"))
                .unwrap();
            assert_eq!(
                if i == 0 {
                    tensorfold_safetensors::DType::U32
                } else {
                    tensorfold_safetensors::DType::BF16
                },
                t.dtype
            );
            assert_eq!(2, t.shape.len());
            assert_eq!(&[n, if i == 0 { k / 8 } else { k / 64 }], &t.shape[..2]);
        }
    }

    fn config_json(c: &Case) -> String {
        let kinds: Vec<&str> = (0..c.layers)
            .map(|i| {
                if i % 4 == 3 {
                    "full_attention"
                } else {
                    "linear_attention"
                }
            })
            .collect();
        let kinds = serde_json::to_string(&kinds).unwrap();
        format!(
            r#"{{"model_type":"qwen3_5","tie_word_embeddings":false,"text_config":{{"model_type":"qwen3_5_text","tie_word_embeddings":false,"hidden_size":{},"intermediate_size":{},"num_hidden_layers":{},"num_attention_heads":{},"num_key_value_heads":{},"head_dim":256,"vocab_size":248320,"linear_num_key_heads":16,"linear_num_value_heads":{},"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,"eos_token_id":248044,"rms_norm_eps":0.000001,"max_position_embeddings":262144,"full_attention_interval":4,"attention_bias":false,"attn_output_gate":true,"hidden_act":"silu","mamba_ssm_dtype":"float32","layer_types":{kinds},"rope_parameters":{{"rope_type":"default","rope_theta":10000000,"partial_rotary_factor":0.25,"mrope_interleaved":true,"mrope_section":[11,11,10]}}}},"quantization":{{"bits":4,"group_size":64,"mode":"affine"}}}}"#,
            c.h,
            c.m,
            c.layers,
            c.heads,
            c.kv / 256,
            c.vh
        )
    }

    /// Mirrors geometry_test.zig:102: dense geometries at the 2B, 9B and 27B
    /// configs qualify, their projection shapes match, every layer's packed
    /// safetensors header agrees and every split is accepted.
    #[test]
    fn dense_geometry_configs_and_every_layers_projection_shapes_agree() {
        for c in [&CASES[1], &CASES[2], &CASES[0]] {
            let raw = config_json(c);
            let parsed = config::parse(raw.as_bytes(), None).unwrap();
            supported(&parsed).unwrap();
            let header = Headers::build(c);
            check_packed(&header, "model.embed_tokens", parsed.vocab, parsed.hidden);
            check_packed(&header, "lm_head", parsed.vocab, parsed.hidden);
            for i in 0..parsed.layers {
                let p = format!("model.layers.{i}.");
                for (j, s) in ["gate_proj", "up_proj", "down_proj"].iter().enumerate() {
                    check_packed(
                        &header,
                        &format!("{p}mlp.{s}"),
                        if j == 2 {
                            parsed.hidden
                        } else {
                            parsed.intermediate
                        },
                        if j == 2 {
                            parsed.intermediate
                        } else {
                            parsed.hidden
                        },
                    );
                }
                if parsed.kind(i) == Kind::Linear {
                    for (j, (s, n)) in [
                        ("in_proj_qkv", parsed.gdn_qkv_dim()),
                        ("in_proj_z", parsed.gdn_value_dim()),
                        ("in_proj_b", parsed.v_heads),
                        ("in_proj_a", parsed.v_heads),
                        ("out_proj", parsed.hidden),
                    ]
                    .iter()
                    .enumerate()
                    {
                        check_packed(
                            &header,
                            &format!("{p}linear_attn.{s}"),
                            *n,
                            if j == 4 {
                                parsed.gdn_value_dim()
                            } else {
                                parsed.hidden
                            },
                        );
                    }
                } else {
                    for (j, (s, n)) in [
                        ("q_proj", parsed.q_dim()),
                        ("k_proj", parsed.kv_dim()),
                        ("v_proj", parsed.kv_dim()),
                        ("o_proj", parsed.hidden),
                    ]
                    .iter()
                    .enumerate()
                    {
                        check_packed(
                            &header,
                            &format!("{p}self_attn.{s}"),
                            *n,
                            if j == 3 {
                                parsed.heads * parsed.head_dim
                            } else {
                                parsed.hidden
                            },
                        );
                    }
                }
            }
            let shapes = projections(&parsed);
            let Shape { n, k } = shapes[2];
            assert_eq!(Shape { n: c.qkv, k: c.h }, Shape { n, k });
            assert_eq!(Shape { n: c.zba, k: c.h }, shapes[3]);
            assert_eq!(Shape { n: c.q, k: c.h }, shapes[5]);
            for p in shapes {
                projection::split(p.n, p.k).unwrap();
            }
        }
    }

    /// Mirrors geometry_test.zig:130: fixed head arithmetic and projection
    /// alignment still refuse before load.
    #[test]
    fn fixed_head_arithmetic_and_projection_alignment_still_refuse_before_load() {
        let raw = config_json(&CASES[2]);
        let c = config::parse(raw.as_bytes(), None).unwrap();
        let bads: [fn(&mut Config); 8] = [
            |x| x.dk += 1,
            |x| x.dv += 1,
            |x| x.head_dim += 1,
            |x| x.rope_dims += 1,
            |x| x.conv_kernel += 1,
            |x| x.hidden += 1,
            |x| x.intermediate += 1,
            |x| x.vocab += 1,
        ];
        for mutate in bads {
            let mut bad = c.clone();
            mutate(&mut bad);
            assert_eq!(Err(Error::UnqualifiedQwenShape), supported(&bad));
        }
        let mut bad = c;
        bad.kinds[0] = Kind::Attention;
        assert_eq!(Err(Error::UnqualifiedLayerSchedule), supported(&bad));
    }

    /// Upstream geometry_test.zig:145 ("the tied 4B qualifies; the tied
    /// 0.8B keeps main's refusal, and strangers still refuse").
    #[test]
    fn the_tied_4b_qualifies_the_tied_08b_keeps_mains_refusal_and_strangers_still_refuse() {
        fn shape(
            h: usize,
            m: usize,
            layers: usize,
            heads: usize,
            kv: usize,
            vh: usize,
            tied: bool,
        ) -> Result<(), Error> {
            let tie = if tied {
                ",\"tie_word_embeddings\":true"
            } else {
                ""
            };
            let json = format!(
                r#"{{"model_type":"qwen3_5","text_config":{{"model_type":"qwen3_5_text","hidden_size":{h},"intermediate_size":{m},"num_hidden_layers":{layers},"num_attention_heads":{heads},"num_key_value_heads":{kv},"head_dim":256,"vocab_size":248320{tie},"linear_num_key_heads":16,"linear_num_value_heads":{vh},"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,"partial_rotary_factor":0.25,"eos_token_id":248044}}}}"#
            );
            let c = config::parse_tied(json.as_bytes(), None, true).unwrap();
            qualified_supported(&c)
        }
        shape(5120, 17408, 64, 24, 4, 48, false).unwrap();
        shape(4096, 12288, 32, 16, 4, 32, false).unwrap();
        shape(2560, 9216, 32, 16, 4, 32, true).unwrap();
        assert_eq!(
            Err(Error::UnqualifiedQwenShape),
            shape(2560, 9216, 32, 16, 2, 32, false)
        );
        assert_eq!(
            Err(Error::UnqualifiedQwenShape),
            shape(1024, 3584, 24, 8, 4, 16, false)
        );
        assert_eq!(
            Err(Error::UnqualifiedQwenShape),
            shape(4096, 12288, 64, 16, 4, 32, false)
        );
        assert_eq!(
            Err(Error::UnqualifiedQwenShape),
            shape(5120, 17408, 64, 24, 4, 32, false)
        );
    }

    /// Upstream model.zig:355 ("the qualified shapes: the dense 27B,
    /// Ornith-1.5-122B and Qwen3.6-35B-A3B; a 35B of other widths is refused").
    #[test]
    fn the_qualified_shapes_admit_the_dense_27b_ornith_and_a3b() {
        let a3b_json = r#"{"model_type":"qwen3_5_moe","text_config":{"model_type":"qwen3_5_moe_text","hidden_size":2048,
"moe_intermediate_size":512,"shared_expert_intermediate_size":512,"num_experts":256,"num_experts_per_tok":8,
"num_hidden_layers":40,"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"vocab_size":248320,
"linear_num_key_heads":16,"linear_num_value_heads":32,"linear_key_head_dim":128,"linear_value_head_dim":128,
"linear_conv_kernel_dim":4,"partial_rotary_factor":0.25,"attn_output_gate":true,"eos_token_id":248044}}"#;
        let mut c = config::parse(a3b_json.as_bytes(), None).unwrap();
        qualified_supported(&c).unwrap();
        assert!(a3b(&c));
        c.moe_intermediate = 1024;
        assert!(!a3b(&c));
        assert_eq!(Err(Error::UnqualifiedQwenShape), qualified_supported(&c));
        c.moe_intermediate = 512;
        c.top_k = 10;
        assert_eq!(Err(Error::UnqualifiedQwenShape), qualified_supported(&c));
    }
}
