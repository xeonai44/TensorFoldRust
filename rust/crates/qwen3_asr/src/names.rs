//! Every tensor a Qwen3-ASR checkpoint stores, by name and shape from its
//! config: all bf16, none left unread.
//!
//! Port of `zig/src/families/qwen3_asr/names.zig` (134 lines).

use crate::config::{Audio, Config, Text};

/// Upstream: `names.zig:5` .. `names.zig:7`.
pub const TOWER: &str = "thinker.audio_tower.";
pub const LM: &str = "thinker.model.";
pub const HEAD: &str = "thinker.lm_head.weight";

/// A wanted tensor: name, rank and the leading dimensions.
/// Upstream: `names.zig:9  pub const Want`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Want {
    pub name: String,
    pub rank: u8,
    pub shape: [usize; 4],
}

fn put(list: &mut Vec<Want>, name: String, shape: &[usize]) {
    let mut w = Want {
        name,
        rank: shape.len() as u8,
        shape: [0; 4],
    };
    w.shape[..shape.len()].copy_from_slice(shape);
    list.push(w);
}

/// The audio tower's tensors.
/// Upstream: `names.zig:22  fn towerNames`.
fn tower_names(list: &mut Vec<Want>, a: Audio) {
    let k = crate::config::CONV_TAPS;
    put(
        list,
        format!("{TOWER}conv2d1.weight"),
        &[a.conv, 1, k, k],
    );
    for n in ["conv2d2.weight", "conv2d3.weight"] {
        put(list, format!("{TOWER}{n}"), &[a.conv, a.conv, k, k]);
    }
    for n in ["conv2d1.bias", "conv2d2.bias", "conv2d3.bias"] {
        put(list, format!("{TOWER}{n}"), &[a.conv]);
    }
    put(
        list,
        format!("{TOWER}conv_out.weight"),
        &[a.d, a.conv * a.conv_bins()],
    );
    for i in 0..a.layers {
        let p = format!("{TOWER}layers.{i}.");
        let sq = [a.d, a.d];
        for n in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            put(list, format!("{p}self_attn.{n}.weight"), &sq);
            put(list, format!("{p}self_attn.{n}.bias"), &[a.d]);
        }
        for n in ["self_attn_layer_norm", "final_layer_norm"] {
            for s in [".weight", ".bias"] {
                put(list, format!("{p}{n}{s}"), &[a.d]);
            }
        }
        put(list, format!("{p}fc1.weight"), &[a.ffn, a.d]);
        put(list, format!("{p}fc1.bias"), &[a.ffn]);
        put(list, format!("{p}fc2.weight"), &[a.d, a.ffn]);
        put(list, format!("{p}fc2.bias"), &[a.d]);
    }
    put(list, format!("{TOWER}ln_post.weight"), &[a.d]);
    put(list, format!("{TOWER}ln_post.bias"), &[a.d]);
    put(list, format!("{TOWER}proj1.weight"), &[a.d, a.d]);
    put(list, format!("{TOWER}proj1.bias"), &[a.d]);
    put(list, format!("{TOWER}proj2.weight"), &[a.out, a.d]);
    put(list, format!("{TOWER}proj2.bias"), &[a.out]);
}

/// The language model's tensors, and the stored head.
/// Upstream: `names.zig:51  fn lmNames`.
fn lm_names(list: &mut Vec<Want>, t: Text) {
    let qd = t.heads * t.head_dim;
    let kvd = t.kv_heads * t.head_dim;
    put(
        list,
        format!("{LM}embed_tokens.weight"),
        &[t.vocab, t.hidden],
    );
    put(list, HEAD.to_string(), &[t.vocab, t.hidden]);
    put(list, format!("{LM}norm.weight"), &[t.hidden]);
    for i in 0..t.layers {
        let p = format!("{LM}layers.{i}.");
        let parts: [(&str, &[usize]); 11] = [
            ("input_layernorm.weight", &[t.hidden]),
            ("post_attention_layernorm.weight", &[t.hidden]),
            ("self_attn.q_proj.weight", &[qd, t.hidden]),
            ("self_attn.k_proj.weight", &[kvd, t.hidden]),
            ("self_attn.v_proj.weight", &[kvd, t.hidden]),
            ("self_attn.o_proj.weight", &[t.hidden, qd]),
            ("self_attn.q_norm.weight", &[t.head_dim]),
            ("self_attn.k_norm.weight", &[t.head_dim]),
            ("mlp.gate_proj.weight", &[t.intermediate, t.hidden]),
            ("mlp.up_proj.weight", &[t.intermediate, t.hidden]),
            ("mlp.down_proj.weight", &[t.hidden, t.intermediate]),
        ];
        for (name, shape) in parts {
            put(list, format!("{p}{name}"), shape);
        }
    }
}

/// Every tensor `c` admits; names in the returned list.
/// Upstream: `names.zig:72  pub fn all`.
#[must_use]
pub fn all(c: Config) -> Vec<Want> {
    let mut list = Vec::new();
    tower_names(&mut list, c.audio);
    lm_names(&mut list, c.text);
    list
}

/// A stored tensor as its header names it.
/// Upstream: `names.zig:80  pub const Have`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Have<'a> {
    pub name: &'a str,
    pub bf16: bool,
    pub shape: &'a [usize],
}

/// Validation refusal, with the offending tensor's name.
/// Upstream: `names.zig:83  pub fn validate` errors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Problem {
    pub error: Error,
    pub name: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    DuplicateTensor,
    MissingTensor,
    UnexpectedDtype,
    UnexpectedShape,
    UnexpectedTensor,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::DuplicateTensor => "DuplicateTensor",
            Error::MissingTensor => "MissingTensor",
            Error::UnexpectedDtype => "UnexpectedDtype",
            Error::UnexpectedShape => "UnexpectedShape",
            Error::UnexpectedTensor => "UnexpectedTensor",
        })
    }
}
impl std::error::Error for Error {}

/// Every wanted tensor present once at its shape in bf16, and nothing else stored.
/// Upstream: `names.zig:83  pub fn validate`.
///
/// # Errors
/// [`Problem`] carrying the error and the first problem by name.
pub fn validate(c: Config, have: &[Have<'_>]) -> Result<(), Problem> {
    let mut by: std::collections::HashMap<&str, &Have<'_>> = std::collections::HashMap::new();
    for h in have {
        if by.insert(h.name, h).is_some() {
            return Err(Problem {
                error: Error::DuplicateTensor,
                name: h.name.to_string(),
            });
        }
    }
    let want = all(c);
    for w in &want {
        let Some(h) = by.get(w.name.as_str()) else {
            return Err(Problem {
                error: Error::MissingTensor,
                name: w.name.clone(),
            });
        };
        if !h.bf16 {
            return Err(Problem {
                error: Error::UnexpectedDtype,
                name: w.name.clone(),
            });
        }
        if h.shape != &w.shape[..w.rank as usize] {
            return Err(Problem {
                error: Error::UnexpectedShape,
                name: w.name.clone(),
            });
        }
    }
    if have.len() != want.len() {
        let mut seen = std::collections::HashSet::new();
        for w in &want {
            seen.insert(w.name.as_str());
        }
        for h in have {
            if !seen.contains(h.name) {
                return Err(Problem {
                    error: Error::UnexpectedTensor,
                    name: h.name.to_string(),
                });
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config_0_6b() -> Config {
        Config {
            audio: Audio {
                d: 896,
                layers: 18,
                heads: 14,
                ffn: 3584,
                mels: 128,
                conv: 480,
                out: 1024,
                window: 50,
                window_infer: 800,
                positions: 1500,
                conv_chunks: 500,
            },
            text: Text {
                hidden: 1024,
                layers: 28,
                heads: 16,
                kv_heads: 8,
                head_dim: 128,
                intermediate: 3072,
                vocab: 151936,
                eps: 1e-6,
                theta: 1e6,
                context: 65536,
            },
            audio_token: 151676,
            audio_start: 151669,
            audio_end: 151670,
        }
    }

    /// Mirrors `names.zig:107`.
    #[test]
    fn the_0_6bs_612_tensors() {
        let c = config_0_6b();
        let w = all(c);
        assert_eq!(612, w.len());
        assert_eq!(7680, w[6].shape[1]);
        let mut have: Vec<Have<'_>> = w
            .iter()
            .map(|x| Have {
                name: x.name.as_str(),
                bf16: true,
                shape: &x.shape[..x.rank as usize],
            })
            .collect();
        assert_eq!(validate(c, &have), Ok(()));
        have.push(Have {
            name: "thinker.extra",
            bf16: true,
            shape: &[1],
        });
        assert_eq!(
            validate(c, &have),
            Err(Problem {
                error: Error::UnexpectedTensor,
                name: "thinker.extra".to_string(),
            })
        );
        have[3].bf16 = false;
        assert_eq!(
            validate(c, &have[..w.len()]),
            Err(Problem {
                error: Error::UnexpectedDtype,
                name: w[3].name.clone(),
            })
        );
    }
}
