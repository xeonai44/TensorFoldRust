//! Kolibri-1's checkpoint tensors by name, each checked for dtype and shape
//! before any upload; nothing may be left over.
//!
//! Port of `zig/src/families/kolibri1/names.zig` (262 lines). The test-only
//! safetensors writer mirrors the upstream helper over a temporary directory.
//! The pinned-checkpoint walk (TF_KOLIBRI_DIR) skips when the directory is
//! unset, as upstream's `return error.SkipZigTest` does.

use tensorfold_core::checkpoint::{Checkpoint, CheckpointError};
use tensorfold_core::quant::fp8;
use tensorfold_safetensors::{DType, Tensor};

use crate::config::Config;

/// The checkpoint's scale block, both ways.
pub const BLOCK: usize = fp8::BLOCK;

/// A block-FP8 projection as stored: e4m3 codes `[n, k]` and fp32 scale_inv
/// `[ceil(n/128), ceil(k/128)]`.
///
/// Upstream: `names.zig:12  pub const Fp8`.
#[derive(Clone, Debug)]
pub struct Fp8<'a> {
    pub w: Tensor<'a>,
    pub s: Tensor<'a>,
}

/// An expert's three projections.
///
/// Upstream: `names.zig:13  pub const Expert`.
#[derive(Clone, Debug)]
pub struct Expert<'a> {
    pub gate: Fp8<'a>,
    pub up: Fp8<'a>,
    pub down: Fp8<'a>,
}

/// An attention projection: block FP8 (Kolibri-1), or bf16 rows with no scales
/// (Kolibri 1.1).
///
/// Upstream: `names.zig:15  pub const Proj`.
#[derive(Clone, Debug)]
pub struct Proj<'a> {
    pub w: Tensor<'a>,
    pub s: Option<Tensor<'a>>,
}

/// One layer's tensors.
///
/// Upstream: `names.zig:17  pub const Layer`.
#[derive(Clone, Debug)]
pub struct Layer<'a> {
    pub input_norm: Tensor<'a>,
    pub q: Proj<'a>,
    /// None: the layer reads another layer's cache (`kv_source_layers`).
    pub k: Option<Proj<'a>>,
    pub v: Option<Proj<'a>>,
    pub q_norm: Tensor<'a>,
    pub k_norm: Option<Tensor<'a>>,
    pub o: Proj<'a>,
    pub post_attn_norm: Tensor<'a>,
    /// post_attention_layernorm: the norm before the MoE, despite its name.
    pub pre_moe_norm: Tensor<'a>,
    /// `[E, D]` bf16; None: a dense layer.
    pub router: Option<Tensor<'a>>,
    /// `[E]` expert_bias.
    pub bias: Option<Tensor<'a>>,
    /// E routed, then the shared expert; a dense layer: its MLP alone.
    pub experts: Vec<Expert<'a>>,
    pub post_moe_norm: Tensor<'a>,
}

/// Every tensor the loader reads, in its order.
///
/// Upstream: `names.zig:33  pub const Map`.
#[derive(Clone, Debug)]
pub struct Map<'a> {
    pub embed: Tensor<'a>,
    pub layers: Vec<Layer<'a>>,
    pub norm: Tensor<'a>,
    pub head: Tensor<'a>,
}

/// Why `map` refused (names.zig's errors plus the checkpoint's).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnsupportedShapes,
    MissingTensor,
    UnexpectedTensor,
    UnusedTensors,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::UnsupportedShapes => "UnsupportedShapes",
            Error::MissingTensor => "MissingTensor",
            Error::UnexpectedTensor => "UnexpectedTensor",
            Error::UnusedTensors => "UnusedTensors",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

impl From<CheckpointError> for Error {
    fn from(e: CheckpointError) -> Error {
        match e {
            CheckpointError::MissingTensor(_) => Error::MissingTensor,
            _ => Error::UnexpectedTensor,
        }
    }
}

fn bf16<'a>(ck: &'a Checkpoint, shape: &[usize], name: &str) -> Result<Tensor<'a>, Error> {
    Ok(ck.expect(name, DType::BF16, shape)?)
}

fn fp8_proj<'a>(ck: &'a Checkpoint, n: usize, k: usize, name: &str) -> Result<Fp8<'a>, Error> {
    // `core.quant.fp8.read`: e4m3 codes [n, k] and fp32 scale_inv blocks.
    let w = ck.expect(
        &format!("{name}.weight"),
        DType::F8E4M3,
        &[n, k],
    )?;
    let s = ck.expect(
        &format!("{name}.weight_scale_inv"),
        DType::F32,
        &[fp8::blocks(n), fp8::blocks(k)],
    )?;
    Ok(Fp8 { w, s })
}

fn proj<'a>(
    ck: &'a Checkpoint,
    c: &Config,
    n: usize,
    k: usize,
    name: &str,
) -> Result<Proj<'a>, Error> {
    if c.v11 {
        return Ok(Proj {
            w: bf16(ck, &[n, k], &format!("{name}.weight"))?,
            s: None,
        });
    }
    let f = fp8_proj(ck, n, k, name)?;
    Ok(Proj { w: f.w, s: Some(f.s) })
}

fn expert<'a>(
    ck: &'a Checkpoint,
    c: &Config,
    width: usize,
    pre: &str,
) -> Result<Expert<'a>, Error> {
    Ok(Expert {
        gate: fp8_proj(ck, width, c.hidden, &format!("{pre}.gate_proj"))?,
        up: fp8_proj(ck, width, c.hidden, &format!("{pre}.up_proj"))?,
        down: fp8_proj(ck, c.hidden, width, &format!("{pre}.down_proj"))?,
    })
}

/// Every tensor the loader reads, in its order; a missing, mistyped or leftover
/// tensor refuses the checkpoint.
///
/// Upstream: `names.zig:80  pub fn map`.
///
/// # Errors
/// [`Error`] naming the refusal.
pub fn map<'a>(ck: &'a Checkpoint, c: &Config) -> Result<Map<'a>, Error> {
    if c.shared_width != c.moe_width {
        return Err(Error::UnsupportedShapes);
    }
    let d = c.hidden;
    let embed = bf16(ck, &[c.vocab, d], "model.embed_tokens.weight")?;
    let mut layers = Vec::with_capacity(c.layers);
    for i in 0..c.layers {
        let dense = c.dense[i];
        let count = if dense { 1 } else { c.experts + 1 };
        let mut ex = Vec::with_capacity(count);
        if dense {
            ex.push(expert(ck, c, c.dense_width, &format!("model.layers.{i}.mlp"))?);
        } else {
            for j in 0..c.experts {
                ex.push(expert(
                    ck,
                    c,
                    c.moe_width,
                    &format!("model.layers.{i}.mlp.experts.{j}"),
                )?);
            }
            ex.push(expert(
                ck,
                c,
                c.moe_width,
                &format!("model.layers.{i}.mlp.shared_experts"),
            )?);
        }
        let qd = c.heads * c.head_dim;
        let kvd = c.kv_heads * c.head_dim;
        let own = c.kv_from[i].is_none(); // a layer reading another's cache has no k, v or k_norm
        let pre = format!("model.layers.{i}.");
        let layer = Layer {
            input_norm: bf16(
                ck,
                &[d],
                &format!("{pre}input_layernorm.weight"),
            )?,
            q: proj(ck, c, qd, d, &format!("{pre}self_attn.q_proj"))?,
            k: if own {
                Some(proj(
                    ck,
                    c,
                    kvd,
                    d,
                    &format!("{pre}self_attn.k_proj"),
                )?)
            } else {
                None
            },
            v: if own {
                Some(proj(
                    ck,
                    c,
                    kvd,
                    d,
                    &format!("{pre}self_attn.v_proj"),
                )?)
            } else {
                None
            },
            q_norm: bf16(
                ck,
                &[c.head_dim],
                &format!("{pre}self_attn.q_norm.weight"),
            )?,
            k_norm: if own {
                Some(bf16(
                    ck,
                    &[c.head_dim],
                    &format!("{pre}self_attn.k_norm.weight"),
                )?)
            } else {
                None
            },
            o: proj(ck, c, d, qd, &format!("{pre}self_attn.o_proj"))?,
            post_attn_norm: bf16(
                ck,
                &[d],
                &format!("{pre}post_attn_norm.weight"),
            )?,
            pre_moe_norm: bf16(
                ck,
                &[d],
                &format!("{pre}post_attention_layernorm.weight"),
            )?,
            router: if dense {
                None
            } else {
                Some(bf16(
                    ck,
                    &[c.experts, d],
                    &format!("{pre}mlp.gate.weight"),
                )?)
            },
            bias: if dense {
                None
            } else {
                Some(bf16(
                    ck,
                    &[c.experts],
                    &format!("{pre}moe.router.expert_bias"),
                )?)
            },
            experts: ex,
            post_moe_norm: bf16(ck, &[d], &format!("{pre}post_ffn_norm.weight"))?,
        };
        layers.push(layer);
    }
    let norm = bf16(ck, &[d], "model.norm.weight")?;
    let head = bf16(ck, &[c.vocab, d], "lm_head.weight")?;
    if ck.unused() != 0 {
        return Err(Error::UnusedTensors);
    }
    Ok(Map {
        embed,
        layers,
        norm,
        head,
    })
}

#[cfg(test)]
mod test_support {
    use super::*;
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    struct Entry {
        name: String,
        dtype: &'static str,
        shape: Vec<usize>,
    }

    fn add_fp8(entries: &mut Vec<Entry>, pre: &str, n: usize, k: usize) {
        entries.push(Entry {
            name: format!("{pre}.weight"),
            dtype: "F8_E4M3",
            shape: vec![n, k],
        });
        entries.push(Entry {
            name: format!("{pre}.weight_scale_inv"),
            dtype: "F32",
            shape: vec![fp8::blocks(n), fp8::blocks(k)],
        });
    }

    fn add_bf(entries: &mut Vec<Entry>, name: String, shape: &[usize]) {
        entries.push(Entry {
            name,
            dtype: "BF16",
            shape: shape.to_vec(),
        });
    }

    /// Mirror of names.zig:134 `writeTiny`: a zero-filled single-file
    /// checkpoint with each entry's dtype and shape.
    pub fn write_tiny(dir: &Path, c: &Config) {
        let mut entries = Vec::new();
        let d = c.hidden;
        add_bf(&mut entries, "model.embed_tokens.weight".into(), &[c.vocab, d]);
        add_bf(&mut entries, "model.norm.weight".into(), &[d]);
        add_bf(&mut entries, "lm_head.weight".into(), &[c.vocab, d]);
        for i in 0..c.layers {
            let p = format!("model.layers.{i}.");
            for n in [
                "input_layernorm",
                "post_attn_norm",
                "post_attention_layernorm",
                "post_ffn_norm",
            ] {
                add_bf(&mut entries, format!("{p}{n}.weight"), &[d]);
            }
            let own = c.kv_from[i].is_none();
            add_bf(
                &mut entries,
                format!("{p}self_attn.q_norm.weight"),
                &[c.head_dim],
            );
            if own {
                add_bf(
                    &mut entries,
                    format!("{p}self_attn.k_norm.weight"),
                    &[c.head_dim],
                );
            }
            let qd = c.heads * c.head_dim;
            let kvd = c.kv_heads * c.head_dim;
            for (x, rows, cols, on) in [
                ("q", qd, d, true),
                ("k", kvd, d, own),
                ("v", kvd, d, own),
                ("o", d, qd, true),
            ] {
                if !on {
                    continue;
                }
                let name = format!("{p}self_attn.{x}_proj");
                if c.v11 {
                    add_bf(&mut entries, format!("{name}.weight"), &[rows, cols]);
                } else {
                    add_fp8(&mut entries, &name, rows, cols);
                }
            }
            if c.dense[i] {
                let e = format!("{p}mlp");
                add_fp8(&mut entries, &format!("{e}.gate_proj"), c.dense_width, d);
                add_fp8(&mut entries, &format!("{e}.up_proj"), c.dense_width, d);
                add_fp8(&mut entries, &format!("{e}.down_proj"), d, c.dense_width);
                continue;
            }
            add_bf(
                &mut entries,
                format!("{p}mlp.gate.weight"),
                &[c.experts, d],
            );
            add_bf(
                &mut entries,
                format!("{p}moe.router.expert_bias"),
                &[c.experts],
            );
            for j in 0..c.experts + 1 {
                let e = if j < c.experts {
                    format!("{p}mlp.experts.{j}")
                } else {
                    format!("{p}mlp.shared_experts")
                };
                add_fp8(&mut entries, &format!("{e}.gate_proj"), c.moe_width, d);
                add_fp8(&mut entries, &format!("{e}.up_proj"), c.moe_width, d);
                add_fp8(&mut entries, &format!("{e}.down_proj"), d, c.moe_width);
            }
        }
        let mut header = String::from("{");
        let mut at = 0usize;
        for (j, e) in entries.iter().enumerate() {
            let mut n: usize = if e.dtype.starts_with("F8") {
                1
            } else if e.dtype.starts_with('B') {
                2
            } else {
                4
            };
            for &x in &e.shape {
                n *= x;
            }
            header.push_str(&format!(
                "{}\"{}\":{{\"dtype\":\"{}\",\"shape\":[",
                if j == 0 { "" } else { "," },
                e.name,
                e.dtype
            ));
            for (i, &x) in e.shape.iter().enumerate() {
                header.push_str(&format!("{}{}", if i == 0 { "" } else { "," }, x));
            }
            header.push_str(&format!("],\"data_offsets\":[{},{}]}}", at, at + n));
            at += n;
        }
        header.push('}');
        let h = header.as_bytes();
        let mut file = vec![0u8; 8 + h.len() + at];
        file[..8].copy_from_slice(&(h.len() as u64).to_le_bytes());
        file[8..8 + h.len()].copy_from_slice(h);
        fs::write(dir.join("model.safetensors"), file).unwrap();
    }

    static NEXT: AtomicU64 = AtomicU64::new(0);

    pub struct TempDir(PathBuf);

    impl TempDir {
        pub fn new() -> TempDir {
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "tensorfold-kolibri1-names-{}-{n}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            TempDir(path)
        }
        pub fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::{write_tiny, TempDir};
    use super::*;

    fn tiny() -> Config {
        Config {
            layers: 2,
            hidden: 256,
            heads: 2,
            kv_heads: 1,
            head_dim: 128,
            vocab: 8,
            experts: 2,
            top_k: 1,
            moe_width: 128,
            shared_width: 128,
            window: 4,
            rope_theta: 1e4,
            eps: 1e-6,
            ..Config::default()
        }
    }

    /// Kolibri 1.1's kinds in three layers: 0 dense and sliding, 1 indexed with
    /// its own cache, 2 indexed on layer 1's.
    fn tiny11() -> Config {
        let mut c = tiny();
        c.layers = 3;
        c.v11 = true;
        c.dense[0] = true;
        c.dense_width = 384;
        c.full[1] = true;
        c.full[2] = true;
        c.kv_from[2] = Some(1);
        c
    }

    /// Upstream: `names.zig:205  test "every tensor of a checkpoint maps, the shared expert last"`.
    #[test]
    fn every_tensor_of_a_checkpoint_maps_the_shared_expert_last() {
        let tmp = TempDir::new();
        let c = tiny();
        write_tiny(tmp.path(), &c);
        let ck = Checkpoint::open(tmp.path()).unwrap();
        let m = map(&ck, &c).unwrap();
        assert_eq!(m.layers[1].experts.len(), 3);
        assert_eq!(m.layers[1].experts[2].down.s.shape[0], 2); // 256 / 128
        assert_eq!(m.layers[0].q.w.dtype, DType::F8E4M3);
    }

    /// Upstream: `names.zig:221  test "the pinned checkpoint (TF_KOLIBRI_DIR): 116,303 tensors, none left over"`.
    /// Adaptation: the env-gated walk skips when TF_KOLIBRI_DIR is unset.
    #[test]
    fn the_pinned_checkpoint_tf_kolibri_dir_116303_tensors_none_left_over() {
        let Ok(dir) = std::env::var("TF_KOLIBRI_DIR") else {
            return;
        };
        let dir = std::path::Path::new(&dir);
        let text = std::fs::read_to_string(dir.join("config.json")).unwrap();
        let config = crate::config::parse(&text, &mut crate::config::Why::default()).unwrap();
        let ck = Checkpoint::open(dir).unwrap();
        let m = map(&ck, &config).unwrap();
        assert_eq!(m.layers[49].experts.len(), 385);
    }

    /// Upstream: `names.zig:244  test "kolibri1_1: bf16 attention, a dense layer's MLP alone, no k, v or k_norm on a layer reading another's cache"`.
    #[test]
    fn kolibri1_1_bf16_attention_a_dense_layers_mlp_alone_no_k_v_or_k_norm_on_a_layer_reading_anothers_cache()
    {
        let tmp = TempDir::new();
        let c = tiny11();
        write_tiny(tmp.path(), &c);
        let ck = Checkpoint::open(tmp.path()).unwrap();
        let m = map(&ck, &c).unwrap();
        assert_eq!(m.layers[1].q.w.dtype, DType::BF16);
        assert!(m.layers[1].q.s.is_none());
        assert!(m.layers[1].k.is_some());
        assert!(m.layers[2].k.is_none() && m.layers[2].k_norm.is_none());
        assert_eq!(m.layers[0].experts.len(), 1);
        assert_eq!(m.layers[0].experts[0].gate.w.dim(0), 384);
        assert!(m.layers[0].router.is_none() && m.layers[1].router.is_some());
        assert_eq!(m.layers[1].experts.len(), 3);
    }

    /// Port-added: mismatched expert widths are refused before any tensor read.
    #[test]
    fn port_added_mismatched_expert_widths_refuse() {
        let tmp = TempDir::new();
        let mut c = tiny();
        c.shared_width = 256;
        write_tiny(tmp.path(), &c);
        let ck = Checkpoint::open(tmp.path()).unwrap();
        assert_eq!(map(&ck, &c).unwrap_err(), Error::UnsupportedShapes);
    }
}
