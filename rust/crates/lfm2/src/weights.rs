//! LFM2 weights: the checkpoint's bf16 tensors in one allocation, each
//! layer's projections stacked. Host planner only; GPU upload is not ported.
//!
//! Port of `zig/src/families/lfm2/weights.zig` (517 lines, host side:
//! `plan`, `planner`, `place` and `shift`).

use std::collections::BTreeMap;

use tensorfold_safetensors::dtype::DType;

use crate::config::{Config, Kind, Vision};

/// A header entry as the barriers planner reads it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub begin: usize,
    pub end: usize,
}

pub type Header = BTreeMap<String, Entry>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layer {
    pub kind: Kind,
    pub op_norm: u64,
    pub ffn_norm: u64,
    pub up: u64,
    pub down: u64,
    pub proj: u64,
    pub conv: u64,
    pub out: u64,
    pub q_norm: u64,
    pub k_norm: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VisionLayer {
    pub norm1: u64,
    pub norm1_bias: u64,
    pub qkv: u64,
    pub qkv_bias: u64,
    pub out: u64,
    pub out_bias: u64,
    pub norm2: u64,
    pub norm2_bias: u64,
    pub fc1: u64,
    pub fc1_bias: u64,
    pub fc2: u64,
    pub fc2_bias: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisionWeights {
    pub patch: u64,
    pub patch_bias: u64,
    pub position: u64,
    pub layers: Vec<VisionLayer>,
    pub post_norm: u64,
    pub post_norm_bias: u64,
    pub linear_1: u64,
    pub linear_1_bias: u64,
    pub linear_2: u64,
    pub linear_2_bias: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Piece {
    pub name: String,
    pub src: usize,
    pub len: usize,
    pub dst: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Plan {
    pub embed: u64,
    pub norm: u64,
    pub layers: Vec<Layer>,
    pub vision: Option<VisionWeights>,
    pub bytes: u64,
    pub pieces: Vec<Piece>,
}

fn dtype_token(d: DType) -> &'static str {
    match d {
        DType::BF16 => "bf16",
        DType::F32 => "f32",
        DType::F16 => "f16",
        DType::F64 => "f64",
        other => other.as_str(),
    }
}

fn shape_text(shape: &[usize]) -> String {
    let items: Vec<String> = shape.iter().map(usize::to_string).collect();
    format!("{{ {} }}", items.join(", "))
}

enum BuildError {
    Refused,
}

struct Planner<'a> {
    header: &'a Header,
    tower: bool,
    out: Plan,
    part: Part,
    prefix: String,
    problem: &'a mut String,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Part {
    Language,
    Vision,
}

impl Planner<'_> {
    fn refuse(&mut self, text: String) -> BuildError {
        *self.problem = text;
        BuildError::Refused
    }

    fn within(&mut self, prefix: String) {
        self.prefix = prefix;
    }

    fn one(&mut self, suffix: &str, shape: &[usize]) -> Result<u64, BuildError> {
        self.stack(&[(suffix, shape)])
    }

    fn stack(&mut self, parts: &[(&str, &[usize])]) -> Result<u64, BuildError> {
        let at = self.out.bytes.next_multiple_of(256);
        self.out.bytes = at;
        for (suffix, shape) in parts {
            let name = format!("{}{}", self.prefix, suffix);
            let Some(e) = self.header.get(&name) else {
                return Err(match self.part {
                    Part::Language => self.refuse(format!(
                        "the checkpoint has no {name}, which an LFM2 forward needs"
                    )),
                    Part::Vision => self.refuse(format!(
                        "the checkpoint has no {name}, which the LFM2-VL tower needs"
                    )),
                });
            };
            if e.dtype != DType::BF16 {
                return Err(self.refuse(format!(
                    "{name} is stored as {}, and LFM2 d1 reads bf16 weights",
                    dtype_token(e.dtype)
                )));
            }
            if e.shape.as_slice() != *shape {
                return Err(self.refuse(format!(
                    "{name} is shaped {}, and the config needs {}",
                    shape_text(&e.shape),
                    shape_text(shape)
                )));
            }
            self.out.pieces.push(Piece {
                name,
                src: e.begin,
                len: e.end - e.begin,
                dst: self.out.bytes,
            });
            self.out.bytes += (e.end - e.begin) as u64;
        }
        Ok(at)
    }

    fn count(&self, prefixes: &[&str]) -> usize {
        self.header
            .keys()
            .filter(|k| under(k, prefixes))
            .count()
    }

    fn unread(
        &mut self,
        prefixes: &[&str],
        taken: usize,
        what: &str,
    ) -> Result<(), BuildError> {
        let n = self.count(prefixes);
        if n == taken {
            return Ok(());
        }
        let mut left: Vec<&str> = self
            .header
            .keys()
            .filter(|k| {
                under(k, prefixes)
                    && !self.out.pieces.iter().any(|p| p.name == **k)
            })
            .map(String::as_str)
            .collect();
        left.sort_unstable();
        let shown = left.iter().take(4).copied().collect::<Vec<_>>().join(", ");
        Err(self.refuse(format!("{} {what}: {shown}", left.len())))
    }

    fn build(&mut self, cfg: &Config) -> Result<(), BuildError> {
        if self.count(&["model.language_model.", "model.layers.", "model.embed"]) == 0 {
            return Err(self.refuse(
                "no language-model tensors in this checkpoint (a complete d1 checkpoint is needed)"
                    .to_string(),
            ));
        }
        let pre = if self.count(&["model.language_model."]) != 0 {
            "model.language_model."
        } else {
            "model."
        };
        let h = cfg.hidden;
        let f = cfg.ffn;
        self.within(pre.to_string());
        self.out.embed = self.one("embed_tokens.weight", &[cfg.vocab, h])?;
        self.out.norm = self.one("embedding_norm.weight", &[h])?;
        let mut layers = Vec::with_capacity(cfg.layers.len());
        for (i, &kind) in cfg.layers.iter().enumerate() {
            self.within(format!("{pre}layers.{i}."));
            let op_norm = self.one("operator_norm.weight", &[h])?;
            let ffn_norm = self.one("ffn_norm.weight", &[h])?;
            let up = self.stack(&[
                ("feed_forward.w1.weight", &[f, h]),
                ("feed_forward.w3.weight", &[f, h]),
            ])?;
            let down = self.one("feed_forward.w2.weight", &[h, f])?;
            let mut l = Layer {
                kind,
                op_norm,
                ffn_norm,
                up,
                down,
                proj: 0,
                conv: 0,
                out: 0,
                q_norm: 0,
                k_norm: 0,
            };
            match kind {
                Kind::Conv => {
                    l.proj = self.one("conv.in_proj.weight", &[3 * h, h])?;
                    l.out = self.one("conv.out_proj.weight", &[h, h])?;
                    l.conv = self.one("conv.conv.weight", &[h, 1, cfg.taps])?;
                }
                Kind::Attention => {
                    let q = cfg.heads * cfg.dim;
                    let kv = cfg.kv_heads * cfg.dim;
                    l.proj = self.stack(&[
                        ("self_attn.q_proj.weight", &[q, h]),
                        ("self_attn.k_proj.weight", &[kv, h]),
                        ("self_attn.v_proj.weight", &[kv, h]),
                    ])?;
                    l.out = self.one("self_attn.out_proj.weight", &[h, q])?;
                    l.q_norm = self.one("self_attn.q_layernorm.weight", &[cfg.dim])?;
                    l.k_norm = self.one("self_attn.k_layernorm.weight", &[cfg.dim])?;
                }
            }
            layers.push(l);
        }
        self.out.layers = layers;
        let taken = self.out.pieces.len();
        self.unread(
            &["model.language_model.", "model.layers.", "model.embed"],
            taken,
            "language tensor(s) the LFM2 kernels do not read",
        )?;
        if let Some(v) = &cfg.vision {
            if self.tower {
                self.out.vision = Some(self.vision_build(cfg, v)?);
            }
        }
        Ok(())
    }

    fn vision_build(
        &mut self,
        cfg: &Config,
        v: &Vision,
    ) -> Result<VisionWeights, BuildError> {
        self.part = Part::Vision;
        const PROJECTOR: &str = "model.multi_modal_projector.";
        for prefix in ["model.vision_tower.", PROJECTOR] {
            for (k, e) in self.header {
                if k.starts_with(prefix) && e.dtype != DType::BF16 {
                    let short = k[prefix.len()..].to_string();
                    return Err(self.refuse(format!(
                        "{short} is stored as {}, and the LFM2-VL tower reads bf16 weights",
                        dtype_token(e.dtype)
                    )));
                }
            }
        }
        if self.count(&["model.vision_tower."]) == 0 {
            return Err(self.refuse(
                "no vision tower tensors in this checkpoint, which its config's vision_config needs"
                    .to_string(),
            ));
        }
        let tower = if self.count(&["model.vision_tower.vision_model."]) != 0 {
            "model.vision_tower.vision_model."
        } else {
            "model.vision_tower."
        };
        let h = v.hidden;
        let f = v.ffn;
        self.within(tower.to_string());
        let patch = self.one(
            "embeddings.patch_embedding.weight",
            &[h, v.channels * v.patch * v.patch],
        )?;
        let patch_bias = self.one("embeddings.patch_embedding.bias", &[h])?;
        let position = self.one("embeddings.position_embedding.weight", &[v.num_patches, h])?;
        let mut layers = Vec::with_capacity(v.layers);
        for i in 0..v.layers {
            self.within(format!("{tower}encoder.layers.{i}."));
            let norm1 = self.one("layer_norm1.weight", &[h])?;
            let norm1_bias = self.one("layer_norm1.bias", &[h])?;
            let qkv = self.stack(&[
                ("self_attn.q_proj.weight", &[h, h]),
                ("self_attn.k_proj.weight", &[h, h]),
                ("self_attn.v_proj.weight", &[h, h]),
            ])?;
            let qkv_bias = self.stack(&[
                ("self_attn.q_proj.bias", &[h]),
                ("self_attn.k_proj.bias", &[h]),
                ("self_attn.v_proj.bias", &[h]),
            ])?;
            let out = self.one("self_attn.out_proj.weight", &[h, h])?;
            let out_bias = self.one("self_attn.out_proj.bias", &[h])?;
            let norm2 = self.one("layer_norm2.weight", &[h])?;
            let norm2_bias = self.one("layer_norm2.bias", &[h])?;
            let fc1 = self.one("mlp.fc1.weight", &[f, h])?;
            let fc1_bias = self.one("mlp.fc1.bias", &[f])?;
            let fc2 = self.one("mlp.fc2.weight", &[h, f])?;
            let fc2_bias = self.one("mlp.fc2.bias", &[h])?;
            layers.push(VisionLayer {
                norm1,
                norm1_bias,
                qkv,
                qkv_bias,
                out,
                out_bias,
                norm2,
                norm2_bias,
                fc1,
                fc1_bias,
                fc2,
                fc2_bias,
            });
        }
        self.within(tower.to_string());
        let post_norm = self.one("post_layernorm.weight", &[h])?;
        let post_norm_bias = self.one("post_layernorm.bias", &[h])?;
        self.within(PROJECTOR.to_string());
        let taken = self.out.pieces.len();
        let merged = h * v.downsample * v.downsample;
        let w = VisionWeights {
            patch,
            patch_bias,
            position,
            layers,
            post_norm,
            post_norm_bias,
            linear_1: self.one("linear_1.weight", &[v.projector_hidden, merged])?,
            linear_1_bias: self.one("linear_1.bias", &[v.projector_hidden])?,
            linear_2: self.one("linear_2.weight", &[cfg.hidden, v.projector_hidden])?,
            linear_2_bias: self.one("linear_2.bias", &[cfg.hidden])?,
        };
        let now = self.out.pieces.len();
        self.unread(
            &[PROJECTOR],
            now - taken,
            "projector tensor(s) the LFM2-VL tower does not read",
        )?;
        Ok(w)
    }
}

fn under(name: &str, prefixes: &[&str]) -> bool {
    prefixes.iter().any(|p| name.starts_with(p))
}

/// Where every tensor `cfg` reads goes (host only; its tower only with
/// `tower`), or `None` with `problem` saying why not.
///
/// Upstream: `weights.zig  pub fn plan`.
pub fn plan(
    cfg: &Config,
    header: &Header,
    tower: bool,
    problem: &mut String,
) -> Option<Plan> {
    let mut p = Planner {
        header,
        tower,
        out: Plan::default(),
        part: Part::Language,
        prefix: String::new(),
        problem,
    };
    match p.build(cfg) {
        Ok(()) => Some(p.out),
        Err(BuildError::Refused) => None,
    }
}

/// Adds `base` to each address field of a layer (`weights.zig  fn place`).
pub fn place(l: &mut Layer, base: u64) {
    for f in [
        &mut l.op_norm,
        &mut l.ffn_norm,
        &mut l.up,
        &mut l.down,
        &mut l.proj,
        &mut l.out,
    ] {
        *f += base;
    }
    match l.kind {
        Kind::Conv => l.conv += base,
        Kind::Attention => {
            l.q_norm += base;
            l.k_norm += base;
        }
    }
}

/// Every field of a vision layer moved by `base` (`weights.zig  fn shift`).
pub fn shift_layer(l: &mut VisionLayer, base: u64) {
    for f in [
        &mut l.norm1,
        &mut l.norm1_bias,
        &mut l.qkv,
        &mut l.qkv_bias,
        &mut l.out,
        &mut l.out_bias,
        &mut l.norm2,
        &mut l.norm2_bias,
        &mut l.fc1,
        &mut l.fc1_bias,
        &mut l.fc2,
        &mut l.fc2_bias,
    ] {
        *f += base;
    }
}

/// Every address field of `w` moved by `base`.
pub fn shift_vision(w: &mut VisionWeights, base: u64) {
    for f in [
        &mut w.patch,
        &mut w.patch_bias,
        &mut w.position,
        &mut w.post_norm,
        &mut w.post_norm_bias,
        &mut w.linear_1,
        &mut w.linear_1_bias,
        &mut w.linear_2,
        &mut w.linear_2_bias,
    ] {
        *f += base;
    }
    for l in &mut w.layers {
        shift_layer(l, base);
    }
}
