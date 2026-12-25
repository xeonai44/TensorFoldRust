//! The RADIO tower's and projector's tensors as stored (bf16) in one device allocation:
//! the host layout planner.
//!
//! Port of `zig/src/families/radio/weights.zig` (402 lines, host planning:
//! `Planner.get`, `Planner.take`, `Planner.plan`, `Planner.known`, `ours`, prefixes).
//! The CUDA upload, allocation and recovery path (`load`, `upload`, `open`, `recover`)
//! need a device and are not ported.

use std::collections::BTreeMap;

use tensorfold_safetensors::dtype::DType;

use crate::config::Config;

pub const TOWER_PREFIX: &str = "vision_model.radio_model.model.";
/// Every prefix the image side owns; the rest of these prefixes (video, the conditioner,
/// summary indices) is left unread.
/// Upstream: `weights.zig:11  const prefixes`.
pub const PREFIXES: [&str; 3] = ["vision_model.", "vision_projector.", "mlp1."];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    MissingTensor,
    UnexpectedTensor,
    UnreadTensor,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::MissingTensor => "MissingTensor",
            Error::UnexpectedTensor => "UnexpectedTensor",
            Error::UnreadTensor => "UnreadTensor",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// A header tensor as the planner reads it: its type, shape and stored byte length.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorInfo {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub bytes: usize,
}

impl TensorInfo {
    #[must_use]
    pub fn is(&self, dtype: DType, shape: &[usize]) -> bool {
        self.dtype == dtype && self.shape.as_slice() == shape
    }
}

pub type Header = BTreeMap<String, TensorInfo>;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Layer {
    pub norm1: u64,
    pub norm1_bias: u64,
    pub qkv: u64,
    pub qkv_bias: u64,
    pub proj: u64,
    pub proj_bias: u64,
    pub norm2: u64,
    pub norm2_bias: u64,
    pub fc1: u64,
    pub fc1_bias: u64,
    pub fc2: u64,
    pub fc2_bias: u64,
}

/// One tensor's place in the allocation and where its bytes come from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Piece {
    pub name: String,
    pub dst: u64,
    pub len: usize,
    pub widen: bool,
}

/// The assigned offsets of the host plan; `bytes` is the allocation's size.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Layout {
    pub patch: u64,
    pub video_patch: u64,
    pub table: u64,
    pub cls: u64,
    pub final_norm: u64,
    pub final_bias: u64,
    pub rms: u64,
    pub lin1: u64,
    pub lin2: u64,
    pub layers: Vec<Layer>,
    pub bytes: u64,
}

/// A planned layout and the pieces that fill it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    pub layout: Layout,
    pub pieces: Vec<Piece>,
}

/// Whether `name` belongs to the image side (one of the owned prefixes).
/// Upstream: `weights.zig:212  fn ours`.
#[must_use]
pub fn ours(name: &str) -> bool {
    PREFIXES.iter().any(|p| name.starts_with(p))
}

/// Whether a block tensor is one `plan` places (a layer scale or SwiGLU weight is not).
/// Upstream: `weights.zig:166  fn known`.
#[must_use]
pub fn known_block_tensor(name: &str) -> bool {
    let prefix = format!("{TOWER_PREFIX}blocks.");
    let Some(rest) = name.strip_prefix(&prefix) else {
        return false;
    };
    let Some((_, suffix)) = rest.split_once('.') else {
        return false;
    };
    const PARTS: [&str; 12] = [
        "norm1.weight",
        "norm1.bias",
        "attn.qkv.weight",
        "attn.qkv.bias",
        "attn.proj.weight",
        "attn.proj.bias",
        "norm2.weight",
        "norm2.bias",
        "mlp.fc1.weight",
        "mlp.fc1.bias",
        "mlp.fc2.weight",
        "mlp.fc2.bias",
    ];
    PARTS.contains(&suffix)
}

struct Planner<'a> {
    header: &'a Header,
    pieces: Vec<Piece>,
    bytes: u64,
}

impl Planner<'_> {
    fn get(&self, name: &str, shape: &[usize]) -> Result<&TensorInfo, Error> {
        let t = self.header.get(name).ok_or(Error::MissingTensor)?;
        if !t.is(DType::BF16, shape) {
            return Err(Error::UnexpectedTensor);
        }
        Ok(t)
    }

    /// Places `name` (an offset from the allocation's start), f32 when `widen`.
    /// Upstream: `weights.zig:110  fn take`.
    fn take(&mut self, name: String, shape: &[usize], widen: bool) -> Result<u64, Error> {
        let t = self.get(&name, shape)?;
        let at = self.bytes.next_multiple_of(256);
        let len = t.bytes;
        self.pieces.push(Piece {
            name: name.clone(),
            dst: at,
            len,
            widen,
        });
        self.bytes = at + len as u64 * if widen { 2 } else { 1 };
        Ok(at)
    }

    fn plan(&mut self, c: &Config) -> Result<Layout, Error> {
        let h = c.hidden;
        let mut l = Layout {
            patch: self.take(
                format!("{TOWER_PREFIX}patch_generator.embedder.weight"),
                &[h, c.patch_width()],
                false,
            )?,
            video_patch: if c.video_temporal > 0 {
                self.take(
                    format!("{TOWER_PREFIX}patch_generator.video_embedder.weight"),
                    &[h, c.video_width()],
                    false,
                )?
            } else {
                0
            },
            table: self.take(
                format!("{TOWER_PREFIX}patch_generator.pos_embed"),
                &[1, c.side * c.side, h],
                false,
            )?,
            cls: self.take(
                format!("{TOWER_PREFIX}patch_generator.cls_token.token"),
                &[c.prefix, h],
                false,
            )?,
            layers: Vec::with_capacity(c.layers),
            ..Layout::default()
        };
        for i in 0..c.layers {
            let n = |suffix: &str| format!("{TOWER_PREFIX}blocks.{i}.{suffix}");
            let layer = Layer {
                norm1: self.take(n("norm1.weight"), &[h], false)?,
                norm1_bias: self.take(n("norm1.bias"), &[h], false)?,
                qkv: self.take(n("attn.qkv.weight"), &[3 * h, h], false)?,
                qkv_bias: self.take(n("attn.qkv.bias"), &[3 * h], false)?,
                proj: self.take(n("attn.proj.weight"), &[h, h], false)?,
                proj_bias: self.take(n("attn.proj.bias"), &[h], false)?,
                norm2: self.take(n("norm2.weight"), &[h], false)?,
                norm2_bias: self.take(n("norm2.bias"), &[h], false)?,
                fc1: self.take(n("mlp.fc1.weight"), &[c.ffn, h], false)?,
                fc1_bias: self.take(n("mlp.fc1.bias"), &[c.ffn], false)?,
                fc2: self.take(n("mlp.fc2.weight"), &[h, c.ffn], false)?,
                fc2_bias: self.take(n("mlp.fc2.bias"), &[h], false)?,
            };
            l.layers.push(layer);
        }
        if c.final_norm {
            l.final_norm = self.take(
                "vision_projector.vision_final_layernorm.weight".to_string(),
                &[h],
                false,
            )?;
            l.final_bias = self.take(
                "vision_projector.vision_final_layernorm.bias".to_string(),
                &[h],
                false,
            )?;
        }
        let m = Config::SHUFFLE * Config::SHUFFLE * h;
        l.rms = self.take("mlp1.0.weight".to_string(), &[m], true)?;
        l.lin1 = self.take(
            "mlp1.1.weight".to_string(),
            &[c.projector_hidden, m],
            false,
        )?;
        l.lin2 = self.take(
            "mlp1.3.weight".to_string(),
            &[c.text_hidden, c.projector_hidden],
            false,
        )?;
        for k in self.header.keys() {
            let block_prefix = format!("{TOWER_PREFIX}blocks.");
            if k.starts_with(&block_prefix) && !known_block_tensor(k) {
                return Err(Error::UnreadTensor);
            }
        }
        l.bytes = self.bytes;
        Ok(l)
    }
}

/// Plan the host offsets and pieces for `c` against `header`.
/// Upstream: `weights.zig:132  fn plan`.
pub fn plan(c: &Config, header: &Header) -> Result<Plan, Error> {
    let mut p = Planner {
        header,
        pieces: Vec::new(),
        bytes: 0,
    };
    let layout = p.plan(c)?;
    Ok(Plan {
        layout,
        pieces: p.pieces,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors weights.zig:240 "a layer's tensors are known; a layer scale is not".
    #[test]
    fn a_layers_tensors_are_known_and_a_layer_scale_is_not() {
        assert!(known_block_tensor(&format!(
            "{TOWER_PREFIX}blocks.31.mlp.fc2.bias"
        )));
        assert!(!known_block_tensor(&format!(
            "{TOWER_PREFIX}blocks.3.ls1.gamma"
        )));
    }

    #[test]
    fn the_prefixes_mark_the_image_side_and_leave_other_tensors_alone() {
        assert!(ours("vision_model.radio_model.model.patch_generator.embedder.weight"));
        assert!(ours("vision_projector.vision_final_layernorm.weight"));
        assert!(ours("mlp1.1.weight"));
        assert!(!ours("vision_model_extra"));
        assert!(!ours("language_model.model.embed_tokens.weight"));
    }

    fn config() -> Config {
        Config {
            hidden: 8,
            layers: 2,
            heads: 1,
            ffn: 16,
            eps: 1e-6,
            patch: 16,
            prefix: 10,
            side: 2,
            projector_hidden: 32,
            text_hidden: 12,
            final_norm: true,
            mean: [0.5; 3],
            std: [0.5; 3],
            min_patches: 1024,
            max_patches: 13312,
            max_model_len: 16384,
            image_token: 18,
            video_temporal: 2,
            video_target_patches: 1024,
        }
    }

    fn header(c: &Config) -> Header {
        fn add(h: &mut Header, name: String, shape: Vec<usize>) {
            let mut bytes = 2usize;
            for &d in &shape {
                bytes *= d;
            }
            h.insert(
                name,
                TensorInfo {
                    dtype: DType::BF16,
                    shape,
                    bytes,
                },
            );
        }
        let h = c.hidden;
        let mut out = Header::new();
        add(
            &mut out,
            format!("{TOWER_PREFIX}patch_generator.embedder.weight"),
            vec![h, c.patch_width()],
        );
        add(
            &mut out,
            format!("{TOWER_PREFIX}patch_generator.video_embedder.weight"),
            vec![h, c.video_width()],
        );
        add(
            &mut out,
            format!("{TOWER_PREFIX}patch_generator.pos_embed"),
            vec![1, c.side * c.side, h],
        );
        add(
            &mut out,
            format!("{TOWER_PREFIX}patch_generator.cls_token.token"),
            vec![c.prefix, h],
        );
        for i in 0..c.layers {
            let p = format!("{TOWER_PREFIX}blocks.{i}.");
            for (s, shape) in [
                ("norm1.weight", vec![h]),
                ("norm1.bias", vec![h]),
                ("attn.qkv.weight", vec![3 * h, h]),
                ("attn.qkv.bias", vec![3 * h]),
                ("attn.proj.weight", vec![h, h]),
                ("attn.proj.bias", vec![h]),
                ("norm2.weight", vec![h]),
                ("norm2.bias", vec![h]),
                ("mlp.fc1.weight", vec![c.ffn, h]),
                ("mlp.fc1.bias", vec![c.ffn]),
                ("mlp.fc2.weight", vec![h, c.ffn]),
                ("mlp.fc2.bias", vec![h]),
            ] {
                add(&mut out, format!("{p}{s}"), shape);
            }
        }
        add(
            &mut out,
            "vision_projector.vision_final_layernorm.weight".to_string(),
            vec![h],
        );
        add(
            &mut out,
            "vision_projector.vision_final_layernorm.bias".to_string(),
            vec![h],
        );
        let m = Config::SHUFFLE * Config::SHUFFLE * h;
        add(&mut out, "mlp1.0.weight".to_string(), vec![m]);
        add(
            &mut out,
            "mlp1.1.weight".to_string(),
            vec![c.projector_hidden, m],
        );
        add(
            &mut out,
            "mlp1.3.weight".to_string(),
            vec![c.text_hidden, c.projector_hidden],
        );
        out
    }

    #[test]
    fn the_planner_aligns_offsets_widens_the_projector_norm_and_rejects_unknown_blocks() {
        let c = config();
        let h = header(&c);
        let planned = plan(&c, &h).unwrap();
        assert_eq!(planned.layout.patch, 0);
        assert!(planned.layout.video_patch > 0 && planned.layout.video_patch % 256 == 0);
        assert!(planned.layout.table % 256 == 0);
        assert_eq!(planned.layout.layers.len(), 2);
        assert_eq!(planned.pieces.len(), h.len());
        for p in &planned.pieces {
            assert_eq!(p.dst % 256, 0);
            assert_eq!(p.len, h[&p.name].bytes);
        }
        let rms = planned.pieces.iter().find(|p| p.name == "mlp1.0.weight").unwrap();
        assert!(rms.widen);
        assert_eq!(rms.len, 4 * c.hidden * 2);
        assert_eq!(planned.layout.bytes % 256, 0);
        // the widened norm reserves twice its stored bytes, so the next offset is aligned past that
        let lin1 = planned.layout.lin1;
        assert_eq!(
            lin1,
            (planned.layout.rms + rms.len as u64 * 2).next_multiple_of(256)
        );
        let mut bad = h.clone();
        bad.insert(
            format!("{TOWER_PREFIX}blocks.0.ls1.gamma"),
            TensorInfo {
                dtype: DType::BF16,
                shape: vec![c.hidden],
                bytes: 2 * c.hidden,
            },
        );
        assert_eq!(plan(&c, &bad), Err(Error::UnreadTensor));
        let mut missing = h;
        missing.remove("mlp1.3.weight");
        assert_eq!(plan(&c, &missing), Err(Error::MissingTensor));
    }
}
