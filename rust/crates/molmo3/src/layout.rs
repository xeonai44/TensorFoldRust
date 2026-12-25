//! Molmo3's checkpoint tensors: every name, shape and stored dtype,
//! admitted against an index without a GPU.
//!
//! Port of `zig/src/families/molmo3/layout.zig` (181 lines).

use std::collections::BTreeMap;

use tensorfold_safetensors::dtype::DType;

use crate::config;

/// The pinned checkpoint stores every tensor as F32.
pub const STORED: DType = DType::F32;
/// The rows `model.transformer.wte.embedding` holds; `new_embedding` holds the rest of `vocab_size`.
pub const BASE_VOCAB: usize = 151_936;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Group {
    Text,
    Vision,
    Adapter,
    Heads,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tensor {
    pub name: String,
    pub group: Group,
    pub shape: Vec<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Found {
    pub dtype: DType,
    pub shape: Vec<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadMolmo3Text,
    MissingMolmo3Tensor,
    Molmo3TensorShape,
    Molmo3TensorDtype,
    UnexpectedMolmo3Tensor,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::BadMolmo3Text => "BadMolmo3Text",
            Error::MissingMolmo3Tensor => "MissingMolmo3Tensor",
            Error::Molmo3TensorShape => "Molmo3TensorShape",
            Error::Molmo3TensorDtype => "Molmo3TensorDtype",
            Error::UnexpectedMolmo3Tensor => "UnexpectedMolmo3Tensor",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// The first tensor a failed check refused, by name.
#[derive(Clone, Debug)]
pub struct Diag {
    buf: [u8; 160],
    len: usize,
}

impl Default for Diag {
    fn default() -> Self {
        Diag { buf: [0; 160], len: 0 }
    }
}

impl Diag {
    #[must_use]
    pub fn name(&self) -> &str {
        std::str::from_utf8(&self.buf[..self.len]).unwrap_or("")
    }

    fn set(&mut self, text: &str) {
        let mut n = text.len().min(self.buf.len());
        while n > 0 && !text.is_char_boundary(n) {
            n -= 1;
        }
        self.buf[..n].copy_from_slice(&text.as_bytes()[..n]);
        self.len = n;
    }
}

const PINNED_HEADS: &[(&str, &[usize])] = &[
    ("model.build_location_embeddings.weight", &[16, 2560]),
    ("model.build_subpatch_embeddings.bias", &[2560]),
    ("model.build_subpatch_embeddings.weight", &[2560, 512]),
    ("model.loc_q.bias", &[16]),
    ("model.loc_q.weight", &[16, 2560]),
    ("model.mask_affinity.conv.bias", &[128]),
    ("model.mask_affinity.conv.weight", &[128, 2304, 3, 3]),
    ("model.mask_q.bias", &[1056]),
    ("model.mask_q.weight", &[1056, 2560]),
    ("model.patch_k.bias", &[512]),
    ("model.patch_k.weight", &[512, 2560]),
    ("model.patch_q.bias", &[512]),
    ("model.patch_q.weight", &[512, 2560]),
    ("model.subpatch_conv.conv.bias", &[512]),
    ("model.subpatch_conv.conv.weight", &[512, 512, 3, 3]),
    ("model.subpatch_conv.proj.bias", &[512]),
    ("model.subpatch_conv.proj.weight", &[512, 2304, 1, 1]),
    ("model.subpatch_hidden.bias", &[512]),
    ("model.subpatch_hidden.weight", &[512, 2304]),
    ("model.subpatch_loc_k.w_in1.weight", &[2048, 512]),
    ("model.subpatch_loc_k.w_in2.weight", &[2048, 2560]),
    ("model.subpatch_loc_k.w_out.bias", &[1024]),
    ("model.subpatch_loc_k.w_out.weight", &[1024, 1024]),
    ("model.subpatch_pos_embed.proj.bias", &[2304]),
    ("model.subpatch_pos_embed.proj.weight", &[2304, 1536]),
    ("model.subpatch_q.bias", &[512]),
    ("model.subpatch_q.weight", &[512, 2560]),
    ("model.x_norm.weight", &[2560]),
];

fn add(list: &mut Vec<Tensor>, group: Group, prefix: &str, suffix: &str, shape: &[usize]) {
    list.push(Tensor {
        name: format!("{prefix}{suffix}"),
        group,
        shape: shape.to_vec(),
    });
}

/// Every tensor `cfg` implies, in a fixed order.
///
/// Upstream: `layout.zig  pub fn expected`.
pub fn expected(cfg: &config::Config) -> Result<Vec<Tensor>, Error> {
    let mut list = Vec::new();
    let t = &cfg.text;
    if t.vocab <= BASE_VOCAB {
        return Err(Error::BadMolmo3Text);
    }
    let qkv = (t.heads + 2 * t.kv_heads) * t.head_dim;
    add(&mut list, Group::Text, "model.transformer.", "wte.embedding", &[BASE_VOCAB, t.hidden]);
    add(&mut list, Group::Text, "model.transformer.", "wte.new_embedding", &[t.vocab - BASE_VOCAB, t.hidden]);
    add(&mut list, Group::Text, "model.transformer.", "ln_f.weight", &[t.hidden]);
    add(&mut list, Group::Text, "", "lm_head.weight", &[t.vocab, t.hidden]);
    for i in 0..t.layers {
        let p = format!("model.transformer.blocks.{i}.");
        add(&mut list, Group::Text, &p, "attn_norm.weight", &[t.hidden]);
        add(&mut list, Group::Text, &p, "att_proj.weight", &[qkv, t.hidden]);
        add(&mut list, Group::Text, &p, "q_norm.weight", &[t.head_dim]);
        add(&mut list, Group::Text, &p, "k_norm.weight", &[t.head_dim]);
        add(&mut list, Group::Text, &p, "attn_out.weight", &[t.hidden, t.heads * t.head_dim]);
        add(&mut list, Group::Text, &p, "ff_norm.weight", &[t.hidden]);
        add(&mut list, Group::Text, &p, "ff_proj.weight", &[2 * t.intermediate, t.hidden]);
        add(&mut list, Group::Text, &p, "ff_out.weight", &[t.hidden, t.intermediate]);
    }
    let v = &cfg.vision;
    let kv = v.kv_heads * v.head_dim;
    add(&mut list, Group::Vision, "model.vit.", "patch_embedding.weight", &[v.hidden, v.channels * v.patch * v.patch]);
    add(&mut list, Group::Vision, "model.vit.", "patch_embedding.bias", &[v.hidden]);
    add(&mut list, Group::Vision, "model.vit.", "positional_embedding", &[v.positions, v.hidden]);
    for i in 0..v.layers {
        let p = format!("model.vit.transformer.resblocks.{i}.");
        for norm in ["attention_norm", "ffn_norm"] {
            add(&mut list, Group::Vision, &p, &format!("{norm}.weight"), &[v.hidden]);
            add(&mut list, Group::Vision, &p, &format!("{norm}.bias"), &[v.hidden]);
        }
        for (name, width) in [("wq", v.hidden), ("wk", kv), ("wv", kv)] {
            add(&mut list, Group::Vision, &p, &format!("attention.{name}.weight"), &[width, v.hidden]);
            add(&mut list, Group::Vision, &p, &format!("attention.{name}.bias"), &[width]);
        }
        add(&mut list, Group::Vision, &p, "attention.wo.weight", &[v.hidden, v.hidden]);
        add(&mut list, Group::Vision, &p, "attention.wo.bias", &[v.hidden]);
        add(&mut list, Group::Vision, &p, "feed_forward.w1.weight", &[v.intermediate, v.hidden]);
        add(&mut list, Group::Vision, &p, "feed_forward.w1.bias", &[v.intermediate]);
        add(&mut list, Group::Vision, &p, "feed_forward.w2.weight", &[v.hidden, v.intermediate]);
        add(&mut list, Group::Vision, &p, "feed_forward.w2.bias", &[v.hidden]);
    }
    let ad = &cfg.adapter;
    let features = ad.feature_layers.len() * v.hidden;
    let pool = "model.connector.image_pooling_2d.";
    add(&mut list, Group::Adapter, pool, "wq.weight", &[ad.heads * ad.head_dim, features]);
    add(&mut list, Group::Adapter, pool, "wq.bias", &[ad.heads * ad.head_dim]);
    add(&mut list, Group::Adapter, pool, "wk.weight", &[ad.kv_heads * ad.head_dim, features]);
    add(&mut list, Group::Adapter, pool, "wk.bias", &[ad.kv_heads * ad.head_dim]);
    add(&mut list, Group::Adapter, pool, "wv.weight", &[ad.kv_heads * ad.head_dim, features]);
    add(&mut list, Group::Adapter, pool, "wv.bias", &[ad.kv_heads * ad.head_dim]);
    add(&mut list, Group::Adapter, "model.connector.", "positional_embeddings.bias", &[ad.pooling_positions, features]);
    add(&mut list, Group::Adapter, "model.connector.image_projector.", "w1.weight", &[ad.intermediate, ad.hidden]);
    add(&mut list, Group::Adapter, "model.connector.image_projector.", "w3.weight", &[ad.intermediate, ad.hidden]);
    add(&mut list, Group::Adapter, "model.connector.image_projector.", "w2.weight", &[ad.text_hidden, ad.intermediate]);
    for (name, shape) in PINNED_HEADS {
        add(&mut list, Group::Heads, "", name, shape);
    }
    Ok(list)
}

fn note(diag: Option<&mut Diag>, name: &str) {
    if let Some(d) = diag {
        d.set(name);
    }
}

/// Checks `entries` hold exactly `cfg`'s tensors.
///
/// Upstream: `layout.zig  pub fn check`.
pub fn check(
    cfg: &config::Config,
    entries: &BTreeMap<String, Found>,
    mut diag: Option<&mut Diag>,
) -> Result<(), Error> {
    let want = expected(cfg)?;
    let names: BTreeMap<&str, ()> = want.iter().map(|t| (t.name.as_str(), ())).collect();
    for t in &want {
        let Some(found) = entries.get(&t.name) else {
            note(diag.as_deref_mut(), &t.name);
            return Err(Error::MissingMolmo3Tensor);
        };
        if found.shape != t.shape {
            note(diag.as_deref_mut(), &t.name);
            return Err(Error::Molmo3TensorShape);
        }
        if found.dtype != STORED {
            note(diag.as_deref_mut(), &t.name);
            return Err(Error::Molmo3TensorDtype);
        }
    }
    for name in entries.keys() {
        if !names.contains_key(name.as_str()) {
            note(diag, name);
            return Err(Error::UnexpectedMolmo3Tensor);
        }
    }
    Ok(())
}
