//! Fixed dense Qwen EXLR8 release shapes, including each release's native
//! BF16 MTP and image tower.
//!
//! Port of `zig/src/families/qwen_shared/exlr8_shapes.zig` (117 lines).

/// One release's text geometry, manifest names and stored trellis widths.
///
/// Upstream: `exlr8_shapes.zig:4  pub const Dims`.
#[derive(Clone, Copy, Debug)]
pub struct Dims {
    pub hidden: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub linear_heads: usize,
    pub qkv: usize,
    pub z: usize,
    pub q: usize,
    pub attn_out: usize,
    pub matrices: usize,
    pub profiles: &'static [&'static str],
    pub widths: &'static [u8],
    pub text_only: bool,
}

/// Qwen3.8-27B bit235: 64 layers, K2 or K3 per matrix.
pub const QWEN27: Dims = Dims {
    hidden: 5120,
    intermediate: 17408,
    layers: 64,
    linear_heads: 48,
    qkv: 10240,
    z: 6144,
    q: 12288,
    attn_out: 6144,
    matrices: 400,
    profiles: &["bit235"],
    widths: &[2, 3],
    text_only: false,
};

/// Ornith-1.5-9B: 32 layers, every matrix stored at K2, K3 and K4, one
/// manifest per width.
pub const ORNITH9B: Dims = Dims {
    hidden: 4096,
    intermediate: 12288,
    layers: 32,
    linear_heads: 32,
    qkv: 8192,
    z: 4096,
    q: 8192,
    attn_out: 4096,
    matrices: 200,
    profiles: &["k2", "k3", "k4"],
    widths: &[2, 3, 4],
    text_only: false,
};

/// Tessa retains only bit215's K2/K3 choices, a packed head and BF16 text
/// tensors.
pub const TESSA: Dims = Dims {
    profiles: &["bit215"],
    widths: &[2, 3],
    text_only: true,
    ..ORNITH9B
};

/// Publisher identity for Tessa's vocabulary file at revision e3d1ebe79b.
pub struct Vocab {
    pub file: &'static str,
    pub sha256: &'static str,
    pub bytes: usize,
}

/// Tessa's vocabulary identity.
///
/// Upstream: `exlr8_shapes.zig:18  pub const tessa_vocab`.
pub const TESSA_VOCAB: Vocab = Vocab {
    file: "dense/exlr8-vocab.safetensors",
    sha256: "fc7a358521939463dd35ebd8385afcd00a64f975ef9b9b301c74969955f0f65d",
    bytes: 2606375888,
};

/// Every release.
pub const ALL: [Dims; 3] = [QWEN27, ORNITH9B, TESSA];

pub const HIDDEN: usize = QWEN27.hidden;
pub const INTERMEDIATE: usize = QWEN27.intermediate;
pub const VOCAB: usize = 248320;
pub const LAYERS: usize = QWEN27.layers;

/// The release whose manifests carry this name, if any.
///
/// Upstream: `exlr8_shapes.zig:29  pub fn byProfile`.
pub fn by_profile(profile: &str) -> Option<usize> {
    ALL.iter().position(|d| d.profiles.contains(&profile))
}

/// Whether `k` is one of the release's stored trellis widths.
///
/// Upstream: `exlr8_shapes.zig:33  pub fn width`.
pub fn width(d: Dims, k: i64) -> bool {
    d.widths.iter().any(|&w| k == i64::from(w))
}

/// Whether `layer` is a linear-attention layer (every fourth is not).
///
/// Upstream: `exlr8_shapes.zig:37  pub fn linear`.
pub fn linear(layer: usize) -> bool {
    (layer + 1) % 4 != 0
}

/// A projection's `[out, in]` shape, if the name is one.
///
/// Upstream: `exlr8_shapes.zig:40  pub fn projection`.
pub fn projection(d: Dims, name: &str, layer: usize) -> Option<[usize; 2]> {
    let table: [(&str, usize, usize); 10] = [
        ("mlp.gate_proj", d.intermediate, d.hidden),
        ("mlp.up_proj", d.intermediate, d.hidden),
        ("mlp.down_proj", d.hidden, d.intermediate),
        ("linear_attn.in_proj_qkv", d.qkv, d.hidden),
        ("linear_attn.in_proj_z", d.z, d.hidden),
        ("linear_attn.out_proj", d.hidden, d.z),
        ("self_attn.q_proj", d.q, d.hidden),
        ("self_attn.k_proj", 1024, d.hidden),
        ("self_attn.v_proj", 1024, d.hidden),
        ("self_attn.o_proj", d.hidden, d.attn_out),
    ];
    for (n, out, input) in table {
        if name == n {
            if name.starts_with("linear_attn.") && !linear(layer) {
                return None;
            }
            if name.starts_with("self_attn.") && linear(layer) {
                return None;
            }
            return Some([out, input]);
        }
    }
    None
}

/// A non-projection weight's shape, if the name is one.
///
/// Upstream: `exlr8_shapes.zig:54  pub fn plainShape`.
pub fn plain_shape(d: Dims, name: &str, layer: usize) -> Option<Vec<usize>> {
    if name == "input_layernorm.weight" || name == "post_attention_layernorm.weight" {
        return Some(vec![d.hidden]);
    }
    if linear(layer) {
        match name {
            "linear_attn.A_log" | "linear_attn.dt_bias" => return Some(vec![d.linear_heads]),
            "linear_attn.norm.weight" => return Some(vec![128]),
            "linear_attn.conv1d.weight" => return Some(vec![d.qkv, 1, 4]),
            "linear_attn.in_proj_a.weight" | "linear_attn.in_proj_b.weight" => {
                return Some(vec![d.linear_heads, d.hidden]);
            }
            _ => {}
        }
    } else if name == "self_attn.q_norm.weight" || name == "self_attn.k_norm.weight" {
        return Some(vec![256]);
    }
    None
}

/// The MTP head's weight shape, if the name is one.
///
/// Upstream: `exlr8_shapes.zig:64  pub fn mtpShape`.
pub fn mtp_shape(d: Dims, name: &str) -> Option<Vec<usize>> {
    if name == "mtp.fc.weight" {
        return Some(vec![d.hidden, 2 * d.hidden]);
    }
    for n in [
        "mtp.norm.weight",
        "mtp.pre_fc_norm_embedding.weight",
        "mtp.pre_fc_norm_hidden.weight",
        "mtp.layers.0.input_layernorm.weight",
        "mtp.layers.0.post_attention_layernorm.weight",
    ] {
        if name == n {
            return Some(vec![d.hidden]);
        }
    }
    let suffix = name.strip_prefix("mtp.layers.0.")?;
    if suffix == "self_attn.q_norm.weight" || suffix == "self_attn.k_norm.weight" {
        return Some(vec![256]);
    }
    let key = suffix.strip_suffix(".weight")?;
    // The projection must exist for this release before its frozen shape is used.
    projection(d, key, 3)?;
    for k in [
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
    ] {
        if key == k {
            return projection(d, k, 3).map(|f| f.to_vec());
        }
    }
    None
}

/// The image tower's weight shape, if the name is one.
///
/// Upstream: `exlr8_shapes.zig:81  pub fn visionShape`.
pub fn vision_shape(d: Dims, name: &str) -> Option<Vec<usize>> {
    const PREFIX: &str = "model.visual.blocks.";
    if let Some(rest) = name.strip_prefix(PREFIX) {
        let dot = rest.find('.')?;
        let id: usize = rest[..dot].parse().ok()?;
        if id >= 27 {
            return None;
        }
        let suffix = &rest[dot + 1..];
        for (row, a, b) in [
            ("attn.proj", 1152usize, 1152usize),
            ("attn.qkv", 3456, 1152),
            ("mlp.linear_fc1", 4304, 1152),
            ("mlp.linear_fc2", 1152, 4304),
        ] {
            if suffix == format!("{row}.weight") {
                return Some(vec![a, b]);
            }
            if suffix == format!("{row}.bias") {
                return Some(vec![a]);
            }
        }
        for n in ["norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias"] {
            if suffix == n {
                return Some(vec![1152]);
            }
        }
        return None;
    }
    let table: [(&str, Vec<usize>); 9] = [
        (
            "model.visual.patch_embed.proj.weight",
            vec![1152, 3, 2, 16, 16],
        ),
        ("model.visual.patch_embed.proj.bias", vec![1152]),
        ("model.visual.pos_embed.weight", vec![2304, 1152]),
        ("model.visual.merger.norm.weight", vec![1152]),
        ("model.visual.merger.norm.bias", vec![1152]),
        ("model.visual.merger.linear_fc1.weight", vec![4608, 4608]),
        ("model.visual.merger.linear_fc1.bias", vec![4608]),
        (
            "model.visual.merger.linear_fc2.weight",
            vec![d.hidden, 4608],
        ),
        ("model.visual.merger.linear_fc2.bias", vec![d.hidden]),
    ];
    table.into_iter().find(|(n, _)| *n == name).map(|(_, s)| s)
}

/// The names beyond the projections: the MTP head's, or the image tower's.
///
/// Upstream: `exlr8_shapes.zig:106  pub fn extraNames`.
pub fn extra_names(mtp: bool) -> Vec<String> {
    let mut names: Vec<String> = Vec::new();
    if mtp {
        names.extend(
            [
                "mtp.fc.weight",
                "mtp.norm.weight",
                "mtp.pre_fc_norm_embedding.weight",
                "mtp.pre_fc_norm_hidden.weight",
                "mtp.layers.0.input_layernorm.weight",
                "mtp.layers.0.post_attention_layernorm.weight",
                "mtp.layers.0.mlp.gate_proj.weight",
                "mtp.layers.0.mlp.up_proj.weight",
                "mtp.layers.0.mlp.down_proj.weight",
                "mtp.layers.0.self_attn.q_proj.weight",
                "mtp.layers.0.self_attn.k_proj.weight",
                "mtp.layers.0.self_attn.v_proj.weight",
                "mtp.layers.0.self_attn.o_proj.weight",
                "mtp.layers.0.self_attn.q_norm.weight",
                "mtp.layers.0.self_attn.k_norm.weight",
            ]
            .map(str::to_string),
        );
    } else {
        for id in 0..27 {
            for suffix in [
                "attn.proj.weight",
                "attn.proj.bias",
                "attn.qkv.weight",
                "attn.qkv.bias",
                "mlp.linear_fc1.weight",
                "mlp.linear_fc1.bias",
                "mlp.linear_fc2.weight",
                "mlp.linear_fc2.bias",
                "norm1.weight",
                "norm1.bias",
                "norm2.weight",
                "norm2.bias",
            ] {
                names.push(format!("model.visual.blocks.{id}.{suffix}"));
            }
        }
        names.extend(
            [
                "model.visual.patch_embed.proj.weight",
                "model.visual.patch_embed.proj.bias",
                "model.visual.pos_embed.weight",
                "model.visual.merger.norm.weight",
                "model.visual.merger.norm.bias",
                "model.visual.merger.linear_fc1.weight",
                "model.visual.merger.linear_fc1.bias",
                "model.visual.merger.linear_fc2.weight",
                "model.visual.merger.linear_fc2.bias",
            ]
            .map(str::to_string),
        );
    }
    names
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk; the port pins the profiles, the per-layer split,
    /// a few shapes and the extra names' sizes.
    #[test]
    fn the_release_shapes_are_whole() {
        assert_eq!(by_profile("bit235"), Some(0));
        assert_eq!(by_profile("k4"), Some(1));
        assert_eq!(by_profile("bit215"), Some(2));
        assert_eq!(by_profile("none"), None);
        const { assert!(TESSA.text_only && !ORNITH9B.text_only) };

        assert!(width(QWEN27, 3) && !width(QWEN27, 4) && width(ORNITH9B, 4));

        assert!(linear(0) && linear(1) && linear(2) && !linear(3));
        assert_eq!(projection(QWEN27, "mlp.gate_proj", 0), Some([17408, 5120]));
        assert_eq!(
            projection(QWEN27, "linear_attn.in_proj_qkv", 0),
            Some([10240, 5120])
        );
        assert_eq!(projection(QWEN27, "linear_attn.in_proj_qkv", 3), None);
        assert_eq!(
            projection(QWEN27, "self_attn.q_proj", 3),
            Some([12288, 5120])
        );
        assert_eq!(projection(QWEN27, "self_attn.q_proj", 0), None);
        assert_eq!(projection(QWEN27, "nope", 0), None);

        assert_eq!(
            plain_shape(QWEN27, "linear_attn.conv1d.weight", 0),
            Some(vec![10240, 1, 4])
        );
        assert_eq!(
            plain_shape(QWEN27, "self_attn.q_norm.weight", 3),
            Some(vec![256])
        );
        assert_eq!(plain_shape(QWEN27, "self_attn.q_norm.weight", 0), None);

        assert_eq!(mtp_shape(QWEN27, "mtp.fc.weight"), Some(vec![5120, 10240]));
        assert_eq!(
            mtp_shape(QWEN27, "mtp.layers.0.self_attn.q_proj.weight"),
            Some(vec![12288, 5120])
        );
        assert_eq!(mtp_shape(QWEN27, "mtp.layers.0.nope.weight"), None);

        assert_eq!(
            vision_shape(QWEN27, "model.visual.blocks.0.attn.qkv.weight"),
            Some(vec![3456, 1152])
        );
        assert_eq!(
            vision_shape(QWEN27, "model.visual.merger.linear_fc2.weight"),
            Some(vec![5120, 4608])
        );
        assert_eq!(
            vision_shape(QWEN27, "model.visual.blocks.27.attn.qkv.weight"),
            None
        );

        assert_eq!(extra_names(true).len(), 15);
        assert_eq!(extra_names(false).len(), 27 * 12 + 9);
    }
}
