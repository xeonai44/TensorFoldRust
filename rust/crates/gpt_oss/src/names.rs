//! The checkpoint's complete tensor namespace, stored dtypes and physical
//! shapes; no data conversion.
//!
//! Port of `zig/src/families/gpt_oss/names.zig` (136 lines).

use crate::config::{Config, Why};
use tensorfold_safetensors::{DType, Header};

/// Why the tensor map was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadGptOssTensor,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadGptOssTensor")
    }
}

impl std::error::Error for Error {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Embed,
    FinalNorm,
    Head,
    AttnNorm,
    MlpNorm,
    Q,
    QBias,
    K,
    KBias,
    V,
    VBias,
    O,
    OBias,
    Sink,
    Router,
    RouterBias,
    GateUpBlocks,
    GateUpScales,
    GateUpBias,
    DownBlocks,
    DownScales,
    DownBias,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Spec {
    pub role: Role,
    pub layer: Option<u32>,
    pub dtype: DType,
    pub rank: u8,
    pub shape: [usize; 4],
}

const GLOBALS: [(&str, Role); 3] = [
    ("model.embed_tokens.weight", Role::Embed),
    ("model.norm.weight", Role::FinalNorm),
    ("lm_head.weight", Role::Head),
];

const PARTS: [(&str, Role); 19] = [
    ("input_layernorm.weight", Role::AttnNorm),
    ("post_attention_layernorm.weight", Role::MlpNorm),
    ("self_attn.q_proj.weight", Role::Q),
    ("self_attn.q_proj.bias", Role::QBias),
    ("self_attn.k_proj.weight", Role::K),
    ("self_attn.k_proj.bias", Role::KBias),
    ("self_attn.v_proj.weight", Role::V),
    ("self_attn.v_proj.bias", Role::VBias),
    ("self_attn.o_proj.weight", Role::O),
    ("self_attn.o_proj.bias", Role::OBias),
    ("self_attn.sinks", Role::Sink),
    ("mlp.router.weight", Role::Router),
    ("mlp.router.bias", Role::RouterBias),
    ("mlp.experts.gate_up_proj_blocks", Role::GateUpBlocks),
    ("mlp.experts.gate_up_proj_scales", Role::GateUpScales),
    ("mlp.experts.gate_up_proj_bias", Role::GateUpBias),
    ("mlp.experts.down_proj_blocks", Role::DownBlocks),
    ("mlp.experts.down_proj_scales", Role::DownScales),
    ("mlp.experts.down_proj_bias", Role::DownBias),
];

fn spec(c: &Config, role: Role, layer: Option<u32>) -> Spec {
    let h = c.hidden as usize;
    let i = c.intermediate as usize;
    let e = c.experts as usize;
    let dims: Vec<usize> = match role {
        Role::Embed | Role::Head => vec![c.vocab as usize, h],
        Role::FinalNorm | Role::AttnNorm | Role::MlpNorm | Role::OBias => vec![h],
        Role::Q => vec![c.q_width() as usize, h],
        Role::QBias => vec![c.q_width() as usize],
        Role::K | Role::V => vec![c.kv_width() as usize, h],
        Role::KBias | Role::VBias => vec![c.kv_width() as usize],
        Role::O => vec![h, c.q_width() as usize],
        Role::Sink => vec![c.heads as usize],
        Role::Router => vec![e, h],
        Role::RouterBias => vec![e],
        Role::GateUpBlocks => vec![e, i * 2, h / 32, 16],
        Role::GateUpScales => vec![e, i * 2, h / 32],
        Role::GateUpBias => vec![e, i * 2],
        Role::DownBlocks => vec![e, h, i / 32, 16],
        Role::DownScales => vec![e, h, i / 32],
        Role::DownBias => vec![e, h],
    };
    let dtype = match role {
        Role::GateUpBlocks
        | Role::GateUpScales
        | Role::DownBlocks
        | Role::DownScales => DType::U8,
        _ => DType::BF16,
    };
    let mut shape = [1usize; 4];
    shape[..dims.len()].copy_from_slice(&dims);
    Spec {
        role,
        layer,
        dtype,
        rank: dims.len() as u8,
        shape,
    }
}

/// Upstream: `names.zig:86  pub fn find`.
#[must_use]
pub fn find(c: &Config, name: &str) -> Option<Spec> {
    for (key, role) in GLOBALS {
        if name == key {
            return Some(spec(c, role, None));
        }
    }
    let tail = name.strip_prefix("model.layers.")?;
    let dot = tail.find('.')?;
    let digits = &tail[..dot];
    if digits.is_empty() || (digits.len() > 1 && digits.starts_with('0')) {
        return None;
    }
    if !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let layer: u32 = digits.parse().ok()?;
    if layer >= c.layers {
        return None;
    }
    let leaf = &tail[dot + 1..];
    for (key, role) in PARTS {
        if leaf == key {
            return Some(spec(c, role, Some(layer)));
        }
    }
    None
}

/// All expected names with their spec, in upstream's walk order.
pub fn walk(c: &Config) -> Vec<(String, Spec)> {
    let mut out = Vec::new();
    for (key, role) in GLOBALS {
        out.push((key.to_owned(), spec(c, role, None)));
    }
    for layer in 0..c.layers {
        for (key, role) in PARTS {
            out.push((
                format!("model.layers.{layer}.{key}"),
                spec(c, role, Some(layer)),
            ));
        }
    }
    out
}

fn bad(why: &mut Why, name: &str) -> Error {
    why.set(name);
    Error::BadGptOssTensor
}

/// Upstream: `names.zig:110  pub fn check`.
///
/// # Errors
/// [`Error::BadGptOssTensor`] naming the offending tensor in `why`.
pub fn check(c: &Config, header: &Header, why: &mut Why) -> Result<(), Error> {
    for (name, entry) in header {
        let expected = find(c, name).ok_or_else(|| bad(why, name))?;
        if entry.dtype != expected.dtype
            || entry.shape.len() != expected.rank as usize
            || entry.shape[..] != expected.shape[..expected.rank as usize]
        {
            return Err(bad(why, name));
        }
    }
    for (name, _) in walk(c) {
        if !header.contains_key(&name) {
            return Err(bad(why, &name));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::parse;
    use tensorfold_safetensors::parse_header;

    fn headers() -> Header {
        let jsons: [&str; 3] = [
            include_str!("../fixtures/model-00000-of-00002.safetensors.header.json"),
            include_str!("../fixtures/model-00001-of-00002.safetensors.header.json"),
            include_str!("../fixtures/model-00002-of-00002.safetensors.header.json"),
        ];
        let mut all = Header::new();
        for (json, size) in jsons.into_iter().zip([
            4_792_250_240usize,
            4_798_679_872,
            4_170_334_656,
        ]) {
            let h = parse_header(json, size).unwrap();
            for (key, value) in h {
                assert!(!all.contains_key(&key), "duplicate {key}");
                all.insert(key, value);
            }
        }
        all
    }

    fn load() -> Config {
        parse(
            include_str!("../fixtures/config.json").as_bytes(),
            &mut Why::default(),
        )
        .unwrap()
    }

    /// Mirrors names_test.zig:25.
    #[test]
    fn gpt_oss_tensor_map_accounts_for_every_real_name_dtype_and_dimension() {
        let h = headers();
        let c = load();
        let mut why = Why::default();
        check(&c, &h, &mut why).unwrap();
        assert_eq!(459, h.len());
        let q = find(&c, "model.layers.0.self_attn.q_proj.weight").unwrap();
        assert_eq!(4096, q.shape[0]);
        assert_eq!(2880, q.shape[1]);
        let blocks = find(&c, "model.layers.23.mlp.experts.gate_up_proj_blocks").unwrap();
        assert_eq!(&[32, 5760, 90, 16], &blocks.shape[..blocks.rank as usize]);
        assert_eq!(DType::U8, blocks.dtype);
        assert!(find(&c, "model.layers.24.self_attn.sinks").is_none());
        assert!(find(&c, "model.layers.00.self_attn.sinks").is_none());
        assert!(find(&c, "model.layers.-1.self_attn.sinks").is_none());
    }

    /// Mirrors names_test.zig:44.
    #[test]
    fn gpt_oss_missing_sink_and_malformed_mixed_projections_are_refused_by_tensor_name() {
        let mut h = headers();
        let c = load();
        let mut why = Why::default();
        let sink = "model.layers.0.self_attn.sinks";
        let saved = h.remove(sink).unwrap();
        assert_eq!(
            check(&c, &h, &mut why).unwrap_err(),
            Error::BadGptOssTensor
        );
        assert!(why.text().contains(sink));
        h.insert(sink.to_owned(), saved.clone());
        let key = "model.layers.0.mlp.experts.gate_up_proj_blocks";
        let original = h.get(key).unwrap().clone();
        h.get_mut(key).unwrap().shape[2] = 89;
        assert_eq!(
            check(&c, &h, &mut why).unwrap_err(),
            Error::BadGptOssTensor
        );
        assert!(why.text().contains(key));
        *h.get_mut(key).unwrap() = original.clone();
        h.get_mut(key).unwrap().dtype = DType::BF16;
        assert_eq!(
            check(&c, &h, &mut why).unwrap_err(),
            Error::BadGptOssTensor
        );
        assert!(why.text().contains(key));
        *h.get_mut(key).unwrap() = original;
        h.insert(
            "model.layers.0.mlp.experts.unexpected".to_owned(),
            saved,
        );
        assert_eq!(
            check(&c, &h, &mut why).unwrap_err(),
            Error::BadGptOssTensor
        );
        assert!(why.text().contains("unexpected"));
    }
}
