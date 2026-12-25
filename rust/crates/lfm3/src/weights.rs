//! Host-only LFM3 text tensor admission; no weights are uploaded and a vision tower is
//! not qualified here.
//!
//! Port of `zig/src/families/lfm3/weights.zig` (139 lines) and `names.zig` (78 lines).

use std::collections::HashSet;

use tensorfold_safetensors::dtype::DType;
use tensorfold_safetensors::Header;

pub use crate::names::{detect, embed_name, module_name, Error as NameError, Module, Namespace};
use crate::config::{
    Config, Kind, Scheme, CONV_TAPS, FP8_BLOCK, HEAD_DIM, HIDDEN, INTERMEDIATE, KV_HEADS,
    LAYERS, QUERY_HEADS, VOCAB,
};

pub const MAX_RANK: usize = 5;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Expected {
    pub name: String,
    pub dtype: DType,
    pub rank: usize,
    pub shape: [usize; MAX_RANK],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Manifest {
    pub namespace: Namespace,
    pub tensors: usize,
    pub bytes: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    MissingTensor,
    TensorDType,
    TensorShape,
    TensorBytes,
    UnexpectedTensor,
    MixedNamespaces,
    UnsupportedQuantization,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::MissingTensor => "MissingTensor",
            Error::TensorDType => "TensorDType",
            Error::TensorShape => "TensorShape",
            Error::TensorBytes => "TensorBytes",
            Error::UnexpectedTensor => "UnexpectedTensor",
            Error::MixedNamespaces => "MixedNamespaces",
            Error::UnsupportedQuantization => "UnsupportedQuantization",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

type Result<T> = std::result::Result<T, Error>;

fn dense(out: &mut Vec<Expected>, name: String, shape: &[usize], dtype: DType) {
    let mut e = Expected {
        name,
        dtype,
        rank: shape.len(),
        shape: [1; MAX_RANK],
    };
    e.shape[..shape.len()].copy_from_slice(shape);
    out.push(e);
}

fn named(out: &mut Vec<Expected>, prefix: &str, suffix: &str, shape: &[usize]) {
    dense(
        out,
        format!("{prefix}{suffix}"),
        shape,
        DType::BF16,
    );
}

fn affine(
    out: &mut Vec<Expected>,
    cfg: &Config,
    prefix: &str,
    suffix: &str,
    n: usize,
    k: usize,
) -> Result<()> {
    if cfg.scheme == Scheme::ModeloptNvfp4 {
        return modelopt(out, prefix, suffix, n, k);
    }
    if cfg.scheme == Scheme::Fp8Block {
        return fp8_block(out, prefix, suffix, n, k);
    }
    let module = format!("{prefix}{suffix}");
    let q = cfg.width(&module);
    if k % usize::from(q.group) != 0 || k * usize::from(q.bits) % 32 != 0 {
        return Err(Error::UnsupportedQuantization);
    }
    dense(
        out,
        format!("{module}.weight"),
        &[n, k * usize::from(q.bits) / 32],
        DType::U32,
    );
    dense(
        out,
        format!("{module}.scales"),
        &[n, k / usize::from(q.group)],
        DType::BF16,
    );
    dense(
        out,
        format!("{module}.biases"),
        &[n, k / usize::from(q.group)],
        DType::BF16,
    );
    Ok(())
}

/// ModelOpt NVFP4: the FFN's codes `[n, k / 2]`, e4m3 scales `[n, k / 16]`, fp32 scalar
/// scales; the rest bf16 `[n, k]`.
fn modelopt(out: &mut Vec<Expected>, prefix: &str, suffix: &str, n: usize, k: usize) -> Result<()> {
    if !suffix.starts_with("feed_forward.") {
        dense(
            out,
            format!("{prefix}{suffix}.weight"),
            &[n, k],
            DType::BF16,
        );
        return Ok(());
    }
    if k % 16 != 0 {
        return Err(Error::UnsupportedQuantization);
    }
    dense(
        out,
        format!("{prefix}{suffix}.weight"),
        &[n, k / 2],
        DType::U8,
    );
    dense(
        out,
        format!("{prefix}{suffix}.weight_scale"),
        &[n, k / 16],
        DType::F8E4M3,
    );
    dense(
        out,
        format!("{prefix}{suffix}.weight_scale_2"),
        &[],
        DType::F32,
    );
    dense(
        out,
        format!("{prefix}{suffix}.input_scale"),
        &[],
        DType::F32,
    );
    Ok(())
}

/// Block FP8: q/k/v/o and the FFN as e4m3 `[n, k]` with bf16 scales `[n / 128, k / 128]`;
/// the rest bf16 `[n, k]`.
fn fp8_block(out: &mut Vec<Expected>, prefix: &str, suffix: &str, n: usize, k: usize) -> Result<()> {
    let quantized = suffix.starts_with("feed_forward.")
        || (suffix.starts_with("self_attn.") && suffix != "self_attn.gate_proj");
    if !quantized {
        dense(
            out,
            format!("{prefix}{suffix}.weight"),
            &[n, k],
            DType::BF16,
        );
        return Ok(());
    }
    let b = FP8_BLOCK;
    if n % b != 0 || k % b != 0 {
        return Err(Error::UnsupportedQuantization);
    }
    dense(
        out,
        format!("{prefix}{suffix}.weight"),
        &[n, k],
        DType::F8E4M3,
    );
    dense(
        out,
        format!("{prefix}{suffix}.weight_scale"),
        &[n / b, k / b],
        DType::BF16,
    );
    Ok(())
}

/// Expected metadata for one text decoder.
/// Upstream: `weights.zig:78  pub fn schema`.
pub fn schema(cfg: &Config, namespace: Namespace) -> Result<Vec<Expected>> {
    let mut out = Vec::new();
    let prefix = namespace.prefix();
    affine(
        &mut out,
        cfg,
        prefix,
        Module::EmbedTokens.path(),
        VOCAB,
        HIDDEN,
    )?;
    named(
        &mut out,
        prefix,
        Module::EmbeddingNorm.path(),
        &[HIDDEN],
    );
    for (i, kind) in cfg.layer_types.iter().enumerate().take(LAYERS) {
        let p = format!("{prefix}layers.{i}.");
        for m in [
            Module::OperatorNorm,
            Module::FfnNorm,
            Module::PostOperatorNorm,
            Module::PostFfnNorm,
        ] {
            named(&mut out, &p, m.path(), &[HIDDEN]);
        }
        affine(&mut out, cfg, &p, Module::W1.path(), INTERMEDIATE, HIDDEN)?;
        affine(&mut out, cfg, &p, Module::W3.path(), INTERMEDIATE, HIDDEN)?;
        affine(&mut out, cfg, &p, Module::W2.path(), HIDDEN, INTERMEDIATE)?;
        if *kind == crate::config::LayerType::Conv {
            affine(
                &mut out,
                cfg,
                &p,
                Module::ConvIn.path(),
                3 * HIDDEN,
                HIDDEN,
            )?;
            affine(
                &mut out,
                cfg,
                &p,
                Module::ConvOut.path(),
                HIDDEN,
                HIDDEN,
            )?;
            // MLX keeps the depthwise kernel as [channels, taps, 1], torch as [channels, 1, taps]
            let taps: &[usize] = if cfg.scheme != Scheme::MlxAffine {
                &[HIDDEN, 1, CONV_TAPS]
            } else {
                &[HIDDEN, CONV_TAPS, 1]
            };
            named(&mut out, &p, Module::Conv.path(), taps);
        } else {
            affine(
                &mut out,
                cfg,
                &p,
                Module::QProj.path(),
                QUERY_HEADS * HEAD_DIM,
                HIDDEN,
            )?;
            affine(
                &mut out,
                cfg,
                &p,
                Module::KProj.path(),
                KV_HEADS * HEAD_DIM,
                HIDDEN,
            )?;
            affine(
                &mut out,
                cfg,
                &p,
                Module::VProj.path(),
                KV_HEADS * HEAD_DIM,
                HIDDEN,
            )?;
            affine(
                &mut out,
                cfg,
                &p,
                Module::OProj.path(),
                HIDDEN,
                QUERY_HEADS * HEAD_DIM,
            )?;
            affine(
                &mut out,
                cfg,
                &p,
                Module::GateProj.path(),
                QUERY_HEADS,
                HIDDEN,
            )?;
            named(&mut out, &p, Module::QNorm.path(), &[HEAD_DIM]);
            named(&mut out, &p, Module::KNorm.path(), &[HEAD_DIM]);
        }
    }
    Ok(out)
}

/// Validate a merged safetensors header; the shared parser must have checked shard byte
/// ranges first.
/// Upstream: `weights.zig:105  pub fn validate`.
pub fn validate(cfg: &Config, header: &Header) -> Result<Manifest> {
    let namespace = match (header.contains_key(&embed_name(Namespace::Bare)), header.contains_key(&embed_name(Namespace::Wrapped))) {
        (true, true) => return Err(Error::MixedNamespaces),
        (false, false) => return Err(Error::MissingTensor),
        (true, false) => Namespace::Bare,
        (false, true) => Namespace::Wrapped,
    };
    let expected = schema(cfg, namespace)?;
    let mut names: HashSet<String> = HashSet::new();
    let mut bytes: usize = 0;
    for e in &expected {
        let actual = header.get(&e.name).ok_or(Error::MissingTensor)?;
        if actual.dtype != e.dtype {
            return Err(Error::TensorDType);
        }
        if actual.shape.len() != e.rank || actual.shape.as_slice() != &e.shape[..e.rank] {
            return Err(Error::TensorShape);
        }
        let mut size = e.dtype.size();
        for &dim in &e.shape[..e.rank] {
            size = size.checked_mul(dim).ok_or(Error::TensorBytes)?;
        }
        if actual.end < actual.start || actual.end - actual.start != size {
            return Err(Error::TensorBytes);
        }
        bytes = bytes.checked_add(size).ok_or(Error::TensorBytes)?;
        names.insert(e.name.clone());
    }
    for name in header.keys() {
        if (name.starts_with("model.") || name.starts_with("language_model."))
            && !names.contains(name)
        {
            return Err(Error::UnexpectedTensor);
        }
    }
    Ok(Manifest {
        namespace,
        tensors: expected.len(),
        bytes,
    })
}

/// The namespaces one shard packs: `None` (all of it) for a text checkpoint or a VL one
/// whose tower `--vision` reads.
/// Upstream: `weights.zig:133  pub fn packs`.
#[must_use]
pub fn packs(kind: Kind, tower: bool) -> Option<&'static [&'static str]> {
    if kind == Kind::Text || tower {
        return None;
    }
    Some(&["language_model.", "model."])
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    use crate::config::{
        parse, Width, FP8, NVFP4, VL,
    };
    use tensorfold_safetensors::Entry;

    fn config(bits: u8, group: u16) -> Config {
        Config {
            quant: crate::config::Quant {
                global: Width { bits, group },
                modules: HashMap::new(),
            },
            ..Config::default()
        }
    }

    fn add_header(cfg: &Config, namespace: Namespace) -> Header {
        let mut h = Header::new();
        let mut offset = 0usize;
        for e in schema(cfg, namespace).unwrap() {
            let mut bytes = e.dtype.size();
            for &d in &e.shape[..e.rank] {
                bytes *= d;
            }
            h.insert(
                e.name,
                Entry {
                    dtype: e.dtype,
                    shape: e.shape[..e.rank].to_vec(),
                    start: offset,
                    end: offset + bytes,
                },
            );
            offset += bytes;
        }
        h
    }

    /// Mirrors weights_test.zig:20 "official text4 tensor count and bytes; both
    /// namespaces and every target bit width".
    #[test]
    fn official_text_tensor_count_and_bytes_for_both_namespaces_and_widths() {
        for bits in [4u8, 6, 8] {
            for namespace in [Namespace::Bare, Namespace::Wrapped] {
                let cfg = config(bits, 64);
                let h = add_header(&cfg, namespace);
                let m = validate(&cfg, &h).unwrap();
                assert_eq!(m.tensors, 594);
                assert_eq!(m.namespace, namespace);
                if bits == 4 {
                    assert_eq!(m.bytes, 973_008_384);
                }
            }
        }
    }

    /// Mirrors weights_test.zig:37 "VL text uses mixed8 embedding with group32 without
    /// admitting its image tower".
    #[test]
    fn vl_text_uses_mixed_embedding_and_ignores_image_tower() {
        let mut cfg = config(4, 32);
        cfg.kind = Kind::VisionLanguage;
        cfg.quant
            .modules
            .insert("embed_tokens".to_string(), Width { bits: 8, group: 32 });
        let mut h = add_header(&cfg, Namespace::Wrapped);
        let embed = h["language_model.model.embed_tokens.weight"].clone();
        assert_eq!(embed.shape[1], 512);
        let gate = &h["language_model.model.layers.2.self_attn.gate_proj.scales"];
        assert_eq!(gate.shape, vec![16, 64]);
        h.insert(
            "vision_tower.unqualified.weight".to_string(),
            Entry {
                dtype: DType::BF16,
                shape: vec![1],
                start: 0,
                end: 2,
            },
        );
        let m = validate(&cfg, &h).unwrap();
        assert_eq!(m.tensors, 594);
        assert_eq!(m.bytes, 1_212_106_240);
    }

    /// Mirrors weights_test.zig:56 "missing head gate, wrong packed width and malformed
    /// convolution are rejected".
    #[test]
    fn missing_head_gate_wrong_width_and_malformed_conv_are_rejected() {
        let keys = [
            "language_model.model.layers.2.self_attn.gate_proj.weight",
            "language_model.model.layers.0.conv.in_proj.weight",
            "language_model.model.layers.0.conv.conv.weight",
            "language_model.model.layers.0.post_operator_norm.weight",
        ];
        for (i, key) in keys.iter().enumerate() {
            let cfg = config(4, 64);
            let mut h = add_header(&cfg, Namespace::Wrapped);
            if i == 0 {
                h.remove(*key);
                assert_eq!(validate(&cfg, &h), Err(Error::MissingTensor));
            } else {
                let entry = h.get_mut(*key).unwrap();
                entry.shape[if i == 3 { 0 } else { 1 }] += 1;
                assert_eq!(validate(&cfg, &h), Err(Error::TensorShape));
            }
        }
    }

    /// Mirrors weights_test.zig:79 "bad dtype, byte range, namespace and unexpected text
    /// tensors are rejected".
    #[test]
    fn bad_dtype_range_namespace_and_unexpected_text_tensors_are_rejected() {
        for mode in 0..4 {
            let cfg = config(4, 64);
            let mut h = add_header(&cfg, Namespace::Wrapped);
            let key = "language_model.model.embed_tokens.weight";
            match mode {
                0 => h.get_mut(key).unwrap().dtype = DType::BF16,
                1 => h.get_mut(key).unwrap().end -= 1,
                2 => {
                    let e = h[key].clone();
                    h.insert("model.embed_tokens.weight".to_string(), e);
                }
                3 => {
                    let e = h[key].clone();
                    h.insert("language_model.lm_head.weight".to_string(), e);
                }
                _ => unreachable!(),
            }
            let want = match mode {
                0 => Error::TensorDType,
                1 => Error::TensorBytes,
                2 => Error::MixedNamespaces,
                3 => Error::UnexpectedTensor,
                _ => unreachable!(),
            };
            assert_eq!(validate(&cfg, &h), Err(want), "mode {mode}");
        }
    }

    /// Mirrors weights_test.zig:103 "module names of both namespaces are names of the
    /// schema".
    #[test]
    fn module_names_of_both_namespaces_are_schema_names() {
        for namespace in [Namespace::Bare, Namespace::Wrapped] {
            let cfg = config(4, 64);
            let names: HashSet<String> = schema(&cfg, namespace)
                .unwrap()
                .into_iter()
                .map(|e| e.name)
                .collect();
            for m in crate::names::ALL_MODULES {
                let layer: Option<usize> = match m {
                    Module::EmbedTokens | Module::EmbeddingNorm => None,
                    Module::ConvIn | Module::ConvOut | Module::Conv => Some(0),
                    Module::QProj
                    | Module::KProj
                    | Module::VProj
                    | Module::OProj
                    | Module::GateProj
                    | Module::QNorm
                    | Module::KNorm => Some(2),
                    _ => Some(23),
                };
                let name = module_name(namespace, layer, m);
                let affine = !name.ends_with(".weight");
                let tensor = if affine {
                    format!("{name}.scales")
                } else {
                    name
                };
                assert!(names.contains(&tensor), "{tensor}");
            }
            assert!(names.contains(&embed_name(namespace)));
            assert_eq!(
                detect(namespace == Namespace::Bare, namespace == Namespace::Wrapped),
                Ok(namespace)
            );
        }
        assert_eq!(detect(true, true), Err(NameError::MixedNamespaces));
    }

    /// Mirrors weights_test.zig:131 "the ModelOpt NVFP4 export: 502 bare tensors, FP4 FFN
    /// with its scales, everything else bf16".
    #[test]
    fn modelopt_nvfp4_export_schema_and_validation() {
        let cfg = parse(NVFP4).unwrap();
        let h = add_header(&cfg, Namespace::Bare);
        let m = validate(&cfg, &h).unwrap();
        assert_eq!(m.tensors, 502);
        assert_eq!(m.bytes, 1_829_689_408);
        let codes = &h["model.layers.0.feed_forward.w2.weight"];
        assert_eq!(codes.dtype, DType::U8);
        assert_eq!(codes.shape, vec![2048, 3840]);
        assert_eq!(h["model.layers.0.feed_forward.w2.weight_scale_2"].shape.len(), 0);
        assert_eq!(
            h["model.layers.2.self_attn.gate_proj.weight"].dtype,
            DType::BF16
        );
        assert_eq!(h["model.embed_tokens.weight"].dtype, DType::BF16);
        assert!(!h.contains_key("model.layers.0.conv.in_proj.scales"));
        assert_eq!(
            h["model.layers.0.conv.conv.weight"].shape,
            vec![2048, 1, 7]
        );
    }

    /// Mirrors weights_test.zig:152 "the block FP8 export: 402 bare tensors, FP8 FFN and
    /// q/k/v/o with block scales, convs and gates bf16".
    #[test]
    fn block_fp8_export_schema_and_validation() {
        let cfg = parse(FP8).unwrap();
        let h = add_header(&cfg, Namespace::Bare);
        let m = validate(&cfg, &h).unwrap();
        assert_eq!(m.tensors, 402);
        assert_eq!(m.bytes, 2_209_949_952);
        let down = &h["model.layers.0.feed_forward.w2.weight_scale"];
        assert_eq!(down.dtype, DType::BF16);
        assert_eq!(down.shape, vec![16, 60]);
        assert_eq!(
            h["model.layers.2.self_attn.k_proj.weight"].dtype,
            DType::F8E4M3
        );
        assert_eq!(
            h["model.layers.2.self_attn.gate_proj.weight"].dtype,
            DType::BF16
        );
        assert_eq!(
            h["model.layers.0.conv.in_proj.weight"].dtype,
            DType::BF16
        );
        assert_eq!(
            h["model.layers.0.conv.conv.weight"].shape,
            vec![2048, 1, 7]
        );
    }

    /// Mirrors weights_test.zig:249 "an LFM3-VL load packs its tower and projector with
    /// --vision, its text alone without; a text load packs all" for the host-admitted
    /// namespaces and prefixes.
    #[test]
    fn vl_packs_text_alone_without_tower_and_text_packs_all() {
        assert_eq!(
            packs(Kind::VisionLanguage, false),
            Some(&["language_model.", "model."][..])
        );
        assert_eq!(packs(Kind::VisionLanguage, true), None);
        assert_eq!(packs(Kind::Text, false), None);
        assert_eq!(packs(Kind::Text, true), None);
        // A VL config parsed from the fixture is the vision-language kind; its text schema
        // validates a wrapped header without any tower tensors.
        let cfg = parse(VL).unwrap();
        assert_eq!(cfg.kind, Kind::VisionLanguage);
        let h = add_header(&cfg, Namespace::Wrapped);
        assert_eq!(validate(&cfg, &h).unwrap().tensors, 594);
    }
}
