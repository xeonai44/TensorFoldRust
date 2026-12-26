//! Host-only Qwen27 GGUF preparation owns exact affine arrays and borrows the
//! original dense bytes until deinit.
//!
//! Port of `zig/src/families/qwen27/gguf.zig` (76 lines).

use tensorfold_core::gguf::{self, affine, Limits, TensorKind, UnsupportedTensor};

use crate::config::Config;
use crate::gguf_config;
pub use crate::gguf_config::Problem;
pub use crate::gguf_names as names;

/// Upstream: `gguf.zig:4  pub const metadata`.
pub use crate::gguf_config as metadata;

/// The metadata refusal.
pub use crate::gguf_config::Error as OpenError;
/// Upstream's `Problem` failure tag.
pub type Error = OpenError;

/// One prepared tensor's payload (gguf.zig:9 `Affine` and `Tensor.data`).
#[derive(Clone, Debug, PartialEq)]
pub enum Data<'a> {
    /// Dense native bytes borrowed from the source document (gguf.zig:12).
    Dense(&'a [u8]),
    /// Repacked affine arrays owned by the adapter (gguf.zig:15).
    Affine(affine::Affine),
}

/// One destination's prepared source tensor (gguf.zig:10 `Tensor`).
#[derive(Clone, Debug)]
pub struct Tensor<'a> {
    pub name: names::Name,
    pub source: gguf::Tensor<'a>,
    pub data: Data<'a>,
}

/// The source quantization spelling upstream's `@tagName` prints.
#[must_use]
pub fn kind_name(k: TensorKind) -> &'static str {
    match k {
        TensorKind::F32 => "f32",
        TensorKind::F16 => "f16",
        TensorKind::Q4_0 => "q4_0",
        TensorKind::Q4_1 => "q4_1",
        TensorKind::Q5_0 => "q5_0",
        TensorKind::Q5_1 => "q5_1",
        TensorKind::Q8_0 => "q8_0",
        TensorKind::Q8_1 => "q8_1",
        TensorKind::Q2K => "q2_k",
        TensorKind::Q3K => "q3_k",
        TensorKind::Q4K => "q4_k",
        TensorKind::Q5K => "q5_k",
        TensorKind::Q6K => "q6_k",
        TensorKind::Q8K => "q8_k",
        TensorKind::I8 => "i8",
        TensorKind::I16 => "i16",
        TensorKind::I32 => "i32",
        TensorKind::I64 => "i64",
        TensorKind::F64 => "f64",
        TensorKind::Bf16 => "bf16",
    }
}

fn check(t: gguf::Tensor<'_>, n: &names::Name, p: &mut Problem) -> Result<(), Error> {
    let rank = if n.role == names::Role::Convolution {
        2
    } else {
        n.rank as usize
    };
    let tname = String::from_utf8_lossy(t.name);
    if t.rank as usize != rank {
        return p.fail(format!(
            "{tname}: tensor rank {}, expected {rank}",
            t.rank
        ));
    }
    for i in 0..rank {
        let dim = if n.role == names::Role::Convolution {
            n.dims[1 - i]
        } else {
            n.dims[rank - 1 - i]
        };
        if t.shape[i] != dim as u64 {
            return p.fail(format!(
                "{tname}: dimension {i} is {}, expected {dim}",
                t.shape[i]
            ));
        }
    }
    match t.kind {
        TensorKind::F32 | TensorKind::F16 | TensorKind::Bf16 => {}
        TensorKind::Q4_0
        | TensorKind::Q4_1
        | TensorKind::Q5_0
        | TensorKind::Q5_1
        | TensorKind::Q8_0
        | TensorKind::Q2K
        | TensorKind::Q3K
        | TensorKind::Q4K
        | TensorKind::Q5K
        | TensorKind::Q6K => {
            if n.role != names::Role::Matrix {
                return p.fail(format!(
                    "{tname}: {} is unsupported for a small tensor",
                    kind_name(t.kind)
                ));
            }
        }
        other => {
            return p.fail(format!(
                "{tname}: unsupported quantization {} ({})",
                kind_name(other),
                other as u32
            ));
        }
    }
    Ok(())
}

/// A parsed GGUF document with its config and prepared tensors (gguf.zig:27
/// `Adapter`). The document, names and dense slices all borrow `bytes`; the
/// affine arrays are owned.
pub struct Adapter<'a> {
    pub document: gguf::Document<'a>,
    pub config: Config,
    pub tensors: Vec<Tensor<'a>>,
}

impl<'a> Adapter<'a> {
    /// Parse `bytes`, admit every expected tensor and repack quantized
    /// matrices in place (gguf.zig:32 `open`).
    ///
    /// # Errors
    /// [`Error::UnsupportedQwenGguf`] with [`Problem::message`].
    pub fn open(bytes: &'a [u8], p: &mut Problem) -> Result<Adapter<'a>, Error> {
        let mut unsupported = UnsupportedTensor::default();
        let doc = match gguf::Document::parse_diagnosed(
            bytes,
            Limits::default(),
            Some(&mut unsupported),
        ) {
            Ok(doc) => doc,
            Err(gguf::Error::Tensor(tensorfold_core::gguf_tensor::Error::UnsupportedTensorType)) => {
                let name = String::from_utf8_lossy(unsupported.name);
                return p.fail(format!(
                    "{name}: unsupported GGML quantization type {}",
                    unsupported.kind
                ));
            }
            Err(e) => return p.fail(format!("GGUF reader: {e:?}")),
        };
        let c = gguf_config::parse(&doc, p)?;
        let expected = names::plan(c.clone());
        for n in &expected {
            let Some(t) = doc.get_tensor(n.gguf.as_bytes()) else {
                return p.fail(format!("{}: missing tensor", n.gguf));
            };
            check(t, n, p)?;
        }
        for t in &doc.tensors {
            let found = expected.iter().any(|n| n.gguf.as_bytes() == t.name);
            if !found {
                let name = String::from_utf8_lossy(t.name);
                return p.fail(format!("{name}: unsupported tensor"));
            }
        }
        let mut tensors = Vec::with_capacity(expected.len());
        for n in expected {
            let Some(t) = doc.get_tensor(n.gguf.as_bytes()) else {
                return p.fail(format!("{}: missing tensor", n.gguf));
            };
            let data = match t.kind {
                TensorKind::F32 | TensorKind::F16 | TensorKind::Bf16 => Data::Dense(t.bytes),
                _ => match affine::repack(t.kind, t.bytes) {
                    Ok(q) => Data::Affine(q),
                    Err(e) => return p.fail(format!("{}: {e}", String::from_utf8_lossy(t.name))),
                },
            };
            tensors.push(Tensor {
                name: n,
                source: t,
                data,
            });
        }
        // Keep the document for its metadata and tensor lifetimes; upstream
        // deinit order frees the arena before the document.
        Ok(Adapter {
            document: doc,
            config: c,
            tensors,
        })
    }

    /// The prepared tensor mapped to `native_name`, if any (gguf.zig:64
    /// `get`).
    #[must_use]
    pub fn get(&self, native_name: &str) -> Option<&Tensor<'a>> {
        self.tensors
            .iter()
            .find(|t| t.name.native == native_name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config;
    use crate::gguf_fixture as f;
    use tensorfold_core::gguf_repack_ref;

    fn code(words: &[u32], bits: u8, i: usize) -> u32 {
        let mut out: u32 = 0;
        for j in 0..bits {
            let at = i * usize::from(bits) + j as usize;
            out |= ((words[at / 32] >> (at % 32)) & 1) << j;
        }
        out
    }

    fn values(tensor: &Tensor<'_>) -> Result<(), String> {
        match &tensor.data {
            Data::Dense(_) => Ok(()),
            Data::Affine(q) => {
                let geo = gguf_repack_ref::geometry(tensor.source.kind);
                if q.shape.format.group != geo.group {
                    return Err("group mismatch".to_owned());
                }
                if usize::from(q.shape.format.bits) != usize::from(geo.bits) {
                    return Err("bits mismatch".to_owned());
                }
                for i in 0..q.shape.elements {
                    let block = &tensor.source.bytes
                        [i / geo.values * geo.bytes..][..geo.bytes];
                    let original = gguf_repack_ref::value(tensor.source.kind, block, i % geo.values)
                        .map_err(|e| e.to_string())? as f32;
                    let value = (f64::from(q.scales[i / geo.group])
                        * f64::from(code(&q.words, geo.bits, i))
                        + f64::from(q.biases[i / geo.group])) as f32;
                    if original.to_bits() != value.to_bits() {
                        return Err(format!("value {i} differs"));
                    }
                }
                Ok(())
            }
        }
    }

    fn record(open: &Adapter<'_>, layer: Option<usize>, r: &f::Record) {
        let source = match layer {
            Some(l) => format!("blk.{l}.{}", r.source),
            None => r.source.to_owned(),
        };
        let dest = match layer {
            Some(l) => format!("model.layers.{l}.{}", r.native),
            None => r.native.to_owned(),
        };
        let got = open.get(&dest).expect("MissingMappedTensor");
        assert_eq!(source.as_bytes(), got.source.name);
        if r.source == "ssm_conv1d.weight" {
            assert_eq!(3u8, got.name.rank);
            assert_eq!(&[2304, 4, 1], &got.name.dims);
        } else {
            assert_eq!(r.dims.len(), usize::from(got.name.rank));
            for (i, d) in r.dims.iter().enumerate() {
                assert_eq!(*d as usize, got.name.dims[r.dims.len() - 1 - i]);
            }
        }
        if r.source == "ssm_a" {
            assert_eq!(names::Role::NegativeExpDecay, got.name.role);
        }
        values(got).unwrap();
    }

    fn complete(open: &Adapter<'_>) {
        for r in &f::GLOBALS {
            record(open, None, r);
        }
        for layer in 0..4 {
            for r in &f::COMMON {
                record(open, Some(layer), r);
            }
            if layer == 3 {
                for r in &f::ATTENTION {
                    record(open, Some(layer), r);
                }
            } else {
                for r in &f::LINEAR {
                    record(open, Some(layer), r);
                }
            }
        }
    }

    /// Mirrors gguf_test.zig:68: complete mixed graph matches JSON and every
    /// original dequantized value in all ten formats.
    #[test]
    fn complete_mixed_graph_matches_json_and_every_original_dequantized_value_in_all_ten_formats() {
        let want = config::parse(f::JSON.as_bytes(), None).unwrap();
        for kind in gguf_repack_ref::KINDS {
            let bytes = f::image(kind, "qwen35");
            let mut p = Problem::default();
            let open = Adapter::open(&bytes, &mut p).unwrap();
            assert_eq!(want, open.config);
            complete(&open);
            assert_eq!(56, open.tensors.len());
            assert!(open.get("model.layers.4.self_attn.q_proj.weight").is_none());
        }
    }

    /// Mirrors gguf_test.zig:85: dense native dtypes stay borrowed for the
    /// observed qwen35 architecture.
    #[test]
    fn dense_native_dtypes_stay_borrowed_for_the_observed_qwen35_architecture() {
        for kind in [TensorKind::F32, TensorKind::F16, TensorKind::Bf16] {
            let bytes = f::image(kind, "qwen35");
            let mut p = Problem::default();
            let open = Adapter::open(&bytes, &mut p).unwrap();
            complete(&open);
            for tensor in &open.tensors {
                assert!(matches!(tensor.data, Data::Dense(_)));
            }
            for tensor in &open.tensors {
                if let Data::Dense(dense) = tensor.data {
                    assert_eq!(dense.as_ptr(), tensor.source.bytes.as_ptr());
                }
            }
        }
    }

    fn entry<'a>(doc: &'a gguf::Document<'a>, key: &str) -> usize {
        doc.metadata
            .iter()
            .position(|e| e.key == key.as_bytes())
            .expect("entry")
    }

    fn bad<'a>(
        doc: &mut gguf::Document<'a>,
        key: &str,
        value: gguf::Value<'a>,
        named: &str,
    ) {
        let at = entry(doc, key);
        let saved = doc.metadata[at];
        doc.metadata[at].value = value;
        let mut p = Problem::default();
        assert_eq!(
            Err(Error::UnsupportedQwenGguf),
            gguf_config::parse(doc, &mut p)
        );
        assert!(
            p.message().contains(named),
            "message {:?} lacks {named}",
            p.message()
        );
        doc.metadata[at] = saved;
    }

    /// Mirrors gguf_test.zig:99: unknown computation keys, malformed
    /// settings, EOS and disagreeing patterns refuse by name.
    #[test]
    fn unknown_computation_keys_malformed_settings_eos_and_disagreeing_patterns_refuse_by_name() {
        let bytes = f::image(TensorKind::Q4K, "qwen35");
        let mut doc = gguf::Document::parse(&bytes, Limits::default()).unwrap();
        bad(&mut doc, "general.architecture", gguf::Value::String(b"qwen35moe"), "qwen35moe");
        bad(&mut doc, "qwen35.block_count", gguf::Value::Uint32(129), "block_count");
        bad(
            &mut doc,
            "qwen35.attention.key_length",
            gguf::Value::String(b"256"),
            "attention.key_length",
        );
        bad(&mut doc, "qwen35.attention.value_length", gguf::Value::Uint32(128), "value_length");
        bad(&mut doc, "qwen35.ssm.inner_size", gguf::Value::Uint32(2049), "inner_size");
        bad(
            &mut doc,
            "qwen35.rope.freq_base",
            gguf::Value::Float64(f64::NAN),
            "rope.freq_base",
        );
        bad(&mut doc, "tokenizer.ggml.eos_token_id", gguf::Value::Uint32(32), "tokenizer.ggml");
        bad(
            &mut doc,
            "qwen35.attention.recurrent_layers",
            gguf::Value::Uint32(0),
            "recurrent_layers",
        );
        bad(
            &mut doc,
            "qwen35.full_attention_interval",
            gguf::Value::Uint32(2),
            "conflicts",
        );
        let at = entry(&doc, "qwen35.full_attention_interval");
        let saved_key = doc.metadata[at].key;
        doc.metadata[at].key = b"qwen35.rope.scaling.factor";
        let mut p = Problem::default();
        assert_eq!(
            Err(Error::UnsupportedQwenGguf),
            gguf_config::parse(&doc, &mut p)
        );
        assert!(p.message().contains("rope.scaling.factor"));
        doc.metadata[at].key = saved_key;
    }

    /// Mirrors gguf_test.zig:124: unsupported quantization, wrong shape and
    /// missing or extra identities refuse before repack.
    #[test]
    fn unsupported_quantization_wrong_shape_and_missing_or_extra_identities_refuse_before_repack() {
        for kind in [TensorKind::Q8_1, TensorKind::Q8K, TensorKind::I8] {
            let bytes = f::image(kind, "qwen35");
            let mut p = Problem::default();
            assert!(matches!(Adapter::open(&bytes, &mut p), Err(Error::UnsupportedQwenGguf)));
            assert!(p.message().contains(kind_name(kind)), "{}", p.message());
            assert!(p.message().contains("token_embd.weight"), "{}", p.message());
        }
        let mut bytes = f::image(TensorKind::Q4K, "qwen35");
        let at = find(&bytes, b"ssm_alpha.weight").expect("alpha");
        bytes[at..at + 16].copy_from_slice(b"ssm_gamma.weight");
        let mut p = Problem::default();
        assert!(matches!(Adapter::open(&bytes, &mut p), Err(Error::UnsupportedQwenGguf)));
        assert!(p.message().contains("ssm_alpha.weight"), "{}", p.message());
    }

    fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
        haystack.windows(needle.len()).position(|w| w == needle)
    }

    /// Mirrors gguf_test.zig:162: unknown GGML type includes the original
    /// tensor identity and numeric type.
    #[test]
    fn unknown_ggml_type_includes_the_original_tensor_identity_and_numeric_type() {
        let mut b = f::Fixture::init(1, 0);
        b.tensor(b"blk.0.ffn_gate.weight", &[256, 256], TensorKind::Q4K, 0);
        let at = b.len - 12;
        b.set(at, 16u32);
        b.finish(32, 0);
        let mut p = Problem::default();
        assert!(matches!(Adapter::open(b.slice(), &mut p), Err(Error::UnsupportedQwenGguf)));
        assert!(p.message().contains("blk.0.ffn_gate.weight"), "{}", p.message());
        assert!(p.message().contains("type 16"), "{}", p.message());
    }

    /// Mirrors gguf_test.zig:172: transposed source rows and a full-attention
    /// gate of the wrong width refuse by tensor name.
    #[test]
    fn transposed_source_rows_and_a_full_attention_gate_of_the_wrong_width_refuse_by_tensor_name() {
        let mut bytes = f::image(TensorKind::Q4K, "qwen35");
        let name = b"blk.3.attn_q.weight";
        let at = find(&bytes, name).expect("name") + name.len() + 4;
        bytes[at..at + 8].copy_from_slice(&512u64.to_le_bytes());
        bytes[at + 8..at + 16].copy_from_slice(&256u64.to_le_bytes());
        let mut p = Problem::default();
        assert!(matches!(Adapter::open(&bytes, &mut p), Err(Error::UnsupportedQwenGguf)));
        assert!(
            p.message().contains("blk.3.attn_q.weight"),
            "{}",
            p.message()
        );
    }

    const INDEX: &str = include_str!("testdata/gguf-qwen35-tensors.tsv");
    const METADATA: &str = include_str!("testdata/gguf-qwen35-metadata.tsv");
    const CONFIG_JSON: &str = include_str!("testdata/gguf-qwen35-config.json");
    const NORMS: &str = include_str!("testdata/gguf-qwen35-norms.tsv");

    fn metadata_value(key: &str) -> Option<&'static str> {
        for line in METADATA.lines() {
            let mut cols = line.split('\t');
            if cols.next() != Some(key) {
                continue;
            }
            let _ = cols.next()?;
            return cols.next();
        }
        None
    }

    /// Mirrors gguf_real_test.zig:19: all 851 observed tensor names and shapes
    /// match the complete hybrid plan.
    #[test]
    fn all_851_observed_tensor_names_and_shapes_match_the_complete_hybrid_plan() {
        let c = config::parse(CONFIG_JSON.as_bytes(), None).unwrap();
        let plan = names::plan(c);
        assert_eq!(851, plan.len());
        let mut seen = vec![false; 851];
        let mut count = 0usize;
        for line in INDEX.lines() {
            let mut cols = line.split('\t');
            let name = cols.next().unwrap();
            let _ = cols.next().unwrap();
            let dims = cols.next().unwrap();
            let pos = plan
                .iter()
                .position(|n| n.gguf == name)
                .expect("MissingObservedTensor");
            assert!(!seen[pos]);
            seen[pos] = true;
            let n = &plan[pos];
            let rank = if n.role == names::Role::Convolution {
                2
            } else {
                n.rank as usize
            };
            let mut shape = dims.split(',');
            for i in 0..rank {
                let actual: usize = shape.next().unwrap().parse().unwrap();
                let want = if n.role == names::Role::Convolution {
                    n.dims[1 - i]
                } else {
                    n.dims[rank - 1 - i]
                };
                assert_eq!(want, actual);
            }
            assert!(shape.next().is_none());
            count += 1;
        }
        assert_eq!(plan.len(), count);
        assert!(seen.into_iter().all(|found| found));
    }

    /// Mirrors gguf_real_test.zig:52: all observed computation keys are
    /// admitted and config scalar identities remain pinned.
    #[test]
    fn all_observed_computation_keys_are_admitted_and_config_scalar_identities_remain_pinned() {
        let c = config::parse(CONFIG_JSON.as_bytes(), None).unwrap();
        assert_eq!(Some("qwen35"), metadata_value("general.architecture"));
        let mut keys = std::collections::HashSet::new();
        let mut scoped = 0usize;
        for line in METADATA.lines() {
            let key = line.split('\t').next().unwrap();
            assert!(!keys.contains(key), "duplicate {key}");
            keys.insert(key);
            if !key.starts_with("qwen35.") {
                continue;
            }
            scoped += 1;
            assert!(gguf_config::FIELDS.iter().any(|f| *f == &key[7..]));
        }
        assert_eq!(40, keys.len());
        assert_eq!(gguf_config::FIELDS.len(), scoped);
        for (key, want) in [
            ("qwen35.block_count", c.layers),
            ("qwen35.context_length", c.max_position),
            ("qwen35.embedding_length", c.hidden),
            ("qwen35.feed_forward_length", c.intermediate),
            ("qwen35.attention.head_count", c.heads),
            ("qwen35.attention.head_count_kv", c.kv_heads),
            ("qwen35.attention.key_length", c.head_dim),
            ("qwen35.attention.value_length", c.head_dim),
            ("qwen35.rope.dimension_count", c.rope_dims),
            ("qwen35.ssm.conv_kernel", c.conv_kernel),
            ("qwen35.ssm.state_size", c.dk),
            ("qwen35.ssm.group_count", c.k_heads),
            ("qwen35.ssm.time_step_rank", c.v_heads),
            ("qwen35.ssm.inner_size", c.gdn_value_dim()),
            ("tokenizer.ggml.eos_token_id", c.eos[0] as usize),
        ] {
            let got: usize = metadata_value(key).unwrap().parse().unwrap();
            assert_eq!(want, got, "{key}");
        }
        assert_eq!(
            c.rope_theta,
            metadata_value("qwen35.rope.freq_base").unwrap().parse::<f64>().unwrap()
        );
        assert_eq!(
            c.eps,
            metadata_value("qwen35.attention.layer_norm_rms_epsilon").unwrap().parse::<f32>().unwrap()
        );
        assert_eq!(
            Some("int32:4,11,11,10,0"),
            metadata_value("qwen35.rope.dimension_sections")
        );
        assert_eq!(Some("string:248320"), metadata_value("tokenizer.ggml.tokens"));
        assert_eq!(&[11, 11, 10], &c.mrope_section);
        assert_eq!(
            Some("4"),
            metadata_value("qwen35.full_attention_interval")
        );
        let Some(recurrent) = metadata_value("qwen35.attention.recurrent_layers") else {
            panic!("recurrent layers");
        };
        assert!(recurrent.starts_with("boolean:64,"));
        let mut flags = recurrent[11..].split(',');
        for (_layer, kind) in c.kinds.iter().enumerate().take(c.layers) {
            let flag: u8 = flags.next().unwrap().parse().unwrap();
            assert_eq!(
                *kind,
                if flag == 1 {
                    config::Kind::Linear
                } else {
                    config::Kind::Attention
                }
            );
        }
        assert!(flags.next().is_none());
    }

    /// Mirrors gguf_real_test.zig:90: unproven qwen3 architecture is refused
    /// by name.
    #[test]
    fn unproven_qwen3_architecture_is_refused_by_name() {
        let bytes = f::image(TensorKind::Q4K, "qwen3");
        let doc = gguf::Document::parse(&bytes, Limits::default()).unwrap();
        let mut p = Problem::default();
        assert_eq!(Err(Error::UnsupportedQwenGguf), gguf_config::parse(&doc, &mut p));
        assert_eq!("general.architecture: unsupported qwen3", p.message());
    }

    fn rounded_bf16(gain: f32) -> u16 {
        let bits = gain.to_bits();
        ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
    }

    /// Mirrors gguf_real_test.zig:101: six observed norm classes are
    /// effective gains matching MLX after BF16 rounding.
    #[test]
    fn six_observed_norm_classes_are_effective_gains_matching_mlx_after_bf16_rounding() {
        let mut bytes = f::image(TensorKind::F32, "qwen35");
        let mut patches = Vec::new();
        {
            let doc = gguf::Document::parse(&bytes, Limits::default()).unwrap();
            for line in NORMS.lines() {
                let mut cols = line.split('\t');
                let src = doc.get_tensor(cols.next().unwrap().as_bytes()).unwrap();
                let _ = cols.next().unwrap();
                let i: usize = cols.next().unwrap().parse().unwrap();
                let bits = u32::from_str_radix(cols.next().unwrap(), 16).unwrap();
                let offset = doc.data_offset + src.offset + i * 4;
                patches.push((offset, bits));
            }
        }
        for (offset, bits) in patches {
            bytes[offset..offset + 4].copy_from_slice(&bits.to_le_bytes());
        }
        let mut p = Problem::default();
        let open = Adapter::open(&bytes, &mut p).unwrap();
        let mut count = 0usize;
        for line in NORMS.lines() {
            let mut cols = line.split('\t');
            let source = cols.next().unwrap();
            let gain = open.get(cols.next().unwrap()).unwrap();
            let i: usize = cols.next().unwrap().parse().unwrap();
            let bits = u32::from_str_radix(cols.next().unwrap(), 16).unwrap();
            let mlx = u16::from_str_radix(cols.next().unwrap(), 16).unwrap();
            assert_eq!(source.as_bytes(), gain.source.name);
            assert_eq!(names::Role::RmsGain, gain.name.role);
            let Data::Dense(dense) = gain.data else {
                panic!("expect dense");
            };
            assert_eq!(dense.as_ptr(), gain.source.bytes.as_ptr());
            let got = u32::from_le_bytes(dense[i * 4..i * 4 + 4].try_into().unwrap());
            assert_eq!(bits, got);
            let value = f32::from_bits(got);
            assert_eq!(mlx, rounded_bf16(value));
            assert_ne!(mlx, rounded_bf16(value + 1.0));
            assert_ne!(mlx, rounded_bf16(value - 1.0));
            count += 1;
        }
        assert_eq!(96, count);
    }
}
