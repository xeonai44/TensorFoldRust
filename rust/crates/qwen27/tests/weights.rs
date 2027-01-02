//! Small checkpoint fixtures exercise the target builder, borrowed bytes
//! and failure cleanup.
//!
//! Port of `zig/src/families/qwen27/weights_test.zig` (171 lines) — the
//! fake source became a real safetensors shard on disk (the same tensors,
//! written as one shard), so the borrowed-byte pins read through the port's
//! mmap path.

use serde_json::Value;
use tensorfold_qwen27::affine::Formats;
use tensorfold_qwen27::checkpoint::{Error as CkError, Linear};
use tensorfold_qwen27::config::{self, Kind};
use tensorfold_qwen27::weights;
use tensorfold_safetensors::DType;

const JSON: &str = r#"{"model_type":"qwen3_5","hidden_size":64,"intermediate_size":128,"num_hidden_layers":4,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"vocab_size":96,"linear_num_key_heads":2,"linear_num_value_heads":4,"linear_key_head_dim":16,"linear_value_head_dim":16,"linear_conv_kernel_dim":4,"eos_token_id":[2,11],"quantization":{"bits":4,"group_size":32,"layers.0.linear_attn.in_proj_a":false}}"#;

/// The shard builder: one safetensors file whose tensors carry the
/// fixture's names, dtypes and shapes (the fake's map).
struct Shard {
    dir: std::path::PathBuf,
    entries: Vec<(String, DType, Vec<usize>, Vec<u8>)>,
    /// the shape overrides the tests apply between loads
    shapes: std::collections::HashMap<String, Vec<usize>>,
}

impl Shard {
    fn init(prefix: &str) -> Shard {
        static SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut s = Shard {
            dir: std::env::temp_dir().join(format!(
                "q27-weights-{}-{}-{seq}",
                std::process::id(),
                prefix.len()
            )),
            entries: Vec::new(),
            shapes: std::collections::HashMap::new(),
        };
        let _ = std::fs::remove_dir_all(&s.dir);
        std::fs::create_dir_all(&s.dir).unwrap();
        let key = |name: &str| format!("{prefix}{name}");
        let linear = |s: &mut Shard, name: &str, n: usize, k: usize, dense: bool| {
            s.tensor(
                &format!("{name}.weight"),
                if dense { DType::F32 } else { DType::U32 },
                &[n, if dense { k } else { k / 8 }],
            );
            if !dense {
                s.tensor(&format!("{name}.scales"), DType::BF16, &[n, k / 32]);
                s.tensor(&format!("{name}.biases"), DType::F16, &[n, k / 32]);
            }
        };
        linear(&mut s, &key("model.embed_tokens"), 96, 64, false);
        linear(&mut s, &key("lm_head"), 96, 64, false);
        s.tensor(&key("model.norm.weight"), DType::BF16, &[64]);
        for i in 0..4 {
            for norm in ["input_layernorm", "post_attention_layernorm"] {
                s.tensor(
                    &key(&format!("model.layers.{i}.{norm}.weight")),
                    DType::BF16,
                    &[64],
                );
            }
            for (j, p) in ["gate_proj", "up_proj", "down_proj"].iter().enumerate() {
                let (n, k) = if *p == "down_proj" {
                    (64, 128)
                } else {
                    (128, 64)
                };
                let _ = j;
                linear(
                    &mut s,
                    &key(&format!("model.layers.{i}.mlp.{p}")),
                    n,
                    k,
                    false,
                );
            }
            if i < 3 {
                for (p, n) in [
                    ("in_proj_qkv", 128usize),
                    ("in_proj_z", 64),
                    ("in_proj_b", 4),
                    ("in_proj_a", 4),
                    ("out_proj", 64),
                ] {
                    let dense = i == 0 && p == "in_proj_a";
                    linear(
                        &mut s,
                        &key(&format!("model.layers.{i}.linear_attn.{p}")),
                        n,
                        64,
                        dense,
                    );
                }
                s.tensor(
                    &key(&format!("model.layers.{i}.linear_attn.conv1d.weight")),
                    DType::F16,
                    &[128, 4, 1],
                );
                for p in ["A_log", "dt_bias"] {
                    s.tensor(
                        &key(&format!("model.layers.{i}.linear_attn.{p}")),
                        DType::F32,
                        &[4],
                    );
                }
                s.tensor(
                    &key(&format!("model.layers.{i}.linear_attn.norm.weight")),
                    DType::BF16,
                    &[16],
                );
            } else {
                for (p, n) in [
                    ("q_proj", 128usize),
                    ("k_proj", 32),
                    ("v_proj", 32),
                    ("o_proj", 64),
                ] {
                    linear(
                        &mut s,
                        &key(&format!("model.layers.{i}.self_attn.{p}")),
                        n,
                        64,
                        false,
                    );
                }
                for p in ["q_norm", "k_norm"] {
                    s.tensor(
                        &key(&format!("model.layers.{i}.self_attn.{p}.weight")),
                        DType::F16,
                        &[16],
                    );
                }
            }
        }
        s
    }

    fn tensor(&mut self, name: &str, dtype: DType, dims: &[usize]) {
        let mut bytes = dtype.size();
        for d in dims {
            bytes *= d;
        }
        self.entries
            .push((name.to_string(), dtype, dims.to_vec(), vec![0x59; bytes]));
    }

    /// The shard's path, rebuilt with the shape overrides applied.
    fn write(&self) -> std::path::PathBuf {
        let mut header = String::from("{");
        let mut at = 0u64;
        for (i, (name, dtype, shape, _data)) in self.entries.iter().enumerate() {
            let shape = self.shapes.get(name).unwrap_or(shape);
            if i > 0 {
                header.push(',');
            }
            // the byte count the (possibly overridden) shape declares
            let count: u64 = shape.iter().product::<usize>() as u64 * dtype.size() as u64;
            let dtype_text = match dtype {
                DType::F32 => "F32",
                DType::BF16 => "BF16",
                DType::F16 => "F16",
                DType::U32 => "U32",
                DType::U16 => "U16",
                _ => "F32",
            };
            let dims = shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(",");
            header.push_str(&format!(
                "\"{name}\":{{\"dtype\":\"{dtype_text}\",\"shape\":[{dims}],\"data_offsets\":[{at},{after}]}}",
                after = at + count
            ));
            at += count;
        }
        header.push('}');
        let mut padded = header;
        while (8 + padded.len()) % 4 != 0 {
            padded.push(' ');
        }
        let mut image = Vec::new();
        image.extend_from_slice(&(padded.len() as u64).to_le_bytes());
        image.extend_from_slice(padded.as_bytes());
        // the data in the header's order, sized to each declared count (a
        // shape override's count is what the header says; the data pads or
        // truncates to it, the fake's serve-whatever semantics)
        let parsed: Value = serde_json::from_str(&padded).unwrap();
        let map = parsed.as_object().unwrap();
        let mut written = 0u64;
        for (name, spec) in map {
            if name == "__metadata__" {
                continue;
            }
            let offs = spec.get("data_offsets").unwrap().as_array().unwrap();
            let start = offs[0].as_u64().unwrap();
            let end = offs[1].as_u64().unwrap();
            while written < start {
                image.push(0);
                written += 1;
            }
            let count = (end - start) as usize;
            if let Some((_, _, _, data)) = self.entries.iter().find(|(n, _, _, _)| n == name) {
                let mut bytes = data.clone();
                bytes.resize(count, 0x59);
                image.extend_from_slice(&bytes);
            } else {
                image.extend(std::iter::repeat_n(0u8, count));
            }
            written += count as u64;
        }
        let path = self.dir.join("model.safetensors");
        std::fs::write(&path, &image).unwrap();
        path
    }

    fn load(&self) -> weights::Weights {
        self.write();
        // one shard name in the index, the checkpoint over the temp dir
        std::fs::write(
            self.dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"model.embed_tokens.weight":"model.safetensors"}}"#,
        )
        .unwrap();
        let ck = tensorfold_core::checkpoint::Checkpoint::open(&self.dir).unwrap();
        let fmt = Formats::init(JSON.as_bytes()).unwrap();
        let c = config::parse(JSON.as_bytes(), None).unwrap();
        // leak the checkpoint for the test's lifetime (the borrowed tensors
        // point into its mmaps)
        let ck: &'static tensorfold_core::checkpoint::Checkpoint = Box::leak(Box::new(ck));
        weights::load(ck, &fmt, &c).unwrap()
    }
}

impl Drop for Shard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// Full native weight graph covers scheduled layers without dtype or byte
/// conversion (upstream's first test).
#[test]
fn the_full_graph_covers_the_scheduled_layers() {
    let src = Shard::init("");
    let w = src.load();
    assert_eq!(4, w.layers.len());
    let g = match &w.layers[0].mixer {
        weights::Mixer::Linear(g) => g,
        _ => panic!("linear"),
    };
    assert!(matches!(&g.a, Linear::Dense(d) if d.dtype == DType::F32));
    assert_eq!(DType::F16, g.conv.dtype);
    assert!(matches!(&g.qkv, Linear::Quantized { scales, biases, .. }
        if scales.dtype == DType::BF16 && biases.dtype == DType::F16));
    // the qkv's bias row rides its own dtype
    assert!(matches!(&g.qkv, Linear::Quantized { biases, .. } if biases.dtype == DType::F16));
    assert!(matches!(&w.layers[3].mixer, weights::Mixer::Attention(a)
        if matches!(&a.q, Linear::Quantized { .. })));
    // the graph's bytes cover the shard's tensors
    let total: usize = src.entries.iter().map(|(_, _, _, d)| d.len()).sum();
    assert_eq!(total, w.tensor_bytes().unwrap());
}

/// Nested language namespace uses matching head and per-module dense
/// override (upstream's second test).
#[test]
fn the_nested_namespace_pins() {
    let src = Shard::init("language_model.");
    let w = src.load();
    assert_eq!("language_model.", w.prefix);
    assert!(matches!(
        &w.layers[0].mixer,
        weights::Mixer::Linear(g) if matches!(&g.a, Linear::Dense(d) if d.dtype == DType::F32)
    ));
}

/// Query projection includes every gate row and refuses a truncated matrix
/// (upstream's third test).
#[test]
fn the_truncated_query_refuses() {
    let mut src = Shard::init("");
    let name = "model.layers.3.self_attn.q_proj.weight";
    let (_, _, shape, _) = src.entries.iter().find(|(n, _, _, _)| n == name).unwrap();
    let mut shape = shape.clone();
    shape[0] = 64; // the byte count no longer covers 128 rows' words
    src.shapes.insert(name.to_string(), shape);
    let path = src.write();
    let ck = tensorfold_core::checkpoint::Checkpoint::open(path.parent().unwrap()).unwrap();
    let fmt = Formats::init(JSON.as_bytes()).unwrap();
    let c = config::parse(JSON.as_bytes(), None).unwrap();
    match weights::load(&ck, &fmt, &c) {
        Err(CkError::ProjectionShape) | Err(CkError::MissingTensor) => {}
        other => panic!(
            "expected a shape or missing refusal, got {:?}",
            other.map(|_| ()).err()
        ),
    }
}

/// Conv singleton placement keeps bytes and wrong kernel width refuses
/// (upstream's fourth test).
#[test]
fn the_conv_singleton_pins() {
    let mut src = Shard::init("");
    let name = "model.layers.0.linear_attn.conv1d.weight";
    src.shapes.insert(name.to_string(), vec![128, 1, 4]);
    let w = {
        let path = src.write();
        let ck = tensorfold_core::checkpoint::Checkpoint::open(path.parent().unwrap()).unwrap();
        let fmt = Formats::init(JSON.as_bytes()).unwrap();
        let c = config::parse(JSON.as_bytes(), None).unwrap();
        let ck: &'static tensorfold_core::checkpoint::Checkpoint = Box::leak(Box::new(ck));
        weights::load(ck, &fmt, &c).unwrap()
    };
    match &w.layers[0].mixer {
        weights::Mixer::Linear(g) => assert_eq!(&[128usize, 1, 4], g.conv.shape),
        _ => panic!("linear"),
    }
    // wrong kernel width refuses
    let mut src2 = Shard::init("");
    src2.shapes.insert(name.to_string(), vec![128, 1, 3]);
    let path = src2.write();
    let ck = tensorfold_core::checkpoint::Checkpoint::open(path.parent().unwrap()).unwrap();
    let fmt = Formats::init(JSON.as_bytes()).unwrap();
    let c = config::parse(JSON.as_bytes(), None).unwrap();
    assert!(matches!(
        weights::load(&ck, &fmt, &c),
        Err(CkError::ProjectionShape)
    ));
}

/// Normalization width and scalar dtype must match the target operation
/// (upstream's fifth test).
#[test]
fn the_norm_width_and_dtype_refuse() {
    let mut src = Shard::init("");
    let name = "model.layers.1.linear_attn.norm.weight";
    src.shapes.insert(name.to_string(), vec![64]);
    let path = src.write();
    let ck = tensorfold_core::checkpoint::Checkpoint::open(path.parent().unwrap()).unwrap();
    let fmt = Formats::init(JSON.as_bytes()).unwrap();
    let c = config::parse(JSON.as_bytes(), None).unwrap();
    assert!(matches!(
        weights::load(&ck, &fmt, &c),
        Err(CkError::ProjectionShape)
    ));
    // the scalar dtype must match the target operation as well
    src.shapes.insert(name.to_string(), vec![16]);
    let (_, dtype, _, _) = src
        .entries
        .iter_mut()
        .find(|(n, _, _, _)| n == name)
        .unwrap();
    *dtype = DType::U16;
    let path = src.write();
    let ck = tensorfold_core::checkpoint::Checkpoint::open(path.parent().unwrap()).unwrap();
    let fmt = Formats::init(JSON.as_bytes()).unwrap();
    let c = config::parse(JSON.as_bytes(), None).unwrap();
    assert!(matches!(
        weights::load(&ck, &fmt, &c),
        Err(CkError::ProjectionDType)
    ));
}

/// Missing late-layer tensor releases owned graph records without freeing
/// borrowed bytes (upstream's sixth test — the port's error carries the
/// same shape).
#[test]
fn the_missing_late_layer_refuses() {
    let mut src = Shard::init("");
    let name = "model.layers.3.self_attn.k_norm.weight";
    let (_, dtype, shape, _) = src.entries.iter().find(|(n, _, _, _)| n == name).unwrap();
    let _ = (dtype, shape);
    src.entries.retain(|(n, _, _, _)| n != name);
    let path = src.write();
    let ck = tensorfold_core::checkpoint::Checkpoint::open(path.parent().unwrap()).unwrap();
    let fmt = Formats::init(JSON.as_bytes()).unwrap();
    let c = config::parse(JSON.as_bytes(), None).unwrap();
    assert!(matches!(
        weights::load(&ck, &fmt, &c),
        Err(CkError::MissingTensor)
    ));
}

/// Two text namespaces are rejected before choosing an embedding
/// arbitrarily (upstream's seventh test, `weights_test.zig:155`).
#[test]
fn the_two_namespaces_refuse() {
    let mut src = Shard::init("");
    // the second namespace's embedding rides the same builder
    src.tensor(
        "language_model.model.embed_tokens.weight",
        DType::U32,
        &[96, 8],
    );
    let path = src.write();
    let ck = tensorfold_core::checkpoint::Checkpoint::open(path.parent().unwrap()).unwrap();
    let fmt = Formats::init(JSON.as_bytes()).unwrap();
    let c = config::parse(JSON.as_bytes(), None).unwrap();
    assert!(matches!(
        weights::load(&ck, &fmt, &c),
        Err(CkError::AmbiguousTextNamespace)
    ));
}

/// Wrong layer schedule cannot reuse an attention matrix as recurrent
/// weights (upstream's eighth test).
#[test]
fn the_wrong_schedule_refuses() {
    let src = Shard::init("");
    let path = src.write();
    let ck = tensorfold_core::checkpoint::Checkpoint::open(path.parent().unwrap()).unwrap();
    let fmt = Formats::init(JSON.as_bytes()).unwrap();
    let mut c = config::parse(JSON.as_bytes(), None).unwrap();
    c.kinds[3] = Kind::Linear;
    assert!(matches!(
        weights::load(&ck, &fmt, &c),
        Err(CkError::MissingTensor)
    ));
}
