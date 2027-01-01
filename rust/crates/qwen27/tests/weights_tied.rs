//! Tied-head host walks: the output projection reads the embedding's own
//! borrowed bytes, counts them once, and a stored `lm_head` beside a tied
//! config is refused.
//!
//! Mirrors `zig/src/families/qwen27/weights_test.zig:174` ("a tied head binds
//! the embedding's own bytes, counts them once and refuses a stored head").
//! The second tied walk (`weights_test.zig:203`) is already covered by
//! `src/widths.rs::a_tied_head_takes_the_embeddings_width_not_the_format_an_lm_head_key_would_name`.
//!
//! Labelled adaptation: the fake tensor map is a real safetensors shard on
//! disk (the same fixture builder as `tests/weights.rs`); a tied load writes
//! the shard without the three `lm_head` tensors.

use tensorfold_qwen27::affine::Formats;
use tensorfold_qwen27::checkpoint::{Error as CkError, Linear};
use tensorfold_qwen27::config;
use tensorfold_qwen27::weights;
use tensorfold_safetensors::DType;

const JSON: &str = r#"{"model_type":"qwen3_5","hidden_size":64,"intermediate_size":128,"num_hidden_layers":4,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"vocab_size":96,"linear_num_key_heads":2,"linear_num_value_heads":4,"linear_key_head_dim":16,"linear_value_head_dim":16,"linear_conv_kernel_dim":4,"eos_token_id":[2,11],"quantization":{"bits":4,"group_size":32,"layers.0.linear_attn.in_proj_a":false}}"#;

struct Shard {
    dir: std::path::PathBuf,
    entries: Vec<(String, DType, Vec<usize>, Vec<u8>)>,
}

impl Shard {
    fn init() -> Shard {
        static SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("q27-weights-tied-{}-{seq}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut s = Shard {
            dir,
            entries: Vec::new(),
        };
        s.linear("model.embed_tokens", 96, 64, false);
        s.linear("lm_head", 96, 64, false);
        s.tensor("model.norm.weight", DType::BF16, &[64]);
        for i in 0..4 {
            for norm in ["input_layernorm", "post_attention_layernorm"] {
                s.tensor(
                    &format!("model.layers.{i}.{norm}.weight"),
                    DType::BF16,
                    &[64],
                );
            }
            for p in ["gate_proj", "up_proj", "down_proj"] {
                let (n, k) = if p == "down_proj" {
                    (64, 128)
                } else {
                    (128, 64)
                };
                s.linear(&format!("model.layers.{i}.mlp.{p}"), n, k, false);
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
                    s.linear(&format!("model.layers.{i}.linear_attn.{p}"), n, 64, dense);
                }
                s.tensor(
                    &format!("model.layers.{i}.linear_attn.conv1d.weight"),
                    DType::F16,
                    &[128, 4, 1],
                );
                for p in ["A_log", "dt_bias"] {
                    s.tensor(
                        &format!("model.layers.{i}.linear_attn.{p}"),
                        DType::F32,
                        &[4],
                    );
                }
                s.tensor(
                    &format!("model.layers.{i}.linear_attn.norm.weight"),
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
                    s.linear(&format!("model.layers.{i}.self_attn.{p}"), n, 64, false);
                }
                for p in ["q_norm", "k_norm"] {
                    s.tensor(
                        &format!("model.layers.{i}.self_attn.{p}.weight"),
                        DType::F16,
                        &[16],
                    );
                }
            }
        }
        s
    }

    fn linear(&mut self, name: &str, n: usize, k: usize, dense: bool) {
        self.tensor(
            &format!("{name}.weight"),
            if dense { DType::F32 } else { DType::U32 },
            &[n, if dense { k } else { k / 8 }],
        );
        if !dense {
            self.tensor(&format!("{name}.scales"), DType::BF16, &[n, k / 32]);
            self.tensor(&format!("{name}.biases"), DType::F16, &[n, k / 32]);
        }
    }

    fn tensor(&mut self, name: &str, dtype: DType, dims: &[usize]) {
        let mut bytes = dtype.size();
        for d in dims {
            bytes *= d;
        }
        self.entries
            .push((name.to_string(), dtype, dims.to_vec(), vec![0x59; bytes]));
    }

    fn write(&self) {
        let mut header = String::from("{");
        let mut at = 0u64;
        for (i, (name, dtype, shape, _data)) in self.entries.iter().enumerate() {
            if i > 0 {
                header.push(',');
            }
            let count: u64 = shape.iter().product::<usize>() as u64 * dtype.size() as u64;
            let dtype_text = match dtype {
                DType::F32 => "F32",
                DType::BF16 => "BF16",
                DType::F16 => "F16",
                DType::U32 => "U32",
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
        for (_, dtype, shape, data) in &self.entries {
            let count = shape.iter().product::<usize>() * dtype.size();
            let mut bytes = data.clone();
            bytes.resize(count, 0x59);
            image.extend_from_slice(&bytes);
        }
        std::fs::write(self.dir.join("model.safetensors"), &image).unwrap();
        std::fs::write(
            self.dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"model.embed_tokens.weight":"model.safetensors"}}"#,
        )
        .unwrap();
    }

    fn load(&self, tied: bool) -> Result<weights::Weights, CkError> {
        self.write();
        let ck = tensorfold_core::checkpoint::Checkpoint::open(&self.dir).unwrap();
        let fmt = Formats::init(JSON.as_bytes()).unwrap();
        let mut c = config::parse(JSON.as_bytes(), None).unwrap();
        c.tied_head = tied;
        let ck: &'static tensorfold_core::checkpoint::Checkpoint = Box::leak(Box::new(ck));
        weights::load(ck, &fmt, &c)
    }
}

impl Drop for Shard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// Mirrors `weights_test.zig:174`: a tied head binds the embedding's own
/// bytes, counts them once and refuses a stored head.
#[test]
fn a_tied_head_binds_the_embeddings_bytes_counts_them_once_and_refuses_a_stored_head() {
    let mut src = Shard::init();
    let untied = src.load(false).unwrap();
    assert!(!untied.tied);
    let untied_bytes = untied.tensor_bytes().unwrap();
    drop(untied);
    assert!(matches!(src.load(true), Err(CkError::TiedHeadInCheckpoint)));
    // drop the stored head's weight, scales and biases, then the tied load
    src.entries
        .retain(|(name, _, _, _)| !name.starts_with("lm_head."));
    let w = src.load(true).unwrap();
    assert!(w.tied);
    let Linear::Quantized {
        weight: ew,
        scales: es,
        biases: eb,
        format: ef,
    } = &w.embed
    else {
        panic!("quantized embedding");
    };
    let Linear::Quantized {
        weight: hw,
        scales: hs,
        biases: hb,
        format: hf,
    } = &w.head
    else {
        panic!("quantized head");
    };
    assert_eq!(ef, hf);
    assert_eq!(ew.data.as_ptr(), hw.data.as_ptr());
    assert_eq!(es.data.as_ptr(), hs.data.as_ptr());
    assert_eq!(eb.data.as_ptr(), hb.data.as_ptr());
    assert_eq!(ew.data, hw.data);
    let head_bytes = ew.data.len() + es.data.len() + eb.data.len();
    assert_eq!(untied_bytes - head_bytes, w.tensor_bytes().unwrap());
}
