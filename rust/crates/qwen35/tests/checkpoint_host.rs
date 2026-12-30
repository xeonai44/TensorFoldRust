//! Host tests of the checkpoint index on small synthetic safetensors files,
//! checked against the Python loader's rules.
//!
//! Mirrors `zig/src/families/qwen3_5/weights/checkpoint_test.zig` (9 tests):
//! HF BF16 names/tied heads/norm sums, unused/stray tensor accounting,
//! embedded and side MTP heads, the dense model's layers/embedding/head, the
//! MoE expert stack and router rows, zero-centred MTP norms and the
//! mixed-width MoE refusal.
//!
//! Labelled adaptations:
//! - `Image` owns its entries in `Vec`s instead of a Zig arena; the synthetic
//!   byte pattern, dtype widths and header layout follow the upstream helper.
//! - `TempDir` uses a per-process counter instead of `std.testing.tmpDir`;
//!   the root path is passed to `Checkpoint::open`.
//! - Zig's tagged union checks (`embed == .bf16`, `config.quant == .bf16`)
//!   become `matches!` on the Rust enums (`Projection`, `aggregate::Config`).
//! - `host.Tensor.shape`'s padded five-dim array is Rust's exact-rank slice.
//! - `expectError` becomes `matches!(..., Err(Error::...))` because the
//!   checkpoint error type is not `PartialEq`.
//! - `ck.main.get(key)`, `ck.head()`, `ck.mtp()` return `Result`s and borrow
//!   without an arena argument; `full_read` scopes each temporary.
//! - Upstream's `std.testing.log_level = .err` around the mixed-width refusal
//!   has no Rust analogue; the refusal is logged to stderr as before.

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use tensorfold_core::quant::aggregate;
use tensorfold_core::quant::convert;
use tensorfold_qwen35::checkpoint::{Checkpoint, Error};
use tensorfold_qwen35::host::{Body, Mlp, Projection};
use tensorfold_safetensors::DType;

const DENSE_CONFIG: &str = concat!(
    r#"{"model_type": "qwen3_5", "tie_word_embeddings": true,"#,
    r#" "quantization": {"group_size": 32, "bits": 4, "mode": "affine"},"#,
    r#" "text_config": {"hidden_size": 64, "intermediate_size": 32, "num_hidden_layers": 2,"#,
    r#"  "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32, "linear_num_key_heads": 1,"#,
    r#"  "linear_num_value_heads": 2, "linear_key_head_dim": 32, "linear_value_head_dim": 16,"#,
    r#"  "linear_conv_kernel_dim": 4, "vocab_size": 16, "full_attention_interval": 2,"#,
    r#"  "layer_types": ["linear_attention", "full_attention"], "eos_token_id": 1}}"#
);

const MOE_CONFIG: &str = concat!(
    r#"{"model_type": "qwen3_5_moe", "tie_word_embeddings": true,"#,
    r#" "quantization": {"group_size": 32, "bits": 4, "mode": "affine","#,
    r#"   "language_model.model.layers.0.mlp.gate": {"group_size": 32, "bits": 8},"#,
    r#"   "language_model.model.layers.0.mlp.shared_expert_gate": {"group_size": 32, "bits": 8}},"#,
    r#" "text_config": {"hidden_size": 64, "num_hidden_layers": 1, "num_attention_heads": 2,"#,
    r#"  "num_key_value_heads": 1, "head_dim": 32, "linear_num_key_heads": 1, "linear_num_value_heads": 2,"#,
    r#"  "linear_key_head_dim": 32, "linear_value_head_dim": 16, "linear_conv_kernel_dim": 4, "vocab_size": 16,"#,
    r#"  "full_attention_interval": 1, "num_experts": 2, "num_experts_per_tok": 1, "moe_intermediate_size": 32,"#,
    r#"  "shared_expert_intermediate_size": 32, "eos_token_id": 1}}"#
);

const L: &str = "language_model.model.";

const HF_CONFIG: &str = concat!(
    r#"{"model_type":"qwen3_5","dtype":"bfloat16","tie_word_embeddings":true,"#,
    r#" "text_config":{"hidden_size":64,"intermediate_size":32,"num_hidden_layers":2,"#,
    r#" "num_attention_heads":2,"num_key_value_heads":1,"head_dim":32,"linear_num_key_heads":1,"#,
    r#" "linear_num_value_heads":2,"linear_key_head_dim":32,"linear_value_head_dim":16,"#,
    r#" "linear_conv_kernel_dim":4,"vocab_size":16,"full_attention_interval":2,"#,
    r#" "mtp_num_hidden_layers":0,"layer_types":["linear_attention","full_attention"],"eos_token_id":1}}"#
);

/// The same MoE layer with the shared expert at 8-bit and its own width: its
/// projections cannot stack into the stack (`checkpoint_test.zig:523`).
const MIXED_CONFIG: &str = concat!(
    r#"{"model_type": "qwen3_5_moe", "tie_word_embeddings": true,"#,
    r#" "quantization": {"group_size": 32, "bits": 4, "mode": "affine","#,
    r#"   "language_model.model.layers.0.mlp.gate": {"group_size": 32, "bits": 8},"#,
    r#"   "language_model.model.layers.0.mlp.shared_expert_gate": {"group_size": 32, "bits": 8},"#,
    r#"   "language_model.model.layers.0.mlp.shared_expert.gate_proj": {"group_size": 32, "bits": 8},"#,
    r#"   "language_model.model.layers.0.mlp.shared_expert.up_proj": {"group_size": 32, "bits": 8},"#,
    r#"   "language_model.model.layers.0.mlp.shared_expert.down_proj": {"group_size": 32, "bits": 8}},"#,
    r#" "text_config": {"hidden_size": 64, "num_hidden_layers": 1, "num_attention_heads": 2,"#,
    r#"  "num_key_value_heads": 1, "head_dim": 32, "linear_num_key_heads": 1, "linear_num_value_heads": 2,"#,
    r#"  "linear_key_head_dim": 32, "linear_value_head_dim": 16, "linear_conv_kernel_dim": 4, "vocab_size": 16,"#,
    r#"  "full_attention_interval": 1, "num_experts": 2, "num_experts_per_tok": 1, "moe_intermediate_size": 32,"#,
    r#"  "shared_expert_intermediate_size": 32, "eos_token_id": 1}}"#
);

static NEXT_DIR: AtomicUsize = AtomicUsize::new(0);

struct TempDir(std::path::PathBuf);

impl TempDir {
    fn new() -> TempDir {
        let id = NEXT_DIR.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "tensorfold-checkpoint-host-{}-{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir");
        TempDir(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// One tensor of a synthetic file: `bytes` are a name-seeded pattern
/// (`checkpoint_test.zig:13-85`).
struct Entry {
    name: String,
    dtype: String,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

/// The upstream `Image`: entries appended in order, an optional norm fill.
struct Image {
    entries: Vec<Entry>,
    /// When set, every bf16 tensor named for a norm holds this value's bits
    /// instead of the pattern.
    norm: Option<u16>,
}

impl Image {
    fn new() -> Image {
        Image {
            entries: Vec::new(),
            norm: None,
        }
    }

    fn elems(shape: &[usize]) -> usize {
        shape.iter().product()
    }

    /// A tensor whose bytes are a pattern seeded by its name (`bits` per
    /// element for the size: 2 for BF16, else 4).
    fn put(&mut self, name: &str, dtype: &str, shape: &[usize]) {
        let size: usize = if dtype == "BF16" { 2 } else { 4 };
        let mut bytes = vec![0u8; Self::elems(shape) * size];
        let mut seed: u8 = 0;
        for c in name.bytes() {
            seed = seed.wrapping_add(c);
        }
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = seed.wrapping_add((i as u8).wrapping_mul(7));
        }
        // bf16 patterns stay finite: a high byte under 0x40 is a small
        // positive number
        if size == 2 {
            for j in (1..bytes.len()).step_by(2) {
                bytes[j] &= 0x3F;
            }
        }
        if let Some(v) = self.norm
            && size == 2
            && name.contains("norm")
        {
            for word in bytes.chunks_exact_mut(2) {
                word.copy_from_slice(&v.to_le_bytes());
            }
        }
        self.entries.push(Entry {
            name: name.to_owned(),
            dtype: dtype.to_owned(),
            shape: shape.to_vec(),
            bytes,
        });
    }

    /// An affine projection `[n, k]` at `bits`: words, scales and biases
    /// (`checkpoint_test.zig:53`).
    fn affine(&mut self, name: &str, n: usize, k: usize, bits: usize, group: usize) {
        self.put(&format!("{name}.weight"), "U32", &[n, k * bits / 32]);
        self.put(&format!("{name}.scales"), "BF16", &[n, k / group]);
        self.put(&format!("{name}.biases"), "BF16", &[n, k / group]);
    }

    fn find(&self, name: &str) -> &[u8] {
        for e in &self.entries {
            if e.name == name {
                return &e.bytes;
            }
        }
        unreachable!("missing synthetic tensor {name}");
    }

    fn write(&self, dir: &Path, file: &str) {
        let mut header = String::from("{");
        let mut data: Vec<u8> = Vec::new();
        for (i, e) in self.entries.iter().enumerate() {
            let start = data.len();
            data.extend_from_slice(&e.bytes);
            if i > 0 {
                header.push(',');
            }
            header.push_str(&format!(
                "\"{}\":{{\"dtype\":\"{}\",\"shape\":[",
                e.name, e.dtype
            ));
            for (j, d) in e.shape.iter().enumerate() {
                if j > 0 {
                    header.push(',');
                }
                header.push_str(&d.to_string());
            }
            header.push_str(&format!("],\"data_offsets\":[{start},{}]}}", data.len()));
        }
        header.push('}');
        let mut out = Vec::with_capacity(8 + header.len() + data.len());
        out.extend_from_slice(&(header.len() as u64).to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(&data);
        std::fs::write(dir.join(file), out).expect("write safetensors");
    }
}

fn norms(img: &mut Image, base: &str) {
    img.put(&format!("{base}input_layernorm.weight"), "BF16", &[64]);
    img.put(
        &format!("{base}post_attention_layernorm.weight"),
        "BF16",
        &[64],
    );
}

fn attention(img: &mut Image, base: &str) {
    let shapes: [(&str, usize); 4] = [
        ("q_proj", 64),
        ("k_proj", 32),
        ("v_proj", 32),
        ("o_proj", 64),
    ];
    for (name, rows) in shapes {
        img.affine(&format!("{base}self_attn.{name}"), rows, 64, 4, 32);
    }
    img.put(&format!("{base}self_attn.q_norm.weight"), "BF16", &[32]);
    img.put(&format!("{base}self_attn.k_norm.weight"), "BF16", &[32]);
}

fn trunk(img: &mut Image) {
    img.affine(&format!("{L}embed_tokens"), 16, 64, 4, 32);
    img.put(&format!("{L}norm.weight"), "BF16", &[64]);
}

fn hf_files(img: &mut Image, dir: &Path, tied: bool) {
    let p = "model.language_model.";
    img.put(&format!("{p}embed_tokens.weight"), "BF16", &[16, 64]);
    img.put(&format!("{p}norm.weight"), "BF16", &[64]);
    if !tied {
        img.put("lm_head.weight", "BF16", &[16, 64]);
    }
    for l in ["layers.0.", "layers.1."] {
        let base = format!("{p}{l}");
        norms(img, &base);
        img.put(&format!("{base}mlp.gate_proj.weight"), "BF16", &[32, 64]);
        img.put(&format!("{base}mlp.up_proj.weight"), "BF16", &[32, 64]);
        img.put(&format!("{base}mlp.down_proj.weight"), "BF16", &[64, 32]);
    }
    let lin = format!("{p}layers.0.linear_attn.");
    img.put(&format!("{lin}in_proj_qkv.weight"), "BF16", &[96, 64]);
    img.put(&format!("{lin}in_proj_z.weight"), "BF16", &[32, 64]);
    img.put(&format!("{lin}in_proj_a.weight"), "BF16", &[2, 64]);
    img.put(&format!("{lin}in_proj_b.weight"), "BF16", &[2, 64]);
    img.put(&format!("{lin}out_proj.weight"), "BF16", &[64, 32]);
    img.put(&format!("{lin}conv1d.weight"), "BF16", &[96, 1, 4]);
    img.put(&format!("{lin}A_log"), "BF16", &[2]);
    img.put(&format!("{lin}dt_bias"), "BF16", &[2]);
    img.put(&format!("{lin}norm.weight"), "BF16", &[16]);
    let full = format!("{p}layers.1.self_attn.");
    img.put(&format!("{full}q_proj.weight"), "BF16", &[128, 64]);
    img.put(&format!("{full}k_proj.weight"), "BF16", &[32, 64]);
    img.put(&format!("{full}v_proj.weight"), "BF16", &[32, 64]);
    img.put(&format!("{full}o_proj.weight"), "BF16", &[64, 64]);
    img.put(&format!("{full}q_norm.weight"), "BF16", &[32]);
    img.put(&format!("{full}k_norm.weight"), "BF16", &[32]);
    img.put("model.visual.unrelated.weight", "BF16", &[4]);
    img.write(dir, "model.safetensors");
    let cfg = if tied {
        HF_CONFIG.to_owned()
    } else {
        HF_CONFIG.replace("true", "false")
    };
    std::fs::write(dir.join("config.json"), cfg).expect("write config");
}

/// The dense test model: a linear layer, a full one, the vision tower to
/// skip and the MTP head in a side file (`checkpoint_test.zig:221`).
fn dense_files(img: &mut Image, side: &mut Image, dir: &Path) {
    trunk(img);
    norms(img, &format!("{L}layers.0."));
    let lin = format!("{L}layers.0.linear_attn.");
    img.affine(&format!("{lin}in_proj_qkv"), 96, 64, 4, 32);
    img.affine(&format!("{lin}in_proj_z"), 32, 64, 4, 32);
    img.affine(&format!("{lin}in_proj_a"), 2, 64, 4, 32);
    img.affine(&format!("{lin}in_proj_b"), 2, 64, 4, 32);
    img.put(&format!("{lin}conv1d.weight"), "BF16", &[96, 4, 1]);
    img.put(&format!("{lin}A_log"), "BF16", &[2]);
    img.put(&format!("{lin}dt_bias"), "BF16", &[2]);
    img.put(&format!("{lin}norm.weight"), "BF16", &[16]);
    img.affine(&format!("{lin}out_proj"), 64, 32, 4, 32);
    for l in ["layers.0.", "layers.1."] {
        img.affine(&format!("{L}{l}mlp.gate_proj"), 32, 64, 4, 32);
        img.affine(&format!("{L}{l}mlp.up_proj"), 32, 64, 4, 32);
        img.affine(&format!("{L}{l}mlp.down_proj"), 64, 32, 4, 32);
    }
    norms(img, &format!("{L}layers.1."));
    attention(img, &format!("{L}layers.1."));
    img.put("vision_tower.patch_embed.weight", "BF16", &[4]);

    side.put("mtp.pre_fc_norm_embedding.weight", "BF16", &[64]);
    side.put("mtp.pre_fc_norm_hidden.weight", "BF16", &[64]);
    side.put("mtp.norm.weight", "BF16", &[64]);
    side.affine("mtp.fc", 64, 128, 4, 32);
    norms(side, "mtp.layers.0.");
    attention(side, "mtp.layers.0.");
    side.affine("mtp.layers.0.mlp.gate_proj", 32, 64, 4, 32);
    side.affine("mtp.layers.0.mlp.up_proj", 32, 64, 4, 32);
    side.affine("mtp.layers.0.mlp.down_proj", 64, 32, 4, 32);

    img.write(dir, "model.safetensors");
    side.write(dir, "mtp.safetensors");
    std::fs::write(dir.join("config.json"), DENSE_CONFIG).expect("write config");
}

/// A full pass over the opened checkpoint: embedding, norm, head, every layer
/// and the MTP head (`checkpoint_test.zig:259`).
fn full_read(ck: &Checkpoint) {
    let _embed = ck.embed().expect("embed");
    let _final = ck.final_norm().expect("final norm");
    if let Some(_head) = ck.head().expect("head") {}
    for i in 0..ck.spec().n_layers {
        let _layer = ck.layer(i).expect("layer");
    }
    if let Some(_head) = ck.mtp().expect("mtp") {}
}

fn open(dir: &TempDir) -> Checkpoint {
    Checkpoint::open(dir.path()).expect("open checkpoint")
}

/// bf16 `0x3b80` is `1/256`; `1 + w` is `1.00390625`, exact in fp32.
const ONE_PLUS_W: f32 = 1.0 + 1.0 / 256.0;

/// Mirrors `checkpoint_test.zig:156  test "Qwen HIP BF16: actual checkpoint reads use HF names, tied heads and lossless FP32 norm sums"`.
#[test]
fn qwen_hip_bf16_actual_checkpoint_reads_use_hf_names_tied_heads_and_lossless_fp32_norm_sums() {
    for tied in [true, false] {
        let mut img = Image::new();
        img.norm = Some(0x3b80); // 1/256: 1+w is halfway between two BF16 values and must stay FP32
        let tmp = TempDir::new();
        hf_files(&mut img, tmp.path(), tied);
        let mut ck = open(&tmp);
        assert!(matches!(ck.config.quant, aggregate::Config::Bf16(_)));
        {
            let embed = ck.embed().expect("embed");
            let Projection::Bf16(h) = &embed else {
                panic!("expected bf16 embedding");
            };
            assert_eq!(embed.bytes(), 16 * 64 * 2);
            assert_eq!(
                convert::load(
                    DType::BF16,
                    img.find("model.language_model.embed_tokens.weight"),
                    5
                ),
                convert::load(DType::BF16, h.weight.data, 5)
            );
        }
        // a chat checkpoint (`engine.chatBf16`) widens the same projections to
        // fp32 dense, value for value
        ck.main.widen = true;
        {
            let wide = ck.embed().expect("wide embed");
            let Projection::Dense(d) = &wide else {
                panic!("expected dense embedding");
            };
            assert_eq!(d.weight.dtype, DType::F32);
            assert_eq!(wide.bytes(), 16 * 64 * 4);
            assert_eq!(
                convert::load(
                    DType::BF16,
                    img.find("model.language_model.embed_tokens.weight"),
                    5
                ),
                convert::load(DType::F32, &d.weight.data, 5)
            );
        }
        ck.main.widen = false;
        assert_eq!(tied, ck.head().expect("head").is_none());
        let norm = ck.final_norm().expect("final norm");
        assert_eq!(convert::load(DType::F32, norm.data, 0), ONE_PLUS_W);
        let l0 = ck.layer(0).expect("layer 0");
        let Body::Linear(lin) = &l0.body else {
            panic!("linear attention layer");
        };
        assert_eq!(
            convert::load(DType::F32, lin.input_norm.data, 0),
            ONE_PLUS_W
        );
        assert_eq!(convert::load(DType::F32, lin.gnorm.data, 0), 0.00390625);
        assert!(lin.conv.is(DType::F32, &[96, 4]));
        assert_eq!(
            convert::load(
                DType::BF16,
                img.find("model.language_model.layers.0.linear_attn.conv1d.weight"),
                9
            ),
            convert::load(DType::F32, lin.conv.data, 9)
        );
        let l1 = ck.layer(1).expect("layer 1");
        let Body::Full(full) = &l1.body else {
            panic!("full attention layer");
        };
        assert_eq!(convert::load(DType::F32, full.q_norm.data, 0), ONE_PLUS_W);
        let source = ck
            .main
            .get("model.language_model.norm.weight")
            .expect("norm source");
        assert_eq!(convert::load(DType::BF16, source.data, 0), 0.00390625);
        assert!(ck.mtp().expect("mtp").is_none());
    }
}

/// Mirrors `checkpoint_test.zig:277  test "a full read leaves no unused tensor; a stray or shadowed one is counted"`.
#[test]
fn a_full_read_leaves_no_unused_tensor_a_stray_or_shadowed_one_is_counted() {
    for extra in [
        None,
        Some("language_model.model.stray.weight"),
        Some("language_model.mtp.extra.weight"),
    ] {
        let mut img = Image::new();
        let mut side = Image::new();
        let tmp = TempDir::new();
        dense_files(&mut img, &mut side, tmp.path());
        if let Some(name) = extra {
            img.put(name, "BF16", &[4]);
            img.write(tmp.path(), "model.safetensors");
        }
        let ck = open(&tmp);
        full_read(&ck);
        let want: usize = if extra.is_some_and(|name| name.contains("stray")) {
            1
        } else {
            0
        };
        assert_eq!(want, ck.unused());
    }
}

/// Mirrors `checkpoint_test.zig:302  test "an MTP head kept in the model's own shards is read and leaves nothing"`.
#[test]
fn an_mtp_head_kept_in_the_models_own_shards_is_read_and_leaves_nothing() {
    let mut img = Image::new();
    let mut side = Image::new();
    let tmp = TempDir::new();
    dense_files(&mut img, &mut side, tmp.path());
    // the same head among the model's tensors, in the Flash Next shape (no
    // language_model. prefix)
    img.put("mtp.norm_e.weight", "BF16", &[64]);
    img.put("mtp.norm_h.weight", "BF16", &[64]);
    img.put("mtp.q_norm.weight", "BF16", &[32]);
    img.put("mtp.k_norm.weight", "BF16", &[32]);
    img.put("mtp.final_norm.weight", "BF16", &[64]);
    img.affine("mtp.fc_e", 64, 64, 4, 32);
    img.affine("mtp.fc_h", 64, 64, 4, 32);
    for p in ["q_proj", "k_proj", "v_proj", "o_proj"] {
        img.affine(&format!("mtp.{p}"), 64, 64, 4, 32);
    }
    img.write(tmp.path(), "model.safetensors");
    // the side file stays away: a second write without it leaves only the
    // model's
    std::fs::remove_file(tmp.path().join("mtp.safetensors")).expect("remove side file");
    let ck = open(&tmp);
    full_read(&ck);
    assert_eq!(0, ck.unused());
}

/// Mirrors `checkpoint_test.zig:332  test "a stray tensor in the MTP side file refuses by name"`.
#[test]
fn a_stray_tensor_in_the_mtp_side_file_refuses_by_name() {
    let mut img = Image::new();
    let mut side = Image::new();
    let tmp = TempDir::new();
    dense_files(&mut img, &mut side, tmp.path());
    side.put("mtp.stray.weight", "BF16", &[4]);
    side.write(tmp.path(), "mtp.safetensors");
    let ck = open(&tmp);
    assert!(matches!(ck.mtp(), Err(Error::UnusedQwen35Tensors)));
}

/// Mirrors `checkpoint_test.zig:349  test "a tied bf16 checkpoint's stored head is scoped out; a stray text tensor is counted"`.
#[test]
fn a_tied_bf16_checkpoints_stored_head_is_scoped_out_a_stray_text_tensor_is_counted() {
    for extra in [
        None,
        Some("lm_head.weight"),
        Some("model.language_model.stray.weight"),
    ] {
        let mut img = Image::new();
        img.norm = Some(0x3b80);
        let tmp = TempDir::new();
        hf_files(&mut img, tmp.path(), true);
        if let Some(name) = extra {
            img.put(name, "BF16", &[4]);
            img.write(tmp.path(), "model.safetensors");
        }
        let ck = open(&tmp);
        full_read(&ck);
        let want: usize = if extra.is_some_and(|name| name.contains("stray")) {
            1
        } else {
            0
        };
        assert_eq!(want, ck.unused());
    }
}

/// Mirrors `checkpoint_test.zig:373  test "a dense model: layers, embedding, tied head and the MTP side file"`.
#[test]
fn a_dense_model_layers_embedding_tied_head_and_the_mtp_side_file() {
    let mut img = Image::new();
    let mut side = Image::new();
    let tmp = TempDir::new();
    dense_files(&mut img, &mut side, tmp.path());
    let ck = open(&tmp);

    let embed = ck.embed().expect("embed");
    let Projection::Mlx(mlx) = &embed else {
        panic!("expected mlx embedding");
    };
    assert_eq!(mlx.bits, 4);
    // host.Tensor's padded five-dim shape is Rust's exact rank-2 slice
    assert_eq!(mlx.words.rank(), 2);
    assert_eq!(mlx.words.dtype, DType::I32);
    assert_eq!(mlx.words.shape, &[16usize, 8]);
    assert!(ck.head().expect("head").is_none());
    let final_norm = ck.final_norm().expect("final norm");
    assert_eq!(
        convert::load(DType::BF16, img.find(&format!("{L}norm.weight")), 5),
        convert::load(DType::F32, final_norm.data, 5)
    );

    let lin = format!("{L}layers.0.linear_attn.");
    let l0 = ck.layer(0).expect("layer 0");
    let Body::Linear(x) = &l0.body else {
        panic!("linear attention layer");
    };
    // the conv weight loses its trailing 1 and is widened to fp32
    assert_eq!(x.conv.rank(), 2);
    assert_eq!(x.conv.dtype, DType::F32);
    assert_eq!(x.conv.shape[1], 4);
    assert_eq!(
        convert::load(DType::BF16, img.find(&format!("{lin}conv1d.weight")), 9),
        convert::load(DType::F32, x.conv.data, 9)
    );
    let Projection::Mlx(qkv) = &x.qkv else {
        panic!("expected mlx qkv");
    };
    assert_eq!(qkv.words.shape[0], 96);
    assert_eq!(
        qkv.words.data,
        img.find(&format!("{lin}in_proj_qkv.weight"))
    );
    assert_eq!(qkv.scales.dtype, DType::BF16);
    assert_eq!(x.gnorm.shape.iter().product::<usize>(), 16);
    assert!(matches!(x.mlp, Mlp::Dense(_)));

    let l1 = ck.layer(1).expect("layer 1");
    let Body::Full(full) = &l1.body else {
        panic!("full attention layer");
    };
    assert_eq!(full.q.rows(), 64);
    assert!(matches!(ck.layer(2), Err(Error::InvalidModel)));

    let head = ck.mtp().expect("mtp").expect("head");
    assert!(head.gated);
    assert!(head.head.is_none());
    assert!(matches!(head.mlp, Some(Mlp::Dense(_))));
    // fc [64, 128] splits into two [64, 64] halves, row by row, words and
    // tables on the same boundary
    let words = side.find("mtp.fc.weight");
    let scales = side.find("mtp.fc.scales");
    let (Projection::Mlx(fc_e), Projection::Mlx(fc_h)) = (&head.fc_e, &head.fc_h) else {
        panic!("expected mlx fc halves");
    };
    for r in [0usize, 63] {
        assert_eq!(&words[r * 64..][..32], &fc_e.words.data[r * 32..][..32]);
        assert_eq!(
            &words[r * 64 + 32..][..32],
            &fc_h.words.data[r * 32..][..32]
        );
        assert_eq!(&scales[r * 8 + 4..][..4], &fc_h.scales.data[r * 4..][..4]);
    }
}

/// Mirrors `checkpoint_test.zig:428  test "MoE experts: gate and up fused per expert, the shared expert last, router rows with the shared gate last"`.
#[test]
fn moe_experts_gate_and_up_fused_per_expert_the_shared_expert_last_router_rows_with_the_shared_gate_last()
 {
    let mut img = Image::new();
    let tmp = TempDir::new();
    let base = format!("{L}layers.0.");
    let mlp = format!("{base}mlp.");
    trunk(&mut img);
    norms(&mut img, &base);
    attention(&mut img, &base);
    img.affine(&format!("{mlp}gate"), 2, 64, 8, 32);
    img.affine(&format!("{mlp}shared_expert_gate"), 1, 64, 8, 32);
    for p in ["gate_proj", "up_proj"] {
        for part in ["weight", "scales", "biases"] {
            let small = part == "weight";
            img.put(
                &format!("{mlp}switch_mlp.{p}.{part}"),
                if small { "U32" } else { "BF16" },
                if small { &[2, 32, 8] } else { &[2, 32, 2] },
            );
            img.put(
                &format!("{mlp}shared_expert.{p}.{part}"),
                if small { "U32" } else { "BF16" },
                if small { &[32, 8] } else { &[32, 2] },
            );
        }
    }
    for part in ["weight", "scales", "biases"] {
        let small = part == "weight";
        img.put(
            &format!("{mlp}switch_mlp.down_proj.{part}"),
            if small { "U32" } else { "BF16" },
            if small { &[2, 64, 4] } else { &[2, 64, 1] },
        );
        // the shared expert may carry a leading 1
        img.put(
            &format!("{mlp}shared_expert.down_proj.{part}"),
            if small { "U32" } else { "BF16" },
            if small { &[1, 64, 4] } else { &[1, 64, 1] },
        );
    }
    img.write(tmp.path(), "model.safetensors");
    std::fs::write(tmp.path().join("config.json"), MOE_CONFIG).expect("write config");
    let ck = open(&tmp);
    assert!(ck.mtp().expect("mtp").is_none());
    let layer = ck.layer(0).expect("layer 0");
    let Body::Full(full) = &layer.body else {
        panic!("full attention layer");
    };
    let Mlp::Routed(r) = &full.mlp else {
        panic!("routed mlp");
    };
    let e = &r.experts;
    assert!(e.gated && e.count == 3 && e.width == 32 && e.dims == 64);
    let aggregate::Host::Mlx(fused) = &e.fused else {
        panic!("expected mlx fused stack");
    };
    assert_eq!(fused.words.shape[0], 3);
    assert_eq!(fused.words.shape[1], 64);
    let per = 32 * 8 * 4;
    let gate = img.find(&format!("{mlp}switch_mlp.gate_proj.weight"));
    let up = img.find(&format!("{mlp}switch_mlp.up_proj.weight"));
    let fused = &fused.words.data;
    assert_eq!(&gate[per..2 * per], &fused[(2 * per)..][..per]);
    assert_eq!(&up[per..2 * per], &fused[(2 * per) + per..][..per]);
    assert_eq!(
        img.find(&format!("{mlp}shared_expert.gate_proj.weight")),
        &fused[2 * 2 * per..][..per]
    );
    assert_eq!(
        img.find(&format!("{mlp}shared_expert.up_proj.weight")),
        &fused[2 * 2 * per + per..][..per]
    );
    let aggregate::Host::Mlx(down) = &e.down else {
        panic!("expected mlx down stack");
    };
    assert_eq!(
        img.find(&format!("{mlp}shared_expert.down_proj.scales")),
        &down.scales.data[2 * 64 * 2..][..64 * 2]
    );
    // the router: 8-bit codes unpacked as s * q + b, rounded to bf16, the
    // shared gate row last
    assert_eq!(&r.router.shape[..2], &[3usize, 64]);
    let words = img.find(&format!("{mlp}gate.weight"));
    let scales = img.find(&format!("{mlp}gate.scales"));
    let biases = img.find(&format!("{mlp}gate.biases"));
    for i in [0usize, 7, 70, 127] {
        let row = i / 64;
        let code = f32::from(words[i]);
        let g = row * 2 + (i % 64) / 32;
        let want = convert::bf16(
            code * convert::load(DType::BF16, scales, g) + convert::load(DType::BF16, biases, g),
        );
        assert_eq!(
            want,
            u16::from_le_bytes(r.router.data[2 * i..][..2].try_into().expect("2 bytes"))
        );
        assert_eq!(
            u32::from(want) << 16,
            u32::from_le_bytes(r.rows32.data[4 * i..][..4].try_into().expect("4 bytes"))
        );
    }
    let shared_words = img.find(&format!("{mlp}shared_expert_gate.weight"));
    let last = f32::from(shared_words[5]);
    let sg = 0;
    assert_eq!(
        convert::bf16(
            last * convert::load(
                DType::BF16,
                img.find(&format!("{mlp}shared_expert_gate.scales")),
                sg,
            ) + convert::load(
                DType::BF16,
                img.find(&format!("{mlp}shared_expert_gate.biases")),
                sg,
            )
        ),
        u16::from_le_bytes(
            r.router.data[2 * (128 + 5)..][..2]
                .try_into()
                .expect("2 bytes")
        )
    );
}

/// Mirrors `checkpoint_test.zig:501  test "an MTP head shipped zero-centered gets back the 1 the trunk has baked in; a baked head keeps its gains"`.
#[test]
fn an_mtp_head_shipped_zero_centered_gets_back_the_1_the_trunk_has_baked_in_a_baked_head_keeps_its_gains()
 {
    // bf16 0.25 (mlx-serve's zero-centered head) reads as 1.25; bf16 1.25
    // (baked) stays 1.25
    for bits in [0x3E80u16, 0x3FA0] {
        let mut img = Image::new();
        let mut side = Image::new();
        side.norm = Some(bits);
        let tmp = TempDir::new();
        dense_files(&mut img, &mut side, tmp.path());
        let ck = open(&tmp);
        let head = ck.mtp().expect("mtp").expect("head");
        for t in [
            &head.fc_e_norm,
            &head.fc_h_norm,
            &head.q_norm,
            &head.k_norm,
            &head.final_norm,
            head.input_norm.as_ref().expect("input norm"),
            head.post_norm.as_ref().expect("post norm"),
        ] {
            assert_eq!(convert::load(DType::F32, t.data, 3), 1.25);
        }
    }
}

/// Mirrors `checkpoint_test.zig:539  test "a mixed-width MoE checkpoint: this bridge stacks the shared expert, so it refuses one beside the stack"`.
#[test]
fn a_mixed_width_moe_checkpoint_this_bridge_stacks_the_shared_expert_so_it_refuses_one_beside_the_stack()
 {
    let mut img = Image::new();
    let tmp = TempDir::new();
    let base = format!("{L}layers.0.");
    let mlp = format!("{base}mlp.");
    trunk(&mut img);
    norms(&mut img, &base);
    attention(&mut img, &base);
    img.affine(&format!("{mlp}gate"), 2, 64, 8, 32);
    img.affine(&format!("{mlp}shared_expert_gate"), 1, 64, 8, 32);
    // the routed stack at 4-bit (rank 3, experts first); the shared expert
    // at 8-bit, its own rank-2 projections
    let stack: [(&str, [usize; 3], [usize; 3]); 3] = [
        ("gate_proj", [2, 32, 8], [2, 32, 2]),
        ("up_proj", [2, 32, 8], [2, 32, 2]),
        ("down_proj", [2, 64, 4], [2, 64, 1]),
    ];
    for (suffix, words, table) in stack {
        for part in ["weight", "scales", "biases"] {
            let w = part == "weight";
            img.put(
                &format!("{mlp}switch_mlp.{suffix}.{part}"),
                if w { "U32" } else { "BF16" },
                if w { &words } else { &table },
            );
        }
    }
    img.affine(&format!("{mlp}shared_expert.gate_proj"), 32, 64, 8, 32);
    img.affine(&format!("{mlp}shared_expert.up_proj"), 32, 64, 8, 32);
    img.affine(&format!("{mlp}shared_expert.down_proj"), 64, 32, 8, 32);
    img.write(tmp.path(), "model.safetensors");
    std::fs::write(tmp.path().join("config.json"), MIXED_CONFIG).expect("write config");
    let ck = open(&tmp);
    assert!(matches!(ck.layer(0), Err(Error::UnexpectedTensor)));
}
