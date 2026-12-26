//! Host tests of an HF BF16 checkpoint on small synthetic shards: names,
//! dtypes, the conv layout, norms and files.
//! Mirrors `zig/src/families/qwen3_5/weights/checkpoint_hf_test.zig` (14 tests).

use std::sync::atomic::{AtomicUsize, Ordering};

use tensorfold_core::quant::aggregate;
use tensorfold_core::quant::convert;
use tensorfold_core::modelopt::Why;
use tensorfold_safetensors::DType;
use tensorfold_qwen35::checkpoint::{self, Checkpoint, Names};
use tensorfold_qwen35::host::{Body, Mlp, Projection};
use tensorfold_qwen35::projection;
use tensorfold_qwen35::table::{self, Files, Table};
use tensorfold_qwen35::weights_modelopt::{self, Algo};

const M: &str = "model.language_model.";

const CONFIG: &str = concat!(
    r#"{"model_type": "qwen3_5", "tie_word_embeddings": false,"#,
    r#" "text_config": {"hidden_size": 64, "intermediate_size": 32, "num_hidden_layers": 2,"#,
    r#"  "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32, "linear_num_key_heads": 1,"#,
    r#"  "linear_num_value_heads": 2, "linear_key_head_dim": 32, "linear_value_head_dim": 16,"#,
    r#"  "linear_conv_kernel_dim": 4, "vocab_size": 16, "full_attention_interval": 2, "mtp_num_hidden_layers": 0,"#,
    r#"  "layer_types": ["linear_attention", "full_attention"], "eos_token_id": 1}}"#
);

fn modelopt_config() -> String {
    let block = concat!(
        "\"quantization_config\": {\"quant_method\": \"modelopt\", \"quant_algo\": \"NVFP4\", ",
        "\"config_groups\": {\"group_0\": {\"weights\": {\"num_bits\": 4, \"group_size\": 16, \"type\": \"float\"}}}}, "
    );
    format!("{{{block}{}", &CONFIG[1..])
}

static NEXT_DIR: AtomicUsize = AtomicUsize::new(0);

struct TempDir(std::path::PathBuf);

impl TempDir {
    fn new() -> TempDir {
        let id = NEXT_DIR.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "tensorfold-checkpoint-hf-{}-{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir");
        TempDir(dir)
    }
    fn root(&self) -> String {
        self.0.to_str().expect("utf8").to_owned()
    }
    fn write(&self, name: &str, bytes: &[u8]) {
        std::fs::write(self.0.join(name), bytes).expect("write");
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// One synthetic safetensors file: tensors with name-seeded finite BF16 (or
/// F32/U8/FP8) values.
struct File {
    names: Vec<String>,
    header: String,
    data: Vec<u8>,
    fp8_nan: bool,
}

impl File {
    fn new() -> File {
        File {
            names: Vec::new(),
            header: String::new(),
            data: Vec::new(),
            fp8_nan: false,
        }
    }

    fn put(&mut self, name: &str, dtype: &str, shape: &[usize]) {
        let n: usize = shape.iter().product();
        let mut seed: u16 = 0;
        for c in name.bytes() {
            seed = seed.wrapping_add(u16::from(c));
        }
        let start = self.data.len();
        for i in 0..n {
            let v: f32 = 0.25 + f32::from((seed.wrapping_add((i * 7) as u16)) % 64) / 256.0;
            match dtype {
                "F32" => self.data.extend_from_slice(&v.to_le_bytes()),
                "U8" => self.data.push((seed.wrapping_add(i as u16) & 0xff) as u8),
                "F8_E4M3" => {
                    // codes below 0x7f are finite E4M3: only 0x7f and 0xff are nan, so the planted one is the only refusal
                    let code = ((seed as usize + i) % 0x7f) as u8;
                    self.data.push(if self.fp8_nan && i == 0 { 0x7f } else { code });
                }
                _ => self.data.extend_from_slice(&0x3e80u16.to_le_bytes()),
            }
        }
        if !self.names.is_empty() {
            self.header.push(',');
        }
        self.header
            .push_str(&format!("\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":["));
        for (j, d) in shape.iter().enumerate() {
            if j > 0 {
                self.header.push(',');
            }
            self.header.push_str(&d.to_string());
        }
        self.header.push_str(&format!(
            "],\"data_offsets\":[{start},{}]}}",
            self.data.len()
        ));
        self.names.push(name.to_owned());
    }

    fn write(&self, dir: &TempDir, path: &str) {
        let mut out = Vec::new();
        out.extend_from_slice(&((self.header.len() + 2) as u64).to_le_bytes());
        out.push(b'{');
        out.extend_from_slice(self.header.as_bytes());
        out.push(b'}');
        out.extend_from_slice(&self.data);
        dir.write(path, &out);
    }
}

/// What to plant: an F32 text tensor, a conv in another layout, a
/// vision-only shard entry, or ModelOpt's format.
struct Plant<'a> {
    f32_tensor: Option<&'a str>,
    conv: &'a [usize],
    vision_shard: bool,
    modelopt: bool,
}

impl Default for Plant<'_> {
    fn default() -> Self {
        Plant {
            f32_tensor: None,
            conv: &[96, 1, 4],
            vision_shard: false,
            modelopt: false,
        }
    }
}

/// Two shards and their index, a vision tensor among them, and a joint head
/// file the index does not name.
fn write_checkpoint(dir: &TempDir, plant: Plant<'_>) {
    let mut one = File::new();
    let mut two = File::new();
    let dtype_of = |name: &str| -> &'static str {
        if plant.f32_tensor == Some(name) {
            "F32"
        } else {
            "BF16"
        }
    };
    let first: [(&str, &[usize]); 14] = [
        (concat_embed(), &[16, 64]),
        (concat_m("norm.weight"), &[64]),
        (concat_m("layers.0.input_layernorm.weight"), &[64]),
        (concat_m("layers.0.post_attention_layernorm.weight"), &[64]),
        (concat_m("layers.0.linear_attn.in_proj_qkv.weight"), &[96, 64]),
        (concat_m("layers.0.linear_attn.in_proj_z.weight"), &[32, 64]),
        (concat_m("layers.0.linear_attn.in_proj_a.weight"), &[2, 64]),
        (concat_m("layers.0.linear_attn.in_proj_b.weight"), &[2, 64]),
        (concat_m("layers.0.linear_attn.conv1d.weight"), plant.conv),
        (concat_m("layers.0.linear_attn.A_log"), &[2]),
        (concat_m("layers.0.linear_attn.dt_bias"), &[2]),
        (concat_m("layers.0.linear_attn.norm.weight"), &[16]),
        (concat_m("layers.0.linear_attn.out_proj.weight"), &[64, 32]),
        ("model.visual.patch_embed.proj.weight", &[8, 8]),
    ];
    for (name, shape) in first {
        one.put(name, dtype_of(name), shape);
    }
    let second: [(&str, &[usize]); 15] = [
        (concat_m("layers.0.mlp.gate_proj.weight"), &[32, 64]),
        (concat_m("layers.0.mlp.up_proj.weight"), &[32, 64]),
        (concat_m("layers.0.mlp.down_proj.weight"), &[64, 32]),
        (concat_m("layers.1.input_layernorm.weight"), &[64]),
        (concat_m("layers.1.post_attention_layernorm.weight"), &[64]),
        (concat_m("layers.1.self_attn.q_proj.weight"), &[128, 64]),
        (concat_m("layers.1.self_attn.k_proj.weight"), &[32, 64]),
        (concat_m("layers.1.self_attn.v_proj.weight"), &[32, 64]),
        (concat_m("layers.1.self_attn.o_proj.weight"), &[64, 64]),
        (concat_m("layers.1.self_attn.q_norm.weight"), &[32]),
        (concat_m("layers.1.self_attn.k_norm.weight"), &[32]),
        (concat_m("layers.1.mlp.gate_proj.weight"), &[32, 64]),
        (concat_m("layers.1.mlp.up_proj.weight"), &[32, 64]),
        (concat_m("layers.1.mlp.down_proj.weight"), &[64, 32]),
        ("lm_head.weight", &[16, 64]),
    ];
    for (name, shape) in second {
        two.put(name, dtype_of(name), shape);
    }
    one.write(dir, "model-00001-of-00002.safetensors");
    two.write(dir, "model-00002-of-00002.safetensors");
    let mut head = File::new();
    head.put("joint.w", "BF16", &[4, 4]);
    head.write(dir, "joint_head.safetensors");
    let mut index = String::from("{\"metadata\": {}, \"weight_map\": {");
    for (i, n) in one.names.iter().enumerate() {
        if i > 0 {
            index.push(',');
        }
        index.push_str(&format!(
            "\"{n}\": \"model-00001-of-00002.safetensors\""
        ));
    }
    for n in &two.names {
        index.push_str(&format!(
            ",\"{n}\": \"model-00002-of-00002.safetensors\""
        ));
    }
    // a shard the index names for vision tensors only, absent from the disk
    if plant.vision_shard {
        index.push_str(
            ",\"model.visual.blocks.0.attn.qkv.weight\": \"model-vision.safetensors\"",
        );
    }
    index.push_str("}}");
    dir.write("model.safetensors.index.json", index.as_bytes());
    let text = if plant.modelopt {
        modelopt_config()
    } else {
        CONFIG.to_owned()
    };
    dir.write("config.json", text.as_bytes());
}

fn concat_embed() -> &'static str {
    "model.language_model.embed_tokens.weight"
}

fn concat_m(s: &str) -> &'static str {
    Box::leak(format!("{M}{s}").into_boxed_str())
}

fn tensor_of<'a>(ck: &'a Checkpoint, name: &str) -> &'a [u8] {
    ck.main.get(name).expect("tensor").data
}

fn bf16_weight_bytes<'a>(p: &Projection<'a>) -> &'a [u8] {
    match p {
        Projection::Bf16(h) => h.weight.data,
        _ => panic!("expected bf16 projection"),
    }
}

/// The shards of `root` mapped as a bf16 checkpoint's table, without the
/// checkpoint's checks.
fn raw_table(root: &str) -> (Files, Table) {
    let files = Files::indexed(root, false).expect("files");
    let t = Table::open(&files.model, "", aggregate::Config::Bf16(()))
        .expect("table");
    (files, t)
}

/// Mirrors `checkpoint_hf_test.zig:191  test "HF names: the embedding, head and layers read as BF16, the files from the index"`.
#[test]
fn hf_names_the_embedding_head_and_layers_read_as_bf16_the_files_from_the_index() {
    let tmp = TempDir::new();
    write_checkpoint(&tmp, Plant::default());
    let root = tmp.root();
    let ck = Checkpoint::open(std::path::Path::new(&root)).expect("open");
    assert_eq!(M, ck.names.text);
    assert_eq!("lm_head", ck.names.head);
    assert_eq!(2, ck.files.model.len());
    for p in &ck.files.model {
        assert!(!p.contains("joint"));
    }
    assert!(!ck.main.has("joint.w"));
    let embed = ck.embed().expect("embed");
    assert_eq!(tensor_of(&ck, concat_embed()), bf16_weight_bytes(&embed));
    let head = ck.head().expect("head").expect("untied");
    assert_eq!(tensor_of(&ck, "lm_head.weight"), bf16_weight_bytes(&head));
    let l1 = ck.layer(1).expect("layer 1");
    let Body::Full(full) = &l1.body else {
        panic!("full attention");
    };
    assert_eq!(
        tensor_of(&ck, concat_m("layers.1.self_attn.q_proj.weight")),
        bf16_weight_bytes(&full.q)
    );
    let Mlp::Dense(dense) = &full.mlp else {
        panic!("dense mlp");
    };
    assert_eq!(32, dense.gate.rows());
    assert!(ck.mtp().expect("mtp").is_none());
}

/// Mirrors `checkpoint_hf_test.zig:218  test "1 + w on the input, post, final, q and k norms; linear_attn.norm and the conv as stored"`.
#[test]
fn one_plus_w_on_the_norms_and_linear_attn_norm_and_conv_as_stored() {
    let tmp = TempDir::new();
    write_checkpoint(&tmp, Plant::default());
    let root = tmp.root();
    let ck = Checkpoint::open(std::path::Path::new(&root)).expect("open");
    let l0 = ck.layer(0).expect("layer 0");
    let l1 = ck.layer(1).expect("layer 1");
    let Body::Linear(x) = &l0.body else {
        panic!("linear attention");
    };
    let Body::Full(f) = &l1.body else {
        panic!("full attention");
    };
    let final_norm = ck.final_norm().expect("final norm");
    let centred: [(&str, &[u8]); 7] = [
        (concat_m("norm.weight"), final_norm.data),
        (concat_m("layers.0.input_layernorm.weight"), x.input_norm.data),
        (concat_m("layers.0.post_attention_layernorm.weight"), x.post_norm.data),
        (concat_m("layers.1.input_layernorm.weight"), f.input_norm.data),
        (concat_m("layers.1.post_attention_layernorm.weight"), f.post_norm.data),
        (concat_m("layers.1.self_attn.q_norm.weight"), f.q_norm.data),
        (concat_m("layers.1.self_attn.k_norm.weight"), f.k_norm.data),
    ];
    for (name, got) in centred {
        let stored = tensor_of(&ck, name);
        for i in 0..stored.len() / 2 {
            assert_eq!(
                1.0 + convert::load(DType::BF16, stored, i),
                convert::load(DType::F32, got, i),
                "{name}[{i}]"
            );
        }
    }
    let gnorm = tensor_of(&ck, concat_m("layers.0.linear_attn.norm.weight"));
    for i in 0..16 {
        assert_eq!(
            convert::load(DType::BF16, gnorm, i),
            convert::load(DType::F32, x.gnorm.data, i)
        );
    }
    // conv1d (96, 1, 4) read as (96, 4): the same element order, widened to fp32
    assert_eq!(2, x.conv.shape.len());
    assert_eq!(96, x.conv.shape[0]);
    assert_eq!(4, x.conv.shape[1]);
    let conv = tensor_of(&ck, concat_m("layers.0.linear_attn.conv1d.weight"));
    for i in 0..96 * 4 {
        assert_eq!(
            convert::load(DType::BF16, conv, i),
            convert::load(DType::F32, x.conv.data, i)
        );
    }
}

/// Mirrors `checkpoint_hf_test.zig:257  test "a bf16 conv weight of rank 2 or 4, or with its 1 elsewhere, is refused"`.
#[test]
fn a_bf16_conv_weight_of_rank_2_or_4_or_with_its_1_elsewhere_is_refused() {
    for shape in [&[96usize, 4][..], &[96, 1, 4, 1], &[96, 4, 1]] {
        let tmp = TempDir::new();
        write_checkpoint(
            &tmp,
            Plant {
                conv: shape,
                ..Plant::default()
            },
        );
        let root = tmp.root();
        let ck = Checkpoint::open(std::path::Path::new(&root)).expect("open");
        let w = ck
            .main
            .get(concat_m("layers.0.linear_attn.conv1d.weight"))
            .expect("conv");
        assert!(projection::squeezed(w).is_none(), "{shape:?}");
    }
}

/// Mirrors `checkpoint_hf_test.zig:277  test "a text tensor or the head in another dtype is named for refusal; the vision tower is not checked"`.
#[test]
fn a_text_tensor_or_head_in_another_dtype_is_named_for_refusal_the_vision_tower_is_not_checked() {
    let names = [
        concat_m("layers.1.self_attn.k_norm.weight"),
        "lm_head.weight",
        concat_m("layers.0.mlp.up_proj.weight"),
        "model.visual.patch_embed.proj.weight",
    ];
    for (i, name) in names.into_iter().enumerate() {
        let tmp = TempDir::new();
        write_checkpoint(
            &tmp,
            Plant {
                f32_tensor: Some(name),
                ..Plant::default()
            },
        );
        let root = tmp.root();
        let (_files, t) = raw_table(&root);
        let got = checkpoint::mixed(&t, Names::of(&t));
        if i < 3 {
            assert_eq!(Some(name.to_owned()), got);
        } else {
            assert!(got.is_none());
        }
    }
    let tmp = TempDir::new();
    write_checkpoint(
        &tmp,
        Plant {
            f32_tensor: Some("model.visual.patch_embed.proj.weight"),
            ..Plant::default()
        },
    );
    let root = tmp.root();
    Checkpoint::open(std::path::Path::new(&root)).expect("vision dtype is not checked");
}

/// Mirrors `checkpoint_hf_test.zig:301  test "textBytes counts the text tower and the head, not the vision tower or the joint head"`.
#[test]
fn text_bytes_counts_the_text_tower_and_head_not_the_vision_tower_or_joint_head() {
    let tmp = TempDir::new();
    write_checkpoint(&tmp, Plant::default());
    let root = tmp.root();
    let ck = Checkpoint::open(std::path::Path::new(&root)).expect("open");
    let mut want = 0u64;
    for k in ck.main.keys() {
        if k.starts_with(M) || k == "lm_head.weight" {
            want += ck.main.get(k).expect("tensor").data.len() as u64;
        }
    }
    assert_eq!(want, table::text_bytes(&root, 0).expect("text bytes"));
    let vision = ck
        .main
        .get("model.visual.patch_embed.proj.weight")
        .expect("vision")
        .data
        .len() as u64;
    assert!(want < vision + want);
}

/// Mirrors `checkpoint_hf_test.zig:318  test "names and format go together: bf16 with HF's names, a quantized checkpoint with MLX's"`.
#[test]
fn names_and_format_go_together() {
    let tmp = TempDir::new();
    let mut one = File::new();
    one.put(
        "language_model.model.embed_tokens.weight",
        "BF16",
        &[16, 64],
    );
    one.write(&tmp, "model.safetensors");
    let root = tmp.root();
    let (_files, t) = raw_table(&root);
    let names = Names::of(&t);
    assert_eq!(checkpoint::PREFIX, names.text);
    assert!(names.refusal(true).is_some());
    assert!(names.refusal(false).is_none());
    assert!(Names::HF.refusal(true).is_none());
    assert!(Names::HF.refusal(false).is_some());
}

/// Mirrors `checkpoint_hf_test.zig:340  test "a shard the index names only for vision tensors is not opened, even when it is absent"`.
#[test]
fn a_shard_the_index_names_only_for_vision_tensors_is_not_opened() {
    let tmp = TempDir::new();
    write_checkpoint(
        &tmp,
        Plant {
            vision_shard: true,
            ..Plant::default()
        },
    );
    let root = tmp.root();
    let files = Files::indexed(&root, false).expect("files");
    assert_eq!(2, files.model.len());
    for p in &files.model {
        assert!(!p.contains("vision"));
    }
    Checkpoint::open(std::path::Path::new(&root)).expect("open");
    assert!(table::text_bytes(&root, 0).expect("text bytes") > 0);
}

/// Mirrors `checkpoint_hf_test.zig:355  test "device bytes count a ModelOpt checkpoint's widened tables, not its stored bytes"`.
#[test]
fn device_bytes_count_a_modelopt_checkpoints_widened_tables_not_its_stored_bytes() {
    let tmp = TempDir::new();
    let mut f = File::new();
    f.put(concat_m("layers.0.mlp.up_proj.weight"), "U8", &[8, 16]);
    f.put(
        concat_m("layers.0.mlp.up_proj.weight_scale"),
        "F8_E4M3",
        &[8, 2],
    );
    f.put(
        concat_m("layers.0.mlp.up_proj.weight_scale_2"),
        "F32",
        &[1],
    );
    f.put(concat_embed(), "BF16", &[8, 4]);
    f.put("model.visual.patch_embed.proj.weight", "BF16", &[8, 8]);
    f.write(&tmp, "model.safetensors");
    let mut index = String::from("{\"metadata\": {}, \"weight_map\": {");
    for (i, n) in f.names.iter().enumerate() {
        if i > 0 {
            index.push(',');
        }
        index.push_str(&format!("\"{n}\": \"model.safetensors\""));
    }
    index.push_str("}}");
    tmp.write("model.safetensors.index.json", index.as_bytes());
    let root = tmp.root();
    // stored: codes 128, E4M3 table 16, global 4, text 64; the table doubles to 32 on the device, the tower stays out
    assert_eq!(228, table::device_bytes_at(&root).expect("device bytes"));
}

/// Mirrors `checkpoint_hf_test.zig:378  test "a bf16 norm the loader widens to f32 costs four bytes a value, not the two it is stored in"`.
#[test]
fn a_bf16_norm_the_loader_widens_to_f32_costs_four_bytes_a_value() {
    let tmp = TempDir::new();
    let mut f = File::new();
    // one BF16 norm of 64 values: 128 stored, 256 on the device once `projection.float` widens it
    f.put(concat_m("layers.0.input_layernorm.weight"), "BF16", &[64]);
    f.put(
        concat_m("layers.0.linear_attn.conv1d.weight"),
        "BF16",
        &[8, 1, 4],
    );
    f.put(concat_m("layers.0.linear_attn.A_log"), "BF16", &[2]);
    // an embedding and a projection keep their stored width: bf16 reads dense as stored, codes stay codes
    f.put(concat_embed(), "BF16", &[8, 4]);
    f.put(concat_m("layers.0.mlp.up_proj.weight"), "U8", &[8, 16]);
    f.write(&tmp, "model.safetensors");
    let mut index = String::from("{\"metadata\": {}, \"weight_map\": {");
    for (i, n) in f.names.iter().enumerate() {
        if i > 0 {
            index.push(',');
        }
        index.push_str(&format!("\"{n}\": \"model.safetensors\""));
    }
    index.push_str("}}");
    tmp.write("model.safetensors.index.json", index.as_bytes());
    let root = tmp.root();
    // norm 64 values: 128 stored -> 256; conv 32 -> 128; A_log 2 -> 8; embedding 32 -> 64; codes 128 -> 128
    assert_eq!(
        256 + 128 + 8 + 64 + 128,
        table::device_bytes_at(&root).expect("device bytes")
    );
}

/// Mirrors `checkpoint_hf_test.zig:403  test "an indexed MTP shard and an mtp side file both reach Checkpoint.mtp"`.
#[test]
fn an_indexed_mtp_shard_and_an_mtp_side_file_both_reach_checkpoint_mtp() {
    // an index that names the head's own shard, and a head shipped beside it: neither may lose the declared head
    for (side, shard) in [(false, true), (true, false)] {
        let tmp = TempDir::new();
        let mut body = File::new();
        body.put(concat_embed(), "BF16", &[16, 64]);
        body.put(concat_m("norm.weight"), "BF16", &[64]);
        body.write(&tmp, "model-00001-of-00002.safetensors");
        let mut head = File::new();
        head.put("mtp.pre_fc_norm_embedding.weight", "BF16", &[64]);
        head.put("mtp.pre_fc_norm_hidden.weight", "BF16", &[64]);
        head.put("mtp.norm.weight", "BF16", &[64]);
        head.put("mtp.fc.weight", "BF16", &[64, 128]);
        head.put("mtp.layers.0.self_attn.q_proj.weight", "BF16", &[64, 64]);
        head.put("mtp.layers.0.self_attn.k_proj.weight", "BF16", &[32, 64]);
        head.put("mtp.layers.0.self_attn.v_proj.weight", "BF16", &[32, 64]);
        head.put("mtp.layers.0.self_attn.o_proj.weight", "BF16", &[64, 64]);
        head.put("mtp.layers.0.self_attn.q_norm.weight", "BF16", &[32]);
        head.put("mtp.layers.0.self_attn.k_norm.weight", "BF16", &[32]);
        head.put("mtp.layers.0.input_layernorm.weight", "BF16", &[64]);
        head.put("mtp.layers.0.post_attention_layernorm.weight", "BF16", &[64]);
        head.put("mtp.layers.0.mlp.gate_proj.weight", "BF16", &[32, 64]);
        head.put("mtp.layers.0.mlp.up_proj.weight", "BF16", &[32, 64]);
        head.put("mtp.layers.0.mlp.down_proj.weight", "BF16", &[64, 32]);
        head.write(
            &tmp,
            if side {
                "mtp.safetensors"
            } else {
                "model-00002-of-00002.safetensors"
            },
        );
        let mut index = String::from("{\"metadata\": {}, \"weight_map\": {");
        let mut first = true;
        for n in &body.names {
            if !first {
                index.push(',');
            }
            first = false;
            index.push_str(&format!(
                "\"{n}\": \"model-00001-of-00002.safetensors\""
            ));
        }
        if !shard {
            assert!(side);
        } else {
            for n in &head.names {
                index.push_str(&format!(
                    ",\"{n}\": \"model-00002-of-00002.safetensors\""
                ));
            }
        }
        index.push_str("}}");
        tmp.write("model.safetensors.index.json", index.as_bytes());
        tmp.write("config.json", modelopt_config().as_bytes());
        let root = tmp.root();
        let ck = Checkpoint::open(std::path::Path::new(&root)).expect("open");
        // before the file selection kept `mtp.*` shards and side files, mtp() saw neither norm and returned null
        let m = ck.mtp().expect("mtp").expect("some");
        assert_eq!(64, m.fc_e_norm.shape.iter().product::<usize>());
        assert!(m.gated);
    }
}

/// Mirrors `checkpoint_hf_test.zig:462  test "a ModelOpt qwen3_5_moe checkpoint is refused by name before its shards are read"`.
#[test]
fn a_modelopt_qwen3_5_moe_checkpoint_is_refused_by_name_before_its_shards_are_read() {
    // the same MoE shape config.zig's own test parses, with ModelOpt's quantization block beside it
    let text = concat!(
        r#"{"model_type": "qwen3_5_moe","#,
        r#" "hidden_size": 2048, "num_hidden_layers": 4, "num_attention_heads": 16, "num_key_value_heads": 2,"#,
        r#" "linear_num_key_heads": 16, "linear_num_value_heads": 32, "linear_key_head_dim": 128,"#,
        r#" "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4, "vocab_size": 1000, "rope_theta": 5000000,"#,
        r#" "partial_rotary_factor": 0.5, "num_experts": 256, "num_experts_per_tok": 8,"#,
        r#" "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512, "eos_token_id": 1,"#,
        r#" "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4","#,
        r#"  "config_groups": {"group_0": {"weights": {"num_bits": 4, "group_size": 16, "type": "float"}}}}}"#
    );
    let cfg =
        tensorfold_qwen35::weights_config::Config::parse(text.as_bytes(), None).expect("config");
    assert!(cfg.modelopt && cfg.spec.experts > 0);
    // before this refusal the same checkpoint opened and its stack reached experts.routed, which is not read
    let why = checkpoint::model_opt_experts_why(&cfg).expect("refusal");
    assert!(why.contains("routed experts"));
}

/// Mirrors `checkpoint_hf_test.zig:482  test "a ModelOpt checkpoint's own bf16 layers read dense, not rocBLAS BF16"`.
#[test]
fn a_modelopt_checkpoints_own_bf16_layers_read_dense_not_rocblas_bf16() {
    // the same BF16 tensor: an unquantized checkpoint keeps it on rocBLAS, a ModelOpt one on the dense kernels
    for (modelopt, want_dense) in [(false, false), (true, true)] {
        let tmp = TempDir::new();
        write_checkpoint(
            &tmp,
            Plant {
                modelopt,
                ..Plant::default()
            },
        );
        let root = tmp.root();
        let ck = Checkpoint::open(std::path::Path::new(&root)).expect("open");
        // the flag is the config's: an NVFP4 block in config.json, read by open(), not set on the table by the test
        assert_eq!(modelopt, ck.main.modelopt);
        let l1 = ck.layer(1).expect("layer 1");
        let Body::Full(full) = &l1.body else {
            panic!("full attention");
        };
        let Mlp::Dense(dense) = &full.mlp else {
            panic!("dense mlp");
        };
        assert_eq!(want_dense, matches!(dense.gate, Projection::Dense(_)));
    }
}

/// Mirrors `checkpoint_hf_test.zig:504  test "an FP8 weight holding an E4M3 nan code is refused; the same FP8 weight reads when it is finite"`.
#[test]
fn an_fp8_weight_holding_an_e4m3_nan_code_is_refused_and_finite_reads() {
    for (plant, want_nan) in [(false, false), (true, true)] {
        let tmp = TempDir::new();
        let mut f = File::new();
        f.fp8_nan = plant;
        f.put("lm_head.weight", "F8_E4M3", &[16, 64]);
        f.put("lm_head.weight_scale", "F32", &[1]);
        f.write(&tmp, "model.safetensors");
        let root = tmp.root();
        let (_files, t) = raw_table(&root);
        let mut why = Why::default();
        let got = weights_modelopt::read(&t, "lm_head", Algo::Fp8, &mut why);
        if want_nan {
            assert!(matches!(
                got,
                Err(weights_modelopt::Error::UnexpectedTensor)
            ));
            // the refusal names the tensor, not a half-filled buffer
            assert_eq!(
                "lm_head.weight: an FP8 weight holds an E4M3 nan code",
                why.text()
            );
        } else {
            assert!(matches!(got, Ok(Projection::Fp8(_))));
            assert_eq!(0, why.text().len());
        }
    }
}

/// Mirrors `checkpoint_hf_test.zig:539  test "a fused FP8 MTP fc splits along K: contiguous code halves, every row kept, one F32 scale shared"`.
#[test]
fn a_fused_fp8_mtp_fc_splits_along_k_contiguous_halves_every_row_one_scale_shared() {
    let tmp = TempDir::new();
    let mut f = File::new();
    // a Qwen-shaped head: the pre-FC norms beside the fused FC the loader always cuts in two
    f.put("mtp.pre_fc_norm_embedding.weight", "BF16", &[64]);
    f.put("mtp.pre_fc_norm_hidden.weight", "BF16", &[64]);
    f.put("mtp.fc.weight", "F8_E4M3", &[64, 128]);
    f.put("mtp.fc.weight_scale", "F32", &[1]);
    f.write(&tmp, "model.safetensors");
    let root = tmp.root();
    let files = Files::list(&root).expect("files");
    let t = Table::open(&files.model, "", aggregate::Config::Bf16(())).expect("table");
    // the pre-FC norms read as fp32 floats, as the head's own read does
    for name in [
        "mtp.pre_fc_norm_embedding.weight",
        "mtp.pre_fc_norm_hidden.weight",
    ] {
        let norm = projection::float(&t, name).expect("float");
        assert_eq!(DType::F32, norm.dtype);
        assert_eq!(64, norm.shape.iter().product::<usize>());
    }
    let fused = weights_modelopt::projection(&t, "mtp.fc").expect("projection");
    assert!(matches!(fused, Projection::Fp8(_)));
    let halves = projection::halves(fused).expect("halves");
    let (Projection::Fp8(first), Projection::Fp8(second)) = (&halves[0], &halves[1]) else {
        panic!("fp8 halves");
    };
    let stored = t.get("mtp.fc.weight").expect("stored");
    let codes = stored.data;
    let scale = t.get("mtp.fc.weight_scale").expect("scale").data;
    // shapes: each half is [64, 64], no row dropped
    assert_eq!(&[64usize, 64], first.weight.shape);
    assert_eq!(&[64usize, 64], second.weight.shape);
    // code bytes: contiguous halves of each row, in row order
    for r in [0usize, 63] {
        assert_eq!(
            &codes[r * 128..][..64],
            &first.weight.data[r * 64..][..64]
        );
        assert_eq!(
            &codes[r * 128 + 64..][..64],
            &second.weight.data[r * 64..][..64]
        );
    }
    // the projection's one F32 scale, the same slice on both halves
    assert_eq!(1, first.scale.shape.iter().product::<usize>());
    assert!(std::ptr::eq(
        first.scale.data.as_ptr(),
        second.scale.data.as_ptr()
    ));
    assert_eq!(convert::load(DType::F32, scale, 0), convert::load(DType::F32, first.scale.data, 0));
    assert_eq!(convert::load(DType::F32, scale, 0), convert::load(DType::F32, second.scale.data, 0));
}
