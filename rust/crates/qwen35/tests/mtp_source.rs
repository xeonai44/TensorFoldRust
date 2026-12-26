//! Host tests of MTP source selection: presence, classification and byte accounting.
//! Mirrors `zig/src/families/qwen3_5/weights/mtp_source_test.zig` (8 tests).

use std::sync::atomic::{AtomicUsize, Ordering};

use tensorfold_qwen35::checkpoint::{self, Checkpoint};
use tensorfold_qwen35::table::{self, Files, MtpSource};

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
            "tensorfold-mtp-source-{}-{id}",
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

struct File {
    names: Vec<String>,
    header: String,
    data: Vec<u8>,
}

impl File {
    fn new() -> File {
        File {
            names: Vec::new(),
            header: String::new(),
            data: Vec::new(),
        }
    }

    fn put(&mut self, name: &str, dtype: &str, shape: &[usize]) {
        let n: usize = shape.iter().product();
        let start = self.data.len();
        // 0x3e80 is BF16's 0.25: finite and shape-correct for the synthetic heads
        for _ in 0..n {
            self.data.extend_from_slice(&0x3e80u16.to_le_bytes());
        }
        if !self.names.is_empty() {
            self.header.push(',');
        }
        self.header.push_str(&format!(
            "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":["
        ));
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

/// The tensors `read_mtp` needs for one source, so a synthetic head has no
/// unused leftovers.
fn put_mtp_head(f: &mut File, prefix: &str, gated: bool) {
    let flash = [
        "norm_e.weight",
        "norm_h.weight",
        "q_norm.weight",
        "k_norm.weight",
        "final_norm.weight",
        "fc_e.weight",
        "fc_h.weight",
        "q_proj.weight",
        "k_proj.weight",
        "v_proj.weight",
        "o_proj.weight",
    ];
    let gated_names = [
        "pre_fc_norm_embedding.weight",
        "pre_fc_norm_hidden.weight",
        "norm.weight",
        "layers.0.self_attn.q_norm.weight",
        "layers.0.self_attn.k_norm.weight",
        "layers.0.input_layernorm.weight",
        "layers.0.post_attention_layernorm.weight",
        "fc.weight",
        "layers.0.self_attn.q_proj.weight",
        "layers.0.self_attn.k_proj.weight",
        "layers.0.self_attn.v_proj.weight",
        "layers.0.self_attn.o_proj.weight",
        "layers.0.mlp.gate_proj.weight",
        "layers.0.mlp.up_proj.weight",
        "layers.0.mlp.down_proj.weight",
    ];
    let chosen: &[&str] = if gated { &gated_names } else { &flash };
    for name in chosen {
        let rank2 = name.contains("proj") || name.starts_with("fc");
        let shape: &[usize] = if rank2 { &[64, 64] } else { &[64] };
        f.put(&format!("{prefix}{name}"), "BF16", shape);
    }
}

fn write_index(dir: &TempDir, f: &File, shard: &str) {
    let mut index = String::from("{\"metadata\": {}, \"weight_map\": {");
    for (i, n) in f.names.iter().enumerate() {
        if i > 0 {
            index.push(',');
        }
        index.push_str(&format!("\"{n}\": \"{shard}\""));
    }
    index.push_str("}}");
    dir.write("model.safetensors.index.json", index.as_bytes());
}

/// The source preflight settles on, exactly as `Checkpoint.open` does.
fn preflight_source(root: &str) -> Result<Option<MtpSource>, table::Error> {
    let files = Files::indexed(root, true)?;
    files.mtp_source()
}

/// The same selection reached through the other entry point.
fn preflight_device_bytes(root: &str) -> Result<u64, table::Error> {
    let files = Files::indexed(root, true)?;
    let source = files.mtp_source()?;
    table::device_bytes(root, source)
}

fn expect_same_source(want: &Option<MtpSource>, got: &Option<MtpSource>) {
    match (want, got) {
        (None, None) => {}
        (Some(w), Some(g)) => {
            assert_eq!(w.side, g.side);
            assert_eq!(w.main, g.main);
            assert_eq!(w.paths.len(), g.paths.len());
        }
        _ => panic!("source presence differs: {want:?} vs {got:?}"),
    }
}

/// Mirrors `mtp_source_test.zig:130  test "MTP source: device bytes count the selected head once with both copies present"`.
#[test]
fn device_bytes_count_the_selected_head_once_with_both_copies_present() {
    let tmp = TempDir::new();
    let mut body = File::new();
    body.put(&format!("{M}embed_tokens.weight"), "BF16", &[8, 4]);
    body.write(&tmp, "model.safetensors");
    let mut indexed = File::new();
    put_mtp_head(&mut indexed, "mtp.", false);
    indexed.write(&tmp, "model-mtp.safetensors");
    write_index(&tmp, &body, "model.safetensors");
    tmp.write("config.json", modelopt_config().as_bytes());
    let root = tmp.root();
    let head_only = table::device_bytes_at(&root).expect("head only");
    let mut side = File::new();
    put_mtp_head(&mut side, "language_model.mtp.", false);
    side.write(&tmp, "mtp.safetensors");
    // the same head from a side file must not add a second copy's bytes: 64 embed + 50432 flash head
    let both = table::device_bytes_at(&root).expect("both");
    assert_eq!(64 + 50432, both);
    assert_eq!(head_only, both);
    assert!(preflight_source(&root).expect("source").expect("some").side);
}

/// Mirrors `mtp_source_test.zig:158  test "MTP source: an embedded head loads when the config declares zero layers"`.
#[test]
fn an_embedded_head_loads_when_the_config_declares_zero_layers() {
    let tmp = TempDir::new();
    let mut body = File::new();
    body.put(&format!("{M}embed_tokens.weight"), "BF16", &[16, 64]);
    put_mtp_head(&mut body, "mtp.", true);
    body.write(&tmp, "model.safetensors");
    write_index(&tmp, &body, "model.safetensors");
    // a zero-declaration config must not hide a present embedded head
    tmp.write("config.json", CONFIG.as_bytes());
    let root = tmp.root();
    let ck = Checkpoint::open(std::path::Path::new(&root)).expect("open");
    assert_eq!(0, ck.spec().mtp_layers);
    let pre = preflight_source(&root).expect("preflight");
    expect_same_source(&pre, &ck.mtp_source);
    assert!(ck.mtp_source.as_ref().expect("source").main);
    let m = ck.mtp().expect("mtp").expect("some");
    assert!(m.gated);
    // the head's first norm came from the main table, 64 values
    assert_eq!(&[64usize], m.fc_e_norm.shape);
    // a plain bf16 checkpoint is counted by `text_bytes`: the tower and the head it reads, 2048 + 66432
    assert_eq!(2048 + 66432, table::text_bytes(&root, 0).expect("text bytes"));
    // a config that declares MTP layers makes the loader refuse this head, so its bytes stay out
    assert_eq!(2048, table::text_bytes(&root, 1).expect("text bytes"));
}

/// Mirrors `mtp_source_test.zig:186  test "MTP source: an indexed model-mtp.safetensors head loads and is accounted for"`.
#[test]
fn an_indexed_model_mtp_safetensors_head_loads_and_is_accounted_for() {
    let tmp = TempDir::new();
    let mut body = File::new();
    body.put(&format!("{M}embed_tokens.weight"), "BF16", &[16, 64]);
    body.write(&tmp, "model.safetensors");
    let mut head = File::new();
    put_mtp_head(&mut head, "mtp.", false);
    head.write(&tmp, "model-mtp.safetensors");
    let mut index = format!(
        "{{\"metadata\": {{}}, \"weight_map\": {{\"{}\": \"model.safetensors\"",
        body.names[0]
    );
    for n in &head.names {
        index.push_str(&format!(",\"{n}\": \"model-mtp.safetensors\""));
    }
    index.push_str("}}");
    tmp.write("model.safetensors.index.json", index.as_bytes());
    tmp.write("config.json", modelopt_config().as_bytes());
    let root = tmp.root();
    let files = Files::indexed(&root, true).expect("files");
    // the backbone shard stays in the model set; the MTP-named one goes to the side set
    assert_eq!(1, files.model.len());
    assert_eq!(1, files.side.len());
    assert!(table::device_bytes_at(&root).expect("bytes") > 0);
    let ck = Checkpoint::open(std::path::Path::new(&root)).expect("open");
    let m = ck.mtp().expect("mtp").expect("some");
    assert!(!m.gated);
    assert_eq!(&[64usize], m.fc_e_norm.shape);
    let source = ck.mtp_source.as_ref().expect("source");
    assert!(source.side && !source.main);
}

/// Mirrors `mtp_source_test.zig:221  test "MTP source: a combined indexed and side checkpoint observes which source won"`.
#[test]
fn a_combined_indexed_and_side_checkpoint_observes_which_source_won() {
    let tmp = TempDir::new();
    let mut body = File::new();
    body.put(&format!("{M}embed_tokens.weight"), "BF16", &[16, 64]);
    body.write(&tmp, "model.safetensors");
    let mut indexed = File::new();
    put_mtp_head(&mut indexed, "mtp.", false);
    indexed.write(&tmp, "model-mtp.safetensors");
    let mut side = File::new();
    put_mtp_head(&mut side, "language_model.mtp.", false);
    side.write(&tmp, "mtp.safetensors");
    write_index(&tmp, &body, "model.safetensors");
    tmp.write("config.json", modelopt_config().as_bytes());
    let root = tmp.root();
    let ck = Checkpoint::open(std::path::Path::new(&root)).expect("open");
    let m = ck.mtp().expect("mtp").expect("some");
    // side precedence: the side table is retained, not the main table's indexed copy
    let source = ck.mtp_source.as_ref().expect("source");
    assert!(source.side && !source.main);
    assert!(source.paths.iter().all(|p| p.contains("mtp.safetensors")));
    assert_eq!(&[64usize], m.fc_e_norm.shape);
}

/// Mirrors `mtp_source_test.zig:249  test "MTP source: an ordinary-shard head and a side file load and count from the side"`.
#[test]
fn an_ordinary_shard_head_and_a_side_file_load_and_count_from_the_side() {
    let tmp = TempDir::new();
    let mut body = File::new();
    body.put(&format!("{M}embed_tokens.weight"), "BF16", &[16, 64]);
    put_mtp_head(&mut body, "mtp.", true);
    body.write(&tmp, "model.safetensors");
    // the side head uses the gated branch, so counting it instead of the flash copy changes the total
    let mut side = File::new();
    put_mtp_head(&mut side, "language_model.mtp.", true);
    side.write(&tmp, "mtp.safetensors");
    write_index(&tmp, &body, "model.safetensors");
    tmp.write("config.json", modelopt_config().as_bytes());
    let root = tmp.root();
    let files = Files::indexed(&root, true).expect("files");
    assert_eq!(1, files.side.len());
    let ck = Checkpoint::open(std::path::Path::new(&root)).expect("open");
    let source = ck.mtp_source.clone().expect("source");
    assert!(source.side && !source.main);
    expect_same_source(&preflight_source(&root).expect("preflight"), &ck.mtp_source);
    let m = ck.mtp().expect("mtp").expect("some");
    assert!(m.gated);
    // the gated head is what the side file holds: 2048 embed + 67328 gated head, the indexed copy left out
    assert_eq!(2048 + 67328, preflight_device_bytes(&root).expect("preflight bytes"));
    assert_eq!(2048 + 67328, table::device_bytes_at(&root).expect("device bytes"));
    // a flash side head in the same layout adds up to a different, exact total
    assert_eq!(2048 + 50432, fixture_bytes(false));
}

/// Device bytes of the same checkpoint with a flash instead of gated side head, in its own directory.
fn fixture_bytes(gated: bool) -> u64 {
    let tmp = TempDir::new();
    let mut body = File::new();
    body.put(&format!("{M}embed_tokens.weight"), "BF16", &[16, 64]);
    put_mtp_head(&mut body, "mtp.", true);
    body.write(&tmp, "model.safetensors");
    let mut side = File::new();
    put_mtp_head(&mut side, "language_model.mtp.", gated);
    side.write(&tmp, "mtp.safetensors");
    write_index(&tmp, &body, "model.safetensors");
    tmp.write("config.json", modelopt_config().as_bytes());
    table::device_bytes_at(&tmp.root()).expect("device bytes")
}

/// Mirrors `mtp_source_test.zig:308  test "MTP source: an embedded language_model.mtp head loads with no side file"`.
#[test]
fn an_embedded_language_model_mtp_head_loads_with_no_side_file() {
    let tmp = TempDir::new();
    let mut body = File::new();
    body.put(&format!("{M}embed_tokens.weight"), "BF16", &[16, 64]);
    put_mtp_head(&mut body, "language_model.mtp.", false);
    body.write(&tmp, "model.safetensors");
    write_index(&tmp, &body, "model.safetensors");
    tmp.write("config.json", CONFIG.as_bytes());
    let root = tmp.root();
    let files = Files::indexed(&root, true).expect("files");
    assert_eq!(0, files.side.len());
    let ck = Checkpoint::open(std::path::Path::new(&root)).expect("open");
    expect_same_source(&preflight_source(&root).expect("preflight"), &ck.mtp_source);
    let source = ck.mtp_source.as_ref().expect("source");
    assert!(!source.side && !source.main);
    assert_eq!(2048 + 50432, preflight_device_bytes(&root).expect("bytes"));
    let m = ck.mtp().expect("mtp").expect("some");
    assert!(!m.gated);
}

/// Mirrors `mtp_source_test.zig:335  test "MTP source: a side file of mtp tensors with neither first norm is refused by the loader and preflight"`.
#[test]
fn a_side_file_of_mtp_tensors_with_neither_first_norm_is_refused() {
    let tmp = TempDir::new();
    let mut body = File::new();
    body.put(&format!("{M}embed_tokens.weight"), "BF16", &[16, 64]);
    body.write(&tmp, "model.safetensors");
    // a head's projections without `norm_e` or `pre_fc_norm_embedding`: no head `read_mtp` could read
    let mut side = File::new();
    side.put("language_model.mtp.fc.weight", "BF16", &[64, 64]);
    side.put("language_model.mtp.norm.weight", "BF16", &[64]);
    side.write(&tmp, "mtp.safetensors");
    write_index(&tmp, &body, "model.safetensors");
    tmp.write("config.json", modelopt_config().as_bytes());
    let root = tmp.root();
    assert!(matches!(
        Checkpoint::open(std::path::Path::new(&root)),
        Err(checkpoint::Error::Table(table::Error::MtpHeadWithoutNorm))
    ));
    assert!(matches!(
        preflight_source(&root),
        Err(table::Error::MtpHeadWithoutNorm)
    ));
    assert!(matches!(
        table::device_bytes_at(&root),
        Err(table::Error::MtpHeadWithoutNorm)
    ));
}

/// Mirrors `mtp_source_test.zig:359  test "MTP source: a stray mtp tensor in the model shards is refused by the loader and preflight"`.
#[test]
fn a_stray_mtp_tensor_in_the_model_shards_is_refused() {
    let tmp = TempDir::new();
    let mut body = File::new();
    body.put(&format!("{M}embed_tokens.weight"), "BF16", &[16, 64]);
    body.put("mtp.fc.weight", "BF16", &[64, 64]);
    body.write(&tmp, "model.safetensors");
    write_index(&tmp, &body, "model.safetensors");
    tmp.write("config.json", CONFIG.as_bytes());
    let root = tmp.root();
    assert!(matches!(
        Checkpoint::open(std::path::Path::new(&root)),
        Err(checkpoint::Error::Table(table::Error::MtpHeadWithoutNorm))
    ));
    assert!(matches!(
        preflight_source(&root),
        Err(table::Error::MtpHeadWithoutNorm)
    ));
    assert!(matches!(
        table::text_bytes(&root, 0),
        Err(table::Error::MtpHeadWithoutNorm)
    ));
}
