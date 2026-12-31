//! Host walks of `zig/src/families/qwen3_5/weights/real_test.zig`.
//!
//! `run` reads every layer, the embedding, the head and any MTP layer of a
//! checkpoint; `release_digest` hashes every tensor the loader can upload in
//! its order, releasing each part after it is read. Both env-gated upstream
//! walks (`TF_QWEN_DIR`) are mirrored, and a synthetic dense checkpoint test
//! exercises the same host walks without an external model directory.
//!
//! Labelled adaptations:
//! - Upstream `releaseDigest` iterates `f.names.keys()` in Zig's map order.
//!   Rust's `HashMap` order is randomized per instance, so `release_digest`
//!   sorts each shard's keys before hashing; the digest is then deterministic
//!   across two independent opens.
//! - The second upstream walk compares mmap-on and mmap-off (`disable_memory_mapping`)
//!   digests. The Rust shard has only the mapped `memmap2` path (`shard.rs:17`),
//!   so the env-gated walk compares two fresh mapped opens after each loader
//!   release; the heap-copy path stays a documented gap.
//! - `TempDir` uses a per-process counter; `sha2::Sha256` is
//!   `tensorfold_core::runtime_sha256::Hash` on the software backend.
//! - `Summary.bytes` counts projection/MLP host bytes as upstream does.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use tensorfold_core::checkpoint_fixture::{self, Entry};
use tensorfold_core::runtime_sha256::{Backend, Hash};
use tensorfold_qwen35::checkpoint::{Checkpoint, Error, Names};
use tensorfold_qwen35::host::{Body, Mlp};

const HF_CONFIG: &str = concat!(
    r#"{"model_type":"qwen3_5","dtype":"bfloat16","tie_word_embeddings":false,"#,
    r#" "text_config":{"hidden_size":64,"intermediate_size":32,"num_hidden_layers":2,"#,
    r#" "num_attention_heads":2,"num_key_value_heads":1,"head_dim":32,"linear_num_key_heads":1,"#,
    r#" "linear_num_value_heads":2,"linear_key_head_dim":32,"linear_value_head_dim":16,"#,
    r#" "linear_conv_kernel_dim":4,"vocab_size":16,"full_attention_interval":2,"#,
    r#" "mtp_num_hidden_layers":0,"layer_types":["linear_attention","full_attention"],"eos_token_id":1}}"#
);

/// What a full pass over a checkpoint found (`real_test.zig:8` Summary).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Summary {
    layers: usize,
    full: usize,
    moe: usize,
    mtp: bool,
    tied: bool,
    bytes: usize,
}

fn mlp_bytes(m: &Mlp<'_>) -> usize {
    match m {
        Mlp::Dense(d) => d.gate.bytes() + d.up.bytes() + d.down.bytes(),
        Mlp::Routed(r) => {
            r.router.data.len()
                + r.rows32.data.len()
                + r.experts.fused.bytes()
                + r.experts.down.bytes()
        }
    }
}

/// Reads and checks every layer, the embedding, the head and the MTP layer of
/// the checkpoint in `dir` (`real_test.zig:21 run`).
fn run(dir: &Path) -> Result<Summary, Error> {
    let ck = Checkpoint::open(dir)?;
    let mut sum = Summary {
        layers: 0,
        full: 0,
        moe: 0,
        mtp: false,
        tied: ck.config.tied,
        bytes: 0,
    };
    sum.bytes += ck.embed()?.bytes();
    let _ = ck.final_norm()?;
    if let Some(h) = ck.head()? {
        sum.bytes += h.bytes();
    }
    for i in 0..ck.spec().n_layers {
        let layer = ck.layer(i)?;
        sum.layers += 1;
        let mlp = match &layer.body {
            Body::Full(f) => {
                sum.full += 1;
                &f.mlp
            }
            Body::Linear(l) => &l.mlp,
        };
        if matches!(mlp, Mlp::Routed(_)) {
            sum.moe += 1;
        }
        sum.bytes += mlp_bytes(mlp);
    }
    if let Some(m) = ck.mtp()? {
        sum.mtp = true;
        if let Some(x) = &m.mlp {
            sum.bytes += mlp_bytes(x);
        }
    }
    Ok(sum)
}

/// Every tensor the HIP loader can upload, hashed in its order: each part read,
/// then its pages released (`real_test.zig:69 releaseDigest`).
fn release_digest(dir: &Path) -> Result<[u8; 32], Error> {
    let ck = Checkpoint::open(dir)?;
    let mut h = Hash::init(Backend::Software);
    for suffix in ["embed_tokens", "norm."] {
        let part = format!("{}{suffix}", ck.names.text);
        hash_part(&mut h, &ck, &part)?;
    }
    hash_part(&mut h, &ck, ck.names.head)?;
    ck.release(None);
    for i in 0..ck.spec().n_layers {
        let part = format!("{}layers.{i}.", ck.names.text);
        hash_part(&mut h, &ck, &part)?;
        ck.release(Some(i));
    }
    hash_part(&mut h, &ck, "mtp.")?;
    Ok(h.final_result())
}

fn hash_part(h: &mut Hash, ck: &Checkpoint, part: &str) -> Result<(), Error> {
    for f in &ck.main.files {
        let mut keys: Vec<&String> = f.names.keys().collect();
        keys.sort();
        for key in keys {
            if key.starts_with(part) {
                h.update(key.as_bytes());
                let t = ck.main.get(key)?;
                h.update(t.data);
            }
        }
    }
    Ok(())
}

fn write_bf16(entries: &mut Vec<(String, Vec<usize>)>, name: &str, shape: &[usize]) {
    entries.push((name.to_owned(), shape.to_vec()));
}

/// A two-layer bf16 HF checkpoint with a real head and no MTP layers: enough
/// for `run` and `release_digest` to walk every read.
fn write_synthetic_checkpoint(dir: &Path) {
    let p = Names::HF.text;
    let mut specs: Vec<(String, Vec<usize>)> = Vec::new();
    write_bf16(&mut specs, &format!("{p}embed_tokens.weight"), &[16, 64]);
    write_bf16(&mut specs, &format!("{p}norm.weight"), &[64]);
    write_bf16(&mut specs, "lm_head.weight", &[16, 64]);
    for l in ["layers.0.", "layers.1."] {
        let base = format!("{p}{l}");
        write_bf16(&mut specs, &format!("{base}input_layernorm.weight"), &[64]);
        write_bf16(
            &mut specs,
            &format!("{base}post_attention_layernorm.weight"),
            &[64],
        );
        write_bf16(
            &mut specs,
            &format!("{base}mlp.gate_proj.weight"),
            &[32, 64],
        );
        write_bf16(&mut specs, &format!("{base}mlp.up_proj.weight"), &[32, 64]);
        write_bf16(
            &mut specs,
            &format!("{base}mlp.down_proj.weight"),
            &[64, 32],
        );
    }
    let lin = format!("{p}layers.0.linear_attn.");
    write_bf16(&mut specs, &format!("{lin}in_proj_qkv.weight"), &[96, 64]);
    write_bf16(&mut specs, &format!("{lin}in_proj_z.weight"), &[32, 64]);
    write_bf16(&mut specs, &format!("{lin}in_proj_a.weight"), &[2, 64]);
    write_bf16(&mut specs, &format!("{lin}in_proj_b.weight"), &[2, 64]);
    write_bf16(&mut specs, &format!("{lin}out_proj.weight"), &[64, 32]);
    write_bf16(&mut specs, &format!("{lin}conv1d.weight"), &[96, 1, 4]);
    write_bf16(&mut specs, &format!("{lin}A_log"), &[2]);
    write_bf16(&mut specs, &format!("{lin}dt_bias"), &[2]);
    write_bf16(&mut specs, &format!("{lin}norm.weight"), &[16]);
    let full = format!("{p}layers.1.self_attn.");
    write_bf16(&mut specs, &format!("{full}q_proj.weight"), &[128, 64]);
    write_bf16(&mut specs, &format!("{full}k_proj.weight"), &[32, 64]);
    write_bf16(&mut specs, &format!("{full}v_proj.weight"), &[32, 64]);
    write_bf16(&mut specs, &format!("{full}o_proj.weight"), &[64, 64]);
    write_bf16(&mut specs, &format!("{full}q_norm.weight"), &[32]);
    write_bf16(&mut specs, &format!("{full}k_norm.weight"), &[32]);

    let bytes: Vec<Vec<u8>> = specs
        .iter()
        .map(|(_, shape)| vec![0u8; shape.iter().product::<usize>() * 2])
        .collect();
    let entries: Vec<Entry<'_>> = specs
        .iter()
        .zip(bytes.iter())
        .map(|((name, shape), data)| Entry {
            name,
            dtype: "BF16",
            shape,
            bytes: data,
        })
        .collect();
    checkpoint_fixture::write(&dir.join("model.safetensors"), &entries).expect("write safetensors");
    std::fs::write(dir.join("config.json"), HF_CONFIG).expect("write config");
}

static NEXT_DIR: AtomicUsize = AtomicUsize::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> TempDir {
        let id = NEXT_DIR.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "tensorfold-checkpoint-real-{}-{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir");
        TempDir(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Port-added synthetic walk of `run` and `release_digest` on a packed-tensor
/// bf16 checkpoint (no external `TF_QWEN_DIR` needed).
#[test]
fn the_synthetic_checkpoint_walks_every_layer_and_release_digest_is_stable() {
    let tmp = TempDir::new();
    write_synthetic_checkpoint(&tmp.0);
    let sum = run(&tmp.0).expect("synthetic run");
    assert_eq!(sum.layers, 2);
    assert_eq!(sum.full, 1);
    assert_eq!(sum.moe, 0);
    assert!(!sum.mtp);
    assert!(!sum.tied);
    // embed 2048 + head 2048 + 2 dense MLPs (3 x [32,64]/[64,32] bf16 = 12288 each)
    assert_eq!(sum.bytes, 2048 + 2048 + 2 * 12288);
    let a = release_digest(&tmp.0).expect("digest a");
    let b = release_digest(&tmp.0).expect("digest b");
    assert_eq!(a, b);
    assert_ne!(a, [0u8; 32]);
}

/// Mirrors `real_test.zig:51  test "the real checkpoint (TF_QWEN_DIR) resolves every tensor with consistent shapes"`.
#[test]
fn the_real_checkpoint_tf_qwen_dir_resolves_every_tensor_with_consistent_shapes() {
    let Ok(dir) = std::env::var("TF_QWEN_DIR") else {
        return;
    };
    let sum = run(Path::new(&dir)).expect("real checkpoint run");
    eprintln!(
        "qwen35 index: {} layers ({} full attention, {} MoE), tied head {}, MTP {}, {} MiB of projections and MLPs",
        sum.layers,
        sum.full,
        sum.moe,
        sum.tied,
        sum.mtp,
        sum.bytes >> 20
    );
    assert!(sum.layers > 0);
}

/// Mirrors `real_test.zig:84  test "the real checkpoint (TF_QWEN_DIR) reads the same bytes with mmap off while the loader releases parts"`.
///
/// Labelled: the Rust shard has only its mapped path, so this compares two
/// fresh mapped opens after releases rather than mapped against a heap copy.
#[test]
fn the_real_checkpoint_tf_qwen_dir_reads_the_same_bytes_while_the_loader_releases_parts() {
    let Ok(dir) = std::env::var("TF_QWEN_DIR") else {
        return;
    };
    let first = release_digest(Path::new(&dir)).expect("mapped digest");
    let second = release_digest(Path::new(&dir)).expect("second digest");
    assert_eq!(first, second);
}
