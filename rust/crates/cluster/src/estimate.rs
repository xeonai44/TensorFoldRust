//! A checkpoint's tensor table from its config and the Hub's file list,
//! so a cluster can be planned before the weights land.
//!
//! Port of `zig/src/cluster/estimate.zig` (298 lines). The tensor names
//! ride the port's owned Strings where upstream slices an arena.

use crate::checkpoint::{self, Checkpoint, File, Tensor};
use crate::model;
use crate::roles;

/// The Hub file list as `name<TAB>size<TAB>sha256` lines (sha256 empty
/// for files stored in git) (upstream estimate.zig:12 manifest — the
/// files sorted by name).
pub fn manifest(text: &str) -> Result<Vec<File>, checkpoint::CheckpointError> {
    let mut out: Vec<File> = Vec::new();
    for line in text.split('\n') {
        let mut cols = line.split('\t');
        let Some(name) = cols.next() else {
            continue;
        };
        if !name.ends_with(".safetensors") {
            continue;
        }
        let Some(size) = cols.next().and_then(|s| s.parse::<u64>().ok()) else {
            continue;
        };
        let mut f = File {
            name: name.to_string(),
            size,
            sha256: None,
        };
        if let Some(hex) = cols.next() {
            if hex.len() == 64 {
                if let Some(sha) = hex_to_32(hex) {
                    f.sha256 = Some(sha);
                }
            }
        }
        out.push(f);
    }
    out.sort_by(|x, y| x.name.cmp(&y.name));
    Ok(out)
}

fn hex_to_32(hex: &str) -> Option<[u8; 32]> {
    let mut sha = [0u8; 32];
    for (i, b) in sha.iter_mut().enumerate() {
        *b = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).ok()?;
    }
    Some(sha)
}

/// Bytes a safetensors header takes per tensor entry, roughly (only
/// start offsets depend on it) (upstream estimate.zig:37 entry_bytes).
const ENTRY_BYTES: u64 = 110;

/// The table's builder (upstream estimate.zig:39 Builder).
struct Builder {
    out: Vec<Tensor>,
    file: u32,
    at: u64,
    layer: u32,
    prefix: &'static str,
}

impl Builder {
    fn new() -> Builder {
        Builder {
            out: Vec::new(),
            file: 0,
            at: 0,
            layer: 0,
            prefix: "language_model.model.layers",
        }
    }

    fn begin(&mut self, file: u32, layer: u32, entries: u64) {
        self.file = file;
        self.layer = layer;
        self.at = 8 + ENTRY_BYTES * entries;
    }

    fn add(&mut self, name: &str, dtype: checkpoint::DType, shape: &[u64]) {
        let mut t = Tensor {
            name: name.to_string(),
            file: self.file,
            start: self.at,
            bytes: checkpoint::size(dtype),
            dtype,
            rank: shape.len() as u8,
            shape: [0; checkpoint::MAX_RANK],
            class: roles::Class {
                role: roles::Role::Other,
                layer: None,
                expert: None,
            },
        };
        for (i, d) in shape.iter().enumerate() {
            t.shape[i] = *d;
            t.bytes = t.bytes.saturating_mul(*d);
        }
        t.class = roles::classify(name);
        self.at += t.bytes;
        self.out.push(t);
    }

    fn in_layer(&mut self, suffix: &str, dtype: checkpoint::DType, shape: &[u64]) {
        let name = format!("{}.{}.{}", self.prefix, self.layer, suffix);
        self.add(&name, dtype, shape);
    }

    /// An FP8 matrix and its fp32 scales, one per 128 x 128 block
    /// (DeepSeek's `weight_scale_inv`) (upstream estimate.zig:69 fp8).
    fn fp8(&mut self, stem: &str, rows: u64, cols: u64) {
        let weight = format!("{stem}.weight");
        self.in_layer(&weight, checkpoint::DType::F8E4M3, &[rows, cols]);
        let scale = format!("{stem}.weight_scale_inv");
        self.in_layer(
            &scale,
            checkpoint::DType::F32,
            &[rows.div_ceil(128), cols.div_ceil(128)],
        );
    }
}

fn kda(b: &mut Builder, s: &model::Shape) {
    let h = s.hidden;
    let d = s.linear_head_dim as u64;
    let p = s.linear_heads as u64 * d;
    for w in ["q_proj", "k_proj", "v_proj", "f_proj"] {
        let name = format!("self_attn.{w}.weight");
        b.in_layer(&name, checkpoint::DType::Bf16, &[p, h]);
    }
    b.in_layer("self_attn.g_a_proj.weight", checkpoint::DType::Bf16, &[d, h]);
    b.in_layer("self_attn.g_b_proj.weight", checkpoint::DType::Bf16, &[p, d]);
    b.in_layer(
        "self_attn.b_proj.weight",
        checkpoint::DType::Bf16,
        &[s.linear_heads as u64, h],
    );
    for w in ["q_conv1d", "k_conv1d", "v_conv1d"] {
        let name = format!("self_attn.{w}.weight");
        b.in_layer(
            &name,
            checkpoint::DType::F32,
            &[p, 1, s.conv_kernel as u64],
        );
    }
    b.in_layer(
        "self_attn.A_log",
        checkpoint::DType::F32,
        &[s.linear_heads as u64],
    );
    b.in_layer("self_attn.dt_bias", checkpoint::DType::F32, &[p]);
    b.in_layer(
        "self_attn.o_norm.weight",
        checkpoint::DType::Bf16,
        &[d],
    );
    b.in_layer("self_attn.o_proj.weight", checkpoint::DType::Bf16, &[h, p]);
}

fn mla(b: &mut Builder, s: &model::Shape) {
    let h = s.hidden;
    let heads = s.heads as u64;
    b.in_layer(
        "self_attn.q_a_proj.weight",
        checkpoint::DType::Bf16,
        &[s.q_lora, h],
    );
    b.in_layer(
        "self_attn.q_a_layernorm.weight",
        checkpoint::DType::Bf16,
        &[s.q_lora],
    );
    b.in_layer(
        "self_attn.q_b_proj.weight",
        checkpoint::DType::Bf16,
        &[heads * (s.nope_dim as u64 + s.rope_dim as u64), s.q_lora],
    );
    b.in_layer(
        "self_attn.kv_a_proj_with_mqa.weight",
        checkpoint::DType::Bf16,
        &[s.kv_lora + s.rope_dim as u64, h],
    );
    b.in_layer(
        "self_attn.kv_a_layernorm.weight",
        checkpoint::DType::Bf16,
        &[s.kv_lora],
    );
    b.in_layer(
        "self_attn.kv_b_proj.weight",
        checkpoint::DType::Bf16,
        &[heads * (s.nope_dim as u64 + s.v_dim as u64), s.kv_lora],
    );
    b.in_layer(
        "self_attn.o_proj.weight",
        checkpoint::DType::Bf16,
        &[h, heads * s.v_dim as u64],
    );
    b.in_layer(
        "self_attn.g_proj.weight",
        checkpoint::DType::Bf16,
        &[heads * s.v_dim as u64, h],
    );
}

fn moe(b: &mut Builder, s: &model::Shape) {
    let h = s.hidden;
    let lat = s.latent;
    let i = s.moe_inter;
    let g = s.quant_group as u64;
    b.in_layer(
        "mlp.gate.weight",
        checkpoint::DType::Bf16,
        &[s.experts as u64, h],
    );
    b.in_layer(
        "mlp.gate.e_score_correction_bias",
        checkpoint::DType::F32,
        &[s.experts as u64],
    );
    for w in ["gate_proj", "up_proj"] {
        let name = format!("mlp.shared_experts.{w}.weight");
        b.in_layer(
            &name,
            checkpoint::DType::Bf16,
            &[s.shared as u64 * i, h],
        );
    }
    b.in_layer(
        "mlp.shared_experts.down_proj.weight",
        checkpoint::DType::Bf16,
        &[h, s.shared as u64 * i],
    );
    b.in_layer(
        "mlp.latent_in_proj.weight",
        checkpoint::DType::Bf16,
        &[lat, h],
    );
    b.in_layer(
        "mlp.latent_out_proj.weight",
        checkpoint::DType::Bf16,
        &[h, lat],
    );
    b.in_layer("mlp.latent_norm.weight", checkpoint::DType::Bf16, &[lat]);
    for e in 0..s.experts {
        let projs = [
            ("gate_proj", i, lat),
            ("up_proj", i, lat),
            ("down_proj", lat, i),
        ];
        for pr in projs {
            let stem = format!("mlp.experts.{e}.{}", pr.0);
            let packed = format!("{stem}.weight_packed");
            b.in_layer(&packed, checkpoint::DType::U8, &[pr.1, pr.2 / 2]);
            let scale = format!("{stem}.weight_scale");
            b.in_layer(&scale, checkpoint::DType::U8, &[pr.1, pr.2 / g]);
            let shape = format!("{stem}.weight_shape");
            b.in_layer(&shape, checkpoint::DType::I64, &[2]);
        }
    }
}

/// Kimi Linear (K3): KDA with one full-rank gate, MLA with an output
/// gate, latent MXFP4 experts; layer L is file L (upstream estimate.zig:132
/// kimi).
pub fn kimi(
    s: &model::Shape,
    files: &[File],
) -> Result<Checkpoint, checkpoint::CheckpointError> {
    if files.len() < s.layers as usize + 1 {
        return Err(checkpoint::CheckpointError::Inconsistent);
    }
    let mut b = Builder::new();
    for l in 0..s.layers {
        let entries = if s.moe(l) {
            9 * s.experts as u64 + 40
        } else {
            40
        };
        b.begin(l, l, entries);
        b.in_layer("input_layernorm.weight", checkpoint::DType::Bf16, &[s.hidden]);
        b.in_layer(
            "post_attention_layernorm.weight",
            checkpoint::DType::Bf16,
            &[s.hidden],
        );
        if s.kind(l) == crate::model::Attention::Linear {
            kda(&mut b, s);
        } else {
            mla(&mut b, s);
        }
        if s.moe(l) {
            moe(&mut b, s);
        } else {
            for w in ["gate_proj", "up_proj"] {
                let name = format!("mlp.{w}.weight");
                b.in_layer(
                    &name,
                    checkpoint::DType::Bf16,
                    &[s.inter, s.hidden],
                );
            }
            b.in_layer(
                "mlp.down_proj.weight",
                checkpoint::DType::Bf16,
                &[s.hidden, s.inter],
            );
        }
    }
    b.begin(s.layers, 0, 3);
    b.add(
        "language_model.model.embed_tokens.weight",
        checkpoint::DType::Bf16,
        &[s.vocab, s.hidden],
    );
    b.add(
        "language_model.lm_head.weight",
        checkpoint::DType::Bf16,
        &[s.vocab, s.hidden],
    );
    b.add(
        "language_model.model.norm.weight",
        checkpoint::DType::Bf16,
        &[s.hidden],
    );
    for (i, f) in files[s.layers as usize + 1..].iter().enumerate() {
        let i = s.layers as usize + 1 + i;
        b.begin(i as u32, 0, 1);
        let name = format!("vision_tower.file{i}");
        let fill = f.size.saturating_sub(b.at);
        b.add(&name, checkpoint::DType::U8, &[fill]);
    }
    Ok(Checkpoint {
        files: files.to_vec(),
        tensors: b.out,
    })
}

/// One GLM layer: MLA with an output projection of heads x v_dim, the
/// DSA indexer, then a dense or MoE MLP (all FP8) (upstream
/// estimate.zig:160 glmLayer).
fn glm_layer(b: &mut Builder, s: &model::Shape, moe_layer: bool) {
    let h = s.hidden;
    let heads = s.heads as u64;
    b.in_layer("input_layernorm.weight", checkpoint::DType::Bf16, &[h]);
    b.in_layer(
        "post_attention_layernorm.weight",
        checkpoint::DType::Bf16,
        &[h],
    );
    b.fp8("self_attn.q_a_proj", s.q_lora, h);
    b.in_layer(
        "self_attn.q_a_layernorm.weight",
        checkpoint::DType::Bf16,
        &[s.q_lora],
    );
    b.fp8(
        "self_attn.q_b_proj",
        heads * (s.nope_dim as u64 + s.rope_dim as u64),
        s.q_lora,
    );
    b.fp8("self_attn.kv_a_proj_with_mqa", s.kv_lora + s.rope_dim as u64, h);
    b.in_layer(
        "self_attn.kv_a_layernorm.weight",
        checkpoint::DType::Bf16,
        &[s.kv_lora],
    );
    b.fp8(
        "self_attn.kv_b_proj",
        heads * (s.nope_dim as u64 + s.v_dim as u64),
        s.kv_lora,
    );
    b.fp8("self_attn.o_proj", h, heads * s.v_dim as u64);
    b.fp8(
        "self_attn.indexer.wq_b",
        s.index_heads as u64 * s.index_dim as u64,
        s.q_lora,
    );
    b.fp8("self_attn.indexer.wk", s.index_dim as u64, h);
    b.in_layer(
        "self_attn.indexer.k_norm.weight",
        checkpoint::DType::Bf16,
        &[s.index_dim as u64],
    );
    b.in_layer(
        "self_attn.indexer.k_norm.bias",
        checkpoint::DType::Bf16,
        &[s.index_dim as u64],
    );
    b.in_layer(
        "self_attn.indexer.weights_proj.weight",
        checkpoint::DType::Bf16,
        &[s.index_heads as u64, h],
    );
    if !moe_layer {
        b.fp8("mlp.gate_proj", s.inter, h);
        b.fp8("mlp.up_proj", s.inter, h);
        b.fp8("mlp.down_proj", h, s.inter);
        return;
    }
    b.in_layer(
        "mlp.gate.weight",
        checkpoint::DType::Bf16,
        &[s.experts as u64, h],
    );
    b.in_layer(
        "mlp.gate.e_score_correction_bias",
        checkpoint::DType::F32,
        &[s.experts as u64],
    );
    let wide = s.shared as u64 * s.moe_inter;
    b.fp8("mlp.shared_experts.gate_proj", wide, h);
    b.fp8("mlp.shared_experts.up_proj", wide, h);
    b.fp8("mlp.shared_experts.down_proj", h, wide);
    for e in 0..s.experts {
        for w in ["gate_proj", "up_proj"] {
            let stem = format!("mlp.experts.{e}.{w}");
            b.fp8(&stem, s.moe_inter, h);
        }
        let stem = format!("mlp.experts.{e}.down_proj");
        b.fp8(&stem, h, s.moe_inter);
    }
}

/// GLM-5.3 (glm_moe_dsa) in FP8 with block scales: one file per layer
/// (the Hub's split is unknown), MTP, then the top (upstream
/// estimate.zig:197 glm).
pub fn glm(s: &model::Shape) -> Checkpoint {
    let mut b = Builder::new();
    b.prefix = "model.layers";
    let count = (s.layers + s.mtp_layers + 1) as usize;
    let mut files = vec![
        File {
            name: String::new(),
            size: 0,
            sha256: None,
        };
        count
    ];
    for (l, f) in files.iter_mut().enumerate().take((s.layers + s.mtp_layers) as usize) {
        let entries = if s.moe(l as u32) {
            6 * s.experts as u64 + 40
        } else {
            40
        };
        b.begin(l as u32, l as u32, entries);
        glm_layer(&mut b, s, s.moe(l as u32));
        if l as u32 >= s.layers {
            b.fp8("eh_proj", s.hidden, 2 * s.hidden);
            for n in ["enorm.weight", "hnorm.weight", "shared_head.norm.weight"] {
                b.in_layer(n, checkpoint::DType::Bf16, &[s.hidden]);
            }
        }
        *f = File {
            name: format!(
                "model-{:0>5}-of-{:0>5}.safetensors",
                l + 1,
                count
            ),
            size: b.at,
            sha256: None,
        };
    }
    b.begin(count as u32 - 1, 0, 3);
    b.add(
        "model.embed_tokens.weight",
        checkpoint::DType::Bf16,
        &[s.vocab, s.hidden],
    );
    b.add(
        "lm_head.weight",
        checkpoint::DType::Bf16,
        &[s.vocab, s.hidden],
    );
    b.add(
        "model.norm.weight",
        checkpoint::DType::Bf16,
        &[s.hidden],
    );
    files[count - 1] = File {
        name: format!("model-{:0>5}-of-{:0>5}.safetensors", count, count),
        size: b.at,
        sha256: None,
    };
    Checkpoint {
        files,
        tensors: b.out,
    }
}

/// Each file's bytes the table holds, to compare with the real file
/// sizes (the difference is the header) (upstream estimate.zig:220
/// fileBytes).
pub fn file_bytes(c: &Checkpoint) -> Vec<u64> {
    let mut out = vec![0u64; c.files.len()];
    for t in &c.tensors {
        out[t.file as usize] += t.bytes;
    }
    out
}

/// The K3 shards' real sizes (upstream estimate.zig:227 k3_sizes).
#[cfg(test)]
pub(crate) fn k3_files(s: &model::Shape) -> Vec<File> {
    const KDA_LAYER: u64 = 16_990_911_504;
    const MLA_LAYER: u64 = 16_567_501_776;
    const FIRST: u64 = 2_341_216_112;
    const TOP: u64 = 4_697_664_072;
    const VISION: [u64; 2] = [92_289_328, 802_448_352];
    let mut out = Vec::with_capacity(s.layers as usize + 3);
    for i in 0..(s.layers as usize + 3) {
        let size = if i == 0 {
            FIRST
        } else if i < s.layers as usize {
            if s.kind(i as u32) == crate::model::Attention::Linear {
                KDA_LAYER
            } else {
                MLA_LAYER
            }
        } else if i == s.layers as usize {
            TOP
        } else {
            VISION[i - s.layers as usize - 1]
        };
        out.push(File {
            name: format!(
                "model-{:0>5}-of-{:0>6}.safetensors",
                i + 1,
                s.layers as usize + 3
            ),
            size,
            sha256: None,
        });
    }
    out
}

/// Every file's header is what the table leaves over: a few hundred
/// kilobytes, never negative (upstream estimate.zig:245 expectHeaders).
#[cfg(test)]
pub(crate) fn expect_headers(c: &Checkpoint) {
    let got = file_bytes(c);
    for (f, b) in c.files.iter().zip(got.iter()) {
        assert!(b <= &f.size, "{}: the table exceeds the file", f.name);
        assert!(
            f.size - b <= (f.size / 10_000).max(64 << 10),
            "{}: the header is too big",
            f.name
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Attention;

    #[test]
    fn glm53s_table_7538_b_parameters_and_about_756_gb_in_fp8_the_mtp_layer_included() {
        // upstream estimate.zig:253's test
        let s = model::glm53();
        let c = glm(&s);
        expect_headers(&c);
        let mut params: u64 = 0;
        let mut experts: u64 = 0;
        for t in &c.tensors {
            if t.dtype != checkpoint::DType::F32 || !t.name.contains("scale") {
                params += t.bytes / checkpoint::size(t.dtype);
            }
            if t.class.role == roles::Role::Expert {
                experts += t.bytes;
            }
        }
        assert!(params > 753_000_000_000 && params < 754_500_000_000);
        assert!(c.bytes() > 755_000_000_000 && c.bytes() < 757_000_000_000);
        assert_eq!(experts, 76 * 256 * 3 * (6144 * 2048 + 48 * 16 * 4));
        assert_eq!(c.files.len(), 80);
    }

    #[test]
    fn the_k3_table_matches_every_shard_size_to_within_its_header() {
        // upstream estimate.zig:272's test
        let s = model::k3();
        let c = kimi(&s, &k3_files(&s)).unwrap();
        expect_headers(&c);
        let experts: u64 = c
            .tensors
            .iter()
            .filter(|t| t.class.role == roles::Role::Expert)
            .map(|t| t.bytes)
            .sum();
        assert_eq!(experts, 92 * 896 * (3 * 5_849_088 + 48));
    }

    #[test]
    fn the_real_k3_file_list_is_96_files_1_561_tb() {
        // upstream estimate.zig:284's test, gated on TF_K3_DIR
        let Ok(dir) = std::env::var("TF_K3_DIR") else {
            return;
        };
        let Ok(text) = std::fs::read_to_string(format!("{dir}/files.tsv")) else {
            return;
        };
        let files = manifest(&text).unwrap();
        assert_eq!(files.len(), 96);
        let total: u64 = files.iter().map(|f| f.size).sum();
        assert_eq!(total, 1_560_936_091_448);
        assert!(files[0].sha256.is_some());
        let s = model::k3();
        expect_headers(&kimi(&s, &files).unwrap());
    }

    #[test]
    fn the_manifest_parses_the_hub_list_and_sorts_it() {
        // the manifest walk's shape (upstream estimate.zig:12)
        let text = "model-00001-of-00002.safetensors\t100\t\
                    0A00000000000000000000000000000000000000000000000000000000000000\n\
                    README.md\t10\n\
                    model-00002-of-00002.safetensors\t200\t\n";
        let files = manifest(text).unwrap();
        assert_eq!(files.len(), 2);
        assert_eq!(files[0].name, "model-00001-of-00002.safetensors");
        assert_eq!(files[0].size, 100);
        assert!(files[0].sha256.is_some());
        assert_eq!(files[1].name, "model-00002-of-00002.safetensors");
        assert!(files[1].sha256.is_none());
    }

    #[test]
    fn kimi_refuses_a_file_list_shorter_than_the_layers() {
        // upstream kimi's gate (estimate.zig:133)
        let s = model::k3();
        let files = k3_files(&s);
        assert!(matches!(
            kimi(&s, &files[..s.layers as usize]),
            Err(checkpoint::CheckpointError::Inconsistent)
        ));
        let _ = Attention::Gqa;
    }
}
