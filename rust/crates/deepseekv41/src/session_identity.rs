//! Versioned checkpoint, selected-layer and exact bounded-piece identity
//! extends the rank/layout digest.
//!
//! Port of `zig/src/families/deepseek_v41/session_identity.zig` (67 lines).
//! The Rust port spells the Zig reflection walker out for [`Config`] so its
//! field names, order and byte layout stay byte-identical on little-endian
//! hosts (the hosts every Zig target runs on).

use sha2::{Digest, Sha256};
use tensorfold_core::file_identity::Update;

use crate::config::{Config, Format, Ids, List, Rope};
use crate::session_codec::Piece;

const TAG: &[u8] = b"TF-DSV41-CUDA-SESSION-v2-fp8-584-132";

/// The length-prefixed update (`bytes` in `session_identity.zig`).
fn hash_bytes(h: &mut Sha256, value: &[u8]) {
    Digest::update(h, (value.len() as u64).to_le_bytes());
    Digest::update(h, value);
}

/// One struct field's name, length-prefixed like upstream's `bytes(h, field)`.
fn field(h: &mut Sha256, name: &str) {
    hash_bytes(h, name.as_bytes());
}

fn put_u32(h: &mut Sha256, value: u32) {
    Digest::update(h, value.to_le_bytes());
}

fn put_u64(h: &mut Sha256, value: u64) {
    Digest::update(h, value.to_le_bytes());
}

fn put_i64(h: &mut Sha256, value: i64) {
    Digest::update(h, value.to_le_bytes());
}

fn put_f32(h: &mut Sha256, value: f32) {
    Digest::update(h, value.to_le_bytes());
}

fn put_f64(h: &mut Sha256, value: f64) {
    Digest::update(h, value.to_le_bytes());
}

fn put_bool(h: &mut Sha256, value: bool) {
    Digest::update(h, [u8::from(value)]);
}

fn hash_format(h: &mut Sha256, value: Format) {
    let tag = match value {
        Format::Exl3 => "exl3",
        Format::ReleaseFp8 => "release_fp8",
    };
    hash_bytes(h, tag.as_bytes());
}

/// A `List(T, cap)` hashes as its `items()` slice: its length in elements,
/// then each element as its little-endian bytes (`hashValue`'s `.pointer`
/// slice branch, reached through `@hasDecl(T, "items")`).
fn hash_ids(h: &mut Sha256, list: &Ids) {
    put_u64(h, list.items().len() as u64);
    for &v in list.items() {
        put_u32(h, v);
    }
}

fn hash_rows(h: &mut Sha256, list: &List<u64, 8>) {
    put_u64(h, list.items().len() as u64);
    for &v in list.items() {
        put_u64(h, v);
    }
}

fn hash_dir(h: &mut Sha256, list: &List<u8, 4096>) {
    put_u64(h, list.items().len() as u64);
    Digest::update(h, list.items());
}

fn hash_rope(h: &mut Sha256, rope: &Rope) {
    field(h, "theta");
    put_f64(h, rope.theta);
    field(h, "compress_theta");
    put_f64(h, rope.compress_theta);
    field(h, "factor");
    put_f64(h, rope.factor);
    field(h, "original_max_positions");
    put_u64(h, rope.original_max_positions);
    field(h, "beta_fast");
    put_f64(h, rope.beta_fast);
    field(h, "beta_slow");
    put_f64(h, rope.beta_slow);
    field(h, "max_positions");
    put_u64(h, rope.max_positions);
    field(h, "yarn");
    put_bool(h, rope.yarn);
}

fn hash_config(h: &mut Sha256, c: &Config) {
    field(h, "format");
    hash_format(h, c.format);
    field(h, "vocab");
    put_u32(h, c.vocab);
    field(h, "hidden");
    put_u32(h, c.hidden);
    field(h, "layers");
    put_u32(h, c.layers);
    field(h, "heads");
    put_u32(h, c.heads);
    field(h, "head_dim");
    put_u32(h, c.head_dim);
    field(h, "rope_dim");
    put_u32(h, c.rope_dim);
    field(h, "q_lora");
    put_u32(h, c.q_lora);
    field(h, "o_lora");
    put_u32(h, c.o_lora);
    field(h, "o_groups");
    put_u32(h, c.o_groups);
    field(h, "eps");
    put_f32(h, c.eps);
    field(h, "window");
    put_u32(h, c.window);
    field(h, "experts");
    put_u32(h, c.experts);
    field(h, "shared_experts");
    put_u32(h, c.shared_experts);
    field(h, "topk");
    put_u32(h, c.topk);
    field(h, "expert_width");
    put_u32(h, c.expert_width);
    field(h, "routed_scale");
    put_f32(h, c.routed_scale);
    field(h, "norm_topk");
    put_bool(h, c.norm_topk);
    field(h, "swiglu_limit");
    put_f32(h, c.swiglu_limit);
    field(h, "compress_ratios");
    hash_ids(h, &c.compress_ratios);
    field(h, "kv_sources");
    hash_ids(h, &c.kv_sources);
    field(h, "index_sources");
    hash_ids(h, &c.index_sources);
    field(h, "index_heads");
    put_u32(h, c.index_heads);
    field(h, "index_dim");
    put_u32(h, c.index_dim);
    field(h, "index_topk");
    put_u32(h, c.index_topk);
    field(h, "candidate_source");
    put_i64(h, c.candidate_source);
    field(h, "candidate_blocks");
    put_u32(h, c.candidate_blocks);
    field(h, "candidate_block_size");
    put_u32(h, c.candidate_block_size);
    field(h, "hc_mult");
    put_u32(h, c.hc_mult);
    field(h, "hc_sinkhorn_iters");
    put_u32(h, c.hc_sinkhorn_iters);
    field(h, "hc_eps");
    put_f32(h, c.hc_eps);
    field(h, "hc_post_alpha");
    put_f32(h, c.hc_post_alpha);
    field(h, "engram_layers");
    hash_ids(h, &c.engram_layers);
    field(h, "engram_rows");
    hash_rows(h, &c.engram_rows);
    field(h, "engram_max_ngram");
    put_u32(h, c.engram_max_ngram);
    field(h, "engram_vocab");
    put_u64(h, c.engram_vocab);
    field(h, "engram_heads");
    put_u32(h, c.engram_heads);
    field(h, "engram_head_dim");
    put_u32(h, c.engram_head_dim);
    field(h, "engram_pad");
    put_u32(h, c.engram_pad);
    field(h, "engram_compressed_vocab");
    put_u32(h, c.engram_compressed_vocab);
    field(h, "engram_gate_clamp");
    put_f32(h, c.engram_gate_clamp);
    field(h, "mtp_layers");
    put_u32(h, c.mtp_layers);
    field(h, "dspark_block");
    put_u32(h, c.dspark_block);
    field(h, "dspark_noise_token");
    put_u32(h, c.dspark_noise_token);
    field(h, "dspark_targets");
    hash_ids(h, &c.dspark_targets);
    field(h, "dspark_markov_rank");
    put_u32(h, c.dspark_markov_rank);
    field(h, "dspark_experts");
    put_u32(h, c.dspark_experts);
    field(h, "dspark_topk");
    put_u32(h, c.dspark_topk);
    field(h, "rope");
    hash_rope(h, &c.rope);
    field(h, "engram_table_dir");
    hash_dir(h, &c.engram_table_dir);
    field(h, "bos");
    put_u32(h, c.bos);
    field(h, "eos");
    put_u32(h, c.eos);
    field(h, "user");
    put_u32(h, c.user);
    field(h, "assistant");
    put_u32(h, c.assistant);
    field(h, "think_open");
    put_u32(h, c.think_open);
}

/// Bind the version tag, checkpoint digest, selected layers, bounded pieces
/// and semantic digest into a session key's hasher.
///
/// Upstream: `session_identity.zig:10  pub fn bind`.
pub fn bind(
    h: &mut impl Update,
    checkpoint: [u8; 32],
    layers: &[u32],
    pieces: &[Piece<'_>],
    semantic_bytes: &[u8],
) {
    h.update(TAG);
    h.update(&checkpoint);
    h.update(&(std::mem::size_of_val(layers) as u64).to_le_bytes());
    for layer in layers {
        h.update(&layer.to_le_bytes());
    }
    h.update(&(semantic_bytes.len() as u64).to_le_bytes());
    h.update(semantic_bytes);
    for p in pieces {
        h.update(&(p.role.len() as u64).to_le_bytes());
        h.update(p.role.as_bytes());
        let mut shape = [0u8; 16];
        shape[..8].copy_from_slice(&(p.len as u64).to_le_bytes());
        shape[8..].copy_from_slice(&p.stride.to_le_bytes());
        h.update(&shape);
    }
}

/// The config's structural semantics digest: every field's name and value in
/// declaration order, list storage beyond `items` ignored.
///
/// Upstream: `session_identity.zig:61  pub fn semantics` (its reflection walk
/// over the value).
#[must_use]
pub fn semantics(config: &Config) -> [u8; 32] {
    let mut h = Sha256::new();
    hash_config(&mut h, config);
    h.finalize().into()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `review_session_test.zig:89`: disk compatibility distinguishes
    /// checkpoint, layers, schema and state semantics.
    #[test]
    fn disk_compatibility_distinguishes_checkpoint_layers_schema_and_state_semantics() {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Kind {
            Base,
            Checkpoint,
            Layers,
            Schema,
            Semantics,
        }
        let mut reference = [0u8; 32];
        for kind in [
            Kind::Base,
            Kind::Checkpoint,
            Kind::Layers,
            Kind::Schema,
            Kind::Semantics,
        ] {
            let mut h = Sha256::new();
            let checkpoint = [if kind == Kind::Checkpoint { 2u8 } else { 1u8 }; 32];
            let two = [0u32, 1];
            let one = [0u32];
            let layers: &[u32] = if kind == Kind::Layers { &two } else { &one };
            let pieces = [Piece {
                role: "s.L0.swa.s",
                len: if kind == Kind::Schema { 16 } else { 8 },
                stride: 0,
            }];
            let semantic: &[u8] = if kind == Kind::Semantics { b"replay" } else { b"full" };
            bind(&mut h, checkpoint, layers, &pieces, semantic);
            let value: [u8; 32] = h.finalize().into();
            if kind == Kind::Base {
                reference = value;
            } else {
                assert_ne!(reference, value);
            }
        }
    }

    /// Mirrors `review_session_test.zig:134`: config identity ignores inactive
    /// list storage and binds live semantic values.
    #[test]
    fn config_identity_ignores_inactive_list_storage_and_binds_live_semantic_values() {
        let mut a = Config::default();
        let mut b = a.clone();
        // Upstream fills the unused fixed-buffer tails of its Lists; the Rust
        // List owns only its items, so differing spare capacity stands in for
        // that inactive storage.
        a.kv_sources.buf.shrink_to_fit();
        b.kv_sources.buf.reserve(32);
        a.engram_table_dir.buf.shrink_to_fit();
        b.engram_table_dir.buf.reserve(64);
        let first = semantics(&a);
        assert_eq!(first.as_slice(), semantics(&b).as_slice());
        b.eps *= 2.0;
        assert_ne!(first, semantics(&b));
    }
}
