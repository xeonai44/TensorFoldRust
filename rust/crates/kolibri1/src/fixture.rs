//! A seeded Kolibri-1 or 1.1 checkpoint in the released layout: real attention
//! geometry, fewer layers, experts, tokens.
//!
//! Port of `zig/src/families/kolibri1/fixture.zig` (490 lines; host support
//! module, no inline logic outside the six tests mirrored here).
//!
//! Labelled adaptations:
//! - Zig's arena-allocated `core.checkpoint_fixture.Entry` slices become an
//!   owned [`Entry`] (`String`/`Vec`) so the generator is safe Rust; the
//!   safetensors image is built through the existing
//!   `tensorfold_core::checkpoint_fixture` writer.
//! - `std.Random.DefaultPrng` is `tensorfold_core::contract::zig_random::Random`
//!   (bit-exact xoshiro256++/SplitMix64 for booleans, bounded integers and
//!   seeds). Zig's ziggurat `floatNorm(f64)` and `float(f32)` are not restated:
//!   normals are deterministic Box-Muller draws over the same generator and
//!   f32 uniforms take the high 24 bits of `u32()` (labelled approximate PRNG
//!   stream; every parity walk compares self-consistent host/reference values,
//!   not fixed byte golden files).
//! - `std.Io` file operations become `std::fs` over `&Path`; `Config.read` is a
//!   local `config.json` + `parse` + `check_shapes` helper.
//! - `checkpoint.openModelPrefixes` has no multi-prefix constructor in the Rust
//!   core, so `repack` opens the whole folder and keeps the same four prefix
//!   families in header order.

use std::fmt;
use std::fs;
use std::path::Path;

use tensorfold_core::checkpoint::{Checkpoint, shard_files};
use tensorfold_core::checkpoint_fixture::{Entry as CoreEntry, aligned as core_aligned};
use tensorfold_core::contract::zig_random::Random;
use tensorfold_core::quant::fp8;
use tensorfold_core::sha2::{Digest, Sha256};
use tensorfold_safetensors::DType;

use crate::config::{self, Config, Why};

/// What the file shrinks; heads, head dim, hidden, expert width and window
/// stay the released model's.
///
/// Upstream: `fixture.zig:9  pub const Shape`.
#[derive(Clone, Copy, Debug)]
pub struct Shape<'a> {
    /// a layer's kind: sliding (false) or full attention
    pub full: &'a [bool],
    pub experts: usize,
    pub top_k: usize,
    pub vocab: usize,
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// routed and shared experts alike
    pub width: usize,
    pub window: usize,
    pub seed: u64,
    pub eos: u32,
    /// two shards, layer 1's expert 0 gate in the first and its up and down in
    /// the second
    pub split: bool,
    /// routes set by the bias (keys 1 apart), the head the embedding: margins
    /// far past noise
    pub decisive: bool,
    /// Kolibri 1.1: bf16 attention, `full` layers indexed (K and V NVFP4), the
    /// fields below
    pub v11: bool,
    /// 1.1: a layer's MLP alone, `dense_width` wide (mlp_only_layers)
    pub dense: &'a [bool],
    /// 1.1: a layer reading an earlier indexed layer's cache (kv_source_layers)
    pub kv_from: &'a [Option<u8>],
    pub dense_width: usize,
}

impl Default for Shape<'_> {
    fn default() -> Self {
        Shape {
            full: &[false, false, true],
            experts: 8,
            top_k: 6,
            vocab: 1024,
            hidden: 2560,
            heads: 48,
            kv_heads: 4,
            head_dim: 128,
            width: 512,
            window: 513,
            seed: 0x006b_6f6c,
            eos: 1023,
            split: false,
            decisive: false,
            v11: false,
            dense: &[],
            kv_from: &[],
            dense_width: 1024,
        }
    }
}

/// Kolibri 1.1's kinds in four layers: a dense sliding one, two indexed with
/// their own caches, one reading layer 1's.
///
/// Upstream: `fixture.zig:31  pub const v11`.
pub const V11: Shape<'static> = Shape {
    full: &[false, true, true, true],
    experts: 8,
    top_k: 6,
    vocab: 1024,
    hidden: 2560,
    heads: 48,
    kv_heads: 4,
    head_dim: 128,
    width: 512,
    window: 513,
    seed: 0x006b_6f6c,
    eos: 1023,
    split: false,
    decisive: false,
    v11: true,
    dense: &[true, false, false, false],
    kv_from: &[None, None, None, Some(1)],
    dense_width: 1024,
};

fn is_dense(s: Shape<'_>, i: usize) -> bool {
    i < s.dense.len() && s.dense[i]
}

fn source(s: Shape<'_>, i: usize) -> Option<u8> {
    if i < s.kv_from.len() {
        s.kv_from[i]
    } else {
        None
    }
}

/// The parity checkpoint: two sliding layers then a full one, 8 experts top-6
/// and the shared one.
///
/// Upstream: `fixture.zig:42  pub const parity`.
pub const PARITY: Shape<'static> = Shape {
    full: &[false, false, true],
    experts: 8,
    top_k: 6,
    vocab: 1024,
    hidden: 2560,
    heads: 48,
    kv_heads: 4,
    head_dim: 128,
    width: 512,
    window: 513,
    seed: 0x006b_6f6c,
    eos: 1023,
    split: false,
    decisive: false,
    v11: false,
    dense: &[],
    kv_from: &[],
    dense_width: 1024,
};

/// Two shards splitting one expert (as 30 of 50 released layers do); every
/// tensor a multiple of 16 bytes.
///
/// Upstream: `fixture.zig:44  pub const split`.
pub const SPLIT: Shape<'static> = Shape {
    full: &[false, true],
    experts: 8,
    top_k: 2,
    vocab: 32,
    hidden: 512,
    heads: 4,
    kv_heads: 1,
    head_dim: 128,
    width: 128,
    window: 3,
    seed: 0x006b_6f6c,
    eos: 31,
    split: true,
    decisive: false,
    v11: false,
    dense: &[],
    kv_from: &[],
    dense_width: 1024,
};

/// The exact gate's checkpoints: parity's or wide's geometry, decisive routes
/// and head.
///
/// Upstream: `fixture.zig:47  pub fn decisiveOf`.
#[must_use]
pub const fn decisive_of(mut s: Shape<'_>) -> Shape<'_> {
    s.decisive = true;
    s.seed = s.seed.wrapping_add(1);
    s
}

/// The seed of the selftest's prompt ids, which the Metal and CUDA arms both
/// draw with `prompt`.
///
/// Upstream: `fixture.zig:55  pub const prompt_seed`.
pub const PROMPT_SEED: u64 = 0x4b31;

/// Token ids below `vocab` from `r`: the prompt every arm runs over these
/// checkpoints.
///
/// Upstream: `fixture.zig:58  pub fn prompt`.
pub fn prompt(r: &mut Random, out: &mut [u32], vocab: usize) {
    for t in out {
        *t = r.uint_less_than_u32(vocab as u32);
    }
}

/// Why a fixture/repack/digest operation refused.
#[derive(Debug)]
pub enum FixtureError {
    Io(std::io::Error),
    NotRepackable,
    StaleCheckpoint,
    Config(String),
    Checkpoint(String),
}

impl fmt::Display for FixtureError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FixtureError::Io(e) => write!(f, "io: {e}"),
            FixtureError::NotRepackable => f.write_str("NotRepackable"),
            FixtureError::StaleCheckpoint => f.write_str("StaleCheckpoint"),
            FixtureError::Config(s) => write!(f, "config: {s}"),
            FixtureError::Checkpoint(s) => write!(f, "checkpoint: {s}"),
        }
    }
}

impl std::error::Error for FixtureError {}

impl From<std::io::Error> for FixtureError {
    fn from(e: std::io::Error) -> Self {
        FixtureError::Io(e)
    }
}

/// `dir`'s config.json parsed and shape-checked (upstream `Config.read`).
fn config_of(dir: &Path) -> Result<Config, FixtureError> {
    let text = fs::read_to_string(dir.join("config.json"))?;
    let mut why = Why::default();
    let c = config::parse(&text, &mut why)
        .map_err(|e| FixtureError::Config(format!("{}: {}", e, why.text())))?;
    config::check_shapes(&c, &mut why)
        .map_err(|e| FixtureError::Config(format!("{}: {}", e, why.text())))?;
    Ok(c)
}

/// sha256 of `path`'s config.json then model.safetensors; refused unless the
/// loader resolves `path` to that one file.
///
/// Upstream: `fixture.zig:63  pub fn digest`.
///
/// # Errors
/// [`FixtureError::Io`], [`FixtureError::StaleCheckpoint`] or a checkpoint
/// refusal from shard discovery.
pub fn digest(path: &Path) -> Result<[u8; 32], FixtureError> {
    let files = shard_files(path).map_err(|e| FixtureError::Checkpoint(e.to_string()))?;
    let want = path.join("model.safetensors");
    if files.len() != 1 || files[0] != want {
        return Err(FixtureError::StaleCheckpoint);
    }
    let mut h = Sha256::new();
    for name in ["config.json", "model.safetensors"] {
        let bytes = fs::read(path.join(name))?;
        h.update(bytes);
    }
    Ok(h.finalize().into())
}

/// The cross-backend run over these checkpoints (CUDA `kolibri-fixture`,
/// Metal `against`): one prompt, two arms.
///
/// Upstream: `fixture.zig:82  pub const dump`.
pub mod dump {
    use super::{PARITY, Shape, V11, decisive_of};

    pub const TOKENS_N: usize = 640; // past one 576-key ring of 16-row calls, as the selftest
    pub const CHUNK: usize = 16; // B: 16-row calls, then one row at a time from SINGLES
    pub const SINGLES: usize = 592;
    pub const FP4_ROWS: usize = 97; // the NVFP4 round on shared bytes
    pub const FP4_WIDTH: usize = 512;
    pub const FP4_SEED: u64 = 0x4e56;

    #[derive(Clone, Copy, Debug)]
    pub struct Case {
        pub name: &'static str,
        pub shape: Shape<'static>,
        pub exact: bool,
    }

    pub const CASES: [Case; 6] = [
        Case {
            name: "parity",
            shape: PARITY,
            exact: false,
        },
        Case {
            name: "parity-exact",
            shape: decisive_of(PARITY),
            exact: true,
        },
        Case {
            name: "wide",
            shape: super::WIDE,
            exact: false,
        },
        Case {
            name: "wide-exact",
            shape: decisive_of(super::WIDE),
            exact: true,
        },
        Case {
            name: "v11",
            shape: V11,
            exact: false,
        },
        Case {
            name: "v11-exact",
            shape: decisive_of(V11),
            exact: true,
        },
    ];
}

/// A route slot no backend writes: route buffers start filled with it, so a
/// missed copy shows.
///
/// Upstream: `fixture.zig:100  pub const poison`.
pub const POISON: u32 = 0xffff_ffff;

/// The first `[layer][row][top_k + 1]` row not a route: unwritten, bad id,
/// repeat, shared not last; dense: written.
///
/// Upstream: `fixture.zig:103  pub fn badRoute`.
#[must_use]
pub fn bad_route(
    routes: &[u32],
    rows: usize,
    top_k: usize,
    experts: usize,
    dense: &[bool],
) -> Option<BadRoute> {
    let slots = top_k + 1;
    let layers = routes.len() / (rows * slots);
    for l in 0..layers {
        for r in 0..rows {
            if l < dense.len() && dense[l] {
                for &x in &routes[(l * rows + r) * slots..][..slots] {
                    if x != POISON {
                        return Some(BadRoute { layer: l, row: r });
                    }
                }
                continue;
            }
            let p = &routes[(l * rows + r) * slots..][..slots];
            let mut ok = p[top_k] == experts as u32;
            for (i, &e) in p[..top_k].iter().enumerate() {
                if e >= experts as u32 || p[..i].contains(&e) {
                    ok = false;
                }
            }
            if !ok {
                return Some(BadRoute { layer: l, row: r });
            }
        }
    }
    None
}

/// The layer and row `bad_route` refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BadRoute {
    pub layer: usize,
    pub row: usize,
}

/// Each row's argmax (equal logits: the lower id), or the first row holding a
/// NaN or an infinity.
///
/// Upstream: `fixture.zig:121  pub fn argmaxRows`.
pub fn argmax_rows(logits: &[f32], vocab: usize, out: &mut [u32]) -> Option<usize> {
    for (r, t) in out.iter_mut().enumerate() {
        let row = &logits[r * vocab..(r + 1) * vocab];
        for &x in row {
            if !x.is_finite() {
                return Some(r);
            }
        }
        let mut at = 0usize;
        let mut most = row[0];
        for (i, &x) in row.iter().enumerate().skip(1) {
            if x > most {
                most = x;
                at = i;
            }
        }
        *t = at as u32;
    }
    None
}

/// All 384 experts top-6 in one sliding layer: upper expert ids, uneven groups
/// and the real router width.
///
/// Upstream: `fixture.zig:131  pub const wide`.
pub const WIDE: Shape<'static> = Shape {
    full: &[false],
    experts: 384,
    top_k: 6,
    vocab: 1024,
    hidden: 2560,
    heads: 48,
    kv_heads: 4,
    head_dim: 128,
    width: 512,
    window: 513,
    seed: 0x006b_6f6c,
    eos: 1023,
    split: false,
    decisive: false,
    v11: false,
    dense: &[],
    kv_from: &[],
    dense_width: 1024,
};

fn uniform_f32(r: &mut Random) -> f32 {
    // Labelled adaptation of Zig's `Random.float(f32)`: 24-bit uniform.
    ((r.u32() >> 8) as f32) / 16_777_216.0
}

fn normal_f64(r: &mut Random) -> f64 {
    // Labelled adaptation of Zig's ziggurat `floatNorm(f64)`: Box-Muller over
    // the same xoshiro256++ stream (no zero draw, always finite).
    loop {
        let u1 = (((r.next() >> 11) as f64) + 0.5) / (1u64 << 53) as f64;
        let u2 = ((r.next() >> 11) as f64) / (1u64 << 53) as f64;
        let z = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
        if z.is_finite() {
            return z;
        }
    }
}

/// One tensor the generator wrote: its name, dtype spelling, shape and bytes.
#[derive(Clone, Debug)]
pub struct Entry {
    pub name: String,
    pub dtype: &'static str,
    pub shape: Vec<usize>,
    pub bytes: Vec<u8>,
}

struct Gen {
    rng: Random,
    list: Vec<Entry>,
}

impl Gen {
    fn add(&mut self, name: String, dtype: &'static str, shape: &[usize], bytes: Vec<u8>) {
        self.list.push(Entry {
            name,
            dtype,
            shape: shape.to_vec(),
            bytes,
        });
    }

    /// bf16 values mean + spread * N(0, 1), rounded to nearest even.
    fn bf16(&mut self, name: String, shape: &[usize], mean: f32, spread: f32) {
        let mut n: usize = 1;
        for &d in shape {
            n *= d;
        }
        let mut out = Vec::with_capacity(n * 2);
        for _ in 0..n {
            let v = mean + spread * normal_f64(&mut self.rng) as f32;
            out.extend_from_slice(&to_bf16(v).to_le_bytes());
        }
        self.add(name, "BF16", shape, out);
    }

    /// The last bias entry as rank levels: expert e < k at k - e, every other
    /// at -(e - k + 1).
    fn ranks(&mut self, k: usize) {
        let last = self.list.last_mut().expect("bias entry");
        let count = last.bytes.len() / 2;
        for e in 0..count {
            let v: f32 = if e < k {
                (k - e) as f32
            } else {
                -((e - k + 1) as f32)
            };
            last.bytes[2 * e..2 * e + 2].copy_from_slice(&to_bf16(v).to_le_bytes());
        }
    }

    /// The last router and bias entries' expert 1 made expert 0's: equal logits
    /// and keys, ties to the lower id.
    fn tie(&mut self, d: usize) {
        let n = self.list.len();
        let (head, tail) = self.list.split_at_mut(n - 1);
        let router = &mut head[n - 2].bytes;
        let bias = &mut tail[0].bytes;
        let src = router[..2 * d].to_vec();
        router[2 * d..4 * d].copy_from_slice(&src);
        let b = [bias[0], bias[1]];
        bias[2..4].copy_from_slice(&b);
    }

    /// e4m3 codes `[n, k]` (signed zeros, subnormals, normals to 2^1; no NaN)
    /// and fp32 scales unequal block to block.
    fn fp8_proj(&mut self, pre: &str, n: usize, k: usize) {
        let mut w = vec![0u8; n * k];
        for c in &mut w {
            let sign: u8 = if self.rng.boolean() { 0x80 } else { 0 };
            let pick = self.rng.uint_less_than_u8(32);
            // 1 in 32 subnormal or zero; else 2^-4 .. 2^1
            let e: u8 = if pick == 0 { 0 } else { 3 + pick % 6 };
            *c = sign | (e << 3) | self.rng.uint_less_than_u8(8);
        }
        let nb = fp8::blocks(n);
        let kb = fp8::blocks(k);
        let mut s = Vec::with_capacity(nb * kb * 4);
        let base = 0.5 / (k as f32).sqrt();
        for _ in 0..nb * kb {
            let v = base * (0.5 + uniform_f32(&mut self.rng));
            s.extend_from_slice(&v.to_le_bytes());
        }
        self.add(format!("{pre}.weight"), "F8_E4M3", &[n, k], w);
        self.add(format!("{pre}.weight_scale_inv"), "F32", &[nb, kb], s);
    }
}

/// x rounded to bf16, nearest even.
///
/// Upstream: `fixture.zig:188  pub fn toBf16`.
#[must_use]
pub fn to_bf16(x: f32) -> u16 {
    let b = x.to_bits();
    (b.wrapping_add(0x7fff).wrapping_add((b >> 16) & 1) >> 16) as u16
}

/// The layer numbers of `s`'s dense layers, or of its indexed layers with
/// their own cache, comma-separated.
///
/// Upstream: `fixture.zig:194  fn layerList`.
#[derive(Clone, Copy)]
enum Which {
    Dense,
    Owner,
}

fn layer_list(s: Shape<'_>, which: Which) -> String {
    let mut items = Vec::new();
    for (i, &f) in s.full.iter().enumerate() {
        let take = match which {
            Which::Dense => is_dense(s, i),
            Which::Owner => f && source(s, i).is_none(),
        };
        if take {
            items.push(i.to_string());
        }
    }
    items.join(", ")
}

/// config.json for `s`, the released one's keys and quantization block.
///
/// Upstream: `fixture.zig:203  pub fn configText`.
#[must_use]
pub fn config_text(s: Shape<'_>) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "{{\"model_type\": \"{}\", \"hidden_size\": {}, \"num_hidden_layers\": {}, ",
        if s.v11 { "kolibri1_1" } else { "kolibri1" },
        s.hidden,
        s.full.len()
    ));
    out.push_str(&format!(
        "\"num_attention_heads\": {}, \"num_key_value_heads\": {}, \"head_dim\": {}, ",
        s.heads, s.kv_heads, s.head_dim
    ));
    out.push_str(&format!(
        "\"rms_norm_eps\": 1e-06, \"vocab_size\": {}, \"rope_theta\": 10000.0, \"num_experts\": {}, ",
        s.vocab, s.experts
    ));
    out.push_str(&format!(
        "\"num_experts_per_tok\": {}, \"moe_intermediate_size\": {}, ",
        s.top_k, s.width
    ));
    out.push_str(&format!(
        "\"shared_expert_intermediate_size\": {}, \"norm_topk_prob\": false, ",
        s.width
    ));
    out.push_str(&format!(
        "\"sliding_window\": {}, \"eos_token_id\": {}, \"layer_types\": [",
        s.window, s.eos
    ));
    let full_kind = if s.v11 {
        "indexed_attention"
    } else {
        "full_attention"
    };
    for (i, &f) in s.full.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str(&format!(
            "\"{}\"",
            if f { full_kind } else { "sliding_attention" }
        ));
    }
    out.push(']');
    if s.v11 {
        // the released 1.1's index fields; index_layers: the indexed layers
        // that keep their own cache
        out.push_str(&format!(
            ", \"mlp_only_intermediate_size\": {}, \"mlp_only_layers\": [",
            s.dense_width
        ));
        out.push_str(&layer_list(s, Which::Dense));
        out.push_str("], \"kv_source_layers\": [");
        for i in 0..s.full.len() {
            if i > 0 {
                out.push_str(", ");
            }
            out.push_str(&format!("{}", source(s, i).map_or(i, usize::from)));
        }
        out.push_str("], \"index_layers\": [");
        out.push_str(&layer_list(s, Which::Owner));
        out.push_str(&format!(
            "], \"index_topk\": 2048, \"index_pool_size\": 16384, \"index_compression\": 16, \"index_num_heads\": {}, ",
            s.heads / s.kv_heads
        ));
        out.push_str(
            "\"index_num_local_tokens\": 128, \"index_num_sink_tokens\": 8, \"kv_cache_qat\": true",
        );
    }
    out.push_str(
        ", \"quantization_config\":{\"quant_method\": \"fp8\", \"activation_scheme\": \"dynamic\", ",
    );
    out.push_str("\"weight_block_size\": [128, 128]}}\n");
    out
}

/// Every tensor `names.rs` maps, seeded: embed, then each layer, then the final
/// norm and the head.
///
/// Upstream: `fixture.zig:231  pub fn entries`.
#[must_use]
pub fn entries(s: Shape<'_>) -> Vec<Entry> {
    let mut g = Gen {
        rng: Random::new(s.seed),
        list: Vec::new(),
    };
    let d = s.hidden;
    let qd = s.heads * s.head_dim;
    let kvd = s.kv_heads * s.head_dim;
    g.bf16(
        "model.embed_tokens.weight".to_string(),
        &[s.vocab, d],
        0.0,
        1.0,
    );
    for i in 0..s.full.len() {
        let p = format!("model.layers.{i}.");
        for n in [
            "input_layernorm",
            "post_attn_norm",
            "post_attention_layernorm",
            "post_ffn_norm",
        ] {
            g.bf16(format!("{p}{n}.weight"), &[d], 1.0, 0.1);
        }
        let own = source(s, i).is_none(); // a reader has no k, v or k_norm
        g.bf16(
            format!("{p}self_attn.q_norm.weight"),
            &[s.head_dim],
            1.0,
            0.1,
        );
        if own {
            g.bf16(
                format!("{p}self_attn.k_norm.weight"),
                &[s.head_dim],
                1.0,
                0.1,
            );
        }
        for (name, rows, cols, on) in [
            ("q", qd, d, true),
            ("k", kvd, d, own),
            ("v", kvd, d, own),
            ("o", d, qd, true),
        ] {
            if !on {
                continue;
            }
            let pre = format!("{p}self_attn.{name}_proj");
            if s.v11 {
                // 1.1: bf16 rows, no scales
                g.bf16(
                    format!("{pre}.weight"),
                    &[rows, cols],
                    0.0,
                    1.0 / (cols as f32).sqrt(),
                );
            } else {
                g.fp8_proj(&pre, rows, cols);
            }
        }
        if is_dense(s, i) {
            for n in ["gate", "up"] {
                g.fp8_proj(&format!("{p}mlp.{n}_proj"), s.dense_width, d);
            }
            g.fp8_proj(&format!("{p}mlp.down_proj"), d, s.dense_width);
            continue;
        }
        let spread: f32 = (if s.decisive { 0.01f32 } else { 1.0 }) / (d as f32).sqrt();
        g.bf16(format!("{p}mlp.gate.weight"), &[s.experts, d], 0.0, spread);
        g.bf16(format!("{p}moe.router.expert_bias"), &[s.experts], 0.0, 0.1);
        if s.decisive {
            // experts 0..k-1 take bias k..1, the rest -1, -2, ...: every key
            // gap about 1
            g.ranks(s.top_k);
        }
        // experts 0 and 1 tie exactly in every row: the lower-id rule decides
        g.tie(d);
        for j in 0..=s.experts {
            let e = if j < s.experts {
                format!("{p}mlp.experts.{j}")
            } else {
                format!("{p}mlp.shared_experts")
            };
            g.fp8_proj(&format!("{e}.gate_proj"), s.width, d);
            g.fp8_proj(&format!("{e}.up_proj"), s.width, d);
            g.fp8_proj(&format!("{e}.down_proj"), d, s.width);
        }
    }
    g.bf16("model.norm.weight".to_string(), &[d], 1.0, 0.1);
    if s.decisive {
        // the embedding: a row predicts its own token
        let bytes = g.list[0].bytes.clone();
        g.add("lm_head.weight".to_string(), "BF16", &[s.vocab, d], bytes);
    } else {
        g.bf16(
            "lm_head.weight".to_string(),
            &[s.vocab, d],
            0.0,
            1.0 / (d as f32).sqrt(),
        );
    }
    g.list
}

fn core_entries(entries: &[Entry]) -> Vec<CoreEntry<'_>> {
    entries
        .iter()
        .map(|e| CoreEntry {
            name: &e.name,
            dtype: e.dtype,
            shape: &e.shape,
            bytes: &e.bytes,
        })
        .collect()
}

/// Safetensors image for `entries` through the core writer.
///
/// Upstream: `core.checkpoint_fixture.image`.
#[must_use]
pub fn image(entries: &[Entry]) -> Vec<u8> {
    tensorfold_core::checkpoint_fixture::image(&core_entries(entries))
}

/// 16-byte-aligned safetensors image for `entries`.
///
/// Upstream: `core.checkpoint_fixture.aligned`.
#[must_use]
pub fn aligned(entries: &[Entry]) -> Vec<u8> {
    core_aligned(&core_entries(entries))
}

/// `dir`/config.json and `dir`/model.safetensors for `s`; the same seed writes
/// the same bytes on every box.
///
/// Upstream: `fixture.zig:275  pub fn write`.
///
/// # Errors
/// [`FixtureError::Io`] or [`FixtureError::Config`] when a helper refuses.
pub fn write(dir: &Path, s: Shape<'_>) -> Result<(), FixtureError> {
    fs::write(dir.join("config.json"), config_text(s))?;
    let all = entries(s);
    if !s.split {
        fs::write(dir.join("model.safetensors"), aligned(&all))?;
        return Ok(());
    }
    let mut cut: usize = 0;
    while cut < all.len() && all[cut].name != "model.layers.1.mlp.experts.0.up_proj.weight" {
        cut += 1;
    }
    if cut == all.len() {
        return Err(FixtureError::Config(
            "split checkpoint has no layer 1 expert 0 up_proj".to_string(),
        ));
    }
    let names = [
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    ];
    fs::write(dir.join(names[0]), aligned(&all[..cut]))?;
    fs::write(dir.join(names[1]), aligned(&all[cut..]))?;
    let mut index = String::from("{\"weight_map\": {");
    for (i, e) in all.iter().enumerate() {
        if i > 0 {
            index.push_str(", ");
        }
        index.push_str(&format!(
            "\"{}\": \"{}\"",
            e.name,
            names[usize::from(i >= cut)]
        ));
    }
    index.push_str("}}\n");
    fs::write(dir.join("model.safetensors.index.json"), index)?;
    Ok(())
}

/// A tensor `repack` copied: its released name, its name in the one-layer
/// file, its byte count and sha256.
///
/// Upstream: `fixture.zig:295  pub const Copied`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Copied {
    pub from: String,
    pub to: String,
    pub len: usize,
    pub sha: [u8; 32],
}

/// `src`'s layer `layer` and first `vocab` embedding and head rows as a
/// one-layer checkpoint in `out`, every tensor.
///
/// Upstream: `fixture.zig:298  pub fn repack`.
///
/// # Errors
/// [`FixtureError::NotRepackable`] for 1.1 or out-of-range geometry,
/// [`FixtureError::Io`] / [`FixtureError::Checkpoint`] / [`FixtureError::Config`].
pub fn repack(
    src: &Path,
    label: &str,
    layer: usize,
    vocab: usize,
    out: &Path,
) -> Result<Vec<Copied>, FixtureError> {
    let c = config_of(src)?;
    if c.v11
        || layer >= c.layers
        || vocab > c.vocab
        || c.shared_width != c.moe_width
        || c.rope_theta != 10000.0
        || c.eps != 1e-6
    {
        return Err(FixtureError::NotRepackable);
    }
    let pre = format!("model.layers.{layer}.");
    // [vocab, hidden]: the first `vocab` rows kept
    let rowed = ["model.embed_tokens.", "lm_head."];
    let ck = Checkpoint::open(src).map_err(|e| FixtureError::Checkpoint(e.to_string()))?;
    let mut list: Vec<Entry> = Vec::new();
    let mut copied: Vec<Copied> = Vec::new();
    for (name, _) in ck.entries() {
        let is_layer = name.starts_with(&pre);
        let is_row = rowed.iter().any(|r| name.starts_with(r));
        if !(is_layer || is_row || name.starts_with("model.norm.")) {
            continue;
        }
        let t = ck
            .stored(name)
            .ok_or_else(|| FixtureError::Checkpoint(format!("missing tensor {name}")))?;
        let mut shape = t.shape.to_vec();
        let mut bytes = t.data.to_vec();
        if is_row {
            shape[0] = vocab;
            bytes.truncate(bytes.len() / t.shape[0] * vocab);
        }
        let to = if let Some(rest) = name.strip_prefix(&pre) {
            format!("model.layers.0.{rest}")
        } else {
            name.to_string()
        };
        let dtype: &'static str = match t.dtype {
            DType::BF16 => "BF16",
            DType::F32 => "F32",
            DType::F8E4M3 => "F8_E4M3",
            _ => return Err(FixtureError::NotRepackable),
        };
        let len = bytes.len();
        let mut h = Sha256::new();
        h.update(&bytes);
        let sha: [u8; 32] = h.finalize().into();
        list.push(Entry {
            name: to.clone(),
            dtype,
            shape,
            bytes,
        });
        copied.push(Copied {
            from: name.to_string(),
            to,
            len,
            sha,
        });
    }
    let s = Shape {
        full: &[c.full[layer]],
        experts: c.experts,
        top_k: c.top_k,
        vocab,
        hidden: c.hidden,
        heads: c.heads,
        kv_heads: c.kv_heads,
        head_dim: c.head_dim,
        width: c.moe_width,
        window: c.window,
        seed: Shape::default().seed,
        eos: vocab as u32 - 1,
        split: false,
        decisive: false,
        v11: false,
        dense: &[],
        kv_from: &[],
        dense_width: Shape::default().dense_width,
    };
    let text = config_text(s);
    fs::write(
        out.join("config.json"),
        format!("{{\"repacked_from\": \"{label}\", {}", &text[1..]),
    )?;
    fs::write(out.join("model.safetensors"), aligned(&list))?;
    Ok(copied)
}

#[cfg(test)]
pub(crate) struct TempDir(std::path::PathBuf);

#[cfg(test)]
impl TempDir {
    pub(crate) fn new() -> TempDir {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "tensorfold-kolibri1-fixture-{}-{n}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("temp dir");
        TempDir(path)
    }

    pub(crate) fn path(&self) -> &Path {
        &self.0
    }
}

#[cfg(test)]
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::names;

    fn shard_of(ck: &Checkpoint, data: &[u8]) -> usize {
        let base = data.as_ptr() as usize;
        for (i, (_, file)) in ck.files().enumerate() {
            let start = file.as_ptr() as usize;
            if base >= start && base < start + file.len() {
                return i;
            }
        }
        ck.shard_paths().count()
    }

    /// Upstream: `fixture.zig:336  test "Kolibri fixture: its config parses with the released geometry, every tensor maps, none is left over"`.
    #[test]
    fn kolibri_fixture_its_config_parses_with_the_released_geometry_every_tensor_maps_none_is_left_over()
     {
        let tmp = TempDir::new();
        let small = Shape {
            full: &[false, true],
            experts: 3,
            top_k: 2,
            vocab: 64,
            hidden: 256,
            heads: 4,
            kv_heads: 1,
            width: 128,
            eos: 63,
            ..Shape::default()
        };
        write(tmp.path(), small).expect("write small");
        let mut why = Why::default();
        let text = config_text(PARITY);
        let c = config::parse(&text, &mut why).expect("parse parity");
        config::check_shapes(&c, &mut why).expect("shapes parity");
        assert_eq!(c.qkv_dim(), 7168);
        assert!(!c.full[1] && c.full[2] && c.window == 513 && c.top_k == 6);
        let sc = config_of(tmp.path()).expect("read small config");
        let ck = Checkpoint::open(tmp.path()).expect("open small");
        let m = names::map(&ck, &sc).expect("map small");
        assert_eq!(m.layers[1].experts.len(), 4);
    }

    /// Upstream: `fixture.zig:362  test "Kolibri fixture: the same seed gives the same bytes, another seed others"`.
    #[test]
    fn kolibri_fixture_the_same_seed_gives_the_same_bytes_another_seed_others() {
        let s = Shape {
            full: &[false],
            experts: 2,
            top_k: 1,
            vocab: 8,
            hidden: 128,
            heads: 4,
            kv_heads: 1,
            width: 128,
            ..Shape::default()
        };
        let other = Shape {
            seed: s.seed + 1,
            ..s
        };
        let one = image(&entries(s));
        assert_eq!(one, image(&entries(s)));
        assert_ne!(one, image(&entries(other)));
    }

    /// Upstream: `fixture.zig:374  test "Kolibri fixture: the split checkpoint puts layer 1's expert 0 gate and up in different shards"`.
    #[test]
    fn kolibri_fixture_the_split_checkpoint_puts_layer_1_expert_0_gate_and_up_in_different_shards()
    {
        let tmp = TempDir::new();
        write(tmp.path(), SPLIT).expect("write split");
        let c = config_of(tmp.path()).expect("read split config");
        let ck = Checkpoint::open(tmp.path()).expect("open split");
        assert_eq!(ck.shard_paths().count(), 2);
        let m = names::map(&ck, &c).expect("map split");
        let e = &m.layers[1].experts[0];
        assert_ne!(shard_of(&ck, e.gate.w.data), shard_of(&ck, e.up.w.data));
        assert_eq!(
            shard_of(&ck, m.layers[0].experts[0].gate.w.data),
            shard_of(&ck, m.layers[0].experts[0].down.w.data)
        );
    }

    /// Upstream: `fixture.zig:402  test "Kolibri fixture: a dump's routes and logits are refused at the first unwritten, invalid or non-finite row"`.
    #[test]
    fn kolibri_fixture_a_dumps_routes_and_logits_are_refused_at_the_first_unwritten_invalid_or_non_finite_row()
     {
        // two layers x two rows of top-2 + shared (id 4): every refusal names its row
        let r = [0u32, 1, 4, 2, 3, 4, 1, 0, 4, 3, 2, 4];
        assert_eq!(bad_route(&r, 2, 2, 4, &[]), None);
        let mut dense = r;
        for x in &mut dense[..6] {
            *x = POISON;
        }
        assert_eq!(bad_route(&dense, 2, 2, 4, &[true, false]), None);
        assert_eq!(
            bad_route(&r, 2, 2, 4, &[true, false]).map(|w| w.layer),
            Some(0)
        );
        for &(at, v, layer, row) in &[
            (4usize, POISON, 0usize, 1usize), // unwritten
            (7, 1, 1, 0),                     // a repeat
            (9, 4, 1, 1),                     // the shared id in a routed slot
            (11, 3, 1, 1),                    // no shared slot last
        ] {
            let mut bad = r;
            bad[at] = v;
            let got = bad_route(&bad, 2, 2, 4, &[]).expect("bad route");
            assert_eq!(got.layer, layer);
            assert_eq!(got.row, row);
        }
        let mut lg = [1.0f32, 3.0, 3.0, 0.0, 2.0, 1.0];
        let mut t = [0u32; 2];
        assert_eq!(argmax_rows(&lg, 3, &mut t), None);
        assert_eq!(t, [1, 1]); // equal logits: the lower id
        lg[4] = f32::NAN;
        assert_eq!(argmax_rows(&lg, 3, &mut t), Some(1));
    }

    /// Upstream: `fixture.zig:430  test "Kolibri fixture: a repack keeps one layer's bytes and the first embedding and head rows, renamed to layer 0"`.
    #[test]
    fn kolibri_fixture_a_repack_keeps_one_layers_bytes_and_the_first_embedding_and_head_rows_renamed_to_layer_0()
     {
        let src = TempDir::new();
        let dst = TempDir::new();
        let small = Shape {
            full: &[false, true],
            experts: 3,
            top_k: 2,
            vocab: 64,
            hidden: 256,
            heads: 4,
            kv_heads: 1,
            width: 128,
            eos: 63,
            ..Shape::default()
        };
        write(src.path(), small).expect("write src");
        let got = repack(src.path(), "test", 1, 16, dst.path()).expect("repack");
        let c = config_of(dst.path()).expect("read repacked config");
        assert!(c.layers == 1 && c.full[0] && c.vocab == 16 && c.experts == 3);
        let in_ck = Checkpoint::open(src.path()).expect("open src");
        let ck = Checkpoint::open(dst.path()).expect("open dst");
        assert_eq!(got.len(), ck.entries().count());
        let mut layer: usize = 0;
        for g in &got {
            let old = in_ck.get(&g.from).expect("source tensor").data;
            let rows = g.from == "model.embed_tokens.weight" || g.from == "lm_head.weight";
            let want = if rows { &old[..16 * 256 * 2] } else { old };
            assert_eq!(want, ck.get(&g.to).expect("repacked tensor").data);
            if g.from.starts_with("model.layers.1.") {
                layer += 1;
            } else {
                assert!(!g.from.starts_with("model.layers."));
            }
        }
        // every layer-1 tensor, plus the embedding, the final norm and the head
        assert_eq!(got.len() - 3, layer);
    }

    /// Upstream: `fixture.zig:463  test "Kolibri fixture: a 1.1 checkpoint parses as kolibri1_1 and maps whole: a dense layer, bf16 attention, a reader"`.
    #[test]
    fn kolibri_fixture_a_11_checkpoint_parses_as_kolibri1_1_and_maps_whole_a_dense_layer_bf16_attention_a_reader()
     {
        let tmp = TempDir::new();
        let small = Shape {
            experts: 3,
            top_k: 2,
            vocab: 64,
            hidden: 256,
            heads: 4,
            kv_heads: 1,
            width: 128,
            dense_width: 128,
            eos: 63,
            ..V11
        };
        write(tmp.path(), small).expect("write v11");
        let c = config_of(tmp.path()).expect("read v11 config");
        assert!(
            c.v11
                && c.dense[0]
                && !c.dense[1]
                && c.kv_from[3] == Some(1)
                && c.full[2]
                && c.max_context == 16384
        );
        let ck = Checkpoint::open(tmp.path()).expect("open v11");
        let m = names::map(&ck, &c).expect("map v11");
        assert!(m.layers[0].router.is_none());
        assert!(m.layers[3].k.is_none());
        assert!(m.layers[1].q.s.is_none());
    }
}
