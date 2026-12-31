//! dots.mocr's CUDA recipe host slice: the dense-decoder geometry of an admitted
//! config, its text weight bytes, the refusal wording, the own prompts fixture and
//! Transformers' float32 rotary table.
//!
//! Port of the host-testable parts of
//! `zig/src/families/dots_mocr/cuda_recipe.zig` (111 lines) and `cuda.zig`'s
//! geometry/bytes/own-prompts walks (94 lines). The recipe's dense-engine hooks
//! (`embed`, `layer`, `final`, `head`), CUDA uploads and device launches stay
//! device gaps.

use std::path::Path;

use serde_json::Value;

use crate::config::{Config, DotsError};
use crate::weights::{self, WeightError};

pub const NAME: &str = "dots.mocr";
pub const MODEL_TYPE: &str = "dots_ocr";
pub const FORMATS: &[&str] = &["bf16"];
pub const DEFAULT_CONTEXT: i64 = 32768;
/// Replies carry no reasoning block: the text is content.
pub const REASONING: bool = false;
/// The dense recipe keeps no prompts of its own (`native.keeps_no_prompts`).
pub const KEEPS_NO_PROMPTS: bool = true;

/// The text decoder's `dense.Geometry` of an admitted config.
///
/// Upstream: `cuda_recipe.zig:24  pub fn geometryOf`.
/// Labelled adaptation: `inv_freq` is owned rather than a borrowed device table,
/// and the dense engine's `attentionShape` launch selection is a device concern
/// and not reproduced here.
#[derive(Clone, Debug, PartialEq)]
pub struct Geometry {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub vocab: usize,
    pub eps: f32,
    pub context: usize,
    pub acc: usize,
    pub wide: usize,
    pub mid: usize,
    pub theta: Option<f64>,
    pub inv_freq: Option<[f32; 64]>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecipeError {
    Config(DotsError),
    Weight(WeightError),
    Io,
    BadPrompts,
}

impl std::fmt::Display for RecipeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RecipeError::Config(e) => e.fmt(f),
            RecipeError::Weight(e) => e.fmt(f),
            RecipeError::Io => f.write_str("Io"),
            RecipeError::BadPrompts => f.write_str("BadPrompts"),
        }
    }
}

impl std::error::Error for RecipeError {}

impl From<DotsError> for RecipeError {
    fn from(e: DotsError) -> RecipeError {
        RecipeError::Config(e)
    }
}

impl From<WeightError> for RecipeError {
    fn from(e: WeightError) -> RecipeError {
        RecipeError::Weight(e)
    }
}

/// Transformers' own float32 inv_freq for theta 1e6 at head dim 128
/// (`fixtures/rope_inv_freq.txt`): Torch's CPU pow, bit for bit.
pub const HF_INV_FREQ_BITS: [u32; 64] =
    parse_inv_freq(include_str!("../fixtures/rope_inv_freq.txt"));

const fn parse_inv_freq(text: &str) -> [u32; 64] {
    let bytes = text.as_bytes();
    let mut out = [0u32; 64];
    let mut at = 0usize;
    let mut i = 0usize;
    while at < bytes.len() && i < 64 {
        while at < bytes.len()
            && (bytes[at] == b' ' || bytes[at] == b'\n' || bytes[at] == b',' || bytes[at] == b'\r')
        {
            at += 1;
        }
        if at + 2 > bytes.len()
            || bytes[at] != b'0'
            || (bytes[at + 1] != b'x' && bytes[at + 1] != b'X')
        {
            break;
        }
        at += 2;
        let mut v = 0u32;
        while at < bytes.len() {
            let d = match bytes[at] {
                b'0'..=b'9' => (bytes[at] - b'0') as u32,
                b'a'..=b'f' => (bytes[at] - b'a' + 10) as u32,
                b'A'..=b'F' => (bytes[at] - b'A' + 10) as u32,
                _ => break,
            };
            v = (v << 4) | d;
            at += 1;
        }
        out[i] = v;
        i += 1;
    }
    assert!(i == 64);
    out
}

/// The checkpoint's rotary frequencies as float32 values.
#[must_use]
pub fn hf_inv_freq() -> [f32; 64] {
    let mut out = [0f32; 64];
    for (o, b) in out.iter_mut().zip(HF_INV_FREQ_BITS) {
        *o = f32::from_bits(b);
    }
    out
}

/// The engine's geometry of an admitted dots.mocr config.
///
/// Upstream: `cuda_recipe.zig:24  pub fn geometryOf`.
#[must_use]
pub fn geometry_of(c: &Config) -> Geometry {
    let h = c.hidden as usize;
    let head_dim = c.head_dim() as usize;
    Geometry {
        hidden: h,
        layers: c.layers as usize,
        heads: c.heads as usize,
        kv_heads: c.kv_heads as usize,
        head_dim,
        vocab: c.vocab as usize,
        eps: c.eps,
        context: c.context as usize,
        acc: h + 2 * c.kv_width() as usize,
        wide: 2 * c.intermediate as usize,
        mid: c.intermediate as usize,
        theta: Some(c.theta),
        inv_freq: if c.theta == 1e6 && head_dim == 128 {
            Some(hf_inv_freq())
        } else {
            None
        },
    }
}

fn read_limited(dir: &Path, name: &str) -> Result<String, RecipeError> {
    let meta = std::fs::metadata(dir.join(name)).map_err(|_| RecipeError::Io)?;
    if meta.len() > 1 << 20 {
        return Err(RecipeError::Io);
    }
    std::fs::read_to_string(dir.join(name)).map_err(|_| RecipeError::Io)
}

fn read_config(dir: &Path) -> Result<Config, RecipeError> {
    let config = read_limited(dir, "config.json")?;
    let generation = read_limited(dir, "generation_config.json")?;
    Ok(Config::parse(&config, &generation)?)
}

/// config.json and generation_config.json admitted as dots.mocr's, before any
/// tensor is read.
///
/// Upstream: `cuda_recipe.zig:34  pub fn geometry`.
///
/// # Errors
/// [`RecipeError::Io`] when a config file is missing or unreadable, or the
/// config admission refusal.
pub fn geometry(dir: &Path) -> Result<Geometry, RecipeError> {
    Ok(geometry_of(&read_config(dir)?))
}

/// The text decoder's bytes on the device, once every shard's header is checked.
///
/// Upstream: `cuda_recipe.zig:38  pub fn weightBytes`.
///
/// # Errors
/// Config, index/header inspection or I/O refusals.
pub fn weight_bytes(dir: &Path) -> Result<u64, RecipeError> {
    let c = read_config(dir)?;
    let _ = weights::inspect(dir, &c)?;
    Ok(text_bytes(&c))
}

/// The text tensors' bytes as stored, the tower left out.
///
/// Upstream: `cuda_weights.zig:46  pub fn textBytes`.
#[must_use]
pub fn text_bytes(c: &Config) -> u64 {
    let mut total = 0u64;
    for s in weights::inventory(c) {
        if s.name.starts_with("model.") || s.name.starts_with("lm_head.") {
            total += s.bytes() as u64;
        }
    }
    total
}

/// The words for the recipe's config and tensor refusals, when there are any.
///
/// Upstream: `cuda_recipe.zig:83  pub fn explain`.
#[must_use]
pub fn explain(err: &RecipeError) -> Option<&'static str> {
    match err {
        RecipeError::Config(
            DotsError::UnsupportedDotsConfig | DotsError::BadDotsConfig | DotsError::BadEos,
        ) => Some(
            "this checkpoint's config is not dots.mocr's (DotsOCRForCausalLM, Qwen2 1.5B text decoder in BF16), the one this engine serves",
        ),
        RecipeError::Weight(
            WeightError::DotsDType
            | WeightError::DotsShape
            | WeightError::DotsExtent
            | WeightError::DotsMissingTensor
            | WeightError::DotsTensorCount
            | WeightError::DotsIndexMismatch,
        ) => Some(
            "this dots.mocr checkpoint's tensors are not the released BF16 ones: download it again",
        ),
        _ => None,
    }
}

/// Three chat-templated prompts of our own (`fixtures/own-prompts.json`): the
/// GB10 runner's `dots-text` pin their replies.
///
/// Upstream: `cuda.zig:17  OwnPrompts`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OwnPrompts {
    pub short: Vec<u32>,
    pub page: Vec<u32>,
    pub chunks: Vec<u32>,
}

fn ids(v: &Value) -> Result<Vec<u32>, RecipeError> {
    let arr = v.as_array().ok_or(RecipeError::BadPrompts)?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let n = item.as_u64().ok_or(RecipeError::BadPrompts)?;
        out.push(u32::try_from(n).map_err(|_| RecipeError::BadPrompts)?);
    }
    Ok(out)
}

/// Parse the embedded own-prompts fixture.
///
/// Upstream: `cuda.zig:23  pub fn ownPrompts`.
///
/// # Errors
/// [`RecipeError::BadPrompts`] when the fixture is malformed.
pub fn own_prompts() -> Result<OwnPrompts, RecipeError> {
    let doc: Value = serde_json::from_str(include_str!("../fixtures/own-prompts.json"))
        .map_err(|_| RecipeError::BadPrompts)?;
    let o = doc.as_object().ok_or(RecipeError::BadPrompts)?;
    Ok(OwnPrompts {
        short: ids(o.get("short").ok_or(RecipeError::BadPrompts)?)?,
        page: ids(o.get("page").ok_or(RecipeError::BadPrompts)?)?,
        chunks: ids(o.get("chunks").ok_or(RecipeError::BadPrompts)?)?,
    })
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;

    use super::*;
    use crate::config::{GENERATION, SAMPLE};
    use crate::cuda_tower;

    fn config() -> Config {
        Config::parse(SAMPLE, GENERATION).unwrap()
    }

    struct TempDir {
        path: PathBuf,
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    impl TempDir {
        fn new() -> TempDir {
            use std::sync::atomic::{AtomicU64, Ordering};
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let path = std::env::temp_dir().join(format!(
                "tf-dots-recipe-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            TempDir { path }
        }
    }

    /// Mirrors `cuda_recipe.zig:101  test "dots' rotary frequencies are Transformers' own: the correctly rounded pow differs at entry 37 only"`.
    #[test]
    fn dots_rotary_frequencies_are_transformers_own_pow_differs_at_entry_37_only() {
        let mut mine = [0f32; 64];
        tensorfold_core::rope_freq::inverse_frequencies(1e6, 128, &mut mine);
        let hf = hf_inv_freq();
        for (i, (&want, &own)) in hf.iter().zip(mine.iter()).enumerate() {
            let one_ulp = want.to_bits().wrapping_sub(own.to_bits()) <= 1
                || own.to_bits().wrapping_sub(want.to_bits()) <= 1;
            if i == 37 {
                assert_ne!(want.to_bits(), own.to_bits());
                assert!(one_ulp);
            } else {
                assert_eq!(want.to_bits(), own.to_bits(), "entry {i}");
            }
        }
    }

    /// Mirrors `cuda.zig:33  test "dots geometry from the released config: 12 query heads over 2 KV heads of 128, two query heads a pattn block"`.
    /// Labelled adaptation: the dense engine's `attentionShape` launch selection is device-side and not asserted.
    #[test]
    fn dots_geometry_from_the_released_config() {
        let c = config();
        let g = geometry_of(&c);
        assert_eq!(1536, g.hidden);
        assert_eq!(28, g.layers);
        assert_eq!(12, g.heads);
        assert_eq!(2, g.kv_heads);
        assert_eq!(128, g.head_dim);
        assert_eq!(151_936, g.vocab);
        assert_eq!(1e-6, g.eps);
        assert_eq!(131_072, g.context);
        assert_eq!(2048, g.acc);
        assert_eq!(17_920, g.wide);
        assert_eq!(8960, g.mid);
        assert_eq!(Some(1e6), g.theta);
        assert_eq!(Some(64), g.inv_freq.map(|t| t.len()));
        assert_eq!(Some(hf_inv_freq()), g.inv_freq);
    }

    /// Mirrors `cuda.zig:44  test "dots text bytes: embedding, untied head, final norm and 28 layers, the tower left out"`.
    #[test]
    fn dots_text_bytes_embedding_untied_head_final_norm_and_28_layers_tower_left_out() {
        let c = config();
        let h: u64 = 1536;
        let kv: u64 = 256;
        let m: u64 = 8960;
        let layer = 2 * h + (h + 2 * kv) * h + (h + 2 * kv) + h * h + 3 * m * h;
        let want = (2 * 151_936 * h + h + 28 * layer) * 2;
        assert_eq!(3_554_176_000, want);
        assert_eq!(want, text_bytes(&c));
    }

    /// Mirrors `cuda.zig:56  test "dots on CUDA: no reasoning block, its config and tensor refusals worded"`.
    /// Labelled adaptation: the native CUDA hook pointers are device-side and not compiled here;
    /// the host constants and refusal words are pinned.
    #[test]
    #[allow(clippy::assertions_on_constants)]
    fn dots_on_cuda_no_reasoning_block_its_config_and_tensor_refusals_worded() {
        assert!(!REASONING && KEEPS_NO_PROMPTS);
        assert_eq!("dots_ocr", MODEL_TYPE);
        assert_eq!("dots.mocr", NAME);
        for e in [
            RecipeError::Config(DotsError::UnsupportedDotsConfig),
            RecipeError::Config(DotsError::BadDotsConfig),
            RecipeError::Config(DotsError::BadEos),
            RecipeError::Weight(WeightError::DotsShape),
            RecipeError::Weight(WeightError::DotsMissingTensor),
            RecipeError::Weight(WeightError::DotsTensorCount),
            RecipeError::Weight(WeightError::DotsIndexMismatch),
        ] {
            assert!(explain(&e).is_some(), "{e}");
        }
        assert!(explain(&RecipeError::Weight(WeightError::DotsWeightsDoNotFit)).is_none());
    }

    /// Mirrors `cuda.zig:67  test "dots on CUDA reads its geometry from the checkpoint's files and refuses another model's config by name"`.
    /// Labelled adaptation: the absent-shard refusal is `Weight(Io)` (Rust's header-only
    /// `inspect` maps the missing index to `Io`) rather than Zig's `FileNotFound`.
    #[test]
    fn dots_on_cuda_reads_geometry_from_files_and_refuses_another_models_config_by_name() {
        let d = TempDir::new();
        fs::write(d.path.join("generation_config.json"), GENERATION).unwrap();
        fs::write(d.path.join("config.json"), SAMPLE).unwrap();
        assert_eq!(2048, geometry(&d.path).unwrap().acc);
        assert_eq!(
            Err(RecipeError::Weight(WeightError::Io)),
            weight_bytes(&d.path)
        );
        let other = SAMPLE.replace("\"dots_ocr\"", "\"qwen3_5\"");
        assert_ne!(SAMPLE, other);
        fs::write(d.path.join("config.json"), other).unwrap();
        assert_eq!(
            Err(RecipeError::Config(DotsError::UnsupportedDotsConfig)),
            geometry(&d.path)
        );
        assert!(explain(&RecipeError::Config(DotsError::UnsupportedDotsConfig)).is_some());
    }

    /// Mirrors `cuda.zig:81  test "dots own prompts: 18, 578 and 2,537 ids in the vocabulary, each one user turn up to the assistant's mark"`.
    #[test]
    fn dots_own_prompts_lengths_vocabulary_and_turns() {
        let own = own_prompts().unwrap();
        let c = config();
        let vocab = geometry_of(&c).vocab as u32;
        let prompts: [(&[u32], usize); 3] =
            [(&own.short, 18), (&own.page, 578), (&own.chunks, 2537)];
        for (ids, n) in prompts {
            assert_eq!(n, ids.len());
            for &id in ids {
                assert!(id < vocab);
            }
            assert_eq!(151_670, ids[0]);
            assert_eq!(&[151_671, 151_672], &ids[n - 2..]);
            assert!(!ids.contains(&cuda_tower::MARKS.image));
        }
    }
}
