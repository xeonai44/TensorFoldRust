//! A Qwen-VL tower's host planning: its tensor names, shapes, buffer plan and source validation.
//!
//! Port of the host surface of `zig/src/core/qwen_vl/weights.zig` (247
//! lines): `wanted`, `plan`, `bytes`, prefix selection and validation, and
//! `turnPatch`, plus its three inline host tests. Device buffer creation and
//! the mapped upload stay with the unported Metal tower.

use std::collections::BTreeMap;
use std::path::Path;

use tensorfold_safetensors::DType;

use super::config::Config;
use super::shards::{self, Src};

/// Upstream: `weights.zig:8  pub const prefix`.
pub const PREFIX: &str = shards::PREFIX;

/// One expected tensor in the tower's buffer order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorSpec {
    pub name: String,
    pub shape: Vec<usize>,
}

/// Upstream: `weights.zig:10  fn wanted`'s list.
///
/// # Errors
/// [`Error::Overflow`] on a shape or count that does not fit.
pub fn wanted(c: &Config) -> Result<Vec<TensorSpec>, Error> {
    let h = c.hidden as usize;
    let m = c.merged() as usize;
    let mut out = Vec::new();
    out.push(TensorSpec {
        name: "patch_embed.proj.weight".to_string(),
        shape: vec![
            h,
            c.temporal as usize,
            c.patch as usize,
            c.patch as usize,
            3,
        ],
    });
    out.push(TensorSpec {
        name: "patch_embed.proj.bias".to_string(),
        shape: vec![h],
    });
    out.push(TensorSpec {
        name: "pos_embed.weight".to_string(),
        shape: vec![c.positions as usize, h],
    });
    for i in 0..c.depth as usize {
        let fields: [(&str, Vec<usize>); 12] = [
            ("norm1.weight", vec![h]),
            ("norm1.bias", vec![h]),
            ("attn.qkv.weight", vec![3 * h, h]),
            ("attn.qkv.bias", vec![3 * h]),
            ("attn.proj.weight", vec![h, h]),
            ("attn.proj.bias", vec![h]),
            ("norm2.weight", vec![h]),
            ("norm2.bias", vec![h]),
            ("mlp.linear_fc1.weight", vec![c.intermediate as usize, h]),
            ("mlp.linear_fc1.bias", vec![c.intermediate as usize]),
            ("mlp.linear_fc2.weight", vec![h, c.intermediate as usize]),
            ("mlp.linear_fc2.bias", vec![h]),
        ];
        for (field, shape) in fields {
            out.push(TensorSpec {
                name: format!("blocks.{i}.{field}"),
                shape,
            });
        }
    }
    let tail: [(&str, Vec<usize>); 6] = [
        ("merger.norm.weight", vec![h]),
        ("merger.norm.bias", vec![h]),
        ("merger.linear_fc1.weight", vec![m, m]),
        ("merger.linear_fc1.bias", vec![m]),
        ("merger.linear_fc2.weight", vec![c.out_hidden as usize, m]),
        ("merger.linear_fc2.bias", vec![c.out_hidden as usize]),
    ];
    for (field, shape) in tail {
        out.push(TensorSpec {
            name: field.to_string(),
            shape,
        });
    }
    for j in 0..c.taps().len() {
        let fields: [(&str, Vec<usize>); 6] = [
            ("norm.weight", vec![m]),
            ("norm.bias", vec![m]),
            ("linear_fc1.weight", vec![m, m]),
            ("linear_fc1.bias", vec![m]),
            ("linear_fc2.weight", vec![c.out_hidden as usize, m]),
            ("linear_fc2.bias", vec![c.out_hidden as usize]),
        ];
        for (field, shape) in fields {
            out.push(TensorSpec {
                name: format!("deepstack_merger_list.{j}.{field}"),
                shape,
            });
        }
    }
    Ok(out)
}

/// The buffer's bytes: every tensor in bf16, each 256-aligned.
///
/// Upstream: `weights.zig:108  pub const Memory`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Memory {
    pub source: usize,
    pub device: usize,
}

fn count(shape: &[usize]) -> Result<usize, Error> {
    let mut n = 1usize;
    for &d in shape {
        n = n.checked_mul(d).ok_or(Error::Overflow)?;
    }
    Ok(n)
}

/// Upstream: `weights.zig:111  pub fn plan`.
///
/// # Errors
/// [`Error::Overflow`] on a size that does not fit.
pub fn plan(c: &Config) -> Result<Memory, Error> {
    let mut out = Memory::default();
    for want in wanted(c)? {
        let size = 2usize
            .checked_mul(count(&want.shape)?)
            .ok_or(Error::Overflow)?;
        out.source = out.source.checked_add(size).ok_or(Error::Overflow)?;
        let aligned = out.device.checked_add(255).ok_or(Error::Overflow)? / 256 * 256;
        out.device = aligned.checked_add(size).ok_or(Error::Overflow)?;
    }
    Ok(out)
}

/// Upstream: `weights.zig:123  pub fn bytes`.
///
/// # Errors
/// [`Error::Overflow`] on a size that does not fit.
pub fn bytes(c: &Config) -> Result<usize, Error> {
    Ok(plan(c)?.device)
}

#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    Shards(shards::Error),
    Overflow,
    UnexpectedVisionTensors,
    MissingVisionTensor,
    UnexpectedVisionTensor,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Shards(e) => e.fmt(f),
            Error::Overflow => f.write_str("Overflow"),
            Error::UnexpectedVisionTensors => f.write_str("UnexpectedVisionTensors"),
            Error::MissingVisionTensor => f.write_str("MissingVisionTensor"),
            Error::UnexpectedVisionTensor => f.write_str("UnexpectedVisionTensor"),
        }
    }
}

impl std::error::Error for Error {}

impl From<shards::Error> for Error {
    fn from(e: shards::Error) -> Self {
        Error::Shards(e)
    }
}

/// One validated tower tensor: its expected name, source location and whether
/// the patch kernel is MLX's `[O, T, Y, X, C]` layout.
#[derive(Clone, Debug)]
pub struct Placed {
    pub want: String,
    pub src: Src,
    pub torch_patch: bool,
}

/// Validate the found shard map against the tower's required tensor set.
///
/// Upstream: `weights.zig:161  pub fn loadWithPrefixes`'s name/dtype/shape walk.
///
/// # Errors
/// [`Error::UnexpectedVisionTensors`], [`Error::MissingVisionTensor`] or
/// [`Error::UnexpectedVisionTensor`].
pub fn validate_sources(
    c: &Config,
    prefix: &str,
    found: &BTreeMap<String, Src>,
) -> Result<Vec<Placed>, Error> {
    let wants = wanted(c)?;
    if found.len() != wants.len() {
        return Err(Error::UnexpectedVisionTensors);
    }
    let mut out = Vec::with_capacity(wants.len());
    for (i, want) in wants.iter().enumerate() {
        let name = format!("{prefix}{}", want.name);
        let src = found.get(&name).ok_or(Error::MissingVisionTensor)?;
        let torch_patch = i == 0
            && src.e.shape
                == vec![
                    c.hidden as usize,
                    3,
                    c.temporal as usize,
                    c.patch as usize,
                    c.patch as usize,
                ];
        if src.e.dtype != DType::BF16 || !(torch_patch || src.e.shape == want.shape) {
            return Err(Error::UnexpectedVisionTensor);
        }
        out.push(Placed {
            want: want.name.clone(),
            src: src.clone(),
            torch_patch,
        });
    }
    Ok(out)
}

/// Search `prefixes` in order and validate the first that names tower tensors.
///
/// Upstream: `weights.zig:146  pub fn loadWithPrefixes`'s prefix selection.
///
/// # Errors
/// The prefix search's refusal or [`validate_sources`]'s.
pub fn select_prefix(
    c: &Config,
    dir: &Path,
    prefixes: &[&str],
) -> Result<(String, Vec<Placed>), Error> {
    let mut found = None;
    let mut used = PREFIX;
    for (pi, &pfx) in prefixes.iter().enumerate() {
        match shards::headers_for(dir, pfx) {
            Ok(map) => {
                found = Some(map);
                used = pfx;
                break;
            }
            Err(shards::Error::NoVisionTower) => {
                if pi + 1 < prefixes.len() {
                    continue;
                }
                return Err(Error::Shards(shards::Error::NoVisionTower));
            }
            Err(e) => return Err(Error::Shards(e)),
        }
    }
    let found = found.ok_or(Error::Shards(shards::Error::NoVisionTower))?;
    let placed = validate_sources(c, used, &found)?;
    Ok((used.to_string(), placed))
}

/// `[O, T, Y, X, C]` (MLX's Conv3d) to `[O, C, T, Y, X]`, each output channel's row in place.
///
/// Upstream: `weights.zig:229  fn turnPatch`.
///
/// # Errors
/// [`Error::UnexpectedVisionTensor`] when the buffer is shorter than the tower's patch weights.
pub fn turn_patch(bits: &mut [u16], c: &Config) -> Result<(), Error> {
    let width = c.patch_width() as usize;
    let hidden = c.hidden as usize;
    if bits.len() < hidden * width {
        return Err(Error::UnexpectedVisionTensor);
    }
    let plane = c.patch as usize * c.patch as usize;
    let temporal = c.temporal as usize;
    for o in 0..hidden {
        let dst = &mut bits[o * width..][..width];
        let row = dst.to_vec();
        for ch in 0..3 {
            for t in 0..temporal {
                for yx in 0..plane {
                    dst[(ch * temporal + t) * plane + yx] = row[(t * plane + yx) * 3 + ch];
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen_vl::config::{SAMPLE_CONFIG, SAMPLE_PREPROCESSOR, SAMPLE_PROCESSOR};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT: AtomicUsize = AtomicUsize::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new() -> Self {
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("tf-qwen-vl-weights-{}-{n}", std::process::id()));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).expect("temp dir");
            TempDir(path)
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

    fn plain() -> Config {
        Config::parse(
            SAMPLE_CONFIG,
            Some(SAMPLE_PREPROCESSOR),
            Some(SAMPLE_PROCESSOR),
        )
        .expect("parse")
        .expect("vision config")
    }

    /// Mirrors `weights.zig:190  test "the buffer holds the 27B tower's 333 tensors in bf16"`.
    #[test]
    fn the_buffer_holds_the_27b_towers_333_tensors_in_bf16() {
        let c = plain();
        let wants = wanted(&c).expect("wanted");
        assert_eq!(wants.len(), 333);
        let n = bytes(&c).expect("bytes");
        assert!(n > 900_000_000 && n < 930_000_000);
    }

    /// Mirrors `weights.zig:202  test "loadWith keeps vision_tower. only; model.visual. requires explicit prefix opt-in"`.
    #[test]
    fn load_with_keeps_vision_tower_only_and_model_visual_needs_explicit_opt_in() {
        let c = plain();
        let hdr = r#"{"model.visual.patch_embed.proj.weight":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}"#;
        let mut buf = vec![0u8; 8 + hdr.len() + 2];
        buf[..8].copy_from_slice(&(hdr.len() as u64).to_le_bytes());
        buf[8..8 + hdr.len()].copy_from_slice(hdr.as_bytes());
        let tmp = TempDir::new();
        tmp.write("model.safetensors", &buf);
        assert!(matches!(
            select_prefix(&c, &tmp.0, &[PREFIX]),
            Err(Error::Shards(shards::Error::NoVisionTower))
        ));
        let found = shards::headers_for(&tmp.0, "model.visual.").expect("headers");
        assert_eq!(found.len(), 1);
        assert!(found.contains_key("model.visual.patch_embed.proj.weight"));
        assert!(matches!(
            select_prefix(&c, &tmp.0, &["model.visual."]),
            Err(Error::UnexpectedVisionTensors)
        ));
    }

    /// Mirrors `weights.zig:225  test "DeepStack's three mergers add HF Qwen3-VL's 18 tensors and their bytes; no taps keeps the plan"`.
    #[test]
    fn deepstacks_three_mergers_add_hf_qwen3_vls_18_tensors_and_their_bytes() {
        let plain = plain();
        let text = SAMPLE_CONFIG.replace("[]", "[8, 16, 24]");
        let deep = Config::parse_deep_stack(&text, Some(SAMPLE_PREPROCESSOR), None)
            .expect("parse")
            .expect("vision config");
        let wants = wanted(&deep).expect("wanted");
        assert_eq!(wants.len(), 351);
        assert_eq!(wants[332].name, "merger.linear_fc2.bias");
        assert_eq!(wants[333].name, "deepstack_merger_list.0.norm.weight");
        assert_eq!(wants[333].shape, vec![4608]);
        assert_eq!(wants[349].name, "deepstack_merger_list.2.linear_fc2.weight");
        assert_eq!(wants[349].shape, vec![5120, 4608]);
        let without = plan(&plain).expect("plan");
        let with = plan(&deep).expect("plan");
        // per merger: norm 2 x 4,608, fc1 4,608^2 + 4,608, fc2 5,120 x 4,608 + 5,120 bf16 values, every one 256-aligned
        assert_eq!(with.source - without.source, 269_073_408);
        assert_eq!(with.device - without.device, 269_073_408);
        let empty = Config::parse_deep_stack(SAMPLE_CONFIG, Some(SAMPLE_PREPROCESSOR), None)
            .expect("parse")
            .expect("vision config");
        assert_eq!(plan(&empty).expect("plan"), without);
    }

    /// Port-added: the MLX `[O, T, Y, X, C]` patch kernel turns in place to `[O, C, T, Y, X]`.
    #[test]
    fn turn_patch_permutes_each_output_channel_row_to_channel_major() {
        let mut c = plain();
        c.hidden = 1;
        c.temporal = 2;
        c.patch = 2;
        let width = c.patch_width() as usize;
        assert_eq!(width, 24);
        let mut bits: Vec<u16> = (0..width as u16).collect();
        let mlx = bits.clone();
        turn_patch(&mut bits, &c).expect("turn");
        let plane = 4usize;
        for ch in 0..3 {
            for t in 0..2 {
                for yx in 0..plane {
                    let dst = (ch * 2 + t) * plane + yx;
                    assert_eq!(bits[dst], mlx[(t * plane + yx) * 3 + ch]);
                }
            }
        }
        assert_eq!(
            turn_patch(&mut bits[..4], &c),
            Err(Error::UnexpectedVisionTensor)
        );
    }
}
