//! The Qwen-VL tower on CUDA (transformers' Qwen3_5VisionModel, bf16) that
//! Qwen3.5/3.8 and Flash Next both run.
//!
//! Port of the host/pure part of `zig/src/vision/qwen_cuda.zig` (547 lines):
//! the config, tower shape checks, weight/scratch sizing, rotary frequencies
//! and patch position tables. The CUDA tower object itself is the GPU gap.

use crate::qwen_cuda_weights::{CHANNELS, GRID_SIDE, PATCH, PATCH_WIDTH, TEMPORAL};
use crate::qwen_vl::Config as VlConfig;
use std::fmt;

pub use crate::qwen_cuda_weights::TowerConfig;

/// Upstream: `qwen_cuda.zig:12  pub const patch`.
pub const PATCH_SIZE: usize = PATCH;
/// Upstream: `qwen_cuda.zig:13  pub const temporal`.
pub const TEMPORAL_SIZE: usize = TEMPORAL;
/// Upstream: `qwen_cuda.zig:14  pub const merge`.
pub const MERGE: usize = 2;
/// Upstream: `qwen_cuda.zig:15  pub const channels`.
pub const CHANNELS_COUNT: usize = CHANNELS;
/// Upstream: `qwen_cuda.zig:16  pub const patch_width`.
pub const PATCH_WIDTH_VAL: usize = PATCH_WIDTH;
/// Upstream: `qwen_cuda.zig:17  pub const grid_side`.
pub const GRID_SIDE_VAL: usize = GRID_SIDE;
/// Upstream: `qwen_cuda.zig:18  pub const eps`.
pub const EPS: f32 = 1e-6;
/// Blocks a tower has at most; its heads are 64 or 72 wide.
///
/// Upstream: `qwen_cuda.zig:21  pub const max_depth`.
pub const MAX_DEPTH: usize = 32;
/// One tower call's patches at most: a 4,096-token image's.
///
/// Upstream: `qwen_cuda.zig:23  pub const max_patches`.
pub const MAX_PATCHES: usize = 16384;
const WORKSPACE_BYTES: usize = 32 << 20;

/// The tower's refusals (upstream `UnsupportedQwenVision`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnsupportedQwenVision,
    VisionConfig,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Error::UnsupportedQwenVision => "UnsupportedQwenVision",
            Error::VisionConfig => "VisionConfig",
        })
    }
}

impl std::error::Error for Error {}

/// The tower's shape and its placeholders' ids, from core/qwen_vl's settings
/// of the checkpoint.
///
/// Upstream: `qwen_cuda.zig:27  pub const Config`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub hidden: usize,
    pub heads: usize,
    pub depth: usize,
    pub intermediate: usize,
    pub out_hidden: usize,
    pub image_token: u32,
    pub vision_start: u32,
    pub vision_end: u32,
    pub video_token: Option<u32>,
}

impl Config {
    /// Upstream: `qwen_cuda.zig:39  pub fn headDim`.
    pub fn head_dim(&self) -> usize {
        self.hidden / self.heads
    }

    /// The merger's width: four merge-ordered rows read as one.
    ///
    /// Upstream: `qwen_cuda.zig:44  pub fn merged`.
    pub fn merged(&self) -> usize {
        self.hidden * MERGE * MERGE
    }

    /// `vc` as this tower runs it; config.json's text M-RoPE must be
    /// qwen35.cu's (interleaved 11, 11, 10).
    ///
    /// Upstream: `qwen_cuda.zig:49  pub fn of`.
    pub fn of(vc: &VlConfig, config_json: &str) -> Result<Config, Error> {
        let geometry = vc.patch as usize == PATCH_SIZE
            && vc.temporal as usize == TEMPORAL_SIZE
            && vc.merge as usize == MERGE;
        if !geometry || vc.positions as usize != GRID_SIDE_VAL * GRID_SIDE_VAL {
            return Err(Error::UnsupportedQwenVision);
        }
        if vc.depth as usize > MAX_DEPTH
            || (vc.head_dim() != 64 && vc.head_dim() != 72)
        {
            return Err(Error::UnsupportedQwenVision);
        }
        Ok(Config {
            hidden: vc.hidden as usize,
            heads: vc.heads as usize,
            depth: vc.depth as usize,
            intermediate: vc.intermediate as usize,
            out_hidden: vc.out_hidden as usize,
            image_token: vc.image_token,
            vision_start: vc.vision_start,
            vision_end: vc.vision_end,
            video_token: text_rope(config_json)?,
        })
    }
}

impl TowerConfig for Config {
    fn hidden(&self) -> usize {
        self.hidden
    }
    fn intermediate(&self) -> usize {
        self.intermediate
    }
    fn out_hidden(&self) -> usize {
        self.out_hidden
    }
    fn depth(&self) -> usize {
        self.depth
    }
    fn merged(&self) -> usize {
        Config::merged(self)
    }
}

/// qwen35.cu's rotate takes interleaved M-RoPE over sections 11, 11 and 10
/// only; the video token's id if given.
///
/// Upstream: `qwen_cuda.zig:68  fn textRope`.
fn text_rope(config_json: &str) -> Result<Option<u32>, Error> {
    let parsed: serde_json::Value =
        serde_json::from_str(config_json).map_err(|_| Error::UnsupportedQwenVision)?;
    let root = parsed.as_object().ok_or(Error::UnsupportedQwenVision)?;
    let mut video = None;
    if let Some(v) = root.get("video_token_id") {
        let id = v
            .as_i64()
            .filter(|&n| (0..=u32::MAX as i64).contains(&n))
            .ok_or(Error::UnsupportedQwenVision)?;
        video = Some(id as u32);
    }
    let text = match root.get("text_config").and_then(|v| v.as_object()) {
        Some(t) => t,
        None => root,
    };
    let rope = text
        .get("rope_parameters")
        .and_then(|v| v.as_object())
        .ok_or(Error::UnsupportedQwenVision)?;
    let inter = rope
        .get("mrope_interleaved")
        .ok_or(Error::UnsupportedQwenVision)?;
    let sec = rope
        .get("mrope_section")
        .ok_or(Error::UnsupportedQwenVision)?;
    if inter.as_bool() != Some(true) {
        return Err(Error::UnsupportedQwenVision);
    }
    let sec = sec.as_array().ok_or(Error::UnsupportedQwenVision)?;
    if sec.len() != 3 {
        return Err(Error::UnsupportedQwenVision);
    }
    for (x, want) in sec.iter().zip([11i64, 11, 10]) {
        if x.as_i64() != Some(want) {
            return Err(Error::UnsupportedQwenVision);
        }
    }
    Ok(video)
}

/// `--vision`'s limits: image tokens a request holds in all, and images.
///
/// Upstream: `qwen_cuda.zig:96  pub const Limits`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Limits {
    pub image_tokens: u32,
    pub max_images: u32,
}

/// One image's patch grid (rows and columns of 16x16 patches, both even).
///
/// Upstream: `qwen_cuda.zig:191  pub const Grid`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Grid {
    pub h: u32,
    pub w: u32,
}

fn aligned(n: usize) -> usize {
    n.div_ceil(256) * 256
}

/// The weights' bytes in the arena (each allocation 256-byte aligned).
///
/// Upstream: `qwen_cuda.zig:259  pub fn weightBytes`.
pub fn weight_bytes(c: &Config) -> usize {
    let a = aligned;
    let hidden = c.hidden;
    let intermediate = c.intermediate;
    let merged = c.merged();
    let out_hidden = c.out_hidden;
    let mut n: usize = a(hidden * PATCH_WIDTH_VAL * 2)
        + a(hidden * 2)
        + a(GRID_SIDE_VAL * GRID_SIDE_VAL * hidden * 2);
    n += c.depth
        * (4 * a(hidden * 2)
            + a(3 * hidden * hidden * 2)
            + a(3 * hidden * 2)
            + a(hidden * hidden * 2)
            + a(hidden * 2)
            + a(intermediate * hidden * 2)
            + a(intermediate * 2)
            + a(hidden * intermediate * 2)
            + a(hidden * 2));
    n += 2 * a(hidden * 2)
        + a(merged * merged * 2)
        + a(merged * 2)
        + a(out_hidden * merged * 2)
        + a(out_hidden * 2);
    n + a(c.head_dim() / 4 * 4)
}

/// The scratch one tower call of `n` patches needs, in bytes (the patches'
/// bf16 copy included).
///
/// Upstream: `qwen_cuda.zig:277  pub fn scratchBytes`.
pub fn scratch_bytes(c: &Config, n: usize) -> usize {
    let hidden = c.hidden;
    let intermediate = c.intermediate;
    n * PATCH_WIDTH_VAL * 2 // patches
        + 2 * n * hidden * 2 // x, h
        + n * (3 * hidden).max(intermediate) * 4 // fp32 Linear out
        + 3 * n * hidden * 2 // q, k, v
        + n * hidden * 2 // attention out
        + n * intermediate.max(hidden) * 2 // gelu rows
        + n * (2 + 4) * 4
        + n * 4 * 4 // hw, idx, weights
        + 16 * 256
        + WORKSPACE_BYTES
}

/// fp32 to bf16, round to nearest even (torch's `.to(bfloat16)`).
///
/// Upstream: `qwen_cuda.zig:435  fn bf16`.
pub fn bf16(v: f32) -> u16 {
    let b = v.to_bits();
    if v.is_nan() {
        return 0x7fc0;
    }
    ((b.wrapping_add(0x7fff).wrapping_add((b >> 16) & 1)) >> 16) as u16
}

/// The axial rotary's frequencies: 1 / 10000 ** (i / (head_dim / 2)) for
/// even i, in fp32 as torch computes them.
///
/// Upstream: `qwen_cuda.zig:443  pub fn invFreq`.
pub fn inv_freq(out: &mut [f32], head_dim: usize) {
    let dim = (head_dim / 2) as f32;
    for (j, f) in out.iter_mut().enumerate() {
        let e = (2 * j) as f32 / dim;
        *f = 1.0 / 10000.0f32.powf(e);
    }
}

/// One image's patches in merge order: each one's (row, column) for the
/// rotary and 4 bilinear taps into the 48x48 grid.
///
/// Upstream: `qwen_cuda.zig:451  pub fn positions`.
pub fn positions(g: Grid, hw: &mut [i32], idx: &mut [i32], wts: &mut [f32]) {
    let bw = g.w / MERGE as u32;
    let n = g.h as usize * g.w as usize;
    for i in 0..n {
        let in_col = (i % MERGE) as u32;
        let in_row = ((i / MERGE) % MERGE) as u32;
        let block_col = ((i / (MERGE * MERGE)) as u32) % bw;
        let block_row = (i / (MERGE * MERGE * bw as usize)) as u32;
        let r = block_row * MERGE as u32 + in_row;
        let c = block_col * MERGE as u32 + in_col;
        hw[i * 2] = r as i32;
        hw[i * 2 + 1] = c as i32;
        let ht = taps(r, g.h);
        let wt = taps(c, g.w);
        for a in 0..2 {
            for b in 0..2 {
                idx[i * 4 + a * 2 + b] = ht.i[a] * GRID_SIDE_VAL as i32 + wt.i[b];
                wts[i * 4 + a * 2 + b] = ht.w[a] * wt.w[b];
            }
        }
    }
}

struct Taps {
    i: [i32; 2],
    w: [f32; 2],
}

fn taps(index: u32, size: u32) -> Taps {
    let side_m1 = (GRID_SIDE_VAL - 1) as f32;
    let denom = (size.max(2) - 1) as f32;
    let src = index as f32 * side_m1 / denom;
    let fl = src.floor();
    let mut out = Taps {
        i: [0; 2],
        w: [0.0; 2],
    };
    for o in 0..2 {
        let raw = fl as i32 + o as i32;
        out.i[o] = raw.clamp(0, GRID_SIDE_VAL as i32 - 1);
        let dist = (src - fl - o as f32).abs();
        out.w[o] = (1.0 - dist).max(0.0);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen_vl::Config as VlConfig;

    /// Upstream: `qwen_cuda.zig:485  test "bilinear taps match align_corners resampling at the ends and middle"`.
    #[test]
    fn bilinear_taps_match_align_corners_resampling() {
        let a = taps(0, 10);
        assert_eq!(0, a.i[0]);
        assert_eq!(1.0, a.w[0]);
        let b = taps(9, 10);
        assert_eq!(47, b.i[0]);
        assert_eq!(1.0, b.w[0]);
    }

    /// Upstream: `qwen_cuda.zig:494  test "a vision_config's tower is taken; other patches, depths, head widths and M-RoPE are refused"`.
    #[test]
    fn vision_config_tower_taken_and_others_refused() {
        let good = r#"{"vision_config":{"depth":27,"hidden_size":1152,"num_heads":16,"intermediate_size":4304,"patch_size":16,
"temporal_patch_size":2,"spatial_merge_size":2,"in_channels":3,"num_position_embeddings":2304,
"hidden_act":"gelu_pytorch_tanh","deepstack_visual_indexes":[],"out_hidden_size":5120},
"text_config":{"rope_parameters":{"mrope_interleaved":true,"mrope_section":[11,11,10]}},
"image_token_id":248056,"video_token_id":248057,"vision_start_token_id":248053,"vision_end_token_id":248054}"#;
        let parse = |text: &str| -> Result<Config, Error> {
            let parsed = VlConfig::parse(text, None, None).map_err(|_| Error::VisionConfig)?;
            let vc = parsed.ok_or(Error::VisionConfig)?;
            Config::of(&vc, text)
        };
        let c = parse(good).expect("config");
        assert_eq!(5120, c.out_hidden);
        assert_eq!(248056, c.image_token);
        assert_eq!(Some(248057), c.video_token);
        assert_eq!(72, c.head_dim());
        assert!(VlConfig::parse(r#"{"hidden_size":2048}"#, None, None)
            .expect("parse")
            .is_none());
        let refused = [
            ("\"depth\":27", "\"depth\":33"),
            ("\"num_heads\":16", "\"num_heads\":12"),
            ("\"patch_size\":16", "\"patch_size\":14"),
            ("\"num_position_embeddings\":2304", "\"num_position_embeddings\":1024"),
            ("[11,11,10]", "[16,24,24]"),
            ("\"mrope_interleaved\":true", "\"mrope_interleaved\":false"),
        ];
        for (from, to) in refused {
            let text = good.replace(from, to);
            assert_eq!(Err(Error::UnsupportedQwenVision), parse(&text));
        }
        let invalid_video = good.replace("\"video_token_id\":248057", "\"video_token_id\":-1");
        assert_eq!(Err(Error::VisionConfig), parse(&invalid_video));
        let big = "\"depth\":27,\"hidden_size\":1152,\"num_heads\":16,\"intermediate_size\":4304";
        let two = "\"depth\":24,\"hidden_size\":1024,\"num_heads\":16,\"intermediate_size\":4096";
        let small = good.replace(big, two);
        let c2 = parse(&small).expect("2B");
        assert_eq!(64, c2.head_dim());
        assert_eq!(24, c2.depth);
    }
}
