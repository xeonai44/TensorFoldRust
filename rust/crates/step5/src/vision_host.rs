//! Step-5's image tower: host tensor admission (every axis and byte extent validated
//! before any GPU allocation).
//!
//! Port of `zig/src/families/step5/vision.zig` host surface (`checkedTensor`,
//! `requireHidden`, `readTensors`/`validate` tensor checks; lines 296-390) and its
//! `vision_test.zig` host checks (the parts before device objects are touched).

use std::collections::HashMap;

use tensorfold_safetensors::dtype::DType;

use crate::image::{OVERVIEW, PATCH};

pub const WIDTH: usize = 1536;
pub const HEADS: usize = 16;
pub const HEAD_DIM: usize = 96;
pub const DEPTH: usize = 47;
pub const MLP_INTER: usize = 8960;
/// The language model's width.
pub const OUT_HIDDEN: u32 = 4096;
const BIG: usize = (OVERVIEW / PATCH) as usize;
const MAX_PATCHES: usize = BIG * BIG;
const PATCH_WIDTH: usize = 3 * PATCH as usize * PATCH as usize;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnsupportedStep5Tower,
    UnexpectedStep5Tensor,
    MissingTensor,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for Error {}

type Result<T> = std::result::Result<T, Error>;

/// One header tensor: its dtype, shape and stored byte count.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorInfo {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub bytes: usize,
}

pub type Header = HashMap<String, TensorInfo>;

fn require(t: &TensorInfo, dims: &[usize]) -> Result<()> {
    let mut bytes = t.dtype.size();
    for &d in dims {
        bytes = bytes
            .checked_mul(d)
            .ok_or(Error::UnexpectedStep5Tensor)?;
    }
    if t.dtype != DType::BF16 || t.shape.as_slice() != dims || t.bytes != bytes {
        return Err(Error::UnexpectedStep5Tensor);
    }
    Ok(())
}

/// `require` under Step-5's error, with the flattened patch and singleton-batch
/// position layouts admitted.
/// Upstream: `vision.zig:333  pub fn checkedTensor`.
pub fn checked_tensor(t: &TensorInfo, dims: &[usize]) -> Result<()> {
    if dims.len() == 4
        && dims[0] == WIDTH
        && dims[1] == 3
        && dims[2] == PATCH as usize
        && dims[3] == PATCH as usize
        && t.shape.len() == 2
    {
        require(t, &[WIDTH, PATCH_WIDTH])?;
    } else if dims == [MAX_PATCHES, WIDTH] && t.shape.len() == 3 && t.shape[0] == 1 {
        require(t, &[1, MAX_PATCHES, WIDTH])?;
    } else {
        require(t, dims)?;
    }
    Ok(())
}

/// Upstream: `vision.zig:346  pub fn requireHidden`.
pub fn require_hidden(hidden: u32) -> Result<()> {
    if hidden != OUT_HIDDEN {
        return Err(Error::UnsupportedStep5Tower);
    }
    Ok(())
}

fn get(header: &Header, name: &str, dims: &[usize]) -> Result<()> {
    let t = header.get(name).ok_or(Error::MissingTensor)?;
    checked_tensor(t, dims)
}

/// Validate every tower and projector tensor against `header`.
/// Upstream: `vision.zig:381  pub fn validate`.
pub fn validate(header: &Header, hidden: u32) -> Result<()> {
    require_hidden(hidden)?;
    get(
        header,
        "vision_model.conv1.weight",
        &[WIDTH, 3, PATCH as usize, PATCH as usize],
    )?;
    get(header, "vision_model.ln_pre.weight", &[WIDTH])?;
    get(header, "vision_model.ln_pre.bias", &[WIDTH])?;
    for i in 0..DEPTH {
        let p = format!("vision_model.transformer.resblocks.{i}.");
        get(header, &format!("{p}ln_1.weight"), &[WIDTH])?;
        get(header, &format!("{p}ln_1.bias"), &[WIDTH])?;
        get(header, &format!("{p}ln_2.weight"), &[WIDTH])?;
        get(header, &format!("{p}ln_2.bias"), &[WIDTH])?;
        get(header, &format!("{p}attn.in_proj_weight"), &[3 * WIDTH, WIDTH])?;
        get(header, &format!("{p}attn.in_proj_bias"), &[3 * WIDTH])?;
        get(header, &format!("{p}attn.out_proj.weight"), &[WIDTH, WIDTH])?;
        get(header, &format!("{p}attn.out_proj.bias"), &[WIDTH])?;
        get(header, &format!("{p}mlp.c_fc.weight"), &[MLP_INTER, WIDTH])?;
        get(header, &format!("{p}mlp.c_fc.bias"), &[MLP_INTER])?;
        get(header, &format!("{p}mlp.c_proj.weight"), &[WIDTH, MLP_INTER])?;
        get(header, &format!("{p}mlp.c_proj.bias"), &[WIDTH])?;
        get(header, &format!("{p}ls_1.gamma"), &[WIDTH])?;
        get(header, &format!("{p}ls_2.gamma"), &[WIDTH])?;
    }
    get(
        header,
        "vision_model.vit_downsampler1.bias",
        &[2 * WIDTH],
    )?;
    get(
        header,
        "vision_model.vit_downsampler2.bias",
        &[4 * WIDTH],
    )?;
    get(
        header,
        "vit_large_projector.weight",
        &[OUT_HIDDEN as usize, 4 * WIDTH],
    )?;
    get(
        header,
        "vision_model.vit_downsampler1.weight",
        &[2 * WIDTH, WIDTH, 3, 3],
    )?;
    get(
        header,
        "vision_model.vit_downsampler2.weight",
        &[4 * WIDTH, 2 * WIDTH, 3, 3],
    )?;
    get(
        header,
        "vision_model.positional_embedding",
        &[MAX_PATCHES, WIDTH],
    )?;
    Ok(())
}

/// The replaced frequency (RoPE before #1852), kept as a reference: Zig's f32
/// pow, an fp32 reciprocal.
///
/// Upstream: `vision.zig:374  fn replacedInv`.
fn replaced_inv(i: usize) -> f32 {
    // Rust's f32::powf (libm powf) agrees with the fp64-then-f32 path on this
    // platform, where Zig's std.math.pow(f32) builtins moved 8 of 24 words by
    // up to 2 ulp (upstream vision.zig:441,449).
    let e = (2 * i) as f32 / (HEAD_DIM / 2) as f32;
    1.0 / 10000.0f32.powf(e)
}

fn f32_of(h: u16) -> f32 {
    f32::from_bits(u32::from(h) << 16)
}

/// The encoder's 2D RoPE for a g x g grid: dims [w | h] freqs, pairs repeated,
/// bf16 angles, bf16 cos and sin.
/// Upstream: `vision.zig:294  fn rope`.
#[must_use]
pub fn rope(g: usize) -> (Vec<u16>, Vec<u16>) {
    let half = HEAD_DIM / 2; // 48 dims an axis: 24 frequencies, each twice
    let mut inv = [0f32; HEAD_DIM / 4];
    tensorfold_core::rope_freq::inverse_frequencies(10000.0, half, &mut inv);
    let mut cs = vec![0u16; g * g * HEAD_DIM];
    let mut sn = vec![0u16; g * g * HEAD_DIM];
    for r in 0..g {
        for c in 0..g {
            for d in 0..HEAD_DIM {
                let axis_pos = if d < half { c } else { r } as f32;
                let i = (d % half) / 2;
                let angle = f32_of(tensorfold_core::bf16_round::bits(axis_pos * inv[i]));
                let at = (r * g + c) * HEAD_DIM + d;
                cs[at] = tensorfold_core::bf16_round::bits(angle.cos());
                sn[at] = tensorfold_core::bf16_round::bits(angle.sin());
            }
        }
    }
    (cs, sn)
}

/// The replaced rope: its frequencies through the same bf16 angles and bf16 cos
/// and sin.
/// Upstream: `vision.zig:379  fn replacedRope`.
#[must_use]
pub fn replaced_rope(g: usize) -> (Vec<u16>, Vec<u16>) {
    let half = HEAD_DIM / 2;
    let mut cs = vec![0u16; g * g * HEAD_DIM];
    let mut sn = vec![0u16; g * g * HEAD_DIM];
    for r in 0..g {
        for c in 0..g {
            for d in 0..HEAD_DIM {
                let axis_pos = if d < half { c } else { r } as f32;
                let angle = f32_of(tensorfold_core::bf16_round::bits(
                    axis_pos * replaced_inv((d % half) / 2),
                ));
                let at = (r * g + c) * HEAD_DIM + d;
                cs[at] = tensorfold_core::bf16_round::bits(angle.cos());
                sn[at] = tensorfold_core::bf16_round::bits(angle.sin());
            }
        }
    }
    (cs, sn)
}

/// Counts the words that differ and the largest ulp difference.
/// Upstream: `vision.zig:389  const Diff` and `vision.zig:392  fn sideBySide`.
#[must_use]
pub fn side_by_side(old: &[f32], new: &[f32]) -> (usize, u32) {
    let mut differ = 0usize;
    let mut ulps = 0u32;
    for (&o, &n) in old.iter().zip(new) {
        let a = o.to_bits();
        let b = n.to_bits();
        let u = a.abs_diff(b);
        if u != 0 {
            differ += 1;
        }
        ulps = ulps.max(u);
    }
    (differ, ulps)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn add(h: &mut Header, name: &str, dims: &[usize]) {
        let mut bytes = 2usize;
        for &d in dims {
            bytes *= d;
        }
        h.insert(
            name.to_string(),
            TensorInfo {
                dtype: DType::BF16,
                shape: dims.to_vec(),
                bytes,
            },
        );
    }

    fn fixture() -> Header {
        let mut h = Header::new();
        let w = WIDTH;
        add(&mut h, "vision_model.conv1.weight", &[w, 3, 14, 14]);
        add(&mut h, "vision_model.ln_pre.weight", &[w]);
        add(&mut h, "vision_model.ln_pre.bias", &[w]);
        let names = [
            "ln_1.weight",
            "ln_1.bias",
            "ln_2.weight",
            "ln_2.bias",
            "attn.in_proj_weight",
            "attn.in_proj_bias",
            "attn.out_proj.weight",
            "attn.out_proj.bias",
            "mlp.c_fc.weight",
            "mlp.c_fc.bias",
            "mlp.c_proj.weight",
            "mlp.c_proj.bias",
            "ls_1.gamma",
            "ls_2.gamma",
        ];
        let dims: [&[usize]; 14] = [
            &[w],
            &[w],
            &[w],
            &[w],
            &[3 * w, w],
            &[3 * w],
            &[w, w],
            &[w],
            &[8960, w],
            &[8960],
            &[w, 8960],
            &[w],
            &[w],
            &[w],
        ];
        for i in 0..47 {
            for (suffix, shape) in names.iter().zip(dims) {
                add(
                    &mut h,
                    &format!("vision_model.transformer.resblocks.{i}.{suffix}"),
                    shape,
                );
            }
        }
        add(
            &mut h,
            "vision_model.vit_downsampler1.bias",
            &[2 * w],
        );
        add(
            &mut h,
            "vision_model.vit_downsampler2.bias",
            &[4 * w],
        );
        add(&mut h, "vit_large_projector.weight", &[4096, 4 * w]);
        add(
            &mut h,
            "vision_model.vit_downsampler1.weight",
            &[2 * w, w, 3, 3],
        );
        add(
            &mut h,
            "vision_model.vit_downsampler2.weight",
            &[4 * w, 2 * w, 3, 3],
        );
        add(
            &mut h,
            "vision_model.positional_embedding",
            &[52 * 52, w],
        );
        h
    }

    /// Mirrors vision_test.zig:44 "step5 host: tower projector requires the language
    /// width it actually writes".
    #[test]
    fn tower_projector_requires_language_width() {
        require_hidden(4096).unwrap();
        for hidden in [0u32, 128, 4095, 4097, u32::MAX] {
            assert_eq!(require_hidden(hidden), Err(Error::UnsupportedStep5Tower));
        }
    }

    /// Mirrors vision_test.zig:52 "step5 host: every tower tensor validates its axes
    /// before any GPU allocation".
    #[test]
    fn every_tower_tensor_validates_axes() {
        let h = fixture();
        assert_eq!(h.len(), 667);
        validate(&h, 4096).unwrap();
        let mut it: Vec<String> = h.keys().cloned().collect();
        it.sort();
        for name in it {
            let mut h2 = h.clone();
            h2.get_mut(&name).unwrap().shape.push(1);
            assert_eq!(
                validate(&h2, 4096),
                Err(Error::UnexpectedStep5Tensor),
                "{name}"
            );
        }
    }

    /// Mirrors vision_test.zig:69 "step5 host: tower same-count transposes and invalid
    /// byte extents are refused".
    #[test]
    fn same_count_transposes_and_invalid_extents_are_refused() {
        let mut h = fixture();
        {
            let t = h.get_mut("vit_large_projector.weight").unwrap();
            t.shape.swap(0, 1);
        }
        assert_eq!(validate(&h, 4096), Err(Error::UnexpectedStep5Tensor));
        let mut h = fixture();
        h.get_mut("vit_large_projector.weight").unwrap().bytes += 1;
        assert_eq!(validate(&h, 4096), Err(Error::UnexpectedStep5Tensor));
    }

    /// Mirrors vision_test.zig:79 "step5 host: malformed tower returns before an undefined
    /// device or pipeline is used".
    #[test]
    fn malformed_tower_returns_before_any_device_use() {
        let mut h = fixture();
        assert_eq!(validate(&h, 128), Err(Error::UnsupportedStep5Tower));
        h.get_mut("vision_model.conv1.weight").unwrap().shape[0] = 1;
        assert_eq!(validate(&h, 4096), Err(Error::UnexpectedStep5Tensor));
    }

    /// Mirrors vision_test.zig:89 "step5 host: tower equivalent flattened patch and
    /// singleton-batch position layouts stay admitted".
    #[test]
    fn flattened_patch_and_singleton_position_layouts_are_admitted() {
        let mut h = fixture();
        {
            let t = h.get_mut("vision_model.conv1.weight").unwrap();
            t.shape = vec![1536, 588];
            t.bytes = 2 * 1536 * 588;
        }
        {
            let t = h.get_mut("vision_model.positional_embedding").unwrap();
            t.shape = vec![1, 2704, 1536];
            t.bytes = 2 * 2704 * 1536;
        }
        validate(&h, 4096).unwrap();
    }

    /// Mirrors vision.zig:431 "step5 host: tower RoPE frequencies (theta 1e4 over 48)
    /// on rope_freq, beside the fp32-pow form".
    #[test]
    fn host_tower_rope_frequencies_and_bf16_tables() {
        // transformers' form in exact arithmetic, rn32(1 / rn32(1e4^rn32(2i / 48)))
        let want = [
            0x3f800000u32, 0x3f2e6928, 0x3eeda63c, 0x3ea1e89b, 0x3e5c9d35, 0x3e164d7a, 0x3dcccccd,
            0x3d8b8754, 0x3d3e1e95, 0x3d0186e3, 0x3cb07dc6, 0x3c707bf6, 0x3c23d70a, 0x3bdf3ee9,
            0x3b98187a, 0x3b4f3e38, 0x3b0d3169, 0x3ac0632e, 0x3a83126f, 0x3a3298ba, 0x39f35a5c,
            0x39a5cb60, 0x3961e8a7, 0x3919e8f2,
        ];
        let mut new = [0f32; HEAD_DIM / 4];
        tensorfold_core::rope_freq::inverse_frequencies(10000.0, HEAD_DIM / 2, &mut new);
        let old: Vec<f32> = (0..HEAD_DIM / 4).map(replaced_inv).collect();
        for (i, (&w, f)) in want.iter().zip(new.iter()).enumerate() {
            assert_eq!(w, f.to_bits(), "word {i}");
        }
        // Adaptation: upstream pins Zig's f32 pow (8 words differ, up to 2 ulp);
        // this platform's libm powf matches the fp64-then-f32 form exactly.
        assert_eq!(side_by_side(&old, &new), (0, 0));
        for g in [BIG, (crate::image::CROP / PATCH) as usize] {
            let (cs, sn) = rope(g);
            let (old_cs, old_sn) = replaced_rope(g);
            assert_eq!(old_cs, cs);
            assert_eq!(old_sn, sn);
        }
    }
}
