//! Which stored format a GLM CUDA projection is read in (its recipe against
//! its tensors), and how: csf, FP8 cuts.
//!
//! Port of `zig/src/families/glm/cuda_formats.zig` (the host admission,
//! stored-tensor classification, checkpoint linear readers and recipes read;
//! the device cut/pack half that builds `projection.Proj` and uploads the
//! lanes needs the CUDA driver and is not part of this host tranche).

use std::path::Path;

use tensorfold_core::checkpoint::Checkpoint;
use tensorfold_core::modelopt::{self, Recipe, Recipes, Why};
use tensorfold_core::nvfp4::{self, Meta};
use tensorfold_core::nvfp4_csf32;
use tensorfold_safetensors::DType;

/// A projection's stored format, as the loader reads it
/// (cuda_formats.zig:15 Format).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Bf16,
    Nvfp4,
    Nvfp4Csf,
    Nvfp4Csf0,
    Mxfp8,
    Fp8Pb,
}

/// A projection's tensors as stored: its weight, its scale when it has one,
/// or the csf_32x2_v1 or csf0_v1 parts for it (cuda_formats.zig:18 Stored).
#[derive(Clone, Copy, Debug)]
pub struct Stored<'a> {
    pub weight: Meta<'a>,
    pub scale: Option<Meta<'a>>,
    pub csf: bool,
    pub csf0: Option<Csf0Stored<'a>>,
}

/// csf0_v1's two tensors as stored: bases [n] and offsets [n, k/64], both u8
/// (cuda_formats.zig:26 Csf0Stored).
#[derive(Clone, Copy, Debug)]
pub struct Csf0Stored<'a> {
    pub bases: Meta<'a>,
    pub offsets: Meta<'a>,
}

/// How a checkpoint names its formats: one NVFP4 for every quantized
/// linear, or MIXED_PRECISION's recipe per module (cuda_formats.zig:29 Declared).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Declared {
    Nvfp4,
    Mixed(Option<Recipe>),
}

/// Why `of` refuses: an empty shape, a width or block count that overflows,
/// or tensors other than `declared` says (cuda_formats.zig:35 Refusal).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    EmptyShape,
    ShapeOverflow,
    FormatMismatch,
}

/// The format of `stored`, or its Refusal; the shape is checked before any
/// width or block count is computed from it (cuda_formats.zig:38 of).
pub fn of(declared: Declared, stored: Stored<'_>) -> Result<Format, Refusal> {
    let f = from_tensors(stored)?;
    let ok = match declared {
        Declared::Nvfp4 => f == Format::Bf16 || f == Format::Nvfp4,
        Declared::Mixed(None) => f == Format::Bf16,
        Declared::Mixed(Some(recipe)) => match recipe {
            Recipe::Nvfp4 | Recipe::W4a16Nvfp4 => f == Format::Nvfp4,
            Recipe::Nvfp4Csf => f == Format::Nvfp4Csf,
            Recipe::Nvfp4Csf0 | Recipe::Nvfp4Nz5 => f == Format::Nvfp4Csf0,
            Recipe::Mxfp8 => f == Format::Mxfp8,
            Recipe::Fp8PbWo => f == Format::Fp8Pb,
            // per-tensor FP8 with a static input scale (#1145's Qwen recipe): GLM's lanes read no such projection
            Recipe::Fp8 => false,
        },
    };
    if ok {
        Ok(f)
    } else {
        Err(Refusal::FormatMismatch)
    }
}

fn checked_mul(a: usize, b: usize) -> Result<usize, Refusal> {
    a.checked_mul(b).ok_or(Refusal::ShapeOverflow)
}

fn checked_add(a: usize, b: usize) -> Result<usize, Refusal> {
    a.checked_add(b).ok_or(Refusal::ShapeOverflow)
}

fn from_tensors(s: Stored<'_>) -> Result<Format, Refusal> {
    let w = s.weight;
    if w.shape.len() != 2 {
        return Err(Refusal::FormatMismatch);
    }
    let n = w.shape[0];
    if n == 0 || w.shape[1] == 0 {
        return Err(Refusal::EmptyShape);
    }
    // two FP4 codes a byte
    let k = if w.dtype == DType::U8 {
        checked_mul(2, w.shape[1])?
    } else {
        w.shape[1]
    };
    let _ = checked_mul(n, k)?;
    match w.dtype {
        DType::BF16 => {
            if s.scale.is_none() && !s.csf && s.csf0.is_none() {
                Ok(Format::Bf16)
            } else {
                Err(Refusal::FormatMismatch)
            }
        }
        DType::U8 => {
            if let Some(c) = s.csf0 {
                if s.csf || s.scale.is_some() || k % 64 != 0 {
                    return Err(Refusal::FormatMismatch);
                }
                let bases = c.bases.dtype == DType::U8
                    && c.bases.shape.len() == 1
                    && c.bases.shape[0] == n;
                let offsets = c.offsets.dtype == DType::U8
                    && c.offsets.shape.len() == 2
                    && c.offsets.shape[0] == n
                    && c.offsets.shape[1] == k / 64;
                return if bases && offsets {
                    Ok(Format::Nvfp4Csf0)
                } else {
                    Err(Refusal::FormatMismatch)
                };
            }
            if s.csf {
                return if s.scale.is_none() {
                    Ok(Format::Nvfp4Csf)
                } else {
                    Err(Refusal::FormatMismatch)
                };
            }
            let Some(sc) = s.scale else {
                return Err(Refusal::FormatMismatch);
            };
            if sc.dtype != DType::F8E4M3 || sc.shape.len() != 2 || sc.shape[0] != n {
                return Err(Refusal::FormatMismatch);
            }
            if checked_mul(sc.shape[1], nvfp4::GROUP)? == k {
                Ok(Format::Nvfp4)
            } else {
                Err(Refusal::FormatMismatch)
            }
        }
        DType::F8E4M3 => {
            let Some(sc) = s.scale else {
                return Err(Refusal::FormatMismatch);
            };
            if sc.dtype == DType::U8 {
                return if k % 32 == 0
                    && sc.shape.len() == 2
                    && sc.shape[0] == n
                    && sc.shape[1] == k / 32
                {
                    Ok(Format::Mxfp8)
                } else {
                    Err(Refusal::FormatMismatch)
                };
            }
            if sc.dtype != DType::F32 {
                return Err(Refusal::FormatMismatch);
            }
            let rb = checked_add(n, 127)? / 128;
            let cb = checked_add(k, 127)? / 128;
            let blocks = match sc.shape.len() {
                2 => sc.shape[0] == rb && sc.shape[1] == cb,
                4 => {
                    sc.shape[0] == rb
                        && sc.shape[1] == 1
                        && sc.shape[2] == cb
                        && sc.shape[3] == 1
                }
                _ => false,
            };
            if blocks {
                Ok(Format::Fp8Pb)
            } else {
                Err(Refusal::FormatMismatch)
            }
        }
        _ => Err(Refusal::FormatMismatch),
    }
}

/// The checkpoint linear-reader refusals (upstream's inferred set plus its
/// own names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadError {
    BadNvfp4,
    EmptyShape,
    ShapeOverflow,
    MissingTensor,
    NoSpaceLeft,
    NoInputScale,
    Csf(nvfp4_csf32::Error),
    Modelopt(modelopt::Error),
}

impl std::fmt::Display for ReadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ReadError::BadNvfp4 => f.write_str("BadNvfp4"),
            ReadError::EmptyShape => f.write_str("EmptyShape"),
            ReadError::ShapeOverflow => f.write_str("ShapeOverflow"),
            ReadError::MissingTensor => f.write_str("MissingTensor"),
            ReadError::NoSpaceLeft => f.write_str("NoSpaceLeft"),
            ReadError::NoInputScale => f.write_str("NoInputScale"),
            ReadError::Csf(e) => e.fmt(f),
            ReadError::Modelopt(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for ReadError {}

fn checked_read_mul(a: usize, b: usize) -> Result<usize, ReadError> {
    a.checked_mul(b).ok_or(ReadError::ShapeOverflow)
}

fn tensor_name(module: &str, tail: &str) -> Result<String, ReadError> {
    if module.len() + 1 + tail.len() > 256 {
        return Err(ReadError::NoSpaceLeft);
    }
    Ok(format!("{module}.{tail}"))
}

fn fetch<'a>(ck: &'a Checkpoint, name: &str) -> Result<tensorfold_safetensors::Tensor<'a>, ReadError> {
    ck.get(name).map_err(|_| ReadError::MissingTensor)
}

/// A csf_32x2_v1 linear as read from the checkpoint, its scales not yet
/// decoded: `linear` touches no checkpoint state (cuda_formats.zig:104 Csf).
pub struct Csf<'a> {
    pub parts: nvfp4_csf32::Parts<'a>,
    pub n: usize,
    pub k: usize,
    pub codes: &'a [u8],
    pub global: f32,
}

impl<'a> Csf<'a> {
    /// The linear with its block scales decoded into `scales` ([n, k/16]
    /// e4m3), on any thread (cuda_formats.zig:112 linear).
    pub fn linear(self, scales: &'a mut [u8]) -> Result<nvfp4::Linear<'a>, ReadError> {
        if scales.len() != checked_read_mul(self.n, self.k)? / nvfp4::GROUP {
            return Err(ReadError::BadNvfp4);
        }
        nvfp4_csf32::decode(self.parts, self.n, self.k / nvfp4::GROUP, scales)
            .map_err(ReadError::Csf)?;
        Ok(nvfp4::Linear {
            n: self.n,
            k: self.k,
            codes: self.codes,
            scales,
            global: self.global,
        })
    }
}

/// `module`'s NVFP4 linear whose block scales are csf_32x2_v1 parts, decoded
/// into `scales` ([n, k/16] e4m3) (cuda_formats.zig:99 csfLinear).
pub fn csf_linear<'a>(
    ck: &'a Checkpoint,
    module: &str,
    scales: &'a mut [u8],
) -> Result<nvfp4::Linear<'a>, ReadError> {
    csf_parts(ck, module)?.linear(scales)
}

/// `module`'s csf_32x2_v1 linear read for `Csf::linear`; it marks each
/// tensor used, so one thread reads them (cuda_formats.zig:120 csfParts).
pub fn csf_parts<'a>(ck: &'a Checkpoint, module: &str) -> Result<Csf<'a>, ReadError> {
    let w = fetch(ck, &tensor_name(module, "weight")?)?;
    if w.dtype != DType::U8 || w.shape.len() != 2 {
        return Err(ReadError::BadNvfp4);
    }
    let n = w.shape[0];
    if n == 0 || w.shape[1] == 0 {
        return Err(ReadError::EmptyShape);
    }
    let k = checked_read_mul(2, w.shape[1])?;
    if k % nvfp4::GROUP != 0 {
        return Err(ReadError::BadNvfp4);
    }
    let mut parts = [&[][..]; 5];
    for (i, (part, dtype)) in [
        ("bases", DType::U8),
        ("codes", DType::U8),
        ("page_bases", DType::U32),
        ("offsets", DType::U16),
        ("exceptions", DType::U16),
    ]
    .into_iter()
    .enumerate()
    {
        let t = fetch(
            ck,
            &tensor_name(module, &format!("weight_scale.csf32_{part}"))?,
        )?;
        if t.dtype != dtype || t.shape.len() != 1 {
            return Err(ReadError::BadNvfp4);
        }
        parts[i] = t.data;
    }
    let g = fetch(ck, &tensor_name(module, "weight_scale_2")?)?;
    if g.dtype != DType::F32 || g.shape.iter().product::<usize>() != 1 {
        return Err(ReadError::BadNvfp4);
    }
    let _ = fetch(ck, &tensor_name(module, "input_scale")?)?; // the W4A4 math's, unread by W4A16
    let global = f32::from_le_bytes(
        g.data
            .get(..4)
            .ok_or(ReadError::BadNvfp4)?
            .try_into()
            .map_err(|_| ReadError::BadNvfp4)?,
    );
    Ok(Csf {
        parts: nvfp4_csf32::Parts {
            bases: parts[0],
            codes: parts[1],
            page_bases: parts[2],
            offsets: parts[3],
            exceptions: parts[4],
        },
        n,
        k,
        codes: w.data,
        global,
    })
}

/// A csf0_v1 linear's matrix as the packers take it (upstream
/// `cuda.experts32.Matrix`; the device mirror is not part of this host
/// crate, so the borrowed byte planes live here).
#[derive(Clone, Copy, Debug)]
pub struct Matrix<'a> {
    pub codes: &'a [u8],
    pub bases: &'a [u8],
    pub offsets: &'a [u8],
}

/// A csf0_v1 linear as read from the checkpoint: the packers take its
/// scales as stored (cuda_formats.zig:141 Csf0).
pub struct Csf0<'a> {
    pub n: usize,
    pub k: usize,
    pub matrix: Matrix<'a>,
    pub global: f32,
}

/// `module`'s csf0_v1 linear; it marks each tensor used, so one thread reads
/// them (cuda_formats.zig:149 csf0Linear).
pub fn csf0_linear<'a>(ck: &'a Checkpoint, module: &str) -> Result<Csf0<'a>, ReadError> {
    let w = fetch(ck, &tensor_name(module, "weight")?)?;
    if w.dtype != DType::U8 || w.shape.len() != 2 {
        return Err(ReadError::BadNvfp4);
    }
    let n = w.shape[0];
    if n == 0 || w.shape[1] == 0 {
        return Err(ReadError::EmptyShape);
    }
    let k = checked_read_mul(2, w.shape[1])?;
    if k % 64 != 0 {
        return Err(ReadError::BadNvfp4);
    }
    let b = fetch(ck, &tensor_name(module, "weight_scale.csf0_bases")?)?;
    if b.dtype != DType::U8 || b.shape.len() != 1 || b.shape[0] != n {
        return Err(ReadError::BadNvfp4);
    }
    let o = fetch(ck, &tensor_name(module, "weight_scale.csf0_codes")?)?;
    if o.dtype != DType::U8
        || o.shape.len() != 2
        || o.shape[0] != n
        || o.shape[1] != k / 64
    {
        return Err(ReadError::BadNvfp4);
    }
    let g = fetch(ck, &tensor_name(module, "weight_scale_2")?)?;
    if g.dtype != DType::F32 || g.shape.iter().product::<usize>() != 1 {
        return Err(ReadError::BadNvfp4);
    }
    let _ = fetch(ck, &tensor_name(module, "input_scale")?)?; // the W4A4 math's, unread by W4A16
    let global = f32::from_le_bytes(
        g.data
            .get(..4)
            .ok_or(ReadError::BadNvfp4)?
            .try_into()
            .map_err(|_| ReadError::BadNvfp4)?,
    );
    Ok(Csf0 {
        n,
        k,
        matrix: Matrix {
            codes: w.data,
            bases: b.data,
            offsets: o.data,
        },
        global,
    })
}

/// `module`'s NVFP4 linear, scales stored plain; only W4A16_NVFP4 may lack
/// the input_scale (FP4-Local's MTP experts) (cuda_formats.zig:168 plainLinear).
pub fn plain_linear<'a>(
    ck: &'a Checkpoint,
    module: &str,
    declared: Declared,
) -> Result<nvfp4::Linear<'a>, ReadError> {
    if ck.has(&tensor_name(module, "input_scale")?) {
        return nvfp4::Linear::read(ck, module).map_err(|e| match e {
            nvfp4::Error::BadNvfp4 => ReadError::BadNvfp4,
            nvfp4::Error::MissingTensor => ReadError::MissingTensor,
            nvfp4::Error::NoSpaceLeft => ReadError::NoSpaceLeft,
        });
    }
    let w4a16 = match declared {
        Declared::Nvfp4 => false,
        Declared::Mixed(Some(recipe)) => recipe == Recipe::W4a16Nvfp4,
        Declared::Mixed(None) => false,
    };
    if !w4a16 {
        return Err(ReadError::NoInputScale);
    }
    let w = fetch(ck, &tensor_name(module, "weight")?)?;
    let s = fetch(ck, &tensor_name(module, "weight_scale")?)?;
    let g = fetch(ck, &tensor_name(module, "weight_scale_2")?)?;
    let d = nvfp4::dims(meta_of(&w), meta_of(&s), meta_of(&g), None).map_err(|_| ReadError::BadNvfp4)?;
    let global = f32::from_le_bytes(
        g.data
            .get(..4)
            .ok_or(ReadError::BadNvfp4)?
            .try_into()
            .map_err(|_| ReadError::BadNvfp4)?,
    );
    Ok(nvfp4::Linear {
        n: d.n,
        k: d.k,
        codes: w.data,
        scales: s.data,
        global,
    })
}

/// A tensor's header metadata (cuda_formats.zig:183 metaOf).
pub fn meta_of<'a>(t: &tensorfold_safetensors::Tensor<'a>) -> Meta<'a> {
    Meta {
        dtype: t.dtype,
        shape: t.shape,
    }
}

/// The refusal's text: the module, what the checkpoint declares and what its
/// weight holds (cuda_formats.zig:293 describe).
pub fn describe(module: &str, declared: Declared, stored: Stored<'_>) -> String {
    let said = match declared {
        Declared::Nvfp4 => "NVFP4".to_string(),
        Declared::Mixed(Some(recipe)) => recipe_name(recipe).to_string(),
        Declared::Mixed(None) => "no recipe (bf16)".to_string(),
    };
    format!(
        "{module}: declared {said}, stored {} {}",
        dtype_name(stored.weight.dtype),
        shape_text(stored.weight.shape)
    )
}

fn recipe_name(recipe: Recipe) -> &'static str {
    match recipe {
        Recipe::Nvfp4 => "nvfp4",
        Recipe::Nvfp4Csf => "nvfp4_csf",
        Recipe::Nvfp4Csf0 => "nvfp4_csf0",
        Recipe::Nvfp4Nz5 => "nvfp4_nz5",
        Recipe::W4a16Nvfp4 => "w4a16_nvfp4",
        Recipe::Mxfp8 => "mxfp8",
        Recipe::Fp8PbWo => "fp8_pb_wo",
        Recipe::Fp8 => "fp8",
    }
}

fn dtype_name(dtype: DType) -> &'static str {
    match dtype {
        DType::Bool => "bool",
        DType::U8 => "u8",
        DType::I8 => "i8",
        DType::U16 => "u16",
        DType::I16 => "i16",
        DType::F16 => "f16",
        DType::BF16 => "bf16",
        DType::U32 => "u32",
        DType::I32 => "i32",
        DType::F32 => "f32",
        DType::U64 => "u64",
        DType::I64 => "i64",
        DType::F64 => "f64",
        DType::F8E4M3 => "f8_e4m3",
        DType::F8E5M2 => "f8_e5m2",
        DType::F8E8M0 => "f8_e8m0",
    }
}

fn shape_text(shape: &[usize]) -> String {
    let parts: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
    if parts.is_empty() {
        "{  }".to_string()
    } else {
        format!("{{ {} }}", parts.join(", "))
    }
}

/// The entry's check (modelopt.admitRecipes), its table dropped:
/// weights.load reads it again beside the tensors (cuda_formats.zig:302 admit).
pub fn admit(config_json: &str, why: &mut Why) -> Result<(), ReadError> {
    let recipes = modelopt::admit_recipes(config_json, why).map_err(ReadError::Modelopt)?;
    if recipes.has(Recipe::Nvfp4Csf0) && recipes.has(Recipe::Nvfp4Nz5) {
        why.set(
            "ModelOpt MIXED_PRECISION: csf0_v1 modules as both NVFP4 and NVFP4_NZ5, whose codes an engine reads one way",
        );
        return Err(ReadError::BadNvfp4);
    }
    Ok(())
}

/// A routed expert's matrix as the loader's thread read it; `linear` finishes
/// it on any thread (csf scales decoded) (cuda_formats.zig:337 Pending).
pub enum Pending<'a> {
    Csf(Csf<'a>),
    Plain(nvfp4::Linear<'a>),
    Csf0(Csf0<'a>),
}

impl<'a> Pending<'a> {
    /// A block 16 linear; csf0_v1's are packed as stored
    /// (cuda_load_pack.share32), so a mixed layer's error here
    /// (cuda_formats.zig:343 linear).
    pub fn linear(self, scales: &'a mut [u8]) -> Result<nvfp4::Linear<'a>, ReadError> {
        match self {
            Pending::Csf(c) => c.linear(scales),
            Pending::Plain(l) => Ok(l),
            Pending::Csf0(_) => Err(ReadError::BadNvfp4),
        }
    }
}

/// config.json's MIXED_PRECISION recipes, or null when it declares none this
/// reader takes (the entry refuses those) (cuda_formats.zig:353 readRecipes).
///
/// Upstream's allocator-failure loop has no Rust analogue: the file read
/// and parse refuse as an error, an admission refusal is `Ok(None)`.
pub fn read_recipes(dir: &Path) -> std::io::Result<Option<Recipes>> {
    let path = dir.join("config.json");
    // the entry read and admitted config.json: failing to read it here is an error, not a config without recipes
    let bytes = std::fs::read(path)?;
    let Ok(text) = String::from_utf8(bytes) else {
        return Ok(None);
    };
    let mut why = Why::default();
    Ok(modelopt::admit_recipes(&text, &mut why).ok())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tensorfold_core::shard_edit;

    static NEXT_DIR: AtomicUsize = AtomicUsize::new(0);

    struct TempDir(std::path::PathBuf);
    impl TempDir {
        fn new(tag: &str) -> TempDir {
            let n = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "tf-glm-formats-{tag}-{}-{n}",
                std::process::id()
            ));
            std::fs::create_dir_all(&path).unwrap();
            TempDir(path)
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn meta(dtype: DType, shape: &[usize]) -> Meta<'_> {
        Meta { dtype, shape }
    }

    /// Upstream cuda_formats.zig:372's test.
    #[test]
    fn a_recipe_less_module_of_a_mixed_precision_checkpoint_is_bf16_and_a_plain_nvfp4_one_may_be_either()
    {
        let w = meta(DType::BF16, &[8192, 4096]);
        assert_eq!(
            of(
                Declared::Mixed(None),
                Stored {
                    weight: w,
                    scale: None,
                    csf: false,
                    csf0: None
                }
            ),
            Ok(Format::Bf16)
        );
        assert_eq!(
            of(
                Declared::Nvfp4,
                Stored {
                    weight: w,
                    scale: None,
                    csf: false,
                    csf0: None
                }
            ),
            Ok(Format::Bf16)
        );
        let q = Stored {
            weight: meta(DType::U8, &[2048, 2048]),
            scale: Some(meta(DType::F8E4M3, &[2048, 256])),
            csf: false,
            csf0: None,
        };
        assert_eq!(of(Declared::Nvfp4, q), Ok(Format::Nvfp4));
        assert_eq!(of(Declared::Mixed(None), q), Err(Refusal::FormatMismatch));
        assert_eq!(
            of(
                Declared::Mixed(None),
                Stored {
                    weight: meta(DType::F8E4M3, &[64, 64]),
                    scale: Some(meta(DType::U8, &[64, 2])),
                    csf: false,
                    csf0: None
                }
            ),
            Err(Refusal::FormatMismatch)
        );
    }

    /// Upstream cuda_formats.zig:382's test.
    #[test]
    fn nvidia_glm_5_3_flash_fp4_locals_projections_by_their_recipes_and_their_shapes() {
        let kda_q = Stored {
            weight: meta(DType::F8E4M3, &[8192, 4096]),
            scale: Some(meta(DType::U8, &[8192, 128])),
            csf: false,
            csf0: None,
        };
        assert_eq!(
            of(Declared::Mixed(Some(Recipe::Mxfp8)), kda_q),
            Ok(Format::Mxfp8)
        );
        let kv_a = Stored {
            weight: meta(DType::F8E4M3, &[512, 4096]),
            scale: Some(meta(DType::F32, &[4, 1, 32, 1])),
            csf: false,
            csf0: None,
        };
        assert_eq!(
            of(Declared::Mixed(Some(Recipe::Fp8PbWo)), kv_a),
            Ok(Format::Fp8Pb)
        );
        let mla_o = Stored {
            weight: meta(DType::F8E4M3, &[4096, 16384]),
            scale: Some(meta(DType::F32, &[32, 1, 128, 1])),
            csf: false,
            csf0: None,
        };
        assert_eq!(
            of(Declared::Mixed(Some(Recipe::Fp8PbWo)), mla_o),
            Ok(Format::Fp8Pb)
        );
        let routed = Stored {
            weight: meta(DType::U8, &[2048, 2048]),
            scale: None,
            csf: true,
            csf0: None,
        };
        assert_eq!(
            of(Declared::Mixed(Some(Recipe::Nvfp4Csf)), routed),
            Ok(Format::Nvfp4Csf)
        );
        let mtp_expert = Stored {
            weight: meta(DType::U8, &[4096, 1024]),
            scale: Some(meta(DType::F8E4M3, &[4096, 128])),
            csf: false,
            csf0: None,
        };
        assert_eq!(
            of(Declared::Mixed(Some(Recipe::W4a16Nvfp4)), mtp_expert),
            Ok(Format::Nvfp4)
        );
        let kv_b = Stored {
            weight: meta(DType::BF16, &[32768, 512]),
            scale: None,
            csf: false,
            csf0: None,
        };
        assert_eq!(
            of(Declared::Mixed(None), kv_b),
            Ok(Format::Bf16)
        );
    }

    /// Upstream cuda_formats.zig:397's test.
    #[test]
    fn a_recipe_the_tensors_do_not_hold_is_refused_and_the_refusal_names_the_module() {
        let bf = Stored {
            weight: meta(DType::BF16, &[8192, 4096]),
            scale: None,
            csf: false,
            csf0: None,
        };
        assert_eq!(
            of(Declared::Mixed(Some(Recipe::Mxfp8)), bf),
            Err(Refusal::FormatMismatch)
        );
        let pb = Stored {
            weight: meta(DType::F8E4M3, &[512, 4096]),
            scale: Some(meta(DType::F32, &[4, 1, 32, 1])),
            csf: false,
            csf0: None,
        };
        assert_eq!(
            of(Declared::Mixed(Some(Recipe::Mxfp8)), pb),
            Err(Refusal::FormatMismatch)
        );
        assert_eq!(of(Declared::Nvfp4, pb), Err(Refusal::FormatMismatch));
        // a per-tensor FP8 module is refused whatever its tensors hold
        assert_eq!(
            of(Declared::Mixed(Some(Recipe::Fp8)), pb),
            Err(Refusal::FormatMismatch)
        );
        assert_eq!(
            of(Declared::Mixed(Some(Recipe::Fp8)), bf),
            Err(Refusal::FormatMismatch)
        );
        let why = describe(
            "model.language_model.layers.0.self_attn.q_proj",
            Declared::Mixed(Some(Recipe::Mxfp8)),
            bf,
        );
        assert!(
            why.starts_with(
                "model.language_model.layers.0.self_attn.q_proj: declared mxfp8, stored bf16"
            ),
            "{why}"
        );
    }

    /// Upstream cuda_formats.zig:411's test.
    #[test]
    fn scales_of_the_wrong_shape_or_kind_are_refused() {
        let wide = meta(DType::F8E4M3, &[64, 96]);
        assert_eq!(
            of(
                Declared::Mixed(Some(Recipe::Mxfp8)),
                Stored {
                    weight: wide,
                    scale: Some(meta(DType::U8, &[64, 2])),
                    csf: false,
                    csf0: None
                }
            ),
            Err(Refusal::FormatMismatch)
        );
        assert_eq!(
            of(
                Declared::Mixed(Some(Recipe::Mxfp8)),
                Stored {
                    weight: wide,
                    scale: Some(meta(DType::U8, &[64, 3])),
                    csf: false,
                    csf0: None
                }
            ),
            Ok(Format::Mxfp8)
        );
        assert_eq!(
            of(
                Declared::Mixed(Some(Recipe::Mxfp8)),
                Stored {
                    weight: meta(DType::F8E4M3, &[64, 80]),
                    scale: Some(meta(DType::U8, &[64, 2])),
                    csf: false,
                    csf0: None
                }
            ),
            Err(Refusal::FormatMismatch)
        );
        let partial = meta(DType::F8E4M3, &[130, 260]);
        assert_eq!(
            of(
                Declared::Mixed(Some(Recipe::Fp8PbWo)),
                Stored {
                    weight: partial,
                    scale: Some(meta(DType::F32, &[2, 3])),
                    csf: false,
                    csf0: None
                }
            ),
            Ok(Format::Fp8Pb)
        );
        assert_eq!(
            of(
                Declared::Mixed(Some(Recipe::Fp8PbWo)),
                Stored {
                    weight: partial,
                    scale: Some(meta(DType::F32, &[1, 1, 3, 1])),
                    csf: false,
                    csf0: None
                }
            ),
            Err(Refusal::FormatMismatch)
        );
        assert_eq!(
            of(
                Declared::Mixed(Some(Recipe::Fp8PbWo)),
                Stored {
                    weight: partial,
                    scale: Some(meta(DType::BF16, &[2, 3])),
                    csf: false,
                    csf0: None
                }
            ),
            Err(Refusal::FormatMismatch)
        );
        assert_eq!(
            of(
                Declared::Nvfp4,
                Stored {
                    weight: meta(DType::U8, &[64, 32]),
                    scale: Some(meta(DType::F8E4M3, &[64, 2])),
                    csf: false,
                    csf0: None
                }
            ),
            Err(Refusal::FormatMismatch)
        );
        assert_eq!(
            of(
                Declared::Mixed(Some(Recipe::Nvfp4Csf)),
                Stored {
                    weight: meta(DType::U8, &[64, 32]),
                    scale: Some(meta(DType::F8E4M3, &[64, 4])),
                    csf: true,
                    csf0: None
                }
            ),
            Err(Refusal::FormatMismatch)
        );
    }

    /// Upstream cuda_formats.zig:424's test.
    #[test]
    fn an_empty_shape_is_refused_by_name_before_any_width_or_block_count() {
        let empty_u8 = Stored {
            weight: meta(DType::BF16, &[0, 4096]),
            scale: None,
            csf: false,
            csf0: None,
        };
        assert_eq!(of(Declared::Mixed(None), empty_u8), Err(Refusal::EmptyShape));
        assert_eq!(
            of(
                Declared::Nvfp4,
                Stored {
                    weight: meta(DType::U8, &[0, 0]),
                    scale: Some(meta(DType::F8E4M3, &[0, 0])),
                    csf: false,
                    csf0: None
                }
            ),
            Err(Refusal::EmptyShape)
        );
        assert_eq!(
            of(
                Declared::Mixed(Some(Recipe::Nvfp4Csf)),
                Stored {
                    weight: meta(DType::U8, &[2048, 0]),
                    scale: None,
                    csf: true,
                    csf0: None
                }
            ),
            Err(Refusal::EmptyShape)
        );
        assert_eq!(
            of(
                Declared::Mixed(Some(Recipe::Mxfp8)),
                Stored {
                    weight: meta(DType::F8E4M3, &[64, 0]),
                    scale: Some(meta(DType::U8, &[64, 0])),
                    csf: false,
                    csf0: None
                }
            ),
            Err(Refusal::EmptyShape)
        );
        assert_eq!(
            of(
                Declared::Mixed(Some(Recipe::Fp8PbWo)),
                Stored {
                    weight: meta(DType::F8E4M3, &[0, 0]),
                    scale: Some(meta(DType::F32, &[0, 0])),
                    csf: false,
                    csf0: None
                }
            ),
            Err(Refusal::EmptyShape)
        );
        let why = describe(
            "model.language_model.layers.3.mlp.experts.0.up_proj",
            Declared::Nvfp4,
            Stored {
                weight: meta(DType::U8, &[0, 0]),
                scale: None,
                csf: false,
                csf0: None,
            },
        );
        assert_eq!(
            why,
            "model.language_model.layers.3.mlp.experts.0.up_proj: declared NVFP4, stored u8 { 0, 0 }"
        );
    }

    /// Upstream cuda_formats.zig:435's test.
    #[test]
    fn an_oversized_shape_is_refused_by_checked_arithmetic_never_wrapped_into_a_scale_that_fits() {
        let max = usize::MAX;
        let half = max / 2 + 1; // two FP4 codes a byte: 2 * half wraps to 0
        assert_eq!(
            of(
                Declared::Nvfp4,
                Stored {
                    weight: meta(DType::U8, &[1, half]),
                    scale: Some(meta(DType::F8E4M3, &[1, 0])),
                    csf: false,
                    csf0: None
                }
            ),
            Err(Refusal::ShapeOverflow)
        );
        assert_eq!(
            of(
                Declared::Mixed(Some(Recipe::Nvfp4Csf)),
                Stored {
                    weight: meta(DType::U8, &[1, half]),
                    scale: None,
                    csf: true,
                    csf0: None
                }
            ),
            Err(Refusal::ShapeOverflow)
        );
        let quarter = half / 2; // k = half; 3 * half / 16 scale columns times 16 wrap to it
        assert_eq!(
            of(
                Declared::Nvfp4,
                Stored {
                    weight: meta(DType::U8, &[1, quarter]),
                    scale: Some(meta(DType::F8E4M3, &[1, 3 * (half / 16)])),
                    csf: false,
                    csf0: None
                }
            ),
            Err(Refusal::ShapeOverflow)
        );
        let side = 1usize << (usize::BITS / 2 + 1); // side * side elements overflow
        assert_eq!(
            of(
                Declared::Mixed(Some(Recipe::Mxfp8)),
                Stored {
                    weight: meta(DType::F8E4M3, &[side, side]),
                    scale: Some(meta(DType::U8, &[side, side / 32])),
                    csf: false,
                    csf0: None
                }
            ),
            Err(Refusal::ShapeOverflow)
        );
        assert_eq!(
            of(
                Declared::Mixed(Some(Recipe::Fp8PbWo)),
                Stored {
                    weight: meta(DType::F8E4M3, &[max, 1]),
                    scale: Some(meta(DType::F32, &[0, 1])),
                    csf: false,
                    csf0: None
                }
            ),
            Err(Refusal::ShapeOverflow)
        );
        assert_eq!(
            of(
                Declared::Mixed(None),
                Stored {
                    weight: meta(DType::BF16, &[side, side]),
                    scale: None,
                    csf: false,
                    csf0: None
                }
            ),
            Err(Refusal::ShapeOverflow)
        );
    }

    /// Upstream cuda_formats.zig:448's test.
    #[test]
    fn csf_32x2_v1_scales_read_as_the_same_nvfp4_linear_as_the_scales_stored_plain_every_part_used() {
        let n = 64;
        let k = 96; // 6 scale columns: three blocks wide
        let mut seed: u64 = 5;
        let mut rng = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 33) as u8
        };
        let mut codes = vec![0u8; n * k / 2];
        for c in &mut codes {
            *c = rng();
        }
        let mut scale = vec![0u8; n * k / 16];
        for (j, s) in scale.iter_mut().enumerate() {
            *s = if j % 37 == 0 {
                0x7e
            } else {
                0x30 + (rng() % 16)
            };
        }
        let enc = nvfp4_csf32::encode(&scale, n, k / 16).unwrap();
        let one = 0.25f32.to_le_bytes();
        let lens = [
            enc.bases.len(),
            enc.codes.len(),
            enc.page_bases.len() / 4,
            enc.offsets.len() / 2,
            enc.exceptions.len() / 2,
        ];
        let tmp = TempDir::new("csf");
        let path = tmp.0.join("model.safetensors");
        let tensors = [
            shard_edit::New {
                name: "a.weight",
                dtype: DType::U8,
                shape: &[n, k / 2],
                bytes: &codes,
            },
            shard_edit::New {
                name: "a.weight_scale",
                dtype: DType::F8E4M3,
                shape: &[n, k / 16],
                bytes: &scale,
            },
            shard_edit::New {
                name: "a.weight_scale_2",
                dtype: DType::F32,
                shape: &[],
                bytes: &one,
            },
            shard_edit::New {
                name: "a.input_scale",
                dtype: DType::F32,
                shape: &[],
                bytes: &one,
            },
            shard_edit::New {
                name: "b.weight",
                dtype: DType::U8,
                shape: &[n, k / 2],
                bytes: &codes,
            },
            shard_edit::New {
                name: "b.weight_scale.csf32_bases",
                dtype: DType::U8,
                shape: &lens[0..1],
                bytes: &enc.bases,
            },
            shard_edit::New {
                name: "b.weight_scale.csf32_codes",
                dtype: DType::U8,
                shape: &lens[1..2],
                bytes: &enc.codes,
            },
            shard_edit::New {
                name: "b.weight_scale.csf32_page_bases",
                dtype: DType::U32,
                shape: &lens[2..3],
                bytes: &enc.page_bases,
            },
            shard_edit::New {
                name: "b.weight_scale.csf32_offsets",
                dtype: DType::U16,
                shape: &lens[3..4],
                bytes: &enc.offsets,
            },
            shard_edit::New {
                name: "b.weight_scale.csf32_exceptions",
                dtype: DType::U16,
                shape: &lens[4..5],
                bytes: &enc.exceptions,
            },
            shard_edit::New {
                name: "b.weight_scale_2",
                dtype: DType::F32,
                shape: &[],
                bytes: &one,
            },
            shard_edit::New {
                name: "b.input_scale",
                dtype: DType::F32,
                shape: &[],
                bytes: &one,
            },
        ];
        shard_edit::create(&path, &[], &tensors).unwrap();
        let ck = Checkpoint::open(&tmp.0).unwrap();
        let want = nvfp4::Linear::read(&ck, "a").unwrap();
        let mut decoded = vec![0u8; n * k / 16];
        let got = csf_linear(&ck, "b", &mut decoded).unwrap();
        assert_eq!(want.n, got.n);
        assert_eq!(want.k, got.k);
        assert_eq!(want.global, got.global);
        assert_eq!(want.codes, got.codes);
        assert_eq!(want.scales, got.scales);
        assert!(!enc.exceptions.is_empty());
        assert_eq!(ck.unused(), 0);
        assert_eq!(
            csf_linear(&ck, "b", &mut decoded[1..]).err(),
            Some(ReadError::BadNvfp4)
        );
    }

    /// Upstream cuda_formats.zig:497's test.
    #[test]
    fn csf_linear_refuses_an_empty_weight_by_its_shape_before_any_width_or_scale_count_is_read_from_it()
    {
        let tmp = TempDir::new("csf-empty");
        let path = tmp.0.join("model.safetensors");
        let empty: [u8; 0] = [];
        let tensors = [
            shard_edit::New {
                name: "rows.weight",
                dtype: DType::U8,
                shape: &[0, 16],
                bytes: &empty,
            },
            shard_edit::New {
                name: "inputs.weight",
                dtype: DType::U8,
                shape: &[64, 0],
                bytes: &empty,
            },
        ];
        shard_edit::create(&path, &[], &tensors).unwrap();
        let ck = Checkpoint::open(&tmp.0).unwrap();
        let mut none: [u8; 0] = [];
        assert_eq!(
            csf_linear(&ck, "rows", &mut none).err(),
            Some(ReadError::EmptyShape)
        );
        assert_eq!(
            csf_linear(&ck, "inputs", &mut none).err(),
            Some(ReadError::EmptyShape)
        );
    }

    /// Upstream cuda_formats.zig:516's test.
    #[test]
    fn a_w4a16_nvfp4_linear_reads_without_an_input_scale_which_nvfp4s_w4a4_recipe_requires() {
        let mut codes = [0u8; 4 * 16]; // n = 4, k = 32
        for (j, c) in codes.iter_mut().enumerate() {
            *c = (j * 7) as u8;
        }
        let scale = [0x30u8, 0x31, 0x32, 0x33, 0x34, 0x35, 0x36, 0x37];
        let half = 0.5f32.to_le_bytes();
        let tmp = TempDir::new("w4a16");
        let path = tmp.0.join("model.safetensors");
        let tensors = [
            shard_edit::New {
                name: "m.weight",
                dtype: DType::U8,
                shape: &[4, 16],
                bytes: &codes,
            },
            shard_edit::New {
                name: "m.weight_scale",
                dtype: DType::F8E4M3,
                shape: &[4, 2],
                bytes: &scale,
            },
            shard_edit::New {
                name: "m.weight_scale_2",
                dtype: DType::F32,
                shape: &[],
                bytes: &half,
            },
            shard_edit::New {
                name: "a.weight",
                dtype: DType::U8,
                shape: &[4, 16],
                bytes: &codes,
            },
            shard_edit::New {
                name: "a.weight_scale",
                dtype: DType::F8E4M3,
                shape: &[4, 2],
                bytes: &scale,
            },
            shard_edit::New {
                name: "a.weight_scale_2",
                dtype: DType::F32,
                shape: &[],
                bytes: &half,
            },
            shard_edit::New {
                name: "a.input_scale",
                dtype: DType::F32,
                shape: &[],
                bytes: &half,
            },
        ];
        shard_edit::create(&path, &[], &tensors).unwrap();
        let ck = Checkpoint::open(&tmp.0).unwrap();
        assert_eq!(
            plain_linear(&ck, "m", Declared::Nvfp4).err(),
            Some(ReadError::NoInputScale)
        );
        assert_eq!(
            plain_linear(&ck, "m", Declared::Mixed(Some(Recipe::Nvfp4))).err(),
            Some(ReadError::NoInputScale)
        );
        let got = plain_linear(&ck, "m", Declared::Mixed(Some(Recipe::W4a16Nvfp4))).unwrap();
        assert_eq!(got.n, 4);
        assert_eq!(got.k, 32);
        assert_eq!(got.global, 0.5);
        assert_eq!(got.codes, &codes);
        assert_eq!(got.scales, &scale);
        // an input_scale it does store is read too
        let stored = plain_linear(&ck, "a", Declared::Mixed(Some(Recipe::W4a16Nvfp4))).unwrap();
        assert_eq!(got.scales, stored.scales);
        let _ = plain_linear(&ck, "a", Declared::Nvfp4).unwrap();
        assert_eq!(ck.unused(), 0);
    }

    /// Upstream cuda_formats.zig:553's test.
    #[test]
    fn config_jsons_recipes_or_null_for_a_config_the_entry_refuses_a_failed_read_or_allocation_is_an_error()
    {
        let tmp = TempDir::new("recipes");
        // a null reads every module as declared NVFP4, so the loader would refuse FP4-Local's for what they store
        assert_eq!(
            read_recipes(&tmp.0).unwrap_err().kind(),
            std::io::ErrorKind::NotFound
        );
        std::fs::create_dir(tmp.0.join("config.json")).unwrap();
        assert_eq!(
            read_recipes(&tmp.0).unwrap_err().kind(),
            std::io::ErrorKind::IsADirectory
        );
        std::fs::remove_dir(tmp.0.join("config.json")).unwrap();
        std::fs::write(
            tmp.0.join("config.json"),
            r#"{"quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION", "quantized_layers": {
 "model.language_model.layers.0.self_attn.q_proj": {"quant_algo": "MXFP8", "weight_block_size": [1, 32]},
 "model.language_model.layers.3.self_attn.o_proj": {"quant_algo": "FP8_PB_WO", "weight_block_size": [128, 128]}}}}"#,
        )
        .unwrap();
        {
            let r = read_recipes(&tmp.0).unwrap().unwrap();
            assert_eq!(
                r.of("model.language_model.layers.0.self_attn.q_proj.weight"),
                Some(Recipe::Mxfp8)
            );
            assert_eq!(
                r.of("model.language_model.layers.3.self_attn.o_proj"),
                Some(Recipe::Fp8PbWo)
            );
        }
        std::fs::write(
            tmp.0.join("config.json"),
            r#"{"quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4", "config_groups":
 {"g": {"weights": {"num_bits": 4, "type": "float", "group_size": 16}}}}}"#,
        )
        .unwrap();
        {
            let r = read_recipes(&tmp.0).unwrap().unwrap(); // none: the tensors decide
            assert_eq!(r.modules.len(), 0);
        }
        std::fs::write(tmp.0.join("config.json"), r#"{"text_config": {}}"#).unwrap();
        assert!(read_recipes(&tmp.0).unwrap().is_none());
    }

    /// Upstream cuda_formats_csf0_test.zig:19's test.
    #[test]
    fn csf0_v1_is_read_by_its_declared_recipe_and_its_tensors_shapes_whose_inputs_come_in_64s() {
        let w = meta(DType::U8, &[2048, 2048]);
        let bases = meta(DType::U8, &[2048]);
        let offsets = meta(DType::U8, &[2048, 64]);
        let routed = Stored {
            weight: w,
            scale: None,
            csf: false,
            csf0: Some(Csf0Stored { bases, offsets }),
        };
        assert_eq!(
            of(Declared::Mixed(Some(Recipe::Nvfp4Csf0)), routed),
            Ok(Format::Nvfp4Csf0)
        );
        // declared otherwise: refused, whatever else the checkpoint holds
        assert_eq!(of(Declared::Nvfp4, routed), Err(Refusal::FormatMismatch));
        assert_eq!(
            of(Declared::Mixed(Some(Recipe::Nvfp4)), routed),
            Err(Refusal::FormatMismatch)
        );
        assert_eq!(
            of(Declared::Mixed(Some(Recipe::Nvfp4Csf)), routed),
            Err(Refusal::FormatMismatch)
        );
        assert_eq!(
            of(Declared::Mixed(None), routed),
            Err(Refusal::FormatMismatch)
        );
        // declared csf0_v1, stored otherwise
        assert_eq!(
            of(
                Declared::Mixed(Some(Recipe::Nvfp4Csf0)),
                Stored {
                    weight: w,
                    scale: Some(meta(DType::F8E4M3, &[2048, 256])),
                    csf: false,
                    csf0: None
                }
            ),
            Err(Refusal::FormatMismatch)
        );
        assert_eq!(
            of(
                Declared::Mixed(Some(Recipe::Nvfp4Csf0)),
                Stored {
                    weight: w,
                    scale: None,
                    csf: true,
                    csf0: None
                }
            ),
            Err(Refusal::FormatMismatch)
        );
        assert_eq!(
            of(
                Declared::Mixed(Some(Recipe::Nvfp4Csf0)),
                Stored {
                    weight: meta(DType::BF16, &[2048, 4096]),
                    scale: None,
                    csf: false,
                    csf0: routed.csf0
                }
            ),
            Err(Refusal::FormatMismatch)
        );
        // both encodings at once, or csf0_v1 beside a plain scale
        assert_eq!(
            of(
                Declared::Mixed(Some(Recipe::Nvfp4Csf0)),
                Stored {
                    weight: w,
                    scale: None,
                    csf: true,
                    csf0: routed.csf0
                }
            ),
            Err(Refusal::FormatMismatch)
        );
        assert_eq!(
            of(
                Declared::Mixed(Some(Recipe::Nvfp4Csf0)),
                Stored {
                    weight: w,
                    scale: Some(meta(DType::F8E4M3, &[2048, 256])),
                    csf: false,
                    csf0: routed.csf0
                }
            ),
            Err(Refusal::FormatMismatch)
        );
        // the shapes: a base a row, a byte every 64 inputs
        let shaped = |b: Meta<'_>, o: Meta<'_>| {
            of(
                Declared::Mixed(Some(Recipe::Nvfp4Csf0)),
                Stored {
                    weight: meta(DType::U8, &[2048, 2048]),
                    scale: None,
                    csf: false,
                    csf0: Some(Csf0Stored {
                        bases: b,
                        offsets: o,
                    }),
                },
            )
        };
        assert_eq!(shaped(bases, offsets), Ok(Format::Nvfp4Csf0));
        assert_eq!(
            shaped(meta(DType::U8, &[1024]), offsets),
            Err(Refusal::FormatMismatch)
        );
        assert_eq!(
            shaped(meta(DType::F8E4M3, &[2048]), offsets),
            Err(Refusal::FormatMismatch)
        );
        assert_eq!(
            shaped(meta(DType::U8, &[2048, 1]), offsets),
            Err(Refusal::FormatMismatch)
        );
        assert_eq!(
            shaped(bases, meta(DType::U8, &[2048, 128])),
            Err(Refusal::FormatMismatch)
        );
        assert_eq!(
            shaped(bases, meta(DType::U8, &[1024, 64])),
            Err(Refusal::FormatMismatch)
        );
        assert_eq!(
            shaped(bases, meta(DType::U8, &[2048 * 64])),
            Err(Refusal::FormatMismatch)
        );
        // k = 96: 3 groups of 32 make no last pair
        assert_eq!(
            of(
                Declared::Mixed(Some(Recipe::Nvfp4Csf0)),
                Stored {
                    weight: meta(DType::U8, &[64, 48]),
                    scale: None,
                    csf: false,
                    csf0: Some(Csf0Stored {
                        bases: meta(DType::U8, &[64]),
                        offsets: meta(DType::U8, &[64, 1]),
                    })
                }
            ),
            Err(Refusal::FormatMismatch)
        );
    }

    /// Upstream cuda_formats_csf0_test.zig:54's test.
    #[test]
    fn a_csf0_v1_linear_reads_every_part_refuses_a_width_or_shape_it_cannot_hold_and_leaves_a_block_16_linear_alone()
    {
        let n = 32;
        let k = 128;
        let mut seed: u64 = 9;
        let mut rng = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 33) as u8
        };
        let mut codes = vec![0u8; n * k / 2];
        for c in &mut codes {
            *c = rng();
        }
        let mut bases = vec![0u8; n];
        for b in &mut bases {
            *b = rng();
        }
        let mut offsets = vec![0u8; n * k / 64];
        for o in &mut offsets {
            *o = rng();
        }
        let plain = vec![0x30u8; n * k / 16];
        let one = 0.25f32.to_le_bytes();
        let wide = vec![0u8; n * 3];
        let tmp = TempDir::new("csf0");
        let path = tmp.0.join("model.safetensors");
        let tensors = [
            shard_edit::New {
                name: "a.weight",
                dtype: DType::U8,
                shape: &[n, k / 2],
                bytes: &codes,
            },
            shard_edit::New {
                name: "a.weight_scale.csf0_bases",
                dtype: DType::U8,
                shape: &[n],
                bytes: &bases,
            },
            shard_edit::New {
                name: "a.weight_scale.csf0_codes",
                dtype: DType::U8,
                shape: &[n, k / 64],
                bytes: &offsets,
            },
            shard_edit::New {
                name: "a.weight_scale_2",
                dtype: DType::F32,
                shape: &[],
                bytes: &one,
            },
            shard_edit::New {
                name: "a.input_scale",
                dtype: DType::F32,
                shape: &[],
                bytes: &one,
            },
            shard_edit::New {
                name: "b.weight",
                dtype: DType::U8,
                shape: &[n, k / 2],
                bytes: &codes,
            },
            shard_edit::New {
                name: "b.weight_scale",
                dtype: DType::F8E4M3,
                shape: &[n, k / 16],
                bytes: &plain,
            },
            shard_edit::New {
                name: "b.weight_scale_2",
                dtype: DType::F32,
                shape: &[],
                bytes: &one,
            },
            shard_edit::New {
                name: "b.input_scale",
                dtype: DType::F32,
                shape: &[],
                bytes: &one,
            },
            shard_edit::New {
                name: "c.weight",
                dtype: DType::U8,
                shape: &[n, 48],
                bytes: &codes[0..n * 48],
            },
            shard_edit::New {
                name: "d.weight",
                dtype: DType::U8,
                shape: &[n, k / 2],
                bytes: &codes,
            },
            shard_edit::New {
                name: "d.weight_scale.csf0_bases",
                dtype: DType::U8,
                shape: &[n],
                bytes: &bases,
            },
            shard_edit::New {
                name: "d.weight_scale.csf0_codes",
                dtype: DType::U8,
                shape: &[n, 3],
                bytes: &wide,
            },
        ];
        shard_edit::create(&path, &[], &tensors).unwrap();
        let ck = Checkpoint::open(&tmp.0).unwrap();
        let got = csf0_linear(&ck, "a").unwrap();
        assert_eq!(got.n, n);
        assert_eq!(got.k, k);
        assert_eq!(got.global, 0.25);
        assert_eq!(got.matrix.codes, &codes);
        assert_eq!(got.matrix.bases, &bases);
        assert_eq!(got.matrix.offsets, &offsets);
        let block16 = nvfp4::Linear::read(&ck, "b").unwrap();
        assert_eq!(block16.scales, &plain);
        assert_eq!(csf0_linear(&ck, "c").err(), Some(ReadError::BadNvfp4));
        assert_eq!(csf0_linear(&ck, "d").err(), Some(ReadError::BadNvfp4));
        assert_eq!(ck.unused(), 0);
    }
}
