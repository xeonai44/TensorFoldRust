//! One ModelOpt projection read by name and checked: weight, e4m3 block
//! scales, weight_scale_2, input_scale; views.
//!
//! Port of `zig/src/core/modelopt_part.zig` (139 lines).
//!
//! Adaptations from upstream:
//! - Upstream's `anytype` weight/blocks metadata (fields `rank`, `dtype`,
//!   `shape`) is the [`Meta`] trait, implemented for borrowed
//!   [`Tensor`]s and [`crate::nvfp4::Meta`]; `weight_dims` and `check_blocks`
//!   borrow their metadata, and `scalar` borrows its tensor.
//! - `Checkpoint` is the port's borrowed-map reader: `get` takes `&self` and
//!   returns a [`Tensor`] borrowing its bytes, and `read`/`read_why` return a
//!   [`Part`] with that lifetime. No allocator arguments remain; names are
//!   owned `String`s per lookup.
//! - The error set is [`Error`] with upstream's `UnexpectedTensor` plus the
//!   checkpoint's `MissingTensor` (upstream's `readWhy` error union).
//! - [`Why`] is the already-ported `modelopt::Why`; refusal text keeps
//!   upstream's lowercase dtype tags and `{ n }` slice spelling. Upstream's
//!   `{e}` float formatting in the positive-scale refusal is `{:e}` here.

use crate::checkpoint::Checkpoint;
use crate::modelopt::Why;
use crate::nvfp4;
use tensorfold_safetensors::{DType, Tensor};

/// Why a part was refused (upstream `modelopt_part.zig:11 Error`, plus the
/// checkpoint's missing-tensor refusal).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    MissingTensor,
    UnexpectedTensor,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::MissingTensor => "MissingTensor",
            Error::UnexpectedTensor => "UnexpectedTensor",
        })
    }
}

impl std::error::Error for Error {}

/// A part's stored form: NVFP4 (u8 codes two to a byte), FP8 (e4m3 under
/// one fp32 scale) or bf16 (upstream `modelopt_part.zig:14 Kind`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Nvfp4,
    Fp8,
    Bf16,
}

impl Kind {
    fn tag(self) -> &'static str {
        match self {
            Kind::Nvfp4 => "nvfp4",
            Kind::Fp8 => "fp8",
            Kind::Bf16 => "bf16",
        }
    }
}

/// The kind a weight's dtype says (the sniff for checkpoints without
/// recipes), else none (upstream `modelopt_part.zig:17 kindOf`).
pub fn kind_of(dtype: DType) -> Option<Kind> {
    match dtype {
        DType::U8 => Some(Kind::Nvfp4),
        DType::F8E4M3 => Some(Kind::Fp8),
        DType::BF16 => Some(Kind::Bf16),
        _ => None,
    }
}

/// The weight dtype of each kind (upstream `modelopt_part.zig:26 dtypeOf`).
fn dtype_of(kind: Kind) -> DType {
    match kind {
        Kind::Nvfp4 => DType::U8,
        Kind::Fp8 => DType::F8E4M3,
        Kind::Bf16 => DType::BF16,
    }
}

/// `input_scale`: left to the family (not read, not marked used), read when
/// stored, or required (upstream `modelopt_part.zig:35 Act`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Act {
    Skip,
    Optional,
    Required,
}

/// A scale's stored shape: one element (shape `[]`, `[1]` or `[1, 1]`) or
/// rank 0 only (shape `[]`) (upstream `modelopt_part.zig:38 Scalars`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scalars {
    One,
    Rank0,
}

/// What the family knows: the kind (none: by the weight's dtype), `[n, k]`
/// if fixed, the input scale, a positive scale (upstream
/// `modelopt_part.zig:41 Want`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Want {
    pub kind: Option<Kind>,
    pub n: Option<usize>,
    pub k: Option<usize>,
    pub act: Act,
    pub positive: bool,
    pub scalars: Scalars,
}

impl Default for Want {
    fn default() -> Want {
        Want {
            kind: None,
            n: None,
            k: None,
            act: Act::Optional,
            positive: false,
            scalars: Scalars::One,
        }
    }
}

/// Metadata a storage-free shape check reads (upstream's `anytype` tensor
/// with `.rank`, `.dtype`, `.shape`).
pub trait Meta {
    fn dtype(&self) -> DType;
    fn shape(&self) -> &[usize];
}

impl Meta for Tensor<'_> {
    fn dtype(&self) -> DType {
        self.dtype
    }

    fn shape(&self) -> &[usize] {
        self.shape
    }
}

impl Meta for nvfp4::Meta<'_> {
    fn dtype(&self) -> DType {
        self.dtype
    }

    fn shape(&self) -> &[usize] {
        self.shape
    }
}

/// A part as stored: the weight, NVFP4's e4m3 blocks, its fp32 scale
/// (weight_scale_2 or FP8's weight_scale), act (upstream
/// `modelopt_part.zig:44 Part`).
#[derive(Clone, Debug)]
pub struct Part<'a> {
    pub weight: Tensor<'a>,
    pub blocks: Option<Tensor<'a>>,
    pub scale: f32,
    pub act: Option<f32>,
    pub kind: Kind,
    pub n: usize,
    pub k: usize,
}

/// The `[n, k]` a weight of `kind` stores (NVFP4: two inputs a byte),
/// checked against `want`; storage-free (upstream
/// `modelopt_part.zig:47 weightDims`).
///
/// # Errors
/// [`Error::UnexpectedTensor`] for another rank or dtype, an empty dimension,
/// a width overflow, or a fixed `[n, k]` that differs.
pub fn weight_dims(kind: Kind, weight: &impl Meta, want: Want) -> Result<[usize; 2], Error> {
    if weight.shape().len() != 2 || weight.dtype() != dtype_of(kind) {
        return Err(Error::UnexpectedTensor);
    }
    let n = weight.shape()[0];
    let width = weight.shape()[1];
    let packed = if kind == Kind::Nvfp4 { 2 } else { 1 };
    let k = width.checked_mul(packed).ok_or(Error::UnexpectedTensor)?;
    if n == 0 || k == 0 {
        return Err(Error::UnexpectedTensor);
    }
    if let Some(x) = want.n
        && x != n
    {
        return Err(Error::UnexpectedTensor);
    }
    if let Some(x) = want.k
        && x != k
    {
        return Err(Error::UnexpectedTensor);
    }
    Ok([n, k])
}

/// NVFP4's block scales for an `[n, k]` weight: e4m3 `[n, k / 16]`
/// (`core.nvfp4.dims`'s rule); storage-free (upstream
/// `modelopt_part.zig:58 checkBlocks`).
///
/// # Errors
/// [`Error::UnexpectedTensor`] when the blocks are not rank two e4m3
/// `[n, k / 16]`.
pub fn check_blocks(blocks: &impl Meta, n: usize, k: usize) -> Result<(), Error> {
    if blocks.shape().len() != 2 {
        return Err(Error::UnexpectedTensor);
    }
    let weight_shape = [n, k / 2];
    let w = nvfp4::Meta {
        dtype: DType::U8,
        shape: &weight_shape,
    };
    let one = nvfp4::Meta {
        dtype: DType::F32,
        shape: &[],
    };
    let d = nvfp4::dims(
        w,
        nvfp4::Meta {
            dtype: blocks.dtype(),
            shape: blocks.shape(),
        },
        one,
        None,
    )
    .map_err(|_| Error::UnexpectedTensor)?;
    if d.n != n || d.k != k {
        return Err(Error::UnexpectedTensor);
    }
    Ok(())
}

/// An fp32 tensor of one element (shape `[]`, `[1]` or `[1, 1]`) (upstream
/// `modelopt_part.zig:67 scalar`).
///
/// # Errors
/// [`Error::UnexpectedTensor`] unless the dtype is F32, the bytes are four
/// and the element count is one.
pub fn scalar(t: &Tensor<'_>) -> Result<f32, Error> {
    let numel = t
        .shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or(Error::UnexpectedTensor)?;
    if t.dtype != DType::F32 || t.data.len() != 4 || numel != 1 {
        return Err(Error::UnexpectedTensor);
    }
    Ok(f32::from_le_bytes(t.data[..4].try_into().expect("4 bytes")))
}

/// `module`'s part from `ck`, each tensor it reads marked used; a refusal
/// is logged by module and tensor (upstream `modelopt_part.zig:73 read`).
///
/// # Errors
/// As [`read_why`].
pub fn read<'a>(ck: &'a Checkpoint, module: &str, want: Want) -> Result<Part<'a>, Error> {
    let mut why = Why::default();
    match read_why(ck, module, want, &mut why) {
        Ok(p) => Ok(p),
        Err(e) => {
            if !why.text().is_empty() {
                eprintln!("{}", why.text());
            }
            Err(e)
        }
    }
}

/// `read`, the refusal kept in `why` instead of the log (tests read it)
/// (upstream `modelopt_part.zig:82 readWhy`).
///
/// # Errors
/// [`Error::MissingTensor`] for an absent tensor named by `who`, or
/// [`Error::UnexpectedTensor`] for a dtype, shape, block, scale or positive
/// scale the `want` refuses.
pub fn read_why<'a>(
    ck: &'a Checkpoint,
    module: &str,
    want: Want,
    why: &mut Why,
) -> Result<Part<'a>, Error> {
    let w = fetch(ck, module, "weight", why)?;
    let kind = match want.kind {
        Some(k) => k,
        None => match kind_of(w.dtype) {
            Some(k) => k,
            None => return Err(refuse(why, module, "weight", &w, want)),
        },
    };
    let nk = match weight_dims(kind, &w, want) {
        Ok(nk) => nk,
        Err(_) => return Err(refuse(why, module, "weight", &w, want)),
    };
    let mut p = Part {
        weight: w,
        blocks: None,
        scale: 1.0,
        act: None,
        kind,
        n: nk[0],
        k: nk[1],
    };
    match kind {
        Kind::Bf16 => {}
        Kind::Fp8 => {
            p.scale = scalar_of(ck, module, "weight_scale", want, why)?;
        }
        Kind::Nvfp4 => {
            let b = fetch(ck, module, "weight_scale", why)?;
            if check_blocks(&b, p.n, p.k).is_err() {
                return Err(refuse(why, module, "weight_scale", &b, want));
            }
            p.blocks = Some(b);
            p.scale = scalar_of(ck, module, "weight_scale_2", want, why)?;
        }
    }
    if want.positive && kind != Kind::Bf16 && !(p.scale > 0.0 && p.scale.is_finite()) {
        let tail = if kind == Kind::Fp8 {
            "weight_scale"
        } else {
            "weight_scale_2"
        };
        why.set(format!(
            "{module}.{tail}: {:e} is not a positive finite scale",
            p.scale
        ));
        return Err(Error::UnexpectedTensor);
    }
    let act_name = format!("{module}.input_scale");
    if want.act == Act::Required || (want.act == Act::Optional && ck.has(&act_name)) {
        p.act = Some(scalar_of(ck, module, "input_scale", want, why)?);
    }
    Ok(p)
}

/// `{module}.{tail}`, marked used; a missing one refused by name
/// (`Error::MissingTensor`, as `Checkpoint.get`) (upstream
/// `modelopt_part.zig:108 fetch`).
fn fetch<'a>(
    ck: &'a Checkpoint,
    module: &str,
    tail: &str,
    why: &mut Why,
) -> Result<Tensor<'a>, Error> {
    let name = format!("{module}.{tail}");
    if !ck.has(&name) {
        why.set(format!("{module}: no {tail}, a ModelOpt part needs it"));
        return Err(Error::MissingTensor);
    }
    ck.get(&name).map_err(|_| Error::MissingTensor)
}

/// `{module}.{tail}` as an fp32 scalar of `want.scalars`' shape, refused by
/// name (upstream `modelopt_part.zig:119 scalarOf`).
fn scalar_of(
    ck: &Checkpoint,
    module: &str,
    tail: &str,
    want: Want,
    why: &mut Why,
) -> Result<f32, Error> {
    let t = fetch(ck, module, tail, why)?;
    let shape = if want.scalars == Scalars::Rank0 {
        " of shape []"
    } else {
        ""
    };
    if want.scalars == Scalars::Rank0 && !t.shape.is_empty() {
        return Err(bad_scalar(why, module, tail, &t, shape));
    }
    match scalar(&t) {
        Ok(v) => Ok(v),
        Err(_) => Err(bad_scalar(why, module, tail, &t, shape)),
    }
}

/// Upstream `modelopt_part.zig:126 badScalar`.
fn bad_scalar(why: &mut Why, module: &str, tail: &str, t: &Tensor<'_>, shape: &str) -> Error {
    why.set(format!(
        "{module}.{tail}: {} {}, expected an F32 scalar{shape}",
        dtype_name(t.dtype),
        shape_text(t.shape)
    ));
    Error::UnexpectedTensor
}

/// Upstream `modelopt_part.zig:131 refuse`.
fn refuse(why: &mut Why, module: &str, tail: &str, t: &Tensor<'_>, want: Want) -> Error {
    let kind = match want.kind {
        Some(k) => k.tag(),
        None => "NVFP4, FP8 or bf16",
    };
    why.set(format!(
        "{module}.{tail}: {} {}, not a ModelOpt {kind} part of [{}, {}]",
        dtype_name(t.dtype),
        shape_text(t.shape),
        opt(want.n),
        opt(want.k)
    ));
    Error::UnexpectedTensor
}

/// Zig's `{t}` tag name of a dtype (lowercase, as upstream's enum tags).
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

/// Zig's `{any}` spelling of a shape slice: `{ 8, 32 }`, `{ 2 }`, `{  }`.
fn shape_text(shape: &[usize]) -> String {
    let mut out = String::from("{ ");
    for (i, dim) in shape.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str(&dim.to_string());
    }
    out.push_str(" }");
    out
}

/// Zig's `{?d}` of an optional dimension: the number or `null`.
fn opt(v: Option<usize>) -> String {
    v.map_or_else(|| "null".to_owned(), |x| x.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::Checkpoint;
    use crate::checkpoint_fixture::{self, Entry as FixtureEntry};
    use crate::modelopt::Why;
    use crate::nvfp4;
    use std::fs;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// A tensor's dtype and shape as a header lists it, no storage
    /// (upstream `modelopt_part_test.zig:12 Meta`).
    type TestMeta = nvfp4::Meta<'static>;

    fn meta(dtype: DType, dims: &'static [usize]) -> TestMeta {
        nvfp4::Meta { dtype, shape: dims }
    }

    /// Upstream `modelopt_part_test.zig:20`.
    #[test]
    fn part_every_kinds_weight_shape_gives_n_k_nvfp4_two_inputs_a_byte() {
        assert_eq!(
            weight_dims(Kind::Nvfp4, &meta(DType::U8, &[8, 32]), Want::default()),
            Ok([8, 64])
        );
        assert_eq!(
            weight_dims(Kind::Fp8, &meta(DType::F8E4M3, &[8, 64]), Want::default()),
            Ok([8, 64])
        );
        assert_eq!(
            weight_dims(
                Kind::Bf16,
                &meta(DType::BF16, &[8, 64]),
                Want {
                    n: Some(8),
                    k: Some(64),
                    ..Want::default()
                }
            ),
            Ok([8, 64])
        );
        assert_eq!(kind_of(DType::U8), Some(Kind::Nvfp4));
        assert_eq!(kind_of(DType::F8E4M3), Some(Kind::Fp8));
        assert_eq!(kind_of(DType::BF16), Some(Kind::Bf16));
        for d in [
            DType::F32,
            DType::F16,
            DType::F8E5M2,
            DType::F8E8M0,
            DType::U32,
            DType::I8,
        ] {
            assert!(kind_of(d).is_none(), "{d:?}");
        }
    }

    /// Upstream `modelopt_part_test.zig:30`.
    #[test]
    fn part_a_weight_of_another_dtype_rank_or_width_is_refused_for_every_kind() {
        let e = Error::UnexpectedTensor;
        for kind in [Kind::Nvfp4, Kind::Fp8, Kind::Bf16] {
            for d in [
                DType::U8,
                DType::F8E4M3,
                DType::BF16,
                DType::F32,
                DType::F16,
            ] {
                let ok = match kind {
                    Kind::Nvfp4 => d == DType::U8,
                    Kind::Fp8 => d == DType::F8E4M3,
                    Kind::Bf16 => d == DType::BF16,
                };
                if !ok {
                    assert_eq!(
                        weight_dims(kind, &meta(d, &[8, 32]), Want::default()),
                        Err(e)
                    );
                }
            }
            let d = match kind {
                Kind::Nvfp4 => DType::U8,
                Kind::Fp8 => DType::F8E4M3,
                Kind::Bf16 => DType::BF16,
            };
            assert_eq!(weight_dims(kind, &meta(d, &[256]), Want::default()), Err(e));
            assert_eq!(
                weight_dims(kind, &meta(d, &[2, 8, 32]), Want::default()),
                Err(e)
            );
            assert_eq!(
                weight_dims(kind, &meta(d, &[0, 32]), Want::default()),
                Err(e)
            );
            assert_eq!(
                weight_dims(kind, &meta(d, &[8, 0]), Want::default()),
                Err(e)
            );
            let k: usize = if kind == Kind::Nvfp4 { 64 } else { 32 };
            assert_eq!(
                weight_dims(
                    kind,
                    &meta(d, &[8, 32]),
                    Want {
                        n: Some(9),
                        ..Want::default()
                    }
                ),
                Err(e)
            );
            assert_eq!(
                weight_dims(
                    kind,
                    &meta(d, &[8, 32]),
                    Want {
                        k: Some(k + 16),
                        ..Want::default()
                    }
                ),
                Err(e)
            );
            assert_eq!(
                weight_dims(
                    kind,
                    &meta(d, &[8, 32]),
                    Want {
                        n: Some(8),
                        k: Some(k),
                        ..Want::default()
                    }
                ),
                Ok([8, k])
            );
        }
    }

    /// Upstream `modelopt_part_test.zig:57`.
    #[test]
    fn part_nvfp4_blocks_are_e4m3_n_k_16_nothing_else() {
        let e = Error::UnexpectedTensor;
        assert_eq!(check_blocks(&meta(DType::F8E4M3, &[8, 4]), 8, 64), Ok(()));
        assert_eq!(check_blocks(&meta(DType::U8, &[8, 4]), 8, 64), Err(e));
        assert_eq!(check_blocks(&meta(DType::F32, &[8, 4]), 8, 64), Err(e));
        assert_eq!(check_blocks(&meta(DType::F8E4M3, &[8, 5]), 8, 64), Err(e));
        assert_eq!(check_blocks(&meta(DType::F8E4M3, &[8, 2]), 8, 64), Err(e)); // a group of 32
        assert_eq!(check_blocks(&meta(DType::F8E4M3, &[9, 4]), 8, 64), Err(e));
        assert_eq!(check_blocks(&meta(DType::F8E4M3, &[32]), 8, 64), Err(e));
        assert_eq!(
            check_blocks(&meta(DType::F8E4M3, &[1, 8, 4]), 8, 64),
            Err(e)
        );
        assert_eq!(check_blocks(&meta(DType::F8E4M3, &[8, 2]), 8, 40), Err(e)); // k not whole groups
    }

    static ONE: [u8; 4] = [0x00, 0x00, 0x00, 0x3f]; // 0.5f32
    static TWO: [u8; 4] = [0x00, 0x00, 0x00, 0x40]; // 2.0f32
    static ZERO: [u8; 4] = [0; 4];
    static NAN: [u8; 4] = [0x00, 0x00, 0xc0, 0x7f];
    static ONE_TWO: [u8; 8] = [0x00, 0x00, 0x00, 0x3f, 0x00, 0x00, 0x00, 0x40];
    static CODES: [u8; 8 * 32] = [0x21; 8 * 32];
    static BLOCKS: [u8; 8 * 4] = [0x38; 8 * 4];
    static FP8: [u8; 8 * 64] = [0x40; 8 * 64];
    static BF16: [u8; 8 * 64 * 2] = [0x3f; 8 * 64 * 2];

    static SHAPE_8_32: [usize; 2] = [8, 32];
    static SHAPE_8_4: [usize; 2] = [8, 4];
    static SHAPE_8_64: [usize; 2] = [8, 64];
    static SHAPE_2: [usize; 1] = [2];
    static SHAPE_1: [usize; 1] = [1];
    static SHAPE_1_1: [usize; 2] = [1, 1];
    static SHAPE_RANK0: [usize; 0] = [];

    /// m: NVFP4 with input_scale; f: FP8 with input_scale; b: bf16; s: NVFP4
    /// without input_scale (upstream `modelopt_part_test.zig:79 good`).
    fn good() -> [FixtureEntry<'static>; 12] {
        [
            FixtureEntry {
                name: "m.weight",
                dtype: "U8",
                shape: &SHAPE_8_32,
                bytes: &CODES,
            },
            FixtureEntry {
                name: "m.weight_scale",
                dtype: "F8_E4M3",
                shape: &SHAPE_8_4,
                bytes: &BLOCKS,
            },
            FixtureEntry {
                name: "m.weight_scale_2",
                dtype: "F32",
                shape: &SHAPE_RANK0,
                bytes: &ONE,
            },
            FixtureEntry {
                name: "m.input_scale",
                dtype: "F32",
                shape: &SHAPE_RANK0,
                bytes: &TWO,
            },
            FixtureEntry {
                name: "f.weight",
                dtype: "F8_E4M3",
                shape: &SHAPE_8_64,
                bytes: &FP8,
            },
            FixtureEntry {
                name: "f.weight_scale",
                dtype: "F32",
                shape: &SHAPE_1,
                bytes: &TWO,
            },
            FixtureEntry {
                name: "f.input_scale",
                dtype: "F32",
                shape: &SHAPE_RANK0,
                bytes: &ONE,
            },
            FixtureEntry {
                name: "b.weight",
                dtype: "BF16",
                shape: &SHAPE_8_64,
                bytes: &BF16,
            },
            FixtureEntry {
                name: "s.weight",
                dtype: "U8",
                shape: &SHAPE_8_32,
                bytes: &CODES,
            },
            FixtureEntry {
                name: "s.weight_scale",
                dtype: "F8_E4M3",
                shape: &SHAPE_8_4,
                bytes: &BLOCKS,
            },
            FixtureEntry {
                name: "s.weight_scale_2",
                dtype: "F32",
                shape: &SHAPE_RANK0,
                bytes: &ONE,
            },
            FixtureEntry {
                name: "z.weight",
                dtype: "F32",
                shape: &SHAPE_8_32,
                bytes: &BF16,
            },
        ]
    }

    static NEXT: AtomicUsize = AtomicUsize::new(0);

    /// A checkpoint folder holding `entries` as one file (upstream
    /// `modelopt_part_test.zig:98 Folder`; the port uses a per-folder temp
    /// directory and [`checkpoint_fixture::write`] instead of Zig's
    /// `testing.tmpDir`).
    struct Folder {
        dir: std::path::PathBuf,
        ck: Checkpoint,
    }

    impl Folder {
        fn open(entries: &[FixtureEntry<'_>]) -> Folder {
            let dir = std::env::temp_dir().join(format!(
                "tf-modelopt-part-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            checkpoint_fixture::write(&dir.join("model.safetensors"), entries).unwrap();
            let ck = Checkpoint::open(&dir).unwrap();
            Folder { dir, ck }
        }

        fn close(self) {
            let Folder { dir, ck } = self;
            ck.close();
            let _ = fs::remove_dir_all(&dir);
        }
    }

    /// Upstream `modelopt_part_test.zig:116`.
    #[test]
    fn part_each_kind_read_from_a_file_views_into_the_map_its_scales_and_the_input_scale() {
        let f = Folder::open(&good());
        let m = read(&f.ck, "m", Want::default()).unwrap();
        assert_eq!(m.kind, Kind::Nvfp4);
        assert_eq!([m.n, m.k], [8, 64]);
        assert_eq!(m.scale, 0.5);
        assert_eq!(m.act, Some(2.0));
        assert_eq!(
            m.weight.data.as_ptr(),
            f.ck.get("m.weight").unwrap().data.as_ptr()
        ); // a view, no copy
        assert_eq!(m.blocks.as_ref().unwrap().data, &BLOCKS[..]);
        let fp = read(
            &f.ck,
            "f",
            Want {
                kind: Some(Kind::Fp8),
                n: Some(8),
                k: Some(64),
                act: Act::Required,
                ..Want::default()
            },
        )
        .unwrap();
        assert_eq!(fp.scale, 2.0);
        assert_eq!(fp.act, Some(0.5));
        assert!(fp.blocks.is_none());
        let b = read(&f.ck, "b", Want::default()).unwrap();
        assert_eq!(b.kind, Kind::Bf16);
        assert_eq!(b.scale, 1.0);
        assert!(b.act.is_none() && b.blocks.is_none());
        let s = read(
            &f.ck,
            "s",
            Want {
                kind: Some(Kind::Nvfp4),
                positive: true,
                ..Want::default()
            },
        )
        .unwrap();
        assert!(s.act.is_none());
        let _ = f.ck.get("z.weight").unwrap();
        assert_eq!(f.ck.unused(), 0);
        f.close();
    }

    /// Upstream `modelopt_part_test.zig:141`.
    #[test]
    fn part_act_skip_leaves_input_scale_unread_and_unmarked_required_refuses_a_missing_one_by_name()
    {
        let f = Folder::open(&good());
        let m = read(
            &f.ck,
            "m",
            Want {
                act: Act::Skip,
                ..Want::default()
            },
        )
        .unwrap();
        assert!(m.act.is_none());
        for x in ["f", "b", "s"] {
            let _ = read(
                &f.ck,
                x,
                Want {
                    act: Act::Skip,
                    ..Want::default()
                },
            )
            .unwrap();
        }
        // Upstream checks `used.contains("m.input_scale")` / `"f.input_scale"`
        // and `used.contains("s.weight_scale_2")`. Rust's Checkpoint keeps
        // `used` private, so the same marks are proven by the unused count:
        // both input scales and z.weight are the only three left; fetching the
        // two input scales by name leaves only z.weight, proving
        // s.weight_scale_2 was marked by the reads above.
        assert_eq!(f.ck.unused(), 3);
        let _ = f.ck.get("m.input_scale").unwrap();
        let _ = f.ck.get("f.input_scale").unwrap();
        assert_eq!(f.ck.unused(), 1);
        let mut why = Why::default();
        assert_eq!(
            read_why(
                &f.ck,
                "s",
                Want {
                    act: Act::Required,
                    ..Want::default()
                },
                &mut why
            )
            .err(),
            Some(Error::MissingTensor)
        );
        assert_eq!(why.text(), "s: no input_scale, a ModelOpt part needs it");
        f.close();
    }

    /// `entries` with `name` replaced by `with` (none: dropped)
    /// (upstream `modelopt_part_test.zig:156 edited`).
    fn edited(name: &str, with: Option<FixtureEntry<'static>>) -> [FixtureEntry<'static>; 12] {
        let mut out = good();
        for e in &mut out {
            if e.name == name {
                *e = with.unwrap_or(FixtureEntry {
                    name: "x.unrelated",
                    dtype: "U8",
                    shape: &SHAPE_1,
                    bytes: &CODES[..1],
                });
                return out;
            }
        }
        panic!("no such entry: {name}");
    }

    /// `module` read from `entries` with `want` fails with `err`, the refusal
    /// naming `text` (upstream `modelopt_part_test.zig:166 refused`).
    fn refused(
        entries: [FixtureEntry<'static>; 12],
        module: &str,
        want: Want,
        err: Error,
        text: &str,
    ) {
        let f = Folder::open(&entries);
        let mut why = Why::default();
        assert_eq!(read_why(&f.ck, module, want, &mut why).err(), Some(err));
        assert_eq!(why.text(), text);
        f.close();
    }

    /// Upstream `modelopt_part_test.zig:175`.
    #[test]
    fn part_a_missing_scale_or_weight_is_refused_by_name() {
        refused(
            edited("m.weight_scale", None),
            "m",
            Want::default(),
            Error::MissingTensor,
            "m: no weight_scale, a ModelOpt part needs it",
        );
        refused(
            edited("m.weight_scale_2", None),
            "m",
            Want::default(),
            Error::MissingTensor,
            "m: no weight_scale_2, a ModelOpt part needs it",
        );
        refused(
            edited("f.weight_scale", None),
            "f",
            Want::default(),
            Error::MissingTensor,
            "f: no weight_scale, a ModelOpt part needs it",
        );
        refused(
            good(),
            "q",
            Want::default(),
            Error::MissingTensor,
            "q: no weight, a ModelOpt part needs it",
        );
    }

    /// Upstream `modelopt_part_test.zig:182`.
    #[test]
    fn part_a_wrong_dtype_is_refused_by_name() {
        let e = Error::UnexpectedTensor;
        refused(
            good(),
            "z",
            Want::default(),
            e,
            "z.weight: f32 { 8, 32 }, not a ModelOpt NVFP4, FP8 or bf16 part of [null, null]",
        );
        refused(
            good(),
            "m",
            Want {
                kind: Some(Kind::Fp8),
                ..Want::default()
            },
            e,
            "m.weight: u8 { 8, 32 }, not a ModelOpt fp8 part of [null, null]",
        );
        let bad_blocks = FixtureEntry {
            name: "m.weight_scale",
            dtype: "U8",
            shape: &SHAPE_8_4,
            bytes: &BLOCKS,
        };
        refused(
            edited("m.weight_scale", Some(bad_blocks)),
            "m",
            Want::default(),
            e,
            "m.weight_scale: u8 { 8, 4 }, not a ModelOpt NVFP4, FP8 or bf16 part of [null, null]",
        );
        let bf_scale = FixtureEntry {
            name: "m.weight_scale_2",
            dtype: "BF16",
            shape: &SHAPE_2,
            bytes: &ONE,
        };
        refused(
            edited("m.weight_scale_2", Some(bf_scale)),
            "m",
            Want::default(),
            e,
            "m.weight_scale_2: bf16 { 2 }, expected an F32 scalar",
        );
        let int_scale = FixtureEntry {
            name: "m.weight_scale_2",
            dtype: "I32",
            shape: &SHAPE_RANK0,
            bytes: &ONE,
        };
        let f = Folder::open(&edited("m.weight_scale_2", Some(int_scale)));
        let mut why = Why::default();
        assert_eq!(
            read_why(&f.ck, "m", Want::default(), &mut why).err(),
            Some(e)
        ); // four bytes, one element, not f32
        assert!(why.text().starts_with("m.weight_scale_2: i32 "));
        f.close();
        let bf_act = FixtureEntry {
            name: "f.input_scale",
            dtype: "BF16",
            shape: &SHAPE_2,
            bytes: &ONE,
        };
        refused(
            edited("f.input_scale", Some(bf_act)),
            "f",
            Want::default(),
            e,
            "f.input_scale: bf16 { 2 }, expected an F32 scalar",
        );
    }

    /// Upstream `modelopt_part_test.zig:201`.
    #[test]
    fn part_a_wrong_shape_is_refused_by_name() {
        let e = Error::UnexpectedTensor;
        refused(
            good(),
            "m",
            Want {
                n: Some(16),
                ..Want::default()
            },
            e,
            "m.weight: u8 { 8, 32 }, not a ModelOpt NVFP4, FP8 or bf16 part of [16, null]",
        );
        refused(
            good(),
            "b",
            Want {
                kind: Some(Kind::Bf16),
                k: Some(128),
                ..Want::default()
            },
            e,
            "b.weight: bf16 { 8, 64 }, not a ModelOpt bf16 part of [null, 128]",
        );
        let wide = FixtureEntry {
            name: "m.weight_scale",
            dtype: "F8_E4M3",
            shape: &[4, 8],
            bytes: &BLOCKS,
        };
        refused(
            edited("m.weight_scale", Some(wide)),
            "m",
            Want::default(),
            e,
            "m.weight_scale: f8_e4m3 { 4, 8 }, not a ModelOpt NVFP4, FP8 or bf16 part of [null, null]",
        );
        let pair = FixtureEntry {
            name: "f.weight_scale",
            dtype: "F32",
            shape: &SHAPE_2,
            bytes: &ONE_TWO,
        };
        refused(
            edited("f.weight_scale", Some(pair)),
            "f",
            Want::default(),
            e,
            "f.weight_scale: f32 { 2 }, expected an F32 scalar",
        );
    }

    /// Upstream `modelopt_part_test.zig:211`.
    #[test]
    fn part_positive_refuses_a_zero_or_nan_global_scale_by_name_without_it_they_load() {
        for v in [&ZERO, &NAN] {
            let g = FixtureEntry {
                name: "s.weight_scale_2",
                dtype: "F32",
                shape: &SHAPE_RANK0,
                bytes: v,
            };
            let entries = edited("s.weight_scale_2", Some(g));
            let f = Folder::open(&entries);
            let mut why = Why::default();
            assert_eq!(
                read_why(
                    &f.ck,
                    "s",
                    Want {
                        positive: true,
                        ..Want::default()
                    },
                    &mut why
                )
                .err(),
                Some(Error::UnexpectedTensor)
            );
            assert!(why.text().starts_with("s.weight_scale_2: "));
            assert!(why.text().ends_with(" is not a positive finite scale"));
            let _ = read_why(&f.ck, "s", Want::default(), &mut why).unwrap();
            f.close();
        }
    }

    /// Upstream `modelopt_part_test.zig:226`.
    #[test]
    fn part_rank0_refuses_a_scale_of_shape_1_or_1_1_by_name_the_default_takes_it() {
        for shape in [&SHAPE_1[..], &SHAPE_1_1[..]] {
            for name in ["m.weight_scale_2", "m.input_scale"] {
                let g = FixtureEntry {
                    name,
                    dtype: "F32",
                    shape,
                    bytes: &ONE,
                };
                let f = Folder::open(&edited(name, Some(g)));
                let mut why = Why::default();
                assert_eq!(
                    read_why(
                        &f.ck,
                        "m",
                        Want {
                            scalars: Scalars::Rank0,
                            ..Want::default()
                        },
                        &mut why
                    )
                    .err(),
                    Some(Error::UnexpectedTensor)
                );
                assert!(why.text().starts_with(name));
                assert!(why.text().ends_with("expected an F32 scalar of shape []"));
                let p = read_why(&f.ck, "m", Want::default(), &mut why).unwrap();
                let v = if name.as_bytes()[2] == b'w' {
                    p.scale
                } else {
                    p.act.unwrap()
                };
                assert_eq!(v, 0.5);
                f.close();
            }
        }
        let f = Folder::open(&good());
        let _ = read(
            &f.ck,
            "m",
            Want {
                scalars: Scalars::Rank0,
                ..Want::default()
            },
        )
        .unwrap(); // shape [] passes
        f.close();
    }
}
