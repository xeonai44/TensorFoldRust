//! Plain or CSF-compressed ModelOpt scales and packed codes, materialized only
//! for one tensor-parallel rectangle.
//!
//! Port of `zig/src/core/nvfp4_slice.zig` (119 lines). This reads the four
//! checkpoint tensors a module stores, validates their geometry, and copies or
//! decodes just the requested rank-local bytes.
//!
//! Adaptations from upstream:
//! - Zig's `ckpt.Tensor` becomes the port's borrowed
//!   [`tensorfold_safetensors::Tensor`] (`shape: &[usize]`, `data: &[u8]`), so
//!   [`Scales`] and [`Source`] borrow rather than copy their header shape.
//! - [`dimensions`] and [`shapes`] take `&Source` (upstream takes `Source` by
//!   value, which is auto-copied in Zig); [`slice`] takes `&Source` too.
//! - No allocator argument remains: [`Linear`] owns `Vec<u8>` outputs and
//!   needs no explicit `deinit` (dropping frees both buffers). Allocation
//!   failure is Rust's aborting `Vec` path rather than an `OutOfMemory` error.
//! - Arithmetic products and sums are checked; an overflow refuses as
//!   [`Error::BadNvfp4`] instead of trapping.
//! - The 512-byte name buffer is kept: a name longer than it refuses as
//!   [`Error::NoSpaceLeft`], matching upstream's `bufPrint`.
//! - Upstream's untyped checkpoint errors are kept as
//!   [`Error::Checkpoint`]; the CSF plane's errors stay [`Error::Csf`].

use crate::checkpoint::{Checkpoint, CheckpointError};
use crate::nvfp4_csf as csf;
use crate::quant::nvfp4;
use crate::quant::slice::Span;
use tensorfold_safetensors::{DType, Tensor};

/// Upstream's 512-byte name buffer (`nvfp4_slice.zig:96`).
const NAME_BUF: usize = 512;

/// Why a module's tensors or a slice request are refused: upstream's
/// `error.BadNvfp4`, `error.BadNvfp4Slice`, the name buffer's `NoSpaceLeft`,
/// the CSF plane's [`csf::Error`]s, and the checkpoint's own lookup refusals.
///
/// Upstream: `nvfp4_slice.zig:29,39,61,90,95` (`!Dims`, `!Linear`, `!void`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// The tensors are not plain or CSF-compressed ModelOpt NVFP4.
    BadNvfp4,
    /// The requested row or input rectangle is out of bounds or cuts a group.
    BadNvfp4Slice,
    /// A formed tensor name does not fit upstream's 512-byte buffer.
    NoSpaceLeft,
    /// The CSF plane streams fail their geometry, extent, base or exception
    /// validation, or a decode rectangle is refused.
    Csf(csf::Error),
    /// A checkpoint name is missing or its lookup is refused.
    Checkpoint(CheckpointError),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::BadNvfp4 => f.write_str("BadNvfp4"),
            Error::BadNvfp4Slice => f.write_str("BadNvfp4Slice"),
            Error::NoSpaceLeft => f.write_str("NoSpaceLeft"),
            Error::Csf(e) => write!(f, "{e}"),
            Error::Checkpoint(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Csf(e) => Some(e),
            Error::Checkpoint(e) => Some(e),
            _ => None,
        }
    }
}

impl From<csf::Error> for Error {
    fn from(e: csf::Error) -> Error {
        Error::Csf(e)
    }
}

impl From<CheckpointError> for Error {
    fn from(e: CheckpointError) -> Error {
        Error::Checkpoint(e)
    }
}

/// A module's scale tensors: a plain E4M3 scale matrix, or its byte-window4
/// CSF fixed stream and sorted exception words.
///
/// Upstream: `nvfp4_slice.zig:9  pub const Scales`.
#[derive(Clone, Debug)]
pub enum Scales<'a> {
    /// `weight_scale`: F8_E4M3 `[n, k / 16]`.
    Plain(Tensor<'a>),
    /// `weight_scale.nvfp4_csf_fixed` and `..._exceptions`.
    Csf {
        fixed: Tensor<'a>,
        exceptions: Tensor<'a>,
    },
}

/// One module's stored tensors and optional calibration scale.
///
/// Upstream: `nvfp4_slice.zig:10  pub const Source`.
#[derive(Clone, Debug)]
pub struct Source<'a> {
    pub weight: Tensor<'a>,
    pub scales: Scales<'a>,
    pub global: Tensor<'a>,
    pub input: Option<Tensor<'a>>,
}

/// A projection's logical `[n, k]` dimensions, with `k` in inputs rather than
/// packed code bytes.
///
/// Upstream: `nvfp4_slice.zig:11  pub const Dims`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dims {
    pub n: usize,
    pub k: usize,
}

/// Owned rank-local bytes: low-even FP4 nibbles, row-major E4M3 scales and the
/// unchanged FP32 global scale.
///
/// Upstream: `nvfp4_slice.zig:14  pub const Linear`. Upstream's `deinit`
/// (`nvfp4_slice.zig:21  pub fn deinit`) frees the two buffers; the port's
/// `Vec`s free on drop.
#[derive(Clone, Debug, PartialEq)]
pub struct Linear {
    pub n: usize,
    pub k: usize,
    /// `[n, k / 2]`: input `2j` in byte `j`'s low nibble, `2j + 1` in its high.
    pub codes: Vec<u8>,
    /// `[n, k / 16]` E4M3 scales, row-major.
    pub scales: Vec<u8>,
    /// The stored `weight_scale_2` bits as an `f32`, unchanged.
    pub global: f32,
}

/// Validate a projection's original geometry before allocating rank-local
/// storage.
///
/// Upstream: `nvfp4_slice.zig:29  pub fn dimensions`.
///
/// # Errors
/// [`Error::BadNvfp4`] for tensor metadata outside the ModelOpt rules, a
/// checkpoint-refused name, or [`Error::Csf`] when a compressed plane's
/// geometry or streams fail validation.
pub fn dimensions(source: &Source<'_>) -> Result<Dims, Error> {
    let d = shapes(source)?;
    match &source.scales {
        Scales::Plain(_) => {}
        Scales::Csf { fixed, exceptions } => {
            csf::Plane::init(d.n, d.k / nvfp4::GROUP, fixed.data, exceptions.data)?;
        }
    }
    Ok(d)
}

/// Dimensions without reading a byte: shapes, dtypes and lengths only (the
/// CSF planes' contents left unchecked).
///
/// Upstream: `nvfp4_slice.zig:39  pub fn shapes`.
///
/// # Errors
/// [`Error::BadNvfp4`] for any dtype, rank, length, scalar or fixed-stream
/// shape outside the model's rule.
pub fn shapes(source: &Source<'_>) -> Result<Dims, Error> {
    let w = &source.weight;
    if w.rank() != 2 || w.dtype != DType::U8 || w.shape[0] == 0 || w.shape[1] == 0 {
        return Err(Error::BadNvfp4);
    }
    let k = w.shape[1].checked_mul(2).ok_or(Error::BadNvfp4)?;
    let count = w.shape[0].checked_mul(w.shape[1]).ok_or(Error::BadNvfp4)?;
    if w.data.len() != count || k % 16 != 0 {
        return Err(Error::BadNvfp4);
    }
    let d = Dims { n: w.shape[0], k };
    if !scalar(&source.global) {
        return Err(Error::BadNvfp4);
    }
    if let Some(a) = &source.input
        && !scalar(a)
    {
        return Err(Error::BadNvfp4);
    }
    match &source.scales {
        Scales::Plain(s) => {
            let shape = [d.n, d.k / nvfp4::GROUP];
            if !s.is(DType::F8E4M3, &shape) || s.data.len() != count / 8 {
                return Err(Error::BadNvfp4);
            }
        }
        Scales::Csf { fixed, exceptions } => {
            if exceptions.dtype != DType::U32 || exceptions.rank() != 1 {
                return Err(Error::BadNvfp4);
            }
            if exceptions.shape[0] > usize::MAX / 4
                || exceptions.data.len() != exceptions.shape[0] * 4
            {
                return Err(Error::BadNvfp4);
            }
            let stride = 8usize
                .checked_mul(d.k / nvfp4::GROUP)
                .and_then(|n| n.checked_add(16))
                .ok_or(Error::BadNvfp4)?;
            let shape = [d.n / 16, stride];
            if !fixed.is(DType::U8, &shape) {
                return Err(Error::BadNvfp4);
            }
        }
    }
    Ok(d)
}

/// Rows and input channels are logical weight axes; input cuts must preserve
/// complete groups of 16.
///
/// Upstream: `nvfp4_slice.zig:61  pub fn slice`.
///
/// # Errors
/// [`Error::BadNvfp4`] or [`Error::Csf`] from [`dimensions`],
/// [`Error::BadNvfp4Slice`] for an empty, reversed or out-of-range rectangle
/// or an input cut not on a 16-input group boundary, and [`Error::Csf`] if
/// decoding the plane refuses the slice.
pub fn slice(source: &Source<'_>, rows: Span, inputs: Span) -> Result<Linear, Error> {
    let d = dimensions(source)?;
    if rows.from >= rows.to || rows.to > d.n || inputs.from >= inputs.to || inputs.to > d.k {
        return Err(Error::BadNvfp4Slice);
    }
    if inputs.from % 16 != 0 || inputs.to % 16 != 0 {
        return Err(Error::BadNvfp4Slice);
    }
    let n = rows.to - rows.from;
    let k = inputs.to - inputs.from;
    let row_codes = k / 2;
    let mut codes = vec![0u8; n * row_codes];
    for row in 0..n {
        let begin = (rows.from + row) * (d.k / 2) + inputs.from / 2;
        codes[row * row_codes..][..row_codes]
            .copy_from_slice(&source.weight.data[begin..][..row_codes]);
    }
    let row_scales = k / nvfp4::GROUP;
    let mut scales = vec![0u8; n * row_scales];
    match &source.scales {
        Scales::Plain(s) => {
            for row in 0..n {
                let begin = (rows.from + row) * (d.k / nvfp4::GROUP) + inputs.from / nvfp4::GROUP;
                scales[row * row_scales..][..row_scales]
                    .copy_from_slice(&s.data[begin..][..row_scales]);
            }
        }
        Scales::Csf { fixed, exceptions } => {
            let plane = csf::Plane::init(d.n, d.k / nvfp4::GROUP, fixed.data, exceptions.data)?;
            plane.decode(
                &mut scales,
                rows.from,
                n,
                inputs.from / nvfp4::GROUP,
                row_scales,
            )?;
        }
    }
    let global = f32::from_le_bytes(
        source
            .global
            .data
            .get(..4)
            .ok_or(Error::BadNvfp4)?
            .try_into()
            .map_err(|_| Error::BadNvfp4)?,
    );
    Ok(Linear {
        n,
        k,
        codes,
        scales,
        global,
    })
}

/// Read exact stored tensors, consuming optional calibration and refusing
/// ambiguous plain/compressed scales.
///
/// Upstream: `nvfp4_slice.zig:90  pub fn read`.
///
/// # Errors
/// [`stored`]'s refusals, then [`slice`]'s.
pub fn read(ck: &Checkpoint, module: &str, rows: Span, inputs: Span) -> Result<Linear, Error> {
    let source = stored(ck, module)?;
    slice(&source, rows, inputs)
}

/// A module's tensors as `read` takes and refuses them, unchecked until
/// [`dimensions`]; borrowed from `ck` until release.
///
/// Upstream: `nvfp4_slice.zig:95  pub fn stored`.
///
/// # Errors
/// [`Error::NoSpaceLeft`] when a formed name exceeds the 512-byte buffer,
/// [`Error::Checkpoint`] for an absent tensor or checkpoint lookup refusal,
/// and [`Error::BadNvfp4`] when both plain and CSF scales are present, or
/// neither is, or the CSF fixed/exceptions pair is incomplete.
pub fn stored<'a>(ck: &'a Checkpoint, module: &str) -> Result<Source<'a>, Error> {
    let weight_name = name(module, "weight")?;
    let w = ck.get(&weight_name)?;
    let global_name = name(module, "weight_scale_2")?;
    let g = ck.get(&global_name)?;
    let input_name = name(module, "input_scale")?;
    let a = if ck.has(&input_name) {
        Some(ck.get(&input_name)?)
    } else {
        None
    };
    let fixed_name = name(module, "weight_scale.nvfp4_csf_fixed")?;
    let fixed = if ck.has(&fixed_name) {
        Some(ck.get(&fixed_name)?)
    } else {
        None
    };
    let exception_name = name(module, "weight_scale.nvfp4_csf_exceptions")?;
    let exceptions = if ck.has(&exception_name) {
        Some(ck.get(&exception_name)?)
    } else {
        None
    };
    if fixed.is_some() != exceptions.is_some() {
        return Err(Error::BadNvfp4);
    }
    let plain_name = name(module, "weight_scale")?;
    let plain = ck.has(&plain_name);
    if plain == fixed.is_some() {
        return Err(Error::BadNvfp4);
    }
    let scales = if plain {
        Scales::Plain(ck.get(&plain_name)?)
    } else {
        let (Some(fixed), Some(exceptions)) = (fixed, exceptions) else {
            return Err(Error::BadNvfp4);
        };
        Scales::Csf { fixed, exceptions }
    };
    Ok(Source {
        weight: w,
        scales,
        global: g,
        input: a,
    })
}

/// One fp32 scalar: shape `[]` or `[1]`, four bytes.
///
/// Upstream: `nvfp4_slice.zig:113  fn scalar`.
fn scalar(t: &Tensor<'_>) -> bool {
    t.dtype == DType::F32
        && t.data.len() == 4
        && (t.rank() == 0 || (t.rank() == 1 && t.shape[0] == 1))
}

/// `{module}.{tail}` as upstream's `bufPrint` into `[512]u8` spells it; a name
/// longer than the buffer refuses with [`Error::NoSpaceLeft`].
fn name(module: &str, tail: &str) -> Result<String, Error> {
    let len = module.len() + 1 + tail.len();
    if len > NAME_BUF {
        return Err(Error::NoSpaceLeft);
    }
    let mut out = String::with_capacity(len);
    out.push_str(module);
    out.push('.');
    out.push_str(tail);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::Checkpoint;
    use crate::checkpoint_fixture::{self, Entry};
    use crate::nvfp4_csf as csf;
    use crate::quant::nvfp4 as quant_nvfp4;
    use std::fs;
    use tensorfold_safetensors::{DType, Tensor};

    /// Upstream `nvfp4_slice_test.zig:9`'s fixture: 16 rows by 64 inputs, with
    /// an ordinary plain scale matrix that matches its CSF stream and one
    /// exception at row 0, column 3.
    struct Fixture {
        codes: [u8; 512],
        scales: [u8; 64],
        fixed: [u8; 48],
        exceptions: [u8; 4],
        global: [u8; 4],
    }

    impl Fixture {
        fn init() -> Fixture {
            let mut f = Fixture {
                codes: [0; 512],
                scales: [0; 64],
                fixed: [0; 48],
                exceptions: [3, 0, 0, 0x40],
                global: 0.25f32.to_le_bytes(),
            };
            for (i, b) in f.codes.iter_mut().enumerate() {
                *b = (i * 29 + 3) as u8;
            }
            for row in 0..16 {
                let base = 0x30 + (row % 8) as u8;
                f.fixed[row] = base;
                f.fixed[16 + row * 2] = 0x10;
                f.fixed[17 + row * 2] = 0x32;
                for column in 0..4 {
                    f.scales[row * 4 + column] = base + column as u8;
                }
            }
            f.scales[3] = 0x40;
            f
        }

        fn source(&self, compressed: bool) -> Source<'_> {
            let scales = if compressed {
                Scales::Csf {
                    fixed: Tensor {
                        dtype: DType::U8,
                        shape: &[1, 48],
                        data: &self.fixed,
                    },
                    exceptions: Tensor {
                        dtype: DType::U32,
                        shape: &[1],
                        data: &self.exceptions,
                    },
                }
            } else {
                Scales::Plain(Tensor {
                    dtype: DType::F8E4M3,
                    shape: &[16, 4],
                    data: &self.scales,
                })
            };
            Source {
                weight: Tensor {
                    dtype: DType::U8,
                    shape: &[16, 32],
                    data: &self.codes,
                },
                scales,
                global: Tensor {
                    dtype: DType::F32,
                    shape: &[],
                    data: &self.global,
                },
                input: None,
            }
        }
    }

    fn reference(linear: &Linear, out: &mut [f64]) {
        let weight_shape = [linear.n, linear.k / 2];
        let scale_shape = [linear.n, linear.k / 16];
        let host = quant_nvfp4::Host {
            weight: Tensor {
                dtype: DType::U8,
                shape: &weight_shape,
                data: &linear.codes,
            },
            scale: Tensor {
                dtype: DType::F8E4M3,
                shape: &scale_shape,
                data: &linear.scales,
            },
            global: std::slice::from_ref(&linear.global),
        };
        quant_nvfp4::reference(&host, out).expect("reference");
    }

    /// Mirrors `nvfp4_slice_test.zig:57`: plain and compressed rows/columns
    /// preserve every FP64 decoded value.
    #[test]
    fn plain_and_compressed_rows_columns_preserve_every_fp64_decoded_value() {
        let f = Fixture::init();
        let whole = slice(
            &f.source(false),
            Span { from: 0, to: 16 },
            Span { from: 0, to: 64 },
        )
        .unwrap();
        let mut expected = [0f64; 1024];
        reference(&whole, &mut expected);
        for compressed in [false, true] {
            for axis in 0..2 {
                for rank in 0..2 {
                    let r0 = if axis == 0 { rank * 8 } else { 0 };
                    let rn: usize = if axis == 0 { 8 } else { 16 };
                    let c0 = if axis == 1 { rank * 32 } else { 0 };
                    let cn: usize = if axis == 1 { 32 } else { 64 };
                    let part = slice(
                        &f.source(compressed),
                        Span {
                            from: r0,
                            to: r0 + rn,
                        },
                        Span {
                            from: c0,
                            to: c0 + cn,
                        },
                    )
                    .unwrap();
                    assert_eq!(part.n, rn);
                    assert_eq!(part.k, cn);
                    assert_eq!(part.global.to_bits(), 0.25f32.to_bits());
                    // The copied nibbles and scales are the exact source bytes.
                    for row in 0..rn {
                        let code_begin = (r0 + row) * 32 + c0 / 2;
                        assert_eq!(
                            &part.codes[row * (cn / 2)..][..cn / 2],
                            &f.codes[code_begin..][..cn / 2]
                        );
                        let scale_begin = (r0 + row) * 4 + c0 / 16;
                        assert_eq!(
                            &part.scales[row * (cn / 16)..][..cn / 16],
                            &f.scales[scale_begin..][..cn / 16]
                        );
                    }
                    let mut out = [0f64; 512];
                    reference(&part, &mut out);
                    for row in 0..rn {
                        assert_eq!(
                            &expected[(r0 + row) * 64 + c0..][..cn],
                            &out[row * cn..][..cn]
                        );
                    }
                }
            }
        }
    }

    /// Mirrors `nvfp4_slice_test.zig:79`: bad compressed tensor metadata and
    /// cuts cannot become a rank projection.
    #[test]
    fn bad_compressed_tensor_metadata_and_cuts_cannot_become_a_rank_projection() {
        let mut f = Fixture::init();
        assert_eq!(shapes(&f.source(true)), Ok(Dims { n: 16, k: 64 }));
        assert_eq!(dimensions(&f.source(true)), Ok(Dims { n: 16, k: 64 }));

        let mut source = f.source(true);
        if let Scales::Csf { exceptions, .. } = &mut source.scales {
            exceptions.dtype = DType::I32;
        }
        assert_eq!(dimensions(&source), Err(Error::BadNvfp4));

        let mut source = f.source(true);
        if let Scales::Csf { fixed, .. } = &mut source.scales {
            let data = fixed.data;
            *fixed = Tensor {
                dtype: DType::U8,
                shape: &[1, 47],
                data,
            };
        }
        assert_eq!(dimensions(&source), Err(Error::BadNvfp4));

        let mut source = f.source(false);
        source.global.dtype = DType::BF16;
        assert_eq!(dimensions(&source), Err(Error::BadNvfp4));

        // `shapes` leaves the CSF plane's contents unchecked; `dimensions`
        // validates them through the codec.
        f.fixed[0] = 241;
        assert_eq!(shapes(&f.source(true)), Ok(Dims { n: 16, k: 64 }));
        assert_eq!(
            dimensions(&f.source(true)),
            Err(Error::Csf(csf::Error::BadFixedStream))
        );
        f.fixed[0] = 0x30;

        assert_eq!(
            slice(
                &f.source(true),
                Span { from: 0, to: 17 },
                Span { from: 0, to: 64 }
            ),
            Err(Error::BadNvfp4Slice)
        );
        assert_eq!(
            slice(
                &f.source(true),
                Span { from: 8, to: 8 },
                Span { from: 0, to: 64 }
            ),
            Err(Error::BadNvfp4Slice)
        );
        assert_eq!(
            slice(
                &f.source(true),
                Span { from: 0, to: 16 },
                Span { from: 1, to: 32 }
            ),
            Err(Error::BadNvfp4Slice)
        );
    }

    /// Mirrors `nvfp4_slice_test.zig:97`: allocation failures free every
    /// rank-local buffer.
    ///
    /// Adapted to safe Rust: allocation failure aborts instead of returning
    /// `OutOfMemory`, so there is no failing allocator to inject. The walk
    /// keeps upstream's three-pass success path over an owned `Linear`,
    /// checking exact buffer lengths, bytes and independent storage on each
    /// pass and letting `Drop` free both buffers (no explicit `deinit`).
    #[test]
    fn allocation_failures_free_every_rank_local_buffer() {
        let f = Fixture::init();
        let mut expected_codes = Vec::with_capacity(16 * 16);
        let mut expected_scales = Vec::with_capacity(16 * 2);
        for row in 0..16 {
            expected_codes.extend_from_slice(&f.codes[row * 32..][..16]);
            expected_scales.extend_from_slice(&f.scales[row * 4..][..2]);
        }
        for _fail_at in 0..3 {
            let owned = slice(
                &f.source(true),
                Span { from: 0, to: 16 },
                Span { from: 0, to: 32 },
            )
            .unwrap();
            assert_eq!(owned.codes.len(), 16 * 16);
            assert_eq!(owned.scales.len(), 16 * 2);
            assert_eq!(owned.codes, expected_codes);
            assert_eq!(owned.scales, expected_scales);
            assert_ne!(owned.codes.as_ptr(), f.codes.as_ptr());
            assert_ne!(owned.scales.as_ptr(), f.scales.as_ptr());
        }
    }

    /// A per-process fixture directory: another run's test binary must not
    /// share it.
    fn fixture_dir(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("tf-core-nvfp4-slice-{name}-{}", std::process::id()))
    }

    /// Mirrors `nvfp4_slice_test.zig:110`: checkpoint reading consumes CSF
    /// streams and preserves optional calibration.
    ///
    /// The port writes the same five tensors through `checkpoint_fixture`
    /// instead of upstream's literal header string; the entry order and data
    /// offsets (0..512, 512..560, 560..564, 564..568, 568..572) match.
    #[test]
    fn checkpoint_reading_consumes_csf_streams_and_preserves_optional_calibration() {
        let f = Fixture::init();
        let dir = fixture_dir("read");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let entries = [
            Entry {
                name: "l.weight",
                dtype: "U8",
                shape: &[16, 32],
                bytes: &f.codes,
            },
            Entry {
                name: "l.weight_scale.nvfp4_csf_fixed",
                dtype: "U8",
                shape: &[1, 48],
                bytes: &f.fixed,
            },
            Entry {
                name: "l.weight_scale.nvfp4_csf_exceptions",
                dtype: "U32",
                shape: &[1],
                bytes: &f.exceptions,
            },
            Entry {
                name: "l.weight_scale_2",
                dtype: "F32",
                shape: &[],
                bytes: &f.global,
            },
            Entry {
                name: "l.input_scale",
                dtype: "F32",
                shape: &[1],
                bytes: &f.global,
            },
        ];
        checkpoint_fixture::write(&dir.join("model.safetensors"), &entries).unwrap();
        let ck = Checkpoint::open(&dir).unwrap();
        let part = read(
            &ck,
            "l",
            Span { from: 8, to: 16 },
            Span { from: 32, to: 64 },
        )
        .unwrap();
        assert_eq!(ck.unused(), 0);
        assert_eq!(part.n, 8);
        assert_eq!(part.k, 32);
        assert_eq!(part.global.to_bits(), 0.25f32.to_bits());
        for r in 0..8 {
            assert_eq!(
                &part.scales[r * 2..][..2],
                &f.scales[(8 + r) * 4 + 2..][..2]
            );
            assert_eq!(
                &part.codes[r * 16..][..16],
                &f.codes[(8 + r) * 32 + 16..][..16]
            );
        }
        ck.close();
        let _ = fs::remove_dir_all(&dir);
    }
}
