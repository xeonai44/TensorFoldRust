//! ModelOpt NVFP4 as stored: e2m1 codes, an E4M3 scale every 16 inputs,
//! one global scale, and the f64 reference.
//!
//! Port of `zig/src/core/quant/nvfp4.zig` (331 lines). The port keeps
//! upstream's arena-owned bytes by leaking the small widened table and the
//! one global scale (documented at each site, as fp8's block scales).

use crate::quant::convert;
use crate::quant::fp8::{self, Store};
use crate::quant::slice::{self, Rank, Span};
use crate::quant::types::{self, DType, Tensor};

/// Inputs one e4m3 scale covers.
pub const GROUP: usize = 16;

/// An e2m1 nibble's value (upstream nvfp4.zig:16 e2m1).
pub fn e2m1(n: u8) -> f64 {
    const MAG: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    (if n & 8 != 0 { -1.0 } else { 1.0 }) * MAG[(n & 7) as usize]
}

/// As stored: `weight` u8 [..., N, K / 2] (even columns low nibbles),
/// `scale` BF16 [..., N, K / 16], one global scale (upstream nvfp4.zig:22
/// Host).
#[derive(Clone, Debug)]
pub struct Host<'a> {
    pub weight: Tensor<'a>,
    pub scale: Tensor<'a>,
    pub global: &'a [f32],
}

/// The NVFP4 refusals (upstream's set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    UnexpectedTensor,
    UnsupportedTables,
    UnevenSplit,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::UnexpectedTensor => "UnexpectedTensor",
            Error::UnsupportedTables => "UnsupportedTables",
            Error::UnevenSplit => "UnevenSplit",
        })
    }
}

impl std::error::Error for Error {}

impl From<types::Error> for Error {
    fn from(_: types::Error) -> Self {
        Error::UnexpectedTensor
    }
}

impl From<slice::UnevenSplit> for Error {
    fn from(_: slice::UnevenSplit) -> Self {
        Error::UnevenSplit
    }
}

/// Why these tensors cannot be this format, or None when they can: checked
/// without a log (upstream nvfp4.zig:33 unfit).
pub fn unfit(w: Tensor<'_>, s: Tensor<'_>, g: Tensor<'_>) -> Option<&'static str> {
    if w.dtype != DType::U8 || w.shape.len() != 2 {
        return Some("an NVFP4 weight is U8 [N, K/2]");
    }
    let n = w.shape[0];
    // checked before any product: an empty tensor's header passes with any
    // width ([0, 2^63] holds no bytes)
    let Some(k) = w.shape[1].checked_mul(2) else {
        return Some("an NVFP4 weight's K is past 2^64");
    };
    if n > u32::MAX as usize || k > u32::MAX as usize {
        return Some("an NVFP4 weight's N and K are each below 2^32");
    }
    if k % 32 != 0 {
        return Some("an NVFP4 weight's K is a multiple of 32 (eights of codes, groups of 16)");
    }
    if s.shape.len() != 2 || s.shape[0] != n {
        return Some("NVFP4 scales are [N, K/16]");
    }
    let Some(sk) = s.shape[1].checked_mul(GROUP) else {
        return Some("NVFP4 scales are [N, K/16]");
    };
    if sk != k {
        return Some("NVFP4 scales are [N, K/16]");
    }
    if numel(&g) != 1 || g.dtype != DType::F32 {
        return Some("NVFP4's second scale is one F32");
    }
    let global = convert::load(DType::F32, g.data, 0);
    if !global.is_finite() || global == 0.0 {
        return Some("NVFP4's second scale is zero, infinite or nan");
    }
    match s.dtype {
        DType::F8E4M3 => {
            for code in &s.data[..numel(&s)] {
                if code & 0x7f == 0x7f {
                    return Some("an NVFP4 scale is E4M3 nan");
                }
            }
        }
        _ => {
            return Some(
                "NVFP4 scales are E4M3, which is what ModelOpt writes and the 16-bit table holds",
            )
        }
    }
    None
}

fn numel(t: &Tensor<'_>) -> usize {
    t.shape.iter().product()
}

/// `key`'s projection as stored, its group table widened; any other dtype,
/// rank or value is refused by name (upstream nvfp4.zig:56 read).
pub fn read<'a, S: Store>(t: &'a S, key: &str) -> Result<Host<'a>, Error> {
    let wn = format!("{key}.weight");
    let sn = format!("{key}.weight_scale");
    let gn = format!("{key}.weight_scale_2");
    let w = t.get(&wn)?;
    let s = t.get(&sn)?;
    let g = t.get(&gn)?;
    if let Some(why) = unfit(w.clone(), s.clone(), g.clone()) {
        return types::refuse(&wn, why).map_err(Error::from);
    }
    let global: &'a [f32] = Box::leak(vec![convert::load(DType::F32, g.data, 0)].into_boxed_slice());
    Ok(Host {
        weight: w,
        scale: widened(&s),
        global,
    })
}

/// The group table as the kernel reads it: E4M3's values as BF16 (exact:
/// three mantissa bits fit seven) (upstream nvfp4.zig:71 widened; the
/// widened table is leaked, upstream's arena owns it).
fn widened(s: &Tensor<'_>) -> Tensor<'static> {
    let out: Vec<u16> = (0..numel(s))
        .map(|i| (fp8::e4m3(s.data[i]) as f32).to_bits().wrapping_shr(16) as u16)
        .collect();
    let bytes: &'static [u8] = Box::leak(
        out.iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>()
            .into_boxed_slice(),
    );
    Tensor {
        dtype: DType::BF16,
        // the source's shape outlives the leaked table inside its store
        shape: Box::leak(s.shape.to_vec().into_boxed_slice()),
        data: bytes,
    }
}

/// The projection's rows (upstream nvfp4.zig:80 rows).
pub fn rows(h: &Host<'_>) -> usize {
    h.weight.shape[0]
}

/// The stored bytes: codes, table and the one global scale (upstream
/// nvfp4.zig:84 bytes).
pub fn bytes(h: &Host<'_>) -> usize {
    h.weight.data.len() + h.scale.data.len() + std::mem::size_of_val(h.global)
}

/// The projection's inputs, K (upstream nvfp4.zig:89 inputs).
fn inputs(h: &Host<'_>) -> usize {
    2 * h.weight.shape[1]
}

/// Columns [from, to) of K, copied: a cut on an even input (a byte of
/// codes) and a group boundary (upstream nvfp4.zig:94 cols; the copies are
/// leaked into upstream's arena role).
fn cols<'a>(p: &Host<'a>, from: usize, to: usize) -> Result<Host<'a>, Error> {
    if from % 2 != 0 || to % 2 != 0 || from % GROUP != 0 || to % GROUP != 0 {
        return Err(Error::UnevenSplit);
    }
    Ok(Host {
        weight: leak_tensor(slice::take_cols(&p.weight, from / 2, to / 2)),
        scale: leak_tensor(slice::take_cols(&p.scale, from / GROUP, to / GROUP)),
        global: p.global,
    })
}

/// The slice's tensor with its bytes leaked to the caller's lifetime (the
/// port's arena role).
fn leak_tensor(s: slice::Sliced<'_>) -> Tensor<'static> {
    let shape: &'static [usize] = Box::leak(s.shape.clone().into_boxed_slice());
    let data: &'static [u8] = match s.data {
        std::borrow::Cow::Owned(v) => Box::leak(v.into_boxed_slice()),
        std::borrow::Cow::Borrowed(b) => Box::leak(b.to_vec().into_boxed_slice()),
    };
    Tensor {
        dtype: s.dtype,
        shape,
        data,
    }
}

/// Both halves along K, copied (K a multiple of 32) (upstream nvfp4.zig:104
/// halves).
pub fn halves<'a>(p: &Host<'a>) -> Result<[Host<'a>; 2], Error> {
    let k = inputs(p);
    if k % 32 != 0 {
        return Err(Error::UnevenSplit);
    }
    Ok([cols(p, 0, k / 2)?, cols(p, k / 2, k)?])
}

pub fn slice_rows<'a>(p: &Host<'a>, spans: &[Span]) -> Result<Host<'a>, Error> {
    Ok(Host {
        weight: leak_tensor(slice::take_rows(&p.weight, spans)),
        scale: leak_tensor(slice::take_rows(&p.scale, spans)),
        global: p.global,
    })
}

pub fn slice_cols<'a>(p: &Host<'a>, r: Rank, what: &str) -> Result<Host<'a>, Error> {
    let width = slice::even(inputs(p), r.world, what)?;
    cols(p, r.rank * width, (r.rank + 1) * width)
}

/// An uploaded projection: the checkpoint's codes and group table on the
/// device, the global scale a number (upstream nvfp4.zig:120 Device).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Device {
    pub weight: types::Buf,
    pub scale: types::Buf,
    pub global: f32,
}

/// The tensors as stored: this format keeps its layout, as MLX's does
/// (upstream nvfp4.zig:123 upload).
pub fn upload<U: types::Uploader>(u: &mut U, h: Host<'_>) -> Result<Device, Box<dyn std::error::Error>> {
    if h.global.len() != 1 {
        // a stack's experts carry a global each
        return Err(types::Error::UnexpectedTensor.into());
    }
    Ok(Device {
        weight: u.put(&h.weight)?,
        scale: u.put(&h.scale)?,
        global: h.global[0],
    })
}

/// What the kernels read of an NVFP4 projection (upstream nvfp4.zig:129
/// Matrix).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Matrix {
    pub codes: u64,
    pub scale: u64,
    pub tables: types::Tables,
    pub global: f32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct View {
    pub n: u32,
    pub k: u32,
    pub matrix: Matrix,
}

impl Default for Matrix {
    fn default() -> Matrix {
        Matrix {
            codes: 0,
            scale: 0,
            tables: types::Tables::F32,
            global: 0.0,
        }
    }
}

fn table_kind(dtype: DType) -> Result<types::Tables, Error> {
    match dtype {
        DType::F32 => Ok(types::Tables::F32),
        DType::BF16 => Ok(types::Tables::Bf16),
        DType::F16 => Ok(types::Tables::F16),
        _ => Err(Error::UnsupportedTables),
    }
}

/// The projection's (N, K) and addresses; a stack is refused: its experts
/// carry a global scale each (upstream nvfp4.zig:143 view).
pub fn view(d: Device, stacked: bool) -> Result<View, Error> {
    if stacked || d.weight.dtype != DType::U8 || d.weight.rank != 2 {
        return Err(Error::UnsupportedTables);
    }
    let Some(k) = d.weight.shape[1].checked_mul(2) else {
        return Err(Error::UnsupportedTables);
    };
    let Some(sk) = d.scale.shape[1].checked_mul(GROUP) else {
        return Err(Error::UnsupportedTables);
    };
    if d.scale.rank != 2 || d.scale.shape[0] != d.weight.shape[0] || sk != k {
        return Err(Error::UnsupportedTables);
    }
    let n = u32::try_from(d.weight.shape[0]).map_err(|_| Error::UnsupportedTables)?;
    let k = u32::try_from(k).map_err(|_| Error::UnsupportedTables)?;
    Ok(View {
        n,
        k,
        matrix: Matrix {
            codes: d.weight.ptr,
            scale: d.scale.ptr,
            tables: table_kind(d.scale.dtype)?,
            global: d.global,
        },
    })
}

/// Weights of a projection: its rows (a stack's leading dimensions folded)
/// by K (upstream nvfp4.zig:156 elements).
pub fn elements(h: &Host<'_>) -> usize {
    numel(&h.weight) * 2
}

/// A group table entry as fp64, in whichever form the host holds it
/// (upstream nvfp4.zig:161 scaleOf).
fn scale_of(h: &Host<'_>, i: usize) -> f64 {
    match h.scale.dtype {
        DType::F8E4M3 => fp8::e4m3(h.scale.data[i]),
        _ => convert::load(h.scale.dtype, h.scale.data, i) as f64,
    }
}

/// fp64 dequantization of every row of `h` (a stack's leading dimensions
/// folded), code * scale * global, into `out` (upstream nvfp4.zig:169
/// reference).
pub fn reference(h: &Host<'_>, out: &mut [f64]) -> Result<(), Error> {
    let rank = h.weight.shape.len();
    if rank < 2
        || h.scale.shape.len() != rank
        || h.weight.dtype != DType::U8
    {
        return Err(Error::UnexpectedTensor);
    }
    if h.scale.dtype != DType::F8E4M3 && !convert::table_dtype(h.scale.dtype) {
        return Err(Error::UnexpectedTensor);
    }
    let n = h.weight.shape[rank - 2];
    let k = h.weight.shape[rank - 1] * 2;
    if n == 0 || k == 0 {
        return Err(Error::UnexpectedTensor);
    }
    for d in 0..rank - 2 {
        if h.weight.shape[d] == 0 || h.weight.shape[d] != h.scale.shape[d] {
            return Err(Error::UnexpectedTensor);
        }
    }
    if h.scale.shape[rank - 2] != n || h.scale.shape[rank - 1] * GROUP != k || out.len() != elements(h)
    {
        return Err(Error::UnexpectedTensor);
    }
    let stack = elements(h) / (n * k);
    if h.global.len() != stack {
        return Err(Error::UnexpectedTensor);
    }
    for e in 0..stack {
        for r in 0..n {
            for c in 0..k {
                let row = e * n + r;
                let byte = h.weight.data[row * (k / 2) + c / 2];
                let nib: u8 = if c & 1 == 0 { byte & 0xF } else { byte >> 4 };
                out[row * k + c] = e2m1(nib)
                    * scale_of(h, row * (k / GROUP) + c / GROUP)
                    * h.global[e] as f64;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_nvfp4_stack_against_hand_decoded_values() {
        // upstream nvfp4.zig:192's test
        let mut codes = [0u8; 2 * 16];
        codes[0] = 0xF2; // column 0: e2m1 2 -> 1.0; column 1: e2m1 0xF -> -6
        codes[8] = 0x07; // column 16: 6
        codes[16 + 15] = 0x30; // expert 1, column 31: e2m1 3 -> 1.5
        let scales = [0x38u8, 0x40, 0x38, 0x30]; // 1, 2 | 1, 0.5
        let global = [0.25f32, 2.0];
        let h = Host {
            weight: Tensor { dtype: DType::U8, shape: &[2, 1, 16], data: &codes },
            scale: Tensor { dtype: DType::F8E4M3, shape: &[2, 1, 2], data: &scales },
            global: &global,
        };
        let mut out = [0f64; 64];
        reference(&h, &mut out).unwrap();
        assert_eq!(out[0], 0.25);
        assert_eq!(out[1], -1.5);
        assert_eq!(out[16], 3.0);
        assert_eq!(out[32 + 31], 1.5);
        assert_eq!(out[2], 0.0);
    }

    #[test]
    fn a_reference_refuses_mismatched_expert_stacks() {
        // upstream nvfp4.zig:214's test
        let codes = [0x22u8; 16];
        let scales = [0x38u8; 2];
        let global = [1f32, 1.0];
        let h = Host {
            weight: Tensor { dtype: DType::U8, shape: &[2, 1, 8], data: &codes },
            scale: Tensor { dtype: DType::F8E4M3, shape: &[1, 1, 1], data: &scales },
            global: &global,
        };
        let mut out = [0f64; 32];
        assert!(matches!(reference(&h, &mut out), Err(Error::UnexpectedTensor)));
    }

    struct Fake<'a> {
        w: Tensor<'a>,
        s: Tensor<'a>,
        g: Tensor<'a>,
    }

    impl<'a> Fake<'a> {
        fn view(&'a self, t: &'a Tensor<'a>) -> Tensor<'a> {
            Tensor {
                dtype: t.dtype,
                shape: t.shape,
                data: t.data,
            }
        }
    }

    impl<'a> Store for Fake<'a> {
        fn get(&self, key: &str) -> Result<Tensor<'_>, types::Error> {
            if key.ends_with(".weight") {
                return Ok(self.view(&self.w));
            }
            if key.ends_with(".weight_scale_2") {
                return Ok(self.view(&self.g));
            }
            if key.ends_with(".weight_scale") {
                return Ok(self.view(&self.s));
            }
            Err(types::Error::UnexpectedTensor)
        }
    }

    #[test]
    fn a_projection_is_read_as_stored_its_e4m3_table_widened_exactly_a_bad_scale_is_unfit() {
        // upstream nvfp4.zig:245's test
        let mut codes = [0u8; 4 * 16];
        codes[0] = 0x21; // row 0, inputs 0 and 1: e2m1 1 (+0.5) and 2 (+1.0)
        let scales = [0x38u8, 0x38, 0x38, 0x38, 0x38, 0x38, 0x38, 0x40]; // [4, 2]: 1s, then 2 in the last row
        let g = [0.5f32];
        let g_bytes: Vec<u8> = g.iter().flat_map(|v| v.to_le_bytes()).collect();
        let t = Fake {
            w: Tensor { dtype: DType::U8, shape: &[4, 16], data: &codes },
            s: Tensor { dtype: DType::F8E4M3, shape: &[4, 2], data: &scales },
            g: Tensor { dtype: DType::F32, shape: &[1], data: &g_bytes },
        };
        assert!(unfit(t.w.clone(), t.s.clone(), t.g.clone()).is_none());
        let h = read(&t, "x").unwrap();
        assert_eq!(h.scale.dtype, DType::BF16);
        assert_eq!(h.global[0], 0.5);
        assert_eq!(rows(&h), 4);
        assert_eq!(bytes(&h), 64 + 8 * 2 + 4);
        let mut out = [0f64; 128];
        reference(&h, &mut out).unwrap();
        assert_eq!(out[0], 0.25);
        assert_eq!(out[1], 0.5);
        assert_eq!(out[2], 0.0);

        let mut nan = scales;
        nan[7] = 0x7f;
        assert!(unfit(t.w.clone(), Tensor { dtype: DType::F8E4M3, shape: &[4, 2], data: &nan }, t.g.clone()).is_some());
        let zero = [0f32];
        let zero_bytes: Vec<u8> = zero.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert!(unfit(t.w.clone(), t.s.clone(), Tensor { dtype: DType::F32, shape: &[1], data: &zero_bytes }).is_some());
        let f32_table = [1f32, 1.0];
        let f32_bytes: Vec<u8> = f32_table.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert!(unfit(t.w.clone(), Tensor { dtype: DType::F32, shape: &[4, 2], data: &f32_bytes }, t.g.clone()).is_some());
        let short = Tensor { dtype: DType::U8, shape: &[4, 8], data: &codes }; // K = 16, but K is a multiple of 32
        assert!(unfit(short, t.s.clone(), t.g.clone()).is_some());
    }

    #[test]
    fn halves_cut_the_codes_on_a_byte_and_the_scales_on_a_group() {
        // upstream nvfp4.zig:282's test
        let codes: Vec<u8> = (0..2 * 32).map(|i| i as u8).collect();
        let scales = [0x38u8; 8]; // [2, 4]
        let g = [1f32];
        let h = Host {
            weight: Tensor { dtype: DType::U8, shape: &[2, 32], data: &codes },
            scale: Tensor { dtype: DType::F8E4M3, shape: &[2, 4], data: &scales },
            global: &g,
        };
        let pair = halves(&h).unwrap();
        assert_eq!(pair[0].weight.data[0..16], codes[0..16]);
        assert_eq!(pair[0].weight.data[16..32], codes[32..48]);
        assert_eq!(pair[1].weight.data[0..16], codes[16..32]);
        assert_eq!(pair[1].weight.data[16..32], codes[48..64]);
        assert_eq!(pair[0].scale.shape[1], 2);
        assert_eq!(elements(&pair[0]), 64);
    }

    #[test]
    fn a_view_is_the_codes_and_tables_addresses_and_the_global_scale_a_stack_is_refused() {
        // upstream nvfp4.zig:304's test
        let d = Device {
            weight: types::Buf { ptr: 4096, len: 64, dtype: DType::U8, rank: 2, shape: [4, 16, 1, 1, 1] },
            scale: types::Buf { ptr: 8192, len: 16, dtype: DType::BF16, rank: 2, shape: [4, 2, 1, 1, 1] },
            global: 0.25,
        };
        let v = view(d, false).unwrap();
        assert_eq!(v.n, 4);
        assert_eq!(v.k, 32);
        assert_eq!(v.matrix.codes, 4096);
        assert_eq!(v.matrix.scale, 8192);
        assert_eq!(v.matrix.tables, types::Tables::Bf16);
        assert_eq!(v.matrix.global, 0.25);
        assert!(matches!(view(d, true), Err(Error::UnsupportedTables)));
        let narrow = Device { scale: types::Buf { shape: [4, 1, 1, 1, 1], ..d.scale }, ..d }; // K/16 of 1 does not cover K = 32
        assert!(matches!(view(narrow, false), Err(Error::UnsupportedTables)));
    }

    #[test]
    fn a_stack_of_experts_is_refused_a_global_scale_is_one_a_projection() {
        // upstream nvfp4.zig:323's test
        let codes = [0u8; 2 * 8 * 16];
        let scales = [0x38u8; 2 * 8 * 2];
        let g = [1f32, 1.0];
        let g_bytes: Vec<u8> = g.iter().flat_map(|v| v.to_le_bytes()).collect();
        let w: Tensor = Tensor { dtype: DType::U8, shape: &[2, 8, 16], data: &codes };
        let s: Tensor = Tensor { dtype: DType::F8E4M3, shape: &[2, 8, 2], data: &scales };
        let gg: Tensor = Tensor { dtype: DType::F32, shape: &[2], data: &g_bytes };
        assert!(unfit(w, s, gg).is_some());
    }
}
