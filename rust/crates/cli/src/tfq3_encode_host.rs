//! Pure-host TFQ3 encoder: deterministic PWV3 v3 tables, 2D FWHT-128,
//! TFPN v3 headers/records and the transactional dense conversion.
//!
//! Port of `zig/src/cli/tfq3_encode.zig` (549 lines). All allocator and
//! `std.Io` handles are Rust's safe `std` equivalents; there is no device,
//! network, mmap or unsafe code. The conversion refuses any matrix whose
//! dimensions are not multiples of 128 and any extension not in {3, 4, 5},
//! returning a named error instead of trapping (upstream relies on its
//! callers for those preconditions).

use std::fs::File;
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crate::tfq3_encode_output as output;
use crate::tfq3_encode_safetensors as st;

pub use tensorfold_core::tfq3_format::{MAGIC_NONMOE as MAGIC_TFPN, MAGIC_TABLES as MAGIC_PWV3};

/// PWV3 file magic (`tfq3_encode.zig:6  pub const magic_pwv3`).
pub const MAGIC_PWV3_U32: u32 = 0x3356_5750;
/// TFPN file magic (`tfq3_encode.zig:7  pub const magic_tfpn`).
pub const MAGIC_TFPN_U32: u32 = 0x4E50_4654;
/// Wire format version (`tfq3_encode.zig:8  pub const format_ver`).
pub const FORMAT_VER: u32 = 3;
/// Section alignment (`tfq3_encode.zig:9  pub const align_16k`).
pub const ALIGN_16K: usize = 16384;

/// The padded flag (`tfq3_encode.zig:11  pub const flag_padded`).
pub const FLAG_PADDED: u32 = 1 << 0;
/// The vision flag (`tfq3_encode.zig:12  pub const flag_vision`).
pub const FLAG_VISION: u32 = 1 << 1;
/// The drafter flag (`tfq3_encode.zig:13  pub const flag_drafter`).
pub const FLAG_DRAFTER: u32 = 1 << 2;
/// The embedding flag (`tfq3_encode.zig:14  pub const flag_embed`).
pub const FLAG_EMBED: u32 = 1 << 3;

/// The table file's full padded size (`tfq3_encode.zig:27  pub const PwV3Tables`).
pub const PWV3_TABLES_BYTES: usize = 16384;
/// The table region before its padding (`tfq3_encode.zig:45  pad1`).
pub const PWV3_PAD1_BYTES: usize = 16384 - 10816;

/// Conversion options.
///
/// Upstream: `tfq3_encode.zig:16  pub const EncodeOptions`.
#[derive(Clone, Debug, PartialEq)]
pub struct EncodeOptions {
    pub src_dir: String,
    pub out_dir: String,
    pub bits: u32,
    pub head_bits: u32,
    pub target_gib: f64,
    pub quantize_vision: bool,
    pub quantize_drafter: bool,
    pub quantize_embed: bool,
}

impl Default for EncodeOptions {
    fn default() -> Self {
        EncodeOptions {
            src_dir: String::new(),
            out_dir: String::new(),
            bits: 4,
            head_bits: 4,
            target_gib: 0.0,
            quantize_vision: false,
            quantize_drafter: false,
            quantize_embed: false,
        }
    }
}

/// The deterministic 16 KiB PWV3 v3 Max-Lloyd Gaussian codebook table.
///
/// Upstream: `tfq3_encode.zig:27  pub const PwV3Tables` (16384 bytes).
#[derive(Clone, Debug)]
pub struct PwV3Tables {
    pub magic: u32,
    pub version: u32,
    pub a3: f32,
    pub b3: f32,
    pub a4: f32,
    pub b4: f32,
    pub a5: f32,
    pub b5: f32,
    pub row_sign_magic: u32,
    pub row_sign_encoding: u32,
    pub pad0: [u32; 6],
    pub lut3: [u32; 256],
    pub lut4: [u32; 1024],
    pub lut5: [u32; 1024],
    pub c64_3: [[u16; 4]; 64],
    pub c64_4: [[u16; 4]; 64],
    pub c64_5: [[u16; 4]; 64],
    pub pad1: [u8; PWV3_PAD1_BYTES],
}

impl PwV3Tables {
    /// A zeroed table with every field at its wire default.
    ///
    /// Upstream: `tfq3_encode.zig:152  var t: PwV3Tables = std.mem.zeroes`.
    #[must_use]
    pub fn zeroed() -> Self {
        PwV3Tables {
            magic: 0,
            version: 0,
            a3: 0.0,
            b3: 0.0,
            a4: 0.0,
            b4: 0.0,
            a5: 0.0,
            b5: 0.0,
            row_sign_magic: 0,
            row_sign_encoding: 0,
            pad0: [0; 6],
            lut3: [0; 256],
            lut4: [0; 1024],
            lut5: [0; 1024],
            c64_3: [[0; 4]; 64],
            c64_4: [[0; 4]; 64],
            c64_5: [[0; 4]; 64],
            pad1: [0; PWV3_PAD1_BYTES],
        }
    }

    /// The exact little-endian 16 KiB file image.
    ///
    /// Upstream: `tfq3_encode.zig:536  writeFile(... pw_v3_tables.bin,
    /// std.mem.asBytes(&tbl))` and the `comptime` offsets at `:73-78`.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(PWV3_TABLES_BYTES);
        out.extend_from_slice(&self.magic.to_le_bytes());
        out.extend_from_slice(&self.version.to_le_bytes());
        for v in [self.a3, self.b3, self.a4, self.b4, self.a5, self.b5] {
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        out.extend_from_slice(&self.row_sign_magic.to_le_bytes());
        out.extend_from_slice(&self.row_sign_encoding.to_le_bytes());
        for v in self.pad0 {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for v in self.lut3 {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for v in self.lut4 {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for v in self.lut5 {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for table in [&self.c64_3, &self.c64_4, &self.c64_5] {
            for row in table {
                for v in row {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        out.extend_from_slice(&self.pad1);
        debug_assert_eq!(out.len(), PWV3_TABLES_BYTES);
        out
    }
}

/// One TFPN v3 shard header (64 bytes).
///
/// Upstream: `tfq3_encode.zig:48  pub const TfpnHeader`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TfpnHeader {
    pub magic: u32,
    pub version: u32,
    pub num_tensors: u32,
    pub pad0: u32,
    pub off_meta: u64,
    pub off_scales: u64,
    pub off_weights: u64,
    pub total_scale_halfs: u64,
    pub total_weight_words: u64,
    pub pad1: u64,
}

impl TfpnHeader {
    /// The record's fixed byte length.
    pub const SIZE: usize = 64;

    /// The exact little-endian 64-byte image.
    ///
    /// Upstream: `tfq3_encode.zig:48  pub const TfpnHeader` (`extern struct`,
    /// writes at `:384`). Explicit little-endian accesses replace the native
    /// layout cast.
    #[must_use]
    pub fn to_bytes(&self) -> [u8; Self::SIZE] {
        let mut out = [0u8; Self::SIZE];
        put_u32(&mut out, 0, self.magic);
        put_u32(&mut out, 4, self.version);
        put_u32(&mut out, 8, self.num_tensors);
        put_u32(&mut out, 12, self.pad0);
        put_u64(&mut out, 16, self.off_meta);
        put_u64(&mut out, 24, self.off_scales);
        put_u64(&mut out, 32, self.off_weights);
        put_u64(&mut out, 40, self.total_scale_halfs);
        put_u64(&mut out, 48, self.total_weight_words);
        put_u64(&mut out, 56, self.pad1);
        out
    }

    /// Reads a header from its wire bytes.
    ///
    /// Upstream: `tfq3_encode.zig:48  pub const TfpnHeader`.
    #[must_use]
    pub fn read(bytes: &[u8]) -> Option<Self> {
        let b = bytes.get(..Self::SIZE)?;
        Some(TfpnHeader {
            magic: get_u32(b, 0)?,
            version: get_u32(b, 4)?,
            num_tensors: get_u32(b, 8)?,
            pad0: get_u32(b, 12)?,
            off_meta: get_u64(b, 16)?,
            off_scales: get_u64(b, 24)?,
            off_weights: get_u64(b, 32)?,
            total_scale_halfs: get_u64(b, 40)?,
            total_weight_words: get_u64(b, 48)?,
            pad1: get_u64(b, 56)?,
        })
    }
}

/// One dense tensor's 128-byte TFPN v3 record.
///
/// Upstream: `tfq3_encode.zig:61  pub const TfpnTensorMeta` (`pad` carries
/// `{r, c, flags}` at `:404`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TfpnTensorMeta {
    pub name: [u8; 80],
    pub r: u32,
    pub c: u32,
    pub b_bits: u32,
    pub sc_off: u32,
    pub word_off: u64,
    pub word_count: u64,
    pub snr_db: f32,
    pub pad: [u32; 3],
}

impl TfpnTensorMeta {
    /// The record's fixed byte length.
    pub const SIZE: usize = 128;

    /// The exact little-endian 128-byte image.
    ///
    /// Upstream: `tfq3_encode.zig:61  pub const TfpnTensorMeta`.
    #[must_use]
    pub fn to_bytes(&self) -> [u8; Self::SIZE] {
        let mut out = [0u8; Self::SIZE];
        out[..80].copy_from_slice(&self.name);
        put_u32(&mut out, 80, self.r);
        put_u32(&mut out, 84, self.c);
        put_u32(&mut out, 88, self.b_bits);
        put_u32(&mut out, 92, self.sc_off);
        put_u64(&mut out, 96, self.word_off);
        put_u64(&mut out, 104, self.word_count);
        put_u32(&mut out, 112, self.snr_db.to_bits());
        put_u32(&mut out, 116, self.pad[0]);
        put_u32(&mut out, 120, self.pad[1]);
        put_u32(&mut out, 124, self.pad[2]);
        out
    }

    /// Reads a record from its wire bytes.
    ///
    /// Upstream: `tfq3_encode.zig:61  pub const TfpnTensorMeta`.
    #[must_use]
    pub fn read(bytes: &[u8]) -> Option<Self> {
        let b = bytes.get(..Self::SIZE)?;
        let mut name = [0u8; 80];
        name.copy_from_slice(&b[..80]);
        Some(TfpnTensorMeta {
            name,
            r: get_u32(b, 80)?,
            c: get_u32(b, 84)?,
            b_bits: get_u32(b, 88)?,
            sc_off: get_u32(b, 92)?,
            word_off: get_u64(b, 96)?,
            word_count: get_u64(b, 104)?,
            snr_db: f32::from_bits(get_u32(b, 112)?),
            pad: [get_u32(b, 116)?, get_u32(b, 120)?, get_u32(b, 124)?],
        })
    }
}

fn put_u32(out: &mut [u8], off: usize, value: u32) {
    out[off..off + 4].copy_from_slice(&value.to_le_bytes());
}

fn put_u64(out: &mut [u8], off: usize, value: u64) {
    out[off..off + 8].copy_from_slice(&value.to_le_bytes());
}

fn get_u32(bytes: &[u8], off: usize) -> Option<u32> {
    Some(u32::from_le_bytes(
        bytes.get(off..off + 4)?.try_into().ok()?,
    ))
}

fn get_u64(bytes: &[u8], off: usize) -> Option<u64> {
    Some(u64::from_le_bytes(
        bytes.get(off..off + 8)?.try_into().ok()?,
    ))
}

/// Why a conversion or an encode was refused.
///
/// Upstream: `tfq3_encode.zig`'s error set plus the wrapped safetensors and
/// output-directory errors. `Display` names each refusal as Zig's `{t}` does.
#[derive(Debug)]
pub enum Error {
    InvalidTarget,
    InvalidBits,
    NoSafetensors,
    DuplicateTensorName,
    TensorTooLarge,
    UnalignedTensor,
    EmptyTensorName,
    TensorNameTooLong,
    NoQuantizableTensors,
    OutputTooLarge,
    TargetTooSmall,
    TargetExceeded,
    OutputSizeMismatch,
    EncodedSizeMismatch,
    UnexpectedStagedEntry,
    StreamTooLong,
    InvalidMatrixShape,
    SymLinkLoop,
    Safetensors(st::Error),
    Output(output::Error),
    Io(std::io::Error),
}

/// Whether an I/O error is Unix `ELOOP`, which Zig prints as `SymLinkLoop`.
#[cfg(unix)]
fn is_symlink_loop(e: &std::io::Error) -> bool {
    let eloop = if cfg!(target_os = "linux") { 40 } else { 62 };
    e.raw_os_error() == Some(eloop)
}

#[cfg(not(unix))]
fn is_symlink_loop(_e: &std::io::Error) -> bool {
    false
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::InvalidTarget => f.write_str("InvalidTarget"),
            Error::InvalidBits => f.write_str("InvalidBits"),
            Error::NoSafetensors => f.write_str("NoSafetensors"),
            Error::DuplicateTensorName => f.write_str("DuplicateTensorName"),
            Error::TensorTooLarge => f.write_str("TensorTooLarge"),
            Error::UnalignedTensor => f.write_str("UnalignedTensor"),
            Error::EmptyTensorName => f.write_str("EmptyTensorName"),
            Error::TensorNameTooLong => f.write_str("TensorNameTooLong"),
            Error::NoQuantizableTensors => f.write_str("NoQuantizableTensors"),
            Error::OutputTooLarge => f.write_str("OutputTooLarge"),
            Error::TargetTooSmall => f.write_str("TargetTooSmall"),
            Error::TargetExceeded => f.write_str("TargetExceeded"),
            Error::OutputSizeMismatch => f.write_str("OutputSizeMismatch"),
            Error::EncodedSizeMismatch => f.write_str("EncodedSizeMismatch"),
            Error::UnexpectedStagedEntry => f.write_str("UnexpectedStagedEntry"),
            Error::StreamTooLong => f.write_str("StreamTooLong"),
            Error::InvalidMatrixShape => f.write_str("InvalidMatrixShape"),
            Error::SymLinkLoop => f.write_str("SymLinkLoop"),
            Error::Safetensors(e) => e.fmt(f),
            Error::Output(e) => e.fmt(f),
            Error::Io(e) => {
                if is_symlink_loop(e) {
                    f.write_str("SymLinkLoop")
                } else {
                    e.fmt(f)
                }
            }
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        if is_symlink_loop(&e) {
            Error::SymLinkLoop
        } else {
            Error::Io(e)
        }
    }
}

impl From<st::Error> for Error {
    fn from(e: st::Error) -> Self {
        Error::Safetensors(e)
    }
}

impl From<output::Error> for Error {
    fn from(e: output::Error) -> Self {
        Error::Output(e)
    }
}

/// f32 rounded once to IEEE half bits.
///
/// Upstream: `tfq3_encode.zig:80  fn f32ToF16Bits`.
#[must_use]
pub fn f32_to_f16_bits(v: f32) -> u16 {
    tensorfold_core::exl3_format::f64_of_f16_rounded(f64::from(v))
}

/// The exact f32 value of IEEE half bits.
///
/// Upstream: `tfq3_encode.zig:83  fn f16BitsToF32`.
#[must_use]
pub fn f16_bits_to_f32(u: u16) -> f32 {
    tensorfold_core::exl3_format::f64_of_f16_bits(u) as f32
}

/// Two halfs packed low-then-high in one word.
///
/// Upstream: `tfq3_encode.zig:86  fn packH2`.
#[must_use]
pub fn pack_h2(x: f32, y: f32) -> u32 {
    u32::from(f32_to_f16_bits(x)) | (u32::from(f32_to_f16_bits(y)) << 16)
}

/// The deterministic ±1 sign of sample `i` under `seed`.
///
/// Upstream: `tfq3_encode.zig:89  fn sgnBit`.
#[must_use]
pub fn sgn_bit(seed: u32, i: u32) -> f32 {
    if ((((seed ^ i).wrapping_mul(2_654_435_761)) >> 31) & 1) != 0 {
        -1.0
    } else {
        1.0
    }
}

/// The fragment home coordinates of one lane.
///
/// Upstream: `tfq3_encode.zig:92  fn fragHome`.
#[must_use]
pub fn frag_home(lane: u32) -> (u32, u32) {
    (
        (lane & 8) + ((lane & 1) << 2),
        ((lane & 16) >> 2) | ((lane >> 1) & 3),
    )
}

/// The Acklam inverse normal CDF.
///
/// Upstream: `tfq3_encode.zig:96  fn invNormCdf`.
fn inv_norm_cdf(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969_683_028_665_376e+01,
        2.209_460_984_245_205e+02,
        -2.759_285_104_469_687e+02,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e+01,
        2.506_628_277_459_239e+00,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e+01,
        1.615_858_368_580_409e+02,
        -1.556_989_798_598_866e+02,
        6.680_131_188_771_972e+01,
        -1.328_068_155_288_572e+01,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-03,
        -3.223_964_580_411_365e-01,
        -2.400_758_277_161_838e+00,
        -2.549_732_539_343_734e+00,
        4.374_664_141_464_968e+00,
        2.938_163_982_698_783e+00,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-03,
        3.224_671_290_700_398e-01,
        2.445_134_137_142_996e+00,
        3.754_408_661_907_416e+00,
    ];
    const PLOW: f64 = 0.02425;
    if p < PLOW {
        let q = (-2.0 * p.ln()).sqrt();
        return (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0);
    }
    if p <= 1.0 - PLOW {
        let q = p - 0.5;
        let r = q * q;
        return (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0);
    }
    let q = (-2.0 * (1.0 - p).ln()).sqrt();
    -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
        / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
}

/// One-dimensional Lloyd-Max quantizer over 4096 Gaussian samples.
///
/// Upstream: `tfq3_encode.zig:115  fn lloydMax1d`.
fn lloyd_max_1d(g: usize, out: &mut [f32; 32]) {
    let mut samples = [0.0f64; 4096];
    for (i, sample) in samples.iter_mut().enumerate() {
        *sample = inv_norm_cdf((i as f64 + 0.5) / 4096.0);
    }
    let mut c = [0.0f64; 32];
    for (i, v) in c.iter_mut().take(g).enumerate() {
        *v = inv_norm_cdf((i as f64 + 0.5) / g as f64);
    }
    for _ in 0..24 {
        let mut sum = [0.0f64; 32];
        let mut cnt = [0usize; 32];
        let mut j: usize = 0;
        for &s in &samples {
            while j + 1 < g && s > 0.5 * (c[j] + c[j + 1]) {
                j += 1;
            }
            sum[j] += s;
            cnt[j] += 1;
        }
        for i in 0..g {
            if cnt[i] > 0 {
                c[i] = sum[i] / cnt[i] as f64;
            }
        }
    }
    for i in 0..g {
        out[i] = c[i] as f32;
    }
}

/// Nearest centroid index for a scalar.
///
/// Upstream: `tfq3_encode.zig:136  fn nearest1d`.
fn nearest_1d(mids: &[f32; 31], g: usize, v: f32) -> u32 {
    let mut lo: usize = 0;
    let mut hi: usize = g - 1;
    while lo < hi {
        let mid = (lo + hi) >> 1;
        if v > mids[mid] {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo as u32
}

/// Fills every channel's grid slice with packed centroid pairs.
///
/// Upstream: `tfq3_encode.zig:146  fn fillGrid2d`.
fn fill_grid_2d(dst: &mut [u32], stride: usize, offset: usize, g: usize, cent: &[f32; 32]) {
    for i in 0..(g * g) {
        dst[i * stride + offset] = pack_h2(cent[i % g], cent[i / g]);
    }
}

/// Generates a valid deterministic 16 KiB PWV3 v3 Max-Lloyd Gaussian
/// codebook table.
///
/// Upstream: `tfq3_encode.zig:151  pub fn generateTables`.
#[must_use]
pub fn generate_tables() -> PwV3Tables {
    let mut t = PwV3Tables::zeroed();
    t.magic = MAGIC_PWV3_U32;
    t.version = FORMAT_VER;
    t.row_sign_magic = tensorfold_core::tfq3_row_signs::MAGIC;
    t.row_sign_encoding = tensorfold_core::tfq3_row_signs::Encoding::Absolute as u32;
    let mut c8 = [0.0f32; 32];
    let mut c16 = [0.0f32; 32];
    let mut c32 = [0.0f32; 32];
    lloyd_max_1d(8, &mut c8);
    lloyd_max_1d(16, &mut c16);
    lloyd_max_1d(32, &mut c32);
    for c in 0..4 {
        fill_grid_2d(&mut t.lut3, 4, c, 8, &c8);
    }
    for c in 0..4 {
        fill_grid_2d(&mut t.lut4, 4, c, 16, &c16);
    }
    fill_grid_2d(&mut t.lut5, 1, 0, 32, &c32);
    let id_c = [f32_to_f16_bits(1.0), f32_to_f16_bits(1.0), 0, 0];
    for c in 0..64 {
        t.c64_3[c] = id_c;
        t.c64_4[c] = id_c;
        t.c64_5[c] = id_c;
    }
    t
}

/// In-place normalized FWHT-128.
///
/// Upstream: `tfq3_encode.zig:176  pub fn fwht128`.
pub fn fwht128(v: &mut [f32; 128]) {
    let mut len: usize = 1;
    while len < 128 {
        let mut i: usize = 0;
        while i < 128 {
            for j in 0..len {
                let a = v[i + j];
                let b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
            i += len * 2;
        }
        len <<= 1;
    }
    for x in v.iter_mut() {
        *x *= 0.088_388_346_f32;
    }
}

/// Row-then-column signed Hadamard rotation of an `r` x `c` matrix.
///
/// Upstream: `tfq3_encode.zig:192  fn rotate2d`.
fn rotate_2d(w: &mut [f32], r: u32, c: u32) {
    let r = r as usize;
    let c = c as usize;
    let mut buf = [0.0f32; 128];
    for ri in 0..r {
        for bc in 0..(c / 128) {
            let c0 = bc * 128;
            for j in 0..128 {
                buf[j] = w[ri * c + c0 + j] * sgn_bit(0x1234_5678, (c0 + j) as u32);
            }
            fwht128(&mut buf);
            w[ri * c + c0..ri * c + c0 + 128].copy_from_slice(&buf);
        }
    }
    for br in 0..(r / 128) {
        let r0 = br * 128;
        for ci in 0..c {
            for (j, slot) in buf.iter_mut().enumerate() {
                *slot = w[(r0 + j) * c + ci] * sgn_bit(0x9E37_79B9, (r0 + j) as u32);
            }
            fwht128(&mut buf);
            for j in 0..128 {
                w[(r0 + j) * c + ci] = buf[j];
            }
        }
    }
}

/// One encoded matrix: its half scales, packed words and total SNR.
///
/// Upstream: `tfq3_encode.zig:210  pub const EncodedMatrix`.
#[derive(Clone, Debug, PartialEq)]
pub struct EncodedMatrix {
    pub scales: Vec<u16>,
    pub words: Vec<u32>,
    pub snr_db: f32,
}

/// Encodes a padded `[r, c]` FP32 weight matrix (multiples of 128) into the
/// canonical TFPN v3 layout.
///
/// Upstream: `tfq3_encode.zig:213  pub fn encodeMatrix`.
///
/// # Errors
/// [`Error::InvalidBits`] outside 3/4/5 and [`Error::InvalidMatrixShape`]
/// when `r`/`c` are not multiples of 128 or `w_in` does not hold `r * c`
/// values. Upstream assumes valid dimensions and would index out of bounds.
pub fn encode_matrix(
    tbl: &PwV3Tables,
    w_in: &[f32],
    r: u32,
    c: u32,
    bits: u32,
) -> Result<EncodedMatrix, Error> {
    if !(3..=5).contains(&bits) {
        return Err(Error::InvalidBits);
    }
    if r % 128 != 0 || c % 128 != 0 {
        return Err(Error::InvalidMatrixShape);
    }
    let cells = (r as usize)
        .checked_mul(c as usize)
        .ok_or(Error::InvalidMatrixShape)?;
    if w_in.len() != cells {
        return Err(Error::InvalidMatrixShape);
    }
    let mut w_rot = w_in.to_vec();
    rotate_2d(&mut w_rot, r, c);

    let n_br = (r / 128) as usize;
    let n_bc = (c / 128) as usize;
    let wpb = (bits * 2) as usize;
    let mut scales = vec![0u16; n_br * n_bc];
    let mut words = vec![0u32; (r as usize / 16) * n_bc * wpb * 32];

    for br in 0..n_br {
        for bc in 0..n_bc {
            let mut ss: f64 = 0.0;
            for dr in 0..128 {
                let start = (br * 128 + dr) * c as usize + bc * 128;
                for &v in &w_rot[start..start + 128] {
                    ss += f64::from(v) * f64::from(v);
                }
            }
            scales[br * n_bc + bc] = f32_to_f16_bits((ss / 16384.0 + 1e-12).sqrt() as f32);
        }
    }

    let lut_slice: &[u32] = match bits {
        3 => &tbl.lut3[..],
        4 => &tbl.lut4[..],
        _ => &tbl.lut5[..],
    };
    let c64_slice: &[[u16; 4]; 64] = match bits {
        3 => &tbl.c64_3,
        4 => &tbl.c64_4,
        _ => &tbl.c64_5,
    };
    let g: usize = 1usize << bits;
    let n_sym: u32 = 1u32 << (2 * bits);
    let c_shift: u32 = if bits == 5 { 0 } else { 2 };
    let h_shift: u32 = if bits == 3 { 24 } else { 22 };
    let sym_mask: u32 = n_sym - 1;

    let mut cent = [0.0f32; 32];
    let mut mids = [0.0f32; 31];
    for (i, v) in cent.iter_mut().take(g).enumerate() {
        *v = f16_bits_to_f32((lut_slice[i << c_shift] & 0xffff) as u16);
    }
    for i in 0..(g - 1) {
        mids[i] = 0.5 * (cent[i] + cent[i + 1]);
    }

    let mut tot_sig: f64 = 0.0;
    let mut tot_err: f64 = 0.0;
    for strip in 0..(r as usize / 16) {
        let br = strip >> 3;
        for lane in 0..32u32 {
            let (home_x, home_y) = frag_home(lane);
            let mut state: u32 = 0x1357_9BDF ^ lane.wrapping_mul(0x9E37_79B1);
            for bc in 0..n_bc {
                let sc = f16_bits_to_f32(scales[br * n_bc + bc]);
                let inv_sc = if sc > 0.0 { 1.0 / sc } else { 0.0 };
                let mut wbuf = [0u32; 10];
                let mut bit_pos: u32 = 0;
                for kt in 0..8usize {
                    let cc0 = bc * 128 + kt * 16 + home_x as usize;
                    let r0 = strip * 16 + home_y as usize;
                    let p0 = &w_rot[r0 * c as usize + cc0..r0 * c as usize + cc0 + 4];
                    let p1 = &w_rot[(r0 + 8) * c as usize + cc0..(r0 + 8) * c as usize + cc0 + 4];
                    let pairs = [
                        [p0[0], p0[1]],
                        [p0[2], p0[3]],
                        [p1[0], p1[1]],
                        [p1[2], p1[3]],
                    ];
                    let mut h_even: u32 = 0;
                    for (pi, pr) in pairs.iter().enumerate() {
                        let x0 = pr[0] * inv_sc;
                        let y0 = pr[1] * inv_sc;
                        let h = state.wrapping_mul(0x9E37_79B1);
                        if (pi & 1) == 0 {
                            h_even = h;
                        }
                        let cf = c64_slice
                            [(((if (pi & 1) != 0 { h_even } else { h }) >> 16) & 63) as usize];
                        let sx = f16_bits_to_f32(cf[0]);
                        let sy = f16_bits_to_f32(cf[1]);
                        let tx = f16_bits_to_f32(cf[2]);
                        let ty = f16_bits_to_f32(cf[3]);
                        let sym_xor = ((h >> h_shift) >> c_shift) & sym_mask;

                        let ix = nearest_1d(&mids, g, (x0 - tx) / sx);
                        let iy = nearest_1d(&mids, g, (y0 - ty) / sy);
                        let best_sub: u32 = (iy << bits) | ix;
                        let best_qx = cent[ix as usize] * sx + tx;
                        let best_qy = cent[iy as usize] * sy + ty;
                        let sym = best_sub ^ sym_xor;
                        state = (state << (2 * bits)) | sym;
                        let ex = pr[0] - best_qx * sc;
                        let ey = pr[1] - best_qy * sc;
                        tot_sig += f64::from(pr[0]) * f64::from(pr[0])
                            + f64::from(pr[1]) * f64::from(pr[1]);
                        tot_err += f64::from(ex) * f64::from(ex) + f64::from(ey) * f64::from(ey);

                        let mut k: i32 = (2 * bits - 1) as i32;
                        while k >= 0 {
                            if ((sym >> k) & 1) != 0 {
                                wbuf[(bit_pos >> 5) as usize] |= 1u32 << (31 - (bit_pos & 31));
                            }
                            bit_pos += 1;
                            k -= 1;
                        }
                    }
                }
                let base = (strip * n_bc + bc) * wpb * 32;
                if bits == 4 {
                    for k in 0..4 {
                        words[base + lane as usize * 4 + k] = wbuf[k];
                    }
                    for k in 0..4 {
                        words[base + 128 + lane as usize * 4 + k] = wbuf[k + 4];
                    }
                } else {
                    for wi in 0..wpb {
                        words[base + wi * 32 + lane as usize] = wbuf[wi];
                    }
                }
            }
        }
    }
    let snr: f32 = if tot_sig > 0.0 {
        (10.0 * (tot_sig / tot_err.max(1e-18)).log10()) as f32
    } else {
        0.0
    };
    Ok(EncodedMatrix {
        scales,
        words,
        snr_db: snr,
    })
}

#[derive(Clone, Debug)]
struct Job {
    t: st::Tensor,
    tfpn_name: String,
    r: u32,
    c: u32,
    bits: u32,
    flags: u32,
    prio: u32,
    sc_off: u64,
    word_off: u64,
}

fn has_sub(s: &str, sub: &str) -> bool {
    s.contains(sub)
}

/// Whether any dot-separated role names a drafter.
///
/// Upstream: `tfq3_encode.zig:333  fn isDrafter`.
#[must_use]
pub fn is_drafter(name: &str) -> bool {
    const ROLES: [&str; 10] = [
        "mtp",
        "mtp_model",
        "draft",
        "draft_model",
        "drafter",
        "drafter_model",
        "eagle",
        "eagle_model",
        "medusa",
        "nextn",
    ];
    name.split('.').any(|part| ROLES.contains(&part))
}

/// The requested target in bytes, or `None` when zero.
///
/// Upstream: `tfq3_encode.zig:342  fn targetBytes`.
///
/// # Errors
/// [`Error::InvalidTarget`] for a negative, non-finite or `2^64`-or-larger
/// scaled target.
pub fn target_bytes(gib: f64) -> Result<Option<u64>, Error> {
    if gib == 0.0 {
        return Ok(None);
    }
    if !gib.is_finite() || gib < 0.0 {
        return Err(Error::InvalidTarget);
    }
    let scaled = gib * ((1u64 << 30) as f64);
    // 2^64 is the first f64 at or above the u64 range that must not reach
    // the cast.
    if scaled >= 18_446_744_073_709_551_616.0 {
        return Err(Error::InvalidTarget);
    }
    Ok(Some(scaled as u64))
}

fn shard_total(jobs: &[Job]) -> Result<output::ShardLayout, Error> {
    let mut halfs: u64 = 0;
    let mut words: u64 = 0;
    for j in jobs {
        let n = output::matrix_counts(j.r, j.c, j.bits)?;
        halfs = halfs.checked_add(n.halfs).ok_or(Error::OutputTooLarge)?;
        words = words.checked_add(n.words).ok_or(Error::OutputTooLarge)?;
    }
    Ok(output::shard_layout(jobs.len(), halfs, words)?)
}

fn output_total(fixed: u64, jobs: &[Job]) -> Result<u64, Error> {
    fixed
        .checked_add(shard_total(jobs)?.size)
        .ok_or(Error::OutputTooLarge)
}

#[derive(Clone, Debug)]
struct ConfigFile {
    name: &'static str,
}

fn write_at(f: &mut File, off: u64, bytes: &[u8]) -> Result<(), Error> {
    f.seek(SeekFrom::Start(off))?;
    f.write_all(bytes)?;
    Ok(())
}

/// Writes the single TFPN v3 shard for all jobs into `stage`'s staging folder.
///
/// Upstream: `tfq3_encode.zig:368  fn writeShard`.
fn write_shard(
    src: &Path,
    stage: &Path,
    jobs: &[Job],
    tbl: &PwV3Tables,
    layout: output::ShardLayout,
) -> Result<(), Error> {
    let path: PathBuf = stage.join("tfq3-00001-of-00001.tffpw");
    let mut f = File::create(&path)?;
    f.set_len(layout.size)?;
    let hdr = TfpnHeader {
        magic: MAGIC_TFPN_U32,
        version: FORMAT_VER,
        num_tensors: u32::try_from(jobs.len()).map_err(|_| Error::OutputTooLarge)?,
        pad0: 0,
        off_meta: layout.off_meta,
        off_scales: layout.off_scales,
        off_weights: layout.off_weights,
        total_scale_halfs: layout.halfs,
        total_weight_words: layout.words,
        pad1: 0,
    };
    write_at(&mut f, 0, &hdr.to_bytes())?;
    for (i, j) in jobs.iter().enumerate() {
        let raw = st::read_bytes(src, &j.t)?;
        let weights = st::decode_f32(&raw, &j.t.dtype, j.r, j.c)?;
        let enc = encode_matrix(tbl, &weights, j.r, j.c, j.bits)?;
        let n = output::matrix_counts(j.r, j.c, j.bits)?;
        if enc.scales.len() as u64 != n.halfs || enc.words.len() as u64 != n.words {
            return Err(Error::EncodedSizeMismatch);
        }
        let mut name = [0u8; 80];
        let nb = j.tfpn_name.as_bytes();
        if nb.len() > name.len() {
            return Err(Error::TensorNameTooLong);
        }
        name[..nb.len()].copy_from_slice(nb);
        let m = TfpnTensorMeta {
            name,
            r: j.r,
            c: j.c,
            b_bits: j.bits,
            sc_off: u32::try_from(j.sc_off).map_err(|_| Error::OutputTooLarge)?,
            word_off: j.word_off,
            word_count: enc.words.len() as u64,
            snr_db: enc.snr_db,
            pad: [j.r, j.c, j.flags],
        };
        write_at(
            &mut f,
            layout.off_meta + i as u64 * TfpnTensorMeta::SIZE as u64,
            &m.to_bytes(),
        )?;
        let mut sb = Vec::with_capacity(enc.scales.len() * 2);
        for v in &enc.scales {
            sb.extend_from_slice(&v.to_le_bytes());
        }
        write_at(&mut f, layout.off_scales + j.sc_off * 2, &sb)?;
        let mut wb = Vec::with_capacity(enc.words.len() * 4);
        for v in &enc.words {
            wb.extend_from_slice(&v.to_le_bytes());
        }
        write_at(&mut f, layout.off_weights + j.word_off * 4, &wb)?;
    }
    Ok(())
}

/// Total byte size of every regular file in the staging directory.
///
/// Upstream: `tfq3_encode.zig:411  fn stagedSize`.
fn staged_size(stage: &Path) -> Result<u64, Error> {
    let mut total: u64 = 0;
    for entry in std::fs::read_dir(stage)? {
        let entry = entry?;
        let kind = entry.file_type()?;
        if !kind.is_file() {
            return Err(Error::UnexpectedStagedEntry);
        }
        let stat = std::fs::metadata(entry.path())?;
        total = total.checked_add(stat.len()).ok_or(Error::OutputTooLarge)?;
    }
    Ok(total)
}

/// Converts a Safetensors checkpoint into a fresh sibling stage, printing
/// `1` on refusal with the named reason.
///
/// Upstream: `tfq3_encode.zig:426  pub fn convertDir`.
///
/// # Errors
/// Only the writers' own I/O error; conversion refusals are printed to `err`
/// and return `Ok(1)`.
pub fn convert_dir(
    out: &mut dyn Write,
    err: &mut dyn Write,
    opt: &EncodeOptions,
) -> std::io::Result<u8> {
    match convert_impl(opt) {
        Ok((jobs, residuals)) => {
            writeln!(
                out,
                "native TFQ3 encoded {jobs} tensor(s) + {residuals} residual(s) -> {}",
                opt.out_dir
            )?;
            Ok(0)
        }
        Err(e) => {
            match e {
                Error::TargetTooSmall | Error::TargetExceeded => writeln!(
                    err,
                    "tensorfold tfq3: --target-gib cannot cover the exact output: {e}"
                )?,
                other => writeln!(err, "tensorfold tfq3: conversion refused: {other}")?,
            }
            Ok(1)
        }
    }
}

fn convert_impl(opt: &EncodeOptions) -> Result<(usize, usize), Error> {
    let requested_target = target_bytes(opt.target_gib)?;
    if !(3..=5).contains(&opt.bits)
        || (opt.head_bits != 0 && opt.head_bits != 4 && opt.head_bits != 5)
    {
        return Err(Error::InvalidBits);
    }
    let mut st_files: Vec<String> = Vec::new();
    for entry in std::fs::read_dir(&opt.src_dir)? {
        let entry = entry?;
        let kind = entry.file_type()?;
        if (kind.is_file() || kind.is_symlink())
            && entry
                .file_name()
                .to_string_lossy()
                .ends_with(".safetensors")
        {
            st_files.push(entry.file_name().to_string_lossy().into_owned());
        }
    }
    if st_files.is_empty() {
        return Err(Error::NoSafetensors);
    }
    st_files.sort();
    let mut tensors: Vec<st::Tensor> = Vec::new();
    for name in &st_files {
        st::parse_file(Path::new(&opt.src_dir), name, &mut tensors)?;
    }
    for (i, t) in tensors.iter().enumerate() {
        for prior in &tensors[..i] {
            if t.name == prior.name {
                return Err(Error::DuplicateTensorName);
            }
        }
    }
    let mut jobs: Vec<Job> = Vec::new();
    let mut residuals: Vec<st::Tensor> = Vec::new();
    let mut residual_bytes: u64 = 0;
    for t in tensors {
        let is_float = t.dtype == "BF16" || t.dtype == "F16" || t.dtype == "F32";
        let is_w = t.name.ends_with(".weight") && t.shape.len() == 2 && is_float;
        let is_embed = has_sub(&t.name, "embed_tokens") || has_sub(&t.name, "word_embeddings");
        let is_vis = has_sub(&t.name, "visual.") || has_sub(&t.name, "vision_tower.");
        let is_head = t.name == "lm_head.weight" || has_sub(&t.name, ".lm_head.weight");
        let is_draft = is_drafter(&t.name);
        let quantize = is_w
            && t.shape[0] >= 128
            && t.shape[1] >= 128
            && (!is_embed || opt.quantize_embed)
            && (!is_vis || opt.quantize_vision)
            && (!is_draft || opt.quantize_drafter)
            && (!is_head || opt.head_bits > 0);
        if !quantize {
            residual_bytes = residual_bytes
                .checked_add(t.len)
                .ok_or(Error::OutputTooLarge)?;
            residuals.push(t);
            continue;
        }
        let r = u32::try_from(t.shape[0]).map_err(|_| Error::TensorTooLarge)?;
        let c = u32::try_from(t.shape[1]).map_err(|_| Error::TensorTooLarge)?;
        if r % 128 != 0 || c % 128 != 0 {
            return Err(Error::UnalignedTensor);
        }
        let stem = t.name[..t.name.len() - 7].to_string();
        if stem.is_empty() {
            return Err(Error::EmptyTensorName);
        }
        if stem.len() > 79 {
            return Err(Error::TensorNameTooLong);
        }
        for prior in &jobs {
            if stem == prior.tfpn_name {
                return Err(Error::DuplicateTensorName);
            }
        }
        let mut flags: u32 = 0;
        if is_vis {
            flags |= FLAG_VISION;
        }
        if is_draft {
            flags |= FLAG_DRAFTER;
        }
        if is_embed {
            flags |= FLAG_EMBED;
        }
        let prio: u32 = if is_head {
            100
        } else if has_sub(&t.name, "attn") || has_sub(&t.name, "_proj") {
            70
        } else {
            40
        };
        jobs.push(Job {
            t,
            tfpn_name: stem,
            r,
            c,
            bits: if is_head { opt.head_bits } else { opt.bits },
            flags,
            prio,
            sc_off: 0,
            word_off: 0,
        });
    }
    if jobs.is_empty() {
        return Err(Error::NoQuantizableTensors);
    }
    if jobs.len() > u32::MAX as usize {
        return Err(Error::OutputTooLarge);
    }
    let residual_header = if residuals.is_empty() {
        Vec::new()
    } else {
        st::residual_header(&residuals)?
    };
    let mut configs: Vec<ConfigFile> = Vec::new();
    let mut fixed: u64 = 16384;
    if !residuals.is_empty() {
        fixed = fixed
            .checked_add(8 + residual_header.len() as u64)
            .ok_or(Error::OutputTooLarge)?;
        fixed = fixed
            .checked_add(residual_bytes)
            .ok_or(Error::OutputTooLarge)?;
    }
    for name in [
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
    ] {
        let path = Path::new(&opt.src_dir).join(name);
        let stat = match std::fs::metadata(&path) {
            Ok(s) => s,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(Error::from(e)),
        };
        if !stat.is_file() || stat.len() > (64 << 20) {
            continue;
        }
        configs.push(ConfigFile { name });
        fixed = fixed.checked_add(stat.len()).ok_or(Error::OutputTooLarge)?;
    }
    if let Some(target) = requested_target {
        for j in &mut jobs {
            j.bits = 3;
        }
        if output_total(fixed, &jobs)? > target {
            return Err(Error::TargetTooSmall);
        }
        for next in [4u32, 5] {
            for tier in [100u32, 70, 40] {
                for idx in 0..jobs.len() {
                    if jobs[idx].prio != tier || jobs[idx].bits != next - 1 {
                        continue;
                    }
                    let old = jobs[idx].bits;
                    jobs[idx].bits = next;
                    if output_total(fixed, &jobs)? <= target {
                        continue;
                    }
                    jobs[idx].bits = old;
                }
            }
        }
    }
    let mut halfs: u64 = 0;
    let mut words: u64 = 0;
    for j in &mut jobs {
        let n = output::matrix_counts(j.r, j.c, j.bits)?;
        j.sc_off = halfs;
        j.word_off = words;
        halfs = halfs.checked_add(n.halfs).ok_or(Error::OutputTooLarge)?;
        words = words.checked_add(n.words).ok_or(Error::OutputTooLarge)?;
    }
    if halfs > u64::from(u32::MAX) {
        return Err(Error::OutputTooLarge);
    }
    let layout = output::shard_layout(jobs.len(), halfs, words)?;
    let expected = fixed
        .checked_add(layout.size)
        .ok_or(Error::OutputTooLarge)?;
    let counts = (jobs.len(), residuals.len());
    let mut stage = output::Stage::init(Path::new(&opt.src_dir), Path::new(&opt.out_dir))?;
    let stage_path = stage.path.clone();
    let run = (|| -> Result<(), Error> {
        let tbl = generate_tables();
        std::fs::write(stage_path.join("pw_v3_tables.bin"), tbl.to_bytes())?;
        write_shard(Path::new(&opt.src_dir), &stage_path, &jobs, &tbl, layout)?;
        if !residuals.is_empty() {
            st::write_residual(
                Path::new(&opt.src_dir),
                &stage_path,
                &residuals,
                &residual_header,
            )?;
        }
        for cf in &configs {
            let path = Path::new(&opt.src_dir).join(cf.name);
            let meta = std::fs::metadata(&path)?;
            if meta.len() > (64 << 20) {
                return Err(Error::StreamTooLong);
            }
            let bytes = std::fs::read(&path)?;
            if bytes.len() > (64 << 20) {
                return Err(Error::StreamTooLong);
            }
            std::fs::write(stage_path.join(cf.name), &bytes)?;
        }
        let actual = staged_size(&stage_path)?;
        if actual != expected {
            return Err(Error::OutputSizeMismatch);
        }
        if let Some(target) = requested_target {
            if actual > target {
                return Err(Error::TargetExceeded);
            }
        }
        stage.publish()?;
        Ok(())
    })();
    stage.cleanup();
    run?;
    Ok(counts)
}
