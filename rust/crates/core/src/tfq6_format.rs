//! TFQ v6 (`TFQ`, 1.5..6.0 bpw zero-LUT pure-ALU IH-4 SWAR) format parser,
//! validator, and CPU reference.
//!
//! Port of `zig/src/core/tfq6_format.zig` (561 lines). The packed `extern`
//! records are read field by field, little-endian, into plain Rust structs;
//! unaligned slice views become owned reads.

use crate::tfq4_format::half_to_f32;
use crate::xxhash64;

/// "TFP6".
///
/// Upstream: `tfq6_format.zig:4  pub const magic_tfp6`.
pub const MAGIC_TFP6: u32 = 0x3650_4654;
/// Upstream: `tfq6_format.zig:5  pub const format_version`.
pub const FORMAT_VERSION: u32 = 6;
/// Upstream: `tfq6_format.zig:6  pub const align_16k`.
pub const ALIGN_16K: usize = 16384;
/// Upstream: `tfq6_format.zig:7  pub const tfq6_l`.
pub const TFQ6_L: u32 = 18;
/// Upstream: `tfq6_format.zig:8  pub const tfq6_mask`.
pub const TFQ6_MASK: u32 = 0x3FFFF;
/// Upstream: `tfq6_format.zig:9  pub const tfq6_seed`.
pub const TFQ6_SEED: u32 = 0x9E37_5A5A;

/// Upstream: `tfq6_format.zig:11  pub const flag_has_su`.
pub const FLAG_HAS_SU: u32 = 1 << 0;
/// Upstream: `tfq6_format.zig:12  pub const flag_has_sv`.
pub const FLAG_HAS_SV: u32 = 1 << 1;
/// Upstream: `tfq6_format.zig:13  pub const flag_per_rowblk_rate`.
pub const FLAG_PER_ROWBLK_RATE: u32 = 1 << 2;
/// Upstream: `tfq6_format.zig:14  pub const flag_a8_hadamard`.
pub const FLAG_A8_HADAMARD: u32 = 1 << 3;
/// Upstream: `tfq6_format.zig:15  pub const valid_hdr_flags`.
pub const VALID_HDR_FLAGS: u32 = FLAG_A8_HADAMARD;
/// Upstream: `tfq6_format.zig:16  pub const valid_meta_flags`.
pub const VALID_META_FLAGS: u32 =
    FLAG_HAS_SU | FLAG_HAS_SV | FLAG_PER_ROWBLK_RATE | FLAG_A8_HADAMARD;
/// Upstream: `tfq6_format.zig:17  pub const no_vec`.
pub const NO_VEC: u32 = 0xFFFF_FFFF;

/// Upstream: `tfq6_format.zig:19  pub const m0`.
pub const M0: [u32; 4] = [0x6A09_E667, 0xBB67_AE85, 0x3C6E_F373, 0xA54F_F53B];
/// Upstream: `tfq6_format.zig:20  pub const m1`.
pub const M1: [u32; 4] = [0x510E_527F, 0x9B05_688D, 0x1F83_D9AB, 0x5BE0_CD19];

/// One TFQ6 rate's decode parameters.
///
/// Upstream: `tfq6_format.zig:22  pub const RateSpec`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RateSpec {
    pub k_sc: u32,
    pub f_bits: u32,
    pub a_mul: u32,
    pub b_mul: u32,
    pub bias_byte: u32,
    pub w_c: u32,
    pub w_tot: u32,
    pub unit_u32: u32,
}

impl RateSpec {
    /// The scale unit as an f32.
    ///
    /// Upstream: `tfq6_format.zig:32  pub fn unitF32`.
    pub fn unit_f32(self) -> f32 {
        f32::from_bits(self.unit_u32)
    }

    /// The words one 128-column block of 128 rows takes.
    ///
    /// Upstream: `tfq6_format.zig:35  pub fn block128Words`.
    pub fn block128_words(self) -> u32 {
        self.w_tot * 64
    }
}

/// Upstream: `tfq6_format.zig:40  pub const rate_specs`.
pub const RATE_SPECS: [RateSpec; 13] = [
    RateSpec {
        k_sc: 0,
        f_bits: 0,
        a_mul: 0,
        b_mul: 0,
        bias_byte: 0,
        w_c: 0,
        w_tot: 0,
        unit_u32: 0,
    },
    RateSpec {
        k_sc: 0,
        f_bits: 0,
        a_mul: 0,
        b_mul: 0,
        bias_byte: 0,
        w_c: 0,
        w_tot: 0,
        unit_u32: 0,
    },
    RateSpec {
        k_sc: 0,
        f_bits: 0,
        a_mul: 0,
        b_mul: 0,
        bias_byte: 0,
        w_c: 0,
        w_tot: 0,
        unit_u32: 0,
    },
    RateSpec {
        k_sc: 6,
        f_bits: 0,
        a_mul: 1,
        b_mul: 0,
        bias_byte: 98,
        w_c: 12,
        w_tot: 12,
        unit_u32: 0x3DD1_EB85,
    },
    RateSpec {
        k_sc: 8,
        f_bits: 0,
        a_mul: 1,
        b_mul: 0,
        bias_byte: 98,
        w_c: 16,
        w_tot: 16,
        unit_u32: 0x3DE5_6042,
    },
    RateSpec {
        k_sc: 6,
        f_bits: 1,
        a_mul: 1,
        b_mul: 6,
        bias_byte: 92,
        w_c: 12,
        w_tot: 20,
        unit_u32: 0x3DC7_AE14,
    },
    RateSpec {
        k_sc: 8,
        f_bits: 1,
        a_mul: 1,
        b_mul: 5,
        bias_byte: 93,
        w_c: 16,
        w_tot: 24,
        unit_u32: 0x3DD9_1687,
    },
    RateSpec {
        k_sc: 6,
        f_bits: 2,
        a_mul: 1,
        b_mul: 3,
        bias_byte: 89,
        w_c: 12,
        w_tot: 28,
        unit_u32: 0x3DCC_CCCD,
    },
    RateSpec {
        k_sc: 8,
        f_bits: 2,
        a_mul: 2,
        b_mul: 5,
        bias_byte: 53,
        w_c: 16,
        w_tot: 32,
        unit_u32: 0x3D54_FDF4,
    },
    RateSpec {
        k_sc: 6,
        f_bits: 3,
        a_mul: 3,
        b_mul: 5,
        bias_byte: 3,
        w_c: 12,
        w_tot: 36,
        unit_u32: 0x3CFD_F3B6,
    },
    RateSpec {
        k_sc: 8,
        f_bits: 3,
        a_mul: 3,
        b_mul: 5,
        bias_byte: 3,
        w_c: 16,
        w_tot: 40,
        unit_u32: 0x3CFD_F3B6,
    },
    RateSpec {
        k_sc: 6,
        f_bits: 4,
        a_mul: 3,
        b_mul: 2,
        bias_byte: 8,
        w_c: 12,
        w_tot: 44,
        unit_u32: 0x3D13_74BC,
    },
    RateSpec {
        k_sc: 8,
        f_bits: 4,
        a_mul: 3,
        b_mul: 2,
        bias_byte: 8,
        w_c: 16,
        w_tot: 48,
        unit_u32: 0x3D16_BB99,
    },
];

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().expect("four bytes"))
}

fn u64_at(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().expect("eight bytes"))
}

fn f32_at(bytes: &[u8], at: usize) -> f32 {
    f32::from_le_bytes(bytes[at..at + 4].try_into().expect("four bytes"))
}

fn put_u32(out: &mut [u8], at: usize, value: u32) {
    out[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

fn put_u64(out: &mut [u8], at: usize, value: u64) {
    out[at..at + 8].copy_from_slice(&value.to_le_bytes());
}

fn put_f32(out: &mut [u8], at: usize, value: f32) {
    out[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

/// The `TFP6` shard header.
///
/// Upstream: `tfq6_format.zig:56  pub const Tfp6Header`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tfp6Header {
    pub magic: u32,
    pub version: u32,
    pub num_tensors: u32,
    pub flags: u32,
    pub off_meta: u64,
    pub off_scales: u64,
    pub off_su_sv: u64,
    pub off_weights: u64,
    pub total_scale_halfs: u64,
    pub total_weight_words: u64,
}

impl Tfp6Header {
    pub const BYTES: usize = 64;

    /// Reads the record from its little-endian bytes.
    pub fn from_le_bytes(bytes: &[u8]) -> Tfp6Header {
        Tfp6Header {
            magic: u32_at(bytes, 0),
            version: u32_at(bytes, 4),
            num_tensors: u32_at(bytes, 8),
            flags: u32_at(bytes, 12),
            off_meta: u64_at(bytes, 16),
            off_scales: u64_at(bytes, 24),
            off_su_sv: u64_at(bytes, 32),
            off_weights: u64_at(bytes, 40),
            total_scale_halfs: u64_at(bytes, 48),
            total_weight_words: u64_at(bytes, 56),
        }
    }

    /// Writes the record as little-endian bytes.
    pub fn to_le_bytes(&self) -> [u8; Self::BYTES] {
        let mut out = [0u8; Self::BYTES];
        put_u32(&mut out, 0, self.magic);
        put_u32(&mut out, 4, self.version);
        put_u32(&mut out, 8, self.num_tensors);
        put_u32(&mut out, 12, self.flags);
        put_u64(&mut out, 16, self.off_meta);
        put_u64(&mut out, 24, self.off_scales);
        put_u64(&mut out, 32, self.off_su_sv);
        put_u64(&mut out, 40, self.off_weights);
        put_u64(&mut out, 48, self.total_scale_halfs);
        put_u64(&mut out, 56, self.total_weight_words);
        out
    }
}

/// One tensor's record in a `TFQ` shard.
///
/// Upstream: `tfq6_format.zig:69  pub const Tfp6TensorMeta`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tfp6TensorMeta {
    pub name: [u8; 56],
    pub r: u32,
    pub c: u32,
    pub orig_r: u32,
    pub orig_c: u32,
    pub rate_x2: u32,
    pub flags: u32,
    pub sc_off: u32,
    pub su_off: u32,
    pub sv_off: u32,
    pub snr_db: f32,
    pub word_off: u64,
    pub word_count: u64,
    pub weight_xxh64: u64,
    pub block_meta_off: u64,
}

impl Default for Tfp6TensorMeta {
    fn default() -> Tfp6TensorMeta {
        Tfp6TensorMeta {
            name: [0; 56],
            r: 0,
            c: 0,
            orig_r: 0,
            orig_c: 0,
            rate_x2: 0,
            flags: 0,
            sc_off: 0,
            su_off: 0,
            sv_off: 0,
            snr_db: 0.0,
            word_off: 0,
            word_count: 0,
            weight_xxh64: 0,
            block_meta_off: 0,
        }
    }
}

impl Tfp6TensorMeta {
    pub const BYTES: usize = 128;

    /// Reads the record from its little-endian bytes.
    pub fn from_le_bytes(bytes: &[u8]) -> Tfp6TensorMeta {
        let mut name = [0u8; 56];
        name.copy_from_slice(&bytes[..56]);
        Tfp6TensorMeta {
            name,
            r: u32_at(bytes, 56),
            c: u32_at(bytes, 60),
            orig_r: u32_at(bytes, 64),
            orig_c: u32_at(bytes, 68),
            rate_x2: u32_at(bytes, 72),
            flags: u32_at(bytes, 76),
            sc_off: u32_at(bytes, 80),
            su_off: u32_at(bytes, 84),
            sv_off: u32_at(bytes, 88),
            snr_db: f32_at(bytes, 92),
            word_off: u64_at(bytes, 96),
            word_count: u64_at(bytes, 104),
            weight_xxh64: u64_at(bytes, 112),
            block_meta_off: u64_at(bytes, 120),
        }
    }

    /// Writes the record as little-endian bytes.
    pub fn to_le_bytes(&self) -> [u8; Self::BYTES] {
        let mut out = [0u8; Self::BYTES];
        out[..56].copy_from_slice(&self.name);
        put_u32(&mut out, 56, self.r);
        put_u32(&mut out, 60, self.c);
        put_u32(&mut out, 64, self.orig_r);
        put_u32(&mut out, 68, self.orig_c);
        put_u32(&mut out, 72, self.rate_x2);
        put_u32(&mut out, 76, self.flags);
        put_u32(&mut out, 80, self.sc_off);
        put_u32(&mut out, 84, self.su_off);
        put_u32(&mut out, 88, self.sv_off);
        put_f32(&mut out, 92, self.snr_db);
        put_u64(&mut out, 96, self.word_off);
        put_u64(&mut out, 104, self.word_count);
        put_u64(&mut out, 112, self.weight_xxh64);
        put_u64(&mut out, 120, self.block_meta_off);
        out
    }

    /// The NUL-terminated name.
    ///
    /// Upstream: `tfq6_format.zig:86  pub fn nameSlice`.
    pub fn name_slice(&self) -> &[u8] {
        let end = self.name.iter().position(|&c| c == 0).unwrap_or(56);
        &self.name[..end]
    }

    /// The original row count when recorded.
    ///
    /// Upstream: `tfq6_format.zig:90  pub fn origR`.
    pub fn orig_r(&self) -> u32 {
        if self.orig_r != 0 {
            self.orig_r
        } else {
            self.r
        }
    }

    /// The original column count when recorded.
    ///
    /// Upstream: `tfq6_format.zig:93  pub fn origC`.
    pub fn orig_c(&self) -> u32 {
        if self.orig_c != 0 {
            self.orig_c
        } else {
            self.c
        }
    }

    /// Whether the tensor carries a `S_u` vector.
    ///
    /// Upstream: `tfq6_format.zig:96  pub fn hasSu`.
    pub fn has_su(&self) -> bool {
        self.flags & FLAG_HAS_SU != 0
    }

    /// Whether the tensor carries a `S_v` vector.
    ///
    /// Upstream: `tfq6_format.zig:99  pub fn hasSv`.
    pub fn has_sv(&self) -> bool {
        self.flags & FLAG_HAS_SV != 0
    }

    /// Whether the rows carry their own rates.
    ///
    /// Upstream: `tfq6_format.zig:102  pub fn isMixed`.
    pub fn is_mixed(&self) -> bool {
        self.flags & FLAG_PER_ROWBLK_RATE != 0
    }

    /// Whether the Hadamard rotation is A8.
    ///
    /// Upstream: `tfq6_format.zig:105  pub fn hasA8`.
    pub fn has_a8(&self) -> bool {
        self.flags & FLAG_A8_HADAMARD != 0
    }
}

/// A mixed-rate tensor's per-row-block rates and word offsets.
///
/// Upstream: `tfq6_format.zig:110  pub const RowblkMeta`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RowblkMeta<'b> {
    pub rates: &'b [u8],
    pub word_offs: Vec<u64>,
}

/// The MoE activation mode.
///
/// Upstream: `tfq6_format.zig:111  pub const MoeActMode`.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoeActMode {
    SwigluClamp = 0,
    SwigluPlain = 1,
    SwigluSoftcap = 2,
    Relu2 = 3,
}

/// One expert's offsets in a MoE tensor.
///
/// Upstream: `tfq6_format.zig:113  pub const ExpertMeta`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExpertMeta {
    pub gate_word_off: u64,
    pub up_word_off: u64,
    pub down_word_off: u64,
    pub gate_sc_off: u32,
    pub up_sc_off: u32,
    pub down_sc_off: u32,
    pub gate_su_off: u32,
    pub gate_sv_off: u32,
    pub up_su_off: u32,
    pub up_sv_off: u32,
    pub down_su_off: u32,
    pub down_sv_off: u32,
    pub gate_rate_x2: u32,
    pub up_rate_x2: u32,
    pub down_rate_x2: u32,
    pub flags: u32,
    pub pad0: u32,
}

impl ExpertMeta {
    pub const BYTES: usize = 80;

    /// Whether the expert has a gate projection.
    ///
    /// Upstream: `tfq6_format.zig:132  pub fn hasGate`.
    pub fn has_gate(&self) -> bool {
        self.gate_rate_x2 != 0
    }

    /// Reads the record from its little-endian bytes.
    pub fn from_le_bytes(bytes: &[u8]) -> ExpertMeta {
        ExpertMeta {
            gate_word_off: u64_at(bytes, 0),
            up_word_off: u64_at(bytes, 8),
            down_word_off: u64_at(bytes, 16),
            gate_sc_off: u32_at(bytes, 24),
            up_sc_off: u32_at(bytes, 28),
            down_sc_off: u32_at(bytes, 32),
            gate_su_off: u32_at(bytes, 36),
            gate_sv_off: u32_at(bytes, 40),
            up_su_off: u32_at(bytes, 44),
            up_sv_off: u32_at(bytes, 48),
            down_su_off: u32_at(bytes, 52),
            down_sv_off: u32_at(bytes, 56),
            gate_rate_x2: u32_at(bytes, 60),
            up_rate_x2: u32_at(bytes, 64),
            down_rate_x2: u32_at(bytes, 68),
            flags: u32_at(bytes, 72),
            pad0: u32_at(bytes, 76),
        }
    }
}

const _: () = assert!(std::mem::size_of::<Tfp6Header>() == 64);
const _: () = assert!(std::mem::size_of::<Tfp6TensorMeta>() == 128);
const _: () = assert!(std::mem::size_of::<ExpertMeta>() == 80);
const _: () = assert!(std::mem::align_of::<ExpertMeta>() == 8);

/// Why a TFQ6 record refused.
///
/// Upstream: `tfq6_format.zig:144  pub const Error`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidTfq6Shard,
    InvalidTfq6Rate,
    InvalidTfq6Geometry,
    Tfq6ChecksumMismatch,
    Tfq6Overflow,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::InvalidTfq6Shard => "invalid TFQ6 shard",
            Error::InvalidTfq6Rate => "invalid TFQ6 rate",
            Error::InvalidTfq6Geometry => "invalid TFQ6 geometry",
            Error::Tfq6ChecksumMismatch => "TFQ6 checksum mismatch",
            Error::Tfq6Overflow => "TFQ6 size overflow",
        })
    }
}

impl std::error::Error for Error {}

/// Whether `rate_x2` names a rate row.
///
/// Upstream: `tfq6_format.zig:146  pub fn validRateX2`.
pub fn valid_rate_x2(rate_x2: u32) -> bool {
    (3..=12).contains(&rate_x2)
}

/// The rate's decode parameters.
///
/// Upstream: `tfq6_format.zig:149  pub fn rateSpec`.
pub fn rate_spec(rate_x2: u32) -> Result<RateSpec, Error> {
    if valid_rate_x2(rate_x2) {
        Ok(RATE_SPECS[rate_x2 as usize])
    } else {
        Err(Error::InvalidTfq6Rate)
    }
}

/// Upstream: `tfq6_format.zig:152  pub fn alignUp16k`.
pub fn align_up16k(x: u64) -> u64 {
    (x + ALIGN_16K as u64 - 1) & !(ALIGN_16K as u64 - 1)
}

/// Upstream: `tfq6_format.zig:155  pub fn alignUp8`.
pub fn align_up8(x: u64) -> u64 {
    (x + 7) & !7
}

/// The bytes a mixed-rate tensor's block metadata takes.
///
/// Upstream: `tfq6_format.zig:158  pub fn rowblkMetaBytes`.
pub fn rowblk_meta_bytes(nbr: u32) -> u64 {
    align_up8(u64::from(nbr)) + (u64::from(nbr) + 1) * 8
}

/// The scale half count of an `[r, c]` matrix.
///
/// Upstream: `tfq6_format.zig:161  pub fn matScales`.
pub fn mat_scales(r: u32, c: u32) -> u64 {
    u64::from(r / 128) * u64::from(c / 128)
}

/// Whether a half is finite.
///
/// Upstream: `tfq6_format.zig:164  pub fn f16IsFinite`.
pub fn f16_is_finite(h: u16) -> bool {
    h & 0x7C00 != 0x7C00
}

/// `off..off+len` inside `limit`.
///
/// Upstream: `tfq6_format.zig:167  fn checkRange`.
fn check_range(off: u64, len: u64, limit: u64) -> bool {
    off <= limit && len <= limit - off
}

/// The `u32` word count of one tensor.
///
/// Upstream: `tfq6_format.zig:171  pub fn tensorU32Words`.
pub fn tensor_u32_words(r: u32, c: u32, rate_x2: u32) -> Result<u64, Error> {
    if r == 0 || c == 0 || r % 128 != 0 || c % 128 != 0 {
        return Err(Error::InvalidTfq6Geometry);
    }
    let rp = rate_spec(rate_x2)?;
    let blks = u64::from(r / 128)
        .checked_mul(u64::from(c / 128))
        .ok_or(Error::Tfq6Overflow)?;
    blks.checked_mul(u64::from(rp.block128_words()))
        .ok_or(Error::Tfq6Overflow)
}

/// A validated `TFQ` shard.
///
/// Upstream: `tfq6_format.zig:178  pub const Tfp6Shard`.
#[derive(Clone, Debug, PartialEq)]
pub struct Tfp6Shard<'b> {
    pub bytes: &'b [u8],
    pub header: Tfp6Header,
    pub metas: Vec<Tfp6TensorMeta>,
    pub scales: Vec<u16>,
    pub su_sv: Vec<u16>,
    pub weights: Vec<u32>,
}

impl Tfp6Shard<'_> {
    /// The first tensor with this name.
    ///
    /// Upstream: `tfq6_format.zig:186  pub fn find`.
    pub fn find(&self, name: &str) -> Option<&Tfp6TensorMeta> {
        self.metas
            .iter()
            .find(|m| m.name_slice() == name.as_bytes())
    }

    /// A tensor's weight words.
    ///
    /// Upstream: `tfq6_format.zig:190  pub fn tensorWords`.
    pub fn tensor_words(&self, m: &Tfp6TensorMeta) -> &[u32] {
        &self.weights[m.word_off as usize..][..m.word_count as usize]
    }

    /// A tensor's scale halves.
    ///
    /// Upstream: `tfq6_format.zig:193  pub fn tensorScales`.
    pub fn tensor_scales(&self, m: &Tfp6TensorMeta) -> &[u16] {
        &self.scales[m.sc_off as usize..][..mat_scales(m.r, m.c) as usize]
    }

    /// A tensor's `S_u` halves.
    ///
    /// Upstream: `tfq6_format.zig:196  pub fn tensorSu`.
    pub fn tensor_su(&self, m: &Tfp6TensorMeta) -> Option<&[u16]> {
        if m.has_su() {
            Some(&self.su_sv[m.su_off as usize..][..m.c as usize])
        } else {
            None
        }
    }

    /// A tensor's `S_v` halves.
    ///
    /// Upstream: `tfq6_format.zig:199  pub fn tensorSv`.
    pub fn tensor_sv(&self, m: &Tfp6TensorMeta) -> Option<&[u16]> {
        if m.has_sv() {
            Some(&self.su_sv[m.sv_off as usize..][..m.r as usize])
        } else {
            None
        }
    }

    /// A mixed-rate tensor's block metadata.
    ///
    /// Upstream: `tfq6_format.zig:202  pub fn rowblkMeta`.
    pub fn rowblk_meta(&self, m: &Tfp6TensorMeta) -> Option<RowblkMeta<'_>> {
        if !m.is_mixed() {
            return None;
        }
        let nbr = (m.r / 128) as usize;
        let base = m.block_meta_off as usize;
        let offs_off = align_up8(m.r as u64 / 128) as usize;
        let rates = &self.bytes[base..][..nbr];
        let raw = &self.bytes[base + offs_off..][..(nbr + 1) * 8];
        let word_offs = raw
            .chunks_exact(8)
            .map(|p| u64::from_le_bytes(p.try_into().expect("eight bytes")))
            .collect();
        Some(RowblkMeta { rates, word_offs })
    }
}

/// Validates a `TFQ` v6 shard against all normative container,
/// finite-fp16, mixed-meta, and XXH64 checks.
///
/// Upstream: `tfq6_format.zig:215  pub fn validateTfp6Shard`.
pub fn validate_tfp6_shard(bytes: &[u8]) -> Result<Tfp6Shard<'_>, Error> {
    if bytes.len() < Tfp6Header::BYTES || bytes.len() % ALIGN_16K != 0 {
        return Err(Error::InvalidTfq6Shard);
    }
    let h = Tfp6Header::from_le_bytes(&bytes[..Tfp6Header::BYTES]);
    if h.magic != MAGIC_TFP6 || h.version != FORMAT_VERSION || (h.flags & !VALID_HDR_FLAGS) != 0 {
        return Err(Error::InvalidTfq6Shard);
    }
    if h.off_scales % ALIGN_16K as u64 != 0
        || h.off_su_sv % ALIGN_16K as u64 != 0
        || h.off_weights % ALIGN_16K as u64 != 0
    {
        return Err(Error::InvalidTfq6Shard);
    }
    let meta_bytes = u64::from(h.num_tensors)
        .checked_mul(Tfp6TensorMeta::BYTES as u64)
        .ok_or(Error::Tfq6Overflow)?;
    let sc_bytes = h
        .total_scale_halfs
        .checked_mul(2)
        .ok_or(Error::Tfq6Overflow)?;
    let w_bytes = h
        .total_weight_words
        .checked_mul(4)
        .ok_or(Error::Tfq6Overflow)?;
    if h.off_meta < Tfp6Header::BYTES as u64
        || !check_range(h.off_meta, meta_bytes, h.off_scales)
        || !check_range(h.off_scales, sc_bytes, h.off_su_sv)
        || h.off_su_sv > h.off_weights
        || !check_range(h.off_weights, w_bytes, bytes.len() as u64)
    {
        return Err(Error::InvalidTfq6Shard);
    }

    let raw_meta = &bytes[h.off_meta as usize..][..meta_bytes as usize];
    let metas: Vec<Tfp6TensorMeta> = raw_meta
        .chunks_exact(Tfp6TensorMeta::BYTES)
        .map(Tfp6TensorMeta::from_le_bytes)
        .collect();
    let scales: Vec<u16> = bytes[h.off_scales as usize..][..sc_bytes as usize]
        .chunks_exact(2)
        .map(|p| u16::from_le_bytes(p.try_into().expect("two bytes")))
        .collect();
    let susv_cap_halfs: u64 = (h.off_weights - h.off_su_sv) / 2;
    let su_sv: Vec<u16> = bytes[h.off_su_sv as usize..h.off_weights as usize]
        .chunks_exact(2)
        .map(|p| u16::from_le_bytes(p.try_into().expect("two bytes")))
        .collect();
    let weights: Vec<u32> = bytes[h.off_weights as usize..][..w_bytes as usize]
        .chunks_exact(4)
        .map(|p| u32::from_le_bytes(p.try_into().expect("four bytes")))
        .collect();

    let mut max_susv_end: u64 = h.off_su_sv;
    for (i, m) in metas.iter().enumerate() {
        let nul = m
            .name
            .iter()
            .position(|&c| c == 0)
            .ok_or(Error::InvalidTfq6Shard)?;
        if nul == 0 {
            return Err(Error::InvalidTfq6Shard);
        }
        for prev in &metas[..i] {
            if prev.name_slice() == &m.name[..nul] {
                return Err(Error::InvalidTfq6Shard);
            }
        }
        if (m.flags & !VALID_META_FLAGS) != 0 || !m.snr_db.is_finite() {
            return Err(Error::InvalidTfq6Shard);
        }
        if m.r == 0 || m.c == 0 || m.r % 128 != 0 || m.c % 128 != 0 {
            return Err(Error::InvalidTfq6Geometry);
        }
        if m.orig_r != 0 && (m.orig_r > m.r || m.r - m.orig_r >= 128) {
            return Err(Error::InvalidTfq6Geometry);
        }
        if m.orig_c != 0 && (m.orig_c > m.c || m.c - m.orig_c >= 128) {
            return Err(Error::InvalidTfq6Geometry);
        }
        // S_u and S_v start on four-half boundaries: the kernels read them
        // four halves (8 bytes) at a time.
        if m.has_su() {
            if m.su_off == NO_VEC
                || m.su_off % 4 != 0
                || !check_range(u64::from(m.su_off), u64::from(m.c), susv_cap_halfs)
            {
                return Err(Error::InvalidTfq6Shard);
            }
            if su_sv[m.su_off as usize..][..m.c as usize]
                .iter()
                .any(|&hv| !f16_is_finite(hv))
            {
                return Err(Error::InvalidTfq6Shard);
            }
            max_susv_end =
                max_susv_end.max(h.off_su_sv + (u64::from(m.su_off) + u64::from(m.c)) * 2);
        }
        if m.has_sv() {
            if m.sv_off == NO_VEC
                || m.sv_off % 4 != 0
                || !check_range(u64::from(m.sv_off), u64::from(m.r), susv_cap_halfs)
            {
                return Err(Error::InvalidTfq6Shard);
            }
            if su_sv[m.sv_off as usize..][..m.r as usize]
                .iter()
                .any(|&hv| !f16_is_finite(hv))
            {
                return Err(Error::InvalidTfq6Shard);
            }
            max_susv_end =
                max_susv_end.max(h.off_su_sv + (u64::from(m.sv_off) + u64::from(m.r)) * 2);
        }
    }

    for m in &metas {
        let nbr: u32 = m.r / 128;
        let nbc: u64 = u64::from(m.c / 128);
        let n_sc = mat_scales(m.r, m.c);
        if !check_range(u64::from(m.sc_off), n_sc, h.total_scale_halfs)
            || !check_range(m.word_off, m.word_count, h.total_weight_words)
        {
            return Err(Error::InvalidTfq6Shard);
        }
        if scales[m.sc_off as usize..][..n_sc as usize]
            .iter()
            .any(|&hv| !f16_is_finite(hv))
        {
            return Err(Error::InvalidTfq6Shard);
        }
        if !m.is_mixed() {
            if !valid_rate_x2(m.rate_x2) || m.block_meta_off != 0 {
                return Err(Error::InvalidTfq6Shard);
            }
            if m.word_count != tensor_u32_words(m.r, m.c, m.rate_x2)? {
                return Err(Error::InvalidTfq6Shard);
            }
        } else {
            let bm_len = rowblk_meta_bytes(nbr);
            if m.rate_x2 != 0
                || m.block_meta_off == 0
                || (m.block_meta_off & 7) != 0
                || m.block_meta_off < max_susv_end
                || !check_range(m.block_meta_off, bm_len, h.off_weights)
            {
                return Err(Error::InvalidTfq6Shard);
            }
            let bm = &bytes[m.block_meta_off as usize..][..bm_len as usize];
            let offs_pos = align_up8(u64::from(nbr)) as usize;
            if bm[nbr as usize..offs_pos].iter().any(|&pb| pb != 0) {
                return Err(Error::InvalidTfq6Shard);
            }
            let offs: Vec<u64> = bm[offs_pos..]
                .chunks_exact(8)
                .map(|p| u64::from_le_bytes(p.try_into().expect("eight bytes")))
                .collect();
            if offs[0] != 0 {
                return Err(Error::InvalidTfq6Shard);
            }
            let mut cur: u64 = 0;
            for br in 0..nbr as usize {
                let r2: u32 = u32::from(bm[br]);
                if !valid_rate_x2(r2) {
                    return Err(Error::InvalidTfq6Rate);
                }
                cur = cur
                    .checked_add(nbc * 256 * u64::from(r2))
                    .ok_or(Error::Tfq6Overflow)?;
                if offs[br + 1] != cur {
                    return Err(Error::InvalidTfq6Shard);
                }
            }
            if cur != m.word_count {
                return Err(Error::InvalidTfq6Shard);
            }
        }
        let w_start = (h.off_weights + m.word_off * 4) as usize;
        if xxhash64::hash(0, &bytes[w_start..][..m.word_count as usize * 4]) != m.weight_xxh64 {
            return Err(Error::Tfq6ChecksumMismatch);
        }
    }
    Ok(Tfp6Shard {
        bytes,
        header: h,
        metas,
        scales,
        su_sv,
        weights,
    })
}

/// Rotates the 18-bit SWAR lane.
///
/// Upstream: `tfq6_format.zig:299  fn ror18_7`.
fn ror18_7(x: u32) -> u32 {
    ((x >> 7) | (x << 11)) & TFQ6_MASK
}

/// Pure-ALU zero-LUT IH-4 SWAR tile decoder producing exact signed `int8`
/// weights in `[-125, +125]`.
///
/// Upstream: `tfq6_format.zig:304  pub fn decodeTileI8`.
pub fn decode_tile_i8(
    words: &[u32],
    rate_x2: u32,
    out_i8: &mut [i8; 256],
    out_states: Option<&mut [u32; 64]>,
) -> Result<(), Error> {
    let rp = rate_spec(rate_x2)?;
    if words.len() < rp.w_tot as usize {
        return Err(Error::InvalidTfq6Geometry);
    }
    let k_sc = rp.k_sc;
    let b0_base: u32 = 32 - TFQ6_L + rp.k_sc;
    let win_sh: u32 = 64 - (TFQ6_L + rp.k_sc);
    let b2: u32 = 2 * rp.b_mul;
    let bias_swar: u32 = rp.bias_byte.wrapping_mul(0x0101_0101);

    let mut states = [0u32; 64];
    for l in 0..32 {
        let b0: u32 = b0_base + (2 * rp.k_sc) * l as u32;
        let widx = (b0 >> 5) as usize;
        let off: u32 = b0 & 31;
        let t0w: u64 = if widx == 0 {
            u64::from(TFQ6_SEED)
        } else {
            u64::from(words[widx - 1])
        };
        let t1w: u64 = if widx < rp.w_c as usize {
            u64::from(words[widx])
        } else {
            0
        };
        let win: u32 = ((((t0w << 32) | t1w) << off) >> win_sh) as u32;
        states[2 * l] = (win >> k_sc) & TFQ6_MASK;
        states[2 * l + 1] = win & TFQ6_MASK;
    }

    let mut states_out = out_states;
    for t in 0..64 {
        let x = states[t];
        if let Some(os) = states_out.as_deref_mut() {
            os[t] = x;
        }
        let a = x.wrapping_mul(M0[t & 3]);
        let b = ror18_7(x).wrapping_mul(M1[t & 3]);
        let s4 = (a & 0x0F0F_0F0F)
            .wrapping_add((a >> 4) & 0x0F0F_0F0F)
            .wrapping_add(b & 0x0F0F_0F0F)
            .wrapping_add((b >> 4) & 0x0F0F_0F0F);
        let mut u = s4.wrapping_mul(rp.a_mul);
        match rp.f_bits {
            0 => {}
            1 => {
                u = u.wrapping_add(
                    ((words[rp.w_c as usize + (t >> 3)] >> (t & 7)) & 0x0101_0101).wrapping_mul(b2),
                );
            }
            2 => {
                u = u.wrapping_add(
                    ((words[rp.w_c as usize + (t >> 2)] >> ((t & 3) * 2)) & 0x0303_0303)
                        .wrapping_mul(b2),
                );
            }
            3 => {
                let wi = t >> 3;
                let sh = (t & 7) as u32;
                let p0 = (words[rp.w_c as usize + wi] >> sh) & 0x0101_0101;
                let p1 = (words[rp.w_c as usize + wi + 8] >> sh) & 0x0101_0101;
                let p2 = (words[rp.w_c as usize + wi + 16] >> sh) & 0x0101_0101;
                u = u.wrapping_add((p0 | (p1 << 1) | (p2 << 2)).wrapping_mul(b2));
            }
            4 => {
                u = u.wrapping_add(
                    ((words[rp.w_c as usize + (t >> 1)] >> ((t & 1) * 4)) & 0x0F0F_0F0F)
                        .wrapping_mul(b2),
                );
            }
            _ => return Err(Error::InvalidTfq6Rate),
        }
        let pk = u.wrapping_add(bias_swar) ^ 0x8080_8080;
        for v in 0..4 {
            let wv = ((pk >> (8 * v)) as u8) as i8;
            if !(-125..=125).contains(&wv) {
                return Err(Error::InvalidTfq6Shard);
            }
            out_i8[t * 4 + v] = wv;
        }
    }
    Ok(())
}

/// Orthonormal 1D Sylvester FWHT-128 in f64 (`H_128 / sqrt(128)`).
///
/// Upstream: `tfq6_format.zig:357  pub fn fwht128`.
pub fn fwht128(x: &mut [f64; 128]) {
    let mut h = 1;
    while h < 128 {
        let mut i = 0;
        while i < 128 {
            for j in 0..h {
                let a = x[i + j];
                let b = x[i + j + h];
                x[i + j] = a + b;
                x[i + j + h] = a - b;
            }
            i += 2 * h;
        }
        h <<= 1;
    }
    let inv = 1.0 / (128.0f64).sqrt();
    for slot in x.iter_mut() {
        *slot *= inv;
    }
}

/// Rounds to the nearest integer, ties to even.
///
/// Upstream: `tfq6_format.zig:374  pub fn rintF64`.
pub fn rint_f64(x: f64) -> f64 {
    let f = x.floor();
    let diff = x - f;
    if diff > 0.5 {
        return f + 1.0;
    }
    if diff < 0.5 {
        return f;
    }
    if f % 2.0 == 0.0 { f } else { f + 1.0 }
}

/// Normative f64 `A16` or `A8` (`use_a8=true`) matvec (`y = W @ x`) for one
/// uniform TFQ matrix.
///
/// Upstream: `tfq6_format.zig:383  pub fn matvecRef`.
#[allow(clippy::too_many_arguments)]
pub fn matvec_ref(
    words: &[u32],
    scales_u16: &[u16],
    r: u32,
    c: u32,
    rate_x2: u32,
    su_u16: Option<&[u16]>,
    sv_u16: Option<&[u16]>,
    x: &[f32],
    use_a8: bool,
    y_out: &mut [f64],
) -> Result<(), Error> {
    let rp = rate_spec(rate_x2)?;
    if words.len() < tensor_u32_words(r, c, rate_x2)? as usize
        || scales_u16.len() < mat_scales(r, c) as usize
        || x.len() < c as usize
        || y_out.len() < r as usize
    {
        return Err(Error::InvalidTfq6Geometry);
    }
    let nbr = (r / 128) as usize;
    let nbc = (c / 128) as usize;
    let unit = f64::from(rp.unit_f32());
    let mut tile = [0i8; 256];
    let mut x_rot = [0f64; 128];
    let mut x_i8 = [0i8; 128];
    for br in 0..nbr {
        let mut acc = [0f64; 128];
        for bc in 0..nbc {
            for (lc, slot) in x_rot.iter_mut().enumerate() {
                let col = bc * 128 + lc;
                let suf = match su_u16 {
                    Some(su) => f64::from(half_to_f32(su[col])),
                    None => 1.0,
                };
                *slot = f64::from(x[col]) * suf;
            }
            fwht128(&mut x_rot);
            let mut x_sc = 1.0;
            if use_a8 {
                let mut amax: f64 = 0.0;
                for &value in &x_rot {
                    amax = amax.max(value.abs());
                }
                if amax > 0.0 {
                    x_sc = amax / 127.0;
                    let inv_sc = 1.0 / x_sc;
                    for j in 0..128 {
                        x_i8[j] = rint_f64(x_rot[j] * inv_sc).clamp(-127.0, 127.0) as i8;
                    }
                } else {
                    x_sc = 0.0;
                    x_i8 = [0; 128];
                }
            }
            let idx = br * nbc + bc;
            let sc_tot = x_sc * (f64::from(half_to_f32(scales_u16[idx])) * unit);
            let b_off = idx * rp.block128_words() as usize;
            for tc8 in 0..8 {
                for tr8 in 0..8 {
                    let at = b_off + (8 * tc8 + tr8) * rp.w_tot as usize;
                    decode_tile_i8(&words[at..][..rp.w_tot as usize], rate_x2, &mut tile, None)?;
                    for lr in 0..16 {
                        if use_a8 {
                            let mut dot: i32 = 0;
                            for lc in 0..16 {
                                dot +=
                                    i32::from(tile[lr * 16 + lc]) * i32::from(x_i8[tc8 * 16 + lc]);
                            }
                            acc[tr8 * 16 + lr] += f64::from(dot) * sc_tot;
                        } else {
                            let mut sum: f64 = 0.0;
                            for lc in 0..16 {
                                sum += f64::from(tile[lr * 16 + lc]) * x_rot[tc8 * 16 + lc];
                            }
                            acc[tr8 * 16 + lr] += sum * sc_tot;
                        }
                    }
                }
            }
        }
        fwht128(&mut acc);
        for (lr, &value) in acc.iter().enumerate() {
            let row = br * 128 + lr;
            let svf = match sv_u16 {
                Some(sv) => f64::from(half_to_f32(sv[row])),
                None => 1.0,
            };
            y_out[row] = value * svf;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_rng::Rng;

    /// The normative tile vectors from FORMAT_V6.md.
    ///
    /// Upstream: `tfq6_format.zig:179  const Vec`.
    struct Vector {
        r2: u32,
        max_abs: i32,
        i8_xxh: u64,
        f32_xxh: u64,
        sum: i64,
        l2: i64,
        s0: u32,
        s63: u32,
        words: &'static [u32],
    }

    const VECTORS: &[Vector] = &[
        Vector {
            r2: 3,
            max_abs: 24,
            i8_xxh: 0xd0e43863801faa1a,
            f32_xxh: 0x2c1a95457ccb9352,
            sum: 193,
            l2: 18097,
            s0: 169654,
            s63: 134123,
            words: &[
                0xdbfa27b5, 0xddfee48f, 0x3cfa8610, 0x9ccbaca2, 0xf6a1b10a, 0xf1115a90, 0xf774d7f6,
                0xae7aff1b, 0xe43303c2, 0xb4afdf01, 0x68a0e9ae, 0x0a1e0beb,
            ],
        },
        Vector {
            r2: 4,
            max_abs: 27,
            i8_xxh: 0x632d0560c2e052fd,
            f32_xxh: 0x9f5150fa8bc7c47d,
            sum: -184,
            l2: 22046,
            s0: 154276,
            s63: 91681,
            words: &[
                0xa445b598, 0x7fd76471, 0x83c7d229, 0x319e27c3, 0xbd5820d4, 0xbaf7c0b3, 0x9ed2c2d1,
                0x08b49a2c, 0xd1c15ff4, 0xa236244e, 0x775d9bba, 0x09b03c39, 0x10253fe3, 0xfb4a6017,
                0x859bdcb7, 0xfe416621,
            ],
        },
        Vector {
            r2: 5,
            max_abs: 31,
            i8_xxh: 0xf0ef198420730ece,
            f32_xxh: 0x5df70337a0ed911c,
            sum: 456,
            l2: 27344,
            s0: 169601,
            s63: 76335,
            words: &[
                0x074e9496, 0x30123e25, 0x4d76b1e6, 0x798b3772, 0x3877a9b0, 0x9cd90ab0, 0xefeb31ab,
                0x161feeb3, 0x3f5fa116, 0x422bd41d, 0x549362eb, 0x44592a2f, 0xd45b5780, 0x7f5cbbf4,
                0x3cba8668, 0x24c58815, 0x1dcda988, 0x388f7f0f, 0xfa427cff, 0xd8f1ce6e,
            ],
        },
        Vector {
            r2: 6,
            max_abs: 28,
            i8_xxh: 0x619b50de978e9d4f,
            f32_xxh: 0xd490ecb920eb62b7,
            sum: 198,
            l2: 26922,
            s0: 154292,
            s63: 175723,
            words: &[
                0xb4471ee9, 0x1e221489, 0x6beba640, 0x2ef8611b, 0xa6d06ccd, 0x9120f0f2, 0xaabca900,
                0x68f99f48, 0xa4d6d4b6, 0xc5a75ba7, 0xd43004b4, 0x6f7a945b, 0xfabd95f3, 0xae279a1c,
                0x6dcfffc7, 0xcc4aae6b, 0xf06fae1d, 0xe2b644ba, 0x319a0392, 0xae89d05e, 0x2ceb7fb4,
                0xe852fa26, 0xc1170d66, 0x47df48a3,
            ],
        },
        Vector {
            r2: 7,
            max_abs: 32,
            i8_xxh: 0x76e00733b9d5b629,
            f32_xxh: 0x20514d0bfb8c629a,
            sum: -245,
            l2: 36037,
            s0: 169620,
            s63: 206002,
            words: &[
                0x53f1fa36, 0xd6228bc0, 0xef0d2938, 0x509a2d78, 0x1984caf0, 0xcf897755, 0x2f5328fe,
                0x8f157028, 0x9ed0ce83, 0x41f9d273, 0xb8d0b091, 0x0eeb24b2, 0x18d274c6, 0x07e29357,
                0xd87ed945, 0xc5dfd366, 0x0a8adb6c, 0x4093c896, 0x4c04e191, 0x19190418, 0xe4f60995,
                0x98d00fbb, 0x47f0b52f, 0xe9dc3852, 0x4b24eb53, 0xa4d3e556, 0x5b07b8e8, 0xb4406f89,
            ],
        },
        Vector {
            r2: 8,
            max_abs: 57,
            i8_xxh: 0xf293aee177a99b73,
            f32_xxh: 0xa3db5ebca10dc6ed,
            sum: 290,
            l2: 129888,
            s0: 154231,
            s63: 34265,
            words: &[
                0x7782a325, 0xc022a3ef, 0xa0449390, 0x8bc35607, 0x7cfafa40, 0xf9bebf45, 0x4c87b8c1,
                0x00d76532, 0x0c8ef153, 0xc392382d, 0xca01eafa, 0xa77cdfbc, 0x690901e0, 0x79d2f118,
                0xe0d0b3b0, 0xcbb885d9, 0x6cb7370a, 0x7df14c37, 0x011050b1, 0x1c8b09c6, 0xd3b0f0df,
                0x9555dfb7, 0xc09a9a7d, 0x0ce0b910, 0xdea2e8b7, 0x843cef14, 0x002e7e49, 0x62fafd4a,
                0x1cb647d8, 0xa10d9037, 0xb3216695, 0xf98de9ea,
            ],
        },
        Vector {
            r2: 9,
            max_abs: 91,
            i8_xxh: 0xe572febc9769556f,
            f32_xxh: 0x7c48c7f0433c7584,
            sum: 418,
            l2: 336630,
            s0: 169619,
            s63: 200808,
            words: &[
                0x4f666a14, 0x1cbf1059, 0x9485c71a, 0x9c2bba72, 0x0699b9d0, 0x4df06e07, 0x840ffa56,
                0xa382bfec, 0xf27fca7c, 0x106a447f, 0x718cea84, 0x499f1068, 0x4c983c93, 0xcf8dfc1e,
                0x880866b1, 0x4b9d385b, 0x6d8dba76, 0x476bfd6e, 0x36b5030c, 0x7c4037d3, 0x97838ad1,
                0x08b84efb, 0xbdb28795, 0x4c616ade, 0x6ae701da, 0xf8b21237, 0x256991d1, 0xf97facb5,
                0x1523d50a, 0x2b1ac477, 0xc8c6bf73, 0x2fefe9de, 0x09f89a0d, 0x04240b10, 0xb2072374,
                0x15c53c48,
            ],
        },
        Vector {
            r2: 10,
            max_abs: 98,
            i8_xxh: 0x7dcda53dc34f9998,
            f32_xxh: 0x92697e32f9f652b1,
            sum: -216,
            l2: 297804,
            s0: 154355,
            s63: 173060,
            words: &[
                0xf3d362fa, 0x5c391937, 0xf647e489, 0xd19c9c66, 0x29d781ec, 0xdb39f605, 0xb28f4e10,
                0x7875ec04, 0x44d9e596, 0x41269e47, 0xcf0dcf4f, 0x09b2b668, 0xa9da53d2, 0x4e769d09,
                0x0ff403c1, 0xe14aa404, 0x4ca088de, 0xb1f65195, 0x232410ec, 0x6fcdb06b, 0xb28a564a,
                0xcbb8e8f6, 0x118c76a6, 0x9d5cafc4, 0xd3ea7f21, 0x120b1fad, 0xbc994a43, 0x8f935c5c,
                0x03e41626, 0xf70e80d8, 0x09c547d8, 0x42240435, 0xc1e15f74, 0x3b34dd2e, 0xd5fdd4de,
                0x11e598a1, 0x1495cdce, 0x133b3a6b, 0xf72624c1, 0x36fd6b68,
            ],
        },
        Vector {
            r2: 11,
            max_abs: 82,
            i8_xxh: 0xf9d089906c549e06,
            f32_xxh: 0x3ee4c34913140a6f,
            sum: -18,
            l2: 248248,
            s0: 169600,
            s63: 18735,
            words: &[
                0x033a9234, 0x79e8d21a, 0xc9549156, 0xaf4107a7, 0x610de283, 0x46519fa7, 0xa67a4233,
                0x5cce1404, 0xdc94e0f6, 0x53e4d2bf, 0xf3e8e726, 0xce74492f, 0xc7358bd0, 0xc70d2402,
                0x7356d02c, 0x63891854, 0xff6c14bf, 0x26abf88b, 0xb3d56a1e, 0x520f4473, 0x76dc7438,
                0x75b00f25, 0x4eb3b2aa, 0x8a3939eb, 0x8bd9526f, 0x2d221013, 0x0152abc7, 0xe78633a1,
                0x837b2b08, 0x1e7be240, 0x94d0b36b, 0x519d83fe, 0x115b60bc, 0xcbfdfa18, 0xcb56197f,
                0x6b5849d7, 0x88656aa9, 0xc6304295, 0xb5faa0e0, 0xec2cbb82, 0x58843d98, 0x5a676447,
                0xb9e9b4f7, 0x49f3897c,
            ],
        },
        Vector {
            r2: 12,
            max_abs: 106,
            i8_xxh: 0x570ce70ee3303ac1,
            f32_xxh: 0x178debab5176a94d,
            sum: 303,
            l2: 281189,
            s0: 154230,
            s63: 96014,
            words: &[
                0x764cf0ff, 0x1669d4ee, 0x2a759be9, 0x26bf20e2, 0x61280e12, 0xf0520417, 0x3bfdaf1b,
                0x14fe0de2, 0xe250b837, 0x2e21cf9c, 0xdb0400c4, 0x07a7e4b7, 0x6a7d501b, 0x0b08aa0c,
                0x014c276f, 0x3fe5770e, 0x0687004f, 0xd7b11da2, 0x813de913, 0xff0dcea9, 0x7fc1e42a,
                0xa4dabf49, 0x7f1540c9, 0x23dcd0c1, 0x9c3bc16d, 0xe606de1b, 0x927568ef, 0x592008c6,
                0x937cb9eb, 0xfc6ea3fb, 0x7d900dec, 0x4bd64337, 0x8b5856b9, 0x60ba2d74, 0x3803245b,
                0xf3396378, 0xf478b758, 0xb237da3e, 0x522e5980, 0xe7aa4eb9, 0x3f37180d, 0xe0c418d6,
                0x78660ed7, 0x989825fe, 0x092e5a08, 0x32d3aaf5, 0xf51c10fe, 0x40043f91,
            ],
        },
    ];

    /// Upstream: `tfq6_format.zig:457  test "TFQ format: all 10 normative tile
    /// vectors match FORMAT_V6.md"`.
    #[test]
    fn all_ten_normative_tile_vectors_match() {
        for vector in VECTORS {
            let mut tile_i8 = [0i8; 256];
            let mut states = [0u32; 64];
            decode_tile_i8(vector.words, vector.r2, &mut tile_i8, Some(&mut states))
                .expect("a tile");
            let mut max_abs: i32 = 0;
            let mut sum: i64 = 0;
            let mut l2: i64 = 0;
            let mut tile_f32 = [0f32; 256];
            let unit = rate_spec(vector.r2).expect("a rate").unit_f32();
            for i in 0..256 {
                let iv = i32::from(tile_i8[i]);
                max_abs = max_abs.max(iv.abs());
                sum += i64::from(iv);
                l2 += i64::from(iv) * i64::from(iv);
                tile_f32[i] = iv as f32 * unit;
            }
            assert_eq!(vector.s0, states[0]);
            assert_eq!(vector.s63, states[63]);
            assert_eq!(vector.max_abs, max_abs);
            assert_eq!(vector.sum, sum);
            assert_eq!(vector.l2, l2);
            let i8_bytes: Vec<u8> = tile_i8.iter().map(|&x| x as u8).collect();
            assert_eq!(vector.i8_xxh, xxhash64::hash(0, &i8_bytes));
            let f32_bytes: Vec<u8> = tile_f32.iter().flat_map(|x| x.to_le_bytes()).collect();
            assert_eq!(vector.f32_xxh, xxhash64::hash(0, &f32_bytes));
        }
    }

    /// The f16 bit pattern of an f32, rounded to nearest even (Rust's f16 is
    /// unstable).
    fn half_bits(value: f32) -> u16 {
        let bits = value.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32;
        let man = bits & 0x7f_ffff;
        if exp == 0xff {
            return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
        }
        let e = exp - 127 + 15;
        if e >= 0x1f {
            return sign | 0x7c00;
        }
        if e <= 0 {
            if e < -10 {
                return sign;
            }
            let m = (man | 0x80_0000) >> (1 - e);
            let mut half = (m >> 13) as u16;
            let rem = m & 0x1fff;
            if rem > 0x1000 || (rem == 0x1000 && half & 1 == 1) {
                half += 1;
            }
            return sign | half;
        }
        let mut half = ((man >> 13) as u16) | ((e as u16) << 10);
        let rem = man & 0x1fff;
        if rem > 0x1000 || (rem == 0x1000 && half & 1 == 1) {
            half += 1;
        }
        sign | half
    }

    /// Upstream: `tfq6_format.zig:497  test "TFQ format: shard validation,
    /// corruption refusal, and A16/A8 matvec agreement"`. The port's PRNG is
    /// the SplitMix stand-in, so the generated data differs; the checks are
    /// the same properties.
    #[test]
    fn shard_validation_corruption_refusal_and_matvec_agreement() {
        assert_eq!(half_bits(0.125), 0x3000);
        assert_eq!(half_bits(0.5), 0x3800);
        assert_eq!(half_bits(1.0), 0x3c00);
        assert_eq!(half_bits(1.5), 0x3e00);
        assert_eq!(half_bits(2.5), 0x4100);
        let wc = tensor_u32_words(128, 128, 9).expect("words") as usize;
        let off_scales: u64 = ALIGN_16K as u64;
        let off_su_sv: u64 = 2 * ALIGN_16K as u64;
        let off_weights: u64 = 3 * ALIGN_16K as u64;
        let mut buf = vec![0u8; align_up16k(off_weights + wc as u64 * 4) as usize];
        let mut rng = Rng::new(0x7F666001);
        for w in buf[off_weights as usize..][..wc * 4].chunks_exact_mut(4) {
            w.copy_from_slice(&rng.less_than(u32::MAX).to_le_bytes());
        }
        let sc_at = off_scales as usize;
        buf[sc_at..sc_at + 2].copy_from_slice(&half_bits(0.125).to_le_bytes());
        for hv in buf[off_su_sv as usize..][..256 * 2].chunks_exact_mut(2) {
            let value = 0.8 + rng.float32() * 0.4;
            hv.copy_from_slice(&half_bits(value).to_le_bytes());
        }

        let mut meta = Tfp6TensorMeta::default();
        meta.name[..6].copy_from_slice(b"proj.0");
        meta.r = 128;
        meta.c = 128;
        meta.rate_x2 = 9;
        meta.flags = FLAG_HAS_SU | FLAG_HAS_SV | FLAG_A8_HADAMARD;
        meta.su_off = 0;
        meta.sv_off = 128;
        meta.snr_db = 24.5;
        meta.word_count = wc as u64;
        meta.weight_xxh64 = xxhash64::hash(0, &buf[off_weights as usize..][..wc * 4]);
        let hdr = Tfp6Header {
            magic: MAGIC_TFP6,
            version: FORMAT_VERSION,
            num_tensors: 1,
            flags: FLAG_A8_HADAMARD,
            off_meta: 64,
            off_scales,
            off_su_sv,
            off_weights,
            total_scale_halfs: 1,
            total_weight_words: wc as u64,
        };
        buf[..64].copy_from_slice(&hdr.to_le_bytes());
        buf[64..192].copy_from_slice(&meta.to_le_bytes());

        let parsed = validate_tfp6_shard(&buf).expect("a shard");
        let m = parsed.find("proj.0").expect("the tensor");
        let mut x = [0f32; 128];
        for xv in &mut x {
            *xv = rng.float32() * 2.0 - 1.0;
        }
        let mut y16 = [0f64; 128];
        let mut y8 = [0f64; 128];
        matvec_ref(
            parsed.tensor_words(m),
            parsed.tensor_scales(m),
            128,
            128,
            9,
            parsed.tensor_su(m),
            parsed.tensor_sv(m),
            &x,
            false,
            &mut y16,
        )
        .expect("A16");
        matvec_ref(
            parsed.tensor_words(m),
            parsed.tensor_scales(m),
            128,
            128,
            9,
            parsed.tensor_su(m),
            parsed.tensor_sv(m),
            &x,
            true,
            &mut y8,
        )
        .expect("A8");
        let mut dot: f64 = 0.0;
        let mut n16: f64 = 0.0;
        let mut n8: f64 = 0.0;
        for i in 0..128 {
            dot += y16[i] * y8[i];
            n16 += y16[i] * y16[i];
            n8 += y8[i] * y8[i];
        }
        assert!(dot / (n16 * n8).sqrt() > 0.9999);
        buf[off_weights as usize] ^= 1;
        assert_eq!(validate_tfp6_shard(&buf), Err(Error::Tfq6ChecksumMismatch));
        buf[off_weights as usize] ^= 1;
        buf[sc_at..sc_at + 2].copy_from_slice(&0x7E00u16.to_le_bytes());
        assert_eq!(validate_tfp6_shard(&buf), Err(Error::InvalidTfq6Shard));
        buf[sc_at..sc_at + 2].copy_from_slice(&half_bits(0.125).to_le_bytes());
        let _ = validate_tfp6_shard(&buf).expect("valid again");
        // In range and finite, but not on a four-half boundary.
        for (off, su) in [(2u32, true), (130u32, false)] {
            let mut bad = meta;
            if su {
                bad.su_off = off;
            } else {
                bad.sv_off = off;
            }
            buf[64..192].copy_from_slice(&bad.to_le_bytes());
            assert_eq!(validate_tfp6_shard(&buf), Err(Error::InvalidTfq6Shard));
        }
    }
}
