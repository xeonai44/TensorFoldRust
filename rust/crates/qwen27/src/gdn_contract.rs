//! Native storage flags and contiguous slot layouts refuse unsupported GDN
//! state before a GPU dispatch.
//!
//! Port of `zig/src/families/qwen27/gdn_contract.zig` (113 lines) — the
//! storage kinds, the params/segment records the kernels read, the shape
//! and byte counts, and the span checks.

use crate::config::Config;
use tensorfold_safetensors::DType;

/// Rows a tree round snapshots at most; longer rounds are chains, which
/// keep none (upstream gdn_contract.zig:7 snapshot_rows).
pub const SNAPSHOT_ROWS: usize = 128;

/// Why a GDN record refused (upstream gdn_contract.zig's error set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    UnsupportedGdnStorage,
    UnsupportedGdnShape,
    BadGdnDispatch,
    BadGdnBuffer,
    Overflow,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::UnsupportedGdnStorage => "the GDN state storage is unsupported",
            Error::UnsupportedGdnShape => "the GDN shape is unsupported",
            Error::BadGdnDispatch => "bad GDN dispatch",
            Error::BadGdnBuffer => "bad GDN buffer",
            Error::Overflow => "the byte count overflows",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for Error {}

/// The state's element type (upstream gdn_contract.zig:5  Storage).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Storage {
    Bf16 = 0,
    F32 = 1,
}

pub fn storage(dtype: DType) -> Result<Storage, Error> {
    match dtype {
        DType::BF16 => Ok(Storage::Bf16),
        DType::F32 => Ok(Storage::F32),
        _ => Err(Error::UnsupportedGdnStorage),
    }
}

fn byte_width(s: Storage) -> usize {
    match s {
        Storage::Bf16 => 2,
        Storage::F32 => 4,
    }
}

/// The weight tensors' storage kinds (upstream gdn_contract.zig:11
/// WeightKinds).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WeightKinds {
    pub conv: Storage,
    pub a_log: Storage,
    pub dt: Storage,
    pub norm: Storage,
}

impl WeightKinds {
    pub fn flags(&self) -> u32 {
        self.conv as u32
            | ((self.a_log as u32) << 1)
            | ((self.dt as u32) << 2)
            | ((self.norm as u32) << 3)
    }
}

/// The params record the kernels read (upstream gdn_contract.zig:21
/// Params; the C layout's exact field order).
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Params {
    pub rows: u32,
    pub nk: u32,
    pub nv: u32,
    pub dk: u32,
    pub dv: u32,
    pub taps: u32,
    pub slots: u32,
    pub weight_flags: u32,
    pub eps: f32,
    /// 0: z, a and b in their own rows; else one fused zba row of this many
    /// values (z, then b, then a).
    pub zba_stride: u32,
    /// 1: a shared round's one-row windows step their state in the scan;
    /// the replay skips them (upstream gdn_contract.zig:42 advance).
    pub advance: u32,
}

/// One stream's segment in the flattened round (upstream gdn_contract.zig:34
/// Segment).
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Segment {
    pub first: u32,
    pub rows: u32,
    pub state_slot: u32,
    pub next_slot: u32,
}

/// One stream's keep (upstream gdn_contract.zig:35  Keep).
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Keep {
    pub first: u32,
    pub rows: u32,
    pub state_slot: u32,
    pub next_slot: u32,
}

/// The derived widths (upstream gdn_contract.zig:37  Shape).
#[derive(Clone, Debug)]
pub struct Shape {
    pub c: Config,
    pub qkv: usize,
    pub value: usize,
    pub state: usize,
    pub conv: usize,
}

impl Shape {
    pub fn init(c: Config) -> Result<Shape, Error> {
        if c.k_heads == 0
            || c.v_heads == 0
            || c.k_heads > 128
            || c.v_heads > 128
            || c.v_heads % c.k_heads != 0
            || c.dk != c.dv
            || c.dk < 32
            || c.dk > 256
            || c.dk % 32 != 0
            || c.conv_kernel < 2
            || c.conv_kernel > 8
        {
            return Err(Error::UnsupportedGdnShape);
        }
        Ok(Shape {
            qkv: c.gdn_qkv_dim(),
            value: c.gdn_value_dim(),
            state: c.gdn_value_dim().checked_mul(c.dk).ok_or(Error::Overflow)?,
            conv: c
                .gdn_qkv_dim()
                .checked_mul(c.conv_kernel - 1)
                .ok_or(Error::Overflow)?,
            c,
        })
    }

    pub fn params(&self, rows: usize, slots: usize, k: WeightKinds) -> Result<Params, Error> {
        if rows == 0
            || rows > crate::gdn_plan::MAX_ROWS
            || slots == 0
            || slots > 128
            || !self.c.eps.is_finite()
            || self.c.eps <= 0.0
        {
            return Err(Error::BadGdnDispatch);
        }
        Ok(Params {
            rows: rows as u32,
            nk: self.c.k_heads as u32,
            nv: self.c.v_heads as u32,
            dk: self.c.dk as u32,
            dv: self.c.dv as u32,
            taps: self.c.conv_kernel as u32,
            slots: slots as u32,
            weight_flags: k.flags(),
            eps: self.c.eps,
            zba_stride: 0,
            advance: 0,
        })
    }
}

pub fn count_bytes(elements: usize, copies: usize, width: usize) -> Result<usize, Error> {
    elements
        .checked_mul(copies)
        .and_then(|c| c.checked_mul(width))
        .ok_or(Error::Overflow)
}

/// The byte counts one dispatch needs (upstream gdn_contract.zig:53
/// Bytes).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bytes {
    pub qkv: usize,
    pub query: usize,
    pub value: usize,
    pub heads: usize,
    pub decay: usize,
    pub state: usize,
    pub snapshots: usize,
    pub history: usize,
    pub conv_weight: usize,
    pub a_log: usize,
    pub dt: usize,
    pub norm: usize,
}

impl Bytes {
    pub fn init(s: &Shape, p: &Params, k: WeightKinds) -> Result<Bytes, Error> {
        let mut expected = s.params(p.rows as usize, p.slots as usize, k)?;
        if p.zba_stride != 0 && (p.zba_stride as usize) < s.value + 2 * s.c.v_heads {
            return Err(Error::BadGdnDispatch);
        }
        expected.zba_stride = p.zba_stride;
        // the byte-identical record (upstream compares the raw bytes; the
        // port compares the fields, the zba_stride having been copied)
        if p.rows != expected.rows
            || p.nk != expected.nk
            || p.nv != expected.nv
            || p.dk != expected.dk
            || p.dv != expected.dv
            || p.taps != expected.taps
            || p.slots != expected.slots
            || p.weight_flags != expected.weight_flags
            || p.eps.to_bits() != expected.eps.to_bits()
            || p.advance != expected.advance
        {
            return Err(Error::BadGdnDispatch);
        }
        Ok(Bytes {
            qkv: count_bytes(s.qkv, p.rows as usize, 2)?,
            query: count_bytes(s.c.k_heads * s.c.dk, p.rows as usize, 2)?,
            value: count_bytes(s.value, p.rows as usize, 2)?,
            heads: count_bytes(s.c.v_heads, p.rows as usize, 2)?,
            decay: count_bytes(s.c.v_heads, p.rows as usize, 4)?,
            state: count_bytes(s.state, p.slots as usize, 4)?,
            snapshots: count_bytes(s.state, (p.rows as usize).min(SNAPSHOT_ROWS), 4)?,
            history: count_bytes(s.conv, p.slots as usize, 2)?,
            conv_weight: count_bytes(s.qkv * s.c.conv_kernel, byte_width(k.conv), 1)?,
            a_log: count_bytes(s.c.v_heads, byte_width(k.a_log), 1)?,
            dt: count_bytes(s.c.v_heads, byte_width(k.dt), 1)?,
            norm: count_bytes(s.c.dv, byte_width(k.norm), 1)?,
        })
    }
}

/// A span's bounds and alignment (upstream gdn_contract.zig:104
/// checkSpan).
pub fn check_span(
    total: usize,
    offset: usize,
    bytes: usize,
    required: usize,
    alignment: usize,
) -> Result<(), Error> {
    if (alignment != 2 && alignment != 4)
        || offset > total
        || bytes > total - offset
        || bytes < required
        || offset % alignment != 0
    {
        return Err(Error::BadGdnBuffer);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> Config {
        Config::default_with(5120, 17408, 64, 248320, 24, 4, 256, 16, 48, 128, 128, 4)
    }

    const NATIVE: WeightKinds = WeightKinds {
        conv: Storage::Bf16,
        a_log: Storage::F32,
        dt: Storage::Bf16,
        norm: Storage::F32,
    };

    /// GDN records have fixed layouts without padding surprises (upstream's
    /// first test, the sizes through the C layout).
    #[test]
    fn the_record_layouts_pin() {
        assert_eq!(44, std::mem::size_of::<Params>());
        assert_eq!(32, std::mem::offset_of!(Params, eps));
        assert_eq!(16, std::mem::size_of::<Segment>());
        assert_eq!(16, std::mem::size_of::<Keep>());
        assert_eq!(
            12,
            std::mem::size_of::<tensorfold_core::tree_slots::Step>()
        );
        assert_eq!(
            4,
            std::mem::offset_of!(tensorfold_core::tree_slots::Step, read_slot)
        );
        assert_eq!(
            8,
            std::mem::offset_of!(tensorfold_core::tree_slots::Step, write_slot)
        );
    }

    /// Native storage keeps all sixteen combinations and refuses an
    /// implicit F16 cast (upstream's second test).
    #[test]
    fn the_storage_kinds_pin() {
        for flags in 0..16u32 {
            let k = WeightKinds {
                conv: if flags & 1 != 0 {
                    Storage::F32
                } else {
                    Storage::Bf16
                },
                a_log: if (flags >> 1) & 1 != 0 {
                    Storage::F32
                } else {
                    Storage::Bf16
                },
                dt: if (flags >> 2) & 1 != 0 {
                    Storage::F32
                } else {
                    Storage::Bf16
                },
                norm: if (flags >> 3) & 1 != 0 {
                    Storage::F32
                } else {
                    Storage::Bf16
                },
            };
            assert_eq!(flags, k.flags());
        }
        assert_eq!(Storage::F32, storage(DType::F32).unwrap());
        assert_eq!(Storage::Bf16, storage(DType::BF16).unwrap());
        assert_eq!(Err(Error::UnsupportedGdnStorage), storage(DType::F16));
    }

    /// Actual target widths and snapshot bytes preserve FP32 state
    /// (upstream's third test).
    #[test]
    fn the_target_widths_pin() {
        let shape = Shape::init(config()).unwrap();
        assert_eq!(10240, shape.qkv);
        assert_eq!(6144, shape.value);
        assert_eq!(786432, shape.state);
        let sizes = Bytes::init(&shape, &shape.params(8, 4, NATIVE).unwrap(), NATIVE).unwrap();
        assert_eq!(8 * 786432 * 4, sizes.snapshots);
        assert_eq!(4 * 786432 * 4, sizes.state);
        assert_eq!(48 * 4, sizes.a_log);
        assert_eq!(48 * 2, sizes.dt);
        assert_eq!(8 * shape.qkv * 2, sizes.qkv);
        assert_eq!(8 * shape.c.k_heads * shape.c.dk * 2, sizes.query);
        assert_eq!(8 * shape.value * 2, sizes.value);
        assert_eq!(4 * shape.conv * 2, sizes.history);
        // upstream gdn_test.zig:79 asserts !@hasField(Bytes, "tails"); the
        // Rust struct no longer declares it, so absence is a compile-time
        // fact (no safe runtime reflection for fields in Rust).
    }

    /// Wrong shape flags and dimensions refuse before an encoder exists
    /// (upstream's fourth test).
    #[test]
    fn the_wrong_shapes_refuse() {
        let mut c = config();
        c.dk = 127;
        assert!(matches!(Shape::init(c), Err(Error::UnsupportedGdnShape)));
        let mut c = config();
        c.v_heads = 47;
        assert!(matches!(Shape::init(c), Err(Error::UnsupportedGdnShape)));
        let shape = Shape::init(config()).unwrap();
        assert!(matches!(
            shape.params(0, 4, NATIVE),
            Err(Error::BadGdnDispatch)
        ));
        assert!(matches!(
            shape.params(8, 129, NATIVE),
            Err(Error::BadGdnDispatch)
        ));
        assert!(shape.params(8, 128, NATIVE).is_ok());
        let mut p = shape.params(8, 4, NATIVE).unwrap();
        p.dk = 64;
        assert!(matches!(
            Bytes::init(&shape, &p, NATIVE),
            Err(Error::BadGdnDispatch)
        ));
        assert!(matches!(
            count_bytes(usize::MAX, 2, 4),
            Err(Error::Overflow)
        ));
    }

    /// Native byte spans accept BF16 alignment and reject unsafe range
    /// arithmetic (upstream's span test).
    #[test]
    fn the_span_checks_pin() {
        assert!(check_span(1024, 2, 1022, 512, 2).is_ok());
        assert!(matches!(
            check_span(1024, 2, 1022, 512, 4),
            Err(Error::BadGdnBuffer)
        ));
        assert!(matches!(
            check_span(1024, 1025, 0, 0, 2),
            Err(Error::BadGdnBuffer)
        ));
        assert!(matches!(
            check_span(1024, 0, 1025, 512, 2),
            Err(Error::BadGdnBuffer)
        ));
        assert!(matches!(
            check_span(1024, 0, 512, 1024, 2),
            Err(Error::BadGdnBuffer)
        ));
    }
}
