//! Raw stored weight layouts with BF16 activations, shared by the Metal and
//! CUDA projection adapters.
//!
//! Port of `zig/src/core/weight_only.zig` (64 lines): the stored formats,
//! the validated buffer sizes, and the range checks the adapters run before
//! any kernel sees a binding.

/// The stored weight format (upstream weight_only.zig:3 Format; the
/// `c_int` representation is the kernels' ABI, the port's discriminant
/// order the same).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum Format {
    Bf16 = 0,
    Mlx4 = 1,
    Mlx8 = 2,
    Fp8 = 3,
    Nvfp4 = 4,
}

/// The scale table's element kind (upstream weight_only.zig:4 Scale).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum Scale {
    Bf16 = 0,
    F16 = 1,
    F32 = 2,
}

/// One projection's shape (upstream weight_only.zig:5 Params; the `extern`
/// field order and the reserved words kept).
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Params {
    pub rows: i32,
    pub n: i32,
    pub k: i32,
    pub format: Format,
    pub group: i32,
    pub scale_kind: Scale,
    pub reserved0: i32,
    pub reserved1: i32,
    pub global_scale: f32,
}

impl Default for Params {
    fn default() -> Params {
        Params {
            rows: 0,
            n: 0,
            k: 0,
            format: Format::Bf16,
            group: 0,
            scale_kind: Scale::Bf16,
            reserved0: 0,
            reserved1: 0,
            global_scale: 1.0,
        }
    }
}

/// The most rows one call takes; rows are independent, so a caller with
/// more slices them.
pub const MAX_ROWS: i32 = 128;

/// The buffers a call needs (upstream weight_only.zig:18 Sizes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sizes {
    pub x: usize,
    pub weight: usize,
    pub scales: usize,
    pub biases: usize,
    pub out: usize,
}

/// The layout's refusals (upstream's error set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightOnlyError {
    WeightOnlyShape,
    WeightOnlyScale,
    WeightOnlyGroup,
    WeightOnlyBuffer,
    WeightOnlyContext,
    WeightOnlyThreads,
    WeightOnlyControl,
}

impl std::fmt::Display for WeightOnlyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            WeightOnlyError::WeightOnlyShape => "WeightOnlyShape",
            WeightOnlyError::WeightOnlyScale => "WeightOnlyScale",
            WeightOnlyError::WeightOnlyGroup => "WeightOnlyGroup",
            WeightOnlyError::WeightOnlyBuffer => "WeightOnlyBuffer",
            WeightOnlyError::WeightOnlyContext => "WeightOnlyContext",
            WeightOnlyError::WeightOnlyThreads => "WeightOnlyThreads",
            WeightOnlyError::WeightOnlyControl => "WeightOnlyControl",
        })
    }
}

impl std::error::Error for WeightOnlyError {}

/// The buffer sizes of one call, every product checked (upstream
/// weight_only.zig:19 validate).
pub fn validate(p: Params) -> Result<Sizes, WeightOnlyError> {
    if p.rows < 1
        || p.rows > MAX_ROWS
        || p.n < 1
        || p.k < 1
        || p.reserved0 != 0
        || p.reserved1 != 0
    {
        return Err(WeightOnlyError::WeightOnlyShape);
    }
    if !p.global_scale.is_finite() {
        return Err(WeightOnlyError::WeightOnlyScale);
    }
    match p.format {
        Format::Mlx4 | Format::Mlx8 => {
            if !(p.group == 32 || p.group == 64 || p.group == 128) || p.k % p.group != 0 {
                return Err(WeightOnlyError::WeightOnlyGroup);
            }
        }
        Format::Nvfp4 => {
            if p.k % 16 != 0 || p.group != 64 {
                return Err(WeightOnlyError::WeightOnlyGroup);
            }
        }
        Format::Bf16 | Format::Fp8 => {
            if p.group != 64 {
                return Err(WeightOnlyError::WeightOnlyGroup);
            }
        }
    }
    let n = p.n as usize;
    let k = p.k as usize;
    let rows = p.rows as usize;
    let nk = n.checked_mul(k).ok_or(WeightOnlyError::WeightOnlyShape)?;
    let scale_bytes: usize = if p.scale_kind == Scale::F32 { 4 } else { 2 };
    let groups = match p.format {
        Format::Mlx4 | Format::Mlx8 => nk / p.group as usize,
        _ => 0,
    };
    let tables = groups
        .checked_mul(scale_bytes)
        .ok_or(WeightOnlyError::WeightOnlyShape)?;
    Ok(Sizes {
        x: rows
            .checked_mul(k)
            .and_then(|v| v.checked_mul(2))
            .ok_or(WeightOnlyError::WeightOnlyShape)?,
        weight: match p.format {
            Format::Bf16 => nk.checked_mul(2).ok_or(WeightOnlyError::WeightOnlyShape)?,
            Format::Mlx4 | Format::Nvfp4 => nk / 2,
            Format::Mlx8 | Format::Fp8 => nk,
        },
        scales: if p.format == Format::Nvfp4 { nk / 16 } else { tables },
        biases: tables,
        out: rows
            .checked_mul(n)
            .and_then(|v| v.checked_mul(2))
            .ok_or(WeightOnlyError::WeightOnlyShape)?,
    })
}

/// One binding's device address and byte length (upstream
/// weight_only.zig:49 Range).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Range {
    pub address: usize,
    pub len: usize,
}

/// Whether two ranges share any byte (an empty range never does)
/// (upstream weight_only.zig:50 overlap).
fn overlap(a: Range, b: Range) -> bool {
    if a.len == 0 || b.len == 0 {
        return false;
    }
    if a.address <= b.address {
        b.address - a.address < a.len
    } else {
        a.address - b.address < b.len
    }
}

/// The five bindings' admission: each large enough, the nonempty ones
/// addressed, no two overlapping (upstream weight_only.zig:52 buffers).
pub fn buffers(
    p: Params,
    x: Range,
    w: Range,
    s: Range,
    b: Range,
    out: Range,
) -> Result<Sizes, WeightOnlyError> {
    let sizes = validate(p)?;
    let ranges = [x, w, s, b, out];
    let needed = [sizes.x, sizes.weight, sizes.scales, sizes.biases, sizes.out];
    for (range, bytes) in ranges.into_iter().zip(needed) {
        if range.len < bytes || (bytes > 0 && range.address == 0) {
            return Err(WeightOnlyError::WeightOnlyBuffer);
        }
        if range.address.checked_add(range.len).is_none() {
            return Err(WeightOnlyError::WeightOnlyBuffer);
        }
    }
    for (i, a) in ranges.iter().enumerate() {
        for b in &ranges[..i] {
            if overlap(*a, *b) {
                return Err(WeightOnlyError::WeightOnlyBuffer);
            }
        }
    }
    Ok(sizes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params() -> Params {
        Params {
            rows: 2,
            n: 64,
            k: 64,
            format: Format::Mlx4,
            group: 64,
            scale_kind: Scale::Bf16,
            ..Params::default()
        }
    }

    #[test]
    fn the_sizes_follow_the_format_and_group() {
        // upstream carries no test in the file; the walks pin the table
        let s = validate(params()).unwrap();
        assert_eq!(s.x, 2 * 64 * 2);
        assert_eq!(s.weight, 64 * 64 / 2);
        assert_eq!(s.scales, 64 * 2); // one group a row of 64, two-byte scales
        assert_eq!(s.biases, 64 * 2);
        assert_eq!(s.out, 2 * 64 * 2);
        let bf = validate(Params {
            format: Format::Bf16,
            ..params()
        })
        .unwrap();
        assert_eq!(bf.weight, 64 * 64 * 2);
        assert_eq!(bf.scales, 0);
        let nv = validate(Params {
            format: Format::Nvfp4,
            ..params()
        })
        .unwrap();
        assert_eq!(nv.weight, 64 * 64 / 2);
        assert_eq!(nv.scales, 64 * 64 / 16);
    }

    #[test]
    fn the_shape_scale_and_group_gates_refuse() {
        assert_eq!(validate(Params { rows: 0, ..params() }), Err(WeightOnlyError::WeightOnlyShape));
        assert_eq!(validate(Params { rows: MAX_ROWS + 1, ..params() }), Err(WeightOnlyError::WeightOnlyShape));
        assert_eq!(validate(Params { reserved0: 1, ..params() }), Err(WeightOnlyError::WeightOnlyShape));
        assert_eq!(validate(Params { global_scale: f32::NAN, ..params() }), Err(WeightOnlyError::WeightOnlyScale));
        assert_eq!(validate(Params { group: 16, ..params() }), Err(WeightOnlyError::WeightOnlyGroup));
        assert_eq!(validate(Params { format: Format::Fp8, group: 32, ..params() }), Err(WeightOnlyError::WeightOnlyGroup));
        assert_eq!(validate(Params { format: Format::Nvfp4, group: 32, ..params() }), Err(WeightOnlyError::WeightOnlyGroup));
    }

    #[test]
    fn the_buffers_refuse_short_unaddressed_and_overlapping_ranges() {
        let p = params();
        let s = validate(p).unwrap();
        let r = |address, len| Range { address, len };
        // disjoint, large enough
        assert!(buffers(p, r(1, s.x), r(10_000, s.weight), r(20_000, s.scales), r(30_000, s.biases), r(40_000, s.out)).is_ok());
        // a short range
        assert_eq!(buffers(p, r(1, s.x - 1), r(10_000, s.weight), r(20_000, s.scales), r(30_000, s.biases), r(40_000, s.out)), Err(WeightOnlyError::WeightOnlyBuffer));
        // an unaddressed nonempty range
        assert_eq!(buffers(p, r(0, s.x), r(10_000, s.weight), r(20_000, s.scales), r(30_000, s.biases), r(40_000, s.out)), Err(WeightOnlyError::WeightOnlyBuffer));
        // overlapping
        assert_eq!(buffers(p, r(1, s.x), r(2, s.weight), r(20_000, s.scales), r(30_000, s.biases), r(40_000, s.out)), Err(WeightOnlyError::WeightOnlyBuffer));
    }
}
