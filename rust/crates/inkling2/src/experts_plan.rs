//! Pure M3 layout, decode and activation math shared by the host and its
//! scalar tests.
//!
//! Port of `zig/src/families/inkling2/metal/experts_plan.zig` (181 lines).

pub const HIDDEN: u32 = 2304;
pub const INTERMEDIATE: u32 = 1152;
pub const EXPERT_COUNT: u32 = 128;
pub const TOP_K: u32 = 8;
pub const GROUPED_TILE_M: u32 = 8;
pub const MAX_GROUPED_ROWS: u32 = 64;
pub const MAX_GROUPED_PAIRS: u32 = MAX_GROUPED_ROWS * TOP_K;

/// An expert weight format.
///
/// Upstream: `experts_plan.zig:12  pub const Format`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Nvfp4,
    Mxfp8,
}

impl Format {
    /// The quantization block width.
    ///
    /// Upstream: `experts_plan.zig:16  pub fn block`.
    pub fn block(self) -> u32 {
        if self == Format::Nvfp4 { 16 } else { 32 }
    }

    /// The code bytes of a `k`-wide row.
    ///
    /// Upstream: `experts_plan.zig:19  pub fn codeBytes`.
    pub fn code_bytes(self, k: u32) -> u32 {
        if self == Format::Nvfp4 { k / 2 } else { k }
    }
}

/// One expert launch's shape.
///
/// Upstream: `experts_plan.zig:24  pub const Call`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Call {
    pub rows: u32,
    pub k: u32,
    pub n: u32,
    pub experts: u32,
    pub topk: u32,
    pub format: Format,
}

impl Call {
    /// A call with the released expert and top-k counts.
    pub fn new(rows: u32, k: u32, n: u32, format: Format) -> Call {
        Call {
            rows,
            k,
            n,
            experts: EXPERT_COUNT,
            topk: TOP_K,
            format,
        }
    }
}

/// Threadgroups of 32 threads, one an output: `blocks` along the outputs by
/// `groups` route pairs (or tokens).
///
/// Upstream: `experts_plan.zig:34  pub const Geometry`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub groups: u32,
    pub blocks: u32,
    pub threads: u32,
}

impl Geometry {
    /// The geometry with the kernel's own 32-thread groups.
    pub fn new(groups: u32, blocks: u32) -> Geometry {
        Geometry {
            groups,
            blocks,
            threads: 32,
        }
    }

    /// The output (block, lane) computes, or None past the row: each output is
    /// one thread's serial dot.
    ///
    /// Upstream: `experts_plan.zig:40  pub fn output`.
    pub fn output(self, n: u32, block: u32, lane: u32) -> Option<u32> {
        let at = block * self.threads + lane;
        if at < n { Some(at) } else { None }
    }
}

/// Threadgroups of `width` along the outputs, rounded up without overflowing at
/// the largest u32 widths.
fn blocks_width(n: u32, width: u32) -> u32 {
    n / width + u32::from(n % width != 0)
}

/// A product's grid: every output of every route pair at once.
///
/// Upstream: `experts_plan.zig:52  pub fn geometry`.
pub fn geometry(c: Call) -> Geometry {
    Geometry::new(c.rows * c.topk, blocks_width(c.n, 32))
}

/// The combine's grid: every output of every token at once.
///
/// Upstream: `experts_plan.zig:57  pub fn combineGeometry`.
pub fn combine_geometry(c: Call) -> Geometry {
    Geometry {
        groups: c.rows,
        blocks: blocks_width(c.n, 128),
        threads: 128,
    }
}

/// Exact tight upper bound on active expert tiles for `rows * topk` pairs
/// across `experts` with [`GROUPED_TILE_M`].
///
/// Upstream: `experts_plan.zig:62  pub fn maxTiles`.
pub fn max_tiles(c: Call) -> u32 {
    let pairs = c.rows * c.topk;
    let active = c.experts.min(pairs);
    active + (pairs - active) / GROUPED_TILE_M
}

/// GPU scratch bytes needed by the expert grouping: tile count + packed work
/// items + pair map.
///
/// Upstream: `experts_plan.zig:69  pub fn groupBytes`.
pub fn group_bytes(rows: usize, topk: usize) -> usize {
    (1 + 2 * rows * topk) * std::mem::size_of::<u32>()
}

/// Grouped product grid: output blocks by worst-case expert tile count;
/// inactive tiles exit on tile_id >= count.
///
/// Upstream: `experts_plan.zig:74  pub fn groupedGeometry`.
pub fn grouped_geometry(c: Call) -> Geometry {
    Geometry {
        groups: max_tiles(c),
        blocks: blocks_width(c.n, 64),
        threads: 64,
    }
}

/// The expert plan's refusals (upstream's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadExpertShape,
    BadExpertBlock,
    BadExpertLayer,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadExpertShape => "BadExpertShape",
            Error::BadExpertBlock => "BadExpertBlock",
            Error::BadExpertLayer => "BadExpertLayer",
        })
    }
}

impl std::error::Error for Error {}

/// Whether a call's shape and block fit its format.
///
/// Upstream: `experts_plan.zig:78  pub fn check`.
///
/// # Errors
/// [`Error::BadExpertShape`] for a zero side or a top-k past the experts, and
/// [`Error::BadExpertBlock`] for a `k` off the format's block.
pub fn check(c: Call) -> Result<(), Error> {
    if c.rows == 0 || c.k == 0 || c.n == 0 || c.experts == 0 || c.topk == 0 || c.topk > c.experts {
        return Err(Error::BadExpertShape);
    }
    if c.k % c.format.block() != 0 || (c.format == Format::Nvfp4 && c.k % 2 != 0) {
        return Err(Error::BadExpertBlock);
    }
    Ok(())
}

/// [`check`] plus the grouped path's pair and expert-id bounds.
///
/// Upstream: `experts_plan.zig:85  pub fn checkGrouped`.
///
/// # Errors
/// The plain checks', or [`Error::BadExpertShape`] past
/// [`MAX_GROUPED_PAIRS`] or the 16-bit expert ids.
pub fn check_grouped(c: Call) -> Result<(), Error> {
    check(c)?;
    let pairs = c.rows.checked_mul(c.topk).ok_or(Error::BadExpertShape)?;
    if pairs > MAX_GROUPED_PAIRS || c.experts > u32::from(u16::MAX) {
        return Err(Error::BadExpertShape);
    }
    Ok(())
}

/// The format of a layer: nvfp4 for the first twenty, mxfp8 for the next four.
///
/// Upstream: `experts_plan.zig:92  pub fn formatForLayer`.
///
/// # Errors
/// [`Error::BadExpertLayer`] past the released layers.
pub fn format_for_layer(layer: u32) -> Result<Format, Error> {
    if layer < 20 {
        return Ok(Format::Nvfp4);
    }
    if layer < 24 {
        return Ok(Format::Mxfp8);
    }
    Err(Error::BadExpertLayer)
}

/// Nearest-even bf16, as f32 (the tree plan's round, narrowed back).
///
/// Upstream: `experts_plan.zig:98  pub fn roundBf16`.
pub fn round_bf16(v: f32) -> f32 {
    crate::tree_plan::round_bf16(f64::from(v)) as f32
}

/// The nvfp4 code's value.
///
/// Upstream: `experts_plan.zig:107  pub fn e2m1`.
pub fn e2m1(code: u8) -> f32 {
    let values = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let v = values[usize::from(code & 7)];
    if code & 8 != 0 { -v } else { v }
}

/// `x * 2^n` exactly (the intermediate f64 carries the whole product).
fn ldexp(x: f32, n: i32) -> f32 {
    debug_assert!((-1022..=1023).contains(&n));
    let p = f64::from_bits(((n + 1023) as u64) << 52);
    (f64::from(x) * p) as f32
}

/// The e4m3 code's value.
///
/// Upstream: `experts_plan.zig:113  pub fn e4m3`.
pub fn e4m3(code: u8) -> f32 {
    let exponent = (code >> 3) & 15;
    let mantissa = code & 7;
    if exponent == 15 && mantissa == 7 {
        return f32::NAN;
    }
    let value = if exponent == 0 {
        f32::from(mantissa) / 512.0
    } else {
        (1.0 + f32::from(mantissa) / 8.0) * ldexp(1.0, i32::from(exponent) - 7)
    };
    if code & 0x80 != 0 { -value } else { value }
}

/// The nvfp4 scale: both factors rounded to bf16 first.
///
/// Upstream: `experts_plan.zig:124  pub fn phi`.
pub fn phi(amax: f32, denominator: f32) -> f32 {
    round_bf16(amax) / round_bf16(denominator)
}

/// One nvfp4 weight: the code nibble, the scale and the factor, rounded once.
///
/// Upstream: `experts_plan.zig:128  pub fn nvWeight`.
pub fn nv_weight(codes: u8, column: u32, scale: u8, factor: f32) -> f32 {
    let code = if column & 1 != 0 {
        codes >> 4
    } else {
        codes & 15
    };
    round_bf16(e2m1(code) * e4m3(scale) * factor)
}

/// One mxfp8 weight: the e4m3 value scaled by its exponent byte.
///
/// Upstream: `experts_plan.zig:133  pub fn mxWeight`.
pub fn mx_weight(value: u8, scale: u8) -> f32 {
    let x = e4m3(value);
    if x == 0.0 {
        x
    } else {
        round_bf16(ldexp(x, i32::from(scale) - 127))
    }
}

/// The tanh soft cap.
///
/// Upstream: `experts_plan.zig:138  pub fn softcap`.
pub fn softcap(x: f32, cap: f32) -> f32 {
    (f64::from(cap) * (f64::from(x) / f64::from(cap)).tanh()) as f32
}

/// The SwiGLU activation: the two already-BF16-rounded GU results, rounded once
/// at the end.
///
/// Upstream: `experts_plan.zig:143  pub fn swiglu`.
pub fn swiglu(gate: f32, up: f32) -> f32 {
    let left = softcap(gate, 4.0) * (1.0 / (1.0 + (-gate).exp()));
    round_bf16(left * softcap(up, 25.0))
}

/// Upstream: `experts_plan.zig:148  pub const MatrixArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MatrixArgs {
    pub k: u32,
    pub n: u32,
    pub topk: u32,
    pub experts: u32,
}

/// Upstream: `experts_plan.zig:149  pub const DecodeArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DecodeArgs {
    pub rows: u32,
    pub k: u32,
}

/// Upstream: `experts_plan.zig:150  pub const GroupArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GroupArgs {
    pub rows: u32,
    pub topk: u32,
    pub experts: u32,
    pub tile_m: u32,
}

impl Default for GroupArgs {
    fn default() -> Self {
        GroupArgs {
            rows: 0,
            topk: 0,
            experts: 0,
            tile_m: GROUPED_TILE_M,
        }
    }
}

/// Upstream: `experts_plan.zig:151  pub const GroupedMatrixArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GroupedMatrixArgs {
    pub rows: u32,
    pub k: u32,
    pub n: u32,
    pub topk: u32,
    pub experts: u32,
}

/// Deterministic host grouping: counts`[e]` = min(n, cap), members[e * cap ..] in
/// ascending pair order.
///
/// Upstream: `experts_plan.zig:154  pub fn groupReference`.
pub fn group_reference(
    ids: &[i32],
    experts: u32,
    cap: u32,
    counts: &mut [u32],
    members: &mut [u32],
) {
    let e_len = experts as usize;
    counts[..e_len].fill(0);
    for (p, &raw) in ids.iter().enumerate() {
        if raw < 0 || raw as u32 >= experts {
            continue;
        }
        let e = raw as usize;
        let n = counts[e];
        if n < cap {
            members[e * cap as usize + n as usize] = p as u32;
        }
        counts[e] = n + 1;
    }
    for c in &mut counts[..e_len] {
        *c = (*c).min(cap);
    }
}

/// The e4m3 code's f32 bits.
///
/// Upstream: `experts_plan.zig:167  pub fn e4m3Bits`.
pub fn e4m3_bits(code: u8) -> u32 {
    let exp = u32::from((code >> 3) & 15);
    let mant = u32::from(code & 7);
    if exp == 15 && mant == 7 {
        return 0x7fc0_0000;
    }
    let v: f32 = if exp != 0 {
        f32::from_bits(((exp + 120) << 23) | (mant << 20))
    } else {
        mant as f32 / 512.0
    };
    if code & 0x80 != 0 {
        (-v).to_bits()
    } else {
        v.to_bits()
    }
}

/// The narrow grouping remains at and below 256 pairs.
///
/// Upstream: `experts_plan.zig:179  pub fn wideGroup`.
pub fn wide_group(c: Call) -> bool {
    u64::from(c.rows) * u64::from(c.topk) > 256
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walks for this file; these pin the launch geometry, the
    /// format decoders and the grouping reference.
    #[test]
    fn the_launch_geometry_follows_the_call() {
        let c = Call::new(2, 32, 100, Format::Nvfp4);
        let g = geometry(c);
        assert_eq!((g.groups, g.blocks, g.threads), (16, 4, 32));
        assert_eq!(g.output(100, 0, 31), Some(31));
        assert_eq!(g.output(100, 3, 3), Some(99));
        assert_eq!(g.output(100, 3, 4), None);
        let m = combine_geometry(c);
        assert_eq!((m.groups, m.blocks, m.threads), (2, 1, 128));
        let gg = grouped_geometry(c);
        assert_eq!((gg.groups, gg.blocks, gg.threads), (16, 2, 64));
        assert_eq!(max_tiles(Call::new(64, 16, 8, Format::Mxfp8)), 128 + 48);
        assert_eq!(group_bytes(2, 8), (1 + 32) * 4);
    }

    #[test]
    fn shapes_and_blocks_are_checked() {
        let ok = Call::new(2, 32, 64, Format::Nvfp4);
        check(ok).expect("the released shape");
        check_grouped(ok).expect("the released grouped shape");
        for bad in [
            Call { rows: 0, ..ok },
            Call { k: 0, ..ok },
            Call { n: 0, ..ok },
            Call { experts: 0, ..ok },
            Call { topk: 0, ..ok },
            Call { topk: 129, ..ok },
        ] {
            assert_eq!(check(bad), Err(Error::BadExpertShape));
        }
        assert_eq!(check(Call { k: 24, ..ok }), Err(Error::BadExpertBlock));
        assert_eq!(
            check(Call {
                format: Format::Mxfp8,
                k: 16,
                ..ok
            }),
            Err(Error::BadExpertBlock)
        );
        assert_eq!(
            check(Call {
                format: Format::Mxfp8,
                k: 32,
                ..ok
            }),
            Ok(())
        );
        assert_eq!(
            check_grouped(Call { rows: 65, ..ok }),
            Err(Error::BadExpertShape)
        );
    }

    #[test]
    fn layers_map_to_their_formats() {
        assert_eq!(format_for_layer(0), Ok(Format::Nvfp4));
        assert_eq!(format_for_layer(19), Ok(Format::Nvfp4));
        assert_eq!(format_for_layer(20), Ok(Format::Mxfp8));
        assert_eq!(format_for_layer(23), Ok(Format::Mxfp8));
        assert_eq!(format_for_layer(24), Err(Error::BadExpertLayer));
        assert_eq!(Format::Nvfp4.block(), 16);
        assert_eq!(Format::Mxfp8.block(), 32);
        assert_eq!(Format::Nvfp4.code_bytes(32), 16);
        assert_eq!(Format::Mxfp8.code_bytes(32), 32);
    }

    #[test]
    fn the_code_decoders_are_exact() {
        assert_eq!(e2m1(0), 0.0);
        assert_eq!(e2m1(1), 0.5);
        assert_eq!(e2m1(7), 6.0);
        assert_eq!(e2m1(15), -6.0);
        assert_eq!(e4m3(0x38), 1.0);
        assert_eq!(e4m3(0x01), 1.0 / 512.0);
        assert!(e4m3(0x7f).is_nan());
        assert_eq!(e4m3(0x80), 0.0);
        assert!(e4m3(0x80).is_sign_negative());
        assert_eq!(e4m3_bits(0x38), 1.0f32.to_bits());
        assert_eq!(e4m3_bits(0x7f), 0x7fc0_0000);
        assert_eq!(e4m3_bits(0xb8), (-1.0f32).to_bits());
        assert_eq!(phi(1.0, 3.0), round_bf16(1.0) / round_bf16(3.0));
        assert_eq!(nv_weight(0x21, 0, 0x38, 1.0), round_bf16(0.5));
        assert_eq!(nv_weight(0x21, 1, 0x38, 1.0), round_bf16(1.0));
        assert_eq!(mx_weight(0x38, 127), 1.0);
        assert_eq!(mx_weight(0x38, 128), 2.0);
        assert_eq!(mx_weight(0, 200), 0.0);
        assert_eq!(softcap(0.0, 4.0), 0.0);
        assert_eq!(swiglu(0.0, 0.0), 0.0);
    }

    #[test]
    fn the_bf16_round_is_the_trees() {
        for x in [0.0f32, 1.0, 0.1, -3.5, f32::INFINITY] {
            assert_eq!(
                round_bf16(x),
                crate::tree_plan::round_bf16(f64::from(x)) as f32
            );
        }
        assert!(round_bf16(f32::NAN).is_nan());
    }

    #[test]
    fn the_grouping_reference_counts_and_caps() {
        let ids = [0i32, 1, 0, 2, 1, 0];
        let mut counts = [0u32; 3];
        let mut members = [0u32; 3 * 2];
        group_reference(&ids, 3, 2, &mut counts, &mut members);
        assert_eq!(counts, [2, 2, 1]);
        assert_eq!(members, [0, 2, 1, 4, 3, 0]);
        let c = Call::new(32, 16, 8, Format::Nvfp4);
        assert!(!wide_group(c));
        assert!(wide_group(Call { rows: 33, ..c }));
    }
}
