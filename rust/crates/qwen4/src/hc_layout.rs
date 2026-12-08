//! Bounds for the maintained HC sum, norm, mix and dense activation bodies.
//!
//! Port of `zig/src/families/qwen4/hc_layout.zig` (58 lines): each body's
//! buffer sizes, the bindings' alignment, and the output-vs-input aliasing
//! refusal.

use tensorfold_core::weight_only::Range;

/// The four HC bodies (upstream hc_layout.zig:4 Op).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Sum,
    Norm,
    Mix,
    Act,
}

/// The HC shape's streams and hidden width (upstream hc_layout.zig:5
/// Geometry).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub hidden: usize,
    pub streams: usize,
}

/// The layout refusals (upstream's error set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HcError {
    Qwen4HcGeometry,
    Qwen4HcShape,
    Qwen4HcBuffer,
    Qwen4HcAlignment,
    Qwen4HcAlias,
}

impl std::fmt::Display for HcError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            HcError::Qwen4HcGeometry => "Qwen4HcGeometry",
            HcError::Qwen4HcShape => "Qwen4HcShape",
            HcError::Qwen4HcBuffer => "Qwen4HcBuffer",
            HcError::Qwen4HcAlignment => "Qwen4HcAlignment",
            HcError::Qwen4HcAlias => "Qwen4HcAlias",
        })
    }
}

impl std::error::Error for HcError {}

impl Geometry {
    /// The shape's bounds (upstream hc_layout.zig:8 validate): hidden a
    /// multiple of 256, 2-8 streams, the wide product inside i32 over 128.
    pub fn validate(&self) -> Result<(), HcError> {
        if self.hidden == 0
            || self.hidden % 256 != 0
            || self.streams < 2
            || self.streams > 8
            || self.hidden > i32::MAX as usize / (128 * self.streams)
        {
            return Err(HcError::Qwen4HcGeometry);
        }
        Ok(())
    }
}

/// One body's call (upstream hc_layout.zig:12 Call).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Call {
    pub rows: usize,
    pub width: usize,
    pub eps: f32,
}

impl Default for Call {
    fn default() -> Call {
        Call {
            rows: 0,
            width: 0,
            eps: 1e-6,
        }
    }
}

/// The body's four buffer sizes (upstream hc_layout.zig:13 sizes).
pub fn sizes(g: Geometry, p: Call, op: Op) -> Result<[usize; 4], HcError> {
    g.validate()?;
    if p.rows == 0 || p.rows > 128 || !p.eps.is_finite() || p.eps <= 0.0 {
        return Err(HcError::Qwen4HcShape);
    }
    let wide = p
        .rows
        .checked_mul(g.hidden.checked_mul(g.streams).ok_or(HcError::Qwen4HcShape)?)
        .ok_or(HcError::Qwen4HcShape)?;
    let x = wide.checked_mul(2).ok_or(HcError::Qwen4HcShape)?;
    let sums = (wide / 256).checked_mul(4).ok_or(HcError::Qwen4HcShape)?;
    Ok(match op {
        Op::Sum => [x, sums, 0, 0],
        Op::Norm => [
            x,
            sums,
            g.hidden
                .checked_mul(g.streams)
                .and_then(|v| v.checked_mul(4))
                .ok_or(HcError::Qwen4HcShape)?,
            x,
        ],
        Op::Mix => [
            x,
            x,
            p.rows
                .checked_mul(g.hidden)
                .and_then(|v| v.checked_mul(2))
                .ok_or(HcError::Qwen4HcShape)?,
            p.rows
                .checked_mul(g.hidden / 32)
                .and_then(|v| v.checked_mul(4))
                .ok_or(HcError::Qwen4HcShape)?,
        ],
        Op::Act => {
            if p.width == 0 || p.width > 65535 * 256 {
                return Err(HcError::Qwen4HcShape);
            }
            let count = p
                .rows
                .checked_mul(p.width)
                .ok_or(HcError::Qwen4HcShape)?;
            if count > u32::MAX as usize {
                return Err(HcError::Qwen4HcShape);
            }
            let n = count.checked_mul(2).ok_or(HcError::Qwen4HcShape)?;
            [n, n, n, 0]
        }
    })
}

/// The host bindings' admission (upstream hc_layout.zig:32 validate).
pub fn validate(g: Geometry, p: Call, op: Op, ranges: &[Range]) -> Result<(), HcError> {
    validate_views(g, p, op, ranges, true)
}

/// The Metal bindings' admission (no auxiliary input on the mix)
/// (upstream hc_layout.zig:35 validateMetal).
pub fn validate_metal(g: Geometry, p: Call, op: Op, ranges: &[Range]) -> Result<(), HcError> {
    validate_views(g, p, op, ranges, false)
}

fn validate_views(
    g: Geometry,
    p: Call,
    op: Op,
    ranges: &[Range],
    auxiliary: bool,
) -> Result<(), HcError> {
    let needs = sizes(g, p, op)?;
    let count: usize = if op == Op::Sum {
        2
    } else if op == Op::Act || (op == Op::Mix && !auxiliary) {
        3
    } else {
        4
    };
    if ranges.len() != count {
        return Err(HcError::Qwen4HcBuffer);
    }
    for (i, (range, n)) in ranges.iter().zip(needs[..count].iter()).enumerate() {
        if range.address == 0 || range.len < *n {
            return Err(HcError::Qwen4HcBuffer);
        }
        let align_to: usize = if (op == Op::Sum && i == 1)
            || (op == Op::Norm && (i == 1 || i == 2))
            || (op == Op::Mix && i == 3)
        {
            4
        } else {
            2
        };
        if range.address % align_to != 0 {
            return Err(HcError::Qwen4HcAlignment);
        }
        if range.address.checked_add(range.len).is_none() {
            return Err(HcError::Qwen4HcBuffer);
        }
    }
    let output: usize = match op {
        Op::Sum => 1,
        Op::Norm => 3,
        Op::Mix | Op::Act => 2,
    };
    for i in output..count {
        for j in 0..i {
            let x = ranges[i];
            let y = ranges[j];
            let hit = if x.address <= y.address {
                y.address - x.address < x.len
            } else {
                x.address - y.address < y.len
            };
            if hit {
                return Err(HcError::Qwen4HcAlias);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn geo() -> Geometry {
        Geometry {
            hidden: 256,
            streams: 2,
        }
    }

    fn range(address: usize, len: usize) -> Range {
        Range { address, len }
    }

    #[test]
    fn the_sizes_follow_the_body() {
        // upstream carries no test in the file; the walks pin the table
        let p = Call {
            rows: 2,
            width: 32,
            eps: 1e-6,
        };
        let sum = sizes(geo(), p, Op::Sum).unwrap();
        let wide = 2 * 256 * 2;
        assert_eq!(sum, [wide * 2, wide / 256 * 4, 0, 0]);
        let norm = sizes(geo(), p, Op::Norm).unwrap();
        assert_eq!(norm[2], 256 * 2 * 4);
        assert_eq!(norm[3], norm[0]);
        let mix = sizes(geo(), p, Op::Mix).unwrap();
        assert_eq!(mix[2], 2 * 256 * 2);
        assert_eq!(mix[3], 2 * (256 / 32) * 4);
        let act = sizes(geo(), p, Op::Act).unwrap();
        assert_eq!(act, [2 * 32 * 2, 2 * 32 * 2, 2 * 32 * 2, 0]);
    }

    #[test]
    fn the_geometry_and_shape_gates_refuse() {
        assert_eq!(
            Geometry { hidden: 0, streams: 2 }.validate(),
            Err(HcError::Qwen4HcGeometry)
        );
        assert_eq!(
            Geometry { hidden: 250, streams: 2 }.validate(),
            Err(HcError::Qwen4HcGeometry)
        );
        assert_eq!(
            Geometry { hidden: 256, streams: 1 }.validate(),
            Err(HcError::Qwen4HcGeometry)
        );
        assert_eq!(
            Geometry { hidden: 256, streams: 9 }.validate(),
            Err(HcError::Qwen4HcGeometry)
        );
        let p = Call::default();
        assert_eq!(sizes(geo(), p, Op::Sum), Err(HcError::Qwen4HcShape));
        assert_eq!(
            sizes(geo(), Call { rows: 129, ..p }, Op::Sum),
            Err(HcError::Qwen4HcShape)
        );
        assert_eq!(
            sizes(geo(), Call { eps: f32::NAN, ..p }, Op::Sum),
            Err(HcError::Qwen4HcShape)
        );
        assert_eq!(
            sizes(geo(), Call { rows: 1, width: 0, ..p }, Op::Act),
            Err(HcError::Qwen4HcShape)
        );
    }

    #[test]
    fn the_bindings_check_count_size_alignment_and_alias() {
        let p = Call {
            rows: 2,
            width: 32,
            eps: 1e-6,
        };
        let needs = sizes(geo(), p, Op::Norm).unwrap();
        // four ranges, aligned, disjoint
        assert!(validate(
            geo(),
            p,
            Op::Norm,
            &[
                range(2, needs[0]),
                range(100_000, needs[1]),
                range(200_000, needs[2]),
                range(300_002, needs[3]),
            ]
        )
        .is_ok());
        // the wrong count
        assert_eq!(
            validate(geo(), p, Op::Norm, &[range(2, needs[0]); 3]),
            Err(HcError::Qwen4HcBuffer)
        );
        // a short range
        assert_eq!(
            validate(geo(), p, Op::Norm, &[range(2, needs[0] - 1), range(100_002, needs[1]), range(200_002, needs[2]), range(300_002, needs[3])]),
            Err(HcError::Qwen4HcBuffer)
        );
        // the misaligned sums output (word-aligned)
        assert_eq!(
            validate(geo(), p, Op::Norm, &[range(2, needs[0]), range(100_002, needs[1]), range(200_000, needs[2]), range(300_002, needs[3])]),
            Err(HcError::Qwen4HcAlignment)
        );
        // the output aliasing an input
        let sum = sizes(geo(), p, Op::Sum).unwrap();
        assert_eq!(
            validate(geo(), p, Op::Sum, &[range(2, sum[0]), range(4, sum[1])]),
            Err(HcError::Qwen4HcAlias)
        );
        // the auxiliary input: the host takes four on the mix, Metal three
        let mix = sizes(geo(), p, Op::Mix).unwrap();
        let four = [
            range(2, mix[0]),
            range(100_000, mix[1]),
            range(200_000, mix[2]),
            range(300_000, mix[3]),
        ];
        assert!(validate(geo(), p, Op::Mix, &four).is_ok());
        assert_eq!(
            validate_metal(geo(), p, Op::Mix, &four),
            Err(HcError::Qwen4HcBuffer)
        );
    }
}
