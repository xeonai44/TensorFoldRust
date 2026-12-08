//! Explicit branch/gate rounding policies and buffer bounds for BF16
//! pointwise HC operators.
//!
//! Port of `zig/src/core/hc_pointwise.zig` (36 lines).

use crate::weight_only::Range;

/// Which pointwise node (upstream hc_pointwise.zig:4 Op; the `c_int` ABI).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum Op {
    Branch = 0,
    OutputGate = 1,
}

/// The intermediate rounding policy (upstream hc_pointwise.zig:5
/// Rounding).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum Rounding {
    Native = 0,
    Hf = 1,
}

/// The launch record (upstream hc_pointwise.zig:6 Params).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct Params {
    pub rows: i32,
    pub hidden: i32,
    pub streams: i32,
    pub op: Op,
    pub round_mid: Rounding,
    pub gate_stride: i32,
    pub gate_dim: i32,
    pub repeat: i32,
}

impl Default for Params {
    fn default() -> Params {
        Params {
            rows: 0,
            hidden: 0,
            streams: 0,
            op: Op::Branch,
            round_mid: Rounding::Native,
            gate_stride: 0,
            gate_dim: 0,
            repeat: 0,
        }
    }
}

/// The pointwise refusals (upstream's set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HcPointwiseError {
    HcPointwiseShape,
    HcPointwiseBuffer,
    HcPointwiseAlignment,
    HcPointwiseAlias,
    HcPointwiseContext,
    HcPointwiseThreads,
    HcPointwiseControl,
}

impl std::fmt::Display for HcPointwiseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            HcPointwiseError::HcPointwiseShape => "HcPointwiseShape",
            HcPointwiseError::HcPointwiseBuffer => "HcPointwiseBuffer",
            HcPointwiseError::HcPointwiseAlignment => "HcPointwiseAlignment",
            HcPointwiseError::HcPointwiseAlias => "HcPointwiseAlias",
            HcPointwiseError::HcPointwiseContext => "HcPointwiseContext",
            HcPointwiseError::HcPointwiseThreads => "HcPointwiseThreads",
            HcPointwiseError::HcPointwiseControl => "HcPointwiseControl",
        })
    }
}

impl std::error::Error for HcPointwiseError {}

/// The four buffers' bytes: x, the branch/gate, the injection, y
/// (upstream hc_pointwise.zig:7 sizes).
pub fn sizes(p: Params) -> Result<[usize; 4], HcPointwiseError> {
    if p.rows < 1
        || p.rows > 128
        || p.hidden < 1
        || p.streams < 1
        || p.streams > 8
        || (p.op == Op::Branch && p.streams < 2)
        || (p.op == Op::OutputGate && p.streams != 1)
    {
        return Err(HcPointwiseError::HcPointwiseShape);
    }
    let rows = p.rows as usize;
    let hidden = p.hidden as usize;
    let streams = p.streams as usize;
    let n = rows
        .checked_mul(hidden)
        .ok_or(HcPointwiseError::HcPointwiseShape)?;
    if hidden > i32::MAX as usize / streams {
        return Err(HcPointwiseError::HcPointwiseShape);
    }
    let total = n
        .checked_mul(if p.op == Op::Branch { streams } else { 1 })
        .ok_or(HcPointwiseError::HcPointwiseShape)?;
    let mut branch = n;
    if p.gate_stride != 0 || p.gate_dim != 0 {
        if p.op != Op::OutputGate
            || p.gate_stride <= 0
            || p.gate_dim <= 0
            || p.gate_dim as usize > hidden
            || hidden % p.gate_dim as usize != 0
        {
            return Err(HcPointwiseError::HcPointwiseShape);
        }
        let wide = hidden
            .checked_mul(2)
            .ok_or(HcPointwiseError::HcPointwiseShape)?;
        if (p.gate_stride as usize) < wide {
            return Err(HcPointwiseError::HcPointwiseShape);
        }
        branch = (p.rows as usize - 1)
            .checked_mul(p.gate_stride as usize)
            .and_then(|v| v.checked_add(wide))
            .ok_or(HcPointwiseError::HcPointwiseShape)?;
    }
    Ok([
        total
            .checked_mul(2)
            .ok_or(HcPointwiseError::HcPointwiseShape)?,
        branch
            .checked_mul(2)
            .ok_or(HcPointwiseError::HcPointwiseShape)?,
        if p.op == Op::Branch {
            (rows * streams)
                .checked_mul(2)
                .ok_or(HcPointwiseError::HcPointwiseShape)?
        } else {
            2
        },
        total
            .checked_mul(2)
            .ok_or(HcPointwiseError::HcPointwiseShape)?,
    ])
}

/// The four bindings' admission: sizes, 2-byte alignment, address+len, and
/// the output not overlapping a distinct input (the in-place form allowed).
/// Returns the y element count (upstream hc_pointwise.zig:22 validate).
pub fn validate(p: Params, ranges: [Range; 4]) -> Result<usize, HcPointwiseError> {
    let needs = sizes(p)?;
    for (range, n) in ranges.iter().zip(needs) {
        if range.address == 0 || range.len < n {
            return Err(HcPointwiseError::HcPointwiseBuffer);
        }
        if range.address % 2 != 0 {
            return Err(HcPointwiseError::HcPointwiseAlignment);
        }
        if range.address.checked_add(range.len).is_none() {
            return Err(HcPointwiseError::HcPointwiseBuffer);
        }
    }
    for j in 0..3 {
        let x = ranges[3];
        let y = ranges[j];
        if j == 0 && x.address == y.address && x.len == y.len {
            continue;
        }
        let overlap = if x.address <= y.address {
            y.address - x.address < x.len
        } else {
            x.address - y.address < y.len
        };
        if overlap {
            return Err(HcPointwiseError::HcPointwiseAlias);
        }
    }
    Ok(needs[3] / 2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pointwise_sizes_validate_their_bindings() {
        // upstream carries no test in the file; the walk pins the arithmetic
        let p = Params {
            rows: 2,
            hidden: 16,
            streams: 2,
            op: Op::Branch,
            ..Params::default()
        };
        let s = sizes(p).unwrap();
        // n = 32, total = 64
        assert_eq!(s[0], 128);
        assert_eq!(s[1], 64);
        assert_eq!(s[2], 2 * 2 * 2);
        assert_eq!(s[3], 128);
        let ranges = [
            Range { address: 2, len: s[0] },
            Range { address: 1000, len: s[1] },
            Range { address: 2000, len: s[2] },
            Range { address: 3000, len: s[3] },
        ];
        assert_eq!(validate(p, ranges), Ok(64));
        // the in-place form
        assert_eq!(
            validate(p, [Range { address: 3000, len: s[0] }, ranges[1], ranges[2], ranges[3]]),
            Ok(64)
        );
        // a misaligned or short binding
        assert_eq!(
            validate(p, [Range { address: 3, ..ranges[0] }, ranges[1], ranges[2], ranges[3]]),
            Err(HcPointwiseError::HcPointwiseAlignment)
        );
        assert_eq!(
            validate(p, [ranges[0], Range { len: 0, ..ranges[1] }, ranges[2], ranges[3]]),
            Err(HcPointwiseError::HcPointwiseBuffer)
        );
        // a partially overlapping output (an exact match is the in-place form)
        assert_eq!(
            validate(p, [Range { address: 3050, len: s[0] }, ranges[1], ranges[2], ranges[3]]),
            Err(HcPointwiseError::HcPointwiseAlias)
        );
        // the output gate's shape: one stream, and the gate's own stride
        assert_eq!(
            sizes(Params { op: Op::OutputGate, streams: 2, ..p }),
            Err(HcPointwiseError::HcPointwiseShape)
        );
        let g = Params {
            op: Op::OutputGate,
            streams: 1,
            gate_stride: 64,
            gate_dim: 8,
            ..p
        };
        let s = sizes(g).unwrap();
        // branch = (rows - 1) * stride + 2 * hidden
        assert_eq!(s[1], (64 + 32) * 2); // (rows - 1) * stride + 2 * hidden, in bytes
        assert_eq!(
            sizes(Params { gate_stride: 31, ..g }),
            Err(HcPointwiseError::HcPointwiseShape)
        );
        assert_eq!(
            sizes(Params { gate_dim: 5, ..g }),
            Err(HcPointwiseError::HcPointwiseShape)
        );
    }
}
