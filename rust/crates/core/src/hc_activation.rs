//! BF16 HC activation with no accumulation; each element is independent of
//! rows, prompt cuts and neighbours.
//!
//! Port of `zig/src/core/hc_activation.zig` (22 lines).

use crate::weight_only::Range;

/// The activation's launch record (upstream hc_activation.zig:5 Params).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(C)]
pub struct Params {
    pub rows: i32,
    pub cols: i32,
    pub streams: i32,
    pub injection: i32,
    pub repeat: i32,
}

/// The activation's refusals (upstream's set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HcActivationError {
    HcActivationShape,
    HcActivationBuffer,
    HcActivationAlignment,
    HcActivationAlias,
    HcActivationContext,
    HcActivationThreads,
    HcActivationControl,
}

impl std::fmt::Display for HcActivationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            HcActivationError::HcActivationShape => "HcActivationShape",
            HcActivationError::HcActivationBuffer => "HcActivationBuffer",
            HcActivationError::HcActivationAlignment => "HcActivationAlignment",
            HcActivationError::HcActivationAlias => "HcActivationAlias",
            HcActivationError::HcActivationContext => "HcActivationContext",
            HcActivationError::HcActivationThreads => "HcActivationThreads",
            HcActivationError::HcActivationControl => "HcActivationControl",
        })
    }
}

impl std::error::Error for HcActivationError {}

/// The output's bytes (the rows times the columns, bf16) (upstream
/// hc_activation.zig:6 bytes).
pub fn bytes(p: Params) -> Result<usize, HcActivationError> {
    if p.rows < 1
        || p.rows > 128
        || p.cols < 1
        || p.streams < 2
        || p.streams > 8
        || p.injection < 0
        || p.injection > 1
    {
        return Err(HcActivationError::HcActivationShape);
    }
    (p.rows as usize)
        .checked_mul(p.cols as usize)
        .and_then(|v| v.checked_mul(2))
        .ok_or(HcActivationError::HcActivationShape)
}

/// The bindings' admission: both ranges in size and alignment, and the
/// output not overlapping a distinct input. Returns the element count
/// (upstream hc_activation.zig:11 validate).
pub fn validate(
    p: Params,
    x: Range,
    out: Range,
) -> Result<usize, HcActivationError> {
    let n = bytes(p)?;
    for range in [x, out] {
        if range.address == 0 || range.len < n {
            return Err(HcActivationError::HcActivationBuffer);
        }
        if range.address % 2 != 0 {
            return Err(HcActivationError::HcActivationAlignment);
        }
        if range.address.checked_add(range.len).is_none() {
            return Err(HcActivationError::HcActivationBuffer);
        }
    }
    if x.address != out.address {
        let overlap = if x.address <= out.address {
            out.address - x.address < x.len
        } else {
            x.address - out.address < out.len
        };
        if overlap {
            return Err(HcActivationError::HcActivationAlias);
        }
    }
    Ok(n / 2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_bindings_check_shape_size_alignment_and_alias() {
        // upstream carries no test in the file; the walk pins the checks
        let p = Params { rows: 8, cols: 16, streams: 4, injection: 1, repeat: 0 };
        assert_eq!(bytes(p), Ok(256));
        let x = Range { address: 16, len: 256 };
        let out = Range { address: 512, len: 256 };
        assert_eq!(validate(p, x, out), Ok(128));
        // the same address is the in-place form
        assert_eq!(validate(p, x, x), Ok(128));
        assert_eq!(
            validate(p, Range { address: 0, ..x }, out),
            Err(HcActivationError::HcActivationBuffer)
        );
        assert_eq!(
            validate(p, Range { address: 17, ..x }, out),
            Err(HcActivationError::HcActivationAlignment)
        );
        assert_eq!(
            validate(p, x, Range { address: 100, len: 256 }),
            Err(HcActivationError::HcActivationAlias)
        );
        assert_eq!(
            bytes(Params { rows: 0, ..p }),
            Err(HcActivationError::HcActivationShape)
        );
    }
}
