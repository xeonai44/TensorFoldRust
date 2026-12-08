//! Extended budget causes are optional; old libraries retain the original
//! 0/1/2 readiness ABI.
//!
//! Port of `zig/src/core/lanes/grammar_readiness.zig` (20 lines).

/// The grammar compiler's readiness (upstream grammar_readiness.zig:3
/// Status).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Ready,
    Uncovered,
    OverWork,
    OverEdges,
    OverBytes,
    Timeout,
    Slots,
}

/// The C ABI's refusal: an unknown status.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Grammar;

impl std::fmt::Display for Grammar {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Grammar")
    }
}

impl std::error::Error for Grammar {}

/// Decode a readiness code, every known cause preserved (upstream
/// grammar_readiness.zig:4 decode).
pub fn decode(code: i32) -> Result<Status, Grammar> {
    Ok(match code {
        0 => Status::Uncovered,
        1 => Status::Ready,
        2 => Status::OverWork,
        3 => Status::OverEdges,
        4 => Status::OverBytes,
        5 => Status::Timeout,
        6 => Status::Slots,
        _ => return Err(Grammar),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_status_preserves_every_cause_and_rejects_unknown_failures() {
        // upstream grammar_readiness.zig:9's test
        for (code, want) in [
            Status::Uncovered,
            Status::Ready,
            Status::OverWork,
            Status::OverEdges,
            Status::OverBytes,
            Status::Timeout,
            Status::Slots,
        ]
        .into_iter()
        .enumerate()
        {
            assert_eq!(decode(code as i32), Ok(want));
        }
        for bad in [-1i32, 7, 99] {
            assert_eq!(decode(bad), Err(Grammar));
        }
    }
}
