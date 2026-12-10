//! Preserve explicit context requests. A backend may start with a smaller
//! default for a new packed route.
//!
//! Port of `zig/src/families/qwen4/serve_context.zig` (24 lines).

use crate::fields::{Problem, UnsupportedQwen4};

/// The P6 CUDA backend's default context (serve_context.zig:5).
pub const TFP6_CUDA_DEFAULT: usize = 8192;

/// The context a request asks for: its own when given, the trained count when
/// zero, and the smaller default otherwise (serve_context.zig:7 choose).
///
/// # Errors
/// The problem's `--context` refusal for a negative or unrepresentable
/// count.
pub fn choose(
    requested: Option<i64>,
    trained: usize,
    default: usize,
    problem: &mut Problem,
) -> Result<usize, UnsupportedQwen4> {
    let Some(count) = requested else {
        return Ok(trained.min(default));
    };
    if count < 0 {
        return Err(problem.reject("--context"));
    }
    if count == 0 {
        return Ok(trained);
    }
    usize::try_from(count).map_err(|_| problem.reject("--context"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_requested_context_wins_then_the_trained_then_the_default() {
        let mut problem = Problem::new();
        // no request: the smaller of the trained count and the backend default
        assert_eq!(choose(None, 100, TFP6_CUDA_DEFAULT, &mut problem), Ok(100));
        assert_eq!(
            choose(None, 10000, TFP6_CUDA_DEFAULT, &mut problem),
            Ok(TFP6_CUDA_DEFAULT)
        );
        // zero asks for the trained count, a positive count is itself
        assert_eq!(
            choose(Some(0), 100, TFP6_CUDA_DEFAULT, &mut problem),
            Ok(100)
        );
        assert_eq!(
            choose(Some(64), 100, TFP6_CUDA_DEFAULT, &mut problem),
            Ok(64)
        );
        assert_eq!(
            choose(Some(20000), 100, TFP6_CUDA_DEFAULT, &mut problem),
            Ok(20000)
        );
        // a negative count is refused
        assert!(choose(Some(-1), 100, TFP6_CUDA_DEFAULT, &mut problem).is_err());
    }
}
