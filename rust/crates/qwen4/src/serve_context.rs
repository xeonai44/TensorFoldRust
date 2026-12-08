//! Preserve explicit context requests. A backend may start with a smaller
//! default for a new packed route.
//!
//! Port of `zig/src/families/qwen4/serve_context.zig` (24 lines).

use crate::fields::{Problem, UnsupportedQwen4};

/// The packed CUDA route's starting window.
pub const TFP6_CUDA_DEFAULT: usize = 8192;

/// The context to serve: the request's, or the smaller of the trained and the
/// route's default; zero means the trained one (upstream
/// serve_context.zig:6 choose).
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
    fn the_packed_cuda_default_is_bounded_and_explicit_contexts_still_use_the_requested_window() {
        // upstream serve_context.zig:16's test
        let mut p = Problem::new();
        let trained = 1 << 20;
        assert_eq!(
            choose(None, trained, TFP6_CUDA_DEFAULT, &mut p),
            Ok(TFP6_CUDA_DEFAULT)
        );
        assert_eq!(choose(None, 4096, TFP6_CUDA_DEFAULT, &mut p), Ok(4096));
        assert_eq!(choose(None, trained, trained, &mut p), Ok(trained));
        assert_eq!(choose(Some(0), trained, TFP6_CUDA_DEFAULT, &mut p), Ok(trained));
        assert_eq!(
            choose(Some(16384), trained, TFP6_CUDA_DEFAULT, &mut p),
            Ok(16384)
        );
        assert_eq!(
            choose(Some(-1), trained, TFP6_CUDA_DEFAULT, &mut p),
            Err(UnsupportedQwen4)
        );
        assert_eq!(p.name(), "--context");
    }
}
