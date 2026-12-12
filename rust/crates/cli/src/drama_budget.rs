//! Drama 3's frame and prompt budgets and the Metal shape refusals.
//!
//! Port of `zig/src/native/drama_budget.zig` (82 lines).

/// One context's budgets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Budget {
    pub frames: u32,
    pub prompt: u32,
}

/// The budget's refusals (upstream's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadDramaContext,
    BadDramaMaxFrames,
    NoDramaPromptRoom,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadDramaContext => "BadDramaContext",
            Error::BadDramaMaxFrames => "BadDramaMaxFrames",
            Error::NoDramaPromptRoom => "NoDramaPromptRoom",
        })
    }
}

impl std::error::Error for Error {}

/// The frame and prompt budgets for a context and an optional explicit frame
/// count.
///
/// Upstream: `drama_budget.zig:3  pub fn budget`.
///
/// # Errors
/// [`Error::BadDramaContext`] outside 1025..=8192, [`Error::BadDramaMaxFrames`]
/// outside 1..=8190, and [`Error::NoDramaPromptRoom`] when the frames leave no
/// prompt room.
pub fn budget(context: u32, max_frames: Option<u32>) -> Result<Budget, Error> {
    if !(1025..=8192).contains(&context) {
        return Err(Error::BadDramaContext);
    }
    if let Some(n) = max_frames {
        if !(1..=8190).contains(&n) {
            return Err(Error::BadDramaMaxFrames);
        }
        if n > context - 3 {
            return Err(Error::NoDramaPromptRoom);
        }
    }
    // Keep the stock low-context clamp when the option is omitted.
    let frames = max_frames.unwrap_or(1024.min(context - 3));
    Ok(Budget {
        frames,
        prompt: 4096.min(context - frames - 1),
    })
}

/// Why the Metal shape is refused, or None.
///
/// Upstream: `drama_budget.zig:57  pub fn metalShapeProblem`.
pub fn metal_shape_problem(
    window: i64,
    tp: usize,
    rank: usize,
    lanes: usize,
    speed_up: bool,
) -> Option<&'static str> {
    if !(1025..=8192).contains(&window) {
        return Some(
            "Drama 3 Metal supports --context 1025 through 8192 positional rows, including prompt, generated frames and one reserved row",
        );
    }
    if tp != 1 || rank != 0 {
        return Some(
            "Drama 3 Metal serves one device per engine; tensor parallelism is unsupported (--tp 1, --rank 0)",
        );
    }
    if speed_up {
        return Some("Drama 3 Metal does not support --speed-up; use one Mac per engine");
    }
    if lanes == 0 || lanes > 8 {
        return Some("Drama 3 Metal supports 1 through 8 speech frame lanes");
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors drama_budget.zig:14: default frame and prompt budgets match
    /// stock at every supported context.
    #[test]
    fn default_budgets_match_stock_at_every_context() {
        for context in 1025..8193u32 {
            let got = budget(context, None).expect("a supported context");
            let stock = 1024.min(context - 3);
            assert_eq!(got.frames, stock);
            assert_eq!(got.prompt, 4096.min(context - stock - 1));
        }
    }

    /// Mirrors drama_budget.zig:24: explicit frame budgets are exact at every
    /// supported context boundary.
    #[test]
    fn explicit_budgets_are_exact_at_every_boundary() {
        for context in 1025..8193u32 {
            let frames = context - 3;
            let got = budget(context, Some(frames)).expect("the boundary");
            assert_eq!(got.frames, frames);
            assert_eq!(got.prompt, 2);
            assert_eq!(
                budget(context, Some(frames + 1)),
                Err(Error::NoDramaPromptRoom)
            );
        }
    }

    /// Mirrors drama_budget.zig:35: explicit frame budgets are bounded and
    /// leave prompt room.
    #[test]
    fn explicit_budgets_are_bounded() {
        let long = budget(8192, Some(4096)).expect("long");
        assert_eq!((long.frames, long.prompt), (4096, 4095));
        let small = budget(8192, Some(1)).expect("small");
        assert_eq!((small.frames, small.prompt), (1, 4096));
        assert_eq!(budget(8192, Some(8190)), Err(Error::NoDramaPromptRoom));
        let edge = budget(8192, Some(8189)).expect("edge");
        assert_eq!((edge.frames, edge.prompt), (8189, 2));
        assert_eq!(budget(8192, Some(0)), Err(Error::BadDramaMaxFrames));
        assert_eq!(budget(8192, Some(8191)), Err(Error::BadDramaMaxFrames));
        assert_eq!(budget(4097, Some(4096)), Err(Error::NoDramaPromptRoom));
        assert_eq!(budget(1025, Some(1024)), Err(Error::NoDramaPromptRoom));
        assert_eq!(budget(1024, None), Err(Error::BadDramaContext));
        assert_eq!(budget(8193, None), Err(Error::BadDramaContext));
        assert_eq!(
            budget(8192, None).expect("default"),
            budget(8192, Some(1024)).expect("explicit")
        );
    }

    /// Mirrors drama_budget.zig:68: the shape refusals preserve the qualified
    /// window and single device.
    #[test]
    fn the_shape_refusals_preserve_the_window_and_single_device() {
        for window in [1025i64, 4096, 8192] {
            assert_eq!(metal_shape_problem(window, 1, 0, 1, false), None);
            assert_eq!(metal_shape_problem(window, 1, 0, 8, false), None);
        }
        for window in [-1i64, 0, 1024, 8193, 262144] {
            assert!(
                metal_shape_problem(window, 1, 0, 1, false)
                    .expect("refused")
                    .contains("positional rows")
            );
        }
        assert!(
            metal_shape_problem(8192, 2, 0, 1, false)
                .expect("refused")
                .contains("tensor parallelism is unsupported")
        );
        assert!(
            metal_shape_problem(8192, 1, 1, 1, false)
                .expect("refused")
                .contains("tensor parallelism is unsupported")
        );
        for lanes in [0usize, 9] {
            assert!(
                metal_shape_problem(8192, 1, 0, lanes, false)
                    .expect("refused")
                    .contains("speech frame lanes")
            );
        }
        for lanes in [1usize, 2, 8] {
            assert_eq!(
                metal_shape_problem(8192, 1, 0, lanes, true),
                Some("Drama 3 Metal does not support --speed-up; use one Mac per engine")
            );
        }
    }
}
