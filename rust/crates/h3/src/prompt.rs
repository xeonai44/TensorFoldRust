//! MiniMax-H3-Image's prompt path on Metal: Qwen3-VL's text model to layer
//! 50, then condition_proj and the refiner.
//!
//! Port of `zig/src/families/h3/prompt.zig` (215 lines). The host-side
//! [`Vision`] row check is ported; `Runner::encode` and `Runner::refine`
//! (Metal pipelines, scratch buffers and command-buffer passes) stay
//! documented GPU gaps.

use crate::picture_prompt as rules;

pub use crate::picture_prompt as picture_rules;
pub use crate::prompt_case as case;
pub use crate::prompt_reference as reference;
pub use crate::prompt_weights as weights;

/// Why prompt rows were refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    H3BadVisionRows,
    H3PromptRows,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::H3BadVisionRows => "H3BadVisionRows",
            Error::H3PromptRows => "H3PromptRows",
        })
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

/// A presentation's vision rows: the tower's merged rows at its image pads,
/// and DeepStack's added after layers 0 to 2
/// (upstream `prompt.zig:46  pub const Vision`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Vision {
    /// The image pads' rows, rising.
    pub pads: Vec<u32>,
    /// `[pads, hidden]` bf16 each.
    pub rows: Vec<u16>,
    pub deepstack: [Vec<u16>; 3],
}

impl Vision {
    /// The pad count, once every row is inside `T` rows of `H` and every
    /// block's size agrees (upstream `prompt.zig:54  fn check`).
    ///
    /// # Errors
    /// [`Error::H3BadVisionRows`].
    pub fn check(&self, t: usize, h: usize) -> Result<usize> {
        let n = self.pads.len();
        for (i, &at) in self.pads.iter().enumerate() {
            if at as usize >= t || (i > 0 && at <= self.pads[i - 1]) {
                return Err(Error::H3BadVisionRows);
            }
        }
        if self.rows.len() != n * h {
            return Err(Error::H3BadVisionRows);
        }
        for d in &self.deepstack {
            if d.len() != n * h {
                return Err(Error::H3BadVisionRows);
            }
        }
        Ok(n)
    }
}

/// The prompt-path head width (upstream `prompt.zig:15  const D = rules.head_dim`).
pub const HEAD_DIM: usize = rules::HEAD_DIM;

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: vision rows must rise, stay inside the prompt and match
    /// the pad count's hidden width in every DeepStack block.
    #[test]
    fn vision_rows_are_checked_before_any_encode() {
        let v = Vision {
            pads: vec![2, 5],
            rows: vec![0u16; 2 * 4],
            deepstack: [vec![0u16; 8], vec![0u16; 8], vec![0u16; 8]],
        };
        assert_eq!(v.check(8, 4), Ok(2));
        let bad_pad = Vision {
            pads: vec![5, 5],
            ..v.clone()
        };
        assert_eq!(bad_pad.check(8, 4), Err(Error::H3BadVisionRows));
        let past = Vision {
            pads: vec![8],
            rows: vec![0; 4],
            deepstack: [vec![0; 4], vec![0; 4], vec![0; 4]],
        };
        assert_eq!(past.check(8, 4), Err(Error::H3BadVisionRows));
        let short = Vision {
            rows: vec![0; 7],
            ..v
        };
        assert_eq!(short.check(8, 4), Err(Error::H3BadVisionRows));
    }
}
