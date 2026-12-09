//! Which arithmetic a loop schedule runs: Qwen's own (BF16 dt_bias) or
//! SenseNova's (FP32 dt_bias, mHC streams).
//!
//! Port of `zig/src/families/qwen3_5/loop_arith.zig` (2 lines).

/// The loop schedule's arithmetic choice.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Arith {
    /// Qwen's own: a BF16 dt_bias.
    #[default]
    Qwen,
    /// SenseNova's: an FP32 dt_bias and mHC streams.
    Sensenova,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_default_is_qwens_arithmetic() {
        assert_eq!(Arith::default(), Arith::Qwen);
        assert_ne!(Arith::Qwen, Arith::Sensenova);
    }
}
