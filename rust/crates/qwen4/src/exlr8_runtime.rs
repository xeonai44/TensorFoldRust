//! One bounded GPU schedule for both backends; no expert bytes or picks return
//! to the host during inference.
//!
//! Port of `families/qwen4/exlr8_runtime.zig` (104 lines), the shape and
//! scratch table. The backend buffers and the schedule are the device half.

use crate::exlr8_pack::{HIDDEN as H, INTERMEDIATE as I, TOP as T, WINDOW as W};

/// The slots a window's picks fill.
pub const N: usize = W * T;

/// The scratch buffers' byte sizes, in the runtime's order
/// (exlr8_runtime.zig:12).
pub const SIZES: [usize; 10] = [
    W * H * 4,
    N * I * 4,
    N * I * 4,
    N * H * 4,
    N * 8 * std::mem::size_of::<tensorfold_core::exlr8_job::Job>(),
    N * 16 * std::mem::size_of::<tensorfold_core::exlr8_job::Job>(),
    N * 8,
    N * 4,
    N * 4,
    N * 4,
];

#[cfg(test)]
mod tests {
    use super::*;

    /// The model's shape is the pack's, and the scratch table is its ten
    /// buffers (exlr8_runtime.zig:5-12).
    #[test]
    fn the_scratch_table_follows_the_shape() {
        assert_eq!((H, I, T, W, N), (2048, 512, 8, 16, 128));
        assert_eq!(
            SIZES,
            [
                16 * 2048 * 4,
                128 * 512 * 4,
                128 * 512 * 4,
                128 * 2048 * 4,
                128 * 8 * 48,
                128 * 16 * 48,
                128 * 8,
                128 * 4,
                128 * 4,
                128 * 4
            ]
        );
        // the job records are the ported ABI size
        assert_eq!(std::mem::size_of::<tensorfold_core::exlr8_job::Job>(), 48);
    }
}
