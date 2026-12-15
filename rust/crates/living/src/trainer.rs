//! The one trainer surface a living lesson drives, grown a module at a time
//! as each seam migrates here.
//!
//! It unifies what `pocket_read`, `pocket_prefix`, `pocket_values`,
//! `pocket_correction`, `pocket_locate`, `probe` and `editor` declared
//! separately, as `whole.zig`'s `Hooks` and `learner.zig` see one trainer.

use crate::pocket_pack::PackedTrainer;
use crate::train_mode::Span;

/// The trainer a living lesson drives.
pub trait Trainer: PackedTrainer {
    /// A layer's normalized row, bf16.
    fn normed(&self, layer: usize, row: usize) -> &[u16];

    /// The pass spans, one a sequence.
    fn pass_spans(&self) -> &[Span];

    /// Whether the trainer can tap rows.
    fn tapping(&self) -> bool {
        false
    }

    /// The normalized rows a tap reads: `want`'s rows over `moe`'s layers.
    ///
    /// # Errors
    /// The trainer's refusal.
    fn tap_rows(
        &mut self,
        ids: &[u32],
        context: usize,
        want: &[u32],
        moe: &[usize],
        out: &mut [u16],
    ) -> Result<(), Self::Error>;

    /// How many prefix slots a pass holds.
    fn prefixes_most(&self) -> usize;

    /// Sets the prefix slots a pass reserves.
    ///
    /// # Errors
    /// The trainer's refusal.
    fn prefix_slots(&mut self, n: u32) -> Result<(), Self::Error>;
}
