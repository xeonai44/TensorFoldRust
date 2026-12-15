//! The one trainer surface a living lesson drives, grown a module at a time
//! as each seam migrates here.
//!
//! It unifies what `pocket_read`, `pocket_prefix`, `pocket_values`,
//! `pocket_correction`, `pocket_locate`, `probe` and `editor` declared
//! separately, as `whole.zig`'s `Hooks` and `learner.zig` see one trainer.

use crate::editor::Site;
use crate::lesson_examples::Example;
use crate::pocket_locate::Probe;
use crate::pocket_pack::PackedTrainer;
use crate::train_mode::{Mode, Nudge, Result as StepResult, Span};

/// The served model's shape as the living modules read it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Config {
    pub layers: usize,
    pub hidden: usize,
    pub shared_width: usize,
    /// Whether each layer is a mixture-of-experts layer.
    pub moe: Vec<bool>,
}

/// The trainer a living lesson drives.
pub trait Trainer: PackedTrainer {
    /// A layer's normalized row, bf16.
    fn normed(&mut self, layer: usize, row: usize) -> &[u16];

    /// The pass spans, one a sequence.
    fn pass_spans(&self) -> &[Span];

    /// Whether the trainer can tap rows (Zig's `@hasDecl(tapRows)`).
    const TAP_ROWS: bool = false;

    /// Whether the trainer can read a causal logit (Zig's
    /// `@hasDecl(causalLogit)`).
    const CAUSAL_LOGIT: bool = false;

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

    /// The forward's probe state.
    fn probe(&mut self) -> &mut Probe;

    /// Raw correct-answer logits, averaged over its tokens.
    ///
    /// # Errors
    /// The trainer's refusal.
    fn causal_logit(
        &mut self,
        ex: &Example<'_>,
        layer: Option<usize>,
        row: usize,
    ) -> Result<f32, Self::Error>;

    /// The served model's shape.
    fn config(&self) -> Config;

    /// The rows the next pass nudges.
    fn set_nudge(&mut self, nudge: Nudge);

    /// The delta buffer of every layer, [layers, D].
    fn delta(&mut self) -> &mut [f32];

    /// The gradient pushed at the nudged rows, [layers, D].
    fn push(&self) -> &[f32];

    /// One pass with the current nudge.
    ///
    /// # Errors
    /// The trainer's refusal.
    fn step(
        &mut self,
        ids: &[u32],
        start: u32,
        mode: Mode,
        turn: crate::lesson_route::Turn,
    ) -> Result<StepResult, Self::Error>;

    /// The residual after a layer, bf16.
    fn residual(&mut self, layer: usize, row: usize) -> &[u16];

    /// A layer's key row, bf16.
    fn key(&self, layer: usize, row: usize) -> &[u16];

    /// The first site row a pass uses.
    fn sites_first(&self) -> usize;

    /// The site capacities, a block each.
    fn sites_cap(&self) -> usize;

    /// One layer's site.
    fn site(&mut self, layer: usize) -> Site<'_>;

    /// Writes the adapted weights into the model.
    fn attach(&mut self);

    /// The site needs per block.
    fn sites_needs(&self) -> &[f32];

    /// Sets block `block`'s site need.
    fn set_site_need(&mut self, block: usize, value: f32);

    /// Closes the site's change.
    fn sites_close(&mut self);

    /// The site block's rank, in rows.
    fn sites_rank(&self) -> usize;

    /// Restores the site block to its kept state.
    fn sites_restore(&mut self);

    /// Keeps the site block as it is.
    fn sites_keep(&mut self);

    /// Opens a block with `coef`.
    ///
    /// # Errors
    /// The trainer's refusal.
    fn sites_open(&mut self, coef: &[f32]) -> Result<(), Self::Error>;

    /// The router scores per block.
    fn score(&self) -> &[f32];

    /// A layer's projected row along the candidates.
    fn projected(&self, layer: usize, row: usize) -> &[f32];

    /// Frames a new site block.
    fn sites_frame(&mut self);

    /// Aims layer `layer`'s router at `dir`, with `weight` and `mean`.
    fn sites_aim(&mut self, layer: usize, dir: &[f32], weight: f32, mean: f32);

    /// Clears the site block.
    fn sites_clear(&mut self);

    /// Sets the rows sketched so far.
    fn set_sketched(&mut self, rows: usize);
}
