//! A GPU round's options, its result and the host's hooks between
//! rounds (gpu_round.zig runs it).
//!
//! Port of `zig/src/families/nemotron/gpu_round_api.zig` (54 lines).

use crate::state::{MAX_LEVELS, MAX_ROWS};

/// The GPU round's options (upstream gpu_round_api.zig:4 Options).
#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// the head's levels a round at most (a verify takes depth + 1 rows at most)
    pub depth: usize,
    /// every round drafts `depth` levels (else the stream's records move it from 2 up)
    pub fixed: bool,
    /// rounds queued before the host reads the oldest
    pub ahead: usize,
    /// the running top-1 product's power the stop weighs
    pub power: f32,
    /// false: every level verified
    pub stop: bool,
    /// the head's part in its own command buffer (GPU time by part)
    pub split: bool,
    /// every level's bar fixed (probes: 2 stops at level 0), else from the stream's rate
    pub bar: Option<f32>,
    /// rounds after the reply with every dispatch alone: GPU ms by kernel
    pub profile: usize,
    /// a level's bar also prices the head level passing it drafts
    pub head_bar: bool,
    /// windows verify as trees (GPU-written tables): branches beside the head's drafts or a copy
    pub trees: bool,
    /// leaves: the head's likeliest second choice past a row's price, its guess beside a copy
    pub siblings: bool,
    /// a fixed bar for second choices (0: every round has one), else a row's price
    pub sib_bar: Option<f64>,
    /// a copy whose match is shorter also takes the head's guess beside its first row
    pub guess_match: u32,
    /// after the reply: a live head level's GPU time (chains of 1 and 8 live levels, medians)
    pub level_bench: bool,
    /// copy lanes: a window copied after the context's matched suffix when its rows are priced
    pub copy: bool,
    /// copy rows a window takes at most
    pub copy_max: usize,
    /// context tokens a copy's match needs (shorter ones are coincidental phrases)
    pub min_match: u32,
    /// the head's drafts continued by a copy when the context with them matches
    pub tail: bool,
}

impl Default for Options {
    /// (upstream's struct-literal defaults)
    fn default() -> Options {
        Options {
            depth: 4,
            fixed: false,
            ahead: 2,
            power: 2.0,
            stop: true,
            split: false,
            bar: None,
            profile: 0,
            head_bar: true,
            trees: true,
            siblings: false,
            sib_bar: None,
            guess_match: 24,
            level_bench: false,
            copy: true,
            copy_max: 30,
            min_match: 8,
            tail: true,
        }
    }
}

/// The rounds' counts (upstream gpu_round_api.zig:25 Result).
#[derive(Clone, Copy, Debug)]
pub struct Result {
    pub rounds: u64,
    pub accepted: u64,
    /// rounds by the rows their verify took
    pub by_rows: [u32; MAX_ROWS + 1],
    /// rounds by the head depth the rule chose for them
    pub by_cap: [u32; MAX_LEVELS + 1],
    /// head windows by [verify rows][tokens kept] (16+ in the last)
    pub head_kept: [[u32; 17]; 17],
    /// rounds whose window was a copy
    pub copied: u64,
    /// rounds with the head's second choice beside its first draft, and those that kept it
    pub siblings: u64,
    pub siblings_kept: u64,
    /// copies with the head's guess beside their first row, and those that kept it
    pub guesses: u64,
    pub guesses_kept: u64,
    pub prefill_s: f64,
    pub decode_s: f64,
    /// the stream went to the lane core, its cache as the last round read left it
    pub paused: bool,
}

impl Default for Result {
    /// (upstream's struct-literal defaults)
    fn default() -> Result {
        Result {
            rounds: 0,
            accepted: 0,
            by_rows: [0; MAX_ROWS + 1],
            by_cap: [0; MAX_LEVELS + 1],
            head_kept: [[0; 17]; 17],
            copied: 0,
            siblings: 0,
            siblings_kept: 0,
            guesses: 0,
            guesses_kept: 0,
            prefill_s: 0.0,
            decode_s: 0.0,
            paused: false,
        }
    }
}

/// A server's engine thread between rounds: told when tokens land,
/// asked whether to hand the stream to the lane core (upstream
/// gpu_round_api.zig:42 Hooks — the port's pair of boxed callbacks, the
/// cuda_lone.rs shape).
pub struct Hooks<'h> {
    pub ctx: *mut core::ffi::c_void,
    pub committed: &'h mut dyn FnMut(*mut core::ffi::c_void),
    pub yield_now: &'h mut dyn FnMut(*mut core::ffi::c_void) -> bool,
}

impl Hooks<'_> {
    /// (upstream gpu_round_api.zig:47 note)
    pub fn note(&mut self) {
        (self.committed)(self.ctx);
    }

    /// (upstream gpu_round_api.zig:51 asked)
    pub fn asked(&mut self) -> bool {
        (self.yield_now)(self.ctx)
    }
}
