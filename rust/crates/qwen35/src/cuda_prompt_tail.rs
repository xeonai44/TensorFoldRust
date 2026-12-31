//! Qwen 3.5's facts for core's prompt tail: what reads the last layer's
//! other rows, and when that layer fits.
//!
//! Port of `zig/src/families/qwen3_5/cuda_prompt_tail.zig` (163 lines, four
//! inline tests). The Zig functions take `e: anytype` over the CUDA engine;
//! this host port takes a [`PromptEngine`] summary of the fields they read
//! (taps, MTP prompt mode, learning/MLP/pocket/int8 readers, last layer
//! mixer, query/KV head ratio and image features). The CUDA engine and its
//! execution stay unported.

use crate::cuda_mtp_prompt::{Mode, State};
use tensorfold_core::prompt_tail;

/// Rows the tail keeps (`prompt_tail.zig:6  pub const rows`).
pub const ROWS: usize = prompt_tail::ROWS;

/// A partial final-layer tap need: compute from its first needed row, unless
/// another reader blocks the tail.
///
/// Upstream: `cuda_prompt_tail.zig:9  pub fn tapTailStart`.
#[must_use]
pub fn tap_tail_start(
    candidate: Option<usize>,
    tapped: bool,
    taps_active: bool,
    tap_from: Option<usize>,
) -> Option<usize> {
    let tail_first = candidate?;
    if !tapped || !taps_active {
        return Some(tail_first);
    }
    let from = tap_from?;
    if from == 0 {
        return None;
    }
    Some(tail_first.min(from))
}

/// Every reader of the last layer's other rows on this family, and what its
/// last layer must be.
///
/// Upstream: `cuda_prompt_tail.zig:18  pub const Facts`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Facts {
    pub hidden: bool,
    pub hooks: bool,
    pub int8: bool,
    pub images: bool,
    pub odd_group: bool,
    pub last_attention: bool,
    pub last_tapped: bool,
}

impl Default for Facts {
    fn default() -> Facts {
        Facts {
            hidden: false,
            hooks: false,
            int8: false,
            images: false,
            odd_group: false,
            last_attention: true,
            last_tapped: false,
        }
    }
}

impl Facts {
    /// Upstream: `cuda_prompt_tail.zig:27  pub fn of`.
    #[must_use]
    pub fn of(f: Facts, total: usize, nseg: usize) -> prompt_tail::Facts {
        prompt_tail::Facts {
            total,
            nseg,
            readers: f.hidden || f.hooks || f.int8 || f.images || f.last_tapped,
            fits: f.last_attention && !f.odd_group,
        }
    }
}

/// The CUDA engine fields the prompt tail reads.
///
/// Labelled adaptation: upstream's `anytype` engine is summarised as these
/// host fields. `mtp_prompt: None` stands for an engine without the upstream
/// `mtp_prompt` field (`tapsWritten` returns true).
#[derive(Clone, Debug)]
pub struct PromptEngine {
    /// The layers tapped by this engine (`e.taps[0..e.n_taps]`).
    pub taps: Vec<usize>,
    /// The last layer's index (`e.layers.len - 1` / `e.steps`' last layer).
    pub last_layer: usize,
    /// The MTP prompt state when the engine has the upstream `mtp_prompt` field.
    pub mtp_prompt: Option<State>,
    pub learning: bool,
    pub mlp: bool,
    pub pockets_any: bool,
    pub int8: bool,
    pub last_attention: bool,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub features: usize,
}

impl Default for PromptEngine {
    fn default() -> PromptEngine {
        PromptEngine {
            taps: Vec::new(),
            last_layer: 1,
            mtp_prompt: None,
            learning: false,
            mlp: false,
            pockets_any: false,
            int8: false,
            last_attention: true,
            q_heads: 2,
            kv_heads: 1,
            features: 0,
        }
    }
}

impl PromptEngine {
    /// Whether something reads the last layer's rows in a prompt chunk besides
    /// the head. Upstream: `cuda_prompt_tail.zig:38  fn lastTapped`.
    #[must_use]
    pub fn last_tapped(&self) -> bool {
        self.taps.contains(&self.last_layer)
    }

    /// Whether this prompt chunk writes its taps: not when it ends before the
    /// MTP tap boundary (cuda_engine's taps_active).
    /// Upstream: `cuda_prompt_tail.zig:45  fn tapsWritten`.
    #[must_use]
    pub fn taps_written(&self) -> bool {
        self.mtp_prompt.is_none_or(|state| state.mode != Mode::None)
    }

    /// True when nothing reads this prompt chunk's rows: its last layer stops
    /// at the state writes.
    /// Upstream: `cuda_prompt_tail.zig:52  pub fn unread`.
    #[must_use]
    pub fn unread(&self, images: bool) -> bool {
        !(self.taps_written() && self.last_tapped())
            && !self.learning
            && !self.mlp
            && !self.pockets_any
            && !self.int8
            && !images
    }

    /// The tail facts of this engine's prompt chunk.
    /// Upstream: `cuda_prompt_tail.zig:60-68` inside `first`.
    #[must_use]
    pub fn facts(&self, hidden: bool, taps_active: bool, tap_from: Option<usize>) -> Facts {
        let tapped = self.last_tapped();
        // Upstream divides directly (a zero KV head count traps); the host
        // port treats a missing KV group as no odd group.
        let odd_group = self.kv_heads != 0 && (self.q_heads / self.kv_heads) % 2 != 0;
        Facts {
            hidden,
            hooks: self.learning || self.mlp || self.pockets_any,
            int8: self.int8,
            images: self.features != 0,
            odd_group,
            last_attention: self.last_attention,
            last_tapped: taps_active && tapped && (tap_from.is_none() || tap_from == Some(0)),
        }
    }

    /// The tail's first row for a prompt chunk of `total` rows in `nseg`
    /// parts, or none.
    /// Upstream: `cuda_prompt_tail.zig:57  pub fn first`.
    #[must_use]
    pub fn first(
        &self,
        total: usize,
        nseg: usize,
        hidden: bool,
        taps_active: bool,
        tap_from: Option<usize>,
    ) -> Option<usize> {
        let tapped = self.last_tapped();
        let f = self.facts(hidden, taps_active, tap_from);
        tap_tail_start(
            prompt_tail::start(Facts::of(f, total, nseg)),
            tapped,
            taps_active,
            tap_from,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda_prompt_tail.zig:72` "partial tap capture computes the
    /// prefix tail while preserving every needed row".
    #[test]
    fn partial_tap_capture_computes_the_prefix_tail_while_preserving_every_needed_row() {
        assert_eq!(
            tap_tail_start(Some(3968), true, true, Some(2047)),
            Some(2047)
        );
        assert_eq!(tap_tail_start(Some(3968), true, true, Some(0)), None);
        assert_eq!(tap_tail_start(Some(3968), true, false, None), Some(3968));
        assert_eq!(tap_tail_start(Some(3968), false, true, None), Some(3968));
        assert_eq!(tap_tail_start(None, false, false, None), None);
    }

    /// Mirrors `cuda_prompt_tail.zig:80` "qwen3_5 prompt tail: a chunk is
    /// unread only when no reader is armed".
    #[test]
    fn a_chunk_is_unread_only_when_no_reader_is_armed() {
        let mut e = PromptEngine::default();
        assert!(e.unread(false));
        assert!(!e.unread(true));
        e.taps = vec![0]; // an earlier layer's tap still reads its own rows
        assert!(e.unread(false));
        e.taps = vec![1]; // the last layer's tap reads every row
        assert!(!e.unread(false));
        e.taps.clear();
        e.learning = true;
        assert!(!e.unread(false));
        e.learning = false;
        e.mlp = true;
        assert!(!e.unread(false));
        e.mlp = false;
        e.pockets_any = true;
        assert!(!e.unread(false));
        e.pockets_any = false;
        e.int8 = true;
        assert!(!e.unread(false));
    }

    /// Mirrors `cuda_prompt_tail.zig:110` "qwen3_5 prompt tail: each planted
    /// reader of the other rows refuses it".
    #[test]
    fn each_planted_reader_of_the_other_rows_refuses_it() {
        let open = Facts::default();
        assert!(prompt_tail::start(Facts::of(open, 4096, 1)).is_some());
        let mut refused = 0usize;
        let plants: [(&str, Facts); 6] = [
            (
                "hidden",
                Facts {
                    hidden: true,
                    ..open
                },
            ),
            (
                "hooks",
                Facts {
                    hooks: true,
                    ..open
                },
            ),
            ("int8", Facts { int8: true, ..open }),
            (
                "images",
                Facts {
                    images: true,
                    ..open
                },
            ),
            (
                "odd_group",
                Facts {
                    odd_group: true,
                    ..open
                },
            ),
            (
                "last_tapped",
                Facts {
                    last_tapped: true,
                    ..open
                },
            ),
        ];
        for (_name, f) in plants {
            if prompt_tail::start(Facts::of(f, 4096, 1)).is_none() {
                refused += 1;
            }
        }
        if prompt_tail::start(Facts::of(
            Facts {
                last_attention: false,
                ..open
            },
            4096,
            1,
        ))
        .is_none()
        {
            refused += 1;
        }
        assert_eq!(refused, 7);
    }

    /// Mirrors `cuda_prompt_tail.zig:128` "qwen3_5 prompt tail: a chunk before
    /// the MTP tap boundary writes no taps, so a tapped last layer is unread".
    #[test]
    fn a_chunk_before_the_mtp_tap_boundary_writes_no_taps_so_a_tapped_last_layer_is_unread() {
        let mut e = PromptEngine {
            last_layer: 1,
            taps: vec![1],
            mtp_prompt: Some(State::default()),
            ..PromptEngine::default()
        };
        for mode in [Mode::Normal, Mode::Mtp, Mode::MtpDirect] {
            e.mtp_prompt.as_mut().unwrap().mode = mode;
            assert!(!e.unread(false));
        }
        let previous = e
            .mtp_prompt
            .as_mut()
            .unwrap()
            .set_for_prompt(Some(8192), 4096, false, true); // the chunk ends before the boundary
        assert_eq!(e.mtp_prompt.unwrap().mode, Mode::None);
        assert!(e.unread(false));
        assert!(!e.unread(true)); // images still read every row
        e.learning = true;
        assert!(!e.unread(false));
        e.learning = false;
        e.mtp_prompt.as_mut().unwrap().restore_tap_config(previous);
        assert!(!e.unread(false));
        let _ = e
            .mtp_prompt
            .as_mut()
            .unwrap()
            .set_for_prompt(Some(4096), 8192, false, true); // a chunk past the boundary writes its taps
        assert!(!e.unread(false));
    }
}
