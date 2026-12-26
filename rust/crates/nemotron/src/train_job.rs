//! A training pass as one command buffer: the host planning arithmetic of
//! its activations and sequence vectors.
//!
//! Port of `zig/src/families/nemotron/train_job.zig` (347+ lines) — the host
//! byte/slot layout. The Metal `Job.encode` stays a device-bound gap.

use crate::config::{Config, Kind};

/// Where sequence s's vector for key i after layer l sits in `delta` and
/// `push`, in floats (train_job.zig:27 `vec`).
#[must_use]
pub fn vec(c: &Config, s: usize, i: usize, l: usize) -> usize {
    ((s * 3 + i) * c.layers + l) * c.hidden
}

/// Activation kinds in a layer's saved slot (train_job.zig:144 `Part`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Shared,
    Routed,
    Pair,
    Experts,
    Outs,
    Route,
    Proj,
    Conv,
    Inner,
    Heads,
    Hidden,
}

struct Act {
    field: &'static str,
    part: Part,
}

const MOE_ACTS: [Act; 10] = [
    Act { field: "up", part: Part::Shared },
    Act { field: "upr", part: Part::Shared },
    Act { field: "y1", part: Part::Routed },
    Act { field: "order", part: Part::Pair },
    Act { field: "wt", part: Part::Pair },
    Act { field: "inv", part: Part::Pair },
    Act { field: "offsets", part: Part::Experts },
    Act { field: "xr", part: Part::Outs },
    Act { field: "ids", part: Part::Pair },
    Act { field: "logits", part: Part::Route },
];
const MAMBA_ACTS: [Act; 4] = [
    Act { field: "proj", part: Part::Proj },
    Act { field: "conv", part: Part::Conv },
    Act { field: "act", part: Part::Conv },
    Act { field: "ya", part: Part::Inner },
];
const ATTENTION_ACTS: [Act; 2] = [
    Act { field: "x", part: Part::Hidden },
    Act { field: "ya", part: Part::Heads },
];

fn acts(kind: Kind) -> &'static [Act] {
    match kind {
        Kind::Moe => &MOE_ACTS,
        Kind::Mamba => &MAMBA_ACTS,
        Kind::Attention => &ATTENTION_ACTS,
    }
}

/// Bytes one activation part takes at `rows` rows (train_job.zig:158
/// `bytes`).
#[must_use]
pub fn bytes(c: &Config, part: Part, rows: usize) -> usize {
    match part {
        Part::Shared => rows * c.shared_width * 2,
        Part::Routed => rows * c.top_k * c.expert_width * 2,
        Part::Pair => rows * c.top_k * 4,
        Part::Experts => c.experts * 4,
        Part::Outs => rows * c.top_k * c.hidden * 2,
        Part::Route => rows * c.experts * 2,
        Part::Proj => rows * c.proj_dim() * 2,
        Part::Conv => rows * c.conv_dim() * 2,
        Part::Inner => rows * c.inner() * 2,
        Part::Heads => rows * c.heads * c.head_dim * 2,
        Part::Hidden => rows * c.hidden * 2,
    }
}

/// A layer's slot: each part at `rows` rows, 256-byte aligned (train_job.zig:175
/// `slot`).
#[must_use]
pub fn slot(c: &Config, kind: Kind, rows: usize) -> usize {
    acts(kind)
        .iter()
        .map(|a| bytes(c, a.part, rows).div_ceil(256) * 256)
        .sum()
}

/// The names of a kind's activation fields, in slot order.
#[must_use]
pub fn act_fields(kind: Kind) -> Vec<&'static str> {
    acts(kind).iter().map(|a| a.field).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> Config {
        let mut c = Config::new_for_tests();
        c.hidden = 64;
        c.layers = 4;
        c.shared_width = 32;
        c.expert_width = 16;
        c.experts = 8;
        c.top_k = 2;
        c.mamba_heads = 4;
        c.mamba_head_dim = 8;
        c.groups = 2;
        c.state = 4;
        c.heads = 4;
        c.head_dim = 16;
        c
    }

    /// Port-added: the vector offset and each part's byte count and aligned
    /// layer slot follow train_job.zig's arithmetic.
    #[test]
    fn port_added_vectors_and_slots_follow_the_activation_plan() {
        let c = config();
        assert_eq!(0, vec(&c, 0, 0, 0));
        assert_eq!(64, vec(&c, 0, 0, 1));
        assert_eq!(4 * 64, vec(&c, 0, 1, 0));
        assert_eq!(3 * 4 * 64, vec(&c, 1, 0, 0));
        assert_eq!(64 * 32 * 2, bytes(&c, Part::Shared, 64));
        assert_eq!(64 * 2 * 16 * 2, bytes(&c, Part::Routed, 64));
        assert_eq!(64 * 2 * 4, bytes(&c, Part::Pair, 64));
        assert_eq!(8 * 4, bytes(&c, Part::Experts, 64));
        assert_eq!(64 * 2 * 64 * 2, bytes(&c, Part::Outs, 64));
        assert_eq!(64 * 8 * 2, bytes(&c, Part::Route, 64));
        // slot sums each part aligned up to 256
        let expect: usize = MOE_ACTS
            .iter()
            .map(|a| bytes(&c, a.part, 16).div_ceil(256) * 256)
            .sum();
        assert_eq!(expect, slot(&c, Kind::Moe, 16));
        assert_eq!(4, act_fields(Kind::Mamba).len());
        assert_eq!(2, act_fields(Kind::Attention).len());
    }
}
