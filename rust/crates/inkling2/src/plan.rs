//! The layer plan: which layers slide or see everything, where
//! attention-residual blocks end, what layers sum over.
//!
//! Port of `zig/src/families/inkling2/plan.zig` (106 lines).

use crate::config::{self, Heads, Text};

/// A routed-expert layer's stored format (plan.zig:6 Precision).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Precision {
    #[default]
    Nvfp4,
    Mxfp8,
    Exl3,
    Tfq3,
    Tfq5,
}

/// A layer's attention span (plan.zig:8 Kind).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Kind {
    #[default]
    Local,
    Global,
}

/// One physical layer's plan (plan.zig:10 Layer).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Layer {
    pub kind: Kind,
    pub heads: Heads,
    /// Backward tokens the relative bias reaches.
    pub extent: u32,
    /// The layer's input joins the finished blocks after its attention,
    /// before its MLP input is formed.
    pub boundary: bool,
    /// Finished block states when the layer starts.
    pub blocks_in: u32,
    /// Learned queries of the attention input.
    pub attn_queries: u8,
    /// States the attention input attends over.
    pub attn_sources: u32,
    /// The same for the MLP input.
    pub mlp_sources: u32,
    pub precision: Precision,
}

/// One scheduled layer visit (plan.zig:22 Visit).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Visit {
    /// Physical weight layer; core layers repeat with the same weights.
    pub layer: u32,
    /// Zero outside the core, else the one-based loop pass.
    pub pass: u32,
    /// This visit's private KV and short-convolution states.
    pub cache_slot: u32,
    /// The previous pass's first visit, whose bank states feed this one.
    pub previous_core_start: Option<u32>,
}

impl Visit {
    pub fn has_messages(&self) -> bool {
        self.previous_core_start.is_some()
    }
}

/// The whole plan (plan.zig:33 Plan).
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    pub layers: [Layer; config::MAX_LAYERS],
    pub n: u32,
    pub visits: [Visit; config::MAX_VISITS],
    pub n_visits: u32,
    /// The output query's states.
    pub final_sources: u32,
}

impl Default for Plan {
    fn default() -> Self {
        Plan {
            layers: [Layer::default(); config::MAX_LAYERS],
            n: 0,
            visits: [Visit::default(); config::MAX_VISITS],
            n_visits: 0,
            final_sources: 0,
        }
    }
}

impl Plan {
    pub fn at(&self, i: u32) -> &Layer {
        &self.layers[i as usize]
    }

    pub fn visit(&self, i: u32) -> &Visit {
        &self.visits[i as usize]
    }

    /// The layers of one kind (plan.zig:48 count).
    pub fn count(&self, kind: Kind) -> u32 {
        self.layers[..self.n as usize]
            .iter()
            .filter(|l| l.kind == kind)
            .count() as u32
    }

    /// The visits of one kind (plan.zig:54 visitCount).
    pub fn visit_count(&self, kind: Kind) -> u32 {
        self.visits[..self.n_visits as usize]
            .iter()
            .filter(|v| self.layers[v.layer as usize].kind == kind)
            .count() as u32
    }
}

/// The plan's precision count refusal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrecisionCount;

fn append_visit(p: &mut Plan, c: &Text, layer: u32, pass: u32) {
    let previous = match c.loop_ {
        Some(core) if pass >= 2 => {
            Some(core.core_start + (pass - 2) * (core.core_end - core.core_start))
        }
        _ => None,
    };
    p.visits[p.n_visits as usize] = Visit {
        layer,
        pass,
        cache_slot: p.n_visits,
        previous_core_start: previous,
    };
    p.n_visits += 1;
}

/// The plan for a parsed config and each layer's expert precision
/// (plan.zig:75 build).
///
/// # Errors
/// [`PrecisionCount`] when the precisions do not match the layers.
pub fn build(c: &Text, prec: &[Precision]) -> Result<Plan, PrecisionCount> {
    if prec.len() != c.layers as usize {
        return Err(PrecisionCount);
    }
    let mut p = Plan {
        n: c.layers,
        ..Plan::default()
    };
    for (k, precision) in prec.iter().enumerate() {
        let i = k as u32;
        let boundary = i % c.block == 0;
        let blocks_in = i.div_ceil(c.block);
        let global = config::is_global(i);
        p.layers[k] = Layer {
            kind: if global { Kind::Global } else { Kind::Local },
            heads: c.heads(i),
            extent: c.extent(i),
            boundary,
            blocks_in,
            attn_queries: if i == 0 {
                0
            } else if global {
                3
            } else {
                1
            },
            attn_sources: blocks_in + 1,
            mlp_sources: blocks_in + 1 + u32::from(boundary),
            precision: *precision,
        };
    }
    p.final_sources = c.layers.div_ceil(c.block) + 1;
    match c.loop_ {
        Some(l) => {
            for i in 0..l.core_start {
                append_visit(&mut p, c, i, 0);
            }
            for pass in 1..=l.passes {
                for i in l.core_start..l.core_end {
                    append_visit(&mut p, c, i, pass);
                }
            }
            for i in l.core_end..c.layers {
                append_visit(&mut p, c, i, 0);
            }
        }
        None => {
            for i in 0..c.layers {
                append_visit(&mut p, c, i, 0);
            }
        }
    }
    Ok(p)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mini() -> Text {
        let mut why = config::Why::default();
        config::parse(
            include_bytes!("../tests/fixtures/mini_config.json"),
            &mut why,
        )
        .unwrap()
        .text
    }

    /// The Mini plan: 24 layers, the six-layer core visited three times,
    /// block boundaries, the per-pass messages and the final source count
    /// (plan.zig:75).
    #[test]
    fn the_mini_plan_schedules_the_loop() {
        let c = mini();
        let p = build(&c, &vec![Precision::Nvfp4; c.layers as usize]).unwrap();
        assert_eq!(p.n, 24);
        assert_eq!(p.n_visits, 48);
        assert_eq!(p.final_sources, 24 / 6 + 1);

        // the first and last blocks stay outside the loop
        assert_eq!((p.at(0).boundary, p.at(1).boundary), (true, false));
        assert_eq!(p.at(0).blocks_in, 0);
        assert_eq!(p.at(6).blocks_in, 1);

        // the core is six layers, three passes, then the last block
        let passes: Vec<u32> = p.visits[..p.n_visits as usize]
            .iter()
            .map(|v| v.pass)
            .collect();
        let want: Vec<u32> = (0..6)
            .map(|_| 0)
            .chain((1..=3).flat_map(|pass| std::iter::repeat_n(pass, 12)))
            .chain((0..6).map(|_| 0))
            .collect();
        assert_eq!(passes, want);

        // cache slots are sequential, and only passes past the first carry messages
        for (i, v) in p.visits[..p.n_visits as usize].iter().enumerate() {
            assert_eq!(v.cache_slot, i as u32);
            assert_eq!(v.has_messages(), v.pass >= 2);
        }
        assert_eq!(p.visits[18].previous_core_start, Some(6));

        // counts split on the every-sixth rule
        assert_eq!(p.count(Kind::Global), 4);
        assert_eq!(p.count(Kind::Local), 20);
        assert_eq!(p.visit_count(Kind::Global), 8);
        assert_eq!(p.visit_count(Kind::Local), 40);
        assert_eq!(
            build(&c, &[Precision::Nvfp4; 3]).err(),
            Some(PrecisionCount)
        );
    }
}
