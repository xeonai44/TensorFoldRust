//! Dense Qwen4 adapts to the shared Flash Next graph without a private
//! scheduler.
//!
//! Port of `zig/src/families/qwen4/graph.zig` (27 lines) over
//! `[`crate::forward_graph`]` (upstream's `hybrid_graph` module).

use crate::config::{Config, Kind};
use tensorfold_flashnext::forward_graph::{self, FeedForward, Geometry, Layer};

/// The shared layer graph's forward (upstream graph.zig:27
/// `pub const forward = shared.forward`).
pub use tensorfold_flashnext::forward_graph::forward;

/// The graph's layout refusals (upstream's error set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayoutError {
    LayerStorageTooSmall,
    WrongLayerLayout,
    RoutedQwen4Layer,
}

impl std::fmt::Display for LayoutError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            LayoutError::LayerStorageTooSmall => "LayerStorageTooSmall",
            LayoutError::WrongLayerLayout => "WrongLayerLayout",
            LayoutError::RoutedQwen4Layer => "RoutedQwen4Layer",
        })
    }
}

impl std::error::Error for LayoutError {}

/// Fill `out` with the config's layers (upstream graph.zig:6 layers): the
/// attention kind, the PLE flag, and the feed-forward by the expert count.
pub fn layers<'a>(c: &Config, out: &'a mut [Layer]) -> Result<&'a [Layer], LayoutError> {
    if out.len() < c.layers {
        return Err(LayoutError::LayerStorageTooSmall);
    }
    for (i, l) in out[..c.layers].iter_mut().enumerate() {
        *l = Layer {
            kind: match c.kinds[i] {
                Kind::LinearAttention => forward_graph::Kind::LinearAttention,
                Kind::IndexedAttention => forward_graph::Kind::IndexedAttention,
            },
            ple: c.ple[i],
            feed_forward: if c.experts > 0 {
                FeedForward::Routed
            } else {
                FeedForward::Dense
            },
        };
    }
    Ok(&out[..c.layers])
}

/// The shared geometry for the config and its layout (upstream graph.zig:18
/// geometry): every layer's kind, PLE and feed-forward must agree with the
/// config.
pub fn geometry<'a>(c: &Config, ls: &'a [Layer]) -> Result<Geometry<'a>, LayoutError> {
    if ls.len() != c.layers {
        return Err(LayoutError::WrongLayerLayout);
    }
    for (i, l) in ls.iter().enumerate() {
        if (l.feed_forward == FeedForward::Routed) != (c.experts > 0) {
            return Err(LayoutError::RoutedQwen4Layer);
        }
        let kind = if c.kinds[i] == Kind::LinearAttention {
            forward_graph::Kind::LinearAttention
        } else {
            forward_graph::Kind::IndexedAttention
        };
        if l.kind != kind || l.ple != c.ple[i] {
            return Err(LayoutError::WrongLayerLayout);
        }
    }
    Ok(Geometry {
        hidden: c.hidden,
        streams: c.streams,
        lowrank: c.lowrank,
        vocab: c.vocab,
        intermediate: c.intermediate,
        eps: c.eps,
        layers: ls,
    })
}
