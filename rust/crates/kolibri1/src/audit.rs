//! Kolibri's opt-in execution counters (host shapes) and a check's taps between
//! a forward's stages.
//!
//! Port of `zig/src/families/kolibri1/audit.zig` (97 lines). The process-wide
//! switch becomes an explicit [`Counters`] value; the env read and hook calls
//! need the native/profile layer and are not part of this slice.

use crate::config::MAX_LAYERS;

/// A launch kind, counted per layer as it is enqueued.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Op {
    Embed,
    ProjQkv,
    ProjCols,
    QkRows,
    QOnly,
    RopeRows,
    CacheRows,
    Fp4Rows,
    AttnPromptAll,
    AttnPromptWindow,
    AttnDecodeWindow,
    AttnDecodeTree,
    AttnSparse,
    IndexScores,
    ProjO,
    Router,
    Topk,
    Route,
    ExpertsUp,
    ExpertsDown,
    Combine,
    Head,
}

pub const OPS: usize = Op::Head as usize + 1;
/// Rows of the table: one a layer, then the head's (the embed counts there too).
pub const ROWS: usize = MAX_LAYERS + 1;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Counts {
    pub calls: [[u64; OPS]; ROWS],
    pub rows: [[u64; OPS]; ROWS],
    /// The layer launches go to now (max_layers: embed and head).
    pub layer: usize,
    /// The most rows one forward took (scratch touched).
    pub most_rows: usize,
}

impl Default for Counts {
    fn default() -> Counts {
        Counts {
            calls: [[0; OPS]; ROWS],
            rows: [[0; OPS]; ROWS],
            layer: MAX_LAYERS,
            most_rows: 0,
        }
    }
}

impl Counts {
    /// Upstream: `audit.zig:43  pub fn get`.
    #[must_use]
    pub fn get(&self, layer: usize, op: Op) -> u64 {
        self.rows[layer][op as usize]
    }

    /// Upstream: `audit.zig:47  pub fn callsOf`.
    #[must_use]
    pub fn calls_of(&self, layer: usize, op: Op) -> u64 {
        self.calls[layer][op as usize]
    }
}

/// The counters with the switch: off counts nothing, on counts calls and rows
/// by layer.
#[derive(Clone, Debug, Default)]
pub struct Counters {
    pub enabled: bool,
    pub counts: Counts,
}

impl Counters {
    /// Upstream: `audit.zig:56  pub fn note`.
    pub fn note(&mut self, op: Op, n: usize) {
        if !self.enabled {
            return;
        }
        self.counts.calls[self.counts.layer][op as usize] += 1;
        self.counts.rows[self.counts.layer][op as usize] += n as u64;
    }

    /// Upstream: `audit.zig:66  pub fn reset`.
    pub fn reset(&mut self) {
        self.counts = Counts::default();
    }
}

/// Where a forward stands: a layer's input (res, x), after its attention
/// (o, res, q, k, v), after its MLP (mo, res).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Point {
    Input,
    Attn,
    Out,
}

/// The counters' layer for `p` of `layer` over `n` rows (after the last `.out`:
/// the head's).
pub fn mark_layer(c: &mut Counters, layer: usize, n: usize, p: Point, layers: usize) {
    if c.enabled {
        c.counts.layer = if p == Point::Out && layer + 1 == layers {
            MAX_LAYERS
        } else {
            layer
        };
        c.counts.most_rows = c.counts.most_rows.max(n);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `audit.zig:85  test "counters: off counts nothing, on counts calls and rows by layer"`.
    #[test]
    fn counters_off_counts_nothing_on_counts_calls_and_rows_by_layer() {
        let mut c = Counters::default();
        c.reset();
        c.note(Op::Router, 5);
        assert_eq!(c.counts.get(MAX_LAYERS, Op::Router), 0);
        c.enabled = true;
        c.counts.layer = 3;
        c.note(Op::Router, 5);
        c.note(Op::Router, 2);
        assert_eq!(c.counts.get(3, Op::Router), 7);
        assert_eq!(c.counts.calls_of(3, Op::Router), 2);
        mark_layer(&mut c, 49, 7, Point::Out, 50);
        assert_eq!(c.counts.layer, MAX_LAYERS);
        assert_eq!(c.counts.most_rows, 7);
    }
}
