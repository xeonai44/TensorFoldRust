//! Only contiguous committed tap positions advance draft caches; the
//! pending token is an input, not a committed tap.
//!
//! Port of `zig/src/families/dflash/session.zig` (98 lines) — the
//! drafter's host session. macOS-gated (the adapters are).

#![cfg(target_os = "macos")]

use crate::dflash::config::Config;
use crate::dflash::execution;
use crate::dflash::operators::{Context, Error, Lattice, Ops, Preparation, View};
use crate::dflash::selector::{self, Options, Tree};
use crate::dflash::weights::Graph;
use tensorfold_safetensors::DType;

/// One committed batch (upstream session.zig:8  Batch).
pub struct Batch<'a> {
    pub values: View,
    pub positions: &'a [u64],
    pub layers: [u32; 8],
    pub target_end: u64,
}

/// The drafter's session (upstream session.zig:9  Session).
pub struct Session {
    pub config: Config,
    pub context: Context,
    pub ready: bool,
}

impl Session {
    pub fn init(c: Config, cache: u64, first: u64) -> Result<Session, Error> {
        c.check().map_err(|_| Error::BadDraftContext)?;
        if cache == 0 {
            return Err(Error::BadDraftContext);
        }
        Ok(Session {
            config: c,
            context: Context {
                cache,
                begin: first,
                end: first,
            },
            ready: false,
        })
    }

    /// The batch's next context (upstream session.zig:18  admit).
    pub fn admit(&self, batch: &Batch<'_>) -> Result<Context, Error> {
        let count = self.config.tap_count as usize;
        if batch.layers[..count] != self.config.taps[..count] || batch.positions.is_empty() {
            return Err(Error::BadCommittedTaps);
        }
        batch.values.check(
            batch.positions.len() as u32,
            self.config.ring_width(),
            DType::BF16,
        )?;
        let end = self
            .context
            .end
            .checked_add(batch.positions.len() as u64)
            .ok_or(Error::BadCommittedTaps)?;
        if end != batch.target_end {
            return Err(Error::BadCommittedTaps);
        }
        for (i, &position) in batch.positions.iter().enumerate() {
            if position != self.context.end + i as u64 || position >= batch.target_end {
                return Err(Error::BadCommittedTaps);
            }
        }
        Ok(Context {
            cache: self.context.cache,
            begin: self
                .context
                .begin
                .max(end.saturating_sub(self.config.span() as u64 - 1)),
            end,
        })
    }

    /// The committed taps into the caches (upstream session.zig:27
    /// absorb).
    pub fn absorb(
        &mut self,
        ops: &mut dyn Ops,
        graph: &Graph,
        preparation: &Preparation,
        batch: &Batch<'_>,
    ) -> Result<(), Error> {
        if self.config != graph.config {
            return Err(Error::BadDraftContext);
        }
        let next = self.admit(batch)?;
        execution::append(
            ops,
            graph,
            preparation,
            self.context,
            batch.values,
            batch.positions,
            next,
        )?;
        self.context = next;
        self.ready = true;
        Ok(())
    }

    /// absorb and tree_block in one drafter frame (upstream session.zig:35
    /// absorbTreeBlock).
    #[allow(clippy::too_many_arguments)]
    pub fn absorb_tree_block(
        &mut self,
        ops: &mut dyn Ops,
        graph: &Graph,
        preparation: &Preparation,
        batch: &Batch<'_>,
        pending: u32,
        block: u32,
        options: &Options<'_>,
    ) -> Result<Tree, Error> {
        if self.config != graph.config || !self.ready {
            return Err(Error::BadDraftContext);
        }
        let next = self.admit(batch)?;
        let lattice = execution::append_block(
            ops,
            graph,
            preparation,
            self.context,
            batch.values,
            batch.positions,
            next,
            pending,
            block,
        )?;
        self.context = next;
        let first = next.end.checked_add(1).ok_or(Error::BadDraftPosition)?;
        selector::propose(graph, &lattice, pending, first, options)
    }

    /// The next draw's position (upstream session.zig:45  firstDraw).
    pub fn first_draw(&self) -> Result<u64, Error> {
        if !self.ready {
            return Err(Error::DraftContextNotReady);
        }
        self.context
            .end
            .checked_add(1)
            .ok_or(Error::BadDraftPosition)
    }

    /// The single draw (upstream session.zig:49  propose).
    pub fn propose(
        &self,
        ops: &mut dyn Ops,
        graph: &Graph,
        preparation: &Preparation,
        pending: u32,
        first_draw: u64,
    ) -> Result<Lattice, Error> {
        if self.config != graph.config || first_draw != self.first_draw()? {
            return Err(Error::BadDraftPosition);
        }
        execution::forward(ops, graph, preparation, self.context, pending)
    }

    /// The block's tree (upstream session.zig:53  treeBlock).
    #[allow(clippy::too_many_arguments)]
    pub fn tree_block(
        &self,
        ops: &mut dyn Ops,
        graph: &Graph,
        preparation: &Preparation,
        pending: u32,
        first_draw: u64,
        block: u32,
        options: &Options<'_>,
    ) -> Result<Tree, Error> {
        if self.config != graph.config || first_draw != self.first_draw()? {
            return Err(Error::BadDraftPosition);
        }
        let lattice =
            execution::forward_block(ops, graph, preparation, self.context, pending, block)?;
        selector::propose(graph, &lattice, pending, first_draw, options)
    }

    /// The full tree (upstream session.zig:61  tree).
    #[allow(clippy::too_many_arguments)]
    pub fn tree(
        &self,
        ops: &mut dyn Ops,
        graph: &Graph,
        preparation: &Preparation,
        pending: u32,
        first_draw: u64,
        options: &Options<'_>,
    ) -> Result<Tree, Error> {
        let lattice = self.propose(ops, graph, preparation, pending, first_draw)?;
        selector::propose(graph, &lattice, pending, first_draw, options)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dflash::config;

    /// Committed tap admission excludes pending and future rows and shifts
    /// the draw once (upstream session.zig's first test).
    #[test]
    fn committed_tap_admission_excludes_pending_and_future_rows() {
        let mut s = Session::init(Config::default(), 1, 10).unwrap();
        let batch = Batch {
            values: View {
                handle: 2,
                rows: 2,
                width: 25600,
                stride: 25600,
                dtype: DType::BF16,
            },
            positions: &[10, 11],
            layers: config::TAP_IDS,
            target_end: 12,
        };
        s.context = s.admit(&batch).unwrap();
        s.ready = true;
        assert_eq!(13, s.first_draw().unwrap());
        let bad = Batch {
            positions: &[12, 14],
            target_end: 14,
            ..batch
        };
        assert_eq!(Err(Error::BadCommittedTaps), s.admit(&bad));
    }

    /// Cropping moves only the context beginning while absolute anchor
    /// stays committed end (upstream session.zig's second test).
    #[test]
    fn cropping_moves_only_the_context_beginning() {
        let c = Config {
            window: 8,
            ..Config::default()
        };
        let s = Session::init(c, 1, 20).unwrap();
        let positions = [20u64, 21, 22, 23, 24, 25, 26, 27];
        let next = s
            .admit(&Batch {
                values: View {
                    handle: 2,
                    rows: 8,
                    width: 25600,
                    stride: 25600,
                    dtype: DType::BF16,
                },
                positions: &positions,
                layers: config::TAP_IDS,
                target_end: 28,
            })
            .unwrap();
        assert_eq!(21, next.begin);
        assert_eq!(28, next.end);
    }

    /// Wrong tap reading or dtype fails before a cache transaction
    /// (upstream session.zig's third test).
    #[test]
    fn wrong_tap_reading_or_dtype_fails_before_a_cache_transaction() {
        let s = Session::init(Config::default(), 1, 0).unwrap();
        let mut b = Batch {
            values: View {
                handle: 2,
                rows: 1,
                width: 25600,
                stride: 25600,
                dtype: DType::BF16,
            },
            positions: &[0],
            layers: config::TAP_IDS,
            target_end: 1,
        };
        b.layers[0] = 4;
        assert_eq!(Err(Error::BadCommittedTaps), s.admit(&b));
        b.layers = config::TAP_IDS;
        b.values.dtype = DType::F32;
        assert_eq!(Err(Error::DraftOperatorShape), s.admit(&b));
    }
}
