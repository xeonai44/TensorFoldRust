//! Only contiguous committed tap positions advance draft caches; the pending
//! token is an input, not a committed tap.
//!
//! Port of `zig/src/families/dflash/session.zig` (98 lines). The host state,
//! admission checks and the callback-driven `absorb`/`absorbTreeBlock`/
//! `propose`/`treeBlock`/`tree` walks are ported; the device adapters live
//! behind [`crate::operators::Ops`].

use crate::config::{self, Config, MAX_TAPS};
use crate::execution;
use crate::operators::Ops;
use crate::operators::{self, Context, Mode, Preparation, View};
use crate::selector::{self, Options, Tree};
use crate::weights::Graph;
use tensorfold_core::dflash_checkpoint::DType;

/// Why a session or admission was refused.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Error {
    Config(config::Error),
    Operators(operators::Error),
    Execution(execution::Error),
    Selector(selector::Error),
    BadDraftContext,
    BadCommittedTaps,
    DraftContextNotReady,
    BadDraftPosition,
    Overflow,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Config(e) => e.fmt(f),
            Error::Operators(e) => e.fmt(f),
            Error::Execution(e) => e.fmt(f),
            Error::Selector(e) => e.fmt(f),
            Error::BadDraftContext => f.write_str("BadDraftContext"),
            Error::BadCommittedTaps => f.write_str("BadCommittedTaps"),
            Error::DraftContextNotReady => f.write_str("DraftContextNotReady"),
            Error::BadDraftPosition => f.write_str("BadDraftPosition"),
            Error::Overflow => f.write_str("Overflow"),
        }
    }
}

impl std::error::Error for Error {}

impl From<execution::Error> for Error {
    fn from(e: execution::Error) -> Self {
        match e {
            execution::Error::Operators(o) => Error::Operators(o),
            execution::Error::Config(c) => Error::Config(c),
            execution::Error::BadDraftContext => Error::BadDraftContext,
            execution::Error::BadCommittedTaps => Error::BadCommittedTaps,
            execution::Error::BadRuntimeBlock => Error::Execution(e),
            execution::Error::Overflow => Error::Overflow,
        }
    }
}

impl From<selector::Error> for Error {
    fn from(e: selector::Error) -> Self {
        Error::Selector(e)
    }
}

impl From<config::Error> for Error {
    fn from(e: config::Error) -> Self {
        Error::Config(e)
    }
}

impl From<operators::Error> for Error {
    fn from(e: operators::Error) -> Self {
        Error::Operators(e)
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// One committed tap batch (upstream `session.zig:8  pub const Batch`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Batch<'a> {
    pub values: View,
    pub positions: &'a [u64],
    pub layers: [u32; MAX_TAPS],
    pub target_end: u64,
}

/// A stream's draft session state (upstream `session.zig:9  pub const Session`).
#[derive(Clone, Debug, PartialEq)]
pub struct Session {
    pub config: Config,
    pub context: Context,
    pub ready: bool,
}

impl Session {
    /// A session over `config` with cache handle `cache` starting at `first`
    /// (upstream `session.zig:13  pub fn init`).
    ///
    /// # Errors
    /// A config refusal or [`Error::BadDraftContext`] for a zero cache handle.
    pub fn init(c: Config, cache: u64, first: u64) -> Result<Session> {
        c.check()?;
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

    /// Admit a contiguous committed tap batch, cropping only the context
    /// beginning (upstream `session.zig:18  pub fn admit`).
    ///
    /// # Errors
    /// [`Error::BadCommittedTaps`] for wrong taps, non-contiguous positions
    /// or a mismatched end; [`Error::Operators`] for a bad value view.
    pub fn admit(&self, batch: &Batch<'_>) -> Result<Context> {
        let tap_count = self.config.tap_count as usize;
        if batch.layers[..tap_count] != self.config.tap_ids()[..] || batch.positions.is_empty() {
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
        let reach = u64::from(self.config.span()) - 1;
        let begin = self.context.begin.max(end.saturating_sub(reach));
        Ok(Context {
            cache: self.context.cache,
            begin,
            end,
        })
    }

    /// The first draw position after the committed end
    /// (upstream `session.zig:45  pub fn firstDraw`).
    ///
    /// # Errors
    /// [`Error::DraftContextNotReady`] before any commit; [`Error::Overflow`]
    /// past `u64::MAX`.
    pub fn first_draw(&self) -> Result<u64> {
        if !self.ready {
            return Err(Error::DraftContextNotReady);
        }
        self.context.end.checked_add(1).ok_or(Error::Overflow)
    }

    /// The committed taps into the caches (upstream `session.zig:27
    /// absorb`).
    ///
    /// # Errors
    /// [`Error::BadDraftContext`] for a config mismatch, an admission
    /// refusal or an execution callback refusal.
    pub fn absorb(
        &mut self,
        ops: &mut dyn Ops,
        graph: &Graph<'_>,
        preparation: &Preparation,
        batch: &Batch<'_>,
    ) -> Result<()> {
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

    /// absorb and treeBlock in one drafter frame
    /// (upstream `session.zig:35  absorbTreeBlock`).
    ///
    /// # Errors
    /// [`Error::BadDraftContext`] before a ready matching session; an
    /// admission, execution or selector refusal otherwise.
    #[allow(clippy::too_many_arguments)]
    pub fn absorb_tree_block(
        &mut self,
        ops: &mut dyn Ops,
        graph: &Graph<'_>,
        preparation: &Preparation,
        batch: &Batch<'_>,
        pending: u32,
        block: u32,
        options: Options,
    ) -> Result<Tree> {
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
        let first = next.end.checked_add(1).ok_or(Error::Overflow)?;
        Ok(selector::propose(graph, &lattice, pending, first, options)?)
    }

    /// The single draw (upstream `session.zig:49  propose`).
    ///
    /// # Errors
    /// [`Error::BadDraftPosition`] for a config or draw mismatch; an
    /// execution refusal otherwise.
    pub fn propose(
        &self,
        ops: &mut dyn Ops,
        graph: &Graph<'_>,
        preparation: &Preparation,
        pending: u32,
        first_draw: u64,
    ) -> Result<operators::Lattice> {
        if self.config != graph.config || first_draw != self.first_draw()? {
            return Err(Error::BadDraftPosition);
        }
        Ok(execution::forward(
            ops,
            graph,
            preparation,
            self.context,
            pending,
        )?)
    }

    /// The block's tree (upstream `session.zig:53  treeBlock`).
    ///
    /// # Errors
    /// [`Error::BadDraftPosition`] for a config or draw mismatch; an
    /// execution or selector refusal otherwise.
    #[allow(clippy::too_many_arguments)]
    pub fn tree_block(
        &self,
        ops: &mut dyn Ops,
        graph: &Graph<'_>,
        preparation: &Preparation,
        pending: u32,
        first_draw: u64,
        block: u32,
        options: Options,
    ) -> Result<Tree> {
        if self.config != graph.config || first_draw != self.first_draw()? {
            return Err(Error::BadDraftPosition);
        }
        let lattice =
            execution::forward_block(ops, graph, preparation, self.context, pending, block)?;
        Ok(selector::propose(
            graph, &lattice, pending, first_draw, options,
        )?)
    }

    /// The full tree (upstream `session.zig:61  tree`).
    ///
    /// # Errors
    /// [`Error::BadDraftPosition`] for a config or draw mismatch; an
    /// execution or selector refusal otherwise.
    #[allow(clippy::too_many_arguments)]
    pub fn tree(
        &self,
        ops: &mut dyn Ops,
        graph: &Graph<'_>,
        preparation: &Preparation,
        pending: u32,
        first_draw: u64,
        options: Options,
    ) -> Result<Tree> {
        let lattice = self.propose(ops, graph, preparation, pending, first_draw)?;
        Ok(selector::propose(
            graph, &lattice, pending, first_draw, options,
        )?)
    }

    /// Validate a matching graph and draw mode without running an adapter
    /// (the host half of upstream's `propose` gate).
    ///
    /// # Errors
    /// [`Error::BadDraftPosition`] for a config or draw mismatch;
    /// [`Error::Operators`] for an unqualified preparation.
    pub fn check_propose(
        &self,
        graph: &Graph<'_>,
        preparation: &Preparation,
        first_draw: u64,
    ) -> Result<Mode> {
        if self.config != graph.config || first_draw != self.first_draw()? {
            return Err(Error::BadDraftPosition);
        }
        preparation.check()?;
        Ok(preparation.mode)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::TAP_IDS;

    fn taps(config: &Config) -> [u32; MAX_TAPS] {
        let mut layers = [0u32; MAX_TAPS];
        layers[..config.tap_count as usize].copy_from_slice(config.tap_ids());
        layers
    }

    /// Mirrors `session.zig:70  test "committed tap admission excludes pending and future rows and shifts the draw once"`.
    #[test]
    fn committed_tap_admission_excludes_pending_and_future_rows_and_shifts_the_draw_once() {
        let config = Config::default();
        let mut s = Session::init(config, 1, 10).unwrap();
        let batch = Batch {
            values: View {
                handle: 2,
                rows: 2,
                width: 25600,
                stride: 25600,
                dtype: DType::BF16,
            },
            positions: &[10, 11],
            layers: taps(&config),
            target_end: 12,
        };
        s.context = s.admit(&batch).unwrap();
        s.ready = true;
        assert_eq!(13, s.first_draw().unwrap());
        let mut bad = batch;
        bad.positions = &[12, 14];
        bad.target_end = 14;
        assert_eq!(Err(Error::BadCommittedTaps), s.admit(&bad).map(|_| ()));
        let _ = TAP_IDS;
    }

    /// Mirrors `session.zig:81  test "cropping moves only the context beginning while absolute anchor stays committed end"`.
    #[test]
    fn cropping_moves_only_the_context_beginning_while_absolute_anchor_stays_committed_end() {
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
                layers: taps(&c),
                target_end: 28,
            })
            .unwrap();
        assert_eq!(21, next.begin);
        assert_eq!(28, next.end);
    }

    /// Mirrors `session.zig:90  test "wrong tap reading or dtype fails before a cache transaction"`.
    #[test]
    fn wrong_tap_reading_or_dtype_fails_before_a_cache_transaction() {
        let config = Config::default();
        let s = Session::init(config, 1, 0).unwrap();
        let mut b = Batch {
            values: View {
                handle: 2,
                rows: 1,
                width: 25600,
                stride: 25600,
                dtype: DType::BF16,
            },
            positions: &[0],
            layers: taps(&config),
            target_end: 1,
        };
        b.layers[0] = 4;
        assert_eq!(Err(Error::BadCommittedTaps), s.admit(&b).map(|_| ()));
        b.layers = taps(&config);
        b.values.dtype = DType::F32;
        assert_eq!(
            Err(Error::Operators(operators::Error::DraftOperatorShape)),
            s.admit(&b).map(|_| ())
        );
    }
}
