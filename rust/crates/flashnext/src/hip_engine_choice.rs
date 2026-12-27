//! FlashNext HIP engine graph-shape choice: which rounds run eagerly, replay
//! a captured graph or capture one, and which caches a graph key may name.
//!
//! Host subset of `zig/src/families/flashnext/hip/engine.zig` (`Key`,
//! `Pick`, `Engine.choose`, `keyOf` and the `state_test.zig:318` graph-choice
//! test). The device round body, graph capture/replay launches and engine
//! load stay device gaps.

use crate::hip_snapshot::{HostCaches, Pool};
use tensorfold_hip::graph_cache::{CacheOf, NoExec, State};

/// Upstream: `forward.zig:413  pub const max_segs`.
pub const MAX_SEGS: usize = 64;

/// A round's shape: each stream's cache slot and rows; one graph serves
/// every later round of it (`engine.zig:42  pub const Key`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Key {
    pub count: u32,
    pub slots: [u32; MAX_SEGS],
    pub rows: [u8; MAX_SEGS],
}

impl Default for Key {
    fn default() -> Key {
        Key {
            count: 0,
            slots: [0; MAX_SEGS],
            rows: [0; MAX_SEGS],
        }
    }
}

/// What a round does with its shape's graph (rank 0's choice, which every rank
/// makes too) (`engine.zig:55  pub const Pick`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Pick {
    Eager = 0,
    Replay = 1,
    Capture = 2,
}

/// Why a round shape could not be keyed (`engine.zig:515  fn keyOf`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChoiceError {
    TooManyStreams,
    CachesNotPooled,
    /// Upstream converts rows with `@intCast` to u8; rows past 255 refuse here.
    RowCount,
}

impl std::fmt::Display for ChoiceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            ChoiceError::TooManyStreams => "TooManyStreams",
            ChoiceError::CachesNotPooled => "CachesNotPooled",
            ChoiceError::RowCount => "RowCount",
        })
    }
}

impl std::error::Error for ChoiceError {}

/// The graph cache keyed by a round's shape (`engine.zig:52  pub const Graphs`).
pub type Graphs = CacheOf<Key, (), NoExec>;

/// One stream in a round: its caches and row count. Upstream's
/// `forward.Seg` also carries tokens and position, which `keyOf` does not read.
pub struct Seg<'a> {
    pub caches: &'a HostCaches,
    pub rows: usize,
}

/// The host part of an engine's graph choice: capacity, pool, graphs and the
/// last chosen entry (`engine.zig:57  pub const Engine`'s choice fields).
pub struct EngineChoice {
    pub capacity: usize,
    pub graphed: bool,
    pub pool: Pool,
    pub graphs: Graphs,
    pub chosen: Option<usize>,
}

impl EngineChoice {
    #[must_use]
    pub fn new(capacity: usize) -> EngineChoice {
        EngineChoice {
            capacity,
            graphed: true,
            pool: Pool::new(),
            graphs: CacheOf::new(),
            chosen: None,
        }
    }

    fn key_of(&self, segs: &[Seg<'_>]) -> Result<Key, ChoiceError> {
        if segs.len() > MAX_SEGS {
            return Err(ChoiceError::TooManyStreams);
        }
        let mut k = Key {
            count: segs.len() as u32,
            ..Key::default()
        };
        for (i, g) in segs.iter().enumerate() {
            // a graph names its slot's buffers: caches made elsewhere would
            // have it use another stream's or freed memory
            if g.caches.layout.cap != self.capacity || !self.pool.holds(g.caches) {
                return Err(ChoiceError::CachesNotPooled);
            }
            k.slots[i] = g.caches.id;
            k.rows[i] = u8::try_from(g.rows).map_err(|_| ChoiceError::RowCount)?;
        }
        Ok(k)
    }

    /// Chooses this round's graph action (`engine.zig:419  pub fn choose`).
    ///
    /// # Errors
    /// [`ChoiceError::TooManyStreams`], [`ChoiceError::CachesNotPooled`] or
    /// [`ChoiceError::RowCount`].
    pub fn choose(&mut self, segs: &[Seg<'_>]) -> Result<Pick, ChoiceError> {
        self.chosen = None;
        if !self.graphed {
            return Ok(Pick::Eager);
        }
        let before = self.graphs.entries.len();
        let key = self.key_of(segs)?;
        let entry = self.graphs.find(&key);
        self.chosen = Some(entry);
        // a shape is recorded the second time it is met: a stream's first
        // rounds of each width run eagerly
        if self.graphs.entries.len() > before {
            return Ok(Pick::Eager);
        }
        Ok(match self.graphs.entries[entry].state {
            State::Ready => Pick::Replay,
            State::Seen => Pick::Capture,
            State::Failed => Pick::Eager,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Gate;
    use crate::hip_cache::Layout;
    use crate::hip_model::{Act, Dims};
    use crate::hip_snapshot::{MemCopy, PoolError, SnapshotError};

    const EOS: i64 = 99;
    const RATIO: usize = 4;
    const CAP: usize = 128;
    const KINDS: [bool; 3] = [false, true, false];

    fn dims() -> Dims {
        Dims {
            hidden: 8,
            streams: 2,
            low: 2,
            vocab: 16,
            layers: 3,
            eps: 1e-6,
            heads: 2,
            kv_heads: 2,
            head_dim: 4,
            rotary: 2,
            theta: 10000.0,
            key_heads: 1,
            value_heads: 1,
            key_dim: 2,
            value_dim: 2,
            conv: 3,
            index_heads: 1,
            index_dim: 4,
            index_ratio: RATIO,
            index_top: 2,
            ple_dim: 8,
            ple_taps: 2,
            ngram: 2,
            vocab_rows: 16,
            gate: Gate::Sigmoid,
        }
    }

    fn caches() -> HostCaches {
        HostCaches::new(Layout::of(dims(), &KINDS, CAP, Act::Bf16), EOS)
    }

    struct NoFail;

    impl MemCopy for NoFail {
        fn down(&mut self, dst: &mut [u8], src: &[u8]) -> Result<(), SnapshotError> {
            dst.copy_from_slice(src);
            Ok(())
        }
        fn up(&mut self, dst: &mut [u8], src: &[u8]) -> Result<(), SnapshotError> {
            dst.copy_from_slice(src);
            Ok(())
        }
        fn memset(&mut self, dst: &mut [u8], value: u8) -> Result<(), SnapshotError> {
            dst.fill(value);
            Ok(())
        }
        fn sync(&mut self) -> Result<(), SnapshotError> {
            Ok(())
        }
    }

    /// Mirrors `state_test.zig:318` test "a round's graph is chosen for the
    /// pool's caches only: caches made elsewhere never replay a slot's graph".
    #[test]
    fn graph_choice_requires_pool_caches_and_captures_second_shape() {
        let mut host = NoFail;
        let mut choice = EngineChoice::new(CAP);
        let mut made = 0usize;
        let mut maker = |cap: usize| -> Result<HostCaches, PoolError> {
            made += 1;
            Ok(HostCaches::new(
                Layout::of(dims(), &KINDS, cap, Act::Bf16),
                EOS,
            ))
        };
        let c = choice
            .pool
            .lease(&mut host, 0, EOS, CAP, &mut maker)
            .unwrap();
        let step = [7u32];
        assert_eq!(
            Ok(Pick::Eager),
            choice.choose(&[Seg { caches: &c, rows: step.len() }])
        );
        choice.pool.unlease(c);
        // a run's own caches, slot 0 at the capacity: the slot's graph names
        // the pool's buffers, not these
        let other = caches();
        assert_eq!(
            Err(ChoiceError::CachesNotPooled),
            choice.choose(&[Seg { caches: &other, rows: step.len() }])
        );
        let c = choice
            .pool
            .lease(&mut host, 0, EOS, CAP, &mut maker)
            .unwrap();
        assert_eq!(
            Ok(Pick::Capture),
            choice.choose(&[Seg { caches: &c, rows: step.len() }])
        );
        choice.pool.unlease(c);
        assert_eq!(1, made);
    }

    /// Port-added: ready entries replay, failed entries run eagerly, graphed
    /// false always runs eagerly, too many streams and oversized rows refuse.
    #[test]
    fn graph_choice_states_and_refusals() {
        let mut host = NoFail;
        let mut choice = EngineChoice::new(CAP);
        let mut maker = |cap: usize| -> Result<HostCaches, PoolError> {
            Ok(HostCaches::new(
                Layout::of(dims(), &KINDS, cap, Act::Bf16),
                EOS,
            ))
        };
        let c = choice
            .pool
            .lease(&mut host, 0, EOS, CAP, &mut maker)
            .unwrap();
        assert_eq!(Ok(Pick::Eager), choice.choose(&[Seg { caches: &c, rows: 1 }]));
        let idx = choice.chosen.unwrap();
        choice.graphs.entries[idx].state = State::Ready;
        assert_eq!(Ok(Pick::Replay), choice.choose(&[Seg { caches: &c, rows: 1 }]));
        choice.graphs.entries[idx].state = State::Failed;
        assert_eq!(Ok(Pick::Eager), choice.choose(&[Seg { caches: &c, rows: 1 }]));
        choice.graphed = false;
        assert_eq!(Ok(Pick::Eager), choice.choose(&[Seg { caches: &c, rows: 1 }]));
        choice.graphed = true;
        assert_eq!(
            Err(ChoiceError::RowCount),
            choice.choose(&[Seg { caches: &c, rows: 256 }])
        );
        let too_many: Vec<Seg<'_>> = (0..MAX_SEGS + 1)
            .map(|_| Seg { caches: &c, rows: 1 })
            .collect();
        assert_eq!(
            Err(ChoiceError::TooManyStreams),
            choice.choose(&too_many)
        );
        let mut wrong_cap = EngineChoice::new(CAP / 2);
        assert_eq!(
            Err(ChoiceError::CachesNotPooled),
            wrong_cap.choose(&[Seg { caches: &c, rows: 1 }])
        );
    }
}
