//! Future token hashes issue bounded file hints synchronously; no detached
//! worker borrows a prompt or shard.
//!
//! Port of `zig/src/families/flashnext/cuda_ple_ahead.zig` (78 lines): the
//! read-ahead planner `warm` (`:4`) over the existing `xpu_ple::Hash`
//! `last_ids`/`locate`, plus its two inline walks (`:21`, `:72`). The
//! process-wide `Ngram` table and its Linux `madvise(WILLNEED)` reader stay
//! unported; [`NgramWarm`] carries the host thread slot the second walk pins.

use tensorfold_core::environment_read;

use crate::xpu_ple::{self, Hash, MAX_HEADS, MAX_N};

/// A table's row format (upstream `cuda_ple.zig:334 Format`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Mlx,
    Nvfp4,
    Fp8,
}

/// Where one shard's read-ahead hint goes (upstream `reader.hint(row)`).
pub trait HintSink {
    fn hint(&self, row: usize);
}

/// The fields `warm` reads from an n-gram table.
pub trait WarmTarget {
    fn warm_ahead(&self) -> bool;
    fn format(&self) -> Format;
    fn hash(&self) -> &Hash;
    fn hint(&self, shard: usize, row: usize);
}

/// The default `warm_ahead` of an n-gram table is off.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WarmAhead {
    pub warm_ahead: bool,
}

/// Future token hashes issue bounded file hints synchronously.
///
/// Upstream: `cuda_ple_ahead.zig:4  pub fn warm`.
pub fn warm<G: WarmTarget + ?Sized>(g: &G, tokens: &[u32], from: usize, to: usize) {
    let hash = g.hash();
    if !g.warm_ahead()
        || !matches!(g.format(), Format::Nvfp4 | Format::Fp8)
        || from >= to
        || to > tokens.len()
        || from < hash.n.saturating_sub(1)
    {
        return;
    }
    let mut history = [0i64; MAX_N];
    let hist_len = hash.n - 1;
    let hist = &mut history[..hist_len];
    for (token, h) in tokens[from - hist.len()..from].iter().zip(hist.iter_mut()) {
        *h = i64::from(*token);
    }
    let mut ids = [0i64; MAX_HEADS];
    for &token in &tokens[from..to] {
        if xpu_ple::last_ids(hash, hist, i64::from(token), &mut ids[..hash.heads]).is_err() {
            return;
        }
        for &id in &ids[..hash.heads] {
            let Ok((shard, local)) = hash.locate(id) else {
                return;
            };
            g.hint(shard, local);
        }
        for i in 0..hist.len().saturating_sub(1) {
            hist[i] = hist[i + 1];
        }
        if let Some(last) = hist.last_mut() {
            *last = i64::from(token);
        }
    }
}

/// `TF_FLASHNEXT_TABLE_WARM=1` asks for the Linux page-cache read-ahead.
///
/// Upstream: `cuda_ple.zig:460  pub fn warm`.
#[must_use]
pub fn table_warm_enabled() -> bool {
    environment_read::read::<bool>("TF_FLASHNEXT_TABLE_WARM", false).unwrap_or(false)
}

/// The table warm-up thread slot of upstream `Ngram.warmer`.
///
/// Labelled gap: the read-ahead body iterates the mapped `Ngram` shard bytes
/// and calls Linux `madvise(MADV_WILLNEED)` (`cuda_ple.zig:463-478`); those
/// mapped shards are not ported, so [`warm`](NgramWarm::warm) records no
/// thread even on Linux when the switch is set. The default/off path
/// (no thread) matches upstream.
#[derive(Default)]
pub struct NgramWarm {
    pub warmer: Option<std::thread::JoinHandle<()>>,
}

impl NgramWarm {
    /// Upstream: `cuda_ple.zig:460  Ngram.warm`.
    pub fn warm(&mut self) {
        if !cfg!(target_os = "linux") || !table_warm_enabled() {
            self.warmer = None;
        }
    }

    /// Upstream: `cuda_ple.zig:471  Ngram.waitWarm`.
    pub fn wait_warm(&mut self) {
        if let Some(t) = self.warmer.take() {
            let _ = t.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    struct Recorder {
        start: i64,
        ids: Rc<RefCell<Vec<i64>>>,
    }

    impl HintSink for Recorder {
        fn hint(&self, row: usize) {
            self.ids.borrow_mut().push(self.start + row as i64);
        }
    }

    struct Table {
        hash: Hash,
        warm_ahead: bool,
        format: Format,
        readers: [Recorder; 2],
    }

    impl WarmTarget for Table {
        fn warm_ahead(&self) -> bool {
            self.warm_ahead
        }

        fn format(&self) -> Format {
            self.format
        }

        fn hash(&self) -> &Hash {
            &self.hash
        }

        fn hint(&self, shard: usize, row: usize) {
            self.readers[shard].hint(row);
        }
    }

    /// Upstream: `cuda_ple_ahead.zig:21  test "PLE read-ahead: future hashes equal a full token history and flags leave no borrowed work"`.
    #[test]
    fn future_hashes_equal_a_full_token_history_and_flags_leave_no_borrowed_work() {
        let hash = Hash::init(xpu_ple::HashArgs {
            vocab: 100,
            ngram: 3,
            per: 2,
            base: 13,
            divisor: 2,
            shards: 2,
            seed: 1234,
            eos: 99,
            ple_dim: 64,
            ple_index: 0,
        })
        .unwrap();
        let ids = Rc::new(RefCell::new(Vec::new()));
        let mut g = Table {
            hash: hash.clone(),
            warm_ahead: false,
            format: Format::Nvfp4,
            readers: [
                Recorder {
                    start: hash.starts[0],
                    ids: ids.clone(),
                },
                Recorder {
                    start: hash.starts[1],
                    ids: ids.clone(),
                },
            ],
        };
        let tokens = [7u32, 3, 9, 22, 4, 7, 9, 3];
        let defaults = WarmAhead::default();
        assert!(!defaults.warm_ahead);
        ids.borrow_mut().clear();
        g.warm_ahead = false;
        warm(&g, &tokens, 4, tokens.len());
        assert_eq!(0, ids.borrow().len());
        g.warm_ahead = true;
        warm(&g, &tokens, 4, tokens.len());
        let mut hist = [99i64, 99];
        let mut want_ids = [0i64; MAX_HEADS];
        let mut at = 0usize;
        for (i, &token) in tokens.iter().enumerate() {
            xpu_ple::last_ids(&hash, &hist, i64::from(token), &mut want_ids[..hash.heads]).unwrap();
            if i >= 4 {
                assert_eq!(&want_ids[..hash.heads], &ids.borrow()[at..at + hash.heads]);
                at += hash.heads;
            }
            hist = [hist[1], i64::from(token)];
        }
        assert_eq!(at, ids.borrow().len());
        let before = ids.borrow().len();
        g.warm_ahead = false;
        warm(&g, &tokens, 4, tokens.len());
        g.warm_ahead = true;
        g.format = Format::Mlx;
        warm(&g, &tokens, 4, tokens.len());
        g.format = Format::Nvfp4;
        warm(&g, &tokens, 1, tokens.len());
        warm(&g, &tokens, 4, tokens.len() + 1);
        warm(&g, &tokens, tokens.len(), tokens.len());
        assert_eq!(before, ids.borrow().len());
        let nvfp4 = ids.borrow()[..before].to_vec();
        ids.borrow_mut().clear();
        g.format = Format::Fp8;
        warm(&g, &tokens, 4, tokens.len());
        assert_eq!(nvfp4, ids.borrow()[..]);
    }

    /// Upstream: `cuda_ple_ahead.zig:72  test "PLE table warm-up: no read-ahead thread unless TF_FLASHNEXT_TABLE_WARM=1"`.
    #[test]
    fn table_warm_up_has_no_read_ahead_thread_unless_enabled() {
        if table_warm_enabled() {
            return;
        }
        let mut g = NgramWarm::default();
        g.warm();
        assert!(g.warmer.is_none());
    }
}
