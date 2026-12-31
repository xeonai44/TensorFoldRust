//! Host half of Gemma 4's `TF_GEMMA4_ARGMAX_GRAPH` switch: whether a verify
//! round folds its argmax into the target graph, and how its picks become
//! tokens.
//!
//! Port of the host logic of `zig/src/families/gemma4/cuda_argmax_graph.zig`
//! (`fold` `:50` and `tokens` `:60`) with both inline walks of
//! `cuda_argmax_graph_test.zig` (`:32`, `:46`) mirrored over safe host traits.
//! The environment switch (`on` `:8`), pinned staging (`Lean` `:13`, `take`
//! `:25`, `queued` `:34`), graph setup (`enable` `:41`) and CUDA downloads
//! stay device-bound gaps.

use tensorfold_core::tree_round::Pick;

/// Rows a decode forward takes over every stream's window
/// (`cuda_forward.zig:17  round_rows`), the width of `tokens`' pick buffer.
pub const ROUND_ROWS: usize = 128;

/// A stream lane's sampling flag as `fold` reads it.
///
/// Upstream: the `sampled` field of the backend lane read at
/// `cuda_argmax_graph.zig:53`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lane {
    pub sampled: bool,
}

/// A verify window: the stream it runs on and its grammar masks.
///
/// Upstream: the window fields read at `cuda_argmax_graph.zig:53`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window<'a> {
    pub stream: usize,
    pub masks: &'a [u32],
}

/// What `fold` reads from the forward state.
///
/// Labelled adaptation: Zig's `anytype` `x` (`m.lean`, `lanes.getPtr`) is a
/// safe trait so the host rule can be walked without a CUDA driver.
pub trait Lanes {
    /// `x.m.lean != null`: the switch was read on at startup (`:51`).
    fn lean_enabled(&self) -> bool;
    /// `x.lanes.getPtr(stream)`.
    fn lane(&self, stream: usize) -> Option<Lane>;
}

/// Why [`tokens`] refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error<E> {
    /// A greedy row's pick saw non-finite logits (`:74`).
    NonFiniteLogits,
    /// The host download/synchronize hook failed.
    Host(E),
}

impl<E: std::fmt::Display> std::fmt::Display for Error<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::NonFiniteLogits => f.write_str("NonFiniteLogits"),
            Error::Host(e) => e.fmt(f),
        }
    }
}

impl<E: std::fmt::Debug + std::fmt::Display> std::error::Error for Error<E> {}

/// What [`tokens`] reads from and waits on the forward state.
///
/// Labelled adaptation: Zig's `anytype` `x` (`s.synchronize`, `greedy`,
/// `tok.download`, `picks.download`) is a safe trait; the download hook
/// records the two reads the walks count.
pub trait Reads: Lanes {
    type Error;

    /// `x.s.synchronize()` (`:61`).
    fn synchronize(&mut self) -> Result<(), Self::Error>;
    /// The `greedy` flags from `at` on (`:64`); at least `out.len` entries.
    fn greedy(&self, at: usize) -> &[bool];
    /// `x.tok.download(at * 4, out)` (`:67`).
    fn download_tokens(&mut self, at: usize, out: &mut [u32]) -> Result<(), Self::Error>;
    /// `x.picks.download(at * @sizeOf(Pick), picks[0..out.len])` (`:68`).
    fn download_picks(&mut self, at: usize, out: &mut [Pick]) -> Result<(), Self::Error>;
}

/// Whether a verify round's argmax goes into the target graph: the switch on,
/// every window greedy and unmasked.
///
/// Upstream: `cuda_argmax_graph.zig:50  pub fn fold`.
///
/// Labelled adaptation: Zig's `anytype` windows become [`Window`] slices; the
/// host rule is exact.
#[must_use]
pub fn fold<L: Lanes + ?Sized>(x: &L, windows: &[Window<'_>]) -> bool {
    if !x.lean_enabled() {
        return false;
    }
    for w in windows {
        let Some(l) = x.lane(w.stream) else {
            return false;
        };
        if l.sampled || !w.masks.is_empty() {
            return false;
        }
    }
    true
}

/// Entries `[at, at + out.len())` as tokens after the stream's work; a pick
/// over non-finite logits is an error.
///
/// Upstream: `cuda_argmax_graph.zig:60  pub fn tokens`.
///
/// Labelled adaptation: Zig's `anytype` `x` becomes [`Reads`]; the stack of
/// `round_rows` picks and the read-skipping rule are unchanged.
///
/// # Panics
/// When `out.len()` is past [`ROUND_ROWS`] or `greedy` holds fewer than
/// `out.len()` flags, matching upstream's slice traps.
///
/// # Errors
/// [`Error::NonFiniteLogits`] for a greedy pick with its non-finite marker
/// set, or [`Error::Host`] from a read or the synchronize wait.
pub fn tokens<R: Reads>(x: &mut R, at: usize, out: &mut [u32]) -> Result<(), Error<R::Error>> {
    let n = out.len();
    assert!(n <= ROUND_ROWS, "tokens: out past round_rows");
    x.synchronize().map_err(Error::Host)?;
    let mut picks = [Pick::default(); ROUND_ROWS];
    let mut greedy = [false; ROUND_ROWS];
    let flags = x.greedy(at);
    assert!(flags.len() >= n, "tokens: greedy past its flags");
    greedy[..n].copy_from_slice(&flags[..n]);
    let all_picks = x.lean_enabled() && !greedy[..n].contains(&false);
    // a greedy entry's token is its pick: with the switch, entries that are
    // all picks read no tok
    if !all_picks {
        x.download_tokens(at, out).map_err(Error::Host)?;
    }
    x.download_picks(at, &mut picks[..n]).map_err(Error::Host)?;
    for ((t, p), g) in out.iter_mut().zip(&picks[..n]).zip(&greedy[..n]) {
        if *g {
            if p.nonfinite != 0 {
                return Err(Error::NonFiniteLogits);
            }
            *t = p.token;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What a download touched: the read count and the bytes it serves.
    struct Buf {
        reads: usize,
        bytes: Vec<u8>,
    }

    impl Buf {
        fn new() -> Buf {
            Buf {
                reads: 0,
                bytes: Vec::new(),
            }
        }
    }

    /// The walks' `X`: the switch, lanes, host buffers and greedy flags.
    struct Fake {
        lean: Option<u8>,
        lanes: Vec<Lane>,
        tok: Buf,
        picks: Buf,
        greedy: Vec<bool>,
        synced: usize,
    }

    impl Fake {
        fn new(lean: Option<u8>, lanes: Vec<Lane>, greedy: Vec<bool>) -> Fake {
            Fake {
                lean,
                lanes,
                tok: Buf::new(),
                picks: Buf::new(),
                greedy,
                synced: 0,
            }
        }
    }

    impl Lanes for Fake {
        fn lean_enabled(&self) -> bool {
            self.lean.is_some()
        }

        fn lane(&self, stream: usize) -> Option<Lane> {
            self.lanes.get(stream).copied()
        }
    }

    impl Reads for Fake {
        type Error = ();

        fn synchronize(&mut self) -> Result<(), ()> {
            self.synced += 1;
            Ok(())
        }

        fn greedy(&self, at: usize) -> &[bool] {
            &self.greedy[at..]
        }

        fn download_tokens(&mut self, at: usize, out: &mut [u32]) -> Result<(), ()> {
            self.tok.reads += 1;
            let start = at * 4;
            for (i, slot) in out.iter_mut().enumerate() {
                let b = &self.tok.bytes[start + i * 4..][..4];
                *slot = u32::from_ne_bytes([b[0], b[1], b[2], b[3]]);
            }
            Ok(())
        }

        fn download_picks(&mut self, at: usize, out: &mut [Pick]) -> Result<(), ()> {
            self.picks.reads += 1;
            let start = at * 8;
            for (i, slot) in out.iter_mut().enumerate() {
                let b = &self.picks.bytes[start + i * 8..][..8];
                slot.token = u32::from_ne_bytes([b[0], b[1], b[2], b[3]]);
                slot.nonfinite = u32::from_ne_bytes([b[4], b[5], b[6], b[7]]);
            }
            Ok(())
        }
    }

    fn u32_bytes(values: &[u32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(values.len() * 4);
        for v in values {
            out.extend_from_slice(&v.to_ne_bytes());
        }
        out
    }

    fn pick_bytes(values: &[Pick]) -> Vec<u8> {
        let mut out = Vec::with_capacity(values.len() * 8);
        for p in values {
            out.extend_from_slice(&p.token.to_ne_bytes());
            out.extend_from_slice(&p.nonfinite.to_ne_bytes());
        }
        out
    }

    /// Mirrors `cuda_argmax_graph_test.zig:32  test "argmax graph: a verify
    /// round folds its argmax only with the switch and every window greedy
    /// and unmasked"`.
    #[test]
    fn argmax_graph_a_verify_round_folds_its_argmax_only_with_the_switch_and_every_window_greedy_and_unmasked()
     {
        let lanes = vec![
            Lane { sampled: false },
            Lane { sampled: false },
            Lane { sampled: true },
        ];
        let greedy = [
            Window {
                stream: 0,
                masks: &[],
            },
            Window {
                stream: 1,
                masks: &[],
            },
        ];
        let on = Fake::new(Some(1), lanes, Vec::new());
        assert!(fold(&on, &greedy));
        assert!(!fold(
            &on,
            &[
                Window {
                    stream: 0,
                    masks: &[],
                },
                Window {
                    stream: 2,
                    masks: &[],
                }
            ]
        )); // a sampled window: today's draws
        assert!(!fold(
            &on,
            &[Window {
                stream: 0,
                masks: &[1],
            }]
        )); // a grammar's greedy rows: host picks
        let mut off = on;
        off.lean = None;
        assert!(!fold(&off, &greedy)); // without the switch: today's launches
    }

    /// Mirrors `cuda_argmax_graph_test.zig:46  test "argmax graph: greedy
    /// entries take their picks; only with the switch and every entry a pick
    /// is tok not read"`.
    #[test]
    fn argmax_graph_greedy_entries_take_their_picks_and_only_with_the_switch_and_every_entry_a_pick_is_tok_not_read()
     {
        let picks: Vec<Pick> = (0..4)
            .map(|i| Pick {
                token: 10 + i,
                nonfinite: 0,
            })
            .collect();
        let tok = [90u32, 91, 92, 93];
        let all_greedy = [true, true, true, true];
        let mixed = [true, false, true, true];
        for lean in [None, Some(1u8)] {
            for greedy in [&all_greedy[..], &mixed[..]] {
                let mut x = Fake::new(lean, Vec::new(), greedy.to_vec());
                x.tok.bytes = u32_bytes(&tok);
                x.picks.bytes = pick_bytes(&picks);
                let mut out = [0u32; 4];
                tokens(&mut x, 0, &mut out).unwrap();
                let skipped = lean.is_some() && std::ptr::eq(greedy.as_ptr(), all_greedy.as_ptr());
                assert_eq!(if skipped { 0 } else { 1 }, x.tok.reads);
                assert_eq!(1, x.picks.reads);
                assert_eq!(1, x.synced);
                for ((v, g), i) in out.iter().zip(greedy).zip(0..4u32) {
                    assert_eq!(if *g { 10 + i } else { tok[i as usize] }, *v);
                }
            }
        }
        // a non-finite pick is still an error
        let mut bad_picks = picks;
        bad_picks[2].nonfinite = 1;
        let mut x = Fake::new(Some(1), Vec::new(), all_greedy.to_vec());
        x.tok.bytes = u32_bytes(&tok);
        x.picks.bytes = pick_bytes(&bad_picks);
        let mut out = [0u32; 4];
        assert_eq!(Err(Error::NonFiniteLogits), tokens(&mut x, 0, &mut out));
    }
}
