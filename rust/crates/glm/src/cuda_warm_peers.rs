//! Host part of `zig/src/families/glm/cuda_warm_peers.zig` (132 lines): the
//! 4 MiB warm-up size (`:6`), the peer selector (`Peers` `:9`, `of` `:14`) and
//! the timeout line (`timeoutLine` `:82`).
//!
//! The device/runtime half — `warm`/`warmWith` (`:19`/`:24`), the CUDA buffer
//! and stream `Work` (`:29`), `timeoutWith` (`:70`, which captures the NCCL log,
//! aborts the communicator and stops ranks) and `post` (`:99`, NCCL group
//! calls) — remains an unported CUDA/NCCL gap.

use tensorfold_cuda::startup_watch::transport_name;

use crate::cuda_warm_deadline::TIMEOUT_MS;

/// The warm-up payload: 4 MiB per rank.
///
/// Upstream: `cuda_warm_peers.zig:6  pub const bytes = 4 << 20`.
pub const BYTES: usize = 4 << 20;

/// What the exchange uses: every peer's send/receive (split), the neighbours'
/// (ring), or all-gathers alone (gather).
///
/// Upstream: `cuda_warm_peers.zig:9  pub const Peers`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Peers {
    Every,
    Neighbours,
    Gather,
}

impl Peers {
    /// Upstream: `cuda_warm_peers.zig:14  pub fn of`.
    #[must_use]
    pub fn of(split: bool, ring: bool) -> Peers {
        if !split {
            Peers::Gather
        } else if ring {
            Peers::Neighbours
        } else {
            Peers::Every
        }
    }
}

/// The warm-up timeout line: rank, selected peers (for send/recv), the limit
/// and the observed NCCL transport (`how`, upstream's `u3` transport bits),
/// then the abort cause and stop notice.
///
/// Upstream: `cuda_warm_peers.zig:82  pub fn timeoutLine`.
///
/// Labelled adaptations: returns the formatted line as an owned `String`
/// instead of writing to a fallible `std.Io.Writer`; the relay neighbour
/// arithmetic is guarded for `world == 0` (no loop iteration can match, and
/// upstream's `Relay.next` would divide by zero if evaluated).
#[must_use]
pub fn timeout_line(rank: usize, world: usize, peers: Peers, how: u8) -> String {
    let mut line = if peers == Peers::Gather {
        format!("rank {rank}: peer warm-up: 4 MiB all-gather")
    } else {
        let mut s = format!("rank {rank}: peer warm-up: 4 MiB send/recv with rank(s) ");
        let next = if world == 0 { 0 } else { (rank + 1) % world };
        let prev = if world == 0 {
            0
        } else {
            (rank + world - 1) % world
        };
        let mut first = true;
        for peer in 0..world {
            if peer == rank || (peers == Peers::Neighbours && peer != next && peer != prev) {
                continue;
            }
            if !first {
                s.push(',');
            }
            s.push_str(&peer.to_string());
            first = false;
        }
        s
    };
    line.push_str(&format!(
        " not finished after {} s (NCCL transport {}); PeerWarmupTimedOut; stopping every rank",
        TIMEOUT_MS / 1000,
        transport_name(how)
    ));
    line
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_ranks::Settings;

    /// Mirrors `cuda_warm_peers_test.zig:172  test "GLM warm peers: the prefill
    /// selector picks the warm-up, ring its neighbours, gather its all-gather,
    /// split every peer"` at its host half: the settings selector and the
    /// resulting peer list/post count; the fake-NCCL posting itself is the
    /// unported `post` runtime gap.
    #[test]
    fn prefill_selector_picks_the_warm_up_ring_its_neighbours_gather_its_all_gather_and_split_every_peer()
     {
        for mode in [None, Some("split"), Some("gather"), Some("ring")] {
            let get = |name: &str| -> Option<String> {
                if name == "TF_GLM_PREFILL_REDUCE" {
                    mode.map(str::to_string)
                } else {
                    None
                }
            };
            let mut why = String::new();
            let settings = Settings::read(get, &mut why).expect("known prefill mode");
            let want = match mode {
                None | Some("split") => Peers::Every,
                Some("ring") => Peers::Neighbours,
                Some("gather") => Peers::Gather,
                Some(_) => unreachable!(),
            };
            let peers = Peers::of(settings.split, settings.ring);
            assert_eq!(want, peers, "mode {mode:?}");
            // world 4, rank 0: gather is one all-gather; split posts a
            // start/end pair plus send/recv per selected peer (8 / 6 / 1).
            let count = match peers {
                Peers::Every => 2 + 2 * 3,
                Peers::Neighbours => 2 + 2 * 2,
                Peers::Gather => 1,
            };
            assert_eq!(
                match want {
                    Peers::Every => 8,
                    Peers::Neighbours => 6,
                    Peers::Gather => 1,
                },
                count
            );
            let line = timeout_line(0, 4, peers, 0);
            match peers {
                Peers::Gather => {
                    assert!(line.starts_with("rank 0: peer warm-up: 4 MiB all-gather"))
                }
                Peers::Every => assert!(line.contains("rank(s) 1,2,3")),
                Peers::Neighbours => assert!(line.contains("rank(s) 1,3")),
            }
        }
    }

    /// Mirrors `cuda_warm_timeout_test.zig:212  test "GLM warm peers: timeout
    /// names only selected ring peers and observed NCCL transport"`.
    #[test]
    fn timeout_names_only_selected_ring_peers_and_observed_nccl_transport() {
        assert_eq!(
            timeout_line(1, 4, Peers::Neighbours, 5),
            "rank 1: peer warm-up: 4 MiB send/recv with rank(s) 0,2 not finished after 300 s (NCCL transport P2P+NET); PeerWarmupTimedOut; stopping every rank"
        );
        assert!(timeout_line(1, 4, Peers::Every, 0).contains("rank(s) 0,2,3"));
    }

    /// Mirrors the line shape of `cuda_warm_timeout_test.zig:232  test "GLM
    /// warm peers: gather's all-gather that never completes stops every rank,
    /// named as the all-gather"` at its host timeout-line half.
    #[test]
    fn gather_timeout_line_names_the_all_gather_and_unknown_transport() {
        assert_eq!(
            timeout_line(0, 2, Peers::Gather, 0),
            "rank 0: peer warm-up: 4 MiB all-gather not finished after 300 s (NCCL transport unknown); PeerWarmupTimedOut; stopping every rank"
        );
        assert_eq!(BYTES, 4_194_304);
    }

    /// Port-added: the safe guards keep empty/one-rank worlds on the upstream
    /// line shape without a modulo-by-zero trap.
    #[test]
    fn timeout_line_handles_empty_and_single_rank_worlds() {
        assert_eq!(
            timeout_line(0, 1, Peers::Every, 0),
            "rank 0: peer warm-up: 4 MiB send/recv with rank(s)  not finished after 300 s (NCCL transport unknown); PeerWarmupTimedOut; stopping every rank"
        );
        assert!(
            timeout_line(0, 0, Peers::Neighbours, 0)
                .starts_with("rank 0: peer warm-up: 4 MiB send/recv with rank(s)  not finished")
        );
    }
}
