//! The server owner ends a paired follower after its lead closes, without
//! exiting from an engine thread.
//!
//! Port of `zig/src/server/peer_stop.zig` (18 lines). Upstream reads
//! `srv.info.benchmark_ranks`, the engine status's `stop` and `lis.inherited`/
//! `lis.parentAlive()`; this host port takes those facts as arguments and a
//! safe [`Listener`] trait, and lets tests supply the sleep so no wall clock
//! enters the walks.

use std::sync::atomic::{AtomicBool, Ordering};

/// What ended the owner's wait: the inherited listener lost its parent, or a
/// paired follower named the engine's stop reason.
///
/// Upstream: `End` (peer_stop.zig:4).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct End {
    pub orphaned: bool,
    pub pair: Option<String>,
}

/// The inherited-listener facts `wait` reads (`peer_stop.zig:11`).
pub trait Listener {
    fn inherited(&self) -> bool;
    fn parent_alive(&self) -> bool;
}

/// The status read's stop reason: only paired servers (`benchmark_ranks > 1`)
/// ask for it; an unpaired server, or one with no rank setting, gets `None`
/// without reading the status.
///
/// Upstream: `reason` (peer_stop.zig:5).
pub fn reason<F: FnOnce() -> Option<String>>(
    benchmark_ranks: Option<u32>,
    read_stop: F,
) -> Option<String> {
    if benchmark_ranks.unwrap_or(1) <= 1 {
        return None;
    }
    read_stop()
}

/// Polls until `stop` is set, the inherited parent is gone, or `reason` names
/// the pair's stop. `sleep` is the caller's 50 ms wait (a no-op in tests).
///
/// Upstream: `wait` (peer_stop.zig:11).
pub fn wait<L: Listener, R: FnMut() -> Option<String>, S: FnMut()>(
    listener: &L,
    stop: &AtomicBool,
    mut reason: R,
    mut sleep: S,
) -> End {
    while !stop.load(Ordering::Acquire) {
        if listener.inherited() && !listener.parent_alive() {
            return End {
                orphaned: true,
                pair: None,
            };
        }
        if let Some(why) = reason() {
            return End {
                orphaned: false,
                pair: Some(why),
            };
        }
        sleep();
    }
    End::default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    struct Probe {
        inherited: bool,
        alive: bool,
    }

    impl Listener for Probe {
        fn inherited(&self) -> bool {
            self.inherited
        }
        fn parent_alive(&self) -> bool {
            self.alive
        }
    }

    /// Mirrors `pair_health_test.zig:179-202`: an unpaired server never asks
    /// the engine for a stop reason, and a paired follower names the failure.
    #[test]
    fn reason_only_reads_a_paired_status() {
        let read = Cell::new(0);
        let none = reason(None, || {
            read.set(read.get() + 1);
            Some("TpPeerDown".to_string())
        });
        assert_eq!(none, None);
        assert_eq!(
            reason(Some(1), || {
                read.set(read.get() + 1);
                Some("TpPeerDown".to_string())
            }),
            None
        );
        assert_eq!(read.get(), 0, "ranks <= 1 must not read the status");
        assert_eq!(
            reason(Some(2), || Some("TpPeerDown".to_string())),
            Some("TpPeerDown".to_string())
        );
        assert_eq!(
            reason(Some(2), || Some("PairLeadClosed".to_string())),
            Some("PairLeadClosed".to_string())
        );
        assert_eq!(reason(Some(2), || None), None);
    }

    /// Mirrors `pair_health_test.zig:179-190`: the owner ends a lost hold rank
    /// on the engine's stop reason, and an ordinary idle owner waits for stop.
    #[test]
    fn wait_returns_the_pair_stop_then_defaults_on_stop() {
        let listener = Probe {
            inherited: false,
            alive: true,
        };
        let stop = AtomicBool::new(false);
        let mut slept = 0;
        let end = wait(
            &listener,
            &stop,
            || Some("TpPeerDown".to_string()),
            || slept += 1,
        );
        assert_eq!(
            end,
            End {
                orphaned: false,
                pair: Some("TpPeerDown".to_string())
            }
        );
        assert_eq!(slept, 0);

        // An ordinary idle owner waits for cancellation (pair_health_test.zig:204-207).
        let mut ticks = 0;
        let end = wait(
            &listener,
            &stop,
            || None,
            || {
                ticks += 1;
                stop.store(true, Ordering::Release);
            },
        );
        assert_eq!(end, End::default());
        assert_eq!(ticks, 1);
    }

    /// Mirrors `pair_health_test.zig:208-219`: a clean follower end is named,
    /// and an inherited listener whose parent is gone is orphaned.
    #[test]
    fn wait_names_lead_closed_and_orphans_an_inherited_listener() {
        let listener = Probe {
            inherited: false,
            alive: true,
        };
        let stop = AtomicBool::new(false);
        let end = wait(
            &listener,
            &stop,
            || Some("PairLeadClosed".to_string()),
            || unreachable!("reason must end the wait"),
        );
        assert_eq!(
            end,
            End {
                orphaned: false,
                pair: Some("PairLeadClosed".to_string())
            }
        );
        let orphaned = Probe {
            inherited: true,
            alive: false,
        };
        let end = wait(
            &orphaned,
            &stop,
            || Some("PairLeadClosed".to_string()),
            || unreachable!("the parent check ends the wait first"),
        );
        assert_eq!(
            end,
            End {
                orphaned: true,
                pair: None
            }
        );
    }

    /// Port-added: a set stop flag ends the loop before any listener or reason
    /// read, matching the loop's acquire check at `peer_stop.zig:12`.
    #[test]
    fn wait_returns_immediately_when_already_stopped() {
        let orphaned = Probe {
            inherited: true,
            alive: false,
        };
        let stop = AtomicBool::new(true);
        let end = wait(
            &orphaned,
            &stop,
            || {
                panic!("stop flag must win");
            },
            || panic!("no sleep after stop"),
        );
        assert_eq!(end, End::default());
    }
}
