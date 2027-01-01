//! Mirrored host walk from `zig/src/families/deepseek_v41/session_restore_test.zig:25`:
//! "restore identity: wrong same-id RAM key position and missing id agree a
//! miss on both ranks".
//!
//! Labelled adaptations:
//! - Upstream's `sessions.prefix.Index(u64)` is core `session_prefix::Index<u64>`;
//!   `Want.check` is `Index::holds` (returning `error.NotTheEntry` as a
//!   string error through `lockstep::agreed`'s error parameter).
//! - The two ranks run as scoped threads sharing an atomic vote pair exactly
//!   as the upstream `Pair`/`Rank` struct does (`std.atomic.Value(u8)`,
//!   acquire/release, spin cap `1 << 30` -> `Timeout`).
//! - The fixture synthesizes its ids/digests in memory; no fixture file is read.

use std::sync::atomic::{AtomicU8, Ordering};
use std::thread;

use tensorfold_core::session_prefix::{self, Digest, Index};

use crate::lockstep::{self, Agree};

/// Shared vote pair of the two simulated ranks (`session_restore_test.zig:8`).
struct Pair {
    votes: [AtomicU8; 2],
}

/// One rank's all-reduce callback (`Pair.all`, `:17`).
struct Votes<'a> {
    pair: &'a Pair,
    me: usize,
}

impl Agree for Votes<'_> {
    fn all(&mut self, ok: bool) -> Result<bool, Box<dyn std::error::Error>> {
        self.pair.votes[self.me].store(if ok { 1 } else { 2 }, Ordering::Release);
        let mut spins: usize = 0;
        while self.pair.votes[1 - self.me].load(Ordering::Acquire) == 0 {
            spins += 1;
            if spins > 1 << 30 {
                return Err("Timeout".into());
            }
            std::hint::spin_loop();
        }
        Ok(ok && self.pair.votes[1 - self.me].load(Ordering::Acquire) == 1)
    }
}

/// `Want.check` (`sessions/restore.zig:23`): the index must hold `id` at
/// `pos` with `key`.
fn check(index: &Index<u64>, id: u32, pos: u64, key: &Digest) -> Result<(), &'static str> {
    if index.holds(id, pos, key) {
        Ok(())
    } else {
        Err("NotTheEntry")
    }
}

/// One rank's run (`Rank.run`, `session_restore_test.zig:34`): agrees the
/// restore identity check through `lockstep::agreed`.
fn run_rank(
    pair: &Pair,
    me: usize,
    index: &Index<u64>,
    id: u32,
    pos: u64,
    key: Digest,
) -> (bool, bool) {
    let mut votes = Votes { pair, me };
    match lockstep::agreed(
        Some(&mut votes),
        check(index, id, pos, &key),
        "restore identity",
    ) {
        Ok(accepted) => (accepted, true),
        Err(err) => {
            let _ = err;
            (false, false)
        }
    }
}

/// Mirrors `session_restore_test.zig:25 test "restore identity: wrong same-id
/// RAM key position and missing id agree a miss on both ranks"`: scenarios
/// 0/1/2 (wrong key, wrong position, missing id on the follower) agree a miss
/// on both ranks with no errors; scenario 3 (identical entry) agrees true.
#[test]
fn restore_identity_wrong_same_id_ram_key_position_and_missing_id_agree_a_miss_on_both_ranks() {
    let mut indexes = [Index::<u64>::new(4), Index::<u64>::new(4)];
    let ids = [1i32, 2, 3, 4, 5, 6, 7, 8];
    let mut digests = [[0u8; 16]; 2];
    session_prefix::chain(1, &ids, 4, &mut digests);
    let leader = indexes[0].insert(1, &ids, &digests, true, 0).id;
    let follower = indexes[1].insert(1, &ids, &digests, true, 0).id;
    assert_eq!(leader, follower);
    let entry = indexes[0].entry(leader);
    let want_pos = entry.pos;
    let want_key = entry.key;
    for scenario in 0..4 {
        {
            let local = &mut indexes[1].entries[follower as usize];
            local.key = want_key;
            local.pos = want_pos;
            if scenario == 0 {
                local.key[0] ^= 1;
            }
            if scenario == 1 {
                local.pos += 1;
            }
        }
        let pair = Pair {
            votes: [AtomicU8::new(0), AtomicU8::new(0)],
        };
        let id_for = |me: usize| {
            if scenario == 2 && me == 1 {
                follower + 1000
            } else {
                leader
            }
        };
        let (r0, r1) = thread::scope(|scope| {
            let pair_ref = &pair;
            let h0 =
                scope.spawn(|| run_rank(pair_ref, 0, &indexes[0], id_for(0), want_pos, want_key));
            let h1 =
                scope.spawn(|| run_rank(pair_ref, 1, &indexes[1], id_for(1), want_pos, want_key));
            (
                h0.join().expect("rank 0 joined"),
                h1.join().expect("rank 1 joined"),
            )
        });
        for (me, rank) in [r0, r1].into_iter().enumerate() {
            let (accepted, no_err) = rank;
            assert!(no_err, "scenario {scenario} rank {me} errored");
            assert_eq!(
                accepted,
                scenario == 3,
                "scenario {scenario} rank {me} accepted"
            );
        }
    }
}
