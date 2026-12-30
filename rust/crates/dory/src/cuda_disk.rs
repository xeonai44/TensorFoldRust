//! Dory's kept states for the disk store: their layout, and what they are
//! read under.
//!
//! Port of the host portions of `zig/src/families/dory/cuda_disk.zig` (118
//! lines): `probe_seed` `:11`, `parts` `:14`-`:22`, `drafts` `:32`-`:34`,
//! `context` `:36`-`:38`, `facts` `:49`-`:53`, and the two inline walks `:75`
//! and `:103`. Device `buffers`, `blank`, `save` and `drop` stay unported.

use crate::config::Kind;
use crate::cuda_snap::{self, ModelView};

/// The host view of a disk state's buffer presence.
pub use crate::cuda_snap::Saved as State;

/// The probe seed for kept states.
/// Upstream: `cuda_disk.zig:11  pub const probe_seed`.
pub const PROBE_SEED: u64 = 0x646f;

/// One cache part of a kept state: its bytes and, for a full cache, its row.
/// Upstream: `cuda_disk.zig:66  const Piece`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Piece {
    pub bytes: u64,
    pub row: u32,
}

/// Every cache, K then V, as `snap.each` lays them: a full one's rows from
/// position 0, a ring's tail the state's own.
///
/// Upstream: `cuda_disk.zig:14  pub fn parts`.
/// Labelled adaptation: returns the list instead of appending to `out`.
#[must_use]
pub fn parts(m: &ModelView<'_>, at: u32) -> Vec<Piece> {
    let row = m.c.kv_dim() * 2;
    let mut out = Vec::new();
    for &kind in &m.sched.cache_kind[..m.sched.caches] {
        for _ in 0..2 {
            if kind == Kind::Full {
                out.push(Piece {
                    bytes: u64::from(at) * row as u64,
                    row: row as u32,
                });
            } else {
                // `snap.tail` takes a width; the argument order here is the
                // `cuda_snap.zig` (`window`, `at`) order.
                out.push(Piece {
                    bytes: cuda_snap::tail(m.c.window, at as usize) as u64 * row as u64,
                    row: 0,
                });
            }
        }
    }
    out
}

/// Dory's drafts come from the prompt's text: no head's state.
///
/// Upstream: `cuda_disk.zig:32  pub fn drafts`.
#[must_use]
pub fn drafts() -> bool {
    false
}

/// The model's context window.
///
/// Upstream: `cuda_disk.zig:36  pub fn context`.
#[must_use]
pub fn context(m: &ModelView<'_>) -> usize {
    m.context
}

/// The KV form past what the probe shows: loops and the state key, a ring's
/// keys, a row, pages or whole caches.
///
/// Upstream: `cuda_disk.zig:49  pub fn facts`.
#[must_use]
pub fn facts(m: &ModelView<'_>) -> [u64; 5] {
    let key = cuda_snap::key_of(m.c);
    [
        u64::from(key.loops),
        key.mode as u64,
        m.c.window as u64,
        m.c.kv_dim() as u64,
        u64::from(m.paged),
    ]
}

/// Build a host `ModelView` from a pinned config, its schedule and its
/// cache bases; test helper mirroring the `cuda_model.zig` fields upstream's
/// walks assign.
#[cfg(test)]
fn view<'a>(
    c: &'a crate::config::Config,
    sched: &'a crate::schedule::Schedule,
    k: &'a [u64],
    v: &'a [u64],
) -> ModelView<'a> {
    ModelView {
        c,
        sched,
        context: 8192,
        paged: false,
        paging: None,
        ring: crate::cuda_model::ring_size(crate::cuda_model::PROMPT_ROWS, c.window),
        k,
        v,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{self, Config, Why};
    use crate::schedule;

    fn pinned(loops: usize) -> Config {
        let text = config::pinned_text();
        let mut why = Why::default();
        config::parse(&text, &mut why)
            .unwrap()
            .with_loops(loops)
            .unwrap()
    }

    /// Mirrors `cuda_disk.zig:75` test "Dory disk: the parts are snap.each's
    /// caches in its order, and a part's bytes are its copies'".
    #[test]
    fn dory_disk_parts_are_snap_eachs_caches_in_its_order() {
        let c = pinned(2);
        let sched = schedule::build(&c);
        let ks = vec![1u64 << 32; 64];
        let vs = vec![1u64 << 32; 64];
        let m = view(&c, &sched, &ks[..sched.caches], &vs[..sched.caches]);
        for at in [1u32, 1023, 1024, 4000, 8000] {
            let list = parts(&m, at);
            let runs = cuda_snap::each(&m, 0, at as usize, 0);
            let mut ends = Vec::new();
            let mut end = 0usize;
            for r in &runs {
                end += r.len;
                ends.push(end as u64);
            }
            let mut off = 0u64;
            for p in &list {
                off += p.bytes;
                assert!(ends.contains(&off), "part ends where a copy does");
            }
            assert_eq!(cuda_snap::bytes(&m, at as usize), off);
        }
    }

    /// Mirrors `cuda_disk.zig:103` test "Dory disk: another loop count, ring
    /// or paging is another key".
    #[test]
    fn dory_disk_another_loop_count_ring_or_paging_is_another_key() {
        let c = pinned(2);
        let sched = schedule::build(&c);
        let base = facts(&view(&c, &sched, &[], &[]));
        let c4 = pinned(4);
        let sched4 = schedule::build(&c4);
        assert_ne!(base, facts(&view(&c4, &sched4, &[], &[])));
        let mut cwin = pinned(2);
        cwin.window -= 1;
        let schedwin = schedule::build(&cwin);
        assert_ne!(base, facts(&view(&cwin, &schedwin, &[], &[])));
        let c2 = pinned(2);
        let sched2 = schedule::build(&c2);
        let mut paged = view(&c2, &sched2, &[], &[]);
        paged.paged = true;
        assert_ne!(base, facts(&paged));
        assert_eq!(PROBE_SEED, 0x646f);
        assert!(!drafts());
        assert_eq!(8192, context(&paged));
    }
}
