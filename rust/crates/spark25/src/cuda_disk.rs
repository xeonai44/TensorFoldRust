//! Spark2.5's kept states for the disk store: layout, a blank one, what they
//! are read under.
//!
//! Host surface of `zig/src/families/spark25/cuda_disk.zig` (117 lines). The
//! device buffer handles (`buffers`, `blank`, `save`, `drop`) take a CUDA
//! driver and stream upstream and stay out of this host port; `parts`,
//! `whole`, `drafts`, `context` and `facts` are pure host views over the
//! ported `snap`/`config` geometry and are mirrored with both upstream walks
//! (`cuda_disk.zig:74`, `cuda_disk.zig:96`).

use crate::config::{full, WINDOW};
use crate::snap::{self, ModelView};

/// Upstream: `cuda_disk.zig:12  pub const probe_seed`.
pub const PROBE_SEED: u64 = 0x7370;

/// One part of a state: its bytes and, for a full layer, its row stride.
///
/// Upstream: `cuda_disk.zig:69  const Piece`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece {
    pub bytes: u64,
    pub row: u32,
}

/// Host view of a kept state (`snap.Saved`'s fields the disk helpers read).
///
/// Labelled adaptation: upstream's `Saved` owns a `cuda.DeviceBuffer`; the host
/// view records whether a buffer is present as a bool and borrows the blob's
/// page ids.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct State<'a> {
    pub at: u32,
    pub from: u32,
    /// The copied rows in pages the store holds (`TF_KV_SHARE`), else in `buf`.
    pub blob: &'a [u32],
    /// Whether a device buffer owns the copied rows.
    pub buf: bool,
}

impl<'a> State<'a> {
    /// Upstream's `.{ .at = at, .blob = &.{}, .buf = buffer }` shape.
    #[must_use]
    pub fn with_buffer(at: u32) -> State<'static> {
        State {
            at,
            from: 0,
            blob: &[],
            buf: true,
        }
    }
}

/// Every layer, K then V, as `snap.each` lays them: a full one's rows from
/// position 0, a ring's tail the state's own.
///
/// Upstream: `cuda_disk.zig:14  pub fn parts`.
#[must_use]
pub fn parts(m: &ModelView<'_>, at: u32) -> Vec<Piece> {
    let row = snap::row_bytes(m) as u64;
    let mut out = Vec::with_capacity(m.layers * 2);
    for i in 0..m.layers {
        for _ in 0..2 {
            if full(i) {
                out.push(Piece {
                    bytes: u64::from(at) * row,
                    row: u32::try_from(row).expect("row bytes fit u32"),
                });
            } else {
                out.push(Piece {
                    bytes: tail_u64(at) * row,
                    row: 0,
                });
            }
        }
    }
    out
}

fn tail_u64(at: u32) -> u64 {
    snap::tail(at as usize) as u64
}

/// A state in the store's pages is not this image: `TF_KV_SHARE` refuses
/// `--learn-conversations`, so it never comes.
///
/// Upstream: `cuda_disk.zig:30  pub fn whole`.
#[must_use]
pub fn whole(st: &State<'_>) -> bool {
    st.from == 0 && st.blob.is_empty() && st.buf
}

/// Spark2.5's drafts come from the prompt's text: no head's state.
///
/// Upstream: `cuda_disk.zig:34  pub fn drafts`.
#[must_use]
pub fn drafts() -> bool {
    false
}

/// Upstream: `cuda_disk.zig:38  pub fn context`.
#[must_use]
pub fn context(m: &ModelView<'_>) -> usize {
    m.context
}

/// The KV form past what the probe shows: the layers, a row, a ring's keys,
/// pages or whole caches.
///
/// Upstream: `cuda_disk.zig:42  pub fn facts`.
#[must_use]
pub fn facts(m: &ModelView<'_>) -> [u64; 4] {
    [
        m.layers as u64,
        snap::row_bytes(m) as u64,
        WINDOW as u64,
        u64::from(m.paged),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::SPARK4B;
    use crate::snap::{bytes, each};

    fn model<'a>(
        layers: usize,
        context: usize,
        paged: bool,
        kc: &'a [u64],
        vc: &'a [u64],
    ) -> ModelView<'a> {
        ModelView {
            geo: SPARK4B,
            layers,
            context,
            paged,
            kc,
            vc,
            ids: &[],
        }
    }

    /// Mirrors `cuda_disk.zig:74` "Spark2.5 disk: the parts are snap.each's
    /// layers in its order, and a part's bytes are its copies'".
    #[test]
    fn disk_parts_are_snap_each_layers_in_order_and_end_where_a_copy_does() {
        let k = [1u64 << 30, 2 << 30, 3 << 30, 4 << 30];
        let v = [7u64 << 30, 8 << 30, 9 << 30, 10 << 30];
        let m = model(4, 4096, false, &k, &v);
        for at in [1u32, 511, 512, 1500, 4000] {
            let list = parts(&m, at);
            let runs = each(&m, 0, at as usize, 0).expect("runs");
            let ends: Vec<u64> = runs.iter().map(|r| (r.off + r.len) as u64).collect();
            let mut off = 0u64;
            for p in &list {
                off += p.bytes;
                assert!(
                    ends.contains(&off),
                    "a part ends where a copy does (at {at}, off {off})"
                );
            }
            assert_eq!(bytes(&m, at as usize, 0), off);
        }
    }

    /// Mirrors `cuda_disk.zig:96` "Spark2.5 disk: a state in pages stays off
    /// disk; paging or another geometry is another key".
    #[test]
    fn disk_paged_state_stays_off_disk_and_paging_or_geometry_changes_the_key() {
        let k = [0u64; 4];
        let v = [0u64; 4];
        let m = model(4, 4096, false, &k, &v);
        let ids = [0u32];
        let mut st = State {
            at: 8,
            from: 0,
            blob: &ids,
            buf: false,
        };
        assert!(!whole(&st));
        st.blob = &[];
        assert!(!whole(&st)); // no buffer either
        assert_eq!(context(&m), 4096);
        let base = facts(&m);
        let paged = model(4, 4096, true, &k, &v);
        assert_ne!(base, facts(&paged));
        let three = model(3, 4096, false, &k, &v);
        assert_ne!(base, facts(&three));
        assert!(!drafts());
        assert!(whole(&State::with_buffer(16)));
    }
}
