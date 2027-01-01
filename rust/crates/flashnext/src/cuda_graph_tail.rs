//! `TF_FLASHNEXT_GRAPH_TAIL=1`: a lone verify's tail copies and greedy row
//! best inside its window graph (opt-in).
//!
//! Port of the host-only `Copy`/`Tail` records and `Tail.values` of
//! `zig/src/families/flashnext/cuda_graph_tail.zig` (`:10`, `:13`, `:27`).
//! The environment switch `on` (`:7`), the stream copies `first` (`:32`) and
//! `last` (`:37`) and the device `copy` (`:44`) need a CUDA stream and stay
//! device-bound gaps.
//!
//! Labelled adaptation: upstream's `head: ?*const mtp.Head` pointer is only
//! read for nullness by `values`, so the host record keeps a `has_head` flag
//! instead of a device pointer.

/// One device copy of `n` bytes (none when `n` is 0).
///
/// Upstream: `cuda_graph_tail.zig:10  pub const Copy`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Copy {
    pub dst: u64,
    pub src: u64,
    pub n: usize,
}

impl ::core::marker::Copy for Copy {}

/// A verify's work around its pass, in its order: `before`, the pass, `after`
/// (its src the pass's rows), the row best.
///
/// Upstream: `cuda_graph_tail.zig:13  pub const Tail`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Tail {
    pub before: Copy,
    pub after: Copy,
    /// Whether the row-best head is present (upstream's `head != null`).
    pub has_head: bool,
    pub scores: u64,
    pub vocab: usize,
    pub rows: usize,
    pub best: u64,
}

impl Tail {
    /// The host values a graph of it holds, for the window key: zero where a
    /// part is absent.
    ///
    /// Upstream: `cuda_graph_tail.zig:27  pub fn values`.
    #[must_use]
    pub fn values(&self) -> [u64; 8] {
        [
            self.before.dst,
            self.before.src,
            self.before.n as u64,
            self.after.dst,
            self.after.n as u64,
            u64::from(self.has_head),
            self.scores,
            self.best,
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda_graph_tail.zig:47  test "graph tail: the key values mark
    /// each absent part as zero and hold every buffer and size"`.
    #[test]
    fn graph_tail_key_values_mark_each_absent_part_as_zero_and_hold_every_buffer_and_size() {
        let none = Tail::default();
        assert_eq!([0u64; 8], none.values());
        let t = Tail {
            before: Copy {
                dst: 10,
                src: 20,
                n: 30,
            },
            after: Copy {
                dst: 40,
                src: 0,
                n: 50,
            },
            scores: 60,
            best: 70,
            ..Tail::default()
        };
        assert_eq!([10, 20, 30, 40, 50, 0, 60, 70], t.values());
    }

    /// Port-added: the head's presence is the sixth word, while the fields
    /// outside the key (`after.src`, `vocab`, `rows`) leave the values alone.
    #[test]
    fn graph_tail_values_pin_head_presence_and_exclude_unhashed_fields() {
        let base = Tail {
            before: Copy {
                dst: 1,
                src: 2,
                n: 3,
            },
            after: Copy {
                dst: 4,
                src: 5,
                n: 6,
            },
            has_head: false,
            scores: 7,
            vocab: 79_591,
            rows: 1,
            best: 8,
        };
        assert_eq!([1, 2, 3, 4, 6, 0, 7, 8], base.values());
        let with_head = Tail {
            has_head: true,
            ..base.clone()
        };
        assert_eq!([1, 2, 3, 4, 6, 1, 7, 8], with_head.values());
        let changed_unhashed = Tail {
            after: Copy {
                src: 99,
                ..base.after
            },
            vocab: 1,
            rows: 2,
            ..base.clone()
        };
        assert_eq!(base.values(), changed_unhashed.values());
    }
}
