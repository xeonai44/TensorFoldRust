//! Places in gpu_rule's order without sorting a row; rule::better is a strict
//! total order, so they are the full sort's.
//!
//! Port of `zig/src/core/lanes/gpu_select.zig` (70 lines).

use crate::gpu_rule::{better, Cand, CANDIDATES};

/// The `n` best of `logits` * `inv_t` (n at most `CANDIDATES`), sorted: the
/// full sort's first `n`.
///
/// Upstream: `gpu_select.zig:8  pub fn top`.
pub fn top<'a>(
    logits: &[f32],
    inv_t: f32,
    n: usize,
    out: &'a mut [Cand; CANDIDATES],
) -> &'a mut [Cand] {
    assert!(n <= CANDIDATES && n <= logits.len());
    let heap = &mut out[..n];
    if n == 0 {
        return heap;
    }
    for (i, &l) in logits.iter().take(n).enumerate() {
        heap[i] = Cand {
            v: l * inv_t,
            i: i as u32,
        };
    }
    let mut parent = n / 2;
    while parent > 0 {
        parent -= 1;
        sink(heap, parent);
    }
    for (i, &l) in logits.iter().enumerate().skip(n) {
        let c = Cand {
            v: l * inv_t,
            i: i as u32,
        };
        if better(c, heap[0]) {
            heap[0] = c;
            sink(heap, 0);
        }
    }
    heap.sort_by(|a, b| {
        if better(*a, *b) {
            std::cmp::Ordering::Less
        } else if better(*b, *a) {
            std::cmp::Ordering::Greater
        } else {
            std::cmp::Ordering::Equal
        }
    });
    heap
}

/// Restores the heap below `start`: every parent is worse than its children,
/// so the root is the worst one kept.
///
/// Upstream: `gpu_select.zig:31  fn sink`.
fn sink(heap: &mut [Cand], start: usize) {
    let mut at = start;
    while 2 * at + 1 < heap.len() {
        let mut child = 2 * at + 1;
        if child + 1 < heap.len() && better(heap[child], heap[child + 1]) {
            child += 1;
        }
        if !better(heap[at], heap[child]) {
            break;
        }
        heap.swap(at, child);
        at = child;
    }
}

/// The candidate at place `k` (from 0) of the full sort, found by selection;
/// `items` is reordered.
///
/// Upstream: `gpu_select.zig:44  pub fn nth`.
pub fn nth(items: &mut [Cand], k: usize) -> Cand {
    assert!(k < items.len());
    let mut lo: usize = 0;
    let mut hi: usize = items.len();
    let mut budget: usize = 2 * log2_int_ceil(items.len()) + 4; // past it, a sort bounds the worst case
    while hi - lo > 16 && budget > 0 {
        budget -= 1;
        let mid = lo + (hi - lo) / 2;
        let m = median(items, lo, mid, hi - 1);
        items.swap(m, hi - 1);
        let pivot = items[hi - 1];
        let mut store = lo;
        for i in lo..hi - 1 {
            if better(items[i], pivot) {
                items.swap(i, store);
                store += 1;
            }
        }
        items.swap(store, hi - 1);
        if k == store {
            return items[k];
        }
        if k < store {
            hi = store;
        } else {
            lo = store + 1;
        }
    }
    items[lo..hi].sort_by(|a, b| {
        if better(*a, *b) {
            std::cmp::Ordering::Less
        } else if better(*b, *a) {
            std::cmp::Ordering::Greater
        } else {
            std::cmp::Ordering::Equal
        }
    });
    items[k]
}

/// `std.math.log2_int_ceil`: the smallest `b` with `len <= 2^b`.
fn log2_int_ceil(len: usize) -> usize {
    if len <= 1 {
        0
    } else {
        (usize::BITS - (len - 1).leading_zeros()) as usize
    }
}

/// The index of the middle candidate of three.
///
/// Upstream: `gpu_select.zig:64  fn median`.
fn median(items: &[Cand], a: usize, b: usize, c: usize) -> usize {
    let ab = better(items[a], items[b]);
    let bc = better(items[b], items[c]);
    let ac = better(items[a], items[c]);
    if ab == bc {
        return b;
    }
    if ab == ac { c } else { a }
}
