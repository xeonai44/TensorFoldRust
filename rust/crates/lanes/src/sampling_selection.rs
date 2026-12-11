//! Host candidate selection preserves the full stable sort's value, id and
//! input-position order.
//!
//! Port of `zig/src/core/lanes/sampling_selection.zig` (72 lines).

use std::cmp::Ordering;

/// One candidate: its float64 logit and token id.
///
/// Upstream: `sampling_selection.zig:5  pub const Candidate`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Candidate {
    pub value: f64,
    pub id: u64,
}

/// Value descending, then the lower id.
///
/// Upstream: `sampling_selection.zig:7  pub fn byValueThenId`.
pub fn by_value_then_id(a: Candidate, b: Candidate) -> bool {
    a.value > b.value || (a.value == b.value && a.id < b.id)
}

/// [`by_value_then_id`] as the stable sort's ordering: a NaN pair compares equal
/// (the sort then keeps the input order), and a signed-zero pair falls through to
/// the id exactly as upstream's `!=` does.
pub fn order(a: &Candidate, b: &Candidate) -> Ordering {
    if a.value != b.value {
        if a.value > b.value {
            Ordering::Less
        } else {
            Ordering::Greater
        }
    } else {
        a.id.cmp(&b.id)
    }
}

/// The best finite candidate; null leaves every nonfinite row to the full sort,
/// including its NaN behavior.
///
/// Upstream: `sampling_selection.zig:12  pub fn greedy`.
pub fn greedy(values: &[f64], ids: &[u64]) -> Option<u64> {
    debug_assert!(!values.is_empty() && values.len() == ids.len());
    let mut best = 0;
    for (i, (&value, &id)) in values.iter().zip(ids).enumerate() {
        if !value.is_finite() {
            return None;
        }
        if by_value_then_id(
            Candidate { value, id },
            Candidate {
                value: values[best],
                id: ids[best],
            },
        ) {
            best = i;
        }
    }
    Some(ids[best])
}

/// The stable order over indices: value descending, id ascending, then the
/// input position.
fn before(values: &[f64], ids: &[u64], a: usize, b: usize) -> bool {
    if values[a] != values[b] {
        return values[a] > values[b];
    }
    if ids[a] != ids[b] {
        return ids[a] < ids[b];
    }
    a < b
}

/// Keep the worst retained index at the root, including stable ties with
/// duplicate ids and signed zero.
fn sink(indices: &mut [usize], values: &[f64], ids: &[u64], start: usize) {
    let mut at = start;
    while at < indices.len() / 2 {
        let mut child = 2 * at + 1;
        let right = child + 1;
        if right < indices.len() && before(values, ids, indices[child], indices[right]) {
            child = right;
        }
        if !before(values, ids, indices[at], indices[child]) {
            break;
        }
        indices.swap(at, child);
        at = child;
    }
}

/// The first `k` candidates of the full stable order, allocating only `k` slots;
/// null asks the caller to use the unchanged nonfinite path.
///
/// Upstream: `sampling_selection.zig:47  pub fn topK`.
pub fn top_k(values: &[f64], ids: &[u64], k: usize) -> Option<Vec<Candidate>> {
    debug_assert!(values.len() == ids.len() && k > 0 && k <= values.len());
    let mut indices: Vec<usize> = Vec::with_capacity(k);
    for (i, &value) in values[..k].iter().enumerate() {
        if !value.is_finite() {
            return None;
        }
        indices.push(i);
    }
    let mut parent = k / 2;
    while parent > 0 {
        parent -= 1;
        sink(&mut indices, values, ids, parent);
    }
    for (i, &value) in values.iter().enumerate().skip(k) {
        if !value.is_finite() {
            return None;
        }
        if before(values, ids, i, indices[0]) {
            indices[0] = i;
            sink(&mut indices, values, ids, 0);
        }
    }
    indices.sort_by(|&a, &b| {
        if before(values, ids, a, b) {
            Ordering::Less
        } else if before(values, ids, b, a) {
            Ordering::Greater
        } else {
            Ordering::Equal
        }
    });
    Some(
        indices
            .into_iter()
            .map(|index| Candidate {
                value: values[index],
                id: ids[index],
            })
            .collect(),
    )
}
