//! Test oracle: the original full-row stable candidate sort, without selection
//! shortcuts.
//!
//! Port of `zig/src/core/lanes/sampling_reference.zig` (22 lines).

use crate::sampling::{self, Candidate, Sampling, SamplingError};

/// Every candidate stably sorted by value then id (the unoptimized oracle).
///
/// Upstream: `sampling_reference.zig:10  pub fn ordered`.
pub fn ordered(values: &[f64], ids: &[u64]) -> Vec<Candidate> {
    let mut order: Vec<Candidate> = values
        .iter()
        .zip(ids)
        .map(|(&value, &id)| Candidate { value, id })
        .collect();
    order.sort_by(crate::sampling_selection::order);
    order
}

/// Only candidate selection changes in the optimized path; both paths use the
/// unchanged ordered draw.
///
/// Upstream: `sampling_reference.zig:18  pub fn choose`.
pub fn choose(
    values: &[f64],
    ids: &[u64],
    position: u64,
    s: Sampling,
) -> Result<u64, SamplingError> {
    let order = ordered(values, ids);
    sampling::choose_ordered(&order, position, s)
}
