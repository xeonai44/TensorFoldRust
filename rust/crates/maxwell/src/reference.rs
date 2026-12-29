//! Component references for the Maxwell RFC; callers supply selection policy,
//! tensor names and composition order.
//!
//! Port of `zig/src/families/maxwell/reference.zig` (99 lines).

use tensorfold_core::{attention_ref, route_ref};

use crate::Error;

/// Upstream `reference.zig:5  pub fn attention`.
///
/// Selected keys must be strictly ascending, bounded by `position` and the
/// key row count; the float64 attention reference does the rest.
#[allow(clippy::too_many_arguments)] // upstream's own signature
pub fn attention(
    q: &[f64],
    k: &[f64],
    v: &[f64],
    keys: &[usize],
    position: usize,
    scale: f64,
    out: &mut [f64],
    tolerance: &mut [f64],
) -> Result<(), Error> {
    if q.is_empty()
        || out.len() != q.len()
        || tolerance.len() != q.len()
        || k.len() != v.len()
        || k.len() % q.len() != 0
        || keys.is_empty()
        || !scale.is_finite()
        || scale <= 0.0
    {
        return Err(Error::BadMaxwellAttention);
    }
    for (i, &key) in keys.iter().enumerate() {
        if key > position
            || key >= k.len() / q.len()
            || (i != 0 && key <= keys[i - 1])
        {
            return Err(Error::BadMaxwellAttention);
        }
    }
    attention_ref::head(q, k, v, keys, q.len(), scale, out, tolerance);
    Ok(())
}

/// Upstream `reference.zig:14  pub fn route`.
///
/// Ranks the corrected scores (`sigmoid(logit) + bias`, with `logit < 0`
/// evaluated as `exp(logit) * sigmoid(-logit)`), combines the uncorrected
/// sigmoid mass of the picked experts and scales by `scale`.
pub fn route(
    logits: &[f64],
    bias: &[f64],
    scale: f64,
    ids: &mut [usize],
    weights: &mut [f64],
) -> Result<(), Error> {
    if logits.is_empty()
        || logits.len() > 4096
        || bias.len() != logits.len()
        || ids.is_empty()
        || ids.len() > logits.len()
        || weights.len() != ids.len()
        || !scale.is_finite()
        || scale <= 0.0
    {
        return Err(Error::BadMaxwellRoute);
    }
    let mut scores = [0.0f64; 4096];
    let mut mass = [0.0f64; 4096];
    for i in 0..logits.len() {
        let logit = logits[i];
        let correction = bias[i];
        if !logit.is_finite() || !correction.is_finite() {
            return Err(Error::BadMaxwellRoute);
        }
        let y = 1.0 / (1.0 + (-logit.abs()).exp());
        mass[i] = if logit >= 0.0 { y } else { logit.exp() * y };
        scores[i] = mass[i] + correction;
        if !scores[i].is_finite() {
            return Err(Error::BadMaxwellRoute);
        }
    }
    route_ref::topk(&scores[..logits.len()], ids, weights);
    let mut total: f64 = 0.0;
    for &id in ids.iter() {
        total += mass[id];
    }
    if total == 0.0 {
        return Err(Error::EmptyMaxwellRoute);
    }
    for (&id, weight) in ids.iter().zip(weights.iter_mut()) {
        *weight = mass[id] / total * scale;
    }
    Ok(())
}

/// Upstream `reference.zig:34  pub fn merge`.
///
/// Labelled adaptation: safe Rust's borrow rules already make `branch`,
/// `residual`, `post` and `mix` incapable of aliasing `out`; the overlap
/// check on `branch` is kept as upstream's defensive predicate. The
/// coefficients are still copied into local arrays before any output write,
/// preserving upstream's `reference.zig:40` contract. The residual-aliases-out
/// case of upstream's test is available through [`merge_in_place`].
pub fn merge(
    residual: &[f64],
    branch: &[f64],
    post: &[f64],
    mix: &[f64],
    out: &mut [f64],
) -> Result<(), Error> {
    let streams = post.len();
    let wide = streams
        .checked_mul(branch.len())
        .ok_or(Error::BadMaxwellMhc)?;
    let coefficients = streams
        .checked_mul(streams)
        .ok_or(Error::BadMaxwellMhc)?;
    if !(2..=8).contains(&streams)
        || branch.is_empty()
        || residual.len() != wide
        || out.len() != wide
        || mix.len() != coefficients
        || overlaps(branch, out)
    {
        return Err(Error::BadMaxwellMhc);
    }
    let mut gain = [0.0f64; 8];
    let mut weight = [0.0f64; 64];
    gain[..streams].copy_from_slice(post);
    weight[..coefficients].copy_from_slice(mix);
    write_merged(residual, branch, &gain, &weight, streams, out);
    Ok(())
}

/// The residual-aliases-output form of upstream's `merge`
/// (`reference.zig:34`, where `residual` may be `out` itself): each hidden
/// column's input streams are read before that column is written.
pub fn merge_in_place(
    residual_and_out: &mut [f64],
    branch: &[f64],
    post: &[f64],
    mix: &[f64],
) -> Result<(), Error> {
    let streams = post.len();
    let wide = streams
        .checked_mul(branch.len())
        .ok_or(Error::BadMaxwellMhc)?;
    let coefficients = streams
        .checked_mul(streams)
        .ok_or(Error::BadMaxwellMhc)?;
    if !(2..=8).contains(&streams)
        || branch.is_empty()
        || residual_and_out.len() != wide
        || mix.len() != coefficients
    {
        return Err(Error::BadMaxwellMhc);
    }
    let mut gain = [0.0f64; 8];
    let mut weight = [0.0f64; 64];
    gain[..streams].copy_from_slice(post);
    weight[..coefficients].copy_from_slice(mix);
    for (h, &value) in branch.iter().enumerate() {
        let mut input = [0.0f64; 8];
        for (i, slot) in input.iter_mut().enumerate().take(streams) {
            *slot = residual_and_out[i * branch.len() + h];
        }
        for o in 0..streams {
            let mut sum: f64 = 0.0;
            for i in 0..streams {
                sum += weight[i * streams + o] * input[i];
            }
            residual_and_out[o * branch.len() + h] = sum + gain[o] * value;
        }
    }
    Ok(())
}

fn write_merged(
    residual: &[f64],
    branch: &[f64],
    gain: &[f64; 8],
    weight: &[f64; 64],
    streams: usize,
    out: &mut [f64],
) {
    for (h, &value) in branch.iter().enumerate() {
        let mut input = [0.0f64; 8];
        for (i, slot) in input.iter_mut().enumerate().take(streams) {
            *slot = residual[i * branch.len() + h];
        }
        for o in 0..streams {
            let mut sum: f64 = 0.0;
            for i in 0..streams {
                sum += weight[i * streams + o] * input[i];
            }
            out[o * branch.len() + h] = sum + gain[o] * value;
        }
    }
}

/// Upstream `reference.zig:56  fn overlaps` (byte-range intersection).
fn overlaps(a: &[f64], b: &[f64]) -> bool {
    let a0 = a.as_ptr() as usize;
    let b0 = b.as_ptr() as usize;
    a0 < b0 + size_of_val(b) && b0 < a0 + size_of_val(a)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sigmoid_bias_routing_ranks_corrected_scores_and_combines_uncorrected_weights() {
        // upstream families/maxwell/reference.zig:62
        let mut ids = [0usize; 2];
        let mut weights = [0f64; 2];
        route(&[0.0, 2.0, -2.0], &[1.0, 0.0, 2.0], 2.0, &mut ids, &mut weights).unwrap();
        assert_eq!(ids, [2, 0]);
        let sigmoid = 1.0 / (1.0 + (2.0f64).exp());
        assert!((2.0 * sigmoid / (sigmoid + 0.5) - weights[0]).abs() < 1e-15);
        assert!((2.0 - (weights[0] + weights[1])).abs() < 1e-15);
        route(&[0.0, 0.0, 0.0], &[0.0, 0.0, 0.0], 1.0, &mut ids, &mut weights).unwrap();
        assert_eq!(ids, [0, 1]);
    }

    #[test]
    fn selected_attention_excludes_future_keys_and_mhc_preserves_coefficient_orientation() {
        // upstream families/maxwell/reference.zig:74
        let mut out = [0f64; 2];
        let mut tolerance = [0f64; 2];
        attention(
            &[0.0, 0.0],
            &[1.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            &[2.0, 4.0, 6.0, 8.0, 99.0, 99.0],
            &[0, 1],
            1,
            1.0,
            &mut out,
            &mut tolerance,
        )
        .unwrap();
        assert_eq!(out, [4.0, 6.0]);
        assert_eq!(
            attention(
                &[0.0, 0.0],
                &[1.0, 0.0, 0.0, 1.0],
                &[2.0, 4.0, 6.0, 8.0],
                &[1],
                0,
                1.0,
                &mut out,
                &mut tolerance,
            ),
            Err(Error::BadMaxwellAttention)
        );
        let mut merged = [0f64; 4];
        merge(
            &[1.0, 2.0, 10.0, 20.0],
            &[3.0, 4.0],
            &[2.0, 1.0],
            &[1.0, 0.0, 0.5, 0.5],
            &mut merged,
        )
        .unwrap();
        assert_eq!(merged, [12.0, 20.0, 8.0, 14.0]);
        // Labelled adaptation: upstream passes the same `inplace` array as
        // residual and out (`reference.zig:84`); safe Rust cannot alias the
        // two slices, so the residual-and-output form goes through
        // `merge_in_place`.
        let mut inplace = [1.0, 2.0, 10.0, 20.0];
        merge_in_place(
            &mut inplace,
            &[3.0, 4.0],
            &[2.0, 1.0],
            &[1.0, 0.0, 0.5, 0.5],
        )
        .unwrap();
        assert_eq!(inplace, merged);
    }

    #[test]
    fn mhc_merge_copies_coefficients_before_writing_and_refuses_branch_overlap() {
        // upstream families/maxwell/reference.zig:88, adapted for safe Rust:
        // post/mix/out aliasing is statically unrepresentable without unsafe,
        // so the port pins the copy-first contract, the residual-in-place
        // form and the overlap predicate that guards `branch`.
        let want = [12.0, 20.0, 8.0, 14.0];
        let mut shared = [2.0, 1.0, 0.0, 0.0];
        let post = [shared[0], shared[1]];
        let mut out = [0f64; 4];
        merge(
            &[1.0, 2.0, 10.0, 20.0],
            &[3.0, 4.0],
            &post,
            &[1.0, 0.0, 0.5, 0.5],
            &mut out,
        )
        .unwrap();
        assert_eq!(out, want);
        assert_eq!(&shared[..2], &[2.0, 1.0]);
        shared = [1.0, 0.0, 0.5, 0.5];
        let mix = [shared[0], shared[1], shared[2], shared[3]];
        let mut out = [0f64; 4];
        merge(
            &[1.0, 2.0, 10.0, 20.0],
            &[3.0, 4.0],
            &[2.0, 1.0],
            &mix,
            &mut out,
        )
        .unwrap();
        assert_eq!(out, want);
        let shared = [1.0, 0.0, 0.5, 0.5];
        let mut out = [0f64; 4];
        merge(
            &[1.0, 2.0, 10.0, 20.0],
            &[3.0, 4.0],
            &[2.0, 1.0],
            &shared,
            &mut out,
        )
        .unwrap();
        assert_eq!(out, want);

        // branch/out overlap predicate and length validation.
        let shared = [3.0, 4.0, 0.0, 0.0];
        assert!(overlaps(&shared[..2], &shared));
        let branch = [3.0, 4.0];
        let mut out = [0f64; 4];
        assert!(!overlaps(&branch, &out));
        assert_eq!(
            merge(
                &[1.0, 2.0, 10.0, 20.0],
                &[3.0, 4.0],
                &[2.0, 1.0],
                &[1.0, 0.0, 0.5, 0.5],
                &mut out[..3],
            ),
            Err(Error::BadMaxwellMhc)
        );
        assert_eq!(
            merge(&[], &[3.0], &[2.0, 1.0], &[0.0; 4], &mut out),
            Err(Error::BadMaxwellMhc)
        );
        assert_eq!(
            merge(&[1.0; 4], &[3.0, 4.0], &[2.0], &[1.0], &mut out),
            Err(Error::BadMaxwellMhc)
        );
    }

    // port-added: route and attention edge refusals, plus an all-mass-zero
    // route (sigmoid never zero for finite logits; extreme negative flushes).
    #[test]
    fn route_and_attention_refuse_bad_geometry_and_degenerate_mass() {
        let mut ids = [0usize; 2];
        let mut weights = [0f64; 2];
        assert_eq!(
            route(&[], &[], 1.0, &mut ids, &mut weights),
            Err(Error::BadMaxwellRoute)
        );
        assert_eq!(
            route(&[0.0], &[0.0], 0.0, &mut ids, &mut weights),
            Err(Error::BadMaxwellRoute)
        );
        assert_eq!(
            route(&[0.0, 0.0], &[0.0, 0.0], 1.0, &mut ids[..1], &mut weights[..1]),
            Ok(())
        );
        assert_eq!(
            route(
                &[f64::NAN, 0.0],
                &[0.0, 0.0],
                1.0,
                &mut ids,
                &mut weights
            ),
            Err(Error::BadMaxwellRoute)
        );
        assert_eq!(
            route(
                &[0.0, 0.0],
                &[f64::INFINITY, 0.0],
                1.0,
                &mut ids,
                &mut weights
            ),
            Err(Error::BadMaxwellRoute)
        );
        assert_eq!(
            route(
                &[f64::NEG_INFINITY, f64::NEG_INFINITY],
                &[0.0, 0.0],
                1.0,
                &mut ids,
                &mut weights
            ),
            Err(Error::BadMaxwellRoute)
        );
        let mut out = [0f64; 2];
        let mut tol = [0f64; 2];
        assert_eq!(
            attention(&[0.0, 0.0], &[0.0], &[0.0], &[0], 0, 1.0, &mut out, &mut tol),
            Err(Error::BadMaxwellAttention)
        );
        assert_eq!(
            attention(&[], &[], &[], &[0], 0, 1.0, &mut out, &mut tol),
            Err(Error::BadMaxwellAttention)
        );
        assert_eq!(
            attention(
                &[0.0, 0.0],
                &[0.0; 4],
                &[0.0; 4],
                &[1, 1],
                1,
                1.0,
                &mut out,
                &mut tol
            ),
            Err(Error::BadMaxwellAttention)
        );
        assert_eq!(
            attention(
                &[0.0, 0.0],
                &[0.0; 4],
                &[0.0; 4],
                &[0],
                1,
                f64::NAN,
                &mut out,
                &mut tol
            ),
            Err(Error::BadMaxwellAttention)
        );
    }
}
