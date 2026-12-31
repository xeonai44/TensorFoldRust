//! Living Weights' pocket beside each dense MLP: the host neuron shape and
//! the `TF_Q27_POCKET_DECOUPLE` diagnostic that projects each neuron's output
//! off what every neuron at a later layer reads.
//!
//! Port of the host-portable part of `zig/src/families/qwen3_5/cuda_pocket.zig`
//! (219 lines): `Host` (`:11`), `decouple` (`:145`) and the platform-parse
//! walk `:214` over the registered `TF_Q27_POCKET_OFF` rule. `Rows`, `Pockets`
//! (`init`/`deinit`/`set`/`read`/`uploadScales`/`of`/`rowsBuffer`/`any`/`add`/
//! `loadAll`), `staged` and the ABI failure-injection walks of
//! `cuda_pocket_test.zig` (`:80`, `:115`, `:139`) touch device buffers,
//! kernels, streams and pinned copies and stay device gaps.
//!
//! Labelled adaptations: `Host` owns its three `Vec<f32>` rows; `decouple`
//! takes the hidden size, layers and norms directly (the allocator is
//! Rust's), mutates `down` in place as upstream does, checks the slices it
//! indexes and refuses [`Error::UnexpectedTensor`] instead of trapping, and
//! ignores a trailing zero-norm layer as upstream's `n < 1e-9` does.

use std::fmt;

/// What a taught folder holds a layer: `n` neurons' gate rows, up rows and
/// outputs, fp32 `[n, hidden]` each.
///
/// Upstream: `cuda_pocket.zig:11  pub const Host`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Host {
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub down: Vec<f32>,
    pub n: usize,
}

/// Why the diagnostic refused its input (upstream's inferred error set has
/// only allocation failure; malformed shapes are labelled safe refusals).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// A zero hidden size, a missing norm row or a too-short gate/down/norm
    /// slice.
    UnexpectedTensor,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("UnexpectedTensor")
    }
}

impl std::error::Error for Error {}

/// A diagnostic (`TF_Q27_POCKET_DECOUPLE`): every neuron's output projected
/// off what each neuron at a later layer reads.
///
/// Upstream: `cuda_pocket.zig:145  pub fn decouple`.
///
/// # Errors
/// [`Error::UnexpectedTensor`] for a zero `hidden`, a layer whose
/// gate/down/norm slices are shorter than `n * hidden`/`hidden`, or a live
/// layer with no norm row.
pub fn decouple(hidden: usize, host: &mut [Option<Host>], norms: &[&[f32]]) -> Result<f64, Error> {
    let d = hidden;
    if d == 0 {
        return Err(Error::UnexpectedTensor);
    }
    let mut basis: Vec<f64> = Vec::new(); // orthonormal rows, the read directions of every layer above
    let mut r = vec![0.0_f64; d];
    let mut before: f64 = 0.0;
    let mut removed: f64 = 0.0;
    for l in (0..host.len()).rev() {
        let Some(h) = host[l].as_mut() else {
            continue;
        };
        let need = h.n.checked_mul(d).ok_or(Error::UnexpectedTensor)?;
        if h.gate.len() < need || h.down.len() < need {
            return Err(Error::UnexpectedTensor);
        }
        let rows = basis.len() / d;
        // this layer's outputs off the read directions of the layers above
        for j in 0..h.n {
            let g = &h.gate[j * d..][..d];
            if !g.iter().any(|&x| x != 0.0) {
                continue;
            }
            let row = &mut h.down[j * d..][..d];
            let mut sq: f64 = 0.0;
            for &v in row.iter() {
                sq += f64::from(v) * f64::from(v);
            }
            before += sq;
            for k in 0..rows {
                let b = &basis[k * d..][..d];
                let mut dot: f64 = 0.0;
                for (&v, &x) in row.iter().zip(b) {
                    dot += f64::from(v) * x;
                }
                for (v, &x) in row.iter_mut().zip(b) {
                    *v -= (dot * x) as f32;
                }
            }
            let mut after: f64 = 0.0;
            for &v in row.iter() {
                after += f64::from(v) * f64::from(v);
            }
            removed += sq - after;
        }
        // then this layer's read directions join the basis for the layers below
        for j in 0..h.n {
            let g = &h.gate[j * d..][..d];
            if !g.iter().any(|&x| x != 0.0) {
                continue;
            }
            let norm = norms.get(l).ok_or(Error::UnexpectedTensor)?;
            if norm.len() < d {
                return Err(Error::UnexpectedTensor);
            }
            for ((o, &x), w) in r.iter_mut().zip(g).zip(norm.iter().copied()) {
                *o = f64::from(x) * f64::from(w);
            }
            for k in 0..basis.len() / d {
                let b = &basis[k * d..][..d];
                let mut dot: f64 = 0.0;
                for (&v, &x) in r.iter().zip(b) {
                    dot += v * x;
                }
                for (v, &x) in r.iter_mut().zip(b) {
                    *v -= dot * x;
                }
            }
            let mut n: f64 = 0.0;
            for &v in &r {
                n += v * v;
            }
            let n = n.sqrt();
            if n < 1e-9 {
                continue;
            }
            for v in &mut r {
                *v /= n;
            }
            basis.extend_from_slice(&r);
        }
    }
    Ok(if before > 0.0 { removed / before } else { 0.0 })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layer(n: usize, gate: Vec<f32>, down: Vec<f32>) -> Host {
        Host {
            up: vec![0.0; gate.len()],
            gate,
            down,
            n,
        }
    }

    /// Port-added: the upstream file carries no `decouple` walk (its inline
    /// walk is the platform parse below). One earlier layer output is
    /// projected off a later layer's read direction, removing exactly half
    /// its squared norm, and `down` is updated in place as upstream does.
    #[test]
    fn decouple_projects_outputs_off_later_read_directions_in_place() {
        let d = 2;
        let mut host = vec![
            Some(layer(1, vec![1.0, 0.0], vec![1.0, 0.0])),
            Some(layer(1, vec![1.0, 1.0], vec![0.0, 0.0])),
        ];
        let n0: [f32; 2] = [1.0, 0.0];
        let n1: [f32; 2] = [1.0, 1.0];
        let norms: [&[f32]; 2] = [&n0, &n1];
        let ratio = decouple(d, &mut host, &norms).unwrap();
        assert!((ratio - 0.5).abs() < 1e-12, "{ratio}");
        let down0 = host[0].as_ref().unwrap().down.clone();
        assert!((down0[0] - 0.5).abs() < 1e-6, "{down0:?}");
        assert!((down0[1] + 0.5).abs() < 1e-6, "{down0:?}");
        assert_eq!(host[1].as_ref().unwrap().down, vec![0.0, 0.0]);
    }

    /// Port-added: repeated read directions are orthonormalized once (the
    /// second collapses below the 1e-9 floor), layer order and empty/zero
    /// layers keep the ratio well-defined.
    #[test]
    fn duplicate_read_directions_collapse_and_empty_or_zero_layers_are_safe() {
        let d = 3;
        let mut host = vec![
            Some(layer(1, vec![1.0, 0.0, 0.0], vec![1.0, 0.0, 0.0])),
            Some(layer(1, vec![1.0, 1.0, 0.0], vec![0.0, 0.0, 0.0])),
            Some(layer(1, vec![1.0, 1.0, 0.0], vec![0.0, 0.0, 0.0])),
        ];
        let n = [1.0_f32, 1.0, 0.0];
        let norms: [&[f32]; 3] = [&n, &n, &n];
        let ratio = decouple(d, &mut host, &norms).unwrap();
        assert!((ratio - 0.5).abs() < 1e-12, "{ratio}");
        assert_eq!(decouple(d, &mut [], &[]).unwrap(), 0.0);
        // zero-gate neurons are skipped; zero down rows leave before == 0
        let mut zero = vec![
            Some(layer(1, vec![0.0, 0.0], vec![5.0, 7.0])),
            Some(layer(1, vec![1.0, 0.0], vec![0.0, 0.0])),
        ];
        let z = [1.0_f32, 0.0];
        let zn: [&[f32]; 2] = [&z, &z];
        assert_eq!(decouple(2, &mut zero, &zn).unwrap(), 0.0);
        assert_eq!(
            zero[0].as_ref().unwrap().down,
            vec![5.0, 7.0],
            "a zero gate neuron is untouched"
        );
    }

    /// Port-added: safe refusals replace upstream's indexing traps.
    #[test]
    fn malformed_layers_and_zero_hidden_refuse() {
        let mut host = vec![Some(layer(1, vec![1.0, 0.0], vec![1.0, 0.0]))];
        let n = [1.0_f32, 0.0];
        let norms: [&[f32]; 1] = [&n];
        assert_eq!(decouple(0, &mut host, &norms), Err(Error::UnexpectedTensor));
        assert_eq!(decouple(2, &mut host, &[]), Err(Error::UnexpectedTensor));
        let short: [&[f32]; 1] = [&n[..1]];
        assert_eq!(decouple(2, &mut host, &short), Err(Error::UnexpectedTensor));
        let mut bad = vec![Some(layer(2, vec![1.0, 0.0], vec![1.0, 0.0]))];
        assert_eq!(decouple(2, &mut bad, &norms), Err(Error::UnexpectedTensor));
        // a zero norm direction never joins the basis (n < 1e-9)
        let mut zero_norm = vec![
            Some(layer(1, vec![1.0, 0.0], vec![1.0, 0.0])),
            Some(layer(1, vec![1.0, 1.0], vec![0.0, 0.0])),
        ];
        let z = [0.0_f32, 0.0];
        let zn: [&[f32]; 2] = [&n, &z];
        let ratio = decouple(2, &mut zero_norm, &zn).unwrap();
        assert_eq!(ratio, 0.0);
    }

    /// Mirrors `cuda_pocket.zig:214  test "TF_Q27_POCKET_OFF: the platform
    /// parses unset, valid and malformed text"` over core's ported
    /// `environment_read::parse` (no process environment is touched).
    #[test]
    fn tf_q27_pocket_off_parses_unset_valid_and_malformed_text() {
        use tensorfold_core::environment_read;
        assert_eq!(environment_read::parse("TF_Q27_POCKET_OFF", None), Ok(None));
        assert_eq!(
            environment_read::parse("TF_Q27_POCKET_OFF", Some("all")),
            Ok(Some(0))
        );
        assert_eq!(
            environment_read::parse("TF_Q27_POCKET_OFF", Some("1:2")),
            Ok(Some(0))
        );
        assert!(environment_read::parse("TF_Q27_POCKET_OFF", Some("no\ncontrol")).is_err());
    }
}
