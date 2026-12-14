//! Fit input weights only at admitted layers, then fit the additive outputs
//! with the existing acceptance path.
//!
//! Port of `zig/src/living/pocket_place.zig` (81 lines).

use std::fmt;
use std::time::Instant;

use crate::family::Family;
use crate::pocket::{kind_for, Buffers, FitInput, Key, PocketHost};
use crate::pocket_fit::{fit_layer, Fit, Kind, SlotRows};
use crate::pocket_vacancy;
use crate::{pocket_dump, pocket_quiet};

/// Why placing the fact's neurons failed.
///
/// Upstream: `pocket_place.zig`'s error set.
#[derive(Debug)]
pub enum PlaceError<E> {
    /// No candidate layer has a free neuron.
    PocketFull,
    /// The host's refusal while quieting or uploading.
    Host(E),
}

impl<E: fmt::Display> fmt::Display for PlaceError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PlaceError::PocketFull => f.write_str("pocket full"),
            PlaceError::Host(e) => write!(f, "{e}"),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for PlaceError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            PlaceError::Host(e) => Some(e),
            PlaceError::PocketFull => None,
        }
    }
}

/// A fit's rank: fewer firing rows first, then more fact rows on, then the least.
fn better(f: &[Fit], a: usize, b: usize) -> bool {
    if f[a].fires != f[b].fires {
        return f[a].fires < f[b].fires;
    }
    if f[a].fact_on != f[b].fact_on {
        return f[a].fact_on > f[b].fact_on;
    }
    f[a].fact_least > f[b].fact_least
}

fn occupied(p: &Buffers, slot: usize) -> bool {
    p.taken.iter().any(|x| x.slot == slot)
}

/// Every key's candidate layers fitted, the best taken; then keeps found and
/// earlier neurons refitted.
///
/// Upstream: `pocket_place.zig:25  pub fn all`. The fit fan-out is run in
/// order (each fit is independent, so the results are the same).
///
/// # Errors
/// No free candidate, or the host's refusal.
pub fn all<H: PocketHost>(
    p: &mut Buffers,
    host: &mut H,
    family: &Family,
) -> Result<bool, PlaceError<H::Error>> {
    let d = p.hidden;
    let n = p.slots();
    let m = p.labels.len();
    // startup refuses a malformed path by name; a study dump never fails the
    // lesson itself
    if let Ok(dir) = std::env::var("TF_SLIDE_POCKET_DUMP") {
        if let Err(e) = pocket_dump::write(p, &dir, p.learned_before, d) {
            eprintln!("slide pocket: the read rows were not written: {e}");
        }
    }
    let mut kinds = vec![Kind::Fact; 3 * m];
    for (i, l) in p.labels.iter().enumerate() {
        for k in 0..3 {
            kinds[k * m + i] = kind_for(*l, key_of(k));
        }
    }
    let mut us = vec![0f32; 3 * n * d];
    let mut fits = vec![
        Fit {
            fires: usize::MAX,
            ..Fit::default()
        };
        3 * n
    ];
    let t0 = Instant::now();
    let below = family.neuron.margin;
    for k in 0..3 {
        for (j, l) in p.moe.iter().copied().enumerate() {
            if p.split[k] == 0 || !p.candidate(j, l, key_of(k)) {
                continue;
            }
            fit_layer(
                SlotRows {
                    rows: &p.rows,
                    kinds: &kinds[k * m..][..m],
                    slots: n,
                    j,
                    d,
                    below,
                },
                &mut us[(k * n + j) * d..][..d],
                &mut fits[k * n + j],
            );
        }
    }
    let fitted = (0..3)
        .map(|k| {
            (0..n)
                .filter(|j| p.split[k] > 0 && p.candidate(*j, p.moe[*j], key_of(k)))
                .count()
        })
        .sum::<usize>();
    let t1 = Instant::now();
    for k in 0..3 {
        if p.split[k] == 0 {
            continue;
        }
        let key = key_of(k);
        let mut order: Vec<usize> = Vec::new();
        // a layer whose pocket is full is passed over
        for (j, l) in p.moe.iter().copied().enumerate() {
            if p.candidate(j, l, key) && pocket_vacancy::next(p, j).is_some() {
                order.push(j);
            }
        }
        if order.is_empty() {
            return Err(PlaceError::PocketFull);
        }
        let fits_k = &fits[k * n..][..n];
        order.sort_by(|a, b| {
            if better(fits_k, *a, *b) {
                std::cmp::Ordering::Less
            } else if better(fits_k, *b, *a) {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Equal
            }
        });
        let mut added = 0;
        for j in order {
            if p.locate.enabled && occupied(p, j) {
                continue;
            }
            let f = fits[k * n + j];
            let u = us[(k * n + j) * d..][..d].to_vec();
            p.take(
                j,
                key,
                FitInput {
                    u: &u,
                    f,
                    kinds: &kinds[k * m..][..m],
                    d,
                    family,
                },
            )
            .map_err(|_| PlaceError::PocketFull)?;
            added += 1;
            if added == p.split[k] {
                break;
            }
        }
    }
    p.log_sources(d, m, &kinds);
    p.find_keeps(d, family);
    if p.against.is_empty() {
        pocket_quiet::quiet(p, host, family).map_err(PlaceError::Host)?;
    }
    eprintln!(
        "slide pocket: {fitted} candidate neurons fitted on {m} read rows in {:.1} s; earlier neurons checked in {:.1} s",
        t1.duration_since(t0).as_secs_f32(),
        t1.elapsed().as_secs_f32()
    );
    if p.against.is_empty() {
        p.joint.find(&p.learned, &p.down, p.neurons, d);
    }
    p.values.begin(
        p.taken.len() + p.joint.joint.len(),
        d,
        p.answered.len() + p.joint.joint_answers.len() + p.keeps.len(),
    );
    p.joint.seed(p.taken.len(), &mut p.values.adam, d);
    p.next(crate::pocket::Phase::Values);
    Ok(false)
}

fn key_of(k: usize) -> Key {
    match k {
        0 => Key::Reply,
        1 => Key::Subject,
        _ => Key::Value,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families;
    use crate::lesson_examples::{Example, Owned};
    use crate::pocket::Phase;

    struct Host;

    impl PocketHost for Host {
        type Error = ();

        fn pocket(&mut self, _: u32, _: &[f32], _: &[f32], _: usize) -> Result<(), ()> {
            Ok(())
        }

        fn pocket_swiglu(
            &mut self,
            _: u32,
            _: &[f32],
            _: &[f32],
            _: &[f32],
            _: usize,
        ) -> Result<(), ()> {
            Ok(())
        }
    }

    /// Upstream's place walk needs the engine; this one fits and takes one
    /// neuron.
    #[test]
    fn a_candidate_is_fitted_and_taken() {
        let family = families::NEMOTRON_H;
        let ids = [0u32, 1, 2, 3, 4];
        let ex = Example {
            ids: &ids,
            start: 4,
            decide: 3,
            subject: 2,
            ..Example::default()
        };
        let mut p = Buffers::new(64, 64, 1);
        p.moe.push(0);
        p.used[0] = 0;
        p.layers = 1;
        p.split = [1, 0, 0];
        p.answered.push(Owned::from(&ex));
        p.rows.resize(64, 0);
        for (i, x) in p.rows.iter_mut().enumerate() {
            *x = (((i as f32) * 0.01).sin().to_bits() >> 16) as u16;
        }
        p.labels.push(crate::pocket::Label {
            kind: Kind::Fact,
            key: Some(Key::Reply),
            ex: 0,
            row: 3,
        });
        let mut host = Host;
        assert!(!all(&mut p, &mut host, &family).expect("placed"));
        assert_eq!(p.phase, Phase::Values);
        assert_eq!(p.taken.len(), 1);
        assert_eq!(p.used[0], 1);
    }
}
