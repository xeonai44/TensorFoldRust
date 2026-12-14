//! Earlier facts' neurons that fire on the open fact's questions, fitted
//! again to stay silent there.
//!
//! Port of `zig/src/living/pocket_quiet.zig` (303 lines): the owner walk and
//! its first upstream test.

use crate::family::Family;
use crate::pocket::{Buffers, Key, PocketHost};
use crate::pocket_fit::{self, FitSettings, Kind, dot_bf16, fit};

/// An earlier neuron refitted must still reach this on every one of its own
/// fact's rows.
///
/// Upstream: `pocket_quiet.zig:10  pub const kept_least`.
pub const KEPT_LEAST: f32 = 0.5;

/// A refit is due where an earlier neuron fires above this on a new fact's
/// rows, and holds rows above it.
///
/// Upstream: `pocket_quiet.zig:11  pub const refit_above`.
pub const REFIT_ABOVE: f32 = 0.5;

/// Earlier neurons firing on this fact's rows refitted silent there and
/// nowhere else; same-subject ones stay.
///
/// Upstream: `pocket_quiet.zig:14  pub fn quiet`.
///
/// # Errors
/// The host's refusal while uploading a refitted neuron.
pub fn quiet<H: PocketHost>(
    p: &mut Buffers,
    host: &mut H,
    family: &Family,
) -> Result<(), H::Error> {
    let d = p.hidden;
    let n = p.moe.len();
    // read examples below this are this fact's
    let own = p.answered.len() + p.prompts.len() + p.held.len();
    for i in 0..p.learned_before {
        let e = p.learned[i];
        if e.key == Key::Subject && p.subjects.contains(&e.subject) {
            continue;
        }
        let mut u = p.up_at(e.slot, e.neuron).to_vec();
        let mut most: f32 = f32::NEG_INFINITY;
        for (idx, l) in p.labels.iter().enumerate() {
            if l.kind == Kind::Fact || l.kind == Kind::Held {
                most = most.max(dot_bf16(&u, &p.rows[(idx * n + e.slot) * d..][..d]));
            }
        }
        // weak there: left exactly as it is, this fact's outputs fitted with it
        if most <= REFIT_ABOVE {
            continue;
        }
        p.refits.push(crate::pocket::Refit {
            slot: e.slot,
            neuron: e.neuron,
        });
        p.refit_up.extend_from_slice(&u);
        if family.neuron.inputs() == 2 {
            let g = p.gate_at(e.slot, e.neuron).to_vec();
            p.refit_gate.extend_from_slice(&g);
        }
        let (f, fixed) = {
            let mut xs: Vec<&[u16]> = Vec::new();
            let mut kinds: Vec<Kind> = Vec::new();
            for r in 0..e.count {
                xs.push(&p.pos[(e.start + r) * d..][..d]);
                kinds.push(Kind::Fact);
            }
            // rows it fires on above REFIT_ABOVE stay fixed: other prompts',
            // and conversations' (a chain's own Q and A)
            let mut live = vec![false; p.labels.len()];
            let mut fixed = e.count;
            for (idx, l) in p.labels.iter().enumerate() {
                let x = &p.rows[(idx * n + e.slot) * d..][..d];
                let on = (l.ex as usize >= own
                    || (l.row as usize)
                        < p.pick_read(l.ex as usize)
                            .expect("a read example")
                            .ex
                            .context as usize)
                    && dot_bf16(&u, x) > REFIT_ABOVE;
                live[idx] = on;
                if on {
                    xs.push(x);
                    // held as it reads, judged by no threshold
                    kinds.push(Kind::None);
                    fixed += 1;
                }
            }
            for (idx, l) in p.labels.iter().enumerate() {
                if live[idx] {
                    continue;
                }
                xs.push(&p.rows[(idx * n + e.slot) * d..][..d]);
                kinds.push(match l.kind {
                    // this fact's questions are another fact's to it
                    Kind::Fact | Kind::Held => Kind::Steady,
                    Kind::None => Kind::Other,
                    k => k,
                });
            }
            let f = fit(
                &xs,
                &kinds,
                d,
                &mut u,
                FitSettings {
                    warm: true,
                    steps: pocket_fit::FIT_STEPS / 2,
                    fixed,
                    below: family.neuron.margin,
                },
            );
            (f, fixed)
        };
        if f.fact_least < KEPT_LEAST || f.steady_most.max(f.other_most) > 0.0 {
            // a refit that forgets its fact or spreads is undone; this fact's
            // outputs are fitted with it firing
            p.refits.pop();
            p.refit_up.truncate(p.refit_up.len() - d);
            if family.neuron.inputs() == 2 {
                p.refit_gate.truncate(p.refit_gate.len() - d);
            }
            eprintln!(
                "slide pocket: layer {}, neuron {}, an earlier fact's, fires on this fact's questions (up to {most:.2}); fitted again its own would read at least {:.2} and other rows at most {:.2}, so it stays as it was",
                p.moe[e.slot],
                e.neuron,
                f.fact_least,
                f.steady_most.max(f.other_most)
            );
            continue;
        }
        p.up_at_mut(e.slot, e.neuron).copy_from_slice(&u);
        p.gate_from(e.slot, e.neuron, family);
        let layer = p.moe[e.slot] as u32;
        p.upload(
            host,
            layer,
            e.slot,
            family.neuron.inputs() == 2,
            family.neuron.sharp,
        )?;
        eprintln!(
            "slide pocket: layer {}, neuron {}, an earlier fact's, fired on this fact's questions (up to {most:.2}); fitted again: there and elsewhere at most {:.2}, its own questions' least {:.2} ({fixed} rows held as they read, {} of them read now)",
            p.moe[e.slot],
            e.neuron,
            f.steady_most.max(f.other_most),
            f.fact_least,
            fixed as i64 - e.count as i64
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families;
    use crate::pocket::Learned;

    /// A deterministic stand-in for Zig's seeded PRNG: a uniform generator
    /// and a Box-Muller normal.
    struct Rng(u64);

    impl Rng {
        fn float(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32) / (1u64 << 24) as f32
        }

        fn normal(&mut self) -> f32 {
            let u1 = self.float().max(f32::MIN_POSITIVE);
            let u2 = self.float();
            (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
        }
    }

    type Row = Vec<u16>;

    fn row_of(r: &mut Rng, cm: &[f32], lean: Option<&[f32]>, extra: Option<&[f32]>) -> Row {
        let mut out = vec![0u16; cm.len()];
        for (x, k) in out.iter_mut().zip(0..) {
            let mut v = cm[k] + r.normal() * 0.5;
            if let Some(dir) = lean {
                v += 1.5 * dir[k];
            }
            if let Some(e) = extra {
                v += e[k];
            }
            *x = (v.to_bits() >> 16) as u16;
        }
        out
    }

    struct NoHost;

    impl PocketHost for NoHost {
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

    /// Upstream: `pocket_quiet.zig:108  test "an earlier fact's neuron fitted
    /// quiet on a new fact's rows and its weak firings reads as before on its
    /// own rows as read now"`.
    #[test]
    fn an_earlier_neuron_is_quieted_on_a_new_facts_rows() {
        let d = 64;
        let mut rng = Rng(13);
        let n_old = 12;
        let n_new = 12;
        let n_rest = 160;
        let mut common = vec![0f32; d];
        let mut old_dir = vec![0f32; d];
        let mut new_dir = vec![0f32; d];
        let mut push = vec![0f32; d];
        for k in 0..d {
            common[k] = 1.0 + rng.normal() * 0.1;
            old_dir[k] = rng.normal();
            push[k] = rng.normal() * 1.2;
        }
        for k in 0..d {
            new_dir[k] = 0.8 * old_dir[k] + 0.6 * rng.normal();
        }
        let mut stored: Vec<Row> = Vec::new();
        let mut live: Vec<Row> = Vec::new();
        for _ in 0..n_old {
            stored.push(row_of(&mut rng, &common, Some(&old_dir), None));
            live.push(row_of(&mut rng, &common, Some(&old_dir), Some(&push)));
        }
        let mut p = Buffers::new(d, families::NEMOTRON_H.neurons, 1);
        p.mode = crate::pocket::Mode::Reply;
        p.moe.push(3);
        p.used[0] = 1;
        // the earlier fact's neuron, fitted on its stored rows against the rest
        let mut rest: Vec<Row> = Vec::new();
        for _ in 0..n_rest {
            rest.push(row_of(&mut rng, &common, None, None));
        }
        for x in &stored {
            p.pos.extend_from_slice(x);
        }
        {
            let mut xs: Vec<&[u16]> = stored.iter().map(|x| x.as_slice()).collect();
            let mut kinds: Vec<Kind> = vec![Kind::Fact; stored.len()];
            for x in &rest {
                xs.push(x);
                kinds.push(Kind::Other);
            }
            let _ = fit(
                &xs,
                &kinds,
                d,
                p.up_at_mut(0, 0),
                FitSettings {
                    below: pocket_fit::MARGIN,
                    ..FitSettings::default()
                },
            );
        }
        p.learned.push(Learned {
            slot: 0,
            neuron: 0,
            key: Key::Reply,
            start: 0,
            count: n_old,
            subject: 0,
            lesson: 0,
        });
        p.learned_before = 1;
        // the new fact's read: its own questions, then other prompts, the
        // earlier fact's questions among them
        let mut news: Vec<Row> = Vec::new();
        for _ in 0..n_new {
            news.push(row_of(&mut rng, &common, Some(&new_dir), None));
        }
        let ids = [1u32, 2, 3];
        let ex = crate::lesson_examples::Example {
            ids: &ids,
            start: 2,
            decide: 1,
            ..crate::lesson_examples::Example::default()
        };
        for _ in 0..n_new {
            p.answered.push(crate::lesson_examples::Owned::from(&ex));
        }
        for (i, x) in news.iter().enumerate() {
            p.rows.extend_from_slice(x);
            p.labels.push(crate::pocket::Label {
                kind: Kind::Fact,
                key: Some(Key::Reply),
                ex: i as u32,
                row: 1,
            });
        }
        for (i, x) in live.iter().enumerate() {
            p.rows.extend_from_slice(x);
            p.labels.push(crate::pocket::Label {
                kind: Kind::Steady,
                key: Some(Key::Reply),
                ex: (n_new + i) as u32,
                row: 1,
            });
        }
        for (i, x) in rest[..n_rest / 2].iter().enumerate() {
            p.rows.extend_from_slice(x);
            p.labels.push(crate::pocket::Label {
                kind: Kind::Steady,
                key: Some(Key::Reply),
                ex: (n_new + n_old + i) as u32,
                row: 1,
            });
        }
        // other prompts leaning the earlier fact's way, far less than its
        // own, so it fires weakly on some
        let n_lean = 20;
        let mut leaning: Vec<Row> = Vec::new();
        for j in 0..n_lean {
            let mut w = vec![0f32; d];
            for k in 0..d {
                w[k] = (0.2 + 0.02 * j as f32) * old_dir[k];
            }
            let x = row_of(&mut rng, &common, None, Some(&w));
            p.rows.extend_from_slice(&x);
            p.labels.push(crate::pocket::Label {
                kind: Kind::Steady,
                key: Some(Key::Reply),
                ex: (n_new + n_old + n_rest / 2 + j) as u32,
                row: 1,
            });
            leaning.push(x);
        }
        let u = p.up_at(0, 0).to_vec();
        let mut most: f32 = -1.0;
        for x in &news {
            most = most.max(dot_bf16(&u, x));
        }
        assert!(most > REFIT_ABOVE);
        for x in &live {
            assert!(dot_bf16(&u, x) > REFIT_ABOVE);
        }
        let mut weak = 0;
        for x in &leaning {
            let v = dot_bf16(&u, x);
            weak += (v > 0.0 && v <= REFIT_ABOVE) as usize;
        }
        assert!(weak >= 3);
        let before = u.clone();
        let mut host = NoHost;
        quiet(&mut p, &mut host, &families::NEMOTRON_H).expect("quieted");
        assert_eq!(p.refits.len(), 1);
        let u = p.up_at(0, 0).to_vec();
        for x in &news {
            assert!(dot_bf16(&u, x) <= 0.0);
        }
        let mut moved = 0;
        for x in &live {
            moved += ((dot_bf16(&before, x) - dot_bf16(&u, x)).abs() > 1e-3) as usize;
        }
        assert_eq!(moved, 0);
        for x in &stored {
            assert!((dot_bf16(&before, x) - dot_bf16(&u, x)).abs() < 1e-3);
        }
        for x in &leaning {
            let was = dot_bf16(&before, x);
            if was > REFIT_ABOVE {
                assert!((was - dot_bf16(&u, x)).abs() < 1e-3);
            } else {
                assert!(dot_bf16(&u, x) <= 0.0);
            }
        }
    }
    /// Upstream: `pocket_quiet.zig:240  test "an earlier fact's neuron fitted
    /// quiet on a new fact's rows keeps the conversation rows it fires on as
    /// they read"`.
    #[test]
    fn the_conversation_rows_it_fires_on_are_kept() {
        let d = 64;
        let mut rng = Rng(7);
        let mut common = vec![0f32; d];
        let mut old_dir = vec![0f32; d];
        let mut new_dir = vec![0f32; d];
        for k in 0..d {
            common[k] = 1.0 + rng.normal() * 0.1;
            old_dir[k] = rng.normal();
        }
        for k in 0..d {
            new_dir[k] = 0.8 * old_dir[k] + 0.6 * rng.normal();
        }
        let mut p = Buffers::new(d, families::NEMOTRON_H.neurons, 1);
        p.mode = crate::pocket::Mode::Reply;
        p.moe.push(3);
        p.used[0] = 1;
        let stored: Vec<Row> = (0..12)
            .map(|_| row_of(&mut rng, &common, Some(&old_dir), None))
            .collect();
        let rest: Vec<Row> = (0..160)
            .map(|_| row_of(&mut rng, &common, None, None))
            .collect();
        for x in &stored {
            p.pos.extend_from_slice(x);
        }
        {
            let mut xs: Vec<&[u16]> = stored.iter().map(|x| x.as_slice()).collect();
            let mut kinds: Vec<Kind> = vec![Kind::Fact; stored.len()];
            for x in &rest {
                xs.push(x);
                kinds.push(Kind::Other);
            }
            let _ = fit(
                &xs,
                &kinds,
                d,
                p.up_at_mut(0, 0),
                FitSettings {
                    below: pocket_fit::MARGIN,
                    ..FitSettings::default()
                },
            );
        }
        p.learned.push(Learned {
            slot: 0,
            neuron: 0,
            key: Key::Reply,
            start: 0,
            count: stored.len(),
            subject: 0,
            lesson: 0,
        });
        p.learned_before = 1;
        let news: Vec<Row> = (0..12)
            .map(|_| row_of(&mut rng, &common, Some(&new_dir), None))
            .collect();
        let chain: Vec<Row> = (0..12)
            .map(|_| row_of(&mut rng, &common, Some(&old_dir), None))
            .collect();
        let cold_ids = [1u32, 2, 3];
        let cold = crate::lesson_examples::Example {
            ids: &cold_ids,
            start: 2,
            decide: 1,
            ..crate::lesson_examples::Example::default()
        };
        let after_ids = [1u32, 2, 3, 4, 5, 6];
        let after = crate::lesson_examples::Example {
            ids: &after_ids,
            start: 5,
            decide: 4,
            context: 3,
            ..crate::lesson_examples::Example::default()
        };
        for _ in 0..12 {
            p.answered.push(crate::lesson_examples::Owned::from(&cold));
            p.prompts.push(crate::lesson_examples::Owned::from(&after));
        }
        for (i, x) in news.iter().enumerate() {
            p.rows.extend_from_slice(x);
            p.labels.push(crate::pocket::Label {
                kind: Kind::Fact,
                key: Some(Key::Reply),
                ex: i as u32,
                row: 1,
            });
        }
        for (i, x) in chain.iter().enumerate() {
            p.rows.extend_from_slice(x);
            p.labels.push(crate::pocket::Label {
                kind: Kind::Other,
                key: None,
                ex: (news.len() + i) as u32,
                row: 1,
            });
        }
        for (i, x) in rest[..80].iter().enumerate() {
            p.rows.extend_from_slice(x);
            p.labels.push(crate::pocket::Label {
                kind: Kind::Other,
                key: None,
                ex: (i % news.len()) as u32,
                row: 2,
            });
        }
        let before = p.up_at(0, 0).to_vec();
        let mut most: f32 = -1.0;
        for x in &news {
            most = most.max(dot_bf16(&before, x));
        }
        assert!(most > REFIT_ABOVE);
        let mut host = NoHost;
        quiet(&mut p, &mut host, &families::NEMOTRON_H).expect("quieted");
        assert_eq!(p.refits.len(), 1);
        let u = p.up_at(0, 0).to_vec();
        for x in &news {
            assert!(dot_bf16(&u, x) <= 0.0);
        }
        for x in &chain {
            if dot_bf16(&before, x) > REFIT_ABOVE {
                assert!((dot_bf16(&before, x) - dot_bf16(&u, x)).abs() < 1e-3);
            }
        }
    }
}
