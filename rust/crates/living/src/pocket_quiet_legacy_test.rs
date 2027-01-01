//! Mirrored walk for `zig/src/living/pocket_quiet_legacy_test.zig` (120 lines,
//! 1 walk): an earlier fact's neuron fitted quiet on a new fact's rows reads
//! as before on its own fact's rows as read now.
//!
//! Labelled adaptation: upstream's `std.Random.DefaultPrng(13)` is replaced
//! by the same deterministic LCG/Box-Muller stand-in the sibling
//! `pocket_quiet` tests use (the PRNG stream is not bit-identical to Zig's);
//! the host is the no-op `PocketHost` and the family is `NEMOTRON_H`. Unlike
//! `pocket_quiet.zig:75` this legacy walk leaves the pocket's `layers` at its
//! default (0) and has no weakly leaning rows.

use crate::families;
use crate::pocket::{Buffers, Key, Label, Learned, Mode, PocketHost};
use crate::pocket_fit::{self, FitSettings, Kind, dot_bf16, fit};
use crate::pocket_quiet::{REFIT_ABOVE, quiet};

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

/// Mirrors `pocket_quiet_legacy_test.zig:14` test "an earlier fact's neuron
/// fitted quiet on a new fact's rows reads as before on its own fact's rows
/// as read now".
#[test]
fn an_earlier_fact_neuron_fitted_quiet_on_a_new_facts_rows_reads_as_before_on_its_own_fact() {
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
    p.mode = Mode::Reply;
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
        p.labels.push(Label {
            kind: Kind::Fact,
            key: Some(Key::Reply),
            ex: i as u32,
            row: 1,
        });
    }
    for (i, x) in live.iter().enumerate() {
        p.rows.extend_from_slice(x);
        p.labels.push(Label {
            kind: Kind::Steady,
            key: Some(Key::Reply),
            ex: (n_new + i) as u32,
            row: 1,
        });
    }
    for (i, x) in rest[..n_rest / 2].iter().enumerate() {
        p.rows.extend_from_slice(x);
        p.labels.push(Label {
            kind: Kind::Steady,
            key: Some(Key::Reply),
            ex: (n_new + n_old + i) as u32,
            row: 1,
        });
    }
    let u = p.up_at(0, 0).to_vec();
    let mut most: f32 = -1.0;
    for x in &news {
        most = most.max(dot_bf16(&u, x));
    }
    assert!(most > REFIT_ABOVE); // a refit is due
    let before = u.clone();
    let mut host = NoHost;
    quiet(&mut p, &mut host, &families::NEMOTRON_H).expect("quieted");
    assert_eq!(1, p.refits.len());
    let u = p.up_at(0, 0).to_vec();
    for x in &news {
        assert!(dot_bf16(&u, x) <= 0.0);
    }
    // its own questions, as stored and as read now, read exactly as they did
    let mut moved: usize = 0;
    for x in &live {
        moved += usize::from((dot_bf16(&before, x) - dot_bf16(&u, x)).abs() > 1e-3);
    }
    assert_eq!(0, moved);
    for x in &stored {
        assert!((dot_bf16(&before, x) - dot_bf16(&u, x)).abs() <= 1e-3);
    }
}
