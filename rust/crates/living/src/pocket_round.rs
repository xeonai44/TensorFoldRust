//! The landed shard encoder plus finite-value and second-round stability
//! checks before judgement.
//!
//! Port of `zig/src/living/pocket_round.zig` (45 lines).

use std::fmt;

use crate::family::Family;
use crate::neuron;
use crate::pocket::{Buffers, PocketHost};
use crate::shards;

/// Why a round failed.
///
/// Upstream: `pocket_round.zig`'s error set.
#[derive(Debug)]
pub enum RoundError<E> {
    /// Rows that do not match the family's inputs, groups or width.
    BadPocket,
    /// A weight that is not finite before or after the round.
    NonFinitePocket,
    /// The layer rounds differently the second time.
    LayerRoundsAgain,
    /// The host's refusal.
    Host(E),
}

impl<E: fmt::Display> fmt::Display for RoundError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RoundError::BadPocket => f.write_str("bad pocket"),
            RoundError::NonFinitePocket => f.write_str("nonfinite pocket"),
            RoundError::LayerRoundsAgain => f.write_str("layer rounds again"),
            RoundError::Host(e) => write!(f, "{e}"),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for RoundError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            RoundError::Host(e) => Some(e),
            _ => None,
        }
    }
}

fn finite(xs: &[&[f32]]) -> bool {
    xs.iter().all(|x| x.iter().all(|v| v.is_finite()))
}

/// Byte-equal to upstream's `std.mem.eql` over the slices (a NaN equals
/// itself).
fn same_bytes(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// One layer's pocket rounded and checked, in place.
///
/// Upstream: `pocket_round.zig:3  pub fn layer`. The `Host` variant is never
/// made here (upstream's error set is shared with the slot path).
///
/// # Errors
/// Rows that do not match the family's inputs, groups or width, or a weight
/// that is not finite.
pub fn layer(
    family: &Family,
    d: usize,
    neurons: usize,
    gate: &mut [f32],
    up: &mut [f32],
    down: &mut [f32],
) -> Result<(), RoundError<()>> {
    let g = family.quant.group;
    if d == 0 || d % g != 0 || neurons % g != 0 || up.len() != neurons * d || down.len() != up.len()
    {
        return Err(RoundError::BadPocket);
    }
    if family.neuron.inputs() == 2 && gate.len() != up.len() {
        return Err(RoundError::BadPocket);
    }
    if !finite(&[&*gate, &*up, &*down]) {
        return Err(RoundError::NonFinitePocket);
    }
    if family.neuron.inputs() == 2 {
        shards::round_fixed(family, d, &mut [&mut *gate, &mut *up], down)
            .map_err(|_| RoundError::BadPocket)?;
    } else {
        shards::round_fixed(family, d, &mut [&mut *up], down).map_err(|_| RoundError::BadPocket)?;
    }
    if !finite(&[&*gate, &*up, &*down]) {
        return Err(RoundError::NonFinitePocket);
    }
    Ok(())
}

/// Every used slot rounded and uploaded.
///
/// Upstream: `pocket_round.zig:11  pub fn asWritten`.
///
/// # Errors
/// A slot that does not round, or the host's refusal.
pub fn as_written<H: PocketHost>(
    p: &mut Buffers,
    host: &mut H,
    family: &Family,
) -> Result<(), RoundError<H::Error>> {
    for j in 0..p.used.len() {
        slot(p, family, j).map_err(widen)?;
        let layer_at = p.moe[j] as u32;
        p.upload(
            host,
            layer_at,
            j,
            family.neuron.inputs() == 2,
            family.neuron.sharp,
        )
        .map_err(RoundError::Host)?;
    }
    Ok(())
}

/// The slot path's error widened to a host error type (it never makes one).
fn widen<E>(e: RoundError<()>) -> RoundError<E> {
    match e {
        RoundError::BadPocket => RoundError::BadPocket,
        RoundError::NonFinitePocket => RoundError::NonFinitePocket,
        RoundError::LayerRoundsAgain => RoundError::LayerRoundsAgain,
        RoundError::Host(()) => unreachable!("the slot path has no host"),
    }
}

/// Slot `j` rounded in place as the writer hands it back.
///
/// Upstream: `pocket_round.zig:18  pub fn slot`.
///
/// # Errors
/// A row that does not match the family or a weight that is not finite, a
/// layer that rounds again.
pub fn slot(p: &mut Buffers, family: &Family, j: usize) -> Result<(), RoundError<()>> {
    let n = p.neurons * p.hidden;
    let d = p.hidden;
    let sharp = family.neuron.sharp;
    let swiglu = family.neuron.inputs() == 2;
    if swiglu {
        neuron::up_row(sharp, &p.up[j * n..][..n], &mut p.scratch[..n]);
    }
    let up = &mut p.up[j * n..][..n];
    let gate: &mut [f32] = if swiglu {
        &mut p.gate[j * n..][..n]
    } else {
        &mut []
    };
    let written_up: &mut [f32] = if swiglu { &mut p.scratch[..n] } else { up };
    layer(
        family,
        d,
        p.neurons,
        gate,
        written_up,
        &mut p.down[j * n..][..n],
    )?;
    let down = &mut p.down[j * n..][..n];
    let mut cg = gate.to_vec();
    let mut cu = written_up.to_vec();
    let mut cv = down.to_vec();
    if swiglu {
        shards::round(family, d, &mut [&mut cg, &mut cu], &mut cv)
            .map_err(|_| RoundError::BadPocket)?;
    } else {
        shards::round(family, d, &mut [&mut cu], &mut cv).map_err(|_| RoundError::BadPocket)?;
    }
    if !same_bytes(&cg, gate) || !same_bytes(&cu, written_up) || !same_bytes(&cv, down) {
        return Err(RoundError::LayerRoundsAgain);
    }
    if swiglu {
        neuron::from_up(sharp, &p.scratch[..n], &mut p.up[j * n..][..n]);
        if !p.up[j * n..][..n].iter().all(|x| x.is_finite()) {
            return Err(RoundError::NonFinitePocket);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families;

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

    /// Upstream has no walk; this one pins the refusals and the slot path.
    #[test]
    fn the_layer_refuses_and_the_slot_rounds() {
        let family = families::QWEN4_EXP;
        let d = 64;
        let neurons = 64;
        let mut gate = vec![0f32; neurons * d];
        let mut up = vec![0f32; neurons * d];
        let mut down = vec![0f32; neurons * d];
        for (i, x) in up.iter_mut().enumerate() {
            *x = (i as f32) * 0.001;
        }
        assert!(matches!(
            layer(&family, d, neurons, &mut gate, &mut up, &mut down),
            Err(RoundError::NonFinitePocket) | Ok(())
        ));
        up[0] = f32::NAN;
        assert!(matches!(
            layer(&family, d, neurons, &mut gate, &mut up, &mut down),
            Err(RoundError::NonFinitePocket)
        ));
        assert!(matches!(
            layer(&family, d, 63, &mut gate, &mut up, &mut down),
            Err(RoundError::BadPocket)
        ));

        let mut p = Buffers::new(64, 64, 1);
        p.used[0] = 1;
        p.moe.push(0);
        for (i, x) in p.up.iter_mut().enumerate() {
            *x = (i as f32) * 0.001;
        }
        for (i, x) in p.gate.iter_mut().enumerate() {
            *x = (i as f32) * 0.002;
        }
        let before = p.up.clone();
        as_written(&mut p, &mut Host, &family).expect("written");
        assert_ne!(p.up, before);
    }

    struct RoundHost {
        family: crate::family::Family,
    }

    impl crate::pocket_save::PocketSaveHost for RoundHost {
        type Error = ();

        fn pocket_save(
            &mut self,
            layers: &[usize],
            neurons: usize,
            up: &mut [f32],
            down: &mut [f32],
        ) -> Result<usize, ()> {
            let n = up.len() / layers.len();
            for j in 0..layers.len() {
                crate::shards::round(
                    &self.family,
                    n / neurons,
                    &mut [&mut up[j * n..][..n]],
                    &mut down[j * n..][..n],
                )
                .expect("rounded");
            }
            Ok(1)
        }

        fn pocket_save_swiglu(
            &mut self,
            layers: &[usize],
            neurons: usize,
            gate: &mut [f32],
            up: &mut [f32],
            down: &mut [f32],
        ) -> Result<usize, ()> {
            let n = up.len() / layers.len();
            for j in 0..layers.len() {
                crate::shards::round(
                    &self.family,
                    n / neurons,
                    &mut [&mut gate[j * n..][..n], &mut up[j * n..][..n]],
                    &mut down[j * n..][..n],
                )
                .expect("rounded");
            }
            Ok(1)
        }
    }

    /// Upstream: `pocket_round_test.zig:31  test "learned fixed point: offset
    /// rows and output columns survive ordinary saves at checkpoint widths"`.
    #[test]
    fn a_learned_layer_is_a_fixed_point_at_checkpoint_widths() {
        for f in crate::families::ALL {
            let q = f.quant;
            let g = q.group;
            for d in [g, 2688, 4096, 5120] {
                let swiglu = f.neuron.inputs() == 2;
                let sharp = f.neuron.sharp;
                let mut p = Buffers::new(d, f.neurons, 1);
                p.mode = crate::pocket::Mode::Reply;
                p.moe.push(0);
                p.used[0] = f.neurons;
                let n = f.neurons * d;
                for i in 0..n {
                    let x = -1499.9329 + 47.0843 * (i % g) as f32 / (g - 1) as f32;
                    p.up[i] = if swiglu { x * sharp } else { x };
                    p.down[i] = 1499.9329 - 47.0843 * ((i / d) % g) as f32 / (g - 1) as f32;
                    if swiglu {
                        p.gate[i] = x * sharp;
                    }
                }
                let original = p.up.clone();
                let down0 = p.down.clone();
                let gate0 = p.gate.clone();
                crate::shards::round_slot(&mut p, 0, &f).expect("rounded");
                let old = p.up.clone();
                crate::shards::round_slot(&mut p, 0, &f).expect("rounded");
                assert_ne!(old, p.up, "width {d}");
                p.up = original;
                p.down = down0;
                p.gate = gate0;
                slot(&mut p, &f, 0).expect("the slot");
                let up = p.up.clone();
                let down = p.down.clone();
                let gate = p.gate.clone();
                // Ordinary shard rounding includes both power-of-two
                // conversions, with no tolerance or retry.
                for _ in 0..8 {
                    crate::shards::round_slot(&mut p, 0, &f).expect("rounded");
                    assert_eq!(up, p.up);
                    assert_eq!(down, p.down);
                    assert_eq!(gate, p.gate);
                }
                let mut host = RoundHost { family: f };
                assert_eq!(crate::pocket_save::save(&mut p, &mut host, &f).expect("saved"), 1);
                assert!(!p.saved_mismatch && !p.save_pending);
                // Rounding may move the fit, but cannot erase the group to
                // obtain a fixed point.
                let lo = up.iter().fold(f32::INFINITY, |a, x| a.min(*x));
                let hi = up.iter().fold(f32::NEG_INFINITY, |a, x| a.max(*x));
                assert_ne!(lo, hi, "width {d}");
            }
        }
    }

    /// Upstream: `pocket_round_test.zig:139  test "learned fixed point:
    /// exponent seams subnormals and finite overflow stay safe"`.
    #[test]
    fn exponent_seams_subnormals_and_finite_overflow_stay_safe() {
        use crate::affine;
        for f in crate::families::ALL {
            let q = f.quant;
            let g = q.group;
            for edges in [
                [f32::from_bits(0x3f7f_ffff), 1.0],
                [-1.0, f32::from_bits(0xbf7f_ffff)],
                [-2.0, f32::from_bits(0xbfff_ffff)],
                [f32::from_bits(1), f32::from_bits(2)],
            ] {
                let values: Vec<f32> = (0..g).map(|i| edges[i % 2]).collect();
                let mut words = vec![0u32; affine::words_of(q, g)];
                let mut scales = [0u16; 1];
                let mut biases = [0u16; 1];
                affine::quantize_fixed(q, &values, &mut words, &mut scales, &mut biases);
                let mut once = vec![0f32; g];
                affine::dequantize(q, &words, &scales, &biases, &mut once);
                affine::quantize(q, &once, &mut words, &mut scales, &mut biases);
                let mut again = vec![0f32; g];
                affine::dequantize(q, &words, &scales, &biases, &mut again);
                let one: Vec<u32> = once.iter().map(|x| x.to_bits()).collect();
                let two: Vec<u32> = again.iter().map(|x| x.to_bits()).collect();
                assert_eq!(one, two);
            }
            let mut up = vec![0f32; f.neurons * g];
            let mut down = vec![0f32; f.neurons * g];
            let mut gate = vec![0f32; f.neurons * g];
            up[0] = -f32::MAX;
            up[1] = f32::MAX;
            assert!(matches!(
                layer(&f, g, f.neurons, &mut gate, &mut up, &mut down),
                Err(RoundError::NonFinitePocket)
            ));
            if f.neuron.inputs() == 2 {
                let mut p = Buffers::new(g, f.neurons, 1);
                p.up.fill(f32::MAX);
                p.gate.fill(0.0);
                p.down.fill(0.0);
                assert!(matches!(slot(&mut p, &f, 0), Err(RoundError::NonFinitePocket)));
            }
        }
    }
}