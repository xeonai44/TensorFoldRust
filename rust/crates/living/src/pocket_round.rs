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
}
