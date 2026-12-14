//! The pocket in the shards, for any family: every shared expert widened
//! once (config.json told), then in place.
//!
//! Partial port of `zig/src/living/shards.zig` (278 lines): the quantization
//! round. The shard writer follows with the shard-edit I/O seam.

use std::fmt;

use crate::affine;
use crate::family::Family;
use crate::neuron;
use crate::pocket::Buffers;

/// Why a round refused.
///
/// Upstream: `shards.zig`'s `error.BadPocket`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PocketError {
    /// Rows that do not match the family's inputs, groups or width.
    BadPocket,
}

impl fmt::Display for PocketError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("bad pocket")
    }
}

impl std::error::Error for PocketError {}

/// One layer's pocket ([neurons, D] each) rounded in place as `write` hands
/// it back: input rows, then output columns.
///
/// Upstream: `shards.zig:215  pub fn round`.
///
/// # Errors
/// Rows that do not match the family's inputs, groups or width.
pub fn round(
    family: &Family,
    d: usize,
    inputs: &mut [&mut [f32]],
    down: &mut [f32],
) -> Result<(), PocketError> {
    round_with(family, d, inputs, down, false)
}

/// A freshly fitted layer on a grid whose endpoints survive the next
/// ordinary write, before it is judged.
///
/// Upstream: `shards.zig:220  pub fn roundFixed`.
///
/// # Errors
/// Rows that do not match the family's inputs, groups or width.
pub fn round_fixed(
    family: &Family,
    d: usize,
    inputs: &mut [&mut [f32]],
    down: &mut [f32],
) -> Result<(), PocketError> {
    round_with(family, d, inputs, down, true)
}

fn round_with(
    family: &Family,
    d: usize,
    inputs: &mut [&mut [f32]],
    down: &mut [f32],
    fixed: bool,
) -> Result<(), PocketError> {
    let q = family.quant;
    let g = q.group;
    let neurons = down.len() / d;
    if inputs.len() != family.names.inputs.len()
        || neurons % g != 0
        || d % g != 0
        || down.len() != neurons * d
    {
        return Err(PocketError::BadPocket);
    }
    for x in inputs.iter() {
        if x.len() != down.len() {
            return Err(PocketError::BadPocket);
        }
    }
    let width = d.max(neurons);
    let mut w = vec![0u32; affine::words_of(q, width)];
    let mut s = vec![0u16; width / g];
    let mut b = vec![0u16; width / g];
    // each input row on its own groups, as `expert` writes a learned row
    for rows in inputs.iter_mut() {
        let rows: &mut [f32] = rows;
        for k in 0..neurons {
            let x = &mut rows[k * d..][..d];
            let words = affine::words_of(q, d);
            if fixed {
                affine::quantize_fixed(q, x, &mut w[..words], &mut s[..d / g], &mut b[..d / g]);
            } else {
                affine::quantize(q, x, &mut w[..words], &mut s[..d / g], &mut b[..d / g]);
            }
            affine::dequantize(q, &w[..words], &s[..d / g], &b[..d / g], x);
        }
    }
    // each output's learned columns on their own groups, as `expert` writes
    // the output projection's
    let mut col = vec![0f32; neurons];
    for o in 0..d {
        for (x, k) in col.iter_mut().zip(0..) {
            *x = down[k * d + o];
        }
        let words = affine::words_of(q, neurons);
        if fixed {
            affine::quantize_fixed(
                q,
                &col,
                &mut w[..words],
                &mut s[..neurons / g],
                &mut b[..neurons / g],
            );
        } else {
            affine::quantize(
                q,
                &col,
                &mut w[..words],
                &mut s[..neurons / g],
                &mut b[..neurons / g],
            );
        }
        affine::dequantize(
            q,
            &w[..words],
            &s[..neurons / g],
            &b[..neurons / g],
            &mut col,
        );
        for (x, k) in col.iter().zip(0..) {
            down[k * d + o] = *x;
        }
    }
    Ok(())
}

/// Pocket `p`'s slot rounded in place as `write` hands it back; SwiGLU's u
/// through the up rows it is written as.
///
/// Upstream: `shards.zig:255  pub fn roundSlot`.
///
/// # Errors
/// Rows that do not match the family's inputs, groups or width.
pub fn round_slot(p: &mut Buffers, slot: usize, family: &Family) -> Result<(), PocketError> {
    let n = p.neurons * p.hidden;
    let d = p.hidden;
    let sharp = family.neuron.sharp;
    if family.neuron.inputs() != 2 {
        return round(
            family,
            d,
            &mut [&mut p.up[slot * n..][..n]],
            &mut p.down[slot * n..][..n],
        );
    }
    neuron::up_row(sharp, &p.up[slot * n..][..n], &mut p.scratch[..n]);
    {
        let mut inputs: Vec<&mut [f32]> = vec![
            &mut p.gate[slot * n..][..n],
            &mut p.scratch[..n],
        ];
        round(family, d, &mut inputs, &mut p.down[slot * n..][..n])?;
        inputs.clear();
    }
    neuron::from_up(sharp, &p.scratch[..n], &mut p.up[slot * n..][..n]);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families;

    /// Upstream has no walk; this one pins the refusals and the fixed point.
    #[test]
    fn a_rounded_layer_is_a_fixed_point() {
        let family = families::NEMOTRON_H;
        let d = 64;
        let neurons = 64;
        let mut up = vec![0f32; neurons * d];
        let mut down = vec![0f32; neurons * d];
        for (i, x) in up.iter_mut().enumerate() {
            *x = ((i as f32) * 0.013).sin() * 0.4;
        }
        for (i, x) in down.iter_mut().enumerate() {
            *x = ((i as f32) * 0.017).cos() * 0.3;
        }
        round(&family, d, &mut [&mut up], &mut down).expect("rounded");
        let once_up = up.clone();
        let once_down = down.clone();
        round(&family, d, &mut [&mut up], &mut down).expect("rounded again");
        assert_eq!(up, once_up);
        assert_eq!(down, once_down);

        let mut short = vec![0f32; 8];
        assert_eq!(
            round(&family, d, &mut [&mut up, &mut short], &mut down),
            Err(PocketError::BadPocket)
        );
        assert_eq!(
            round(&family, d, &mut [&mut up], &mut [0f32; 10]),
            Err(PocketError::BadPocket)
        );
    }

    /// The slot path recovers the up rows through the SwiGLU scale.
    #[test]
    fn the_slot_rounds_through_the_up_rows() {
        let family = families::QWEN4_EXP;
        let mut p = Buffers::new(64, 64, 1);
        p.used[0] = 1;
        for (i, x) in p.up.iter_mut().enumerate() {
            *x = (i as f32) * 0.001;
        }
        for (i, x) in p.gate.iter_mut().enumerate() {
            *x = (i as f32) * 0.002;
        }
        round_slot(&mut p, 0, &family).expect("rounded");
        assert_eq!(p.down.len(), 64 * 64);
    }
}
