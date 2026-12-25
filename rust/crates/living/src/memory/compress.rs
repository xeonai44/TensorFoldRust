//! Living-memory recurrent state changes: each layer's `S_after - S_prefix` kept whole in F32, with its conv state.
//!
//! Port of `zig/src/living/memory/compress.zig`.

use super::types::{ArchSpec, RawState, RecLayerData};

/// Every recurrent layer's change of state over the body, whole as computed, and the body's conv state as computed.
///
/// Upstream: `compress.zig:11  pub fn recurrentDeltas`.
pub fn recurrent_deltas(arch: ArchSpec, pref: &RawState, body: &RawState) -> Vec<RecLayerData> {
    let mut rec = Vec::with_capacity(arch.num_rec);
    for r in 0..arch.num_rec {
        let len = body.rec_state[r].len();
        let mut d = vec![0f32; len];
        for ((p, b), o) in pref.rec_state[r]
            .iter()
            .zip(body.rec_state[r].iter())
            .zip(d.iter_mut())
        {
            *o = *b - *p;
        }
        rec.push(RecLayerData {
            delta: d,
            conv: body.rec_conv[r].clone(),
        });
    }
    rec
}

/// `dst += w * src`, one fused multiply-add per element in order: a stored change at its composition weight.
///
/// Upstream: `compress.zig:29  pub fn addScaled`.
pub fn add_scaled(src: &[f32], w: f32, dst: &mut [f32]) {
    assert_eq!(src.len(), dst.len());
    for (s, d) in src.iter().zip(dst.iter_mut()) {
        *d = w.mul_add(*s, *d);
    }
}
