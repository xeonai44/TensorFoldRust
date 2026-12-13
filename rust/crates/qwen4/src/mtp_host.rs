//! The MTP drafter's host arithmetic: embedding norm, expert routing and
//! combine, greedy pick. Drafts only.
//!
//! Port of `zig/src/families/qwen4/mtp_host.zig` (82 lines).

/// The fp32 value of bf16 bits (upstream mtp_host.zig:4 float).
pub fn float(v: u16) -> f32 {
    f32::from_bits((v as u32) << 16)
}

/// Round to nearest even, quieting NaN (upstream mtp_host.zig:8 bf16).
pub fn bf16(x: f32) -> u16 {
    let b = x.to_bits();
    if x.is_nan() {
        return ((b >> 16) | 0x40) as u16;
    }
    (b.wrapping_add(0x7fff).wrapping_add((b >> 16) & 1) >> 16) as u16
}

/// RMS norm of one row with prepared multipliers (upstream mtp_host.zig:14
/// norm).
pub fn norm(x: &[u16], w: &[f32], eps: f32, out: &mut [u16]) {
    let mut sum: f32 = 0.0;
    for v in x {
        sum += float(*v) * float(*v);
    }
    let r = 1.0 / (sum / x.len() as f32 + eps).sqrt();
    for ((v, m), o) in x.iter().zip(w).zip(out.iter_mut()) {
        *o = bf16(float(*v) * r * m);
    }
}

/// The `picks.len()` most likely experts (lowest index on ties) and their
/// softmax weights renormalized to one (upstream mtp_host.zig:21 route).
pub fn route(logits: &[u16], picks: &mut [usize], weights: &mut [f32]) {
    let mut top: f32 = f32::NEG_INFINITY;
    for v in logits {
        top = top.max(float(*v));
    }
    for k in 0..picks.len() {
        let mut best: Option<usize> = None;
        for (i, v) in logits.iter().enumerate() {
            if picks[..k].contains(&i) {
                continue;
            }
            if best.is_none() || float(*v) > float(logits[best.expect("set")]) {
                best = Some(i);
            }
        }
        picks[k] = best.expect("a logit");
        weights[k] = (float(logits[picks[k]]) - top).exp();
    }
    let mut sum: f32 = 0.0;
    for w in weights.iter() {
        sum += w;
    }
    for w in weights.iter_mut() {
        *w /= sum;
    }
}

/// y = sum of weights`[i]` * experts`[i]` + sigmoid(gate) * shared, rounded
/// once per element (upstream mtp_host.zig:39 combine).
pub fn combine(
    experts: &[&[u16]],
    weights: &[f32],
    shared: &[u16],
    gate: u16,
    out: &mut [u16],
) {
    let g = 1.0 / (1.0 + (-float(gate)).exp());
    for (j, o) in out.iter_mut().enumerate() {
        let mut acc: f32 = g * float(shared[j]);
        for (e, w) in experts.iter().zip(weights) {
            acc += w * float(e[j]);
        }
        *o = bf16(acc);
    }
}

/// The greedy pick: the largest logit, lowest index on ties (upstream
/// mtp_host.zig:48 argmax).
pub fn argmax(logits: &[u16]) -> u32 {
    let mut best: usize = 0;
    for (i, v) in logits.iter().enumerate() {
        if float(*v) > float(logits[best]) {
            best = i;
        }
    }
    best as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routing_takes_the_top_experts_in_order_renormalized_combine_and_pick_are_exact_on_small_values() {
        // upstream mtp_host.zig:56's test
        let logits: Vec<u16> = [0.5f32, 2.0, -1.0, 2.0, 1.0, 0.0, 3.0, -2.0]
            .into_iter()
            .map(bf16)
            .collect();
        let mut picks = [0usize; 3];
        let mut weights = [0f32; 3];
        route(&logits, &mut picks, &mut weights);
        assert_eq!(picks, [6, 1, 3]);
        assert!((weights[0] + weights[1] + weights[2] - 1.0).abs() <= 1e-6);
        assert_eq!(weights[1], weights[2]);
        assert!(weights[0] > weights[1]);
        let one = [bf16(1.0), bf16(2.0)];
        let two = [bf16(3.0), bf16(-4.0)];
        let mut out = [0u16; 2];
        combine(
            &[&one, &two],
            &[0.5, 0.5],
            &[bf16(8.0), bf16(8.0)],
            bf16(0.0),
            &mut out,
        );
        assert_eq!(float(out[0]), 6.0);
        assert_eq!(float(out[1]), 3.0);
        assert_eq!(argmax(&logits), 6);
        assert_eq!(argmax(&[bf16(1.0), bf16(4.0), bf16(4.0)]), 1);
        let mut normed = [0u16; 4];
        norm(
            &[bf16(2.0), bf16(-2.0), bf16(2.0), bf16(-2.0)],
            &[1.0, 1.0, 0.5, 2.0],
            0.0,
            &mut normed,
        );
        assert_eq!(float(normed[0]), 1.0);
        assert_eq!(float(normed[2]), 0.5);
        assert_eq!(float(normed[3]), -2.0);
        assert_eq!(bf16(1.0), 0x3f80);
        assert_eq!(bf16(f32::from_bits(0x3f808000)), 0x3f80);
        assert_eq!(bf16(f32::from_bits(0x3f818000)), 0x3f82);
    }
}
