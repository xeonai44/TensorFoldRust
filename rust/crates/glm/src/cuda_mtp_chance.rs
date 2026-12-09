//! An MTP draft's chance under --mtp-confidence: the ranks' top-1 words
//! with their softmax sums, read on rank 0.
//!
//! Port of `zig/src/families/glm/cuda_mtp_chance.zig` (46 lines).

/// The picked token and its whole-vocabulary chance (upstream
/// cuda_mtp_chance.zig:5 Pick).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pick {
    pub token: u32,
    pub chance: f64,
}

/// Each rank's (value, id, sum, _) -> the largest value, lowest id on a
/// tie; with sums, its whole-vocabulary softmax (upstream
/// cuda_mtp_chance.zig:8 pick).
pub fn pick(words: &[[u32; 4]], sums: bool) -> Pick {
    let mut best = words[0];
    for p in &words[1..] {
        let v = f32::from_bits(p[0]);
        let b = f32::from_bits(best[0]);
        if v > b || (v == b && p[1] < best[1]) {
            best = *p;
        }
    }
    if !sums {
        return Pick {
            token: best[1],
            chance: 1.0,
        };
    }
    let top: f64 = f32::from_bits(best[0]) as f64;
    let mut z: f64 = 0.0;
    for p in words {
        z += (f32::from_bits(p[2]) as f64) * ((f32::from_bits(p[0]) as f64 - top).exp());
    }
    Pick {
        token: best[1],
        chance: 1.0 / z,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(v: f32, id: u32, sum: f32) -> [u32; 4] {
        [v.to_bits(), id, sum.to_bits(), 0]
    }

    #[test]
    fn the_ranks_pick_keeps_greedys_order_and_its_chance_is_the_softmax_over_every_ranks_slice() {
        // upstream cuda_mtp_chance.zig:27's test
        // three slices of logits {2, 0}, {3, 1}, {3, 0}: the max ties at 3,
        // the lower id (rank 1's 10) wins
        let slices: [&[f32]; 3] = [&[2.0, 0.0], &[3.0, 1.0], &[3.0, 0.0]];
        let mut words = [[0u32; 4]; 3];
        let mut whole: f64 = 0.0;
        for ((slice, lo), w) in slices.into_iter().zip([0u32, 10, 20]).zip(words.iter_mut()) {
            let m = slice[0].max(slice[1]);
            let mut s: f32 = 0.0;
            for x in slice {
                s += (x - m).exp();
            }
            *w = word(m, lo + u32::from(slice[0] < slice[1]), s);
            for x in slice {
                whole += (*x as f64).exp();
            }
        }
        let p = pick(&words, true);
        assert_eq!(p.token, 10);
        assert!(((3.0f64).exp() / whole - p.chance).abs() <= 1e-6 * p.chance);
        assert_eq!(
            pick(&words, false),
            Pick {
                token: 10,
                chance: 1.0
            }
        );
        // one rank: its slice's sum alone
        assert!((1.0 / 1.5 - pick(&[word(4.0, 7, 1.5)], true).chance).abs() <= 1e-12);
    }
}
