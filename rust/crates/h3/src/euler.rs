//! The reference's Euler step over latent rows, shared by tf-h3-dit (Metal)
//! and tf-h3-dit-cuda.
//!
//! Port of `zig/src/families/h3/euler.zig` (6 lines).

/// One Euler step as the reference takes it: `x0` from the sigma the model
/// saw, then the grid's ratio.
///
/// Upstream: `euler.zig:4  pub fn advance`.
pub fn advance(x: &mut [f32], velocity: &[f32], seen: f32, ratio: f32) {
    for (o, &v) in x.iter_mut().zip(velocity) {
        *o = ratio * *o + (1.0 - ratio) * (*o + seen * v);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk; the port pins the hand-worked step and the two
    /// ratio endpoints.
    #[test]
    fn a_step_moves_from_the_seen_sigma_toward_the_velocity() {
        let mut x = [1.0, -2.0];
        advance(&mut x, &[2.0, 4.0], 0.5, 0.25);
        assert_eq!(x, [1.75, -0.5]);

        let mut at_zero = [1.0, -2.0];
        advance(&mut at_zero, &[2.0, 4.0], 0.5, 0.0);
        assert_eq!(at_zero, [2.0, 0.0]);

        let mut at_one = [1.0, -2.0];
        advance(&mut at_one, &[2.0, 4.0], 0.5, 1.0);
        assert_eq!(at_one, [1.0, -2.0]);
    }
}
