//! GLM-5.3-Flash's products at widths its generated kernels do not read:
//! host-side route selection (the Metal pipeline construction stays a gap).
//!
//! Port of the pure selection part of `zig/src/families/glm/wide.zig`.

use crate::affine::Affine;
use crate::gather;

/// Whether `q` takes the generated kernels: one width, 4 bits in groups of
/// 64 (the uniform checkpoints' launches).
///
/// Upstream: `wide.zig:14  pub fn native`.
#[must_use]
pub fn native(q: &Affine) -> bool {
    q.more == 0 && q.bits == 4 && q.group == 64
}

/// Which path a routed expert's gate, up and down matrices take.
///
/// Upstream: `wide.zig:275  pub const Routed`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Routed {
    Mm4,
    Mm2,
    Gather,
    Rows,
}

/// Existing tensor gathers keep their dispatch; other supported formats
/// gather with the sorted row arithmetic.
///
/// Upstream: `wide.zig:277  pub fn routed`.
#[must_use]
pub fn routed(gate: &Affine, up: &Affine, down: &Affine) -> Routed {
    if native(gate) && native(up) && native(down) {
        return Routed::Mm4;
    }
    let two = [gate, up, down]
        .iter()
        .all(|q| !(q.more != 0 || q.bits != 2 || q.group != 64));
    if two {
        return Routed::Mm2;
    }
    if [gate, up, down].iter().any(|q| !gather::supported(q)) {
        return Routed::Rows;
    }
    Routed::Gather
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::affine::Ref as Ref;

    fn q(bits: u8, group: u16) -> Affine {
        Affine {
            w: Ref::default(),
            s: Ref::default(),
            b: Ref::default(),
            n: 64,
            k: 128,
            bits,
            group,
            ..Affine::default()
        }
    }

    #[test]
    fn four_64_of_one_width_alone_takes_the_generated_kernels() {
        // upstream wide.zig:337
        let base = q(4, 64);
        assert!(native(&base));
        let mut m = base;
        m.bits = 8;
        assert!(!native(&m));
        m = base;
        m.more = 1;
        assert!(!native(&m));
    }

    #[test]
    fn prompt_chunks_retain_the_existing_uniform_tensor_gathers_and_gather_other_supported_formats() {
        // upstream wide.zig:368
        let q = q(2, 64);
        let mut four = q;
        four.bits = 4;
        assert_eq!(Routed::Mm4, routed(&four, &four, &four));
        assert_eq!(Routed::Mm2, routed(&q, &q, &q));
        let mut three = q;
        three.bits = 3;
        let mut g32 = q;
        g32.group = 32;
        assert_eq!(Routed::Gather, routed(&q, &q, &three));
        assert_eq!(Routed::Gather, routed(&q, &q, &four));
        assert_eq!(Routed::Gather, routed(&g32, &g32, &g32));
    }
}
