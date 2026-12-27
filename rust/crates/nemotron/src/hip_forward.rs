//! Nemotron-H's HIP forward host helpers: each block's place among its kind.
//!
//! Host subset of `zig/src/families/nemotron/hip/forward.zig` (`slots`) and
//! its test. The forward launches stay device-bound gaps.

use crate::config::{Config, Kind};

/// Each layer's index among the blocks of its kind (`forward.zig:122  pub fn slots`).
#[must_use]
pub fn slots<'a>(c: &Config, out: &'a mut [usize]) -> &'a [usize] {
    let mut counts = [0usize; 3];
    for (kind, s) in c.kinds[..c.layers].iter().zip(out.iter_mut()) {
        let at = match kind {
            Kind::Mamba => 0,
            Kind::Moe => 1,
            Kind::Attention => 2,
        };
        *s = counts[at];
        counts[at] += 1;
    }
    &out[..c.layers]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Why;

    /// Mirrors `forward.zig:208` test "blocks take their places among their kind".
    #[test]
    fn hip_forward_blocks_take_place_among_kind() {
        let mut why = Why::default();
        let c = crate::config::parse(include_bytes!("../fixtures/config.json"), &mut why).unwrap();
        let mut buf = [0usize; crate::config::MAX_LAYERS];
        let p = slots(&c, &mut buf);
        // layers 0, 1, 2, 5 and 51: mamba 0, moe 0, mamba 1, the first attention layer, the last MoE (the 23rd)
        assert_eq!(0, p[0]);
        assert_eq!(0, p[1]);
        assert_eq!(1, p[2]);
        assert_eq!(0, p[5]);
        assert_eq!(22, p[51]);
    }
}
