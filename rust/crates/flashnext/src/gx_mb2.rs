//! TF_FN_GX_GATEUP_MB2: the grouped gate/up's source and its pairing of list
//! slots, the rule fn_gx_mb2.metal applies.
//!
//! Port of `zig/src/families/flashnext/gx_mb2.zig` (65 lines). The source
//! assembly and its "holds its kernel once" test need the kernel texts
//! `kernel_sources.flashnext_gx` and `flashnext_gx_mb2`, which are not in the
//! port's kernel set (see `experts4.rs`); the pairing policy is ported here.

/// Upstream: `gx_mb2.zig:5  pub const function`.
pub const FUNCTION: &str = "gx_gateup_mb2";

/// Which launch slot `y` takes (upstream `gx_mb2.zig:13  Launch`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Launch {
    Skip,
    One,
    Two,
}

/// What slot `y` of `keys` (each slot's expert, -1 for a shared row) launches.
///
/// Upstream: `gx_mb2.zig:16  pub fn launch`.
#[must_use]
pub fn launch(keys: &[i32], y: usize) -> Launch {
    if y % 2 == 1 && keys[y - 1] == keys[y] {
        return Launch::Skip;
    }
    if y % 2 == 0 && y + 1 < keys.len() && keys[y + 1] == keys[y] {
        Launch::Two
    } else {
        Launch::One
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic xorshift64* for the upstream DefaultPrng(1486) walk; the
    /// property is over every generated key row, not the exact stream.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_f491_4f6c_dd1d)
        }
        fn range(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    fn expect_covered(keys: &[i32]) {
        let mut runs = [0u8; 64];
        for y in 0..keys.len() {
            match launch(keys, y) {
                Launch::Skip => {}
                Launch::One => runs[y] += 1,
                Launch::Two => {
                    assert_eq!(keys[y], keys[y + 1]);
                    runs[y] += 1;
                    runs[y + 1] += 1;
                }
            }
        }
        for &count in &runs[..keys.len()] {
            assert_eq!(1, count);
        }
    }

    /// Mirrors gx_mb2.zig:35.
    #[test]
    fn mb2_launches_every_list_slot_exactly_once_pairing_one_experts_slots_only() {
        expect_covered(&[3, 3, 3, 3]);
        expect_covered(&[3, 3, 3]);
        expect_covered(&[1, 2, 2, 3, 3, 3, -1, -1, -1]);
        expect_covered(&[7, -1, -1, -1, -1]);
        let mut rng = Rng(1486);
        let mut keys = [0i32; 64];
        for _ in 0..2000 {
            let n = 1 + rng.range(keys.len() as u64) as usize;
            for k in &mut keys[..n] {
                *k = (rng.range(5) as i32) - 1;
            }
            expect_covered(&keys[..n]);
        }
    }

    /// Mirrors gx_mb2.zig:49.
    #[test]
    fn a_lone_trailing_slot_takes_the_one_pair_path() {
        assert_eq!(Launch::Two, launch(&[5, 5, 5], 0));
        assert_eq!(Launch::Skip, launch(&[5, 5, 5], 1));
        assert_eq!(Launch::One, launch(&[5, 5, 5], 2));
    }
}
