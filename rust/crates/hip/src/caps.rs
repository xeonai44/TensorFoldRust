//! What an RDNA GPU can do, from its exact gfx name; kernels test these
//! capabilities, never the name.
//!
//! Port of `zig/src/hip/caps.zig` (72 lines).

/// Which matrix instruction the generation has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Matrix {
    None,
    Wmma11,
    Wmma12,
}

/// The activation format the generation reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Act {
    F16,
    Bf16,
}

/// The RDNA generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Generation {
    Rdna2,
    Rdna3,
    Rdna3_5,
    Rdna4,
}

/// One GPU family's capabilities.
///
/// Upstream: `caps.zig:8  pub const Caps`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Caps {
    pub wave: u8,
    pub dot2_f16: bool,
    pub dot2_bf16: bool,
    pub sdot4: bool,
    pub sdot8: bool,
    pub matrix: Matrix,
    pub act: Act,
    /// dot2 rounds a sum with a -0 lane apart from the same sum with +0, so
    /// masked lanes must enter as +0.
    pub dot2_signed_zero: bool,
    pub generation: Generation,
}

struct Row {
    names: &'static [&'static str],
    caps: Caps,
}

/// One row a generation; every part of it shares the instructions the kernels
/// use.
const TABLE: [Row; 4] = [
    Row {
        names: &[
            "gfx1030", "gfx1031", "gfx1032", "gfx1033", "gfx1034", "gfx1035", "gfx1036",
        ],
        caps: Caps {
            wave: 32,
            dot2_f16: true,
            dot2_bf16: false,
            sdot4: true,
            sdot8: true,
            matrix: Matrix::None,
            act: Act::F16,
            dot2_signed_zero: false,
            generation: Generation::Rdna2,
        },
    },
    Row {
        names: &["gfx1100", "gfx1101", "gfx1102", "gfx1103"],
        caps: Caps {
            wave: 32,
            dot2_f16: true,
            dot2_bf16: true,
            sdot4: true,
            sdot8: true,
            matrix: Matrix::Wmma11,
            act: Act::Bf16,
            dot2_signed_zero: false,
            generation: Generation::Rdna3,
        },
    },
    Row {
        names: &["gfx1150", "gfx1151", "gfx1152", "gfx1153"],
        caps: Caps {
            wave: 32,
            dot2_f16: true,
            dot2_bf16: true,
            sdot4: true,
            sdot8: true,
            matrix: Matrix::Wmma11,
            act: Act::Bf16,
            dot2_signed_zero: true,
            generation: Generation::Rdna3_5,
        },
    },
    Row {
        names: &["gfx1200", "gfx1201"],
        caps: Caps {
            wave: 32,
            dot2_f16: true,
            dot2_bf16: true,
            sdot4: true,
            sdot8: true,
            matrix: Matrix::Wmma12,
            act: Act::Bf16,
            dot2_signed_zero: false,
            generation: Generation::Rdna4,
        },
    },
];

impl Caps {
    /// The caps of `name` ("gfx1030", "gfx1151:xnack-" ...), or None for a GPU
    /// outside the table.
    ///
    /// Upstream: `caps.zig:21  pub fn of`.
    pub fn of(name: &str) -> Option<Caps> {
        let end = name.find(':').unwrap_or(name.len());
        let stem = &name[..end];
        for row in &TABLE {
            for n in row.names {
                if *n == stem {
                    return Some(row.caps);
                }
            }
        }
        None
    }

    /// The gfx names of `generation`, in table order.
    ///
    /// Upstream: `caps.zig:30  pub fn names`.
    pub fn names(generation: Generation) -> &'static [&'static str] {
        for row in &TABLE {
            if row.caps.generation == generation {
                return row.names;
            }
        }
        unreachable!("a generation has a row");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors caps.zig:46: each generation gets its instructions.
    #[test]
    fn each_generation_gets_its_instructions() {
        let rdna2 = Caps::of("gfx1030").expect("rdna2");
        assert!(rdna2.dot2_f16 && !rdna2.dot2_bf16);
        assert_eq!(rdna2.matrix, Matrix::None);
        assert_eq!(rdna2.act, Act::F16);
        let rdna3 = Caps::of("gfx1100").expect("rdna3");
        assert!(rdna3.dot2_bf16);
        assert_eq!(rdna3.matrix, Matrix::Wmma11);
        assert_eq!(rdna3.act, Act::Bf16);
        assert_eq!(
            Caps::of("gfx1151:xnack-").expect("rdna3.5").generation,
            Generation::Rdna3_5
        );
        assert_eq!(Caps::of("gfx1201").expect("rdna4").matrix, Matrix::Wmma12);
        assert!(Caps::of("gfx1152").expect("rdna3.5").dot2_signed_zero);
        assert!(!Caps::of("gfx1201").expect("rdna4").dot2_signed_zero);
        assert!(!rdna2.dot2_signed_zero && !rdna3.dot2_signed_zero);
        for row in &TABLE {
            assert_eq!(row.caps.wave, 32);
        }
    }

    /// Mirrors caps.zig:58: names outside the table are refused.
    #[test]
    fn names_outside_the_table_are_refused() {
        for name in [
            "gfx1010", "gfx1037", "gfx1104", "gfx1202", "gfx906", "gfx90a", "gfx", "", "sm_90",
            "gfx11000",
        ] {
            assert_eq!(Caps::of(name), None, "{name:?}");
        }
        assert_eq!(Caps::of("gfx1100:xnack+"), Caps::of("gfx1100"));
    }

    /// Mirrors caps.zig:63: every name is in exactly one generation.
    #[test]
    fn every_name_is_in_exactly_one_generation() {
        let generations = [
            Generation::Rdna2,
            Generation::Rdna3,
            Generation::Rdna3_5,
            Generation::Rdna4,
        ];
        let mut count: usize = 0;
        for g in generations {
            for n in Caps::names(g) {
                assert_eq!(Caps::of(n).expect("a listed name").generation, g);
                count += 1;
            }
        }
        assert_eq!(count, 17);
    }
}
