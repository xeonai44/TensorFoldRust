//! The row projection's narrow/wide cutover by chip: generation and tier,
//! a window width per code width.
//!
//! Port of `zig/src/core/row_cutover.zig` (118 lines).

/// The code widths the row kernels unpack.
pub const BIT_WIDTHS: [u8; 6] = [2, 3, 4, 5, 6, 8];

/// A chip's tier, from the Metal device's name ("Apple M5 Max"): GPU cores,
/// not the generation, decide the cutover (upstream row_cutover.zig:8 Tier).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tier {
    Base,
    Pro,
    Max,
    Ultra,
}

/// What the cutover is keyed on: the GPU generation and the tier its name
/// gives (None: none read) (upstream row_cutover.zig:11 Chip).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Chip {
    pub generation: u32,
    pub tier: Option<Tier>,
}

/// A device's chip: `Apple M<n>` is base, `Apple M<n> Pro|Max|Ultra` that
/// tier; any other name keys no tier (upstream row_cutover.zig:14 chipOf).
pub fn chip_of(generation: u32, name: &str) -> Chip {
    let mut words = name.split(' ').filter(|w| !w.is_empty());
    let apple = words.next().unwrap_or("");
    let model = words.next().unwrap_or("");
    let tier = words.next();
    let unknown = Chip {
        generation,
        tier: None,
    };
    if apple != "Apple"
        || model.len() < 2
        || !model.starts_with('M')
        || words.next().is_some()
    {
        return unknown;
    }
    if !model[1..].bytes().all(|c| c.is_ascii_digit()) {
        return unknown;
    }
    let Some(t) = tier else {
        return Chip {
            generation,
            tier: Some(Tier::Base),
        };
    };
    for (word, tier) in [("Pro", Tier::Pro), ("Max", Tier::Max), ("Ultra", Tier::Ultra)] {
        if t == word {
            return Chip {
                generation,
                tier: Some(tier),
            };
        }
    }
    unknown
}

/// The sentinel: the wide kernels lose at every window.
pub const NEVER: usize = usize::MAX;

/// One table row: the generation a tier's cutover is measured at, and the narrowest wide window a code
/// width (upstream row_cutover.zig:32 Cutover).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cutover {
    pub generation: u32,
    pub tier: Option<Tier>,
    pub wide_from: [usize; 6],
}

/// The table rows: tensor-unit chips, oldest first (upstream
/// row_cutover.zig:35 cutovers).
pub const CUTOVERS: [Cutover; 2] = [
    // M5 Ultra (the measurements), and every other M5 as before
    Cutover {
        generation: 17,
        tier: None,
        wide_from: [8; BIT_WIDTHS.len()],
    },
    // M5 Max: narrow wins
    Cutover {
        generation: 17,
        tier: Some(Tier::Max),
        wide_from: [32, NEVER, NEVER, NEVER, NEVER, NEVER],
    },
];

/// The table's cutover for a chip at a code width, or None before the first
/// tensor-unit generation (upstream row_cutover.zig:41 wideFrom).
pub fn wide_from(chip: Chip, bits: u8) -> Option<usize> {
    let b = BIT_WIDTHS.iter().position(|x| *x == bits)?;
    let mut out: Option<usize> = None;
    for c in CUTOVERS {
        if c.tier.is_none() && chip.generation >= c.generation {
            out = Some(c.wide_from[b]);
        }
    }
    for c in CUTOVERS {
        if c.tier.is_some() && c.tier == chip.tier && c.generation == chip.generation {
            out = Some(c.wide_from[b]);
        }
    }
    out
}

/// Whether a window of `rows` at code width `bits` takes the wide kernels,
/// by a table of a cutover each width (upstream row_cutover.zig:54 takes).
pub fn takes(wide_from: &[usize; BIT_WIDTHS.len()], bits: u8, rows: usize) -> bool {
    let Some(b) = BIT_WIDTHS.iter().position(|x| *x == bits) else {
        return false;
    };
    rows >= wide_from[b]
}

/// tf-row-cutover's key line: the device name it read, the chip it keys on
/// and the table's cutover at each width (upstream row_cutover.zig:60
/// keyLine).
pub fn key_line(name: &str, chip: Chip) -> String {
    let mut out = format!(
        "device \"{name}\", generation {}, tier {}, table cutover",
        chip.generation,
        match chip.tier {
            Some(Tier::Base) => "base",
            Some(Tier::Pro) => "pro",
            Some(Tier::Max) => "max",
            Some(Tier::Ultra) => "ultra",
            None => "unknown",
        }
    );
    for bits in BIT_WIDTHS {
        let from = wide_from(chip, bits).unwrap_or(NEVER);
        if from == NEVER {
            out.push_str(&format!(" q{bits}=never"));
        } else {
            out.push_str(&format!(" q{bits}={from}"));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cutover_table_covers_tensor_unit_generations_only_an_unlisted_chip_at_its_generations_as_before() {
        // upstream row_cutover.zig:70's test
        for bits in BIT_WIDTHS {
            for generation in [0u32, 13, 14, 15, 16] {
                assert_eq!(
                    wide_from(
                        Chip {
                            generation,
                            tier: Some(Tier::Max)
                        },
                        bits
                    ),
                    None
                );
            }
            for tier in [None, Some(Tier::Base), Some(Tier::Pro), Some(Tier::Ultra)] {
                assert_eq!(wide_from(Chip { generation: 17, tier }, bits), Some(8));
                assert_eq!(wide_from(Chip { generation: 18, tier }, bits), Some(8));
            }
            assert_eq!(
                wide_from(
                    Chip {
                        generation: 18,
                        tier: Some(Tier::Max)
                    },
                    bits
                ),
                Some(8)
            ); // a later Max: unmeasured
        }
    }

    #[test]
    fn an_m5_max_keeps_the_narrow_kernel_to_32_rows_at_2_bits_wide_only_at_32() {
        // upstream row_cutover.zig:81's test
        let max = chip_of(17, "Apple M5 Max");
        assert_eq!(max.tier, Some(Tier::Max));
        assert_eq!(wide_from(max, 2), Some(32));
        for bits in [3u8, 4, 5, 6, 8] {
            assert_eq!(wide_from(max, bits), Some(NEVER));
        }
        assert_eq!(wide_from(chip_of(17, "Apple M5 Ultra"), 4), Some(8)); // the Ultra's row as it was
    }

    #[test]
    fn the_chip_key_reads_the_tier_from_the_device_name_and_nothing_it_does_not_know() {
        // upstream row_cutover.zig:89's test
        assert_eq!(
            chip_of(17, "Apple M5 Ultra"),
            Chip {
                generation: 17,
                tier: Some(Tier::Ultra)
            }
        );
        assert_eq!(
            chip_of(17, "Apple M5 Pro"),
            Chip {
                generation: 17,
                tier: Some(Tier::Pro)
            }
        );
        assert_eq!(
            chip_of(17, "Apple M5 Max "),
            Chip {
                generation: 17,
                tier: Some(Tier::Max)
            }
        );
        assert_eq!(
            chip_of(17, "Apple M5"),
            Chip {
                generation: 17,
                tier: Some(Tier::Base)
            }
        );
        for name in [
            "Apple M5 Extreme",
            "Apple M5 Max (40-core)",
            "Apple Mx",
            "Apple A19 Pro",
            "AMD Radeon Pro",
            "Foo Max",
            "Apple Paravirtual device",
            "Some GPU",
            "",
        ] {
            assert_eq!(
                chip_of(17, name),
                Chip {
                    generation: 17,
                    tier: None
                },
                "{name}"
            );
        }
    }

    #[test]
    fn tf_row_cutover_prints_the_key_it_uses_and_the_tables_cutover_at_each_width() {
        // upstream row_cutover.zig:99's test
        assert_eq!(
            key_line("Apple M5 Max", chip_of(17, "Apple M5 Max")),
            "device \"Apple M5 Max\", generation 17, tier max, table cutover q2=32 q3=never q4=never q5=never q6=never q8=never"
        );
        assert_eq!(
            key_line("Apple M5 Ultra", chip_of(17, "Apple M5 Ultra")),
            "device \"Apple M5 Ultra\", generation 17, tier ultra, table cutover q2=8 q3=8 q4=8 q5=8 q6=8 q8=8"
        );
        assert_eq!(
            key_line("Apple M5 Max (40-core)", chip_of(16, "Apple M5 Max (40-core)")),
            "device \"Apple M5 Max (40-core)\", generation 16, tier unknown, table cutover q2=never q3=never q4=never q5=never q6=never q8=never"
        );
    }

    #[test]
    fn a_per_width_table_routes_each_code_width_by_its_own_cutover_as_an_m5_maxs_does() {
        // upstream row_cutover.zig:106's test
        let chip = chip_of(17, "Apple M5 Max");
        let max: [usize; 6] = std::array::from_fn(|i| wide_from(chip, BIT_WIDTHS[i]).unwrap());
        assert!(takes(&max, 2, 32)); // 2 bits: wide at 32
        assert!(!takes(&max, 2, 31));
        for bits in [3u8, 4, 5, 6, 8] {
            assert!(!takes(&max, bits, 32)); // the rest narrow at every width
        }
        let chip = chip_of(17, "Apple M5 Ultra");
        let ultra: [usize; 6] = std::array::from_fn(|i| wide_from(chip, BIT_WIDTHS[i]).unwrap());
        for bits in BIT_WIDTHS {
            assert!(takes(&ultra, bits, 8) && !takes(&ultra, bits, 7)); // the Ultra's 8, as before
        }
        assert!(!takes(&ultra, 7, 32)); // a width the kernels do not unpack takes none
    }
}
