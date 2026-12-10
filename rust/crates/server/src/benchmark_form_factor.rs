//! Coarse Apple product families; raw product identifiers never become
//! receipt values.
//!
//! Port of `zig/src/server/benchmark_form_factor.zig` (74 lines). The product
//! table is converted exactly from the source text.

/// The coarse Apple product families (benchmark_form_factor.zig:4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FormFactor {
    MacMini,
    MacStudio,
    MacBookPro,
    MacBookAir,
    Imac,
    MacPro,
}

impl FormFactor {
    /// Every family, in the registry's order.
    pub const ALL: [FormFactor; 6] = [
        FormFactor::MacMini,
        FormFactor::MacStudio,
        FormFactor::MacBookPro,
        FormFactor::MacBookAir,
        FormFactor::Imac,
        FormFactor::MacPro,
    ];

    /// The receipt's label for the family (benchmark_form_factor.zig:11).
    pub fn label(self) -> &'static str {
        match self {
            FormFactor::MacMini => "Mac mini",
            FormFactor::MacStudio => "Mac Studio",
            FormFactor::MacBookPro => "MacBook Pro",
            FormFactor::MacBookAir => "MacBook Air",
            FormFactor::Imac => "iMac",
            FormFactor::MacPro => "Mac Pro",
        }
    }

    /// The family a receipt label names, or none
    /// (benchmark_form_factor.zig:22).
    pub fn from_label(value: &str) -> Option<FormFactor> {
        FormFactor::ALL.into_iter().find(|f| f.label() == value)
    }
}

struct Group {
    family: FormFactor,
    products: &'static [&'static str],
}

// https://support.apple.com's Apple silicon product pages
const GROUPS: [Group; 6] = [
    Group {
        family: FormFactor::MacMini,
        products: &[
            "Macmini9,1",
            "Mac14,3",
            "Mac14,12",
            "Mac16,10",
            "Mac16,11",
            "Mac17,16",
            "Mac18,5",
        ],
    },
    Group {
        family: FormFactor::MacStudio,
        products: &[
            "Mac13,1", "Mac13,2", "Mac14,13", "Mac14,14", "Mac15,14", "Mac16,9", "Mac17,14",
            "Mac17,15",
        ],
    },
    Group {
        family: FormFactor::MacBookPro,
        products: &[
            "MacBookPro17,1",
            "MacBookPro18,1",
            "MacBookPro18,2",
            "MacBookPro18,3",
            "MacBookPro18,4",
            "Mac14,5",
            "Mac14,6",
            "Mac14,7",
            "Mac14,9",
            "Mac14,10",
            "Mac15,3",
            "Mac15,6",
            "Mac15,7",
            "Mac15,8",
            "Mac15,9",
            "Mac15,10",
            "Mac15,11",
            "Mac16,1",
            "Mac16,5",
            "Mac16,6",
            "Mac16,7",
            "Mac16,8",
            "Mac17,2",
            "Mac17,6",
            "Mac17,7",
            "Mac17,8",
            "Mac17,9",
        ],
    },
    Group {
        family: FormFactor::MacBookAir,
        products: &[
            "MacBookAir10,1",
            "Mac14,2",
            "Mac14,15",
            "Mac15,12",
            "Mac15,13",
            "Mac16,12",
            "Mac16,13",
            "Mac17,3",
            "Mac17,4",
        ],
    },
    Group {
        family: FormFactor::Imac,
        products: &[
            "iMac21,1", "iMac21,2", "Mac15,4", "Mac15,5", "Mac16,2", "Mac16,3",
        ],
    },
    Group {
        family: FormFactor::MacPro,
        products: &["Mac14,8"],
    },
];

/// Exact, documented Apple silicon product IDs only; an unlisted product
/// remains unknown (benchmark_form_factor.zig:59).
pub fn from_product(product: &str) -> Option<FormFactor> {
    GROUPS
        .iter()
        .find(|g| g.products.contains(&product))
        .map(|g| g.family)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every label round-trips.
    #[test]
    fn every_label_round_trips() {
        for f in FormFactor::ALL {
            assert_eq!(FormFactor::from_label(f.label()), Some(f));
        }
        assert_eq!(FormFactor::from_label("Macintosh"), None);
    }

    /// The documented products map to their families and an unlisted one is
    /// unknown (benchmark_form_factor.zig:59).
    #[test]
    fn the_products_map_to_their_families() {
        assert_eq!(from_product("Mac16,11"), Some(FormFactor::MacMini));
        assert_eq!(from_product("Mac13,1"), Some(FormFactor::MacStudio));
        assert_eq!(from_product("MacBookPro18,1"), Some(FormFactor::MacBookPro));
        assert_eq!(from_product("MacBookAir10,1"), Some(FormFactor::MacBookAir));
        assert_eq!(from_product("Mac15,4"), Some(FormFactor::Imac));
        assert_eq!(from_product("Mac14,8"), Some(FormFactor::MacPro));
        assert_eq!(from_product("Mac99,99"), None);
    }

    /// The table's comptime invariant: a product maps to exactly one family
    /// (benchmark_form_factor.zig:64).
    #[test]
    fn a_product_maps_to_exactly_one_family() {
        for (i, g) in GROUPS.iter().enumerate() {
            for p in g.products {
                for (k, before) in GROUPS[..=i].iter().enumerate() {
                    let limit = if k == i { 0 } else { before.products.len() };
                    if k == i {
                        continue;
                    }
                    for old in &before.products[..limit] {
                        assert_ne!(p, old, "{p} maps twice");
                    }
                }
            }
        }
        // and every family has products
        for f in FormFactor::ALL {
            assert!(
                GROUPS
                    .iter()
                    .any(|g| g.family == f && !g.products.is_empty())
            );
        }
    }
}
