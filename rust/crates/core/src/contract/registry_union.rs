//! A family adds records only for symbols the common registry does not
//! already own.
//!
//! Port of `zig/src/core/contract/registry_union.zig` (24 lines).

/// One registry record: a launch's image and symbol.
pub trait Record {
    /// The shared library the symbol lives in.
    fn image(&self) -> &str;
    /// The symbol's name.
    fn symbol(&self) -> &str;
}

/// A CUDA record is owned by its launch's image and symbol.
impl Record for crate::contract::registry_shared_attention::CudaRecord {
    fn image(&self) -> &str {
        self.launch.image
    }

    fn symbol(&self) -> &str {
        self.launch.symbol
    }
}

fn has<R: Record>(prior: &[R], record: &R) -> bool {
    prior
        .iter()
        .any(|r| r.image() == record.image() && r.symbol() == record.symbol())
}

/// The records of `additional` whose image and symbol the common registry
/// does not already own, in `additional`'s order.
///
/// Upstream: `registry_union.zig:15  pub fn extra`.
pub fn extra<R: Record + Clone>(prior: &[R], additional: &[R]) -> Vec<R> {
    additional
        .iter()
        .filter(|r| !has(prior, r))
        .cloned()
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct Rec {
        launch: Launch,
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct Launch {
        image: &'static str,
        symbol: &'static str,
    }

    impl Record for Rec {
        fn image(&self) -> &str {
            self.launch.image
        }

        fn symbol(&self) -> &str {
            self.launch.symbol
        }
    }

    fn rec(image: &'static str, symbol: &'static str) -> Rec {
        Rec {
            launch: Launch { image, symbol },
        }
    }

    /// Upstream has no walk; the port pins that only image+symbol pairs
    /// absent from the prior registry are added, in order.
    #[test]
    fn only_unowned_symbols_are_added_in_order() {
        let prior = [rec("a.so", "k1"), rec("b.so", "k2")];
        let additional = [
            rec("a.so", "k1"),
            rec("a.so", "k2"),
            rec("b.so", "k2"),
            rec("c.so", "k3"),
        ];
        assert_eq!(
            extra(&prior, &additional),
            [rec("a.so", "k2"), rec("c.so", "k3")]
        );
        assert!(extra(&prior, &[]).is_empty());
        assert_eq!(extra(&[], &additional), additional);
    }
}
