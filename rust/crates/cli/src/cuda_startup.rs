//! Startup text reads the loaded pass size when a family returns one; other
//! families keep their static value.
//!
//! Port of `zig/src/native/cuda_startup.zig` (6 lines). Upstream's `format`
//! string is already realised by the startup line in
//! `crates/cli/src/serve_cuda.rs`; this module ports the `rows` policy.

/// A family's static prompt pass size.
pub trait Family {
    /// The family's declared pass size, used when the loaded engine has none.
    const PROMPT_ROWS: u32;
}

/// A loaded engine that may report its own pass size.
pub trait Loaded {
    /// The loaded pass size, when this family returns one.
    fn prompt_rows(&self) -> Option<u32>;
}

/// The pass rows: the loaded value when the family returns one, the family's
/// static value otherwise.
///
/// Upstream: `cuda_startup.zig:4  pub fn rows`.
pub fn rows<F: Family>(loaded: &impl Loaded) -> u32 {
    loaded.prompt_rows().unwrap_or(F::PROMPT_ROWS)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FlashNext;

    impl Family for FlashNext {
        const PROMPT_ROWS: u32 = 3072;
    }

    struct Nemotron;

    impl Family for Nemotron {
        const PROMPT_ROWS: u32 = 4096;
    }

    struct Dynamic(Option<u32>);

    impl Loaded for Dynamic {
        fn prompt_rows(&self) -> Option<u32> {
            self.0
        }
    }

    /// Mirrors cuda_startup_test.zig: the loaded size wins when the family
    /// returns one, and every other family keeps its declared value.
    #[test]
    fn the_loaded_pass_wins_only_when_returned() {
        assert_eq!(rows::<FlashNext>(&Dynamic(None)), 3072);
        assert_eq!(rows::<FlashNext>(&Dynamic(Some(4096))), 4096);
        assert_eq!(rows::<FlashNext>(&Dynamic(Some(16384))), 16384);
        assert_eq!(rows::<Nemotron>(&Dynamic(None)), 4096);
    }
}
