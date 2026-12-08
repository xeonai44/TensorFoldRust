//! What an engine attests for the execution witness: its supported path
//! and a digest of its facts, or why it cannot.
//!
//! Port of `zig/src/core/engine_witness.zig` (28 lines).

/// Why a witness is unknown; the read endpoint names it (upstream
/// engine_witness.zig:4 Reason).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reason {
    Pending,
    UnsupportedPath,
    FeatureExcluded,
    Parked,
    Reloading,
    FilesChanged,
    HashFailed,
}

/// A supported path's label (at most 64 bytes, static) and the digest of
/// everything the engine binds for it (upstream engine_witness.zig:7
/// Known).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Known {
    pub path: &'static str,
    pub digest: [u8; 32],
}

/// The engine's attestation now: still hashing, known, or unknown with its
/// reason (upstream engine_witness.zig:10 Facts).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Facts {
    Pending,
    Unknown(Reason),
    Known(Known),
}

/// The engine's witness source (upstream engine_witness.zig:13 Source;
/// the fn pointers become the trait).
pub trait Source {
    /// The attestation now.
    fn facts(&self) -> Facts;
    /// Starts the engine's hashing (the server calls it once ready, and
    /// again per reload-published engine).
    fn start(&mut self) {}
    /// True when the engine attests an attached drafter on its supported
    /// path.
    fn drafter(&self) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fake(Option<Facts>);

    impl Source for Fake {
        fn facts(&self) -> Facts {
            self.0.unwrap_or(Facts::Pending)
        }
    }

    #[test]
    fn a_source_reads_its_facts_and_may_start_nothing() {
        // upstream carries no test in the file; the walk pins the record
        let mut s = Fake(None);
        assert_eq!(s.facts(), Facts::Pending);
        s.start();
        assert!(!s.drafter());
        let known = Known { path: "metal", digest: [7; 32] };
        let s = Fake(Some(Facts::Known(known)));
        assert_eq!(s.facts(), Facts::Known(known));
        assert_eq!(Reason::FilesChanged as usize, 5); // the ABI order
    }
}
