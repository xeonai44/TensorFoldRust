//! An HTTP request owns its snapshot even if the loaded engine parks
//! immediately after the copy.
//!
//! Port of `zig/src/core/benchmark_info.zig` (10 lines).

/// The benchmark fields an HTTP request keeps (upstream
/// benchmark_info.zig:3 Snapshot; the group is owned).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Snapshot {
    pub ranks: Option<u32>,
    pub group: Option<String>,
}

/// The info a snapshot copies from (upstream's `anytype`).
pub trait BenchmarkInfo {
    fn benchmark_ranks(&self) -> Option<u32>;
    fn benchmark_group(&self) -> Option<&str>;
}

impl Snapshot {
    /// The request's own copy (upstream benchmark_info.zig:7 copy).
    pub fn copy(info: &impl BenchmarkInfo) -> Snapshot {
        Snapshot {
            ranks: info.benchmark_ranks(),
            group: info.benchmark_group().map(str::to_string),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_snapshot_owns_its_group() {
        struct I;
        impl BenchmarkInfo for I {
            fn benchmark_ranks(&self) -> Option<u32> {
                Some(4)
            }
            fn benchmark_group(&self) -> Option<&str> {
                Some("lab")
            }
        }
        let s = Snapshot::copy(&I);
        assert_eq!(s, Snapshot { ranks: Some(4), group: Some("lab".into()) });
    }
}
