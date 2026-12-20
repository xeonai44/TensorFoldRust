//! Optional immutable proposal routing; committed context alone controls
//! coverage, never target logits.
//!
//! Port of `zig/src/core/lanes/proposal_head.zig` (135 lines), the data half:
//! the map and the plan. The service and its draft routing land with the
//! stream's proposal surface.

use core::ffi::c_void;

/// The routing mode (proposal_head.zig:4).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    #[default]
    Legacy,
    Calibrated,
    Full,
}

/// What a plan may cover (proposal_head.zig:5).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Subset,
    Full,
    Paused,
}

/// Context rows the routing reads (proposal_head.zig:6).
pub const RECENT: usize = 16;

/// What the map (and the scorer) reads from a model-owned artifact
/// (upstream's `anytype`).
pub trait Artifact {
    /// The artifact's id table, logical order.
    fn ids(&self) -> &[u32];
    /// The artifact's generation fingerprint.
    fn fingerprint(&self) -> [u8; 32];
    /// The column a global id maps to, if any.
    fn column(&self, id: u32) -> Option<usize>;
    /// The global id of a column, if any.
    fn global(&self, at: usize) -> Option<u32>;
    /// Whether the artifact is the legacy (uncalibrated) form
    /// (proposal_head.zig:49).
    fn is_legacy(&self) -> bool;
    /// Whether `actual` is this artifact's model (proposal_head.zig:56).
    fn matches(&self, actual: &Self) -> bool
    where
        Self: Sized;
    /// Its vocabulary size (proposal_score.zig:54).
    fn vocab(&self) -> u32;
    /// Its hidden width (proposal_score.zig:54).
    fn hidden(&self) -> u32;
    /// Its quantization group (proposal_score.zig:54).
    fn group(&self) -> u32;
    /// Its weight format (proposal_score.zig:54).
    fn format(&self) -> &str;
    /// Its scale recipe (proposal_score.zig:54).
    fn scale_recipe(&self) -> &str;
}

/// A model artifact's id map, borrowed from it
/// (proposal_head.zig:9 Map).
#[derive(Clone, Copy, Debug)]
pub struct Map<'a> {
    pub ptr: *const c_void,
    pub ids: &'a [u32],
    pub fingerprint: [u8; 32],
    pub column_fn: fn(*const c_void, u32) -> Option<usize>,
    pub global_fn: fn(*const c_void, usize) -> Option<u32>,
}

impl PartialEq for Map<'_> {
    /// The same artifact, table and generation.
    fn eq(&self, other: &Self) -> bool {
        self.ptr == other.ptr && self.ids == other.ids && self.fingerprint == other.fingerprint
    }
}

impl Eq for Map<'_> {}

impl<'a> Map<'a> {
    /// The column of a global id (proposal_head.zig:15).
    #[must_use]
    pub fn column(&self, id: u32) -> Option<usize> {
        (self.column_fn)(self.ptr, id)
    }

    /// The global id of a column (proposal_head.zig:18).
    #[must_use]
    pub fn global(&self, at: usize) -> Option<u32> {
        (self.global_fn)(self.ptr, at)
    }

    /// The map of a live artifact, which must outlive it
    /// (proposal_head.zig:21).
    #[must_use]
    pub fn from<A: Artifact>(a: &'a A) -> Map<'a> {
        fn column<A: Artifact>(ptr: *const c_void, id: u32) -> Option<usize> {
            // SAFETY: the pointer is Map::from's live artifact, which the map
            // does not outlive.
            unsafe { (&*ptr.cast::<A>()).column(id) }
        }
        fn global<A: Artifact>(ptr: *const c_void, at: usize) -> Option<u32> {
            // SAFETY: as column.
            unsafe { (&*ptr.cast::<A>()).global(at) }
        }
        Map {
            ptr: a as *const A as *const c_void,
            ids: a.ids(),
            fingerprint: a.fingerprint(),
            column_fn: column::<A>,
            global_fn: global::<A>,
        }
    }
}

/// A routed plan (proposal_head.zig:36).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan<'a> {
    pub kind: Kind,
    pub vocab: u32,
    pub map: Option<Map<'a>>,
}

/// What a backend's proposal kernels can do (proposal_head.zig:37).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Capabilities {
    pub subset: bool,
    pub full: bool,
    pub ranks: u32,
}

impl Default for Capabilities {
    fn default() -> Self {
        Capabilities {
            subset: false,
            full: false,
            ranks: 1,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An artifact whose ids are a small permutation.
    struct Shuffled {
        ids: [u32; 4],
    }

    impl Artifact for Shuffled {
        fn ids(&self) -> &[u32] {
            &self.ids
        }
        fn fingerprint(&self) -> [u8; 32] {
            [7; 32]
        }
        fn column(&self, id: u32) -> Option<usize> {
            self.ids.iter().position(|x| *x == id)
        }
        fn global(&self, at: usize) -> Option<u32> {
            self.ids.get(at).copied()
        }
        fn is_legacy(&self) -> bool {
            true
        }
        fn matches(&self, actual: &Self) -> bool {
            self.ids == actual.ids
        }
        fn vocab(&self) -> u32 {
            self.ids.len() as u32
        }
        fn hidden(&self) -> u32 {
            8
        }
        fn group(&self) -> u32 {
            0
        }
        fn format(&self) -> &str {
            "bf16"
        }
        fn scale_recipe(&self) -> &str {
            "none"
        }
    }

    /// The map reaches the artifact's table both ways and carries its
    /// fingerprint (proposal_head.zig:9-25).
    #[test]
    fn the_map_reaches_the_artifacts_table_both_ways() {
        let a = Shuffled { ids: [3, 1, 0, 2] };
        let m = Map::from(&a);
        assert_eq!(m.ids, [3, 1, 0, 2]);
        assert_eq!(m.fingerprint, [7; 32]);
        assert_eq!(m.column(0), Some(2));
        assert_eq!(m.column(9), None);
        assert_eq!(m.global(0), Some(3));
        assert_eq!(m.global(9), None);
        let plan = Plan {
            kind: Kind::Subset,
            vocab: 4,
            map: Some(m),
        };
        assert_eq!(plan.map.unwrap().global(1), Some(1));
        assert_eq!(Capabilities::default().ranks, 1);
    }
}
