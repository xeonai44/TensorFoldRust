//! Prompt chunks' routed experts at a width but 4/64: `qmmw_nax`'s
//! sorted-expert gathers compiled per (bits, group).
//!
//! Port of the host selection half of `zig/src/families/nemotron/prefill_w.zig`
//! (53 lines). Upstream's `compile` builds Metal pipelines from the
//! `flashnext_qmmw` source and its device-only test; the gather descriptors
//! and `missing`/`of` selection are host-testable.

/// The three sorted-expert gather kernel names, one per tile width
/// (upstream `prefill_w.zig:20`).
pub const TILE_NAMES: [&str; 3] = [
    "tf_gather_qmmw_nax_32",
    "tf_gather_qmmw_nax_64",
    "tf_gather_qmmw_nax_128",
];

/// Rows a tile handles, matching `TILE_NAMES`.
pub const TILE_ROWS: [u32; 3] = [32, 64, 128];

/// `qmmw_nax` at one width: the sorted-expert gathers of 32, 64 and 128 rows
/// a tile. Upstream holds `[3]mtl.Pipeline`; the host record is the width.
///
/// Upstream: `prefill_w.zig:9  pub const Gathers`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gathers {
    pub bits: u8,
    pub group: u16,
}

impl Gathers {
    #[must_use]
    pub fn new(bits: u8, group: u16) -> Gathers {
        Gathers { bits, group }
    }
}

/// A routed expert width (upstream `row_projection.Experts.one`'s bits and
/// group).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertsWidth {
    pub bits: u8,
    pub group: u16,
}

/// `flashnext_qmmw`'s body (upstream `sources.flashnext_qmmw`).
pub const QMMW_NAX: &str = include_str!("../../../kernels/metal/prefill/qmmw_nax.metal");

/// The host half of `compile` (prefill_w.zig:12): the width-general prompt
/// source with `WB`/`WG` defined first by `core.qmmw_source`.
///
/// Upstream: `prefill_w.zig:12  pub fn compile` (source half).
#[must_use]
pub fn prepared_body(bits: u8, group: u16) -> Vec<u8> {
    tensorfold_core::qmmw_source::source(QMMW_NAX.as_bytes(), bits, group)
}

/// Every width the routed experts take but 4/64, each compiled once (`have`
/// lists those already built).
///
/// Upstream: `prefill_w.zig:32  pub fn missing`.
#[must_use]
pub fn missing(have: &[Gathers], x: ExpertsWidth) -> bool {
    !have
        .iter()
        .any(|g| g.bits == x.bits && g.group == x.group)
}

/// The gathers at the experts' width, or None when none was compiled for it.
///
/// Upstream: `prefill_w.zig:38  pub fn of`.
#[must_use]
pub fn of(all: &[Gathers], x: ExpertsWidth) -> Option<Gathers> {
    all.iter()
        .copied()
        .find(|g| g.bits == x.bits && g.group == x.group)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Adapted from prefill_w.zig:48 ("qmmw_nax compiles at a routed width
    /// Nemotron's oQ checkpoints use"): the upstream test creates a Metal
    /// device and compiles three pipelines; no device launch is performed in
    /// the port, so this pins the width selection and tile table instead.
    #[test]
    fn qmmw_nax_gathers_select_a_routed_width() {
        assert_eq!(
            ["tf_gather_qmmw_nax_32", "tf_gather_qmmw_nax_64", "tf_gather_qmmw_nax_128"],
            TILE_NAMES
        );
        assert_eq!([32, 64, 128], TILE_ROWS);
        let oq = ExpertsWidth { bits: 6, group: 64 };
        let mut have: Vec<Gathers> = Vec::new();
        assert!(missing(&have, oq));
        have.push(Gathers::new(6, 64));
        assert!(!missing(&have, oq));
        assert_eq!(Some(Gathers::new(6, 64)), of(&have, oq));
        assert_eq!(None, of(&have, ExpertsWidth { bits: 8, group: 32 }));
        assert!(missing(&have, ExpertsWidth { bits: 8, group: 32 }));
        assert!(missing(&have, ExpertsWidth { bits: 6, group: 32 }));
    }

    /// Adapted from prefill_w.zig:48: the upstream test compiles the source on
    /// a Metal device; the host half pins the prepared source at the oQ
    /// width (defines first, three gather entry points present).
    #[test]
    fn adapted_qmmw_nax_source_is_prepared_at_a_routed_width() {
        let body = prepared_body(6, 64);
        assert!(body.starts_with(b"#define WB 6\n#define WG 64\n"));
        let text = std::str::from_utf8(&body).unwrap();
        assert!(text.contains("tf_gather_qmmw_nax_##BM"));
        for tile in TILE_ROWS {
            assert!(text.contains(&format!("TF_GATHERW({tile})")));
        }
        assert!(TILE_NAMES.iter().all(|n| n.starts_with("tf_gather_qmmw_nax_")));
    }
}
