//! Hy4-flash kept states for the NVMe disk store: block-aligned parts, blank image and policy key.
//!
//! Port of `zig/src/families/hy4_flash/fp8/disk.zig` (174 lines). The host
//! planning surface is ported: `Words`, `probe_seed`, `policy_domain`,
//! `facts`, `policy`, `partsForModel` and the `rows_image.zig` `Part` validity
//! checks it is tested against. Device/backend bindings (`bind`, `driver`,
//! `stream`, `buffers`, `heldBytes`, `copyCustom`, `blank`, `save`, `drop`,
//! `wordsOf`, `setWords`) are CUDA/runtime hooks and omitted.
#![allow(non_upper_case_globals)]

use crate::fp8_cache::{index_row_bytes, mla_row_bytes_of};
use crate::fp8_config::Attention;
use crate::fp8_snap::SnapshotGeometry;

/// Upstream: `disk.zig:16  pub const Words`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Words {
    pub at: u64,
    pub active_layers: u64,
    pub kv8: u32,
    pub mrope_delta: i32,
}

/// Upstream: `disk.zig:18  pub const probe_seed`.
pub const probe_seed: u64 = 0x687934;
/// Upstream: `disk.zig:114  pub const policy_domain`.
pub const policy_domain: &str = "hy4-cuda-policy-v2";
/// Upstream: `rows_store.zig:20  pub const block_tokens`.
pub const block_tokens: u32 = 256;

/// Upstream: `core/rows_image.zig:6  pub const Part` (the fields disk/parts set).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ImagePart {
    pub bytes: u64,
    pub row: u32,
    pub per: u32,
    pub window: u32,
}

impl ImagePart {
    /// Upstream `core/rows_image.zig:8` default `.per = 1`.
    #[must_use]
    pub fn whole(bytes: u64) -> ImagePart {
        ImagePart {
            bytes,
            row: 0,
            per: 1,
            window: 0,
        }
    }

    #[must_use]
    pub fn rows(bytes: u64, row: u32) -> ImagePart {
        ImagePart {
            bytes,
            row,
            per: 1,
            window: 0,
        }
    }

    #[must_use]
    pub fn pooled(bytes: u64, row: u32, per: u32) -> ImagePart {
        ImagePart {
            bytes,
            row,
            per,
            window: 0,
        }
    }
}

/// Upstream: `core/rows_image.zig:110  pub fn imageBytes`.
#[must_use]
pub fn image_bytes(parts: &[ImagePart]) -> u64 {
    parts.iter().map(|p| p.bytes).sum()
}

/// Whether `parts` describe a state at `at` that blocks of `block` tokens can split (rows whole, pools inside a block).
///
/// Upstream: `core/rows_image.zig:117  pub fn valid`.
#[must_use]
pub fn valid(parts: &[ImagePart], at: u32, block: u32) -> bool {
    for p in parts {
        if p.row == 0 {
            continue;
        }
        if p.per == 0 || block % p.per != 0 || p.bytes % u64::from(p.row) != 0 {
            return false;
        }
        let rows = p.bytes / u64::from(p.row);
        if p.window > 0 && (p.per != 1 || rows != u64::from(at.min(p.window))) {
            return false;
        }
        if p.window == 0 {
            let want = u64::from(at / p.per);
            if rows < want || rows > want + 1 {
                return false;
            }
        }
    }
    true
}

/// Token history (`4 B/tok`), each indexed layer's MLA (`1152`), indexer (`256`) and 4:1 pool (`256`), sliding tails.
///
/// Upstream: `disk.zig:73  pub fn partsForModel`.
#[must_use]
pub fn parts_for_model(geo: &SnapshotGeometry, at: u32) -> Vec<ImagePart> {
    let mut out = Vec::new();
    if at == 0 || geo.layer_kinds.is_empty() {
        out.push(ImagePart::whole(geo.bytes(at)));
        return out;
    }
    let pos = u64::from(at);
    let rb = mla_row_bytes_of(geo.kv8) as u32;
    out.push(ImagePart::rows(pos * 4, 4));
    for &kind in &geo.layer_kinds {
        if kind == Attention::Indexed {
            out.push(ImagePart::rows(pos * u64::from(rb), rb));
            out.push(ImagePart::whole(
                pos % crate::fp8_pages::index_ratio as u64 * index_row_bytes as u64,
            ));
            let g_row = (crate::fp8_pages::index_dim * 2) as u32;
            out.push(ImagePart::pooled(
                (pos / crate::fp8_pages::index_ratio as u64) * u64::from(g_row),
                g_row,
                crate::fp8_pages::index_ratio as u32,
            ));
        } else {
            out.push(ImagePart::whole(
                pos.min(geo.window as u64) * u64::from(rb),
            ));
        }
    }
    out
}

/// Host view of the model fields `disk.facts` / `disk.policy` read.
///
/// Upstream: `disk.zig:108  pub fn facts`, `disk.zig:113  pub fn policy`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiskModel {
    pub active_layers: usize,
    pub n_indexed: usize,
    pub window: usize,
    pub world: usize,
    pub kv8: bool,
    pub engram_reader_present: bool,
}

/// KV layout facts beyond the probe: active layers, indexed count, sliding window, and TP world size.
///
/// Upstream: `disk.zig:108  pub fn facts`.
#[must_use]
pub fn facts(m: &DiskModel) -> [u64; 5] {
    [
        m.active_layers as u64,
        m.n_indexed as u64,
        m.window as u64,
        m.world as u64,
        u64::from(m.kv8),
    ]
}

/// Upstream: `disk.zig:113  pub fn policy`.
#[must_use]
pub fn policy(m: &DiskModel) -> [u64; 4] {
    [
        m.world as u64,
        m.active_layers as u64,
        u64::from(!m.engram_reader_present),
        u64::from(m.kv8),
    ]
}

/// Upstream `disk.zig:47  pub fn staging`: `256 << 20` bytes.
pub const fn staging_bytes() -> u64 {
    256 << 20
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fp8_config::{Config, Why, parse};

    fn release() -> Config {
        let mut why = Why::default();
        parse(
            std::str::from_utf8(include_bytes!("../fixtures/fp8_config.json")).expect("utf8"),
            &mut why,
        )
        .expect("release parses")
    }

    fn geometry(c: &Config, kv8: bool) -> SnapshotGeometry {
        SnapshotGeometry::new(kv8, c.window, c.kind[..c.layers].to_vec())
    }

    /// Upstream: `disk.zig:118  test "hy4 disk: parts are valid 256-token block images and match snap.bytes at every position"`.
    #[test]
    fn parts_are_valid_256_token_block_images_and_match_snap_bytes() {
        let c = release();
        let words = std::mem::size_of::<Words>() as u64;
        assert_eq!(words, 24);
        for kv8 in [false, true] {
            let geo = geometry(&c, kv8);
            for at in [
                0u32, 1, 3, 4, 255, 256, 511, 512, 1000, 4136, 65536, 131072, 524288, 1_048_576,
            ] {
                let mut list = vec![ImagePart::whole(words)];
                list.extend(parts_for_model(&geo, at));
                assert!(
                    valid(&list, at, block_tokens),
                    "invalid parts at {at} kv8={kv8}: {list:?}"
                );
                assert_eq!(words + geo.bytes(at), image_bytes(&list), "at {at} kv8={kv8}");
            }
        }
        assert!(geometry(&c, false).bytes(131_072) > (1 << 30)); // > 1 GiB past ~74K tokens (#14 item 2)
        assert!(geometry(&c, true).bytes(131_072) > (1 << 30)); // > 1 GiB past ~125K tokens under --kv-cache fp8
    }

    /// Upstream: `disk.zig:158  test "hy4 disk: changing TP world, active layers or Engram residency changes the policy key"`.
    #[test]
    fn changing_world_active_layers_or_engram_residency_changes_policy_key() {
        let c = release();
        let mut m = DiskModel {
            active_layers: 42,
            n_indexed: 12,
            window: c.window,
            world: 2,
            kv8: false,
            engram_reader_present: false,
        };
        let base_facts = facts(&m);
        let base_pol = policy(&m);
        m.world = 4;
        assert_ne!(base_facts, facts(&m));
        assert_ne!(base_pol, policy(&m));
        m.world = 2;
        m.active_layers = 12;
        assert_ne!(base_pol, policy(&m));
        m.active_layers = 42;
        assert_eq!(base_pol, policy(&m));
        m.engram_reader_present = true;
        assert_ne!(base_pol, policy(&m));
        assert_eq!(base_pol, [2, 42, 1, 0]);
        assert_eq!(base_facts, [42, 12, c.window as u64, 2, 0]);
        m.kv8 = true;
        assert_ne!(base_pol, policy(&m));
        assert_eq!(staging_bytes(), 268_435_456);
        assert_eq!(probe_seed, 0x687934);
        assert_eq!(policy_domain, "hy4-cuda-policy-v2");
    }

    /// Port-added: `valid` refusal paths and zero-position part image.
    #[test]
    fn port_added_valid_refusals() {
        assert!(valid(&[ImagePart::whole(16)], 0, 256));
        assert!(!valid(&[ImagePart::rows(300, 256)], 0, 256));
        assert!(!valid(&[ImagePart::pooled(300, 256, 4)], 4, 256)); // 300 % 256 != 0
        assert!(valid(&[ImagePart::pooled(512, 256, 4)], 4, 256)); // one partial pooled row allowed
        assert!(valid(&[ImagePart::pooled(256, 256, 4)], 4, 256));
        assert!(!valid(&[ImagePart::pooled(256, 256, 4)], 8, 256)); // rows=1 < 2
        assert!(!valid(&[ImagePart { bytes: 256, row: 256, per: 1, window: 512 }], 4, 256)); // rows 1 != min(4,512)
        assert!(valid(&[ImagePart { bytes: 4 * 256, row: 256, per: 1, window: 512 }], 4, 256));
        let geo = geometry(&release(), false);
        assert_eq!(parts_for_model(&geo, 0), vec![ImagePart::whole(16)]);
    }
}
