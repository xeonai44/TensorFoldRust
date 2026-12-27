//! The pool on the GPU is out of scope for the host port: the device buffers,
//! streams, events and page-store vtable of `device.zig` need a CUDA driver.
//! What stays host-testable is the carveout's first-fit byte accounting
//! (`carvedBytes`, no pool allocated).
//!
//! Port of the pure part of `zig/src/families/deepseek_v41/kv/device.zig`
//! (`carvedBytes`, lines 88-102; test at line 245). Gap: `DevicePool.init`,
//! `syncTables`, `view`, `read`/`write`/`copyPage`, fences and `publish` are
//! CUDA device code with no host mirror.

use tensorfold_core::session_pool::{Family, Pool};

use crate::kv_placement::Spans;

/// A family's device tensor in bytes: its pages (`familyTensorPages`) of its
/// page size.
///
/// Upstream: `device.zig:88  fn tensorLen`.
#[must_use]
pub fn tensor_len(pool: &Pool<'_>, f: &Family<'_>) -> u64 {
    u64::from(pool.book.family_tensor_pages(*f)) * f.page_bytes(pool.book.page)
}

/// Bytes of `pool` that `DevicePool.init` would place in `carve`: its
/// first-fit placement, run on a copy of the spans.
///
/// Upstream: `device.zig:93  pub fn carvedBytes`.
#[must_use]
pub fn carved_bytes(pool: &Pool<'_>, carve: Option<&Spans>) -> u64 {
    let Some(c) = carve else {
        return 0;
    };
    let mut spans = c.clone();
    let mut n: u64 = 0;
    for f in pool.layout.families {
        let len = tensor_len(pool, f);
        if let Ok(len) = usize::try_from(len)
            && spans.take(len).is_some()
        {
            n += u64::try_from(len).unwrap_or(u64::MAX);
        }
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_core::session_pool::{Layout, Pool};

    /// Mirrors `device.zig:245`: the pool's families go to the display
    /// carveout first-fit, in family order, and the spans are not touched.
    #[test]
    fn carveout_first_fit_in_family_order() {
        let fams = [
            Family { name: "comp.L2", ratio: 1, row_bytes: 584, split: true },
            Family { name: "index_k.L2", ratio: 1, row_bytes: 132, split: true },
            Family { name: "comp.L8", ratio: 1, row_bytes: 584, split: true },
            Family { name: "index_k.L8", ratio: 1, row_bytes: 132, split: true },
        ];
        let pool = Pool::init(Layout { families: &fams, page: 256 }, 16 * 256, 2, 0).unwrap();
        // rank 0 of two: 8 local pages + the local null + the discard page = 10
        // pages a family tensor
        let comp: u64 = 10 * 256 * 584;
        let ik: u64 = 10 * 256 * 132;
        assert_eq!(carved_bytes(&pool, None), 0);
        let c = Spans::new(usize::try_from(comp + ik + ik + 4096).unwrap());
        // comp.L2 and index_k.L2 fit; comp.L8 does not and goes to device
        // memory; index_k.L8 takes the room after them
        assert_eq!(carved_bytes(&pool, Some(&c)), comp + ik + ik);
        assert_eq!(c, Spans::new(usize::try_from(comp + ik + ik + 4096).unwrap()));
        let full = Spans::new(usize::try_from(2 * comp + 2 * ik).unwrap());
        assert_eq!(carved_bytes(&pool, Some(&full)), 2 * comp + 2 * ik);
        let tiny = Spans::new(usize::try_from(ik - 1).unwrap());
        assert_eq!(carved_bytes(&pool, Some(&tiny)), 0);
    }
}
