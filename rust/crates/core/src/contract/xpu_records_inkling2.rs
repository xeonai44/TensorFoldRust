//! Inkling 2's XPU attention launches: its image, the frozen baseline's and
//! the planted kernels, as ocloc builds them.
//!
//! Port of `zig/src/core/contract/xpu_records_inkling2.zig` (83 lines) and
//! its one inline walk (`:76`). No allocator or I/O: the record table is a
//! flat array and every launch uses the native zebin format.

use crate::contract::xpu_limits::{Format, XpuLaunch, XpuUsage};
use crate::contract::xpu_records::Record;

const NATIVE: Format = Format::Native;

const fn usage(threads: [u32; 3], slm: u32, sub_group: u32, grf: u32) -> XpuUsage {
    XpuUsage {
        threads,
        slm,
        sub_group,
        grf,
        spill: 0,
        private: 0,
    }
}

const fn launch(
    name: &'static str,
    symbol: &'static str,
    image: &'static str,
    threads: [u32; 3],
    slm: u32,
    sub_group: u32,
    grf: u32,
) -> XpuLaunch<'static> {
    XpuLaunch {
        name,
        symbol,
        image,
        format: NATIVE,
        threads,
        slm,
        sub_group,
        grf,
    }
}

/// One launch with its single BMG-G31 usage record.
///
/// Upstream: `xpu_records_inkling2.zig:10-73` table entries.
const fn rec(
    name: &'static str,
    symbol: &'static str,
    image: &'static str,
    threads: [u32; 3],
    slm: u32,
) -> Record {
    Record {
        launch: launch(name, symbol, image, threads, slm, 16, 256),
        usage: [usage(threads, slm, 16, 256)],
        compiled: true,
        later_pending: false,
    }
}

/// Every Inkling 2 and contract-probe XPU launch.
///
/// Upstream: `xpu_records_inkling2.zig:8  pub const records`.
pub const RECORDS: [Record; 16] = [
    rec(
        "inkling2 ink2_prep",
        "ink2_prep",
        "inkling2_attention",
        [16, 1, 1],
        0,
    ),
    rec(
        "inkling2 ink2_rel_table",
        "ink2_rel_table",
        "inkling2_attention",
        [256, 1, 1],
        0,
    ),
    rec(
        "inkling2 ink2_attn",
        "ink2_attn",
        "inkling2_attention",
        [128, 1, 1],
        6144,
    ),
    rec(
        "inkling2 ink2_attn_pq",
        "ink2_attn_pq",
        "inkling2_attention",
        [128, 1, 1],
        28672,
    ),
    rec(
        "inkling2 ink2_merge",
        "ink2_merge",
        "inkling2_attention",
        [128, 1, 1],
        0,
    ),
    rec(
        "inkling2 upstream ink2_prep",
        "ink2_prep",
        "contract_inkling2_upstream",
        [16, 1, 1],
        0,
    ),
    rec(
        "inkling2 upstream ink2_rel_table",
        "ink2_rel_table",
        "contract_inkling2_upstream",
        [256, 1, 1],
        0,
    ),
    rec(
        "inkling2 upstream ink2_attn",
        "ink2_attn",
        "contract_inkling2_upstream",
        [128, 1, 1],
        6144,
    ),
    rec(
        "inkling2 upstream ink2_attn_pq",
        "ink2_attn_pq",
        "contract_inkling2_upstream",
        [128, 1, 1],
        28672,
    ),
    rec(
        "inkling2 upstream ink2_merge",
        "ink2_merge",
        "contract_inkling2_upstream",
        [128, 1, 1],
        0,
    ),
    rec(
        "inkling2 planted ink2_attn with P cut to bf16 by truncation",
        "tf_ctl_ink2_attn_ptrunc",
        "contract_inkling2_controls",
        [128, 1, 1],
        6144,
    ),
    rec(
        "inkling2 planted ink2_attn summing a tile's 16-key blocks last to first",
        "tf_ctl_ink2_attn_kblock",
        "contract_inkling2_controls",
        [128, 1, 1],
        6144,
    ),
    rec(
        "contract probe log",
        "probe_log",
        "contract_probe",
        [16, 1, 1],
        0,
    ),
    rec(
        "contract probe rsqrt",
        "probe_rsqrt",
        "contract_probe",
        [16, 1, 1],
        0,
    ),
    rec(
        "inkling2 planted ink2_prep with the value norm taking 1 / native sqrt for rsqrt",
        "ink2_prep",
        "contract_inkling2_prep_rsqrt",
        [16, 1, 1],
        0,
    ),
    rec(
        "inkling2 planted ink2_prep with the clip taking the native sqrt",
        "ink2_prep",
        "contract_inkling2_prep_sqrt",
        [16, 1, 1],
        0,
    ),
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::xpu_records;

    /// Mirrors `xpu_records_inkling2.zig:76` test "the Inkling 2 launches of
    /// one symbol share their geometry: the live rig looks a launch up by
    /// symbol".
    #[test]
    fn inkling2_launches_of_one_symbol_share_their_geometry() {
        let all = xpu_records::records();
        for r in &RECORDS {
            for q in &all {
                if r.launch.symbol != q.launch.symbol {
                    continue;
                }
                assert_eq!(q.launch.threads, r.launch.threads);
                assert_eq!(q.launch.slm, r.launch.slm);
                assert_eq!(q.launch.sub_group, r.launch.sub_group);
            }
        }
    }
}
