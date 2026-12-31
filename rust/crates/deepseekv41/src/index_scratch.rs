//! Index scratch bounds for intermediate starts and ragged row counts.
//!
//! Port of `zig/src/families/deepseek_v41/index_scratch.zig` (44 lines):
//! [`plan`] enlarges the reachable `ix.*` roles of a buffer [`Plan`] for a
//! row block starting anywhere in [`Options::limit`], with every possible
//! row-block position, candidate positions and streamed top-k scratch.
//!
//! Labelled adaptations: upstream's `comptime tag: []const u8` becomes a
//! `&str` role prefix; `p.sizes.getOrPut`'s allocation failure is infallible
//! in Rust, so the `Result` is kept only for signature parity with
//! [`Plan::add`]'s upstream error set. The regression walks in
//! `index_scratch_test.zig` drive the unported prefill emitters and stay
//! documented gaps; one port-added walk covers [`plan`]'s role, bound and
//! existing-entry arithmetic.

use crate::block::Options;
use crate::buffers::{Error, Plan};
use crate::config::Config;
use crate::longpf;

/// Dispatch samples seed reachable branches; enlarge their roles and include
/// every possible row-block position (`index_scratch.zig:10  pub fn plan`).
///
/// # Errors
/// [`Error::OutOfMemory`] never in practice (allocation failure only upstream).
pub fn plan(p: &mut Plan, rows: u32, o: Options, cfg: &Config, tag: &str) -> Result<(), Error> {
    // Ratio one bounds every compressed layer, including a row block's end.
    let keys = (o.limit + i64::from(rows)).max(1);
    let topk = i64::from(cfg.index_topk);
    let step = longpf::plan(i64::from(rows), keys, topk).min(16);
    let count = (i64::from(rows) + step - 1).div_euclid(step);
    for j in 0..count {
        let role = format!("L.{tag}ix.pos{j}");
        let size = p.sizes.entry(role).or_insert(0);
        *size = (*size).max(4);
    }
    let candidate_keys = i64::from(cfg.candidate_blocks) * i64::from(cfg.candidate_block_size);
    let nk = keys.max(candidate_keys);
    // Materialised rows use budget/12 elements, with a minimum block of 16 rows.
    let elements = (o.index_budget.div_euclid(12)).max(16 * nk);
    // Reindex additionally holds candidate positions, so its row budget divides by 16.
    let candidate_elements = (o.index_budget.div_euclid(16)).max(16 * candidate_keys);
    let stream_bytes = longpf::BUDGET.max(longpf::splits(keys) * 2 * topk * 8);
    let block = i64::from(cfg.candidate_block_size);
    let sizes = [
        (format!("L.{tag}ix.scores"), elements * 4),
        (
            format!("L.{tag}ix.keys"),
            (elements * 8).max(stream_bytes.div_euclid(2)),
        ),
        (format!("L.{tag}ix.ckeys"), candidate_elements * 4),
        (
            format!("L.{tag}ix.bkeys"),
            (elements.div_euclid(block) + i64::from(rows)) * 8,
        ),
        (format!("L.{tag}ix.stream"), stream_bytes),
    ];
    for (name, bytes) in sizes {
        if let Some(size) = p.sizes.get_mut(&name) {
            *size = (*size).max(bytes as u64);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: only existing roles grow, with the exact bounds and tag
    /// names for a decode-sized launch and a K4 row block.
    #[test]
    fn port_added_plan_bounds_ragged_and_existing_roles() {
        let cfg = Config::default();
        let rows: u32 = 2048;
        let o = Options {
            limit: 299_008,
            index_budget: 64 << 20,
            ..Options::default()
        };
        let keys = (o.limit + i64::from(rows)).max(1);
        let topk = i64::from(cfg.index_topk);
        let step = longpf::plan(i64::from(rows), keys, topk).min(16);
        let count = (i64::from(rows) + step - 1).div_euclid(step) as usize;
        assert!(count > 0);
        let candidate_keys = i64::from(cfg.candidate_blocks) * i64::from(cfg.candidate_block_size);
        let nk = keys.max(candidate_keys);
        let elements = (o.index_budget.div_euclid(12)).max(16 * nk);
        let candidate_elements = (o.index_budget.div_euclid(16)).max(16 * candidate_keys);
        let stream_bytes = longpf::BUDGET.max(longpf::splits(keys) * 2 * topk * 8);

        for tag in ["", "k4~b~"] {
            let mut p = Plan::default();
            // Pre-seed some roles (one smaller, one larger than the plan) and
            // leave the rest absent: absent roles must stay absent.
            p.sizes.insert(format!("L.{tag}ix.scores"), 1);
            p.sizes.insert(format!("L.{tag}ix.stream"), u64::MAX);
            p.sizes.insert(format!("L.{tag}ix.pos0"), 1);
            plan(&mut p, rows, o, &cfg, tag).unwrap();
            for j in 0..count {
                assert_eq!(4, p.sizes[&format!("L.{tag}ix.pos{j}")]);
            }
            assert_eq!((elements * 4) as u64, p.sizes[&format!("L.{tag}ix.scores")]);
            assert_eq!(u64::MAX, p.sizes[&format!("L.{tag}ix.stream")]);
            assert!(!p.sizes.contains_key(&format!("L.{tag}ix.keys")));
            assert!(!p.sizes.contains_key(&format!("L.{tag}ix.ckeys")));
            assert!(!p.sizes.contains_key(&format!("L.{tag}ix.bkeys")));

            // Seed every size role and check the exact planned maxima.
            let roles = [
                ("ix.scores", elements * 4),
                ("ix.keys", (elements * 8).max(stream_bytes.div_euclid(2))),
                ("ix.ckeys", candidate_elements * 4),
                (
                    "ix.bkeys",
                    (elements.div_euclid(i64::from(cfg.candidate_block_size)) + i64::from(rows))
                        * 8,
                ),
                ("ix.stream", stream_bytes),
            ];
            let mut full = Plan::default();
            for (suffix, _) in roles {
                full.sizes.insert(format!("L.{tag}{suffix}"), 0);
            }
            plan(&mut full, rows, o, &cfg, tag).unwrap();
            for (suffix, want) in roles {
                assert_eq!(want as u64, full.sizes[&format!("L.{tag}{suffix}")]);
            }
        }
    }
}
