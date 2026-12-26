//! The host inventory Llama hands its Metal residency set: weights, tables
//! and scratches, the drafter's too, in upstream's append order.
//!
//! Port of `zig/src/families/llama/residency.zig` (40 lines). The Metal
//! `Resident` hold, follow hook and warm target stay device-bound gaps.

/// The residency set's label (residency.zig:26 `"llama"`).
pub const NAME: &str = "llama";

/// The drafter's buffers that join the target's set (residency.zig:19-25).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DrafterBuffers {
    pub checkpoint: Vec<u64>,
    pub inv: u64,
    pub tokens: u64,
    pub scratch: Vec<u64>,
    pub prompt: Vec<u64>,
}

/// The served model's host inventory (residency.zig:7 `hold`'s `h`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Host {
    pub checkpoint: Vec<u64>,
    pub tfq5_tables: Option<u64>,
    pub tfq5_buffers: Vec<u64>,
    pub inv: u64,
    pub scratch: Vec<u64>,
    pub prompt: Vec<u64>,
    pub drafter: Option<DrafterBuffers>,
}

/// The residency set's ordered buffer list (residency.zig:8-25): the
/// checkpoint's shards, the TFQ5 tables then buffers, the RoPE table, the
/// decode scratch, the prompt scratch, then the drafter's checkpoint, inv,
/// tokens, scratch and prompt.
#[must_use]
pub fn inventory(h: &Host) -> Vec<u64> {
    let mut list = Vec::new();
    list.extend_from_slice(&h.checkpoint);
    if let Some(t) = h.tfq5_tables {
        list.push(t);
    }
    list.extend_from_slice(&h.tfq5_buffers);
    list.push(h.inv);
    list.extend_from_slice(&h.scratch);
    list.extend_from_slice(&h.prompt);
    if let Some(d) = &h.drafter {
        list.extend_from_slice(&d.checkpoint);
        list.push(d.inv);
        list.push(d.tokens);
        list.extend_from_slice(&d.scratch);
        list.extend_from_slice(&d.prompt);
    }
    list
}

/// Whether the host would hold a residency set at all (residency.zig:26
/// may return null; the target and follow hooks are then left unset).
#[must_use]
pub fn has_set(held: bool) -> bool {
    held
}

/// The residency label (residency.zig:26).
#[must_use]
pub fn label() -> &'static str {
    NAME
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: the inventory joins the checkpoint, optional TFQ5 store,
    /// inverse table, scratches and the drafter's buffers in upstream order
    /// (residency.zig:8-25).
    #[test]
    fn port_added_the_inventory_joins_weights_tfq5_scratch_and_drafter_in_order() {
        let h = Host {
            checkpoint: vec![1, 2],
            tfq5_tables: Some(3),
            tfq5_buffers: vec![4, 5],
            inv: 6,
            scratch: vec![7, 8],
            prompt: vec![9],
            drafter: Some(DrafterBuffers {
                checkpoint: vec![10],
                inv: 11,
                tokens: 12,
                scratch: vec![13],
                prompt: vec![14, 15],
            }),
        };
        assert_eq!(inventory(&h), vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]);
        let plain = Host {
            checkpoint: vec![1],
            tfq5_tables: None,
            tfq5_buffers: vec![],
            inv: 2,
            scratch: vec![3],
            prompt: vec![4],
            drafter: None,
        };
        assert_eq!(inventory(&plain), vec![1, 2, 3, 4]);
        assert_eq!(label(), "llama");
        assert!(has_set(true) && !has_set(false));
    }
}
