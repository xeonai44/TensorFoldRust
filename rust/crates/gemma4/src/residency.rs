//! The served Gemma owners share one initial inventory and clear every
//! callback before their set is destroyed.
//!
//! Port of `zig/src/families/gemma4/residency.zig` (46 lines) — the host
//! inventory order. The Metal `Resident` hold, follow hook and warm target
//! stay device-bound gaps.

/// The residency set's label (residency.zig:29 `"gemma4"`).
pub const NAME: &str = "gemma4";

/// A drafter's buffers in the shared set (residency.zig:17-27): both the
/// DFlash draft and the MTP assistant append their owned weights, their
/// fields, the draft's attention partition and their projections.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DrafterBuffers {
    pub owned: Vec<u64>,
    pub fields: Vec<u64>,
    /// Only the draft has a separate attention partition (residency.zig:20).
    pub attention_part: Option<u64>,
    pub projections: Vec<u64>,
}

/// The served model's host inventory (residency.zig:7 `hold`'s `h`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Host {
    pub checkpoint: Vec<u64>,
    pub weights_owned: Vec<u64>,
    pub inv_sliding: u64,
    pub inv_global: u64,
    pub projections: Vec<u64>,
    pub scratch: Vec<u64>,
    pub prompt_scratch: Vec<u64>,
    pub draft: Option<DrafterBuffers>,
    pub assist: Option<DrafterBuffers>,
    pub vision: Vec<u64>,
}

/// The residency set's ordered buffer list (residency.zig:8-28): checkpoint
/// shards, owned weights, both inverse tables, projections, both scratches,
/// the draft, the assistant, then the vision tower's buffers.
#[must_use]
pub fn inventory(h: &Host) -> Vec<u64> {
    let mut list = Vec::new();
    list.extend_from_slice(&h.checkpoint);
    list.extend_from_slice(&h.weights_owned);
    list.push(h.inv_sliding);
    list.push(h.inv_global);
    list.extend_from_slice(&h.projections);
    list.extend_from_slice(&h.scratch);
    list.extend_from_slice(&h.prompt_scratch);
    if let Some(d) = &h.draft {
        list.extend_from_slice(&d.owned);
        list.extend_from_slice(&d.fields);
        if let Some(part) = d.attention_part {
            list.push(part);
        }
        list.extend_from_slice(&d.projections);
    }
    if let Some(d) = &h.assist {
        list.extend_from_slice(&d.owned);
        list.extend_from_slice(&d.fields);
        if let Some(part) = d.attention_part {
            list.push(part);
        }
        list.extend_from_slice(&d.projections);
    }
    list.extend_from_slice(&h.vision);
    list
}

/// The residency label (residency.zig:29).
#[must_use]
pub fn label() -> &'static str {
    NAME
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: the inventory joins weights, inverse tables, projections,
    /// scratches, draft, assistant and vision in upstream order
    /// (residency.zig:8-28).
    #[test]
    fn port_added_the_inventory_joins_weights_projections_scratch_drafters_and_vision_in_order() {
        let h = Host {
            checkpoint: vec![1],
            weights_owned: vec![2, 3],
            inv_sliding: 4,
            inv_global: 5,
            projections: vec![6],
            scratch: vec![7, 8],
            prompt_scratch: vec![9],
            draft: Some(DrafterBuffers {
                owned: vec![10],
                fields: vec![11],
                attention_part: Some(12),
                projections: vec![13],
            }),
            assist: Some(DrafterBuffers {
                owned: vec![14],
                fields: vec![15],
                attention_part: None,
                projections: vec![16],
            }),
            vision: vec![17, 18],
        };
        assert_eq!(
            inventory(&h),
            vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18]
        );
        let bare = Host {
            checkpoint: vec![],
            weights_owned: vec![],
            inv_sliding: 1,
            inv_global: 2,
            projections: vec![],
            scratch: vec![],
            prompt_scratch: vec![],
            draft: None,
            assist: None,
            vision: vec![],
        };
        assert_eq!(inventory(&bare), vec![1, 2]);
        assert_eq!(label(), "gemma4");
    }
}
