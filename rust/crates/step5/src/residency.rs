//! Step-5's one initial residency inventory and warm-target selection.
//!
//! Port of `zig/src/families/step5/residency.zig` (26 lines): the buffer order
//! `hold` passes to `Resident.hold` (checkpoint shards, MoE router buffers, the
//! decode and prompt scratches, then the vision tower's three buffers when
//! loaded), the set name and the resident/queue warm target. Metal residency
//! hooks (`Resident.hold`, `follow`, `target`, `deinit`, `setResident`) need a
//! device and stay gaps.

/// The residency set's name.
///
/// Upstream: `residency.zig:16  Resident.hold(..., "step5")`.
pub const NAME: &str = "step5";

/// One buffer in `hold`'s initial inventory, in append order.
///
/// Upstream: `residency.zig:7  pub fn hold`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Slot {
    /// Checkpoint shard `n`.
    Shard(usize),
    /// The MoE router buffer of layer `n` (main stack and MTP layers).
    Router(usize),
    /// The decode scratch.
    Scratch,
    /// The prompt scratch.
    Prompt,
    /// The vision tower's owned weight buffer.
    VisionOwned,
    /// The vision tower's scratch buffer.
    VisionScratch,
    /// The vision tower's patch buffer.
    VisionPatches,
}

/// The inventory `hold` passes to `Resident.hold`: every checkpoint shard in
/// order, every MoE layer's router (in layer order), the decode scratch, the
/// prompt scratch and, with a vision tower, its owned/scratch/patches buffers.
///
/// Upstream: `residency.zig:7  pub fn hold`.
#[must_use]
pub fn inventory(shard_count: usize, moe_layers: &[usize], vision: bool) -> Vec<Slot> {
    let mut list =
        Vec::with_capacity(shard_count + moe_layers.len() + 2 + if vision { 3 } else { 0 });
    for n in 0..shard_count {
        list.push(Slot::Shard(n));
    }
    for &n in moe_layers {
        list.push(Slot::Router(n));
    }
    list.push(Slot::Scratch);
    list.push(Slot::Prompt);
    if vision {
        list.push(Slot::VisionOwned);
        list.push(Slot::VisionScratch);
        list.push(Slot::VisionPatches);
    }
    list
}

/// Where a decode draws after `hold`: the resident set's target when one was
/// held, otherwise the model queue's own warm state.
///
/// Upstream: `residency.zig:17  h.warm = if (h.resident) ...`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Warm {
    Resident,
    Queue,
}

/// Upstream: `residency.zig:17  h.warm`.
#[must_use]
pub fn warm(held: bool) -> Warm {
    if held { Warm::Resident } else { Warm::Queue }
}

/// What a resident handle reports back after `drop`: nothing resident, warm on
/// the queue.
///
/// Upstream: `residency.zig:20  pub fn drop`.
#[must_use]
pub fn dropped() -> Warm {
    Warm::Queue
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: the inventory lists shards, then MoE routers in layer order,
    /// both scratches, and the vision tower's three buffers last; the set name
    /// is "step5" (`residency.zig:7`-`:18`).
    #[test]
    fn port_added_inventory_orders_shards_routers_scratches_and_vision() {
        assert_eq!(NAME, "step5");
        assert_eq!(
            inventory(2, &[0, 3, 7], false),
            vec![
                Slot::Shard(0),
                Slot::Shard(1),
                Slot::Router(0),
                Slot::Router(3),
                Slot::Router(7),
                Slot::Scratch,
                Slot::Prompt,
            ]
        );
        assert_eq!(
            inventory(1, &[1], true),
            vec![
                Slot::Shard(0),
                Slot::Router(1),
                Slot::Scratch,
                Slot::Prompt,
                Slot::VisionOwned,
                Slot::VisionScratch,
                Slot::VisionPatches,
            ]
        );
        assert_eq!(inventory(0, &[], false), vec![Slot::Scratch, Slot::Prompt]);
    }

    /// Port-added: held sets warm on the resident target; unheld and dropped
    /// sets warm on the model queue (`residency.zig:17`-`:25`).
    #[test]
    fn port_added_warm_target_follows_residency() {
        assert_eq!(warm(true), Warm::Resident);
        assert_eq!(warm(false), Warm::Queue);
        assert_eq!(dropped(), Warm::Queue);
    }
}
