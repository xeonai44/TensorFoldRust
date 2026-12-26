//! One initial inventory and a stable follow hook for every served MiniMax-M3
//! cache and saved state.
//!
//! Port of `zig/src/families/minimax_m3/residency.zig` (25 lines): the host
//! inventory and warm-target selection. The Metal residency set itself
//! (`Resident.hold`, `follow`, `target`, `deinit`) needs a device and stays a
//! gap.

/// One buffer in the initial residency inventory, in the order `hold` lists it:
/// the checkpoint's shards, the vision tower's two buffers, then the decode and
/// prompt scratches.
///
/// Upstream: `residency.zig:7  pub fn hold` (its append order).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Slot {
    /// Checkpoint shard `n`.
    Shard(usize),
    /// Vision tower buffer `n` (stacked weights, scratch).
    Vision(usize),
    /// The decode scratch.
    Scratch,
    /// The prompt scratch.
    Prompt,
}

/// The inventory `hold` passes to `Resident.hold`: every shard, the vision
/// tower's buffers when loaded, the decode scratch and the prompt scratch.
///
/// Upstream: `residency.zig:7  pub fn hold`.
#[must_use]
pub fn inventory(shard_count: usize, vision: bool) -> Vec<Slot> {
    let mut list = Vec::with_capacity(shard_count + if vision { 2 } else { 0 } + 2);
    for n in 0..shard_count {
        list.push(Slot::Shard(n));
    }
    if vision {
        list.push(Slot::Vision(0));
        list.push(Slot::Vision(1));
    }
    list.push(Slot::Scratch);
    list.push(Slot::Prompt);
    list
}

/// Where a decode draws after `hold`: the resident set's target when one was
/// held, otherwise the model queue's own warm state.
///
/// Upstream: `residency.zig:16  h.warm = ...`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Warm {
    Resident,
    Queue,
}

/// Upstream: `residency.zig:16  h.warm`.
#[must_use]
pub fn warm(held: bool) -> Warm {
    if held {
        Warm::Resident
    } else {
        Warm::Queue
    }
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

    /// Port-added: the inventory lists every shard in order, then the vision
    /// buffers when a tower is loaded, then both scratches.
    #[test]
    fn port_added_inventory_lists_shards_vision_buffers_then_scratches() {
        assert_eq!(inventory(0, false), vec![Slot::Scratch, Slot::Prompt]);
        assert_eq!(
            inventory(2, false),
            vec![
                Slot::Shard(0),
                Slot::Shard(1),
                Slot::Scratch,
                Slot::Prompt
            ]
        );
        assert_eq!(
            inventory(1, true),
            vec![
                Slot::Shard(0),
                Slot::Vision(0),
                Slot::Vision(1),
                Slot::Scratch,
                Slot::Prompt
            ]
        );
    }

    /// Port-added: warm follows whether a set was held; dropping goes back to
    /// the queue.
    #[test]
    fn port_added_warm_follows_the_held_set_and_drop_returns_to_the_queue() {
        assert_eq!(warm(true), Warm::Resident);
        assert_eq!(warm(false), Warm::Queue);
        assert_eq!(dropped(), Warm::Queue);
    }
}
