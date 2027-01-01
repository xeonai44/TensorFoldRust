//! Host layout and commit rules for the Qwen3.5-2B Vulkan state.
//!
//! Port of the host slice of
//! `zig/src/families/qwen3_5/backend/vulkan/state.zig`: the pinned constants,
//! the layer-slot partition, the capacity ceiling, the conv window kind and
//! the region/commit discipline (`:12`, `:15`–`:26`, `:29`–`:51`,
//! `:154`–`:197`). The five inline walks (`:255`, `:264`, `:284`, `:307`,
//! `:314`) are mirrored over a pure host region plan.
//!
//! Labelled adaptation: device `Buffer`/`View` allocations, staged zeroing,
//! `vk.tensor.extent` and `deinit` are replaced by a content-free `Region`
//! list and a `parity` vector; every device allocation/copy stays with the
//! unported Vulkan runtime.

use crate::config::{
    self, HEAD_DIM as CFG_HEAD_DIM, KV_HEADS as CFG_KV_HEADS, LINEAR_DIM as CFG_LINEAR_DIM,
    LINEAR_HEADS as CFG_LINEAR_HEADS,
};
use crate::vulkan_weights::Kind;

/// The state's refusals (state.zig:12; only `ContextTooLong` is host).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    ContextTooLong,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ContextTooLong")
    }
}

impl std::error::Error for Error {}

/// Full-attention layers are indices 3, 7, ... (state.zig:15).
pub const FULL_LAYERS: usize = config::LAYERS / 4;
/// The other layers keep linear state (state.zig:16).
pub const LINEAR_LAYERS: usize = config::LAYERS - FULL_LAYERS;
/// The SDPA shared-memory ceiling on visible keys (state.zig:19).
pub const MAX_CAPACITY: usize = 7168;
pub const KV_HEADS: usize = CFG_KV_HEADS;
pub const HEAD_DIM: usize = CFG_HEAD_DIM;
/// The two taps a conv window carries beside the row (state.zig:23).
pub const CONV_ROWS: usize = config::CONV_TAPS - 1;
pub const CONV_CHANNELS: usize = config::CONV_DIM;
pub const GDN_HEADS: usize = CFG_LINEAR_HEADS;
pub const GDN_HEAD_DIM: usize = CFG_LINEAR_DIM;
/// Layers 0..4 keep f32 activation stores (state.zig:29).
pub const WIDE_LAYERS: usize = 4;

/// The conv window kind of linear slot `slot` (state.zig:32): f32 for the
/// wide layers' slots, bf16 for the rest.
pub fn conv_kind(slot: usize) -> Kind {
    if slot < WIDE_LAYERS - WIDE_LAYERS / 4 {
        Kind::F32
    } else {
        Kind::Bf16
    }
}

/// The whole-model capacity: the context pin admits, the SDPA limit bounds
/// (state.zig:37).
pub fn capacity_for(context: usize) -> Result<usize, Error> {
    if context == 0 || context > MAX_CAPACITY {
        return Err(Error::ContextTooLong);
    }
    Ok(context)
}

/// Layer `index`'s full-attention cache slot, indices 3, 7, ... to 0..5
/// (state.zig:43).
pub fn full_slot(index: usize) -> Option<usize> {
    if index % 4 != 3 || index >= config::LAYERS {
        return None;
    }
    Some((index + 1) / 4 - 1)
}

/// Layer `index`'s linear-layer slot, the other eighteen in order
/// (state.zig:49).
pub fn linear_slot(index: usize) -> Option<usize> {
    if index >= config::LAYERS || index % 4 == 3 {
        return None;
    }
    Some(index - index / 4)
}

/// One content-free device region stand-in: its allocation ordinal, the view
/// kind and element count (upstream `View` over a `Buffer`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    pub buffer: usize,
    pub kind: Kind,
    pub elements: u64,
}

impl Region {
    /// Whether two regions share any byte: only possible on one buffer.
    pub fn overlaps(&self, other: &Region) -> bool {
        self.buffer == other.buffer && self.elements != 0 && other.elements != 0
    }
}

/// The host state layout and committed-prefix cursor (state.zig:55 `State`
/// without the Vulkan handles).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct State {
    pub capacity: u64,
    /// The committed visible prefix; only `append` and `reset` change it.
    pub committed: u64,
    pub keys: Vec<Region>,
    pub values: Vec<Region>,
    /// Two halves per linear layer, even = half 0; `parity` names the input.
    pub conv: Vec<Region>,
    pub gdn: Vec<Region>,
    pub parity: Vec<u8>,
}

impl State {
    /// The region plan for `context`, checked by `capacity_for`
    /// (state.zig:72 `State.init`'s layout half).
    pub fn new(context: usize) -> Result<State, Error> {
        let capacity = capacity_for(context)?;
        let kv_elements = (KV_HEADS * capacity * HEAD_DIM) as u64;
        let conv_elements = (CONV_ROWS * CONV_CHANNELS) as u64;
        let gdn_elements = (GDN_HEADS * GDN_HEAD_DIM * GDN_HEAD_DIM) as u64;
        let mut next: usize = 0;
        let mut region = |kind: Kind, elements: u64| {
            let out = Region {
                buffer: next,
                kind,
                elements,
            };
            next += 1;
            out
        };
        let mut keys = Vec::with_capacity(FULL_LAYERS);
        let mut values = Vec::with_capacity(FULL_LAYERS);
        for _ in 0..FULL_LAYERS {
            keys.push(region(Kind::Bf16, kv_elements));
            values.push(region(Kind::Bf16, kv_elements));
        }
        let mut conv = Vec::with_capacity(2 * LINEAR_LAYERS);
        for slot in 0..LINEAR_LAYERS {
            conv.push(region(conv_kind(slot), conv_elements));
            conv.push(region(conv_kind(slot), conv_elements));
        }
        let mut gdn = Vec::with_capacity(2 * LINEAR_LAYERS);
        for _ in 0..LINEAR_LAYERS {
            gdn.push(region(Kind::F32, gdn_elements));
            gdn.push(region(Kind::F32, gdn_elements));
        }
        Ok(State {
            capacity: capacity as u64,
            committed: 0,
            keys,
            values,
            conv,
            gdn,
            parity: vec![0; LINEAR_LAYERS],
        })
    }

    /// Zeroes the committed cursor and all parities (state.zig:146 `reset`'s
    /// host half).
    pub fn reset(&mut self) {
        self.committed = 0;
        self.parity.fill(0);
    }

    /// The full-attention cache slot's key region (state.zig:154).
    pub fn keys_for(&self, slot: usize) -> Region {
        self.keys[slot]
    }

    /// The full-attention cache slot's value region (state.zig:159).
    pub fn values_for(&self, slot: usize) -> Region {
        self.values[slot]
    }

    /// The linear slot's conv window the next step reads (state.zig:164).
    pub fn conv_input(&self, slot: usize) -> Region {
        self.conv[2 * slot + self.parity[slot] as usize]
    }

    /// The disjoint half the next step writes (state.zig:169).
    pub fn conv_output(&self, slot: usize) -> Region {
        self.conv[2 * slot + (self.parity[slot] ^ 1) as usize]
    }

    /// The linear slot's GDN recurrence the next step reads (state.zig:174).
    pub fn gdn_input(&self, slot: usize) -> Region {
        self.gdn[2 * slot + self.parity[slot] as usize]
    }

    /// The disjoint half the next step writes (state.zig:179).
    pub fn gdn_output(&self, slot: usize) -> Region {
        self.gdn[2 * slot + (self.parity[slot] ^ 1) as usize]
    }

    /// After a step's writes completed: the written half becomes the input
    /// (state.zig:184).
    pub fn flip(&mut self, slot: usize) {
        self.parity[slot] ^= 1;
    }

    /// The committed visible prefix (state.zig:189).
    pub fn visible(&self) -> u64 {
        self.committed
    }

    /// Append refuses capacity overflow; no rewind exists (state.zig:194).
    pub fn append(&mut self, rows: u64) -> Result<(), Error> {
        let room = self
            .capacity
            .checked_sub(self.committed)
            .ok_or(Error::ContextTooLong)?;
        if rows > room {
            return Err(Error::ContextTooLong);
        }
        self.committed += rows;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `state.zig:255  test "capacity is the context pinned, or
    /// refused past the SDPA limit"`.
    #[test]
    fn capacity_is_the_context_pinned_or_refused_past_the_sdpa_limit() {
        assert_eq!(capacity_for(4096), Ok(4096));
        assert_eq!(capacity_for(MAX_CAPACITY), Ok(MAX_CAPACITY));
        // a context beyond the SDPA arm's limit is refused, never truncated
        assert_eq!(capacity_for(0), Err(Error::ContextTooLong));
        assert_eq!(capacity_for(MAX_CAPACITY + 1), Err(Error::ContextTooLong));
        assert_eq!(capacity_for(262144), Err(Error::ContextTooLong));
    }

    /// Mirrors `state.zig:264  test "layer slots partition the twenty-four
    /// layers exactly"`.
    #[test]
    fn layer_slots_partition_the_twenty_four_layers_exactly() {
        let mut fulls: usize = 0;
        let mut linears: usize = 0;
        for i in 0..config::LAYERS {
            if let Some(slot) = full_slot(i) {
                assert_eq!(fulls, slot);
                fulls += 1;
                assert_eq!(linear_slot(i), None);
            } else {
                assert_eq!(linear_slot(i), Some(linears));
                linears += 1;
            }
        }
        assert_eq!(fulls, FULL_LAYERS);
        assert_eq!(linears, LINEAR_LAYERS);
        assert_eq!(LINEAR_LAYERS, 18);
        assert_eq!(full_slot(config::LAYERS), None);
        assert_eq!(linear_slot(config::LAYERS), None);
    }

    /// Mirrors `state.zig:284  test "cache regions carry the pinned shapes
    /// and stay inside their buffers"`.
    #[test]
    fn cache_regions_carry_the_pinned_shapes_and_stay_inside_their_buffers() {
        let capacity = 64;
        let s = State::new(capacity).expect("capacity admitted");
        assert_eq!(
            s.keys_for(0).elements,
            (KV_HEADS * capacity * HEAD_DIM) as u64
        );
        assert_eq!(s.keys_for(5).kind, Kind::Bf16);
        assert_eq!(s.values_for(5).kind, Kind::Bf16);
        assert_eq!(
            s.conv_input(17).elements,
            (CONV_ROWS * CONV_CHANNELS) as u64
        );
        assert_eq!(s.gdn_input(0).kind, Kind::F32);
        assert_eq!(
            s.gdn_input(0).elements,
            (GDN_HEADS * GDN_HEAD_DIM * GDN_HEAD_DIM) as u64
        );
        // ping-pong halves are disjoint regions of different buffers
        assert!(!s.conv_input(3).overlaps(&s.conv_output(3)));
        assert!(!s.gdn_input(9).overlaps(&s.gdn_output(9)));
        // every region owns one distinct allocation ordinal in init order
        let mut ordinals: Vec<usize> = s
            .keys
            .iter()
            .chain(&s.values)
            .chain(&s.conv)
            .chain(&s.gdn)
            .map(|r| r.buffer)
            .collect();
        ordinals.sort_unstable();
        ordinals.dedup();
        assert_eq!(ordinals.len(), 2 * FULL_LAYERS + 4 * LINEAR_LAYERS);
    }

    /// Mirrors `state.zig:307  test "convKind is f32 exactly for the linear
    /// slots of the wide layers"`.
    #[test]
    fn conv_kind_is_f32_exactly_for_the_linear_slots_of_the_wide_layers() {
        // layers 0-2 are linear slots 0-2 (layer 3 is full attention); layer 4 is slot 3
        assert_eq!(conv_kind(0), Kind::F32);
        assert_eq!(conv_kind(2), Kind::F32);
        assert_eq!(conv_kind(3), Kind::Bf16);
    }

    /// Mirrors `state.zig:314  test "flip swaps the halves and append is the
    /// only length commit"`.
    #[test]
    fn flip_swaps_the_halves_and_append_is_the_only_length_commit() {
        let mut s = State::new(32).expect("capacity admitted");
        let in0 = s.conv_input(0);
        let out0 = s.conv_output(0);
        s.append(7).expect("7 rows fit");
        assert_eq!(s.visible(), 7);
        s.flip(0);
        assert_eq!(s.conv_input(0), out0);
        assert_eq!(s.conv_output(0), in0);
        s.flip(0);
        assert_eq!(s.conv_input(0), in0);
        // the capacity is a hard commit boundary
        assert_eq!(s.append(26), Err(Error::ContextTooLong));
        s.append(25).expect("exact fit");
        assert_eq!(s.visible(), 32);
        assert_eq!(s.append(1), Err(Error::ContextTooLong));
        // no rewind exists: visible length only ever grows until a real reset
        assert_eq!(s.visible(), 32);
        s.reset();
        assert_eq!(s.visible(), 0);
        assert_eq!(s.conv_input(0), in0);
    }
}
