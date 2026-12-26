//! K3's resident graph in the existing lane core: shared windows, exact
//! recurrent rollback and independent slots.
//!
//! Port of `zig/src/families/kimi_k3/backend.zig` (282 lines). The host
//! greedy tie rule and the verify/keep position publication are ported. The
//! Metal `Metal` backend (init, run, draw, prefill, verify kernels, snapshot
//! restore) stays a documented GPU/runtime gap.

/// Rows one verification window carries
/// (upstream `backend.zig:10  pub const window`).
pub const WINDOW: u32 = 16;
/// GPU prefill rows (upstream `backend.zig:9  const gpu_rows`).
pub const GPU_ROWS: usize = 256;

/// A stream's published position and kept window rows
/// (upstream `state.zig:9  pub const Stream`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StreamPos {
    pub pos: u32,
    pub kept: u32,
}

/// A slot's in-flight verification record
/// (upstream `backend.zig:11  pub const Slot`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Slot {
    pub first: usize,
    pub verified: u32,
    pub start: u32,
}

/// Match k3_argmax: ignore NaNs, start at -infinity, and keep the lower id on
/// a tie (upstream `backend.zig:240  fn greedy`).
#[must_use]
pub fn greedy(values: &[f32]) -> u32 {
    let mut best = f32::NEG_INFINITY;
    let mut id: u32 = 0;
    for (i, &v) in values.iter().enumerate() {
        if v > best {
            best = v;
            id = i as u32;
        }
    }
    id
}

/// Each verify provisionally keeps every row; a later partial keep rolls back
/// from the same saved start (upstream `backend.zig:259  fn windowPosition`).
pub fn window_position(streams: &mut [StreamPos], slot: usize, record: Slot, kept: u32) {
    streams[slot].pos = record.start;
    debug_assert!(kept <= record.verified);
    streams[slot].pos += kept;
    streams[slot].kept = kept;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `backend.zig:247  test "Kimi host greedy follows the GPU's NaN, infinity and lower-id tie rule"`.
    #[test]
    fn kimi_host_greedy_follows_the_gpus_nan_infinity_and_lower_id_tie_rule() {
        let nan = f32::NAN;
        let inf = f32::INFINITY;
        let ninf = f32::NEG_INFINITY;
        assert_eq!(1, greedy(&[nan, 4.0, 4.0, ninf]));
        assert_eq!(2, greedy(&[ninf, nan, inf, inf]));
        assert_eq!(0, greedy(&[ninf, nan, ninf]));
        assert_eq!(0, greedy(&[-0.0, 0.0]));
    }

    /// Mirrors `backend.zig:269  test "Kimi full verification publishes its position before an optional partial keep"`.
    #[test]
    fn kimi_full_verification_publishes_its_position_before_a_partial_keep() {
        let mut positions = [StreamPos { pos: 17, kept: 0 }];
        let mut record = Slot {
            first: 0,
            verified: 6,
            start: 17,
        };
        window_position(&mut positions, 0, record, 6);
        assert_eq!(23, positions[0].pos);
        assert_eq!(6, positions[0].kept);
        window_position(&mut positions, 0, record, 2);
        assert_eq!(19, positions[0].pos);
        assert_eq!(2, positions[0].kept);
        record = Slot {
            first: 0,
            verified: 1,
            start: positions[0].pos,
        };
        window_position(&mut positions, 0, record, 1);
        assert_eq!(20, positions[0].pos);
    }
}
