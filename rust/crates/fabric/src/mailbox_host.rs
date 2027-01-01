//! Host-only TP mailbox planning: the LL path decision, byte-part splitting,
//! probe sizes and probe patterns. The kernel argument structs and thread
//! mailbox emulation of `mailbox_test.zig` stay with the unported device/ABI
//! runtime.
//!
//! Port of the host slice of `zig/src/fabric/tp/mailbox.zig` (`llTakes`
//! `:260`, `pattern` `:512`, `probeSizes` `:521`) and `mailbox_abi.zig`
//! (`Mode` `:26`, `Rows` `:29`, `Parts` `:524`).

use crate::mailbox_layout::Layout;

/// A device address as the mailbox ABI passes it (upstream `DevicePtr`).
pub type DevicePtr = u64;

/// The mailbox collectives' wire mode.
///
/// Upstream: `mailbox_abi.zig:26  pub const Mode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Gather,
    SumF32,
    SumBf16,
    Exchange,
    GatherRows,
    Pick,
    SumQ16,
}

/// Row geometry for a `gather_rows` call.
///
/// Upstream: `mailbox_abi.zig:29  pub const Rows`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rows {
    pub row_bytes: u64,
    pub pitch: u64,
    pub rank_stride: u64,
}

/// Whether a two-rank call of `n` bytes a rank goes to the LL kernel: it fits
/// an LL slot and moves whole 8-byte units (the pointers included).
///
/// Upstream: `mailbox.zig:260  pub fn llTakes`.
#[must_use]
pub fn ll_takes(
    has_ll: bool,
    lay: Layout,
    mode: Mode,
    n: usize,
    rows: Rows,
    in_: DevicePtr,
    out: DevicePtr,
) -> bool {
    if !has_ll
        || mode == Mode::SumQ16
        || lay.ll_bytes == 0
        || 2 * n > lay.ll_bytes
        || !n.is_multiple_of(8)
        || !in_.is_multiple_of(8)
        || !out.is_multiple_of(8)
    {
        return false;
    }
    mode != Mode::GatherRows
        || (rows.row_bytes.is_multiple_of(8)
            && rows.pitch.is_multiple_of(8)
            && rows.rank_stride.is_multiple_of(8))
}

/// One launch's byte range within a call.
///
/// Upstream: `mailbox_abi.zig:528  pub const Part`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Part {
    pub at: usize,
    pub len: usize,
}

/// A call of `total` bytes a rank in launches of at most `slot` bytes, each a
/// whole number of `unit`s (rows, or 16 bytes for Q16).
///
/// Upstream: `mailbox_abi.zig:524  pub const Parts`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Parts {
    pub total: usize,
    pub unit: usize,
    pub slot: usize,
    pub at: usize,
}

impl Parts {
    /// Upstream: `mailbox_abi.zig:524` field defaults (`at = 0`).
    #[must_use]
    pub fn new(total: usize, unit: usize, slot: usize) -> Parts {
        Parts {
            total,
            unit,
            slot,
            at: 0,
        }
    }

    /// The next whole-unit launch, advancing `at` (upstream `Parts.next`).
    #[allow(clippy::should_implement_trait)] // upstream's name; an Iterator would change the API shape
    pub fn next(&mut self) -> Option<Part> {
        if self.at >= self.total {
            return None;
        }
        let most = self.unit.max((self.slot / self.unit) * self.unit);
        let len = most.min(self.total - self.at);
        let at = self.at;
        self.at += len;
        Some(Part { at, len })
    }
}

/// Byte `i` of rank `rank`'s probe shard of `n` bytes: every rank computes
/// every rank's.
///
/// Upstream: `mailbox.zig:512  pub fn pattern`.
#[must_use]
pub fn pattern(rank: u32, n: usize, i: usize) -> u8 {
    let mut x: u64 = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (u64::from(rank) + 1).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
        ^ (n as u64).wrapping_mul(0x1656_67B1_9E37_79F9);
    x ^= x >> 29;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 32;
    x as u8
}

/// Sizes the probe sends: small, a page, past one block's 16 KiB, and a whole
/// slot (every one at most a slot), rising and without repeats.
///
/// Upstream: `mailbox.zig:521  pub fn probeSizes`.
#[must_use]
pub fn probe_sizes(slot: usize) -> Vec<usize> {
    let mut out = Vec::with_capacity(4);
    for s in [16usize, 4096, 64 * 1024 + 16, slot] {
        let v = s.min(slot);
        if out.last().is_none_or(|last| *last < v) {
            out.push(v);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mailbox_layout::Layout;

    /// Mirrors `mailbox_test.zig:116` "mailbox LL: small two-rank calls in
    /// whole 8-byte units take the LL slots, the rest the data slots".
    ///
    /// Labelled adaptation: the device-pointer argument binding
    /// (`pairArgs`/`llArgs`) is not ported (kernel ABI layout), so the
    /// selection decision and its pointer-alignment refusals are pinned here;
    /// the cross-rank placement stays in `mailbox_layout`'s LL slot walks.
    #[test]
    fn mailbox_ll_small_two_rank_calls_take_ll_slots_and_the_rest_data_slots() {
        let lay = Layout::init_ll(2, 4 << 20, 24 * 1024).unwrap();
        // the expert sum: 2,560 fp32 a row (10 KiB); LL to 2 rows (20 KiB a
        // rank, 40 KiB of LL words).
        let a8: DevicePtr = 0x7000_0000_0000;
        assert!(ll_takes(
            true,
            lay,
            Mode::SumF32,
            2 * 10240,
            Rows::default(),
            a8,
            a8 + 4096
        ));
        assert!(!ll_takes(
            true,
            lay,
            Mode::SumF32,
            3 * 10240,
            Rows::default(),
            a8,
            a8
        ));
        assert!(ll_takes(true, lay, Mode::Pick, 8, Rows::default(), a8, a8));
        assert!(ll_takes(
            true,
            lay,
            Mode::GatherRows,
            2 * 6144,
            Rows {
                row_bytes: 6144,
                pitch: 12288,
                rank_stride: 6144
            },
            a8,
            a8 + 64
        ));
        assert!(!ll_takes(
            true,
            lay,
            Mode::GatherRows,
            2 * 6148,
            Rows {
                row_bytes: 6148,
                pitch: 12296,
                rank_stride: 6148
            },
            a8,
            a8
        ));
        assert!(!ll_takes(
            true,
            lay,
            Mode::GatherRows,
            2 * 6144,
            Rows {
                row_bytes: 6144,
                pitch: 12292,
                rank_stride: 6144
            },
            a8,
            a8
        )); // pitch not whole units
        assert!(!ll_takes(
            true,
            lay,
            Mode::Gather,
            12,
            Rows::default(),
            a8,
            a8
        )); // not whole 8-byte units
        assert!(!ll_takes(
            true,
            lay,
            Mode::SumQ16,
            528,
            Rows::default(),
            a8,
            a8
        )); // Q16 never takes LL
        // the suite's buffers sit at 4-byte offsets: the uint2 accesses would
        // fault (CUDA_ERROR_MISALIGNED_ADDRESS, 24 N...).
        assert!(!ll_takes(
            true,
            lay,
            Mode::SumF32,
            1000,
            Rows::default(),
            a8 + 4,
            a8
        ));
        assert!(!ll_takes(
            true,
            lay,
            Mode::SumF32,
            1000,
            Rows::default(),
            a8,
            a8 + 4
        ));
        assert!(!ll_takes(
            false,
            lay,
            Mode::Gather,
            8,
            Rows::default(),
            a8,
            a8
        )); // an image without tp_mailbox_ll
        assert!(!ll_takes(
            true,
            Layout::init(2, 4 << 20).unwrap(),
            Mode::Gather,
            8,
            Rows::default(),
            a8,
            a8
        )); // TF_TP_MAILBOX_LL_KB=0
        // The LL pointers: rank me writes its LL slot in the peer's inbox and
        // reads the peer's in its own; device inboxes.
        let p = [0x7a00_0000_0000u64, 0x7b00_0000_0000u64];
        for me in [0u32, 1] {
            let peer = 1 - me;
            let slots = |m: u32| -> (u64, u64) {
                let q = 1 - m;
                (
                    p[q as usize] + (lay.ll_slot(m, q, 0) - lay.inbox(q)) as u64,
                    p[m as usize] + (lay.ll_slot(q, m, 0) - lay.inbox(m)) as u64,
                )
            };
            let (peer_slots, my_slots) = slots(me);
            let (_, peer_my_slots) = slots(peer);
            assert_eq!(peer_slots, peer_my_slots);
            assert!(
                peer_slots + 2 * (lay.ll_bytes as u64)
                    <= p[peer as usize] + lay.inbox_bytes() as u64
            );
            let _ = my_slots;
        }
    }

    /// Mirrors `mailbox_test.zig:155` "mailbox parts: a call past a slot runs
    /// as whole units of at most a slot, in order, covering every byte once".
    #[test]
    fn mailbox_parts_cover_every_byte_once_in_whole_units() {
        struct Case {
            total: usize,
            unit: usize,
            slot: usize,
            launches: usize,
        }
        let cases = [
            Case {
                total: 100,
                unit: 1,
                slot: 4096,
                launches: 1,
            },
            // 2,048 prompt rows of a 3,072-wide bf16 gather: 682 rows a launch
            Case {
                total: 12 << 20,
                unit: 6144,
                slot: 4 << 20,
                launches: 4,
            },
            // 64 rows of a card's logits: 16 rows a launch
            Case {
                total: 64 * 248320,
                unit: 248320,
                slot: 4 << 20,
                launches: 4,
            },
            // verification mode's fp32 slots
            Case {
                total: 2048 * 11 * 2560 * 4,
                unit: 16,
                slot: 4 << 20,
                launches: 55,
            },
            Case {
                total: 8 * 4096,
                unit: 16,
                slot: 4096,
                launches: 8,
            },
            Case {
                total: 0,
                unit: 16,
                slot: 4096,
                launches: 0,
            },
        ];
        for c in cases {
            let mut it = Parts::new(c.total, c.unit, c.slot);
            let mut at = 0usize;
            let mut n = 0usize;
            while let Some(p) = it.next() {
                assert_eq!(at, p.at);
                assert!(p.len <= c.slot && p.len > 0);
                assert!(p.len.is_multiple_of(c.unit) || p.at + p.len == c.total);
                at += p.len;
                n += 1;
            }
            assert_eq!(c.total, at);
            assert_eq!(c.launches, n);
        }
    }

    /// Mirrors `mailbox_test.zig:180` "mailbox probe: every size at most a
    /// slot, rising, with a whole slot last; patterns differ by rank, size and
    /// byte".
    #[test]
    fn mailbox_probe_sizes_rise_with_a_whole_slot_last_and_patterns_differ() {
        assert_eq!(
            probe_sizes(4 << 20),
            vec![16, 4096, 64 * 1024 + 16, 4 << 20]
        );
        assert_eq!(probe_sizes(4096), vec![16, 4096]);
        let mut same: usize = 0;
        for i in 0..4096 {
            same += usize::from(pattern(0, 4096, i) == pattern(1, 4096, i));
            same += usize::from(pattern(0, 4096, i) == pattern(0, 4097, i));
        }
        // two independent bytes agree 1 time in 256: a pattern that ignored
        // rank or size would agree 4,096 times.
        assert!(same < 100, "same bytes: {same}");
    }
}
