//! Every RoCE post's bounds before the verb: each HCA's stripe inside its
//! slot and the registered region.
//!
//! Port of `zig/src/fabric/tp/roce_guard.zig` (73 lines).

/// The HCAs a post stripes over.
pub const MAX_HCAS: usize = 2;
/// The bytes between flag words.
pub const FLAG_STRIDE: u64 = 128;

/// The guard's refusals (upstream roce_guard.zig:7 Error).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuardError {
    OutOfRegion,
    WriteTooLarge,
}

impl std::fmt::Display for GuardError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            GuardError::OutOfRegion => "OutOfRegion",
            GuardError::WriteTooLarge => "WriteTooLarge",
        })
    }
}

impl std::error::Error for GuardError {}

/// The largest RDMA write a post may make, whatever the slot (a 9.6 MB post
/// faulted a DGX Spark's HCA); never raised.
pub const MAX_WRITE: u32 = 1 << 20;

/// Both ranks' region layout: byte offsets and the registered length every
/// post must stay inside (upstream roce_guard.zig:13 Layout).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Layout {
    pub send: u64,
    pub recv: u64,
    pub flags: u64,
    pub slot: u64,
    pub len: u64,
}

/// One HCA's share of a post (upstream roce_guard.zig:16 Stripe).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stripe {
    pub local: u64,
    pub remote: u64,
    pub len: u32,
    pub flag: u64,
}

/// Slot `slot`'s first `padded` bytes striped over `n_hca` HCAs;
/// `OutOfRegion` before any verb past a slot or MR (upstream
/// roce_guard.zig:19 stripes).
pub fn stripes(
    l: Layout,
    n_hca: u32,
    slot: u32,
    padded: u32,
    out: &mut [Stripe; MAX_HCAS],
) -> Result<(), GuardError> {
    if n_hca == 0 || n_hca as usize > MAX_HCAS || slot > 1 {
        return Err(GuardError::OutOfRegion);
    }
    if padded > MAX_WRITE {
        return Err(GuardError::WriteTooLarge);
    }
    if padded == 0 || !padded.is_multiple_of(16) || padded as u64 > l.slot {
        return Err(GuardError::OutOfRegion);
    }
    let packs = padded / 16;
    let mut offset: u64 = 0;
    for (i, o) in out[..n_hca as usize].iter_mut().enumerate() {
        let mut stripe = packs / n_hca;
        if (i as u32) < packs % n_hca {
            stripe += 1;
        }
        *o = Stripe {
            local: l.send + slot as u64 * l.slot + offset,
            remote: l.recv + slot as u64 * l.slot + offset,
            len: stripe * 16,
            flag: l.flags + (slot as u64 * MAX_HCAS as u64 + i as u64) * FLAG_STRIDE,
        };
        if !within(o.local, o.len as u64, l.send + slot as u64 * l.slot, l.slot)
            || !within(o.remote, o.len as u64, l.recv + slot as u64 * l.slot, l.slot)
        {
            return Err(GuardError::OutOfRegion);
        }
        if !within(o.flag, 4, l.flags, l.send - l.flags)
            || !within(o.local, o.len as u64, 0, l.len)
            || !within(o.remote, o.len as u64, 0, l.len)
        {
            return Err(GuardError::OutOfRegion);
        }
        offset += o.len as u64;
    }
    Ok(())
}

fn within(at: u64, len: u64, lo: u64, size: u64) -> bool {
    at >= lo && at.saturating_add(len) <= lo.saturating_add(size)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The layout for a 64 KiB slot: ctrl 4 KiB, flags 4 KiB, send [2][slot],
    /// recv [2][slot] (upstream roce_guard.zig:40).
    fn test_layout() -> Layout {
        let slot: u64 = 64 << 10;
        Layout {
            send: 8192,
            recv: 8192 + 2 * slot,
            flags: 4096,
            slot,
            len: 8192 + 4 * slot,
        }
    }

    #[test]
    fn a_post_striped_over_two_hcas_the_stripes_tile_the_slots_first_bytes_each_flag_on_its_own_word() {
        // upstream roce_guard.zig:45's test
        let l = test_layout();
        let mut s = [Stripe::default(); MAX_HCAS];
        stripes(l, 2, 1, 48, &mut s).unwrap();
        assert_eq!(
            s[0],
            Stripe { local: l.send + l.slot, remote: l.recv + l.slot, len: 32, flag: l.flags + 2 * FLAG_STRIDE }
        );
        assert_eq!(
            s[1],
            Stripe { local: l.send + l.slot + 32, remote: l.recv + l.slot + 32, len: 16, flag: l.flags + 3 * FLAG_STRIDE }
        );
        stripes(l, 2, 1, l.slot as u32, &mut s).unwrap();
        assert_eq!(l.recv + 2 * l.slot, s[1].remote + s[1].len as u64);
    }

    #[test]
    fn a_post_past_its_slot_a_third_slot_an_unpadded_or_empty_post_or_no_hca_is_refused() {
        // upstream roce_guard.zig:55's test
        let l = test_layout();
        let mut s = [Stripe::default(); MAX_HCAS];
        assert_eq!(stripes(l, 2, 0, (l.slot + 16) as u32, &mut s), Err(GuardError::OutOfRegion));
        assert_eq!(stripes(l, 2, 2, 16, &mut s), Err(GuardError::OutOfRegion));
        assert_eq!(stripes(l, 2, 0, 24, &mut s), Err(GuardError::OutOfRegion));
        assert_eq!(stripes(l, 2, 0, 0, &mut s), Err(GuardError::OutOfRegion));
        assert_eq!(stripes(l, 0, 0, 16, &mut s), Err(GuardError::OutOfRegion));
        assert_eq!(stripes(l, 3, 0, 16, &mut s), Err(GuardError::OutOfRegion));
        let mut big = l;
        big.slot = 10 << 20;
        big.recv = big.send + 2 * big.slot;
        big.len = big.send + 4 * big.slot;
        assert_eq!(stripes(big, 2, 0, MAX_WRITE + 16, &mut s), Err(GuardError::WriteTooLarge));
        stripes(big, 2, 0, MAX_WRITE, &mut s).unwrap();
        let mut short = l;
        short.len -= 16;
        assert_eq!(stripes(short, 2, 1, l.slot as u32, &mut s), Err(GuardError::OutOfRegion));
    }
}
