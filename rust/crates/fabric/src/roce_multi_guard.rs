//! Every RoCE post's bounds before the verb: each HCA's stripe inside its slot
//! and the registered region.
//!
//! Port of `zig/src/fabric/tp/roce_multi_guard.zig` (136 lines).

pub const MAX_HCAS: usize = 2;
pub const FLAG_STRIDE: u64 = 128;
/// The largest world the wire takes (the pollers: one lane a peer and HCA in a
/// warp).
pub const MAX_PEERS: u32 = 8;
/// Send and receive slots by seq parity.
pub const SLOTS: u64 = 2;

/// The guard's refusals (upstream's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    OutOfRegion,
    WriteTooLarge,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::OutOfRegion => "OutOfRegion",
            Error::WriteTooLarge => "WriteTooLarge",
        })
    }
}

impl std::error::Error for Error {}

/// The largest RDMA write a post may make, whatever the slot (a 9.6 MB post
/// faulted a DGX Spark's HCA); never raised.
pub const MAX_WRITE: u32 = 1 << 20;

/// The `i`-th peer `me` posts to: the next rank first, so the senders do not
/// all hit one receiver at once.
///
/// Upstream: `roce_multi_guard.zig:17  pub fn peerAt`.
pub fn peer_at(me: u32, world: u32, i: u32) -> u32 {
    (me + 1 + i) % world
}

/// Every rank's region layout, the same on every rank: ctrl [4 KiB], flags and
/// receive slots one entry per source rank.
///
/// Upstream: `roce_multi_guard.zig:22  pub const Layout`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    /// Ranks: the flags and receive slots have one entry a source rank.
    pub world: u32,
    pub send: u64,
    pub recv: u64,
    pub flags: u64,
    /// The slot width.
    pub slot: u64,
    pub len: u64,
}

impl Layout {
    pub const CTRL: u64 = 0;
    /// The flags start: a page after the control words.
    pub const FLAGS_AT: u64 = 4096;

    /// `world` ranks at a `slot`-byte slot: the offsets roce.zig's constants
    /// were, for any world.
    ///
    /// Upstream: `roce_multi_guard.zig:36  pub fn of`.
    pub fn of(world: u32, slot: u64) -> Layout {
        let flags = Self::FLAGS_AT;
        let send = flags + Self::flag_bytes(world).next_multiple_of(4096);
        let recv = send + SLOTS * slot;
        Layout {
            world,
            send,
            recv,
            flags,
            slot,
            len: recv + u64::from(world) * SLOTS * slot,
        }
    }

    /// The flag bytes of a world.
    ///
    /// Upstream: `roce_multi_guard.zig:43  pub fn flagBytes`.
    pub fn flag_bytes(world: u32) -> u64 {
        u64::from(world) * SLOTS * MAX_HCAS as u64 * FLAG_STRIDE
    }

    /// The send slot's offset.
    ///
    /// Upstream: `roce_multi_guard.zig:47  pub fn sendAt`.
    pub fn send_at(&self, slot: u32) -> u64 {
        self.send + u64::from(slot) * self.slot
    }

    /// Where rank `src`'s slot `slot` lands in the receiver's region.
    ///
    /// Upstream: `roce_multi_guard.zig:52  pub fn recvAt`.
    pub fn recv_at(&self, src: u32, slot: u32) -> u64 {
        self.recv + (u64::from(src) * SLOTS + u64::from(slot)) * self.slot
    }

    /// Where rank `src`'s seq for slot `slot` on HCA `hca` lands in the
    /// receiver's region.
    ///
    /// Upstream: `roce_multi_guard.zig:57  pub fn flagAt`.
    pub fn flag_at(&self, src: u32, slot: u32, hca: u32) -> u64 {
        self.flags
            + ((u64::from(src) * SLOTS + u64::from(slot)) * MAX_HCAS as u64 + u64::from(hca))
                * FLAG_STRIDE
    }
}

/// One HCA's share of a post: its data stripe in this rank's send slot and the
/// peer's receive slot, and its flag word.
///
/// Upstream: `roce_multi_guard.zig:63  pub const Stripe`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stripe {
    pub local: u64,
    pub remote: u64,
    pub len: u32,
    pub flag: u64,
}

/// Slot `slot`'s first `padded` bytes striped over `n_hca` HCAs, `src` to
/// `dst`; the bounds are checked before any verb.
///
/// Upstream: `roce_multi_guard.zig:66  pub fn stripes`.
///
/// # Errors
/// [`Error::OutOfRegion`] for a layout, rank, HCA, slot or padding outside the
/// registered region, and [`Error::WriteTooLarge`] past [`MAX_WRITE`].
#[expect(
    clippy::manual_is_multiple_of,
    reason = "is_multiple_of needs Rust 1.87, past the workspace's 1.85 MSRV"
)]
pub fn stripes(
    l: Layout,
    src: u32,
    dst: u32,
    n_hca: u32,
    slot: u32,
    padded: u32,
    out: &mut [Stripe; MAX_HCAS],
) -> Result<(), Error> {
    if !(3..=MAX_PEERS).contains(&l.world) || l.slot == 0 || l.slot > u64::from(MAX_WRITE) {
        return Err(Error::OutOfRegion);
    }
    let canonical = Layout::of(l.world, l.slot);
    if l != canonical || src == dst {
        return Err(Error::OutOfRegion);
    }
    if n_hca == 0 || n_hca > MAX_HCAS as u32 || slot > 1 {
        return Err(Error::OutOfRegion);
    }
    if src >= l.world || dst >= l.world {
        return Err(Error::OutOfRegion);
    }
    if padded > MAX_WRITE {
        return Err(Error::WriteTooLarge);
    }
    if padded == 0 || padded % 16 != 0 || u64::from(padded) > l.slot {
        return Err(Error::OutOfRegion);
    }
    let packs = padded / 16;
    let mut offset: u64 = 0;
    for (i, o) in out.iter_mut().take(n_hca as usize).enumerate() {
        let mut stripe = packs / n_hca;
        if (i as u32) < packs % n_hca {
            stripe += 1;
        }
        *o = Stripe {
            local: l.send_at(slot) + offset,
            remote: l.recv_at(src, slot) + offset,
            len: stripe * 16,
            flag: l.flag_at(src, slot, i as u32),
        };
        if !within(o.local, u64::from(o.len), l.send_at(slot), l.slot)
            || !within(o.remote, u64::from(o.len), l.recv_at(src, slot), l.slot)
        {
            return Err(Error::OutOfRegion);
        }
        if !within(o.flag, 4, l.flags, l.send - l.flags)
            || !within(o.local, u64::from(o.len), 0, l.len)
            || !within(o.remote, u64::from(o.len), 0, l.len)
        {
            return Err(Error::OutOfRegion);
        }
        offset += u64::from(o.len);
    }
    Ok(())
}

fn within(at: u64, len: u64, lo: u64, size: u64) -> bool {
    at >= lo && len <= size && at - lo <= size - len
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The layout for a 64 KiB slot: ctrl 4 KiB, flags, send [2][slot],
    /// recv [world][2][slot].
    fn test_layout() -> Layout {
        Layout::of(3, 64 << 10)
    }

    /// Mirrors roce_multi_guard.zig:95: a post striped over two HCAs tiles the
    /// slot's first bytes, each flag on its own word.
    #[test]
    fn two_hcas_tile_the_slot_and_flag_their_words() {
        let l = test_layout();
        let mut s = [Stripe {
            local: 0,
            remote: 0,
            len: 0,
            flag: 0,
        }; MAX_HCAS];
        stripes(l, 0, 1, 2, 1, 48, &mut s).expect("a legal post");
        assert_eq!(
            s[0],
            Stripe {
                local: l.send + l.slot,
                remote: l.recv + l.slot,
                len: 32,
                flag: l.flags + 2 * FLAG_STRIDE,
            }
        );
        assert_eq!(
            s[1],
            Stripe {
                local: l.send + l.slot + 32,
                remote: l.recv + l.slot + 32,
                len: 16,
                flag: l.flags + 3 * FLAG_STRIDE,
            }
        );
        stripes(l, 0, 1, 2, 1, l.slot as u32, &mut s).expect("a full slot");
        assert_eq!(l.recv + 2 * l.slot, u64::from(s[1].len) + s[1].remote);
    }

    /// Mirrors roce_multi_guard.zig:105: a post past its slot, a third slot, an
    /// unpadded or empty post, or no HCA is refused.
    #[test]
    fn malformed_posts_are_refused() {
        let l = test_layout();
        let mut s = [Stripe {
            local: 0,
            remote: 0,
            len: 0,
            flag: 0,
        }; MAX_HCAS];
        for (slot, padded, n_hca) in [
            (0u32, (l.slot + 16) as u32, 2u32),
            (2, 16, 2),
            (0, 24, 2),
            (0, 0, 2),
            (0, 16, 0),
            (0, 16, 3),
        ] {
            assert_eq!(
                stripes(l, 0, 1, n_hca, slot, padded, &mut s),
                Err(Error::OutOfRegion),
                "slot={slot} padded={padded} hca={n_hca}"
            );
        }
        let big = Layout::of(3, 1 << 20);
        assert_eq!(
            stripes(big, 0, 1, 2, 0, MAX_WRITE + 16, &mut s),
            Err(Error::WriteTooLarge)
        );
        stripes(big, 0, 1, 2, 0, MAX_WRITE, &mut s).expect("the largest write");
        let mut short = l;
        short.len = l.send + 2 * l.slot - 16; // the send slots' last 16 bytes past the region
        assert_eq!(
            stripes(short, 0, 1, 2, 1, l.slot as u32, &mut s),
            Err(Error::OutOfRegion)
        );
    }

    /// Mirrors roce_multi_guard.zig:122: four ranks land in source order, and
    /// a rank past the world is refused.
    #[test]
    fn four_ranks_land_in_source_order() {
        let l = Layout::of(4, 64 << 10);
        let mut s = [Stripe {
            local: 0,
            remote: 0,
            len: 0,
            flag: 0,
        }; MAX_HCAS];
        stripes(l, 0, 3, 2, 1, 32, &mut s).expect("a legal post");
        assert_eq!(s[0].remote, l.recv + l.slot);
        let (src, slot, hca) = (0u64, 1u64, 1u64);
        assert_eq!(
            s[1].flag,
            l.flags + (src * SLOTS + slot) * MAX_HCAS as u64 * FLAG_STRIDE + hca * FLAG_STRIDE
        );
        // rank 3's slot 0 in rank 0's region, past sources 0..2's slots
        stripes(l, 3, 0, 1, 0, 16, &mut s).expect("a legal post");
        assert_eq!(s[0].remote, l.recv + 3 * 2 * l.slot);
        // past the world: refused
        assert_eq!(stripes(l, 4, 0, 1, 0, 16, &mut s), Err(Error::OutOfRegion));
        assert_eq!(stripes(l, 0, 4, 1, 0, 16, &mut s), Err(Error::OutOfRegion));
        assert_eq!(peer_at(1, 4, 0), 2);
        assert_eq!(peer_at(3, 4, 0), 0);
    }
}
