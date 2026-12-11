//! Speed-up decode's messages, numbered the same on both Macs: each one's
//! flag value and its slot in both windows.
//!
//! Port of `zig/src/families/flashnext/tp_seq.zig` (142 lines).
#![cfg_attr(not(test), expect(dead_code, reason = "the decode runtime binds the round walk next"))]

/// A decode message: the flag value its landing stores and its send and
/// receive slot (tp_seq.zig:5 Msg).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Msg {
    pub flag: u32,
    pub slot: u32,
}

/// Decode messages in post order: exchanges and picks alternate slots by the
/// shared count, reduces by their own (tp_seq.zig:8 Seqs).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Seqs {
    /// Decode messages so far: the flag values.
    pub x: u32,
    /// Reduces so far: only the peer's next reduce frees a slot.
    pub r: u32,
}

impl Seqs {
    pub fn exchange(&mut self) -> Msg {
        self.x = self.x.wrapping_add(1);
        Msg {
            flag: self.x,
            slot: self.x % 2,
        }
    }

    pub fn pick(&mut self) -> Msg {
        self.x = self.x.wrapping_add(1);
        Msg {
            flag: self.x,
            slot: self.x % 2,
        }
    }

    pub fn reduce(&mut self) -> Msg {
        self.x = self.x.wrapping_add(1);
        self.r = self.r.wrapping_add(1);
        Msg {
            flag: self.x,
            slot: self.r % 2,
        }
    }

    /// The slot the next reduce's partial is written into before it is
    /// posted (tp_seq.zig:29 nextReduceSlot).
    pub fn next_reduce_slot(self) -> u32 {
        (self.r.wrapping_add(1)) % 2
    }
}

/// The window rows whose experts and MoE branch `rank` computes, `[lo, hi)`:
/// rank 0 the first half, rounded up (tp_seq.zig:35 ownRows).
pub fn own_rows(rank: u32, rows: usize) -> [usize; 2] {
    let half = rows.div_ceil(2);
    if rank == 0 { [0, half] } else { [half, rows] }
}

/// A message's kind (tp_seq.zig:40 Kind).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Reduce,
    Exchange,
    Pick,
}

impl Kind {
    fn index(self) -> usize {
        self as usize
    }
}

/// The hidden width the messages carry (tp_seq.zig:52).
pub const D: usize = 2560;

/// A message's bytes for a window of `rows`: fp32 partials, `rank`'s MoE
/// branch rows (bf16), or (value, index) picks (tp_seq.zig:43 bytes).
pub fn bytes(kind: Kind, rank: u32, rows: usize) -> usize {
    let own = own_rows(rank, rows);
    match kind {
        Kind::Reduce => rows * D * 4,
        Kind::Exchange => (own[1] - own[0]) * D * 2,
        Kind::Pick => rows * 8,
    }
}

/// One GPU-side step (tp_seq.zig:53 Ev).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ev {
    pub op: Op,
    pub kind: Kind,
    pub msg: Msg,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Write,
    Post,
    Poll,
}

/// One Mac's GPU-side steps in a decode round, in `windowEncode`'s order
/// under speed-up mode (tp_seq.zig:55 round).
fn round(evs: &mut Vec<Ev>, s: &mut Seqs, rank: u32, rows: usize) {
    let own = own_rows(rank, rows);
    let peer_rows = rows - (own[1] - own[0]);
    // the MTP head's drafts: one argmax swap each
    for _ in 1..rows {
        let m = s.pick();
        for op in [Op::Write, Op::Post, Op::Poll] {
            evs.push(Ev { op, kind: Kind::Pick, msg: m });
        }
    }
    let mut pending: Option<Msg> = None;
    for i in 0..48 {
        if let Some(e) = pending {
            // the combine posts the last exchange and waits only for rows
            // the peer made
            evs.push(Ev { op: Op::Post, kind: Kind::Exchange, msg: e });
            if peer_rows > 0 {
                evs.push(Ev { op: Op::Poll, kind: Kind::Exchange, msg: e });
            }
        }
        if i % 4 != 3 {
            // a DeltaNet layer: the out-projection partial into the reduce's
            // slot, posted, the peer's read
            let m = s.reduce();
            for op in [Op::Write, Op::Post, Op::Poll] {
                evs.push(Ev { op, kind: Kind::Reduce, msg: m });
            }
        }
        let e = s.exchange();
        if own[1] > own[0] {
            evs.push(Ev { op: Op::Write, kind: Kind::Exchange, msg: e });
        }
        pending = Some(e);
    }
    let p = pending.expect("48 exchanges");
    evs.push(Ev { op: Op::Post, kind: Kind::Exchange, msg: p });
    if peer_rows > 0 {
        evs.push(Ev { op: Op::Poll, kind: Kind::Exchange, msg: p });
    }
    let m = s.pick();
    for op in [Op::Write, Op::Post, Op::Poll] {
        evs.push(Ev { op, kind: Kind::Pick, msg: m });
    }
}

/// The first event with `op` and `flag`, if any (tp_seq.zig:83 find).
fn find(evs: &[Ev], op: Op, flag: u32) -> Option<usize> {
    evs.iter()
        .position(|ev| ev.op == op && ev.msg.flag == flag)
}

/// Whether Mac `p` at step `w` has read a message the peer posted after
/// reading `p`'s message `flag` (tp_seq.zig:89 answered).
fn answered(macs: [&[Ev]; 2], p: usize, flag: u32, w: usize) -> bool {
    let peer = macs[1 - p];
    let Some(read) = find(peer, Op::Poll, flag) else {
        return false;
    };
    for ev in &peer[read + 1..] {
        if ev.op == Op::Post {
            if let Some(at) = find(macs[p], Op::Poll, ev.msg.flag) {
                if at < w {
                    return true;
                }
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's first walk (tp_seq.zig:98): a decode slot is written again
    /// only after the peer answered its last message, at every width.
    #[test]
    fn a_slot_is_rewritten_only_after_the_peer_answered() {
        for widths in [
            &[1usize, 1, 1][..],
            &[4, 4, 4],
            &[1, 3, 1, 8, 1],
            &[2, 1, 16, 1, 5],
        ] {
            let mut macs: [Vec<Ev>; 2] = [Vec::new(), Vec::new()];
            for (rank, mac) in macs.iter_mut().enumerate() {
                let mut s = Seqs::default();
                for rows in widths {
                    round(mac, &mut s, rank as u32, *rows);
                }
            }
            let both: [&[Ev]; 2] = [&macs[0], &macs[1]];
            for p in 0..2 {
                let mut last = [[None::<u32>; 2]; 3];
                for (w, ev) in both[p].iter().enumerate() {
                    if ev.op != Op::Write {
                        continue;
                    }
                    let slot = &mut last[ev.kind.index()][ev.msg.slot as usize];
                    if let Some(before) = *slot {
                        assert!(
                            answered(both, p, before, w),
                            "rank {p} rewrites {:?} slot {} (message {}) before the peer answered message {before}; widths {widths:?}",
                            ev.kind,
                            ev.msg.slot,
                            ev.msg.flag
                        );
                    }
                    *slot = Some(ev.msg.flag);
                }
            }
        }
    }

    /// Upstream's second walk (tp_seq.zig:122): a message's bytes follow its
    /// own window.
    #[test]
    fn the_message_bytes_follow_the_window() {
        for rows in 1..17 {
            assert_eq!(
                rows * D * 2,
                bytes(Kind::Exchange, 0, rows) + bytes(Kind::Exchange, 1, rows)
            );
            assert_eq!(rows * D * 4, bytes(Kind::Reduce, 1, rows));
            assert_eq!(rows * 8, bytes(Kind::Pick, 0, rows));
        }
        // a 1-row window's merge: rank 1 sends a flag alone
        assert_eq!(0, bytes(Kind::Exchange, 1, 1));
    }

    /// Upstream's third walk (tp_seq.zig:131): both Macs number every message
    /// alike, flags rising in post order.
    #[test]
    fn both_macs_number_every_message_alike() {
        let mut s = [Seqs::default(); 2];
        for slot in s.iter_mut() {
            let m = [
                slot.reduce(),
                slot.exchange(),
                slot.reduce(),
                slot.pick(),
                slot.reduce(),
            ];
            assert_eq!(
                [m[0].flag, m[1].flag, m[2].flag, m[3].flag, m[4].flag],
                [1, 2, 3, 4, 5]
            );
            // reduces alternate by their own count
            assert_eq!([m[0].slot, m[2].slot, m[4].slot], [1, 0, 1]);
        }
        assert_eq!(s[0], s[1]);
        assert_eq!(s[0].next_reduce_slot(), 0);
        assert_eq!(own_rows(0, 1), [0, 1]);
        assert_eq!(own_rows(1, 1), [1, 1]);
    }
}
