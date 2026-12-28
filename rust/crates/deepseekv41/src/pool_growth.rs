//! A pre-launch pool transaction: every rank maps its rows or every rank
//! restores the previous page ownership.
//!
//! Port of `zig/src/families/deepseek_v41/pool_growth.zig` (57 lines) and its
//! five walks in `pool_growth_test.zig` (146 lines). Upstream's `*Slot` needs
//! become pool slot ids; the pool's book is passed to each slot method, so a
//! transaction borrows the pool once and touches slots and book together.

use tensorfold_core::session_pool::{pages_for, Error as PoolError, Origin, Pool};

use crate::lockstep::Agree;

/// One slot's growth need: map every page holding positions < `end`.
///
/// Upstream: `pool_growth.zig:6  pub const Need`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Need {
    /// The slot's id in the [`Pool`].
    pub slot: u32,
    pub end: u64,
}

/// A growth transaction's refusal.
///
/// Upstream returns `error.Slots`, `error.PastCapacity`, the slot methods'
/// errors and the agreement's own error. The agreement's error keeps its
/// source box so a transport failure is still fatal (`lockstep::is_fatal`).
#[derive(Debug)]
pub enum Error {
    Slots,
    PastCapacity,
    PoolExhausted,
    SlotNotEmpty,
    DoubleFree,
    BadPool,
    ResidueMismatch,
    Agreement(Box<dyn std::error::Error>),
}

impl Error {
    /// The upstream error's name.
    #[must_use]
    pub fn name(&self) -> &'static str {
        match self {
            Error::Slots => "Slots",
            Error::PastCapacity => "PastCapacity",
            Error::PoolExhausted => "PoolExhausted",
            Error::SlotNotEmpty => "SlotNotEmpty",
            Error::DoubleFree => "DoubleFree",
            Error::BadPool => "BadPool",
            Error::ResidueMismatch => "ResidueMismatch",
            Error::Agreement(_) => "Agreement",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Agreement(e) => std::fmt::Display::fmt(e, f),
            other => f.write_str(other.name()),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Agreement(e) => Some(e.as_ref()),
            _ => None,
        }
    }
}

impl PartialEq for Error {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Error::Agreement(a), Error::Agreement(b)) => a.to_string() == b.to_string(),
            (Error::Agreement(_), _) | (_, Error::Agreement(_)) => false,
            _ => self.name() == other.name(),
        }
    }
}

impl From<PoolError> for Error {
    fn from(err: PoolError) -> Self {
        match err {
            PoolError::PoolExhausted => Error::PoolExhausted,
            PoolError::PastCapacity => Error::PastCapacity,
            PoolError::SlotNotEmpty => Error::SlotNotEmpty,
            PoolError::DoubleFree => Error::DoubleFree,
            PoolError::BadPool => Error::BadPool,
            PoolError::ResidueMismatch => Error::ResidueMismatch,
        }
    }
}

/// No device table or model state is changed here; failed agreement retains
/// ownership for fatal teardown.
///
/// Upstream: `pool_growth.zig:9  pub fn reserve`.
///
/// # Errors
/// [`Error::Slots`] for more than 16 needs, a repeated slot or an unknown slot;
/// [`Error::PastCapacity`] for a need past the slot's capacity;
/// [`Error::PoolExhausted`] when the growth cannot be agreed or does not fit
/// (rolled back to the prior pages, quotas and origins); a slot method's
/// error; or [`Error::Agreement`] when the rank agreement itself fails (the
/// tentative mapping is retained).
pub fn reserve(
    pool: &mut Pool<'_>,
    agree: Option<&mut dyn Agree>,
    needs: &[Need],
) -> Result<(), Error> {
    if needs.len() > 16 {
        return Err(Error::Slots);
    }
    let page = pool.book.page;
    let mut before = [0u64; 16];
    let mut over = [0u32; 16];
    let mut quota = [None::<u32>; 16];
    let mut origin = [None::<Origin>; 16];
    for (i, n) in needs.iter().enumerate() {
        let slot = pool.slots.get(n.slot as usize).ok_or(Error::Slots)?;
        if n.end > u64::from(slot.max_pages) * u64::from(page) {
            return Err(Error::PastCapacity);
        }
        before[i] = slot.tokens(page);
        over[i] = slot.over;
        quota[i] = slot.quota;
        origin[i] = slot.origin;
        for prior in &needs[..i] {
            if prior.slot == n.slot {
                return Err(Error::Slots);
            }
        }
    }
    // No new page: ensure cannot refuse on any rank, so skip the vote; the
    // lockstep lengths make this rank-symmetric.
    if !grows(pool, needs) {
        return Ok(());
    }
    let Pool { book, slots, .. } = pool;
    let mut ok = true;
    for n in needs {
        let slot = slots.get_mut(n.slot as usize).ok_or(Error::Slots)?;
        // Unadmitted callers may grow only into pages that no live request
        // reserved.
        if slot.quota.is_none() {
            let len = slot.len;
            slot.reserve(book, Some(len));
        }
        match slot.ensure(book, n.end) {
            Ok(()) => {}
            Err(PoolError::PoolExhausted) => {
                ok = false;
                break;
            }
            Err(err) => return Err(Error::from(err)),
        }
    }
    if let Some(a) = agree {
        ok = a.all(ok).map_err(Error::Agreement)?;
    }
    if !ok {
        for (i, n) in needs.iter().enumerate() {
            let slot = slots.get_mut(n.slot as usize).ok_or(Error::Slots)?;
            let _ = slot.truncate(book, before[i])?;
            slot.reserve(book, quota[i]);
            slot.over = over[i];
            slot.origin = origin[i];
        }
        return Err(Error::PoolExhausted);
    }
    for (i, n) in needs.iter().enumerate() {
        if quota[i].is_none() {
            let slot = slots.get_mut(n.slot as usize).ok_or(Error::Slots)?;
            slot.reserve(book, None);
            slot.over = over[i];
        }
    }
    Ok(())
}

/// Some need maps a page past its slot's mapped length (`Slot::ensure`'s own
/// test), the only case a rank can refuse.
///
/// Upstream: `pool_growth.zig:54  pub fn grows`.
#[must_use]
pub fn grows(pool: &Pool<'_>, needs: &[Need]) -> bool {
    for n in needs {
        let Some(slot) = pool.slots.get(n.slot as usize) else {
            continue;
        };
        if pages_for(n.end, pool.book.page) > slot.len {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU8, Ordering};

    use super::*;
    use tensorfold_core::session_pool::{Family, Layout};

    const FAMS: [Family<'static>; 1] = [Family {
        name: "kv",
        ratio: 1,
        row_bytes: 1,
        split: false,
    }];

    fn layout() -> Layout<'static> {
        Layout {
            families: &FAMS,
            page: 16,
        }
    }

    #[derive(Debug)]
    struct NamedError(&'static str);

    impl std::fmt::Display for NamedError {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str(self.0)
        }
    }

    impl std::error::Error for NamedError {}

    struct Pair {
        votes: [AtomicU8; 2],
    }

    impl Default for Pair {
        fn default() -> Self {
            Pair {
                votes: [AtomicU8::new(0), AtomicU8::new(0)],
            }
        }
    }

    impl Pair {
        fn all(&self, me: usize, ok: bool) -> Result<bool, Box<dyn std::error::Error>> {
            self.votes[me].store(if ok { 1 } else { 2 }, Ordering::Release);
            let mut spins: u64 = 0;
            while self.votes[1 - me].load(Ordering::Acquire) == 0 {
                spins += 1;
                if spins > 1 << 32 {
                    return Err(Box::new(NamedError("Timeout")));
                }
                std::hint::spin_loop();
            }
            Ok(ok && self.votes[1 - me].load(Ordering::Acquire) == 1)
        }
    }

    struct Rank<'a> {
        pair: &'a Pair,
        me: usize,
        slot: u32,
        end: u64,
        err: Option<Error>,
    }

    impl Agree for Rank<'_> {
        fn all(&mut self, ok: bool) -> Result<bool, Box<dyn std::error::Error>> {
            self.pair.all(self.me, ok)
        }
    }

    impl Rank<'_> {
        fn run(&mut self, pool: &mut Pool<'_>) {
            let need = Need {
                slot: self.slot,
                end: self.end,
            };
            if let Err(err) = reserve(pool, Some(self), &[need]) {
                self.err = Some(err);
            }
        }

        fn outcome(&self) -> String {
            match &self.err {
                None => "ok".to_owned(),
                Some(Error::PoolExhausted) => "PoolExhausted".to_owned(),
                Some(err) => err.to_string(),
            }
        }
    }

    /// Mirrors `pool_growth_test.zig:34`: one rank out of pages rolls back both
    /// ranks before device table upload, then both retry.
    #[test]
    fn one_rank_out_of_pages_rolls_back_both_ranks_before_device_table_upload_then_both_retry() {
        let mut pools = [
            Pool::init(layout(), 512, 2, 0).expect("rank 0 pool"),
            Pool::init(layout(), 512, 2, 1).expect("rank 1 pool"),
        ];
        let [p0, p1] = &mut pools;
        let s0 = p0.new_slot(512).expect("slot 0");
        let s1 = p1.new_slot(512).expect("slot 1");
        let occupied = p1.new_slot(512).expect("occupied");
        p1.ensure(occupied, 384).expect("occupied pages");
        let pair = Pair::default();
        let (ea, eb) = std::thread::scope(|scope| {
            let a = scope.spawn(|| {
                let mut rank = Rank {
                    pair: &pair,
                    me: 0,
                    slot: s0,
                    end: 256,
                    err: None,
                };
                rank.run(p0);
                rank.outcome()
            });
            let b = scope.spawn(|| {
                let mut rank = Rank {
                    pair: &pair,
                    me: 1,
                    slot: s1,
                    end: 256,
                    err: None,
                };
                rank.run(p1);
                rank.outcome()
            });
            (a.join().expect("rank 0 join"), b.join().expect("rank 1 join"))
        });
        assert_eq!(ea, "PoolExhausted");
        assert_eq!(eb, "PoolExhausted");
        assert_eq!(p0.slot(s0).len, 0);
        assert_eq!(p0.slot(s0).over, 0);
        assert_eq!(p1.slot(s1).len, 0);
        assert_eq!(p1.slot(s1).over, 0);
        assert_eq!(p0.book.free_pages(), 32);
        assert_eq!(p1.book.free_pages(), 8);
        p1.release_all(occupied).expect("release occupied");
        let pair = Pair::default();
        let (ea, eb) = std::thread::scope(|scope| {
            let c = scope.spawn(|| {
                let mut rank = Rank {
                    pair: &pair,
                    me: 0,
                    slot: s0,
                    end: 256,
                    err: None,
                };
                rank.run(p0);
                rank.outcome()
            });
            let d = scope.spawn(|| {
                let mut rank = Rank {
                    pair: &pair,
                    me: 1,
                    slot: s1,
                    end: 256,
                    err: None,
                };
                rank.run(p1);
                rank.outcome()
            });
            (c.join().expect("rank 0 join"), d.join().expect("rank 1 join"))
        });
        assert_eq!(ea, "ok");
        assert_eq!(eb, "ok");
        assert_eq!(p0.slot(s0).len, 16);
        assert_eq!(p1.slot(s1).len, 16);
        p0.release_all(s0).expect("release rank 0");
        p1.release_all(s1).expect("release rank 1");
    }

    /// Mirrors `pool_growth_test.zig:69`: batch refusal restores earlier
    /// tentative maps and preserves partial prefill ownership.
    #[test]
    fn batch_refusal_restores_earlier_tentative_maps_and_preserves_partial_prefill_ownership() {
        let mut pool = Pool::init(layout(), 512, 1, 0).expect("pool");
        let first = pool.new_slot(512).expect("first");
        let second = pool.new_slot(512).expect("second");
        pool.ensure(first, 64).expect("first prefill");
        pool.ensure(second, 64).expect("second prefill");
        let before = pool.book.free_pages();
        let needs = [
            Need {
                slot: first,
                end: 256,
            },
            Need {
                slot: second,
                end: 512,
            },
        ];
        assert!(matches!(
            reserve(&mut pool, None, &needs),
            Err(Error::PoolExhausted)
        ));
        assert_eq!(pool.book.free_pages(), before);
        assert_eq!(pool.slot(first).len, 4);
        assert_eq!(pool.slot(second).len, 4);
        pool.release_all(first).expect("release first");
        pool.release_all(second).expect("release second");
        reserve(
            &mut pool,
            None,
            &[Need {
                slot: first,
                end: 512,
            }],
        )
        .expect("whole slot");
        pool.release_all(first).expect("release whole");
        assert_eq!(pool.book.npages, pool.book.available());
    }

    /// Mirrors `pool_growth_test.zig:89`: a failed transport agreement
    /// propagates as fatal and retains the tentative owner.
    #[test]
    fn a_failed_transport_agreement_propagates_as_fatal_and_retains_the_tentative_owner() {
        struct Fail;
        impl Agree for Fail {
            fn all(&mut self, _: bool) -> Result<bool, Box<dyn std::error::Error>> {
                Err(Box::new(NamedError("PeerFailed")))
            }
        }
        let mut pool = Pool::init(layout(), 512, 1, 0).expect("pool");
        let slot = pool.new_slot(512).expect("slot");
        let mut fail = Fail;
        let err = reserve(
            &mut pool,
            Some(&mut fail),
            &[Need { slot, end: 128 }],
        )
        .expect_err("transport failure");
        match &err {
            Error::Agreement(source) => assert_eq!(source.to_string(), "PeerFailed"),
            other => panic!("unexpected {other:?}"),
        }
        assert_eq!(pool.slot(slot).len, 8);
        pool.release_all(slot).expect("release");
    }

    /// Mirrors `pool_growth_test.zig:104`: an unadmitted caller cannot consume
    /// another active request's reservation.
    #[test]
    fn an_unadmitted_caller_cannot_consume_another_active_requests_reservation() {
        let mut pool = Pool::init(layout(), 512, 1, 0).expect("pool");
        let active = pool.new_slot(512).expect("active");
        let other = pool.new_slot(512).expect("other");
        pool.reserve(active, Some(24));
        assert!(matches!(
            reserve(
                &mut pool,
                None,
                &[Need {
                    slot: other,
                    end: 256,
                }]
            ),
            Err(Error::PoolExhausted)
        ));
        assert_eq!(pool.slot(other).len, 0);
        assert_eq!(pool.slot(other).quota, None);
        assert_eq!(pool.book.available(), 8);
        reserve(
            &mut pool,
            None,
            &[Need {
                slot: active,
                end: 384,
            }],
        )
        .expect("active grows in its quota");
        pool.release_all(active).expect("release active");
        reserve(
            &mut pool,
            None,
            &[Need {
                slot: other,
                end: 512,
            }],
        )
        .expect("other takes freed pages");
        pool.release_all(other).expect("release other");
    }

    /// Mirrors `pool_growth_test.zig:120`: a need within mapped pages skips
    /// the rank vote and leaves ownership, quota and overage as they were.
    #[test]
    fn a_need_within_mapped_pages_skips_the_rank_vote_and_leaves_ownership_quota_and_overage_as_they_were()
    {
        let mut pool = Pool::init(layout(), 512, 2, 0).expect("pool");
        let slot = pool.new_slot(512).expect("slot");
        pool.ensure(slot, 100).expect("initial map");
        struct Count {
            n: u32,
        }
        impl Agree for Count {
            fn all(&mut self, ok: bool) -> Result<bool, Box<dyn std::error::Error>> {
                self.n += 1;
                Ok(ok)
            }
        }
        let mut votes = Count { n: 0 };
        let free = pool.book.free_pages();
        for end in [1u64, 100, 112] {
            reserve(&mut pool, Some(&mut votes), &[Need { slot, end }]).expect("in pages");
        }
        assert_eq!(votes.n, 0);
        assert_eq!(pool.slot(slot).len, 7);
        assert_eq!(pool.slot(slot).quota, None);
        assert_eq!(pool.slot(slot).over, 0);
        assert_eq!(pool.book.free_pages(), free);
        reserve(
            &mut pool,
            Some(&mut votes),
            &[Need { slot, end: 113 }],
        )
        .expect("past mapped pages");
        assert_eq!(votes.n, 1);
        assert_eq!(pool.slot(slot).len, 8);
        pool.release_all(slot).expect("release");
    }
}
