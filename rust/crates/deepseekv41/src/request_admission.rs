//! Direct target admission uses the same full-request pool plan as the round
//! planner, before restore or prefill.
//!
//! Port of `zig/src/families/deepseek_v41/request_admission.zig` (36 lines) and
//! its four walks in `request_admission_test.zig` (190 lines, tests at `:109`,
//! `:125`, `:147`, `:190`).
//!
//! Host adaptation: upstream's `Sessions`/target wrapper is not ported, so the
//! two entry points are free functions over the core `session_store::Store` and
//! a pool slot id. The store owns the pool; `pool.slot(slot)` and
//! `pool.book.page` replace upstream's `s.kx.slot`/`s.kx.slot.pool.page`, and
//! the caller passes the lookup `tag` explicitly (upstream's `Sessions::tag()`).
//! The four walks drive a `Host` shim upstream; the port's host-free walks use
//! the same store/pool calls directly and trigger the damaged restore path with
//! a real missing page store (`RestoreError::NoPages`) instead of a boolean
//! `damage` flag. Upstream's `Host.resumePlanned` also carries `sent`/`fail`
//! injection hooks for the device/transport error walk; the port has no
//! transport seam, so that walk asserts fatal restore-error propagation by
//! name through a page store whose partial-page copy fails.

use tensorfold_core::session_pool::Error as PoolError;
use tensorfold_core::session_store::{DropError, Hit, Miss, RestoreError, Store, TierRestoreError};

use crate::kv_sess;

/// A request's resumed position and miss account.
///
/// Upstream: `request_admission.zig:5  pub const Resumed`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Resumed {
    pub at: u64,
    pub damaged: bool,
    pub miss: Miss,
}

/// Why admission or a restore refused.
///
/// Upstream's inferred error set (`error.SlotNotEmpty`, `error.LaneMemory`,
/// `error.RequestTooLarge`, pool/store failures); the wrapped variants keep
/// the core error and its display text.
#[derive(Debug)]
pub enum Error {
    SlotNotEmpty,
    LaneMemory,
    RequestTooLarge,
    Pool(PoolError),
    Disk(tensorfold_core::session_disk::Error),
    Tier(TierRestoreError),
    Drop(DropError),
    Restore(RestoreError),
}

impl Error {
    /// The upstream error name for the literal refusals; wrapped errors keep
    /// their own display.
    #[must_use]
    pub fn name(&self) -> &'static str {
        match self {
            Error::SlotNotEmpty => "SlotNotEmpty",
            Error::LaneMemory => "LaneMemory",
            Error::RequestTooLarge => "RequestTooLarge",
            Error::Pool(_) => "Pool",
            Error::Disk(_) => "Disk",
            Error::Tier(_) => "Tier",
            Error::Drop(_) => "Drop",
            Error::Restore(_) => "Restore",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::SlotNotEmpty => f.write_str("SlotNotEmpty"),
            Error::LaneMemory => f.write_str("LaneMemory"),
            Error::RequestTooLarge => f.write_str("RequestTooLarge"),
            Error::Pool(e) => std::fmt::Display::fmt(e, f),
            Error::Disk(e) => std::fmt::Display::fmt(e, f),
            Error::Tier(e) => std::fmt::Display::fmt(e, f),
            Error::Drop(e) => std::fmt::Display::fmt(e, f),
            Error::Restore(e) => std::fmt::Display::fmt(e, f),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Pool(e) => Some(e),
            Error::Disk(e) => Some(e),
            Error::Tier(e) => Some(e),
            Error::Drop(e) => Some(e),
            Error::Restore(e) => Some(e),
            _ => None,
        }
    }
}

impl From<PoolError> for Error {
    fn from(e: PoolError) -> Self {
        Error::Pool(e)
    }
}

impl From<tensorfold_core::session_disk::Error> for Error {
    fn from(e: tensorfold_core::session_disk::Error) -> Self {
        Error::Disk(e)
    }
}

impl From<TierRestoreError> for Error {
    fn from(e: TierRestoreError) -> Self {
        Error::Tier(e)
    }
}

impl From<DropError> for Error {
    fn from(e: DropError) -> Self {
        Error::Drop(e)
    }
}

impl From<RestoreError> for Error {
    fn from(e: RestoreError) -> Self {
        Error::Restore(e)
    }
}

/// The longest saved entry strictly prefixing `prompt` (one row must remain).
fn find(store: &mut Store<'_>, tag: u32, prompt: &[u32]) -> Option<Hit> {
    let ids: Vec<i32> = prompt
        .iter()
        .map(|&id| i32::try_from(id).expect("prompt token exceeds i32"))
        .collect();
    let hit = store.find(tag, &ids)?;
    if hit.pos >= prompt.len() as u64 {
        None
    } else {
        Some(hit)
    }
}

/// A failed cache restore loses its shared-page credit; re-price the empty
/// slot before any prompt row runs.
///
/// Upstream: `request_admission.zig:8  pub fn resumeRequest` (the lookup `tag`
/// is an explicit parameter here because the `Sessions` wrapper is unported).
///
/// # Errors
/// [`Error::LaneMemory`] when no plan fits even after every spill, a store or
/// pool refusal, or a fatal restore error.
pub fn resume_request(
    store: &mut Store<'_>,
    slot: u32,
    tag: u32,
    prompt: &[u32],
    max_new: u64,
) -> Result<Resumed, Error> {
    let hit = find(store, tag, prompt);
    let r = apply(store, slot, prompt, max_new, hit)?;
    if r.damaged {
        after_miss(store, slot, prompt, max_new)?;
    }
    Ok(r)
}

/// Called after an agreed restore miss, also by the round planner's
/// pre-planned admission path.
///
/// Upstream: `request_admission.zig:17  pub fn afterMiss`.
///
/// # Errors
/// [`Error::SlotNotEmpty`] when the slot is not empty, or any error from the
/// re-priced admission.
pub fn after_miss(
    store: &mut Store<'_>,
    slot: u32,
    prompt: &[u32],
    max_new: u64,
) -> Result<(), Error> {
    if store.pool.slot(slot).len != 0 {
        return Err(Error::SlotNotEmpty);
    }
    let covered =
        u64::from(store.pool.slot(slot).quota.unwrap_or(0)) * u64::from(store.pool.book.page);
    let reply = covered.saturating_sub(prompt.len() as u64 + kv_sess::SLACK);
    store.pool.reserve(slot, None);
    apply(store, slot, prompt, max_new.max(reply), None)?;
    Ok(())
}

/// The round planner's admission into an empty slot: `spills` evicted, `hit`
/// restored, `miss` the account.
fn resume_planned(
    store: &mut Store<'_>,
    slot: u32,
    need: u32,
    hit: Option<Hit>,
    spills: &[u32],
    miss: Miss,
) -> Result<Resumed, Error> {
    if store.pool.slot(slot).len != 0 {
        return Err(Error::SlotNotEmpty);
    }
    for id in spills {
        store.evict(*id)?;
    }
    store.settle_all()?;
    store.pool.reserve(slot, Some(need));
    let Some(entry) = hit else {
        return Ok(Resumed {
            at: 0,
            damaged: false,
            miss,
        });
    };
    match store.restore_ram(entry.id, slot) {
        Ok(_) => Ok(Resumed {
            at: entry.pos,
            damaged: false,
            miss,
        }),
        Err(err) => {
            // A fatal device/transport restore refusal propagates as upstream's
            // lockstep.agreed does; a soft refusal loses the entry and the
            // request falls back to a fresh prefill.
            if crate::lockstep::is_fatal(&err.to_string()) {
                return Err(Error::Restore(err));
            }
            store.drop(entry.id)?;
            Ok(Resumed {
                at: 0,
                damaged: true,
                miss,
            })
        }
    }
}

fn apply(
    store: &mut Store<'_>,
    slot: u32,
    prompt: &[u32],
    max_new: u64,
    hit: Option<Hit>,
) -> Result<Resumed, Error> {
    let mut spills: Vec<u32> = Vec::new();
    let held: Vec<u32> = hit.map(|h| vec![h.id]).unwrap_or_default();
    let capacity = store.pool.slot(slot).capacity;
    let plan = kv_sess::admit(
        store,
        hit.as_ref(),
        prompt.len() as u64,
        max_new,
        capacity,
        &held,
        0,
        &mut spills,
    )
    .map_err(|_| Error::RequestTooLarge)?;
    // Refuse before sending operations, evicting entries or mutating the slot;
    // the lane host queues a LaneMemory job.
    if plan.wait {
        return Err(Error::LaneMemory);
    }
    let miss = store.last;
    resume_planned(store, slot, plan.need, hit, &spills, miss)
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::rc::Rc;

    use tensorfold_core::session_disk::OwnedBlob;
    use tensorfold_core::session_pagestore::{Error as PageError, PageStore};
    use tensorfold_core::session_pool::{Error as PoolError, Family, Layout, Pool};
    use tensorfold_core::session_store::{Bounded, BoundedError, Policy, Store};

    use super::*;

    const FAMS: [Family<'static>; 1] = [Family {
        name: "kv",
        ratio: 1,
        row_bytes: 1,
        split: false,
    }];

    fn layout(page: u32) -> Layout<'static> {
        Layout {
            families: &FAMS,
            page,
        }
    }

    /// Upstream's `Bound`: one byte, no blobs, marks release.
    struct Bound {
        released: Rc<Cell<bool>>,
    }

    impl Bounded for Bound {
        fn nbytes(&self) -> u64 {
            1
        }
        fn blobs(&mut self) -> Result<Vec<OwnedBlob>, BoundedError> {
            Err(BoundedError("Unused".to_string()))
        }
        fn release(&mut self) {
            self.released.set(true);
        }
    }

    /// Upstream `request_admission_test.zig:74  fn save`.
    fn save(store: &mut Store<'_>, slot: u32, ids: &[i32], bound: Box<dyn Bounded>) -> u32 {
        store.pool.ensure(slot, ids.len() as u64).unwrap();
        let id = store.save(slot, bound, ids, 41, 0).unwrap().unwrap();
        let _ = store.pool.release_all(slot).unwrap();
        id
    }

    /// A page store whose partial-page copy refuses with a named backend
    /// error, so the fatal restore path is reachable without a device.
    struct FailCopy {
        error: &'static str,
    }

    impl PageStore for FailCopy {
        fn read(&mut self, _: u32, _: &[u32], _: &mut [u8]) -> Result<(), PageError> {
            Ok(())
        }
        fn write(&mut self, _: u32, _: &[u32], _: &[u8]) -> Result<(), PageError> {
            Ok(())
        }
        fn copy_page(&mut self, _: u32, _: u32, _: u32) -> Result<(), PageError> {
            Err(PageError::Backend(self.error.to_string()))
        }
        fn fence(&mut self) -> Result<u64, PageError> {
            Ok(0)
        }
        fn wait_fence(&mut self, _: u64) -> Result<(), PageError> {
            Ok(())
        }
        fn publish(&mut self) -> Result<(), PageError> {
            Ok(())
        }
    }

    /// Mirrors `request_admission_test.zig:76` `stockGrowth` and its `:109`
    /// test: stock 117029-token admission reclaims idle ownership before the
    /// first piece on each rank.
    #[test]
    fn stock_117029_token_admission_reclaims_idle_ownership_before_first_piece_on_each_rank() {
        for (world, rank) in [(1u32, 0u32), (2, 0), (2, 1)] {
            let mut pool = Pool::init(layout(512), 2_100_224, world, rank).unwrap();
            let idle = pool.new_slot(2_100_224).unwrap();
            let active = pool.new_slot(655_360).unwrap();
            let next = pool.new_slot(655_360).unwrap();
            let mut store = Store::new(
                pool,
                Policy {
                    ram_bytes: 1 << 30,
                    ..Policy::default()
                },
            );
            let ids = vec![7i32; 1_990_000];
            let released = Rc::new(Cell::new(false));
            save(
                &mut store,
                idle,
                &ids,
                Box::new(Bound {
                    released: Rc::clone(&released),
                }),
            );
            let prompt = vec![9u32; 117_029];
            assert!(
                store.pool.book.available() > 0
                    && u64::from(store.pool.book.available()) * u64::from(store.pool.book.page)
                        < prompt.len() as u64
            );
            let _ = resume_request(&mut store, active, 41, &prompt, 256).unwrap();
            assert!(store.stats.drops > 0 && released.get());
            assert!(
                store.pool.slot(active).quota.unwrap()
                    >= ((prompt.len() as u64 + 256 + kv_sess::SLACK).div_ceil(512)) as u32
            );
            // A concurrent request cannot consume the active request's
            // unmapped reservation.
            let _ = resume_request(&mut store, next, 41, &prompt, 256).unwrap();
            store.pool.ensure(active, 65_536).unwrap();
            store.pool.ensure(next, 65_536).unwrap();
            store
                .pool
                .ensure(active, prompt.len() as u64 + 256)
                .unwrap();
            store.pool.ensure(next, prompt.len() as u64 + 256).unwrap();
            let _ = store.pool.release_all(active).unwrap();
            let _ = store.pool.release_all(next).unwrap();
            assert_eq!(store.pool.book.npages, store.pool.book.available());
        }
    }

    /// Mirrors `request_admission_test.zig:125`: active reservations refuse
    /// without mutation, partial prefill rollback permits the next request.
    #[test]
    fn active_reservations_refuse_without_mutation_and_partial_prefill_rollback_permits_next_request()
     {
        let mut pool = Pool::init(layout(16), 512, 1, 0).unwrap();
        let active = pool.new_slot(512).unwrap();
        let next = pool.new_slot(512).unwrap();
        let mut store = Store::new(pool, Policy::default());
        let prompt = [4u32; 300];
        let _ = resume_request(&mut store, active, 41, &prompt, 64).unwrap();
        store.pool.ensure(active, 128).unwrap();
        let free = store.pool.book.free_pages();
        let available = store.pool.book.available();
        let refused = resume_request(&mut store, next, 41, &prompt, 64);
        assert!(matches!(refused, Err(Error::LaneMemory)));
        assert_eq!(free, store.pool.book.free_pages());
        assert_eq!(available, store.pool.book.available());
        assert_eq!(store.pool.slot(next).len, 0);
        assert_eq!(store.pool.slot(next).quota, None);
        // A refused growth leaves the partial prompt untouched, then release
        // returns pages and its remaining quota.
        assert_eq!(store.pool.ensure(next, 512), Err(PoolError::PoolExhausted));
        assert_eq!(store.pool.slot(active).len, 8);
        let _ = store.pool.release_all(active).unwrap();
        let _ = resume_request(&mut store, next, 41, &prompt, 64).unwrap();
        store.pool.ensure(next, prompt.len() as u64 + 64).unwrap();
        let _ = store.pool.release_all(next).unwrap();
        assert_eq!(store.pool.book.npages, store.pool.book.available());
    }

    /// Mirrors `request_admission_test.zig:147`: a damaged RAM hit re-prices
    /// its lost shared credit, device and transport errors propagate.
    #[test]
    fn damaged_ram_hit_reprices_lost_shared_credit_and_device_transport_errors_propagate() {
        let mut pool = Pool::init(layout(16), 512, 1, 0).unwrap();
        let idle = pool.new_slot(512).unwrap();
        let active = pool.new_slot(512).unwrap();
        let mut store = Store::new(pool, Policy::default());
        let ids = [7i32; 128];
        let released = Rc::new(Cell::new(false));
        let id = save(
            &mut store,
            idle,
            &ids,
            Box::new(Bound {
                released: Rc::clone(&released),
            }),
        );
        let prompt = [7u32; 300];
        // No page store: restore_ram refuses with NoPages (a soft refusal),
        // which drops the damaged entry and runs afterMiss.
        let r = resume_request(&mut store, active, 41, &prompt, 64).unwrap();
        assert!(r.damaged && r.at == 0);
        assert!(released.get());
        assert!(!store.index.entry(id).live);
        store.pool.ensure(active, prompt.len() as u64 + 64).unwrap();
        let _ = store.pool.release_all(active).unwrap();
        // Upstream injects CudaFailed/PeerFailed into Host::resumePlanned; the
        // free functions have no transport seam, so drive the same fatal
        // restore propagation through a partial-page copy refusal.
        let short_ids = [7i32; 127];
        for name in ["CudaFailed", "PeerFailed"] {
            let _ = store.pool.release_all(active).unwrap();
            store.pages = Some(Box::new(FailCopy { error: name }));
            let released2 = Rc::new(Cell::new(false));
            let short = save(
                &mut store,
                idle,
                &short_ids,
                Box::new(Bound {
                    released: Rc::clone(&released2),
                }),
            );
            let err = resume_request(&mut store, active, 41, &prompt, 64)
                .expect_err("fatal restore refusal");
            match &err {
                Error::Restore(RestoreError::Pages(PageError::Backend(text))) => {
                    assert_eq!(text, name);
                }
                other => panic!("unexpected {other:?}"),
            }
            assert_eq!(err.to_string(), name);
            assert_eq!(store.pool.slot(active).len, 0);
            store.drop(short).unwrap();
            store.pages = None;
        }
    }

    /// Mirrors `request_admission_test.zig:190`: a planned restore miss
    /// preserves the original reply reservation.
    #[test]
    fn planned_restore_miss_preserves_the_original_reply_reservation() {
        let mut pool = Pool::init(layout(16), 512, 1, 0).unwrap();
        let slot = pool.new_slot(512).unwrap();
        pool.reserve(slot, Some(24));
        let mut store = Store::new(pool, Policy::default());
        let prompt = [7u32; 128];
        after_miss(&mut store, slot, &prompt, 0).unwrap();
        assert_eq!(store.pool.slot(slot).quota, Some(24));
        store.pool.ensure(slot, 320).unwrap();
        let _ = store.pool.release_all(slot).unwrap();
    }
}
