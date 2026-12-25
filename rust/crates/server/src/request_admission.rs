//! Opt-in admission for model-using HTTP requests: in-flight caps and
//! per-key rates, held until the reply ends.
//!
//! Port of `zig/src/server/request_admission.zig` (227 lines). The upstream
//! `std.Io.Mutex` and raw `i96` clock become a `std::sync::Mutex` and `i128`
//! nanoseconds; leases borrow their controller instead of carrying a pointer.

use std::sync::{Arc, Mutex};

/// Upstream: `request_admission.zig:4  pub const max_limit`.
pub const MAX_LIMIT: u32 = 128;
/// Upstream: `request_admission.zig:5  pub const principal_capacity`.
pub const PRINCIPAL_CAPACITY: usize = 128;
/// Upstream: `request_admission.zig:6  pub const max_rate`.
pub const MAX_RATE: u32 = 100_000;
/// One second in nanoseconds. Upstream: `request_admission.zig:7  const token`.
const TOKEN_NS: u64 = 1_000_000_000;

/// A verified key's digest; `None` is every request of a server without keys.
///
/// Upstream: `request_admission.zig:9  pub const Principal`.
pub type Principal = Option<[u8; 32]>;

/// The admission limits; all zero is the default.
///
/// Upstream: `request_admission.zig:11  pub const Limits`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Limits {
    pub max_inflight: u32,
    pub max_inflight_per_key: u32,
    pub requests_per_second: u32,
    pub request_burst: u32,
}

impl Limits {
    /// All zero, the default: no request is counted, reserved or refused.
    ///
    /// Upstream: `request_admission.zig:18  pub fn enabled`.
    pub fn enabled(self) -> bool {
        self.max_inflight > 0
            || self.max_inflight_per_key > 0
            || self.requests_per_second > 0
    }
}

/// Why a request was refused.
///
/// Upstream: `request_admission.zig:23  pub const Reason`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reason {
    GlobalLimit,
    KeyLimit,
    PrincipalCapacity,
    RateLimit,
}

/// A refusal and the seconds after which to retry.
///
/// Upstream: `request_admission.zig:24  pub const Refusal`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Refusal {
    pub reason: Reason,
    pub retry_after_s: u32,
}

impl Default for Refusal {
    fn default() -> Refusal {
        Refusal {
            reason: Reason::GlobalLimit,
            retry_after_s: 1,
        }
    }
}

/// The counters `/metrics` reads.
///
/// Upstream: `request_admission.zig:25  pub const Snapshot`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Snapshot {
    pub inflight: u32,
    pub peak: u32,
    pub principals: u32,
    pub admitted: u64,
    pub rejected_global: u64,
    pub rejected_key: u64,
    pub rejected_capacity: u64,
    pub rejected_rate: u64,
    pub rate_buckets: u32,
}

#[derive(Clone, Copy, Debug, Default)]
struct Slot {
    principal: Principal,
    count: u32,
    occupied: bool,
    rate: u32,
    capacity: u64,
    credit: u64,
    updated_ns: i128,
}

impl Slot {
    /// Credit available at `now_ns`, integer nanosecond-tokens without
    /// floating-point drift. Upstream: `request_admission.zig:46  fn available`.
    fn available(&self, now_ns: i128) -> u64 {
        if self.rate == 0 || now_ns <= self.updated_ns {
            return self.credit;
        }
        let missing = self.capacity - self.credit;
        let fill_ns = missing.div_ceil(u64::from(self.rate));
        let elapsed = u64::try_from(now_ns.saturating_sub(self.updated_ns))
            .unwrap_or(u64::MAX)
            .min(fill_ns);
        self.credit
            .saturating_add(elapsed.saturating_mul(u64::from(self.rate)))
            .min(self.capacity)
    }

    /// Upstream: `request_admission.zig:54  fn replenish`.
    fn replenish(&mut self, now_ns: i128) {
        self.credit = self.available(now_ns);
        self.updated_ns = self.updated_ns.max(now_ns);
    }
}

/// A held admission place; releasing once gives back every place it holds.
///
/// Upstream: `request_admission.zig:60  pub const Lease`.
pub struct Lease<'a> {
    owner: &'a Controller,
    slot: Option<usize>,
    released: bool,
    extra: u32,
}

impl Lease<'_> {
    /// Upstream: `request_admission.zig:67  pub fn release`.
    pub fn release(&mut self) {
        if self.released {
            return;
        }
        let mut inner = self.owner.lock();
        let held = 1 + self.extra;
        debug_assert!(inner.inflight >= held);
        inner.inflight -= held;
        if let Some(i) = self.slot {
            let slot = &mut inner.slots[i];
            debug_assert!(slot.count >= held);
            slot.count -= held;
            if slot.count == 0 && slot.rate == 0 {
                *slot = Slot::default();
            }
        }
        self.released = true;
    }

    /// `extra` more in-flight places, all or none, under acquire's caps (the
    /// rate charges once); `None`: taken. Upstream: `request_admission.zig:84
    /// pub fn widen`.
    pub fn widen(&mut self, limits: Limits, extra: u32) -> Option<Refusal> {
        let mut inner = self.owner.lock();
        if limits.max_inflight > 0 && inner.inflight + extra > limits.max_inflight {
            inner.rejected_global = inner.rejected_global.saturating_add(1);
            return Some(Refusal {
                reason: Reason::GlobalLimit,
                retry_after_s: 1,
            });
        }
        if let Some(i) = self.slot {
            if limits.max_inflight_per_key > 0
                && inner.slots[i].count + extra > limits.max_inflight_per_key
            {
                inner.rejected_key = inner.rejected_key.saturating_add(1);
                return Some(Refusal {
                    reason: Reason::KeyLimit,
                    retry_after_s: 1,
                });
            }
        }
        inner.inflight += extra;
        inner.peak = inner.peak.max(inner.inflight);
        if let Some(i) = self.slot {
            inner.slots[i].count += extra;
        }
        self.extra += extra;
        None
    }
}

/// An admission place owned through an `Arc<Controller>`, movable across
/// threads and into a holder that outlives a route such as a background
/// Responses job (upstream `request_gate.Held`'s lease handoff). It
/// releases on drop once; explicit `release` is idempotent.
pub struct Held {
    controller: Arc<Controller>,
    slot: Option<usize>,
    released: bool,
    extra: u32,
}

impl Held {
    /// Acquire an admission place on `controller` at the current clock.
    pub fn acquire(
        controller: &Arc<Controller>,
        limits: Limits,
        principal: Principal,
    ) -> std::result::Result<Held, Refusal> {
        Held::acquire_at(controller, limits, principal, crate::clock::now_ns())
    }

    /// Acquire at an explicit time (the boundary tests' seam).
    pub fn acquire_at(
        controller: &Arc<Controller>,
        limits: Limits,
        principal: Principal,
        now_ns: i128,
    ) -> std::result::Result<Held, Refusal> {
        let slot = controller.acquire_slot(limits, principal, now_ns)?;
        Ok(Held {
            controller: Arc::clone(controller),
            slot,
            released: false,
            extra: 0,
        })
    }

    /// Release every place this lease holds; safe to call more than once.
    pub fn release(&mut self) {
        if self.released {
            return;
        }
        let mut inner = self.controller.lock();
        let held = 1 + self.extra;
        debug_assert!(inner.inflight >= held);
        inner.inflight -= held;
        if let Some(i) = self.slot {
            let slot = &mut inner.slots[i];
            debug_assert!(slot.count >= held);
            slot.count -= held;
            if slot.count == 0 && slot.rate == 0 {
                *slot = Slot::default();
            }
        }
        self.released = true;
        self.extra = 0;
    }

    /// `extra` more in-flight places, all or none, under acquire's caps.
    pub fn widen(&mut self, limits: Limits, extra: u32) -> Option<Refusal> {
        let mut inner = self.controller.lock();
        if limits.max_inflight > 0 && inner.inflight + extra > limits.max_inflight {
            inner.rejected_global = inner.rejected_global.saturating_add(1);
            return Some(Refusal {
                reason: Reason::GlobalLimit,
                retry_after_s: 1,
            });
        }
        if let Some(i) = self.slot {
            if limits.max_inflight_per_key > 0
                && inner.slots[i].count + extra > limits.max_inflight_per_key
            {
                inner.rejected_key = inner.rejected_key.saturating_add(1);
                return Some(Refusal {
                    reason: Reason::KeyLimit,
                    retry_after_s: 1,
                });
            }
        }
        inner.inflight += extra;
        inner.peak = inner.peak.max(inner.inflight);
        if let Some(i) = self.slot {
            inner.slots[i].count += extra;
        }
        self.extra += extra;
        None
    }

    /// The number of in-flight places this lease holds now (0 once released).
    pub fn held(&self) -> u32 {
        if self.released {
            0
        } else {
            1 + self.extra
        }
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        self.release();
    }
}

/// An acquire's result.
///
/// Upstream: `request_admission.zig:104  pub const Result`.
pub enum Result<'a> {
    Accepted(Lease<'a>),
    Rejected(Refusal),
}

struct Inner {
    slots: [Slot; PRINCIPAL_CAPACITY],
    inflight: u32,
    peak: u32,
    admitted: u64,
    rejected_global: u64,
    rejected_key: u64,
    rejected_capacity: u64,
    rejected_rate: u64,
}

impl Default for Inner {
    fn default() -> Inner {
        Inner {
            slots: [Slot::default(); PRINCIPAL_CAPACITY],
            inflight: 0,
            peak: 0,
            admitted: 0,
            rejected_global: 0,
            rejected_key: 0,
            rejected_capacity: 0,
            rejected_rate: 0,
        }
    }
}

/// The admission controller shared by the server's routes.
///
/// Upstream: `request_admission.zig:106  pub const Controller`.
#[derive(Default)]
pub struct Controller {
    inner: Mutex<Inner>,
}

impl Controller {
    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Upstream: `request_admission.zig:117  pub fn acquire`.
    pub fn acquire(&self, limits: Limits, principal: Principal) -> Result<'_> {
        self.acquire_at(limits, principal, crate::clock::now_ns())
    }

    /// Credit is integer nanosecond-tokens on the monotonic clock; an explicit
    /// time keeps the boundary tests exact.
    ///
    /// Upstream: `request_admission.zig:122  pub fn acquireAt`.
    pub fn acquire_at(&self, limits: Limits, principal: Principal, now_ns: i128) -> Result<'_> {
        match self.acquire_slot(limits, principal, now_ns) {
            Ok(slot) => Result::Accepted(Lease {
                owner: self,
                slot,
                released: false,
                extra: 0,
            }),
            Err(refusal) => Result::Rejected(refusal),
        }
    }

    /// The shared acquire body, returning the slot index to attach to a
    /// borrowed or owned lease.
    fn acquire_slot(
        &self,
        limits: Limits,
        principal: Principal,
        now_ns: i128,
    ) -> std::result::Result<Option<usize>, Refusal> {
        let mut c = self.lock();
        if limits.max_inflight > 0 && c.inflight >= limits.max_inflight {
            c.rejected_global = c.rejected_global.saturating_add(1);
            return Err(Refusal {
                reason: Reason::GlobalLimit,
                retry_after_s: 1,
            });
        }
        let mut index: Option<usize> = None;
        if limits.max_inflight_per_key > 0 || limits.requests_per_second > 0 {
            let mut empty: Option<usize> = None;
            for (i, slot) in c.slots.iter().enumerate() {
                if !slot.occupied {
                    if empty.is_none() {
                        empty = Some(i);
                    }
                } else if same(slot.principal, principal) {
                    index = Some(i);
                    break;
                } else if empty.is_none()
                    && slot.count == 0
                    && slot.available(now_ns) == slot.capacity
                {
                    empty = Some(i); // idle with full credit: reusing it refunds nothing
                }
            }
            if let Some(i) = index {
                if limits.max_inflight_per_key > 0
                    && c.slots[i].count >= limits.max_inflight_per_key
                {
                    c.rejected_key = c.rejected_key.saturating_add(1);
                    return Err(Refusal {
                        reason: Reason::KeyLimit,
                        retry_after_s: 1,
                    });
                }
            } else {
                index = empty;
                let Some(i) = index else {
                    c.rejected_capacity = c.rejected_capacity.saturating_add(1);
                    return Err(Refusal {
                        reason: Reason::PrincipalCapacity,
                        retry_after_s: 1,
                    });
                };
                let burst = if limits.request_burst == 0 {
                    limits.requests_per_second
                } else {
                    limits.request_burst
                };
                let capacity = u64::from(burst) * TOKEN_NS;
                c.slots[i] = Slot {
                    principal,
                    occupied: true,
                    rate: limits.requests_per_second,
                    capacity,
                    credit: capacity,
                    updated_ns: now_ns,
                    count: 0,
                };
            }
            let slot = &mut c.slots[index.expect("assigned above")];
            if slot.rate > 0 {
                slot.replenish(now_ns);
                if slot.credit < TOKEN_NS {
                    let wait_ns = (TOKEN_NS - slot.credit).div_ceil(u64::from(slot.rate));
                    let wait_s = wait_ns.div_ceil(TOKEN_NS);
                    let retry_after_s = u32::try_from(wait_s.max(1)).unwrap_or(u32::MAX);
                    c.rejected_rate = c.rejected_rate.saturating_add(1);
                    return Err(Refusal {
                        reason: Reason::RateLimit,
                        retry_after_s,
                    });
                }
                slot.credit -= TOKEN_NS;
            }
            slot.count += 1;
        }
        c.inflight += 1;
        c.peak = c.peak.max(c.inflight);
        c.admitted = c.admitted.saturating_add(1);
        Ok(index)
    }

    /// Upstream: `request_admission.zig:183  pub fn snapshot`.
    pub fn snapshot(&self) -> Snapshot {
        let c = self.lock();
        let mut principals: u32 = 0;
        let mut rate_buckets: u32 = 0;
        for slot in &c.slots {
            if slot.count > 0 {
                principals += 1;
            }
            if slot.occupied && slot.rate > 0 {
                rate_buckets += 1;
            }
        }
        Snapshot {
            inflight: c.inflight,
            peak: c.peak,
            principals,
            admitted: c.admitted,
            rejected_global: c.rejected_global,
            rejected_key: c.rejected_key,
            rejected_capacity: c.rejected_capacity,
            rejected_rate: c.rejected_rate,
            rate_buckets,
        }
    }
}

/// Timing-safe digest comparison, `None` matching `None` only.
///
/// Upstream: `request_admission.zig:203  fn same`.
fn same(a: Principal, b: Principal) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => {
            let mut diff = 0u8;
            for (x, y) in x.iter().zip(y.iter()) {
                diff |= x ^ y;
            }
            diff == 0
        }
        _ => false,
    }
}

/// Upstream: `request_admission.zig:211  pub fn code`.
pub fn code(reason: Reason) -> &'static str {
    match reason {
        Reason::GlobalLimit => "max_inflight_exceeded",
        Reason::KeyLimit => "max_inflight_per_key_exceeded",
        Reason::PrincipalCapacity => "admission_capacity_exceeded",
        Reason::RateLimit => "requests_per_second_exceeded",
    }
}

/// Upstream: `request_admission.zig:220  pub fn message`.
pub fn message(reason: Reason) -> &'static str {
    match reason {
        Reason::GlobalLimit => {
            "too many model requests in progress; retry after a request finishes"
        }
        Reason::KeyLimit => {
            "too many model requests in progress for this API key; retry after a request finishes"
        }
        Reason::PrincipalCapacity => {
            "request admission capacity reached; retry after the indicated interval"
        }
        Reason::RateLimit => {
            "model request rate exceeded for this API key; retry after the indicated interval"
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn principal(n: u8) -> Principal {
        Some([n; 32])
    }

    fn take<'a>(c: &'a Controller, limits: Limits, key: Principal) -> Option<Lease<'a>> {
        match c.acquire(limits, key) {
            Result::Accepted(lease) => Some(lease),
            Result::Rejected(_) => None,
        }
    }

    fn rejected(c: &Controller, limits: Limits, key: Principal) -> Refusal {
        match c.acquire(limits, key) {
            Result::Accepted(mut lease) => {
                lease.release();
                panic!("unexpected acceptance")
            }
            Result::Rejected(r) => r,
        }
    }

    /// Mirrors `request_admission_test.zig:13`.
    #[test]
    fn only_a_cap_or_a_rate_turns_admission_on_a_burst_alone_does_not() {
        assert!(!Limits::default().enabled());
        assert!(
            !Limits {
                request_burst: 9,
                ..Limits::default()
            }
            .enabled()
        );
        for limits in [
            Limits {
                max_inflight: 1,
                ..Limits::default()
            },
            Limits {
                max_inflight_per_key: 1,
                ..Limits::default()
            },
            Limits {
                requests_per_second: 1,
                ..Limits::default()
            },
        ] {
            assert!(limits.enabled());
        }
    }

    /// Mirrors `request_admission_test.zig:23`.
    #[test]
    fn disabled_limits_preserve_acceptance_and_reservations_release_once() {
        let c = Controller::default();
        let mut leases: Vec<Lease<'_>> = (0..160u8)
            .map(|n| take(&c, Limits::default(), principal(n)).expect("taken"))
            .collect();
        assert_eq!(c.snapshot().inflight, leases.len() as u32);
        assert_eq!(c.snapshot().principals, 0);
        for lease in &mut leases {
            lease.release();
            lease.release();
        }
        assert_eq!(c.snapshot().inflight, 0);
        assert_eq!(c.snapshot().admitted, leases.len() as u64);
    }

    /// Mirrors `request_admission_test.zig:36`.
    #[test]
    fn global_and_per_key_limits_are_independent_and_refusals_reserve_nothing() {
        let c = Controller::default();
        let limits = Limits {
            max_inflight: 2,
            max_inflight_per_key: 1,
            ..Limits::default()
        };
        let mut first = take(&c, limits, principal(1)).expect("first");
        assert_eq!(rejected(&c, limits, principal(1)).reason, Reason::KeyLimit);
        let mut second = take(&c, limits, principal(2)).expect("second");
        assert_eq!(
            rejected(&c, limits, principal(3)).reason,
            Reason::GlobalLimit
        );
        second.release();
        let mut third = take(&c, limits, principal(3)).expect("third");
        let snap = c.snapshot();
        assert_eq!(snap.inflight, 2);
        assert_eq!(snap.principals, 2);
        assert_eq!(snap.admitted, 3);
        assert_eq!(snap.rejected_global, 1);
        assert_eq!(snap.rejected_key, 1);
        third.release();
        first.release();
    }

    /// Mirrors `request_admission_test.zig:53`.
    #[test]
    fn anonymous_requests_share_a_bucket_while_authenticated_keys_remain_independent() {
        let c = Controller::default();
        let limits = Limits {
            max_inflight_per_key: 1,
            ..Limits::default()
        };
        let mut anonymous = take(&c, limits, None).expect("anonymous");
        assert_eq!(rejected(&c, limits, None).reason, Reason::KeyLimit);
        let mut authenticated = take(&c, limits, principal(0)).expect("authenticated");
        assert_eq!(c.snapshot().principals, 2);
        authenticated.release();
        anonymous.release();
    }

    /// Mirrors `request_admission_test.zig:64`.
    #[test]
    fn key_churn_cannot_grow_storage_and_an_exhausted_table_recovers_on_release() {
        let c = Controller::default();
        let limits = Limits {
            max_inflight_per_key: 2,
            ..Limits::default()
        };
        let mut leases: Vec<Lease<'_>> = (0..PRINCIPAL_CAPACITY)
            .map(|n| take(&c, limits, principal(n as u8)).expect("taken"))
            .collect();
        assert_eq!(
            rejected(&c, limits, principal(200)).reason,
            Reason::PrincipalCapacity
        );
        let mut same_key = take(&c, limits, principal(0)).expect("same key");
        same_key.release();
        leases[0].release();
        let mut replacement = take(&c, limits, principal(200)).expect("replacement");
        assert_eq!(c.snapshot().principals, PRINCIPAL_CAPACITY as u32);
        assert_eq!(c.snapshot().rejected_capacity, 1);
        replacement.release();
        for lease in &mut leases {
            lease.release();
        }
    }

    /// Mirrors `request_admission_test.zig:85`.
    #[test]
    fn concurrent_reservations_never_oversubscribe_either_cap() {
        use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

        for limits in [
            Limits {
                max_inflight: 4,
                ..Limits::default()
            },
            Limits {
                max_inflight_per_key: 4,
                ..Limits::default()
            },
            Limits {
                requests_per_second: 1,
                request_burst: 4,
                ..Limits::default()
            },
        ] {
            let controller = Controller::default();
            let go = AtomicBool::new(false);
            let release = AtomicBool::new(false);
            let attempts = AtomicU32::new(0);
            let accepted = AtomicU32::new(0);
            std::thread::scope(|s| {
                for _ in 0..16 {
                    s.spawn(|| {
                        while !go.load(Ordering::Acquire) {
                            std::thread::yield_now();
                        }
                        let mut lease = match controller.acquire_at(limits, principal(1), 0) {
                            Result::Accepted(l) => {
                                accepted.fetch_add(1, Ordering::Relaxed);
                                Some(l)
                            }
                            Result::Rejected(_) => None,
                        };
                        attempts.fetch_add(1, Ordering::Release);
                        if let Some(lease) = lease.as_mut() {
                            while !release.load(Ordering::Acquire) {
                                std::thread::yield_now();
                            }
                            lease.release();
                        }
                    });
                }
                go.store(true, Ordering::Release);
                while attempts.load(Ordering::Acquire) < 16 {
                    std::thread::yield_now();
                }
                assert_eq!(accepted.load(Ordering::Acquire), 4);
                assert_eq!(controller.snapshot().inflight, 4);
                release.store(true, Ordering::Release);
            });
            let snap = controller.snapshot();
            assert_eq!(snap.inflight, 0);
            assert_eq!(snap.principals, 0);
            assert_eq!(snap.peak, 4);
        }
    }

    fn spend(c: &Controller, limits: Limits, key: Principal, now: i128) {
        match c.acquire_at(limits, key, now) {
            Result::Accepted(mut lease) => lease.release(),
            Result::Rejected(_) => panic!("unexpected rejection"),
        }
    }

    /// Mirrors `request_admission_test.zig:130`.
    #[test]
    fn burst_credit_refills_at_exact_boundaries_without_floating_point_drift() {
        let c = Controller::default();
        let limits = Limits {
            requests_per_second: 2,
            request_burst: 3,
            ..Limits::default()
        };
        for _ in 0..3 {
            spend(&c, limits, principal(1), 0);
        }
        let full = rejected_at(&c, limits, principal(1), 0);
        assert_eq!(full.reason, Reason::RateLimit);
        assert_eq!(full.retry_after_s, 1);
        assert_eq!(
            rejected_at(&c, limits, principal(1), 250_000_000).reason,
            Reason::RateLimit
        );
        assert_eq!(
            rejected_at(&c, limits, principal(1), 499_999_999).reason,
            Reason::RateLimit
        );
        spend(&c, limits, principal(1), 500_000_000);
        assert_eq!(
            rejected_at(&c, limits, principal(1), 500_000_000).reason,
            Reason::RateLimit
        );
        spend(&c, limits, principal(2), 500_000_000);
        let snap = c.snapshot();
        assert_eq!(snap.inflight, 0);
        assert_eq!(snap.rate_buckets, 2);
        assert_eq!(snap.rejected_rate, 4);
    }

    fn rejected_at(c: &Controller, limits: Limits, key: Principal, now: i128) -> Refusal {
        match c.acquire_at(limits, key, now) {
            Result::Accepted(mut lease) => {
                lease.release();
                panic!("unexpected acceptance")
            }
            Result::Rejected(r) => r,
        }
    }

    /// Mirrors `request_admission_test.zig:156`.
    #[test]
    fn clocks_cannot_refund_spent_credit_and_long_idle_refills_only_the_burst() {
        let c = Controller::default();
        let limits = Limits {
            requests_per_second: 1,
            request_burst: 1,
            ..Limits::default()
        };
        spend(&c, limits, None, 1_000_000_000);
        assert_eq!(
            rejected_at(&c, limits, None, -1).reason,
            Reason::RateLimit
        );
        assert_eq!(
            rejected_at(&c, limits, None, 1_999_999_999).reason,
            Reason::RateLimit
        );
        spend(&c, limits, None, 2_000_000_000);
        let distant: i128 = i128::MAX / 2;
        spend(&c, limits, None, distant);
        assert_eq!(
            rejected_at(&c, limits, None, distant).reason,
            Reason::RateLimit
        );
    }

    /// Mirrors `request_admission_test.zig:170`.
    #[test]
    fn depleted_idle_identities_cannot_be_evicted_to_reset_their_rate_allowance() {
        let c = Controller::default();
        let limits = Limits {
            requests_per_second: 1,
            request_burst: 1,
            ..Limits::default()
        };
        for n in 0..PRINCIPAL_CAPACITY {
            spend(&c, limits, principal(n as u8), 0);
        }
        assert_eq!(c.snapshot().inflight, 0);
        assert_eq!(
            rejected_at(&c, limits, principal(200), 0).reason,
            Reason::PrincipalCapacity
        );
        assert_eq!(
            rejected_at(&c, limits, principal(200), 999_999_999).reason,
            Reason::PrincipalCapacity
        );
        assert_eq!(
            rejected_at(&c, limits, principal(0), 999_999_999).reason,
            Reason::RateLimit
        );
        spend(&c, limits, principal(200), 1_000_000_000);
        assert_eq!(c.snapshot().rate_buckets, PRINCIPAL_CAPACITY as u32);
        assert_eq!(
            rejected_at(&c, limits, principal(200), 1_000_000_000).reason,
            Reason::RateLimit
        );
    }

    /// Mirrors `request_admission_test.zig:187`.
    #[test]
    fn concurrency_refusal_consumes_no_rate_credit_and_unspecified_burst_uses_the_rate() {
        let c = Controller::default();
        let limits = Limits {
            max_inflight: 1,
            requests_per_second: 2,
            ..Limits::default()
        };
        let mut held = match c.acquire_at(limits, principal(1), 0) {
            Result::Accepted(lease) => lease,
            Result::Rejected(_) => panic!("unexpected rejection"),
        };
        assert_eq!(
            rejected_at(&c, limits, principal(2), 0).reason,
            Reason::GlobalLimit
        );
        held.release();
        spend(&c, limits, principal(2), 0);
        spend(&c, limits, principal(2), 0);
        assert_eq!(
            rejected_at(&c, limits, principal(2), 0).reason,
            Reason::RateLimit
        );
    }

    /// Mirrors `request_admission_test.zig:198`.
    #[test]
    fn a_widened_lease_takes_its_places_all_or_none_and_gives_every_one_back() {
        let c = Controller::default();
        let limits = Limits {
            max_inflight: 3,
            max_inflight_per_key: 2,
            ..Limits::default()
        };
        let mut lease = take(&c, limits, principal(1)).expect("taken");
        assert_eq!(
            lease.widen(limits, 2).expect("refused").reason,
            Reason::KeyLimit
        );
        assert_eq!(c.snapshot().inflight, 1);
        assert!(lease.widen(limits, 1).is_none());
        let mut other = take(&c, limits, principal(2)).expect("taken");
        assert_eq!(
            other.widen(limits, 1).expect("refused").reason,
            Reason::GlobalLimit
        );
        assert_eq!(c.snapshot().inflight, 3);
        lease.release();
        lease.release();
        assert_eq!(c.snapshot().inflight, 1);
        assert_eq!(c.snapshot().principals, 1);
        other.release();
        let snap = c.snapshot();
        assert_eq!(snap.inflight, 0);
        assert_eq!(snap.peak, 3);
        assert_eq!(snap.rejected_key, 1);
        assert_eq!(snap.rejected_global, 1);
    }

    /// Port-added: an owned Held lease moves across threads, widens and
    /// releases once; dropping it gives every place back.
    #[test]
    fn a_held_lease_moves_across_threads_widens_and_releases_once() {
        let c = Arc::new(Controller::default());
        let limits = Limits {
            max_inflight: 3,
            max_inflight_per_key: 2,
            ..Limits::default()
        };
        let mut held = Held::acquire(&c, limits, principal(1)).expect("held");
        assert_eq!(held.held(), 1);
        assert!(held.widen(limits, 1).is_none());
        assert_eq!(held.held(), 2);
        assert_eq!(
            held.widen(limits, 1).expect("refused").reason,
            Reason::KeyLimit
        );
        assert_eq!(c.snapshot().inflight, 2);
        let moved = std::thread::spawn(move || {
            let mut h = held;
            h.release();
            h.release();
            h.held()
        })
        .join()
        .unwrap();
        assert_eq!(moved, 0);
        assert_eq!(c.snapshot().inflight, 0);
        assert_eq!(c.snapshot().principals, 0);
        let dropped = Held::acquire_at(&c, limits, principal(2), 0).expect("held");
        assert_eq!(c.snapshot().inflight, 1);
        drop(dropped);
        assert_eq!(c.snapshot().inflight, 0);
    }

    /// Upstream has no walk of the refusal words; this pins the exact
    /// exported code and message tables.
    #[test]
    fn the_refusal_code_and_message_words() {
        assert_eq!(code(Reason::GlobalLimit), "max_inflight_exceeded");
        assert_eq!(code(Reason::KeyLimit), "max_inflight_per_key_exceeded");
        assert_eq!(
            code(Reason::PrincipalCapacity),
            "admission_capacity_exceeded"
        );
        assert_eq!(code(Reason::RateLimit), "requests_per_second_exceeded");
        assert!(message(Reason::GlobalLimit).contains("too many model requests"));
        assert!(message(Reason::RateLimit).contains("rate exceeded"));
        assert_eq!(MAX_LIMIT, 128);
        assert_eq!(MAX_RATE, 100_000);
    }
}
