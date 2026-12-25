//! Media hostname lookup deadlines and TCP attempts restricted to one fully
//! checked address list.
//!
//! Port of the pure/concurrency seam of `zig/src/server/media_fetch_net.zig`
//! (195 lines): lookup deadline and running-lookup bound, all-address
//! public-address policy, and ordered connection failover within one request
//! deadline. The host's live DNS/`connect` implementation is a documented
//! transport gap; tests inject a resolver and connector as upstream's
//! `media_fetch_net_test.zig` does.

use crate::media_fetch::{self, Error, Failure};
use std::net::IpAddr;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::mpsc;
use std::sync::Arc;
use std::time::Duration;

/// Upstream: `media_fetch_net.zig:11  pub const lookup_timeout_s`.
pub const LOOKUP_TIMEOUT_S: i64 = 3;
/// Lookups running at once, those no request waits for any more included;
/// past this a request is refused.
///
/// Upstream: `media_fetch_net.zig:13  pub const max_lookups`.
pub const MAX_LOOKUPS: u32 = 64;
/// Lookups running now; each ends with its own thread, after its request may
/// have stopped waiting.
///
/// Upstream: `media_fetch_net.zig:15  pub var lookups`.
pub static LOOKUPS: AtomicU32 = AtomicU32::new(0);

const UNRESOLVED: &str = "image host could not be resolved";
const INNER: &str = "image URLs must resolve only to public internet addresses";
const TIMED_OUT: &str = "image host lookup timed out";

fn fail<T>(f: &mut Failure, text: &str) -> Result<T, Error> {
    f.text = text.to_string();
    Err(Error)
}

/// A failed resolver lookup; the resolver's own reason is not surfaced.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LookupFailed;

/// The resolver seam: all addresses for `host`, in lookup order. The error
/// is discarded as upstream discards a failed lookup's own failure.
pub trait Resolver: Send + Sync {
    /// Resolves `host`; `Err` means the lookup failed.
    ///
    /// # Errors
    /// [`LookupFailed`] when the lookup failed.
    fn lookup(&self, host: &str) -> Result<Vec<IpAddr>, LookupFailed>;
}

/// The connector seam: trust preparation, then one connect attempt per
/// checked address with the remaining budget in milliseconds.
pub trait Connector {
    /// The connected stream handle.
    type Stream;

    /// Prepares trust for this request; a failure refuses before any attempt.
    ///
    /// # Errors
    /// [`Error`] with the refusal in `f`.
    fn prepare(&mut self, f: &mut Failure) -> Result<(), Error>;

    /// Attempts one connection to `addr` within `ms`.
    ///
    /// # Errors
    /// [`Error`] with the refusal in `f`; the next address is tried.
    fn connect(
        &mut self,
        addr: IpAddr,
        ms: i64,
        f: &mut Failure,
    ) -> Result<Self::Stream, Error>;
}

struct LookupGuard;

impl Drop for LookupGuard {
    fn drop(&mut self) {
        LOOKUPS.fetch_sub(1, Ordering::Release);
    }
}

/// All addresses from one successful lookup, after every address has passed
/// the public-address policy.
///
/// Upstream: `media_fetch_net.zig:93  pub fn resolve`.
///
/// # Errors
/// [`Error`] with the refusal in `f`: a non-public literal or answer, a
/// missing address, the lookup deadline or the running-lookup limit.
pub fn resolve(
    host: &str,
    deadline: i128,
    f: &mut Failure,
    resolver: &Arc<dyn Resolver>,
) -> Result<Vec<IpAddr>, Error> {
    if let Ok(literal) = host.parse::<std::net::Ipv4Addr>() {
        let ip = IpAddr::V4(literal);
        if !crate::public_address::public_ip(ip) {
            return fail(f, INNER);
        }
        let _ = media_fetch::remaining(deadline, f)?;
        return Ok(vec![ip]);
    }
    let name = host.trim_end_matches('.');
    if name.is_empty() {
        return fail(f, UNRESOLVED);
    }
    let limit = media_fetch::within(deadline, LOOKUP_TIMEOUT_S);
    if crate::clock::now_ns() >= limit {
        return fail(f, TIMED_OUT);
    }
    if LOOKUPS.fetch_add(1, Ordering::Acquire) >= MAX_LOOKUPS {
        LOOKUPS.fetch_sub(1, Ordering::Release);
        return fail(
            f,
            "too many image host lookups are running; try again later",
        );
    }
    let guard = LookupGuard;
    let resolver = Arc::clone(resolver);
    let host_owned = name.to_string();
    let (tx, rx) = mpsc::channel();
    // the lookup runs on its own thread: a libc resolver cannot be cancelled
    let spawned = std::thread::Builder::new()
        .name("tf-media-lookup".into())
        .spawn(move || {
            let result = resolver.lookup(&host_owned);
            let _ = tx.send(result);
            drop(guard);
        });
    if spawned.is_err() {
        // the guard moved into the failed closure? std returns the closure on
        // error; if spawn failed, the guard was dropped with it.
        return fail(f, UNRESOLVED);
    }
    let wait_ns = (limit - crate::clock::now_ns()).max(0) as u64;
    let result = match rx.recv_timeout(Duration::from_nanos(wait_ns)) {
        Ok(result) => result,
        Err(mpsc::RecvTimeoutError::Timeout) => return fail(f, TIMED_OUT),
        Err(mpsc::RecvTimeoutError::Disconnected) => return fail(f, UNRESOLVED),
    };
    let addresses = match result {
        Ok(addresses) => addresses,
        Err(LookupFailed) => return fail(f, UNRESOLVED),
    };
    let mut public = true;
    for &addr in &addresses {
        public = public && crate::public_address::public_ip(addr);
    }
    if !public {
        return fail(f, INNER);
    }
    if addresses.is_empty() {
        return fail(f, UNRESOLVED);
    }
    Ok(addresses)
}

/// Resolve once, prepare trust, then try checked addresses in order within
/// the same request deadline.
///
/// Upstream: `media_fetch_net.zig:139  pub fn openVia`.
///
/// # Errors
/// [`Error`] with the refusal in `f`.
pub fn open_via<C: Connector>(
    host: &str,
    deadline: i128,
    f: &mut Failure,
    via: &mut C,
    resolver: &Arc<dyn Resolver>,
) -> Result<C::Stream, Error> {
    let addresses = resolve(host, deadline, f, resolver)?;
    via.prepare(f)?;
    for addr in addresses {
        let ms = media_fetch::remaining(deadline, f)?;
        match via.connect(addr, ms, f) {
            Ok(stream) => {
                f.text.clear();
                return Ok(stream);
            }
            Err(Error) => continue,
        }
    }
    Err(Error)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::public_address::public_ip;
    use std::sync::atomic::AtomicBool;
    use std::sync::Mutex;

    fn media_error() -> Error {
        Error
    }

    /// The running-lookup counter is process-wide; the upstream tests run one
    /// at a time. Serialize the port's walks so the limit test cannot leak
    /// into another test's lookup.
    fn serial() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: Mutex<()> = Mutex::new(());
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A resolver that gives `addresses`, optionally after a delay that
    /// ignores cancellation, as libc's getaddrinfo retries do.
    struct Canned {
        addresses: Mutex<Vec<IpAddr>>,
        fails: AtomicBool,
        delay_ms: AtomicU32,
        active: AtomicBool,
        lookups: AtomicU32,
    }

    impl Canned {
        fn new() -> Arc<Canned> {
            Arc::new(Canned {
                addresses: Mutex::new(Vec::new()),
                fails: AtomicBool::new(false),
                delay_ms: AtomicU32::new(0),
                active: AtomicBool::new(false),
                lookups: AtomicU32::new(0),
            })
        }

        fn set_addresses(&self, list: &[IpAddr]) {
            *self.addresses.lock().unwrap() = list.to_vec();
        }
    }

    impl Resolver for Canned {
        fn lookup(&self, _host: &str) -> Result<Vec<IpAddr>, LookupFailed> {
            self.active.store(true, Ordering::Release);
            struct Active<'a>(&'a AtomicBool);
            impl Drop for Active<'_> {
                fn drop(&mut self) {
                    self.0.store(false, Ordering::Release);
                }
            }
            let _active = Active(&self.active);
            self.lookups.fetch_add(1, Ordering::Relaxed);
            let addresses = self.addresses.lock().unwrap().clone();
            let delay = self.delay_ms.load(Ordering::Acquire);
            if delay > 0 {
                std::thread::sleep(Duration::from_millis(u64::from(delay)));
            }
            if self.fails.load(Ordering::Acquire) {
                return Err(LookupFailed);
            }
            Ok(addresses)
        }
    }

    fn public_addresses() -> [IpAddr; 3] {
        [
            "8.8.8.8".parse().unwrap(),
            "2606:4700::1111".parse().unwrap(),
            "1.1.1.1".parse().unwrap(),
        ]
    }

    fn lookups_end() {
        for _ in 0..1_000 {
            if LOOKUPS.load(Ordering::Acquire) == 0 {
                return;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        panic!("lookup left running");
    }

    /// Upstream: `media_fetch_net_test.zig:105  test "security: a host with more addresses than the lookup's queue holds resolves, each address still checked"`.
    #[test]
    fn host_with_more_addresses_than_the_lookup_queue_holds_resolves_and_each_address_is_checked() {
        let _serial = serial();
        let canned = Canned::new();
        let resolver: Arc<dyn Resolver> = canned.clone();
        let mut many: Vec<IpAddr> = (0..40)
            .map(|i| IpAddr::from([8u8, 8, 4, (i + 1) as u8]))
            .collect();
        canned.fails.store(false, Ordering::Release);
        for n in [1usize, 32, 33, 40] {
            canned.set_addresses(&many[..n]);
            let mut f = Failure::default();
            let deadline = crate::clock::now_ns() + 10_000_000_000;
            let got = resolve("many.example", deadline, &mut f, &resolver).unwrap();
            assert_eq!(got[0], many[0]);
            assert_eq!(got.len(), n);
        }
        for at in [39usize, 0] {
            let saved = many[at];
            many[at] = "10.0.0.1".parse().unwrap();
            canned.set_addresses(&many);
            struct NoConnector;
            impl Connector for NoConnector {
                type Stream = IpAddr;
                fn prepare(&mut self, _: &mut Failure) -> Result<(), Error> {
                    panic!("prepared despite a private answer");
                }
                fn connect(&mut self, _: IpAddr, _: i64, _: &mut Failure) -> Result<IpAddr, Error> {
                    panic!("connected despite a private answer");
                }
            }
            for whole_request in [true, false] {
                let mut f = Failure::default();
                let deadline = crate::clock::now_ns() + 10_000_000_000;
                if whole_request {
                    let mut c = NoConnector;
                    assert_eq!(
                        open_via("many.example", deadline, &mut f, &mut c, &resolver).err(),
                        Some(media_error())
                    );
                } else {
                    assert!(resolve("many.example", deadline, &mut f, &resolver).is_err());
                }
                assert_eq!(f.text, INNER);
            }
            many[at] = saved;
        }
        // a lookup that fails after giving public addresses, and one that gives none
        canned.set_addresses(&many[..3]);
        canned.fails.store(true, Ordering::Release);
        let mut f = Failure::default();
        let deadline = crate::clock::now_ns() + 10_000_000_000;
        assert!(resolve("many.example", deadline, &mut f, &resolver).is_err());
        assert_eq!(f.text, UNRESOLVED);
        canned.fails.store(false, Ordering::Release);
        canned.set_addresses(&[]);
        let mut f = Failure::default();
        assert!(resolve("many.example", deadline, &mut f, &resolver).is_err());
        assert_eq!(f.text, UNRESOLVED);
    }

    struct ConnectorFake {
        prepared: bool,
        calls: usize,
        refuse: usize,
        delay_ms: u64,
        attempted: Vec<IpAddr>,
        budgets: Vec<i64>,
    }

    impl ConnectorFake {
        fn new() -> ConnectorFake {
            ConnectorFake {
                prepared: false,
                calls: 0,
                refuse: 0,
                delay_ms: 0,
                attempted: Vec::new(),
                budgets: Vec::new(),
            }
        }
    }

    impl Connector for ConnectorFake {
        type Stream = IpAddr;
        fn prepare(&mut self, _: &mut Failure) -> Result<(), Error> {
            self.prepared = true;
            Ok(())
        }
        fn connect(
            &mut self,
            addr: IpAddr,
            ms: i64,
            f: &mut Failure,
        ) -> Result<IpAddr, Error> {
            self.attempted.push(addr);
            self.budgets.push(ms);
            self.calls += 1;
            if self.delay_ms > 0 {
                std::thread::sleep(Duration::from_millis(self.delay_ms));
            }
            if self.calls <= self.refuse {
                f.text = "image download failed or timed out".into();
                return Err(media_error());
            }
            Ok(addr)
        }
    }

    /// Upstream: `media_fetch_net_test.zig:168  test "media lookup: a slow lookup that ignores cancellation, as getaddrinfo does, still ends at the deadline"`.
    #[test]
    fn a_slow_lookup_that_ignores_cancellation_still_ends_at_the_deadline() {
        let _serial = serial();
        let canned = Canned::new();
        let resolver: Arc<dyn Resolver> = canned.clone();
        let addresses = public_addresses();
        canned.set_addresses(&addresses);
        canned.fails.store(false, Ordering::Release);
        canned.delay_ms.store(4_000, Ordering::Release);
        for budget_ms in [100i64, 5_000] {
            let mut connector = ConnectorFake::new();
            let mut f = Failure::default();
            let start = crate::clock::now_ns();
            let deadline = start + i128::from(budget_ms) * 1_000_000;
            assert_eq!(
                open_via("slow.example", deadline, &mut f, &mut connector, &resolver).err(),
                Some(media_error())
            );
            let elapsed_ns = crate::clock::now_ns() - start;
            let limit_ns = i128::from(budget_ms.min(LOOKUP_TIMEOUT_S * 1000)) * 1_000_000;
            assert!(elapsed_ns >= limit_ns, "elapsed {elapsed_ns} limit {limit_ns}");
            assert!(elapsed_ns < limit_ns + 700_000_000, "elapsed {elapsed_ns}");
            assert_eq!(f.text, TIMED_OUT);
            assert!(!connector.prepared);
            assert_eq!(connector.calls, 0);
        }
        canned.delay_ms.store(0, Ordering::Release);
        lookups_end();
        assert!(!canned.active.load(Ordering::Acquire));
    }

    /// Upstream: `media_fetch_net_test.zig:203  test "media lookup: past the running lookups' limit a request is refused without a lookup"`.
    #[test]
    fn past_the_running_lookups_limit_a_request_is_refused_without_a_lookup() {
        let _serial = serial();
        let canned = Canned::new();
        let resolver: Arc<dyn Resolver> = canned.clone();
        let addresses = public_addresses();
        canned.set_addresses(&addresses);
        canned.fails.store(false, Ordering::Release);
        lookups_end();
        canned.lookups.store(0, Ordering::Relaxed);
        LOOKUPS.fetch_add(MAX_LOOKUPS, Ordering::Relaxed);
        let mut connector = ConnectorFake::new();
        let mut f = Failure::default();
        let deadline = crate::clock::now_ns() + 2_000_000_000;
        assert_eq!(
            open_via("busy.example", deadline, &mut f, &mut connector, &resolver).err(),
            Some(media_error())
        );
        assert_eq!(
            f.text,
            "too many image host lookups are running; try again later"
        );
        assert_eq!(canned.lookups.load(Ordering::Relaxed), 0);
        assert_eq!(connector.calls, 0);
        LOOKUPS.fetch_sub(MAX_LOOKUPS, Ordering::Relaxed);
    }

    /// Upstream: `media_fetch_net_test.zig:220  test "media lookup: a refused first public address falls through once to the next checked address"`.
    #[test]
    fn a_refused_first_public_address_falls_through_once_to_the_next_checked_address() {
        let _serial = serial();
        let canned = Canned::new();
        let resolver: Arc<dyn Resolver> = canned.clone();
        let addresses = public_addresses();
        canned.set_addresses(&addresses);
        canned.fails.store(false, Ordering::Release);
        let mut connector = ConnectorFake::new();
        connector.refuse = 1;
        connector.delay_ms = 20;
        let mut f = Failure::default();
        let deadline = crate::clock::now_ns() + 2_000_000_000;
        let stream = open_via("failover.example", deadline, &mut f, &mut connector, &resolver)
            .expect("second address connects");
        assert!(connector.prepared);
        assert_eq!(connector.calls, 2);
        assert_eq!(canned.lookups.load(Ordering::Relaxed), 1);
        assert_eq!(connector.attempted[0], addresses[0]);
        assert_eq!(connector.attempted[1], addresses[1]);
        assert_eq!(stream, addresses[1]);
        assert!(connector.budgets[1] < connector.budgets[0]);
        assert_eq!(f.text, "");
    }

    /// Upstream: `media_fetch_net_test.zig:239  test "media lookup: any private answer refuses before trust preparation or any connection attempt"`.
    #[test]
    fn any_private_answer_refuses_before_trust_preparation_or_any_connection_attempt() {
        let _serial = serial();
        let canned = Canned::new();
        let resolver: Arc<dyn Resolver> = canned.clone();
        let mut addresses = public_addresses();
        for at in 0..addresses.len() {
            let saved = addresses[at];
            addresses[at] = "10.0.0.1".parse().unwrap();
            canned.set_addresses(&addresses);
            canned.fails.store(false, Ordering::Release);
            let mut connector = ConnectorFake::new();
            connector.refuse = 1;
            let mut f = Failure::default();
            let deadline = crate::clock::now_ns() + 2_000_000_000;
            assert_eq!(
                open_via("mixed.example", deadline, &mut f, &mut connector, &resolver).err(),
                Some(media_error())
            );
            assert_eq!(f.text, INNER);
            assert!(!connector.prepared);
            assert_eq!(connector.calls, 0);
            addresses[at] = saved;
        }
    }

    /// Upstream: `media_fetch_net_test.zig:257  test "media lookup: connection attempts share the request deadline and stop when it expires"`.
    #[test]
    fn connection_attempts_share_the_request_deadline_and_stop_when_it_expires() {
        let _serial = serial();
        let canned = Canned::new();
        let resolver: Arc<dyn Resolver> = canned.clone();
        let addresses = public_addresses();
        canned.set_addresses(&addresses);
        canned.fails.store(false, Ordering::Release);
        let mut connector = ConnectorFake::new();
        connector.refuse = addresses.len();
        let mut f = Failure::default();
        let far = crate::clock::now_ns() + 2_000_000_000;
        assert_eq!(
            open_via("refused.example", far, &mut f, &mut connector, &resolver).err(),
            Some(media_error())
        );
        assert_eq!(connector.calls, addresses.len());
        assert_eq!(f.text, "image download failed or timed out");
        let mut connector = ConnectorFake::new();
        connector.refuse = 1;
        connector.delay_ms = 150;
        let near = crate::clock::now_ns() + 100_000_000;
        assert_eq!(
            open_via("deadline.example", near, &mut f, &mut connector, &resolver).err(),
            Some(media_error())
        );
        assert_eq!(connector.calls, 1);
        assert_eq!(f.text, "image download timed out");
    }

    /// Upstream: `media_fetch_net_test.zig:276  test "media lookup: failed or empty lookups never prepare trust or attempt an address"`.
    #[test]
    fn failed_or_empty_lookups_never_prepare_trust_or_attempt_an_address() {
        let _serial = serial();
        let canned = Canned::new();
        let resolver: Arc<dyn Resolver> = canned.clone();
        let addresses = public_addresses();
        for failed in [false, true] {
            if failed {
                canned.set_addresses(&addresses);
            } else {
                canned.set_addresses(&[]);
            }
            canned.fails.store(failed, Ordering::Release);
            let mut connector = ConnectorFake::new();
            let mut f = Failure::default();
            let deadline = crate::clock::now_ns() + 2_000_000_000;
            assert_eq!(
                open_via("unresolved.example", deadline, &mut f, &mut connector, &resolver).err(),
                Some(media_error())
            );
            assert_eq!(f.text, UNRESOLVED);
            assert!(!connector.prepared);
            assert_eq!(connector.calls, 0);
        }
        let _ = public_ip;
    }
}
