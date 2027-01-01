//! Pull's bounded DNS lookups: a resolver runs beside a deadline, a late lookup
//! is canceled and drained before returning, and resolved addresses are
//! remembered before they are forwarded.
//!
//! Host-only port of the pure lookup half of `zig/src/cli/pull_http.zig`
//! (`Resolver` `:69`, `lookupTimed` `:84`-`:102`, `lookupWith` `:117`-`:139`)
//! and `pull_tunnel.zig:29`-`:56` (`reachWith`, `unreachableProxy`). The Zig
//! `std.Io` queue/future becomes safe Rust scoped threads, a channel and a
//! cancellation token; the socket vtable and
//! concrete TCP connect stay with ureq in production.

use std::net::IpAddr;
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Condvar, Mutex};
use std::thread;
use std::time::Instant;

use crate::pull_http::ConnectError;
use crate::pull_route::{Failure, Proxy};

/// Capacity of intermediate DNS lookup queues: large enough for multi-address
/// CDNs (16+ IPv4/IPv6 + canonical name).
///
/// Upstream: `pull_http.zig:85  pub const lookup_queue_capacity`.
pub const LOOKUP_QUEUE_CAPACITY: usize = crate::pull_http::LOOKUP_QUEUE_CAPACITY;

/// What a host lookup can return: one address, or the canonical name.
///
/// Upstream: `net.HostName.LookupResult`. Rust's `IpAddr` carries no port, so
/// the port travels beside the address (labelled adaptation).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LookupResult {
    /// An address and the port that was asked for.
    Address(IpAddr, u16),
    /// The resolver's canonical name for the host.
    CanonicalName(String),
}

/// Why a host lookup stopped.
///
/// Upstream: `net.HostName.LookupError`, `Io.Timeout.Error` and
/// `Io.ConcurrentError` folded into the names `lookupTimed` and `lookupWith`
/// distinguish.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LookupError {
    /// The deadline passed (upstream `error.Timeout`).
    Timeout,
    /// The lookup was canceled while draining (`error.Canceled`).
    Canceled,
    /// The resolver returned no answer (`error.UnknownHostName`).
    UnknownHostName,
    /// The resolver's queue was already closed (`error.Closed`).
    Closed,
    /// No concurrent task could be started (`error.ConcurrencyUnavailable`).
    ConcurrencyUnavailable,
    /// A timeout or remember failure from the network configuration layer.
    DetectingNetworkConfigurationFailed,
}

impl LookupError {
    /// The upstream error name.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            LookupError::Timeout => "Timeout",
            LookupError::Canceled => "Canceled",
            LookupError::UnknownHostName => "UnknownHostName",
            LookupError::Closed => "Closed",
            LookupError::ConcurrencyUnavailable => "ConcurrencyUnavailable",
            LookupError::DetectingNetworkConfigurationFailed => {
                "DetectingNetworkConfigurationFailed"
            }
        }
    }
}

impl std::fmt::Display for LookupError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for LookupError {}

/// The port whose addresses are being looked up.
///
/// Upstream: `net.HostName.LookupOptions` (port only; the canonical-name buffer
/// is the resolver's own state in this host port).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LookupOptions {
    pub port: u16,
}

/// The queue a resolver fills while it runs.
///
/// Upstream: `Io.Queue(net.HostName.LookupResult)` with `putOne` and `close`.
/// The bounded queue becomes an owned `Vec` capped at [`LOOKUP_QUEUE_CAPACITY`];
/// a full or closed sink refuses as `Canceled` instead of blocking forever.
#[derive(Debug, Default)]
pub struct LookupSink {
    results: Vec<LookupResult>,
    closed: bool,
}

impl LookupSink {
    fn new() -> LookupSink {
        LookupSink {
            results: Vec::with_capacity(LOOKUP_QUEUE_CAPACITY),
            closed: false,
        }
    }

    /// Adds one result.
    ///
    /// # Errors
    /// [`LookupError::Canceled`] when the sink is closed or full.
    pub fn put(&mut self, result: LookupResult) -> Result<(), LookupError> {
        if self.closed || self.results.len() >= LOOKUP_QUEUE_CAPACITY {
            return Err(LookupError::Canceled);
        }
        self.results.push(result);
        Ok(())
    }

    /// Closes the sink: later puts refuse.
    ///
    /// Upstream: `results.close(io)`.
    pub fn close(&mut self) {
        self.closed = true;
    }

    /// Whether [`LookupSink::close`] was called.
    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.closed
    }
}

/// Cancellation handed to a running resolver.
///
/// Upstream: the `std.Io` future cancel a timed-out lookup triggers; a blocked
/// resolver waits on [`Cancel::wait`] and observes the cancellation.
#[derive(Debug)]
pub struct Cancel {
    state: Mutex<bool>,
    signal: Condvar,
}

impl Cancel {
    fn new() -> Cancel {
        Cancel {
            state: Mutex::new(false),
            signal: Condvar::new(),
        }
    }

    /// Whether cancellation was requested.
    #[must_use]
    pub fn is_canceled(&self) -> bool {
        *self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Blocks until cancellation is requested; returns immediately if it was.
    pub fn wait(&self) {
        let mut canceled = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while !*canceled {
            canceled = self
                .signal
                .wait(canceled)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }

    fn cancel(&self) {
        let mut canceled = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *canceled = true;
        self.signal.notify_all();
    }
}

/// Resolves until `deadline`, then cancels and drains; an uncooperative
/// resolver delays reporting but is awaited.
///
/// Upstream: `pull_http.zig:84  pub fn lookupTimed`.
///
/// The resolver runs on a scoped thread; when the deadline passes first, the
/// token is canceled and the thread is joined before `Timeout` is returned.
///
/// # Errors
/// The resolver's error, [`LookupError::Timeout`] on the deadline, or
/// [`LookupError::Closed`] when the resolver could not deliver a result.
pub fn lookup_timed<F>(
    resolve: F,
    name: &str,
    options: &LookupOptions,
    deadline: Instant,
) -> Result<Vec<LookupResult>, LookupError>
where
    F: FnOnce(&str, &LookupOptions, &mut LookupSink, &Cancel) -> Result<(), LookupError> + Send,
{
    let cancel = Cancel::new();
    let (sender, receiver) = mpsc::channel::<(Result<(), LookupError>, Vec<LookupResult>)>();
    thread::scope(|scope| {
        let worker = scope.spawn(|| {
            let mut sink = LookupSink::new();
            let outcome = resolve(name, options, &mut sink, &cancel);
            let _ = sender.send((outcome, sink.results));
        });
        let remaining = deadline.saturating_duration_since(Instant::now());
        let received = receiver.recv_timeout(remaining);
        if let Err(RecvTimeoutError::Timeout) = &received {
            cancel.cancel();
        }
        let joined = worker.join().is_ok();
        match received {
            Ok((Ok(()), results)) if joined => Ok(results),
            Ok((Ok(()), _)) => Err(LookupError::Closed),
            Ok((Err(err), _)) => Err(err),
            Err(RecvTimeoutError::Timeout) => Err(LookupError::Timeout),
            Err(RecvTimeoutError::Disconnected) => Err(LookupError::Closed),
        }
    })
}

/// Resolves and forwards, remembering every address before it reaches the
/// caller and turning a timeout into `UnknownHostName`.
///
/// Upstream: `pull_http.zig:117  pub fn lookupWith`. Route effects are the
/// caller's closures (the production wrapper is [`lookup_with_route`]).
///
/// # Errors
/// `Timeout` becomes [`LookupError::UnknownHostName`] after recording a
/// connect timeout; `ConcurrencyUnavailable` and a refused remember become
/// [`LookupError::DetectingNetworkConfigurationFailed`]; other resolver
/// errors pass through.
pub fn lookup_with<F, M, X>(
    resolve: F,
    name: &str,
    options: &LookupOptions,
    deadline: Instant,
    mut remember: M,
    mut fail: X,
) -> Result<Vec<LookupResult>, LookupError>
where
    F: FnOnce(&str, &LookupOptions, &mut LookupSink, &Cancel) -> Result<(), LookupError> + Send,
    M: FnMut(IpAddr, u16, Instant) -> bool,
    X: FnMut(Failure),
{
    let found = match lookup_timed(resolve, name, options, deadline) {
        Ok(found) => found,
        Err(LookupError::Timeout) => {
            fail(Failure::ConnectTimeout(None));
            return Err(LookupError::UnknownHostName);
        }
        Err(LookupError::ConcurrencyUnavailable) => {
            return Err(LookupError::DetectingNetworkConfigurationFailed);
        }
        Err(err) => return Err(err),
    };
    let mut forwarded = Vec::with_capacity(found.len());
    for result in found {
        if let LookupResult::Address(address, port) = result {
            if !remember(address, port, deadline) {
                return Err(LookupError::DetectingNetworkConfigurationFailed);
            }
        }
        if forwarded.len() >= LOOKUP_QUEUE_CAPACITY {
            return Err(LookupError::Canceled);
        }
        forwarded.push(result);
    }
    Ok(forwarded)
}

/// [`lookup_with`] with the process-global route table as its effects.
///
/// Upstream: the `route.rememberAddress` and `route.fail` calls inside
/// `pull_http.zig:117  fn lookupWith`.
///
/// # Errors
/// As [`lookup_with`].
pub fn lookup_with_route<F>(
    resolve: F,
    name: &str,
    options: &LookupOptions,
    deadline: Instant,
) -> Result<Vec<LookupResult>, LookupError>
where
    F: FnOnce(&str, &LookupOptions, &mut LookupSink, &Cancel) -> Result<(), LookupError> + Send,
{
    lookup_with(
        resolve,
        name,
        options,
        deadline,
        |address, port, until| crate::pull_route::remember_address(address, port, until).is_ok(),
        crate::pull_route::fail,
    )
}

fn host_name_ok(host: &str) -> bool {
    !host.is_empty() && host.len() <= 253 && host.bytes().all(|b| b > 0x20 && b != 0x7f)
}

/// Resolves a proxy and connects to the first of its addresses that accepts
/// within the original connect deadline, recording refusals for pull's message.
///
/// Upstream: `pull_tunnel.zig:29  pub fn reachWith` and
/// `pull_tunnel.zig:54  fn unreachableProxy`. The socket return becomes `()`
/// and the TCP connect is the caller's `connect` closure (labelled
/// adaptation: Rust's production socket layer is ureq).
///
/// # Errors
/// The proxy's connect refusal, [`ConnectError::Timeout`] when the lookup
/// deadline passes, or [`ConnectError::HostUnreachable`] for a bad lookup name.
pub fn proxy_reach_with<F, C, X>(
    resolve: F,
    proxy: &Proxy,
    deadline: Instant,
    mut connect: C,
    mut fail: X,
) -> Result<(), ConnectError>
where
    F: FnOnce(&str, &LookupOptions, &mut LookupSink, &Cancel) -> Result<(), LookupError> + Send,
    C: FnMut(IpAddr, u16) -> Result<(), ConnectError>,
    X: FnMut(Failure),
{
    if !host_name_ok(&proxy.host) {
        fail(Failure::ProxyUnreachable {
            proxy: proxy.clone(),
            err: "InvalidHostName".to_string(),
        });
        return Err(ConnectError::HostUnreachable);
    }
    let options = LookupOptions { port: proxy.port };
    let found = match lookup_timed(resolve, &proxy.host, &options, deadline) {
        Ok(found) => found,
        Err(LookupError::Timeout) => {
            fail(Failure::ConnectTimeout(Some(proxy.clone())));
            return Err(ConnectError::Timeout);
        }
        Err(err) => {
            fail(Failure::ProxyUnreachable {
                proxy: proxy.clone(),
                err: sanitize_lookup_error(err),
            });
            return Err(ConnectError::HostUnreachable);
        }
    };
    let mut last = ConnectError::HostUnreachable;
    for result in found {
        if let LookupResult::Address(address, port) = result {
            match connect(address, port) {
                Ok(()) => return Ok(()),
                Err(err) => last = err,
            }
        }
    }
    if last != ConnectError::Timeout {
        fail(Failure::ProxyUnreachable {
            proxy: proxy.clone(),
            err: last.name().to_string(),
        });
    }
    Err(last)
}

/// [`proxy_reach_with`] with the process-global route table as its failure sink.
///
/// Upstream: `pull_tunnel.zig:29  pub fn reachWith`'s `route.fail` calls.
///
/// # Errors
/// As [`proxy_reach_with`].
pub fn proxy_reach_with_route<F, C>(
    resolve: F,
    proxy: &Proxy,
    deadline: Instant,
    connect: C,
) -> Result<(), ConnectError>
where
    F: FnOnce(&str, &LookupOptions, &mut LookupSink, &Cancel) -> Result<(), LookupError> + Send,
    C: FnMut(IpAddr, u16) -> Result<(), ConnectError>,
{
    proxy_reach_with(resolve, proxy, deadline, connect, crate::pull_route::fail)
}

fn sanitize_lookup_error(err: LookupError) -> String {
    // Only the error name, never a resolver's text: upstream records the
    // error value's name in the route table.
    err.name().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::Ipv4Addr;
    use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

    fn options(port: u16) -> LookupOptions {
        LookupOptions { port }
    }

    fn future_deadline() -> Instant {
        Instant::now() + std::time::Duration::from_secs(5)
    }

    fn twenty_addresses(name: &str, port: u16, sink: &mut LookupSink) -> Result<(), LookupError> {
        for i in 0..20u8 {
            let host = 1 + (i % 250);
            let address = IpAddr::V4(Ipv4Addr::new(127, 0, 0, host));
            sink.put(LookupResult::Address(address, port))?;
        }
        sink.put(LookupResult::CanonicalName(name.to_string()))
    }

    /// Upstream: `pull_http_test.zig:244  test "pull connect: a blocked direct lookup is canceled and drained before timeout return"`.
    #[test]
    fn pull_connect_a_blocked_direct_lookup_is_canceled_and_drained_before_timeout_return() {
        let finished = AtomicBool::new(false);
        let canonical = AtomicU8::new(0);
        let results = lookup_timed(
            |_name, _options, _sink, cancel| {
                cancel.wait();
                canonical.store(b'D', Ordering::Release);
                finished.store(true, Ordering::Release);
                Err(LookupError::Canceled)
            },
            "blocked.test",
            &options(80),
            Instant::now(),
        );
        assert_eq!(results, Err(LookupError::Timeout));
        assert!(finished.load(Ordering::Acquire));
        assert_eq!(canonical.load(Ordering::Acquire), b'D');
    }

    /// Upstream: `pull_http_test.zig:259  test "pull connect: a blocked proxy lookup is canceled and drained before timeout return"`.
    #[test]
    fn pull_connect_a_blocked_proxy_lookup_is_canceled_and_drained_before_timeout_return() {
        let proxy = Proxy {
            host: "blocked-proxy.test".to_string(),
            port: 8080,
            auth: None,
            from: "HTTPS_PROXY".to_string(),
        };
        let finished = AtomicBool::new(false);
        let mut failures = Vec::new();
        let result = proxy_reach_with(
            |_name, _options, _sink, cancel| {
                cancel.wait();
                finished.store(true, Ordering::Release);
                Err(LookupError::Canceled)
            },
            &proxy,
            Instant::now(),
            |_address, _port| Err(ConnectError::Unexpected),
            |failure| failures.push(failure),
        );
        assert_eq!(result, Err(ConnectError::Timeout));
        assert!(finished.load(Ordering::Acquire));
        assert_eq!(failures.len(), 1);
        assert!(matches!(
            &failures[0],
            Failure::ConnectTimeout(Some(p)) if *p == proxy
        ));
    }

    /// Upstream: `pull_http_test.zig:296  test "pull connect: DNS lookup with >=16 addresses does not deadlock"`.
    #[test]
    fn pull_connect_dns_lookup_with_16_or_more_addresses_does_not_deadlock() {
        let found = lookup_timed(
            |name, options, sink, _cancel| twenty_addresses(name, options.port, sink),
            "cdn.example.test",
            &options(443),
            future_deadline(),
        )
        .expect("the lookup completes");
        let addresses = found
            .iter()
            .filter(|r| matches!(r, LookupResult::Address(_, port) if *port == 443))
            .count();
        let canonicals = found
            .iter()
            .filter(
                |r| matches!(r, LookupResult::CanonicalName(name) if name == "cdn.example.test"),
            )
            .count();
        assert_eq!(addresses, 20);
        assert_eq!(canonicals, 1);
        assert_eq!(found.len(), 21);
    }

    /// Upstream: `pull_http_test.zig:318  test "pull connect: direct lookup forwarding with >=16 addresses does not deadlock"`.
    #[test]
    fn pull_connect_direct_lookup_forwarding_with_16_or_more_addresses_does_not_deadlock() {
        let deadline = future_deadline();
        let mut remembered = Vec::new();
        let mut failures = Vec::new();
        let found = lookup_with(
            |name, options, sink, _cancel| twenty_addresses(name, options.port, sink),
            "cdn.example.test",
            &options(443),
            deadline,
            |address, port, until| {
                remembered.push((address, port, until));
                true
            },
            |failure| failures.push(failure),
        )
        .expect("the lookup forwards");
        let addresses = found
            .iter()
            .filter(|r| matches!(r, LookupResult::Address(_, port) if *port == 443))
            .count();
        let canonicals = found
            .iter()
            .filter(
                |r| matches!(r, LookupResult::CanonicalName(name) if name == "cdn.example.test"),
            )
            .count();
        assert_eq!(addresses, 20);
        assert_eq!(canonicals, 1);
        assert_eq!(remembered.len(), 20);
        assert!(
            remembered
                .iter()
                .all(|(_, port, until)| *port == 443 && *until == deadline)
        );
        assert!(failures.is_empty());
    }

    /// Port-added: `lookup_with` turns a timeout into `UnknownHostName` after a
    /// connect-timeout failure, and a refused remember into the network
    /// configuration error.
    #[test]
    fn pull_connect_lookup_with_maps_timeout_and_remember_failures() {
        let mut failures = Vec::new();
        let mut remembered = 0usize;
        let result = lookup_with(
            |_name, _options, _sink, cancel| {
                cancel.wait();
                Err(LookupError::Canceled)
            },
            "blocked.test",
            &options(80),
            Instant::now(),
            |_address, _port, _until| {
                remembered += 1;
                true
            },
            |failure| failures.push(failure),
        );
        assert_eq!(result, Err(LookupError::UnknownHostName));
        assert_eq!(remembered, 0);
        assert_eq!(failures.len(), 1);
        assert!(matches!(failures[0], Failure::ConnectTimeout(None)));

        let result = lookup_with(
            |_name, options, sink, _cancel| {
                sink.put(LookupResult::Address(
                    IpAddr::V4(Ipv4Addr::new(10, 0, 0, 1)),
                    options.port,
                ))
            },
            "cdn.example.test",
            &options(443),
            future_deadline(),
            |_address, _port, _until| false,
            |_failure| {},
        );
        assert_eq!(
            result,
            Err(LookupError::DetectingNetworkConfigurationFailed)
        );
    }

    /// Port-added: resolver errors pass through, concurrency refusal becomes
    /// the network configuration error, and a closed or full sink refuses puts.
    #[test]
    fn pull_connect_lookup_errors_and_sink_limits_are_named() {
        let result = lookup_with(
            |_name, _options, _sink, _cancel| Err(LookupError::UnknownHostName),
            "cdn.example.test",
            &options(443),
            future_deadline(),
            |_address, _port, _until| true,
            |_failure| {},
        );
        assert_eq!(result, Err(LookupError::UnknownHostName));

        let result = lookup_with(
            |_name, _options, _sink, _cancel| Err(LookupError::ConcurrencyUnavailable),
            "cdn.example.test",
            &options(443),
            future_deadline(),
            |_address, _port, _until| true,
            |_failure| {},
        );
        assert_eq!(
            result,
            Err(LookupError::DetectingNetworkConfigurationFailed)
        );

        let mut sink = LookupSink::new();
        for i in 0..LOOKUP_QUEUE_CAPACITY {
            let host = u8::try_from(i % 250 + 1).expect("fits");
            sink.put(LookupResult::Address(
                IpAddr::V4(Ipv4Addr::new(127, 0, 0, host)),
                443,
            ))
            .expect("room remains");
        }
        assert_eq!(
            sink.put(LookupResult::CanonicalName("overflow.test".to_string())),
            Err(LookupError::Canceled)
        );
        sink.close();
        assert!(sink.is_closed());
        assert_eq!(
            sink.put(LookupResult::CanonicalName("closed.test".to_string())),
            Err(LookupError::Canceled)
        );
    }

    /// Port-added: `proxy_reach_with` connects to the first accepting address,
    /// skips canonical names, and records the last connect refusal when none
    /// accepts; an invalid proxy name is unreachable without resolving.
    #[test]
    fn pull_connect_proxy_reach_tries_addresses_and_records_refusals() {
        let proxy = Proxy {
            host: "proxy.example.test".to_string(),
            port: 8080,
            auth: None,
            from: "HTTP_PROXY".to_string(),
        };
        let mut tried = Vec::new();
        let mut failures = Vec::new();
        let result = proxy_reach_with(
            |name, options, sink, _cancel| {
                sink.put(LookupResult::CanonicalName(name.to_string()))?;
                sink.put(LookupResult::Address(
                    IpAddr::V4(Ipv4Addr::new(10, 0, 0, 1)),
                    options.port,
                ))?;
                sink.put(LookupResult::Address(
                    IpAddr::V4(Ipv4Addr::new(10, 0, 0, 2)),
                    options.port,
                ))
            },
            &proxy,
            future_deadline(),
            |address, port| {
                tried.push((address, port));
                if tried.len() == 1 {
                    Err(ConnectError::ConnectionRefused)
                } else {
                    Ok(())
                }
            },
            |failure| failures.push(failure),
        );
        assert_eq!(result, Ok(()));
        assert_eq!(
            tried,
            vec![
                (IpAddr::V4(Ipv4Addr::new(10, 0, 0, 1)), 8080),
                (IpAddr::V4(Ipv4Addr::new(10, 0, 0, 2)), 8080),
            ]
        );
        assert!(failures.is_empty());

        let mut failures = Vec::new();
        let result = proxy_reach_with(
            |_name, options, sink, _cancel| {
                sink.put(LookupResult::Address(
                    IpAddr::V4(Ipv4Addr::new(10, 0, 0, 3)),
                    options.port,
                ))
            },
            &proxy,
            future_deadline(),
            |_address, _port| Err(ConnectError::ConnectionRefused),
            |failure| failures.push(failure),
        );
        assert_eq!(result, Err(ConnectError::ConnectionRefused));
        assert_eq!(failures.len(), 1);
        assert!(matches!(
            &failures[0],
            Failure::ProxyUnreachable { proxy: p, err } if *p == proxy && err == "ConnectionRefused"
        ));

        let bogus = Proxy {
            host: "bad host".to_string(),
            ..proxy.clone()
        };
        let mut failures = Vec::new();
        let result = proxy_reach_with(
            |_name, _options, _sink, _cancel| Ok(()),
            &bogus,
            future_deadline(),
            |_address, _port| Ok(()),
            |failure| failures.push(failure),
        );
        assert_eq!(result, Err(ConnectError::HostUnreachable));
        assert_eq!(failures.len(), 1);
        assert!(matches!(
            &failures[0],
            Failure::ProxyUnreachable { proxy: p, err } if *p == bogus && err == "InvalidHostName"
        ));
    }
}
