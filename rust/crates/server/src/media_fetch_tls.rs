//! Shared media TLS trust initialization and an absolute socket deadline,
//! including the first handshake.
//!
//! Port of `zig/src/server/media_fetch_tls.zig` (182 lines). The trust
//! state machine (`Trust`, serialized first initialization, retryable failed
//! CA load) and the absolute-deadline timer are ported. The real TLS client
//! (`std.crypto.tls.Client`) and raw socketpair transport are safe gaps: this
//! crate has no TLS client dependency (the same gap as `media_fetch::Via`),
//! so [`TlsTransport`] is the safe seam and the deadline timer calls its
//! `expire` hook (upstream's `shutdown(fd, 2)`).

use crate::media_fetch::{self, Error, Failure, Got, Url};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

/// Upstream: the failure text when the CA bundle cannot be loaded
/// (media_fetch_tls.zig:19).
pub const NO_CA_CERTIFICATES: &str = "image download failed: no CA certificates on the server";

/// Upstream: the failure text when the handshake or request fails or times
/// out (media_fetch_tls.zig:42).
pub const FAILED: &str = "image download failed or timed out";

/// The shared TLS trust state: the loaded flag and the lock that serializes
/// the first initialization.
///
/// Upstream: `Trust` (media_fetch_tls.zig:6). The certificate bundle rescan
/// is behind the loader closure of [`Trust::ensure_via`].
pub struct Trust {
    loaded: Mutex<bool>,
}

impl Default for Trust {
    fn default() -> Trust {
        Trust::new()
    }
}

impl Trust {
    #[must_use]
    pub fn new() -> Trust {
        Trust {
            loaded: Mutex::new(false),
        }
    }

    /// Whether the CA bundle has been loaded.
    #[must_use]
    pub fn loaded(&self) -> bool {
        *self.loaded.lock().unwrap()
    }

    /// Ensures the CA bundle is loaded.
    ///
    /// Upstream: `Trust.ensure` (media_fetch_tls.zig:11). The system
    /// certificate bundle rescan is a safe gap here (no TLS client in this
    /// crate); callers with a TLS implementation use [`Trust::ensure_via`].
    ///
    /// # Errors
    /// [`Error`] with [`NO_CA_CERTIFICATES`] in the failure.
    pub fn ensure(&self, f: &mut Failure) -> Result<(), Error> {
        let mut loader = || Err::<(), ()>(());
        self.ensure_via(f, &mut loader)
    }

    /// Upstream: `Trust.ensureVia` (media_fetch_tls.zig:15): serialized
    /// initialization; a failed load leaves the trust unloaded so a later
    /// call retries.
    ///
    /// # Errors
    /// [`Error`] with [`NO_CA_CERTIFICATES`] when `loader` fails.
    pub fn ensure_via(
        &self,
        f: &mut Failure,
        loader: &mut dyn FnMut() -> Result<(), ()>,
    ) -> Result<(), Error> {
        let mut loaded = self.loaded.lock().unwrap();
        if *loaded {
            return Ok(());
        }
        if loader().is_err() {
            f.text = NO_CA_CERTIFICATES.to_string();
            return Err(Error);
        }
        *loaded = true;
        Ok(())
    }
}

/// An absolute deadline on the monotonic clock, in nanoseconds.
///
/// Upstream: the `Io.Timestamp` deadline parameter of `expire` and `request`
/// (media_fetch_tls.zig:35).
pub type Deadline = i128;

/// An absolute deadline `ms` milliseconds from now on the monotonic clock.
#[must_use]
pub fn deadline_after_ms(ms: i64) -> Deadline {
    crate::clock::now_ns() + i128::from(ms) * 1_000_000
}

/// Nanoseconds left until `deadline` (negative once passed).
#[must_use]
pub fn left_ns(deadline: Deadline) -> i128 {
    deadline - crate::clock::now_ns()
}

/// Whether the absolute deadline has passed.
#[must_use]
pub fn expired(deadline: Deadline) -> bool {
    left_ns(deadline) <= 0
}

/// The transport seam's failure (malformed peer, closed connection, or the
/// deadline timer's shutdown).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TransportError;

/// The transport seam: one TLS handshake and exchange over an already
/// connected socket, bounded by the absolute `deadline`.
///
/// Upstream: the stream + `std.crypto.tls.Client` body of `request`
/// (media_fetch_tls.zig:41); real TLS is the safe gap.
pub trait TlsTransport: Send + Sync {
    /// Handshake and read the response bytes for `request`, erroring on a
    /// malformed/refused peer or when `expire` shuts the socket down.
    fn exchange(
        &self,
        trust: &Trust,
        u: &Url,
        request: &str,
        max_bytes: usize,
        deadline: Deadline,
    ) -> Result<Vec<u8>, TransportError>;

    /// The deadline timer's socket shutdown (upstream `shutdown(handle, 2)`,
    /// media_fetch_tls.zig:35).
    fn expire(&self);
}

struct CancelGuard {
    gate: Arc<(Mutex<bool>, Condvar)>,
}

impl Drop for CancelGuard {
    fn drop(&mut self) {
        let (lock, cv) = &*self.gate;
        *lock.lock().unwrap() = true;
        cv.notify_all();
    }
}

/// Runs `run` with a timer that calls `stream.expire()` at the absolute
/// `deadline`; the timer is joined (cancelled early when `run` returns)
/// before the caller can close the socket.
fn with_socket_timer<R>(
    stream: &dyn TlsTransport,
    deadline: Deadline,
    run: impl FnOnce() -> R,
) -> R {
    let left = deadline - crate::clock::now_ns();
    let gate = Arc::new((Mutex::new(false), Condvar::new()));
    std::thread::scope(|scope| {
        let timer_gate = Arc::clone(&gate);
        let timer = scope.spawn(move || {
            let (lock, cv) = &*timer_gate;
            let mut cancelled = lock.lock().unwrap();
            if left > 0 {
                let wait = Duration::from_nanos(u64::try_from(left).unwrap_or(u64::MAX));
                let (guard, _) = cv.wait_timeout(cancelled, wait).unwrap();
                cancelled = guard;
            }
            if !*cancelled {
                stream.expire();
            }
        });
        let guard = CancelGuard {
            gate: Arc::clone(&gate),
        };
        let result = run();
        drop(guard);
        timer.join().unwrap();
        result
    })
}

/// Downloads one checked media URL over TLS within the absolute `deadline`.
///
/// Upstream: `request` (media_fetch_tls.zig:41). Joins the deadline timer
/// before returning so an expired timer cannot shut down a reused socket.
///
/// # Errors
/// [`Error`] with [`FAILED`] in `f` when the handshake/request fails or the
/// deadline passes.
pub fn request(
    trust: &Trust,
    stream: &dyn TlsTransport,
    u: &Url,
    max_bytes: usize,
    deadline: Deadline,
    media_types: &[&str],
    f: &mut Failure,
) -> Result<Got, Error> {
    let accept = media_types.join(", ");
    let ask = media_fetch::ask(u, &accept);
    with_socket_timer(stream, deadline, || {
        if left_ns(deadline) <= 0 {
            f.text = FAILED.to_string();
            return Err(Error);
        }
        let bytes = match stream.exchange(trust, u, &ask, max_bytes, deadline) {
            Ok(bytes) => bytes,
            Err(_) => {
                f.text = FAILED.to_string();
                return Err(Error);
            }
        };
        media_fetch::answer(&bytes, max_bytes, deadline, media_types, f)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

    /// Upstream: `media_fetch_tls.zig:79  test "media TLS: simultaneous first initialization is serialized; failed CA load remains retryable"`.
    #[test]
    fn simultaneous_first_initialization_is_serialized_and_failed_ca_load_remains_retryable() {
        struct Fake {
            calls: AtomicU32,
            broken: AtomicBool,
        }
        impl Fake {
            fn rescan(&self) -> Result<(), ()> {
                self.calls.fetch_add(1, Ordering::Relaxed);
                if self.broken.load(Ordering::Relaxed) {
                    return Err(());
                }
                Ok(())
            }
        }
        let fake = Arc::new(Fake {
            calls: AtomicU32::new(0),
            broken: AtomicBool::new(true),
        });
        let trust = Trust::new();
        let mut f = Failure::default();
        assert_eq!(trust.ensure_via(&mut f, &mut || fake.rescan()), Err(Error));
        assert!(!trust.loaded());
        assert_eq!(f.text, NO_CA_CERTIFICATES);
        fake.broken.store(false, Ordering::Relaxed);
        let ok: Vec<bool> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..4)
                .map(|_| {
                    let fake = Arc::clone(&fake);
                    let trust = &trust;
                    scope.spawn(move || {
                        let mut f = Failure::default();
                        trust.ensure_via(&mut f, &mut || fake.rescan()).is_ok()
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for success in ok {
            assert!(success);
        }
        assert!(trust.loaded());
        assert_eq!(fake.calls.load(Ordering::Relaxed), 2);
    }

    struct FakePeer {
        expired: Mutex<bool>,
        cv: Condvar,
        invalid: bool,
    }

    impl TlsTransport for FakePeer {
        fn exchange(
            &self,
            _trust: &Trust,
            _u: &Url,
            _request: &str,
            _max_bytes: usize,
            _deadline: Deadline,
        ) -> Result<Vec<u8>, TransportError> {
            if self.invalid {
                return Err(TransportError);
            }
            let mut expired = self.expired.lock().unwrap();
            while !*expired {
                expired = self.cv.wait(expired).unwrap();
            }
            Err(TransportError)
        }

        fn expire(&self) {
            let mut expired = self.expired.lock().unwrap();
            *expired = true;
            self.cv.notify_all();
        }
    }

    fn peer(invalid: bool) -> FakePeer {
        FakePeer {
            expired: Mutex::new(false),
            cv: Condvar::new(),
            invalid,
        }
    }

    /// Upstream: `media_fetch_tls.zig:115  test "media TLS: silent first handshake and invalid TLS return errors within the socket deadline"`.
    ///
    /// Adapted: the silent and malformed peers are the [`TlsTransport`] safe
    /// seam in place of a Unix socketpair and real TLS client.
    #[test]
    fn silent_first_handshake_and_invalid_tls_return_errors_within_the_socket_deadline() {
        let url = Url {
            host: "example.test".to_string(),
            target: "/image".to_string(),
        };
        for invalid in [false, true] {
            let trust = Trust::new();
            let peer = peer(invalid);
            let mut f = Failure::default();
            let start = crate::clock::now_ns();
            let deadline = deadline_after_ms(100);
            let got = request(
                &trust,
                &peer,
                &url,
                1024,
                deadline,
                media_fetch::IMAGE_MEDIA,
                &mut f,
            );
            assert_eq!(got, Err(Error));
            let elapsed = crate::clock::now_ns() - start;
            assert!(elapsed < 5 * 1_000_000_000);
            if !invalid {
                assert!(elapsed >= 100 * 1_000_000);
            }
            assert_eq!(f.text, FAILED);
        }
    }

    /// Upstream: `media_fetch_tls.zig:140  test "media TLS: four simultaneous first TLS handshakes refuse malformed peers without a panic"`.
    ///
    /// Adapted: four scoped threads over the safe-gap transport.
    #[test]
    fn four_simultaneous_first_tls_handshakes_refuse_malformed_peers_without_a_panic() {
        let trust = Trust::new();
        let url = Url {
            host: "example.test".to_string(),
            target: "/first".to_string(),
        };
        let refused: Vec<bool> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..4)
                .map(|_| {
                    let trust = &trust;
                    let url = &url;
                    scope.spawn(move || {
                        let peer = peer(true);
                        let mut f = Failure::default();
                        let deadline = deadline_after_ms(100);
                        match request(
                            trust,
                            &peer,
                            url,
                            1024,
                            deadline,
                            media_fetch::IMAGE_MEDIA,
                            &mut f,
                        ) {
                            Err(Error) => f.text == FAILED,
                            Ok(_) => false,
                        }
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for worker in refused {
            assert!(worker);
        }
    }

    /// Port-added: an already-passed deadline refuses before the exchange and
    /// the absolute deadline helpers agree.
    #[test]
    fn an_expired_deadline_refuses_immediately() {
        let trust = Trust::new();
        let peer = peer(false);
        let url = Url {
            host: "example.test".to_string(),
            target: "/image".to_string(),
        };
        let mut f = Failure::default();
        let deadline = crate::clock::now_ns() - 1;
        assert!(expired(deadline));
        let got = request(
            &trust,
            &peer,
            &url,
            1024,
            deadline,
            media_fetch::IMAGE_MEDIA,
            &mut f,
        );
        assert_eq!(got, Err(Error));
        assert_eq!(f.text, FAILED);
    }
}
