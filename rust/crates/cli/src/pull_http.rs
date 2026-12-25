//! Pull's sockets: a bounded connect, reads that give up after the stall
//! timeout, and proxied names as tunnels.
//!
//! Port of the pure helpers of `zig/src/cli/pull_http.zig` (312 lines). The
//! socket vtable and DNS queue are replaced by ureq's stack; the timeout
//! arithmetic and error/refusal names stay.
/// Capacity of intermediate DNS lookup queues: large enough for multi-address
/// CDNs (16+ IPv4/IPv6 + canonical name).
///
/// Upstream: `pull_http.zig:85  pub const lookup_queue_capacity`.
pub const LOOKUP_QUEUE_CAPACITY: usize = 128;

/// Why a connect attempt failed: a socket error or cooperative cancellation.
///
/// Port-added, mirroring upstream `pull_http.zig`'s `error.Canceled` paths
/// without a `std.Io` vtable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttemptError {
    Connect(ConnectError),
    Canceled,
}

impl From<ConnectError> for AttemptError {
    fn from(e: ConnectError) -> AttemptError {
        AttemptError::Connect(e)
    }
}

/// The result of beginning a non-blocking connect.
///
/// Port-added (upstream `connectWith`'s `begin` switch).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Begin {
    Success,
    /// `INTR`, `INPROGRESS` or `ALREADY`: wait for completion without
    /// reconnecting the socket.
    Pending,
    Refused(ConnectError),
}

/// The socket primitives `connect` drives; a host test fakes these, while the
/// production socket vtable supplies them through `ureq`.
///
/// Port-added, mirroring `pull_http.zig:184  fn connectWith`.
pub trait ConnectOps {
    type Socket;
    fn open(&mut self, host: &str, port: u16) -> Result<Self::Socket, AttemptError>;
    fn begin(&mut self, socket: &mut Self::Socket) -> Begin;
    /// One bounded wait slice: true when the connect completed and `finish`
    /// should be checked, false to keep waiting.
    fn wait(&mut self, socket: &mut Self::Socket) -> Result<bool, AttemptError>;
    fn finish(&mut self, socket: &mut Self::Socket) -> Result<(), AttemptError>;
    fn blocking(&mut self, socket: &mut Self::Socket) -> Result<(), AttemptError>;
    fn local_port(&mut self, socket: &mut Self::Socket) -> Result<u16, AttemptError>;
    fn close(&mut self, socket: Self::Socket);
    fn now_ms(&mut self) -> u64;
}

/// Connects without connecting the same socket again after an interrupt;
/// `AttemptError::Connect(ConnectError::Timeout)` after `limit_ms`.
///
/// Port-added port of `pull_http.zig:184  pub fn connectWith`.
///
/// # Errors
/// The socket refusal, timeout, or cancellation; the socket is closed once.
pub fn connect<O: ConnectOps>(
    ops: &mut O,
    host: &str,
    port: u16,
    limit_ms: u64,
) -> Result<u16, AttemptError> {
    let mut socket = ops.open(host, port)?;
    let start = ops.now_ms();
    let result = (|| {
        match ops.begin(&mut socket) {
            Begin::Success => {}
            Begin::Refused(e) => return Err(AttemptError::Connect(e)),
            Begin::Pending => loop {
                if ops.now_ms().saturating_sub(start) >= limit_ms {
                    return Err(AttemptError::Connect(ConnectError::Timeout));
                }
                if ops.wait(&mut socket)? {
                    ops.finish(&mut socket)?;
                    break;
                }
            },
        }
        ops.blocking(&mut socket)?;
        ops.local_port(&mut socket)
    })();
    if result.is_err() {
        ops.close(socket);
    }
    result
}

/// The millisecond budget left at `now`, or null once the absolute deadline passes.
///
/// Upstream: `pull_http.zig:46  pub fn remainingMsAt`.
///
/// Timestamps are awake-clock nanoseconds.
#[must_use]
pub fn remaining_ms_at(deadline_ns: i64, now_ns: i64) -> Option<u64> {
    let left = deadline_ns - now_ns;
    if left <= 0 {
        return None;
    }
    Some((left / 1_000_000).max(1) as u64)
}

/// The connect errors pull names when a socket attempt fails.
///
/// Upstream: `pull_http.zig:229  fn check`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConnectError {
    AddressUnavailable,
    AddressFamilyUnsupported,
    WouldBlock,
    ConnectionPending,
    ConnectionRefused,
    ConnectionResetByPeer,
    HostUnreachable,
    NetworkUnreachable,
    Timeout,
    AccessDenied,
    NetworkDown,
    ProcessFdQuotaExceeded,
    SystemFdQuotaExceeded,
    SystemResources,
    ProtocolUnsupportedByAddressFamily,
    SocketModeUnsupported,
    Unexpected,
}

impl ConnectError {
    /// The Zig `@errorName` this refusal maps to.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            ConnectError::AddressUnavailable => "AddressUnavailable",
            ConnectError::AddressFamilyUnsupported => "AddressFamilyUnsupported",
            ConnectError::WouldBlock => "WouldBlock",
            ConnectError::ConnectionPending => "ConnectionPending",
            ConnectError::ConnectionRefused => "ConnectionRefused",
            ConnectError::ConnectionResetByPeer => "ConnectionResetByPeer",
            ConnectError::HostUnreachable => "HostUnreachable",
            ConnectError::NetworkUnreachable => "NetworkUnreachable",
            ConnectError::Timeout => "Timeout",
            ConnectError::AccessDenied => "AccessDenied",
            ConnectError::NetworkDown => "NetworkDown",
            ConnectError::ProcessFdQuotaExceeded => "ProcessFdQuotaExceeded",
            ConnectError::SystemFdQuotaExceeded => "SystemFdQuotaExceeded",
            ConnectError::SystemResources => "SystemResources",
            ConnectError::ProtocolUnsupportedByAddressFamily => {
                "ProtocolUnsupportedByAddressFamily"
            }
            ConnectError::SocketModeUnsupported => "SocketModeUnsupported",
            ConnectError::Unexpected => "Unexpected",
        }
    }
}

/// Upstream: `pull_http.zig:229  fn check` — the errno-to-name table.
#[must_use]
pub fn check_errno(errno: Option<i32>) -> ConnectError {
    // POSIX numbers (Linux/macOS share the ones named here on the hosts pull runs on).
    match errno {
        Some(0) => ConnectError::Unexpected,
        Some(99) | Some(49) => ConnectError::AddressUnavailable, // EADDRNOTAVAIL
        Some(97) | Some(47) => ConnectError::AddressFamilyUnsupported,
        Some(11) | Some(35) => ConnectError::WouldBlock,
        Some(114) | Some(37) => ConnectError::ConnectionPending,
        Some(111) | Some(61) => ConnectError::ConnectionRefused,
        Some(104) | Some(54) => ConnectError::ConnectionResetByPeer,
        Some(113) | Some(65) => ConnectError::HostUnreachable,
        Some(101) | Some(51) => ConnectError::NetworkUnreachable,
        Some(110) | Some(60) => ConnectError::Timeout,
        Some(13) | Some(1) => ConnectError::AccessDenied,
        Some(100) | Some(50) => ConnectError::NetworkDown,
        #[cfg(target_os = "macos")]
        Some(23) => ConnectError::ProcessFdQuotaExceeded,
        #[cfg(target_os = "macos")]
        Some(24) => ConnectError::SystemFdQuotaExceeded,
        #[cfg(not(target_os = "macos"))]
        Some(24) => ConnectError::ProcessFdQuotaExceeded,
        #[cfg(not(target_os = "macos"))]
        Some(23) => ConnectError::SystemFdQuotaExceeded,
        Some(105) | Some(55) | Some(12) | Some(48) => ConnectError::SystemResources,
        Some(92) | Some(41) | Some(42) => ConnectError::ProtocolUnsupportedByAddressFamily,
        Some(91) | Some(43) => ConnectError::SocketModeUnsupported,
        _ => ConnectError::Unexpected,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `pull_http_test.zig:249  test "pull connect: DNS elapsed time is deducted once from every TCP attempt"`.
    #[test]
    fn pull_connect_dns_elapsed_time_is_deducted_once_from_every_tcp_attempt() {
        let start: i64 = 0;
        let deadline = start + 1_000_000_000;
        let during_tcp = start + 250_000_000;
        assert_eq!(remaining_ms_at(deadline, during_tcp), Some(750));
        assert_eq!(remaining_ms_at(deadline, deadline), None);
        let expired = start - 1_000_000;
        assert_eq!(remaining_ms_at(deadline, expired), Some(1001));
        assert_eq!(remaining_ms_at(start - 1, start), None);
    }

    /// The errno table keeps every refusal's Zig name.
    #[test]
    fn the_errno_table_names_the_refusals() {
        assert_eq!(check_errno(Some(111)).name(), "ConnectionRefused");
        assert_eq!(check_errno(Some(110)).name(), "Timeout");
        assert_eq!(check_errno(Some(999)).name(), "Unexpected");
        assert_eq!(ConnectError::Timeout.name(), "Timeout");
        assert_eq!(LOOKUP_QUEUE_CAPACITY, 128);
    }

    struct Fake {
        first: Begin,
        finish: Result<(), AttemptError>,
        wait_after: usize,
        waits: usize,
        begins: usize,
        closes: usize,
        restored: bool,
        cancel_on_wait: bool,
        now: u64,
        step_ms: u64,
        never_ready: bool,
    }

    impl Fake {
        fn new() -> Fake {
            Fake {
                first: Begin::Pending,
                finish: Ok(()),
                wait_after: 1,
                waits: 0,
                begins: 0,
                closes: 0,
                restored: false,
                cancel_on_wait: false,
                now: 0,
                step_ms: 0,
                never_ready: false,
            }
        }
    }

    impl ConnectOps for Fake {
        type Socket = u32;
        fn open(&mut self, _: &str, _: u16) -> Result<u32, AttemptError> {
            Ok(7)
        }
        fn begin(&mut self, _: &mut u32) -> Begin {
            self.begins += 1;
            self.first
        }
        fn wait(&mut self, _: &mut u32) -> Result<bool, AttemptError> {
            self.waits += 1;
            self.now = self.now.saturating_add(self.step_ms);
            if self.cancel_on_wait {
                return Err(AttemptError::Canceled);
            }
            Ok(!self.never_ready && self.waits > self.wait_after)
        }
        fn finish(&mut self, _: &mut u32) -> Result<(), AttemptError> {
            self.finish
        }
        fn blocking(&mut self, _: &mut u32) -> Result<(), AttemptError> {
            self.restored = true;
            Ok(())
        }
        fn local_port(&mut self, _: &mut u32) -> Result<u16, AttemptError> {
            Ok(1234)
        }
        fn close(&mut self, _: u32) {
            self.closes += 1;
        }
        fn now_ms(&mut self) -> u64 {
            self.now
        }
    }

    /// Port-added: an interrupted connect waits without reconnecting and
    /// restores blocking mode once.
    #[test]
    fn pull_connect_interrupted_connect_waits_without_reconnecting() {
        let mut f = Fake::new();
        assert_eq!(connect(&mut f, "127.0.0.1", 80, 30_000), Ok(1234));
        assert_eq!(f.begins, 1);
        assert_eq!(f.waits, 2);
        assert_eq!(f.closes, 0);
        assert!(f.restored);
    }

    /// Port-added: pending completion preserves refusal and cancellation with
    /// one close and no blocking restore.
    #[test]
    fn pull_connect_pending_completion_preserves_refusal_and_cancellation() {
        let mut f = Fake::new();
        f.first = Begin::Pending;
        f.finish = Err(AttemptError::Connect(ConnectError::ConnectionRefused));
        assert_eq!(
            connect(&mut f, "h", 80, 30_000),
            Err(AttemptError::Connect(ConnectError::ConnectionRefused))
        );
        assert_eq!(f.begins, 1);
        assert_eq!(f.closes, 1);
        assert!(!f.restored);
        let mut f = Fake::new();
        f.first = Begin::Pending;
        f.cancel_on_wait = true;
        assert_eq!(connect(&mut f, "h", 80, 30_000), Err(AttemptError::Canceled));
        assert_eq!(f.closes, 1);
    }

    /// Port-added: immediate success and refusal do not wait; a connect that
    /// never completes times out after its limit with one close.
    #[test]
    fn pull_connect_immediate_success_refusal_and_timeout() {
        let mut f = Fake::new();
        f.first = Begin::Success;
        assert_eq!(connect(&mut f, "h", 80, 30_000), Ok(1234));
        assert_eq!(f.waits, 0);
        assert!(f.restored);
        let mut f = Fake::new();
        f.first = Begin::Refused(ConnectError::ConnectionRefused);
        assert_eq!(
            connect(&mut f, "h", 80, 30_000),
            Err(AttemptError::Connect(ConnectError::ConnectionRefused))
        );
        assert_eq!(f.waits, 0);
        assert_eq!(f.closes, 1);
        let mut f = Fake::new();
        f.never_ready = true;
        f.step_ms = 100;
        assert_eq!(
            connect(&mut f, "h", 80, 200),
            Err(AttemptError::Connect(ConnectError::Timeout))
        );
        assert_eq!(f.closes, 1);
        assert!(f.waits >= 2);
    }

    /// Port-added: DNS elapsed time is deducted from each later TCP attempt
    /// through the same absolute deadline.
    #[test]
    fn pull_connect_dns_deadline_budget_is_shared_by_every_attempt() {
        let start = 1_000_000_000i64;
        let deadline = start + 2_000_000_000;
        let after_dns = start + 1_500_000_000;
        let first = remaining_ms_at(deadline, after_dns).unwrap();
        let second = remaining_ms_at(deadline, after_dns + 300_000_000).unwrap();
        assert_eq!(first, 500);
        assert_eq!(second, 200);
        assert_eq!(remaining_ms_at(deadline, deadline + 1), None);
    }
}
