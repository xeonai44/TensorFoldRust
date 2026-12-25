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
}
