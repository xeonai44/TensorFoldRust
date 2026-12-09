//! Address and host admission shared by HTTP fetchers, including cloud
//! metadata endpoints.
//!
//! Port of `zig/src/server/public_address.zig` (47 lines).

use std::net::IpAddr;

/// Whether a host name may be fetched: no trailing-dot localhost (or any
/// `.localhost`), and not a cloud metadata name (upstream public_address.zig:4
/// publicHost).
pub fn public_host(host: &str) -> bool {
    let name = host.trim_end_matches('.');
    if name.is_empty() {
        return false;
    }
    if name.to_ascii_lowercase().ends_with(".localhost") {
        return false;
    }
    for blocked in ["localhost", "metadata.google.internal", "instance-data"] {
        if name.eq_ignore_ascii_case(blocked) {
            return false;
        }
    }
    true
}

/// The blocked IPv4 ranges and their prefix lengths (upstream
/// public_address.zig:15).
const BLOCKED4: [([u8; 4], u32); 14] = [
    ([0, 0, 0, 0], 8),
    ([10, 0, 0, 0], 8),
    ([100, 64, 0, 0], 10),
    ([127, 0, 0, 0], 8),
    ([169, 254, 0, 0], 16),
    ([172, 16, 0, 0], 12),
    ([192, 0, 0, 0], 24),
    ([192, 0, 2, 0], 24),
    ([192, 168, 0, 0], 16),
    ([198, 18, 0, 0], 15),
    ([198, 51, 100, 0], 24),
    ([203, 0, 113, 0], 24),
    ([224, 0, 0, 0], 4),
    ([240, 0, 0, 0], 4),
];

/// Whether an IPv4 address is publicly routable (upstream
/// public_address.zig:14 publicIp4).
pub fn public_ip4(bytes: [u8; 4]) -> bool {
    let x = u32::from_be_bytes(bytes);
    for (block, prefix) in BLOCKED4 {
        let mask = !0u32 << (32 - prefix);
        if x & mask == u32::from_be_bytes(block) & mask {
            return false;
        }
    }
    bytes != [168, 63, 129, 16]
}

/// Whether an IPv6 address is publicly routable: global unicast, not the
/// reserved 2001:db8, 2001:0000/23 or 2002 spaces (upstream
/// public_address.zig:32 publicIp6).
pub fn public_ip6(bytes: [u8; 16]) -> bool {
    if bytes[0] & 0xe0 != 0x20 {
        return false;
    }
    if bytes[0] == 0x20 && bytes[1] == 0x01 && bytes[2] == 0x0d && bytes[3] == 0xb8 {
        return false;
    }
    if bytes[0] == 0x20 && bytes[1] == 0x01 && bytes[2] < 0x02 {
        return false;
    }
    !(bytes[0] == 0x20 && bytes[1] == 0x02)
}

/// The address admission by family (upstream public_address.zig:38
/// publicIp).
pub fn public_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v) => public_ip4(v.octets()),
        IpAddr::V6(v) => public_ip6(v.octets()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_hostname_policy_blocks_metadata_names_before_resolution() {
        // upstream public_address.zig:42's test
        for host in [
            "localhost",
            "API.LOCALHOST.",
            "metadata.google.internal",
            "METADATA.GOOGLE.INTERNAL.",
            "instance-data.",
            ".",
        ] {
            assert!(!public_host(host), "{host}");
        }
        for host in [
            "example.com",
            "EXAMPLE.COM.",
            "metadata.google.internal.example.com",
        ] {
            assert!(public_host(host), "{host}");
        }
    }

    #[test]
    fn the_address_ranges_are_gated() {
        assert!(!public_ip4([127, 0, 0, 1]));
        assert!(!public_ip4([10, 1, 2, 3]));
        assert!(!public_ip4([192, 168, 0, 1]));
        assert!(!public_ip4([168, 63, 129, 16]));
        assert!(public_ip4([8, 8, 8, 8]));
        assert!(!public_ip6([0x20, 0x01, 0x0d, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]));
        assert!(!public_ip6([0xfe, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]));
        assert!(public_ip6([0x26, 0x00, 0x28, 0x00, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]));
        assert!(public_ip("8.8.8.8".parse().unwrap()));
        assert!(!public_ip("::1".parse().unwrap()));
    }
}
