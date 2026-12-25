//! Free pages parked on the kernel's per-CPU lists, read from
//! `/proc/zoneinfo`: free, but not in MemFree or MemAvailable.
//!
//! Port of `zig/src/native/parked_pages.zig` (144 lines).

/// What the per-CPU lists hold at rest when `/proc/zoneinfo` prints no
/// `high_min` (kernels before 6.7).
///
/// Upstream: `parked_pages.zig:4  pub const resting`.
pub const RESTING: u64 = 1 << 29;

/// Bytes of the `count:` lines under every `pagesets` less their `high_min`
/// (else [`RESTING`]); 0 on a bad field.
///
/// Upstream: `parked_pages.zig:7  pub fn bytes`.
#[must_use]
pub fn bytes(text: &[u8], page: u64) -> u64 {
    let mut count: u64 = 0;
    let mut rest: u64 = 0;
    let mut listed = false;
    for row in text.split(|&b| b == b'\n') {
        let trimmed = trim_ascii(row, b" \t\r");
        let mut words = row.split(|b| matches!(b, b' ' | b'\t' | b'\r')).filter(|w| !w.is_empty());
        let first = words.next().unwrap_or(b"");
        if trimmed == b"pagesets" {
            listed = true;
        } else if listed && !row.starts_with(b"    ") && !row.starts_with(b"  vm stats") {
            listed = false; // the next zone, or this zone's next field
        } else if listed && (first == b"count:" || first == b"high_min:") {
            let Some(text) = words.next() else {
                return 0;
            };
            let Ok(n) = parse_u64(text) else {
                return 0;
            };
            let sum = if first[0] == b'c' { &mut count } else { &mut rest };
            let Some(next) = sum.checked_add(n) else {
                return 0;
            };
            *sum = next;
        }
    }
    if count == 0 {
        return 0;
    }
    let Some(held) = count.checked_mul(page) else {
        return 0;
    };
    let rests = if rest > 0 {
        match rest.checked_mul(page) {
            Some(v) => v,
            None => return 0,
        }
    } else {
        RESTING
    };
    held.saturating_sub(rests)
}

fn trim_ascii<'a>(mut row: &'a [u8], set: &[u8]) -> &'a [u8] {
    while let Some((&first, rest)) = row.split_first() {
        if !set.contains(&first) {
            break;
        }
        row = rest;
    }
    while let Some((&last, rest)) = row.split_last() {
        if !set.contains(&last) {
            break;
        }
        row = rest;
    }
    row
}

/// Zig `std.fmt.parseInt(u64, text, 10)`: digits only, checked overflow.
fn parse_u64(text: &[u8]) -> Result<u64, ()> {
    if text.is_empty() {
        return Err(());
    }
    let mut n: u64 = 0;
    for &b in text {
        if !b.is_ascii_digit() {
            return Err(());
        }
        n = n.checked_mul(10).ok_or(())?;
        n = n.checked_add(u64::from(b - b'0')).ok_or(())?;
    }
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn replace_bytes(haystack: &[u8], from: &[u8], to: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(haystack.len());
        let mut i = 0;
        while i < haystack.len() {
            if haystack[i..].starts_with(from) {
                out.extend_from_slice(to);
                i += from.len();
            } else {
                out.push(haystack[i]);
                i += 1;
            }
        }
        out
    }

    /// One zone's `/proc/zoneinfo` block as kernel 6.7+ prints it, with page
    /// lists when `counts` is given.
    fn zone(out: &mut String, node: u32, name: &str, counts: Option<&[u64]>, high_min: Option<u64>) {
        out.push_str(&format!(
            "Node {node}, zone {:>8}\n  pages free     10\n        managed  1000\n      nr_free_cma  0\n",
            name
        ));
        if let Some(cs) = counts {
            out.push_str("  pagesets\n");
            for (n, c) in cs.iter().enumerate() {
                out.push_str(&format!(
                    "    cpu: {n}\n              count:    {c}\n              high:     5000\n              batch:    63\n"
                ));
                if let Some(h) = high_min {
                    out.push_str(&format!("              high_min: {h}\n"));
                }
                out.push_str("              high_max: 198283\n  vm stats threshold: 110\n");
            }
        }
        out.push_str("  node_unreclaimable:  0\n  start_pfn:           4096\n");
    }

    /// Upstream: `parked_pages.zig` "parked pages, kernel 6.7+: every CPU,
    /// zone and node, less each list's high_min".
    #[test]
    fn parked_pages_kernel_6_7_every_cpu_zone_and_node_less_each_lists_high_min() {
        let page: u64 = 4096;
        let hm: u64 = 2146;
        let mut t = String::new();
        let ca = [200_000u64, 3143, 2332, 17];
        let cb = [100_000u64, 100_000, 100_000];
        let cc = [400_000u64];
        zone(&mut t, 0, "DMA", Some(&ca), Some(hm));
        zone(&mut t, 0, "DMA32", None, Some(hm));
        zone(&mut t, 0, "Normal", Some(&cb), Some(hm));
        zone(&mut t, 1, "Normal", Some(&cc), Some(hm));
        zone(&mut t, 1, "Movable", None, Some(hm));
        let sum: u64 = ca.iter().chain(cb.iter()).chain(cc.iter()).sum();
        assert_eq!(bytes(t.as_bytes(), page), (sum - 8 * hm) * page);
        t.clear();
        zone(&mut t, 0, "Normal", Some(&[100; 20]), Some(hm));
        assert_eq!(bytes(t.as_bytes(), page), 0); // under the resting level: nothing
    }

    /// Upstream: `parked_pages.zig` "parked pages, before 6.7: no high_min
    /// rests the first 512 MiB".
    #[test]
    fn parked_pages_before_6_7_no_high_min_rests_the_first_512_mib() {
        let page: u64 = 4096;
        let mut t = String::new();
        let half = ((1 << 30) + RESTING) / page / 2;
        zone(&mut t, 0, "Normal", Some(&[half, half]), None);
        assert_eq!(bytes(t.as_bytes(), page), 1 << 30);
        t.clear();
        zone(&mut t, 0, "Normal", Some(&[1000, 1000, 1000, 1000]), None);
        assert_eq!(bytes(t.as_bytes(), page), 0);
    }

    /// Upstream: `parked_pages.zig` "parked pages: only the count: and
    /// high_min: lines under pagesets".
    #[test]
    fn parked_pages_only_the_count_and_high_min_lines_under_pagesets() {
        let page: u64 = 4096;
        let mut t = String::from("  count: 5\n      count: 6\n");
        zone(&mut t, 0, "Normal", Some(&[2146 + 10]), Some(2146));
        t.push_str("      count:    99999\n      high_min: 7\n"); // after start_pfn: not a list
        t.push_str("Node 0, zone Other\n      count:    77777\n  pagesets\n    cpu: 0\n              high:     1\n");
        assert_eq!(bytes(t.as_bytes(), page), 10 * page);
        let next_field = concat!(
            "Node 0, zone Normal\n  pagesets\n    cpu: 0\n              count: 2200\n              high: 9\n",
            "              high_min: 2000\n  vm stats threshold: 8\n    cpu: 1\n              count: 2100\n",
            "              high_min: 2000\n  all_unreclaimable: 0\n      count: 9999\n",
        );
        assert_eq!(bytes(next_field.as_bytes(), page), 300 * page);
    }

    /// Upstream: `parked_pages.zig` "parked pages: no lists, empty, garbled,
    /// binary or overflowing text counts nothing".
    #[test]
    fn parked_pages_no_lists_empty_garbled_binary_or_overflowing_text_counts_nothing() {
        let page: u64 = 4096;
        let mut t = String::new();
        zone(&mut t, 0, "DMA", None, Some(2146));
        zone(&mut t, 0, "Normal", None, Some(2146));
        assert_eq!(bytes(t.as_bytes(), page), 0);
        assert_eq!(bytes(b"", page), 0);
        let mut good = String::new();
        zone(&mut good, 0, "Normal", Some(&[1_000_000]), Some(2146));
        assert!(bytes(good.as_bytes(), page) > 0);
        let swaps: [(&[u8], &[u8]); 5] = [
            (b"count:    1000000", b"count:    x"),
            (b"count:    1000000", b"count:"),
            (b"count:    1000000", b"count:    -5"),
            (b"high_min: 2146", b"high_min: x"),
            (b"count:    1000000", b"count:    \xff\xfe"),
        ];
        for (from, to) in swaps {
            let garbled = replace_bytes(good.as_bytes(), from, to);
            assert_eq!(bytes(&garbled, page), 0, "{to:?}");
        }
        assert_eq!(bytes(b"\x00\xff\xfe\x00\xff\xfe\n  pagesets\x00", page), 0);
        let wraps = "Node 0, zone Normal\n  pagesets\n    cpu: 0\n      count: 18446744073709551615\n      count: 1\n";
        assert_eq!(bytes(wraps.as_bytes(), page), 0);
        assert_eq!(bytes(good.as_bytes(), u64::MAX), 0); // pages times size overflows
    }

    /// Upstream: `parked_pages.zig` "this host's /proc/zoneinfo parses to
    /// less than its memory (Linux)".
    #[test]
    fn parked_pages_this_hosts_proc_zoneinfo_parses_to_less_than_its_memory() {
        if !cfg!(target_os = "linux") {
            return; // upstream skips off Linux
        }
        let zones = match std::fs::read("/proc/zoneinfo") {
            Ok(v) => v,
            Err(_) => return,
        };
        let mem = match std::fs::read("/proc/meminfo") {
            Ok(v) => v,
            Err(_) => return,
        };
        let text = String::from_utf8_lossy(&zones);
        assert!(text.contains("pagesets"));
        let mem = String::from_utf8_lossy(&mem);
        let mut total: u64 = 0;
        for row in mem.split('\n') {
            let mut words = row.split([':', ' ', '\t']).filter(|w| !w.is_empty());
            if words.next() == Some("MemTotal") {
                let kib: u64 = words.next().unwrap_or("0").parse().unwrap_or(0);
                total = kib.checked_mul(1024).unwrap_or(0);
            }
        }
        let page = 4096;
        assert!(bytes(&zones, page) < total);
    }

    /// Upstream: `parked_pages.zig` "a GB10's /proc/zoneinfo: lists still
    /// draining after a server exit count, lists at rest count nothing".
    #[test]
    fn parked_pages_a_gb10s_proc_zoneinfo_lists_still_draining_count_lists_at_rest_count_nothing() {
        let page = 4096;
        assert_eq!(
            bytes(
                include_bytes!("../fixtures/gb10_parked/zoneinfo_draining"),
                page
            ),
            1_027_231_744
        );
        assert_eq!(
            bytes(
                include_bytes!("../fixtures/gb10_parked/zoneinfo_at_budget"),
                page
            ),
            0
        );
    }
}
