//! An inventory from macOS's own tools: sysctl, system_profiler
//! (displays, Thunderbolt), ibv_devinfo -v and df -k.
//!
//! Port of `zig/src/cluster/probe.zig` (302 lines). The parsers walk
//! the tools' exact "key: value" lines; the ports join their
//! Thunderbolt bus by GID`[0]` == the bus's domain UUID.

use crate::node;
use tensorfold_core::wyhash::Wyhash;

/// The sysctl's fields (upstream probe.zig:8 Sysctl).
#[derive(Clone, Copy, Debug, Default)]
pub struct Sysctl {
    pub memsize: u64,
    pub pagesize: u64,
    pub wired_limit_mb: u64,
    pub free_pages: u64,
    pub speculative_pages: u64,
    pub chip: node::Name,
    pub os: node::Name,
}

/// The "key: value" lines `sysctl NAME...` prints (upstream probe.zig:19
/// sysctl).
pub fn sysctl(text: &[u8]) -> Sysctl {
    let mut s = Sysctl {
        pagesize: 16384,
        ..Sysctl::default()
    };
    for line in text.split(|b| *b == b'\n') {
        let Some(kv) = split(line) else {
            continue;
        };
        if kv.0 == b"hw.memsize" {
            s.memsize = int(kv.1);
        }
        if kv.0 == b"hw.pagesize" {
            s.pagesize = int(kv.1);
        }
        if kv.0 == b"iogpu.wired_limit_mb" {
            s.wired_limit_mb = int(kv.1);
        }
        if kv.0 == b"vm.page_free_count" {
            s.free_pages = int(kv.1);
        }
        if kv.0 == b"vm.page_speculative_count" {
            s.speculative_pages = int(kv.1);
        }
        if kv.0 == b"machdep.cpu.brand_string" {
            s.chip = node::Name::of(&String::from_utf8_lossy(kv.1));
        }
        if kv.0 == b"kern.osproductversion" {
            s.os = node::Name::of(&String::from_utf8_lossy(kv.1));
        }
    }
    s
}

/// The display probe's result (upstream probe.zig:35 Gpu).
#[derive(Clone, Copy, Debug, Default)]
pub struct Gpu {
    pub chip: node::Name,
    pub cores: u32,
}

/// `system_profiler SPDisplaysDataType`: the GPU's chip and core count
/// (upstream probe.zig:38 displays).
pub fn displays(text: &[u8]) -> Gpu {
    let mut g = Gpu::default();
    for line in text.split(|b| *b == b'\n') {
        let Some(kv) = split(line) else {
            continue;
        };
        if kv.0 == b"Chipset Model" && g.chip.len == 0 {
            g.chip = node::Name::of(&String::from_utf8_lossy(kv.1));
        }
        if kv.0 == b"Total Number of Cores" && g.cores == 0 {
            g.cores = int(kv.1) as u32;
        }
    }
    g
}

/// One Thunderbolt bus: its own domain UUID, and the far end's when a
/// cable connects a host (upstream probe.zig:50 Bus).
#[derive(Clone, Copy, Debug, Default)]
pub struct Bus {
    pub index: u8,
    pub receptacle: u8,
    pub connected: bool,
    pub gbps: u32,
    pub domain: node::Gid,
    pub peer: node::Gid,
}

/// `system_profiler SPThunderboltDataType`: every bus, with the
/// connected host's domain UUID (upstream probe.zig:60 thunderbolt).
pub fn thunderbolt(text: &[u8], out: &mut [Bus]) -> usize {
    const HEAD: &[u8] = b"Thunderbolt/USB4 Bus ";
    let mut n = 0usize;
    let Some(mut at) = find(text, HEAD) else {
        return 0;
    };
    while n < out.len() {
        let start = at + HEAD.len();
        let next = find_at(text, start, HEAD);
        let block = &text[start..next.unwrap_or(text.len())];
        let idx_end = block.iter().position(|b| *b == b':').unwrap_or(0);
        let mut b = Bus {
            index: int(&block[..idx_end]) as u8,
            ..Bus::default()
        };
        let mut domains = 0u8;
        for line in block.split(|x| *x == b'\n') {
            let Some(kv) = split(line) else {
                continue;
            };
            if kv.0 == b"Domain UUID" {
                let Some(g) = uuid(kv.1) else {
                    continue;
                };
                if domains == 0 {
                    b.domain = g;
                } else if domains == 1 {
                    b.peer = g;
                }
                domains += 1;
            }
            if kv.0 == b"Receptacle" {
                b.receptacle = int(kv.1) as u8;
            }
            if kv.0 == b"Status" {
                b.connected = kv.1 == b"Device connected";
            }
            if kv.0 == b"Speed" && !kv.1.starts_with(b"Up to") {
                b.gbps = int(kv.1) as u32;
            }
        }
        if !b.connected {
            b.peer = node::NO_GID;
        }
        out[n] = b;
        n += 1;
        match next {
            Some(v) => at = v,
            None => break,
        }
    }
    n
}

/// One verbs device with the limits a transport must respect (upstream
/// probe.zig:91 Device).
#[derive(Clone, Copy, Debug, Default)]
pub struct Device {
    pub name: node::Name,
    pub thunderbolt: bool,
    pub active: bool,
    pub mtu: u32,
    pub gbps: u32,
    pub gid: node::Gid,
    pub max_mr_size: u64,
    pub max_mr: u32,
    pub max_qp: u32,
    pub max_msg: u64,
    pub atomics: bool,
}

/// `ibv_devinfo -v`: each device's port state, GID`[0]` and limits
/// (upstream probe.zig:106 devinfo).
pub fn devinfo(text: &[u8], out: &mut [Device]) -> usize {
    let mut n = 0usize;
    let mut width: u32 = 0;
    for line in text.split(|b| *b == b'\n') {
        let Some(kv) = split(line) else {
            continue;
        };
        if kv.0 == b"hca_id" {
            if n == out.len() {
                break;
            }
            out[n] = Device {
                name: node::Name::of(&String::from_utf8_lossy(kv.1)),
                ..Device::default()
            };
            n += 1;
            continue;
        }
        if n == 0 {
            continue;
        }
        let d = &mut out[n - 1];
        if kv.0 == b"transport" {
            d.thunderbolt = kv.1.starts_with(b"Thunderbolt");
        }
        if kv.0 == b"state" {
            d.active = kv.1.starts_with(b"PORT_ACTIVE");
        }
        if kv.0 == b"active_mtu" {
            d.mtu = int(kv.1) as u32;
        }
        if kv.0 == b"max_mr_size" {
            d.max_mr_size = int(kv.1);
        }
        if kv.0 == b"max_mr" {
            d.max_mr = int(kv.1) as u32;
        }
        if kv.0 == b"max_qp" {
            d.max_qp = int(kv.1) as u32;
        }
        if kv.0 == b"max_msg_sz" {
            d.max_msg = int(kv.1);
        }
        if kv.0 == b"atomic_cap" {
            d.atomics = !kv.1.starts_with(b"ATOMIC_NONE");
        }
        if kv.0 == b"active_width" {
            width = int(kv.1) as u32;
        }
        if kv.0 == b"active_speed" {
            d.gbps = width * int(kv.1) as u32;
        }
        if kv.0.starts_with(b"GID[") && int(&kv.0[4..]) == 0 {
            d.gid = gid(kv.1).unwrap_or(node::NO_GID);
        }
    }
    n
}

/// `df -k`: the Available kilobytes of the row mounted at `mount`, in
/// bytes (upstream probe.zig:136 dfAvailable).
pub fn df_available(text: &[u8], mount: &[u8]) -> Option<u64> {
    for line in text.split(|b| *b == b'\n') {
        let fields: Vec<&[u8]> = line
            .split(|b| *b == b' ' || *b == b'\t')
            .filter(|f| !f.is_empty())
            .collect();
        if fields.len() < 9 || fields[8] != mount {
            continue;
        }
        // the Available column is the row's fourth field
        return String::from_utf8_lossy(fields[3]).parse().ok();
    }
    None
}

/// The tools' text for one machine (upstream probe.zig:151 Texts).
pub struct Texts<'a> {
    pub name: &'a str,
    pub sysctl: &'a [u8],
    pub displays: &'a [u8],
    pub thunderbolt: &'a [u8],
    pub devinfo: &'a [u8],
    pub df: &'a [u8],
    pub mount: &'a str,
}

/// A Mac's inventory from its tools' text; ports join their Thunderbolt
/// bus by GID`[0]` == the bus's domain UUID (upstream probe.zig:162
/// inventory — the id is the Wyhash over the buses' domain UUIDs, or the
/// name's when no bus shows).
pub fn inventory(t: &Texts) -> node::Inventory {
    let s = sysctl(t.sysctl);
    let g = displays(t.displays);
    let mut buses = [Bus::default(); 16];
    let nb = thunderbolt(t.thunderbolt, &mut buses);
    let mut devs = [Device::default(); node::MAX_PORTS];
    let nd = devinfo(t.devinfo, &mut devs);
    let chip = if g.chip.len > 0 {
        g.chip
    } else {
        s.chip
    };
    let mut inv = node::Inventory {
        name: node::Name::of(t.name),
        chip,
        gpu_cores: g.cores,
        memory: s.memsize,
        wired_limit_mb: s.wired_limit_mb,
        gpu_limit: node::gpu_limit_for(s.memsize, s.wired_limit_mb),
        free: (s.free_pages + s.speculative_pages) * s.pagesize,
        bandwidth: node::bandwidth_of(chip.str()),
        disk_free: df_available(t.df, t.mount.as_bytes()).unwrap_or(0) * 1024,
        ..node::Inventory::default()
    };
    let mut ids = Wyhash::init(0);
    for b in &buses[..nb] {
        ids.update(&b.domain);
    }
    inv.id = if nb > 0 {
        node::id_from(&ids.final_().to_le_bytes())
    } else {
        node::id_from(t.name.as_bytes())
    };
    for d in &devs[..nd] {
        let mut p = node::Port {
            device: d.name,
            kind: if d.thunderbolt {
                node::LinkKind::Tb5
            } else {
                node::LinkKind::Cx5
            },
            up: d.active,
            gbps: d.gbps,
            gid: d.gid,
            ..node::Port::default()
        };
        for b in &buses[..nb] {
            if b.domain != d.gid {
                continue;
            }
            p.gbps = b.gbps;
            p.peer_gid = b.peer;
        }
        inv.add_port(p);
    }
    inv
}

/// "DB3DB985-F2E1-48F5-88B8-2E869DC0E9D7" as 16 bytes (upstream
/// probe.zig:197 uuid).
pub fn uuid(text: &[u8]) -> Option<node::Gid> {
    let mut out = [0u8; 16];
    let mut k = 0usize;
    let mut i = 0usize;
    while i < text.len() {
        if text[i] == b'-' {
            i += 1;
            continue;
        }
        if k == 16 || i + 1 >= text.len() {
            return None;
        }
        out[k] = u8::from_str_radix(&String::from_utf8_lossy(&text[i..i + 2]), 16).ok()?;
        k += 1;
        i += 2;
    }
    if k == 16 {
        Some(out)
    } else {
        None
    }
}

/// An IPv6-style GID ("aca4:89d1:...", "fe80::3498:1bff:fe4a:9540") as
/// 16 bytes (upstream probe.zig:212 gid).
pub fn gid(text: &[u8]) -> Option<node::Gid> {
    let mut groups = [0u16; 8];
    let gap = find(text, b"::");
    let head = match gap {
        Some(g) => &text[..g],
        None => text,
    };
    let tail = match gap {
        Some(g) => &text[g + 2..],
        None => &[][..],
    };
    let nh = fill(head, &mut groups)?;
    let mut back = [0u16; 8];
    let nt = fill(tail, &mut back)?;
    if gap.is_none() && nh != 8 {
        return None;
    }
    if nh + nt > 8 {
        return None;
    }
    groups[8 - nt..].copy_from_slice(&back[..nt]);
    let mut out = [0u8; 16];
    for (j, v) in groups.iter().enumerate() {
        out[2 * j..2 * j + 2].copy_from_slice(&v.to_be_bytes());
    }
    Some(out)
}

fn fill(text: &[u8], out: &mut [u16]) -> Option<usize> {
    if text.is_empty() {
        return Some(0);
    }
    let mut n = 0usize;
    for part in text.split(|b| *b == b':') {
        if n == out.len() {
            return None;
        }
        out[n] = u16::from_str_radix(&String::from_utf8_lossy(part), 16).ok()?;
        n += 1;
    }
    Some(n)
}

/// The sides' whitespace trim (upstream's std.mem.trim over " \t\r").
fn trim(mut b: &[u8]) -> &[u8] {
    while let Some(f) = b.first() {
        if *f == b' ' || *f == b'\t' || *f == b'\r' {
            b = &b[1..];
        } else {
            break;
        }
    }
    while let Some(l) = b.last() {
        if *l == b' ' || *l == b'\t' || *l == b'\r' {
            b = &b[..b.len() - 1];
        } else {
            break;
        }
    }
    b
}

/// The first "key: value" pair of a line, both sides trimmed (upstream
/// probe.zig:239 split).
fn split(line: &[u8]) -> Option<(&[u8], &[u8])> {
    let colon = line.iter().position(|b| *b == b':')?;
    Some((trim(&line[..colon]), trim(&line[colon + 1..])))
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    (0..=haystack.len() - needle.len()).find(|i| &haystack[*i..i + needle.len()] == needle)
}

fn find_at(haystack: &[u8], from: usize, needle: &[u8]) -> Option<usize> {
    if from >= haystack.len() {
        return None;
    }
    find(&haystack[from..], needle).map(|i| i + from)
}

/// The leading number of `text` (decimal, or hex after 0x); 0 when there
/// is none (upstream probe.zig:249 int).
fn int(text: &[u8]) -> u64 {
    let t = {
        let mut b = text;
        while let Some(f) = b.first() {
            if *f == b' ' || *f == b'\t' || *f == b'[' {
                b = &b[1..];
            } else {
                break;
            }
        }
        while let Some(l) = b.last() {
            if *l == b' ' || *l == b'\t' || *l == b']' {
                b = &b[..b.len() - 1];
            } else {
                break;
            }
        }
        b
    };
    if t.starts_with(b"0x") {
        let mut end = 2;
        while end < t.len() && t[end].is_ascii_hexdigit() {
            end += 1;
        }
        return u64::from_str_radix(&String::from_utf8_lossy(&t[2..end]), 16).unwrap_or(0);
    }
    let mut end = 0;
    while end < t.len() && t[end].is_ascii_digit() {
        end += 1;
    }
    String::from_utf8_lossy(&t[..end]).parse().unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::probe_fixtures as testing;

    #[test]
    fn sysctl_displays_and_df() {
        // upstream probe.zig:263's test
        let s = sysctl(testing::SYSCTL_A);
        assert_eq!(s.memsize, 512 * node::GIB);
        assert_eq!(s.wired_limit_mb, 0);
        assert_eq!(s.chip.str(), b"Apple M3 Ultra");
        let g = displays(testing::DISPLAYS);
        assert_eq!(g.cores, 80);
        assert_eq!(
            df_available(testing::DF, b"/System/Volumes/Data"),
            Some(1_000_000)
        );
        assert_eq!(df_available(testing::DF, b"/Volumes/none"), None);
    }

    #[test]
    fn gids_and_uuids_parse_in_both_notations() {
        // upstream probe.zig:274's test
        let a = gid(b"aca4:89d1:0c3b:4215:9512:325f:c1e8:e37a").unwrap();
        assert_eq!(
            &a,
            &uuid(b"ACA489D1-0C3B-4215-9512-325FC1E8E37A").unwrap()
        );
        let b = gid(b"fe80::3498:1bff:fe4a:9540").unwrap();
        assert_eq!(b[0], 0xfe);
        assert_eq!(b[15], 0x40);
        assert_eq!(gid(b"1:2:3"), None);
        assert_eq!(uuid(b"not-a-uuid"), None);
    }

    #[test]
    fn thunderbolt_buses_and_verbs_devices_join_into_ports_with_their_peers() {
        // upstream probe.zig:284's test
        let mut buses = [Bus::default(); 8];
        let nb = thunderbolt(testing::THUNDERBOLT_A, &mut buses);
        assert_eq!(nb, 2);
        assert!(
            buses[0].index == 1 && buses[0].connected && buses[0].gbps == 80 && buses[0].receptacle == 2
        );
        assert!(buses[1].index == 0 && !buses[1].connected && buses[1].gbps == 0);
        let mut devs = [Device::default(); 4];
        let nd = devinfo(testing::DEVINFO_A, &mut devs);
        assert_eq!(nd, 2);
        assert!(devs[1].active && devs[1].thunderbolt && !devs[1].atomics);
        assert_eq!(devs[1].max_mr_size, 0xfa0000);
        assert_eq!(devs[1].max_mr, 100);
        let inv = inventory(&testing::texts(
            "a",
            testing::SYSCTL_A,
            testing::THUNDERBOLT_A,
            testing::DEVINFO_A,
        ));
        assert_eq!(inv.ports().len(), 2);
        let up = &inv.ports()[1];
        assert!(up.up && up.gbps == 80);
        assert_eq!(
            &uuid(testing::DOMAIN_B1).unwrap(),
            &up.peer_gid
        );
        assert!(inv.gpu_limit > 450 * node::GIB && inv.bandwidth == 819_000_000_000);
    }
}
