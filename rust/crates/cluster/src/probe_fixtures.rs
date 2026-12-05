//! Synthetic tool output in the exact formats macOS 27 prints, with
//! made-up UUIDs and GIDs, for the probe and topology tests.
//!
//! Port of `zig/src/cluster/probe_fixtures.zig` (147 lines).

use crate::probe::{self, Texts};

pub const DOMAIN_A0: &[u8] = b"0A000000-0000-4000-8000-000000000000";
pub const DOMAIN_A1: &[u8] = b"0A000000-0000-4000-8000-000000000001";
pub const DOMAIN_B1: &[u8] = b"0B000000-0000-4000-8000-000000000001";

pub const SYSCTL_A: &[u8] = b"\
hw.memsize: 549755813888
hw.pagesize: 16384
iogpu.wired_limit_mb: 0
vm.page_free_count: 24000000
vm.page_speculative_count: 200000
machdep.cpu.brand_string: Apple M3 Ultra
kern.osproductversion: 27.0
";

pub const DISPLAYS: &[u8] = b"\
Graphics/Displays:

    Apple M3 Ultra:

      Chipset Model: Apple M3 Ultra
      Type: GPU
      Total Number of Cores: 80
      Metal Support: Metal 4
";

pub const DF: &[u8] = b"\
Filesystem     1024-blocks       Used  Available Capacity iused       ifree %iused  Mounted on
/dev/disk3s1s1  7811085600   13333796    1000000     1%  484014  4288821219    0%   /
/dev/disk3s5    7811085600 4385517656    1000000    57% 1501896 33992116560    0%   /System/Volumes/Data
";

pub const THUNDERBOLT_A: &[u8] = b"\
Thunderbolt/USB4:

    Thunderbolt/USB4 Bus 1:

      Vendor Name: Apple Inc.
      Device Name: Mac Studio
      Domain UUID: 0A000000-0000-4000-8000-000000000001
      Port:
          Status: Device connected
          Link Status: 0x2
          Speed: 80 Gb/s
          Receptacle: 2

        Mac Studio:

          Vendor Name: Apple Inc.
          Device Name: Mac15,14
          Domain UUID: 0B000000-0000-4000-8000-000000000001

    Thunderbolt/USB4 Bus 0:

      Vendor Name: Apple Inc.
      Domain UUID: 0A000000-0000-4000-8000-000000000000
      Port:
          Status: No device connected
          Speed: Up to 120 Gb/s
          Receptacle: 1
";

pub const DEVINFO_A: &[u8] = b"hca_id:\trdma_en2\n\
\ttransport:\t\t\tThunderbolt (100)\n\
\tmax_mr_size:\t\t\t0xfa0000\n\
\tmax_qp:\t\t\t\t3\n\
\tmax_mr:\t\t\t\t100\n\
\tatomic_cap:\t\t\tATOMIC_NONE (0)\n\
\t\tport:\t1\n\
\t\t\tstate:\t\t\tPORT_DOWN (1)\n\
\t\t\tactive_mtu:\t\t4096 (5)\n\
\t\t\tGID[  0]:\t\t0a00:0000:0000:4000:8000:0000:0000:0000\n\
\t\t\tGID[  1]:\t\tfe80::3498:1bff:fe4a:9540\n\
\n\
hca_id:\trdma_en3\n\
\ttransport:\t\t\tThunderbolt (100)\n\
\tmax_mr_size:\t\t\t0xfa0000\n\
\tmax_qp:\t\t\t\t3\n\
\tmax_mr:\t\t\t\t100\n\
\tmax_msg_sz:\t\t0x1000000\n\
\tatomic_cap:\t\t\tATOMIC_NONE (0)\n\
\t\tport:\t1\n\
\t\t\tstate:\t\t\tPORT_ACTIVE (4)\n\
\t\t\tactive_mtu:\t\t4096 (5)\n\
\t\t\tGID[  0]:\t\t0a00:0000:0000:4000:8000:0000:0000:0001\n\
\t\t\tGID[  1]:\t\tfe80::3498:1bff:fe4a:9544\n";

/// The tools' texts for one fake host (upstream probe_fixtures.zig:92
/// texts).
pub fn texts<'a>(
    name: &'a str,
    sys: &'a [u8],
    tb: &'a [u8],
    dev: &'a [u8],
) -> Texts<'a> {
    Texts {
        name,
        sysctl: sys,
        displays: DISPLAYS,
        thunderbolt: tb,
        devinfo: dev,
        df: DF,
        mount: "/System/Volumes/Data",
    }
}

/// One cable between node `a`'s bus `a_bus` and node `b`'s bus `b_bus`
/// (upstream probe_fixtures.zig:97 Cable).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cable {
    pub a: u8,
    pub a_bus: u8,
    pub b: u8,
    pub b_bus: u8,
}

fn domain(n: u8, bus: u8) -> String {
    format!(
        "{:02X}000000-0000-4000-8000-0000000000{:02X}",
        n as u16 + 1,
        bus as u16
    )
}

fn peer_of(cables: &[Cable], n: u8, bus: u8) -> Option<(u8, u8)> {
    for c in cables {
        if c.a == n && c.a_bus == bus {
            return Some((c.b, c.b_bus));
        }
        if c.b == n && c.b_bus == bus {
            return Some((c.a, c.a_bus));
        }
    }
    None
}

/// Thunderbolt and ibv_devinfo text for node `n` with `buses` buses,
/// wired by `cables` (upstream probe_fixtures.zig:112 render).
pub fn render(n: u8, buses: u8, cables: &[Cable]) -> (String, String) {
    let mut tb = String::from("Thunderbolt/USB4:\n\n");
    let mut dev = String::new();
    for i in 0..buses {
        let bus = i;
        let peer = peer_of(cables, n, bus);
        let status = if peer.is_some() {
            "Device connected"
        } else {
            "No device connected"
        };
        let speed = if peer.is_some() {
            "80 Gb/s"
        } else {
            "Up to 120 Gb/s"
        };
        tb.push_str(&format!(
            "    Thunderbolt/USB4 Bus {}:\n\n      Domain UUID: {}\n      Port:\n          Status: {}\n          Speed: {}\n          Receptacle: {}\n\n",
            bus,
            domain(n, bus),
            status,
            speed,
            bus + 1
        ));
        if let Some(p) = peer {
            tb.push_str(&format!(
                "        Mac Studio:\n\n          Domain UUID: {}\n\n",
                domain(p.0, p.1)
            ));
        }
        let state = if peer.is_some() {
            "PORT_ACTIVE (4)"
        } else {
            "PORT_DOWN (1)"
        };
        let g = probe::uuid(domain(n, bus).as_bytes()).expect("the domain UUID");
        dev.push_str(&format!(
            "hca_id:\trdma_en{}\n\ttransport:\t\t\tThunderbolt (100)\n\tmax_mr_size:\t\t\t0xfa0000\n\tatomic_cap:\t\t\tATOMIC_NONE (0)\n\t\t\tstate:\t\t\t{}\n\t\t\tGID[  0]:\t\t",
            bus + 2,
            state
        ));
        for j in 0..8 {
            if j != 0 {
                dev.push(':');
            }
            dev.push_str(&format!(
                "{:04x}",
                u16::from_be_bytes([g[2 * j], g[2 * j + 1]])
            ));
        }
        dev.push_str("\n\n");
    }
    (tb, dev)
}

/// Saved-probe folders for fake hosts: DIR/NAME/{sysctl,displays,
/// thunderbolt,ibv_devinfo,df}.txt, cabled by `cables` (upstream
/// probe_fixtures.zig:135 writeHosts).
pub fn write_hosts(
    dir: &std::path::Path,
    names: &[&str],
    cables: &[Cable],
) -> std::io::Result<()> {
    for (i, name) in names.iter().enumerate() {
        let sub = dir.join(name);
        std::fs::create_dir_all(&sub)?;
        let t = render(i as u8, 4, cables);
        let files: [(&str, &[u8]); 5] = [
            ("sysctl.txt", SYSCTL_A),
            ("displays.txt", DISPLAYS),
            ("thunderbolt.txt", t.0.as_bytes()),
            ("ibv_devinfo.txt", t.1.as_bytes()),
            ("df.txt", DF),
        ];
        for (name, data) in files {
            std::fs::write(sub.join(name), data)?;
        }
    }
    Ok(())
}

/// Six cables joining four hosts on buses 1-3: every pair once (upstream
/// probe_fixtures.zig:147 mesh4).
pub const MESH4: [Cable; 6] = [
    Cable { a: 0, a_bus: 1, b: 3, b_bus: 1 },
    Cable { a: 0, a_bus: 2, b: 2, b_bus: 2 },
    Cable { a: 0, a_bus: 3, b: 1, b_bus: 3 },
    Cable { a: 1, a_bus: 1, b: 2, b_bus: 1 },
    Cable { a: 1, a_bus: 2, b: 3, b_bus: 2 },
    Cable { a: 2, a_bus: 3, b: 3, b_bus: 3 },
];
