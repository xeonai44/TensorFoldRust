//! Bounded Linux pressure readings; a healthy reclaimable page cache is not
//! itself memory pressure.
//!
//! Port of `zig/src/platform/memory_pressure_linux.zig` (91 lines).

use std::path::Path;

/// One reading of PSI and meminfo.
///
/// Upstream: `memory_pressure_linux.zig:6  pub const Reading`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reading {
    pub total: u64,
    pub available: u64,
    pub some_avg10: f64,
    pub full_avg10: f64,
}

impl Reading {
    /// Experimental PSI levels: 1 normal, 2 warning, 4 critical; the governor
    /// owns recovery timing.
    ///
    /// Upstream: `memory_pressure_linux.zig:13  pub fn level`.
    #[must_use]
    pub fn level(&self) -> u32 {
        if self.full_avg10 >= 10.0 {
            return 4;
        }
        if self.some_avg10 >= 10.0 || self.full_avg10 >= 1.0 {
            return 2;
        }
        1
    }
}

/// The `avg10=` of a PSI line, when it is the one and well formed.
/// Upstream: `memory_pressure_linux.zig:21  fn avg10`.
fn avg10(line: &str) -> Option<f64> {
    let mut words = line.split([' ', '\t', '\r']).filter(|w| !w.is_empty());
    words.next()?;
    let mut found = None;
    for word in words {
        let Some(text) = word.strip_prefix("avg10=") else {
            continue;
        };
        if found.is_some() {
            return None;
        }
        let n: f64 = text.parse().ok()?;
        if !n.is_finite() || !(0.0..=100.0).contains(&n) {
            return None;
        }
        found = Some(n);
    }
    found
}

/// Read both PSI rows and both meminfo fields; incomplete, duplicate or
/// malformed required data stays unknown.
///
/// Upstream: `memory_pressure_linux.zig:38  pub fn parse`.
#[must_use]
pub fn parse(psi: &[u8], meminfo: &[u8]) -> Option<Reading> {
    let psi = std::str::from_utf8(psi).ok()?;
    let meminfo = std::str::from_utf8(meminfo).ok()?;
    let mut some: Option<f64> = None;
    let mut full: Option<f64> = None;
    for line in psi.split('\n') {
        let name = line
            .split([' ', '\t', '\r'])
            .find(|w| !w.is_empty())
            .unwrap_or("");
        let dst = match name {
            "some" => &mut some,
            "full" => &mut full,
            _ => continue,
        };
        if dst.is_some() {
            return None;
        }
        *dst = Some(avg10(line)?);
    }
    let mut total: Option<u64> = None;
    let mut available: Option<u64> = None;
    for line in meminfo.split('\n') {
        let mut words = line.split([':', ' ', '\t', '\r']).filter(|w| !w.is_empty());
        let name = words.next().unwrap_or("");
        let dst = match name {
            "MemTotal" => &mut total,
            "MemAvailable" => &mut available,
            _ => continue,
        };
        if dst.is_some() {
            return None;
        }
        let kib: u64 = words.next()?.parse().ok()?;
        if words.next()? != "kB" || words.next().is_some() {
            return None;
        }
        *dst = Some(kib.checked_mul(1024)?);
    }
    let t = total?;
    let a = available?;
    if t == 0 || a > t {
        return None;
    }
    Some(Reading {
        total: t,
        available: a,
        some_avg10: some?,
        full_avg10: full?,
    })
}

/// Whole file `root/name`, None when it is missing, unreadable or longer than
/// `buf`.
/// Upstream: `memory_pressure_linux.zig:65  fn readFile`.
fn read_file<'a>(root: &Path, name: &str, buf: &'a mut [u8]) -> Option<&'a [u8]> {
    use std::io::Read;
    let mut file = std::fs::File::open(root.join(name)).ok()?;
    let mut used = 0;
    while used < buf.len() {
        match file.read(&mut buf[used..]) {
            Ok(0) => return Some(&buf[..used]),
            Ok(n) => used += n,
            Err(_) => return None,
        }
    }
    None
}

/// The same production reader on a planted proc root; no allocation and no
/// retained bytes between readings.
///
/// Upstream: `memory_pressure_linux.zig:82  pub fn readAt`.
#[must_use]
pub fn read_at(root: &Path) -> Option<Reading> {
    let mut psi = [0u8; 1024];
    let mut mem = [0u8; 16384];
    let p = read_file(root, "pressure/memory", &mut psi)?;
    let m = read_file(root, "meminfo", &mut mem)?;
    parse(p, m)
}

/// The pressure level, None where the OS gives no reading.
///
/// Upstream: `memory_pressure_linux.zig:88  pub fn pressure`.
#[must_use]
pub fn pressure() -> Option<u32> {
    read_at(Path::new("/proc")).map(|r| r.level())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    /// The port adds these walks (upstream has none): one good reading, the
    /// level boundaries, the malformed refusals and the planted root.
    #[test]
    fn one_good_reading_and_its_level() {
        let psi = b"some avg10=0.25 avg60=0.10 total=12\nfull avg10=0.00 avg60=0.00 total=1\n";
        let mem = b"MemTotal:       16384 kB\nMemAvailable:    8192 kB\n";
        let r = parse(psi, mem).unwrap();
        assert_eq!(
            r,
            Reading { total: 16 << 20, available: 8 << 20, some_avg10: 0.25, full_avg10: 0.0 }
        );
        assert_eq!(r.level(), 1);
        assert_eq!(Reading { full_avg10: 10.0, ..r }.level(), 4);
        assert_eq!(Reading { some_avg10: 10.0, ..r }.level(), 2);
        assert_eq!(Reading { full_avg10: 1.0, ..r }.level(), 2);
    }

    #[test]
    fn malformed_or_incomplete_data_stays_unknown() {
        let psi = b"some avg10=0.0 total=1\nfull avg10=0.0 total=1\n";
        let mem = b"MemTotal: 100 kB\nMemAvailable: 50 kB\n";
        assert!(parse(psi, mem).is_some());
        // a duplicate row, a missing row, a bad avg10, a range error
        for bad in [
            b"some avg10=0.0\nsome avg10=0.0\nfull avg10=0.0\n".as_slice(),
            b"some avg10=0.0\n".as_slice(),
            b"some avg10=x\nfull avg10=0.0\n".as_slice(),
            b"some avg10=101\nfull avg10=0.0\n".as_slice(),
            b"some avg10=nan\nfull avg10=0.0\n".as_slice(),
            b"some avg10=0.0 avg10=1.0\nfull avg10=0.0\n".as_slice(),
        ] {
            assert_eq!(parse(bad, mem), None, "for {:?}", String::from_utf8_lossy(bad));
        }
        // meminfo: a missing field, a duplicate, no kB, available past total
        for bad in [
            b"MemTotal: 100 kB\n".as_slice(),
            b"MemTotal: 100 kB\nMemTotal: 100 kB\nMemAvailable: 1 kB\n".as_slice(),
            b"MemTotal: 100\nMemAvailable: 1\n".as_slice(),
            b"MemTotal: 100 kB\nMemAvailable: 101 kB\n".as_slice(),
            b"MemTotal: 0 kB\nMemAvailable: 0 kB\n".as_slice(),
        ] {
            assert_eq!(parse(psi, bad), None, "for {:?}", String::from_utf8_lossy(bad));
        }
    }

    #[test]
    fn a_planted_proc_root_reads_and_a_missing_file_stays_unknown() {
        let root: PathBuf =
            std::env::temp_dir().join(format!("tf-pressure-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("pressure")).unwrap();
        std::fs::write(root.join("pressure/memory"), b"some avg10=2.0\nfull avg10=0.0\n")
            .unwrap();
        std::fs::write(root.join("meminfo"), b"MemTotal: 8 kB\nMemAvailable: 4 kB\n").unwrap();
        let r = read_at(&root).unwrap();
        assert_eq!((r.total, r.available), (8192, 4096));
        std::fs::remove_file(root.join("meminfo")).unwrap();
        assert_eq!(read_at(&root), None);
        std::fs::remove_dir_all(&root).unwrap();
    }
}
