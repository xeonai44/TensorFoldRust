//! A rank's boot memory: the rope tables uploaded from a scratch read, and
//! the per-step trace (`TF_DSV41_BOOT_TRACE`).
//!
//! Port of the pure host half of `zig/src/families/deepseek_v41/boot_mem.zig`
//! (207 lines): [`upload_rope`], [`field`], [`kernel_of`], [`kernel_line`],
//! [`step_line`], [`plan_line`] and [`Trace`]'s switch. The `/proc` readers,
//! `malloc_trim` and GPU usage sampling (Linux/proc-only and glibc/unsafe)
//! are not ported; [`Trace::step`] takes the figures and meminfo text from
//! the caller instead.

/// `rope.bin`'s header bytes, then the main and the compressed table
/// (`f32 [rows, 64]` each) (`boot_mem.zig:9`).
pub const ROPE_HEADER: usize = 16;
const GIB: f64 = (1u64 << 30) as f64;
const MIB: f64 = (1u64 << 20) as f64;

/// The module's refusals (upstream's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    RopeTooShort,
    Io,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::RopeTooShort => "RopeTooShort",
            Error::Io => "Io",
        })
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(_: std::io::Error) -> Self {
        Error::Io
    }
}

/// Receives the two rope tables (`boot_mem.zig:12  uploadRope`'s `sink`).
pub trait RopeSink {
    /// # Errors
    /// Any error the sink refuses with.
    fn table(&mut self, index: usize, bytes: &[u8]) -> Result<(), Error>;
    /// # Errors
    /// Any error the sink refuses with.
    fn done(&mut self) -> Result<(), Error>;
}

/// Reads `path` into scratch memory, gives each table's `want` bytes to
/// `sink.table(i, bytes)`, then `sink.done()`
/// (`boot_mem.zig:13  pub fn uploadRope`).
///
/// # Errors
/// [`Error::Io`] when the file cannot be read, [`Error::RopeTooShort`] when
/// it holds fewer than `want` bytes per table, or a sink refusal.
pub fn upload_rope(path: &str, want: usize, sink: &mut dyn RopeSink) -> Result<(), Error> {
    let rope = std::fs::read(path)?;
    let half = rope.len().saturating_sub(ROPE_HEADER) / 2;
    if half < want {
        return Err(Error::RopeTooShort);
    }
    for i in 0..2 {
        let start = ROPE_HEADER + i * half;
        sink.table(i, &rope[start..start + want])?;
    }
    sink.done()
}

/// A `"Key:   N kB"` line's value in bytes (`/proc/meminfo`,
/// `/proc/self/status`); null when the key is absent
/// (`boot_mem.zig:31  pub fn field`).
#[must_use]
pub fn field(text: &str, key: &str) -> Option<u64> {
    for line in text.split('\n') {
        if !line.starts_with(key) {
            continue;
        }
        let first = line[key.len()..]
            .split([' ', '\t'])
            .find(|s| !s.is_empty())?;
        let n = first.parse::<u64>().ok()?;
        return Some(n * 1024);
    }
    None
}

/// The kernel memory a step can grow: `/proc/meminfo` keys
/// (`boot_mem.zig:55  pub const kernel_keys`).
pub const KERNEL_KEYS: [&str; 5] = [
    "Slab:",
    "SUnreclaim:",
    "PageTables:",
    "SecPageTables:",
    "VmallocUsed:",
];

/// Those keys' bytes in `meminfo`, each null when this kernel does not
/// report it (`boot_mem.zig:58  pub fn kernelOf`).
#[must_use]
pub fn kernel_of(meminfo: &str) -> [Option<u64>; KERNEL_KEYS.len()] {
    KERNEL_KEYS.map(|k| field(meminfo, k))
}

/// The step's kernel line: each key's GiB and its growth since the last step
/// (MiB; `last` null on the first step) (`boot_mem.zig:66  pub fn kernelLine`).
#[must_use]
pub fn kernel_line(
    name: &str,
    now: [Option<u64>; KERNEL_KEYS.len()],
    last: Option<[Option<u64>; KERNEL_KEYS.len()]>,
) -> String {
    let mut out = format!("boot trace: {name}: kernel");
    for (i, &k) in KERNEL_KEYS.iter().enumerate() {
        let key = &k[..k.len() - 1];
        let Some(x) = now[i] else {
            out.push_str(&format!(" {key} n/a"));
            continue;
        };
        let was = last.and_then(|l| l[i]);
        let grew = was.map_or(0.0, |b| (x as f64 - b as f64) / MIB);
        let sign = if grew < 0.0 { "-" } else { "+" };
        out.push_str(&format!(
            " {key} {:.3} GiB ({sign}{:.1} MiB)",
            gib(Some(x)),
            grew.abs()
        ));
    }
    out
}

/// One boot step's figures: MemAvailable, the process's device and pinned
/// bytes, its driver allocations, RssAnon (`boot_mem.zig:93`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Figures {
    pub avail: Option<u64>,
    pub device: u64,
    pub allocs: u64,
    pub pinned: u64,
    pub anon: Option<u64>,
}

fn gib(v: Option<u64>) -> f64 {
    v.map_or(-1.0, |x| x as f64 / GIB)
}

/// The step's log line; `drop` is MemAvailable at the previous step less now
/// (GiB; null on the first step) (`boot_mem.zig:107  pub fn stepLine`).
#[must_use]
pub fn step_line(name: &str, x: Figures, drop: Option<f64>) -> String {
    format!(
        "boot trace: {name}: MemAvailable {:.2} GiB (drop {:.3}), device {:.2} GiB in {} driver allocations, pinned {:.3} GiB, RssAnon {:.2} GiB",
        gib(x.avail),
        drop.unwrap_or(0.0),
        gib(Some(x.device)),
        x.allocs,
        gib(Some(x.pinned)),
        gib(x.anon),
    )
}

/// Upstream: `boot_mem.zig:145  Trace.plan`'s formatted line.
#[must_use]
pub fn plan_line(roles: [usize; 3], bytes: [u64; 3]) -> String {
    format!(
        "boot trace: buffer plan: persistent {} roles {:.1} MiB, window {} roles {:.1} MiB, layer {} roles {:.1} MiB",
        roles[0],
        bytes[0] as f64 / MIB,
        roles[1],
        bytes[1] as f64 / MIB,
        roles[2],
        bytes[2] as f64 / MIB,
    )
}

/// `TF_DSV41_BOOT_TRACE=1`: a line a boot step, the buffer plan's totals
/// (`boot_mem.zig:118  pub const Trace`). The `/proc` sampling and
/// `malloc_trim` halves are skipped; [`Trace::step`] formats a caller's
/// figures and updates the previous-step state.
#[derive(Clone, Debug, Default)]
pub struct Trace {
    pub on: bool,
    pub last: Option<u64>,
    /// The kernel keys at the last step (null before the first).
    pub kernel: Option<[Option<u64>; KERNEL_KEYS.len()]>,
}

impl Trace {
    /// Upstream: `boot_mem.zig:126  Trace.fromEnv`.
    ///
    /// # Errors
    /// [`Error::Io`] for a malformed switch (mapped from the environment
    /// parser).
    pub fn from_env() -> Result<Trace, Error> {
        let on = tensorfold_core::environment_read::value(
            "TF_DSV41_BOOT_TRACE",
            tensorfold_core::environment_read::raw_text("TF_DSV41_BOOT_TRACE").as_deref(),
            false,
        )
        .map_err(|_| Error::Io)?;
        Ok(Trace {
            on,
            ..Trace::default()
        })
    }

    /// Formats and books one step from the caller's figures and meminfo text
    /// (`boot_mem.zig:131  Trace.step`): returns the step line and kernel
    /// line when tracing is on.
    pub fn step(
        &mut self,
        name: &str,
        x: Figures,
        meminfo: &str,
    ) -> Option<(String, String)> {
        if !self.on {
            return None;
        }
        let drop = match (self.last, x.avail) {
            (Some(last), Some(avail)) => Some(gib(Some(last)) - gib(Some(avail))),
            _ => None,
        };
        let line = step_line(name, x, drop);
        self.last = x.avail;
        let k = kernel_of(meminfo);
        let kline = kernel_line(name, k, self.kernel);
        self.kernel = Some(k);
        Some((line, kline))
    }

    /// Upstream: `boot_mem.zig:145  Trace.plan`: the buffer plan line when on.
    #[must_use]
    pub fn plan(&self, roles: [usize; 3], bytes: [u64; 3]) -> Option<String> {
        self.on.then(|| plan_line(roles, bytes))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Sink {
        got: [Vec<u8>; 2],
        done: bool,
    }

    impl RopeSink for Sink {
        fn table(&mut self, i: usize, bytes: &[u8]) -> Result<(), Error> {
            self.got[i] = bytes.to_vec();
            Ok(())
        }
        fn done(&mut self) -> Result<(), Error> {
            self.done = true;
            Ok(())
        }
    }

    /// Upstream: boot_mem.zig:159 "the rope tables reach the sink byte for
    /// byte and the read is freed". The scratch read is an owned `Vec` that
    /// drops at return; the sink receives exact slices.
    #[test]
    fn rope_tables_reach_sink_byte_for_byte_and_read_is_freed() {
        let rows = 5usize;
        let half = rows * 64 * 4;
        let mut data = vec![0u8; ROPE_HEADER + 2 * half];
        for (i, b) in data.iter_mut().enumerate() {
            *b = (i * 131 + 7) as u8;
        }
        let dir = std::env::temp_dir().join(format!(
            "tf-dsv41-boot-mem-{}-{}",
            std::process::id(),
            std::thread::current().name().unwrap_or("test")
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("rope.bin");
        std::fs::write(&path, &data).unwrap();
        let mut sink = Sink {
            got: [Vec::new(), Vec::new()],
            done: false,
        };
        let want = 4 * 64 * 4;
        upload_rope(path.to_str().unwrap(), want, &mut sink).unwrap();
        assert_eq!(sink.got[0], data[ROPE_HEADER..ROPE_HEADER + want]);
        assert_eq!(
            sink.got[1],
            data[ROPE_HEADER + half..ROPE_HEADER + half + want]
        );
        assert!(sink.done);
        assert_eq!(
            upload_rope(path.to_str().unwrap(), half + 1, &mut sink),
            Err(Error::RopeTooShort)
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Upstream: boot_mem.zig:188 "proc fields in bytes, the step line".
    #[test]
    fn proc_fields_in_bytes_and_the_step_line() {
        let meminfo =
            "MemTotal:       125481616 kB\nMemFree:         5438312 kB\nMemAvailable:    4893208 kB\n";
        assert_eq!(field(meminfo, "MemAvailable:"), Some(4_893_208 * 1024));
        assert_eq!(field(meminfo, "RssAnon:"), None);
        assert_eq!(
            field("Name:\tx\nRssAnon:\t    2548 kB\n", "RssAnon:"),
            Some(2548 * 1024)
        );
        let x = Figures {
            avail: Some(6 << 30),
            device: 3 << 29,
            allocs: 2711,
            pinned: 1 << 28,
            anon: Some(1 << 30),
        };
        assert_eq!(
            step_line("bind", x, Some(0.5)),
            "boot trace: bind: MemAvailable 6.00 GiB (drop 0.500), device 1.50 GiB in 2711 driver allocations, pinned 0.250 GiB, RssAnon 1.00 GiB"
        );
    }

    /// Upstream: boot_mem.zig:198 "the kernel line: each key's GiB and growth
    /// since the last step, n/a where the kernel has no such key".
    #[test]
    fn kernel_line_gi_growth_and_missing_keys() {
        let before = "Slab:            1048576 kB\nSUnreclaim:       524288 kB\nPageTables:       131072 kB\nVmallocUsed:      131072 kB\n";
        let after = "Slab:            1572864 kB\nSUnreclaim:      1048576 kB\nPageTables:       131072 kB\nVmallocUsed:      655360 kB\n";
        let a = kernel_of(before);
        let b = kernel_of(after);
        assert_eq!(b[3], None);
        assert_eq!(
            kernel_line("weights", b, Some(a)),
            "boot trace: weights: kernel Slab 1.500 GiB (+512.0 MiB) SUnreclaim 1.000 GiB (+512.0 MiB) PageTables 0.125 GiB (+0.0 MiB) SecPageTables n/a VmallocUsed 0.625 GiB (+512.0 MiB)"
        );
        assert_eq!(
            kernel_line("start", a, None),
            "boot trace: start: kernel Slab 1.000 GiB (+0.0 MiB) SUnreclaim 0.500 GiB (+0.0 MiB) PageTables 0.125 GiB (+0.0 MiB) SecPageTables n/a VmallocUsed 0.125 GiB (+0.0 MiB)"
        );
    }

    /// Port-added: tracing off formats nothing; on updates the previous step
    /// and kernel state.
    #[test]
    fn port_added_trace_step_books_previous_figures() {
        let mut t = Trace::default();
        let x = Figures {
            avail: Some(4 << 30),
            device: 0,
            allocs: 0,
            pinned: 0,
            anon: Some(0),
        };
        assert_eq!(t.step("boot", x, ""), None);
        t.on = true;
        let (line, _) = t.step("boot", x, "Slab: 1048576 kB\n").unwrap();
        assert!(line.contains("MemAvailable 4.00 GiB (drop 0.000)"));
        let x2 = Figures {
            avail: Some(3 << 30),
            ..x
        };
        let (line2, kline) = t.step("bind", x2, "Slab: 1048576 kB\n").unwrap();
        assert!(line2.contains("(drop 1.000)"));
        assert!(kline.contains("Slab 1.000 GiB (+0.0 MiB)"));
        assert!(t.plan([1, 2, 3], [1 << 20, 2 << 20, 3 << 20]).is_some());
    }
}
