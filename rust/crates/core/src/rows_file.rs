//! The rows file formats and the shared file IO the paged stores keep.
//!
//! Port of `zig/src/core/rows_file.zig` (440 lines): the latency history
//! first; the file records and the writer follow.

/// The file's magic: "TFRB".
pub const MAGIC: u32 = 0x4252_4654;
/// The file format's version.
pub const VERSION: u32 = 1;
/// Offsets, lengths and buffers of uncached reads align to this (a Mac's VM
/// page; Linux O_DIRECT needs 4 KiB of it).
pub const ALIGNMENT: usize = 16384;

/// What a file holds: a row block, or a state's tokens.
///
/// Upstream: `rows_file.zig:15  pub const Kind`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Kind {
    #[default]
    Block,
    State,
}

impl Kind {
    /// Its wire value (block 1, state 2).
    pub fn code(self) -> u32 {
        match self {
            Kind::Block => 1,
            Kind::State => 2,
        }
    }

    /// The kind of a wire value (anything else: a block).
    pub fn of(code: u32) -> Kind {
        if code == 2 { Kind::State } else { Kind::Block }
    }
}

/// Every file's last 96 bytes: what it is, its sizes and hashes, its name and
/// (a state) its position.
///
/// Upstream: `rows_file.zig:17  pub const Trailer`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct Trailer {
    pub magic: u32,
    pub version: u32,
    pub kind: u32,
    pub flags: u32,
    pub payload: u64,
    pub payload_hash: u64,
    pub meta: u64,
    pub meta_hash: u64,
    pub name: crate::rows_chain::Name,
    pub at: u32,
    pub block: u32,
    pub reserved: u64,
}

impl Default for Trailer {
    fn default() -> Trailer {
        Trailer {
            magic: MAGIC,
            version: VERSION,
            kind: 0,
            flags: 0,
            payload: 0,
            payload_hash: 0,
            meta: 0,
            meta_hash: 0,
            name: [0; 32],
            at: 0,
            block: 0,
            reserved: 0,
        }
    }
}

const _: () = assert!(std::mem::size_of::<Trailer>() == 96);

/// A file's path: `dir`/`stem``ext` (and `.part` while it is written).
///
/// Upstream: `rows_file.zig:42  pub fn path` (the caller's buffer is the
/// port's owned string).
pub fn path(dir: &str, stem: &str, ext: &str, part: bool) -> String {
    format!("{dir}/{stem}{ext}{}", if part { ".part" } else { "" })
}

/// The bucket edges, in milliseconds.
pub const LATENCY_EDGES: [f64; 12] =
    [1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0, 2500.0, 5000.0];

/// A fixed-bucket latency histogram in milliseconds: the bucket edge a
/// percentile reports.
///
/// Upstream: `rows_file.zig:46  pub const Latency`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Latency {
    /// One more than the edges: the top bucket is past the last edge.
    pub counts: [u64; LATENCY_EDGES.len() + 1],
    pub n: u64,
}

impl Latency {
    /// One observation, in milliseconds.
    ///
    /// Upstream: `rows_file.zig:51  pub fn observe`.
    pub fn observe(&mut self, ms: f64) {
        self.n += 1;
        for (i, edge) in LATENCY_EDGES.iter().enumerate() {
            if ms <= *edge {
                self.counts[i] += 1;
                return;
            }
        }
        self.counts[LATENCY_EDGES.len()] += 1;
    }

    /// The edge of the bucket `p` of the observations fall under (0: none
    /// yet, past the top edge: the top edge).
    ///
    /// Upstream: `rows_file.zig:59  pub fn percentile`.
    pub fn percentile(&self, p: f64) -> f64 {
        if self.n == 0 {
            return 0.0;
        }
        let half = self.n as f64 * p;
        let mut seen: f64 = 0.0;
        for (edge, count) in LATENCY_EDGES.iter().zip(&self.counts) {
            seen += *count as f64;
            if seen >= half {
                return *edge;
            }
        }
        LATENCY_EDGES[LATENCY_EDGES.len() - 1]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The path joins the directory, stem and extension, `.part` while a
    /// file is written.
    #[test]
    fn the_path_joins_the_directory_stem_and_extension() {
        assert_eq!(path("d", "0123", ".st", false), "d/0123.st");
        assert_eq!(path("d", "0123", ".st", true), "d/0123.st.part");
    }

    /// The trailer is the format's 96 bytes with its magic and version.
    #[test]
    fn the_trailer_is_its_ninety_six_bytes() {
        let t = Trailer::default();
        assert_eq!((t.magic, t.version), (MAGIC, VERSION));
        assert_eq!(std::mem::size_of::<Trailer>(), 96);
        assert_eq!((Kind::Block.code(), Kind::State.code()), (1, 2));
        assert_eq!(Kind::of(2), Kind::State);
        assert_eq!(Kind::of(9), Kind::Block);
    }

    /// An observation lands in its edge's bucket, a percentile reports that
    /// edge, and no observations reads zero.
    #[test]
    fn the_latency_history_buckets_and_reports_edges() {
        let mut l = Latency::default();
        assert_eq!(l.percentile(0.5), 0.0);
        for ms in [0.5, 3.0, 7.0, 120.0] {
            l.observe(ms);
        }
        assert_eq!(l.n, 4);
        assert_eq!(l.counts[0], 1); // 0.5
        assert_eq!(l.counts[2], 1); // 3
        assert_eq!(l.counts[3], 1); // 7
        assert_eq!(l.counts[7], 1); // 120
        assert_eq!(l.percentile(0.5), 5.0);
        assert_eq!(l.percentile(0.95), 250.0);
        // past the top edge, the top edge is the answer
        let mut top = Latency::default();
        top.observe(9000.0);
        assert_eq!(top.percentile(1.0), 5000.0);
    }
}
