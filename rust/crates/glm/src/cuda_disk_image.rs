//! A GLM kept state's disk image on one rank: its parts at a position, and
//! where each image byte sits in its lease.
//!
//! Port of `zig/src/families/glm/cuda_disk_image.zig` (335 lines): the
//! image header words, the position-keyed parts and segments, the multi-rank
//! store layout and routing, the unwritten spans and clearing. `Shape::of`
//! reads a device `State` and `Copy` copies through a CUDA driver/pool; both
//! wait for the GLM CUDA state tranche.

/// The most layers the keyless bitset holds (upstream config.max_layers).
pub const MAX_LAYERS: usize = 96;

/// The image's refusals (upstream's error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    DiskWords,
    DiskWorld,
    DiskLayout,
    SnapshotShape,
    NoSnapshotRoom,
    SnapshotSize,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::DiskWords => "DiskWords",
            Error::DiskWorld => "DiskWorld",
            Error::DiskLayout => "DiskLayout",
            Error::SnapshotShape => "SnapshotShape",
            Error::NoSnapshotRoom => "NoSnapshotRoom",
            Error::SnapshotSize => "SnapshotSize",
        })
    }
}

impl std::error::Error for Error {}

/// Which rows each rank's image holds: unsplit, every rank every row (the
/// only layout written so far).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Layout(pub u64);

impl Layout {
    pub const UNSPLIT: Layout = Layout(0);
}

/// The image's first bytes: the format, the position, the head's rows, both
/// ring bases, the KDA copy bits, the layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Words {
    pub at: u64,
    pub mtp_len: u64,
    pub base: u64,
    pub mtp_base: u64,
    pub cur: u64,
    /// the ranks that wrote it
    pub world: u64,
    pub layout: Layout,
    /// the rank holding its latent rows alone (split layouts); unsplit: no_owner
    pub owner: u64,
}

impl Default for Words {
    fn default() -> Self {
        Words {
            at: 0,
            mtp_len: 0,
            base: 0,
            mtp_base: 0,
            cur: 0,
            world: 0,
            layout: Layout::UNSPLIT,
            owner: NO_OWNER,
        }
    }
}

pub const NO_OWNER: u64 = u64::MAX;

impl Words {
    pub const COUNT: usize = 9;
    pub const BYTES: u64 = (Self::COUNT * 8) as u64;
    const FORMAT: u64 = 1;

    pub fn encode(&self) -> [u64; Self::COUNT] {
        [
            Self::FORMAT,
            self.at,
            self.mtp_len,
            self.base,
            self.mtp_base,
            self.cur,
            self.world,
            self.layout.0,
            self.owner,
        ]
    }

    /// Words read back, refused by name unless this format at `at`, written
    /// by `world` ranks in this server's `layout`.
    pub fn decode(
        x: [u64; Self::COUNT],
        at: u32,
        world: u32,
        layout: Layout,
    ) -> Result<Words, Error> {
        if x[0] != Self::FORMAT || x[1] != at as u64 {
            return Err(Error::DiskWords);
        }
        if x[6] != world as u64 {
            return Err(Error::DiskWorld);
        }
        let l = Layout(x[7]);
        if l != layout {
            return Err(Error::DiskLayout);
        }
        if (l == Layout::UNSPLIT && x[8] != NO_OWNER) || (l != Layout::UNSPLIT && x[8] >= world as u64)
        {
            return Err(Error::DiskLayout);
        }
        Ok(Words {
            at: x[1],
            mtp_len: x[2],
            base: x[3],
            mtp_base: x[4],
            cur: x[5],
            world: x[6],
            layout: l,
            owner: x[8],
        })
    }
}

/// A part as the rows store takes it: `bytes` for each `per` tokens from
/// position 0, or the state's own (row 0).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Part {
    pub bytes: u64,
    pub row: u32,
    pub per: u32,
}

impl Part {
    pub fn new(bytes: u64, row: u32, per: u32) -> Part {
        Part { bytes, row, per }
    }
}

pub fn part_row(bytes: u64, row: u32) -> Part {
    Part {
        bytes,
        row,
        per: 1,
    }
}

/// Where an image segment's bytes come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum From {
    Words,
    Lease(u64),
    Zeros,
}

/// `len` image bytes from `img`: the words, `lease` bytes into the state's
/// lease, or zeros the lease does not hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Seg {
    pub img: u64,
    pub len: u64,
    pub from: From,
}

/// What a rank's kept state holds (upstream `Shape`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    /// the sequence's own fields before its caches: KDA conv and states, a window's saved rows
    pub prefix: u64,
    /// its fields after them: the head's position and first-draft row
    pub tail: u64,
    /// DSA layers, whose rows are shared by position
    pub layers: u32,
    /// layers that keep latent rows alone (full GLM-5.3's shared)
    pub keyless: [bool; MAX_LAYERS],
    /// rows a pooled key sums (GLM-5.3-Flash's 4, full GLM-5.3's 1)
    pub pool: u32,
    /// a latent row's bytes
    pub latent: u32,
    /// fp8 latent rows: a 4-byte scale each
    pub scales: bool,
    pub ring_rows: u32,
    pub ring_row: u32,
    pub pk_rows: u32,
    pub pooled_row: u32,
    pub capacity: u32,
    /// the MTP head's caches are kept (drafting)
    pub head: bool,
    /// the prefix's bytes before a verify window's rows (its KDA projections and saves, read by its keep)
    pub window: u64,
    /// the tail's bytes before the first-draft row (written at a prompt pass's end)
    pub draft: u64,
}

impl Default for Shape {
    fn default() -> Self {
        Self::new()
    }
}

impl Shape {
    pub fn new() -> Shape {
        Shape {
            prefix: 0,
            tail: 0,
            layers: 0,
            keyless: [false; MAX_LAYERS],
            pool: 1,
            latent: 0,
            scales: false,
            ring_rows: 0,
            ring_row: 0,
            pk_rows: 0,
            pooled_row: 0,
            capacity: 0,
            head: false,
            window: 0,
            draft: 0,
        }
    }

    /// Rows the image keeps of the head's caches at `at`: a verify window
    /// past it, as the cache charges a state.
    pub fn head_rows(self, at: u32) -> u32 {
        self.capacity.min(at + 32)
    }

    pub fn keyless_count(self) -> usize {
        self.keyless.iter().filter(|&&k| k).count()
    }
}

/// One cache's parts in the lease's order, for `n` rows: latent, scales, the
/// two index rings, the pooled keys.
fn cache(sh: Shape, n: u64, keyed: bool) -> [u64; 5] {
    let k: u64 = u64::from(keyed);
    let ring = n.min(sh.ring_rows as u64) * sh.ring_row as u64;
    [
        n * sh.latent as u64,
        if sh.scales { n * 4 } else { 0 },
        k * ring,
        k * ring,
        k * (n / sh.pool as u64 + 2).min(sh.pk_rows as u64) * sh.pooled_row as u64,
    ]
}

/// Layer `j`'s cache keeps index keys (the MTP head's always does).
fn keeps(sh: Shape, j: usize) -> bool {
    !sh.keyless[j]
}

/// The longest state an image holds: the capacity's whole pools (`parts`
/// takes no other position).
pub fn longest(sh: Shape) -> u32 {
    sh.capacity - sh.capacity % sh.pool
}

/// The image at `at` (a chunk start): the words, the prefix, each DSA
/// layer's rows, the head's caches, the tail.
pub fn parts(sh: Shape, at: u32, out: &mut Vec<Part>) -> Result<(), Error> {
    if at == 0 || at % sh.pool != 0 || at > sh.capacity {
        return Err(Error::SnapshotShape);
    }
    out.push(Part::new(Words::BYTES, 0, 1));
    out.push(Part::new(sh.prefix, 0, 1));
    let pooled: u64 = (at / sh.pool) as u64;
    for j in 0..sh.layers as usize {
        let c = cache(sh, at as u64, keeps(sh, j));
        out.push(Part::new(c[0], sh.latent, 1));
        if sh.scales {
            out.push(Part::new(c[1], 4, 1));
        }
        if !keeps(sh, j) {
            continue;
        }
        out.push(Part::new(c[2], 0, 1));
        out.push(Part::new(c[3], 0, 1));
        // whole pools are rows by position; the pool past them and the spare row stay the state's own
        out.push(Part::new(
            pooled * sh.pooled_row as u64,
            sh.pooled_row,
            sh.pool,
        ));
        out.push(Part::new(c[4] - pooled * sh.pooled_row as u64, 0, 1));
    }
    if sh.head {
        for n in cache(sh, sh.head_rows(at) as u64, true) {
            if n > 0 {
                out.push(Part::new(n, 0, 1));
            }
        }
    }
    out.push(Part::new(sh.tail, 0, 1));
    Ok(())
}

/// The image's segments in order for a state at `at` whose head holds
/// `mtp_len` rows (0 without a head).
pub fn segments(sh: Shape, at: u32, mtp_len: u64, out: &mut Vec<Seg>) -> Result<(), Error> {
    if sh.head && mtp_len > sh.head_rows(at) as u64 {
        return Err(Error::SnapshotShape);
    }
    let mut img: u64 = Words::BYTES;
    let mut lease: u64 = 0;
    out.push(Seg {
        img: 0,
        len: Words::BYTES,
        from: From::Words,
    });
    let f = front(sh, at);
    out.push(Seg {
        img,
        len: f,
        from: From::Lease(0),
    });
    img += f;
    lease += f;
    if sh.head {
        for (full, held) in cache(sh, sh.head_rows(at) as u64, true)
            .into_iter()
            .zip(cache(sh, mtp_len, true))
        {
            if held > 0 {
                out.push(Seg {
                    img,
                    len: held,
                    from: From::Lease(lease),
                });
            }
            if full > held {
                out.push(Seg {
                    img: img + held,
                    len: full - held,
                    from: From::Zeros,
                });
            }
            img += full;
            lease += held;
        }
    }
    if sh.tail > 0 {
        out.push(Seg {
            img,
            len: sh.tail,
            from: From::Lease(lease),
        });
    }
    Ok(())
}

/// The image bytes after the words that sit in the lease as in the image:
/// the prefix and every DSA layer's parts.
pub fn front(sh: Shape, at: u32) -> u64 {
    let mut n: u64 = sh.prefix;
    for j in 0..sh.layers as usize {
        for x in cache(sh, at as u64, keeps(sh, j)) {
            n += x;
        }
    }
    n
}

/// The lease bytes of a state at `at` whose head holds `mtp_len` rows
/// (layout.Plan's length for it).
pub fn lease_bytes(sh: Shape, at: u32, mtp_len: u64) -> u64 {
    let mut n: u64 = sh.prefix + sh.tail;
    for j in 0..sh.layers as usize {
        for x in cache(sh, at as u64, keeps(sh, j)) {
            n += x;
        }
    }
    if sh.head {
        for x in cache(sh, mtp_len, true) {
            n += x;
        }
    }
    n
}

/// Rank 0's image bytes at `at` (its head counted at a verify window past `at`).
pub fn image_bytes(sh: Shape, at: u32) -> u64 {
    let mut n: u64 = Words::BYTES + front(sh, at) + sh.tail;
    if sh.head {
        for x in cache(sh, sh.head_rows(at) as u64, true) {
            n += x;
        }
    }
    n
}

/// `len` bytes at `off` of rank `rank`'s image; `shared`: past rank 0's
/// prefix, the same bytes every rank holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece {
    pub rank: u32,
    pub off: u64,
    pub len: u64,
    pub shared: bool,
}

/// The store's image at `at`: rank 0's, then each other rank's prefix (rank
/// 0's bytes stand for all the rest).
pub fn store_parts(
    sh: Shape,
    prefixes: &[u64],
    at: u32,
    out: &mut Vec<Part>,
) -> Result<(), Error> {
    parts(sh, at, out)?;
    for p in prefixes.iter().skip(1) {
        out.push(Part::new(*p, 0, 1));
    }
    Ok(())
}

/// Store image bytes [off, off + len) split by rank: rank 0's image, then
/// rank r's prefix after its words.
pub fn route(
    sh: Shape,
    prefixes: &[u64],
    at: u32,
    off: u64,
    len: u64,
    out: &mut Vec<Piece>,
) -> Result<(), Error> {
    let own = Words::BYTES + sh.prefix; // rank 0's bytes no other rank holds
    let mut start: u64 = 0; // the section's first store byte
    for (r, p) in prefixes.iter().enumerate() {
        let size = if r == 0 { image_bytes(sh, at) } else { *p };
        let lo = off.max(start);
        let hi = (off + len).min(start + size);
        if lo < hi {
            if r > 0 {
                out.push(Piece {
                    rank: r as u32,
                    off: Words::BYTES + lo - start,
                    len: hi - lo,
                    shared: false,
                });
            } else {
                if lo < own {
                    out.push(Piece {
                        rank: 0,
                        off: lo,
                        len: hi.min(own) - lo,
                        shared: false,
                    });
                }
                if hi > own {
                    let from = lo.max(own);
                    out.push(Piece {
                        rank: 0,
                        off: from,
                        len: hi - from,
                        shared: true,
                    });
                }
            }
        }
        start += size;
    }
    if off + len > start {
        return Err(Error::SnapshotShape);
    }
    Ok(())
}

/// `len` store image bytes at `off`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Span {
    pub off: u64,
    pub len: u64,
}

/// Store image bytes no prompt pass to `at` writes: each rank's window rows,
/// pools past the whole ones, the draft row.
pub fn unwritten(
    sh: Shape,
    prefixes: &[u64],
    windows: &[u64],
    at: u32,
    mtp_len: u64,
    out: &mut Vec<Span>,
) -> Result<(), Error> {
    if windows.len() != prefixes.len() || windows.is_empty() || windows[0] != sh.window {
        return Err(Error::SnapshotShape);
    }
    if sh.head && mtp_len > sh.head_rows(at) as u64 {
        return Err(Error::SnapshotShape);
    }
    let mut img: u64 = Words::BYTES + sh.prefix;
    out.push(Span {
        off: Words::BYTES + sh.window,
        len: sh.prefix - sh.window,
    });
    for j in 0..sh.layers as usize {
        let c = cache(sh, at as u64, keeps(sh, j));
        let whole = (at / sh.pool) as u64 * sh.pooled_row as u64;
        img += c[0] + c[1] + c[2] + c[3];
        if keeps(sh, j) {
            out.push(Span {
                off: img + whole,
                len: c[4] - whole,
            });
        }
        img += c[4];
    }
    if sh.head {
        let full = cache(sh, sh.head_rows(at) as u64, true);
        let held = cache(sh, mtp_len, true)[4];
        let whole = mtp_len / sh.pool as u64 * sh.pooled_row as u64;
        img += full[0] + full[1] + full[2] + full[3];
        out.push(Span {
            off: img + whole,
            len: held - whole,
        }); // past `held`, the image's zeros
        img += full[4];
    }
    out.push(Span {
        off: img + sh.draft,
        len: sh.tail - sh.draft,
    });
    img += sh.tail;
    for (p, w) in prefixes.iter().skip(1).zip(windows.iter().skip(1)) {
        if *w > *p {
            return Err(Error::SnapshotShape);
        }
        out.push(Span {
            off: img + *w,
            len: *p - *w,
        }); // a rank's section is its prefix alone
        img += *p;
    }
    Ok(())
}

/// Zeros `spans` of `bytes`, store image bytes from `from`, where they overlap.
pub fn clear(spans: &[Span], from: u64, bytes: &mut [u8]) {
    for s in spans {
        let lo = s.off.max(from);
        let hi = (s.off + s.len).min(from + bytes.len() as u64);
        if lo < hi {
            bytes[(lo - from) as usize..(hi - from) as usize].fill(0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Upstream: cuda_disk_image_test.zig:347 (the words' round trip)

    #[test]
    fn glm_disk_image_the_words_record_the_world_the_layout_and_the_owner_and_a_read_refuses_another_by_name() {
        let at: u32 = 4096;
        let w = Words {
            at: at as u64,
            mtp_len: 7,
            base: 1,
            mtp_base: 2,
            cur: 0b1,
            world: 3,
            layout: Layout::UNSPLIT,
            owner: NO_OWNER,
        };
        let x = w.encode();
        assert_eq!(Words::BYTES, 72);
        assert_eq!(std::mem::size_of_val(&x), Words::BYTES as usize);
        // an unsplit state: every rank holds every row, so no rank owns it
        assert_eq!(&x[6..], &[3, 0, NO_OWNER]);
        assert_eq!(Words::decode(x, at, 3, Layout::UNSPLIT), Ok(w));
        assert_eq!(
            Words::decode(x, at, 2, Layout::UNSPLIT),
            Err(Error::DiskWorld)
        ); // written by three ranks, read by two
        assert_eq!(
            Words::decode(x, at, 4, Layout::UNSPLIT),
            Err(Error::DiskWorld)
        );
        let split = Layout(1);
        assert_eq!(
            Words::decode(x, at, 3, split),
            Err(Error::DiskLayout)
        ); // this server splits, the image does not
        let mut y = x;
        y[7] = 1; // an image of a split layout read unsplit
        assert_eq!(
            Words::decode(y, at, 3, Layout::UNSPLIT),
            Err(Error::DiskLayout)
        );
        let mut owned = y;
        owned[8] = 2;
        let owned = Words::decode(owned, at, 3, split).unwrap();
        assert_eq!(owned.owner, 2);
        assert_eq!(Words::decode(y, at, 3, split), Err(Error::DiskLayout)); // a split image names an owner rank
        let mut bad_owner = y;
        bad_owner[8] = 3;
        assert_eq!(
            Words::decode(bad_owner, at, 3, split),
            Err(Error::DiskLayout)
        );
        y = x;
        y[8] = 0; // an unsplit image that names an owner
        assert_eq!(
            Words::decode(y, at, 3, Layout::UNSPLIT),
            Err(Error::DiskLayout)
        );
        y = x;
        y[0] = 2; // the format comes first: a format this server does not read is DiskWords, whatever its layout
        assert_eq!(
            Words::decode(y, at, 2, Layout::UNSPLIT),
            Err(Error::DiskWords)
        );
    }

    fn shape(head: bool) -> Shape {
        let mut keyless = [false; MAX_LAYERS];
        keyless[1] = true;
        Shape {
            prefix: 1000,
            tail: 128,
            layers: 2,
            keyless,
            pool: 4,
            latent: 1024,
            scales: true,
            ring_rows: 64,
            ring_row: 512,
            pk_rows: 1538,
            pooled_row: 256,
            capacity: 6144,
            head,
            window: 64,
            draft: 32,
        }
    }

    // Port-added: upstream builds Shape through State; these pin the pure
    // layout functions against a synthetic Shape.

    #[test]
    fn port_added_parts_and_segments_cover_the_image_and_refuse_bad_positions() {
        let sh = shape(true);
        assert_eq!(sh.keyless_count(), 1);
        assert_eq!(longest(sh), 6144);
        assert_eq!(sh.head_rows(2048), 2080);
        assert_eq!(sh.head_rows(6144), 6144);
        let at: u32 = 6144;
        let mut list = Vec::new();
        parts(sh, at, &mut list).unwrap();
        let total: u64 = list.iter().map(|p| p.bytes).sum();
        assert_eq!(total, image_bytes(sh, at));
        let mut rows = 0usize;
        for p in &list {
            if p.row == 0 {
                continue;
            }
            rows += 1;
            assert_eq!(256 % p.per, 0);
            assert_eq!((at / p.per) as u64 * p.row as u64, p.bytes);
        }
        assert_eq!(rows, 5); // each layer's latent rows and scales, layer 0's whole pools

        let mut segs = Vec::new();
        let mtp = sh.head_rows(at) as u64 - 1;
        segments(sh, at, mtp, &mut segs).unwrap();
        let last = segs.last().unwrap();
        assert_eq!(total, last.img + last.len);
        assert!(segs.iter().any(|s| s.from == From::Zeros));
        assert_eq!(
            segments(sh, at, sh.head_rows(at) as u64 + 1, &mut segs),
            Err(Error::SnapshotShape)
        );
        assert!(lease_bytes(sh, at, mtp) < image_bytes(sh, at) - Words::BYTES);
        assert_eq!(
            lease_bytes(sh, at, 0),
            front(sh, at) + sh.tail + 2 * sh.pooled_row as u64
        );

        for bad in [0u32, 2047, 6145] {
            let mut out = Vec::new();
            assert_eq!(parts(sh, bad, &mut out), Err(Error::SnapshotShape));
        }
    }

    #[test]
    fn port_added_store_parts_route_every_byte_once() {
        let sh = shape(true);
        let at: u32 = 4096;
        let prefixes = [sh.prefix, sh.prefix - 100, sh.prefix + 200];
        let mut list = Vec::new();
        store_parts(sh, &prefixes, at, &mut list).unwrap();
        let total: u64 = list.iter().map(|p| p.bytes).sum();
        assert_eq!(
            image_bytes(sh, at) + prefixes[1] + prefixes[2],
            total
        );
        var_route_checks(sh, at, &prefixes, total);
    }

    fn var_route_checks(sh: Shape, at: u32, prefixes: &[u64], total: u64) {
        let mut seen = [0u64; 3];
        let mut shared: u64 = 0;
        let cuts = [
            0u64,
            40,
            Words::BYTES + sh.prefix - 8,
            image_bytes(sh, at) + 100,
            total,
        ];
        for pair in cuts.windows(2) {
            let (lo, hi) = (pair[0], pair[1]);
            let mut pieces = Vec::new();
            route(sh, prefixes, at, lo, hi - lo, &mut pieces).unwrap();
            let mut n: u64 = 0;
            for p in &pieces {
                n += p.len;
                seen[p.rank as usize] += p.len;
                if p.shared {
                    shared += p.len;
                }
                if p.rank > 0 {
                    assert!(p.off >= Words::BYTES);
                    assert!(p.off + p.len <= Words::BYTES + prefixes[p.rank as usize]);
                    assert!(!p.shared);
                }
                if p.shared {
                    assert!(p.rank == 0 && p.off >= Words::BYTES + sh.prefix);
                }
            }
            assert_eq!(hi - lo, n);
        }
        assert_eq!(image_bytes(sh, at), seen[0]);
        assert_eq!(prefixes[1], seen[1]);
        assert_eq!(prefixes[2], seen[2]);
        assert_eq!(
            image_bytes(sh, at) - Words::BYTES - sh.prefix,
            shared
        );
        let mut pieces = Vec::new();
        assert_eq!(
            route(sh, prefixes, at, total - 4, 8, &mut pieces),
            Err(Error::SnapshotShape)
        );
    }

    #[test]
    fn port_added_unwritten_spans_and_clear_leave_prompt_written_bytes_alone() {
        let sh = shape(true);
        let at: u32 = 2048;
        let mtp: u64 = at as u64 - 1;
        let prefixes = [sh.prefix, sh.prefix, sh.prefix + 50];
        let windows = [sh.window, sh.window, sh.window + 10];
        let mut loose = Vec::new();
        unwritten(sh, &prefixes, &windows, at, mtp, &mut loose).unwrap();
        assert!(!loose.is_empty());
        let mut bad_windows = windows;
        bad_windows[0] = sh.window + 1;
        assert_eq!(
            unwritten(sh, &prefixes, &bad_windows, at, mtp, &mut loose),
            Err(Error::SnapshotShape)
        );
        let mut bad_window_rank = windows;
        bad_window_rank[2] = prefixes[2] + 1;
        assert_eq!(
            unwritten(sh, &prefixes, &bad_window_rank, at, mtp, &mut loose),
            Err(Error::SnapshotShape)
        );
        let store = image_bytes(sh, at) + prefixes[1] + prefixes[2];
        let mut bytes = vec![0xAAu8; store as usize];
        clear(&loose, 0, &mut bytes);
        for span in &loose {
            for i in span.off..span.off + span.len {
                assert_eq!(bytes[i as usize], 0, "span byte {i}");
            }
        }
        // a single byte outside every span stays as written
        let mut outside = None;
        'scan: for i in 0..store {
            if loose.iter().all(|s| i < s.off || i >= s.off + s.len) {
                outside = Some(i);
                break 'scan;
            }
        }
        assert!(outside.is_some_and(|i| bytes[i as usize] == 0xAA));
        // clearing a range from the middle leaves bytes before `from` untouched
        let mut part = [0xAAu8; 16];
        let spans = [Span { off: 4, len: 8 }];
        clear(&spans, 6, &mut part[6..]);
        assert_eq!(&part[..6], &[0xAA; 6]);
        assert_eq!(&part[6..12], &[0; 6]);
        assert_eq!(&part[12..], &[0xAA; 4]);
    }
}
