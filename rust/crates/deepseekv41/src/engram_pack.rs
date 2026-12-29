//! The release's FP8 Engram tables as the packed row shards
//! [`crate::engram_rows`] reads, streamed; and a read-back check.
//!
//! Port of `zig/src/families/deepseek_v41/engram_pack.zig` (151 lines) and
//! its test `engram_pack_test.zig` (84 lines).
//!
//! Labelled adaptations:
//! - `verify` reads the packed shard directly (positional reads at the same
//!   header/row offsets, decoded through [`crate::engram_rows::Table`]) in
//!   place of `engram_rows.Rows`, whose NVMe/platform reader is not ported
//!   (excluded by this tranche). The header and row arithmetic are identical.
//! - File I/O uses `std::fs` + positional `read_at`/`write_at` instead of
//!   Zig's `Io`/`Io.Dir`; the packer still writes through a synced `.part`
//!   file and renames it into place.
//! - `samples` uses `tensorfold_core::contract::zig_random::Random`, the
//!   bit-exact restatement of Zig's `std.Random.DefaultPrng`
//!   (xoshiro256++), with the same 64-bit `uintLessThan` multiply-shift.

use std::fs::File;
use std::io;
use std::path::Path;

use tensorfold_core::contract::zig_random::Random;

use crate::engram_rows::{self as er, Header, Table};
use crate::engram_tables::Plan;
use crate::pack::{Pack, Span};

/// Upstream: `engram_pack.zig:10  pub const default_chunk`.
pub const DEFAULT_CHUNK: u64 = 1 << 16;
const WEIGHT_SUFFIX: &str = ".engram.embed.weight";
/// `er.header_bytes` as a const array length.
pub const HEADER_LEN: usize = er::HEADER_BYTES as usize;

/// Why packing or verification is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidChunk,
    NoEngramTableRows,
    Table(crate::engram_tables::Error),
    Pack(crate::pack::Error),
    Rows(er::Error),
    Io,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::InvalidChunk => f.write_str("InvalidChunk"),
            Error::NoEngramTableRows => f.write_str("NoEngramTableRows"),
            Error::Table(e) => e.fmt(f),
            Error::Pack(e) => e.fmt(f),
            Error::Rows(e) => e.fmt(f),
            Error::Io => f.write_str("Io"),
        }
    }
}

impl std::error::Error for Error {}

impl From<io::Error> for Error {
    fn from(_: io::Error) -> Self {
        Error::Io
    }
}

impl From<crate::engram_tables::Error> for Error {
    fn from(e: crate::engram_tables::Error) -> Self {
        Error::Table(e)
    }
}

impl From<crate::pack::Error> for Error {
    fn from(e: crate::pack::Error) -> Self {
        Error::Pack(e)
    }
}

impl From<er::Error> for Error {
    fn from(e: er::Error) -> Self {
        Error::Rows(e)
    }
}

/// The shard's file name for one rank of one world: this packer writes the
/// whole table as rank 0 of 1.
///
/// Upstream: `engram_pack.zig:14  pub fn shardName`.
#[must_use]
pub fn shard_name(layer: u32) -> String {
    format!("engram-l{layer}-r0of1.bin")
}

/// The shard's header block: magic, layer, first row, end row, total rows,
/// row bytes, then zeros to 4096.
///
/// Upstream: `engram_pack.zig:19  pub fn header`.
#[must_use]
pub fn header(layer: u32, rows: u64) -> [u8; HEADER_LEN] {
    let mut b = [0u8; HEADER_LEN];
    let words = [er::MAGIC, u64::from(layer), 0, rows, rows, er::ROW_BYTES];
    for (i, v) in words.into_iter().enumerate() {
        b[8 * i..8 * i + 8].copy_from_slice(&v.to_le_bytes());
    }
    b
}

/// The release's Engram layers, ascending: every
/// `layers.N.engram.embed.weight` the pack holds.
///
/// Upstream: `engram_pack.zig:26  pub fn layersOf`.
#[must_use]
pub fn layers_of(p: &Pack) -> Vec<u32> {
    let mut out = Vec::new();
    for (name, _) in p.names() {
        if !name.starts_with("layers.") || !name.ends_with(WEIGHT_SUFFIX) {
            continue;
        }
        let id = &name["layers.".len()..name.len() - WEIGHT_SUFFIX.len()];
        if let Ok(layer) = id.parse::<u32>() {
            out.push(layer);
        }
    }
    out.sort_unstable();
    out
}

/// The table of `layer`: its E4M3 codes `[rows][256]` and E8M0 scales
/// `[rows][8]`, shapes checked.
///
/// Upstream: `engram_pack.zig:41  pub fn tableOf`.
///
/// # Errors
/// A missing tensor (`MissingTensor`) or an invalid table shape.
pub fn table_of(p: &Pack, layer: u32) -> Result<Plan, Error> {
    let w = p.need(&format!("layers.{layer}{WEIGHT_SUFFIX}"))?;
    if w.rank != 2 || w.shape[0] == 0 {
        return Err(Error::Table(
            crate::engram_tables::Error::InvalidEngramTable,
        ));
    }
    let rows =
        u64::try_from(w.shape[0]).map_err(|_| crate::engram_tables::Error::InvalidEngramTable)?;
    Plan::from_pack(p, layer, rows).map_err(Error::from)
}

/// `uintLessThan(u64, n)` (n non-zero): Lemire's multiply-shift with
/// rejection, matching Zig's `std.Random.uintLessThan`.
fn uint_less_than_u64(rng: &mut Random, less_than: u64) -> u64 {
    assert!(less_than > 0, "less_than must be non-zero");
    let mut m = u128::from(rng.u64()) * u128::from(less_than);
    let mut l = m as u64;
    if l < less_than {
        let mut t = less_than.wrapping_neg();
        if t >= less_than {
            t -= less_than;
            if t >= less_than {
                t %= less_than;
            }
        }
        while l < t {
            m = u128::from(rng.u64()) * u128::from(less_than);
            l = m as u64;
        }
    }
    (m >> 64) as u64
}

/// The manifest's row indices: up to `n` seeded random rows, plus the first
/// and last, ascending.
///
/// Upstream: `engram_pack.zig:49  pub fn samples`.
///
/// # Errors
/// [`Error::NoEngramTableRows`] when `rows == 0`.
pub fn samples(rows: u64, n: u64, seed: u64) -> Result<Vec<u64>, Error> {
    if rows == 0 {
        return Err(Error::NoEngramTableRows);
    }
    let want = n.min(rows);
    let mut out: Vec<u64> = Vec::new();
    let mut rng = Random::new(seed);
    let mut drawn: u64 = 0;
    while drawn < want {
        let x = uint_less_than_u64(&mut rng, rows);
        if !out.contains(&x) {
            drawn += 1;
            out.push(x);
        }
    }
    for x in [0, rows - 1] {
        if !out.contains(&x) {
            out.push(x);
        }
    }
    out.sort_unstable();
    Ok(out)
}

/// Upstream: `engram_pack.zig:63  pub const Progress`.
pub type Progress<'a> = dyn FnMut(u32, u64, u64) + 'a;

/// Writes layer's table to `<dir>/engram-l<layer>-r0of1.bin` through a
/// synced `.part` file, `chunk` rows at a time.
///
/// Upstream: `engram_pack.zig:71  pub fn pack`.
///
/// # Errors
/// [`Error::InvalidChunk`] for a zero chunk, a table/pack refusal, or I/O.
pub fn pack(
    p: &Pack,
    dir: &Path,
    layer: u32,
    chunk: u64,
    mut progress: Option<&mut Progress<'_>>,
) -> Result<u64, Error> {
    if chunk == 0 {
        return Err(Error::InvalidChunk);
    }
    let t = table_of(p, layer)?;
    let name = shard_name(layer);
    let part = format!("{name}.part");
    let part_path = dir.join(&part);
    let final_path = dir.join(&name);
    let res = (|| -> Result<u64, Error> {
        let file = File::create(&part_path)?;
        let head = header(layer, t.rows);
        write_all_at(&file, &head, 0)?;
        let n = usize::try_from(chunk.min(t.rows)).map_err(|_| Error::InvalidChunk)?;
        let mut codes = vec![0u8; n * er::VALUES];
        let mut scales = vec![0u8; n * 8];
        let mut out = vec![0u8; n * er::ROW_BYTES as usize];
        let mut row: u64 = 0;
        while row < t.rows {
            let k = n.min((t.rows - row) as usize);
            p.read(
                t.weight,
                Span {
                    offset: row * er::VALUES as u64,
                    len: (k * er::VALUES) as u64,
                    ..Span::default()
                },
                &mut codes[..k * er::VALUES],
            )?;
            p.read(
                t.scale,
                Span {
                    offset: row * 8,
                    len: (k * 8) as u64,
                    ..Span::default()
                },
                &mut scales[..k * 8],
            )?;
            for i in 0..k {
                out[i * er::ROW_BYTES as usize..][..er::VALUES]
                    .copy_from_slice(&codes[i * er::VALUES..][..er::VALUES]);
                out[i * er::ROW_BYTES as usize + er::VALUES..][..8]
                    .copy_from_slice(&scales[i * 8..][..8]);
            }
            write_all_at(
                &file,
                &out[..k * er::ROW_BYTES as usize],
                er::HEADER_BYTES + row * er::ROW_BYTES,
            )?;
            row += k as u64;
            if let Some(f) = progress.as_deref_mut() {
                f(layer, row, t.rows);
            }
        }
        file.sync_all()?;
        drop(file);
        std::fs::rename(&part_path, &final_path)?;
        Ok(t.rows)
    })();
    if res.is_err() {
        let _ = std::fs::remove_file(&part_path);
    }
    res
}

/// Upstream: `engram_pack.zig:105  pub const Verified`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Verified {
    pub rows: u64,
    pub bad: u64,
}

/// Reads rows through the packed shards and compares them with the release
/// bytes decoded by [`Table`].
///
/// Upstream: `engram_pack.zig:116  pub fn verify`. Adaptation: uses direct
/// positional shard reads + [`Table`] in place of the unported platform
/// `engram_rows::Rows` reader.
///
/// # Errors
/// A table/pack/header refusal or I/O.
pub fn verify(
    p: &Pack,
    dir_path: &Path,
    layers: &[u32],
    n: u64,
    seed: u64,
) -> Result<Verified, Error> {
    let mut rng = Random::new(seed);
    let mut v = Verified::default();
    const BATCH: usize = 64;
    let mut idx = [0u64; BATCH];
    let mut got = [0u16; BATCH * er::VALUES];
    for layer in layers {
        let t = table_of(p, *layer)?;
        let shard_path = dir_path.join(shard_name(*layer));
        let file = File::open(&shard_path)?;
        let size = file.metadata()?.len();
        let mut hb = [0u8; 48];
        read_exact_at(&file, &mut hb, 0)?;
        let h = Header::parse(&hb, size)?;
        if h.layer != u64::from(*layer) {
            return Err(Error::Rows(er::Error::BadEngramShard));
        }
        let every = n >= t.rows;
        let want = if every { t.rows } else { t.rows.min(n + 2) };
        let mut done: u64 = 0;
        while done < want {
            let k = BATCH.min((want - done) as usize);
            for (i, x) in idx[..k].iter_mut().enumerate() {
                let at = done + i as u64;
                *x = if every {
                    at
                } else if at == 0 {
                    0
                } else if at == 1 {
                    t.rows - 1
                } else {
                    uint_less_than_u64(&mut rng, t.rows)
                };
            }
            for (i, &x) in idx[..k].iter().enumerate() {
                if x < h.lo || x >= h.hi {
                    return Err(Error::Rows(er::Error::EngramRowOutsideShard));
                }
                let offset = er::HEADER_BYTES
                    .checked_add((x - h.lo).checked_mul(er::ROW_BYTES).ok_or(Error::Io)?)
                    .ok_or(Error::Io)?;
                let mut row = [0u8; er::ROW_BYTES as usize];
                read_exact_at(&file, &mut row, offset)?;
                let mut out = [0u16; er::VALUES];
                Table::new(&row[..er::VALUES], &row[er::VALUES..], 1).row(0, &mut out)?;
                got[i * er::VALUES..][..er::VALUES].copy_from_slice(&out);
            }
            for (i, &x) in idx[..k].iter().enumerate() {
                let mut codes = [0u8; er::VALUES];
                let mut sc = [0u8; 8];
                let r = x;
                p.read(
                    t.weight,
                    Span {
                        offset: r * er::VALUES as u64,
                        len: er::VALUES as u64,
                        ..Span::default()
                    },
                    &mut codes,
                )?;
                p.read(
                    t.scale,
                    Span {
                        offset: r * 8,
                        len: 8,
                        ..Span::default()
                    },
                    &mut sc,
                )?;
                let mut exp = [0u16; er::VALUES];
                Table::new(&codes, &sc, 1).row(0, &mut exp)?;
                v.rows += 1;
                if exp != got[i * er::VALUES..][..er::VALUES] {
                    v.bad += 1;
                }
            }
            done += k as u64;
        }
    }
    Ok(v)
}

fn read_exact_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> io::Result<()> {
    use std::os::unix::fs::FileExt;
    while !buf.is_empty() {
        let n = file.read_at(buf, offset)?;
        if n == 0 {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "short read"));
        }
        let (_, rest) = buf.split_at_mut(n);
        buf = rest;
        offset += n as u64;
    }
    Ok(())
}

fn write_all_at(file: &File, mut buf: &[u8], mut offset: u64) -> io::Result<()> {
    use std::os::unix::fs::FileExt;
    while !buf.is_empty() {
        let n = file.write_at(buf, offset)?;
        if n == 0 {
            return Err(io::Error::new(io::ErrorKind::WriteZero, "short write"));
        }
        let (_, rest) = buf.split_at(n);
        buf = rest;
        offset += n as u64;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pack::{Spec, image};
    use std::fs::OpenOptions;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    const ROWS: usize = 300;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> TempDir {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let dir = std::env::temp_dir().join(format!(
                "tf-dsv41-engram-pack-{tag}-{}-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_nanos())
                    .unwrap_or(0),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir_all(&dir).unwrap();
            TempDir(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// A release-style shard holding layer `layer`'s table with random codes
    /// and scales (and a bf16 tensor before it).
    fn release(dir: &Path, layer: u32, seed: u64) {
        let nn = format!("norm{layer}.weight");
        let wn = format!("layers.{layer}.engram.embed.weight");
        let sn = format!("layers.{layer}.engram.embed.scale");
        let specs = [
            Spec {
                name: &nn,
                dtype: "BF16",
                shape: &[3],
                fill: 0,
            },
            Spec {
                name: &wn,
                dtype: "F8_E4M3",
                shape: &[ROWS, 256],
                fill: 0,
            },
            Spec {
                name: &sn,
                dtype: "F8_E8M0",
                shape: &[ROWS, 8],
                fill: 0,
            },
        ];
        let mut img = image(&specs).unwrap();
        let head = u64::from_le_bytes(img[..8].try_into().unwrap()) as usize;
        let at = 8 + head + 6;
        let mut prng = Random::new(seed);
        for b in &mut img[at..] {
            *b = prng.u8();
        }
        std::fs::write(dir.join(format!("model-{layer}.safetensors")), &img).unwrap();
    }

    /// Mirrors `engram_pack_test.zig:29  test "engram pack: the shard is the
    /// header then each row's 256 codes and 8 scales, however the rows are
    /// chunked"`.
    #[test]
    fn engram_pack_the_shard_is_the_header_then_each_rows_256_codes_and_8_scales_however_the_rows_are_chunked()
     {
        let src = TempDir::new("src");
        let out = TempDir::new("out");
        release(src.path(), 1, 7);
        release(src.path(), 14, 8);
        let p = Pack::open(src.path()).unwrap();
        let layers = layers_of(&p);
        assert_eq!(layers, [1, 14]);
        // 300 rows in chunks of 77 (a short last chunk) and in one chunk
        assert_eq!(pack(&p, out.path(), 1, 77, None).unwrap(), ROWS as u64);
        assert_eq!(
            pack(&p, out.path(), 14, 1 << 20, None).unwrap(),
            ROWS as u64
        );
        for l in &layers {
            let bytes = std::fs::read(out.path().join(shard_name(*l))).unwrap();
            let h = Header::parse(bytes[..48].try_into().unwrap(), bytes.len() as u64).unwrap();
            assert_eq!(h.hi, ROWS as u64);
            assert_eq!(h.layer, u64::from(*l));
            assert!(bytes[48..er::HEADER_BYTES as usize].iter().all(|&b| b == 0));
            let tab = table_of(&p, *l).unwrap();
            let mut w = vec![0u8; ROWS * 256];
            let mut s = vec![0u8; ROWS * 8];
            p.read(
                tab.weight,
                Span {
                    offset: 0,
                    len: w.len() as u64,
                    ..Span::default()
                },
                &mut w,
            )
            .unwrap();
            p.read(
                tab.scale,
                Span {
                    offset: 0,
                    len: s.len() as u64,
                    ..Span::default()
                },
                &mut s,
            )
            .unwrap();
            for r in 0..ROWS {
                let base = er::HEADER_BYTES as usize + r * er::ROW_BYTES as usize;
                let rec = &bytes[base..base + er::ROW_BYTES as usize];
                assert_eq!(&w[r * 256..][..256], &rec[0..256]);
                assert_eq!(&s[r * 8..][..8], &rec[256..264]);
            }
        }
        assert!(std::fs::metadata(out.path().join("engram-l1-r0of1.bin.part")).is_err());
        let good = verify(&p, out.path(), &layers, 64, 3).unwrap();
        assert_eq!(good.bad, 0);
        assert_eq!(good.rows, 2 * 66);
        // every row of a table with one byte flipped in row 123's scales:
        // exactly that row differs
        let path = out.path().join("engram-l14-r0of1.bin");
        let f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        let at = er::HEADER_BYTES as usize + 123 * er::ROW_BYTES as usize + 260;
        let mut b = [0u8; 1];
        read_exact_at(&f, &mut b, at as u64).unwrap();
        b[0] = b[0].wrapping_add(1);
        write_all_at(&f, &b, at as u64).unwrap();
        drop(f);
        let bad = verify(&p, out.path(), &layers, ROWS as u64, 3).unwrap();
        assert_eq!(bad.rows, 2 * ROWS as u64);
        assert_eq!(bad.bad, 1);
    }

    /// Port-added: the header words, the layer-name filter, sample bounds and
    /// the packer's zero-chunk refusal.
    #[test]
    fn port_added_header_layers_samples_and_chunk_refusals() {
        let h = header(14, 300);
        let words: Vec<u64> = (0..6)
            .map(|i| u64::from_le_bytes(h[8 * i..8 * i + 8].try_into().unwrap()))
            .collect();
        assert_eq!(words, [er::MAGIC, 14, 0, 300, 300, er::ROW_BYTES]);
        assert!(h[48..].iter().all(|&b| b == 0));
        assert_eq!(shard_name(14), "engram-l14-r0of1.bin");

        assert_eq!(samples(0, 8, 1), Err(Error::NoEngramTableRows));
        let s = samples(300, 48, 11).unwrap();
        assert_eq!(s, samples(300, 48, 11).unwrap());
        assert!(s.windows(2).all(|w| w[0] < w[1]));
        assert!(s.contains(&0) && s.contains(&299));
        assert!(s.len() >= 49 && s.len() <= 50);
        assert_eq!(samples(1, 4, 1).unwrap(), [0]);
        assert_eq!(samples(5, 0, 1).unwrap(), [0, 4]);

        let src = TempDir::new("chunk");
        let out = TempDir::new("chunk-out");
        release(src.path(), 1, 7);
        let p = Pack::open(src.path()).unwrap();
        assert_eq!(pack(&p, out.path(), 1, 0, None), Err(Error::InvalidChunk));
        assert!(std::fs::metadata(out.path().join("engram-l1-r0of1.bin.part")).is_err());
        assert_eq!(
            table_of(&p, 2),
            Err(Error::Pack(crate::pack::Error::MissingTensor))
        );
        let mut seen = Vec::new();
        let mut progress = |layer, done, total| seen.push((layer, done, total));
        assert_eq!(
            pack(&p, out.path(), 1, 128, Some(&mut progress)).unwrap(),
            ROWS as u64
        );
        assert_eq!(seen, [(1, 128, 300), (1, 256, 300), (1, 300, 300)]);
    }
}
