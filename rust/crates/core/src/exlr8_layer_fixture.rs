//! Sparse synthetic releases: real expert geometry without every unused
//! expert payload allocated.
//!
//! Port of `zig/src/core/exlr8_layer_fixture.zig` (160 lines). The allocator
//! and `std.Io.Dir` arguments are gone: the builder owns its header and chunks,
//! and the directory is a `Path`.

use std::io::{Seek, SeekFrom, Write};
use std::path::Path;

use crate::exlr8_codebooks::{Codebook, Trellis};
use crate::exlr8_metadata::{self as meta, Store};
use crate::xxhash64;

/// The safetensors header size the fixture pads to (exlr8_layer_fixture.zig:42).
const HEADER_BYTES: usize = 65536;

/// The fixture's refusals: upstream's two named errors plus the IO and
/// metadata errors it propagates.
#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    Metadata(meta::Error),
    FixtureHeaderTooLarge,
    FixtureCodebook,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Io(e) => write!(f, "io: {e}"),
            Error::Metadata(e) => write!(f, "metadata: {e}"),
            Error::FixtureHeaderTooLarge => f.write_str("FixtureHeaderTooLarge"),
            Error::FixtureCodebook => f.write_str("FixtureCodebook"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(e) => Some(e),
            Error::Metadata(e) => Some(e),
            Error::FixtureHeaderTooLarge | Error::FixtureCodebook => None,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

impl From<meta::Error> for Error {
    fn from(e: meta::Error) -> Self {
        Error::Metadata(e)
    }
}

/// A safetensors writer over a JSON header accumulated in memory
/// (exlr8_layer_fixture.zig:7 Builder).
pub struct Builder {
    header: String,
    chunks: Vec<(usize, Vec<u8>)>,
    cursor: usize,
    pads: usize,
}

impl Builder {
    /// A builder whose metadata block is `metadata`
    /// (exlr8_layer_fixture.zig:14).
    pub fn init(metadata: &str) -> Builder {
        Builder {
            header: format!("{{\"__metadata__\":{metadata}"),
            chunks: Vec::new(),
            cursor: 0,
            pads: 0,
        }
    }

    /// One header entry, its data span reserved at the cursor; the data
    /// offset (exlr8_layer_fixture.zig:19).
    fn entry(&mut self, name: &str, dtype: &str, shape: &[usize], bytes: usize) -> usize {
        let shape: Vec<String> = shape.iter().map(usize::to_string).collect();
        let quoted = serde_json::to_string(name).expect("a string writes");
        self.header.push_str(&format!(
            ",{quoted}:{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
            shape.join(","),
            self.cursor,
            self.cursor + bytes
        ));
        let start = self.cursor;
        self.cursor += bytes;
        start
    }

    /// A tensor at the next 64 KiB boundary (a `__pad.N` tensor filling the
    /// gap), its data recorded when given; the absolute data offset
    /// (exlr8_layer_fixture.zig:27).
    pub fn add(
        &mut self,
        name: &str,
        dtype: &str,
        shape: &[usize],
        data: Option<&[u8]>,
        len: usize,
    ) -> usize {
        let aligned = self.cursor.next_multiple_of(HEADER_BYTES);
        if aligned > self.cursor {
            let gap = aligned - self.cursor;
            let pad = format!("__pad.{}", self.pads);
            self.pads += 1;
            let _ = self.entry(&pad, "U8", &[gap], gap);
        }
        let start = self.entry(name, dtype, shape, len);
        if let Some(bytes) = data {
            self.chunks.push((start, bytes.to_vec()));
        }
        HEADER_BYTES + start
    }

    /// Write the file: the 65536-byte header (its first word 65528, the rest
    /// spaces) then each chunk at its data offset (`<dir>/<path>`,
    /// exlr8_layer_fixture.zig:39).
    ///
    /// # Errors
    /// [`Error::FixtureHeaderTooLarge`] past the header budget, or the IO
    /// failure.
    pub fn write(mut self, dir: &Path, path: &str) -> Result<(), Error> {
        self.header.push('}');
        if self.header.len() > HEADER_BYTES - 8 {
            return Err(Error::FixtureHeaderTooLarge);
        }
        let mut header = vec![b' '; HEADER_BYTES];
        header[..8].copy_from_slice(&65528u64.to_le_bytes());
        header[8..8 + self.header.len()].copy_from_slice(self.header.as_bytes());
        let mut f = std::fs::File::create(dir.join(path))?;
        f.set_len((HEADER_BYTES + self.cursor) as u64)?;
        f.seek(SeekFrom::Start(0))?;
        f.write_all(&header)?;
        for (at, bytes) in self.chunks {
            f.seek(SeekFrom::Start((HEADER_BYTES + at) as u64))?;
            f.write_all(&bytes)?;
        }
        Ok(())
    }
}

/// One layer's trellis files at the default format
/// (exlr8_layer_fixture.zig:54).
///
/// # Errors
/// The metadata's or the IO refusal.
pub fn layer(
    dir: &Path,
    hidden: usize,
    intermediate: usize,
    experts: usize,
    t: Trellis,
) -> Result<(), Error> {
    layer_books(dir, hidden, intermediate, experts, t, false)
}

/// One layer's trellis files, the codebook a mixed table when `mixed`
/// (exlr8_layer_fixture.zig:57).
///
/// # Errors
/// The metadata's or the IO refusal.
pub fn layer_books(
    dir: &Path,
    hidden: usize,
    intermediate: usize,
    experts: usize,
    t: Trellis,
    mixed: bool,
) -> Result<(), Error> {
    layer_format(dir, hidden, intermediate, experts, t, mixed, 3)
}

/// One layer's trellis files with `projections` (3, or 2 without a gate)
/// (exlr8_layer_fixture.zig:60).
///
/// # Errors
/// [`Error::FixtureCodebook`] for a book the description table lacks, the
/// metadata's, or the IO refusal.
pub fn layer_format(
    dir: &Path,
    hidden: usize,
    intermediate: usize,
    experts: usize,
    t: Trellis,
    mixed: bool,
    projections: usize,
) -> Result<(), Error> {
    std::fs::create_dir_all(dir.join("experts"))?;
    let store = Store::Trellis(t.halves);
    let width = store.name();
    let value = f64::from(t.halves) / 2.0;
    let description = match t.book {
        Codebook::Mcg => "mcg 0xCBAC1FED, E4M3 rounding",
        Codebook::Mul1 => "mul1 0x83DCD12D, E4M3 rounding",
        Codebook::Pmcgx => "pmcgx V2 L20 0xCBAC1FED 0xBCA14C51, E4M3 rounding",
        Codebook::Pmul1xF16 => "pmul1x-f16 V2 L20 0x13755EC1 0xF8D9B559, fp16",
        _ => return Err(Error::FixtureCodebook),
    };
    let (codebook, codebooks) = if mixed {
        (
            "mix",
            "mcg 0xCBAC1FED, E4M3 rounding; pmcgx V2 L20 0xCBAC1FED 0xBCA14C51, E4M3 rounding",
        )
    } else {
        (description, description)
    };
    let wm = format!(
        "{{\"format\":\"exlr8-v2\",\"contents\":\"trellis\",\"codebook\":\"{codebook}\",\"codebooks\":\"{codebooks}\",\"pad_halves\":\"false\"}}"
    );
    let mut weights = Builder::init(&wm);
    let unit_bytes = store.unit_bytes(hidden)?;
    let units = intermediate / 128;
    let total = experts * units * unit_bytes;
    let seed: Vec<u8> = (0..unit_bytes).map(|i| (37 * i + 11) as u8).collect();
    let zeros = vec![0u8; unit_bytes];
    let mut offsets = [0usize; 3];
    for (p, proj) in ["gate", "up", "down"].into_iter().enumerate() {
        if projections == 2 && p == 0 {
            continue;
        }
        let name = format!(
            "trellis.{proj}{}{}",
            if mixed || t.book != Codebook::Mcg {
                "."
            } else {
                ""
            },
            if mixed {
                "mix"
            } else if t.book == Codebook::Mcg {
                ""
            } else {
                t.book.name()
            }
        );
        offsets[p] = weights.add(&name, "U8", &[total], None, total);
        weights
            .chunks
            .push((offsets[p] - HEADER_BYTES, seed.clone()));
    }
    if mixed {
        let ids: Vec<u8> = (0..experts).map(|e| (e % 2) as u8).collect();
        let _ = weights.add("trellis.codebook", "U8", &[experts], Some(&ids), ids.len());
    }
    weights.write(dir, &format!("experts/exlr8-layer-000.{width}.safetensors"))?;

    let im = format!(
        "{{\"format\":\"exlr8-v2\",\"contents\":\"index\",\"widths\":\"{value}\",\"shared_widths\":\"\"}}"
    );
    let mut index = Builder::init(&im);
    let signs = vec![1u8; hidden];
    let _ = index.add("signs.in", "I8", &[hidden], Some(&signs), hidden);
    let _ = index.add("signs.out", "I8", &[hidden], Some(&signs), hidden);
    // fp16 1.0, as upstream's `@memset(chan, 1)` over `[]f16` sets.
    let chan = vec![0x3C00u16; experts * intermediate];
    let chan_bytes: Vec<u8> = chan.iter().flat_map(|v| v.to_le_bytes()).collect();
    let block = vec![0x3C00u16; experts * hidden / 128];
    let block_bytes: Vec<u8> = block.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut pairs = vec![0u8; experts * projections * units * 16];
    let mut sums = vec![0u8; experts * projections * units * 8];
    let mut checks = [0u64; 4];
    for id in 0..2u8 {
        for (which, bytes) in [&zeros, &seed].into_iter().enumerate() {
            let mut h = xxhash64::Hasher::init(0);
            h.update(bytes);
            h.update(&chan_bytes[..128 * 2]);
            h.update(&block_bytes[..(hidden / 128) * 2]);
            if mixed {
                h.update(&[id]);
            }
            checks[2 * usize::from(id) + which] = h.final_();
        }
    }
    for e in 0..experts {
        for p in 0..projections {
            for u in 0..units {
                let at = (e * projections + p) * units + u;
                let off = offsets[if projections == 2 { p + 1 } else { p }]
                    + (e * units + u) * unit_bytes;
                pairs[at * 16..at * 16 + 8].copy_from_slice(&(off as u64).to_le_bytes());
                pairs[at * 16 + 8..at * 16 + 16]
                    .copy_from_slice(&(unit_bytes as u64).to_le_bytes());
                let check =
                    checks[if mixed { 2 * (e % 2) } else { 0 } + usize::from(e == 0 && u == 0)];
                sums[at * 8..at * 8 + 8].copy_from_slice(&check.to_le_bytes());
            }
        }
    }
    let _ = index.add(
        &format!("{width}.index"),
        "I64",
        &[experts, projections, units, 2],
        Some(&pairs),
        pairs.len(),
    );
    let _ = index.add(
        &format!("{width}.checksum"),
        "U64",
        &[experts, projections, units],
        Some(&sums),
        sums.len(),
    );
    for proj in ["gate", "up", "down"] {
        if projections == 2 && proj == "gate" {
            continue;
        }
        let side = if proj == "down" { "suh" } else { "svh" };
        let _ = index.add(
            &format!("{width}.{proj}.{side}"),
            "F16",
            &[experts, intermediate],
            Some(&chan_bytes),
            chan.len() * 2,
        );
        let block_side = if proj == "down" {
            "sv_block"
        } else {
            "su_block"
        };
        let _ = index.add(
            &format!("{width}.{proj}.{block_side}"),
            "F16",
            &[experts, hidden / 128],
            Some(&block_bytes),
            block.len() * 2,
        );
    }
    index.write(dir, "experts/exlr8-layer-000.index.safetensors")
}

/// One layer in a native store (`mxfp4`/`fp8b32`): two experts of one joined
/// unit per projection, the checksum over the unit bytes
/// (exlr8_layer_fixture.zig:132).
///
/// # Errors
/// The metadata's or the IO refusal.
pub fn native(dir: &Path, store: Store) -> Result<(), Error> {
    std::fs::create_dir_all(dir.join("experts"))?;
    let bytes = vec![3u8; store.unit_bytes(128)?];
    let metadata = "{\"format\":\"exlr8-v4\",\"hidden_size\":\"128\",\"moe_intermediate_size\":\"128\",\"n_routed_experts\":\"2\",\"num_hidden_layers\":\"1\",\"first_moe_layer\":\"0\",\"pad_halves\":\"true\"}";
    let mut weights = Builder::init(metadata);
    let name = store.name();
    let mut offsets = [0usize; 3];
    for (p, proj) in ["gate", "up", "down"].into_iter().enumerate() {
        let joined: Vec<u8> = bytes.iter().chain(&bytes).copied().collect();
        offsets[p] = weights.add(
            &format!("{name}.{proj}"),
            "U8",
            &[joined.len()],
            Some(&joined),
            joined.len(),
        );
    }
    weights.write(dir, &format!("experts/exlr8-layer-000.{name}.safetensors"))?;
    let im = format!(
        "{{\"format\":\"exlr8-v4\",\"hidden_size\":\"128\",\"moe_intermediate_size\":\"128\",\"n_routed_experts\":\"2\",\"stores\":\"{name}\"}}"
    );
    let mut index = Builder::init(&im);
    let mut pairs = [0i64; 2 * 3 * 2];
    let sums = [xxhash64::hash(0, &bytes); 2 * 3];
    for e in 0..2 {
        for p in 0..3 {
            pairs[(e * 3 + p) * 2] = (offsets[p] + e * bytes.len()) as i64;
            pairs[(e * 3 + p) * 2 + 1] = bytes.len() as i64;
        }
    }
    let pairs_bytes: Vec<u8> = pairs.iter().flat_map(|v| v.to_le_bytes()).collect();
    let sums_bytes: Vec<u8> = sums.iter().flat_map(|v| v.to_le_bytes()).collect();
    let _ = index.add(
        &format!("{name}.index"),
        "I64",
        &[2, 3, 1, 2],
        Some(&pairs_bytes),
        pairs_bytes.len(),
    );
    let _ = index.add(
        &format!("{name}.checksum"),
        "U64",
        &[2, 3, 1],
        Some(&sums_bytes),
        sums_bytes.len(),
    );
    index.write(dir, "experts/exlr8-layer-000.index.safetensors")
}
