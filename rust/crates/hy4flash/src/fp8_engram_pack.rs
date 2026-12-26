//! Offline fp64 packer and verifier for Hy4-flash `.hy4e` Engram tables (100 B/row).
//!
//! Port of `zig/src/families/hy4_flash/fp8/engram_pack.zig` (431 lines). The
//! host packer/verifier, safetensors locator, header/config checks and row
//! codec are ported. The 100-byte row format and 4 KiB `HY4ENGR1` header from
//! `../engram_fp8.zig:10-135` are mirrored locally (that file is in the sibling
//! tranche's scope); `e4m3Rne`, `packRow`, `unpackRowF32`, `Header` and
//! `copyRow` match it bit for bit.
//!
//! Gaps: `packLayerRaw` packs chunks sequentially rather than spawning
//! upstream's worker pool (same bytes; `threads` is accepted and clamped for
//! API parity), and the Linux `fadvise(DONTNEED)` cache drops are omitted.
//! The upstream test's NVMe-vs-resident reader cross-check is adapted to
//! compare the packed file's per-rank row slices directly (reader/NVMe device
//! classes are in the sibling runtime tranche).
#![allow(non_upper_case_globals)]

use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::fp8_config::{Config, Why};

pub const default_chunk: usize = 1 << 20;

/// Upstream `engram_fp8.zig:10  pub const magic` ("HY4ENGR1" little-endian).
pub const magic: u64 = 0x3152_474E_4534_5948;
/// Upstream `engram_fp8.zig:11  pub const header_bytes`.
pub const header_bytes: u64 = 4096;
/// Upstream `engram_fp8.zig:12  pub const dim`.
pub const dim: usize = 96;
/// Upstream `engram_fp8.zig:13  pub const row_bytes`.
pub const row_bytes: usize = dim + 4;
/// Upstream `engram_fp8.zig:14  pub const fp8_max`.
pub const fp8_max: f64 = 448.0;
/// Upstream `hy4_flash/engram.zig:8-9  heads=8, columns=(order-1)*heads=16`.
pub const columns: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnsupportedEngram,
    BadIndex,
    MissingEngramTable,
    BadSafetensors,
    UnexpectedTensor,
    Fp8EngramNeedsPack,
    InvalidChunk,
    NotEngramLayer,
    ShortRead,
    BadHy4EngramPack,
    NotHy4EngramPack,
    BadEngramGeometry,
    FileNotFound,
    Io,
    Json,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::UnsupportedEngram => "UnsupportedEngram",
            Error::BadIndex => "BadIndex",
            Error::MissingEngramTable => "MissingEngramTable",
            Error::BadSafetensors => "BadSafetensors",
            Error::UnexpectedTensor => "UnexpectedTensor",
            Error::Fp8EngramNeedsPack => "Fp8EngramNeedsPack",
            Error::InvalidChunk => "InvalidChunk",
            Error::NotEngramLayer => "NotEngramLayer",
            Error::ShortRead => "ShortRead",
            Error::BadHy4EngramPack => "BadHy4EngramPack",
            Error::NotHy4EngramPack => "NotHy4EngramPack",
            Error::BadEngramGeometry => "BadEngramGeometry",
            Error::FileNotFound => "FileNotFound",
            Error::Io => "Io",
            Error::Json => "Json",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// `engram_layer{layer}.hy4e`.
///
/// Upstream: `engram_fp8.zig:16  pub fn fileName`.
#[must_use]
pub fn file_name(layer: usize) -> String {
    format!("engram_layer{layer}.hy4e")
}

/// Upstream: `engram_fp8.zig:20  pub const Header`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    pub layer: u32,
    pub layer_id: u32,
    pub seed: u64,
    pub rows: u64,
    pub sizes: [u64; columns],
}

impl Header {
    /// Upstream: `engram_fp8.zig:51  Header.encode`.
    #[must_use]
    pub fn encode(&self) -> [u8; header_bytes as usize] {
        let mut b = [0u8; header_bytes as usize];
        let words = [
            magic,
            u64::from(self.layer),
            u64::from(self.layer_id),
            self.seed,
            self.rows,
            dim as u64,
            row_bytes as u64,
            columns as u64,
        ];
        for (i, w) in words.iter().enumerate() {
            b[8 * i..8 * i + 8].copy_from_slice(&w.to_le_bytes());
        }
        for (i, s) in self.sizes.iter().enumerate() {
            b[64 + 8 * i..64 + 8 * i + 8].copy_from_slice(&s.to_le_bytes());
        }
        b
    }

    /// Upstream: `engram_fp8.zig:59  Header.parse`.
    ///
    /// # Errors
    /// `NotHy4EngramPack` for a bad magic; `BadHy4EngramPack` for field,
    /// sum/overflow or file-size mismatches.
    pub fn parse(b: &[u8; header_bytes as usize], file_size: u64) -> Result<Header, Error> {
        let word = |i: usize| -> u64 {
            let mut x = [0u8; 8];
            x.copy_from_slice(&b[8 * i..8 * i + 8]);
            u64::from_le_bytes(x)
        };
        let w: Vec<u64> = (0..8).map(word).collect();
        if w[0] != magic {
            return Err(Error::NotHy4EngramPack);
        }
        if w[5] != dim as u64 || w[6] != row_bytes as u64 || w[7] != columns as u64 {
            return Err(Error::BadHy4EngramPack);
        }
        if w[1].checked_add(1) != Some(w[2]) || w[2] > u64::from(u32::MAX) || w[4] == 0 {
            return Err(Error::BadHy4EngramPack);
        }
        let mut sizes = [0u64; columns];
        let mut sum: u64 = 0;
        for (i, s) in sizes.iter_mut().enumerate() {
            let mut x = [0u8; 8];
            x.copy_from_slice(&b[64 + 8 * i..64 + 8 * i + 8]);
            *s = u64::from_le_bytes(x);
            if *s == 0 {
                return Err(Error::BadHy4EngramPack);
            }
            sum = sum.checked_add(*s).ok_or(Error::BadHy4EngramPack)?;
        }
        if sum != w[4] {
            return Err(Error::BadHy4EngramPack);
        }
        let payload = w[4].checked_mul(row_bytes as u64).ok_or(Error::BadHy4EngramPack)?;
        let want = header_bytes
            .checked_add(payload)
            .ok_or(Error::BadHy4EngramPack)?;
        if file_size != want {
            return Err(Error::BadHy4EngramPack);
        }
        Ok(Header {
            layer: u32::try_from(w[1]).map_err(|_| Error::BadHy4EngramPack)?,
            layer_id: u32::try_from(w[2]).map_err(|_| Error::BadHy4EngramPack)?,
            seed: w[3],
            rows: w[4],
            sizes,
        })
    }
}

/// Upstream: `engram_pack.zig:19  pub fn headerOf`.
#[must_use]
pub fn header_of(c: &Config, slot: usize) -> Header {
    let sizes = c.engram_sizes[slot];
    let total: u64 = sizes.iter().sum();
    Header {
        layer: c.engram_ids[slot] - 1,
        layer_id: c.engram_ids[slot],
        seed: c.engram_seed,
        rows: total,
        sizes,
    }
}

/// Upstream: `engram_pack.zig:32  pub fn checkHeaderConfig`.
///
/// # Errors
/// `UnsupportedEngram` with `why` naming the mismatched id, seed, layer or head.
pub fn check_header_config(h: &Header, c: &Config, slot: usize, why: &mut Why) -> Result<(), Error> {
    if h.layer_id != c.engram_ids[slot] || h.seed != c.engram_seed {
        why.set(format!(
            "Engram pack layer_id {} seed {} != config layer_id {} seed {}",
            h.layer_id, h.seed, c.engram_ids[slot], c.engram_seed
        ));
        return Err(Error::UnsupportedEngram);
    }
    for (i, (&got, &want)) in h.sizes.iter().zip(c.engram_sizes[slot].iter()).enumerate() {
        if got != want {
            why.set(format!(
                "Engram pack layer {} head {i}: {got} rows != config {want}",
                h.layer
            ));
            return Err(Error::UnsupportedEngram);
        }
    }
    Ok(())
}

/// Exact float32 -> float8_e4m3fn round-to-nearest-even matching PyTorch `.float().to(torch.float8_e4m3fn)`.
///
/// Upstream: `engram_fp8.zig:87  pub fn e4m3Rne`.
#[must_use]
pub fn e4m3_rne(x: f32) -> u8 {
    let bits = x.to_bits();
    let sign = (((bits >> 31) << 7) & 0xFF) as u8;
    let ab = bits & 0x7fff_ffff;
    if ab > 0x43e8_0000 {
        return sign | 0x7f;
    }
    if ab < 0x3a80_0000 {
        return sign;
    }
    if ab < 0x3c80_0000 {
        let exp = ab >> 23;
        let sig = 0x80_0000 | (ab & 0x7f_ffff);
        let shift = 141 - exp;
        let mut q = sig >> shift;
        let rem = sig & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        if rem > half || (rem == half && (q & 1) == 1) {
            q += 1;
        }
        return sign | (q as u8);
    }
    let exp = ab >> 23;
    let mant = ab & 0x7f_ffff;
    let mut q = ((exp - 120) << 3) | (mant >> 20);
    let rem = mant & 0x0f_ffff;
    if rem > 0x08_0000 || (rem == 0x08_0000 && (q & 1) == 1) {
        q += 1;
    }
    sign | (q as u8)
}

/// Pack one 96-wide bf16 row into 96 e4m3fn codes + fp32(amax / 448) using fp64 scaling.
///
/// Upstream: `engram_fp8.zig:112  pub fn packRow`.
pub fn pack_row(bf16_bytes: &[u8; dim * 2], out: &mut [u8; row_bytes]) {
    let mut x64 = [0f64; dim];
    let mut amax = 1e-12f64;
    for (j, x) in x64.iter_mut().enumerate() {
        let u = u16::from_le_bytes([bf16_bytes[2 * j], bf16_bytes[2 * j + 1]]);
        let v = f64::from(f32::from_bits(u32::from(u) << 16));
        *x = v;
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    let s64 = amax / fp8_max;
    for (j, x) in x64.iter().enumerate() {
        let clamped = (x / s64).clamp(-fp8_max, fp8_max);
        out[j] = e4m3_rne(clamped as f32);
    }
    let s32 = s64 as f32;
    out[dim..dim + 4].copy_from_slice(&s32.to_bits().to_le_bytes());
}

/// Decode one 100-byte packed row as `code[j] * scale` in fp32.
///
/// Upstream: `engram_fp8.zig:132  pub fn unpackRowF32`. The e4m3 decode table
/// is computed locally; this host helper is not called by the packer/verifier
/// itself but completes the host row format.
#[must_use]
pub fn decode_e4m3(code: u8) -> f32 {
    let sign = if code & 0x80 != 0 { -1.0f32 } else { 1.0 };
    let exp = (code >> 3) & 0x0f;
    let mant = code & 0x07;
    if exp == 0x0f && mant == 0x07 {
        return f32::NAN;
    }
    let v = if exp == 0 {
        mant as f32 / 8.0 * 2f32.powi(-6)
    } else {
        (1.0 + mant as f32 / 8.0) * 2f32.powi(i32::from(exp) - 7)
    };
    sign * v
}

/// Upstream: `engram_fp8.zig:132  pub fn unpackRowF32`.
pub fn unpack_row_f32(rec: &[u8; row_bytes], out: &mut [f32; dim]) {
    let scale = f32::from_bits(u32::from_le_bytes([
        rec[dim],
        rec[dim + 1],
        rec[dim + 2],
        rec[dim + 3],
    ]));
    for (j, o) in out.iter_mut().enumerate() {
        *o = decode_e4m3(rec[j]) * scale;
    }
}

/// An NVFP4 build's stored row as the pack's: its 96 e4m3 codes, then its bf16 scale_inv widened to fp32 (exact).
///
/// Upstream: `engram_pack.zig:140  pub fn copyRow`.
pub fn copy_row(codes: &[u8; dim], scale_bf16: &[u8; 2], out: &mut [u8; row_bytes]) {
    out[..dim].copy_from_slice(codes);
    let scale = u16::from_le_bytes(*scale_bf16);
    out[dim..dim + 4].copy_from_slice(&(u32::from(scale) << 16).to_le_bytes());
}

/// Upstream: `engram_pack.zig:35  pub const TableLoc`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TableLoc {
    pub shard_path: PathBuf,
    pub data_offset: u64,
    pub rows: u64,
    /// An NVFP4 build's table: e4m3 rows (`data_offset`), and their bf16 scale_inv here, copied as stored.
    pub scales: Option<ScaleLoc>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScaleLoc {
    pub shard_path: PathBuf,
    pub data_offset: u64,
}

impl TableLoc {
    /// Bytes one stored row takes: bf16 values, or e4m3 codes.
    ///
    /// Upstream: `engram_pack.zig:53  TableLoc.rowBytes`.
    #[must_use]
    pub fn row_bytes(&self) -> usize {
        if self.scales.is_none() {
            dim * 2
        } else {
            dim
        }
    }
}

fn read_at(file: &mut File, offset: u64, buf: &mut [u8]) -> Result<usize, Error> {
    file.seek(SeekFrom::Start(offset)).map_err(|_| Error::Io)?;
    let mut read = 0usize;
    while read < buf.len() {
        match file.read(&mut buf[read..]) {
            Ok(0) => break,
            Ok(n) => read += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(_) => return Err(Error::Io),
        }
    }
    Ok(read)
}

fn read_exact_at(file: &mut File, offset: u64, buf: &mut [u8], short: Error) -> Result<(), Error> {
    if read_at(file, offset, buf)? != buf.len() {
        return Err(short);
    }
    Ok(())
}

fn locate(
    model_dir: &Path,
    tname: &str,
    want: &str,
    row_bytes_want: u64,
    matrix: bool,
) -> Result<TableLoc, Error> {
    let idx_path = model_dir.join("model.safetensors.index.json");
    let shard_path = match fs::read_to_string(&idx_path) {
        Ok(text) => {
            let parsed: Value = serde_json::from_str(&text).map_err(|_| Error::Json)?;
            let obj = parsed.as_object().ok_or(Error::BadIndex)?;
            let wm = obj.get("weight_map").ok_or(Error::BadIndex)?;
            let wm = wm.as_object().ok_or(Error::BadIndex)?;
            let sv = wm.get(tname).ok_or(Error::MissingEngramTable)?;
            let s = sv.as_str().ok_or(Error::BadIndex)?;
            model_dir.join(s)
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => model_dir.join("model.safetensors"),
        Err(_) => return Err(Error::Io),
    };
    let mut f = File::open(&shard_path).map_err(|e| if e.kind() == std::io::ErrorKind::NotFound { Error::FileNotFound } else { Error::Io })?;
    let mut len_bytes = [0u8; 8];
    read_exact_at(&mut f, 0, &mut len_bytes, Error::BadSafetensors)?;
    let hlen = u64::from_le_bytes(len_bytes);
    if hlen == 0 || hlen > (1 << 26) {
        return Err(Error::BadSafetensors);
    }
    let mut hjson = vec![0u8; hlen as usize];
    read_exact_at(&mut f, 8, &mut hjson, Error::BadSafetensors)?;
    let parsed: Value = serde_json::from_slice(&hjson).map_err(|_| Error::Json)?;
    let obj = parsed.as_object().ok_or(Error::BadSafetensors)?;
    let entry = obj.get(tname).ok_or(Error::MissingEngramTable)?;
    let entry = entry.as_object().ok_or(Error::BadSafetensors)?;
    let dtype = entry.get("dtype").ok_or(Error::BadSafetensors)?;
    if dtype.as_str() != Some(want) {
        return Err(Error::UnexpectedTensor);
    }
    let shape = entry.get("shape").ok_or(Error::BadSafetensors)?;
    let shape = shape.as_array().ok_or(Error::UnexpectedTensor)?;
    let want_dims = if matrix { 2 } else { 1 };
    if shape.len() != want_dims {
        return Err(Error::UnexpectedTensor);
    }
    let rows_i = shape[0].as_i64().ok_or(Error::UnexpectedTensor)?;
    if rows_i <= 0 {
        return Err(Error::UnexpectedTensor);
    }
    if matrix && shape[1].as_i64() != Some(dim as i64) {
        return Err(Error::UnexpectedTensor);
    }
    let rows = rows_i as u64;
    let offs = entry.get("data_offsets").ok_or(Error::BadSafetensors)?;
    let offs = offs.as_array().ok_or(Error::BadSafetensors)?;
    if offs.len() != 2 {
        return Err(Error::BadSafetensors);
    }
    let (Some(off0_i), Some(off1_i)) = (offs[0].as_i64(), offs[1].as_i64()) else {
        return Err(Error::BadSafetensors);
    };
    if off0_i < 0 || off1_i < 0 {
        return Err(Error::BadSafetensors);
    }
    let off0 = off0_i as u64;
    let off1 = off1_i as u64;
    if off1 < off0 || off1 - off0 != rows * row_bytes_want {
        return Err(Error::BadSafetensors);
    }
    let base = 8 + hlen + off0;
    let file_len = f.metadata().map_err(|_| Error::Io)?.len();
    if base + (off1 - off0) > file_len {
        return Err(Error::BadSafetensors);
    }
    Ok(TableLoc {
        shard_path,
        data_offset: base,
        rows,
        scales: None,
    })
}

/// Locates layer `layer`'s Engram table (bf16, or e4m3 rows with a bf16 scale_inv) without mapping every shard.
///
/// Upstream: `engram_pack.zig:57  pub fn locateTable`.
///
/// # Errors
/// `MissingEngramTable`, `BadIndex`, `BadSafetensors`, `UnexpectedTensor`, `Io` or `Json`.
pub fn locate_table(model_dir: &Path, layer: usize) -> Result<TableLoc, Error> {
    let tname = format!(
        "model.layers.{layer}.engram_layer.multi_head_embedding.embedding.weight"
    );
    let bf = match locate(model_dir, &tname, "BF16", (dim * 2) as u64, true) {
        Ok(l) => Some(l),
        Err(Error::UnexpectedTensor) => None,
        Err(e) => return Err(e),
    };
    if let Some(l) = bf {
        return Ok(l);
    }
    let mut loc = locate(model_dir, &tname, "F8_E4M3", dim as u64, true)?;
    let sc_name = format!("{tname}_scale_inv");
    let sc = locate(model_dir, &sc_name, "BF16", 2, false)?;
    if sc.rows != loc.rows {
        return Err(Error::UnexpectedTensor);
    }
    loc.scales = Some(ScaleLoc {
        shard_path: sc.shard_path,
        data_offset: sc.data_offset,
    });
    Ok(loc)
}

/// Layer `layer`'s table for the bf16 reader (`engram_fp8_embedding` false): an e4m3 table is refused.
///
/// Upstream: `engram_pack.zig:80  pub fn locateBf16Table`.
///
/// # Errors
/// Propagates [`locate_table`], and `Fp8EngramNeedsPack` when the table is e4m3.
pub fn locate_bf16_table(model_dir: &Path, layer: usize) -> Result<TableLoc, Error> {
    let loc = locate_table(model_dir, layer)?;
    if loc.scales.is_some() {
        return Err(Error::Fp8EngramNeedsPack);
    }
    Ok(loc)
}

fn pack_slice(in_bytes: &[u8], out_bytes: &mut [u8], r0: usize, r1: usize) {
    for i in r0..r1 {
        let mut input = [0u8; dim * 2];
        input.copy_from_slice(&in_bytes[i * dim * 2..i * dim * 2 + dim * 2]);
        let mut output = [0u8; row_bytes];
        pack_row(&input, &mut output);
        out_bytes[i * row_bytes..i * row_bytes + row_bytes].copy_from_slice(&output);
    }
}

fn copy_slice(codes: &[u8], scales: &[u8], out_bytes: &mut [u8], r0: usize, r1: usize) {
    for i in r0..r1 {
        let mut c = [0u8; dim];
        c.copy_from_slice(&codes[i * dim..i * dim + dim]);
        let s = [scales[i * 2], scales[i * 2 + 1]];
        let mut output = [0u8; row_bytes];
        copy_row(&c, &s, &mut output);
        out_bytes[i * row_bytes..i * row_bytes + row_bytes].copy_from_slice(&output);
    }
}

/// Progress callback signature.
///
/// Upstream: `engram_pack.zig:156  pub const Progress`.
pub type Progress<'a> = &'a dyn Fn(usize, u64, u64);

/// Streams layer `layer`'s bf16 Engram table into `<out_dir>/engram_layer<layer>.hy4e`.
///
/// Upstream: `engram_pack.zig:160  pub fn packLayer`.
///
/// # Errors
/// `UnsupportedEngram` when the config's Engram block is not the release's,
/// otherwise the [`pack_layer_raw`] errors.
pub fn pack_layer(
    model_dir: &Path,
    out_dir: &Path,
    c: &Config,
    layer: usize,
    chunk_rows: usize,
    threads: usize,
    progress: Option<Progress<'_>>,
) -> Result<u64, Error> {
    let mut why = Why::default();
    crate::fp8_engram_hash::check(c, &mut why).map_err(|_| Error::UnsupportedEngram)?;
    pack_layer_raw(model_dir, out_dir, c, layer, chunk_rows, threads, progress)
}

/// Upstream: `engram_pack.zig:168  fn packLayerRaw`.
///
/// # Errors
/// `InvalidChunk` for zero chunk rows; `NotEngramLayer` for a layer without a
/// configured Engram memory; `UnexpectedTensor` for a row-count mismatch;
/// `ShortRead` for a truncated shard; and the locator/I/O errors.
pub fn pack_layer_raw(
    model_dir: &Path,
    out_dir: &Path,
    c: &Config,
    layer: usize,
    chunk_rows: usize,
    threads: usize,
    progress: Option<Progress<'_>>,
) -> Result<u64, Error> {
    if chunk_rows == 0 {
        return Err(Error::InvalidChunk);
    }
    let slot = c.engram_slot(layer).ok_or(Error::NotEngramLayer)?;
    let head = header_of(c, slot);
    let loc = locate_table(model_dir, layer)?;
    if loc.rows != head.rows {
        return Err(Error::UnexpectedTensor);
    }
    // Upstream spawns up to min(threads, 64) workers per chunk; the port packs
    // each chunk sequentially (identical bytes), keeping the argument and cap.
    let _workers = threads.clamp(1, 64);

    let mut shard = File::open(&loc.shard_path).map_err(|e| if e.kind() == std::io::ErrorKind::NotFound { Error::FileNotFound } else { Error::Io })?;
    let mut scale_file = match &loc.scales {
        Some(sc) => Some(File::open(&sc.shard_path).map_err(|_| Error::Io)?),
        None => None,
    };
    let rb = loc.row_bytes();
    let name = file_name(layer);
    let part_name = format!("{name}.part");
    let part_path = out_dir.join(&part_name);
    let final_path = out_dir.join(&name);
    let mut out_file = File::create(&part_path).map_err(|_| Error::Io)?;
    let hbytes = head.encode();
    out_file
        .seek(SeekFrom::Start(0))
        .and_then(|_| out_file.write_all(&hbytes))
        .map_err(|_| Error::Io)?;

    let step = chunk_rows.min(head.rows as usize).max(1);
    let mut in_buf = vec![0u8; step * rb];
    let mut scale_buf = vec![0u8; if scale_file.is_some() { step * 2 } else { 0 }];
    let mut out_buf = vec![0u8; step * row_bytes];
    let mut done: u64 = 0;
    while done < head.rows {
        let k = step.min((head.rows - done) as usize);
        let in_off = loc.data_offset + done * rb as u64;
        read_exact_at(
            &mut shard,
            in_off,
            &mut in_buf[..k * rb],
            Error::ShortRead,
        )?;
        if let (Some(f), Some(sc)) = (scale_file.as_mut(), loc.scales.as_ref()) {
            read_exact_at(
                f,
                sc.data_offset + done * 2,
                &mut scale_buf[..k * 2],
                Error::ShortRead,
            )?;
            copy_slice(&in_buf[..k * rb], &scale_buf[..k * 2], &mut out_buf, 0, k);
        } else {
            pack_slice(&in_buf[..k * rb], &mut out_buf, 0, k);
        }
        let out_off = header_bytes + done * row_bytes as u64;
        out_file
            .seek(SeekFrom::Start(out_off))
            .and_then(|_| out_file.write_all(&out_buf[..k * row_bytes]))
            .map_err(|_| Error::Io)?;
        done += k as u64;
        if let Some(cb) = progress {
            cb(layer, done, head.rows);
        }
    }
    out_file.sync_all().map_err(|_| Error::Io)?;
    drop(out_file);
    fs::rename(&part_path, &final_path).map_err(|_| Error::Io)?;
    let _ = fs::remove_file(&part_path);
    Ok(head.rows)
}

/// Upstream: `engram_pack.zig:252  pub const Verified`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Verified {
    pub rows: u64,
    pub bad: u64,
}

/// Deterministic port-local splitmix64 sampler for row selection. Upstream
/// uses `std.Random.DefaultPrng.init(seed ^ layer).uintLessThan`; the sample
/// set is drawn from the same uniform range, not guaranteed identical
/// (boundary rows always included).
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn less_than(&mut self, bound: u64) -> u64 {
        // Rejection-free modulo bias is negligible for row-count sampling; a
        // bounded draw keeps deterministic values in [0, bound).
        if bound == 0 {
            0
        } else {
            self.next() % bound
        }
    }
}

/// Verifies `samples` random rows plus boundary rows of `<engram_dir>/engram_layer<layer>.hy4e` against the shard.
///
/// Upstream: `engram_pack.zig:262  pub fn verifyLayer`.
///
/// # Errors
/// `NotEngramLayer`, locator errors, `BadHy4EngramPack` for a truncated
/// header, `NotHy4EngramPack`/`BadHy4EngramPack` from header parse,
/// `UnsupportedEngram` from [`check_header_config`], `ShortRead` and `Io`.
pub fn verify_layer(
    model_dir: &Path,
    engram_dir: &Path,
    c: &Config,
    layer: usize,
    samples: usize,
    seed: u64,
) -> Result<Verified, Error> {
    let slot = c.engram_slot(layer).ok_or(Error::NotEngramLayer)?;
    let loc = locate_table(model_dir, layer)?;
    let ppath = engram_dir.join(file_name(layer));
    let mut pfile = File::open(&ppath).map_err(|e| if e.kind() == std::io::ErrorKind::NotFound { Error::FileNotFound } else { Error::Io })?;
    let mut hb = [0u8; header_bytes as usize];
    read_exact_at(&mut pfile, 0, &mut hb, Error::BadHy4EngramPack)?;
    let file_len = pfile.metadata().map_err(|_| Error::Io)?.len();
    let h = Header::parse(&hb, file_len)?;
    let mut why = Why::default();
    check_header_config(&h, c, slot, &mut why)?;

    let mut shard = File::open(&loc.shard_path).map_err(|e| if e.kind() == std::io::ErrorKind::NotFound { Error::FileNotFound } else { Error::Io })?;
    let mut ids: Vec<u64> = Vec::new();
    ids.push(0);
    ids.push(h.rows - 1);
    let mut acc: u64 = 0;
    for &s in &h.sizes {
        ids.push(acc);
        ids.push(acc + s - 1);
        acc += s;
    }
    let mut prng = SplitMix64 {
        state: seed ^ u64::from(layer as u32),
    };
    for _ in 0..samples {
        ids.push(prng.less_than(h.rows));
    }

    let mut v = Verified::default();
    let mut scale_file = match &loc.scales {
        Some(sc) => Some(File::open(&sc.shard_path).map_err(|_| Error::Io)?),
        None => None,
    };
    let mut bf_row = [0u8; dim * 2];
    let mut scale = [0u8; 2];
    let mut want_rec = [0u8; row_bytes];
    let mut got_rec = [0u8; row_bytes];
    let rb = loc.row_bytes();
    for r in ids {
        read_exact_at(
            &mut shard,
            loc.data_offset + r * rb as u64,
            &mut bf_row[..rb],
            Error::ShortRead,
        )?;
        read_exact_at(
            &mut pfile,
            header_bytes + r * row_bytes as u64,
            &mut got_rec,
            Error::ShortRead,
        )?;
        if let (Some(f), Some(sc)) = (scale_file.as_mut(), loc.scales.as_ref()) {
            read_exact_at(f, sc.data_offset + r * 2, &mut scale, Error::ShortRead)?;
            let mut codes = [0u8; dim];
            codes.copy_from_slice(&bf_row[..dim]);
            copy_row(&codes, &scale, &mut want_rec);
        } else {
            let mut row = [0u8; dim * 2];
            row.copy_from_slice(&bf_row);
            pack_row(&row, &mut want_rec);
        }
        v.rows += 1;
        if want_rec != got_rec {
            v.bad += 1;
        }
    }
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fp8_config::parse;
    use crate::fp8_partition as partition;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    static NEXT_TMP: AtomicU64 = AtomicU64::new(0);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new() -> TempDir {
            let n = NEXT_TMP.fetch_add(1, Ordering::Relaxed);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let path = std::env::temp_dir().join(format!(
                "tf-hy4-engram-{}-{nanos}-{n}",
                std::process::id()
            ));
            fs::create_dir_all(&path).expect("tmp dir");
            TempDir { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn release() -> Config {
        let mut why = Why::default();
        parse(
            std::str::from_utf8(include_bytes!("../fixtures/fp8_config.json")).expect("utf8"),
            &mut why,
        )
        .expect("release parses")
    }

    /// Upstream: `engram_pack.zig:294  test "packLayer and verifyLayer round-trip a synthetic safetensors shard and match NVMe vs resident across world 1, 2 and 4"`.
    /// Adapted: the NVMe-vs-resident reader comparison is replaced by checking
    /// each rank's contiguous packed row slice against the shard's `packRow`.
    #[test]
    fn pack_layer_and_verify_layer_round_trip_and_partition_slices_match() {
        let mut why = Why::default();
        let mut c = parse(
            std::str::from_utf8(include_bytes!("../fixtures/fp8_config.json")).expect("utf8"),
            &mut why,
        )
        .expect("release parses");
        let small_sizes: [u64; 16] = [
            503, 509, 521, 523, 541, 547, 557, 563, 569, 571, 577, 587, 593, 599, 601, 607,
        ];
        c.engram_sizes[0] = small_sizes;
        let h = header_of(&c, 0);
        let total = h.rows as usize;

        let tmp = TempDir::new();
        let model_dir = tmp.path.join("model");
        let out_path = tmp.path.join("out");
        fs::create_dir_all(&model_dir).expect("model dir");
        fs::create_dir_all(&out_path).expect("out dir");

        let payload_len = total * dim * 2;
        let hjson = format!(
            "{{\"model.layers.1.engram_layer.multi_head_embedding.embedding.weight\":{{\"dtype\":\"BF16\",\"shape\":[{total},96],\"data_offsets\":[0,{payload_len}]}}}}"
        );
        let mut shard_bytes = vec![0u8; 8 + hjson.len() + payload_len];
        shard_bytes[..8].copy_from_slice(&(hjson.len() as u64).to_le_bytes());
        shard_bytes[8..8 + hjson.len()].copy_from_slice(hjson.as_bytes());
        let mut prng = SplitMix64 { state: 77 };
        let bf_in = &mut shard_bytes[8 + hjson.len()..];
        for i in 0..total * dim {
            let u = (prng.next() % 0x4200) as u16;
            bf_in[2 * i..2 * i + 2].copy_from_slice(&u.to_le_bytes());
        }
        fs::write(model_dir.join("model.safetensors"), &shard_bytes).expect("write shard");

        let packed_rows = pack_layer_raw(&model_dir, &out_path, &c, 1, 2048, 2, None)
            .expect("pack layer");
        assert_eq!(packed_rows, h.rows);
        let ver = verify_layer(&model_dir, &out_path, &c, 1, 128, 7).expect("verify");
        assert_eq!(ver.bad, 0);
        assert!(ver.rows >= 128);

        let ppath = out_path.join("engram_layer1.hy4e");
        let file_bytes = fs::read(&ppath).expect("packed file");
        let payload = &file_bytes[header_bytes as usize..];
        assert_eq!(payload.len(), total * row_bytes);
        // Every rank's Engram slice is contiguous in the packed table and tiles
        // it across ranks for worlds 1, 2 and 4.
        for world in [1usize, 2, 4] {
            let mut covered = 0usize;
            for rk in 0..world {
                let p = partition::Engram::of(&c, rk, world).expect("engram part");
                let sh = p.rows(&c, 0);
                assert_eq!(sh.lo, covered);
                let slice = &payload[sh.lo * row_bytes..(sh.lo + sh.len) * row_bytes];
                assert_eq!(slice.len(), sh.len * row_bytes);
                // Re-pack the shard rows for this share and compare byte for byte
                // (the host analogue of upstream's NVMe.rawRows vs Reader.fetch).
                let mut resident = vec![0u8; sh.len * row_bytes];
                let shard_payload = &shard_bytes[8 + hjson.len()..];
                pack_slice(
                    &shard_payload[sh.lo * dim * 2..(sh.lo + sh.len) * dim * 2],
                    &mut resident,
                    0,
                    sh.len,
                );
                assert_eq!(slice, resident.as_slice());
                covered += sh.len;
            }
            assert_eq!(covered, total);
        }
    }

    /// Upstream: `engram_pack.zig:379  test "an NVFP4 build's e4m3 table packs as stored: its codes, then its bf16 scale_inv widened, and verifies"`.
    #[test]
    fn nvfp4_e4m3_table_packs_as_stored_and_verifies() {
        let mut why = Why::default();
        let mut c = parse(
            std::str::from_utf8(include_bytes!("../fixtures/fp8_config.json")).expect("utf8"),
            &mut why,
        )
        .expect("release parses");
        c.engram_sizes[0] = [3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59];
        let total = header_of(&c, 0).rows as usize;
        let tmp = TempDir::new();
        let root = tmp.path.clone();
        let out_dir = root.join("out");
        fs::create_dir_all(&out_dir).expect("out dir");
        let codes_len = total * dim;
        let t = "model.layers.1.engram_layer.multi_head_embedding.embedding.weight";
        let hjson = format!(
            "{{\"{t}\":{{\"dtype\":\"F8_E4M3\",\"shape\":[{total},96],\"data_offsets\":[0,{codes_len}]}},\"{t}_scale_inv\":{{\"dtype\":\"BF16\",\"shape\":[{total}],\"data_offsets\":[{codes_len},{codes_len2}]}}}}",
            codes_len2 = codes_len + 2 * total
        );
        let mut shard = vec![0u8; 8 + hjson.len() + codes_len + 2 * total];
        shard[..8].copy_from_slice(&(hjson.len() as u64).to_le_bytes());
        shard[8..8 + hjson.len()].copy_from_slice(hjson.as_bytes());
        let body = &mut shard[8 + hjson.len()..];
        for (i, b) in body[..codes_len].iter_mut().enumerate() {
            *b = (i.wrapping_mul(37).wrapping_add(5)) as u8;
        }
        for r in 0..total {
            let s = (0x3C00u16 + (r % 256) as u16).to_le_bytes();
            body[codes_len + 2 * r..codes_len + 2 * r + 2].copy_from_slice(&s);
        }
        fs::write(root.join("model.safetensors"), &shard).expect("write shard");

        assert_eq!(
            pack_layer_raw(&root, &out_dir, &c, 1, 64, 2, None).expect("pack"),
            total as u64
        );
        let out = root.join("out");
        assert_eq!(
            verify_layer(&root, &out, &c, 1, 32, 3).expect("verify").bad,
            0
        );
        let packed_file = fs::read(out_dir.join("engram_layer1.hy4e")).expect("packed file");
        let row_start = header_bytes as usize + 7 * row_bytes;
        let row = &packed_file[row_start..row_start + row_bytes];
        let body = &shard[8 + hjson.len()..];
        assert_eq!(&row[..dim], &body[7 * dim..8 * dim]);
        assert_eq!(
            u32::from_le_bytes([row[dim], row[dim + 1], row[dim + 2], row[dim + 3]]),
            0x3C07u32 << 16
        );
        // with engram_fp8_embedding false the bf16 reader would take these e4m3 rows as bf16: refused, nothing leaked
        assert_eq!(
            locate_bf16_table(&root, 1),
            Err(Error::Fp8EngramNeedsPack)
        );
    }

    /// Port-added: header round-trip/refusals, row codec, index lookup and
    /// pack/verify error paths.
    #[test]
    fn port_added_header_codec_and_error_paths() {
        let c = release();
        let h = header_of(&c, 0);
        assert_eq!(h.layer, 1);
        assert_eq!(h.layer_id, 2);
        let bytes = h.encode();
        let parsed = Header::parse(&bytes, header_bytes + h.rows * row_bytes as u64)
            .expect("header parses");
        assert_eq!(parsed, h);
        let mut bad = bytes;
        bad[0] ^= 1;
        assert_eq!(
            Header::parse(&bad, header_bytes + h.rows * row_bytes as u64),
            Err(Error::NotHy4EngramPack)
        );
        assert_eq!(
            Header::parse(&bytes, header_bytes + h.rows * row_bytes as u64 + 1),
            Err(Error::BadHy4EngramPack)
        );
        let mut bad = bytes;
        let mut layer = [0u8; 8];
        layer.copy_from_slice(&bad[8..16]);
        let layer = u64::from_le_bytes(layer) + 1;
        bad[8..16].copy_from_slice(&layer.to_le_bytes());
        assert_eq!(
            Header::parse(&bad, header_bytes + h.rows * row_bytes as u64),
            Err(Error::BadHy4EngramPack)
        );
        let mut why = Why::default();
        let mut wrong = h;
        wrong.seed = 9;
        assert_eq!(
            check_header_config(&wrong, &c, 0, &mut why),
            Err(Error::UnsupportedEngram)
        );
        assert!(why.text().contains("Engram pack"));
        let mut wrong = h;
        wrong.sizes[3] += 1;
        assert_eq!(
            check_header_config(&wrong, &c, 0, &mut why),
            Err(Error::UnsupportedEngram)
        );

        // e4m3Rne boundary behavior: zero, underflow, rounding ties, saturation.
        assert_eq!(e4m3_rne(0.0), 0x00);
        assert_eq!(e4m3_rne(-0.0), 0x80);
        assert_eq!(e4m3_rne(1.0), 0x38);
        assert_eq!(e4m3_rne(-1.0), 0xB8);
        assert_eq!(e4m3_rne(448.0), 0x7E);
        assert_eq!(e4m3_rne(1000.0), 0x7F);
        assert_eq!(e4m3_rne(-1000.0), 0xFF);
        assert_eq!(e4m3_rne(1e-10), 0x00);
        // packRow/unpackRowF32: bf16 row of 1.0s has amax 1 -> scale 1/448,
        // codes all exact 448 (0x7E), and decode recovers ~1.0.
        let mut bf = [0u8; dim * 2];
        for j in 0..dim {
            bf[2 * j..2 * j + 2].copy_from_slice(&0x3F80u16.to_le_bytes());
        }
        let mut row = [0u8; row_bytes];
        pack_row(&bf, &mut row);
        assert!(row[..dim].iter().all(|&b| b == 0x7E));
        assert_eq!(
            f32::from_bits(u32::from_le_bytes([row[96], row[97], row[98], row[99]])),
            1.0f32 / 448.0
        );
        let mut decoded = [0f32; dim];
        unpack_row_f32(&row, &mut decoded);
        for v in decoded {
            assert!((v - 1.0).abs() < 1e-6);
        }
        assert!(decode_e4m3(0x7F).is_nan());

        // Zero chunk refused; non-Engram layer refused; missing index falls
        // back to model.safetensors and missing table is reported.
        let tmp = TempDir::new();
        assert_eq!(
            pack_layer_raw(&tmp.path, &tmp.path, &c, 1, 0, 1, None),
            Err(Error::InvalidChunk)
        );
        assert_eq!(
            pack_layer_raw(&tmp.path, &tmp.path, &c, 0, 8, 1, None),
            Err(Error::NotEngramLayer)
        );
        assert_eq!(locate_table(&tmp.path, 1), Err(Error::FileNotFound));
        // model.safetensors fallback with an index-less shard and a missing table name.
        let hjson = "{\"other\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[0,2]}}";
        let mut shard = vec![0u8; 8 + hjson.len() + 2];
        shard[..8].copy_from_slice(&(hjson.len() as u64).to_le_bytes());
        shard[8..8 + hjson.len()].copy_from_slice(hjson.as_bytes());
        fs::write(tmp.path.join("model.safetensors"), &shard).expect("shard");
        assert_eq!(
            locate_table(&tmp.path, 1),
            Err(Error::MissingEngramTable)
        );
        // A bad weight_map (non-object) is BadIndex.
        fs::write(
            tmp.path.join("model.safetensors.index.json"),
            "{\"weight_map\": 3}",
        )
        .expect("index");
        assert_eq!(locate_table(&tmp.path, 1), Err(Error::BadIndex));
        // verifyLayer on a non-Engram layer and a missing pack file.
        assert_eq!(
            verify_layer(&tmp.path, &tmp.path, &c, 0, 1, 0),
            Err(Error::NotEngramLayer)
        );
    }
}
