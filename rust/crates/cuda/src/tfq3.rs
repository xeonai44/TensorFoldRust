//! Shared CUDA TFQ3 host surface: dense view slicing, dense scratch planning,
//! format validation and the `TFPN` shard metadata catalogue.
//!
//! Host-only port of the test-bearing pure-host slices of
//! `zig/src/cuda/tfq3.zig` (`DenseWeight.sliceRows` `:34`, `densePlan` `:182`,
//! `TfpnStore.addFile` duplicate/validation `:484`-`:507`, `find`/`findChecked`
//! `:548`-`:556`) over [`crate::tfq3_format`]. Compiled kernel modules,
//! scratch allocations, launches, device buffers and the loader's memory maps
//! stay in the unported CUDA runtime.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use tensorfold_core::tfq3_format as core_format;
use tensorfold_core::tfq3_format::{TABLES_FILE_BYTES, list_shards};

use crate::tfq3_format::{self as fmt, DenseShard};

/// The TFQ3 host errors (upstream's error names across `tfq3.zig` and
/// `tfq3_format.zig`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidTfq3Tables,
    InvalidTfq3Shard,
    Tfq3ChecksumMismatch,
    MisalignedTfq3Tensor,
    Tfq3SharedRange,
    Tfq3LayerMismatch,
    Tfq3Shape,
    Tfq3Bits,
    Tfq3ScratchNotReserved,
    DuplicateTfq3Tensor,
    MissingTfq3Tensor,
}

impl Error {
    /// Upstream's `@errorName`.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::InvalidTfq3Tables => "InvalidTfq3Tables",
            Error::InvalidTfq3Shard => "InvalidTfq3Shard",
            Error::Tfq3ChecksumMismatch => "Tfq3ChecksumMismatch",
            Error::MisalignedTfq3Tensor => "MisalignedTfq3Tensor",
            Error::Tfq3SharedRange => "Tfq3SharedRange",
            Error::Tfq3LayerMismatch => "Tfq3LayerMismatch",
            Error::Tfq3Shape => "Tfq3Shape",
            Error::Tfq3Bits => "Tfq3Bits",
            Error::Tfq3ScratchNotReserved => "Tfq3ScratchNotReserved",
            Error::DuplicateTfq3Tensor => "DuplicateTfq3Tensor",
            Error::MissingTfq3Tensor => "MissingTfq3Tensor",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

impl From<fmt::Error> for Error {
    fn from(e: fmt::Error) -> Self {
        match e {
            fmt::Error::InvalidTfq3Tables => Error::InvalidTfq3Tables,
            fmt::Error::InvalidTfq3Shard => Error::InvalidTfq3Shard,
            fmt::Error::Tfq3ChecksumMismatch => Error::Tfq3ChecksumMismatch,
            fmt::Error::MisalignedTfq3Tensor => Error::MisalignedTfq3Tensor,
            fmt::Error::Tfq3SharedRange => Error::Tfq3SharedRange,
            fmt::Error::Tfq3LayerMismatch => Error::Tfq3LayerMismatch,
        }
    }
}

impl From<fmt::NamedError<'_>> for Error {
    fn from(e: fmt::NamedError<'_>) -> Self {
        Error::from(e.error)
    }
}

/// One dense / non-MoE TFQ3 matrix `[n, k]` (upstream
/// `tfq3.zig:21  pub const DenseWeight`). On the host `words`, `scales` and
/// `tables` are the record's base addresses/offsets; device pointers stay
/// with the unported loader.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DenseWeight {
    pub words: u64,
    pub scales: u64,
    pub tables: u64,
    pub n: u32,
    pub k: u32,
    pub bits: u8,
    pub sr_split: u32,
    pub row_off: u32,
    pub k_sign_off: u32,
    pub bc_lead: u32,
}

impl DenseWeight {
    /// Output rows `[from, from + count)` as a 128-row-aligned view keeping
    /// exact row sign seeds.
    ///
    /// Upstream: `tfq3.zig:34  pub fn sliceRows`.
    ///
    /// # Errors
    /// [`Error::Tfq3Shape`] unless both bounds are 128-aligned, `count` is
    /// non-zero and the span fits within `n`.
    pub fn slice_rows(&self, from: u32, count: u32) -> Result<DenseWeight, Error> {
        if from % 128 != 0
            || count % 128 != 0
            || count == 0
            || u64::from(from) + u64::from(count) > u64::from(self.n)
        {
            return Err(Error::Tfq3Shape);
        }
        let n_bc = u64::from((self.k >> 7) + self.bc_lead);
        let w_off = u64::from(from / 16) * n_bc * u64::from(self.bits) * 2 * 32 * 4;
        let s_off = u64::from(from / 128) * u64::from(self.k >> 7) * 2;
        Ok(DenseWeight {
            words: self.words + w_off,
            scales: self.scales + s_off,
            tables: self.tables,
            n: count,
            k: self.k,
            bits: self.bits,
            sr_split: self.sr_split,
            row_off: self.row_off + from,
            k_sign_off: self.k_sign_off,
            bc_lead: self.bc_lead,
        })
    }
}

/// One routed MoE layer (upstream `tfq3.zig:44  pub const MoeLayer`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MoeLayer {
    pub weights: u64,
    pub scales: u64,
    pub metas: u64,
    pub tables: u64,
    pub tables4_lut: u64,
    pub table4_kind: u32,
    pub has_tfq4: bool,
    pub experts: u32,
    pub dims: u32,
    pub inter: u32,
    pub expert_first: u32,
}

/// Kernel-table index for a TFQ3 bit width.
///
/// Upstream: `tfq3.zig:175  fn bitIndex`.
///
/// # Errors
/// [`Error::Tfq3Bits`] for any width other than 3, 4 or 5.
pub fn bit_index(bits: u8) -> Result<usize, Error> {
    match bits {
        3 => Ok(0),
        4 => Ok(1),
        5 => Ok(2),
        _ => Err(Error::Tfq3Bits),
    }
}

/// A dense weight's split-K choice and chunk cap: independent of decode
/// window and prompt chunk width (upstream `densePlan`'s `{ split, cap }`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DensePlan {
    pub split: bool,
    pub cap: usize,
}

/// A weight's reduction order is independent of decode window and prompt
/// chunk width.
///
/// Upstream: `tfq3.zig:182  pub fn densePlan`. The device `Kernels` record
/// is replaced by the three host-visible quantities it reads: whether `yr`
/// is reserved, its element count and `xrot`'s element count.
///
/// # Errors
/// [`Error::Tfq3ScratchNotReserved`] when the derived cap is zero (or a
/// zero-sized weight cannot divide the scratch counts).
pub fn dense_plan(
    w: DenseWeight,
    yr_present: bool,
    yr_elems: usize,
    xrot_elems: usize,
) -> Result<DensePlan, Error> {
    if w.n == 0 || w.k == 0 {
        return Err(Error::Tfq3ScratchNotReserved);
    }
    let n_bc = w.k >> 7;
    let split = yr_present && w.n <= 34816 && n_bc >= 8 && n_bc % 8 == 0;
    let yr_rows = if yr_present {
        yr_elems / (w.n as usize * 8)
    } else {
        0
    };
    let cap = if split { yr_rows.min(64) } else { 512 }.min(xrot_elems / w.k as usize);
    if cap == 0 {
        return Err(Error::Tfq3ScratchNotReserved);
    }
    Ok(DensePlan { split, cap })
}

/// Host metadata catalogue of `TFPN` dense shards, with O(1)-style lookup by
/// canonical tensor name. This is the host half of upstream's `TfpnStore`
/// (`tfq3.zig:432`); device buffers and their ownership stay unported.
#[derive(Clone, Debug, Default)]
pub struct TfpnIndex {
    shards: Vec<DenseShard>,
    tensors: BTreeMap<Vec<u8>, DenseWeight>,
    pub bytes: usize,
}

/// Reads and validates `dir/pw_v3_tables.bin` (at most 64 KiB, upstream
/// `uploadTables`'s read bound) without uploading it.
///
/// # Errors
/// [`Error::InvalidTfq3Tables`] when the sidecar is missing, unreadable, too
/// large or invalid.
pub fn read_tables(dir: &Path) -> Result<Vec<u8>, Error> {
    let path = dir.join("pw_v3_tables.bin");
    let meta = std::fs::metadata(&path).map_err(|_| Error::InvalidTfq3Tables)?;
    if meta.len() > 64 * 1024 {
        return Err(Error::InvalidTfq3Tables);
    }
    let bytes = std::fs::read(&path).map_err(|_| Error::InvalidTfq3Tables)?;
    fmt::validate_tables(&bytes)?;
    Ok(bytes)
}

impl TfpnIndex {
    /// An empty catalogue (upstream's `TfpnStore` before `loadDir`/`loadFile`).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Validates `dir/pw_v3_tables.bin`, then every sorted shard in `dir`
    /// matching `prefix`, publishing nothing on any failure.
    ///
    /// Upstream: `tfq3.zig:445  pub fn loadDir`.
    ///
    /// # Errors
    /// [`Error::InvalidTfq3Shard`] when no shard matches or a shard is
    /// invalid; [`Error::DuplicateTfq3Tensor`] for a repeated canonical name;
    /// a table refusal from [`read_tables`].
    pub fn load_dir(&mut self, dir: &Path, prefix: &str) -> Result<(), Error> {
        let paths = list_shards(dir, prefix).map_err(|_| Error::InvalidTfq3Shard)?;
        if paths.is_empty() {
            return Err(Error::InvalidTfq3Shard);
        }
        let tables = read_tables(dir)?;
        let mut next = TfpnIndex::new();
        next.bytes = tables.len().min(TABLES_FILE_BYTES);
        for path in &paths {
            next.add_path(path)?;
        }
        *self = next;
        Ok(())
    }

    /// Validates the tables sidecar then loads one named shard from `dir`,
    /// publishing nothing on failure.
    ///
    /// Upstream: `tfq3.zig:458  pub fn loadFile`.
    ///
    /// # Errors
    /// As [`TfpnIndex::load_dir`] for a single file.
    pub fn load_file(&mut self, dir: &Path, file: &str) -> Result<(), Error> {
        let tables = read_tables(dir)?;
        let mut next = TfpnIndex::new();
        next.bytes = tables.len().min(TABLES_FILE_BYTES);
        next.add_path(&dir.join(file))?;
        *self = next;
        Ok(())
    }

    /// Loads one shard with caller-owned tables (no sidecar read; upstream
    /// `loadFileWithTables`).
    ///
    /// Upstream: `tfq3.zig:470  pub fn loadFileWithTables`.
    ///
    /// # Errors
    /// As [`TfpnIndex::add_path`].
    pub fn load_file_with_tables(&mut self, dir: &Path, file: &str) -> Result<(), Error> {
        let mut next = TfpnIndex::new();
        next.add_path(&dir.join(file))?;
        *self = next;
        Ok(())
    }

    /// Validates and registers one `TFPN` shard atomically: a duplicate or
    /// invalid shard leaves the catalogue untouched.
    ///
    /// Upstream: `tfq3.zig:484  pub fn addFile` (metadata half; device copies
    /// and frees are the unported loader's).
    ///
    /// # Errors
    /// [`Error::InvalidTfq3Shard`] for an unreadable or malformed shard,
    /// [`Error::DuplicateTfq3Tensor`] when a canonical name already exists in
    /// the catalogue or earlier in this shard.
    pub fn add_path(&mut self, path: &PathBuf) -> Result<(), Error> {
        let bytes = std::fs::read(path).map_err(|_| Error::InvalidTfq3Shard)?;
        self.add_bytes(&bytes)
    }

    /// The in-memory half of [`TfpnIndex::add_path`].
    ///
    /// # Errors
    /// As [`TfpnIndex::add_path`].
    pub fn add_bytes(&mut self, bytes: &[u8]) -> Result<(), Error> {
        let parsed = fmt::validate_tfpn(bytes).map_err(Error::from)?;
        let h = parsed.header;
        let sc_len = h.total_scale_halfs as usize * 2;
        let w_len = h.total_weight_words as usize * 4;
        let mut incoming: Vec<(Vec<u8>, DenseWeight)> = Vec::with_capacity(parsed.metas.len());
        for m in &parsed.metas {
            let name = fmt::canonical_name(m.name_slice()).to_vec();
            if self.tensors.contains_key(&name) || incoming.iter().any(|(k, _)| *k == name) {
                return Err(Error::DuplicateTfq3Tensor);
            }
            incoming.push((
                name,
                DenseWeight {
                    words: m.word_off * 4,
                    scales: u64::from(m.sc_off) * 2,
                    tables: 0,
                    n: m.r,
                    k: m.c,
                    bits: m.b_bits as u8,
                    ..DenseWeight::default()
                },
            ));
        }
        let added = sc_len.checked_add(w_len).ok_or(Error::InvalidTfq3Shard)?;
        let total = self
            .bytes
            .checked_add(added)
            .ok_or(Error::InvalidTfq3Shard)?;
        self.shards.push(parsed);
        for (name, w) in incoming {
            self.tensors.insert(name, w);
        }
        self.bytes = total;
        Ok(())
    }

    /// Looks up a tensor by canonical name.
    ///
    /// Upstream: `tfq3.zig:548  pub fn find`.
    #[must_use]
    pub fn find(&self, name: &[u8]) -> Option<DenseWeight> {
        self.tensors.get(fmt::canonical_name(name)).copied()
    }

    /// Looks up a tensor and checks its exact geometry.
    ///
    /// Upstream: `tfq3.zig:552  pub fn findChecked`.
    ///
    /// # Errors
    /// [`Error::MissingTfq3Tensor`] or [`Error::Tfq3Shape`].
    pub fn find_checked(&self, name: &[u8], n: usize, k: usize) -> Result<DenseWeight, Error> {
        let w = self.find(name).ok_or(Error::MissingTfq3Tensor)?;
        if w.n as usize != n || w.k as usize != k {
            return Err(Error::Tfq3Shape);
        }
        Ok(w)
    }

    /// Number of registered shards.
    #[must_use]
    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    /// Number of registered tensor names.
    #[must_use]
    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }
}

/// Re-exports of the discovery helpers core already owns for
/// `tfq3_format.zig` (`hasDense`, `hasTables`, `hasRecords`, ...).
pub mod discovery {
    pub use tensorfold_core::tfq3_format::{
        has_any_tfpw, has_dense, has_file, has_layer_tfpw, has_records, has_tables,
        has_tfq4_tables, list_shards, list_tfp4_shards,
    };
}

/// The raw `TFPN` header reader, kept available for walk tests.
#[must_use]
pub fn read_non_moe_header(bytes: &[u8]) -> Option<core_format::NonMoeHeader> {
    core_format::NonMoeHeader::read(bytes)
}
