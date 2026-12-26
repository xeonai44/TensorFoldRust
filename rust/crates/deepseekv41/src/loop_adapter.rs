//! Host admission and rank-local weight views for the DeepSeek 1017 R5-A
//! sidecar.
//!
//! Port of `zig/src/families/deepseek_v41/loop_adapter.zig` (409 lines) and
//! its four host tests. Matrix views own their `Vec<f32>` (upstream borrows a
//! mapped file) and the manifest is parsed from JSON with explicit field
//! errors.

use sha2::{Digest as _, Sha256};

use crate::config::{Config, Format};
use crate::names::{self, Proj};
use crate::partition;

pub type Digest = [u8; 32];
pub const CORE_START: u32 = 24;
pub const CORE_END: u32 = 36;
const BACKBONE: u32 = 40;
pub const ENTRY_RANK: usize = 128;
pub const LORA_RANK: usize = 16;
pub const WORLD: u32 = 2;
const TARGETS: [&str; 8] = [
    "shexp_w1", "shexp_w2", "shexp_w3", "wkv", "wo_a", "wo_b", "wq_a", "wq_b",
];

/// The sidecar's refusals (upstream error names plus I/O and config).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnsupportedLoopAdapter,
    UnsupportedLoopDepth,
    BadLoopSlots,
    Overflow,
    UnsupportedLoopBase,
    LoopDigestMismatch,
    UnsupportedLoopWorld,
    UnsupportedLoopLayer,
    BadLoopTensorCount,
    BadLoopZeroGate,
    NonfiniteLoopWeight,
    MissingLoopTensor,
    BadLoopTensorShape,
    BadLoopDigest,
    BadJson,
    Io,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::UnsupportedLoopAdapter => "UnsupportedLoopAdapter",
            Error::UnsupportedLoopDepth => "UnsupportedLoopDepth",
            Error::BadLoopSlots => "BadLoopSlots",
            Error::Overflow => "Overflow",
            Error::UnsupportedLoopBase => "UnsupportedLoopBase",
            Error::LoopDigestMismatch => "LoopDigestMismatch",
            Error::UnsupportedLoopWorld => "UnsupportedLoopWorld",
            Error::UnsupportedLoopLayer => "UnsupportedLoopLayer",
            Error::BadLoopTensorCount => "BadLoopTensorCount",
            Error::BadLoopZeroGate => "BadLoopZeroGate",
            Error::NonfiniteLoopWeight => "NonfiniteLoopWeight",
            Error::MissingLoopTensor => "MissingLoopTensor",
            Error::BadLoopTensorShape => "BadLoopTensorShape",
            Error::BadLoopDigest => "BadLoopDigest",
            Error::BadJson => "BadJson",
            Error::Io => "Io",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// One adapter region: its layers, digest and target names.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Region {
    pub layers: Vec<u32>,
    pub adapter_sha256: String,
    pub targets: Vec<String>,
}

impl Region {
    fn valid(&self, lo: u32, hi: u32) -> bool {
        if self.layers.len() != (hi - lo) as usize || self.targets.len() != TARGETS.len() {
            return false;
        }
        for (got, want) in self.layers.iter().zip(lo..hi) {
            if *got != want {
                return false;
            }
        }
        for want in TARGETS {
            if !self.targets.iter().any(|g| g == want) {
                return false;
            }
        }
        true
    }
}

/// Upstream: `loop_adapter.zig:39  const Manifest`.
#[derive(Clone, Debug, PartialEq)]
pub struct Manifest {
    pub format: String,
    pub core: [u32; 2],
    pub coda: [u32; 4],
    pub passes: u32,
    pub entry_rank: u32,
    pub hidden: u32,
    pub hc_mult: u32,
    pub lora_rank: u32,
    pub lora_scale: f32,
    pub lora_round: String,
    pub control: bool,
    pub zero_gates: (bool, bool),
    pub entry_sha256: String,
    pub adapters: (Region, Region),
}

impl Manifest {
    /// Upstream: `loop_adapter.zig:56  fn check`.
    ///
    /// # Errors
    /// [`Error::UnsupportedLoopAdapter`] when any field disagrees with the
    /// sidecar contract.
    pub fn check(&self, cfg: &Config) -> Result<(), Error> {
        if self.format != "sushi-dsv41-loop-v1"
            || self.lora_round != "trainer"
            || self.core != [CORE_START, CORE_END]
            || self.coda != [36, 37, 38, 39]
            || self.passes != 3
            || self.entry_rank != ENTRY_RANK as u32
            || self.hidden != cfg.hidden
            || self.hc_mult != cfg.hc_mult
            || self.lora_rank != LORA_RANK as u32
            || self.lora_scale != 2.0
            || self.control
            || !self.adapters.0.valid(CORE_START, CORE_END)
            || !self.adapters.1.valid(CORE_END, BACKBONE)
        {
            return Err(Error::UnsupportedLoopAdapter);
        }
        Ok(())
    }

    fn from_json(v: &serde_json::Value) -> Result<Manifest, Error> {
        let o = v.as_object().ok_or(Error::BadJson)?;
        let u32_of = |o: &serde_json::Map<String, serde_json::Value>, k: &str| -> Result<u32, Error> {
            o.get(k)
                .and_then(serde_json::Value::as_u64)
                .and_then(|x| u32::try_from(x).ok())
                .ok_or(Error::BadJson)
        };
        let s_of = |o: &serde_json::Map<String, serde_json::Value>, k: &str| -> Result<String, Error> {
            o.get(k)
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned)
                .ok_or(Error::BadJson)
        };
        let b_of = |o: &serde_json::Map<String, serde_json::Value>, k: &str| -> Result<bool, Error> {
            o.get(k).and_then(serde_json::Value::as_bool).ok_or(Error::BadJson)
        };
        let arr = |k: &str| -> Result<&Vec<serde_json::Value>, Error> {
            o.get(k)
                .and_then(serde_json::Value::as_array)
                .ok_or(Error::BadJson)
        };
        let as_u32 = |x: &serde_json::Value| -> Result<u32, Error> {
            x.as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or(Error::BadJson)
        };
        let core_v = arr("core")?;
        let coda_v = arr("coda")?;
        if core_v.len() != 2 || coda_v.len() != 4 {
            return Err(Error::BadJson);
        }
        let core = [as_u32(&core_v[0])?, as_u32(&core_v[1])?];
        let coda = [
            as_u32(&coda_v[0])?,
            as_u32(&coda_v[1])?,
            as_u32(&coda_v[2])?,
            as_u32(&coda_v[3])?,
        ];
        let zg = o
            .get("zero_gates")
            .and_then(serde_json::Value::as_object)
            .ok_or(Error::BadJson)?;
        let zero_gates = (b_of(zg, "p1")?, b_of(zg, "p2")?);
        let ad = o
            .get("adapters")
            .and_then(serde_json::Value::as_object)
            .ok_or(Error::BadJson)?;
        let region = |key: &str| -> Result<Region, Error> {
            let r = ad
                .get(key)
                .and_then(serde_json::Value::as_object)
                .ok_or(Error::BadJson)?;
            let layers = r
                .get("layers")
                .and_then(serde_json::Value::as_array)
                .ok_or(Error::BadJson)?
                .iter()
                .map(as_u32)
                .collect::<Result<Vec<u32>, Error>>()?;
            let targets = r
                .get("targets")
                .and_then(serde_json::Value::as_array)
                .ok_or(Error::BadJson)?
                .iter()
                .map(|x| x.as_str().map(str::to_owned).ok_or(Error::BadJson))
                .collect::<Result<Vec<String>, Error>>()?;
            Ok(Region {
                layers,
                adapter_sha256: s_of(r, "adapter_sha256")?,
                targets,
            })
        };
        let lora_scale = o
            .get("lora_scale")
            .and_then(serde_json::Value::as_f64)
            .ok_or(Error::BadJson)? as f32;
        Ok(Manifest {
            format: s_of(o, "format")?,
            core,
            coda,
            passes: u32_of(o, "passes")?,
            entry_rank: u32_of(o, "entry_rank")?,
            hidden: u32_of(o, "hidden")?,
            hc_mult: u32_of(o, "hc_mult")?,
            lora_rank: u32_of(o, "lora_rank")?,
            lora_scale,
            lora_round: s_of(o, "lora_round")?,
            control: b_of(o, "control")?,
            zero_gates,
            entry_sha256: s_of(o, "entry_sha256")?,
            adapters: (region("core")?, region("coda")?),
        })
    }
}

/// Upstream: `loop_adapter.zig:77  pub const Depth`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Depth {
    One,
    Two,
}

impl Depth {
    /// Upstream: `loop_adapter.zig:82  pub fn parse`.
    ///
    /// # Errors
    /// [`Error::UnsupportedLoopDepth`] for anything but 1 or 2.
    pub fn parse(value: &str) -> Result<Depth, Error> {
        match value.parse::<u8>() {
            Ok(1) => Ok(Depth::One),
            Ok(2) => Ok(Depth::Two),
            _ => Err(Error::UnsupportedLoopDepth),
        }
    }
}

/// A kept state can only move between instances with the same content, depth,
/// rank and world (`loop_adapter.zig:91  pub const StateKey`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateKey {
    pub base: Digest,
    pub adapter: Digest,
    pub depth: Depth,
    pub rank: u32,
    pub ranks: u32,
}

impl StateKey {
    #[must_use]
    pub fn matches(&self, saved: &StateKey) -> bool {
        self == saved
    }
}

/// Upstream: `loop_adapter.zig:108  pub const Fit`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fit {
    pub weights: u64,
    pub swa_per_slot: u64,
}

impl Fit {
    /// Add persistent loop allocations to the base and execution-workspace
    /// budget before opening the model (`loop_adapter.zig:113  pub fn required`).
    ///
    /// # Errors
    /// [`Error::BadLoopSlots`] for zero slots, [`Error::Overflow`] for a
    /// sum or product past `u64`.
    pub fn required(&self, base_and_workspace: u64, slots: u32) -> Result<u64, Error> {
        if slots == 0 {
            return Err(Error::BadLoopSlots);
        }
        base_and_workspace
            .checked_add(self.weights)
            .ok_or(Error::Overflow)?
            .checked_add(
                self.swa_per_slot
                    .checked_mul(u64::from(slots))
                    .ok_or(Error::Overflow)?,
            )
            .ok_or(Error::Overflow)
    }
}

/// Upstream: `loop_adapter.zig:129  pub const Matrix`.
#[derive(Clone, Debug, PartialEq)]
pub struct Matrix {
    pub words: Vec<f32>,
    pub rows: usize,
    pub cols: usize,
    pub stride: usize,
}

/// Upstream: `loop_adapter.zig:142  fn slice`'s axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis {
    Rows,
    Cols,
}

impl Matrix {
    /// Upstream: `loop_adapter.zig:136  pub fn row`.
    #[must_use]
    pub fn row(&self, i: usize) -> &[f32] {
        &self.words[i * self.stride..][..self.cols]
    }

    /// Upstream: `loop_adapter.zig:140  fn slice`.
    #[must_use]
    pub fn slice(&self, axis: Axis, range: partition::Share) -> Matrix {
        match axis {
            Axis::Rows => Matrix {
                words: self.words[(range.lo as usize) * self.stride..].to_vec(),
                rows: range.len as usize,
                cols: self.cols,
                stride: self.stride,
            },
            Axis::Cols => Matrix {
                words: self.words[range.lo as usize..].to_vec(),
                rows: self.rows,
                cols: range.len as usize,
                stride: self.stride,
            },
        }
    }

    #[must_use]
    pub fn byte_size(&self) -> u64 {
        self.rows as u64 * self.cols as u64 * 4
    }
}

/// Upstream: `loop_adapter.zig:155  pub const Pair`.
#[derive(Clone, Debug, PartialEq)]
pub struct Pair {
    pub a: Matrix,
    pub b: Matrix,
}

/// Upstream: `loop_adapter.zig:156  pub const Entry`.
#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    pub factor: Pair,
    pub gm: Matrix,
    pub gs: Matrix,
    pub zero: bool,
}

/// One tensor of a sidecar `.safetensors` file held in memory.
struct SafeFile {
    bytes: Vec<u8>,
    header: std::collections::HashMap<String, tensorfold_core::safetensors::Entry>,
    data_start: usize,
}

impl SafeFile {
    fn open(path: &std::path::Path, want: Digest) -> Result<SafeFile, Error> {
        let bytes = std::fs::read(path).map_err(|_| Error::Io)?;
        if digest(&bytes) != want {
            return Err(Error::LoopDigestMismatch);
        }
        if bytes.len() < 8 {
            return Err(Error::BadLoopTensorShape);
        }
        let hlen = u64::from_le_bytes(bytes[..8].try_into().expect("8 bytes")) as usize;
        if hlen > bytes.len() - 8 {
            return Err(Error::BadLoopTensorShape);
        }
        let json = std::str::from_utf8(&bytes[8..8 + hlen]).map_err(|_| Error::BadLoopTensorShape)?;
        let data_len = bytes.len() - 8 - hlen;
        let entries = tensorfold_core::safetensors::parse_header(json, data_len)
            .map_err(|_| Error::BadLoopTensorShape)?;
        Ok(SafeFile {
            bytes,
            header: entries.into_iter().collect(),
            data_start: 8 + hlen,
        })
    }

    fn names_count(&self) -> usize {
        self.header.len()
    }

    fn get(&self, key: &str) -> Result<Matrix, Error> {
        let e = self.header.get(key).ok_or(Error::MissingLoopTensor)?;
        if e.dtype != tensorfold_core::safetensors::DType::F32 || e.shape.len() != 2 {
            return Err(Error::BadLoopTensorShape);
        }
        let start = self.data_start + e.start;
        let data = &self.bytes[start..start + e.end - e.start];
        let words = data
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().expect("4 bytes")))
            .collect::<Vec<f32>>();
        Ok(Matrix {
            words,
            rows: e.shape[0],
            cols: e.shape[1],
            stride: e.shape[1],
        })
    }
}

/// Upstream: `loop_adapter.zig:162  pub const Adapter`.
pub struct Adapter {
    entry_file: SafeFile,
    core_file: SafeFile,
    coda_file: SafeFile,
    pub identity: Digest,
    pub zero: [bool; 2],
}

impl Adapter {
    /// Upstream: `loop_adapter.zig:169  pub fn open`.
    ///
    /// # Errors
    /// [`Error::UnsupportedLoopBase`] for a non-EXL3 config, a bad
    /// `loop.json` digest/manifest, missing sidecar files or a tensor-count /
    /// weight check refusal.
    pub fn open(dir: &std::path::Path, pin: Digest, cfg: &Config) -> Result<Adapter, Error> {
        if cfg.validate_release().is_err()
            || cfg.format != Format::Exl3
            || !cfg!(target_endian = "little")
        {
            return Err(Error::UnsupportedLoopBase);
        }
        let manifest_path = dir.join("loop.json");
        let data = std::fs::read(&manifest_path).map_err(|_| Error::Io)?;
        if data.len() > 16 << 10 {
            return Err(Error::BadLoopTensorShape);
        }
        if digest(&data) != pin {
            return Err(Error::LoopDigestMismatch);
        }
        let parsed: serde_json::Value =
            serde_json::from_slice(&data).map_err(|_| Error::BadJson)?;
        let m = Manifest::from_json(&parsed)?;
        m.check(cfg)?;
        let identity = pin;
        let zero = [m.zero_gates.0, m.zero_gates.1];
        let entry_file = open_file(dir, "entry.safetensors", &m.entry_sha256)?;
        let core_file = open_file(dir, "core/adapter.safetensors", &m.adapters.0.adapter_sha256)?;
        let coda_file = open_file(dir, "coda/adapter.safetensors", &m.adapters.1.adapter_sha256)?;
        let adapter = Adapter {
            entry_file,
            core_file,
            coda_file,
            identity,
            zero,
        };
        adapter.check_weights(cfg)?;
        Ok(adapter)
    }

    /// Upstream: `loop_adapter.zig:196  pub fn stateKey`.
    ///
    /// # Errors
    /// [`Error::UnsupportedLoopWorld`] for a rank/world outside the sidecar.
    pub fn state_key(
        &self,
        depth: Depth,
        base: Digest,
        rank: u32,
        ranks: u32,
    ) -> Result<StateKey, Error> {
        check_rank(rank, ranks)?;
        Ok(StateKey {
            base,
            adapter: self.identity,
            depth,
            rank,
            ranks,
        })
    }

    /// Upstream: `loop_adapter.zig:202  pub fn entry`.
    ///
    /// # Errors
    /// [`Error::UnsupportedLoopDepth`] for a pass outside 1..=2 and tensor
    /// shape refusals from the sidecar file.
    pub fn entry(&self, cfg: &Config, pass: u32) -> Result<Entry, Error> {
        if pass < 1 || pass > self.zero.len() as u32 {
            return Err(Error::UnsupportedLoopDepth);
        }
        let a = self
            .entry_file
            .get(&format!("entry.p{pass}.a"))
            .and_then(|m| expect_shape(m, 2 * cfg.hidden as usize, ENTRY_RANK))?;
        let b = self
            .entry_file
            .get(&format!("entry.p{pass}.b"))
            .and_then(|m| expect_shape(m, ENTRY_RANK, cfg.hidden as usize))?;
        let gm = self
            .entry_file
            .get(&format!("entry.p{pass}.gm"))
            .and_then(|m| expect_shape(m, cfg.hc_mult as usize, cfg.hidden as usize))?;
        let gs = self
            .entry_file
            .get(&format!("entry.p{pass}.gs"))
            .and_then(|m| expect_shape(m, cfg.hc_mult as usize, cfg.hidden as usize))?;
        Ok(Entry {
            factor: Pair { a, b },
            gm,
            gs,
            zero: self.zero[(pass - 1) as usize],
        })
    }

    /// All mapped factors for one layer
    /// (`loop_adapter.zig:216  pub fn block`).
    ///
    /// # Errors
    /// [`Error::UnsupportedLoopWorld`], [`Error::UnsupportedLoopLayer`] or
    /// tensor refusals from the sidecar file.
    pub fn block(
        &self,
        cfg: &Config,
        layer: u32,
        rank: u32,
        ranks: u32,
    ) -> Result<Block, Error> {
        check_rank(rank, ranks)?;
        self.block_for(cfg, layer, rank, ranks)
    }

    fn block_for(
        &self,
        cfg: &Config,
        layer: u32,
        rank: u32,
        ranks: u32,
    ) -> Result<Block, Error> {
        if !(CORE_START..BACKBONE).contains(&layer) {
            return Err(Error::UnsupportedLoopLayer);
        }
        let file = if layer < CORE_END {
            &self.core_file
        } else {
            &self.coda_file
        };
        let specs = names::block_groups(cfg, layer, rank, ranks, true)
            .map_err(|_| Error::UnsupportedLoopLayer)?;
        let mut result = Block::default();
        for spec in specs.items() {
            let Some(suffix) = suffix_of(spec.proj) else {
                continue;
            };
            let prefix = if spec.proj == Proj::WoA {
                format!("blocks.{layer}.{suffix}.g{}", spec.slice)
            } else {
                format!("blocks.{layer}.{suffix}")
            };
            let mut a = file
                .get(&format!("{prefix}.lora_a"))
                .and_then(|m| expect_shape(m, spec.k as usize, LORA_RANK))?;
            let mut b = file
                .get(&format!("{prefix}.lora_b"))
                .and_then(|m| expect_shape(m, LORA_RANK, spec.n as usize))?;
            match spec.split {
                tensorfold_core::exl3_layout::Split::Whole => {}
                tensorfold_core::exl3_layout::Split::Row => {
                    a = a.slice(Axis::Rows, share(cfg, spec.proj, spec.k, rank, ranks)?);
                }
                tensorfold_core::exl3_layout::Split::Col => {
                    b = b.slice(Axis::Cols, share(cfg, spec.proj, spec.n, rank, ranks)?);
                }
            }
            result.push(Site {
                proj: spec.proj,
                group: spec.slice,
                factor: Pair { a, b },
            });
        }
        Ok(result)
    }

    /// Upstream: `loop_adapter.zig:249  pub fn fit`.
    ///
    /// # Errors
    /// [`Error::UnsupportedLoopWorld`], [`Error::UnsupportedLoopLayer`] or a
    /// sidecar tensor refusal.
    pub fn fit(
        &self,
        cfg: &Config,
        depth: Depth,
        rank: u32,
        ranks: u32,
    ) -> Result<Fit, Error> {
        check_rank(rank, ranks)?;
        // A single backbone pass consumes no loop weights or replay SWA state.
        if depth == Depth::One {
            return Ok(Fit {
                weights: 0,
                swa_per_slot: 0,
            });
        }
        let e = self.entry(cfg, 1)?;
        let mut bytes = e.factor.a.byte_size()
            + e.factor.b.byte_size()
            + e.gm.byte_size()
            + e.gs.byte_size();
        for l in CORE_START..BACKBONE {
            let layer = self.block(cfg, l, rank, ranks)?;
            for site in layer.factors() {
                bytes += site.factor.a.byte_size() + site.factor.b.byte_size();
            }
        }
        let rows = 2 * u64::from(cfg.window);
        let swa = u64::from(CORE_END - CORE_START)
            * rows
            * u64::try_from(crate::block::Pool::ROW_BYTES).expect("positive row bytes");
        Ok(Fit {
            weights: bytes,
            swa_per_slot: swa,
        })
    }

    fn check_weights(&self, cfg: &Config) -> Result<(), Error> {
        if self.entry_file.names_count() != 8
            || self.core_file.names_count() != ((CORE_END - CORE_START) * 30) as usize
            || self.coda_file.names_count() != ((BACKBONE - CORE_END) * 30) as usize
        {
            return Err(Error::BadLoopTensorCount);
        }
        for pass in 1..3u32 {
            let e = self.entry(cfg, pass)?;
            let gm_zero = all_zero(&e.gm)?;
            let gs_zero = all_zero(&e.gs)?;
            if e.zero != (gm_zero && gs_zero) {
                return Err(Error::BadLoopZeroGate);
            }
            finite(&e.factor.a)?;
            finite(&e.factor.b)?;
        }
        for l in CORE_START..BACKBONE {
            let layer = self.block_for(cfg, l, 0, 1)?;
            for site in layer.factors() {
                finite(&site.factor.a)?;
                finite(&site.factor.b)?;
            }
        }
        Ok(())
    }
}

/// Upstream: `loop_adapter.zig:306  pub const Site`.
#[derive(Clone, Debug, PartialEq)]
pub struct Site {
    pub proj: Proj,
    pub group: u32,
    pub factor: Pair,
}

/// Upstream: `loop_adapter.zig:308  pub const Block`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Block {
    items: Vec<Site>,
}

impl Block {
    #[must_use]
    pub fn factors(&self) -> &[Site] {
        &self.items
    }

    fn push(&mut self, site: Site) {
        self.items.push(site);
    }
}

fn expect_shape(m: Matrix, rows: usize, cols: usize) -> Result<Matrix, Error> {
    if m.rows != rows || m.cols != cols {
        return Err(Error::BadLoopTensorShape);
    }
    Ok(m)
}

/// Upstream: `loop_adapter.zig:318  fn checkRank`.
///
/// # Errors
/// [`Error::UnsupportedLoopWorld`] when the world is not the sidecar's or
/// the rank is out of range.
pub fn check_rank(rank: u32, ranks: u32) -> Result<(), Error> {
    if ranks != WORLD || rank >= ranks {
        return Err(Error::UnsupportedLoopWorld);
    }
    Ok(())
}

fn suffix_of(proj: Proj) -> Option<&'static str> {
    match proj {
        Proj::WqA => Some("attn.linears.wq_a"),
        Proj::WqB => Some("attn.linears.wq_b"),
        Proj::Wkv => Some("attn.linears.wkv"),
        Proj::WoA => Some("attn.linears.wo_a"),
        Proj::WoB => Some("attn.linears.wo_b"),
        Proj::SharedW1 => Some("ffn.shared_experts.w1"),
        Proj::SharedW2 => Some("ffn.shared_experts.w2"),
        Proj::SharedW3 => Some("ffn.shared_experts.w3"),
        _ => None,
    }
}

/// Upstream: `loop_adapter.zig:336  fn share`.
///
/// # Errors
/// The partition's split refusal.
pub fn share(
    cfg: &Config,
    proj: Proj,
    size: u32,
    rank: u32,
    ranks: u32,
) -> Result<partition::Share, Error> {
    let split = if proj == Proj::WqB || proj == Proj::WoB {
        partition::output_share(size, cfg.o_groups, rank as usize, ranks as usize)
    } else {
        partition::share(size, rank as usize, ranks as usize)
    };
    split.map_err(|_| Error::UnsupportedLoopWorld)
}

fn all_zero(m: &Matrix) -> Result<bool, Error> {
    finite(m)?;
    Ok(m.words.iter().all(|&x| x == 0.0))
}

fn finite(m: &Matrix) -> Result<(), Error> {
    if m.words.iter().any(|x| !x.is_finite()) {
        return Err(Error::NonfiniteLoopWeight);
    }
    Ok(())
}

/// Upstream: `loop_adapter.zig:344  pub fn digest`.
#[must_use]
pub fn digest(bytes: &[u8]) -> Digest {
    let mut h = Sha256::new();
    h.update(bytes);
    h.finalize().into()
}

/// Upstream: `loop_adapter.zig:350  pub fn parseDigest`.
///
/// # Errors
/// [`Error::BadLoopDigest`] for a wrong length or a non-hex digit.
pub fn parse_digest(hex: &str) -> Result<Digest, Error> {
    if hex.len() != 64 {
        return Err(Error::BadLoopDigest);
    }
    let mut out = [0u8; 32];
    let b = hex.as_bytes();
    for i in 0..32 {
        let hi = hex_val(b[2 * i]).ok_or(Error::BadLoopDigest)?;
        let lo = hex_val(b[2 * i + 1]).ok_or(Error::BadLoopDigest)?;
        out[i] = (hi << 4) | lo;
    }
    Ok(out)
}

fn hex_val(c: u8) -> Option<u8> {
    match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        b'A'..=b'F' => Some(c - b'A' + 10),
        _ => None,
    }
}

fn open_file(dir: &std::path::Path, name: &str, hex: &str) -> Result<SafeFile, Error> {
    let want = parse_digest(hex)?;
    SafeFile::open(&dir.join(name), want)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `loop_adapter.zig:316  test "loop saved state refuses the wrong
    /// depth, rank, world or content"`.
    #[test]
    fn loop_saved_state_refuses_the_wrong_depth_rank_world_or_content() {
        let identity = [2u8; 32];
        let key = StateKey {
            base: [1u8; 32],
            adapter: identity,
            depth: Depth::Two,
            rank: 0,
            ranks: 2,
        };
        assert_eq!(identity, key.adapter);
        assert!(key.matches(&key));
        let wrongs = [
            StateKey { depth: Depth::One, ..key },
            StateKey { rank: 1, ..key },
            StateKey { ranks: 1, ..key },
            StateKey {
                base: {
                    let mut b = key.base;
                    b[7] ^= 1;
                    b
                },
                ..key
            },
            StateKey {
                adapter: {
                    let mut a = key.adapter;
                    a[7] ^= 1;
                    a
                },
                ..key
            },
        ];
        for wrong in wrongs {
            assert!(!key.matches(&wrong));
        }
        assert_eq!(Err(Error::UnsupportedLoopWorld), check_rank(2, 2));
        assert_eq!(Err(Error::UnsupportedLoopWorld), check_rank(0, 1));
    }

    /// Mirrors `loop_adapter.zig:339  test "loop factors use the base's group
    /// and expert block splits"`.
    #[test]
    fn loop_factors_use_the_bases_group_and_expert_block_splits() {
        let cfg = Config::default();
        assert_eq!(
            partition::Share {
                lo: 16384,
                len: 16384
            },
            share(&cfg, Proj::WqB, 32768, 1, 2).unwrap()
        );
        assert_eq!(
            partition::Share { lo: 4096, len: 4096 },
            share(&cfg, Proj::WoB, 8192, 1, 2).unwrap()
        );
        assert_eq!(
            partition::Share {
                lo: 1152,
                len: 1152
            },
            share(&cfg, Proj::SharedW2, 2304, 1, 2).unwrap()
        );
        let m = Matrix {
            words: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            rows: 2,
            cols: 3,
            stride: 3,
        };
        let shard = m.slice(Axis::Cols, partition::Share { lo: 1, len: 2 });
        assert_eq!(5.0, shard.row(1)[0]);
        assert_eq!(6.0, shard.row(1)[1]);
    }

    /// Mirrors `loop_adapter.zig:351  test "loop fit includes every slot and
    /// rejects overflow"`.
    #[test]
    fn loop_fit_includes_every_slot_and_rejects_overflow() {
        let fit = Fit {
            weights: 5,
            swa_per_slot: 2,
        };
        assert_eq!(19, fit.required(8, 3).unwrap());
        assert_eq!(Err(Error::Overflow), fit.required(u64::MAX, 1));
        assert_eq!(Err(Error::BadLoopSlots), fit.required(0, 0));
        assert_eq!(Err(Error::UnsupportedLoopDepth), Depth::parse("3"));
        assert_eq!(Err(Error::BadLoopDigest), parse_digest("0000"));
    }

    /// Mirrors `loop_adapter.zig:361  test "loop admission checks layout and
    /// releases all files if the tensor count is wrong"`.
    #[test]
    fn loop_admission_checks_layout_and_releases_all_files_if_the_tensor_count_is_wrong() {
        let cfg = Config::default();
        let core_layers: Vec<u32> = (CORE_START..CORE_END).collect();
        let region = Region {
            layers: core_layers.clone(),
            adapter_sha256: "unused".to_owned(),
            targets: TARGETS.iter().map(|s| (*s).to_owned()).collect(),
        };
        let mut m = Manifest {
            format: "sushi-dsv41-loop-v1".to_owned(),
            core: [CORE_START, CORE_END],
            coda: [36, 37, 38, 39],
            passes: 3,
            entry_rank: ENTRY_RANK as u32,
            hidden: cfg.hidden,
            hc_mult: cfg.hc_mult,
            lora_rank: LORA_RANK as u32,
            lora_scale: 2.0,
            lora_round: "trainer".to_owned(),
            control: false,
            zero_gates: (false, false),
            entry_sha256: "unused".to_owned(),
            adapters: (
                region.clone(),
                Region {
                    layers: vec![36, 37, 38, 39],
                    adapter_sha256: "unused".to_owned(),
                    targets: TARGETS.iter().map(|s| (*s).to_owned()).collect(),
                },
            ),
        };
        assert_eq!(Ok(()), m.check(&cfg));
        m.adapters.0.layers = core_layers[..11].to_vec();
        assert_eq!(Err(Error::UnsupportedLoopAdapter), m.check(&cfg));
        m.adapters.0 = region;
        m.lora_round = "unrecognized".to_owned();
        assert_eq!(Err(Error::UnsupportedLoopAdapter), m.check(&cfg));

        // Each file is valid safetensors with a matching digest, so the refusal
        // happens after all three opens.
        let empty = b"\x02\x00\x00\x00\x00\x00\x00\x00{}";
        let hex = digest(empty).iter().map(|b| format!("{b:02x}")).collect::<String>();
        m.lora_round = "trainer".to_owned();
        m.entry_sha256 = hex.clone();
        m.adapters.0.adapter_sha256 = hex.clone();
        m.adapters.1.adapter_sha256 = hex.clone();
        let root = std::env::temp_dir().join(format!(
            "tf-dsv41-loop-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(root.join("core")).unwrap();
        std::fs::create_dir_all(root.join("coda")).unwrap();
        for name in [
            "entry.safetensors",
            "core/adapter.safetensors",
            "coda/adapter.safetensors",
        ] {
            std::fs::write(root.join(name), empty).unwrap();
        }
        let json = serde_json::to_vec(&manifest_json(&m)).unwrap();
        std::fs::write(root.join("loop.json"), &json).unwrap();
        assert_eq!(
            Error::BadLoopTensorCount,
            Adapter::open(&root, digest(&json), &cfg).err().unwrap()
        );
        std::fs::remove_dir_all(&root).unwrap();
    }

    fn manifest_json(m: &Manifest) -> serde_json::Value {
        let region = |r: &Region| {
            serde_json::json!({
                "layers": r.layers,
                "adapter_sha256": r.adapter_sha256,
                "targets": r.targets,
            })
        };
        serde_json::json!({
            "format": m.format,
            "core": m.core,
            "coda": m.coda,
            "passes": m.passes,
            "entry_rank": m.entry_rank,
            "hidden": m.hidden,
            "hc_mult": m.hc_mult,
            "lora_rank": m.lora_rank,
            "lora_scale": m.lora_scale,
            "lora_round": m.lora_round,
            "control": m.control,
            "zero_gates": {"p1": m.zero_gates.0, "p2": m.zero_gates.1},
            "entry_sha256": m.entry_sha256,
            "adapters": {"core": region(&m.adapters.0), "coda": region(&m.adapters.1)},
        })
    }
}
