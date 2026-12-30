//! The shared pass's n-gram gather: every lane's rows in one pool call, so the
//! dedup set and the readers are shared.
//!
//! Port of `zig/src/families/flashnext/cuda_ple_gather_lanes.zig` (301 lines):
//! `gatherEarly` (`:14`), `earlyLanes` (`:19`), `Part` (`:22`), `early`/`earlyOn`
//! (`:25`, `:30`), `rowsMany` (`:44`), and the host half of `cuda_ple.Ngram`
//! (`rows`/`fill`/`sumGroups`/`lastIds`) needed by the four inline walks
//! (`:198`, `:263`, `:286`, `:295`).
//!
//! Reuses the existing `xpu_ple` host helpers (`Hash`, `last_ids`, `dequant_row`,
//! `parse_spec`) and `cuda_ple_fp8` (`Lut`, `decode_row`) plus core
//! `nvfp4_rows::Table`, and `host_pool::Pool`.
//!
//! Labelled adaptations / gaps:
//! - The mapped shard table is loaded into owned byte buffers with the crate's
//!   safetensors parser (upstream mmaps files in `Ngram.init`); no mmap,
//!   `pread` readers or `madvise` page-cache warm-up.
//! - `rowsMany` stages the combined rows in one owned buffer before copying to
//!   each part's output (safe Rust cannot form one `&mut [u16]` over disjoint
//!   borrowed slices without `unsafe`); the consecutive-slice check is exact.
//! - Upstream's MLX pool-split `Ngram.Split.part` path is folded into one
//!   sequential `fill` because the Pool task seam is `'static` (no borrowed
//!   `&Ngram` task); the NVFP4/FP8 path still uses `cuda_ple_gather::run` and
//!   the parked pool. Observably outputs match byte-for-byte.
//! - `batch_state.Gather` is the host [`Gather`] record (ngram, ids, emb, xs,
//!   lanes, failed); the rest of the shared pass stays unported.

use std::path::Path;
use std::sync::Arc;

use tensorfold_core::bf16_round::bits as to_bf16;
use tensorfold_core::nvfp4_rows;
use tensorfold_safetensors::{DType, SafeTensors};

use crate::cuda_ple_fp8 as fp8;
use crate::cuda_ple_gather::{self, Error, Reader};
use crate::cuda_prompt_wt::DIMS;
use crate::host_pool::{MAX_PARTS, Pool};
use crate::xpu_ple::{self, Hash, HashArgs, MAX_N};

/// The most lanes one pooled call takes: its parts and their histories sit on
/// the gather's own stack.
///
/// Upstream: `cuda_ple_gather_lanes.zig:10  pub const max_lanes`.
pub const MAX_LANES: usize = 64;

/// A table's row format (upstream `cuda_ple.zig:334 Format`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Mlx,
    Nvfp4,
    Fp8,
}

/// `TF_FLASHNEXT_GATHER_EARLY=1`: a shared pass gathers every lane's rows in
/// one pool call.
///
/// Upstream: `cuda_ple_gather_lanes.zig:14  pub fn gatherEarly`.
#[must_use]
pub fn gather_early() -> bool {
    tensorfold_core::environment_read::read::<bool>("TF_FLASHNEXT_GATHER_EARLY", false)
        .unwrap_or(false)
}

/// The switch and the lane bound: one lane, or 65 and more, keeps the pass's own
/// `rows` call a stream.
///
/// Upstream: `cuda_ple_gather_lanes.zig:19  pub fn earlyLanes`.
#[must_use]
pub fn early_lanes(on: bool, lanes: usize) -> bool {
    on && (1..=MAX_LANES).contains(&lanes)
}

/// One stream's rows in a shared gather: its history (moved past the rows), its
/// tokens, and its slices of out and xs.
///
/// Upstream: `cuda_ple_gather_lanes.zig:22  pub const Part`.
pub struct Part<'a> {
    pub history: &'a mut [i64],
    pub tokens: &'a [u32],
    pub out: &'a mut [u16],
    pub xs: &'a mut [f32],
}

/// The host `batch_state.Gather` fields `early`/`earlyOn` read and write.
pub struct Lane<'a> {
    pub history: &'a mut [i64],
    pub rows: usize,
}

/// Upstream `batch_state.Gather` host slice.
pub struct Gather<'a> {
    pub ngram: &'a Ngram,
    pub ids: &'a [u32],
    pub emb: &'a mut [u16],
    pub xs: &'a mut [f32],
    pub lanes: &'a mut [Lane<'a>],
    pub failed: Option<Error>,
}

/// The pairwise group-32 sums of bf16 row (upstream `cuda_ple.zig:157 sumGroups`).
pub fn sum_groups(row: &[u16], out: &mut [f32]) {
    let groups = row.len() / 32;
    for g in 0..groups {
        let mut buf = [0f32; 32];
        for (i, slot) in buf.iter_mut().enumerate() {
            *slot = f32::from_bits(u32::from(row[g * 32 + i]) << 16);
        }
        let mut n = 32usize;
        while n > 1 {
            n /= 2;
            for i in 0..n {
                buf[i] = buf[2 * i] + buf[2 * i + 1];
            }
        }
        out[g] = buf[0];
    }
}

#[derive(Clone)]
struct Shard {
    rows: usize,
    codes: Arc<Vec<u8>>,
    scales: Arc<Vec<u8>>,
    biases: Arc<Vec<u8>>,
}

/// The host n-gram table: hash, table scale, owned shard bytes and the parked
/// worker pool.
///
/// Upstream: `cuda_ple.zig:338  pub const Ngram` (host row-gather slice).
#[derive(Clone)]
pub struct Ngram {
    pub hash: Hash,
    pub scale: f32,
    pub format: Format,
    pub pool: Option<Arc<Pool>>,
    pub warm_ahead: bool,
    shards: Vec<Shard>,
}

fn read_file(
    dir: &Path,
    wm: &serde_json::Map<String, serde_json::Value>,
    name: &str,
) -> Result<Vec<u8>, Error> {
    let file = wm
        .get(name)
        .ok_or(Error::MissingTensor)?
        .as_str()
        .ok_or(Error::UnexpectedTensor)?;
    std::fs::read(dir.join(file)).map_err(|e| Error::Io(e.to_string()))
}

fn read_scale(
    dir: &Path,
    wm: &serde_json::Map<String, serde_json::Value>,
    name: &str,
    required: bool,
) -> Result<f32, Error> {
    if !wm.contains_key(name) {
        return if required {
            Err(Error::MissingTensor)
        } else {
            Ok(1.0)
        };
    }
    let bytes = read_file(dir, wm, name)?;
    let file = SafeTensors::parse(&bytes).map_err(|_| Error::BadSafetensors)?;
    let t = file.get(name).ok_or(Error::MissingTensor)?;
    let numel: usize = t.shape.iter().product();
    if numel != 1 {
        return Err(Error::UnexpectedTensor);
    }
    match t.dtype {
        DType::F32 if t.data.len() >= 4 => Ok(f32::from_le_bytes([
            t.data[0], t.data[1], t.data[2], t.data[3],
        ])),
        DType::F64 if t.data.len() >= 8 => Ok(f64::from_le_bytes([
            t.data[0], t.data[1], t.data[2], t.data[3], t.data[4], t.data[5], t.data[6], t.data[7],
        ]) as f32),
        DType::BF16 if t.data.len() >= 2 => Ok(f32::from_bits(
            u32::from(u16::from_le_bytes([t.data[0], t.data[1]])) << 16,
        )),
        _ => Err(Error::UnexpectedTensor),
    }
}

fn part_name_for(shard: usize, nested: bool, part: &str, modelopt: bool) -> String {
    let prefix = if modelopt {
        "model.language_model"
    } else {
        "language_model.model"
    };
    if nested {
        format!("{prefix}.layers.1.ple.ple_embedding.ngram_embedding.shards.{shard}.{part}")
    } else {
        format!("{prefix}.layers.1.ple.ple_embedding.ngram_embedding.shard_{shard}.{part}")
    }
}

fn tensor_shape(t: &tensorfold_safetensors::Tensor<'_>, rows: usize, cols: usize) -> bool {
    t.shape.len() == 2 && t.shape[0] == rows && t.shape[1] == cols
}

impl Ngram {
    /// Open the host table from `dir` (upstream `cuda_ple.zig:356 Ngram.init`).
    ///
    /// # Errors
    /// [`Error::Io`]/[`Error::Json`]/[`Error::MissingTensor`]/
    /// [`Error::BadSafetensors`]/[`Error::UnexpectedTensor`] for a malformed
    /// config, index or table.
    pub fn init(dir: &Path) -> Result<Ngram, Error> {
        let spec = xpu_ple::read_spec(dir).map_err(|e| match e {
            xpu_ple::Error::UnexpectedTensor => Error::UnexpectedTensor,
            xpu_ple::Error::MissingTensor => Error::MissingTensor,
        })?;
        let hash = Hash::init(HashArgs {
            vocab: spec.vocab,
            ngram: spec.ngram,
            per: spec.per,
            base: spec.base,
            divisor: spec.divisor,
            shards: spec.shards,
            seed: spec.seed,
            eos: spec.eos,
            ple_dim: spec.ple_dim,
            ple_index: spec.ple_index,
        })
        .map_err(|_| Error::UnexpectedTensor)?;
        let index_bytes = std::fs::read(dir.join("model.safetensors.index.json"))
            .map_err(|e| Error::Io(e.to_string()))?;
        let index: serde_json::Value =
            serde_json::from_slice(&index_bytes).map_err(|e| Error::Json(e.to_string()))?;
        let wm = index
            .get("weight_map")
            .and_then(serde_json::Value::as_object)
            .ok_or(Error::UnexpectedTensor)?;
        let first =
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight";
        let modelopt = wm.contains_key(first);
        let mut format = Format::Mlx;
        if modelopt {
            let bytes = read_file(dir, wm, first)?;
            let file = SafeTensors::parse(&bytes).map_err(|_| Error::BadSafetensors)?;
            let t = file.get(first).ok_or(Error::MissingTensor)?;
            format = match t.dtype {
                DType::U8 => Format::Nvfp4,
                DType::F8E4M3 => Format::Fp8,
                _ => return Err(Error::UnexpectedTensor),
            };
        }
        let scale = match format {
            Format::Mlx => read_scale(
                dir,
                wm,
                "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale",
                false,
            )?,
            Format::Nvfp4 => read_scale(
                dir,
                wm,
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale_2",
                true,
            )?,
            Format::Fp8 => read_scale(
                dir,
                wm,
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale",
                true,
            )?,
        };
        let dh = hash.dh;
        let mut shards = Vec::with_capacity(hash.shards);
        for shard in 0..hash.shards {
            let rows = (hash.starts[shard + 1] - hash.starts[shard]) as usize;
            let mut nested = false;
            let mut weight_name = part_name_for(shard, false, "weight", modelopt);
            if !wm.contains_key(&weight_name) {
                nested = true;
                weight_name = part_name_for(shard, true, "weight", modelopt);
                if !wm.contains_key(&weight_name) {
                    return Err(Error::MissingTensor);
                }
            }
            let weight_bytes = read_file(dir, wm, &weight_name)?;
            let weight_file =
                SafeTensors::parse(&weight_bytes).map_err(|_| Error::BadSafetensors)?;
            let w = weight_file.get(&weight_name).ok_or(Error::MissingTensor)?;
            let built = match format {
                Format::Mlx => {
                    if w.dtype != DType::U32 || w.shape.len() != 2 || w.shape[0] != rows {
                        return Err(Error::UnexpectedTensor);
                    }
                    let (bits, cols) = if w.shape[1] == dh * 3 / 32 {
                        (3u8, dh * 3 / 32)
                    } else if w.shape[1] == dh / 8 {
                        (4u8, dh / 8)
                    } else if w.shape[1] == dh / 4 {
                        (8u8, dh / 4)
                    } else {
                        return Err(Error::UnexpectedTensor);
                    };
                    if !tensor_shape(&w, rows, cols) {
                        return Err(Error::UnexpectedTensor);
                    }
                    let sname = part_name_for(shard, nested, "scales", false);
                    let bname = part_name_for(shard, nested, "biases", false);
                    let sbytes = read_file(dir, wm, &sname)?;
                    let sfile = SafeTensors::parse(&sbytes).map_err(|_| Error::BadSafetensors)?;
                    let st = sfile.get(&sname).ok_or(Error::MissingTensor)?;
                    if st.dtype != DType::BF16 || !tensor_shape(&st, rows, dh / 32) {
                        return Err(Error::UnexpectedTensor);
                    }
                    let bbytes = read_file(dir, wm, &bname)?;
                    let bfile = SafeTensors::parse(&bbytes).map_err(|_| Error::BadSafetensors)?;
                    let bt = bfile.get(&bname).ok_or(Error::MissingTensor)?;
                    if bt.dtype != DType::BF16 || !tensor_shape(&bt, rows, dh / 32) {
                        return Err(Error::UnexpectedTensor);
                    }
                    let _ = bits;
                    Shard {
                        rows,
                        codes: Arc::new(w.data.to_vec()),
                        scales: Arc::new(st.data.to_vec()),
                        biases: Arc::new(bt.data.to_vec()),
                    }
                }
                Format::Nvfp4 => {
                    if w.dtype != DType::U8 || !tensor_shape(&w, rows, dh / 2) {
                        return Err(Error::UnexpectedTensor);
                    }
                    let sname = part_name_for(shard, nested, "weight_scale", true);
                    let sbytes = read_file(dir, wm, &sname)?;
                    let sfile = SafeTensors::parse(&sbytes).map_err(|_| Error::BadSafetensors)?;
                    let st = sfile.get(&sname).ok_or(Error::MissingTensor)?;
                    if st.dtype != DType::F8E4M3 || !tensor_shape(&st, rows, dh / 16) {
                        return Err(Error::UnexpectedTensor);
                    }
                    Shard {
                        rows,
                        codes: Arc::new(w.data.to_vec()),
                        scales: Arc::new(st.data.to_vec()),
                        biases: Arc::new(Vec::new()),
                    }
                }
                Format::Fp8 => {
                    if w.dtype != DType::F8E4M3 || !tensor_shape(&w, rows, dh) {
                        return Err(Error::UnexpectedTensor);
                    }
                    Shard {
                        rows,
                        codes: Arc::new(w.data.to_vec()),
                        scales: Arc::new(Vec::new()),
                        biases: Arc::new(Vec::new()),
                    }
                }
            };
            shards.push(built);
        }
        Ok(Ngram {
            hash,
            scale,
            format,
            pool: Some(Arc::new(Pool::new())),
            warm_ahead: tensorfold_core::environment_read::read::<bool>(
                "TF_FLASHNEXT_WARM_AHEAD",
                false,
            )
            .unwrap_or(false),
            shards,
        })
    }

    /// Values a row's embedding holds (heads x head width).
    ///
    /// Upstream: `cuda_ple.zig:447  pub fn width`.
    #[must_use]
    pub fn width(&self) -> usize {
        self.hash.heads * self.hash.dh
    }

    /// Rows `lo..hi` of token-major row ids `ids`, each dequantized into its
    /// head's slice of `out`.
    ///
    /// Upstream: `cuda_ple.zig:488  pub fn fill`.
    ///
    /// # Errors
    /// [`Error::UnexpectedTensor`] for a bad row or output extent.
    pub fn fill(&self, ids: &[i64], out: &mut [u16], lo: usize, hi: usize) -> Result<(), Error> {
        let dh = self.hash.dh;
        if lo > hi || hi > ids.len() || hi * dh > out.len() {
            return Err(Error::UnexpectedTensor);
        }
        for i in lo..hi {
            let (shard, local) = self
                .hash
                .locate(ids[i])
                .map_err(|_| Error::UnexpectedTensor)?;
            let sh = &self.shards[shard];
            if local >= sh.rows {
                return Err(Error::UnexpectedTensor);
            }
            let row = &mut out[i * dh..(i + 1) * dh];
            match self.format {
                Format::Mlx => {
                    xpu_ple::dequant_row(&sh.codes, &sh.scales, &sh.biases, dh, local, 1.0, row)
                        .map_err(|_| Error::UnexpectedTensor)?;
                }
                Format::Nvfp4 => {
                    let table = nvfp4_rows::Table {
                        codes: &sh.codes,
                        scales: &sh.scales,
                        rows: sh.rows,
                        width: dh,
                        global: self.scale,
                    };
                    table
                        .gather(&[local], row)
                        .map_err(|_| Error::UnexpectedTensor)?;
                }
                Format::Fp8 => {
                    let lut = fp8::Lut::init(self.scale).map_err(|_| Error::UnexpectedTensor)?;
                    fp8::decode_row(&lut, &sh.codes[local * dh..][..dh], row);
                }
            }
        }
        Ok(())
    }

    /// `embedding` for each token after `history` (moved past the chunk) into
    /// out and xs.
    ///
    /// Upstream: `cuda_ple.zig:522  pub fn rows`.
    ///
    /// # Errors
    /// [`Error`] from the hash, table or gather.
    pub fn rows(
        &self,
        history: &mut [i64],
        tokens: &[u32],
        out: &mut [u16],
        xs: &mut [f32],
    ) -> Result<(), Error> {
        let heads = self.hash.heads;
        let w = self.width();
        if history.len() != self.hash.n - 1
            || out.len() != tokens.len() * w
            || xs.len() != out.len() / 32
        {
            return Err(Error::UnexpectedTensor);
        }
        let items = tokens.len() * heads;
        let mut ids = vec![0i64; items];
        let mut hist = [0i64; MAX_N];
        hist[..history.len()].copy_from_slice(history);
        for (t, &token) in tokens.iter().enumerate() {
            xpu_ple::last_ids(
                &self.hash,
                &hist[..history.len()],
                i64::from(token),
                &mut ids[t * heads..][..heads],
            )
            .map_err(|_| Error::UnexpectedTensor)?;
            for i in 0..history.len().saturating_sub(1) {
                hist[i] = hist[i + 1];
            }
            if !history.is_empty() {
                hist[history.len() - 1] = i64::from(token);
            }
        }
        let _n_threads = MAX_PARTS.min(items / 4);
        if self.format != Format::Mlx && items > 1 {
            cuda_ple_gather::run(Arc::new(self.clone()), &ids, out)?;
        } else {
            self.fill(&ids, out, 0, items)?;
        }
        let kgroups = w / 32;
        for t in 0..tokens.len() {
            let row = &mut out[t * w..(t + 1) * w];
            if self.format == Format::Mlx && self.scale != 1.0 {
                for v in row.iter_mut() {
                    let f = f32::from_bits(u32::from(*v) << 16);
                    *v = to_bf16(f * self.scale);
                }
            }
            sum_groups(row, &mut xs[t * kgroups..][..kgroups]);
        }
        history.copy_from_slice(&hist[..history.len()]);
        Ok(())
    }
}

impl Reader for Ngram {
    fn dh(&self) -> usize {
        self.hash.dh
    }

    fn pool(&self) -> Option<&Pool> {
        self.pool.as_deref()
    }

    fn fill(&self, ids: &[i64], out: &mut [u16], lo: usize, hi: usize) -> Result<(), Error> {
        Ngram::fill(self, ids, out, lo, hi)
    }
}

/// A shared pass's lanes gathered in one pool call when the switch says so;
/// sets `failed`.
///
/// Upstream: `cuda_ple_gather_lanes.zig:25  pub fn early`.
pub fn early(g: &mut Gather<'_>) -> bool {
    early_on(g, gather_early())
}

/// `early` with the switch given, so a test drives the lanes without the
/// process's environment.
///
/// Upstream: `cuda_ple_gather_lanes.zig:30  pub fn earlyOn`.
pub fn early_on(g: &mut Gather<'_>, on: bool) -> bool {
    if !early_lanes(on, g.lanes.len()) {
        return false;
    }
    let Gather {
        ngram,
        ids,
        emb,
        xs,
        lanes,
        failed,
    } = g;
    let mut parts: Vec<Part<'_>> = Vec::with_capacity(lanes.len());
    let mut out_rest: &mut [u16] = emb;
    let mut xs_rest: &mut [f32] = xs;
    let mut at = 0usize;
    for l in lanes.iter_mut() {
        let out_len = l.rows * DIMS;
        let xs_len = l.rows * (DIMS / 32);
        if at + l.rows > ids.len() || out_len > out_rest.len() || xs_len > xs_rest.len() {
            *failed = Some(Error::UnexpectedTensor);
            return true;
        }
        let (out_slice, rest) = out_rest.split_at_mut(out_len);
        out_rest = rest;
        let (xs_slice, xrest) = xs_rest.split_at_mut(xs_len);
        xs_rest = xrest;
        let tokens = &ids[at..at + l.rows];
        at += l.rows;
        parts.push(Part {
            history: l.history,
            tokens,
            out: out_slice,
            xs: xs_slice,
        });
    }
    if let Err(err) = rows_many(ngram, &mut parts) {
        *failed = Some(err);
    }
    true
}

/// `Ngram.rows` over several streams' rows in one pool call; each stream's
/// rows follow the one before it.
///
/// Upstream: `cuda_ple_gather_lanes.zig:44  pub fn rowsMany`.
///
/// # Errors
/// [`Error::UnexpectedTensor`] for out-of-range lanes, mismatched history/
/// output/token extents or non-consecutive output slices; plus the table
/// reader's errors.
pub fn rows_many(g: &Ngram, parts: &mut [Part<'_>]) -> Result<(), Error> {
    let hash = &g.hash;
    let heads = hash.heads;
    let w = g.width();
    if parts.is_empty() || parts.len() > MAX_LANES {
        return Err(Error::UnexpectedTensor);
    }
    let mut total = 0usize;
    for q in parts.iter() {
        if q.history.len() != hash.n - 1
            || q.out.len() != q.tokens.len() * w
            || q.xs.len() != q.out.len() / 32
        {
            return Err(Error::UnexpectedTensor);
        }
        total += q.tokens.len();
    }
    for k in 1..parts.len() {
        let prev = parts[k - 1].out.as_ptr() as usize + parts[k - 1].out.len() * 2;
        if parts[k].out.as_ptr() as usize != prev {
            return Err(Error::UnexpectedTensor);
        }
    }
    let mut hists = vec![vec![0i64; MAX_N]; parts.len()];
    let items = total * heads;
    let mut ids = vec![0i64; items];
    let mut at = 0usize;
    for (k, q) in parts.iter().enumerate() {
        let hist = &mut hists[k];
        hist[..q.history.len()].copy_from_slice(q.history);
        for &token in q.tokens {
            xpu_ple::last_ids(
                hash,
                &hist[..q.history.len()],
                i64::from(token),
                &mut ids[at * heads..][..heads],
            )
            .map_err(|_| Error::UnexpectedTensor)?;
            for i in 0..q.history.len().saturating_sub(1) {
                hist[i] = hist[i + 1];
            }
            if !q.history.is_empty() {
                hist[q.history.len() - 1] = i64::from(token);
            }
            at += 1;
        }
    }
    let mut staging = vec![0u16; total * w];
    if g.format != Format::Mlx && items > 1 {
        cuda_ple_gather::run(Arc::new(g.clone()), &ids, &mut staging)?;
    } else {
        g.fill(&ids, &mut staging, 0, items)?;
    }
    let kgroups = w / 32;
    let mut row_at = 0usize;
    for q in parts.iter_mut() {
        for t in 0..q.tokens.len() {
            let row = &mut staging[(row_at + t) * w..(row_at + t + 1) * w];
            if g.format == Format::Mlx && g.scale != 1.0 {
                for v in row.iter_mut() {
                    let f = f32::from_bits(u32::from(*v) << 16);
                    *v = to_bf16(f * g.scale);
                }
            }
            let xs = &mut q.xs[t * kgroups..][..kgroups];
            sum_groups(row, xs);
        }
        let out_len = q.tokens.len() * w;
        q.out
            .copy_from_slice(&staging[row_at * w..row_at * w + out_len]);
        row_at += q.tokens.len();
    }
    for (k, q) in parts.iter_mut().enumerate() {
        q.history.copy_from_slice(&hists[k][..q.history.len()]);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const CONFIG: &str = r#"{"text_config":{"num_hidden_layers":2,"hidden_size":32,"vocab_size":100,"ple_layer_ids":[2],"ngram_size":3,"heads_per_ngram":2,"ngram_vocab_size_base":13,"make_ngram_vocab_size_divisible_by":2,"split_ngram_parts":2,"ple_embed_dim":2560,"eos_token_id":99}}"#;
    const BASE: &str = "layers.1.ple.ple_embedding.ngram_embedding";

    #[derive(Clone, Copy)]
    enum Kind {
        Nvfp4,
        Mlx,
    }

    #[derive(Clone, Copy)]
    enum Fill {
        Nibbles(usize),
        Byte(u8),
        Words(usize),
        Bf16(u16),
    }

    fn put_u32(data: &mut Vec<u8>, v: u32) {
        data.extend_from_slice(&v.to_le_bytes());
    }

    #[allow(clippy::too_many_arguments)]
    fn tensor(
        header: &mut Vec<String>,
        index: &mut Vec<String>,
        data: &mut Vec<u8>,
        first: &mut bool,
        pre: &str,
        shard: usize,
        part: &str,
        dtype: &str,
        rows: usize,
        cols: usize,
        fill: Fill,
    ) {
        let begin = data.len();
        for row in 0..rows {
            for col in 0..cols {
                match fill {
                    Fill::Nibbles(start) => {
                        let lo = ((start + row + col) % 16) as u8;
                        let hi = ((((start + row) * 3 + col) % 16) as u8) << 4;
                        data.push(lo | hi);
                    }
                    Fill::Byte(v) => data.push(v),
                    Fill::Words(start) => {
                        let w = (start + row)
                            .wrapping_mul(2_654_435_761)
                            .wrapping_add(col.wrapping_mul(0x1111_1111));
                        put_u32(data, w as u32);
                    }
                    Fill::Bf16(v) => data.extend_from_slice(&v.to_le_bytes()),
                }
            }
        }
        if *first {
            *first = false;
        } else {
            header.push(String::from(","));
            index.push(String::from(","));
        }
        let full = format!("{pre}.{BASE}.shard_{shard}.{part}");
        header.push(format!(
            "\"{full}\":{{\"dtype\":\"{dtype}\",\"shape\":[{rows},{cols}],\"data_offsets\":[{begin},{}]}}",
            data.len()
        ));
        index.push(format!("\"{full}\":\"table.safetensors\""));
    }

    fn fixture(dir: &Path, kind: Kind) {
        std::fs::write(dir.join("config.json"), CONFIG).unwrap();
        let h = Hash::init(HashArgs {
            vocab: 100,
            ngram: 3,
            per: 2,
            base: 13,
            divisor: 2,
            shards: 2,
            seed: 1234,
            eos: 99,
            ple_dim: DIMS,
            ple_index: 0,
        })
        .unwrap();
        let mut header = vec![String::from("{")];
        let mut index = vec![String::from("{\"weight_map\":{")];
        let mut data: Vec<u8> = Vec::new();
        let mut first = true;
        for shard in 0..2usize {
            let rows = (h.starts[shard + 1] - h.starts[shard]) as usize;
            let start = h.starts[shard] as usize;
            match kind {
                Kind::Nvfp4 => {
                    tensor(
                        &mut header,
                        &mut index,
                        &mut data,
                        &mut first,
                        "model.language_model",
                        shard,
                        "weight",
                        "U8",
                        rows,
                        DIMS / 8,
                        Fill::Nibbles(start),
                    );
                    tensor(
                        &mut header,
                        &mut index,
                        &mut data,
                        &mut first,
                        "model.language_model",
                        shard,
                        "weight_scale",
                        "F8_E4M3",
                        rows,
                        DIMS / 64,
                        Fill::Byte(0x38),
                    );
                }
                Kind::Mlx => {
                    tensor(
                        &mut header,
                        &mut index,
                        &mut data,
                        &mut first,
                        "language_model.model",
                        shard,
                        "weight",
                        "U32",
                        rows,
                        DIMS / 32,
                        Fill::Words(start),
                    );
                    tensor(
                        &mut header,
                        &mut index,
                        &mut data,
                        &mut first,
                        "language_model.model",
                        shard,
                        "scales",
                        "BF16",
                        rows,
                        DIMS / 128,
                        Fill::Bf16(0x3f00),
                    );
                    tensor(
                        &mut header,
                        &mut index,
                        &mut data,
                        &mut first,
                        "language_model.model",
                        shard,
                        "biases",
                        "BF16",
                        rows,
                        DIMS / 128,
                        Fill::Bf16(0x3d00),
                    );
                }
            }
        }
        let scale_name = if matches!(kind, Kind::Mlx) {
            format!("language_model.model.{BASE}.weight_scale")
        } else {
            format!("model.language_model.{BASE}.weight_scale_2")
        };
        let begin = data.len();
        put_u32(
            &mut data,
            (if matches!(kind, Kind::Mlx) {
                0.75f32
            } else {
                0.375f32
            })
            .to_bits(),
        );
        if !first {
            header.push(String::from(","));
            index.push(String::from(","));
        }
        header.push(format!(
            "\"{scale_name}\":{{\"dtype\":\"F32\",\"shape\":[],\"data_offsets\":[{begin},{}]}}",
            data.len()
        ));
        index.push(format!("\"{scale_name}\":\"table.safetensors\""));
        header.push(String::from("}"));
        index.push(String::from("}}"));
        let header_bytes = header.concat().into_bytes();
        let mut image = Vec::new();
        image.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        image.extend_from_slice(&header_bytes);
        image.extend_from_slice(&data);
        std::fs::write(dir.join("table.safetensors"), image).unwrap();
        std::fs::write(dir.join("model.safetensors.index.json"), index.concat()).unwrap();
    }

    struct TempDir(PathBuf);
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    fn make_temp() -> TempDir {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "tf-flashnext-ple-lanes-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        TempDir(dir)
    }

    fn load(kind: Kind) -> (TempDir, Ngram) {
        let tmp = make_temp();
        fixture(&tmp.0, kind);
        let g = Ngram::init(&tmp.0).unwrap();
        (tmp, g)
    }

    /// Upstream: `cuda_ple_gather_lanes.zig:198  test "the one pooled call equals each stream's own rows call, byte for byte, on both table formats"`.
    #[test]
    fn the_one_pooled_call_equals_each_streams_own_rows_call_byte_for_byte() {
        struct Case {
            history: [[i64; 2]; 3],
            tokens: [[u32; 8]; 3],
            rows: [usize; 3],
            lanes: usize,
        }
        let cases = [
            Case {
                history: [[99, 99], [99, 99], [0, 0]],
                tokens: [[7, 12, 7, 0, 0, 0, 0, 0], [7, 12, 7, 0, 0, 0, 0, 0], [0; 8]],
                rows: [3, 3, 0],
                lanes: 2,
            },
            Case {
                history: [[99, 99], [12, 99], [40, 5]],
                tokens: [
                    [7, 12, 3, 5, 40, 1, 9, 2],
                    [12, 7, 3, 9, 1, 40, 5, 2],
                    [5, 40, 5, 0, 0, 0, 0, 0],
                ],
                rows: [8, 8, 3],
                lanes: 3,
            },
            Case {
                history: [[99, 99], [0, 0], [0, 0]],
                tokens: [[7, 12, 7, 12, 7, 12, 7, 12], [0; 8], [0; 8]],
                rows: [8, 0, 0],
                lanes: 1,
            },
        ];
        for kind in [Kind::Nvfp4, Kind::Mlx] {
            let (_tmp, g) = load(kind);
            let w = g.width();
            assert_eq!(DIMS, w);
            for c in &cases {
                let mut total = 0usize;
                for &n in &c.rows[..c.lanes] {
                    total += n;
                }
                let mut want = vec![0u16; total * w];
                let mut got = vec![0u16; total * w];
                let mut want_xs = vec![0f32; total * (w / 32)];
                let mut got_xs = vec![0f32; total * (w / 32)];
                let mut want_hist = c.history;
                let mut got_hist = c.history;
                let mut at = 0usize;
                for k in 0..c.lanes {
                    let n = c.rows[k];
                    let hist_len = g.hash.n - 1;
                    g.rows(
                        &mut want_hist[k][..hist_len],
                        &c.tokens[k][..n],
                        &mut want[at * w..at * w + n * w],
                        &mut want_xs[at * (w / 32)..at * (w / 32) + n * (w / 32)],
                    )
                    .unwrap();
                    at += n;
                }
                let mut ids = vec![0u32; total];
                let mut at = 0usize;
                for k in 0..c.lanes {
                    let n = c.rows[k];
                    ids[at..at + n].copy_from_slice(&c.tokens[k][..n]);
                    at += n;
                }
                let mut lanes: Vec<Lane<'_>> = got_hist
                    .iter_mut()
                    .zip(c.rows.iter())
                    .take(c.lanes)
                    .map(|(history, &rows)| Lane { history, rows })
                    .collect();
                got.fill(0xdead);
                got_xs.fill(f32::from_bits(0xdead_beef));
                let mut gather = Gather {
                    ngram: &g,
                    ids: &ids,
                    emb: &mut got,
                    xs: &mut got_xs,
                    lanes: &mut lanes,
                    failed: None,
                };
                assert!(!early_on(&mut gather, false));
                assert!(gather.failed.is_none());
                assert_eq!(0xdead, gather.emb[0]);
                assert!(early_on(&mut gather, true));
                assert!(gather.failed.is_none());
                assert_eq!(want, got);
                assert!(
                    want_xs
                        .iter()
                        .zip(got_xs.iter())
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
                for k in 0..c.lanes {
                    let hist_len = g.hash.n - 1;
                    assert_eq!(&want_hist[k][..hist_len], &got_hist[k][..hist_len]);
                }
            }
        }
    }

    /// Upstream: `cuda_ple_gather_lanes.zig:263  test "a pooled gather refuses parts whose outputs are not one buffer's consecutive slices"`.
    #[test]
    fn pooled_gather_refuses_parts_whose_outputs_are_not_consecutive_slices() {
        let (_tmp, g) = load(Kind::Nvfp4);
        let w = g.width();
        let tokens = [7u32, 12];
        let mut out = vec![0u16; 8 * w];
        let mut xs = vec![0f32; 8 * (w / 32)];
        let mut hist = [99i64, 99];
        {
            let mut good = [Part {
                history: &mut hist,
                tokens: &tokens,
                out: &mut out[0..2 * w],
                xs: &mut xs[0..2 * (w / 32)],
            }];
            rows_many(&g, &mut good).unwrap();
        }
        let mut gap_hist = [99i64, 99];
        {
            let (out_good, out_rest) = out.split_at_mut(2 * w);
            let (_out_skip, out_tail) = out_rest.split_at_mut(2 * w);
            let (xs_good, xs_rest) = xs.split_at_mut(2 * (w / 32));
            let (_xs_skip, xs_tail) = xs_rest.split_at_mut(2 * (w / 32));
            let mut pair = [
                Part {
                    history: &mut hist,
                    tokens: &tokens,
                    out: out_good,
                    xs: xs_good,
                },
                Part {
                    history: &mut gap_hist,
                    tokens: &tokens,
                    out: &mut out_tail[..2 * w],
                    xs: &mut xs_tail[..2 * (w / 32)],
                },
            ];
            assert_eq!(Err(Error::UnexpectedTensor), rows_many(&g, &mut pair));
        }
        let mut short_hist = [99i64];
        {
            let mut bad_history = [Part {
                history: &mut short_hist,
                tokens: &tokens,
                out: &mut out[0..2 * w],
                xs: &mut xs[0..2 * (w / 32)],
            }];
            assert_eq!(
                Err(Error::UnexpectedTensor),
                rows_many(&g, &mut bad_history)
            );
        }
        assert_eq!(Err(Error::UnexpectedTensor), rows_many(&g, &mut []));
    }

    /// Upstream: `cuda_ple_gather_lanes.zig:286  test "a pooled pass takes 1 to 64 lanes, and the switch decides the rest"`.
    #[test]
    fn a_pooled_pass_takes_one_to_64_lanes_and_the_switch_decides_the_rest() {
        assert!(early_lanes(true, 1));
        assert!(early_lanes(true, 64));
        assert!(!early_lanes(true, 65));
        assert!(!early_lanes(true, 0));
        assert!(!early_lanes(false, 4));
        assert_eq!(64, MAX_LANES);
    }

    /// Upstream: `cuda_ple_gather_lanes.zig:295  test "the shared pass takes the pooled gather before its own rows call a stream"`.
    #[test]
    fn the_shared_pass_takes_the_pooled_gather_before_its_own_rows_call() {
        let body = include_str!("../../../../zig/src/families/flashnext/cuda_batch_state.zig");
        let main = body
            .find("pub fn main(g: *Gather) void {")
            .expect("main fn");
        let rest = &body[main..];
        let call = rest
            .find("if (gather_lanes.early(g)) return;")
            .expect("pooled gather call");
        let per_lane = rest.find("for (g.lanes) |l| {").expect("per-lane rows");
        assert!(call < per_lane);
    }
}
