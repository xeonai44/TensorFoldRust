//! A window's keyed choices from the ranks' logits: every rank runs the same
//! steps alike; rank 0's tokens are used.
//!
//! Port of `zig/src/families/deepseek_v41/sampling_pipe.zig` (443 lines):
//! [`choose_mirror`], [`sampled`], [`count_of`], [`nucleus_env`],
//! [`batchable`], the host [`Pipe`] (`choose`/`choose_segments`/`whole_rows`)
//! and its reference [`HostDevice`].
//!
//! Adaptations (labelled): upstream's CUDA vtable (`top`, `stats`, `scratch`,
//! `download`, `stream`, `pad` over raw device addresses) and `tp.collective`
//! raw-address `allGather` become safe host seams over slices ([`Device`],
//! [`Comm`]); [`AfterGather`]/[`SegGather`] replace the raw function-pointer
//! plus context hooks; [`Seg`] owns its `out` buffer instead of borrowing a
//! kernel-visible slice; `lg` device addresses become the caller's rank-local
//! logits slice. `pipe.whole_rows` keeps upstream's counter. The real CUDA
//! device hooks (`sampling_gpu.zig`, `sampling_dev.zig`, `sampling_kernels.zig`)
//! remain unported and unwired.

use tensorfold_lanes::sampling::Sampling;

use crate::partition;
use crate::sampling::{
    Candidates, NUCLEUS_COUNT, Pick, Picker, Row, candidate_count, exp, is_nucleus, key, log,
    pairwise_sum,
};

/// The device top-k's bounds: a larger k, or a wider slice, gathers whole
/// rows instead (the same tokens).
///
/// Upstream: `sampling_pipe.zig:10  max_k`, `:11  max_cols`.
pub const MAX_K: usize = 1024;
pub const MAX_COLS: usize = 1 << 16;

/// The pipeline's refusals (upstream's inferred error names).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    NotBatchable,
    BadSegments,
    UnevenDeviceUnsupported,
    Backend(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::NotBatchable => f.write_str("NotBatchable"),
            Error::BadSegments => f.write_str("BadSegments"),
            Error::UnevenDeviceUnsupported => f.write_str("UnevenDeviceUnsupported"),
            Error::Backend(s) => f.write_str(s),
        }
    }
}

impl std::error::Error for Error {}

impl From<partition::Error> for Error {
    fn from(e: partition::Error) -> Self {
        Error::Backend(e.to_string())
    }
}

/// The safe host seam replacing the CUDA device vtable (`sampling_pipe.zig:14
/// pub const Device`): `logits` is this rank's fp32 slice [rows, C] (row
/// stride C); `out` is prepared by the caller.
pub trait Device {
    /// Each row's best `k` (value desc, then the lower column), packed fp32
    /// `[n, 2k]` with the ids column carrying global id `id0 + column`.
    ///
    /// # Errors
    /// The device's own failure.
    fn top(
        &mut self,
        logits: &[f32],
        n: usize,
        c: usize,
        k: usize,
        id0: u32,
        out: &mut [f32],
    ) -> Result<(), Error>;
    /// float64 `[n, 2]`: each row's `(max, sum exp(v / t - max / t))`.
    ///
    /// # Errors
    /// The device's own failure.
    fn stats(
        &mut self,
        logits: &[f32],
        n: usize,
        c: usize,
        t: f64,
        out: &mut [f64],
    ) -> Result<(), Error>;
    /// Pad a row of `cols` values to `stride` with `-inf`.
    ///
    /// # Errors
    /// The device's own failure.
    fn pad(
        &mut self,
        src: &[f32],
        cols: usize,
        stride: usize,
        out: &mut [f32],
    ) -> Result<(), Error>;
}

/// The collective seam replacing `tp.collective.Collective`'s raw-address
/// `allGather`: every rank passes its slice of `n` values and receives the
/// concatenation of all ranks' values in rank order.
pub trait Comm {
    fn rank(&self) -> u32;
    fn world(&self) -> u32;
    /// # Errors
    /// The transport's own failure.
    fn all_gather_f32(&mut self, src: &[f32], dst: &mut [f32]) -> Result<(), Error>;
    /// # Errors
    /// The transport's own failure.
    fn all_gather_f64(&mut self, src: &[f64], dst: &mut [f64]) -> Result<(), Error>;
}

/// The candidates' count of a sampling (`Batcher._decode`) at `nucleus`
/// (`TF_DSV41_NUCLEUS`, 0: off).
#[must_use]
pub fn count_of(s: Sampling, vocab: u32, nucleus: u32) -> u32 {
    candidate_count(Some(&s), vocab, nucleus)
}

/// `T > 0`: a keyed choice (`T <= 0` is greedy: forward.greedy).
#[must_use]
pub fn sampled(s: Option<Sampling>) -> bool {
    s.is_some_and(|x| x.temperature > 0.0)
}

/// `TF_DSV41_NUCLEUS` (`nucleus.candidates`): candidates a nucleus row,
/// default 512, 0 = off.
///
/// Upstream: `sampling_pipe.zig:120  pub fn nucleusEnv`.
///
/// # Errors
/// [`Error::Backend`] for malformed or out-of-range text (upstream's
/// environment refusal).
pub fn nucleus_env() -> Result<u32, Error> {
    let raw = std::env::var("TF_DSV41_NUCLEUS").ok();
    tensorfold_core::environment_read::value::<u32>(
        "TF_DSV41_NUCLEUS",
        raw.as_deref(),
        NUCLEUS_COUNT,
    )
    .map_err(|_| Error::Backend("InvalidEnvironment".to_owned()))
}

/// `glue.cu vs_choose` mirrored on the host: row tokens from gathered
/// candidates `g`, row `r` at `pos0 + r`; `-1`: nucleus.
///
/// Upstream: `sampling_pipe.zig:38  pub fn chooseMirror`.
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors upstream chooseMirror signature"
)]
pub fn choose_mirror(
    scratch: &mut [u64],
    work: &mut [f64],
    g: &[f32],
    w: usize,
    n: usize,
    k: usize,
    count: usize,
    s: Sampling,
    pos0: u64,
    out: &mut [i64],
) {
    let c = w * k;
    for r in 0..n {
        let keys = &mut scratch[..c];
        for (i, slot) in keys.iter_mut().enumerate() {
            let wi = i / k;
            let j = i - wi * k;
            let row = &g[(wi * n + r) * 2 * k..][..2 * k];
            let bits: u32 = (row[j] + 0.0).to_bits();
            let mono: u32 = if bits & 0x8000_0000 != 0 {
                !bits
            } else {
                bits | 0x8000_0000
            };
            let id: u32 = row[k + j].to_bits();
            *slot = (u64::from(mono) << 32) | u64::from(0xFFFF_FFFF - id);
        }
        keys.sort_unstable_by(|a, b| b.cmp(a));
        let value_of = |x: u64| -> f64 {
            let mono: u32 = (x >> 32) as u32;
            let bits: u32 = if mono & 0x8000_0000 != 0 {
                mono & 0x7FFF_FFFF
            } else {
                !mono
            };
            f64::from(f32::from_bits(bits))
        };
        let id_of = |x: u64| -> i64 { (0xFFFF_FFFFu64 - (x & 0xFFFF_FFFF)) as i64 };
        if s.temperature.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
            out[r] = id_of(keys[0]);
            continue;
        }
        if s.top_k == 0 && s.top_p > 0.0 && s.top_p < 1.0 {
            out[r] = -1;
            continue;
        }
        let width = if count > 0 && count < c { count } else { c };
        let mut kk: usize = if s.top_k != 0 {
            (s.top_k as usize).min(width)
        } else {
            width
        };
        kk = kk.clamp(1, 1024);
        let tt = s.temperature.max(1e-6);
        let s0 = value_of(keys[0]) / tt;
        let mut keep = kk;
        if s.top_p > 0.0 && s.top_p < 1.0 {
            for (j, q) in work.iter_mut().enumerate().take(kk) {
                *q = exp(value_of(keys[j]) / tt - s0);
            }
            let total = pairwise_sum(&work[..kk]);
            let mut cum: f64 = 0.0;
            let mut below: usize = 0;
            for &q in &work[..kk] {
                cum += q / total;
                if cum < s.top_p {
                    below += 1;
                }
            }
            keep = below + 1;
        }
        let floor_ = s0
            + if s.min_p > 0.0 {
                log(s.min_p)
            } else {
                f64::NEG_INFINITY
            };
        let lim = keep.min(kk);
        let mut best: usize = 0;
        let mut best_score = f64::NEG_INFINITY;
        for (j, &key) in keys.iter().enumerate().take(lim) {
            let x = value_of(key) / tt;
            if s.min_p > 0.0 && x < floor_ {
                continue;
            }
            let id = id_of(key) as u64;
            let score = x - log(-log(tensorfold_lanes::sampling::uniform(
                s.seed,
                pos0.wrapping_add(r as u64),
                id,
            )));
            if j == 0 || score > best_score {
                best = j;
                best_score = score;
            }
        }
        out[r] = id_of(keys[best]);
    }
}

/// `sampling_gpu.zig`'s hook over a call's gathered candidates `[W][n][2k]`
/// (`count` merged), before their download; `true` when it filled `host`.
pub trait AfterGather {
    /// # Errors
    /// The hook's own failure.
    fn run(
        &mut self,
        gathered: &[f32],
        n: usize,
        k: usize,
        count: usize,
        host: &mut [f32],
    ) -> Result<bool, Error>;
}

/// `chooseSegments`' hook over the gathered candidates before their
/// download; `true` when it filled `host`.
pub trait SegGather {
    /// # Errors
    /// The hook's own failure.
    fn run(
        &mut self,
        gathered: &[f32],
        n: usize,
        k: usize,
        segs: &[Seg],
        host: &mut [f32],
    ) -> Result<bool, Error>;
}

/// One rank's sampler: the host scratch, sized once for the whole vocabulary
/// (picking allocates nothing).
///
/// Upstream: `sampling_pipe.zig:125  pub const Pipe`.
pub struct Pipe<'c> {
    comm: &'c mut dyn Comm,
    /// This rank's vocabulary slice; global ids are lo + column.
    pub v: u32,
    pub lo: Option<u32>,
    pub vocab: u32,
    pub stride: u32,
    pub min_cols: u32,
    pub nucleus: u32,
    picker: Picker,
    values: Vec<f32>,
    ids: Vec<u32>,
    full: Vec<u32>,
    picks: Vec<Pick>,
    /// the candidates' download taken over: true when it filled `host`; null
    /// or false: the device's own download
    pub after_gather: Option<Box<dyn AfterGather>>,
    /// rows taken whole in the last call (the nucleus fallback or `k > max_k`):
    /// the tests' and logs' count
    pub whole_rows: usize,
}

impl<'c> Pipe<'c> {
    /// # Errors
    /// The partition's split refusal.
    pub fn init(comm: &'c mut dyn Comm, v: u32, nucleus: u32) -> Result<Pipe<'c>, Error> {
        let world = comm.world() as usize;
        let total = (v as usize * world) as u32;
        Self::init_part(comm, v, None, total, v, v, nucleus)
    }

    /// # Errors
    /// The partition's split refusal.
    pub fn init_vocab(comm: &'c mut dyn Comm, vocab: u32, nucleus: u32) -> Result<Pipe<'c>, Error> {
        let rank = comm.rank();
        Self::init_vocab_at(comm, rank, vocab, nucleus)
    }

    /// # Errors
    /// The partition's split refusal.
    pub fn init_vocab_at(
        comm: &'c mut dyn Comm,
        rank: u32,
        vocab: u32,
        nucleus: u32,
    ) -> Result<Pipe<'c>, Error> {
        let world = comm.world();
        let part = partition::share(vocab, rank as usize, world as usize)?;
        let first = partition::share(vocab, 0, world as usize)?;
        let last = partition::share(vocab, (world - 1) as usize, world as usize)?;
        Self::init_part(
            comm,
            part.len,
            Some(part.lo),
            vocab,
            first.len,
            last.len,
            nucleus,
        )
    }

    fn init_part(
        comm: &'c mut dyn Comm,
        v: u32,
        lo: Option<u32>,
        vocab: u32,
        stride: u32,
        min_cols: u32,
        nucleus: u32,
    ) -> Result<Pipe<'c>, Error> {
        let picker = Picker::new(vocab as usize);
        let values = vec![0.0f32; vocab as usize];
        let ids = vec![0u32; vocab as usize];
        Ok(Pipe {
            comm,
            v,
            lo,
            vocab,
            stride,
            min_cols,
            nucleus,
            picker,
            values,
            ids,
            full: Vec::new(),
            picks: Vec::new(),
            after_gather: None,
            whole_rows: 0,
        })
    }

    /// The keyed choices of rows `[0, n)` of rank-local `logits` `[n, V]`
    /// under `s` (T > 0), row `i` keyed at `positions[i]` (followers: null).
    ///
    /// Upstream: `sampling_pipe.zig:185  Pipe.choose`.
    ///
    /// # Errors
    /// Device/collective failures or a partition refusal.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors upstream Pipe.choose signature"
    )]
    pub fn choose(
        &mut self,
        dev: &mut dyn Device,
        logits: &[f32],
        n: usize,
        s: Sampling,
        positions: Option<&[u64]>,
        out: &mut [u32],
    ) -> Result<(), Error> {
        assert!(out.len() >= n && n > 0);
        let w = self.comm.world() as usize;
        let v = self.v as usize;
        let count = count_of(s, self.vocab, self.nucleus) as usize;
        let k = count.min(self.min_cols as usize);
        self.whole_rows = 0;
        self.picks.resize(n, Pick::Token(0));
        if k > MAX_K
            || self.stride as usize > MAX_COLS
            || (self.stride != self.min_cols && count > self.min_cols as usize)
        {
            self.full.clear();
            self.full.extend(0..n as u32);
            return self.whole_rows(dev, logits, s, count, positions, out);
        }
        let nuc = is_nucleus(Some(&s)) && self.nucleus > 0;
        let row_f32 = 2 * k;
        let mut packed = vec![0f32; n * row_f32];
        let mut gathered = vec![0f32; w * n * row_f32];
        let id0 = self.lo.unwrap_or(self.comm.rank() * self.v);
        dev.top(logits, n, v, k, id0, &mut packed)?;
        self.comm.all_gather_f32(&packed, &mut gathered)?;
        let mut all_stats = Vec::new();
        if nuc {
            let mut stats_dev = vec![0f64; 2 * n];
            all_stats = vec![0f64; 2 * w * n];
            dev.stats(logits, n, v, s.temperature, &mut stats_dev)?;
            self.comm.all_gather_f64(&stats_dev, &mut all_stats)?;
        }
        let cand_bytes = w * n * row_f32;
        let mut host = vec![0f32; cand_bytes];
        let taken = match self.after_gather.as_mut() {
            Some(h) => h.run(&gathered, n, k, count, &mut host)?,
            None => false,
        };
        if !taken {
            host.copy_from_slice(&gathered);
        }
        let cand = Candidates {
            data: &host,
            world: w as u32,
            rows: n as u32,
            k: k as u32,
        };
        self.full.clear();
        for r in 0..n {
            let m = cand.row(r as u32, &mut self.values, &mut self.ids);
            let mut stats = vec![[0.0f64; 2]; w];
            if nuc {
                for wi in 0..w {
                    stats[wi] = [all_stats[2 * (wi * n + r)], all_stats[2 * (wi * n + r) + 1]];
                }
            }
            let row = Row {
                values: &self.values[..m],
                ids: &self.ids[..m],
                stats: if nuc { &stats[..w] } else { &[] },
                count,
            };
            let pos = positions.map_or(0, |ps| ps[r]);
            match self.picker.pick(row, pos, Some(&s)) {
                Pick::Token(t) => out[r] = t,
                Pick::FullRow => self.full.push(r as u32),
            }
        }
        if !self.full.is_empty() {
            self.whole_rows(dev, logits, s, 0, positions, out)?;
        }
        Ok(())
    }

    /// The rows in `full`, each gathered whole in rank order and picked from
    /// all its tokens (`count` = their cut).
    ///
    /// Upstream: `sampling_pipe.zig:240  fn wholeRows`.
    fn whole_rows(
        &mut self,
        dev: &mut dyn Device,
        logits: &[f32],
        s: Sampling,
        count: usize,
        positions: Option<&[u64]>,
        out: &mut [u32],
    ) -> Result<(), Error> {
        let v = self.v as usize;
        let full = self.full.clone();
        for r in full {
            let ru = r as usize;
            let pos = positions.map_or(0, |ps| ps[ru]);
            let row = &logits[ru * v..][..v];
            out[ru] = self.whole_row(dev, row, s, count, pos)?;
        }
        Ok(())
    }

    /// One row (this rank's slice) gathered whole and picked at `position`
    /// (`wholeRows`' step).
    ///
    /// Upstream: `sampling_pipe.zig:245  fn wholeRow`.
    fn whole_row(
        &mut self,
        dev: &mut dyn Device,
        row: &[f32],
        s: Sampling,
        count: usize,
        position: u64,
    ) -> Result<u32, Error> {
        let w = self.comm.world() as usize;
        let v = self.v as usize;
        let stride = self.stride as usize;
        let mut recv = vec![0f32; w * stride];
        for (i, id) in self.ids.iter_mut().enumerate() {
            *id = i as u32;
        }
        let send: Vec<f32> = if stride != self.min_cols as usize {
            let mut padded = vec![0f32; stride];
            dev.pad(row, v, stride, &mut padded)?;
            padded
        } else {
            row.to_vec()
        };
        self.comm.all_gather_f32(&send, &mut recv)?;
        if stride == self.min_cols as usize {
            self.values[..self.vocab as usize].copy_from_slice(&recv[..self.vocab as usize]);
        } else {
            for rank in 0..w {
                let part = partition::share(self.vocab, rank, w)?;
                let len = part.len as usize;
                let lo = part.lo as usize;
                let at = rank * stride;
                self.values[lo..lo + len].copy_from_slice(&recv[at..at + len]);
            }
        }
        let r = Row {
            values: &self.values[..self.vocab as usize],
            ids: &self.ids[..self.vocab as usize],
            stats: &[],
            count,
        };
        self.whole_rows += 1;
        match self.picker.pick(r, position, Some(&s)) {
            Pick::Token(t) => Ok(t),
            Pick::FullRow => Err(Error::Backend("FullRowWithoutStats".to_owned())),
        }
    }

    /// A sampled segment: logits rows `[row0, row0 + n)` under `s`, row `i`
    /// keyed at `positions[i]`, tokens into `out` (owned here).
    ///
    /// Upstream: `sampling_pipe.zig:277  pub const Seg`.
    pub fn make_seg(row0: u32, n: u32, s: Sampling, positions: Option<Vec<u64>>) -> Seg {
        Seg {
            row0,
            n,
            s,
            positions,
            out: vec![0u32; n as usize],
        }
    }

    /// Whether `chooseSegments` takes a segment under `s`: a keyed
    /// candidates-path row within the device bounds.
    ///
    /// Upstream: `sampling_pipe.zig:280  pub fn batchable`.
    #[must_use]
    pub fn batchable(&self, s: Sampling) -> bool {
        if !sampled(Some(s)) || self.stride as usize > MAX_COLS {
            return false;
        }
        let count = count_of(s, self.vocab, self.nucleus);
        count.min(self.min_cols) <= MAX_K as u32
            && (self.stride == self.min_cols || count <= self.min_cols)
    }

    /// Several keyed segments of one forward in one gather; each row's kept
    /// candidates and order equal `choose`'s.
    ///
    /// Upstream: `sampling_pipe.zig:290  Pipe.chooseSegments`.
    ///
    /// # Errors
    /// [`Error::NotBatchable`]/[`Error::BadSegments`], device/collective
    /// failures or a partition refusal.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors upstream chooseSegments signature"
    )]
    pub fn choose_segments(
        &mut self,
        dev: &mut dyn Device,
        logits: &[f32],
        segs: &mut [Seg],
        mut hook: Option<&mut dyn SegGather>,
    ) -> Result<(), Error> {
        assert!(!segs.is_empty());
        let w = self.comm.world() as usize;
        let v = self.v as usize;
        let vocab = self.vocab;
        let mut count: usize = 0;
        let mut nuc = false;
        let r0: usize = segs[0].row0 as usize;
        let mut end: usize = r0;
        for g in segs.iter() {
            if !self.batchable(g.s) {
                return Err(Error::NotBatchable);
            }
            if (g.row0 as usize) < end || g.n == 0 || g.out.len() < g.n as usize {
                return Err(Error::BadSegments);
            }
            end = g.row0 as usize + g.n as usize;
            count = count.max(count_of(g.s, vocab, self.nucleus) as usize);
            nuc = nuc || is_nucleus(Some(&g.s));
        }
        let n = end - r0;
        let k = count.min(self.min_cols as usize);
        self.whole_rows = 0;
        let row_f32 = 2 * k;
        let span = &logits[r0 * v..];
        let mut packed = vec![0f32; n * row_f32];
        let mut gathered = vec![0f32; w * n * row_f32];
        let id0 = self.lo.unwrap_or(self.comm.rank() * self.v);
        dev.top(span, n, v, k, id0, &mut packed)?;
        self.comm.all_gather_f32(&packed, &mut gathered)?;
        let mut all_stats = Vec::new();
        if nuc {
            let mut stats_dev = vec![0f64; 2 * n];
            all_stats = vec![0f64; 2 * w * n];
            for g in segs.iter() {
                if is_nucleus(Some(&g.s)) {
                    let off = (g.row0 as usize - r0) * 2;
                    let start = g.row0 as usize * v;
                    dev.stats(
                        &logits[start..start + g.n as usize * v],
                        g.n as usize,
                        v,
                        g.s.temperature,
                        &mut stats_dev[off..off + 2 * g.n as usize],
                    )?;
                }
            }
            self.comm.all_gather_f64(&stats_dev, &mut all_stats)?;
        }
        let cand_bytes = w * n * row_f32;
        let mut host = vec![0f32; cand_bytes];
        let taken = match hook.as_mut() {
            Some(h) => h.run(&gathered, n, k, segs, &mut host)?,
            None => false,
        };
        if !taken {
            host.copy_from_slice(&gathered);
        }
        let cand = Candidates {
            data: &host,
            world: w as u32,
            rows: n as u32,
            k: k as u32,
        };
        self.full.clear();
        for g in segs.iter_mut() {
            let own = count_of(g.s, vocab, self.nucleus) as usize;
            let st_on = is_nucleus(Some(&g.s));
            for i in 0..g.n as usize {
                let r = g.row0 as usize - r0 + i;
                let m = cand.row(r as u32, &mut self.values, &mut self.ids);
                let mut stats = vec![[0.0f64; 2]; w];
                if st_on {
                    for wi in 0..w {
                        stats[wi] = [all_stats[2 * (wi * n + r)], all_stats[2 * (wi * n + r) + 1]];
                    }
                }
                let row = Row {
                    values: &self.values[..m],
                    ids: &self.ids[..m],
                    stats: if st_on { &stats[..w] } else { &[] },
                    count: own,
                };
                let pos = g.positions.as_ref().map_or(0, |ps| ps[i]);
                match self.picker.pick(row, pos, Some(&g.s)) {
                    Pick::Token(t) => g.out[i] = t,
                    Pick::FullRow => self.full.push(r as u32),
                }
            }
        }
        let mut j: usize = 0;
        let full = self.full.clone();
        for g in segs.iter_mut() {
            for i in 0..g.n as usize {
                let r = g.row0 as usize - r0 + i;
                if j == full.len() || full[j] != r as u32 {
                    continue;
                }
                j += 1;
                let start = (g.row0 as usize + i) * v;
                let row = &logits[start..start + v];
                let pos = g.positions.as_ref().map_or(0, |ps| ps[i]);
                g.out[i] = self.whole_row(dev, row, g.s, 0, pos)?;
            }
        }
        Ok(())
    }
}

/// A sampled segment for [`Pipe::choose_segments`] (upstream
/// `sampling_pipe.zig:277  Pipe.Seg`); owns its output tokens.
#[derive(Clone, Debug)]
pub struct Seg {
    pub row0: u32,
    pub n: u32,
    pub s: Sampling,
    pub positions: Option<Vec<u64>>,
    pub out: Vec<u32>,
}

/// The reference device: `logits` and outputs are plain host slices (the
/// port's safe equivalent of `tp.host`'s shared address space).
///
/// Upstream: `sampling_pipe.zig:362  pub const HostDevice`.
#[derive(Default)]
pub struct HostDevice {
    keys: Vec<u64>,
}

impl HostDevice {
    /// A fresh reference device.
    #[must_use]
    pub fn new() -> HostDevice {
        HostDevice { keys: Vec::new() }
    }

    /// Upstream `pick.keys`' order on any fp32 values: larger value (-0.0 as
    /// +0.0), then the lower column.
    #[must_use]
    pub fn key(v: f32, col: usize) -> u64 {
        key(v, col as u32)
    }
}

impl Device for HostDevice {
    fn top(
        &mut self,
        logits: &[f32],
        n: usize,
        c: usize,
        k: usize,
        id0: u32,
        out: &mut [f32],
    ) -> Result<(), Error> {
        self.keys.resize(c, 0);
        for r in 0..n {
            let row = &logits[r * c..][..c];
            for (kk, (v, col)) in self.keys.iter_mut().zip(row.iter().zip(0usize..)) {
                *kk = key(*v, col as u32);
            }
            self.keys.sort_unstable_by(|a, b| b.cmp(a));
            for j in 0..k {
                let kk = self.keys[j];
                let col = (0xFFFF_FFFFu64 - (kk & 0xFFFF_FFFF)) as usize;
                out[r * 2 * k + j] = row[col];
                out[r * 2 * k + k + j] = f32::from_bits(col as u32 + id0);
            }
        }
        Ok(())
    }

    fn stats(
        &mut self,
        logits: &[f32],
        n: usize,
        c: usize,
        t: f64,
        out: &mut [f64],
    ) -> Result<(), Error> {
        for r in 0..n {
            let row = &logits[r * c..][..c];
            let mut m = f64::NEG_INFINITY;
            for &v in row {
                m = m.max(f64::from(v));
            }
            let mt = m / t;
            let mut s: f64 = 0.0;
            for &v in row {
                s += exp(f64::from(v) / t - mt);
            }
            out[2 * r] = m;
            out[2 * r + 1] = s;
        }
        Ok(())
    }

    fn pad(
        &mut self,
        src: &[f32],
        cols: usize,
        stride: usize,
        out: &mut [f32],
    ) -> Result<(), Error> {
        out[..stride].fill(f32::NEG_INFINITY);
        out[..cols].copy_from_slice(&src[..cols]);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;
    use std::sync::{Arc, Barrier, Mutex};
    use tensorfold_core::contract::zig_random::Random;
    use tensorfold_fabric::tp::host;

    const SAMPLING_GOLDEN: &str = include_str!("../fixtures/serve/sampling.jsonl");

    struct Group {
        world: u32,
        f32_slots: Mutex<Vec<Vec<f32>>>,
        f64_slots: Mutex<Vec<Vec<f64>>>,
        enter: Barrier,
        leave: Barrier,
    }

    impl Group {
        fn new(world: u32) -> Arc<Group> {
            let n = world as usize;
            Arc::new(Group {
                world,
                f32_slots: Mutex::new(vec![Vec::new(); n]),
                f64_slots: Mutex::new(vec![Vec::new(); n]),
                enter: Barrier::new(n),
                leave: Barrier::new(n),
            })
        }

        fn all_gather_f32(&self, me: u32, src: &[f32], dst: &mut [f32]) {
            self.f32_slots.lock().expect("slots")[me as usize] = src.to_vec();
            self.enter.wait();
            let all: Vec<f32> = self.f32_slots.lock().expect("slots").concat();
            self.leave.wait();
            dst[..all.len()].copy_from_slice(&all);
        }

        fn all_gather_f64(&self, me: u32, src: &[f64], dst: &mut [f64]) {
            self.f64_slots.lock().expect("slots")[me as usize] = src.to_vec();
            self.enter.wait();
            let all: Vec<f64> = self.f64_slots.lock().expect("slots").concat();
            self.leave.wait();
            dst[..all.len()].copy_from_slice(&all);
        }
    }

    struct HostComm {
        group: Arc<Group>,
        me: u32,
    }

    impl Comm for HostComm {
        fn rank(&self) -> u32 {
            self.me
        }
        fn world(&self) -> u32 {
            self.group.world
        }
        fn all_gather_f32(&mut self, src: &[f32], dst: &mut [f32]) -> Result<(), Error> {
            self.group.all_gather_f32(self.me, src, dst);
            Ok(())
        }
        fn all_gather_f64(&mut self, src: &[f64], dst: &mut [f64]) -> Result<(), Error> {
            self.group.all_gather_f64(self.me, src, dst);
            Ok(())
        }
    }

    type BodyError = Box<dyn std::error::Error + Send + Sync>;

    /// Zig `float(f32)`: 32-bit draw over 2^32 (the port's `Random` has `u32`).
    fn float32(r: &mut Random) -> f32 {
        (f64::from(r.u32()) / 4_294_967_296.0) as f32
    }

    /// Deterministic polar-method normal stand-in for Zig `floatNorm(f64)`
    /// (labelled test adaptation; these walks only compare ranks and the host
    /// rule over the same generated logits).
    fn float_norm(r: &mut Random) -> f64 {
        loop {
            let x = r.float() * 2.0 - 1.0;
            let y = r.float() * 2.0 - 1.0;
            let r2 = x * x + y * y;
            if r2 > 0.0 && r2 <= 1.0 {
                return x * (-2.0 * r2.ln() / r2).sqrt();
            }
        }
    }

    fn bf16_valued(x: f32) -> f32 {
        f32::from_bits(x.to_bits() & 0xFFFF_0000)
    }

    #[derive(Clone, Debug)]
    struct CaseOut {
        got: Vec<u32>,
        whole: usize,
        mirror: Vec<i64>,
    }

    struct Case {
        logits: Vec<f32>,
        world: u32,
        uneven: bool,
        rows: usize,
        sampling: Sampling,
        positions: Vec<u64>,
        nucleus: u32,
        want_mirror: bool,
    }

    struct MirrorHook {
        world: usize,
        sampling: Sampling,
        positions: Vec<u64>,
        shared: Arc<Mutex<CaseOut>>,
    }

    impl AfterGather for MirrorHook {
        fn run(
            &mut self,
            gathered: &[f32],
            n: usize,
            k: usize,
            count: usize,
            _host: &mut [f32],
        ) -> Result<bool, Error> {
            let keys = vec![0u64; self.world * k];
            let mut work = vec![0.0f64; 1024];
            let mut out = vec![0i64; n];
            let keys = &mut { keys };
            choose_mirror(
                keys,
                &mut work,
                &gathered[..self.world * n * 2 * k],
                self.world,
                n,
                k,
                count,
                self.sampling,
                self.positions[0],
                &mut out,
            );
            let mut sh = self.shared.lock().expect("shared");
            sh.mirror[..n].copy_from_slice(&out);
            Ok(false)
        }
    }

    fn run_case(c: &Case) -> CaseOut {
        let shared = Arc::new(Mutex::new(CaseOut {
            got: vec![0u32; c.rows],
            whole: 0,
            mirror: if c.want_mirror {
                vec![-2i64; c.rows]
            } else {
                Vec::new()
            },
        }));
        let group = Group::new(c.world);
        let res = host::run(
            c.world,
            (c, &shared, &group),
            |_comm, me, ctx| -> Result<(), BodyError> {
                let (c, shared, group) = ctx;
                let mut comm = HostComm {
                    group: Arc::clone(group),
                    me,
                };
                let world = c.world as usize;
                let vocab = c.logits.len() / c.rows;
                let part = if c.uneven {
                    partition::share(vocab as u32, me as usize, world)?
                } else {
                    partition::Share {
                        lo: (me as usize * (vocab / world)) as u32,
                        len: (vocab / world) as u32,
                    }
                };
                let v = part.len as usize;
                let mut mine = vec![0f32; c.rows * v];
                for r in 0..c.rows {
                    mine[r * v..][..v]
                        .copy_from_slice(&c.logits[r * vocab + part.lo as usize..][..v]);
                }
                let mut dev = HostDevice::new();
                let mut p = if c.uneven {
                    Pipe::init_vocab(&mut comm, vocab as u32, c.nucleus)?
                } else {
                    Pipe::init(&mut comm, part.len, c.nucleus)?
                };
                if me == 0 && c.want_mirror {
                    p.after_gather = Some(Box::new(MirrorHook {
                        world,
                        sampling: c.sampling,
                        positions: c.positions.clone(),
                        shared: Arc::clone(shared),
                    }));
                }
                let mut out = vec![0u32; c.rows];
                if me == 0 {
                    p.choose(
                        &mut dev,
                        &mine,
                        c.rows,
                        c.sampling,
                        Some(&c.positions),
                        &mut out,
                    )?;
                    let mut sh = shared.lock().expect("shared");
                    sh.got.copy_from_slice(&out);
                    sh.whole = p.whole_rows;
                } else {
                    p.choose(&mut dev, &mine, c.rows, c.sampling, None, &mut out)?;
                }
                Ok(())
            },
        );
        res.expect("host run");
        shared.lock().expect("shared").clone()
    }

    #[derive(Clone)]
    struct SegSpec {
        row0: u32,
        n: u32,
        s: Sampling,
        positions: Vec<u64>,
    }

    struct MultiCase {
        logits: Vec<f32>,
        world: u32,
        uneven: bool,
        rows: usize,
        segs: Vec<SegSpec>,
        batched: bool,
        want_mirror: bool,
    }

    struct SegMirrorHook {
        world: usize,
        vocab: u32,
        rows: usize,
        shared: Arc<Mutex<CaseOut>>,
    }

    impl SegGather for SegMirrorHook {
        fn run(
            &mut self,
            gathered: &[f32],
            n: usize,
            k: usize,
            segs: &[Seg],
            _host: &mut [f32],
        ) -> Result<bool, Error> {
            let keys = vec![0u64; self.world * k];
            let mut work = vec![0.0f64; 1024];
            let mut out = vec![0i64; n];
            let r0 = segs[0].row0;
            for sg in segs {
                if is_nucleus(Some(&sg.s)) {
                    continue;
                }
                let off = (sg.row0 - r0) as usize;
                let count = count_of(sg.s, self.vocab, NUCLEUS_COUNT) as usize;
                let positions = sg.positions.as_ref().expect("positions");
                let mut keys = keys.clone();
                choose_mirror(
                    &mut keys,
                    &mut work,
                    &gathered[..self.world * n * 2 * k],
                    self.world,
                    n,
                    k,
                    count,
                    sg.s,
                    positions[0].wrapping_sub(off as u64),
                    &mut out,
                );
                let mut sh = self.shared.lock().expect("shared");
                let dst = &mut sh.mirror[sg.row0 as usize..][..sg.n as usize];
                dst.copy_from_slice(&out[off..off + sg.n as usize]);
            }
            let _ = self.rows;
            Ok(false)
        }
    }

    fn run_multi(c: &MultiCase) -> CaseOut {
        let shared = Arc::new(Mutex::new(CaseOut {
            got: vec![0u32; c.rows],
            whole: 0,
            mirror: if c.want_mirror {
                vec![-2i64; c.rows]
            } else {
                Vec::new()
            },
        }));
        let group = Group::new(c.world);
        let res = host::run(
            c.world,
            (c, &shared, &group),
            |_comm, me, ctx| -> Result<(), BodyError> {
                let (c, shared, group) = ctx;
                let mut comm = HostComm {
                    group: Arc::clone(group),
                    me,
                };
                let world = c.world as usize;
                let vocab = c.logits.len() / c.rows;
                let part = if c.uneven {
                    partition::share(vocab as u32, me as usize, world)?
                } else {
                    partition::Share {
                        lo: (me as usize * (vocab / world)) as u32,
                        len: (vocab / world) as u32,
                    }
                };
                let v = part.len as usize;
                let mut mine = vec![0f32; c.rows * v];
                for r in 0..c.rows {
                    mine[r * v..][..v]
                        .copy_from_slice(&c.logits[r * vocab + part.lo as usize..][..v]);
                }
                let mut dev = HostDevice::new();
                let mut p = if c.uneven {
                    Pipe::init_vocab(&mut comm, vocab as u32, NUCLEUS_COUNT)?
                } else {
                    Pipe::init(&mut comm, part.len, NUCLEUS_COUNT)?
                };
                let mut out = vec![0u32; c.rows];
                let mut whole = 0usize;
                if c.batched {
                    let mut segs: Vec<Seg> = c
                        .segs
                        .iter()
                        .map(|g| {
                            assert!(p.batchable(g.s));
                            Pipe::make_seg(
                                g.row0,
                                g.n,
                                g.s,
                                if me == 0 {
                                    Some(g.positions.clone())
                                } else {
                                    None
                                },
                            )
                        })
                        .collect();
                    let mut hook = if me == 0 {
                        Some(SegMirrorHook {
                            world,
                            vocab: vocab as u32,
                            rows: c.rows,
                            shared: Arc::clone(shared),
                        })
                    } else {
                        None
                    };
                    let h: Option<&mut dyn SegGather> =
                        hook.as_mut().map(|x| x as &mut dyn SegGather);
                    p.choose_segments(&mut dev, &mine, &mut segs, h)?;
                    for sg in &segs {
                        out[sg.row0 as usize..][..sg.n as usize].copy_from_slice(&sg.out);
                    }
                    whole = p.whole_rows;
                } else {
                    for g in &c.segs {
                        let start = g.row0 as usize * v;
                        p.choose(
                            &mut dev,
                            &mine[start..],
                            g.n as usize,
                            g.s,
                            if me == 0 { Some(&g.positions) } else { None },
                            &mut out[g.row0 as usize..][..g.n as usize],
                        )?;
                        whole += p.whole_rows;
                    }
                }
                if me == 0 {
                    let mut sh = shared.lock().expect("shared");
                    sh.got.copy_from_slice(&out);
                    sh.whole = whole;
                }
                Ok(())
            },
        );
        res.expect("host run");
        shared.lock().expect("shared").clone()
    }

    #[derive(Debug)]
    struct GoldenRow {
        logits: Vec<f32>,
        world: u32,
        s: Option<Sampling>,
        position: u64,
        full: bool,
        token: u32,
    }

    fn parse_golden(line: &str) -> GoldenRow {
        use base64::Engine as _;
        let c: Value = serde_json::from_str(line).expect("sampling golden line");
        let b64 = c.get("logits").and_then(Value::as_str).expect("logits");
        let raw = base64::engine::general_purpose::STANDARD
            .decode(b64)
            .expect("base64 logits");
        let logits: Vec<f32> = raw
            .chunks_exact(4)
            .map(|ch| f32::from_le_bytes(ch.try_into().expect("4 bytes")))
            .collect();
        let world = c.get("world").and_then(Value::as_u64).expect("world") as u32;
        let sv = c.get("sampling").expect("sampling");
        let s: Option<Sampling> = if sv.is_array() {
            let a = sv.as_array().expect("array");
            let seed = a[0]
                .as_u64()
                .or_else(|| a[0].as_i64().map(|x| x as u64))
                .or_else(|| {
                    a[0].as_str()
                        .and_then(|x| x.parse::<i128>().ok())
                        .map(|x| x as u64)
                })
                .expect("seed");
            Some(Sampling {
                seed,
                temperature: a[1].as_f64().expect("temperature"),
                top_k: a[2].as_u64().expect("top_k") as u32,
                top_p: a[3].as_f64().expect("top_p"),
                min_p: a[4].as_f64().expect("min_p"),
            })
        } else {
            None
        };
        GoldenRow {
            logits,
            world,
            s,
            position: c.get("position").and_then(Value::as_u64).expect("position"),
            full: c.get("full").and_then(Value::as_bool).expect("full"),
            token: c.get("token").and_then(Value::as_u64).expect("token") as u32,
        }
    }

    fn sampling(seed: u64, temperature: f64, top_k: u32, top_p: f64, min_p: f64) -> Sampling {
        Sampling {
            seed,
            temperature,
            top_k,
            top_p,
            min_p,
        }
    }

    /// Mirrors `sampling_test.zig:10  test "two, three and four ranks: uneven
    /// candidate and whole-row sampling match one rank"`.
    #[test]
    fn two_three_and_four_ranks_uneven_candidate_and_whole_row_sampling_match_one_rank() {
        let vocab = 1280usize;
        let n = 4usize;
        let mut logits = vec![0f32; n * vocab];
        let mut rng = Random::new(1202);
        for v in logits.iter_mut() {
            *v = float32(&mut rng) * 4.0 - 2.0;
        }
        let peaks = [383u32, 384, 1023, 1279];
        for (row, &id) in peaks.iter().enumerate() {
            logits[row * vocab + id as usize] = 8.0;
        }
        let positions = [7u64, 8, 9, 10];
        let cases = [
            sampling(1202, 0.9, 1, 1.0, 0.0),
            sampling(1202, 0.9, 23, 0.9, 0.0),
            sampling(1202, 0.9, 400, 1.0, 0.0),
            sampling(1202, 0.9, 0, 1.0, 0.0),
            sampling(1202, 0.9, 0, 0.9, 0.0),
        ];
        for s in cases {
            let one = run_case(&Case {
                logits: logits.clone(),
                world: 1,
                uneven: true,
                rows: n,
                sampling: s,
                positions: positions.to_vec(),
                nucleus: 64,
                want_mirror: false,
            });
            for world in [2u32, 3, 4] {
                let split = run_case(&Case {
                    logits: logits.clone(),
                    world,
                    uneven: true,
                    rows: n,
                    sampling: s,
                    positions: positions.to_vec(),
                    nucleus: 64,
                    want_mirror: false,
                });
                assert_eq!(one.got, split.got);
                if s.top_k == 1 {
                    assert_eq!(peaks, split.got.as_slice());
                }
                if world == 4 && s.top_k == 400 {
                    assert_eq!(n, split.whole);
                }
            }
        }
    }

    /// Mirrors `sampling_test.zig:44  test "a nucleus row whose grammar masks
    /// one rank's whole slice picks from its candidates, as one rank and a
    /// whole row do"`.
    #[test]
    fn a_nucleus_row_whose_grammar_masks_one_ranks_whole_slice_picks_from_its_candidates() {
        let vocab = 1280usize;
        let n = 2usize;
        let mut logits = vec![f32::NEG_INFINITY; n * vocab];
        let mut rng = Random::new(847);
        for j in 0..12 {
            logits[3 + 17 * j] = float32(&mut rng) * 4.0 - 2.0;
            logits[vocab + 700 + 31 * j] = float32(&mut rng) * 4.0 - 2.0;
        }
        let positions = [5u64, 6];
        let s = sampling(847, 0.8, 0, 0.9, 0.0);
        let mut got: Vec<Vec<u32>> = Vec::new();
        let mut whole = Vec::new();
        for (world, nucleus) in [(1u32, 64u32), (2, 64), (2, 0)] {
            let out = run_case(&Case {
                logits: logits.clone(),
                world,
                uneven: true,
                rows: n,
                sampling: s,
                positions: positions.to_vec(),
                nucleus,
                want_mirror: false,
            });
            got.push(out.got);
            whole.push(out.whole);
        }
        assert_eq!(got[0], got[1]);
        assert_eq!(got[2], got[1]); // nucleus 0: every row picked from all its tokens
        assert_eq!(0, whole[1]); // the empty slice's (-inf, NaN) statistics gather no whole row
    }

    /// Mirrors `sampling_test.zig:148  test "sampled rows on two ranks pick the
    /// Python engine's tokens (the committed serving goldens)"`.
    #[test]
    fn sampled_rows_on_two_ranks_pick_the_python_engines_tokens() {
        let mut rows = 0usize;
        let mut bad = 0usize;
        let mut whole = 0usize;
        let mut fallbacks = 0usize;
        for line in SAMPLING_GOLDEN.split('\n').filter(|l| !l.is_empty()) {
            let g = parse_golden(line);
            let Some(s) = g.s else { continue }; // greedy rows: forward.greedy's path
            if !sampled(Some(s)) || g.logits.len() % g.world as usize != 0 {
                continue;
            }
            let out = run_case(&Case {
                logits: g.logits.clone(),
                world: g.world,
                uneven: false,
                rows: 1,
                sampling: s,
                positions: vec![g.position],
                nucleus: NUCLEUS_COUNT,
                want_mirror: false,
            });
            rows += 1;
            whole += out.whole;
            fallbacks += usize::from(g.full);
            if out.got[0] != g.token {
                bad += 1;
            }
        }
        assert!(
            rows > 100 && fallbacks > 0,
            "rows {rows} fallbacks {fallbacks}"
        );
        assert_eq!(0, bad);
        let _ = whole;
    }

    /// Mirrors `sampling_test.zig:180  test "a window's rows pick as each row
    /// does alone (one call, several positions, every path)"`.
    #[test]
    fn a_windows_rows_pick_as_each_row_does_alone() {
        let mut prng = Random::new(41);
        let vocab = 4096usize;
        let n = 6usize;
        let mut logits = vec![0f32; n * vocab];
        for (i, v) in logits.iter_mut().enumerate() {
            let x = float_norm(&mut prng) * 3.0 + if i % vocab == 77 { 6.0 } else { 0.0 };
            *v = bf16_valued(x as f32); // bf16-valued, as kit_logits leaves them
        }
        let positions = [100u64, 101, 102, 103, 104, 105];
        let cases = [
            sampling(7, 0.7, 0, 0.9, 0.0),    // nucleus
            sampling(9, 1.0, 40, 0.95, 0.05), // top-k
            sampling(3, 1.3, 0, 1.0, 0.0),    // whole rows (k > max_k)
            sampling((1u64 << 63) | 5, 0.6, 0, 0.8, 0.0),
        ];
        for s in cases {
            for world in [1u32, 2] {
                let all = run_case(&Case {
                    logits: logits.clone(),
                    world,
                    uneven: false,
                    rows: n,
                    sampling: s,
                    positions: positions.to_vec(),
                    nucleus: NUCLEUS_COUNT,
                    want_mirror: false,
                });
                for r in 0..n {
                    let one = run_case(&Case {
                        logits: logits[r * vocab..][..vocab].to_vec(),
                        world,
                        uneven: false,
                        rows: 1,
                        sampling: s,
                        positions: positions[r..][..1].to_vec(),
                        nucleus: NUCLEUS_COUNT,
                        want_mirror: false,
                    });
                    assert_eq!(one.got[0], all.got[r]);
                }
                // the keyed choice is the host rule's over the whole row
                for r in 0..n {
                    let row = &logits[r * vocab..][..vocab];
                    let vals: Vec<f64> = row.iter().map(|&x| f64::from(x)).collect();
                    let ids: Vec<u64> = (0..vocab as u64).collect();
                    let want = tensorfold_lanes::sampling::choose(&vals, &ids, positions[r], s)
                        .unwrap() as u32;
                    assert_eq!(want, all.got[r]);
                }
            }
        }
    }

    /// Mirrors `sampling_test.zig:228  test "vs_choose's arithmetic (its host
    /// mirror) picks the pipeline's tokens on the serving goldens' keyed rows"`.
    #[test]
    fn vs_chooses_arithmetic_picks_the_pipelines_tokens_on_the_goldens_keyed_rows() {
        let mut rows = 0usize;
        let mut bad = 0usize;
        for line in SAMPLING_GOLDEN.split('\n').filter(|l| !l.is_empty()) {
            let g = parse_golden(line);
            let Some(s) = g.s else { continue };
            if !sampled(Some(s)) || g.logits.len() % g.world as usize != 0 {
                continue;
            }
            if s.top_k == 0 && s.top_p > 0.0 && s.top_p < 1.0 {
                continue; // nucleus rows: the host's statistics
            }
            let out = run_case(&Case {
                logits: g.logits.clone(),
                world: g.world,
                uneven: false,
                rows: 1,
                sampling: s,
                positions: vec![g.position],
                nucleus: NUCLEUS_COUNT,
                want_mirror: true,
            });
            if out.mirror[0] == -2 {
                continue; // taken whole (k past the device bound): no gathered candidates
            }
            rows += 1;
            if out.mirror[0] != i64::from(out.got[0]) {
                bad += 1;
            }
        }
        assert!(rows > 20, "rows {rows}");
        assert_eq!(0, bad);
    }

    /// Mirrors `sampling_test.zig:261  test "vs_choose's mirror == the
    /// pipeline's picks over top_k x top_p x min_p x temperature, one and two
    /// ranks"`.
    #[test]
    fn vs_chooses_mirror_equals_the_pipelines_picks_over_the_grid() {
        let mut prng = Random::new(4101);
        let vocab = 4096usize;
        let n = 6usize;
        let mut logits = vec![0f32; n * vocab];
        let positions = [300u64, 301, 302, 303, 304, 305];
        let mut rows = 0usize;
        for round in 0..3 {
            for (i, v) in logits.iter_mut().enumerate() {
                let spread = if round == 0 { 0.6 } else { 2.5 };
                let x = float_norm(&mut prng) * spread + if i % vocab < 3 { 4.0 } else { 0.0 };
                *v = if round == 2 {
                    bf16_valued(x as f32)
                } else {
                    x as f32
                };
            }
            for top_k in [20u32, 40, 100] {
                for top_p in [0.5f64, 0.8, 0.95, 1.0] {
                    for min_p in [0.0f64, 0.05] {
                        for t in [0.6f64, 1.3] {
                            for world in [1u32, 2] {
                                let seed = prng.u64() >> 1;
                                let s = sampling(seed, t, top_k, top_p, min_p);
                                let out = run_case(&Case {
                                    logits: logits.clone(),
                                    world,
                                    uneven: false,
                                    rows: n,
                                    sampling: s,
                                    positions: positions.to_vec(),
                                    nucleus: NUCLEUS_COUNT,
                                    want_mirror: true,
                                });
                                for (&g, &m) in out.got.iter().zip(out.mirror.iter()) {
                                    assert_eq!(i64::from(g), m);
                                    rows += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(3 * 3 * 4 * 2 * 2 * 2 * n, rows);
    }

    /// Mirrors `sampling_test.zig:329  test "two, three and four ranks: batched
    /// uneven sampling keeps segment offsets and global ids"`.
    #[test]
    fn two_three_and_four_ranks_batched_uneven_sampling_keeps_segment_offsets_and_global_ids() {
        let vocab = 1280usize;
        let rows = 4usize;
        let mut logits = vec![0f32; rows * vocab];
        let mut rng = Random::new(12024);
        for v in logits.iter_mut() {
            *v = float32(&mut rng) * 4.0;
        }
        let segs = vec![
            SegSpec {
                row0: 0,
                n: 2,
                s: sampling(7, 0.7, 7, 0.9, 0.0),
                positions: vec![40, 41],
            },
            SegSpec {
                row0: 2,
                n: 2,
                s: sampling(9, 1.1, 11, 0.8, 0.0),
                positions: vec![900, 901],
            },
        ];
        let expected = run_multi(&MultiCase {
            logits: logits.clone(),
            world: 1,
            uneven: true,
            rows,
            segs: segs.clone(),
            batched: false,
            want_mirror: false,
        });
        for world in [2u32, 3, 4] {
            let split = run_multi(&MultiCase {
                logits: logits.clone(),
                world,
                uneven: true,
                rows,
                segs: segs.clone(),
                batched: true,
                want_mirror: true,
            });
            assert_eq!(expected.got, split.got);
            for (&id, &mirrored) in split.got.iter().zip(split.mirror.iter()) {
                assert_eq!(i64::from(id), mirrored);
            }
        }
    }

    /// Mirrors `sampling_test.zig:399  test "a forward's keyed segments in one
    /// call (TF_DSV41_SAMP_BATCH) pick the tokens and keyed draws of one call a
    /// segment"`.
    #[test]
    fn a_forwards_keyed_segments_in_one_call_pick_the_tokens_and_keyed_draws_of_one_call_a_segment()
    {
        let mut prng = Random::new(4113);
        let vocab = 4096usize;
        let rows = 12usize;
        let mut logits = vec![0f32; rows * vocab];
        for r in 0..rows {
            for c in 0..vocab {
                // rows 3 and 9 flat (their top-p mass needs more than the nucleus candidates: the whole-row fallback)
                let x: f64 = if r == 3 || r == 9 {
                    if c % 2 == 0 { 0.25 } else { 0.0 }
                } else {
                    float_norm(&mut prng) * 3.0 + if c == 13 * r + 5 { 7.0 } else { 0.0 }
                };
                logits[r * vocab + c] = bf16_valued(x as f32);
            }
        }
        let nucleus_segs = vec![
            SegSpec {
                row0: 0,
                n: 5,
                s: sampling(7, 0.7, 0, 0.95, 0.0),
                positions: vec![40, 41, 42, 43, 44],
            },
            SegSpec {
                row0: 6,
                n: 2,
                s: sampling((1u64 << 63) | 9, 1.1, 0, 0.8, 0.02),
                positions: vec![900, 901],
            },
            SegSpec {
                row0: 8,
                n: 4,
                s: sampling(7, 0.5, 0, 0.9, 0.0),
                positions: vec![3, 4, 5, 6],
            },
        ];
        let topk_segs = vec![
            SegSpec {
                row0: 0,
                n: 5,
                s: sampling(1234, 0.7, 20, 0.95, 0.0),
                positions: vec![40, 41, 42, 43, 44],
            },
            SegSpec {
                row0: 6,
                n: 2,
                s: sampling((1u64 << 63) | 9, 1.1, 5, 1.0, 0.05),
                positions: vec![2, 3],
            },
            SegSpec {
                row0: 8,
                n: 3,
                s: sampling(1234, 0.7, 0, 0.9, 0.0),
                positions: vec![70, 71, 72],
            },
            SegSpec {
                row0: 11,
                n: 1,
                s: sampling(3, 0.4, 300, 0.99, 0.0),
                positions: vec![500],
            },
        ];
        for (segs, is_nucleus_set) in [(&nucleus_segs, true), (&topk_segs, false)] {
            for world in [1u32, 2] {
                let mut got: Vec<Vec<u32>> = Vec::new();
                let mut whole = [0usize; 2];
                let mut mirror = vec![-2i64; rows];
                for (batched, i) in [(false, 0usize), (true, 1)] {
                    let out = run_multi(&MultiCase {
                        logits: logits.clone(),
                        world,
                        uneven: false,
                        rows,
                        segs: segs.clone(),
                        batched,
                        want_mirror: batched,
                    });
                    if batched {
                        mirror = out.mirror.clone();
                    }
                    got.push(out.got);
                    whole[i] = out.whole;
                }
                assert_eq!(got[0], got[1]);
                assert_eq!(whole[0], whole[1]);
                if is_nucleus_set {
                    assert!(whole[1] >= 2); // the flat rows took the fallback
                }
                // each top_k segment's device choice from the shared gather == its host pick
                let mut mirrored = 0usize;
                for g in segs {
                    if !is_nucleus(Some(&g.s)) {
                        for j in 0..g.n as usize {
                            let r = g.row0 as usize + j;
                            assert_eq!(i64::from(got[1][r]), mirror[r]);
                            mirrored += 1;
                        }
                    }
                }
                if !is_nucleus_set {
                    assert_eq!(8, mirrored);
                }
                // each row's token is the keyed rule over its whole row (exact_sampling.choose at its own position)
                for g in segs {
                    for j in 0..g.n as usize {
                        let r = g.row0 as usize + j;
                        let row = &logits[r * vocab..][..vocab];
                        let vals: Vec<f64> = row.iter().map(|&x| f64::from(x)).collect();
                        let ids: Vec<u64> = (0..vocab as u64).collect();
                        let want =
                            tensorfold_lanes::sampling::choose(&vals, &ids, g.positions[j], g.s)
                                .unwrap() as u32;
                        assert_eq!(want, got[1][r]);
                    }
                }
            }
        }
    }
}
