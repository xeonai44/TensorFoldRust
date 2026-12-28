//! CPU twin `Target` and DSpark `Pass` for the DeepSeek V4.1 draft-lanes
//! suite: deterministic host model, verify windows, tap history and drafter.
//!
//! Port of `zig/src/families/deepseek_v41/draft/twin.zig` (523 lines). The
//! Zig raw-pointer vtables and `Taps.address` pointer reads become safe
//! `draft_iface` traits and `Taps.data` slices; the `Twin`/`Drafter` back
//! pointer becomes an `Arc<Model>` weight holder plus a `RefCell` history
//! mirror for the optional `check_ring` oracle (initialized automatically for
//! every drafter); Zig `std.Random.DefaultPrng` (`floatNorm`) is replaced by
//! SplitMix64 + Box-Muller with the same seed, draw order and scales, but a
//! different deterministic bitstream (no upstream twin test pins literal
//! weights; all compare twin vs serial/lanes in one run); fixed `[16][64]`
//! stack buffers become `Vec`s with checked bounds returning named errors.

use crate::draft_dspark::{self, block_ids, chain, to_bf16, Context, Markov, Shape};
use crate::draft_iface::{named_error, Ask, Pass, Proposal, Segment, Taps, Target};
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;
use tensorfold_engine::sampling::exp;
use tensorfold_lanes::grammar::allows;
use tensorfold_lanes::sampling::{choose as sampling_choose, Sampling, SamplingError};
use tensorfold_lanes::{Error, LogprobRow};

/// `twin.zig:10  pub const Dims`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dims {
    pub vocab: u32,
    pub dim: u32,
    pub seed: u64,
    pub bigram: f32,
    pub head: f32,
    pub conf: f32,
    pub window: u32,
    pub block: u32,
}

impl Default for Dims {
    fn default() -> Dims {
        Dims {
            vocab: 48,
            dim: 16,
            seed: 1,
            bigram: 6.0,
            head: 0.12,
            conf: 0.03,
            window: 16,
            block: 5,
        }
    }
}

/// `twin.zig:12  const Slot`.
#[derive(Clone, Debug, Default)]
pub struct Slot {
    /// committed rows' keys `[len][dim]`
    pub k: Vec<f32>,
    /// committed rows' values `[len][dim]`
    pub v: Vec<f32>,
    /// committed rows before the last window
    pub base: usize,
    /// last window `[n][2*dim]`: key then value per row
    pub rows: Vec<f32>,
    /// per-window parent row indices
    pub parents: Vec<i32>,
    /// last window taps `[n][dim]`
    pub taps: Vec<f32>,
    /// committed rows' taps `[len][dim]`
    pub hist: Vec<f32>,
    pub live: bool,
    /// copied first-mask bits (upstream borrows the slice)
    pub first: Vec<u32>,
}

impl Slot {
    /// `twin.zig:32  fn len`.
    #[must_use]
    pub fn len(&self, d: usize) -> usize {
        self.k.len().checked_div(d).unwrap_or(0)
    }

    #[must_use]
    pub fn is_empty(&self, d: usize) -> bool {
        self.len(d) == 0
    }
}

/// The immutable weights both the `Twin` target and its `Drafter` share
/// (`twin.zig:39-45` dims/emb/wq/wk/wv/wo/bigram).
#[derive(Clone, Debug)]
pub struct Model {
    pub dims: Dims,
    pub emb: Vec<f32>,
    pub wq: Vec<f32>,
    pub wk: Vec<f32>,
    pub wv: Vec<f32>,
    pub wo: Vec<f32>,
    pub bigram: Vec<f32>,
}

struct Prng(u64);

impl Prng {
    fn new(seed: u64) -> Prng {
        Prng(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
    }

    fn float_norm(&mut self) -> f32 {
        let u1 = self.next_unit();
        let u2 = self.next_unit();
        ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
    }
}

fn normal_vec(prng: &mut Prng, n: usize, scale: f32) -> Vec<f32> {
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        v.push(prng.float_norm() * scale);
    }
    v
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (&x, &y) in a.iter().zip(b) {
        acc += x * y;
    }
    acc
}

fn input_into(dims: &Dims, emb: &[f32], token: u32, pos: u64, x: &mut [f32]) {
    let d = dims.dim as usize;
    let p = (pos % 4096) as f32;
    for (j, xj) in x.iter_mut().enumerate().take(d) {
        *xj = emb[token as usize * d + j] + 0.5 * (p / (j + 1) as f32).sin();
    }
}

fn project_into(d: usize, w: &[f32], x: &[f32], out: &mut [f32]) {
    out[..d].fill(0.0);
    for (i, &xi) in x.iter().enumerate() {
        for (j, o) in out.iter_mut().enumerate().take(d) {
            *o += xi * w[i * d + j];
        }
    }
}

fn attend_into(d: usize, q: &[f32], keys: &[&[f32]], vals: &[&[f32]], h: &mut [f32]) {
    let scale = (d as f32).sqrt();
    let mut m = f32::NEG_INFINITY;
    for k in keys {
        let s = dot(q, k) / scale;
        if s > m {
            m = s;
        }
    }
    let mut sum = 0.0f32;
    for k in keys {
        sum += exp(f64::from(dot(q, k) / scale - m)) as f32;
    }
    for (k, v) in keys.iter().zip(vals.iter()) {
        let a = (exp(f64::from(dot(q, k) / scale - m)) as f32) / sum;
        for j in 0..d {
            h[j] += a * v[j];
        }
    }
}

fn logits_into(
    d: usize,
    v: usize,
    wo: &[f32],
    bigram: &[f32],
    h: &[f32],
    prev: u32,
    out: &mut [f32],
) {
    out[..v].fill(0.0);
    for (i, &hi) in h.iter().enumerate().take(d) {
        for j in 0..v {
            out[j] += hi * wo[i * v + j];
        }
    }
    for j in 0..v {
        out[j] += bigram[prev as usize * v + j];
    }
}

fn choose_value(row: &[f32], draw: u64, smp: Option<Sampling>) -> Result<u32, Error> {
    match smp {
        None => {
            let mut best = 0usize;
            for i in 1..row.len() {
                if row[i] > row[best] {
                    best = i;
                }
            }
            Ok(best as u32)
        }
        Some(s) => {
            let vals: Vec<f64> = row.iter().map(|&x| f64::from(x)).collect();
            let ids: Vec<u64> = (0..row.len() as u64).collect();
            let got = sampling_choose(&vals, &ids, draw, s).map_err(|e| match e {
                SamplingError::MismatchedSamplingInputs => named_error("MismatchedSamplingInputs"),
                SamplingError::NoAllowedToken => named_error("NoAllowedToken"),
            })?;
            Ok(got as u32)
        }
    }
}

/// Grammar bits for a forward's last rows: rows [from, n) take `rows` in order
/// (`twin.zig:135  const Bits`).
#[derive(Clone, Copy)]
struct Bits<'a> {
    rows: &'a [u32],
    from: usize,
}

/// `twin.zig:37  pub const Twin`.
#[derive(Debug)]
pub struct Twin {
    pub model: Arc<Model>,
    pub slots: Vec<Slot>,
    pub windows: u64,
    pub rows: u64,
    pub window_hash: u64,
    pub widest: usize,
    pub trees: u64,
    mirror: Rc<RefCell<Vec<Vec<f32>>>>,
}

impl Clone for Twin {
    fn clone(&self) -> Twin {
        Twin {
            model: Arc::clone(&self.model),
            slots: self.slots.clone(),
            windows: self.windows,
            rows: self.rows,
            window_hash: self.window_hash,
            widest: self.widest,
            trees: self.trees,
            mirror: Rc::new(RefCell::new(self.mirror.borrow().clone())),
        }
    }
}

impl Twin {
    /// `twin.zig:53  pub fn init` (Rust infallible allocation).
    #[must_use]
    pub fn new(dims: Dims, slot_count: usize) -> Twin {
        let v = dims.vocab as usize;
        let d = dims.dim as usize;
        let mut prng = Prng::new(dims.seed);
        let emb = normal_vec(&mut prng, v * d, 1.0);
        let wq = normal_vec(&mut prng, d * d, 0.5);
        let wk = normal_vec(&mut prng, d * d, 0.5);
        let wv = normal_vec(&mut prng, d * d, 0.5);
        let wo = normal_vec(&mut prng, d * v, dims.head);
        let bigram = normal_vec(&mut prng, v * v, dims.bigram);
        let model = Arc::new(Model {
            dims,
            emb,
            wq,
            wk,
            wv,
            wo,
            bigram,
        });
        Twin {
            model,
            slots: vec![Slot::default(); slot_count],
            windows: 0,
            rows: 0,
            window_hash: 14695981039346656037,
            widest: 0,
            trees: 0,
            mirror: Rc::new(RefCell::new(vec![Vec::new(); slot_count])),
        }
    }

    #[must_use]
    pub fn dims(&self) -> Dims {
        self.model.dims
    }

    #[must_use]
    pub fn history_mirror(&self) -> Rc<RefCell<Vec<Vec<f32>>>> {
        Rc::clone(&self.mirror)
    }

    /// `twin.zig:78  pub fn input`.
    pub fn input(&self, token: u32, pos: u64, x: &mut [f32]) {
        input_into(&self.model.dims, &self.model.emb, token, pos, x);
    }

    /// `twin.zig:83  pub fn project`.
    pub fn project(&self, w: &[f32], x: &[f32], out: &mut [f32]) {
        project_into(self.model.dims.dim as usize, w, x, out);
    }

    /// `twin.zig:92  pub fn attend`.
    pub fn attend(&self, q: &[f32], keys: &[&[f32]], vals: &[&[f32]], h: &mut [f32]) {
        attend_into(self.model.dims.dim as usize, q, keys, vals, h);
    }

    /// `twin.zig:104  pub fn logits`.
    pub fn logits(&self, h: &[f32], prev: u32, out: &mut [f32]) {
        logits_into(
            self.model.dims.dim as usize,
            self.model.dims.vocab as usize,
            &self.model.wo,
            &self.model.bigram,
            h,
            prev,
            out,
        );
    }

    /// `twin.zig:114  pub fn choose` (greedy lowest-id tie break, else sampling).
    ///
    /// # Errors
    /// The sampler's named refusal.
    pub fn choose(&self, row: &[f32], draw: u64, smp: Option<Sampling>) -> Result<u32, Error> {
        choose_value(row, draw, smp)
    }

    fn refresh_mirror(&self, slot: usize) {
        let hist = self.slots[slot].hist.clone();
        if slot < self.mirror.borrow().len() {
            self.mirror.borrow_mut()[slot] = hist;
        }
    }

    #[allow(clippy::too_many_arguments, reason = "mirrors upstream rowsOf")]
    fn rows_of(
        &mut self,
        slot: usize,
        tokens: &[u32],
        parents: Option<&[i32]>,
        start: u64,
        draws: &[u64],
        smp: Option<Sampling>,
        choices: &mut [u32],
        bits: Bits<'_>,
    ) -> Result<(), Error> {
        let model = Arc::clone(&self.model);
        let d = model.dims.dim as usize;
        let v = model.dims.vocab as usize;
        let n = tokens.len();
        if slot >= self.slots.len() {
            return Err(named_error("SlotOutOfRange"));
        }
        if draws.len() < n || choices.len() < n {
            return Err(named_error("ShortOutput"));
        }
        let plist: Vec<i32> = match parents {
            Some(ps) => {
                if ps.len() < n {
                    return Err(named_error("BadParents"));
                }
                for (r, &p) in ps.iter().take(n).enumerate() {
                    if p >= r as i32 {
                        return Err(named_error("BadParents"));
                    }
                }
                ps[..n].to_vec()
            }
            None => (0..n).map(|r| r as i32 - 1).collect(),
        };
        let committed = self.slots[slot].len(d);
        {
            let s = &mut self.slots[slot];
            s.rows.clear();
            s.rows.resize(n * 2 * d, 0.0);
            s.taps.clear();
            s.taps.resize(n * d, 0.0);
            s.parents = plist;
        }
        for r in 0..n {
            let mut chain_rows: Vec<usize> = Vec::new();
            {
                let mut cur = r as i32;
                while cur >= 0 {
                    let c = cur as usize;
                    if c >= n {
                        return Err(named_error("BadParents"));
                    }
                    chain_rows.push(c);
                    cur = self.slots[slot].parents[c];
                }
            }
            let depth = chain_rows.len();
            let pos = start + depth as u64 - 1;
            let mut x = vec![0.0f32; d];
            input_into(&model.dims, &model.emb, tokens[r], pos, &mut x);
            let mut q = vec![0.0f32; d];
            project_into(d, &model.wq, &x, &mut q);
            let mut kr = vec![0.0f32; d];
            project_into(d, &model.wk, &x, &mut kr);
            let mut vr = vec![0.0f32; d];
            project_into(d, &model.wv, &x, &mut vr);
            {
                let s = &mut self.slots[slot];
                s.rows[r * 2 * d..r * 2 * d + d].copy_from_slice(&kr);
                s.rows[r * 2 * d + d..r * 2 * d + 2 * d].copy_from_slice(&vr);
            }
            let mut keys_owned: Vec<Vec<f32>> = Vec::with_capacity(committed + depth);
            let mut vals_owned: Vec<Vec<f32>> = Vec::with_capacity(committed + depth);
            {
                let s = &self.slots[slot];
                for i in 0..committed {
                    keys_owned.push(s.k[i * d..i * d + d].to_vec());
                    vals_owned.push(s.v[i * d..i * d + d].to_vec());
                }
                for &anc in chain_rows.iter().rev() {
                    keys_owned.push(s.rows[anc * 2 * d..anc * 2 * d + d].to_vec());
                    vals_owned.push(s.rows[anc * 2 * d + d..anc * 2 * d + 2 * d].to_vec());
                }
            }
            let keys: Vec<&[f32]> = keys_owned.iter().map(Vec::as_slice).collect();
            let vals: Vec<&[f32]> = vals_owned.iter().map(Vec::as_slice).collect();
            let mut h = x.clone();
            attend_into(d, &q, &keys, &vals, &mut h);
            {
                let s = &mut self.slots[slot];
                s.taps[r * d..r * d + d].copy_from_slice(&h);
            }
            let mut row = vec![0.0f32; v];
            logits_into(
                d,
                v,
                &model.wo,
                &model.bigram,
                &h,
                tokens[r],
                &mut row,
            );
            if !bits.rows.is_empty() && r >= bits.from {
                let denom = n - bits.from;
                let words = bits.rows.len() / denom.max(1);
                let base = (r - bits.from) * words;
                let allowed = &bits.rows[base..base + words];
                for (i, xj) in row.iter_mut().enumerate() {
                    if !allows(allowed, i) {
                        *xj = f32::NEG_INFINITY;
                    }
                }
            }
            choices[r] = choose_value(&row, draws[r], smp)?;
        }
        {
            let s = &mut self.slots[slot];
            s.base = committed;
            s.hist.truncate(committed * d);
            let taps = s.taps.clone();
            s.hist.extend_from_slice(&taps);
            let rows = s.rows.clone();
            for r in 0..n {
                s.k.extend_from_slice(&rows[r * 2 * d..r * 2 * d + d]);
                s.v.extend_from_slice(&rows[r * 2 * d + d..r * 2 * d + 2 * d]);
            }
        }
        self.refresh_mirror(slot);
        self.windows += 1;
        self.rows += n as u64;
        self.window_hash = (self.window_hash ^ n as u64).wrapping_mul(1099511628211);
        Ok(())
    }

    /// `twin.zig:213  fn firstMask` (copies the bits; empty clears the mask).
    pub fn run_first_mask(&mut self, slot: u32, bits: &[u32]) {
        if let Some(s) = self.slots.get_mut(slot as usize) {
            s.first = bits.to_vec();
        }
    }

    /// `twin.zig:221  fn prefill`.
    ///
    /// # Errors
    /// `SlotLive`, `EmptyPrompt` or a window failure.
    pub fn run_prefill(
        &mut self,
        slot: u32,
        ids: &[u32],
        smp: Option<Sampling>,
        draw: u64,
    ) -> Result<u32, Error> {
        let idx = slot as usize;
        if idx >= self.slots.len() {
            return Err(named_error("SlotOutOfRange"));
        }
        if self.slots[idx].live {
            return Err(named_error("SlotLive"));
        }
        if ids.is_empty() {
            return Err(named_error("EmptyPrompt"));
        }
        self.slots[idx].k.clear();
        self.slots[idx].v.clear();
        self.slots[idx].live = true;
        let mut draws: Vec<u64> = (1..=ids.len() as u64).collect();
        let last_idx = ids.len() - 1;
        draws[last_idx] = draw;
        let mut choices = vec![0u32; ids.len()];
        let first = std::mem::take(&mut self.slots[idx].first);
        let res = self.rows_of(
            idx,
            ids,
            None,
            0,
            &draws,
            smp,
            &mut choices,
            Bits {
                rows: &first,
                from: last_idx,
            },
        );
        // upstream defers clearing s.first regardless of rowsOf result
        self.slots[idx].first.clear();
        res?;
        Ok(choices[last_idx])
    }

    /// `twin.zig:239  fn window`.
    ///
    /// # Errors
    /// `SegmentsMismatch`, `PositionMismatch`, or a row failure.
    pub fn run_window(
        &mut self,
        segments: &mut [Segment<'_>],
        choices: &mut [Vec<u32>],
    ) -> Result<(), Error> {
        if segments.len() != choices.len() {
            return Err(named_error("SegmentsMismatch"));
        }
        let d = self.model.dims.dim as usize;
        let mut rows: usize = 0;
        for g in segments.iter() {
            rows += g.tokens.len();
            if g.parents.is_some() {
                self.trees += 1;
            }
        }
        self.widest = self.widest.max(rows);
        for (g, c) in segments.iter_mut().zip(choices.iter_mut()) {
            let idx = g.slot as usize;
            if idx >= self.slots.len() {
                return Err(named_error("SlotOutOfRange"));
            }
            if !self.slots[idx].live || g.start != self.slots[idx].len(d) as u64 {
                return Err(named_error("PositionMismatch"));
            }
            let tokens = g.tokens;
            let parents = g.parents;
            let start = g.start;
            let draws = g.draws;
            let smp = g.sampling;
            let masks = g.masks;
            self.rows_of(
                idx,
                tokens,
                parents,
                start,
                draws,
                smp,
                c,
                Bits { rows: masks, from: 0 },
            )?;
        }
        Ok(())
    }

    /// `twin.zig:254  fn keep`.
    ///
    /// # Errors
    /// `NotAPath` when the path is not a parent chain.
    pub fn run_keep(&mut self, slot: u32, path: &[u32]) -> Result<(), Error> {
        let idx = slot as usize;
        if idx >= self.slots.len() {
            return Err(named_error("SlotOutOfRange"));
        }
        let d = self.model.dims.dim as usize;
        {
            let s = &self.slots[idx];
            for i in 0..path.len() {
                let r = path[i] as usize;
                if r >= s.parents.len()
                    || (r + 1).checked_mul(2 * d).is_none_or(|e| e > s.rows.len())
                    || (r + 1).checked_mul(d).is_none_or(|e| e > s.taps.len())
                {
                    return Err(named_error("NotAPath"));
                }
                if i > 0 {
                    let parent = i32::try_from(path[i - 1]).map_err(|_| named_error("NotAPath"))?;
                    if s.parents[r] != parent {
                        return Err(named_error("NotAPath"));
                    }
                }
            }
        }
        let base = self.slots[idx].base;
        {
            let s = &mut self.slots[idx];
            s.k.truncate(base * d);
            s.v.truncate(base * d);
            s.hist.truncate(base * d);
        }
        for &r in path {
            let ri = r as usize;
            let (key, val, tap) = {
                let s = &self.slots[idx];
                (
                    s.rows[ri * 2 * d..ri * 2 * d + d].to_vec(),
                    s.rows[ri * 2 * d + d..ri * 2 * d + 2 * d].to_vec(),
                    s.taps[ri * d..ri * d + d].to_vec(),
                )
            };
            let s = &mut self.slots[idx];
            s.k.extend_from_slice(&key);
            s.v.extend_from_slice(&val);
            s.hist.extend_from_slice(&tap);
        }
        self.refresh_mirror(idx);
        Ok(())
    }

    /// `twin.zig:270  pub fn drop`.
    pub fn drop(&mut self, slot: u32) {
        let idx = slot as usize;
        if idx >= self.slots.len() {
            return;
        }
        let d = self.model.dims.dim as usize;
        let base = self.slots[idx].base;
        let s = &mut self.slots[idx];
        s.k.truncate(base * d);
        s.v.truncate(base * d);
        s.hist.truncate(base * d);
        self.refresh_mirror(idx);
    }

    /// `twin.zig:277  fn taps`.
    #[must_use]
    pub fn run_taps(&self, slot: u32) -> Taps<'_> {
        let s = &self.slots[slot as usize];
        let d = self.model.dims.dim as usize;
        Taps {
            data: &s.taps,
            rows: (s.taps.len() / d) as u32,
            stride: d as u32,
            map: None,
        }
    }

    /// `twin.zig:283  fn history`.
    #[must_use]
    pub fn run_history(&self, slot: u32, start: u64, rows: u32) -> Option<Taps<'_>> {
        let s = &self.slots[slot as usize];
        let d = self.model.dims.dim as usize;
        let total = (s.hist.len() / d) as u64;
        let end = start.checked_add(u64::from(rows))?;
        if end > total {
            return None;
        }
        let lo = start as usize * d;
        let hi = end as usize * d;
        Some(Taps {
            data: &s.hist[lo..hi],
            rows,
            stride: d as u32,
            map: None,
        })
    }

    /// `twin.zig:292  pub fn committedTaps`.
    #[must_use]
    pub fn committed_taps(&self, slot: u32, pos: u64) -> Option<&[f32]> {
        let s = &self.slots[slot as usize];
        let d = self.model.dims.dim as usize;
        if pos >= (s.hist.len() / d) as u64 {
            return None;
        }
        let lo = pos as usize * d;
        Some(&s.hist[lo..lo + d])
    }

    /// `twin.zig:299  fn release`.
    pub fn run_release(&mut self, slot: u32) {
        if let Some(s) = self.slots.get_mut(slot as usize) {
            s.live = false;
        }
    }

    /// Target without `history`: plain-round rows are absorbed in their own
    /// round (`twin.zig:209  pub fn targetNoHistory`).
    pub fn target_no_history(&mut self) -> NoHistory<'_> {
        NoHistory(self)
    }

    /// The serial reference without lanes (`twin.zig:305  pub fn serial`):
    /// prompt, then one row a step, each drawn at its own position.
    ///
    /// # Errors
    /// The twin's window/prompt refusal.
    pub fn serial(
        &mut self,
        slot: u32,
        prompt: &[u32],
        n: usize,
        smp: Option<Sampling>,
        eos: Option<u32>,
    ) -> Result<Vec<u32>, Error> {
        let mut out = Vec::new();
        let mut tok = self.run_prefill(slot, prompt, smp, prompt.len() as u64)?;
        let mut no_rows: [LogprobRow; 0] = [];
        while out.len() < n {
            out.push(tok);
            if eos == Some(tok) {
                break;
            }
            let at: u64 = prompt.len() as u64 + out.len() as u64 - 1;
            let toks = [tok];
            let draws = [at + 1];
            let mut choice = vec![vec![0u32; 1]];
            let mut segs = [Segment {
                slot,
                start: at,
                tokens: &toks,
                parents: None,
                draws: &draws,
                sampling: smp,
                masks: &[],
                logprobs: None,
                logrows: &mut no_rows,
            }];
            self.run_window(&mut segs, &mut choice)?;
            tok = choice[0][0];
        }
        self.run_release(slot);
        Ok(out)
    }
}

impl Target for Twin {
    fn prefill(
        &mut self,
        slot: u32,
        ids: &[u32],
        sampling: Option<Sampling>,
        draw: u64,
    ) -> Result<u32, Error> {
        self.run_prefill(slot, ids, sampling, draw)
    }
    fn window(
        &mut self,
        segments: &mut [Segment<'_>],
        choices: &mut [Vec<u32>],
    ) -> Result<(), Error> {
        self.run_window(segments, choices)
    }
    fn keep(&mut self, slot: u32, path: &[u32]) -> Result<(), Error> {
        self.run_keep(slot, path)
    }
    fn taps(&self, slot: u32) -> Taps<'_> {
        self.run_taps(slot)
    }
    fn release(&mut self, slot: u32) {
        self.run_release(slot);
    }
    fn has_first_mask(&self) -> bool {
        true
    }
    fn first_mask(&mut self, slot: u32, bits: &[u32]) -> Result<(), Error> {
        self.run_first_mask(slot, bits);
        Ok(())
    }
    fn has_history(&self) -> bool {
        true
    }
    fn history(&self, slot: u32, start: u64, rows: u32) -> Option<Taps<'_>> {
        self.run_history(slot, start, rows)
    }
}

/// `twin.zig:208-211  targetNoHistory` wrapper.
pub struct NoHistory<'a>(pub &'a mut Twin);

impl Target for NoHistory<'_> {
    fn prefill(
        &mut self,
        slot: u32,
        ids: &[u32],
        sampling: Option<Sampling>,
        draw: u64,
    ) -> Result<u32, Error> {
        self.0.run_prefill(slot, ids, sampling, draw)
    }
    fn window(
        &mut self,
        segments: &mut [Segment<'_>],
        choices: &mut [Vec<u32>],
    ) -> Result<(), Error> {
        self.0.run_window(segments, choices)
    }
    fn keep(&mut self, slot: u32, path: &[u32]) -> Result<(), Error> {
        self.0.run_keep(slot, path)
    }
    fn taps(&self, slot: u32) -> Taps<'_> {
        self.0.run_taps(slot)
    }
    fn release(&mut self, slot: u32) {
        self.0.run_release(slot);
    }
    fn has_first_mask(&self) -> bool {
        true
    }
    fn first_mask(&mut self, slot: u32, bits: &[u32]) -> Result<(), Error> {
        self.0.run_first_mask(slot, bits);
        Ok(())
    }
}

fn map_dspark_err(e: draft_dspark::Error) -> Error {
    match e {
        draft_dspark::Error::MismatchedSamplingInputs => named_error("MismatchedSamplingInputs"),
        draft_dspark::Error::NoAllowedToken => named_error("NoAllowedToken"),
        draft_dspark::Error::Candidates => named_error("Candidates"),
    }
}

/// `twin.zig:330  pub const Drafter`.
pub struct Drafter {
    pub model: Arc<Model>,
    pub shape: Shape,
    pub rings: Vec<Vec<f32>>,
    pub tags: Vec<Vec<i64>>,
    pub w1: Vec<u16>,
    pub w2: Vec<u16>,
    pub cw: Vec<f32>,
    pub passes: u64,
    pub ingests: u64,
    pub check_ring: bool,
    stash_drafts: Vec<u32>,
    stash_conf: Vec<f32>,
    stash_cand: Vec<i32>,
    stash_base: Vec<f32>,
    pub stash_n: usize,
    pub begun: bool,
    pub async_pass: bool,
    pub committed: Option<Rc<RefCell<Vec<Vec<f32>>>>>,
}

impl Drafter {
    /// `twin.zig:350  pub fn init` (Rust infallible, shared weight `Arc`).
    #[must_use]
    pub fn new(twin: &Twin, slots: usize) -> Drafter {
        let dims = twin.model.dims;
        let v = dims.vocab as usize;
        let d = dims.dim as usize;
        let rank = dims.vocab.next_power_of_two();
        let shape = Shape {
            block: dims.block,
            noise: dims.vocab - 1,
            window: dims.window,
            rank,
            hidden: dims.dim,
            candidates: dims.vocab,
        };
        let ring = shape.ring() as usize;
        let rings = vec![vec![0.0f32; ring * d]; slots];
        let tags = vec![vec![-1i64; ring]; slots];
        let mut w1 = vec![0u16; v * rank as usize];
        for p in 0..v {
            w1[p * rank as usize + p] = to_bf16(1.0);
        }
        let mut w2 = vec![0u16; v * rank as usize];
        for id in 0..v {
            for r in 0..rank as usize {
                w2[id * rank as usize + r] = if r < v {
                    to_bf16(twin.model.bigram[r * v + id])
                } else {
                    0
                };
            }
        }
        let mut prng = Prng::new(dims.seed ^ 0x5eed);
        let cw: Vec<f32> = (0..d + rank as usize)
            .map(|_| prng.float_norm() * dims.conf)
            .collect();
        Drafter {
            model: Arc::clone(&twin.model),
            shape,
            rings,
            tags,
            w1,
            w2,
            cw,
            passes: 0,
            ingests: 0,
            check_ring: false,
            stash_drafts: vec![0u32; slots * shape.block as usize],
            stash_conf: vec![0.0f32; slots * shape.block as usize],
            stash_cand: vec![0i32; slots * shape.block as usize * v],
            stash_base: vec![0.0f32; slots * shape.block as usize * v],
            stash_n: 0,
            begun: false,
            async_pass: false,
            committed: Some(twin.history_mirror()),
        }
    }

    /// `twin.zig:389  pub fn markovHeads`.
    #[must_use]
    pub fn markov_heads(&self) -> Markov<'_> {
        Markov {
            w1: &self.w1,
            w2: &self.w2,
            rank: self.shape.rank,
            conf: Some(&self.cw),
        }
    }

    /// `twin.zig:393  pub fn pass` (sync pass: no begin/collect).
    pub fn pass(&mut self) -> &mut Self {
        self.async_pass = false;
        self
    }

    /// `twin.zig:398  pub fn passAsync` (pass with begin/collect).
    pub fn pass_async(&mut self) -> &mut Self {
        self.async_pass = true;
        self
    }

    /// `twin.zig:436  fn ingest` (copies taps rows into the rings).
    ///
    /// # Errors
    /// `PassBegun`, `TapOutOfRange` or `SlotOutOfRange`.
    pub fn run_ingest(
        &mut self,
        slot: u32,
        start: u64,
        taps: Taps<'_>,
        rows: &[u32],
    ) -> Result<(), Error> {
        if self.begun {
            return Err(named_error("PassBegun"));
        }
        let idx = slot as usize;
        if idx >= self.rings.len() || idx >= self.tags.len() {
            return Err(named_error("SlotOutOfRange"));
        }
        self.ingests += 1;
        let d = self.model.dims.dim as usize;
        let ring = self.shape.ring() as u64;
        for (i, &r) in rows.iter().enumerate() {
            if r >= taps.rows {
                return Err(named_error("TapOutOfRange"));
            }
            let pos = start + i as u64;
            let at = (pos % ring) as usize;
            let off = r as usize * taps.stride as usize;
            if off + d > taps.data.len() {
                return Err(named_error("TapOutOfRange"));
            }
            self.rings[idx][at * d..at * d + d].copy_from_slice(&taps.data[off..off + d]);
            self.tags[idx][at] = pos as i64;
        }
        Ok(())
    }

    /// `twin.zig:451  fn reset` (clears the slot's tags, leaves rings).
    pub fn run_reset(&mut self, slot: u32) {
        if let Some(t) = self.tags.get_mut(slot as usize) {
            t.fill(-1);
        }
    }

    /// `twin.zig:408  fn begin`.
    ///
    /// # Errors
    /// `PassBegun`, `TooManySlots` or the proposal failure.
    pub fn run_begin(&mut self, asks: &[Ask]) -> Result<(), Error> {
        if !self.async_pass {
            return Err(named_error("NoPieces"));
        }
        if self.begun {
            return Err(named_error("PassBegun"));
        }
        let b = self.shape.block as usize;
        let v = self.model.dims.vocab as usize;
        if asks.len() > 16 || asks.len() * b > self.stash_drafts.len() {
            return Err(named_error("TooManySlots"));
        }
        let n = asks.len();
        let committed_rc = self.committed.clone();
        let guard = committed_rc.as_ref().map(|r| r.borrow());
        let committed = if self.check_ring {
            guard.as_deref().map(|g| g.as_slice())
        } else {
            None
        };
        {
            let Drafter {
                model,
                shape,
                rings,
                tags,
                w1,
                w2,
                cw,
                passes,
                stash_drafts,
                stash_conf,
                stash_cand,
                stash_base,
                ..
            } = self;
            let mut rem_drafts = stash_drafts.as_mut_slice();
            let mut rem_conf = stash_conf.as_mut_slice();
            let mut rem_cand = stash_cand.as_mut_slice();
            let mut rem_base = stash_base.as_mut_slice();
            let mut props: Vec<Proposal<'_>> = Vec::with_capacity(n);
            for _ in 0..n {
                let (drafts, rd) = rem_drafts.split_at_mut(b);
                rem_drafts = rd;
                let (conf, rc) = rem_conf.split_at_mut(b);
                rem_conf = rc;
                let (cand, rca) = rem_cand.split_at_mut(b * v);
                rem_cand = rca;
                let (base, rba) = rem_base.split_at_mut(b * v);
                rem_base = rba;
                props.push(Proposal {
                    drafts,
                    conf,
                    cand: Some(cand),
                    base: Some(base),
                });
            }
            propose_inner(
                model,
                *shape,
                w1,
                w2,
                cw,
                rings,
                tags,
                false,
                passes,
                committed,
                asks,
                &mut props,
            )?;
        }
        self.stash_n = n;
        self.begun = true;
        Ok(())
    }

    /// `twin.zig:419  fn collect`.
    ///
    /// # Errors
    /// `NoPassBegun` on a mismatched begun pass or output count.
    pub fn run_collect(&mut self, out: &mut [Proposal<'_>]) -> Result<(), Error> {
        if !self.async_pass {
            return Err(named_error("NoPieces"));
        }
        if !self.begun || out.len() != self.stash_n {
            return Err(named_error("NoPassBegun"));
        }
        let b = self.shape.block as usize;
        let v = self.model.dims.vocab as usize;
        for o in out.iter() {
            if o.drafts.len() > b
                || o.conf.len() > b
                || o.cand.as_deref().is_some_and(|c| c.len() > b * v)
                || o.base.as_deref().is_some_and(|x| x.len() > b * v)
            {
                return Err(named_error("OutputTooLong"));
            }
        }
        self.begun = false;
        for (i, o) in out.iter_mut().enumerate() {
            let dl = o.drafts.len().min(b);
            o.drafts[..dl].copy_from_slice(&self.stash_drafts[i * b..i * b + dl]);
            let cl = o.conf.len().min(b);
            o.conf[..cl].copy_from_slice(&self.stash_conf[i * b..i * b + cl]);
            if let Some(c) = o.cand.as_deref_mut() {
                let n = c.len().min(b * v);
                c[..n].copy_from_slice(&self.stash_cand[i * b * v..i * b * v + n]);
            }
            if let Some(bs) = o.base.as_deref_mut() {
                let n = bs.len().min(b * v);
                bs[..n].copy_from_slice(&self.stash_base[i * b * v..i * b * v + n]);
            }
        }
        Ok(())
    }

    /// `twin.zig:459  fn propose`.
    ///
    /// # Errors
    /// `PassBegun`, `RingStale`, `RingWrong` or the chain/sampler refusal.
    pub fn run_propose(&mut self, asks: &[Ask], out: &mut [Proposal<'_>]) -> Result<(), Error> {
        let committed_rc = self.committed.clone();
        let guard = committed_rc.as_ref().map(|r| r.borrow());
        let committed = if self.check_ring {
            guard.as_deref().map(|g| g.as_slice())
        } else {
            None
        };
        propose_inner(
            &self.model,
            self.shape,
            &self.w1,
            &self.w2,
            &self.cw,
            &self.rings,
            &self.tags,
            self.begun,
            &mut self.passes,
            committed,
            asks,
            out,
        )
    }
}

impl Pass for Drafter {
    fn ingest(
        &mut self,
        slot: u32,
        start: u64,
        taps: Taps<'_>,
        rows: &[u32],
    ) -> Result<(), Error> {
        self.run_ingest(slot, start, taps, rows)
    }
    fn propose(&mut self, asks: &[Ask], out: &mut [Proposal<'_>]) -> Result<(), Error> {
        self.run_propose(asks, out)
    }
    fn reset(&mut self, slot: u32) {
        self.run_reset(slot);
    }
    fn markov(&self) -> Option<Markov<'_>> {
        Some(self.markov_heads())
    }
    fn has_begin(&self) -> bool {
        self.async_pass
    }
    fn begin(&mut self, asks: &[Ask]) -> Result<(), Error> {
        self.run_begin(asks)
    }
    fn has_collect(&self) -> bool {
        self.async_pass
    }
    fn collect(&mut self, out: &mut [Proposal<'_>]) -> Result<(), Error> {
        self.run_collect(out)
    }
}

#[allow(clippy::too_many_arguments, reason = "mirrors upstream propose core fields")]
fn propose_inner(
    model: &Model,
    shape: Shape,
    w1: &[u16],
    w2: &[u16],
    cw: &[f32],
    rings: &[Vec<f32>],
    tags: &[Vec<i64>],
    begun: bool,
    passes: &mut u64,
    committed: Option<&[Vec<f32>]>,
    asks: &[Ask],
    out: &mut [Proposal<'_>],
) -> Result<(), Error> {
    if begun {
        return Err(named_error("PassBegun"));
    }
    let d = model.dims.dim as usize;
    let n = shape.block as usize;
    let v = model.dims.vocab as usize;
    let ring = u64::from(shape.ring());
    if asks.len() != out.len() {
        return Err(named_error("ShortOutput"));
    }
    *passes += 1;
    let markov = Markov {
        w1,
        w2,
        rank: shape.rank,
        conf: Some(cw),
    };
    for (ask, o) in asks.iter().zip(out.iter_mut()) {
        let slot = ask.slot as usize;
        if slot >= rings.len() || slot >= tags.len() {
            return Err(named_error("SlotOutOfRange"));
        }
        let ctx = Context::of(shape, ask.start, 0);
        let ctx_n = ctx.count as usize;
        let mut kbuf = vec![0.0f32; ctx_n * 2 * d];
        for i in 0..ctx_n {
            let pos = ctx.first + i as u64;
            let idx = (pos % ring) as usize;
            if tags[slot][idx] != pos as i64 {
                return Err(named_error("RingStale"));
            }
            let row = &rings[slot][idx * d..idx * d + d];
            if let Some(c) = committed {
                let ok = c
                    .get(slot)
                    .and_then(|h| {
                        let lo = pos as usize * d;
                        if lo + d <= h.len() {
                            Some(&h[lo..lo + d])
                        } else {
                            None
                        }
                    })
                    .is_some_and(|h| h == row);
                if !ok {
                    return Err(named_error("RingWrong"));
                }
            }
            let mut kk = vec![0.0f32; d];
            let mut vv = vec![0.0f32; d];
            project_into(d, &model.wk, row, &mut kk);
            project_into(d, &model.wv, row, &mut vv);
            kbuf[i * 2 * d..i * 2 * d + d].copy_from_slice(&kk);
            kbuf[i * 2 * d + d..i * 2 * d + 2 * d].copy_from_slice(&vv);
        }
        let mut ids = vec![0u32; n];
        block_ids(shape, ask.anchor, &mut ids);
        let mut xs = vec![0.0f32; n * d];
        let mut ks = vec![0.0f32; n * d];
        let mut vs = vec![0.0f32; n * d];
        for i in 0..n {
            input_into(
                &model.dims,
                &model.emb,
                ids[i],
                ask.start + i as u64,
                &mut xs[i * d..i * d + d],
            );
            let xrow = xs[i * d..i * d + d].to_vec();
            project_into(d, &model.wk, &xrow, &mut ks[i * d..i * d + d]);
            project_into(d, &model.wv, &xrow, &mut vs[i * d..i * d + d]);
        }
        let mut hid = vec![0.0f32; n * d];
        let mut cand = vec![0i32; n * v];
        let mut base = vec![0.0f32; n * v];
        let keys: Vec<&[f32]> = (0..ctx_n)
            .map(|i| &kbuf[i * 2 * d..i * 2 * d + d])
            .chain((0..n).map(|i| &ks[i * d..i * d + d]))
            .collect();
        let vals: Vec<&[f32]> = (0..ctx_n)
            .map(|i| &kbuf[i * 2 * d + d..i * 2 * d + 2 * d])
            .chain((0..n).map(|i| &vs[i * d..i * d + d]))
            .collect();
        for i in 0..n {
            let mut q = vec![0.0f32; d];
            project_into(d, &model.wq, &xs[i * d..i * d + d], &mut q);
            let h = &mut hid[i * d..i * d + d];
            h.copy_from_slice(&xs[i * d..i * d + d]);
            attend_into(d, &q, &keys, &vals, h);
            let row = &mut base[i * v..i * v + v];
            row.fill(0.0);
            for (j, &hi) in hid[i * d..i * d + d].iter().enumerate() {
                for kk in 0..v {
                    row[kk] += hi * model.wo[j * v + kk];
                }
            }
            for (id, c) in cand[i * v..i * v + v].iter_mut().enumerate() {
                *c = id as i32;
            }
        }
        if let Some(c) = o.cand.as_deref_mut() {
            if c.len() < n * v {
                return Err(named_error("ShortOutput"));
            }
            c[..n * v].copy_from_slice(&cand);
        }
        if let Some(b) = o.base.as_deref_mut() {
            if b.len() < n * v {
                return Err(named_error("ShortOutput"));
            }
            b[..n * v].copy_from_slice(&base);
        }
        if o.drafts.len() < n || o.conf.len() < n {
            return Err(named_error("ShortOutput"));
        }
        chain(
            &markov,
            &cand,
            &base,
            v,
            ask.anchor,
            ask.params,
            Some(&hid),
            &mut o.drafts[..n],
            &mut o.conf[..n],
        )
        .map_err(map_dspark_err)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::draft_iface::{Pass, Target};
    use crate::draft_dspark::{to_bf16, Params};
    use tensorfold_lanes::sampling::Sampling;

    /// Port-added: prefill/first-mask/live, serial/eos, window tree/masks,
    /// keep/not-a-path/drop, tap/history and NoHistory wrapper.
    #[test]
    fn twin_windows_keep_drop_history_masks_and_no_history() {
        let dims = Dims::default();
        let mut t = Twin::new(dims, 2);
        assert!(Target::masks(&t));
        assert!(Target::keeps_history(&t));
        assert!(!Target::keeps_history(&t.target_no_history()));
        assert!(Target::masks(&t.target_no_history()));
        assert!(t.slots[0].is_empty(dims.dim as usize));

        // first_mask masks the prefill's last row: only token 5 allowed
        Target::first_mask(&mut t, 0, &[1u32 << 5]).unwrap();
        let tok = t.run_prefill(0, &[1], None, 1).unwrap();
        assert_eq!(5, tok);
        assert!(t.slots[0].first.is_empty());
        assert!(t.slots[0].live);
        assert!(t.run_prefill(0, &[2], None, 1).unwrap_err().to_string().contains("SlotLive"));

        let taps = t.run_taps(0);
        assert_eq!(16, taps.stride);
        assert_eq!(1, taps.rows);
        assert_eq!(16, taps.data.len());
        let h = t.run_history(0, 0, 1).unwrap();
        assert_eq!(taps.data, h.data);
        assert!(t.run_history(0, 1, 1).is_none());
        assert_eq!(Some(taps.data), t.committed_taps(0, 0));
        assert!(t.committed_taps(0, 1).is_none());
        let noh = NoHistory(&mut t);
        assert!(Target::history(&noh, 0, 0, 1).is_none());
        assert!(!Target::keeps_history(&noh));

        // serial with n and eos (greedy), released afterwards
        let seq = t.serial(1, &[1, 2, 3], 4, None, None).unwrap();
        assert_eq!(4, seq.len());
        assert!(!t.slots[1].live);
        let first = t.serial(1, &[1, 2, 3], 1, None, None).unwrap();
        let stopped = t.serial(1, &[1, 2, 3], 10, None, Some(first[0])).unwrap();
        assert_eq!(vec![first[0]], stopped);

        // sampled serial is deterministic for equal sampling and in vocab
        let smp = Sampling {
            seed: 7,
            temperature: 0.8,
            top_k: 8,
            top_p: 0.9,
            min_p: 0.05,
        };
        let a = t.serial(1, &[4, 5], 5, Some(smp), None).unwrap();
        let b = t.serial(1, &[4, 5], 5, Some(smp), None).unwrap();
        assert_eq!(a, b);
        assert!(a.iter().all(|&x| x < dims.vocab));

        // window with parents tree + per-row masks (row 1 allows only token 9)
        t.run_release(0);
        let base_windows = t.windows;
        let base_rows = t.rows;
        let base_trees = t.trees;
        let mut no_rows: [LogprobRow; 0] = [];
        let p0 = t.run_prefill(0, &[3, 4], None, 2).unwrap();
        let start = 2u64;
        let toks = [p0, 7u32];
        let draws = [start + 2, start + 3];
        let parents = [-1i32, 0];
        let masks = [u32::MAX, 1u32 << 9];
        let mut choices = vec![vec![0u32; 2]];
        let mut segs = [Segment {
            slot: 0,
            start,
            tokens: &toks,
            parents: Some(&parents),
            draws: &draws,
            sampling: None,
            masks: &masks,
            logprobs: None,
            logrows: &mut no_rows,
        }];
        t.run_window(&mut segs, &mut choices).unwrap();
        assert_eq!(9, choices[0][1]);
        assert_eq!(base_trees + 1, t.trees);
        assert!(t.widest >= 2);
        assert_eq!(base_windows + 2, t.windows);
        assert_eq!(base_rows + 4, t.rows);

        // keep chain path [0, 1]: parents[1] == 0; commits two rows
        t.run_keep(0, &[0, 1]).unwrap();
        assert_eq!(4, t.slots[0].len(16));
        assert!(t.run_keep(0, &[1, 0]).unwrap_err().to_string().contains("NotAPath"));
        assert_eq!(4, t.slots[0].len(16));
        assert!(t.committed_taps(0, 3).is_some());
        t.drop(0);
        // base was the committed rows before the window (2): drop removes the kept window rows
        assert_eq!(2, t.slots[0].len(16));
        assert!(t.committed_taps(0, 1).is_some());
        assert!(t.committed_taps(0, 2).is_none());
        // window start position mismatch
        let mut c2 = vec![vec![0u32; 1]];
        let tok = [1u32];
        let d2 = [99u64];
        let mut s2 = [Segment {
            slot: 0,
            start: 99,
            tokens: &tok,
            parents: None,
            draws: &d2,
            sampling: None,
            masks: &[],
            logprobs: None,
            logrows: &mut no_rows,
        }];
        assert!(t.run_window(&mut s2, &mut c2).unwrap_err().to_string().contains("PositionMismatch"));

        // Target trait path works via &mut Twin and empty-prompt refusal
        assert!(Target::prefill(&mut t, 0, &[], None, 0).is_err());
        let mut t2 = Twin::new(dims, 1);
        let p = Target::prefill(&mut t2, 0, &[2], None, 1).unwrap();
        assert!(p < dims.vocab);
        let hist_stride = Target::history(&t2, 0, 0, 1).unwrap().stride;
        Target::release(&mut t2, 0);
        assert!(!t2.slots[0].live);
        assert_eq!(16, hist_stride);
    }

    /// Port-added: deterministic weights, math helpers, choose tie-break and
    /// logits bigram/head behavior.
    #[test]
    fn twin_weights_math_and_choose() {
        let dims = Dims::default();
        let t = Twin::new(dims, 1);
        assert_eq!(dims.vocab as usize * dims.dim as usize, t.model.emb.len());
        assert_eq!(dims.vocab as usize * dims.vocab as usize, t.model.bigram.len());
        // equal seeds produce equal weights; different seeds differ
        let t2 = Twin::new(dims, 1);
        assert_eq!(t.model.emb, t2.model.emb);
        let t3 = Twin::new(Dims { seed: 2, ..dims }, 1);
        assert_ne!(t.model.emb, t3.model.emb);
        // weights are finite and scaled roughly by scale
        assert!(t.model.emb.iter().all(|x| x.is_finite()));
        assert!(t.model.wo.iter().all(|x| x.abs() < 2.0));

        let mut x = vec![0.0f32; 16];
        t.input(3, 5, &mut x);
        let d = dims.dim as usize;
        let pos = 5u64;
        for j in 0..d {
            let want =
                t.model.emb[3 * d + j] + 0.5 * ((pos % 4096) as f32 / (j + 1) as f32).sin();
            assert_eq!(want, x[j]);
        }
        // project: identity-like weights through manual accumulation order
        let mut id = vec![0.0f32; d * d];
        for i in 0..d {
            id[i * d + i] = 1.0;
        }
        let mut out = vec![0.0f32; d];
        t.project(&id, &x, &mut out);
        assert_eq!(x, out);
        // attend single key returns value added to initial h
        let q = vec![1.0f32; d];
        let k = vec![0.5f32; d];
        let v = vec![2.0f32; d];
        let mut h = vec![1.0f32; d];
        t.attend(&q, &[&k], &[&v], &mut h);
        for (j, &hj) in h.iter().enumerate() {
            assert!((hj - 3.0).abs() < 1e-5, "h[{j}]={hj}");
        }
        // zero-head twin logits are exactly the prev row's bigram
        let zb = Twin::new(Dims { head: 0.0, ..dims }, 1);
        let mut logits = vec![0.0f32; dims.vocab as usize];
        zb.logits(&x, 2, &mut logits);
        assert_eq!(&zb.model.bigram[2 * dims.vocab as usize..3 * dims.vocab as usize], &logits[..]);
        // greedy chooses lowest id on ties; sampled returns allowed id
        let row = [0.0f32; 4];
        assert_eq!(0, t.choose(&row, 1, None).unwrap());
        let row2 = [-1.0f32, 3.0, 3.0, 1.0];
        assert_eq!(1, t.choose(&row2, 1, None).unwrap());
        let smp = Sampling {
            seed: 11,
            temperature: 1.0,
            top_k: 3,
            top_p: 1.0,
            min_p: 0.0,
        };
        let pick = t.choose(&row2, 7, Some(smp)).unwrap();
        assert!(pick == 1 || pick == 2 || pick == 3);
        let all_nan = [f32::NEG_INFINITY; 4];
        assert_eq!(0, t.choose(&all_nan, 7, None).unwrap());
    }

    /// Port-added: drafter construction, ring ingestion/catch-up, propose,
    /// begin/collect agreement and error paths.
    #[test]
    #[allow(clippy::drop_non_drop)]
    fn drafter_propose_begin_collect_ingest_and_errors() {
        let dims = Dims::default();
        let mut t = Twin::new(dims, 1);
        let mut d = Drafter::new(&t, 2);
        let v = dims.vocab as usize;
        let rank = 64usize;
        assert_eq!(5, d.shape.block);
        assert_eq!(47, d.shape.noise);
        assert_eq!(16, d.shape.window);
        assert_eq!(64, d.shape.rank);
        assert_eq!(16, d.shape.hidden);
        assert_eq!(48, d.shape.candidates);
        assert_eq!(32, d.shape.ring());
        assert_eq!(32, d.tags[0].len());
        assert_eq!(32, d.rings[0].len() / 16);
        assert!(d.tags[0].iter().all(|&x| x == -1));
        // w1 one-hot bf16(1.0); w2 transposed bigram in bf16
        for p in 0..v {
            assert_eq!(0x3f80, d.w1[p * rank + p]);
        }
        for id in 0..v {
            for r in 0..rank {
                let want = if r < v {
                    to_bf16(t.model.bigram[r * v + id])
                } else {
                    0
                };
                assert_eq!(want, d.w2[id * rank + r]);
            }
        }
        let heads = d.markov_heads();
        assert_eq!(64, heads.rank);
        assert!(heads.conf.is_some());
        // bias is bf16-quantized bigram entry
        let b = heads.bias(1, 2);
        assert!((b - t.model.bigram[v + 2]).abs() < 0.05);

        // prefill + ingest prompt taps (identity rows)
        let prompt = [1u32, 2, 3];
        let first = t.run_prefill(0, &prompt, None, 3).unwrap();
        let hist = t.run_history(0, 0, 3).unwrap();
        d.run_ingest(0, 0, hist, &[0, 1, 2]).unwrap();
        assert_eq!(1, d.ingests);
        assert_eq!(0, d.tags[0][0]);
        assert_eq!(2, d.tags[0][2]);
        // TapOutOfRange on row >= taps.rows
        assert!(d.run_ingest(0, 3, hist, &[3]).unwrap_err().to_string().contains("TapOutOfRange"));

        // propose once
        let ask = Ask {
            slot: 0,
            anchor: first,
            start: 3,
            params: Params::of(None, 3),
        };
        let mut drafts = [0u32; 5];
        let mut conf = [0.0f32; 5];
        let mut cand = vec![0i32; 5 * v];
        let mut base = vec![0.0f32; 5 * v];
        let mut out = [Proposal {
            drafts: &mut drafts,
            conf: &mut conf,
            cand: Some(&mut cand),
            base: Some(&mut base),
        }];
        d.run_propose(&[ask], &mut out).unwrap();
        drop(out);
        assert_eq!(1, d.passes);
        assert!(drafts.iter().all(|&x| (x as usize) < v));
        assert!(conf.iter().all(|x| x.is_finite()));
        // cand rows are 0..v per draft row
        for r in 0..5 {
            for id in 0..v {
                assert_eq!(id as i32, cand[r * v + id]);
            }
        }
        assert!(base.iter().all(|x| x.is_finite()));
        let d1 = drafts;
        let c1: Vec<f32> = conf.to_vec();
        let cand1 = cand.clone();
        let base1 = base.clone();

        // async begin/collect agrees with sync propose and guards begun work
        d.pass_async();
        assert!(Pass::has_begin(&d));
        assert!(Pass::has_collect(&d));
        d.run_begin(&[ask]).unwrap();
        assert!(d.begun);
        assert_eq!(1, d.stash_n);
        let mut db = [0u32; 5];
        let mut cb = [0.0f32; 5];
        let mut ob = [Proposal {
            drafts: &mut db,
            conf: &mut cb,
            cand: None,
            base: None,
        }];
        assert!(d.run_propose(&[ask], &mut ob).unwrap_err().to_string().contains("PassBegun"));
        drop(ob);
        assert!(d.run_ingest(0, 0, hist, &[0]).unwrap_err().to_string().contains("PassBegun"));
        let mut empty: [Proposal<'_>; 0] = [];
        assert!(d.run_collect(&mut empty).unwrap_err().to_string().contains("NoPassBegun"));
        let mut drafts2 = [0u32; 5];
        let mut conf2 = [0.0f32; 5];
        let mut cand2 = vec![0i32; 5 * v];
        let mut base2 = vec![0.0f32; 5 * v];
        let mut out2 = [Proposal {
            drafts: &mut drafts2,
            conf: &mut conf2,
            cand: Some(&mut cand2),
            base: Some(&mut base2),
        }];
        d.run_collect(&mut out2).unwrap();
        drop(out2);
        assert!(!d.begun);
        assert_eq!(d1, drafts2);
        assert_eq!(c1, conf2);
        assert_eq!(cand1, cand2);
        assert_eq!(base1, base2);
        // collect without begin fails (re-borrow output after the successful collect)
        let mut drafts2b = [0u32; 5];
        let mut conf2b = [0.0f32; 5];
        let mut out2b = [Proposal {
            drafts: &mut drafts2b,
            conf: &mut conf2b,
            cand: None,
            base: None,
        }];
        assert!(d.run_collect(&mut out2b).unwrap_err().to_string().contains("NoPassBegun"));
        // begin twice fails
        d.run_begin(&[ask]).unwrap();
        assert!(d.run_begin(&[ask]).unwrap_err().to_string().contains("PassBegun"));
        d.run_collect(&mut out2b).unwrap();

        // sync pass methods work after collect
        d.pass();
        assert!(!Pass::has_begin(&d));
        let mut drafts3 = [0u32; 5];
        let mut conf3 = [0.0f32; 5];
        let mut out3 = [Proposal {
            drafts: &mut drafts3,
            conf: &mut conf3,
            cand: None,
            base: None,
        }];
        d.run_propose(&[ask], &mut out3).unwrap();
        drop(out3);
        assert_eq!(4, d.passes);
        assert_eq!(d1, drafts3);

        // sync pass lacks begin/collect slots
        let asks3 = [ask, ask, ask];
        let mut ds = [0u32; 5];
        let mut cs = [0.0f32; 5];
        let mut os = [Proposal {
            drafts: &mut ds,
            conf: &mut cs,
            cand: None,
            base: None,
        }];
        assert!(d.run_begin(&asks3).unwrap_err().to_string().contains("NoPieces"));
        assert!(d.run_collect(&mut os).unwrap_err().to_string().contains("NoPieces"));

        // async pass: TooManySlots 3 asks on 2-slot stash (15 > 10), and >16 asks
        d.pass_async();
        assert!(d.run_begin(&asks3).unwrap_err().to_string().contains("TooManySlots"));
        let many = vec![ask; 17];
        assert!(d.run_begin(&many).unwrap_err().to_string().contains("TooManySlots"));

        // check_ring mismatch -> RingWrong; then matching mirror works; oversize collect refuses
        d.check_ring = true;
        d.committed = Some(Rc::new(RefCell::new(vec![vec![0.0f32; 16]])));
        let mut drafts3b = [0u32; 5];
        let mut conf3b = [0.0f32; 5];
        let mut out3b = [Proposal {
            drafts: &mut drafts3b,
            conf: &mut conf3b,
            cand: None,
            base: None,
        }];
        assert!(d.run_propose(&[ask], &mut out3b).unwrap_err().to_string().contains("RingWrong"));
        d.committed = Some(t.history_mirror());
        d.run_propose(&[ask], &mut out3b).unwrap();
        // collect rejects output slices longer than one block before clearing begun
        d.run_begin(&[ask]).unwrap();
        let mut long_d = [0u32; 6];
        let mut long_c = [0.0f32; 5];
        let mut long_out = [Proposal {
            drafts: &mut long_d,
            conf: &mut long_c,
            cand: None,
            base: None,
        }];
        assert!(d.run_collect(&mut long_out).unwrap_err().to_string().contains("OutputTooLong"));
        assert!(d.begun);
        let mut drafts2c = [0u32; 5];
        let mut conf2c = [0.0f32; 5];
        let mut out2c = [Proposal {
            drafts: &mut drafts2c,
            conf: &mut conf2c,
            cand: None,
            base: None,
        }];
        d.run_collect(&mut out2c).unwrap();
        drop(out2c);
        d.committed = None;
        d.check_ring = false;
        d.run_reset(0);
        assert!(d.tags[0].iter().all(|&x| x == -1));
        assert!(d.run_propose(&[ask], &mut out3b).unwrap_err().to_string().contains("RingStale"));

        // fresh slot with no tags also RingStale
        let ask1 = Ask {
            slot: 1,
            anchor: 0,
            start: 3,
            ..ask
        };
        let mut drafts4 = [0u32; 5];
        let mut conf4 = [0.0f32; 5];
        let mut out4 = [Proposal {
            drafts: &mut drafts4,
            conf: &mut conf4,
            cand: None,
            base: None,
        }];
        assert!(d.run_propose(&[ask1], &mut out4).unwrap_err().to_string().contains("RingStale"));
        drop(out4);
        // slot out of range on ingest
        assert!(d.run_ingest(9, 0, hist, &[0]).unwrap_err().to_string().contains("SlotOutOfRange"));
        // sampling path in propose
        let smp = Sampling {
            seed: 9,
            temperature: 0.9,
            top_k: 6,
            top_p: 0.95,
            min_p: 0.01,
        };
        let hist2 = {
            t.run_release(0);
            let first2 = t.run_prefill(0, &prompt, Some(smp), 3).unwrap();
            let h2 = t.run_history(0, 0, 3).unwrap();
            d.run_ingest(0, 0, h2, &[0, 1, 2]).unwrap();
            let ask2 = Ask {
                slot: 0,
                anchor: first2,
                start: 3,
                params: Params::of(Some(smp), 3),
            };
            let mut out5 = [Proposal {
                drafts: &mut drafts4,
                conf: &mut conf4,
                cand: None,
                base: None,
            }];
            d.run_propose(&[ask2], &mut out5).unwrap();
            drop(out5);
            (first2, ask2)
        };
        assert!((hist2.0 as usize) < v);
        assert!(drafts4.iter().all(|&x| (x as usize) < v));
        assert_eq!(Some(64), Pass::markov(&d).map(|m| m.rank));
    }
}
