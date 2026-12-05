//! A small model split by heads (tensor parallel) and expert groups
//! (expert parallel) for the cluster's exactness tests.
//!
//! Port of `zig/src/cluster/toy.zig` (332 lines). The rank's caches are
//! the port's owned Vecs keyed in a HashMap; the exchange walks ride the
//! port's trait.

use crate::canon;
use crate::exchange::{self, Exchange, ExchangeError, MAX_RANKS};
use crate::round::Row;
use std::collections::HashMap;

/// The toy model's dimensions (upstream toy.zig:9 Dims — the defaults as
/// `Default`).
#[derive(Clone, Copy, Debug)]
pub struct Dims {
    pub d: u32,
    pub heads: u32,
    pub hd: u32,
    pub layers: u32,
    pub experts: u32,
    pub top_k: u32,
    pub inter: u32,
    pub vocab: u32,
    pub groups: u32,
}

impl Default for Dims {
    fn default() -> Dims {
        Dims {
            d: 16,
            heads: 8,
            hd: 4,
            layers: 2,
            experts: 16,
            top_k: 2,
            inter: 8,
            vocab: 97,
            groups: 8,
        }
    }
}

/// Weights every rank reads from (each uses only its heads, experts and
/// vocabulary rows) (upstream toy.zig:22 Weights).
pub struct Weights {
    pub dims: Dims,
    pub embed: Vec<f32>,
    pub wq: Vec<f32>,
    pub wk: Vec<f32>,
    pub wv: Vec<f32>,
    pub wo: Vec<f32>,
    pub router: Vec<f32>,
    pub up: Vec<f32>,
    pub down: Vec<f32>,
    pub head: Vec<f32>,
}

impl Weights {
    /// Magnitudes vary by head and expert, so a different summation order
    /// shows up in the bits (upstream toy.zig:35 init — the port's
    /// splitmix stand-in for the prng, the same block scaling).
    pub fn init(dims: Dims, seed: u64) -> Weights {
        let mut state = seed;
        let mut next = move || {
            state = state.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
        };
        let d = dims;
        let hdd = (d.hd * d.d) as usize;
        let mut fill = |n: usize, block: usize| -> Vec<f32> {
            let mut out = vec![0f32; n];
            let mut scale = 1f32;
            for (i, v) in out.iter_mut().enumerate() {
                if i % block == 0 {
                    scale = 10f32.powf((next() - 0.5) as f32 * 2.5);
                }
                *v = (next() - 0.5) as f32 * scale;
            }
            out
        };
        Weights {
            dims: d,
            embed: fill((d.vocab * d.d) as usize, d.d as usize),
            wq: fill(d.layers as usize * d.heads as usize * hdd, hdd),
            wk: fill(d.layers as usize * d.heads as usize * hdd, hdd),
            wv: fill(d.layers as usize * d.heads as usize * hdd, hdd),
            wo: fill(d.layers as usize * d.heads as usize * hdd, hdd),
            router: fill(
                d.layers as usize * d.experts as usize * d.d as usize,
                d.experts as usize * d.d as usize,
            ),
            up: fill(
                d.layers as usize * d.experts as usize * d.inter as usize * d.d as usize,
                d.inter as usize * d.d as usize,
            ),
            down: fill(
                d.layers as usize * d.experts as usize * d.d as usize * d.inter as usize,
                d.d as usize * d.inter as usize,
            ),
            head: fill((d.vocab * d.d) as usize, (d.vocab * d.d) as usize),
        }
    }
}

fn dot(x: &[f32], y: &[f32]) -> f32 {
    x.iter().zip(y.iter()).map(|(p, q)| p * q).sum()
}

fn rmsnorm(x: &[f32], out: &mut [f32]) {
    let ss: f32 = x.iter().map(|v| v * v).sum();
    let inv = 1.0 / (ss / x.len() as f32 + 1e-5).sqrt();
    for (v, o) in x.iter().zip(out.iter_mut()) {
        *o = v * inv;
    }
}

/// One rank's shard: its heads' caches per slot, its expert groups, its
/// vocabulary rows (upstream toy.zig:80 Rank — the port's caches ride
/// the owned HashMap).
pub struct Rank<'w> {
    pub w: &'w Weights,
    pub me: u32,
    pub n: u32,
    pub heads: canon::Range,
    pub groups: canon::Range,
    pub vocab: canon::Range,
    vocabs: Vec<canon::Range>,
    /// The control: sum this rank's slices left to right, then ranks in
    /// order (depends on the rank count).
    pub naive: bool,
    /// Sums as reduce-scatter then all-gather instead of one-shot (the
    /// same canonical tree).
    pub split_sums: bool,
    /// Attention by streams: a slot's owner runs every head of its rows
    /// and keeps its caches; rows are then all-gathered.
    pub by_streams: bool,
    /// Every expert split by its intermediate columns (8 slices) instead
    /// of whole experts by groups.
    pub split_experts: bool,
    pub slices: canon::Range,
    caches: HashMap<u32, Vec<Vec<f32>>>,
}

impl<'w> Rank<'w> {
    pub fn init(w: &'w Weights, me: u32, n: u32) -> Rank<'w> {
        let ones = vec![1u64; n as usize];
        let mut heads = [canon::Range::default(); MAX_RANKS];
        let mut groups = [canon::Range::default(); MAX_RANKS];
        let mut vocabs = vec![canon::Range::default(); n as usize];
        let mut slices = [canon::Range::default(); MAX_RANKS];
        canon::partition(w.dims.heads, &ones, &mut heads[..n as usize]);
        canon::partition(w.dims.groups, &ones, &mut groups[..n as usize]);
        canon::partition(w.dims.vocab, &ones, &mut vocabs);
        canon::partition(w.dims.inter, &ones, &mut slices[..n as usize]);
        Rank {
            w,
            me,
            n,
            heads: heads[me as usize],
            groups: groups[me as usize],
            vocab: vocabs[me as usize],
            vocabs,
            naive: false,
            split_sums: false,
            by_streams: false,
            split_experts: false,
            slices: slices[me as usize],
            caches: HashMap::new(),
        }
    }

    fn cache(&mut self, slot: u32, layer: u32, head: u32) -> &mut Vec<f32> {
        let d = self.w.dims;
        let lists = self
            .caches
            .entry(slot)
            .or_insert_with(|| vec![Vec::new(); (d.layers * d.heads) as usize]);
        &mut lists[(layer * d.heads + head) as usize]
    }

    pub fn keep(&mut self, slot: u32, len: u32) {
        if let Some(lists) = self.caches.get_mut(&slot) {
            for l in lists.iter_mut() {
                let keep = len as usize * 2 * self.w.dims.hd as usize;
                if l.len() > keep {
                    l.truncate(keep);
                }
            }
        }
    }

    pub fn release(&mut self, slot: u32) {
        self.caches.remove(&slot);
    }

    /// This rank's share of one round; the leader (rank 0) receives every
    /// sampled row's full logits in `logits` (upstream toy.zig:147
    /// forward).
    pub fn forward(
        &mut self,
        x: &mut dyn Exchange,
        rows: &[Row],
        logits: Option<&mut [f32]>,
    ) -> Result<(), ExchangeError> {
        let d = self.w.dims;
        let r_count = rows.len();
        let mut xv = vec![0f32; r_count * d.d as usize];
        let mut xn = vec![0f32; r_count * d.d as usize];
        for (i, row) in rows.iter().enumerate() {
            xv[i * d.d as usize..(i + 1) * d.d as usize].copy_from_slice(
                &self.w.embed[(row.token * d.d) as usize..(row.token * d.d + d.d) as usize],
            );
        }
        for l in 0..d.layers {
            for i in 0..r_count {
                rmsnorm(
                    &xv[i * d.d as usize..(i + 1) * d.d as usize],
                    &mut xn[i * d.d as usize..(i + 1) * d.d as usize],
                );
            }
            if self.by_streams {
                self.attend_owned(x, l, rows, &xn, &mut xv)?;
            } else {
                let mut att: Vec<Vec<f32>> = Vec::with_capacity(self.heads.len() as usize);
                for h in self.heads.begin..self.heads.end {
                    att.push(self.attend(l, h, rows, &xn));
                }
                let views: Vec<&[f32]> = att.iter().map(|a| a.as_slice()).collect();
                self.sum(x, d.heads, self.heads, &views, r_count, &mut xv)?;
            }
            for i in 0..r_count {
                rmsnorm(
                    &xv[i * d.d as usize..(i + 1) * d.d as usize],
                    &mut xn[i * d.d as usize..(i + 1) * d.d as usize],
                );
            }
            let units = if self.split_experts { d.inter } else { d.groups };
            let owned = if self.split_experts {
                self.slices
            } else {
                self.groups
            };
            let mut moe: Vec<Vec<f32>> = (0..owned.len())
                .map(|_| vec![0f32; r_count * d.d as usize])
                .collect();
            self.experts(l, r_count, &xn, &mut moe);
            let views: Vec<&[f32]> = moe.iter().map(|a| a.as_slice()).collect();
            self.sum(x, units, owned, &views, r_count, &mut xv)?;
        }
        for i in 0..r_count {
            rmsnorm(
                &xv[i * d.d as usize..(i + 1) * d.d as usize],
                &mut xn[i * d.d as usize..(i + 1) * d.d as usize],
            );
        }
        let sampled = rows.iter().filter(|r| r.sample).count();
        let mut mine = vec![0f32; sampled * self.vocab.len() as usize];
        let mut k = 0usize;
        for (i, row) in rows.iter().enumerate() {
            if !row.sample {
                continue;
            }
            for (j, v) in (self.vocab.begin..self.vocab.end).enumerate() {
                mine[k * self.vocab.len() as usize + j] = dot(
                    &self.w.head[(v * d.d) as usize..(v * d.d + d.d) as usize],
                    &xn[i * d.d as usize..(i + 1) * d.d as usize],
                );
            }
            k += 1;
        }
        let mine_bytes: Vec<u8> = mine.iter().flat_map(|f| f.to_le_bytes()).collect();
        let mut got = vec![Vec::new(); self.n as usize];
        exchange::gather(x, 0, &mine_bytes, &mut got)?;
        let Some(out) = logits else {
            return Ok(());
        };
        for (vr, bytes) in self.vocabs.iter().zip(got.iter()) {
            for s in 0..sampled {
                for j in 0..vr.len() as usize {
                    out[s * d.vocab as usize + vr.begin as usize + j] = f32::from_le_bytes(
                        bytes[(s * vr.len() as usize + j) * 4..][..4]
                            .try_into()
                            .expect("4 bytes"),
                    );
                }
            }
        }
        Ok(())
    }

    /// Attention by streams: every head for the rows of slots this rank
    /// owns, the heads' canonical tree here, rows gathered (upstream
    /// toy.zig:194 attendOwned).
    fn attend_owned(
        &mut self,
        x: &mut dyn Exchange,
        layer: u32,
        rows: &[Row],
        xn: &[f32],
        xv: &mut [f32],
    ) -> Result<(), ExchangeError> {
        let d = self.w.dims;
        let mut mine: Vec<Row> = Vec::new();
        let mut mine_xn: Vec<f32> = Vec::new();
        let owner: Vec<u32> = rows.iter().map(|row| row.slot % self.n).collect();
        // the mine walk needs the row's index (upstream appends in one
        // pass; the port splits the owner map from the rows' gather)
        for (i, row) in rows.iter().enumerate() {
            if row.slot % self.n == self.me {
                mine.push(*row);
                mine_xn.extend_from_slice(&xn[i * d.d as usize..(i + 1) * d.d as usize]);
            }
        }
        // the parts over stable storage (upstream's arena slices)
        let mut storages: Vec<Vec<f32>> = Vec::with_capacity(d.heads as usize);
        for h in 0..d.heads {
            storages.push(self.attend(layer, h, &mine, &mine_xn));
        }
        let parts: Vec<canon::Part> = storages
            .iter()
            .enumerate()
            .map(|(h, data)| canon::Part {
                range: canon::Range {
                    begin: h as u32,
                    end: h as u32 + 1,
                },
                data,
            })
            .collect();
        let own = {
            let mut o = vec![0f32; mine.len() * d.d as usize];
            canon::reduce(d.heads, &parts, &mut o);
            o
        };
        let mut all = vec![0f32; rows.len() * d.d as usize];
        exchange::gather_rows(x, &own, &owner, d.d as usize, &mut all)?;
        for (o, t) in xv.iter_mut().zip(all.iter()) {
            *o += *t;
        }
        Ok(())
    }

    /// Head `h`'s output projection for every row: cache append at the
    /// row's index, causal attention over its slot (upstream toy.zig:215
    /// attend).
    fn attend(&mut self, layer: u32, h: u32, rows: &[Row], xn: &[f32]) -> Vec<f32> {
        let d = self.w.dims;
        let base = ((layer * d.heads + h) * d.hd * d.d) as usize;
        let mut out = vec![0f32; rows.len() * d.d as usize];
        let mut q = [0f32; 64];
        let mut o = [0f32; 64];
        for (i, row) in rows.iter().enumerate() {
            let xn_r = &xn[i * d.d as usize..(i + 1) * d.d as usize];
            // the reads ride self.w first, then the cache mutates (the
            // weights and the caches are separate fields; the port splits
            // the borrows where Zig's pointers alias freely)
            let (wq, wk, wv, wo) = (&self.w.wq, &self.w.wk, &self.w.wv, &self.w.wo);
            let c_len = {
                let lists = self.caches.get(&row.slot);
                lists
                    .map(|ls| ls[(layer * d.heads + h) as usize].len())
                    .unwrap_or(0)
            };
            assert!(
                c_len == row.index as usize * 2 * d.hd as usize,
                "the row's cache length is its index"
            );
            for j in 0..d.hd as usize {
                q[j] = dot(
                    &wq[base + j * d.d as usize..base + (j + 1) * d.d as usize],
                    xn_r,
                );
            }
            let c = self.cache(row.slot, layer, h);
            for j in 0..d.hd as usize {
                c.push(dot(
                    &wk[base + j * d.d as usize..base + (j + 1) * d.d as usize],
                    xn_r,
                ));
            }
            for j in 0..d.hd as usize {
                c.push(dot(
                    &wv[base + j * d.d as usize..base + (j + 1) * d.d as usize],
                    xn_r,
                ));
            }
            let tokens = row.index + 1;
            let mut scores = vec![0f32; tokens as usize];
            let mut m = f32::NEG_INFINITY;
            let scale = 1.0 / (d.hd as f32).sqrt();
            for (t, s) in scores.iter_mut().enumerate() {
                *s = dot(
                    &q[..d.hd as usize],
                    &c[t * 2 * d.hd as usize..t * 2 * d.hd as usize + d.hd as usize],
                ) * scale;
                m = m.max(*s);
            }
            let mut z = 0f32;
            for s in scores.iter_mut() {
                *s = (*s - m).exp();
                z += *s;
            }
            o[..d.hd as usize].fill(0.0);
            for (t, s) in scores.iter().enumerate() {
                for j in 0..d.hd as usize {
                    o[j] += s / z * c[t * 2 * d.hd as usize + d.hd as usize + j];
                }
            }
            for e in 0..d.d as usize {
                out[i * d.d as usize + e] = dot(
                    &wo[base + e * d.hd as usize..base + (e + 1) * d.hd as usize],
                    &o[..d.hd as usize],
                );
            }
        }
        out
    }

    /// Each owned group's partial: its picked experts in id order,
    /// weighted; the router itself runs on every rank (upstream toy.zig:252
    /// experts).
    fn experts(&mut self, layer: u32, r_count: usize, xn: &[f32], moe: &mut [Vec<f32>]) {
        let d = self.w.dims;
        let per = (d.experts / d.groups) as usize;
        let mut scores = vec![0f32; d.experts as usize];
        let mut hid = [0f32; 64];
        for i in 0..r_count {
            let xn_r = &xn[i * d.d as usize..(i + 1) * d.d as usize];
            for (e, s) in scores.iter_mut().enumerate() {
                *s = dot(
                    &self.w.router
                        [(layer as usize * d.experts as usize + e) * d.d as usize..]
                        [..d.d as usize],
                    xn_r,
                );
            }
            let mut pick = [0u32; 16];
            for k in 0..d.top_k as usize {
                let mut best: Option<u32> = None;
                for (e, score) in scores.iter().enumerate() {
                    let id = e as u32;
                    if pick[..k].contains(&id) {
                        continue;
                    }
                    if best.is_none() || *score > scores[best.unwrap() as usize] {
                        best = Some(id);
                    }
                }
                pick[k] = best.expect("the top-k pick");
            }
            let mut wsum = 0f32;
            let mut wts = [0f32; 16];
            for (k, e) in pick[..d.top_k as usize].iter().enumerate() {
                wts[k] = (scores[*e as usize] - scores[pick[0] as usize]).exp();
                wsum += wts[k];
            }
            let order = pick;
            if self.split_experts {
                pick[..d.top_k as usize].sort_unstable();
                for e in &pick[..d.top_k as usize] {
                    let k = order[..d.top_k as usize]
                        .iter()
                        .position(|o| o == e)
                        .expect("the pick's order slot");
                    let ub = (layer as usize * d.experts as usize + *e as usize)
                        * d.inter as usize
                        * d.d as usize;
                    let db = (layer as usize * d.experts as usize + *e as usize)
                        * d.d as usize
                        * d.inter as usize;
                    for (ci, c) in (self.slices.begin..self.slices.end).enumerate() {
                        let c = c as usize;
                        let h = dot(
                            &self.w.up[ub + c * d.d as usize..ub + (c + 1) * d.d as usize],
                            xn_r,
                        )
                        .max(0.0);
                        for j in 0..d.d as usize {
                            moe[ci][i * d.d as usize + j] +=
                                wts[k] / wsum * (self.w.down[db + j * d.inter as usize + c] * h);
                        }
                    }
                }
                continue;
            }
            for (moe_at, g) in (self.groups.begin..self.groups.end).enumerate() {
                for e in g * per as u32..(g + 1) * per as u32 {
                    let Some(k) = pick[..d.top_k as usize]
                        .iter()
                        .position(|p| *p == e)
                    else {
                        continue;
                    };
                    let ub = (layer as usize * d.experts as usize + e as usize)
                        * d.inter as usize
                        * d.d as usize;
                    for (j, h) in hid[..d.inter as usize].iter_mut().enumerate() {
                        *h = dot(
                            &self.w.up[ub + j * d.d as usize..ub + (j + 1) * d.d as usize],
                            xn_r,
                        )
                        .max(0.0);
                    }
                    let db = (layer as usize * d.experts as usize + e as usize)
                        * d.d as usize
                        * d.inter as usize;
                    for j in 0..d.d as usize {
                        moe[moe_at][i * d.d as usize + j] += wts[k] / wsum
                            * dot(
                                &self.w.down[db + j * d.inter as usize..]
                                    [..d.inter as usize],
                                &hid[..d.inter as usize],
                            );
                    }
                }
            }
        }
    }

    /// X += the canonical sum of the parts (or, as the control, a
    /// rank-order sum) (upstream toy.zig:303 sum).
    fn sum(
        &mut self,
        x: &mut dyn Exchange,
        units: u32,
        mine: canon::Range,
        parts: &[&[f32]],
        r_count: usize,
        xv: &mut [f32],
    ) -> Result<(), ExchangeError> {
        let d = self.w.dims;
        let mut total = vec![0f32; r_count * d.d as usize];
        if !self.naive {
            if self.split_sums {
                let mut block = vec![0f32; r_count * d.d as usize];
                let cols = exchange::reduce_scatter(
                    x,
                    units,
                    mine,
                    parts,
                    r_count,
                    d.d as usize,
                    &mut block,
                )?;
                exchange::all_gather(
                    x,
                    &block[..r_count * cols.len() as usize],
                    r_count,
                    d.d as usize,
                    &mut total,
                )?;
            } else {
                exchange::all_reduce(
                    x,
                    units,
                    mine,
                    parts,
                    r_count,
                    d.d as usize,
                    &mut total,
                )?;
            }
        } else {
            let mut own = vec![0f32; r_count * d.d as usize];
            for p in parts {
                for (o, v) in own.iter_mut().zip(p.iter()) {
                    *o += *v;
                }
            }
            let own_bytes: Vec<u8> = own.iter().flat_map(|f| f.to_le_bytes()).collect();
            let chunks = vec![own_bytes.as_slice(); self.n as usize];
            let mut got = vec![Vec::new(); self.n as usize];
            x.exchange(&chunks, &mut got)?;
            total.fill(0.0);
            for g in &got[..self.n as usize] {
                for (t, y) in total.iter_mut().zip(g.chunks(4)) {
                    *t += f32::from_le_bytes(y.try_into().expect("4 bytes"));
                }
            }
        }
        for (o, t) in xv.iter_mut().zip(total.iter()) {
            *o += *t;
        }
        Ok(())
    }
}
