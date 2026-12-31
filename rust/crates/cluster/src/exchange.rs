//! The data plane a round uses: one exchange step (a chunk to every
//! rank, theirs back), and the exact collectives built on it.
//!
//! Port of `zig/src/cluster/exchange.zig` (294 lines). Upstream's
//! ctx-pointer `Exchange` becomes the port's trait, and the step's views
//! become ownership — the sendrecv tranche's established reading — so
//! `out` owns copies until the next exchange. `Mem` runs in-process
//! ranks on threads: each send copies into the receiver's slot for the
//! step's parity, then sets a flag word.

use crate::canon;
use tensorfold_fabric::words;

/// The exchange's failures (upstream exchange.zig:5 Error — the
/// allocation failures ride the port's allocator's abort).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExchangeError {
    PeerTimeout,
    TooLarge,
    Corrupt,
}

/// The one-step exchange (upstream exchange.zig:8 Exchange — the port's
/// trait, the ctx pointer is `self`).
pub trait Exchange {
    fn rank(&self) -> u32;
    fn size(&self) -> u32;

    /// chunks`[p]` goes to rank p; out`[p]` holds what rank p sent here
    /// until this rank's next exchange (upstream's views become the
    /// port's owned copies).
    fn exchange(
        &mut self,
        chunks: &[&[u8]],
        out: &mut [Vec<u8>],
    ) -> Result<(), ExchangeError>;
}

/// The ranks one exchange serves (upstream exchange.zig:30 max_ranks).
pub const MAX_RANKS: usize = 64;

/// The shared slots and flags (upstream exchange.zig:33 Mem's fields —
/// each slot's Mutex keeps the src-writes/dst-reads sound in Rust; the
/// flags stay atomics under the release/acquire discipline).
struct MemShared {
    n: u32,
    slots: Vec<std::sync::Mutex<Vec<u8>>>,
    flags: Vec<std::sync::atomic::AtomicU64>,
    timeout_ns: u64,
}

/// In-process ranks on threads (upstream exchange.zig:33 Mem — the
/// port's Arc'd shared state where upstream shares one allocation).
pub struct Mem {
    shared: std::sync::Arc<MemShared>,
}

/// One rank's end (upstream exchange.zig:67 End).
pub struct End {
    shared: std::sync::Arc<MemShared>,
    me: u32,
    step: u64,
}

impl Mem {
    pub fn init(n: u32) -> Mem {
        Mem {
            shared: std::sync::Arc::new(MemShared {
                n,
                slots: (0..2 * n * n)
                    .map(|_| std::sync::Mutex::new(Vec::new()))
                    .collect(),
                flags: (0..2 * n * n)
                    .map(|_| std::sync::atomic::AtomicU64::new(0))
                    .collect(),
                // upstream's field default: 20 s (exchange.zig:39)
                timeout_ns: 20 * 1_000_000_000,
            }),
        }
    }

    /// Rank `r`'s end (upstream exchange.zig:62 endpoint).
    pub fn endpoint(&self, r: u32) -> End {
        End {
            shared: std::sync::Arc::clone(&self.shared),
            me: r,
            step: 0,
        }
    }
}

impl Exchange for End {
    fn rank(&self) -> u32 {
        self.me
    }

    fn size(&self) -> u32 {
        self.shared.n
    }

    fn exchange(
        &mut self,
        chunks: &[&[u8]],
        out: &mut [Vec<u8>],
    ) -> Result<(), ExchangeError> {
        let n = self.shared.n as usize;
        self.step += 1;
        let step = self.step;
        let parity = step & 1;
        let at = |parity: u64, src: u32, dst: u32| {
            (parity as usize * n + src as usize) * n + dst as usize
        };
        for (i, chunk) in chunks.iter().enumerate() {
            let p = i as u32;
            if p == self.me {
                continue;
            }
            {
                let mut slot = self.shared.slots[at(parity, self.me, p)].lock().unwrap();
                slot.clear();
                slot.extend_from_slice(chunk);
            }
            self.shared.flags[at(parity, self.me, p)].store(step, std::sync::atomic::Ordering::Release);
        }
        out[self.me as usize] = chunks[self.me as usize].to_vec();
        let start = words::now_ns();
        for (i, o) in out.iter_mut().enumerate() {
            let p = i as u32;
            if p == self.me {
                continue;
            }
            let mut spins: u32 = 0;
            while self.shared.flags[at(parity, p, self.me)].load(std::sync::atomic::Ordering::Acquire) != step
            {
                spins += 1;
                if spins % 1024 == 0 {
                    std::thread::yield_now();
                    if words::now_ns() - start > self.shared.timeout_ns {
                        return Err(ExchangeError::PeerTimeout);
                    }
                } else {
                    std::hint::spin_loop();
                }
            }
            let slot = self.shared.slots[at(parity, p, self.me)].lock().unwrap();
            *o = slot.clone();
        }
        Ok(())
    }
}

/// Every rank waits for every other (upstream exchange.zig:116 barrier).
pub fn barrier(x: &mut dyn Exchange) -> Result<(), ExchangeError> {
    let n = x.size() as usize;
    let chunks = vec![&[][..]; n];
    let mut out = vec![Vec::new(); n];
    x.exchange(&chunks, &mut out)
}

/// The root's bytes on every rank (the leader's round descriptor)
/// (upstream exchange.zig:123 broadcast — the port returns the copy).
pub fn broadcast(
    x: &mut dyn Exchange,
    root: u32,
    bytes: &[u8],
    out: &mut [Vec<u8>],
) -> Result<Vec<u8>, ExchangeError> {
    let n = x.size() as usize;
    let mut chunks = vec![&[][..]; n];
    if x.rank() == root {
        for c in chunks.iter_mut() {
            *c = bytes;
        }
    }
    x.exchange(&chunks, out)?;
    Ok(std::mem::take(&mut out[root as usize]))
}

/// Every rank's chunk at the root; the others receive nothing (upstream
/// exchange.zig:133 gather).
pub fn gather(
    x: &mut dyn Exchange,
    root: u32,
    mine: &[u8],
    out: &mut [Vec<u8>],
) -> Result<(), ExchangeError> {
    let n = x.size() as usize;
    let mut chunks = vec![&[][..]; n];
    chunks[root as usize] = mine;
    x.exchange(&chunks, out)
}

/// One message: this rank's covering intervals' partial sums, columns
/// [cols.begin, cols.end) of every row (upstream exchange.zig:140
/// encodeParts).
fn encode_parts(
    mine: canon::Range,
    slices: &[&[f32]],
    rows: usize,
    width: usize,
    cols: canon::Range,
) -> Vec<u8> {
    let mut cover = [canon::Range::default(); 32];
    let nc = canon::cover(mine, &mut cover);
    let floats = rows * cols.len() as usize;
    let mut msg = vec![0u8; 4 + nc * (8 + floats * 4)];
    msg[..4].copy_from_slice(&(nc as u32).to_le_bytes());
    let mut at = 4usize;
    for c in &cover[..nc] {
        msg[at..at + 4].copy_from_slice(&c.begin.to_le_bytes());
        msg[at + 4..at + 8].copy_from_slice(&c.end.to_le_bytes());
        at += 8;
        for row in 0..rows {
            for k in 0..cols.len() as usize {
                let v = canon::subtree(
                    slices,
                    mine.begin,
                    c.begin,
                    c.end,
                    row * width + cols.begin as usize + k,
                );
                msg[at + (row * cols.len() as usize + k) * 4..][..4]
                    .copy_from_slice(&v.to_le_bytes());
            }
        }
        at += floats * 4;
    }
    msg
}

/// Every received part copied out (upstream exchange.zig:161
/// decodeParts — the arena's copies become the port's owned Vecs, the
/// caller building the Parts over them); parts that do not tile `units`
/// are refused because `canon::reduce` would never terminate.
pub fn decode_parts(
    got: &[Vec<u8>],
    floats: usize,
    units: u32,
) -> Result<Vec<(canon::Range, Vec<f32>)>, ExchangeError> {
    let mut parts: Vec<(canon::Range, Vec<f32>)> = Vec::new();
    for g in got {
        if g.len() < 4 {
            return Err(ExchangeError::Corrupt);
        }
        let n = u32::from_le_bytes(g[..4].try_into().expect("4 bytes"));
        let mut p = 4usize;
        for _ in 0..n {
            if p + 8 + floats * 4 > g.len() {
                return Err(ExchangeError::Corrupt);
            }
            let r = canon::Range {
                begin: u32::from_le_bytes(g[p..p + 4].try_into().expect("4 bytes")),
                end: u32::from_le_bytes(g[p + 4..p + 8].try_into().expect("4 bytes")),
            };
            let mut data = vec![0f32; floats];
            for (k, d) in data.iter_mut().enumerate() {
                *d = f32::from_le_bytes(
                    g[p + 8 + k * 4..p + 12 + k * 4]
                        .try_into()
                        .expect("4 bytes"),
                );
            }
            parts.push((r, data));
            p += 8 + floats * 4;
        }
    }
    let views: Vec<canon::Part<'_>> = parts
        .iter()
        .map(|(r, d)| canon::Part {
            range: *r,
            data: d,
        })
        .collect();
    if !canon::tiles(units, &views) {
        return Err(ExchangeError::Corrupt);
    }
    Ok(parts)
}

/// The canonical sum over `units` slices of rows x width floats
/// (slices`[k]` is slice mine.begin + k): same bits on every rank
/// (upstream exchange.zig:180 allReduce).
// the trait's exchange takes the receiver mutably, so every collective
// does too (clippy's wrong_self_convention reads the `all_` prefix as
// an associated-constant style)
#[allow(clippy::wrong_self_convention)]
pub fn all_reduce(
    x: &mut dyn Exchange,
    units: u32,
    mine: canon::Range,
    slices: &[&[f32]],
    rows: usize,
    width: usize,
    out: &mut [f32],
) -> Result<(), ExchangeError> {
    let msg = encode_parts(mine, slices, rows, width, canon::Range { begin: 0, end: width as u32 });
    let n = x.size() as usize;
    let chunks = vec![msg.as_slice(); n];
    let mut got = vec![Vec::new(); n];
    x.exchange(&chunks, &mut got)?;
    let decoded = decode_parts(&got[..n], rows * width, units)?;
    let parts: Vec<canon::Part> = decoded
        .iter()
        .map(|(r, d)| canon::Part {
            range: *r,
            data: d,
        })
        .collect();
    canon::reduce(units, &parts, &mut out[..rows * width]);
    Ok(())
}

/// Rank p's columns of the canonical sum, as `all_reduce` would give
/// them; then `all_gather` makes the whole (upstream exchange.zig:192
/// reduceScatter).
pub fn reduce_scatter(
    x: &mut dyn Exchange,
    units: u32,
    mine: canon::Range,
    slices: &[&[f32]],
    rows: usize,
    width: usize,
    out: &mut [f32],
) -> Result<canon::Range, ExchangeError> {
    let n = x.size() as usize;
    let mut cols = [canon::Range::default(); MAX_RANKS];
    columns(x.size(), width, &mut cols[..n]);
    let mut msgs: Vec<Vec<u8>> = Vec::new();
    for c in &cols[..n] {
        msgs.push(encode_parts(mine, slices, rows, width, *c));
    }
    let chunks: Vec<&[u8]> = msgs.iter().map(|m| m.as_slice()).collect();
    let mut got = vec![Vec::new(); n];
    x.exchange(&chunks, &mut got)?;
    let own = cols[x.rank() as usize];
    let decoded = decode_parts(&got[..n], rows * own.len() as usize, units)?;
    let parts: Vec<canon::Part> = decoded
        .iter()
        .map(|(r, d)| canon::Part {
            range: *r,
            data: d,
        })
        .collect();
    canon::reduce(units, &parts, &mut out[..rows * own.len() as usize]);
    Ok(own)
}

/// Every rank's reduced columns (`block`, rows x cols) assembled into
/// rows x width on every rank (upstream exchange.zig:208 allGather).
pub fn all_gather(
    x: &mut dyn Exchange,
    block: &[f32],
    rows: usize,
    width: usize,
    out: &mut [f32],
) -> Result<(), ExchangeError> {
    let n = x.size() as usize;
    let mut cols = [canon::Range::default(); MAX_RANKS];
    columns(x.size(), width, &mut cols[..n]);
    let bytes: Vec<u8> = block.iter().flat_map(|f| f.to_le_bytes()).collect();
    let chunks = vec![bytes.as_slice(); n];
    let mut got = vec![Vec::new(); n];
    x.exchange(&chunks, &mut got)?;
    for (g, c) in got[..n].iter().zip(cols[..n].iter()) {
        if g.len() != rows * c.len() as usize * 4 {
            return Err(ExchangeError::Corrupt);
        }
        for row in 0..rows {
            for k in 0..c.len() as usize {
                let v = f32::from_le_bytes(
                    g[(row * c.len() as usize + k) * 4..][..4]
                        .try_into()
                        .expect("4 bytes"),
                );
                out[row * width + c.begin as usize + k] = v;
            }
        }
    }
    Ok(())
}

/// Each rank's rows (`own`, in row order, `width` floats each) assembled
/// by `owner[row]` into every rank's `out` (upstream exchange.zig:224
/// gatherRows).
pub fn gather_rows(
    x: &mut dyn Exchange,
    own: &[f32],
    owner: &[u32],
    width: usize,
    out: &mut [f32],
) -> Result<(), ExchangeError> {
    let n = x.size() as usize;
    let bytes: Vec<u8> = own.iter().flat_map(|f| f.to_le_bytes()).collect();
    let chunks = vec![bytes.as_slice(); n];
    let mut got = vec![Vec::new(); n];
    x.exchange(&chunks, &mut got)?;
    let mut next = [0usize; MAX_RANKS];
    for (row, p) in owner.iter().enumerate() {
        let g = &got[*p as usize];
        if (next[*p as usize] + 1) * width * 4 > g.len() {
            return Err(ExchangeError::Corrupt);
        }
        for k in 0..width {
            let v = f32::from_le_bytes(
                g[(next[*p as usize] * width + k) * 4..][..4]
                    .try_into()
                    .expect("4 bytes"),
            );
            out[row * width + k] = v;
        }
        next[*p as usize] += 1;
    }
    Ok(())
}

/// Contiguous column blocks, one a rank, as even as the width allows
/// (upstream exchange.zig:240 columns).
fn columns(n: u32, width: usize, out: &mut [canon::Range]) {
    let ones = [1u64; MAX_RANKS];
    canon::partition(width as u32, &ones[..n as usize], out);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_threads_exchange_chunks_broadcast_gather_and_reduce_to_the_same_bits_as_one_rank_alone() {
        // upstream exchange.zig:245's test
        const UNITS: usize = 8;
        const WIDTH: usize = 5;
        const ROWS: usize = 3;
        // the prng's stand-in: a splitmix64 walk
        let mut state: u64 = 5;
        let mut next = move || {
            state = state.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            let u = ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64;
            let scale = (z % 10) as i32 - 2;
            (u as f32 - 0.5) * 10f32.powi(scale)
        };
        let mut data = vec![[0f32; ROWS * WIDTH]; UNITS];
        for s in &mut data {
            for v in s.iter_mut() {
                *v = next();
            }
        }
        let solo: Vec<f32>;
        {
            let m = Mem::init(1);
            let all: Vec<&[f32]> = data.iter().map(|s| s.as_slice()).collect();
            let mut out = vec![0f32; ROWS * WIDTH];
            all_reduce(
                &mut m.endpoint(0),
                UNITS as u32,
                canon::Range {
                    begin: 0,
                    end: UNITS as u32,
                },
                &all,
                ROWS,
                WIDTH,
                &mut out,
            )
            .unwrap();
            solo = out;
        }
        let worker = |mut x: End,
                      d: &Vec<[f32; ROWS * WIDTH]>,
                      out: &mut [f32],
                      root_saw: &std::sync::atomic::AtomicU64| {
            let mut ranges = [canon::Range::default(); 4];
            canon::partition(UNITS as u32, &[1, 1, 2, 0], &mut ranges);
            let mine = ranges[x.rank() as usize];
            let mine_slices: Vec<&[f32]> = d[mine.begin as usize..mine.end as usize]
                .iter()
                .map(|s| s.as_slice())
                .collect();
            all_reduce(
                &mut x,
                UNITS as u32,
                mine,
                &mine_slices,
                ROWS,
                WIDTH,
                out,
            )
            .unwrap();
            let mut block = vec![0f32; ROWS * WIDTH];
            let cols = reduce_scatter(
                &mut x,
                UNITS as u32,
                mine,
                &mine_slices,
                ROWS,
                WIDTH,
                &mut block,
            )
            .unwrap();
            let mut whole = vec![0f32; ROWS * WIDTH];
            all_gather(&mut x, &block[..ROWS * cols.len() as usize], ROWS, WIDTH, &mut whole)
                .unwrap();
            assert_eq!(
                whole.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
                out.iter().map(|f| f.to_bits()).collect::<Vec<_>>()
            );
            let mut views = vec![Vec::new(); 4];
            let b = broadcast(&mut x, 0, b"round-7", &mut views).unwrap();
            assert_eq!(b, b"round-7");
            let r = [x.rank() as u8];
            gather(&mut x, 0, &r, &mut views).unwrap();
            if x.rank() == 0 {
                use std::sync::atomic::Ordering;
                root_saw.store(
                    views[1][0] as u64 + 10 * views[2][0] as u64 + 100 * views[3][0] as u64,
                    Ordering::Release,
                );
            }
            barrier(&mut x).unwrap();
        };
        let m = Mem::init(4);
        let outs: Vec<std::sync::Mutex<Vec<f32>>> =
            (0..4).map(|_| std::sync::Mutex::new(vec![0f32; ROWS * WIDTH])).collect();
        let saw = std::sync::atomic::AtomicU64::new(0);
        std::thread::scope(|s| {
            let mut handles = Vec::new();
            for i in 0..4 {
                let x = m.endpoint(i);
                let outs = &outs;
                let data = &data;
                let saw = &saw;
                handles.push(s.spawn(move || {
                    worker(x, data, &mut outs[i as usize].lock().unwrap(), saw)
                }));
            }
            for h in handles {
                h.join().unwrap();
            }
        });
        for o in &outs {
            let o = o.lock().unwrap();
            assert_eq!(
                o.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
                solo.iter().map(|f| f.to_bits()).collect::<Vec<_>>()
            );
        }
        use std::sync::atomic::Ordering;
        assert_eq!(saw.load(Ordering::Acquire), 321);
    }
}
