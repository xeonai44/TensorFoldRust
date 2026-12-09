//! TF_FLASHNEXT_SCALE_INDEX: the 4/32 expert projections' scales and biases
//! as index and table buffers (scale_pairs).
//!
//! Port of `zig/src/families/flashnext/scale_index.zig`: the key, the routed
//! projections, the build's pairs indexing, and the shared projections' slot
//! binding. Upstream's worker threads are a performance shape; the port runs
//! the same per-job work in order (each job is independent).

use crate::experts4;
use crate::replay::{Buf, Run};
use crate::scale_pairs;
use crate::engine_widths::Experts;
use crate::variants::{self, Const};

/// A projection's codes buffer: the key of its index and table
/// (scale_index.zig:11 Key).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Key {
    pub id: usize,
    pub off: usize,
}

/// The key of `codes` (scale_index.zig:13 keyOf).
pub fn key_of(codes: &Buf) -> Key {
    Key {
        id: codes.b.id() as usize,
        off: codes.off,
    }
}

/// The projections only expert kernels read (routed gate, up, down): their
/// stored scales and biases are released (scale_index.zig:18 routed).
pub fn routed(j: usize) -> bool {
    j == 0 || j == 1 || j == 4
}

/// Why a binding refused (scale_index.zig:110).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScaleIndexError {
    NoScaleIndex,
}

impl std::fmt::Display for ScaleIndexError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            ScaleIndexError::NoScaleIndex => "NoScaleIndex",
        })
    }
}

impl std::error::Error for ScaleIndexError {}

/// `e` as the indexed kernels take it: the shared projections' index and table
/// in their scales' and biases' slots (scale_index.zig:107 bind).
///
/// # Errors
/// [`ScaleIndexError::NoScaleIndex`] when a needed projection was never
/// indexed.
pub fn bind(r: &Run, e: &mut [Buf; 18], gate_up: bool, down: bool) -> Result<(), ScaleIndexError> {
    for j in 0..6 {
        if routed(j) || !(if j < 4 { gate_up } else { down }) {
            continue;
        }
        let pair = r
            .sbix
            .get(&key_of(&e[j * 3]))
            .ok_or(ScaleIndexError::NoScaleIndex)?;
        e[j * 3 + 1] = pair[0].clone();
        e[j * 3 + 2] = pair[1].clone();
    }
    Ok(())
}

/// An expert set (weight, scales, biases a projection) and its widths;
/// none is the recorded 6/32 (scale_index.zig:23 Set).
pub struct Set<'a> {
    pub ex: &'a mut [Buf; 18],
    pub xw: Option<Experts>,
    pub tfq3: bool,
}

/// One indexed projection, applied after every job succeeds
/// (scale_index.zig:25 Job).
struct Job {
    set: usize,
    j: usize,
    ix: Buf,
    table: Vec<u32>,
}

/// Every 4/32 gate/up and down group of `sets` indexed, the routed arrays
/// released and their slots given the index and table
/// (scale_index.zig:59 build).
///
/// # Errors
/// The runner's own refusal while allocating the index or table buffers; a
/// tensor with too many pairs turns the index off and warns instead.
pub fn build(r: &mut Run, sets: &mut [Set<'_>]) -> Result<(), crate::replay::Error> {
    let mut jobs: Vec<Job> = Vec::new();
    for (index, set) in sets.iter_mut().enumerate() {
        if set.tfq3 {
            continue;
        }
        let Some(w) = set.xw else {
            continue;
        };
        let mut c = [Const { name: "", value: 0 }; 4];
        for (span, width) in [([0, 4], w.gu), ([4, 6], w.down)] {
            if !experts4::q4(variants::four(&mut c, width)) {
                continue;
            }
            for j in span[0]..span[1] {
                let s = set.ex[j * 3 + 1].clone();
                jobs.push(Job {
                    set: index,
                    j,
                    ix: r.buffer(s.b.len - s.off)?,
                    table: Vec::new(),
                });
            }
        }
    }
    if jobs.is_empty() {
        r.sb_index = false;
        return Ok(());
    }
    // the index's fixed tables on the heap, borrowed as the exact arrays
    let mut table_store = vec![0u32; scale_pairs::MOST];
    let mut seen_store = vec![0u32; scale_pairs::SLOTS];
    let table: &mut [u32; scale_pairs::MOST] =
        (&mut table_store[..]).try_into().expect("the exact length");
    let seen: &mut [u32; scale_pairs::SLOTS] =
        (&mut seen_store[..]).try_into().expect("the exact length");
    let mut too_many = false;
    for job in &mut jobs {
        let (s, b) = {
            let ex = &sets[job.set].ex;
            (ex[job.j * 3 + 1].clone(), ex[job.j * 3 + 2].clone())
        };
        let groups = (s.b.len - s.off) / 2;
        let half = |bytes: &[u8], at: usize| -> Vec<u16> {
            bytes[at..]
                .chunks_exact(2)
                .map(|c| u16::from_ne_bytes(c.try_into().expect("2 bytes")))
                .collect()
        };
        let sp = half(s.b.bytes(), s.off);
        let bp = half(b.b.bytes(), b.off);
        debug_assert_eq!(sp.len(), groups);
        let mut ip = vec![0u16; groups];
        match scale_pairs::index(&sp, &bp, &mut ip, table, seen) {
            Ok(n) => job.table = table[..n].to_vec(),
            Err(_) => {
                too_many = true;
                continue;
            }
        }
        for (chunk, value) in job.ix.b.bytes_mut().chunks_exact_mut(2).zip(&ip) {
            chunk.copy_from_slice(&value.to_ne_bytes());
        }
    }
    if too_many {
        // the index buffers release as the jobs drop
        r.sb_index = false;
        eprintln!(
            "TF_FLASHNEXT_SCALE_INDEX: a tensor has more than {} scale and bias pairs; the index is off",
            scale_pairs::MOST
        );
        return Ok(());
    }
    for job in &jobs {
        let mut table_buf = r.buffer(job.table.len() * 4)?;
        for (chunk, value) in table_buf.b.bytes_mut().chunks_exact_mut(4).zip(&job.table) {
            chunk.copy_from_slice(&value.to_ne_bytes());
        }
        let ex = &mut sets[job.set].ex;
        r.sbix.insert(
            key_of(&ex[job.j * 3]),
            [job.ix.clone(), table_buf.clone()],
        );
        r.sb_pairs = r.sb_pairs.max(job.table.len());
        if !routed(job.j) {
            continue;
        }
        let old_s = std::mem::replace(&mut ex[job.j * 3 + 1], job.ix.clone());
        let old_b = std::mem::replace(&mut ex[job.j * 3 + 2], table_buf);
        r.release(old_s.b);
        r.release(old_b.b);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The port's walk (upstream has no host walk for bind): the shared
    /// projections take the map's index and table, the routed ones stay, and
    /// a missing entry refuses.
    #[test]
    fn bind_puts_the_shared_projections_index_and_table_in_their_slots() {
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            return;
        };
        let mut r = Run::init(gpu);
        let mut e: [Buf; 18] = std::array::from_fn(|_| Buf {
            b: r.gpu.buffer_with_len(4),
            off: 0,
        });
        let routed_before: Vec<usize> = [0usize, 1, 4]
            .iter()
            .map(|j| e[j * 3 + 1].b.id() as usize)
            .collect();
        let mut want = Vec::new();
        for j in [2usize, 3, 5] {
            let ix = Buf {
                b: r.gpu.buffer_with_len(8),
                off: 0,
            };
            let table = Buf {
                b: r.gpu.buffer_with_len(16),
                off: 4,
            };
            want.push((j, ix.b.id() as usize, table.b.id() as usize));
            r.sbix.insert(key_of(&e[j * 3]), [ix, table]);
        }
        bind(&r, &mut e, true, true).unwrap();
        for (j, ix, table) in want {
            assert_eq!(e[j * 3 + 1].b.id() as usize, ix, "j {j}");
            assert_eq!(e[j * 3 + 2].b.id() as usize, table, "j {j}");
            assert_eq!(e[j * 3 + 2].off, 4, "j {j}");
        }
        for (n, j) in [0usize, 1, 4].into_iter().enumerate() {
            assert_eq!(e[j * 3 + 1].b.id() as usize, routed_before[n]);
        }
        // the gate/up switch leaves the down alone, and a missing entry refuses
        bind(&r, &mut e, false, true).unwrap();
        let mut other: [Buf; 18] = std::array::from_fn(|_| Buf {
            b: r.gpu.buffer_with_len(4),
            off: 0,
        });
        assert_eq!(
            bind(&r, &mut other, true, true),
            Err(ScaleIndexError::NoScaleIndex)
        );
    }

    /// The port's walk for the build (upstream's runs through the engine
    /// loader): six 4/32 projections index their pairs, the map holds each
    /// projection's pair, the routed slots become the index and table, and
    /// the shared ones stay.
    #[test]
    fn the_build_indexes_every_4_32_projection_and_rewires_only_the_routed() {
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            return;
        };
        let mut r = Run::init(gpu);
        let mut ex: [Buf; 18] = std::array::from_fn(|_| Buf {
            b: r.gpu.buffer_with_len(8),
            off: 0,
        });
        for j in 0..6 {
            // two distinct (scale, bias) pairs in each projection
            let s: Vec<u8> = [1u16, 2, 1, 2].into_iter().flat_map(u16::to_ne_bytes).collect();
            let b: Vec<u8> = [3u16, 4, 3, 4].into_iter().flat_map(u16::to_ne_bytes).collect();
            ex[j * 3 + 1].b.bytes_mut().copy_from_slice(&s);
            ex[j * 3 + 2].b.bytes_mut().copy_from_slice(&b);
        }
        let shared_before: Vec<usize> = [2usize, 3, 5]
            .iter()
            .map(|j| ex[j * 3 + 1].b.id() as usize)
            .collect();
        let mut set = Set {
            ex: &mut ex,
            xw: Some(Experts {
                gu: [4, 32, 4, 32],
                down: [4, 32, 4, 32],
            }),
            tfq3: false,
        };
        // the loader's gate: build runs only with the index on
        r.sb_index = true;
        build(&mut r, std::slice::from_mut(&mut set)).unwrap();
        assert!(r.sb_index);
        assert_eq!(r.sbix.len(), 6);
        assert_eq!(r.sb_pairs, 2);
        for j in [0usize, 1, 4] {
            let pair = r.sbix.get(&key_of(&set.ex[j * 3])).unwrap();
            assert_eq!(set.ex[j * 3 + 1].b.id(), pair[0].b.id(), "j {j}");
            assert_eq!(set.ex[j * 3 + 2].b.id(), pair[1].b.id(), "j {j}");
        }
        for (n, j) in [2usize, 3, 5].into_iter().enumerate() {
            assert_eq!(set.ex[j * 3 + 1].b.id() as usize, shared_before[n], "j {j}");
        }
    }

}