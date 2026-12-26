//! Persistent worker pool API for the exact GGUF CPU projections. The port
//! keeps the validated thread count and dispatch contract; every job runs
//! sequentially on the caller because each output row keeps its own
//! eight-lane order regardless of thread count.
//!
//! Port of `zig/src/families/ling/cpu_gguf_pool.zig` (254 lines) and its
//! host tests (`cpu_gguf_pool_test.zig`, 108 lines). CPU affinity pinning is
//! Linux/OS-specific and omitted (documented gap).

use tensorfold_core::gguf as g;
use tensorfold_core::gguf::TensorKind;

use crate::cpu_gguf_rows::{self as gguf_rows, Error};
use crate::cpu_rows::{self as rows};

/// One routed expert's gate, up and down matrices; its F32 result lands in
/// `out`, one hidden row.
///
/// Upstream: `cpu_gguf_pool.zig:7  pub const Expert`.
pub struct Expert<'t, 'o> {
    pub gate: g::Tensor<'t>,
    pub up: g::Tensor<'t>,
    pub down: g::Tensor<'t>,
    pub out: &'o mut [f32],
}

/// A pool handle: the validated worker count and the small-matrix dispatch
/// threshold.
///
/// Upstream: `cpu_gguf_pool.zig:121  pub const Pool`.
#[derive(Clone, Debug)]
pub struct Pool {
    pub threads: usize,
    /// Smaller matrices run on the calling thread; dispatch costs more than
    /// their work.
    pub min_weights: usize,
}

#[allow(clippy::too_many_arguments)]
fn range(
    t: &g::Tensor<'_>,
    input: &[f32],
    output: &mut [f32],
    count: usize,
    width: usize,
    n: usize,
    rounded: bool,
    lo: usize,
    hi: usize,
) -> Result<(), Error> {
    if t.kind == TensorKind::F32 {
        let dense = rows::Tensor {
            dtype: rows::DType::F32,
            rank: 2,
            shape: [n, width, 1, 1, 1],
            bytes: t.bytes,
        };
        rows::project_range(&dense, input, output, count, width, n, rounded, lo, hi);
        return Ok(());
    }
    gguf_rows::dispatch_range(t.kind, t.bytes, input, output, count, width, n, rounded, lo, hi)
}

fn shape(t: &g::Tensor<'_>) -> Result<(usize, usize), Error> {
    if t.rank != 2 {
        return Err(Error::BadLingGgufMatrix);
    }
    let width = usize::try_from(t.shape[0]).map_err(|_| Error::BadLingGgufMatrix)?;
    let n = usize::try_from(t.shape[1]).map_err(|_| Error::BadLingGgufMatrix)?;
    if width == 0 || n == 0 {
        return Err(Error::BadLingGgufMatrix);
    }
    let bytes = if t.kind == TensorKind::F32 {
        n.checked_mul(width)
            .and_then(|x| x.checked_mul(4))
            .ok_or(Error::BadLingGgufMatrix)?
    } else {
        gguf_rows::supported(t.kind)?;
        let block = t.kind.block();
        if width % block.values != 0 {
            return Err(Error::BadLingGgufMatrix);
        }
        n.checked_mul(
            (width / block.values)
                .checked_mul(block.bytes)
                .ok_or(Error::BadLingGgufMatrix)?,
        )
        .ok_or(Error::BadLingGgufMatrix)?
    };
    if t.bytes.len() != bytes {
        return Err(Error::BadLingGgufMatrix);
    }
    Ok((width, n))
}

/// Extract up to `out.len()` set CPU indices from a bitmask of `usize`
/// words, in ascending order.
///
/// Upstream: `cpu_gguf_pool.zig:100  pub fn extractAllowedCpus`.
pub fn extract_allowed_cpus(words: &[usize], out: &mut [usize]) -> usize {
    let bits = usize::BITS;
    let mut count = 0usize;
    for (wi, &word) in words.iter().enumerate() {
        let mut w = word;
        while w != 0 && count < out.len() {
            let bit = w.trailing_zeros();
            out[count] = wi * bits as usize + bit as usize;
            count += 1;
            w &= w - 1;
        }
    }
    count
}

impl Pool {
    /// Upstream: `cpu_gguf_pool.zig:134  pub fn create`.
    ///
    /// # Errors
    /// [`Error::CpuThreadCount`] outside 1..=8.
    pub fn create(threads: usize) -> Result<Pool, Error> {
        if threads == 0 || threads > 8 {
            return Err(Error::CpuThreadCount);
        }
        Ok(Pool {
            threads,
            min_weights: 256 * 256,
        })
    }

    /// Upstream: `cpu_gguf_pool.zig:172  pub fn destroy` (owned `Pool` drops).
    pub fn destroy(self) {}

    /// Run one expert's SwiGLU into its output row (upstream `expert`).
    ///
    /// Upstream: `cpu_gguf_pool.zig:30  fn expert`.
    ///
    /// # Errors
    /// Matrix shape or block-decode refusals.
    pub fn expert(
        e: &mut Expert<'_, '_>,
        input: &[f32],
        width: usize,
        inter: usize,
        limit: f32,
    ) -> Result<(), Error> {
        let mut gate = vec![0f32; inter];
        let mut up = vec![0f32; inter];
        range(&e.gate, input, &mut gate, 1, width, inter, true, 0, inter)?;
        range(&e.up, input, &mut up, 1, width, inter, true, 0, inter)?;
        for (v, u) in gate.iter_mut().zip(up.iter_mut()) {
            let mut silu = rows::round(*v * rows::sigmoid(*v));
            if limit > 0.0 {
                silu = silu.min(limit);
                *u = u.clamp(-limit, limit);
            }
            *v = rows::round(silu * *u);
        }
        range(&e.down, &gate, e.out, 1, inter, width, true, 0, width)
    }

    /// The same bytes as `gguf_rows.projectValidatedOn` at one thread;
    /// quantized scales must already be validated.
    ///
    /// Upstream: `cpu_gguf_pool.zig:209  pub fn project`.
    ///
    /// # Errors
    /// [`Error::BadLingGgufMatrix`] for wrong shapes or lengths, or the
    /// block-decode refusal.
    pub fn project(
        &self,
        t: &g::Tensor<'_>,
        input: &[f32],
        output: &mut [f32],
        count: usize,
        rounded: bool,
    ) -> Result<(), Error> {
        let (width, n) = shape(t)?;
        if count == 0
            || input.len() != count.checked_mul(width).ok_or(Error::BadLingGgufMatrix)?
            || output.len() != count.checked_mul(n).ok_or(Error::BadLingGgufMatrix)?
        {
            return Err(Error::BadLingGgufMatrix);
        }
        let _small = self.threads == 1 || width * n < self.min_weights;
        range(t, input, output, count, width, n, rounded, 0, n)
    }

    /// One row's routed experts, one expert a claim; each writes only its
    /// own `out`.
    ///
    /// Upstream: `cpu_gguf_pool.zig:223  pub fn experts`.
    ///
    /// # Errors
    /// Matrix shape or block-decode refusals.
    pub fn experts(
        &self,
        list: &mut [Expert<'_, '_>],
        input: &[f32],
        hidden: usize,
        inter: usize,
        limit: f32,
    ) -> Result<(), Error> {
        if inter == 0 || inter > 1024 || input.len() != hidden {
            return Err(Error::BadLingGgufMatrix);
        }
        for e in list.iter() {
            for (t, width) in [(&e.gate, hidden), (&e.up, hidden), (&e.down, inter)] {
                let (w, n) = shape(t)?;
                if w != width || n != hidden + inter - width {
                    return Err(Error::BadLingGgufMatrix);
                }
            }
        }
        for e in list.iter_mut() {
            if e.out.len() < hidden {
                return Err(Error::BadLingGgufMatrix);
            }
            let out = std::mem::take(&mut e.out);
            let mut expert = Expert {
                gate: e.gate,
                up: e.up,
                down: e.down,
                out: &mut out[..hidden],
            };
            Pool::expert(&mut expert, input, hidden, inter, limit)?;
            e.out = out;
        }
        Ok(())
    }

    /// Run an independent per-head callback over chunks of `count` heads.
    ///
    /// Upstream: `cpu_gguf_pool.zig:240  pub fn runHeads`.
    pub fn run_heads<C>(
        &self,
        ctx: &mut C,
        mut callback: impl FnMut(&mut C, usize, usize),
        count: usize,
        chunk: usize,
    ) {
        if count == 0 {
            return;
        }
        let step = chunk.max(1);
        let mut lo = 0;
        while lo < count {
            let hi = (lo + step).min(count);
            callback(ctx, lo, hi);
            lo = hi;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu_gguf_rows::project_validated_on;
    use tensorfold_core::gguf::TensorKind;

    fn quantized(kind: TensorKind, width: usize, n: usize, seed: usize) -> Vec<u8> {
        let block = kind.block();
        let mut bytes = vec![0u8; n * (width / block.values) * block.bytes];
        for (i, v) in bytes.iter_mut().enumerate() {
            *v = ((i * 31 + seed) % 256) as u8;
        }
        for b in 0..bytes.len() / block.bytes {
            let part = &mut bytes[b * block.bytes..][..block.bytes];
            let at = if kind == TensorKind::Q6K { 208 } else { 0 };
            let scale: u16 = if b % 2 == 0 { 0x2400 } else { 0xa400 };
            part[at..at + 2].copy_from_slice(&scale.to_le_bytes());
            if kind == TensorKind::Q4K {
                part[2..4].copy_from_slice(&0x2000u16.to_le_bytes());
            }
        }
        g::affine::validate(kind, &bytes).unwrap();
        bytes
    }

    fn tensor<'a>(name: &'a [u8], kind: TensorKind, width: usize, n: usize, bytes: &'a [u8]) -> g::Tensor<'a> {
        g::Tensor {
            name,
            kind,
            rank: 2,
            shape: [width as u64, n as u64, 1, 1],
            offset: 0,
            len: bytes.len(),
            bytes,
        }
    }

    /// Mirrors `cpu_gguf_pool_test.zig:25  test "persistent workers project Q4_K, Q6_K, Q5_0 and F32 rows with the one-thread bytes"`.
    #[test]
    fn persistent_workers_project_quants_and_f32_with_one_thread_bytes() {
        let width = 256usize;
        let n = 261usize;
        let mut input = [0f32; 8 * 256];
        for (i, v) in input.iter_mut().enumerate() {
            *v = ((i % 23) as i32 - 11) as f32 / 13.0;
        }
        let weights: Vec<f32> = (0..n * width)
            .map(|i| ((i % 29) as i32 - 14) as f32 / 17.0)
            .collect();
        let f32_bytes: Vec<u8> = weights.iter().flat_map(|v| v.to_le_bytes()).collect();
        let q4 = quantized(TensorKind::Q4K, width, n, 7);
        let q6 = quantized(TensorKind::Q6K, width, n, 11);
        let q5 = quantized(TensorKind::Q5_0, width, n, 13);
        let tensors = [
            tensor(b"q4", TensorKind::Q4K, width, n, &q4),
            tensor(b"q6", TensorKind::Q6K, width, n, &q6),
            tensor(b"q5", TensorKind::Q5_0, width, n, &q5),
            tensor(b"f32", TensorKind::F32, width, n, &f32_bytes),
        ];
        let mut want = vec![0f32; 8 * n];
        let mut got = vec![0f32; 8 * n];
        for threads in [1usize, 2, 3, 4, 8] {
            let mut pool = Pool::create(threads).unwrap();
            for min_weights in [0usize, 256 * 256] {
                pool.min_weights = min_weights;
                for t in &tensors {
                    for count in [1usize, 2, 8] {
                        for rounded in [true, false] {
                            project_validated_on(
                                t,
                                &input[..count * width],
                                &mut want[..count * n],
                                count,
                                rounded,
                                1,
                            )
                            .unwrap();
                            got[..count * n].fill(f32::NAN);
                            pool.project(
                                t,
                                &input[..count * width],
                                &mut got[..count * n],
                                count,
                                rounded,
                            )
                            .unwrap();
                            let wb: Vec<u8> = want[..count * n]
                                .iter()
                                .flat_map(|v| v.to_le_bytes())
                                .collect();
                            let gb: Vec<u8> = got[..count * n]
                                .iter()
                                .flat_map(|v| v.to_le_bytes())
                                .collect();
                            assert_eq!(wb, gb, "threads {threads} min {min_weights}");
                        }
                    }
                }
            }
            assert_eq!(
                Err(Error::BadLingGgufMatrix),
                pool.project(&tensors[0], &input[..width], &mut got[..n - 1], 1, true)
            );
        }
    }

    /// Mirrors `cpu_gguf_pool_test.zig:57  test "persistent workers run whole experts with the serial SwiGLU bytes"`.
    #[test]
    fn persistent_workers_run_whole_experts_with_serial_swiglu_bytes() {
        let hidden = 512usize;
        let inter = 256usize;
        let mut x = [0f32; 512];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i % 17) as i32 - 8) as f32 / 9.0;
        }
        let kinds = [TensorKind::Q4K, TensorKind::Q6K, TensorKind::Q5_0];
        let mut storage: Vec<Vec<u8>> = Vec::new();
        for j in 0..8 {
            storage.push(quantized(kinds[j % 3], hidden, inter, 3 * j + 1));
            storage.push(quantized(kinds[(j + 1) % 3], hidden, inter, 3 * j + 2));
            storage.push(quantized(kinds[(j + 2) % 3], inter, hidden, 3 * j + 3));
        }
        let mut got = vec![0f32; 8 * hidden];
        let mut want = vec![0f32; 8 * hidden];
        for limit in [0.0f32, 0.25] {
            for j in 0..8 {
                let gate_t = tensor(b"g", kinds[j % 3], hidden, inter, &storage[3 * j]);
                let up_t = tensor(
                    b"u",
                    kinds[(j + 1) % 3],
                    hidden,
                    inter,
                    &storage[3 * j + 1],
                );
                let down_t = tensor(
                    b"d",
                    kinds[(j + 2) % 3],
                    inter,
                    hidden,
                    &storage[3 * j + 2],
                );
                let mut gate = [0f32; 256];
                let mut up = [0f32; 256];
                project_validated_on(&gate_t, &x, &mut gate, 1, true, 1).unwrap();
                project_validated_on(&up_t, &x, &mut up, 1, true, 1).unwrap();
                for (v, u) in gate.iter_mut().zip(up.iter_mut()) {
                    let mut silu = rows::round(*v * rows::sigmoid(*v));
                    if limit > 0.0 {
                        silu = silu.min(limit);
                        *u = u.clamp(-limit, limit);
                    }
                    *v = rows::round(silu * *u);
                }
                project_validated_on(&down_t, &gate, &mut want[j * hidden..][..hidden], 1, true, 1)
                    .unwrap();
            }
            for threads in [1usize, 2, 3, 4, 8] {
                let pool = Pool::create(threads).unwrap();
                for _ in 0..3 {
                    got.fill(f32::NAN);
                    let mut experts: Vec<Expert<'_, '_>> = Vec::new();
                    let mut chunks = got.chunks_mut(hidden);
                    let mut chunk_vec: Vec<&mut [f32]> = chunks.by_ref().take(8).collect();
                    for (j, out) in chunk_vec.iter_mut().enumerate() {
                        experts.push(Expert {
                            gate: tensor(b"g", kinds[j % 3], hidden, inter, &storage[3 * j]),
                            up: tensor(
                                b"u",
                                kinds[(j + 1) % 3],
                                hidden,
                                inter,
                                &storage[3 * j + 1],
                            ),
                            down: tensor(
                                b"d",
                                kinds[(j + 2) % 3],
                                inter,
                                hidden,
                                &storage[3 * j + 2],
                            ),
                            out,
                        });
                    }
                    pool.experts(&mut experts, &x, hidden, inter, limit).unwrap();
                    let wb: Vec<u8> = want.iter().flat_map(|v| v.to_le_bytes()).collect();
                    let gb: Vec<u8> = got.iter().flat_map(|v| v.to_le_bytes()).collect();
                    assert_eq!(wb, gb, "threads {threads} limit {limit}");
                }
            }
        }
    }

    /// Mirrors `cpu_gguf_pool_test.zig:94  test "extractAllowedCpus reads sparse affinity masks in ascending order without hardcoded cores"`.
    #[test]
    fn extract_allowed_cpus_reads_sparse_masks_in_ascending_order() {
        let mask = [
            (1usize << 0) | (1usize << 3) | (1usize << 5) | (1usize << 7),
            1usize << 2,
        ];
        let mut out = [0usize; 4];
        assert_eq!(4, extract_allowed_cpus(&mask, &mut out));
        assert_eq!([0, 3, 5, 7], out);
        let mut all = [0usize; 8];
        assert_eq!(5, extract_allowed_cpus(&mask, &mut all));
        assert_eq!(usize::BITS as usize + 2, all[4]);
    }
}
