//! The loader's bounded affine-3 staging: one shared scratch pair, including
//! a final partial expert chunk.
//!
//! Port of `zig/src/families/qwen3_5/cuda_expert_pack.zig` (52 lines):
//! `limit` (`:6`), `chunks` (`:7`) and its inline walk (`:36`), plus the
//! `Affine3Experts` sizing it reads from `zig/src/cuda/experts3.zig:141-153`
//! (`scratchBytes`/`bytes`) and `Affine4Experts.bytes`
//! (`zig/src/cuda/experts.zig:246`), reusing the host byte formulas already
//! ported in [`crate::cuda_weights`] (`affine3_experts_bytes`/
//! `affine4_experts_bytes`, exposed `pub(crate)` here so loader sizing and
//! the staging bound share one formula).
//!
//! Labelled adaptations: Zig's `ctx`/`comptime pack` pair becomes the safe
//! [`Packer`] trait (one method, the same arguments); checked host address
//! arithmetic refuses [`Error::StageTooSmall`] on overflow where Zig would
//! wrap/trap.

use crate::cuda_weights::{affine3_experts_bytes, affine4_experts_bytes};
use crate::loop_weights::aligned;

/// Experts a 3-bit pack takes at once: its widened words and their 4-bit
/// blocks sit in the stage beside the raw parts.
///
/// Upstream: `cuda_expert_pack.zig:6  pub const limit`.
pub const LIMIT: usize = 32;

/// `Affine3Experts.scratchBytes` (`experts3.zig:141`): the widened words,
/// then their 4-bit blocks.
#[must_use]
pub fn scratch_bytes(count: usize, n: usize, k: usize) -> (usize, usize) {
    (count * n * k / 2, affine4_experts_bytes(count, n, k))
}

/// `Affine3Experts.bytes` (`experts3.zig:146`): `[E][n/32][k/64][224]` int32.
#[must_use]
pub fn bytes(count: usize, n: usize, k: usize) -> usize {
    affine3_experts_bytes(count, n, k)
}

/// The affine-3 packer `chunks` drives (`ctx` plus `pack` upstream).
pub trait Packer {
    type Error;

    /// Pack `count` experts from raw words/scales/biases at `w`/`s`/`b` into
    /// `out`'s `mi`-th of `m` interleaved tables through `scratch`.
    ///
    /// # Errors
    /// The packer's own refusal.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors upstream cuda_expert_pack.zig:15's pack arguments"
    )]
    fn pack(
        &mut self,
        w: u64,
        s: u64,
        b: u64,
        scratch: [u64; 2],
        out: u64,
        count: usize,
        n: usize,
        k: usize,
        m: usize,
        mi: usize,
    ) -> Result<(), Self::Error>;
}

/// Why `chunks` refused before or while packing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error<E> {
    /// The stage cannot hold `aligned(raw_len)` plus both scratch parts
    /// (upstream `error.StageTooSmall`).
    StageTooSmall,
    /// One pack call refused.
    Pack(E),
}

impl<E: std::fmt::Display> std::fmt::Display for Error<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::StageTooSmall => f.write_str("StageTooSmall"),
            Error::Pack(e) => e.fmt(f),
        }
    }
}

impl<E: std::fmt::Debug + std::fmt::Display> std::error::Error for Error<E> {}

fn overflow<E>() -> Error<E> {
    Error::StageTooSmall
}

/// Pack `count` experts through one shared scratch pair, [`LIMIT`] experts a
/// call, including the final partial chunk.
///
/// Upstream: `cuda_expert_pack.zig:7  pub fn chunks`.
///
/// # Errors
/// [`Error::StageTooSmall`] when `capacity` cannot hold the aligned raw parts
/// and `scratch_bytes(LIMIT, n, k)` (or host address arithmetic overflows), or
/// [`Error::Pack`] forwarding the packer's refusal.
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors upstream cuda_expert_pack.zig:7's arguments"
)]
pub fn chunks<P: Packer>(
    pack: &mut P,
    stage: u64,
    capacity: usize,
    raw: [u64; 3],
    raw_len: usize,
    out: u64,
    count: usize,
    n: usize,
    k: usize,
    m: usize,
    mi: usize,
) -> Result<(), Error<P::Error>> {
    let at = aligned(raw_len);
    let size = scratch_bytes(LIMIT, n, k);
    let need = at
        .checked_add(aligned(size.0))
        .and_then(|v| v.checked_add(size.1))
        .ok_or_else(overflow)?;
    if need > capacity {
        return Err(Error::StageTooSmall);
    }
    let scratch1 = stage.checked_add(at as u64).ok_or_else(overflow)?;
    let scratch2 = scratch1
        .checked_add(aligned(size.0) as u64)
        .ok_or_else(overflow)?;
    let scratch = [scratch1, scratch2];
    let mut c: usize = 0;
    while c < count {
        let sb = c
            .checked_mul(n)
            .and_then(|v| v.checked_mul(k / 64))
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(overflow)? as u64;
        let w = c
            .checked_mul(n)
            .and_then(|v| v.checked_mul(k))
            .and_then(|v| v.checked_mul(3))
            .map(|v| v / 8)
            .and_then(|v| u64::try_from(v).ok())
            .and_then(|v| raw[0].checked_add(v))
            .ok_or_else(overflow)?;
        let s = raw[1].checked_add(sb).ok_or_else(overflow)?;
        let b = raw[2].checked_add(sb).ok_or_else(overflow)?;
        let out_at = c
            .checked_mul(m)
            .and_then(|v| v.checked_mul(bytes(1, n, k)))
            .and_then(|v| u64::try_from(v).ok())
            .and_then(|v| out.checked_add(v))
            .ok_or_else(overflow)?;
        pack.pack(w, s, b, scratch, out_at, LIMIT.min(count - c), n, k, m, mi)
            .map_err(Error::Pack)?;
        c += LIMIT;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda_expert_pack.zig:18-35`'s `Mock`, including its argument
    /// assertions on `n`, `k`, `m` and `mi`.
    #[derive(Default)]
    struct Mock {
        calls: usize,
        counts: [usize; 2],
        raw: [[u64; 3]; 2],
        out: [u64; 2],
        scratch: [u64; 2],
    }

    impl Packer for Mock {
        type Error = ();

        fn pack(
            &mut self,
            w: u64,
            s: u64,
            b: u64,
            tmp: [u64; 2],
            out: u64,
            count: usize,
            n: usize,
            k: usize,
            m: usize,
            mi: usize,
        ) -> Result<(), ()> {
            assert_eq!(n, 64);
            assert_eq!(k, 128);
            assert_eq!(m, 2);
            assert_eq!(mi, 1);
            self.counts[self.calls] = count;
            self.raw[self.calls] = [w, s, b];
            self.out[self.calls] = out;
            self.scratch = tmp;
            self.calls += 1;
            Ok(())
        }
    }

    /// Mirrors `cuda_expert_pack.zig:36  test "the loader's chunks bound the
    /// scratch and pack 32 experts then 3"`.
    #[test]
    fn the_loaders_chunks_bound_the_scratch_and_pack_32_experts_then_3() {
        let n = 64;
        let k = 128;
        let count = 35;
        let raw_len = count * (n * k * 3 / 8 + 2 * n * (k / 64) * 2);
        let size = scratch_bytes(LIMIT, n, k);
        let capacity = aligned(raw_len) + aligned(size.0) + size.1;
        let mut mock = Mock::default();
        assert_eq!(
            chunks(
                &mut mock,
                0x100000,
                capacity - 1,
                [1000, 2000, 3000],
                raw_len,
                6000,
                count,
                n,
                k,
                2,
                1
            ),
            Err(Error::StageTooSmall)
        );
        assert_eq!(mock.calls, 0);
        chunks(
            &mut mock,
            0x100000,
            capacity,
            [1000, 2000, 3000],
            raw_len,
            6000,
            count,
            n,
            k,
            2,
            1,
        )
        .unwrap();
        assert_eq!(mock.counts, [32, 3]);
        assert_eq!(
            mock.raw[1],
            [
                1000 + (32 * n * k * 3 / 8) as u64,
                2000 + (32 * n * (k / 64) * 2) as u64,
                3000 + (32 * n * (k / 64) * 2) as u64
            ]
        );
        assert_eq!(mock.out[1], 6000 + (32 * 2 * bytes(1, n, k)) as u64);
        assert_eq!(mock.scratch[0], 0x100000 + aligned(raw_len) as u64);
        assert_eq!(mock.scratch[1] + size.1 as u64, 0x100000 + capacity as u64);
    }

    /// Port-added: exact chunk multiples, empty counts, sub-chunk counts and
    /// overflow refusal.
    #[test]
    fn chunks_bound_partial_and_exact_chunks_and_refuse_overflow() {
        let (n, k) = (64, 128);
        let size = scratch_bytes(LIMIT, n, k);
        let raw_len = 64 * (n * k * 3 / 8 + 2 * n * (k / 64) * 2);
        let capacity = aligned(raw_len) + aligned(size.0) + size.1;
        let mut mock = Mock::default();
        chunks(&mut mock, 0, capacity, [0, 0, 0], raw_len, 0, 0, n, k, 2, 1).unwrap();
        assert_eq!(mock.calls, 0);
        chunks(
            &mut mock,
            0,
            capacity,
            [0, 0, 0],
            raw_len,
            0,
            64,
            n,
            k,
            2,
            1,
        )
        .unwrap();
        assert_eq!(mock.counts, [32, 32]);
        assert_eq!(mock.out, [0, (32 * 2 * bytes(1, n, k)) as u64]);
        assert_eq!(bytes(2, 512, 2048), 2 * 16 * 32 * 224 * 4);
        assert_eq!(
            scratch_bytes(32, 64, 128),
            (32 * 64 * 128 / 2, 32 * 2 * 2 * 288 * 4)
        );
        assert_eq!(
            chunks(
                &mut mock,
                0,
                capacity,
                [0, 0, 0],
                usize::MAX / 2,
                0,
                1,
                n,
                k,
                2,
                1
            ),
            Err(Error::StageTooSmall)
        );
        assert_eq!(
            chunks(
                &mut mock,
                u64::MAX,
                capacity,
                [0, 0, 0],
                0,
                0,
                1,
                n,
                k,
                2,
                1
            ),
            Err(Error::StageTooSmall)
        );
    }
}
