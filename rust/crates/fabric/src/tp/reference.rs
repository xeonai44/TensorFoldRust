//! Host references for the collectives: reductions in rank order, bf16 / f16
//! added in fp32 and rounded once.
//!
//! Port of `zig/src/fabric/tp/reference.zig` (165 lines) and its
//! `reference_sum_test.zig` witnesses.

use super::collective::{DType, Op};
use tensorfold_core::bf16_round;

/// bf16 bits to fp32 (exact).
///
/// Upstream: `reference.zig:13  pub fn bf16ToF32`.
pub fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

/// fp32 to bf16 bits, round to nearest even; NaN stays a quiet NaN.
///
/// Upstream: `reference.zig:18  pub const f32ToBf16 = bf16_round.bits`.
pub fn f32_to_bf16(v: f32) -> u16 {
    bf16_round::bits(v)
}

/// fp16 bits to fp32 (exact, including subnormals and NaNs).
fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign << 31);
        }
        let mut m = mant;
        let mut e: i32 = -14;
        while m & 0x400 == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x3ff;
        return f32::from_bits((sign << 31) | (((e + 127) as u32) << 23) | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits((sign << 31) | (0xff << 23) | (mant << 13));
    }
    f32::from_bits((sign << 31) | ((exp + 112) << 23) | (mant << 13))
}

/// fp32 to fp16 bits, round to nearest even; NaN stays a quiet NaN.
fn f32_to_f16(v: f32) -> u16 {
    let u = v.to_bits();
    let sign = ((u >> 16) & 0x8000) as u16;
    let exp = ((u >> 23) & 0xff) as i32;
    let mant = u & 0x7f_ffff;
    if exp == 0xff {
        if mant == 0 {
            return sign | 0x7c00;
        }
        return sign | 0x7e00;
    }
    let e = exp - 127;
    if e > 15 {
        return sign | 0x7c00;
    }
    if e >= -14 {
        let mut mm = (mant >> 13) as u16;
        let round = mant & 0x1fff;
        if round > 0x1000 || (round == 0x1000 && mm & 1 != 0) {
            mm += 1;
        }
        let mut h_exp = (e + 15) as u16;
        if mm == 0x400 {
            mm = 0;
            h_exp += 1;
        }
        if h_exp >= 31 {
            return sign | 0x7c00;
        }
        return sign | (h_exp << 10) | mm;
    }
    if e < -25 {
        return sign;
    }
    let sig = (1u32 << 23) | mant;
    let rshift = (-(e + 1)) as u32;
    let mut units = if rshift >= 32 { 0 } else { sig >> rshift };
    if rshift > 0 && rshift < 32 {
        let rem = sig & ((1u32 << rshift) - 1);
        let half = 1u32 << (rshift - 1);
        if rem > half || (rem == half && units & 1 != 0) {
            units += 1;
        }
    }
    if units >= 0x400 {
        return sign | 0x0400;
    }
    sign | (units as u16)
}

fn combine_f32(a: f32, b: f32, op: Op) -> f32 {
    match op {
        Op::Sum => a + b,
        Op::Max | Op::Min => {
            if a.is_nan() {
                b
            } else if b.is_nan() || (op == Op::Max && a >= b) || (op == Op::Min && a <= b) {
                a
            } else {
                b
            }
        }
    }
}

fn combine_f32_bytes(a: [u8; 4], b: [u8; 4], op: Op) -> [u8; 4] {
    combine_f32(f32::from_le_bytes(a), f32::from_le_bytes(b), op).to_le_bytes()
}

fn accumulate_chunks<const N: usize>(
    acc: &mut [u8],
    src: &[u8],
    mut combine: impl FnMut([u8; N], [u8; N]) -> [u8; N],
) {
    let mut off = 0usize;
    while off + N <= acc.len() {
        let aa: [u8; N] = acc[off..off + N].try_into().expect("chunk");
        let bb: [u8; N] = src[off..off + N].try_into().expect("chunk");
        let r = combine(aa, bb);
        acc[off..off + N].copy_from_slice(&r);
        off += N;
    }
}

fn accumulate_half(acc: &mut [u8], src: &[u8], op: Op, bf: bool) {
    let mut off = 0usize;
    while off + 2 <= acc.len() {
        let ab = u16::from_le_bytes([acc[off], acc[off + 1]]);
        let bb = u16::from_le_bytes([src[off], src[off + 1]]);
        let (fa, fb) = if bf {
            (bf16_to_f32(ab), bf16_to_f32(bb))
        } else {
            (f16_to_f32(ab), f16_to_f32(bb))
        };
        let r = combine_f32(fa, fb, op);
        let out = if bf { f32_to_bf16(r) } else { f32_to_f16(r) };
        acc[off..off + 2].copy_from_slice(&out.to_le_bytes());
        off += 2;
    }
}

/// One binary operation into storage: half types round after this call.
/// `reduce` keeps half sums wide instead.
///
/// Upstream: `reference.zig:59  pub fn accumulate`.
pub fn accumulate(acc: &mut [u8], src: &[u8], t: DType, op: Op) {
    assert_eq!(acc.len(), src.len());
    assert_eq!(acc.len() % t.size(), 0);
    match t {
        DType::U8 => {
            for (a, b) in acc.iter_mut().zip(src.iter()) {
                *a = match op {
                    Op::Sum => a.wrapping_add(*b),
                    Op::Max => (*a).max(*b),
                    Op::Min => (*a).min(*b),
                };
            }
        }
        DType::I32 => accumulate_chunks::<4>(acc, src, |a, b| {
            let x = i32::from_le_bytes(a);
            let y = i32::from_le_bytes(b);
            let r = match op {
                Op::Sum => x.wrapping_add(y),
                Op::Max => x.max(y),
                Op::Min => x.min(y),
            };
            r.to_le_bytes()
        }),
        DType::I64 => accumulate_chunks::<8>(acc, src, |a, b| {
            let x = i64::from_le_bytes(a);
            let y = i64::from_le_bytes(b);
            let r = match op {
                Op::Sum => x.wrapping_add(y),
                Op::Max => x.max(y),
                Op::Min => x.min(y),
            };
            r.to_le_bytes()
        }),
        DType::F32 => accumulate_chunks::<4>(acc, src, |a, b| combine_f32_bytes(a, b, op)),
        DType::F64 => accumulate_chunks::<8>(acc, src, |a, b| {
            let x = f64::from_le_bytes(a);
            let y = f64::from_le_bytes(b);
            let r = match op {
                Op::Sum => x + y,
                Op::Max => x.max(y),
                Op::Min => x.min(y),
            };
            r.to_le_bytes()
        }),
        DType::Bf16 => accumulate_half(acc, src, op, true),
        DType::F16 => accumulate_half(acc, src, op, false),
    }
}

fn sum_half(out: &mut [u8], inputs: &[&[u8]], bf: bool) {
    for i in 0..out.len() / 2 {
        let at = 2 * i;
        let first = u16::from_le_bytes([inputs[0][at], inputs[0][at + 1]]);
        let mut sum: f32 = if bf {
            bf16_to_f32(first)
        } else {
            f16_to_f32(first)
        };
        for input in &inputs[1..] {
            let bits = u16::from_le_bytes([input[at], input[at + 1]]);
            let value = if bf {
                bf16_to_f32(bits)
            } else {
                f16_to_f32(bits)
            };
            sum += value;
        }
        let bits = if bf { f32_to_bf16(sum) } else { f32_to_f16(sum) };
        out[at..at + 2].copy_from_slice(&bits.to_le_bytes());
    }
}

/// Rank-order fold; half sums use fp32 and round once. A single rank is
/// copied without arithmetic.
///
/// Upstream: `reference.zig:96  pub fn reduce`.
pub fn reduce(out: &mut [u8], inputs: &[&[u8]], t: DType, op: Op) {
    assert!(!inputs.is_empty());
    assert_eq!(out.len() % t.size(), 0);
    for input in inputs {
        assert_eq!(input.len(), out.len());
    }
    if inputs.len() > 1 && op == Op::Sum && (t == DType::Bf16 || t == DType::F16) {
        sum_half(out, inputs, t == DType::Bf16);
        return;
    }
    out.copy_from_slice(inputs[0]);
    for input in &inputs[1..] {
        accumulate(out, input, t, op);
    }
}

/// Deterministic finite test data for `rank`'s input of `bytes`: values that
/// differ per rank and position. (Upstream uses Zig's `DefaultPrng`; the port
/// uses SplitMix64 over the same seed formula, which no caller pins.)
///
/// Upstream: `reference.zig:108  pub fn fill`.
pub fn fill(out: &mut [u8], t: DType, rank: u32, seed: u64) {
    let mut state = seed ^ (rank as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut next = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let n = out.len() / t.size();
    for i in 0..n {
        // A random exponent down to 2^-23 and a full 23-bit mantissa: values
        // span enough scales that a rank-order fold is sensitive to order.
        let e = 126u32 - (next() % 23) as u32;
        let bits = (e << 23) | (next() as u32 & 0x7f_ffff);
        let x = f32::from_bits(bits) * 8.0 - 4.0;
        match t {
            DType::U8 => out[i] = next() as u8,
            DType::I32 => out[i * 4..i * 4 + 4].copy_from_slice(&(next() as i32).to_le_bytes()),
            DType::I64 => out[i * 8..i * 8 + 8].copy_from_slice(&(next() as i64).to_le_bytes()),
            DType::F32 => out[i * 4..i * 4 + 4].copy_from_slice(&x.to_bits().to_le_bytes()),
            DType::F64 => out[i * 8..i * 8 + 8]
                .copy_from_slice(&(f64::from(x) * 1.000_000_123).to_bits().to_le_bytes()),
            DType::Bf16 => out[i * 2..i * 2 + 2].copy_from_slice(&f32_to_bf16(x).to_le_bytes()),
            DType::F16 => out[i * 2..i * 2 + 2].copy_from_slice(&f32_to_f16(x).to_le_bytes()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pair(a: u16, b: u16) -> [u8; 4] {
        let mut out = [0u8; 4];
        out[0..2].copy_from_slice(&a.to_le_bytes());
        out[2..4].copy_from_slice(&b.to_le_bytes());
        out
    }

    /// Upstream: `reference.zig:133  test "bf16 rounding is nearest even"`.
    #[test]
    #[allow(clippy::excessive_precision)]
    fn bf16_rounding_is_nearest_even() {
        assert_eq!(0x3F80, f32_to_bf16(1.0));
        assert_eq!(0x3F80, f32_to_bf16(1.003_906_25));
        assert_eq!(0x3F82, f32_to_bf16(1.011_718_75));
        assert!(bf16_to_f32(f32_to_bf16(f32::NAN)).is_nan());
    }

    /// Upstream: `reference.zig:142  test "rank-order reduction of bf16 adds in fp32 and rounds once"`.
    #[test]
    fn rank_order_reduction_of_bf16_adds_in_fp32_and_rounds_once() {
        let mut a = [0u8; 4];
        let mut b = [0u8; 4];
        a[0..2].copy_from_slice(&f32_to_bf16(1.0).to_le_bytes());
        b[0..2].copy_from_slice(&f32_to_bf16(0.003_906_25).to_le_bytes());
        a[2..4].copy_from_slice(&f32_to_bf16(-2.5).to_le_bytes());
        b[2..4].copy_from_slice(&f32_to_bf16(3.0).to_le_bytes());
        let mut out = [0u8; 4];
        reduce(&mut out, &[&a, &b], DType::Bf16, Op::Sum);
        assert_eq!(f32_to_bf16(1.0), u16::from_le_bytes([out[0], out[1]]));
        assert_eq!(f32_to_bf16(0.5), u16::from_le_bytes([out[2], out[3]]));
        reduce(&mut out, &[&a, &b], DType::Bf16, Op::Max);
        assert_eq!(f32_to_bf16(3.0), u16::from_le_bytes([out[2], out[3]]));
    }

    /// Upstream: `reference.zig:155  test "integer sums wrap"`.
    #[test]
    fn integer_sums_wrap() {
        let a = i32::MAX.to_le_bytes();
        let b = 1i32.to_le_bytes();
        let mut out = [0u8; 4];
        reduce(&mut out, &[&a, &b], DType::I32, Op::Sum);
        assert_eq!(i32::MIN, i32::from_le_bytes(out));
    }

    /// Upstream: `reference.zig:164  test "tp reference f32ToBf16: the old spelling's bits on every zero, subnormal, infinity, NaN and tie"`.
    #[test]
    fn tp_reference_f32_to_bf16_matches_the_old_spelling() {
        fn spelled(x: f32) -> u16 {
            let u = x.to_bits();
            if x.is_nan() {
                return ((u >> 16) | 0x40) as u16;
            }
            let round = 0x7FFF + ((u >> 16) & 1);
            ((u.wrapping_add(round)) >> 16) as u16
        }
        let kept = |u: u32| {
            let v = f32::from_bits(u);
            let h = f32_to_bf16(v);
            assert_eq!(spelled(v), h);
            if v.is_nan() {
                assert!(bf16_to_f32(h).is_nan());
            }
        };
        for i in 0..(1u32 << 25) {
            let top: u32 = if i & (1 << 23) != 0 { 0x7f80_0000 } else { 0 };
            kept(((i >> 24) << 31) | top | (i & 0x7f_ffff));
        }
        for hi in 0..(1u32 << 16) {
            for lo in [0u32, 1, 0x7fff, 0x8000, 0x8001, 0xffff] {
                kept((hi << 16) | lo);
            }
        }
        let mut state = 1863u64;
        for _ in 0..(1u32 << 22) {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            kept((z ^ (z >> 31)) as u32);
        }
    }

    // -- reference_sum_test.zig witnesses --

    struct Fixture {
        inputs: [[u8; 4]; 4],
        want: [u8; 4],
        reordered: [u8; 4],
    }

    impl Fixture {
        fn of(world: usize, t: DType) -> Fixture {
            let bf = t == DType::Bf16;
            let one: u16 = if bf { 0x3f80 } else { 0x3c00 };
            let half: u16 = if bf { 0x3b80 } else { 0x1000 };
            let large: u16 = if bf { 0x4c00 } else { 0x7800 };
            let tiny: u16 = if bf { 0x3f80 } else { 0x1400 };
            let twice: u16 = if bf { 0x4000 } else { 0x1800 };
            let thrice: u16 = if bf { 0x4040 } else { 0x1a00 };
            Fixture {
                inputs: [
                    pair(one, large),
                    pair(half, tiny),
                    pair(half, large | 0x8000),
                    pair(half, twice),
                ],
                want: pair(
                    one + if world == 3 { 1 } else { 2 },
                    if world == 3 { 0 } else { twice },
                ),
                reordered: pair(
                    one + if world == 3 { 1 } else { 2 },
                    if world == 3 { tiny } else { thrice },
                ),
            }
        }
    }

    fn check_reference(world: usize) {
        for t in [DType::Bf16, DType::F16] {
            let f = Fixture::of(world, t);
            let views: Vec<&[u8]> = (0..world).map(|r| &f.inputs[r][..]).collect();
            let mut got = [0u8; 4];
            reduce(&mut got, &views, t, Op::Sum);
            assert_eq!(&f.want, &got);
            let mut per_rank = f.inputs[0];
            for input in &views[1..world] {
                accumulate(&mut per_rank, input, t, Op::Sum);
            }
            assert_ne!(&got[0..2], &per_rank[0..2]);
            let mut swapped = views.clone();
            swapped.swap(1, 2);
            reduce(&mut got, &swapped, t, Op::Sum);
            assert_eq!(&f.reordered, &got);
            assert_ne!(&f.want[2..4], &got[2..4]);
        }
    }

    /// Upstream: `reference_sum_test.zig:70  test "half sum: three-rank reference rounds once in fp32 rank order"`.
    #[test]
    fn half_sum_three_rank_reference_rounds_once() {
        check_reference(3);
    }

    /// Upstream: `reference_sum_test.zig:73  test "half sum: four-rank reference rounds once in fp32 rank order"`.
    #[test]
    fn half_sum_four_rank_reference_rounds_once() {
        check_reference(4);
    }

    /// Upstream: `reference_sum_test.zig:76  test "half sum: three-rank host transport matches literal bits out of place and in place"`.
    #[test]
    fn half_sum_three_rank_host_transport_matches_literal_bits() {
        for t in [DType::Bf16, DType::F16] {
            let f = Fixture::of(3, t);
            super::super::host::run(3, (), |c, rank, _| {
                let mut input = f.inputs[rank as usize];
                let mut out = [0u8; 4];
                c.all_reduce(
                    input.as_mut_ptr() as u64,
                    out.as_mut_ptr() as u64,
                    2,
                    t,
                    Op::Sum,
                    0,
                )?;
                assert_eq!(&f.want, &out);
                c.all_reduce(
                    input.as_mut_ptr() as u64,
                    input.as_mut_ptr() as u64,
                    2,
                    t,
                    Op::Sum,
                    0,
                )?;
                assert_eq!(&f.want, &input);
                Ok(())
            })
            .expect("host run");
        }
    }

    /// Upstream: `reference_sum_test.zig:79  test "half sum: four-rank host transport matches literal bits out of place and in place"`.
    #[test]
    fn half_sum_four_rank_host_transport_matches_literal_bits() {
        for t in [DType::Bf16, DType::F16] {
            let f = Fixture::of(4, t);
            super::super::host::run(4, (), |c, rank, _| {
                let mut input = f.inputs[rank as usize];
                let mut out = [0u8; 4];
                c.all_reduce(
                    input.as_mut_ptr() as u64,
                    out.as_mut_ptr() as u64,
                    2,
                    t,
                    Op::Sum,
                    0,
                )?;
                assert_eq!(&f.want, &out);
                c.all_reduce(
                    input.as_mut_ptr() as u64,
                    input.as_mut_ptr() as u64,
                    2,
                    t,
                    Op::Sum,
                    0,
                )?;
                assert_eq!(&f.want, &input);
                Ok(())
            })
            .expect("host run");
        }
    }

    /// Upstream: `reference_sum_test.zig:82  test "half sum: one rank preserves every bit and two ranks keep the binary operation's bits"`.
    #[test]
    fn half_sum_one_rank_preserves_every_bit_and_two_keep_binary_bits() {
        let patterns: [u16; 9] = [0, 0x8000, 1, 0x8001, 0x3f80, 0x7c00, 0x7f80, 0x7fff, 0xffff];
        for t in [DType::Bf16, DType::F16] {
            for left in patterns {
                for right in patterns {
                    let a = pair(left, right);
                    let b = pair(right, left);
                    let mut got = [0u8; 4];
                    reduce(&mut got, &[&a], t, Op::Sum);
                    assert_eq!(&a, &got);
                    let mut binary = a;
                    accumulate(&mut binary, &b, t, Op::Sum);
                    reduce(&mut got, &[&a, &b], t, Op::Sum);
                    assert_eq!(&binary, &got);
                }
            }
        }
    }

    /// Upstream: `reference_sum_test.zig:103  fn kernelSum`.
    fn kernel_sum(out: &mut [u8], own: &[u8], inbox: &[&[u8]], rank: usize, t: DType) {
        let size = t.size();
        for i in 0..out.len() / size {
            let mut acc: f32 = 0.0;
            for (r, copy) in inbox.iter().enumerate() {
                let src = if r == rank { own } else { *copy };
                let x: f32 = if t == DType::Bf16 {
                    bf16_to_f32(u16::from_le_bytes([src[2 * i], src[2 * i + 1]]))
                } else {
                    f32::from_le_bytes([
                        src[4 * i],
                        src[4 * i + 1],
                        src[4 * i + 2],
                        src[4 * i + 3],
                    ])
                };
                acc = if r == 0 { x } else { acc + x };
            }
            if t == DType::Bf16 {
                out[2 * i..2 * i + 2].copy_from_slice(&f32_to_bf16(acc).to_le_bytes());
            } else {
                out[4 * i..4 * i + 4].copy_from_slice(&acc.to_bits().to_le_bytes());
            }
        }
    }

    /// Upstream: `reference_sum_test.zig:122  test "mailbox sum: 2 to 8 ranks, each staging its own shard locally, get reference.reduce's bits on every rank"`.
    #[test]
    #[allow(clippy::needless_range_loop)]
    fn mailbox_sum_two_to_eight_ranks_match_reference_bits() {
        let n = 4096;
        let mut bufs = [[0u8; 4096]; 8];
        let mut got = [0u8; 4096];
        let mut want = [0u8; 4096];
        for t in [DType::F32, DType::Bf16] {
            for world in 2..9usize {
                for r in 0..world {
                    fill(&mut bufs[r], t, r as u32, 0x6d61_696c + world as u64);
                }
                let views: Vec<&[u8]> = (0..world).map(|r| &bufs[r][..n]).collect();
                reduce(&mut want, &views, t, Op::Sum);
                for rank in 0..world {
                    {
                        let inbox: Vec<&[u8]> = (0..world).map(|r| &bufs[r][..n]).collect();
                        kernel_sum(&mut got, &bufs[rank][..n], &inbox, rank, t);
                    }
                    assert_eq!(&want[..], &got[..]);
                }
                if world == 2 {
                    let mut binary = bufs[0];
                    accumulate(&mut binary[..n], &bufs[1][..n], t, Op::Sum);
                    assert_eq!(&binary[..n], &want[..n]);
                }
                if world > 2 && t == DType::F32 {
                    let reversed: Vec<&[u8]> = (0..world).map(|r| &bufs[world - 1 - r][..n]).collect();
                    let mut other = [0u8; 4096];
                    reduce(&mut other, &reversed, t, Op::Sum);
                    assert_ne!(&want[..], &other[..]);
                }
            }
        }
    }

    /// Upstream: `reference_sum_test.zig:153  test "mailbox sum: rank 0's value starts the fold, so a lone negative zero keeps its sign"`.
    #[test]
    fn mailbox_sum_rank_zero_starts_the_fold_negative_zero_keeps_its_sign() {
        let neg = (-0.0f32).to_bits().to_le_bytes();
        let mut got = [0u8; 4];
        kernel_sum(&mut got, &neg, &[&neg, &neg, &neg], 1, DType::F32);
        assert_eq!(0x8000_0000, u32::from_le_bytes(got));
        let mut want = [0u8; 4];
        reduce(&mut want, &[&neg, &neg, &neg], DType::F32, Op::Sum);
        assert_eq!(&want, &got);
    }

}
