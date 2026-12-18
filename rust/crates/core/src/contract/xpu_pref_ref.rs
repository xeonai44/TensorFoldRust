//! XPU_ATTN_PREF decode attention (attn_pref or attn_pref8, attn_tail,
//! attn_merge2): geometry, bounds and controls.
//!
//! Port of `zig/src/core/contract/xpu_pref_ref.zig` (313 lines). The fixture
//! is `xpu_attn_ref`'s (its allocator is gone), the seeded int8 cache uses the
//! validated Zig-exact [`Random`], and the int8 quantized values are `i8` kept
//! as their `u8` bits, as upstream bit-casts them.

use crate::contract::rows::Fill;
use crate::contract::xpu_attn_ref as attn;
use crate::contract::zig_random::Random;
use crate::contract::{Accum, Elem, Shape, Spec, Tile, from_bf16, to_bf16};

pub const PREMIN: usize = 1024; // decode.cl's PREMIN
pub const PREW: usize = 16; // decode.cl's PREW
pub const CHUNK: usize = 128; // the chunk size the registrations run: XPU_ATTN_PREF=128
const SPLIT: usize = attn::SPLIT;
const KV_WIDTH: usize = attn::KV_WIDTH;
const HEAD_DIM: usize = attn::HEAD_DIM;

/// decode.cl's pref_base: the row at `pos` reads its keys below it from prefix
/// chunks.
///
/// Upstream: `xpu_pref_ref.zig:15  pub fn prefBase`.
pub fn pref_base(pos: usize, ch: usize) -> usize {
    if pos < PREMIN + PREW {
        0
    } else {
        ((pos - PREW) / ch) * ch
    }
}

/// The chunks a round whose rows reach position `top` launches (forward's
/// nch); 0 keeps attn_decode.
///
/// Upstream: `xpu_pref_ref.zig:20  pub fn chunksAt`.
pub fn chunks_at(top: usize, ch: usize) -> usize {
    if ch != 0 && top >= PREMIN + 16 {
        (top - 16) / ch
    } else {
        0
    }
}

/// The tail slices a round launches: the most any row uses past its prefix.
///
/// Upstream: `xpu_pref_ref.zig:25  pub fn tailSlices`.
pub fn tail_slices(ch: usize) -> usize {
    (ch.max(PREMIN) + 16).div_ceil(SPLIT)
}

/// A round's launches: chunk size, chunks and tail slices launched, and the
/// base attn_tail gets (ch; a control 0).
///
/// Upstream: `xpu_pref_ref.zig:30  pub const Plan`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub ch: usize,
    pub nch: usize,
    pub nst: usize,
    pub tail_pre: usize,
}

/// The registered plan of a one-stream round at p0 (rows up to p0 + 15), or a
/// planted control's.
///
/// Upstream: `xpu_pref_ref.zig:33  pub fn plan`.
pub fn plan(p0: usize, ch: usize, drop_chunk: bool, tail_from_zero: bool) -> Plan {
    let nch = chunks_at(p0 + 15, ch);
    Plan {
        ch,
        nch: if drop_chunk { nch - 1 } else { nch },
        nst: tail_slices(ch),
        tail_pre: if tail_from_zero { 0 } else { ch },
    }
}

/// Why a key count was not written.
///
/// Upstream: `xpu_pref_ref.zig:39  pub fn counts`'s error set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnwrittenPartial,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("UnwrittenPartial")
    }
}

impl std::error::Error for Error {}

/// How often attn_merge2 weighs each key of the row at `last` (w.len =
/// last + 1), from the kernels' index arithmetic.
///
/// Upstream: `xpu_pref_ref.zig:39  pub fn counts`.
///
/// # Errors
/// [`Error::UnwrittenPartial`] when the row needs more tail slices than the
/// plan launches.
pub fn counts(last: usize, p: Plan, w: &mut [u8]) -> Result<(), Error> {
    w.fill(0);
    let pb = pref_base(last, p.ch);
    let nc = pb / p.ch;
    for ci in 0..nc {
        if ci >= p.nch {
            continue; // a chunk the launch skipped: zero partials, weightless
        }
        for slot in w[ci * p.ch..(ci + 1) * p.ch].iter_mut() {
            *slot += 1;
        }
    }
    let used = (last - pb) / SPLIT + 1; // the slices attn_merge2 reads
    if used > p.nst {
        return Err(Error::UnwrittenPartial);
    }
    let tb = if p.tail_pre != 0 {
        pref_base(last, p.tail_pre)
    } else {
        0
    };
    for sp in 0..used.min(p.nst) {
        let j0 = sp * SPLIT + tb;
        if j0 > last {
            continue;
        }
        for slot in w[j0..(j0 + SPLIT).min(last + 1)].iter_mut() {
            *slot += 1;
        }
    }
    Ok(())
}

/// Served shapes: k is the root's visible keys (p0 + 1); every one launches
/// prefix chunks at the registered chunk.
///
/// Upstream: `xpu_pref_ref.zig:58  pub const served`.
pub const SERVED: [Shape; 13] = [
    Shape {
        rows: 1,
        n: attn::WIDTH,
        k: 1041,
    }, // the root at pref_base 1024: the single-shape gates and controls
    Shape {
        rows: 16,
        n: attn::WIDTH,
        k: 1041,
    },
    Shape {
        rows: 1,
        n: attn::WIDTH,
        k: 1026,
    }, // the first round with chunks: every row still on its tail
    Shape {
        rows: 16,
        n: attn::WIDTH,
        k: 1026,
    },
    Shape {
        rows: 4,
        n: attn::WIDTH,
        k: 1040,
    },
    Shape {
        rows: 1,
        n: attn::WIDTH,
        k: 1042,
    },
    Shape {
        rows: 1,
        n: attn::WIDTH,
        k: 1168,
    },
    Shape {
        rows: 16,
        n: attn::WIDTH,
        k: 1168,
    },
    Shape {
        rows: 1,
        n: attn::WIDTH,
        k: 1169,
    }, // position 1168: pref_base moves to 1152
    Shape {
        rows: 4,
        n: attn::WIDTH,
        k: 8193,
    },
    Shape {
        rows: 16,
        n: attn::WIDTH,
        k: 8193,
    },
    Shape {
        rows: 1,
        n: attn::WIDTH,
        k: 32769,
    },
    Shape {
        rows: 16,
        n: attn::WIDTH,
        k: 32769,
    },
];

/// The cache a round reads.
///
/// Upstream: `xpu_pref_ref.zig:74  pub const Cache`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cache {
    Bf16,
    Int8,
}

/// The fp32 chain (chunk DPAS, tail slices, merge2) as attn's, then the
/// probabilities' bf16 rounding as fp32 steps.
///
/// Upstream: `xpu_pref_ref.zig:77  fn chain`.
fn chain(s: Shape) -> usize {
    let nch = chunks_at(s.k - 1 + 15, CHUNK);
    16 + 4 + 2 * SPLIT.max(CHUNK / 16) + 2 * (nch + tail_slices(CHUNK))
}

/// bf16 P on 2^-8 each: |out - want| <= 2u/(1-u) mag, which (2^17 + 2^10) fp32
/// roundings cover.
///
/// Upstream: `xpu_pref_ref.zig:83  fn depthBf16`.
fn depth_bf16(s: Shape) -> usize {
    chain(s) + (1 << 17) + (1 << 10)
}

/// attn_pref8 also rounds P times the value scale to bf16: (3u + u^2)/(1-u)
/// mag, under 3 * 2^16 + 2^12 fp32 roundings.
///
/// Upstream: `xpu_pref_ref.zig:88  fn depthInt8`.
fn depth_int8(s: Shape) -> usize {
    chain(s) + 3 * (1 << 16) + (1 << 12)
}

/// The kernel's registration for a cache.
///
/// Upstream: `xpu_pref_ref.zig:92  pub fn spec`.
pub fn spec(cache: Cache) -> Spec<'static> {
    let (name, depth) = match cache {
        Cache::Bf16 => (
            "xpu attn_pref + attn_tail + attn_merge2 (XPU_ATTN_PREF=128, bf16 cache, tree)",
            depth_bf16 as fn(Shape) -> usize,
        ),
        Cache::Int8 => (
            "xpu attn_pref8 + attn_tail + attn_merge2 (XPU_ATTN_PREF=128, int8 cache, tree)",
            depth_int8 as fn(Shape) -> usize,
        ),
    };
    Spec {
        ops: if cache == Cache::Bf16 { 8.0 } else { 10.0 },
        tiles: [
            Tile {
                size: 16,
                ..Tile::default()
            },
            Tile::default(),
            Tile {
                size: PREMIN + PREW + CHUNK,
                min: PREMIN + 2,
                ..Tile::default()
            },
        ],
        ..Spec::new(name, Accum::F32, depth, Elem::Bf16, &SERVED)
    }
}

/// A shape the opt-in serves: attention's, with a round that launches chunks.
///
/// Upstream: `xpu_pref_ref.zig:108  pub fn valid`.
pub fn valid(s: Shape) -> bool {
    attn::valid(s) && chunks_at(s.k - 1 + 15, CHUNK) > 0
}

/// The float64 attention when key j of each row counts as often as `p` merges
/// it; mag as attn's reference.
///
/// Upstream: `xpu_pref_ref.zig:113  pub fn reference`.
///
/// # Errors
/// [`Error::UnwrittenPartial`] from [`counts`].
pub fn reference(
    f: &attn::Fixture,
    p: Plan,
    want: &mut [f64],
    mag: &mut [f64],
) -> Result<(), Error> {
    let n = f.shape.k + f.shape.rows;
    let mut w = vec![0u8; n];
    let mut e = vec![0f64; n];
    for t in 0..f.shape.rows {
        let last = f.keys(t) - 1;
        counts(last, p, &mut w[..last + 1])?;
        for h in 0..attn::Q_HEADS {
            let hk = h / (attn::Q_HEADS / attn::KV_HEADS);
            let mut top = f64::NEG_INFINITY;
            for (j, s) in e[..last + 1].iter_mut().enumerate() {
                let mut dot = 0.0;
                let kr = f.key_row(t, j);
                for d in 0..HEAD_DIM {
                    dot += f64::from(from_bf16(f.q[(t * attn::Q_HEADS + h) * HEAD_DIM + d]))
                        * f64::from(from_bf16(f.k[(kr * attn::KV_HEADS + hk) * HEAD_DIM + d]));
                }
                *s = dot * attn::SCALE;
                if w[j] != 0 {
                    top = if s.is_nan() || top.is_nan() {
                        f64::NAN
                    } else {
                        top.max(*s)
                    };
                }
            }
            let mut den = 0.0;
            for (s, kk) in e[..last + 1].iter_mut().zip(&w[..last + 1]) {
                *s = if *kk == 0 {
                    0.0
                } else {
                    f64::from(*kk) * (*s - top).exp()
                };
                den += *s;
            }
            let at = (t * attn::Q_HEADS + h) * HEAD_DIM;
            want[at..][..HEAD_DIM].fill(0.0);
            mag[at..][..HEAD_DIM].fill(0.0);
            for (j, s) in e[..last + 1].iter().enumerate() {
                if w[j] == 0 {
                    continue;
                }
                for d in 0..HEAD_DIM {
                    let term = s / den
                        * f64::from(from_bf16(
                            f.v[(f.key_row(t, j) * attn::KV_HEADS + hk) * HEAD_DIM + d],
                        ));
                    want[at + d] += term;
                    mag[at + d] += term.abs();
                }
            }
        }
    }
    Ok(())
}

/// The int8 cache attn_pref8 and attn_tail read: per (position, K/V head) 256
/// int8 then, past cap rows, f32 scales.
///
/// Upstream: `xpu_pref_ref.zig:153  pub const Int8`.
pub struct Int8 {
    pub kc: Vec<u8>,
    pub vc: Vec<u8>,
    pub cap: usize,
}

/// 2^e as f32.
///
/// Upstream: `xpu_pref_ref.zig:155  fn pow2`.
fn pow2(e: i32) -> f32 {
    2f32.powi(e)
}

/// Refills f.k and f.v as int8 times power-of-two scales (exact in bf16) and
/// returns the device cache bytes.
///
/// Upstream: `xpu_pref_ref.zig:160  pub fn int8Cache`.
pub fn int8_cache(f: &mut attn::Fixture, fill: Fill, seed: u64) -> Int8 {
    let cap = f.shape.k - 1 + f.shape.rows;
    let len = cap * (KV_WIDTH + 4 * attn::KV_HEADS);
    let mut kc = vec![0u8; len];
    let mut vc = vec![0u8; len];
    let mut rng = Random::new(seed ^ 0x8b8b);
    for pos in 0..cap {
        for hk in 0..attn::KV_HEADS {
            let row = pos * attn::KV_HEADS + hk;
            let mut ks = pow2(-7 - ((pos * 3 + hk) % 3) as i32);
            let mut vs = pow2(-6 - ((pos + 2 * hk) % 3) as i32);
            if fill == Fill::Stress {
                // q = k = 0 and one value a row: v = 8 * int8, exact
                ks = 1.0;
                vs = 8.0;
            }
            if fill == Fill::Nonfinite && pos == 0 && hk == 1 {
                vs = f32::INFINITY;
            }
            kc[cap * KV_WIDTH + 4 * row..][..4].copy_from_slice(&ks.to_bits().to_le_bytes());
            vc[cap * KV_WIDTH + 4 * row..][..4].copy_from_slice(&vs.to_bits().to_le_bytes());
            for d in 0..HEAD_DIM {
                let i = row * HEAD_DIM + d;
                let mut kq = rng.int_range_i8(-127, 127);
                let mut vq = rng.int_range_i8(-127, 127);
                if fill == Fill::Stress {
                    kq = 0;
                    vq = (from_bf16(f.v[i]) / 8.0) as i8;
                }
                if fill == Fill::Nonfinite && pos == 0 && hk == 1 && vq == 0 {
                    vq = 1; // infinite scale times nonzero int8
                }
                kc[i] = kq as u8;
                vc[i] = vq as u8;
                f.k[i] = to_bf16(f32::from(kq) * ks);
                f.v[i] = to_bf16(f32::from(vq) * vs);
            }
        }
    }
    Int8 { kc, vc, cap }
}

/// A fixture of `s` filled as asked.
///
/// Upstream: `xpu_pref_ref.zig:196  fn fixture`.
#[cfg(test)]
fn fixture(s: Shape, fill: Fill, seed: u64) -> attn::Fixture {
    let mut f = attn::Fixture::init(s).unwrap();
    f.fill(fill, seed);
    f
}

/// Upstream: `xpu_pref_ref.zig:202  test "XPU attention: prefix chunks and
/// tail slices weigh every visible key once, within the launched slices"`.
#[test]
fn prefix_chunks_and_tail_slices_weigh_every_visible_key_once() {
    let mut w = [0u8; 40000];
    let far = [2000usize, 4111, 4112, 8192, 8193, 16000, 32769, 35000];
    for ch in [64usize, 96, 128, 1024, 4096] {
        for i in 0..275 + far.len() {
            let p0 = if i < 275 { 1025 + i } else { far[i - 275] };
            let p = plan(p0, ch, false, false);
            if p.nch == 0 {
                continue; // the round stays on attn_decode
            }
            for last in p0..p0 + 16 {
                counts(last, p, &mut w[..last + 1]).unwrap();
                for x in &w[..last + 1] {
                    assert_eq!(*x, 1);
                }
                assert!(pref_base(last, ch) / ch <= p.nch);
            }
        }
        assert_eq!(chunks_at(1024 + 15, ch), 0); // p0 1024 stays on attn_decode
    }
}

/// Upstream: `xpu_pref_ref.zig:220  test "XPU attention: prefix controls drop
/// a chunk or re-read the prefix, past the bound at their first shape"`.
#[test]
fn prefix_controls_drop_a_chunk_or_reread_the_prefix() {
    use crate::contract::bound;
    use crate::wyhash::Wyhash;
    for cache in [Cache::Bf16, Cache::Int8] {
        for plant in [[true, false], [false, true]] {
            let name = if plant[0] {
                "control: xpu prefix attention dropping its last chunk"
            } else {
                "control: xpu attn_tail from key 0, without its prefix base"
            };
            let s = SERVED[0];
            let mut f = fixture(s, Fill::Random, Wyhash::hash(0x6b63, name.as_bytes()));
            if cache == Cache::Int8 {
                let _q8 = int8_cache(&mut f, Fill::Random, Wyhash::hash(0x6b63, name.as_bytes()));
            }
            let mut want = [0f64; attn::WIDTH];
            let mut mag = [0f64; attn::WIDTH];
            let mut got = [0f64; attn::WIDTH];
            let mut gmag = [0f64; attn::WIDTH];
            f.reference(&mut want, &mut mag);
            reference(&f, plan(s.k - 1, CHUNK, false, false), &mut got, &mut gmag).unwrap();
            for (x, y) in want.iter().zip(&got) {
                assert!((x - y).abs() <= 1e-12);
            }
            reference(
                &f,
                plan(s.k - 1, CHUNK, plant[0], plant[1]),
                &mut got,
                &mut gmag,
            )
            .unwrap();
            let mut worst: f64 = 0.0;
            for ((x, m), y) in want.iter().zip(&mag).zip(&got) {
                worst = worst.max((y - x).abs() / bound(&spec(cache), s, *x, *m));
            }
            assert!(worst > 1.0, "{worst}");
        }
    }
}

/// Upstream: `xpu_pref_ref.zig:247  test "XPU attention: prefix bounds cover
/// bf16 probabilities, and the int8 cache's second rounding"`.
#[test]
fn prefix_bounds_cover_bf16_probabilities_and_the_int8_caches_second_rounding() {
    use crate::contract::{bound, to_bf16};
    let u: f64 = 1.0 / 256.0; // 2^-8, the bf16 probability's unit roundoff
    let mut fp32 = spec(Cache::Bf16);
    fp32.depth = chain;
    for s in SERVED {
        let b16 = bound(&spec(Cache::Bf16), s, 0.0, 1.0) - bound(&fp32, s, 0.0, 1.0);
        let b8 = bound(&spec(Cache::Int8), s, 0.0, 1.0) - bound(&fp32, s, 0.0, 1.0);
        assert!(b16 >= 2.0 * u / (1.0 - u));
        assert!(b8 >= (3.0 * u + u * u) / (1.0 - u));
    }
    // bf16 probabilities on a fixture, merged in float64: inside the
    // registered bound, and not inside attn's
    let f = fixture(SERVED[0], Fill::Random, 0x6b63);
    let mut want = [0f64; attn::WIDTH];
    let mut mag = [0f64; attn::WIDTH];
    f.reference(&mut want, &mut mag);
    let mut worst: f64 = 0.0;
    let mut old: f64 = 0.0;
    let last = f.keys(0) - 1;
    for h in 0..attn::Q_HEADS {
        let hk = h / 6;
        let mut s = [0f64; 1042];
        let mut top = f64::NEG_INFINITY;
        for (j, x) in s[..last + 1].iter_mut().enumerate() {
            let mut dot = 0.0;
            for d in 0..HEAD_DIM {
                dot += f64::from(from_bf16(f.q[h * HEAD_DIM + d]))
                    * f64::from(from_bf16(
                        f.k[(f.key_row(0, j) * attn::KV_HEADS + hk) * HEAD_DIM + d],
                    ));
            }
            *x = dot * attn::SCALE;
            top = top.max(*x);
        }
        let mut den = 0.0;
        for (j, x) in s[..last + 1].iter_mut().enumerate() {
            let e = (*x - top).exp();
            *x = if j < pref_base(last, CHUNK) {
                f64::from(from_bf16(to_bf16(e as f32)))
            } else {
                e
            };
            den += *x;
        }
        for d in 0..HEAD_DIM {
            let mut num = 0.0;
            for (j, x) in s[..last + 1].iter().enumerate() {
                num += x * f64::from(from_bf16(
                    f.v[(f.key_row(0, j) * attn::KV_HEADS + hk) * HEAD_DIM + d],
                ));
            }
            let i = h * HEAD_DIM + d;
            let got = num / den;
            worst = worst
                .max((got - want[i]).abs() / bound(&spec(Cache::Bf16), SERVED[0], want[i], mag[i]));
            old = old.max((got - want[i]).abs() / bound(&attn::spec(), SERVED[0], want[i], mag[i]));
        }
    }
    assert!(worst <= 1.0 && old > 1.0, "{worst} {old}");
}

/// Upstream: `xpu_pref_ref.zig:294  test "XPU attention: the int8 cache
/// dequantizes to the fixture's keys and values exactly"`.
#[test]
fn the_int8_cache_dequantizes_to_the_fixtures_keys_and_values_exactly() {
    use crate::contract::class_of;
    for fill in [Fill::Random, Fill::Nonfinite, Fill::Stress] {
        let mut f = fixture(SERVED[0], fill, 0x6b63);
        let q8 = int8_cache(&mut f, fill, 0x6b63);
        for row in 0..q8.cap * attn::KV_HEADS {
            let ks = f32::from_bits(u32::from_le_bytes(
                q8.kc[q8.cap * KV_WIDTH + 4 * row..][..4]
                    .try_into()
                    .unwrap(),
            ));
            let vs = f32::from_bits(u32::from_le_bytes(
                q8.vc[q8.cap * KV_WIDTH + 4 * row..][..4]
                    .try_into()
                    .unwrap(),
            ));
            for i in row * HEAD_DIM..(row + 1) * HEAD_DIM {
                assert_eq!(f32::from(q8.kc[i] as i8) * ks, from_bf16(f.k[i]));
                let v = f32::from(q8.vc[i] as i8) * vs;
                assert_eq!(
                    class_of(f64::from(v)),
                    class_of(f64::from(from_bf16(f.v[i])))
                );
                if v.is_finite() {
                    assert_eq!(v, from_bf16(f.v[i]));
                }
            }
        }
        if fill == Fill::Nonfinite {
            assert!(from_bf16(f.v[KV_WIDTH / attn::KV_HEADS]).is_infinite());
        }
    }
}
