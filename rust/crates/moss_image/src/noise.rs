//! The pipeline's seeded starting latents: `torch.randn` on a CPU generator,
//! as torch's x86 AVX2 path computes them.
//!
//! Port of `zig/src/families/moss_image/noise.zig` (185 lines). The eight-wide
//! vector operations are written lane by lane; every lane keeps the source's
//! fused multiply-add and bit operations.

// Altered port of PyTorch's mt19937/normal_fill (BSD-3) and avx_mathfun.h's
// log/sincos (zlib): THIRD_PARTY_NOTICES.md.
// Multiply-adds are fused as in torch's GCC build; ARM torch's libm path
// differs from it.

type V = [f32; 8];
type I = [i32; 8];

fn splat(x: f32) -> V {
    [x; 8]
}

fn fma(a: V, b: V, c: V) -> V {
    std::array::from_fn(|i| a[i].mul_add(b[i], c[i]))
}

fn add(a: V, b: V) -> V {
    std::array::from_fn(|i| a[i] + b[i])
}

fn sub(a: V, b: V) -> V {
    std::array::from_fn(|i| a[i] - b[i])
}

fn mul(a: V, b: V) -> V {
    std::array::from_fn(|i| a[i] * b[i])
}

fn select(mask: [bool; 8], a: V, b: V) -> V {
    std::array::from_fn(|i| if mask[i] { a[i] } else { b[i] })
}

/// torch's mt19937 (ATen's MT19937RNGEngine): the seed's low 32 bits,
/// outputs tempered (noise.zig:9 Twister).
#[derive(Clone)]
pub struct Twister {
    state: [u32; 624],
    next: usize,
    left: usize,
}

impl Twister {
    pub fn init(seed: u64) -> Twister {
        let mut t = Twister {
            state: [0; 624],
            next: 0,
            left: 1,
        };
        t.state[0] = seed as u32;
        for j in 1..624 {
            let p = t.state[j - 1];
            t.state[j] = 1_812_433_253u32
                .wrapping_mul(p ^ (p >> 30))
                .wrapping_add(j as u32);
        }
        t
    }

    fn twist(u: u32, v: u32) -> u32 {
        (((u & 0x8000_0000) | (v & 0x7fff_ffff)) >> 1) ^ (if v & 1 != 0 { 0x9908_b0df } else { 0 })
    }

    fn refill(&mut self) {
        for k in 0..624 {
            self.state[k] = self.state[(k + 397) % 624]
                ^ Twister::twist(self.state[k], self.state[(k + 1) % 624]);
        }
        self.left = 624;
        self.next = 0;
    }

    pub fn random(&mut self) -> u32 {
        self.left -= 1;
        if self.left == 0 {
            self.refill();
        }
        let mut y = self.state[self.next];
        self.next += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y
    }

    /// `uniform_real_distribution<float>(0, 1)`: the low 24 bits over 2^24
    /// (noise.zig:48 uniform).
    pub fn uniform(&mut self) -> f32 {
        (self.random() & 0xff_ffff) as f32 * (1.0 / 16_777_216.0)
    }
}

/// avx_mathfun's `log256_ps`; inputs here lie in `[2^-24, 1]`
/// (noise.zig:65).
#[expect(
    clippy::excessive_precision,
    reason = "the AVX source's exact f32 coefficients"
)]
fn log(input: V) -> V {
    let mut x0 = input;
    for v in &mut x0 {
        *v = v.max(f32::from_bits(0x0080_0000));
    }
    let bits: I = std::array::from_fn(|i| x0[i].to_bits() as i32);
    let e0: V = std::array::from_fn(|i| ((bits[i] >> 23) - 0x7f) as f32);
    let mut x: V =
        std::array::from_fn(|i| f32::from_bits(((bits[i] & !0x7f80_0000) as u32) | 0x3f00_0000));
    let below: [bool; 8] = std::array::from_fn(|i| x[i] < std::f32::consts::FRAC_1_SQRT_2);
    let e: V = std::array::from_fn(|i| e0[i] + 1.0 - if below[i] { 1.0 } else { 0.0 });
    x = std::array::from_fn(|i| (x[i] - 1.0) + if below[i] { x[i] } else { 0.0 });
    let z = mul(x, x);
    let mut y = splat(7.0376836292e-2);
    for p in [
        -1.1514610310e-1,
        1.1676998740e-1,
        -1.2420140846e-1,
        1.4249322787e-1,
        -1.6668057665e-1,
        2.0000714765e-1,
        -2.4999993993e-1,
        3.3333331174e-1,
    ] {
        y = fma(y, x, splat(p));
    }
    y = fma(mul(y, x), z, mul(e, splat(-2.12194440e-4)));
    y = fma(std::array::from_fn(|i| -z[i]), splat(0.5), y);
    fma(e, splat(0.693359375), add(x, y))
}

/// avx_mathfun's `sincos256_ps`; inputs here lie in `[0, 2 pi)`
/// (noise.zig:85).
#[expect(
    clippy::excessive_precision,
    reason = "the AVX source's exact f32 coefficients"
)]
fn sincos(input: V) -> (V, V) {
    let sign_mask: u32 = 1 << 31;
    let bits_in: [u32; 8] = std::array::from_fn(|i| input[i].to_bits());
    let x_abs: V = std::array::from_fn(|i| input[i].abs());
    let mut j: I = std::array::from_fn(|i| (x_abs[i] * 1.27323954473516) as i32);
    for v in &mut j {
        *v = (*v + 1) & !1;
    }
    let y0: V = std::array::from_fn(|i| j[i] as f32);
    let sign_sin: [u32; 8] =
        std::array::from_fn(|i| (bits_in[i] & sign_mask) ^ (((j[i] & 4) as u32) << 29));
    let poly: [bool; 8] = std::array::from_fn(|i| (j[i] & 2) == 0);
    let mut x = x_abs;
    x = fma(y0, splat(-0.78515625), x);
    x = fma(y0, splat(-2.4187564849853515625e-4), x);
    x = fma(y0, splat(-3.77489497744594108e-8), x);
    let sign_cos: [u32; 8] = std::array::from_fn(|i| (((!(j[i] - 2)) & 4) as u32) << 29);
    let z = mul(x, x);
    let mut c = fma(splat(2.443315711809948e-5), z, splat(-1.388731625493765e-3));
    c = fma(c, z, splat(4.166664568298827e-2));
    c = add(
        fma(mul(c, z), z, std::array::from_fn(|i| -(z[i] * 0.5))),
        splat(1.0),
    );
    let mut s = fma(splat(-1.9515295891e-4), z, splat(8.3321608736e-3));
    s = fma(s, z, splat(-1.6666654611e-1));
    s = fma(mul(s, z), x, x);
    // the source's masked selection, adds of +0 included
    let from_s = select(poly, s, splat(0.0));
    let from_c = select(poly, splat(0.0), c);
    let sin = add(from_c, from_s);
    let cos = add(sub(c, from_c), sub(s, from_s));
    let sin: V = std::array::from_fn(|i| f32::from_bits(sin[i].to_bits() ^ sign_sin[i]));
    let cos: V = std::array::from_fn(|i| f32::from_bits(cos[i].to_bits() ^ sign_cos[i]));
    (sin, cos)
}

/// Box-Muller on 16 uniforms in place: element `j` and `j + 8` from the pair
/// `(1 - u[j], u[j + 8])` (noise.zig:114).
fn fill16(d: &mut [f32; 16]) {
    let near: V = std::array::from_fn(|i| 1.0 - d[i]);
    let turn: V = std::array::from_fn(|i| d[8 + i]);
    let lg = log(near);
    let radius: V = std::array::from_fn(|i| (-2.0 * lg[i]).sqrt());
    let two_pi = std::f64::consts::TAU as f32;
    let angle: V = std::array::from_fn(|i| two_pi * turn[i]);
    let (sin, cos) = sincos(angle);
    for i in 0..8 {
        d[i] = (radius[i] * cos[i]).mul_add(1.0, 0.0);
        d[8 + i] = (radius[i] * sin[i]).mul_add(1.0, 0.0);
    }
}

/// `torch.randn` of `out.len` f32 values (16 or more) in torch's order, as
/// `manual_seed(seed)` makes them (noise.zig:124 randn).
pub fn randn(seed: u64, out: &mut [f32]) {
    let mut t = Twister::init(seed);
    draw(&mut t, out);
}

/// The next `torch.randn` of `out.len` values (16 or more) from `t`
/// (noise.zig:130 draw).
///
/// # Panics
/// Fewer than sixteen values.
pub fn draw(t: &mut Twister, out: &mut [f32]) {
    assert!(out.len() >= 16, "a draw is at least sixteen values");
    for v in out.iter_mut() {
        *v = t.uniform();
    }
    let mut i = 0usize;
    while i + 16 <= out.len() {
        let chunk: &mut [f32; 16] = (&mut out[i..i + 16]).try_into().expect("16 values");
        fill16(chunk);
        i += 16;
    }
    if out.len() % 16 != 0 {
        let start = out.len() - 16;
        for v in &mut out[start..] {
            *v = t.uniform();
        }
        let tail: &mut [f32; 16] = (&mut out[start..]).try_into().expect("16 values");
        fill16(tail);
    }
}

/// The starting latents of a rows x columns grid, laid out
/// rows x columns x 128 as tf-moss-image reads them (noise.zig:143
/// latents).
///
/// # Panics
/// An output that is not rows x columns x 128.
pub fn latents(seed: u64, rows: usize, columns: usize, out: &mut [f32]) {
    const CHANNELS: usize = 128;
    assert_eq!(
        out.len(),
        rows * columns * CHANNELS,
        "the latent buffer is rows x columns x 128"
    );
    let mut torch_order = vec![0f32; out.len()];
    randn(seed, &mut torch_order);
    for ch in 0..CHANNELS {
        for at in 0..rows * columns {
            out[at * CHANNELS + ch] = torch_order[ch * rows * columns + at];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    /// Upstream's first walk (noise.zig:154): the angle's 2 pi is torch's
    /// float of the double.
    #[test]
    fn the_angle_two_pi_is_torchs_float() {
        assert_eq!((std::f64::consts::TAU as f32).to_bits(), 0x40c9_0fdb);
    }

    /// Upstream's second walk (noise.zig:158): seed 5489 gives the reference
    /// 10000th output.
    #[test]
    fn the_twister_matches_the_reference_output() {
        let mut t = Twister::init(5489);
        for _ in 0..9999 {
            let _ = t.random();
        }
        assert_eq!(t.random(), 4_123_659_995);
    }

    /// Upstream's third walk (noise.zig:164): the latents equal x86
    /// torch.randn's for every recorded seed and size, by SHA-256.
    #[test]
    fn the_latents_match_the_recorded_cases() {
        let refs: serde_json::Value =
            serde_json::from_str(include_str!("../tests/fixtures/noise_torch.json")).unwrap();
        let cases = refs["cases"].as_array().unwrap();
        assert!(cases.len() >= 60);
        for c in cases {
            let seed = c["seed"].as_u64().unwrap();
            let width = c["width"].as_u64().unwrap() as usize;
            let height = c["height"].as_u64().unwrap() as usize;
            let rows = height / 16;
            let columns = width / 16;
            let mut out = vec![0f32; rows * columns * 128];
            latents(seed, rows, columns, &mut out);
            let raw: Vec<u8> = out.iter().flat_map(|v| v.to_ne_bytes()).collect();
            let digest = Sha256::digest(&raw);
            let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
            assert_eq!(
                hex,
                c["sha256"].as_str().unwrap(),
                "seed {seed} at {width}x{height}"
            );
        }
    }
}
