//! Host-safe slice of the weight-only projection contract `Case` generator.
//!
//! Port of `zig/src/core/contract/weight_only.zig` (246 lines): the
//! `Control` (`:5`), `Variant` and the twenty-one registered `variants`
//! (`:6`, `:7`), the BF16-deactivation references and dequantization of
//! `Fixture` (`:33`, `init` `:39`, `scale` `:99`, `decoded` `:107`,
//! `reference` `:128`) and the host half of `Case` (the kernel spec at
//! `:174`, shape admission at `:202`, `count` at `:218`, `reference` at
//! `:225`, `bounds` at `:228` and `simulate` at `:235`). The device half
//! (`B.Rig`/`B` upload/launch, `gates.hooks(Self)` vtable and planted
//! control) stays with the unported CUDA/Metal contract backends.

use crate::contract::rows::{Fill, Order};
use crate::contract::zig_random::Random;
use crate::contract::{self, Accum, Elem, Gate, Shape, Spec, Tile};
use crate::quant::{fp8, nvfp4};
use crate::weight_only::{self, Format, Params, Scale, WeightOnlyError};

/// The planted control a case runs (upstream `:5` `Control`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Control {
    Production,
    Nan,
    Repeat,
    Tail,
    Sums,
}

impl Control {
    /// The Zig enum tag name (`{t}` in the upstream label format).
    pub fn as_str(self) -> &'static str {
        match self {
            Control::Production => "production",
            Control::Nan => "nan",
            Control::Repeat => "repeat",
            Control::Tail => "tail",
            Control::Sums => "sums",
        }
    }

    /// The gate the planted control must fail (`kernel.control` at `:181`):
    /// production plants none.
    pub fn gate(self) -> Option<Gate> {
        match self {
            Control::Production => None,
            Control::Nan => Some(Gate::Nonfinite),
            Control::Repeat => Some(Gate::Repeat),
            Control::Tail => Some(Gate::Shapes),
            Control::Sums => Some(Gate::Sums),
        }
    }
}

/// One registered projection variant (upstream `:6` `Variant`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Variant {
    pub format: Format,
    pub group: i32,
    pub scale_kind: Scale,
}

impl Variant {
    /// A variant at the default group 64 and BF16 scales.
    pub const fn new(format: Format) -> Variant {
        Variant {
            format,
            group: 64,
            scale_kind: Scale::Bf16,
        }
    }
}

const fn make_variants() -> [Variant; 21] {
    let defaults = Variant::new(Format::Bf16);
    let mut out = [defaults; 21];
    out[0] = Variant::new(Format::Bf16);
    out[1] = Variant::new(Format::Fp8);
    out[2] = Variant::new(Format::Nvfp4);
    let formats = [Format::Mlx4, Format::Mlx8];
    let groups = [32, 64, 128];
    let scales = [Scale::Bf16, Scale::F16, Scale::F32];
    let mut i = 3;
    let mut fi = 0;
    while fi < formats.len() {
        let mut gi = 0;
        while gi < groups.len() {
            let mut si = 0;
            while si < scales.len() {
                out[i] = Variant {
                    format: formats[fi],
                    group: groups[gi],
                    scale_kind: scales[si],
                };
                i += 1;
                si += 1;
            }
            gi += 1;
        }
        fi += 1;
    }
    out
}

/// The twenty-one registered variants (upstream `:7` `variants`): BF16,
/// FP8 and NVFP4 defaults followed by MLX4 and MLX8 over groups
/// 32/64/128 and scales BF16/F16/F32.
pub const VARIANTS: [Variant; 21] = make_variants();

fn format_name(format: Format) -> &'static str {
    match format {
        Format::Bf16 => "bf16",
        Format::Mlx4 => "mlx4",
        Format::Mlx8 => "mlx8",
        Format::Fp8 => "fp8",
        Format::Nvfp4 => "nvfp4",
    }
}

fn scale_name(kind: Scale) -> &'static str {
    match kind {
        Scale::Bf16 => "bf16",
        Scale::F16 => "f16",
        Scale::F32 => "f32",
    }
}

fn put(bytes: &mut [u8], i: usize, value: f32) {
    bytes[2 * i..][..2].copy_from_slice(&contract::to_bf16(value).to_le_bytes());
}

fn meta(bytes: &mut [u8], i: usize, value: f32, kind: Scale) {
    match kind {
        Scale::Bf16 => put(bytes, i, value),
        Scale::F16 => {
            let bits = crate::exl3_format::f64_of_f16_rounded(f64::from(value));
            bytes[2 * i..][..2].copy_from_slice(&bits.to_le_bytes());
        }
        Scale::F32 => bytes[4 * i..][..4].copy_from_slice(&value.to_le_bytes()),
    }
}

fn bf(bits: u16) -> f64 {
    f64::from(contract::from_bf16(bits))
}

fn scale(bytes: &[u8], i: usize, kind: Scale) -> f64 {
    match kind {
        Scale::Bf16 => bf(u16::from_le_bytes(bytes[2 * i..][..2].try_into().unwrap())),
        Scale::F16 => crate::exl3_format::f64_of_f16_bits(u16::from_le_bytes(
            bytes[2 * i..][..2].try_into().unwrap(),
        )),
        Scale::F32 => f64::from(f32::from_le_bytes(bytes[4 * i..][..4].try_into().unwrap())),
    }
}

/// One decoded weight and the magnitude of its separately counted affine
/// components (upstream `:107` `decoded`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Decoded {
    pub value: f64,
    pub magnitude: f64,
}

/// A seeded projection fixture: BF16 activations, raw weight bytes, scale
/// tables and bias tables (upstream `:33` `Fixture`).
#[derive(Clone, Debug, PartialEq)]
pub struct Fixture {
    pub p: Params,
    pub x: Vec<u16>,
    pub weight: Vec<u8>,
    pub scales: Vec<u8>,
    pub biases: Vec<u8>,
}

impl Fixture {
    /// Builds the stored layouts for `p` from Zig's `DefaultPrng`, plants
    /// the visible tail word in every row and the stress/non-finite
    /// patterns when asked (upstream `:39` `init`).
    ///
    /// # Errors
    /// The layout refusal from [`weight_only::validate`].
    pub fn init(p: Params, fill: Fill, seed: u64) -> Result<Fixture, WeightOnlyError> {
        let sizes = weight_only::validate(p)?;
        let mut x = vec![0u16; sizes.x / 2];
        let mut weight = vec![0u8; sizes.weight];
        let mut scales = vec![0u8; sizes.scales];
        let mut biases = vec![0u8; sizes.biases];
        let mut rng = Random::new(seed);
        let k = p.k as usize;
        for v in &mut x {
            *v = contract::to_bf16(rng.int_range_i32(-8, 8) as f32 / 8.0);
        }
        match p.format {
            Format::Bf16 => {
                for i in 0..weight.len() / 2 {
                    put(&mut weight, i, rng.int_range_i32(-4, 4) as f32 / 8.0);
                }
            }
            Format::Fp8 => {
                for v in &mut weight {
                    *v = rng.uint_less_than_u8(0x60);
                }
            }
            Format::Nvfp4 => {
                for v in &mut weight {
                    *v = rng.u8();
                }
                scales.fill(0x30);
            }
            Format::Mlx4 | Format::Mlx8 => {
                for v in &mut weight {
                    *v = rng.u8();
                }
                let width = if p.scale_kind == Scale::F32 { 4 } else { 2 };
                for i in 0..scales.len() / width {
                    meta(&mut scales, i, 1.0 / 32.0, p.scale_kind);
                    meta(&mut biases, i, -0.125, p.scale_kind);
                }
            }
        }
        // A tail is large enough to remain visible after the final BF16 rounding.
        for row in 0..p.rows as usize {
            x[row * k + k - 1] = 0x4200;
        }
        if fill == Fill::Stress {
            x.fill(0x4780);
            for row in 0..p.rows as usize {
                x[row * k] = contract::to_bf16(66048.0);
                for i in k / 2..k {
                    x[row * k + i] |= 0x8000;
                }
            }
            match p.format {
                Format::Bf16 => {
                    for i in 0..weight.len() / 2 {
                        put(&mut weight, i, 1.0);
                    }
                }
                Format::Fp8 => weight.fill(0x38),
                Format::Nvfp4 => {
                    weight.fill(0x22);
                    scales.fill(0x38);
                }
                Format::Mlx4 | Format::Mlx8 => {
                    weight.fill(if p.format == Format::Mlx4 { 0x11 } else { 1 });
                    let width = if p.scale_kind == Scale::F32 { 4 } else { 2 };
                    for i in 0..scales.len() / width {
                        meta(&mut scales, i, 1.0, p.scale_kind);
                        meta(&mut biases, i, 0.0, p.scale_kind);
                    }
                }
            }
        } else if fill == Fill::Nonfinite {
            for (row, value) in [0x7fc0u16, 0x7f80, 0xff80, 0x7f80].into_iter().enumerate() {
                if row < p.rows as usize {
                    x[row * k] = value;
                }
            }
            if p.rows > 3 && k > 1 {
                x[3 * k + 1] = 0xff80;
            }
        }
        Ok(Fixture {
            p,
            x,
            weight,
            scales,
            biases,
        })
    }

    /// Dequantizes column `col`, input `i` independently in float64; the
    /// affine formats count value and magnitude as separate terms so
    /// cancellation cannot hide dequantization error (upstream `:107`).
    pub fn decoded(&self, col: usize, i: usize) -> Decoded {
        let k = self.p.k as usize;
        let at = col * k + i;
        let value = match self.p.format {
            Format::Bf16 => {
                let value = bf(u16::from_le_bytes(
                    self.weight[2 * at..][..2].try_into().unwrap(),
                ));
                return Decoded {
                    value,
                    magnitude: value.abs(),
                };
            }
            Format::Fp8 => fp8::e4m3(self.weight[at]) * f64::from(self.p.global_scale),
            Format::Nvfp4 => {
                let code = (self.weight[at / 2] >> ((at % 2) as u32 * 4)) & 0xf;
                nvfp4::e2m1(code)
                    * fp8::e4m3(self.scales[col * (k / 16) + i / 16])
                    * f64::from(self.p.global_scale)
            }
            Format::Mlx4 | Format::Mlx8 => {
                let bits = if self.p.format == Format::Mlx4 { 4 } else { 8 };
                let mask = if bits == 4 { 15 } else { 255 };
                let code = (self.weight[at * bits / 8] >> ((at * bits) % 8) as u32) & mask;
                let group = self.p.group as usize;
                let gi = col * (k / group) + i / group;
                let first = f64::from(code) * scale(&self.scales, gi, self.p.scale_kind);
                let last = scale(&self.biases, gi, self.p.scale_kind);
                return Decoded {
                    value: first + last,
                    magnitude: first.abs() + last.abs(),
                };
            }
        };
        Decoded {
            value,
            magnitude: value.abs(),
        }
    }

    /// The independent binary64 dot reference and its separately summed
    /// magnitude (upstream `:128` `reference`).
    pub fn reference(&self, want: &mut [f64], magnitude: &mut [f64]) {
        let k = self.p.k as usize;
        let n = self.p.n as usize;
        for (out, (w, m)) in want.iter_mut().zip(magnitude.iter_mut()).enumerate() {
            *w = 0.0;
            *m = 0.0;
            for i in 0..k {
                let weight = self.decoded(out % n, i);
                let x = bf(self.x[(out / n) * k + i]);
                *w += x * weight.value;
                *m += x.abs() * weight.magnitude;
            }
        }
    }
}

static SERVED: [Shape; 3] = [
    Shape {
        rows: 3,
        n: 7,
        k: 128,
    },
    Shape {
        rows: 1,
        n: 4,
        k: 20480,
    },
    Shape {
        rows: 8,
        n: 5120,
        k: 128,
    },
];

fn depth(shape: Shape) -> usize {
    // The longest path across groups32/64/128: per-lane FMAs, shuffle adds,
    // totals and dequantization.
    shape.k.div_ceil(32) + 10
}

/// The host half of a weight-only `Case` (`:149` `Case`, without the
/// backend `Rig`/`upload`/`launch` and the gate vtable).
#[derive(Clone, Debug, PartialEq)]
pub struct Case {
    pub format: Format,
    pub control: Control,
    pub group: i32,
    pub scale_kind: Scale,
    pub repetition: i32,
    pub stress: bool,
    pub fixture: Option<Fixture>,
}

impl Case {
    /// A case at the default group 64 and BF16 scales with no prepared
    /// fixture and production control.
    pub fn new(format: Format) -> Case {
        Case {
            format,
            control: Control::Production,
            group: 64,
            scale_kind: Scale::Bf16,
            repetition: 0,
            stress: false,
            fixture: None,
        }
    }

    fn step(format: Format, group: i32) -> usize {
        match format {
            Format::Mlx4 | Format::Mlx8 => {
                // Safe guard for a malformed group: upstream casts/traps;
                // the fixture's validate then refuses WeightOnlyGroup.
                if group > 0 { group as usize } else { 1 }
            }
            Format::Nvfp4 => 16,
            Format::Bf16 | Format::Fp8 => 1,
        }
    }

    /// The registered kernel spec, labelled with the backend's name
    /// (upstream `:174` `kernel`).
    pub fn kernel_spec(&self, backend: &str) -> Spec<'static> {
        let label = format!(
            "{backend} weight-only {} g{} {} {}",
            format_name(self.format),
            self.group,
            scale_name(self.scale_kind),
            self.control.as_str()
        );
        let step = Self::step(self.format, self.group);
        let mut spec = Spec::new(label, Accum::F32, depth, Elem::Bf16, &SERVED);
        spec.tiles = [
            Tile {
                size: 8,
                step: 1,
                min: 1,
            },
            Tile {
                size: 4,
                step: 1,
                min: 1,
            },
            Tile {
                size: 64.max(step),
                step,
                min: step,
            },
        ];
        spec
    }

    /// Admits a shape (`rows` 1..=128, `n` 1..=20480, `k` in
    /// `step..=20480` in multiples of `step`) and builds the fixture
    /// (upstream `:202` `prepare`).
    ///
    /// # Errors
    /// The stored-layout refusal from [`Fixture::init`].
    pub fn prepare(
        &mut self,
        shape: Shape,
        fill: Fill,
        seed: u64,
    ) -> Result<bool, WeightOnlyError> {
        let step = Self::step(self.format, self.group);
        if shape.rows == 0
            || shape.rows > 128
            || shape.n == 0
            || shape.n > 20480
            || shape.k < step
            || shape.k > 20480
            || shape.k % step != 0
        {
            return Ok(false);
        }
        self.repetition = 0;
        self.stress = fill == Fill::Stress;
        let p = Params {
            rows: shape.rows as i32,
            n: shape.n as i32,
            k: shape.k as i32,
            format: self.format,
            group: self.group,
            scale_kind: self.scale_kind,
            ..Params::default()
        };
        self.fixture = Some(Fixture::init(p, fill, seed)?);
        Ok(true)
    }

    /// The prepared call's output element count, `rows * n`
    /// (upstream `:218` `count`).
    pub fn count(&self) -> usize {
        self.fixture
            .as_ref()
            .map_or(0, |f| f.p.rows as usize * f.p.n as usize)
    }

    /// The prepared fixture's reference (upstream `:225` `reference`); a
    /// no-op before `prepare`.
    pub fn reference(&self, want: &mut [f64], magnitude: &mut [f64]) {
        if let Some(f) = &self.fixture {
            f.reference(want, magnitude);
        }
    }

    /// The per-output allowance (upstream `:228` `bounds`): the exact
    /// bound under the stress fill, the generic bound otherwise, plus the
    /// `k * 4 * 2^-149` accumulation floor.
    pub fn bounds(&self, want: &[f64], mag: &[f64], allow: &mut [f64]) {
        let Some(f) = &self.fixture else {
            return;
        };
        let p = f.p;
        let shape = Shape {
            rows: p.rows as usize,
            n: p.n as usize,
            k: p.k as usize,
        };
        let spec = self.kernel_spec("");
        for ((&w, &m), limit) in want.iter().zip(mag.iter()).zip(allow.iter_mut()) {
            let base = if self.stress {
                contract::bound_exact(&spec, w)
            } else {
                contract::bound(&spec, shape, w, m)
            };
            *limit = base + shape.k as f64 * 4.0 * f64::from_bits(1);
        }
    }

    /// Replays every output's terms in the named accumulator and order
    /// (upstream `:235` `simulate`); a no-op before `prepare`.
    pub fn simulate(&self, acc: Accum, order: Order, out: &mut [f64]) {
        let Some(f) = &self.fixture else {
            return;
        };
        let k = f.p.k as usize;
        let n = f.p.n as usize;
        let mut terms = vec![0f64; k];
        for (at, v) in out.iter_mut().enumerate() {
            for (i, term) in terms.iter_mut().enumerate() {
                *term = bf(f.x[(at / n) * k + i]) * f.decoded(at % n, i).value;
            }
            *v = crate::contract::rows::sum_in(acc, order, &terms);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params(rows: i32, n: i32, k: i32, format: Format, group: i32, kind: Scale) -> Params {
        Params {
            rows,
            n,
            k,
            format,
            group,
            scale_kind: kind,
            ..Params::default()
        }
    }

    #[test]
    fn the_twenty_one_registered_variants_match_upstream_order() {
        assert_eq!(VARIANTS.len(), 21);
        assert_eq!(
            &VARIANTS[..3],
            &[
                Variant::new(Format::Bf16),
                Variant::new(Format::Fp8),
                Variant::new(Format::Nvfp4),
            ]
        );
        let mut expected = Vec::new();
        for format in [Format::Mlx4, Format::Mlx8] {
            for group in [32, 64, 128] {
                for scale_kind in [Scale::Bf16, Scale::F16, Scale::F32] {
                    expected.push(Variant {
                        format,
                        group,
                        scale_kind,
                    });
                }
            }
        }
        assert_eq!(&VARIANTS[3..], expected.as_slice());
        assert_eq!(
            VARIANTS[3],
            Variant {
                format: Format::Mlx4,
                group: 32,
                scale_kind: Scale::Bf16,
            }
        );
        assert_eq!(
            VARIANTS[20],
            Variant {
                format: Format::Mlx8,
                group: 128,
                scale_kind: Scale::F32,
            }
        );
    }

    #[test]
    fn fixture_init_sizes_tail_and_scale_tables_follow_the_format() {
        let p = params(2, 4, 64, Format::Bf16, 64, Scale::Bf16);
        let random = Fixture::init(p, Fill::Random, 9).unwrap();
        let sizes = weight_only::validate(p).unwrap();
        assert_eq!(random.x.len(), sizes.x / 2);
        assert_eq!(random.weight.len(), sizes.weight);
        assert_eq!(random.scales.len(), sizes.scales);
        assert_eq!(random.biases.len(), sizes.biases);
        for row in 0..2 {
            assert_eq!(random.x[row * 64 + 63], 0x4200);
        }
        assert_eq!(random, Fixture::init(p, Fill::Random, 9).unwrap());
        assert_ne!(random.x, Fixture::init(p, Fill::Random, 10).unwrap().x);

        for (format, group, kind) in [
            (Format::Mlx4, 32, Scale::Bf16),
            (Format::Mlx4, 64, Scale::F16),
            (Format::Mlx8, 128, Scale::F32),
        ] {
            let p = params(1, 2, 128, format, group, kind);
            let f = Fixture::init(p, Fill::Random, 4).unwrap();
            let first = scale(&f.scales, 0, kind);
            let last = scale(&f.biases, 0, kind);
            assert!(
                (first - 1.0 / 32.0).abs() < 1e-12,
                "{format:?} {kind:?}: {first}"
            );
            assert_eq!(last, -0.125);
        }
        let with_scales = Fixture::init(
            params(1, 2, 64, Format::Mlx4, 64, Scale::F16),
            Fill::Random,
            4,
        )
        .unwrap();
        assert_eq!(with_scales.scales.len(), 2 * 2);
        assert_eq!(with_scales.biases.len(), 2 * 2);
        let nvfp4 = Fixture::init(
            params(1, 2, 32, Format::Nvfp4, 64, Scale::Bf16),
            Fill::Random,
            3,
        )
        .unwrap();
        assert!(nvfp4.scales.iter().all(|b| *b == 0x30));
        assert_eq!(nvfp4.weight.len(), 32);

        let bad = params(0, 4, 64, Format::Bf16, 64, Scale::Bf16);
        assert_eq!(
            Fixture::init(bad, Fill::Random, 0).unwrap_err(),
            WeightOnlyError::WeightOnlyShape
        );
    }

    #[test]
    fn decoded_handles_every_format_and_the_affine_magnitude() {
        // BF16: two exact words.
        let mut f = Fixture {
            p: params(1, 1, 2, Format::Bf16, 64, Scale::Bf16),
            x: vec![0; 4],
            weight: vec![0; 4],
            scales: Vec::new(),
            biases: Vec::new(),
        };
        put(&mut f.weight, 0, 1.0);
        put(&mut f.weight, 1, -2.0);
        assert_eq!(
            f.decoded(0, 0),
            Decoded {
                value: 1.0,
                magnitude: 1.0
            }
        );
        assert_eq!(
            f.decoded(0, 1),
            Decoded {
                value: -2.0,
                magnitude: 2.0
            }
        );

        // FP8: 0x38 is 1.0, 0xb8 is -1.0, times the global scale.
        let f = Fixture {
            p: Params {
                global_scale: 2.0,
                ..params(1, 1, 2, Format::Fp8, 64, Scale::Bf16)
            },
            x: vec![0; 2],
            weight: vec![0x38, 0xb8],
            scales: Vec::new(),
            biases: Vec::new(),
        };
        assert_eq!(f.decoded(0, 0).value, 2.0);
        assert_eq!(f.decoded(0, 0).magnitude, 2.0);
        assert_eq!(f.decoded(0, 1).value, -2.0);
        assert_eq!(f.decoded(0, 1).magnitude, 2.0);

        // NVFP4: low nibble code 2 (+1.0), high nibble 0xa (-1.0),
        // E4M3 scale 0x38 (1.0), global scale 2.0.
        let f = Fixture {
            p: Params {
                global_scale: 2.0,
                ..params(1, 1, 32, Format::Nvfp4, 64, Scale::Bf16)
            },
            x: vec![0; 32],
            weight: vec![0; 16],
            scales: vec![0x38; 2],
            biases: Vec::new(),
        };
        let mut f = f;
        f.weight[0] = 0xa2;
        assert_eq!(f.decoded(0, 0).value, 2.0);
        assert_eq!(f.decoded(0, 1).value, -2.0);
        assert_eq!(f.decoded(0, 0).magnitude, 2.0);

        // MLX4: nibble code 1 with scale 0.5 and bias -0.25.
        for kind in [Scale::Bf16, Scale::F16, Scale::F32] {
            let width = if kind == Scale::F32 { 4 } else { 2 };
            let p = params(1, 2, 64, Format::Mlx4, 64, kind);
            let sizes = weight_only::validate(p).unwrap();
            let mut scales_bytes = vec![0u8; sizes.scales];
            let mut biases_bytes = vec![0u8; sizes.biases];
            for i in 0..2 {
                meta(&mut scales_bytes, i, 0.5, kind);
                meta(&mut biases_bytes, i, -0.25, kind);
                assert_eq!(scales_bytes.len() % width, 0);
            }
            let mut f = Fixture {
                p,
                x: vec![0; 64],
                weight: vec![0; sizes.weight],
                scales: scales_bytes,
                biases: biases_bytes,
            };
            f.weight[0] = 0x21; // low nibble 1 at (col 0, i 0), high 2 at i 1
            assert_eq!(
                f.decoded(0, 0),
                Decoded {
                    value: 0.25,
                    magnitude: 0.75
                }
            );
            assert_eq!(
                f.decoded(0, 1),
                Decoded {
                    value: 0.75,
                    magnitude: 1.25
                }
            );
            // Column 1 reads the second group's scale and bias.
            meta(&mut f.scales, 1, 1.0, kind);
            meta(&mut f.biases, 1, 0.0, kind);
            f.weight[32] = 0x01; // col 1, i 0: byte 64*4/8, low nibble
            assert_eq!(
                f.decoded(1, 0),
                Decoded {
                    value: 1.0,
                    magnitude: 1.0
                }
            );
        }

        // MLX8: a byte code with the 255 mask, group offset across columns.
        let p = params(1, 2, 64, Format::Mlx8, 32, Scale::F16);
        let sizes = weight_only::validate(p).unwrap();
        let mut f = Fixture {
            p,
            x: vec![0; 128],
            weight: vec![0; sizes.weight],
            scales: vec![0; sizes.scales],
            biases: vec![0; sizes.biases],
        };
        // (col 1, i 33) -> group 1 * (64/32) + 1 = 3.
        for g in 0..4 {
            meta(&mut f.scales, g, 0.5, Scale::F16);
            meta(&mut f.biases, g, -0.25, Scale::F16);
        }
        f.weight[64 + 33] = 5;
        assert_eq!(
            f.decoded(1, 33),
            Decoded {
                value: 2.25,
                magnitude: 2.75
            }
        );
    }

    #[test]
    fn reference_is_a_binary64_dot_with_absolute_magnitude() {
        let p = params(1, 2, 2, Format::Bf16, 64, Scale::Bf16);
        let sizes = weight_only::validate(p).unwrap();
        let mut f = Fixture {
            p,
            x: vec![0; sizes.x / 2],
            weight: vec![0; sizes.weight],
            scales: Vec::new(),
            biases: Vec::new(),
        };
        f.x[0] = contract::to_bf16(1.0);
        f.x[1] = contract::to_bf16(2.0);
        // Column 0: [3, 4]; column 1: [-1, 0.5].
        put(&mut f.weight, 0, 3.0);
        put(&mut f.weight, 1, 4.0);
        put(&mut f.weight, 2, -1.0);
        put(&mut f.weight, 3, 0.5);
        let mut want = [0f64; 2];
        let mut mag = [0f64; 2];
        f.reference(&mut want, &mut mag);
        assert_eq!(want, [11.0, 0.0]);
        assert_eq!(mag, [11.0, 2.0]);

        // Affine magnitudes count the two affine terms separately.
        let p = params(1, 1, 32, Format::Mlx4, 32, Scale::F16);
        let sizes = weight_only::validate(p).unwrap();
        let mut f = Fixture {
            p,
            x: vec![0; sizes.x / 2],
            weight: vec![0; sizes.weight],
            scales: vec![0; sizes.scales],
            biases: vec![0; sizes.biases],
        };
        for v in &mut f.x {
            *v = contract::to_bf16(1.0);
        }
        f.weight[0] = 0x01; // code 1 at (0,0), code 0 elsewhere
        meta(&mut f.scales, 0, 0.5, Scale::F16);
        meta(&mut f.biases, 0, -0.25, Scale::F16);
        let mut want = [0f64; 1];
        let mut mag = [0f64; 1];
        f.reference(&mut want, &mut mag);
        // 32 outputs each with x=1: 31 terms with value -0.25/mag 0.25
        // and one with value 0.25/mag 0.75.
        assert_eq!(want[0], 31.0 * -0.25 + 0.25);
        assert_eq!(mag[0], 31.0 * 0.25 + 0.75);
    }

    #[test]
    fn fixture_fills_stress_and_nonfinite_patterns() {
        for (format, group, kind) in [
            (Format::Bf16, 64, Scale::Bf16),
            (Format::Fp8, 64, Scale::Bf16),
            (Format::Nvfp4, 64, Scale::Bf16),
            (Format::Mlx4, 32, Scale::F16),
            (Format::Mlx8, 64, Scale::F32),
        ] {
            let p = params(4, 2, 64, format, group, kind);
            let sizes = weight_only::validate(p).unwrap();
            let stress = Fixture::init(p, Fill::Stress, 1).unwrap();
            for row in 0..4 {
                assert_eq!(stress.x[row * 64], contract::to_bf16(66048.0));
                assert_eq!(stress.x[row * 64 + 31], 0x4780);
                for i in 32..64 {
                    assert_eq!(stress.x[row * 64 + i], 0xc780);
                }
            }
            assert!(
                stress
                    .x
                    .iter()
                    .all(|v| *v == 0x4780 || *v == 0xc780 || *v == contract::to_bf16(66048.0))
            );
            match format {
                Format::Bf16 => assert!(
                    stress
                        .weight
                        .chunks_exact(2)
                        .all(|w| w == contract::to_bf16(1.0).to_le_bytes())
                ),
                Format::Fp8 => assert!(stress.weight.iter().all(|b| *b == 0x38)),
                Format::Nvfp4 => {
                    assert!(stress.weight.iter().all(|b| *b == 0x22));
                    assert!(stress.scales.iter().all(|b| *b == 0x38));
                }
                Format::Mlx4 | Format::Mlx8 => {
                    let byte = if format == Format::Mlx4 { 0x11 } else { 1 };
                    assert!(stress.weight.iter().all(|b| *b == byte));
                    let groups = sizes.scales / if kind == Scale::F32 { 4 } else { 2 };
                    for g in 0..groups {
                        assert_eq!(scale(&stress.scales, g, kind), 1.0);
                        assert_eq!(scale(&stress.biases, g, kind), 0.0);
                    }
                }
            }

            let nonfinite = Fixture::init(p, Fill::Nonfinite, 1).unwrap();
            assert_eq!(nonfinite.x[0], 0x7fc0);
            assert_eq!(nonfinite.x[64], 0x7f80);
            assert_eq!(nonfinite.x[128], 0xff80);
            assert_eq!(nonfinite.x[192], 0x7f80);
            assert_eq!(nonfinite.x[3 * 64 + 1], 0xff80);
            for row in 0..3 {
                assert_eq!(nonfinite.x[row * 64 + 63], 0x4200);
            }
        }
    }

    #[test]
    fn kernel_spec_prepare_count_and_controls_mirror_the_registered_layout() {
        let mut case = Case::new(Format::Mlx4);
        case.group = 64;
        case.scale_kind = Scale::F16;
        let spec = case.kernel_spec("test");
        assert_eq!(spec.name, "test weight-only mlx4 g64 f16 production");
        assert_eq!(spec.accum, Accum::F32);
        assert_eq!(spec.out, Elem::Bf16);
        assert_eq!(spec.ops, 0.0);
        assert_eq!(spec.mids, 0.0);
        assert!(!spec.in_place);
        assert_eq!(
            spec.tiles.map(|t| (t.size, t.step, t.min)),
            [(8, 1, 1), (4, 1, 1), (64, 64, 64)]
        );
        assert_eq!(spec.served, &SERVED);
        assert_eq!(spec.sums.f16, 100.0);
        assert_eq!(spec.sums.bf16, 100.0);
        assert_eq!(spec.sums.why, "");
        assert!(spec.sums.exact);
        assert_eq!(
            (spec.depth)(Shape {
                rows: 3,
                n: 7,
                k: 128
            }),
            14
        );
        assert_eq!(
            (spec.depth)(Shape {
                rows: 1,
                n: 4,
                k: 1
            }),
            11
        );
        assert_eq!(
            (spec.depth)(Shape {
                rows: 1,
                n: 4,
                k: 20480
            }),
            650
        );
        assert_eq!(
            case.kernel_spec("metal").name,
            "metal weight-only mlx4 g64 f16 production"
        );

        let mut nvfp4 = Case::new(Format::Nvfp4);
        assert_eq!(
            nvfp4
                .kernel_spec("cuda")
                .tiles
                .map(|t| (t.size, t.step, t.min)),
            [(8, 1, 1), (4, 1, 1), (64, 16, 16)]
        );
        let mut bf16 = Case::new(Format::Bf16);
        assert_eq!(
            bf16.kernel_spec("cuda")
                .tiles
                .map(|t| (t.size, t.step, t.min)),
            [(8, 1, 1), (4, 1, 1), (64, 1, 1)]
        );
        let sums = Case {
            control: Control::Sums,
            ..Case::new(Format::Fp8)
        };
        let spec = sums.kernel_spec("cuda");
        assert_eq!(spec.name, "cuda weight-only fp8 g64 bf16 sums");
        assert_eq!(sums.control.gate(), Some(Gate::Sums));
        assert_eq!(Control::Production.gate(), None);
        assert_eq!(Control::Nan.gate(), Some(Gate::Nonfinite));
        assert_eq!(Control::Repeat.gate(), Some(Gate::Repeat));
        assert_eq!(Control::Tail.gate(), Some(Gate::Shapes));
        for (control, name) in [
            (Control::Production, "production"),
            (Control::Nan, "nan"),
            (Control::Repeat, "repeat"),
            (Control::Tail, "tail"),
            (Control::Sums, "sums"),
        ] {
            assert_eq!(control.as_str(), name);
        }

        // MLX4 group 64: k must be at least 64 and a multiple of 64.
        for bad in [
            Shape {
                rows: 0,
                n: 4,
                k: 128,
            },
            Shape {
                rows: 129,
                n: 4,
                k: 128,
            },
            Shape {
                rows: 2,
                n: 0,
                k: 128,
            },
            Shape {
                rows: 2,
                n: 20481,
                k: 128,
            },
            Shape {
                rows: 2,
                n: 4,
                k: 32,
            },
            Shape {
                rows: 2,
                n: 4,
                k: 20481,
            },
            Shape {
                rows: 2,
                n: 4,
                k: 96,
            },
        ] {
            assert!(!case.prepare(bad, Fill::Random, 0).unwrap());
            assert_eq!(case.count(), 0);
        }
        assert!(
            case.prepare(
                Shape {
                    rows: 2,
                    n: 4,
                    k: 128
                },
                Fill::Random,
                3
            )
            .unwrap()
        );
        assert!(!case.stress);
        assert_eq!(case.count(), 8);
        assert_eq!(case.fixture.as_ref().unwrap().p.global_scale, 1.0);
        assert!(
            case.prepare(
                Shape {
                    rows: 2,
                    n: 4,
                    k: 128
                },
                Fill::Stress,
                3
            )
            .unwrap()
        );
        assert!(case.stress);

        // Nvfp4 requires k in multiples of 16.
        assert!(
            !nvfp4
                .prepare(
                    Shape {
                        rows: 1,
                        n: 4,
                        k: 8
                    },
                    Fill::Random,
                    0
                )
                .unwrap()
        );
        assert!(
            nvfp4
                .prepare(
                    Shape {
                        rows: 1,
                        n: 4,
                        k: 16
                    },
                    Fill::Random,
                    0
                )
                .unwrap()
        );
        assert_eq!(nvfp4.count(), 4);
        // BF16 accepts any k >= 1.
        assert!(
            bf16.prepare(
                Shape {
                    rows: 1,
                    n: 4,
                    k: 1
                },
                Fill::Random,
                0
            )
            .unwrap()
        );
        assert_eq!(bf16.count(), 4);

        // A malformed group is safely refused by validate, not divided by.
        let mut malformed = Case {
            group: 0,
            ..Case::new(Format::Mlx4)
        };
        assert_eq!(
            malformed.prepare(
                Shape {
                    rows: 1,
                    n: 4,
                    k: 64
                },
                Fill::Random,
                0
            ),
            Err(WeightOnlyError::WeightOnlyGroup)
        );
    }

    #[test]
    fn bounds_and_simulate_follow_the_stress_and_order_rules() {
        let mut case = Case::new(Format::Bf16);
        assert!(
            case.prepare(
                Shape {
                    rows: 1,
                    n: 2,
                    k: 2
                },
                Fill::Random,
                0
            )
            .unwrap()
        );
        // Replace the fixture with the exact hand-built dot from the
        // reference walk above.
        let mut f = Fixture {
            p: params(1, 2, 2, Format::Bf16, 64, Scale::Bf16),
            x: vec![0; 2],
            weight: vec![0; 8],
            scales: Vec::new(),
            biases: Vec::new(),
        };
        f.x[0] = contract::to_bf16(1.0);
        f.x[1] = contract::to_bf16(2.0);
        put(&mut f.weight, 0, 3.0);
        put(&mut f.weight, 1, 4.0);
        put(&mut f.weight, 2, -1.0);
        put(&mut f.weight, 3, 0.5);
        case.fixture = Some(f);
        let mut want = [0f64; 2];
        let mut mag = [0f64; 2];
        case.reference(&mut want, &mut mag);
        assert_eq!(want, [11.0, 0.0]);
        assert_eq!(mag, [11.0, 2.0]);

        let spec = case.kernel_spec("");
        let shape = Shape {
            rows: 1,
            n: 2,
            k: 2,
        };
        let mut allow = [0f64; 2];
        case.bounds(&want, &mag, &mut allow);
        let floor = 2.0 * 4.0 * f64::from_bits(1);
        assert_eq!(
            allow[0],
            contract::bound(&spec, shape, want[0], mag[0]) + floor
        );
        assert_eq!(
            allow[1],
            contract::bound(&spec, shape, want[1], mag[1]) + floor
        );

        case.stress = true;
        let mut allow_stress = [0f64; 2];
        case.bounds(&want, &mag, &mut allow_stress);
        assert_eq!(
            allow_stress[0],
            contract::bound_exact(&spec, want[0]) + floor
        );
        assert!(allow_stress[0] < allow[0]);

        for order in [Order::Sequential, Order::Pairwise, Order::Strided] {
            let mut out = [0f64; 2];
            case.simulate(Accum::F32, order, &mut out);
            assert_eq!(out, [11.0, 0.0]);
        }
        // A BF16 accumulator reproduces the terms' rounded sum.
        let mut out = [0f64; 2];
        case.simulate(Accum::Bf16, Order::Sequential, &mut out);
        let terms0 = [3.0, 8.0];
        assert_eq!(
            out[0],
            crate::contract::rows::sum_in(Accum::Bf16, Order::Sequential, &terms0)
        );
        assert_eq!(out[1], 0.0);
    }
}
