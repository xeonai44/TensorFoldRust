//! Host-safe slice of the HC pointwise contract `Case` generator.
//!
//! Port of `zig/src/core/contract/hc_pointwise.zig` (146 lines): the
//! `Control` (`:5`), `Variant` and the ten registered `variants` (`:6`,
//! `:7`), the exact BF16 reference `Fixture` (`:24`, `init` `:29`,
//! `factors` `:47`, `reference` `:54`) and the host half of `Case` (the
//! kernel spec at `:86`, the shape admission at `:106`, `count` at `:117`,
//! `reference` at `:124` and `bounds` at `:127`). The device half
//! (`B.Rig`/`B` bind/launch, `gates.hooks(Self)` vtable and planted-control
//! launch) stays with the unported CUDA/Metal contract backends.

use crate::contract::rows::Fill;
use crate::contract::zig_random::Random;
use crate::contract::{self, Accum, Elem, Gate, Shape, Spec, Sums, Tile};
use crate::hc_pointwise::{self, HcPointwiseError, Op, Params, Rounding};

/// The planted control a case runs (upstream `:5` `Control`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Control {
    Production,
    Nan,
    Repeat,
    Tail,
}

impl Control {
    /// The Zig enum tag name (`{t}` in the upstream label format).
    pub fn as_str(self) -> &'static str {
        match self {
            Control::Production => "production",
            Control::Nan => "nan",
            Control::Repeat => "repeat",
            Control::Tail => "tail",
        }
    }

    /// The gate the planted control must fail (`kernel.control` at `:88`):
    /// production plants none.
    pub fn gate(self) -> Option<Gate> {
        match self {
            Control::Production => None,
            Control::Nan => Some(Gate::Nonfinite),
            Control::Repeat => Some(Gate::Repeat),
            Control::Tail => Some(Gate::Shapes),
        }
    }
}

/// One registered pointwise variant (upstream `:6` `Variant`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Variant {
    pub op: Op,
    pub rounding: Rounding,
    pub streams: i32,
    pub paired: bool,
}

impl Variant {
    /// A single-stream, unpaired variant (upstream's defaulted fields).
    pub fn new(op: Op, rounding: Rounding) -> Variant {
        Variant {
            op,
            rounding,
            streams: 1,
            paired: false,
        }
    }
}

/// The ten registered variants (upstream `:7` `variants`): six branches over
/// streams 2/4/8 and native/HF rounding, then four output gates (two paired)
/// over native/HF rounding.
pub const VARIANTS: [Variant; 10] = [
    Variant {
        op: Op::Branch,
        rounding: Rounding::Native,
        streams: 2,
        paired: false,
    },
    Variant {
        op: Op::Branch,
        rounding: Rounding::Hf,
        streams: 2,
        paired: false,
    },
    Variant {
        op: Op::Branch,
        rounding: Rounding::Native,
        streams: 4,
        paired: false,
    },
    Variant {
        op: Op::Branch,
        rounding: Rounding::Hf,
        streams: 4,
        paired: false,
    },
    Variant {
        op: Op::Branch,
        rounding: Rounding::Native,
        streams: 8,
        paired: false,
    },
    Variant {
        op: Op::Branch,
        rounding: Rounding::Hf,
        streams: 8,
        paired: false,
    },
    Variant {
        op: Op::OutputGate,
        rounding: Rounding::Native,
        streams: 1,
        paired: false,
    },
    Variant {
        op: Op::OutputGate,
        rounding: Rounding::Hf,
        streams: 1,
        paired: false,
    },
    Variant {
        op: Op::OutputGate,
        rounding: Rounding::Native,
        streams: 1,
        paired: true,
    },
    Variant {
        op: Op::OutputGate,
        rounding: Rounding::Hf,
        streams: 1,
        paired: true,
    },
];

fn value(bits: u16) -> f64 {
    f64::from(contract::from_bf16(bits))
}

fn rounded(v: f64) -> f64 {
    value(contract::to_bf16(v as f32))
}

fn sigmoid(g: f64) -> f64 {
    let e = (-g.abs()).exp();
    (if g < 0.0 { e } else { 1.0 }) / (1.0 + e)
}

/// The three factors one output reads (upstream `:47` `factors`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Factors {
    pub x: f64,
    pub b: f64,
    pub g: f64,
}

/// A seeded pointwise fixture: BF16 activation, branch/gate and gate words
/// (upstream `:24` `Fixture`).
#[derive(Clone, Debug, PartialEq)]
pub struct Fixture {
    pub p: Params,
    pub x: Vec<u16>,
    pub b: Vec<u16>,
    pub g: Vec<u16>,
}

impl Fixture {
    /// Draws BF16 words in [-64, 64]/8 from Zig's `DefaultPrng`, plants the
    /// non-finite head and b[3] when asked, and pins the last x word to
    /// 0x4100 (upstream `:29` `init`).
    pub fn init(p: Params, fill: Fill, seed: u64) -> Result<Fixture, HcPointwiseError> {
        let sizes = hc_pointwise::sizes(p)?;
        let mut rng = Random::new(seed);
        let draw = |rng: &mut Random, len: usize| -> Vec<u16> {
            (0..len)
                .map(|_| contract::to_bf16(rng.int_range_i32(-64, 64) as f32 / 8.0))
                .collect()
        };
        let mut x = draw(&mut rng, sizes[0] / 2);
        let mut b = draw(&mut rng, sizes[1] / 2);
        let g = draw(&mut rng, sizes[2] / 2);
        if fill == Fill::Nonfinite {
            for (i, bits) in [0x7fc0u16, 0x7f80, 0xff80, 0x0000].into_iter().enumerate() {
                if i < x.len() {
                    x[i] = bits;
                }
            }
            if b.len() > 3 {
                b[3] = 0x7fc0;
            }
        }
        if let Some(last) = x.last_mut() {
            *last = 0x4100;
        }
        Ok(Fixture { p, x, b, g })
    }

    /// The factor mapping of the branch and output-gate layouts
    /// (upstream `:47` `factors`).
    pub fn factors(&self, i: usize) -> Factors {
        let d = self.p.hidden as usize;
        let s = self.p.streams as usize;
        let gd = self.p.gate_dim as usize;
        let bi = if self.p.op == Op::Branch {
            (i / (d * s)) * d + i % d
        } else if let Some(cell) = (i % d).checked_div(gd) {
            (i / d) * self.p.gate_stride as usize + cell * (2 * gd) + gd + (i % d) % gd
        } else {
            i
        };
        let gi = if self.p.op == Op::Branch {
            (i / (d * s)) * s + (i / d) % s
        } else {
            0
        };
        Factors {
            x: value(self.x[i]),
            b: value(self.b[bi]),
            g: value(self.g[gi]),
        }
    }

    /// The independent float64 reference: branches round once more to BF16
    /// (HF rounds the product first), output gates keep the product of x
    /// with the full or once-rounded sigmoid (upstream `:54` `reference`).
    pub fn reference(&self, want: &mut [f64], mag: &mut [f64]) {
        for (i, (w, m)) in want.iter_mut().zip(mag.iter_mut()).enumerate() {
            let v = self.factors(i);
            *w = if self.p.op == Op::Branch {
                let product = v.b * v.g;
                rounded(if self.p.round_mid == Rounding::Hf {
                    v.x + rounded(product)
                } else {
                    v.x + product
                })
            } else {
                v.x * if self.p.round_mid == Rounding::Hf {
                    rounded(sigmoid(v.b))
                } else {
                    sigmoid(v.b)
                }
            };
            *m = w.abs();
        }
    }
}

static SERVED_PAIRED: [Shape; 2] = [
    Shape {
        rows: 4,
        n: 512,
        k: 1,
    },
    Shape {
        rows: 16,
        n: 6144,
        k: 1,
    },
];
static SERVED_PLAIN: [Shape; 2] = [
    Shape {
        rows: 4,
        n: 257,
        k: 1,
    },
    Shape {
        rows: 16,
        n: 5120,
        k: 1,
    },
];

fn depth(_: Shape) -> usize {
    0
}

/// The host half of a pointwise `Case` (`:65` `Case`, without the backend
/// `Rig`/`bind`/`launch` and the gate vtable).
#[derive(Clone, Debug, PartialEq)]
pub struct Case {
    pub variant: Variant,
    pub control: Control,
    pub repetition: i32,
    pub fixture: Option<Fixture>,
}

impl Case {
    /// A case with no prepared fixture and production control.
    pub fn new(variant: Variant) -> Case {
        Case {
            variant,
            control: Control::Production,
            repetition: 0,
            fixture: None,
        }
    }

    /// The registered kernel spec, labelled with the backend's name
    /// (upstream `:86` `kernel`).
    pub fn kernel_spec(&self, backend: &str) -> Spec<'static> {
        let label = format!(
            "{backend} HC pointwise {} {} streams{} paired{} {}",
            match self.variant.op {
                Op::Branch => "branch",
                Op::OutputGate => "output_gate",
            },
            match self.variant.rounding {
                Rounding::Native => "native",
                Rounding::Hf => "hf",
            },
            self.variant.streams,
            self.variant.paired,
            self.control.as_str()
        );
        let served: &'static [Shape] = if self.variant.paired {
            &SERVED_PAIRED
        } else {
            &SERVED_PLAIN
        };
        let mut spec = Spec::new(label, Accum::None, depth, Elem::Bf16, served);
        spec.ops = 32.0;
        spec.in_place = true;
        spec.tiles = [
            Tile {
                size: 8,
                step: 1,
                min: 1,
            },
            if self.variant.paired {
                Tile {
                    size: 256,
                    step: 256,
                    min: 256,
                }
            } else {
                Tile {
                    size: 256,
                    step: 1,
                    min: 1,
                }
            },
            Tile::default(),
        ];
        spec.sums = Sums {
            why: "Each output has one scalar FMA or product, with no iterative accumulation.",
            ..Sums::default()
        };
        spec
    }

    /// Admits a shape (`rows` 1..=128, `n` 1..=6144, `k` 1; paired gates
    /// require `n % 256 == 0`) and builds the fixture with the paired
    /// gate's stride `2*n + 16` and 256-wide gate dimension
    /// (upstream `:106` `prepare`).
    ///
    /// # Errors
    /// The pointwise layout refusal from [`hc_pointwise::sizes`].
    pub fn prepare(
        &mut self,
        shape: Shape,
        fill: Fill,
        seed: u64,
    ) -> Result<bool, HcPointwiseError> {
        if shape.rows == 0 || shape.rows > 128 || shape.n == 0 || shape.n > 6144 || shape.k != 1 {
            return Ok(false);
        }
        if self.variant.paired && shape.n % 256 != 0 {
            return Ok(false);
        }
        self.repetition = 0;
        let p = Params {
            rows: shape.rows as i32,
            hidden: shape.n as i32,
            streams: self.variant.streams,
            op: self.variant.op,
            round_mid: self.variant.rounding,
            gate_stride: if self.variant.paired {
                2 * shape.n as i32 + 16
            } else {
                0
            },
            gate_dim: if self.variant.paired { 256 } else { 0 },
            repeat: 0,
        };
        self.fixture = Some(Fixture::init(p, fill, seed)?);
        Ok(true)
    }

    /// The prepared x buffer's BF16 word count (upstream `:117` `count`).
    pub fn count(&self) -> usize {
        self.fixture.as_ref().map_or(0, |f| f.x.len())
    }

    /// The prepared fixture's reference (upstream `:124` `reference`); a
    /// no-op before `prepare`.
    pub fn reference(&self, want: &mut [f64], mag: &mut [f64]) {
        if let Some(f) = &self.fixture {
            f.reference(want, mag);
        }
    }

    /// The per-output allowance (upstream `:127` `bounds`): zero for
    /// branches, the registered generic bound for output gates, plus the
    /// HF sigmoid rounding window's error for HF gates.
    pub fn bounds(&self, want: &[f64], mag: &[f64], allow: &mut [f64]) {
        let Some(f) = &self.fixture else {
            return;
        };
        let p = f.p;
        let spec = self.kernel_spec("");
        let shape = Shape {
            rows: p.rows as usize,
            n: p.hidden as usize,
            k: 1,
        };
        for (i, ((&w, &m), limit)) in want
            .iter()
            .zip(mag.iter())
            .zip(allow.iter_mut())
            .enumerate()
        {
            if p.op == Op::Branch {
                *limit = 0.0;
                continue;
            }
            let mut value = contract::bound(&spec, shape, w, m);
            if p.round_mid == Rounding::Hf {
                let v = f.factors(i);
                let sig = sigmoid(v.b);
                let delta = sig.abs() * 12.0 * 2f64.powi(-24) + f64::from_bits(2);
                let mid = rounded(sig);
                let low = rounded((sig - delta).max(0.0));
                let high = rounded((sig + delta).min(1.0));
                let err = v.x.abs() * (low - mid).abs().max((high - mid).abs());
                value += err * (1.0 + 2f64.powi(-8));
            }
            *limit = value;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn branch_params(rows: i32, hidden: i32, streams: i32) -> Params {
        Params {
            rows,
            hidden,
            streams,
            op: Op::Branch,
            round_mid: Rounding::Native,
            gate_stride: 0,
            gate_dim: 0,
            repeat: 0,
        }
    }

    fn gate_params(rows: i32, hidden: i32, rounding: Rounding) -> Params {
        Params {
            rows,
            hidden,
            streams: 1,
            op: Op::OutputGate,
            round_mid: rounding,
            gate_stride: 0,
            gate_dim: 0,
            repeat: 0,
        }
    }

    #[test]
    fn the_ten_registered_variants_match_upstream_order() {
        assert_eq!(VARIANTS.len(), 10);
        let mut expected = Vec::new();
        for streams in [2, 4, 8] {
            for rounding in [Rounding::Native, Rounding::Hf] {
                expected.push(Variant {
                    op: Op::Branch,
                    rounding,
                    streams,
                    paired: false,
                });
            }
        }
        for paired in [false, true] {
            for rounding in [Rounding::Native, Rounding::Hf] {
                expected.push(Variant {
                    op: Op::OutputGate,
                    rounding,
                    streams: 1,
                    paired,
                });
            }
        }
        assert_eq!(VARIANTS.as_slice(), expected.as_slice());
        assert_eq!(
            Variant::new(Op::OutputGate, Rounding::Native),
            Variant {
                op: Op::OutputGate,
                rounding: Rounding::Native,
                streams: 1,
                paired: false,
            }
        );
    }

    #[test]
    fn fixture_init_plants_nonfinite_head_tail_and_b3() {
        let p = branch_params(4, 16, 2);
        let random = Fixture::init(p, Fill::Random, 11).unwrap();
        let sizes = hc_pointwise::sizes(p).unwrap();
        assert_eq!(random.x.len(), sizes[0] / 2);
        assert_eq!(random.b.len(), sizes[1] / 2);
        assert_eq!(random.g.len(), sizes[2] / 2);
        assert_eq!(random.x.len(), 128);
        assert_eq!(random.b.len(), 64);
        assert_eq!(random.g.len(), 8);
        assert_eq!(random.x.last(), Some(&0x4100));
        assert_eq!(random, Fixture::init(p, Fill::Random, 11).unwrap());
        assert_ne!(random.x, Fixture::init(p, Fill::Random, 12).unwrap().x);

        let nonfinite = Fixture::init(p, Fill::Nonfinite, 11).unwrap();
        assert_eq!(&nonfinite.x[..4], &[0x7fc0, 0x7f80, 0xff80, 0x0000]);
        assert_eq!(nonfinite.b[3], 0x7fc0);
        assert_eq!(nonfinite.x.last(), Some(&0x4100));
        assert_eq!(nonfinite.x[4..127], random.x[4..127]);
        assert_eq!(nonfinite.g, random.g);

        let bad = Params { rows: 0, ..p };
        assert_eq!(
            Fixture::init(bad, Fill::Random, 0).unwrap_err(),
            HcPointwiseError::HcPointwiseShape
        );
    }

    #[test]
    fn factors_map_branch_streams_and_paired_gate_strides() {
        let p = branch_params(2, 2, 2);
        let x: Vec<u16> = (1..=8).map(|v| contract::to_bf16(v as f32)).collect();
        let b: Vec<u16> = (0..4).map(|v| contract::to_bf16(10.0 + v as f32)).collect();
        let g: Vec<u16> = (0..4).map(|v| contract::to_bf16(20.0 + v as f32)).collect();
        let f = Fixture { p, x, b, g };
        let b_index = [0usize, 1, 0, 1, 2, 3, 2, 3];
        let g_index = [0usize, 0, 1, 1, 2, 2, 3, 3];
        for i in 0..8 {
            let v = f.factors(i);
            assert_eq!(v.x, f64::from(i as f32 + 1.0));
            assert_eq!(v.b, 10.0 + b_index[i] as f64);
            assert_eq!(v.g, 20.0 + g_index[i] as f64);
        }

        let paired = Params {
            rows: 2,
            hidden: 512,
            streams: 1,
            op: Op::OutputGate,
            round_mid: Rounding::Hf,
            gate_stride: 1040,
            gate_dim: 256,
            repeat: 0,
        };
        let sizes = hc_pointwise::sizes(paired).unwrap();
        let x: Vec<u16> = (0..sizes[0] / 2)
            .map(|v| contract::to_bf16(v as f32))
            .collect();
        let b: Vec<u16> = (0..sizes[1] / 2)
            .map(|v| contract::to_bf16(v as f32))
            .collect();
        let g = vec![0u16; sizes[2] / 2];
        let f = Fixture { p: paired, x, b, g };
        assert_eq!(f.x.len(), 1024);
        assert_eq!(f.b.len(), 2064);
        for (i, bi) in [
            (0usize, 256usize),
            (255, 511),
            (256, 768),
            (511, 1023),
            (512, 1296),
            (1023, 2063),
        ] {
            let v = f.factors(i);
            assert_eq!(v.x, value(f.x[i]));
            assert_eq!(v.b, value(f.b[bi]));
            assert_eq!(v.g, 0.0);
        }
    }

    #[test]
    fn reference_branch_and_gate_formulas_round_as_stated() {
        // Branch with exact products: x + b*g rounds once to BF16.
        let p = branch_params(1, 2, 2);
        let f = Fixture {
            p,
            x: vec![
                contract::to_bf16(1.0),
                contract::to_bf16(2.0),
                contract::to_bf16(3.0),
                contract::to_bf16(4.0),
            ],
            b: vec![contract::to_bf16(1.0), contract::to_bf16(2.0)],
            g: vec![contract::to_bf16(2.0), contract::to_bf16(0.5)],
        };
        let mut want = [0f64; 4];
        let mut mag = [0f64; 4];
        f.reference(&mut want, &mut mag);
        // i0: x=1, b=1, g=2 -> 3; i1: x=2, b=2, g=2 -> 6
        // i2: x=3, b=1, g=0.5 -> 3.5; i3: x=4, b=2, g=0.5 -> 5
        assert_eq!(want, [3.0, 6.0, 3.5, 5.0]);
        assert_eq!(mag, [3.0, 6.0, 3.5, 5.0]);

        // Native branch rounds x + product once; HF rounds the product first.
        let rounding = Fixture {
            p: Params {
                round_mid: Rounding::Hf,
                ..p
            },
            x: f.x.clone(),
            b: f.b.clone(),
            g: f.g.clone(),
        };
        let mut want_hf = [0f64; 4];
        let mut mag_hf = [0f64; 4];
        rounding.reference(&mut want_hf, &mut mag_hf);
        assert_eq!(want_hf, [3.0, 6.0, 3.5, 5.0]);
        assert_eq!(mag_hf, want_hf.map(f64::abs));

        // Output gate: full sigmoid (native) or the once-rounded sigmoid (HF).
        let native = Fixture {
            p: gate_params(1, 2, Rounding::Native),
            x: vec![contract::to_bf16(1.0), contract::to_bf16(2.0)],
            b: vec![contract::to_bf16(0.5), contract::to_bf16(1.0)],
            g: vec![0],
        };
        let mut want_native = [0f64; 2];
        let mut mag_native = [0f64; 2];
        native.reference(&mut want_native, &mut mag_native);
        assert!((want_native[0] - 1.0 / (1.0 + (-0.5f64).exp())).abs() < 1e-15);
        assert!((want_native[1] - 2.0 / (1.0 + (-1.0f64).exp())).abs() < 1e-15);
        let hf = Fixture {
            p: gate_params(1, 2, Rounding::Hf),
            ..native.clone()
        };
        let mut want_hf = [0f64; 2];
        let mut mag_hf = [0f64; 2];
        hf.reference(&mut want_hf, &mut mag_hf);
        assert_eq!(want_hf[0], rounded(sigmoid(0.5)));
        assert_eq!(want_hf[1], 2.0 * rounded(sigmoid(1.0)));
        assert_ne!(want_hf[0], want_native[0]);
        assert_eq!(mag_hf, want_hf.map(f64::abs));
    }

    #[test]
    fn bounds_are_zero_for_branches_and_add_the_hf_sigmoid_window_for_gates() {
        let branch = Case {
            fixture: Some(Fixture {
                p: branch_params(1, 2, 2),
                x: vec![contract::to_bf16(1.0); 4],
                b: vec![contract::to_bf16(1.0); 2],
                g: vec![contract::to_bf16(0.5); 2],
            }),
            ..Case::new(VARIANTS[0])
        };
        let mut want = vec![0f64; 4];
        let mut mag = vec![0f64; 4];
        branch.reference(&mut want, &mut mag);
        let mut allow = vec![9f64; 4];
        branch.bounds(&want, &mag, &mut allow);
        assert_eq!(allow, vec![0.0; 4]);

        let native = Case {
            fixture: Some(Fixture {
                p: gate_params(1, 1, Rounding::Native),
                x: vec![contract::to_bf16(1.0)],
                b: vec![contract::to_bf16(0.5)],
                g: vec![0],
            }),
            ..Case::new(VARIANTS[6])
        };
        let f = native.fixture.as_ref().unwrap();
        let mut want = [0f64; 1];
        let mut mag = [0f64; 1];
        native.reference(&mut want, &mut mag);
        let mut allow_native = [0f64; 1];
        native.bounds(&want, &mag, &mut allow_native);
        let shape = Shape {
            rows: 1,
            n: 1,
            k: 1,
        };
        assert_eq!(
            allow_native[0],
            contract::bound(&native.kernel_spec(""), shape, want[0], mag[0])
        );

        let hf = Case {
            fixture: Some(Fixture {
                p: gate_params(1, 1, Rounding::Hf),
                x: f.x.clone(),
                b: f.b.clone(),
                g: f.g.clone(),
            }),
            ..Case::new(VARIANTS[7])
        };
        let mut allow_hf = [0f64; 1];
        hf.bounds(&want, &mag, &mut allow_hf);
        let v = f.factors(0);
        let sig = sigmoid(v.b);
        let delta = sig.abs() * 12.0 * 2f64.powi(-24) + f64::from_bits(2);
        let mid = rounded(sig);
        let err = v.x.abs()
            * (rounded((sig - delta).max(0.0)) - mid)
                .abs()
                .max((rounded((sig + delta).min(1.0)) - mid).abs());
        assert_eq!(
            allow_hf[0],
            contract::bound(&hf.kernel_spec(""), shape, want[0], mag[0])
                + err * (1.0 + 2f64.powi(-8))
        );
        assert!(allow_hf[0] >= allow_native[0]);
    }

    #[test]
    fn kernel_spec_prepare_and_count_mirror_the_registered_layout() {
        let mut case = Case::new(VARIANTS[0]);
        let spec = case.kernel_spec("test");
        assert_eq!(
            spec.name,
            "test HC pointwise branch native streams2 pairedfalse production"
        );
        assert_eq!(spec.accum, Accum::None);
        assert_eq!(spec.out, Elem::Bf16);
        assert_eq!(spec.ops, 32.0);
        assert!(spec.in_place);
        assert_eq!(
            spec.tiles.map(|t| (t.size, t.step, t.min)),
            [(8, 1, 1), (256, 1, 1), (0, 1, 1)]
        );
        assert_eq!(spec.served, &SERVED_PLAIN);
        assert_eq!(
            spec.sums.why,
            "Each output has one scalar FMA or product, with no iterative accumulation."
        );

        let mut paired = Case {
            control: Control::Nan,
            ..Case::new(VARIANTS[9])
        };
        let spec = paired.kernel_spec("metal");
        assert_eq!(
            spec.name,
            "metal HC pointwise output_gate hf streams1 pairedtrue nan"
        );
        assert_eq!(
            spec.tiles.map(|t| (t.size, t.step, t.min)),
            [(8, 1, 1), (256, 256, 256), (0, 1, 1)]
        );
        assert_eq!(spec.served, &SERVED_PAIRED);
        assert_eq!(Control::Production.gate(), None);
        assert_eq!(Control::Nan.gate(), Some(Gate::Nonfinite));
        assert_eq!(Control::Repeat.gate(), Some(Gate::Repeat));
        assert_eq!(Control::Tail.gate(), Some(Gate::Shapes));
        for (control, name) in [
            (Control::Production, "production"),
            (Control::Nan, "nan"),
            (Control::Repeat, "repeat"),
            (Control::Tail, "tail"),
        ] {
            assert_eq!(control.as_str(), name);
        }

        for bad in [
            Shape {
                rows: 0,
                n: 256,
                k: 1,
            },
            Shape {
                rows: 129,
                n: 256,
                k: 1,
            },
            Shape {
                rows: 2,
                n: 0,
                k: 1,
            },
            Shape {
                rows: 2,
                n: 6145,
                k: 1,
            },
            Shape {
                rows: 2,
                n: 256,
                k: 2,
            },
        ] {
            assert!(!paired.prepare(bad, Fill::Random, 0).unwrap());
            assert_eq!(paired.count(), 0);
        }
        assert!(
            !paired
                .prepare(
                    Shape {
                        rows: 2,
                        n: 257,
                        k: 1
                    },
                    Fill::Random,
                    0
                )
                .unwrap()
        );
        assert!(
            paired
                .prepare(
                    Shape {
                        rows: 2,
                        n: 512,
                        k: 1
                    },
                    Fill::Random,
                    3
                )
                .unwrap()
        );
        assert_eq!(paired.count(), 1024);
        let f = paired.fixture.as_ref().unwrap();
        assert_eq!(f.p.gate_stride, 1040);
        assert_eq!(f.p.gate_dim, 256);
        assert_eq!(f.p.round_mid, Rounding::Hf);
        let mut want = vec![0f64; paired.count()];
        let mut mag = vec![0f64; paired.count()];
        paired.reference(&mut want, &mut mag);
        let mut allow = vec![0f64; paired.count()];
        paired.bounds(&want, &mag, &mut allow);
        assert!(allow.iter().all(|v| v.is_finite() && *v >= 0.0));

        assert!(
            case.prepare(
                Shape {
                    rows: 2,
                    n: 257,
                    k: 1
                },
                Fill::Random,
                3
            )
            .unwrap()
        );
        assert_eq!(case.count(), 1028);
        assert_eq!(case.fixture.as_ref().unwrap().x.last(), Some(&0x4100));
    }
}
