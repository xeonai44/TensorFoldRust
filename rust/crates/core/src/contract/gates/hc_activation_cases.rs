//! Host-safe slice of the HC activation contract `Case` generator.
//!
//! Port of `zig/src/core/contract/hc_activation.zig` (93 lines): the
//! `Control` selector (`:5`), the seeded `Fixture` (`:6`, `init` `:9`,
//! `reference` `:19`) and the host half of `Case` (the kernel spec at `:52`,
//! the shape admission at `:72`, `count` at `:82` and `reference` at `:89`).
//! The device half (`B.Rig`/`B` bind/launch, `gates.hooks(Self)` vtable,
//! repetition counter and planted-control gate) stays with the unported
//! CUDA/Metal contract backends; this module carries no device calls.

use crate::contract::rows::Fill;
use crate::contract::zig_random::Random;
use crate::contract::{self, Accum, Elem, Gate, Shape, Spec, Sums, Tile};
use crate::hc_activation::{self, HcActivationError, Params};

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

    /// The gate the planted control must fail (`kernel.control` at `:54`):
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

/// A seeded activation fixture: its params and BF16 input words
/// (upstream `:6` `Fixture`).
#[derive(Clone, Debug, PartialEq)]
pub struct Fixture {
    pub p: Params,
    pub x: Vec<u16>,
}

impl Fixture {
    /// Draws `rows * cols` BF16 words in [-128, 128]/8 from Zig's
    /// `DefaultPrng`, plants the four non-finite patterns when asked, and
    /// pins the last word to 0x4100 so a tail remains visible after rounding
    /// (upstream `:9` `init`).
    pub fn init(p: Params, fill: Fill, seed: u64) -> Result<Fixture, HcActivationError> {
        let n = hc_activation::bytes(p)?;
        let mut x = vec![0u16; n / 2];
        let mut rng = Random::new(seed);
        for v in &mut x {
            *v = contract::to_bf16(rng.int_range_i32(-128, 128) as f32 / 8.0);
        }
        if fill == Fill::Nonfinite {
            for (i, v) in [0x7fc0u16, 0x7f80, 0xff80, 0x8000].into_iter().enumerate() {
                if i < x.len() {
                    x[i] = v;
                }
            }
        }
        if let Some(last) = x.last_mut() {
            *last = 0x4100;
        }
        Ok(Fixture { p, x })
    }

    /// The independent float64 reference: divide in BF16, then either the
    /// exact factor-of-two injection of the once-more-rounded sigmoid or
    /// the BF16-divided activation formula (upstream `:19` `reference`).
    pub fn reference(&self, want: &mut [f64], mag: &mut [f64]) {
        for ((&bits, w), m) in self.x.iter().zip(want.iter_mut()).zip(mag.iter_mut()) {
            let input = f64::from(contract::from_bf16(bits));
            let divided = contract::to_bf16((input / f64::from(self.p.streams)) as f32);
            let d = f64::from(contract::from_bf16(divided));
            let e = (-d.abs()).exp();
            let sigmoid = (if d < 0.0 { e } else { 1.0 }) / (1.0 + e);
            *w = if self.p.injection == 1 {
                2.0 * f64::from(contract::from_bf16(contract::to_bf16(sigmoid as f32)))
            } else if d < 0.0 {
                d * e / (1.0 + e)
            } else {
                d / (1.0 + e)
            };
            *m = w.abs();
        }
    }
}

static SERVED_INJECTION: [Shape; 2] = [
    Shape {
        rows: 4,
        n: 4,
        k: 1,
    },
    Shape {
        rows: 128,
        n: 8,
        k: 1,
    },
];
static SERVED_PLAIN: [Shape; 3] = [
    Shape {
        rows: 4,
        n: 257,
        k: 1,
    },
    Shape {
        rows: 8,
        n: 320,
        k: 1,
    },
    Shape {
        rows: 128,
        n: 640,
        k: 1,
    },
];

fn depth(_: Shape) -> usize {
    0
}

/// The host half of the activation's `Case` (`:30` `Case`, without the
/// backend `Rig`/`bind`/`launch` and the gate vtable).
#[derive(Clone, Debug, PartialEq)]
pub struct Case {
    pub streams: i32,
    pub injection: bool,
    pub control: Control,
    pub repetition: i32,
    pub fixture: Option<Fixture>,
}

impl Case {
    /// A case with no prepared fixture, production control and zero
    /// repetition (upstream's defaulted fields).
    pub fn new(streams: i32, injection: bool) -> Case {
        Case {
            streams,
            injection,
            control: Control::Production,
            repetition: 0,
            fixture: None,
        }
    }

    /// The registered kernel spec, labelled with the backend's name
    /// (upstream `:52` `kernel`).
    pub fn kernel_spec(&self, backend: &str) -> Spec<'static> {
        let label = format!(
            "{backend} HC activation streams{} inject{} {}",
            self.streams,
            self.injection,
            self.control.as_str()
        );
        let served: &'static [Shape] = if self.injection {
            &SERVED_INJECTION
        } else {
            &SERVED_PLAIN
        };
        let mut spec = Spec::new(label, Accum::None, depth, Elem::Bf16, served);
        spec.ops = 12.0;
        spec.mids = if self.injection { 1.0 } else { 0.0 };
        spec.tiles = [
            Tile {
                size: 8,
                step: 1,
                min: 1,
            },
            Tile {
                size: 256,
                step: 1,
                min: 1,
            },
            Tile::default(),
        ];
        spec.sums = Sums {
            why: "Scalar division and activation have no accumulation.",
            ..Sums::default()
        };
        spec
    }

    /// Admits a shape (`rows` 1..=128, `n` 1..=640, `k` 1) and builds the
    /// fixture (`upstream :72 prepare`); the backend bind and arena reset
    /// are the excluded device half.
    ///
    /// # Errors
    /// The activation's shape refusal from [`hc_activation::bytes`].
    pub fn prepare(
        &mut self,
        shape: Shape,
        fill: Fill,
        seed: u64,
    ) -> Result<bool, HcActivationError> {
        if shape.rows == 0 || shape.rows > 128 || shape.n == 0 || shape.n > 640 || shape.k != 1 {
            return Ok(false);
        }
        self.repetition = 0;
        let p = Params {
            rows: shape.rows as i32,
            cols: shape.n as i32,
            streams: self.streams,
            injection: i32::from(self.injection),
            repeat: 0,
        };
        self.fixture = Some(Fixture::init(p, fill, seed)?);
        Ok(true)
    }

    /// The prepared input's BF16 word count (upstream `:82` `count`).
    pub fn count(&self) -> usize {
        self.fixture.as_ref().map_or(0, |f| f.x.len())
    }

    /// The prepared fixture's float64 reference (upstream `:89`
    /// `reference`); a no-op before `prepare`.
    pub fn reference(&self, want: &mut [f64], mag: &mut [f64]) {
        if let Some(f) = &self.fixture {
            f.reference(want, mag);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixture_init_plants_nonfinite_tail_and_the_seeded_draw() {
        let p = Params {
            rows: 2,
            cols: 16,
            streams: 4,
            injection: 0,
            repeat: 0,
        };
        let random = Fixture::init(p, Fill::Random, 7).unwrap();
        assert_eq!(random.x.len(), 32);
        assert_eq!(random.x.last(), Some(&0x4100));
        let again = Fixture::init(p, Fill::Random, 7).unwrap();
        assert_eq!(random, again);
        let other = Fixture::init(p, Fill::Random, 8).unwrap();
        assert_ne!(random.x, other.x);

        let nonfinite = Fixture::init(p, Fill::Nonfinite, 7).unwrap();
        assert_eq!(&nonfinite.x[..4], &[0x7fc0, 0x7f80, 0xff80, 0x8000]);
        assert_eq!(nonfinite.x.last(), Some(&0x4100));
        // everything between the planted head and the pinned tail is the
        // same seeded draw
        assert_eq!(nonfinite.x[4..31], random.x[4..31]);

        let bad = Params { rows: 0, ..p };
        assert_eq!(
            Fixture::init(bad, Fill::Random, 0).unwrap_err(),
            HcActivationError::HcActivationShape
        );
    }

    #[test]
    fn reference_activation_formula_and_injection_factor_of_two() {
        let words = [
            contract::to_bf16(1.0),
            contract::to_bf16(-1.0),
            0x0000,
            contract::to_bf16(8.0),
        ];
        let p = Params {
            rows: 1,
            cols: 4,
            streams: 2,
            injection: 0,
            repeat: 0,
        };
        let f = Fixture {
            p,
            x: words.to_vec(),
        };
        let mut want = [0f64; 4];
        let mut mag = [0f64; 4];
        f.reference(&mut want, &mut mag);
        let e = (-0.5f64).exp();
        let expected = [
            0.5 / (1.0 + e),
            -0.5 * e / (1.0 + e),
            0.0,
            4.0 / (1.0 + (-4.0f64).exp()),
        ];
        for (got, want) in want.iter().zip(expected) {
            assert!((got - want).abs() < 1e-12, "{got} vs {want}");
        }
        for (w, m) in want.iter().zip(mag) {
            assert_eq!(m, w.abs());
        }

        let injected = Fixture {
            p: Params { injection: 1, ..p },
            x: words.to_vec(),
        };
        let mut want = [0f64; 4];
        let mut mag = [0f64; 4];
        injected.reference(&mut want, &mut mag);
        let sigmoid = 1.0 / (1.0 + e);
        let rounded = f64::from(contract::from_bf16(contract::to_bf16(sigmoid as f32)));
        let neg_sigmoid = e / (1.0 + e);
        let neg_rounded = f64::from(contract::from_bf16(contract::to_bf16(neg_sigmoid as f32)));
        assert_eq!(want[0], 2.0 * rounded);
        assert_eq!(want[1], 2.0 * neg_rounded);
        assert_eq!(want[2], 2.0 * 0.5);
        assert_ne!(rounded, sigmoid);
    }

    #[test]
    fn kernel_spec_reflects_injection_and_control_and_prepare_admits_shapes() {
        let mut case = Case::new(4, false);
        let spec = case.kernel_spec("test");
        assert_eq!(
            spec.name,
            "test HC activation streams4 injectfalse production"
        );
        assert_eq!(spec.accum, Accum::None);
        assert_eq!(spec.out, Elem::Bf16);
        assert_eq!(spec.ops, 12.0);
        assert_eq!(spec.mids, 0.0);
        assert_eq!(
            spec.tiles.map(|t| (t.size, t.step, t.min)),
            [(8, 1, 1), (256, 1, 1), (0, 1, 1)]
        );
        assert_eq!(spec.served, &SERVED_PLAIN);
        assert_eq!(spec.sums.f16, 100.0);
        assert_eq!(spec.sums.bf16, 100.0);
        assert!(spec.sums.exact);
        assert_eq!(
            spec.sums.why,
            "Scalar division and activation have no accumulation."
        );
        assert_eq!(
            (spec.depth)(Shape {
                rows: 9,
                n: 9,
                k: 9
            }),
            0
        );

        let injected = Case {
            control: Control::Tail,
            injection: true,
            ..Case::new(2, true)
        };
        let spec = injected.kernel_spec("metal");
        assert_eq!(spec.name, "metal HC activation streams2 injecttrue tail");
        assert_eq!(spec.mids, 1.0);
        assert_eq!(spec.served, &SERVED_INJECTION);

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
                n: 8,
                k: 1,
            },
            Shape {
                rows: 129,
                n: 8,
                k: 1,
            },
            Shape {
                rows: 2,
                n: 0,
                k: 1,
            },
            Shape {
                rows: 2,
                n: 641,
                k: 1,
            },
            Shape {
                rows: 2,
                n: 8,
                k: 2,
            },
        ] {
            assert!(!case.prepare(bad, Fill::Random, 0).unwrap());
            assert_eq!(case.count(), 0);
        }
        assert!(
            case.prepare(
                Shape {
                    rows: 2,
                    n: 640,
                    k: 1
                },
                Fill::Random,
                5
            )
            .unwrap()
        );
        assert_eq!(case.count(), 1280);
        let mut want = vec![0f64; case.count()];
        let mut mag = vec![0f64; case.count()];
        case.reference(&mut want, &mut mag);
        assert!(want.iter().all(|w| w.is_finite()));
        assert_eq!(case.fixture.as_ref().unwrap().x.last(), Some(&0x4100));
    }
}
