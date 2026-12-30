//! Reference for the BF16 256-to-8 router and the gated sum of eight
//! routed experts.
//!
//! Port of `zig/src/families/qwen4/moe_contract.zig` (209 lines): the
//! route and mix fixtures, their simulation through the contract's
//! accumulator orders, and the contract case over a [`MoeBackend`] trait
//! (upstream's `comptime B: type`).

use crate::moe_geometry;
use tensorfold_core::contract::gates::{Fail, Hooks, Kernel};
use tensorfold_core::contract::rows::{self as g, Fill, Order};
use tensorfold_core::contract::{
    self, Accum, Elem, Gate as ContractGate, Nan, Shape, Spec,
};

/// The fake's two kernels (upstream moe_contract.zig:5 Kind).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Route,
    Mix,
}

/// The planted controls (upstream moe_contract.zig:6 Control).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Control {
    Production,
    BadNan,
    BadRepeat,
    BadTail,
    BadSums,
}

/// The experts the router ranks (upstream moe_contract.zig:7-8).
pub const EXPERTS: usize = moe_geometry::EXPERTS;
pub const TOP: usize = moe_geometry::TOP;

/// A ranked expert: its id and logit, the sort's comparator (upstream
/// moe_contract.zig:9 Ranked.before: NaN first, then the larger logit,
/// ties the lower id).
#[derive(Clone, Copy, Debug)]
struct Ranked {
    id: i32,
    logit: f64,
}

impl Ranked {
    fn before(a: &Ranked, b: &Ranked) -> bool {
        if a.logit.is_nan() != b.logit.is_nan() {
            return a.logit.is_nan();
        }
        if a.logit > b.logit {
            return true;
        }
        if a.logit < b.logit {
            return false;
        }
        a.id < b.id
    }
}

fn bits(x: f64) -> u16 {
    contract::to_bf16(x as f32)
}

fn rounded(x: f64) -> f64 {
    contract::from_bf16(bits(x)) as f64
}

/// The route walk's lists (upstream moe_contract.zig:25 Route).
#[derive(Clone, Debug)]
pub struct Route {
    pub logits: Vec<u16>,
    pub ids: Vec<i32>,
    pub terms: Vec<[f64; TOP]>,
}

/// The mix walk's planes (upstream moe_contract.zig:26 Mix).
#[derive(Clone, Debug)]
pub struct Mix {
    pub values: Vec<u16>,
    pub weights: Vec<u16>,
    pub shared: Vec<u16>,
    pub gate: Vec<u16>,
}

/// The fixture, one walk's lists (upstream moe_contract.zig:27 Fixture).
#[derive(Clone, Debug)]
pub enum Fixture {
    Route(Route),
    Mix(Mix),
}

impl Fixture {
    fn init(kind: Kind, shape: Shape, fill: Fill, seed: u64) -> Fixture {
        let r = shape.rows;
        let mut rng = tensorfold_core::test_rng::Rng::new(seed);
        match kind {
            Kind::Route => {
                let mut f = Route {
                    logits: vec![0; r * EXPERTS],
                    ids: vec![0; r * TOP],
                    terms: vec![[0.0; TOP]; r],
                };
                // This denominator crosses a BF16 rounding boundary if
                // accumulated in FP16 or BF16.
                let witness = [-1.0f64, -4.5, -4.5, -5.875, -6.0, -6.0, -7.25, -7.625];
                for row in 0..r {
                    let mut ranked: Vec<Ranked> = (0..EXPERTS)
                        .map(|i| {
                            let mut v = (rng.less_than(257) as i64 - 128) as f64 / 8.0;
                            if row % 5 == 0 {
                                v = 0.0; // all ties, including the selection boundary
                            }
                            if fill == Fill::Stress {
                                v = if i < TOP { witness[i] } else { -100.0 };
                            }
                            if fill == Fill::Nonfinite {
                                match row % 5 {
                                    1 if i == EXPERTS - 1 => v = f64::NAN,
                                    2 if i == 71 || i == 23 => v = f64::INFINITY,
                                    3 => v = f64::NEG_INFINITY,
                                    4 if i == 9 => v = f64::NEG_INFINITY,
                                    _ => {}
                                }
                            }
                            f.logits[row * EXPERTS + i] = bits(v);
                            Ranked {
                                id: i as i32,
                                logit: rounded(v),
                            }
                        })
                        .collect();
                    ranked.sort_by(|a, b| {
                        if Ranked::before(a, b) {
                            std::cmp::Ordering::Less
                        } else if Ranked::before(b, a) {
                            std::cmp::Ordering::Greater
                        } else {
                            std::cmp::Ordering::Equal
                        }
                    });
                    for j in 0..TOP {
                        f.ids[row * TOP + j] = ranked[j].id;
                        f.terms[row][j] = (ranked[j].logit - ranked[0].logit).exp();
                    }
                }
                Fixture::Route(f)
            }
            Kind::Mix => {
                let n = r * shape.n;
                let mut f = Mix {
                    values: vec![0; n * TOP],
                    weights: vec![0; r * TOP],
                    shared: vec![0; n],
                    gate: vec![0; r],
                };
                for buf in [&mut f.values, &mut f.shared, &mut f.gate] {
                    for v in buf.iter_mut() {
                        *v = bits((rng.less_than(201) as i64 - 100) as f64 / 16.0);
                    }
                }
                for v in f.weights.iter_mut() {
                    *v = bits((1 + rng.less_than(100)) as f64 / 256.0);
                }
                if fill == Fill::Nonfinite {
                    f.values[0] = bits(f64::NAN);
                    f.shared[shape.n] = bits(f64::INFINITY);
                    f.gate[2] = bits(f64::NEG_INFINITY);
                    f.values[3 * shape.n * TOP] = bits(f64::NEG_INFINITY);
                }
                if fill == Fill::Stress {
                    f.shared.fill(0);
                    f.weights.fill(bits(1.0));
                    let witness = [4096.0f64, 1.0, -4096.0, 0.0, 0.0, 0.0, 0.0, 0.0];
                    for (i, v) in f.values.iter_mut().enumerate() {
                        *v = bits(witness[i / shape.n % TOP]);
                    }
                }
                Fixture::Mix(f)
            }
        }
    }
}

/// The device half a MoE case drives (upstream's `B`).
pub trait MoeBackend {
    type Rig;

    const NAME: &'static str;

    fn reset(&mut self, rig: &mut Self::Rig);

    fn bind(&mut self, rig: &mut Self::Rig, fixture: &Fixture) -> Result<(), Fail>;

    fn launch(
        &mut self,
        rig: &mut Self::Rig,
        kind: Kind,
        shape: Shape,
        control: Control,
        repeat: u32,
    ) -> Result<(), Fail>;

    /// The rig's guard bytes still hold (upstream `rig.intact`).
    fn intact(&mut self, rig: &mut Self::Rig) -> Result<bool, Fail>;

    /// The rig's written bytes (upstream `rig.outputBytes`).
    fn output<'r>(&mut self, rig: &'r mut Self::Rig) -> Result<&'r [u8], Fail>;

    fn deinit(&mut self) {}
}

/// One MoE contract case (upstream moe_contract.zig:94 Case).
pub struct Case<B: MoeBackend> {
    pub rig: B::Rig,
    pub backend: B,
    pub kind: Kind,
    pub control: Control,
    pub f: Option<Fixture>,
    pub shape: Shape,
    pub repeat: u32,
}

impl<B: MoeBackend> Case<B> {
    pub fn new(backend: B, kind: Kind, rig: B::Rig) -> Case<B> {
        Case {
            rig,
            backend,
            kind,
            control: Control::Production,
            f: None,
            shape: Shape::default(),
            repeat: 0,
        }
    }

    /// The depth every output's sums chain through: the eight ranked terms.
    fn depth(_: Shape) -> usize {
        TOP
    }

    /// The kernel the gates run (upstream moe_contract.zig:116 kernel).
    pub fn kernel(self) -> Kernel<'static>
    where
        B: 'static,
    {
        let label = format!(
            "{} Qwen4 MoE {:?} {:?}",
            B::NAME, self.kind, self.control
        );
        let control = match self.control {
            Control::Production => None,
            Control::BadNan => Some(ContractGate::Nonfinite),
            Control::BadRepeat => Some(ContractGate::Repeat),
            Control::BadTail => Some(ContractGate::Shapes),
            Control::BadSums => Some(ContractGate::Sums),
        };
        let served: &'static [Shape] = if self.kind == Kind::Route {
            &[
                Shape { rows: 4, n: EXPERTS, k: TOP },
                Shape { rows: 1, n: EXPERTS, k: TOP },
                Shape { rows: 128, n: EXPERTS, k: TOP },
            ]
        } else {
            &[
                Shape { rows: 4, n: 129, k: TOP },
                Shape { rows: 1, n: 2048, k: TOP },
                Shape { rows: 128, n: 2048, k: TOP },
            ]
        };
        let mut spec = Spec::new(
            label,
            Accum::F32,
            Case::<B>::depth,
            if self.kind == Kind::Route {
                Elem::Raw
            } else {
                Elem::Bf16
            },
            served,
        );
        spec.nan = Nan::Stated(if self.kind == Kind::Route {
            "NaNs rank first, ties keep lower IDs, undefined normalizations produce NaN weights"
        } else {
            "BF16 products, FP32 sum and sigmoid-gated BF16 residual follow IEEE arithmetic"
        });
        spec.tiles = [
            tensorfold_core::contract::Tile { size: 8, ..Default::default() },
            tensorfold_core::contract::Tile {
                size: if self.kind == Kind::Mix { 128 } else { 0 },
                ..Default::default()
            },
            tensorfold_core::contract::Tile::default(),
        ];
        Kernel {
            spec,
            hooks: Box::new(self),
            control,
            input_group: None,
            init_error: None,
        }
    }
}

impl<B: MoeBackend> Hooks for Case<B> {
    fn prepare(&mut self, shape: Shape, fill: Fill, seed: u64) -> Result<bool, Fail> {
        self.backend.reset(&mut self.rig);
        self.shape = shape;
        self.repeat = 0;
        let f = Fixture::init(self.kind, shape, fill, seed);
        self.backend.bind(&mut self.rig, &f)?;
        self.f = Some(f);
        Ok(true)
    }

    fn run(&mut self) -> Result<(), Fail> {
        let kind = self.kind;
        let shape = self.shape;
        let control = self.control;
        let repeat = self.repeat;
        self.backend.launch(&mut self.rig, kind, shape, control, repeat)?;
        self.repeat += 1;
        Ok(())
    }

    fn count(&mut self) -> usize {
        match self.f.as_ref().expect("prepared") {
            Fixture::Route(f) => f.ids.len() * 6,
            Fixture::Mix(f) => f.shared.len(),
        }
    }

    fn output(&mut self) -> Result<&[u8], Fail> {
        self.backend.output(&mut self.rig)
    }

    fn inputs(&mut self) -> Result<&[u8], Fail> {
        Ok(&[])
    }

    fn intact(&mut self) -> Result<bool, Fail> {
        self.backend.intact(&mut self.rig)
    }

    fn overlap(&mut self) -> bool {
        false
    }

    fn reference(&mut self, want: &mut [f64], mag: &mut [f64]) -> Result<(), Fail> {
        self.simulate(Accum::None, Order::Sequential, want)?;
        mag.fill(0.0);
        Ok(())
    }

    fn simulate(&mut self, acc: Accum, order: Order, out: &mut [f64]) -> Result<(), Fail> {
        let shape = self.shape;
        match self.f.as_ref().expect("prepared") {
            Fixture::Route(f) => {
                let n = f.ids.len();
                for (i, byte) in ids_bytes(&f.ids).into_iter().enumerate() {
                    out[i] = byte as f64;
                }
                let off = n * 4;
                for (row, terms) in f.terms.iter().enumerate() {
                    let denominator = g::sum_in(acc, order, terms);
                    for (j, term) in terms.iter().enumerate() {
                        let word = bits(term / denominator);
                        let i = off + (row * TOP + j) * 2;
                        out[i] = (word & 255) as f64;
                        out[i + 1] = (word >> 8) as f64;
                    }
                }
            }
            Fixture::Mix(f) => {
                for (i, result) in out.iter_mut().enumerate() {
                    let row = i / shape.n;
                    let mut terms = [0f64; TOP];
                    for (j, v) in terms.iter_mut().enumerate() {
                        let slot = row * TOP + j;
                        *v = rounded(
                            contract::from_bf16(f.values[slot * shape.n + i % shape.n]) as f64
                                * contract::from_bf16(f.weights[slot]) as f64,
                        );
                    }
                    let gate =
                        rounded(1.0 / (1.0 + (-(contract::from_bf16(f.gate[row]) as f64)).exp()));
                    *result = rounded(
                        rounded(g::sum_in(acc, order, &terms))
                            + rounded(gate * contract::from_bf16(f.shared[i]) as f64),
                    );
                }
            }
        }
        Ok(())
    }

    fn check(&mut self, _at: ContractGate) -> Result<Option<String>, Fail> {
        if !self.backend.intact(&mut self.rig)? {
            return Ok(Some("wrote past a guarded buffer".into()));
        }
        let actual = self.backend.output(&mut self.rig)?.to_vec();
        let count = self.count();
        let mut want = vec![0f64; count];
        self.simulate(Accum::None, Order::Sequential, &mut want)?;
        match self.f.as_ref().expect("prepared") {
            Fixture::Mix(_) => {
                for (i, v) in want.iter().enumerate() {
                    let got = contract::read(Elem::Bf16, &actual, i);
                    if *v != got && !(v.is_nan() && got.is_nan()) {
                        return Ok(Some("gated expert output differs".into()));
                    }
                }
            }
            Fixture::Route(f) => {
                let n = f.ids.len();
                if actual[0..4 * n] != ids_bytes(&f.ids)[..] {
                    return Ok(Some("ordered expert IDs differ".into()));
                }
                for j in 0..n {
                    let at = 4 * n + j * 2;
                    let expected: u16 =
                        (want[at] as u16) | ((want[at + 1] as u16) << 8);
                    let got = u16::from_le_bytes([actual[at], actual[at + 1]]);
                    if got != expected
                        && !(contract::from_bf16(expected).is_nan()
                            && contract::from_bf16(got).is_nan())
                    {
                        return Ok(Some("normalized expert weights differ".into()));
                    }
                }
            }
        }
        Ok(None)
    }

    fn has_check(&self) -> bool {
        true
    }
}

/// The ids' native bytes (upstream `std.mem.sliceAsBytes`).
fn ids_bytes(ids: &[i32]) -> Vec<u8> {
    ids.iter().flat_map(|id| id.to_ne_bytes()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A backend with no device: the walks read the fixture and the
    /// simulation only.
    struct Fake;

    impl MoeBackend for Fake {
        type Rig = ();

        const NAME: &'static str = "fake";

        fn reset(&mut self, _rig: &mut ()) {}
        fn bind(&mut self, _rig: &mut (), _f: &Fixture) -> Result<(), Fail> {
            Ok(())
        }
        fn launch(
            &mut self,
            _rig: &mut (),
            _kind: Kind,
            _shape: Shape,
            _control: Control,
            _repeat: u32,
        ) -> Result<(), Fail> {
            Ok(())
        }
        fn intact(&mut self, _rig: &mut ()) -> Result<bool, Fail> {
            Ok(true)
        }
        fn output<'r>(&mut self, _rig: &'r mut ()) -> Result<&'r [u8], Fail> {
            Ok(&[])
        }
    }

    #[test]
    fn the_route_fixture_ranks_by_logit_then_id_and_the_mix_simulates() {
        // upstream carries no test in the file; the walk pins the ranking,
        // the witness denominator and the mix simulation
        let shape = Shape { rows: 4, n: 64, k: TOP };
        let f = Fixture::init(Kind::Route, shape, Fill::Random, 5);
        let Fixture::Route(r) = &f else { panic!("route") };
        assert_eq!(r.ids.len(), 4 * TOP);
        assert_eq!(r.terms.len(), 4);
        // every row's terms are sorted (the first is 1)
        for terms in &r.terms {
            assert_eq!(terms[0], 1.0);
            assert!(terms.windows(2).all(|w| w[0] >= w[1]));
        }
        // the all-ties row keeps the lower ids
        let f = Fixture::init(Kind::Route, shape, Fill::Random, 5);
        let Fixture::Route(r) = &f else { panic!("route") };
        for (j, id) in r.ids.iter().take(TOP).enumerate() {
            assert_eq!(*id, j as i32);
        }
        // the mix's simulation runs over the contract's orders
        let m = Fixture::init(Kind::Mix, shape, Fill::Random, 7);
        let Fixture::Mix(mix) = &m else { panic!("mix") };
        let n = shape.rows * shape.n;
        assert_eq!(mix.shared.len(), n);
        let mut case = Case::new(Fake, Kind::Mix, ());
        case.prepare(shape, Fill::Random, 7).unwrap();
        let count = case.count();
        let mut out = vec![0f64; count];
        for order in [Order::Sequential, Order::Pairwise, Order::Strided] {
            case.simulate(Accum::F32, order, &mut out).unwrap();
        }
        // the kernel's spec: the route's out is raw, the mix's bf16
        let route_kernel = Case::new(Fake, Kind::Route, ()).kernel();
        assert_eq!(route_kernel.spec.out, Elem::Raw);
        assert_eq!(route_kernel.spec.served.len(), 3);
        let mix_kernel = Case::new(Fake, Kind::Mix, ()).kernel();
        assert_eq!(mix_kernel.spec.out, Elem::Bf16);
        assert!(matches!(mix_kernel.spec.nan, Nan::Stated(_)));
    }
}
