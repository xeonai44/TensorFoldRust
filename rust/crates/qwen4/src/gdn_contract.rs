//! Readout and every saved recurrent row reach their native launch with
//! independent f64 and propagated bounds.
//!
//! Port of `zig/src/families/qwen4/gdn_contract.zig` (82 lines): the GDN
//! contract case over the ported contract's [`Hooks`], with the backend's
//! bind/launch as the [`GdnBackend`] trait (upstream's `comptime B: type`).

use crate::cuda_gdn::{self, Gate};
use crate::gdn_control_source::Control;
use crate::gdn_reference::{Fixture, Part};
use tensorfold_core::contract::gates::{Fail, Hooks, Kernel};
use tensorfold_core::contract::rows::{Fill, Order};
use tensorfold_core::contract::{Accum, Elem, Gate as ContractGate, Shape, Spec, Sums, Tile};

/// The device half a GDN case drives (upstream's `B`): its rig, its name,
/// its served shapes, and the bind and launch the gates call.
pub trait GdnBackend {
    type Rig;

    const NAME: &'static str;

    fn served() -> &'static [Shape];

    /// The rig's own reset before a new fixture (upstream's `rig.reset()`).
    fn reset(&mut self, rig: &mut Self::Rig);

    fn bind(&mut self, rig: &mut Self::Rig, fixture: &Fixture, control: Control) -> Result<(), Fail>;

    fn launch(
        &mut self,
        rig: &mut Self::Rig,
        fixture: &Fixture,
        repetition: u32,
    ) -> Result<(), Fail>;

    /// The rig's written bytes (upstream `rig.outputBytes()`).
    fn output<'r>(&mut self, rig: &'r mut Self::Rig) -> Result<&'r [u8], Fail>;

    /// The rig's input bytes (upstream `rig.inputBytes()`).
    fn inputs<'r>(&mut self, rig: &'r mut Self::Rig) -> Result<&'r [u8], Fail>;

    /// The guard bytes around the outputs still hold.
    fn intact(&mut self, rig: &mut Self::Rig) -> Result<bool, Fail>;

    /// An output range overlaps an input range in the call as bound.
    fn overlap(&mut self, rig: &mut Self::Rig) -> bool;

    fn deinit(&mut self) {}
}

/// One GDN contract case (upstream gdn_contract.zig:12 Case).
pub struct Case<B: GdnBackend> {
    pub rig: B::Rig,
    pub backend: B,
    pub gate: Gate,
    pub flags: u8,
    pub part: Part,
    pub control: Control,
    pub fixture: Option<Fixture>,
    pub repetition: u32,
}

impl<B: GdnBackend> Case<B> {
    /// The case with upstream's defaults (silu, flags 11, readout,
    /// production).
    pub fn new(backend: B, rig: B::Rig) -> Case<B> {
        Case {
            rig,
            backend,
            gate: Gate::Silu,
            flags: 11,
            part: Part::Readout,
            control: Control::Production,
            fixture: None,
            repetition: 0,
        }
    }

    /// The kernel the contract gates run, its control mapped from the case's
    /// (upstream gdn_contract.zig:32 kernel).
    pub fn kernel(self) -> Kernel<'static>
    where
        B: 'static,
    {
        let label = format!(
            "{} Qwen4 GDN {:?} weights{} {:?} {:?}",
            B::NAME,
            self.gate,
            self.flags,
            self.part,
            self.control
        );
        let control = match self.control {
            Control::Production => None,
            Control::Nan => Some(ContractGate::Nonfinite),
            Control::Repeat => Some(ContractGate::Repeat),
            Control::Tail => Some(ContractGate::Shapes),
            Control::Sums => Some(ContractGate::Sums),
        };
        let conv = self.part == Part::Conv;
        let state = self.part == Part::State;
        let mut spec = Spec::new(
            label,
            if conv { Accum::None } else { Accum::F32 },
            depth,
            if state { Elem::F32 } else { Elem::Bf16 },
            B::served(),
        );
        spec.tiles = [
            Tile { size: 16, ..Tile::default() },
            Tile::default(),
            Tile::default(),
        ];
        spec.sums = if conv {
            Sums {
                f16: 0.0,
                bf16: 0.0,
                why: "Raw convolution tails only copy BF16 input bits.",
                exact: true,
            }
        } else {
            Sums {
                bf16: 0.0,
                exact: false,
                why: "The normalized BF16 readout can hide BF16 sums; F16 square-sum overflow is separated and tested.",
                ..Sums::default()
            }
        };
        Kernel {
            spec,
            hooks: Box::new(self),
            control,
            input_group: None,
            init_error: None,
        }
    }
}

/// The sums' depth: a row's 128-wide reduction (upstream gdn_contract.zig:29
/// depth).
fn depth(shape: Shape) -> usize {
    shape.rows * 128
}

impl<B: GdnBackend> Hooks for Case<B> {
    fn prepare(&mut self, shape: Shape, fill: Fill, seed: u64) -> Result<bool, Fail> {
        if shape.rows == 0
            || shape.rows > 16
            || !((shape.n == 1 && shape.k == 2) || (shape.n == 16 && shape.k == 48))
        {
            return Ok(false);
        }
        // the rig resets and the fixture recomputes
        self.repetition = 0;
        self.backend.reset(&mut self.rig);
        let p = cuda_gdn::Params {
            rows: shape.rows,
            keys: shape.n,
            values: shape.k,
            eps: 1e-6,
            gate: self.gate,
            weight_flags: self.flags,
            row_stride: 0,
        };
        let fixture = Fixture::make(p, self.part, fill, seed)?;
        self.backend.bind(&mut self.rig, &fixture, self.control)?;
        self.fixture = Some(fixture);
        Ok(true)
    }

    fn count(&mut self) -> usize {
        self.fixture.as_ref().map_or(0, |f| f.want.len())
    }

    fn output(&mut self) -> Result<&[u8], Fail> {
        self.backend.output(&mut self.rig)
    }

    fn inputs(&mut self) -> Result<&[u8], Fail> {
        self.backend.inputs(&mut self.rig)
    }

    fn intact(&mut self) -> Result<bool, Fail> {
        self.backend.intact(&mut self.rig)
    }

    fn overlap(&mut self) -> bool {
        self.backend.overlap(&mut self.rig)
    }

    fn run(&mut self) -> Result<(), Fail> {
        let fixture = self.fixture.as_ref().expect("prepared");
        self.backend.launch(&mut self.rig, fixture, self.repetition)?;
        self.repetition += 1;
        Ok(())
    }

    fn reference(&mut self, want: &mut [f64], mag: &mut [f64]) -> Result<(), Fail> {
        let fixture = self.fixture.as_ref().expect("prepared");
        want.copy_from_slice(&fixture.want);
        for (v, m) in want.iter().zip(mag.iter_mut()) {
            *m = v.abs();
        }
        Ok(())
    }

    fn bounds(&mut self, _want: &[f64], _mag: &[f64], allow: &mut [f64]) -> Result<(), Fail> {
        let fixture = self.fixture.as_ref().expect("prepared");
        allow.copy_from_slice(&fixture.error_bound);
        Ok(())
    }

    fn has_bounds(&self) -> bool {
        true
    }

    fn simulate(&mut self, acc: Accum, order: Order, out: &mut [f64]) -> Result<(), Fail> {
        let fixture = self.fixture.as_ref().expect("prepared");
        let mut errors = vec![0f64; out.len()];
        fixture.compute(acc, order, out, &mut errors)?;
        Ok(())
    }

    fn has_simulate(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A backend with no device: the walks only read the case's metadata.
    struct Fake;

    impl GdnBackend for Fake {
        type Rig = ();

        const NAME: &'static str = "fake";

        fn served() -> &'static [Shape] {
            &[
                Shape { rows: 4, n: 1, k: 2 },
                Shape { rows: 4, n: 16, k: 48 },
            ]
        }

        fn reset(&mut self, _rig: &mut ()) {}

        fn bind(&mut self, _rig: &mut (), _f: &Fixture, _c: Control) -> Result<(), Fail> {
            Ok(())
        }

        fn launch(&mut self, _rig: &mut (), _f: &Fixture, _r: u32) -> Result<(), Fail> {
            Ok(())
        }

        fn output<'r>(&mut self, _rig: &'r mut ()) -> Result<&'r [u8], Fail> {
            Ok(&[])
        }

        fn inputs<'r>(&mut self, _rig: &'r mut ()) -> Result<&'r [u8], Fail> {
            Ok(&[])
        }

        fn intact(&mut self, _rig: &mut ()) -> Result<bool, Fail> {
            Ok(true)
        }

        fn overlap(&mut self, _rig: &mut ()) -> bool {
            false
        }
    }

    #[test]
    fn the_case_admits_only_the_served_shapes_and_builds_its_spec() {
        // upstream carries no test in the file; the walk pins the case's
        // shape gate, the spec's fields and the control mapping
        let mut case = Case::new(Fake, ());
        assert!(case.prepare(Shape { rows: 4, n: 1, k: 2 }, Fill::Random, 1).unwrap());
        assert!(!case.prepare(Shape { rows: 17, n: 1, k: 2 }, Fill::Random, 1).unwrap());
        assert!(!case.prepare(Shape { rows: 4, n: 2, k: 2 }, Fill::Random, 1).unwrap());
        let k = Case::new(Fake, ()).kernel();
        assert_eq!(k.spec.accum, Accum::F32);
        assert_eq!(k.spec.out, Elem::Bf16);
        assert_eq!(k.spec.served.len(), 2);
        assert_eq!((k.spec.depth)(Shape { rows: 3, n: 1, k: 2 }), 384);
        assert!(k.spec.name.contains("Qwen4 GDN"));
        assert_eq!(k.control, None);
        // the control mapping
        let mut c = Case::new(Fake, ());
        c.control = Control::Nan;
        assert_eq!(c.kernel().control, Some(ContractGate::Nonfinite));
        let mut c = Case::new(Fake, ());
        c.control = Control::Tail;
        assert_eq!(c.kernel().control, Some(ContractGate::Shapes));
        // the conv and state parts change the accumulator and the out kind
        let mut c = Case::new(Fake, ());
        c.part = Part::Conv;
        assert_eq!(c.kernel().spec.accum, Accum::None);
        let mut c = Case::new(Fake, ());
        c.part = Part::State;
        assert_eq!(c.kernel().spec.out, Elem::F32);
    }
}
