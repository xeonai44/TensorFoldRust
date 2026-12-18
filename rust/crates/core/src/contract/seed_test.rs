//! Kernel enumeration must not change a named fixture's seed.
//!
//! Port of `zig/src/core/contract/seed_test.zig` (70 lines). The probe shares
//! its seed through a `Cell` instead of upstream's vtable context, and the
//! second walk (the `release` callback freeing prior buffers) has no Rust
//! analogue: the `Hooks` trait has no release hook.

use std::cell::Cell;
use std::rc::Rc;
use std::sync::atomic::Ordering;

use crate::contract::gates::{self, Hooks, Kernel, Tally};
use crate::contract::rows::Fill;
use crate::contract::{Accum, Elem, Shape, Spec, Tile};

/// A probe that records the seed it is prepared with and refuses the shape.
///
/// Upstream: `seed_test.zig:5  const Probe`.
struct Probe {
    seed: Rc<Cell<u64>>,
}

impl Hooks for Probe {
    fn prepare(&mut self, _: Shape, _: Fill, s: u64) -> Result<bool, gates::Fail> {
        self.seed.set(s);
        Ok(false)
    }

    fn run(&mut self) -> Result<(), gates::Fail> {
        unreachable!()
    }

    fn output(&mut self) -> Result<&[u8], gates::Fail> {
        unreachable!()
    }

    fn inputs(&mut self) -> Result<&[u8], gates::Fail> {
        unreachable!()
    }

    fn intact(&mut self) -> Result<bool, gates::Fail> {
        unreachable!()
    }

    fn overlap(&mut self) -> bool {
        unreachable!()
    }

    fn count(&mut self) -> usize {
        unreachable!()
    }

    fn reference(&mut self, _: &mut [f64], _: &mut [f64]) -> Result<(), gates::Fail> {
        unreachable!()
    }
}

/// The reduction depth the probe declares (there are no sums).
///
/// Upstream: `seed_test.zig:39  fn depth`.
fn depth(_: Shape) -> usize {
    0
}

impl Probe {
    /// The kernel a probe drives.
    ///
    /// Upstream: `seed_test.zig:42  fn kernel`.
    fn kernel(seed: Rc<Cell<u64>>, name: &'static str) -> Kernel<'static> {
        Kernel {
            spec: Spec {
                accum: Accum::None,
                out: Elem::Raw,
                tiles: [Tile::default(); 3],
                served: &[Shape {
                    rows: 1,
                    n: 1,
                    k: 1,
                }],
                ..Spec::new(name, Accum::None, depth, Elem::Raw, &[])
            },
            hooks: Box::new(Probe { seed }),
            control: None,
            input_group: None,
            init_error: None,
        }
    }
}

/// Upstream: `seed_test.zig:46  test "contract seed: an inserted kernel cannot
/// change another named fixture's seed"`.
#[test]
fn an_inserted_kernel_cannot_change_another_named_fixtures_seed() {
    gates::QUIET.store(true, Ordering::Relaxed);
    let target = Rc::new(Cell::new(0u64));
    let inserted = Rc::new(Cell::new(0u64));
    let mut tally = Tally::default();
    gates::run_all(
        &mut [Probe::kernel(Rc::clone(&target), "unchanged fixture")],
        0x6b63,
        &mut tally,
    )
    .unwrap();
    let before = target.get();
    gates::run_all(
        &mut [
            Probe::kernel(Rc::clone(&inserted), "new fixture"),
            Probe::kernel(Rc::clone(&target), "unchanged fixture"),
        ],
        0x6b63,
        &mut tally,
    )
    .unwrap();
    gates::QUIET.store(false, Ordering::Relaxed);
    assert_eq!(before, target.get());
    assert_ne!(inserted.get(), target.get());
}
