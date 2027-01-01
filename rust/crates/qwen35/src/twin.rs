//! Host shape bookkeeping for core's scalar twin: 1- and 2-row projections
//! reuse the twin only for shapes whose bits matched the tiles on this chip.
//!
//! Port of `zig/src/families/qwen3_5/twin.zig` (137 lines): `Twins`' shape
//! table (`:11`), `add` (`:21`), `call` (`:30`), `deinit` (`:36`), `load`'s
//! dedup/admission walk (`:46`) and `inventory` (`:65`, `put` `:91`).
//!
//! Labelled adaptations: the device `simd_qmm::Call` values are opaque `C`
//! handles in [`Twins`] (upstream builds them in `add` with `simd.call`; here
//! `add` stores the caller's one- and two-row handles and `load` asks a `make`
//! closure for them only after a shape passed its exactness check). The
//! on-chip probe `exact` (`:97`), `matrix` (`:41`) and `outputBuffers` (`:80`)
//! need Metal buffers, pipelines and a command buffer, so they stay unported
//! device gaps and `load` takes `has_projection`/`exact`/`make` callbacks.
//! `inventory` returns the `(outputs, inputs)` shapes of the same projection
//! list in the same order instead of borrowed `wts.Linear` values.

/// Most projection shapes whose twin equality is remembered (`twin.zig:8`).
pub const MAX_SHAPES: usize = 8;

/// Most distinct shapes `load` checks before it stops scanning (`twin.zig:49`
/// `var seen: [16][2]usize`).
pub const MAX_SEEN: usize = 16;

/// Rows the scalar twin serves, one or two (`simd_qmm.zig:35
/// max_scalar_rows`).
pub const MAX_SCALAR_ROWS: usize = tensorfold_core::simd_qmm::MAX_SCALAR_ROWS;

const _: () = assert!(MAX_SCALAR_ROWS == 2);

/// Why the twin table refused an insertion (upstream `error.TooManyTwinShapes`,
/// `twin.zig:22`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    TooManyTwinShapes,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("TooManyTwinShapes")
    }
}

impl std::error::Error for Error {}

/// One remembered projection shape with its one- and two-row twin calls
/// (upstream `Shape`, `twin.zig:9`).
#[derive(Clone, Debug)]
pub struct Shape<C> {
    pub n: usize,
    pub k: usize,
    pub calls: [C; MAX_SCALAR_ROWS],
}

/// The per-shape twin table (upstream `Twins`, `twin.zig:11`; the pipelines are
/// device-bound and excluded).
pub struct Twins<C> {
    shapes: [Option<Shape<C>>; MAX_SHAPES],
    len: usize,
}

impl<C> Default for Twins<C> {
    fn default() -> Twins<C> {
        Twins {
            shapes: std::array::from_fn(|_| None),
            len: 0,
        }
    }
}

impl<C> Twins<C> {
    #[must_use]
    pub fn new() -> Twins<C> {
        Twins::default()
    }

    /// Shapes remembered so far (upstream `len`).
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Remember a shape's one- and two-row twin calls (`twin.zig:21 add`);
    /// refuses past [`MAX_SHAPES`].
    ///
    /// # Errors
    /// [`Error::TooManyTwinShapes`] when eight shapes are already kept.
    pub fn add(&mut self, n: usize, k: usize, one: C, two: C) -> Result<(), Error> {
        if self.len == MAX_SHAPES {
            return Err(Error::TooManyTwinShapes);
        }
        self.shapes[self.len] = Some(Shape {
            n,
            k,
            calls: [one, two],
        });
        self.len += 1;
        Ok(())
    }

    /// The twin's call for `rows` rows of an `n x k` projection, or `None` where
    /// the tiles keep it (`twin.zig:30 call`).
    #[must_use]
    pub fn call(&self, n: usize, k: usize, rows: usize) -> Option<&C> {
        if rows == 0 || rows > MAX_SCALAR_ROWS {
            return None;
        }
        self.shapes
            .iter()
            .take(self.len)
            .flatten()
            .find(|s| s.n == n && s.k == k)
            .map(|s| &s.calls[rows - 1])
    }

    /// Drop the remembered shapes (upstream `deinit`, `twin.zig:36`, releases
    /// the pipelines; the handles here drop with `C`).
    pub fn deinit(&mut self) {
        self.shapes = std::array::from_fn(|_| None);
        self.len = 0;
    }
}

/// One projection's `(outputs, inputs)` shape (the `wts.Linear` fields
/// `inventory` reads at `twin.zig:53`).
pub type ProjectionShape = (usize, usize);

/// One block's gate/up/down and mixer projection shapes (`twin.zig:70-75`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockShapes {
    pub gate: ProjectionShape,
    pub up: ProjectionShape,
    pub down: ProjectionShape,
    pub mixer: MixerShapes,
}

/// A block's mixer projections (`weights.zig`'s `.delta` / `.attention`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MixerShapes {
    Delta {
        qkv: ProjectionShape,
        z: ProjectionShape,
        a: ProjectionShape,
        b: ProjectionShape,
        out: ProjectionShape,
    },
    Attention {
        q: ProjectionShape,
        k: ProjectionShape,
        v: ProjectionShape,
        out: ProjectionShape,
    },
}

/// The projection shapes in `inventory`'s order: the head first, then each
/// block's gate, up, down and mixer (`twin.zig:65-78`, `put` `:91`).
#[must_use]
pub fn inventory_order(head: ProjectionShape, blocks: &[BlockShapes]) -> Vec<ProjectionShape> {
    let mut all = Vec::with_capacity(1 + 8 * blocks.len());
    all.push(head);
    for b in blocks {
        all.push(b.gate);
        all.push(b.up);
        all.push(b.down);
        match b.mixer {
            MixerShapes::Delta { qkv, z, a, b, out } => {
                all.push(qkv);
                all.push(z);
                all.push(a);
                all.push(b);
                all.push(out);
            }
            MixerShapes::Attention { q, k, v, out } => {
                all.push(q);
                all.push(k);
                all.push(v);
                all.push(out);
            }
        }
    }
    all
}

/// The loaded weights' projection shapes in `inventory`'s order (`twin.zig:65
/// inventory`): `w.head()` first, then each block's gate/up/down and mixer.
#[must_use]
pub fn inventory(w: &crate::weights::Weights) -> Vec<ProjectionShape> {
    use crate::weights::{Linear, Mixer};
    let shape = |l: &Linear| (l.outputs, l.inputs);
    let blocks: Vec<BlockShapes> = w
        .blocks
        .iter()
        .map(|b| BlockShapes {
            gate: shape(&b.gate),
            up: shape(&b.up),
            down: shape(&b.down),
            mixer: match &b.mixer {
                Mixer::Delta(d) => MixerShapes::Delta {
                    qkv: shape(&d.qkv),
                    z: shape(&d.z),
                    a: shape(&d.a),
                    b: shape(&d.b),
                    out: shape(&d.out),
                },
                Mixer::Attention(a) => MixerShapes::Attention {
                    q: shape(&a.q),
                    k: shape(&a.k),
                    v: shape(&a.v),
                    out: shape(&a.out),
                },
            },
        })
        .collect();
    let head = w.head();
    inventory_order(shape(&head), &blocks)
}

/// Why the admission walk refused (`error.TooManyTwinShapes` or a callback's
/// own refusal).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LoadError<E> {
    TooManyTwinShapes,
    Check(E),
}

impl<E: std::fmt::Display> std::fmt::Display for LoadError<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LoadError::TooManyTwinShapes => f.write_str("TooManyTwinShapes"),
            LoadError::Check(e) => e.fmt(f),
        }
    }
}

impl<E: std::fmt::Debug + std::fmt::Display> std::error::Error for LoadError<E> {}

/// The host admission walk of `load` (`twin.zig:46-63`): each distinct shape
/// in `shapes` is looked at once, at most [`MAX_SEEN`] distinct shapes, then
/// the scan stops; a shape without a projection kernel is skipped; a shape is
/// added (while fewer than [`MAX_SHAPES`] are kept) only when its `exact`
/// check answers true.
///
/// # Errors
/// [`LoadError::Check`] from `exact`/`make` or [`LoadError::TooManyTwinShapes`]
/// from `Twins::add`.
pub fn load<C, Has, Exact, Make, E>(
    twins: &mut Twins<C>,
    shapes: &[ProjectionShape],
    mut has_projection: Has,
    mut exact: Exact,
    mut make: Make,
) -> Result<(), LoadError<E>>
where
    Has: FnMut(usize, usize) -> bool,
    Exact: FnMut(usize, usize) -> Result<bool, E>,
    Make: FnMut(usize, usize) -> Result<(C, C), E>,
{
    let mut seen: Vec<ProjectionShape> = Vec::with_capacity(MAX_SEEN);
    for &(outputs, inputs) in shapes {
        if seen.iter().any(|&(n, k)| n == outputs && k == inputs) {
            continue;
        }
        if seen.len() == MAX_SEEN {
            break;
        }
        seen.push((outputs, inputs));
        if !has_projection(outputs, inputs) {
            continue;
        }
        let ok = exact(outputs, inputs).map_err(LoadError::Check)?;
        if ok && twins.len() < MAX_SHAPES {
            let (one, two) = make(outputs, inputs).map_err(LoadError::Check)?;
            twins
                .add(outputs, inputs, one, two)
                .map_err(|_| LoadError::TooManyTwinShapes)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: the shape table remembers eight shapes, serves rows 1 and 2
    /// with their calls, refuses rows past the twin's two, and clears on
    /// deinit (`twin.zig:8-39`).
    #[test]
    fn shape_table_serves_rows_one_and_two_and_caps_at_eight() {
        let mut t = Twins::new();
        assert!(t.is_empty());
        assert_eq!(t.call(64, 512, 1), None);
        for i in 0..MAX_SHAPES {
            let n = 64 + i * 8;
            t.add(n, 512, format!("one-{n}"), format!("two-{n}"))
                .unwrap();
        }
        assert_eq!(t.len(), MAX_SHAPES);
        assert_eq!(
            t.add(999, 512, "one".to_string(), "two".to_string()),
            Err(Error::TooManyTwinShapes)
        );
        for i in 0..MAX_SHAPES {
            let n = 64 + i * 8;
            assert_eq!(
                t.call(n, 512, 1).map(String::as_str),
                Some(format!("one-{n}").as_str())
            );
            assert_eq!(
                t.call(n, 512, 2).map(String::as_str),
                Some(format!("two-{n}").as_str())
            );
            assert_eq!(t.call(n, 512, 0), None);
            assert_eq!(t.call(n, 512, 3), None);
            assert_eq!(t.call(n, 511, 1), None);
        }
        t.deinit();
        assert!(t.is_empty());
        assert_eq!(t.call(64, 512, 1), None);
    }

    /// Port-added: inventory order is the head, then each block's gate, up,
    /// down, then the mixer's five delta or four attention projections
    /// (`twin.zig:65-78`).
    #[test]
    fn inventory_orders_head_gate_up_down_and_mixer_projections() {
        let attention = BlockShapes {
            gate: (10, 1),
            up: (11, 1),
            down: (12, 1),
            mixer: MixerShapes::Attention {
                q: (13, 1),
                k: (14, 1),
                v: (15, 1),
                out: (16, 1),
            },
        };
        let delta = BlockShapes {
            gate: (20, 2),
            up: (21, 2),
            down: (22, 2),
            mixer: MixerShapes::Delta {
                qkv: (23, 2),
                z: (24, 2),
                a: (25, 2),
                b: (26, 2),
                out: (27, 2),
            },
        };
        let got = inventory_order((99, 9), &[attention, delta]);
        assert_eq!(
            got,
            vec![
                (99, 9),
                (10, 1),
                (11, 1),
                (12, 1),
                (13, 1),
                (14, 1),
                (15, 1),
                (16, 1),
                (20, 2),
                (21, 2),
                (22, 2),
                (23, 2),
                (24, 2),
                (25, 2),
                (26, 2),
                (27, 2),
            ]
        );
        assert_eq!(inventory_order((1, 1), &[]), vec![(1, 1)]);
    }

    /// Port-added: `load` checks each distinct shape once, skips missing
    /// projection kernels, adds only shapes whose exactness check passed, and
    /// stops scanning after sixteen distinct shapes (`twin.zig:46-63`).
    #[test]
    fn load_dedups_checks_once_and_stops_after_sixteen_seen_shapes() {
        let mut t: Twins<i32> = Twins::new();
        let shapes = vec![
            (8, 512),
            (8, 512), // duplicate: neither checked nor counted
            (16, 512),
            (24, 512), // no projection kernel: skipped after counting as seen
            (32, 512),
            (40, 512), // exactness differs: logged as tiles and not added
        ];
        let mut checked: Vec<(usize, usize)> = Vec::new();
        let mut made: Vec<(usize, usize)> = Vec::new();
        load::<i32, _, _, _, ()>(
            &mut t,
            &shapes,
            |n, _| n != 24,
            |n, k| {
                checked.push((n, k));
                Ok(n != 40)
            },
            |n, k| {
                made.push((n, k));
                Ok((n as i32, -(n as i32)))
            },
        )
        .unwrap();
        assert_eq!(checked, vec![(8, 512), (16, 512), (32, 512), (40, 512)]);
        assert_eq!(made, vec![(8, 512), (16, 512), (32, 512)]);
        assert_eq!(t.len(), 3);
        assert_eq!(t.call(8, 512, 1), Some(&8));
        assert_eq!(t.call(8, 512, 2), Some(&-8));
        assert_eq!(t.call(40, 512, 1), None);
        assert_eq!(t.call(24, 512, 1), None);

        // seventeen distinct shapes: the seventeenth is past the seen cap, so
        // it is never tested nor made; only the first eight passing shapes are
        // kept.
        struct Step {
            has: usize,
            exact: usize,
            make: usize,
        }
        let mut calls = Step {
            has: 0,
            exact: 0,
            make: 0,
        };
        let shapes: Vec<(usize, usize)> = (0..17).map(|i| (64 + i * 8, 512)).collect();
        let mut t: Twins<usize> = Twins::new();
        load::<usize, _, _, _, ()>(
            &mut t,
            &shapes,
            |_, _| {
                calls.has += 1;
                true
            },
            |_, _| {
                calls.exact += 1;
                Ok(true)
            },
            |n, _| {
                calls.make += 1;
                Ok((n, n))
            },
        )
        .unwrap();
        assert_eq!((calls.has, calls.exact, calls.make), (16, 16, 8));
        assert_eq!(t.len(), MAX_SHAPES);
        assert_eq!(t.call(64, 512, 1), Some(&64));
        assert_eq!(t.call(120, 512, 1), Some(&120));
        assert_eq!(t.call(128, 512, 1), None);
        assert_eq!(t.call(192, 512, 1), None);
    }

    /// Port-added: a refusal from the exactness check or call construction
    /// propagates out of `load` (`try exact` / `try add`, `twin.zig:58-60`).
    #[test]
    fn load_propagates_check_and_make_errors() {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        enum Refusal {
            Check,
        }
        impl std::fmt::Display for Refusal {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("Check")
            }
        }
        let mut t: Twins<u8> = Twins::new();
        let err = load::<u8, _, _, _, Refusal>(
            &mut t,
            &[(8, 512)],
            |_, _| true,
            |_, _| Err(Refusal::Check),
            |_, _| Ok((0, 1)),
        )
        .unwrap_err();
        assert_eq!(err, LoadError::Check(Refusal::Check));
        let err = load::<u8, _, _, _, Refusal>(
            &mut t,
            &[(8, 512)],
            |_, _| true,
            |_, _| Ok(true),
            |_, _| Err(Refusal::Check),
        )
        .unwrap_err();
        assert_eq!(err, LoadError::Check(Refusal::Check));
        assert!(t.is_empty());
        assert_eq!(
            LoadError::<Refusal>::TooManyTwinShapes.to_string(),
            "TooManyTwinShapes"
        );
    }
}
