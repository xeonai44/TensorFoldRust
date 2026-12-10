//! One bounded GPU schedule for both backends; no expert bytes or picks return
//! to the host during inference.
//!
//! Port of `families/qwen4/exlr8_runtime.zig` (104 lines), the shape and
//! scratch table. The backend buffers and the schedule are the device half.

use crate::arena::{Backend, Kind, Tensor};
use crate::exlr8_pack::{HIDDEN as H, INTERMEDIATE as I, TOP as T, WINDOW as W};
use tensorfold_core::exlr8_job::{Combine, Job, Rotate};

/// The slots a window's picks fill.
pub const N: usize = W * T;

/// The most rows one forward takes (exlr8_runtime.zig:65).
pub const MAX_ROWS: usize = 128;

/// The layers a source holds (exlr8_runtime.zig:27-29).
pub const LAYERS: usize = 40;

/// The scratch buffers' byte sizes, in the runtime's order
/// (exlr8_runtime.zig:12).
pub const SIZES: [usize; 10] = [
    W * H * 4,
    N * I * 4,
    N * I * 4,
    N * H * 4,
    N * 8 * std::mem::size_of::<Job>(),
    N * 16 * std::mem::size_of::<Job>(),
    N * 8,
    N * 4,
    N * 4,
    N * 4,
];

/// The runtime's one extra backend operation beside [`Backend`]: uploading
/// ready bytes (upstream `B.upload`).
pub trait Upload: Backend {
    /// A buffer holding `bytes`.
    fn upload(&mut self, bytes: &[u8]) -> Self::Buffer;
}

/// One layer's uploaded EXLR8 operands (exlr8_runtime.zig:17 Layer).
#[derive(Clone)]
pub struct Layer<Buf> {
    pub weights: Buf,
    pub halves: Buf,
    pub signs: Buf,
    pub bases: Buf,
    pub descriptors: Buf,
    /// Where the layer's input signs start.
    pub sign: u32,
}

/// Which expert projection a kernel runs: the fused gate/up pair, or the raw
/// down (upstream's two booleans, which always agree).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Projection {
    GateUp,
    Down,
}

/// A projection's dispatch geometry (rows, contracted inputs, written
/// outputs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Project {
    pub rows: usize,
    pub k: usize,
    pub n: usize,
}

/// The GPU kernels the runtime encodes, one set a backend
/// (exlr8_runtime.zig's `K`).
pub trait Kernels<B: Backend> {
    /// The kernels compiled for the backend.
    ///
    /// # Errors
    /// The backend's or the compile's refusal.
    fn init(g: &mut B) -> Result<Self, B::Error>
    where
        Self: Sized;
    /// The kernels released.
    fn deinit(self);
    /// The router's picks and weights for `rows` rows.
    ///
    /// # Errors
    /// The backend's refusal.
    fn route(
        &mut self,
        g: &mut B,
        logits: &Tensor<B::Buffer>,
        ids: &Tensor<B::Buffer>,
        w: &Tensor<B::Buffer>,
        rows: usize,
    ) -> Result<(), B::Error>;
    /// The indirect jobs of `slots` slots off the layer's descriptors.
    ///
    /// # Errors
    /// The backend's refusal.
    #[allow(clippy::too_many_arguments)]
    fn jobs(
        &mut self,
        g: &mut B,
        l: &Layer<B::Buffer>,
        scratch: &[B::Buffer],
        ids: &Tensor<B::Buffer>,
        slots: usize,
    ) -> Result<(), B::Error>;
    /// The signs and scales rotated into `r`, `rows` rows of the input, the
    /// layer's shared or own rotation.
    ///
    /// # Errors
    /// The backend's refusal.
    #[allow(clippy::too_many_arguments)]
    fn rotate(
        &mut self,
        g: &mut B,
        x: &Tensor<B::Buffer>,
        l: &Layer<B::Buffer>,
        r: &Tensor<B::Buffer>,
        p: Rotate,
        threads: u32,
        count: u32,
        extra: Option<&B::Buffer>,
    ) -> Result<(), B::Error>;
    /// The projection into `y` at its geometry.
    ///
    /// # Errors
    /// The backend's refusal.
    #[allow(clippy::too_many_arguments)]
    fn project(
        &mut self,
        g: &mut B,
        l: &Layer<B::Buffer>,
        scratch: &[B::Buffer],
        x: &Tensor<B::Buffer>,
        y: &Tensor<B::Buffer>,
        projection: Projection,
        p: Project,
    ) -> Result<(), B::Error>;
    /// The gated activation `out = silu(gate) * up` (exlr8_runtime.zig:84,
    /// upstream's `g.swiglu`; the one GPU op the schedule takes from the
    /// graphics context rather than `K`).
    ///
    /// # Errors
    /// The backend's refusal.
    fn swiglu(
        &mut self,
        g: &mut B,
        gate: &Tensor<B::Buffer>,
        up: &Tensor<B::Buffer>,
        out: &Tensor<B::Buffer>,
    ) -> Result<(), B::Error>;
    /// The experts' outputs combined into `z`.
    ///
    /// # Errors
    /// The backend's refusal.
    fn combine(
        &mut self,
        g: &mut B,
        l: &Layer<B::Buffer>,
        scratch: &[B::Buffer],
        z: &Tensor<B::Buffer>,
        p: Combine,
    ) -> Result<(), B::Error>;
    /// The shared and routed mixture written to `out` for `rows` rows.
    ///
    /// # Errors
    /// The backend's refusal.
    #[allow(clippy::too_many_arguments)]
    fn mix(
        &mut self,
        g: &mut B,
        experts: &Tensor<B::Buffer>,
        w: &Tensor<B::Buffer>,
        residual: &Tensor<B::Buffer>,
        gate: &Tensor<B::Buffer>,
        out: &Tensor<B::Buffer>,
        rows: usize,
    ) -> Result<(), B::Error>;
}

/// Why a tensor view has the wrong extent (upstream's `Qwen4RouterShape`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen4RouterShape;

impl std::fmt::Display for Qwen4RouterShape {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Qwen4RouterShape")
    }
}

impl std::error::Error for Qwen4RouterShape {}

/// The tensor re-viewed at `rows` by `width`, its byte extent unchanged
/// (exlr8_runtime.zig:71 flat).
///
/// # Errors
/// [`Qwen4RouterShape`] when the two extents differ.
pub fn flat<Buf: Clone>(
    t: Tensor<Buf>,
    rows: usize,
    width: usize,
) -> Result<Tensor<Buf>, Qwen4RouterShape> {
    if t.rows * t.width != rows * width {
        return Err(Qwen4RouterShape);
    }
    Ok(Tensor { rows, width, ..t })
}

/// The EXLR8 runtime: one backend, its kernels, the layers' uploaded
/// operands and the scratch buffers (exlr8_runtime.zig:21 Experts).
pub struct Experts<B: Backend, K: Kernels<B>> {
    pub b: B,
    pub k: K,
    pub layers: Vec<Layer<B::Buffer>>,
    /// The opened scratch buffers in the table's order; its length is
    /// upstream's `made` (the load's partial count the Zig array needs and a
    /// `Vec` carries).
    pub scratch: Vec<B::Buffer>,
}

impl<B: Backend, K: Kernels<B>> Experts<B, K> {
    /// A scratch tensor at `index`.
    ///
    /// # Panics
    /// When the buffer was not opened.
    pub fn tensor(
        &self,
        index: usize,
        offset: usize,
        rows: usize,
        width: usize,
        kind: Kind,
    ) -> Tensor<B::Buffer> {
        Tensor {
            buffer: self.scratch[index].clone(),
            offset,
            rows,
            width,
            kind,
            allocation_bytes: rows * width * kind.bytes(),
        }
    }

    /// The layers' and scratch buffers released, then the kernels
    /// (exlr8_runtime.zig:48 deinit).
    pub fn deinit(mut self) {
        for l in std::mem::take(&mut self.layers) {
            for buffer in [l.weights, l.halves, l.signs, l.bases, l.descriptors] {
                self.b.release(buffer);
            }
        }
        for buffer in std::mem::take(&mut self.scratch) {
            self.b.release(buffer);
        }
        self.k.deinit();
    }

    /// One layer's bounded schedule over `x`'s rows in windows of [`W`]
    /// (exlr8_runtime.zig:64 forward).
    ///
    /// # Errors
    /// [`ForwardError::Shape`] for a layer past the loaded ones or a row count
    /// outside `1..=128`; an arena slice's refusal; or the kernels' or the
    /// backend's.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &mut self,
        layer: usize,
        x: &Tensor<B::Buffer>,
        logits: &Tensor<B::Buffer>,
        shared_gate: &Tensor<B::Buffer>,
        shared: &Tensor<B::Buffer>,
        picks: &Tensor<B::Buffer>,
        weights: &Tensor<B::Buffer>,
        acts: &Tensor<B::Buffer>,
        expert_out: &Tensor<B::Buffer>,
        y: &Tensor<B::Buffer>,
    ) -> Result<(), ForwardError<B::Error>> {
        if layer >= self.layers.len() || x.rows == 0 || x.rows > MAX_ROWS {
            return Err(ForwardError::Shape(Qwen4RouterShape));
        }
        // upstream copies the layer's buffer handles out of the list
        let l = self.layers[layer].clone();
        let mut start = 0;
        while start < x.rows {
            let rows = W.min(x.rows - start);
            let slots = rows * T;
            let input = x.sub_rows(start, rows)?;
            let ids = picks.sub_rows(start, rows)?;
            let w = weights.sub_rows(start, rows)?;
            let gate = shared_gate.sub_rows(start, rows)?;
            let residual = shared.sub_rows(start, rows)?;
            let out = y.sub_rows(start, rows)?;
            let act = acts.sub_rows(start, rows)?;
            let experts = expert_out.sub_rows(start, rows)?;
            let window_logits = logits.sub_rows(start, rows)?;
            // exlr8_runtime.zig:79
            self.k
                .route(&mut self.b, &window_logits, &ids, &w, rows)
                .map_err(ForwardError::Backend)?;
            // exlr8_runtime.zig:80
            self.k
                .jobs(&mut self.b, &l, &self.scratch, &ids, slots)
                .map_err(ForwardError::Backend)?;
            // exlr8_runtime.zig:81
            let rotated = self.tensor(0, 0, rows, H, Kind::F32);
            self.k
                .rotate(
                    &mut self.b,
                    &input,
                    &l,
                    &rotated,
                    Rotate {
                        rows: rows as u32,
                        x_stride: H as u32,
                        r_stride: H as u32,
                        sign: l.sign,
                        ..Rotate::default()
                    },
                    16,
                    1,
                    None,
                )
                .map_err(ForwardError::Backend)?;
            // exlr8_runtime.zig:83
            let projected = self.tensor(0, 0, rows, H, Kind::F32);
            let gate_up = self.tensor(1, 0, slots, I, Kind::Bf16);
            self.k
                .project(
                    &mut self.b,
                    &l,
                    &self.scratch,
                    &projected,
                    &gate_up,
                    Projection::GateUp,
                    Project {
                        rows: slots * 8,
                        k: H,
                        n: I,
                    },
                )
                .map_err(ForwardError::Backend)?;
            // exlr8_runtime.zig:84
            let gu_gate = self.tensor(1, 0, slots, I, Kind::Bf16);
            let gu_up = self.tensor(1, slots * I * 2, slots, I, Kind::Bf16);
            let act_flat = flat(act.clone(), slots, I)?;
            self.k
                .swiglu(&mut self.b, &gu_gate, &gu_up, &act_flat)
                .map_err(ForwardError::Backend)?;
            // exlr8_runtime.zig:85
            let rotated = self.tensor(2, 0, rows, T * I, Kind::F32);
            self.k
                .rotate(
                    &mut self.b,
                    &act,
                    &l,
                    &rotated,
                    Rotate {
                        rows: rows as u32,
                        x_stride: (T * I) as u32,
                        r_stride: (T * I) as u32,
                        slot_cols: I as u32,
                        scales: 1,
                        row_slots: T as u32,
                        ..Rotate::default()
                    },
                    4,
                    T as u32,
                    Some(&self.scratch[7]),
                )
                .map_err(ForwardError::Backend)?;
            // exlr8_runtime.zig:86
            let down_in = self.tensor(2, 0, slots, I, Kind::F32);
            let down_out = self.tensor(3, 0, slots, H, Kind::F32);
            self.k
                .project(
                    &mut self.b,
                    &l,
                    &self.scratch,
                    &down_in,
                    &down_out,
                    Projection::Down,
                    Project {
                        rows: slots * 16,
                        k: I,
                        n: H,
                    },
                )
                .map_err(ForwardError::Backend)?;
            // exlr8_runtime.zig:87
            let combined = flat(experts.clone(), slots, H)?;
            self.k
                .combine(
                    &mut self.b,
                    &l,
                    &self.scratch,
                    &combined,
                    Combine {
                        rows: slots as u32,
                        slots: 1,
                        z_stride: H as u32,
                        y_stride: H as u32,
                        z_slot: H as u32,
                        sign: l.sign + H as u32,
                        per_row: 1,
                        ..Combine::default()
                    },
                )
                .map_err(ForwardError::Backend)?;
            // exlr8_runtime.zig:88
            self.k
                .mix(&mut self.b, &experts, &w, &residual, &gate, &out, rows)
                .map_err(ForwardError::Backend)?;
            start += rows;
        }
        Ok(())
    }
}

/// Why a load fails: the backend's, a layer pack's, or the source's byte
/// budget.
#[derive(Debug, PartialEq, Eq)]
pub enum LoadError<E> {
    Backend(E),
    Pack(crate::exlr8_pack::Error),
    Budget,
}

impl<E: std::fmt::Display> std::fmt::Display for LoadError<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LoadError::Backend(e) => e.fmt(f),
            LoadError::Pack(e) => e.fmt(f),
            LoadError::Budget => f.write_str("Qwen4Exlr8Budget"),
        }
    }
}

impl<E: std::fmt::Debug + std::fmt::Display> std::error::Error for LoadError<E> {}

/// Why a forward fails: the backend's, an arena slice's, or the schedule's
/// shape gate.
#[derive(Debug, PartialEq, Eq)]
pub enum ForwardError<E> {
    Backend(E),
    Arena(crate::arena::ArenaError),
    Shape(Qwen4RouterShape),
}

impl<E: std::fmt::Display> std::fmt::Display for ForwardError<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ForwardError::Backend(e) => e.fmt(f),
            ForwardError::Arena(e) => e.fmt(f),
            ForwardError::Shape(e) => e.fmt(f),
        }
    }
}

impl<E: std::fmt::Debug + std::fmt::Display> std::error::Error for ForwardError<E> {}

impl<E> From<crate::arena::ArenaError> for ForwardError<E> {
    fn from(e: crate::arena::ArenaError) -> Self {
        ForwardError::Arena(e)
    }
}

impl<E> From<Qwen4RouterShape> for ForwardError<E> {
    fn from(e: Qwen4RouterShape) -> Self {
        ForwardError::Shape(e)
    }
}

impl<B: Backend + Upload, K: Kernels<B>> Experts<B, K> {
    /// The runtime loaded from a source: the kernels, the forty layers'
    /// operands and the scratch buffers, the whole within the source's byte
    /// budget (exlr8_runtime.zig:30 load).
    ///
    /// # Errors
    /// The backend's or the kernels' refusal, a layer pack's, or
    /// [`LoadError::Budget`] when the packed bytes exceed the source's count.
    pub fn load(
        mut b: B,
        s: &crate::exlr8_experts::Source,
    ) -> Result<Experts<B, K>, LoadError<B::Error>> {
        let k = K::init(&mut b).map_err(LoadError::Backend)?;
        let mut layers = Vec::with_capacity(LAYERS);
        let mut scratch = Vec::with_capacity(SIZES.len());
        match upload_layers(&mut b, s, &mut layers, &mut scratch) {
            Ok(()) => Ok(Experts {
                b,
                k,
                layers,
                scratch,
            }),
            // upstream's errdefer out.deinit(): every completed buffer is
            // released and the kernels torn down (exlr8_runtime.zig:26)
            Err(e) => {
                for l in layers {
                    for buffer in [l.weights, l.halves, l.signs, l.bases, l.descriptors] {
                        b.release(buffer);
                    }
                }
                for buffer in scratch {
                    b.release(buffer);
                }
                k.deinit();
                Err(e)
            }
        }
    }
}

/// The forty layers' operands and the scratch table uploaded, the source's
/// byte budget checked (exlr8_runtime.zig:29-45, the load's fallible middle).
fn upload_layers<B: Backend + Upload>(
    b: &mut B,
    s: &crate::exlr8_experts::Source,
    layers: &mut Vec<Layer<B::Buffer>>,
    scratch: &mut Vec<B::Buffer>,
) -> Result<(), LoadError<B::Error>> {
    let mut uploaded: usize = 0;
    for l in 0..LAYERS {
        let p = crate::exlr8_pack::Layer::init(s, l).map_err(LoadError::Pack)?;
        let weights = b.upload(&p.pack.bytes);
        let halves = b.upload(
            &p.pack
                .halves
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect::<Vec<u8>>(),
        );
        let signs = b.upload(&p.pack.signs.iter().map(|v| *v as u8).collect::<Vec<u8>>());
        let bases = b.upload(
            &p.pack
                .bases
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect::<Vec<u8>>(),
        );
        let descriptors = b.upload(
            &p.descriptors
                .iter()
                .flat_map(|d| d.as_bytes())
                .collect::<Vec<u8>>(),
        );
        layers.push(Layer {
            weights,
            halves,
            signs,
            bases,
            descriptors,
            sign: p.signs,
        });
        uploaded += p.bytes();
    }
    uploaded = uploaded
        .checked_add(open_scratch(b, scratch))
        .expect("the scratch table fits a usize");
    if uploaded > s.bytes {
        return Err(LoadError::Budget);
    }
    Ok(())
}

/// The scratch buffers opened (the ninth the all-ones vector), their total
/// bytes (exlr8_runtime.zig:96 openScratch).
///
/// # Panics
/// When the constant table's sum passes a `usize` (it cannot: it is under two
/// megabytes).
pub fn open_scratch<B: Backend + Upload>(b: &mut B, buffers: &mut Vec<B::Buffer>) -> usize {
    let ones = [1f32; N];
    let raw: Vec<u8> = ones.iter().flat_map(|v| v.to_ne_bytes()).collect();
    buffers.reserve(SIZES.len());
    let mut bytes: usize = 0;
    for (j, n) in SIZES.iter().enumerate() {
        buffers.push(if j == 9 {
            b.upload(&raw)
        } else {
            b.allocate(*n)
        });
        bytes = bytes
            .checked_add(*n)
            .expect("the scratch table fits a usize");
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The model's shape is the pack's, and the scratch table is its ten
    /// buffers (exlr8_runtime.zig:5-12).
    #[test]
    fn the_scratch_table_follows_the_shape() {
        assert_eq!((H, I, T, W, N), (2048, 512, 8, 16, 128));
        assert_eq!(
            SIZES,
            [
                16 * 2048 * 4,
                128 * 512 * 4,
                128 * 512 * 4,
                128 * 2048 * 4,
                128 * 8 * 48,
                128 * 16 * 48,
                128 * 8,
                128 * 4,
                128 * 4,
                128 * 4
            ]
        );
        // the job records are the ported ABI size
        assert_eq!(std::mem::size_of::<tensorfold_core::exlr8_job::Job>(), 48);
    }

    /// A backend over counted byte vectors: the upload records its bytes.
    struct Fake {
        made: usize,
        uploaded: Vec<Vec<u8>>,
        releases: std::rc::Rc<std::cell::Cell<usize>>,
    }

    impl Backend for Fake {
        type Buffer = Vec<u8>;
        type Error = std::io::Error;
        fn allocation_bytes(n: usize) -> u64 {
            n as u64
        }
        fn allocate(&mut self, bytes: usize) -> Self::Buffer {
            self.made += 1;
            vec![0; bytes]
        }
        fn drain(&mut self) -> Result<(), Self::Error> {
            Ok(())
        }
        fn release(&mut self, buffer: Self::Buffer) {
            self.releases.set(self.releases.get() + 1);
            drop(buffer);
        }
    }

    impl Upload for Fake {
        fn upload(&mut self, bytes: &[u8]) -> Self::Buffer {
            self.uploaded.push(bytes.to_vec());
            self.made += 1;
            bytes.to_vec()
        }
    }

    /// One kernel call as the walk saw it.
    #[derive(Clone, Debug, PartialEq, Eq)]
    enum Event {
        Route {
            rows: usize,
            logits: (usize, usize),
            ids: (usize, usize),
            w: (usize, usize),
        },
        Jobs {
            slots: usize,
            ids: (usize, usize),
        },
        Rotate {
            p: Rotate,
            threads: u32,
            count: u32,
            extra: bool,
            x: (usize, usize),
            r: (usize, usize),
        },
        Project {
            projection: Projection,
            p: Project,
            x: (usize, usize),
            y: (usize, usize),
        },
        Swiglu {
            gate: (usize, usize, usize),
            up: (usize, usize, usize),
            out: (usize, usize),
        },
        Combine {
            p: Combine,
            z: (usize, usize),
        },
        Mix {
            rows: usize,
        },
    }

    /// The kernels over [`Fake`]: every call recorded, the `fail_at`th
    /// (zero-based) refused with a planted backend error.
    #[derive(Default)]
    struct FakeKernels {
        events: std::rc::Rc<std::cell::RefCell<Vec<Event>>>,
        fail_at: Option<usize>,
        calls: std::cell::Cell<usize>,
    }

    impl FakeKernels {
        fn step(&self) -> Result<(), std::io::Error> {
            let n = self.calls.get();
            self.calls.set(n + 1);
            if self.fail_at == Some(n) {
                return Err(std::io::Error::other("planted kernel failure"));
            }
            Ok(())
        }

        fn record(&self, event: Event) {
            self.events.borrow_mut().push(event);
        }
    }

    impl Kernels<Fake> for FakeKernels {
        fn init(_: &mut Fake) -> Result<Self, std::io::Error> {
            Ok(FakeKernels::default())
        }
        fn deinit(self) {}
        fn route(
            &mut self,
            _: &mut Fake,
            logits: &Tensor<Vec<u8>>,
            ids: &Tensor<Vec<u8>>,
            w: &Tensor<Vec<u8>>,
            rows: usize,
        ) -> Result<(), std::io::Error> {
            self.step()?;
            self.record(Event::Route {
                rows,
                logits: (logits.rows, logits.width),
                ids: (ids.rows, ids.width),
                w: (w.rows, w.width),
            });
            Ok(())
        }
        fn jobs(
            &mut self,
            _: &mut Fake,
            _: &Layer<Vec<u8>>,
            _: &[Vec<u8>],
            ids: &Tensor<Vec<u8>>,
            slots: usize,
        ) -> Result<(), std::io::Error> {
            self.step()?;
            self.record(Event::Jobs {
                slots,
                ids: (ids.rows, ids.width),
            });
            Ok(())
        }
        fn rotate(
            &mut self,
            _: &mut Fake,
            x: &Tensor<Vec<u8>>,
            _: &Layer<Vec<u8>>,
            r: &Tensor<Vec<u8>>,
            p: Rotate,
            threads: u32,
            count: u32,
            extra: Option<&Vec<u8>>,
        ) -> Result<(), std::io::Error> {
            self.step()?;
            self.record(Event::Rotate {
                p,
                threads,
                count,
                extra: extra.is_some(),
                x: (x.rows, x.width),
                r: (r.rows, r.width),
            });
            Ok(())
        }
        fn project(
            &mut self,
            _: &mut Fake,
            _: &Layer<Vec<u8>>,
            _: &[Vec<u8>],
            x: &Tensor<Vec<u8>>,
            y: &Tensor<Vec<u8>>,
            projection: Projection,
            p: Project,
        ) -> Result<(), std::io::Error> {
            self.step()?;
            self.record(Event::Project {
                projection,
                p,
                x: (x.rows, x.width),
                y: (y.rows, y.width),
            });
            Ok(())
        }
        fn swiglu(
            &mut self,
            _: &mut Fake,
            gate: &Tensor<Vec<u8>>,
            up: &Tensor<Vec<u8>>,
            out: &Tensor<Vec<u8>>,
        ) -> Result<(), std::io::Error> {
            self.step()?;
            self.record(Event::Swiglu {
                gate: (gate.rows, gate.width, gate.offset),
                up: (up.rows, up.width, up.offset),
                out: (out.rows, out.width),
            });
            Ok(())
        }
        fn combine(
            &mut self,
            _: &mut Fake,
            _: &Layer<Vec<u8>>,
            _: &[Vec<u8>],
            z: &Tensor<Vec<u8>>,
            p: Combine,
        ) -> Result<(), std::io::Error> {
            self.step()?;
            self.record(Event::Combine {
                p,
                z: (z.rows, z.width),
            });
            Ok(())
        }
        fn mix(
            &mut self,
            _: &mut Fake,
            _: &Tensor<Vec<u8>>,
            _: &Tensor<Vec<u8>>,
            _: &Tensor<Vec<u8>>,
            _: &Tensor<Vec<u8>>,
            _: &Tensor<Vec<u8>>,
            rows: usize,
        ) -> Result<(), std::io::Error> {
            self.step()?;
            self.record(Event::Mix { rows });
            Ok(())
        }
    }

    /// Every scratch buffer is made once, the all-ones vector is uploaded as
    /// the ninth, and the total is the table's sum
    /// (exlr8_runtime.zig:95).
    #[test]
    fn the_scratch_buffers_open_once_each() {
        let releases = std::rc::Rc::new(std::cell::Cell::new(0));
        let mut b = Fake {
            made: 0,
            uploaded: Vec::new(),
            releases,
        };
        let mut buffers = Vec::new();
        let bytes = open_scratch(&mut b, &mut buffers);
        assert_eq!(bytes, SIZES.iter().sum::<usize>());
        assert_eq!(buffers.len(), SIZES.len());
        assert_eq!(b.made, SIZES.len());
        // only the ninth is uploaded, the all-ones vector in native bytes
        assert_eq!(b.uploaded.len(), 1);
        assert_eq!(b.uploaded[0].len(), N * 4);
        assert_eq!(
            b.uploaded[0],
            [1f32; N]
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect::<Vec<u8>>()
        );
        // every buffer is the table's size, the ninth the ones'
        for (j, buffer) in buffers.iter().enumerate() {
            assert_eq!(buffer.len(), SIZES[j]);
        }
    }

    /// A runtime's scratch tensors view the opened buffers, and its teardown
    /// releases every layer word and opened buffer once
    /// (exlr8_runtime.zig:21-53).
    #[test]
    fn the_experts_view_scratch_and_release_it() {
        let releases = std::rc::Rc::new(std::cell::Cell::new(0));
        let mut b = Fake {
            made: 0,
            uploaded: Vec::new(),
            releases: releases.clone(),
        };
        let mut buffers = Vec::new();
        let _ = open_scratch(&mut b, &mut buffers);
        let layer = Layer {
            weights: vec![1],
            halves: vec![2],
            signs: vec![3],
            bases: vec![4],
            descriptors: vec![5],
            sign: 7,
        };
        let experts: Experts<Fake, FakeKernels> = Experts {
            b,
            k: FakeKernels::default(),
            layers: vec![layer],
            scratch: buffers,
        };
        let made = experts.scratch.len();
        let t = experts.tensor(0, 16, 4, 8, Kind::F32);
        assert_eq!((t.rows, t.width, t.offset), (4, 8, 16));
        assert_eq!(t.allocation_bytes, 4 * 8 * 4);
        experts.deinit();
        // five words of the one layer, and every opened scratch buffer
        assert_eq!(releases.get(), 5 + made);

        // a load packs forty layers, opens the scratch and checks the budget
        let releases = std::rc::Rc::new(std::cell::Cell::new(0));
        let runtime: Experts<Fake, FakeKernels> = Experts::load(
            Fake {
                made: 0,
                uploaded: Vec::new(),
                releases: releases.clone(),
            },
            &synthetic_source(1 << 30),
        )
        .unwrap();
        assert_eq!(runtime.layers.len(), 40);
        assert_eq!(runtime.scratch.len(), SIZES.len());
        runtime.deinit();
        // a budget the pack does not fit refuses, releasing every completed
        // buffer (upstream's errdefer, exlr8_runtime.zig:26)
        let releases = std::rc::Rc::new(std::cell::Cell::new(0));
        assert!(matches!(
            Experts::<Fake, FakeKernels>::load(
                Fake {
                    made: 0,
                    uploaded: Vec::new(),
                    releases: releases.clone(),
                },
                &synthetic_source(0),
            ),
            Err(LoadError::Budget)
        ));
        assert_eq!(releases.get(), 40 * 5 + SIZES.len());
    }

    /// A tensor of zeroed bytes at `rows` by `width`.
    fn tensor(rows: usize, width: usize, kind: Kind) -> Tensor<Vec<u8>> {
        Tensor {
            buffer: vec![0; rows * width * kind.bytes()],
            offset: 0,
            rows,
            width,
            kind,
            allocation_bytes: rows * width * kind.bytes(),
        }
    }

    /// One runtime over a single layer whose scratch is opened.
    fn walkable() -> (
        Experts<Fake, FakeKernels>,
        std::rc::Rc<std::cell::RefCell<Vec<Event>>>,
    ) {
        let events = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let mut b = Fake {
            made: 0,
            uploaded: Vec::new(),
            releases: std::rc::Rc::new(std::cell::Cell::new(0)),
        };
        let mut scratch = Vec::new();
        let _ = open_scratch(&mut b, &mut scratch);
        let layer = Layer {
            weights: vec![1],
            halves: vec![2],
            signs: vec![3],
            bases: vec![4],
            descriptors: vec![5],
            sign: 7,
        };
        let experts = Experts {
            b,
            k: FakeKernels {
                events: events.clone(),
                ..FakeKernels::default()
            },
            layers: vec![layer],
            scratch,
        };
        (experts, events)
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        e: &mut Experts<Fake, FakeKernels>,
        layer: usize,
        rows: usize,
        logits_rows: usize,
    ) -> Result<(), ForwardError<std::io::Error>> {
        e.forward(
            layer,
            &tensor(rows, H, Kind::Bf16),
            &tensor(logits_rows, 256, Kind::Bf16),
            &tensor(rows, 1, Kind::Bf16),
            &tensor(rows, H, Kind::Bf16),
            &tensor(rows, T, Kind::I32),
            &tensor(rows, T, Kind::Bf16),
            &tensor(rows, T * I, Kind::Bf16),
            &tensor(rows, T * H, Kind::Bf16),
            &tensor(rows, H, Kind::Bf16),
        )
    }

    /// A forward windows the rows into the schedule of `exlr8_runtime.zig:64`:
    /// upstream has no walk of it, so this one pins every call's arguments for
    /// a full window and its counts for the tail.
    #[test]
    fn the_forward_walks_the_bounded_schedule() {
        let (mut experts, events) = walkable();
        run(&mut experts, 0, 20, 20).unwrap();
        let events = events.borrow();
        assert_eq!(events.len(), 2 * 9);
        let rotate = |p: Rotate, threads, count, extra, x, r| Event::Rotate {
            p,
            threads,
            count,
            extra,
            x,
            r,
        };
        assert_eq!(
            events[0],
            Event::Route {
                rows: 16,
                logits: (16, 256),
                ids: (16, T),
                w: (16, T)
            }
        );
        assert_eq!(
            events[1],
            Event::Jobs {
                slots: W * T,
                ids: (16, T)
            }
        );
        assert_eq!(
            events[2],
            rotate(
                Rotate {
                    rows: 16,
                    x_stride: H as u32,
                    r_stride: H as u32,
                    sign: 7,
                    ..Rotate::default()
                },
                16,
                1,
                false,
                (16, H),
                (16, H)
            )
        );
        assert_eq!(
            events[3],
            Event::Project {
                projection: Projection::GateUp,
                p: Project {
                    rows: W * T * 8,
                    k: H,
                    n: I
                },
                x: (16, H),
                y: (W * T, I)
            }
        );
        assert_eq!(
            events[4],
            Event::Swiglu {
                gate: (W * T, I, 0),
                up: (W * T, I, W * T * I * 2),
                out: (W * T, I)
            }
        );
        assert_eq!(
            events[5],
            rotate(
                Rotate {
                    rows: 16,
                    x_stride: (T * I) as u32,
                    r_stride: (T * I) as u32,
                    slot_cols: I as u32,
                    scales: 1,
                    row_slots: T as u32,
                    ..Rotate::default()
                },
                4,
                T as u32,
                true,
                (16, T * I),
                (16, T * I)
            )
        );
        assert_eq!(
            events[6],
            Event::Project {
                projection: Projection::Down,
                p: Project {
                    rows: W * T * 16,
                    k: I,
                    n: H
                },
                x: (W * T, I),
                y: (W * T, H)
            }
        );
        assert_eq!(
            events[7],
            Event::Combine {
                p: Combine {
                    rows: (W * T) as u32,
                    slots: 1,
                    z_stride: H as u32,
                    y_stride: H as u32,
                    z_slot: H as u32,
                    sign: 7 + H as u32,
                    per_row: 1,
                    ..Combine::default()
                },
                z: (W * T, H)
            }
        );
        assert_eq!(events[8], Event::Mix { rows: 16 });
        // the four-row tail runs the same schedule at a quarter of the slots
        let tail = &events[9..];
        assert!(matches!(&tail[0], Event::Route { rows: 4, .. }));
        assert_eq!(
            tail[1],
            Event::Jobs {
                slots: 4 * T,
                ids: (4, T)
            }
        );
        assert!(matches!(&tail[2], Event::Rotate { p, .. } if p.rows == 4));
        assert!(matches!(&tail[3], Event::Project { p, .. } if p.rows == 4 * T * 8));
        assert!(matches!(&tail[4], Event::Swiglu { out, .. } if *out == (4 * T, I)));
        assert!(matches!(&tail[5], Event::Rotate { p, .. } if p.rows == 4));
        assert!(matches!(&tail[6], Event::Project { p, .. } if p.rows == 4 * T * 16));
        assert!(matches!(&tail[7], Event::Combine { p, .. } if p.rows == (4 * T) as u32));
        assert_eq!(tail[8], Event::Mix { rows: 4 });
    }

    /// The forward's shape gate refuses before any call, an arena slice's
    /// refusal surfaces, and a kernel's error is the forward's.
    #[test]
    fn the_forward_refuses_bad_shapes_and_propagates_failures() {
        let (mut experts, events) = walkable();
        assert!(matches!(
            run(&mut experts, 1, 4, 4),
            Err(ForwardError::Shape(Qwen4RouterShape))
        ));
        assert!(matches!(
            run(&mut experts, 0, 0, 0),
            Err(ForwardError::Shape(Qwen4RouterShape))
        ));
        assert!(matches!(
            run(&mut experts, 0, 129, 129),
            Err(ForwardError::Shape(Qwen4RouterShape))
        ));
        assert!(events.borrow().is_empty());
        // the second window cannot slice a logits tensor shorter than x
        assert!(matches!(
            run(&mut experts, 0, 20, 19),
            Err(ForwardError::Arena(
                crate::arena::ArenaError::Qwen4TensorRow
            ))
        ));
        // the ninth kernel call is the first window's mix
        let (mut failing, _) = walkable();
        failing.k.fail_at = Some(8);
        assert!(matches!(
            run(&mut failing, 0, 4, 4),
            Err(ForwardError::Backend(e)) if e.to_string() == "planted kernel failure"
        ));
    }

    /// A source of forty layers over one shared layer view, its expert halves
    /// all the same checksummed zero half (the owner repeats the layer, which
    /// the signs read the same).
    fn synthetic_source(bytes: usize) -> crate::exlr8_experts::Source {
        use crate::exlr8_experts::{Owner, Source, Unit};
        use tensorfold_core::exlr8_codebooks::Codebook;
        use tensorfold_core::exlr8_experts::Half;
        use tensorfold_core::exlr8_fixture::view;
        use tensorfold_core::exlr8_metadata::Geometry;
        use tensorfold_core::xxhash64;
        let trellis: &'static [u8] = Box::leak(vec![0u8; 2048].into_boxed_slice());
        let chan: &'static [u16] = Box::leak(vec![0x3C00u16; 128].into_boxed_slice());
        let block: &'static [u16] = Box::leak(vec![0x3C00u16; 1].into_boxed_slice());
        let signs: &'static [i8] = Box::leak(vec![1i8; 128].into_boxed_slice());
        let mut hasher = xxhash64::Hasher::init(0);
        hasher.update(trellis);
        hasher.update(
            &chan
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        );
        hasher.update(
            &block
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        );
        let checksum = hasher.final_();
        let half = Half {
            k: 1,
            half_width: 2,
            book: Codebook::Mcg,
            dims: 128,
            codebook_id: None,
            proj: tensorfold_core::exlr8_experts::Proj::Gate,
            trellis,
            chan,
            block,
            signs,
            checksum,
            base_verified: true,
        };
        let metadata = serde_json::json!({"format": "exlr8-v2", "model": "GlmMoeDsaForCausalLM"});
        let v = view(&metadata, &[]).unwrap();
        let layer: &'static tensorfold_core::exlr8_layer::Layer =
            Box::leak(Box::new(tensorfold_core::exlr8_layer::Layer {
                number: 0,
                index: v.clone(),
                view: v,
                shape: Geometry::default(),
                shared_units: 16,
                projections: 3,
                files: std::array::from_fn(|_| None),
                views: std::array::from_fn(|_| None),
                selections: std::array::from_fn(|_| {
                    std::array::from_fn(|_| std::array::from_fn(|_| None))
                }),
                widths: [false; 15],
                shared_widths: [false; 15],
                signs_in: vec![1i8; 128],
                signs_out: vec![1i8; 128],
            }));
        let table = vec![
            Unit {
                twice_k: 2,
                codebook: "mcg",
            };
            40 * 12
        ];
        Source {
            manifest: "m".to_owned(),
            bytes,
            experts: 1,
            units: 4,
            table: table.clone(),
            owner: Some(Box::new(Owner {
                profile: None,
                layers: vec![layer; 40],
                halves: vec![half; 40 * 12],
                table,
            })),
            identity: [0; 32],
        }
    }

    /// A tensor re-views at another rows by width with the same extent, and
    /// refuses a different one (exlr8_runtime.zig:71).
    #[test]
    fn the_flat_view_keeps_the_extent() {
        let t = Tensor {
            buffer: vec![0u8; 64],
            offset: 8,
            rows: 4,
            width: 8,
            kind: crate::arena::Kind::F32,
            allocation_bytes: 64,
        };
        let f = flat(t.clone(), 8, 4).unwrap();
        assert_eq!((f.rows, f.width, f.offset), (8, 4, 8));
        assert_eq!(flat(t.clone(), 2, 2).err(), Some(Qwen4RouterShape));
        // a zero-extent tensor re-views to zero rows
        let zero = Tensor { rows: 0, ..t };
        let z = flat(zero, 0, 4).unwrap();
        assert_eq!(z.rows, 0);
    }
}
