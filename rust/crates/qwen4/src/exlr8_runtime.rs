//! One bounded GPU schedule for both backends; no expert bytes or picks return
//! to the host during inference.
//!
//! Port of `families/qwen4/exlr8_runtime.zig` (104 lines), the shape and
//! scratch table. The backend buffers and the schedule are the device half.

use crate::arena::{Backend, Tensor};
use crate::exlr8_pack::{HIDDEN as H, INTERMEDIATE as I, TOP as T, WINDOW as W};

/// The slots a window's picks fill.
pub const N: usize = W * T;

/// The scratch buffers' byte sizes, in the runtime's order
/// (exlr8_runtime.zig:12).
pub const SIZES: [usize; 10] = [
    W * H * 4,
    N * I * 4,
    N * I * 4,
    N * H * 4,
    N * 8 * std::mem::size_of::<tensorfold_core::exlr8_job::Job>(),
    N * 16 * std::mem::size_of::<tensorfold_core::exlr8_job::Job>(),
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
        logits: Tensor<B::Buffer>,
        ids: Tensor<B::Buffer>,
        w: Tensor<B::Buffer>,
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
        ids: Tensor<B::Buffer>,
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
        x: Tensor<B::Buffer>,
        l: &Layer<B::Buffer>,
        r: Tensor<B::Buffer>,
        p: tensorfold_core::exlr8_job::Rotate,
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
        x: Tensor<B::Buffer>,
        y: Tensor<B::Buffer>,
        projection: Projection,
        p: Project,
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
        z: Tensor<B::Buffer>,
        p: tensorfold_core::exlr8_job::Combine,
    ) -> Result<(), B::Error>;
    /// The shared and routed mixture written to `out` for `rows` rows.
    ///
    /// # Errors
    /// The backend's refusal.
    #[allow(clippy::too_many_arguments)]
    fn mix(
        &mut self,
        g: &mut B,
        experts: Tensor<B::Buffer>,
        w: Tensor<B::Buffer>,
        residual: Tensor<B::Buffer>,
        gate: Tensor<B::Buffer>,
        out: Tensor<B::Buffer>,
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
    pub scratch: [Option<B::Buffer>; SIZES.len()],
    pub made: usize,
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
        kind: crate::arena::Kind,
    ) -> Tensor<B::Buffer> {
        Tensor {
            buffer: self.scratch[index].clone().expect("opened before use"),
            offset,
            rows,
            width,
            kind,
            allocation_bytes: rows * width * kind.bytes(),
        }
    }

    /// The layers' and scratch buffers released, then the kernels
    /// (exlr8_runtime.zig:56 deinit).
    pub fn deinit(mut self) {
        for l in self.layers {
            for buffer in [l.weights, l.halves, l.signs, l.bases, l.descriptors] {
                self.b.release(buffer);
            }
        }
        for buffer in self.scratch[..self.made]
            .iter_mut()
            .filter_map(Option::take)
        {
            self.b.release(buffer);
        }
        self.k.deinit();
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
        let mut layers = Vec::with_capacity(40);
        let mut scratch: [Option<B::Buffer>; SIZES.len()] = std::array::from_fn(|_| None);
        let mut made = 0;
        let mut uploaded: usize = 0;
        for l in 0..40 {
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
            .checked_add(open_scratch(&mut b, &mut scratch, &mut made))
            .expect("the scratch table fits a usize");
        if uploaded > s.bytes {
            return Err(LoadError::Budget);
        }
        Ok(Experts {
            b,
            k,
            layers,
            scratch,
            made,
        })
    }
}

/// The scratch buffers opened (the ninth the all-ones vector), their total
/// bytes (exlr8_runtime.zig:96 openScratch).
///
/// # Panics
/// When the constant table's sum passes a `usize` (it cannot: it is under two
/// megabytes).
pub fn open_scratch<B: Backend + Upload>(
    b: &mut B,
    buffers: &mut [Option<B::Buffer>; SIZES.len()],
    made: &mut usize,
) -> usize {
    let ones = [1f32; N];
    let raw: Vec<u8> = ones.iter().flat_map(|v| v.to_ne_bytes()).collect();
    let mut bytes: usize = 0;
    for (j, n) in SIZES.iter().enumerate() {
        buffers[j] = Some(if j == 9 {
            b.upload(&raw)
        } else {
            b.allocate(*n)
        });
        *made += 1;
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

    /// Every scratch buffer is made once, the all-ones vector is uploaded as
    /// the ninth, and the total is the table's sum
    /// (exlr8_runtime.zig:96).
    #[test]
    fn the_scratch_buffers_open_once_each() {
        let releases = std::rc::Rc::new(std::cell::Cell::new(0));
        let mut b = Fake {
            made: 0,
            uploaded: Vec::new(),
            releases: releases.clone(),
        };
        let mut buffers: [Option<Vec<u8>>; SIZES.len()] = std::array::from_fn(|_| None);
        let mut made = 0;
        let bytes = open_scratch(&mut b, &mut buffers, &mut made);
        assert_eq!(bytes, SIZES.iter().sum::<usize>());
        assert_eq!(made, SIZES.len());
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
            assert_eq!(buffer.as_ref().unwrap().len(), SIZES[j]);
        }
    }

    /// A runtime's scratch tensors view the opened buffers, and its teardown
    /// releases every layer word and opened buffer once
    /// (exlr8_runtime.zig:21-56).
    #[test]
    fn the_experts_view_scratch_and_release_it() {
        struct FakeKernels;
        impl Kernels<Fake> for FakeKernels {
            fn init(_: &mut Fake) -> Result<Self, std::io::Error> {
                Ok(FakeKernels)
            }
            fn deinit(self) {}
            fn route(
                &mut self,
                _: &mut Fake,
                _: Tensor<Vec<u8>>,
                _: Tensor<Vec<u8>>,
                _: Tensor<Vec<u8>>,
                _: usize,
            ) -> Result<(), std::io::Error> {
                Ok(())
            }
            fn jobs(
                &mut self,
                _: &mut Fake,
                _: &Layer<Vec<u8>>,
                _: &[Vec<u8>],
                _: Tensor<Vec<u8>>,
                _: usize,
            ) -> Result<(), std::io::Error> {
                Ok(())
            }
            fn rotate(
                &mut self,
                _: &mut Fake,
                _: Tensor<Vec<u8>>,
                _: &Layer<Vec<u8>>,
                _: Tensor<Vec<u8>>,
                _: tensorfold_core::exlr8_job::Rotate,
                _: u32,
                _: u32,
                _: Option<&Vec<u8>>,
            ) -> Result<(), std::io::Error> {
                Ok(())
            }
            fn project(
                &mut self,
                _: &mut Fake,
                _: &Layer<Vec<u8>>,
                _: &[Vec<u8>],
                _: Tensor<Vec<u8>>,
                _: Tensor<Vec<u8>>,
                _: Projection,
                _: Project,
            ) -> Result<(), std::io::Error> {
                Ok(())
            }
            fn combine(
                &mut self,
                _: &mut Fake,
                _: &Layer<Vec<u8>>,
                _: &[Vec<u8>],
                _: Tensor<Vec<u8>>,
                _: tensorfold_core::exlr8_job::Combine,
            ) -> Result<(), std::io::Error> {
                Ok(())
            }
            fn mix(
                &mut self,
                _: &mut Fake,
                _: Tensor<Vec<u8>>,
                _: Tensor<Vec<u8>>,
                _: Tensor<Vec<u8>>,
                _: Tensor<Vec<u8>>,
                _: Tensor<Vec<u8>>,
                _: usize,
            ) -> Result<(), std::io::Error> {
                Ok(())
            }
        }
        let releases = std::rc::Rc::new(std::cell::Cell::new(0));
        let mut b = Fake {
            made: 0,
            uploaded: Vec::new(),
            releases: releases.clone(),
        };
        let mut buffers: [Option<Vec<u8>>; SIZES.len()] = std::array::from_fn(|_| None);
        let mut made = 0;
        let _ = open_scratch(&mut b, &mut buffers, &mut made);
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
            k: FakeKernels,
            layers: vec![layer],
            scratch: buffers,
            made,
        };
        let t = experts.tensor(0, 16, 4, 8, crate::arena::Kind::F32);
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
        assert_eq!(runtime.made, SIZES.len());
        assert_eq!(
            runtime.scratch.iter().filter(|b| b.is_some()).count(),
            SIZES.len()
        );
        runtime.deinit();
        // a budget the pack does not fit refuses
        let releases = std::rc::Rc::new(std::cell::Cell::new(0));
        assert!(matches!(
            Experts::<Fake, FakeKernels>::load(
                Fake {
                    made: 0,
                    uploaded: Vec::new(),
                    releases,
                },
                &synthetic_source(0),
            ),
            Err(LoadError::Budget)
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
