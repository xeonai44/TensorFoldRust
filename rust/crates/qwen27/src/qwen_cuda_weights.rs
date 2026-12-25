//! The CUDA tower's checkpoint names, shapes and byte order, shared with its
//! CPU regression fixtures.
//!
//! Port of `zig/src/vision/qwen_cuda_weights.zig` (129 lines).

use crate::qwen_cuda_dequant::{self as dequant, Kind};
use crate::vision_weights_logs::{self as logs, Level};
use std::path::Path;
use tensorfold_core::DType;
use tensorfold_core::checkpoint::{Checkpoint, CheckpointError, OpenError};

/// Upstream: `qwen_cuda_weights.zig:5  const mlx_prefix`.
pub const MLX_PREFIX: &str = "vision_tower.";
/// Upstream: `qwen_cuda_weights.zig:6  const hf_prefix`.
pub const HF_PREFIX: &str = "model.visual.";
/// Upstream: `qwen_cuda_weights.zig:7  pub const patch`.
pub const PATCH: usize = 16;
/// Upstream: `qwen_cuda_weights.zig:8  pub const temporal`.
pub const TEMPORAL: usize = 2;
/// Upstream: `qwen_cuda_weights.zig:9  pub const channels`.
pub const CHANNELS: usize = 3;
/// Upstream: `qwen_cuda_weights.zig:10  pub const patch_width`.
pub const PATCH_WIDTH: usize = CHANNELS * TEMPORAL * PATCH * PATCH;
/// Upstream: `qwen_cuda_weights.zig:11  pub const grid_side`.
pub const GRID_SIDE: usize = 48;

/// The tower shapes a checkpoint must carry.
///
/// Upstream: the anonymous `c: anytype` argument (`hidden`,
/// `intermediate`, `out_hidden`, `depth`, `merged()`). `qwen27`'s
/// `vision_weights_fixture::Config` satisfies it through [`TowerConfig`].
pub trait TowerConfig {
    fn hidden(&self) -> usize;
    fn intermediate(&self) -> usize;
    fn out_hidden(&self) -> usize;
    fn depth(&self) -> usize;
    fn merged(&self) -> usize;
}

/// One block's record indices in the sink.
///
/// Upstream: `qwen_cuda_weights_fixture.zig:19  const Block`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Block {
    pub norm1_w: u64,
    pub norm1_b: u64,
    pub qkv_w: u64,
    pub qkv_b: u64,
    pub proj_w: u64,
    pub proj_b: u64,
    pub norm2_w: u64,
    pub norm2_b: u64,
    pub fc1_w: u64,
    pub fc1_b: u64,
    pub fc2_w: u64,
    pub fc2_b: u64,
}

/// The sink's named destinations, one per loaded tensor.
///
/// Upstream: the `sink` struct's fields (`patch_w`, `patch_b`, `pos`,
/// `blocks`, `merger_norm_w`, ...).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SinkFields {
    pub patch_w: u64,
    pub patch_b: u64,
    pub pos: u64,
    pub blocks: Vec<Block>,
    pub merger_norm_w: u64,
    pub merger_norm_b: u64,
    pub fc1_w: u64,
    pub fc1_b: u64,
    pub fc2_w: u64,
    pub fc2_b: u64,
}

/// Where the loader hands each finished tensor: its bytes and the field
/// naming its destination.
///
/// Upstream: `sink.put` (`!u64`) and `sink`'s mutable fields.
pub trait Sink {
    type Error;
    fn put(&mut self, bytes: &[u8]) -> Result<u64, Self::Error>;
    fn fields_mut(&mut self) -> &mut SinkFields;
}

/// The loader's refusals (upstream's `error{UnexpectedTensor}`,
/// `error{UnusedVisionTensors}`, the checkpoint's missing/unexpected
/// tensors, the sink's own error, and the file open's errors).
#[derive(Debug)]
pub enum Error<E> {
    Open(OpenError),
    MissingTensor(String),
    UnexpectedTensor(String),
    UnusedVisionTensors,
    Sink(E),
}

impl<E> Error<E> {
    /// The Zig error's name, for tests and logs.
    pub fn name(&self) -> &'static str {
        match self {
            Error::Open(_) => "OpenError",
            Error::MissingTensor(_) => "MissingTensor",
            Error::UnexpectedTensor(_) => "UnexpectedTensor",
            Error::UnusedVisionTensors => "UnusedVisionTensors",
            Error::Sink(_) => "Sink",
        }
    }
}

impl<E: std::fmt::Display> std::fmt::Display for Error<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Open(e) => e.fmt(f),
            Error::MissingTensor(n) => write!(f, "checkpoint has no tensor {n}"),
            Error::UnexpectedTensor(n) => {
                write!(f, "{n}: the dtype or shape differs from the expected")
            }
            Error::UnusedVisionTensors => f.write_str("UnusedVisionTensors"),
            Error::Sink(e) => e.fmt(f),
        }
    }
}

impl<E: std::fmt::Debug + std::fmt::Display> std::error::Error for Error<E> {}

fn checkpoint_error<E>(e: CheckpointError) -> Error<E> {
    match e {
        CheckpointError::MissingTensor(n) => Error::MissingTensor(n),
        CheckpointError::UnexpectedTensor(n) => Error::UnexpectedTensor(n),
        CheckpointError::Coded(c) => Error::MissingTensor(c.to_string()),
    }
}

/// The actual tower load into a byte sink; `put` finishes using its source
/// before it returns.
///
/// Upstream: `qwen_cuda_weights.zig:14  pub fn load`.
pub fn load<C: TowerConfig, S: Sink>(
    dir: &Path,
    c: &C,
    sink: &mut S,
) -> Result<(), Error<S::Error>> {
    let reader = Reader::open(dir).map_err(Error::Open)?;
    reader.copy(c, sink).map_err(|e| match e {
        CopyError::Load(e) => e,
        CopyError::Sink(e) => Error::Sink(e),
    })
}

enum CopyError<E> {
    Load(Error<E>),
    Sink(E),
}

struct Reader {
    ck: Checkpoint,
    prefix: &'static str,
    hf: bool,
}

impl Reader {
    fn open(dir: &Path) -> Result<Reader, OpenError> {
        let mut ck = Checkpoint::open_prefix(dir, HF_PREFIX)?;
        let hf = ck.has(&format!("{HF_PREFIX}patch_embed.proj.weight"));
        if !hf {
            ck.close();
            ck = Checkpoint::open_prefix(dir, MLX_PREFIX)?;
        }
        Ok(Reader {
            ck,
            prefix: if hf { HF_PREFIX } else { MLX_PREFIX },
            hf,
        })
    }

    fn get<S: Sink>(
        &self,
        sink: &mut S,
        name: &str,
        shape: &[usize],
    ) -> Result<u64, Error<S::Error>> {
        let full = format!("{}{}", self.prefix, name);
        let tn = self
            .ck
            .expect(&full, DType::BF16, shape)
            .map_err(checkpoint_error::<S::Error>)?;
        sink.put(tn.data).map_err(Error::Sink)
    }

    /// A linear's weight as bf16: stored so, or ModelOpt's MXFP8 or NVFP4
    /// planes and scales decoded on the host.
    fn linear<S: Sink>(
        &self,
        sink: &mut S,
        name: &str,
        shape: [usize; 2],
    ) -> Result<u64, Error<S::Error>> {
        let n = shape[0];
        let k = shape[1];
        let full = format!("{}{}", self.prefix, name);
        let stored = self.ck.get(&full).map_err(checkpoint_error::<S::Error>)?;
        let kind: Kind = match stored.dtype {
            DType::F8E4M3 => Kind::Mxfp8,
            DType::U8 => Kind::Nvfp4,
            _ => return self.get(sink, name, &shape),
        };
        let width = if kind == Kind::Nvfp4 { k / 2 } else { k };
        let shaped = full.ends_with(".weight")
            && k % dequant::group(kind) == 0
            && stored.is(stored.dtype, &[n, width]);
        if !shaped {
            return Err(refuse(&full, kind));
        }
        let stem = &full[..full.len() - ".weight".len()];
        let scale = self
            .ck
            .get(&format!("{stem}.weight_scale"))
            .map_err(checkpoint_error::<S::Error>)?;
        let scale_ok = match kind {
            Kind::Mxfp8 => {
                scale.is(DType::U8, &[n, k / 32]) || scale.is(DType::F8E8M0, &[n, k / 32])
            }
            Kind::Nvfp4 => scale.is(DType::F8E4M3, &[n, k / 16]),
        };
        if !scale_ok {
            return Err(refuse(&full, kind));
        }
        let mut global: f32 = 1.0;
        if kind == Kind::Nvfp4 {
            let g = self
                .ck
                .get(&format!("{stem}.weight_scale_2"))
                .map_err(checkpoint_error::<S::Error>)?;
            if g.dtype != DType::F32 || g.data.len() != 4 {
                return Err(refuse(&full, kind));
            }
            global = f32::from_bits(u32::from_le_bytes(
                g.data[0..4].try_into().expect("4 bytes"),
            ));
        }
        let activation = format!("{stem}.input_scale");
        if self.ck.has(&activation) {
            // W4A4's static activation scale; the tower runs bf16
            self.ck
                .get(&activation)
                .map_err(checkpoint_error::<S::Error>)?;
        }
        let mut out = vec![0u16; n * k];
        match kind {
            Kind::Nvfp4 => dequant::nvfp4(&mut out, stored.data, scale.data, global, n, k),
            Kind::Mxfp8 => dequant::mxfp8(&mut out, stored.data, scale.data, n, k),
        }
        let bytes: Vec<u8> = out.iter().flat_map(|v| v.to_le_bytes()).collect();
        sink.put(&bytes).map_err(Error::Sink)
    }

    fn copy<C: TowerConfig, S: Sink>(
        &self,
        c: &C,
        sink: &mut S,
    ) -> Result<(), CopyError<S::Error>> {
        let hidden = c.hidden();
        let intermediate = c.intermediate();
        let merged = c.merged();
        if self.hf {
            // HF: [hidden, C, T, P, P] already, uploaded as stored
            let tn = self
                .ck
                .expect(
                    &format!("{HF_PREFIX}patch_embed.proj.weight"),
                    DType::BF16,
                    &[hidden, CHANNELS, TEMPORAL, PATCH, PATCH],
                )
                .map_err(|e| CopyError::Load(checkpoint_error(e)))?;
            let v = sink.put(tn.data).map_err(CopyError::Sink)?;
            sink.fields_mut().patch_w = v;
        } else {
            // [hidden, T, P, P, C] as stored (MLX) to [hidden, C, T, P, P]
            let tn = self
                .ck
                .expect(
                    &format!("{MLX_PREFIX}patch_embed.proj.weight"),
                    DType::BF16,
                    &[hidden, TEMPORAL, PATCH, PATCH, CHANNELS],
                )
                .map_err(|e| CopyError::Load(checkpoint_error(e)))?;
            let mut host = vec![0u16; hidden * PATCH_WIDTH];
            let stored: Vec<u16> = tn
                .data
                .chunks_exact(2)
                .map(|b| u16::from_le_bytes([b[0], b[1]]))
                .collect();
            for o in 0..hidden {
                for ch in 0..CHANNELS {
                    for tt in 0..TEMPORAL {
                        for y in 0..PATCH {
                            for x in 0..PATCH {
                                host[o * PATCH_WIDTH
                                    + ((ch * TEMPORAL + tt) * PATCH + y) * PATCH
                                    + x] = stored[(((o * TEMPORAL + tt) * PATCH + y) * PATCH + x)
                                    * CHANNELS
                                    + ch];
                            }
                        }
                    }
                }
            }
            let bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
            let v = sink.put(&bytes).map_err(CopyError::Sink)?;
            sink.fields_mut().patch_w = v;
        }
        let v = self
            .get(sink, "patch_embed.proj.bias", &[hidden])
            .map_err(CopyError::Load)?;
        sink.fields_mut().patch_b = v;
        let v = self
            .get(sink, "pos_embed.weight", &[GRID_SIDE * GRID_SIDE, hidden])
            .map_err(CopyError::Load)?;
        sink.fields_mut().pos = v;
        if sink.fields_mut().blocks.len() < c.depth() {
            sink.fields_mut().blocks.resize(c.depth(), Block::default());
        }
        for i in 0..c.depth() {
            macro_rules! set {
                ($field:ident, $name:expr, $shape:expr) => {{
                    let value = self
                        .get(sink, &format!("blocks.{i}.{}", $name), &$shape)
                        .map_err(CopyError::Load)?;
                    sink.fields_mut().blocks[i].$field = value;
                }};
            }
            macro_rules! linear {
                ($field:ident, $name:expr, $shape:expr) => {{
                    let value = self
                        .linear(sink, &format!("blocks.{i}.{}", $name), $shape)
                        .map_err(CopyError::Load)?;
                    sink.fields_mut().blocks[i].$field = value;
                }};
            }
            set!(norm1_w, "norm1.weight", [hidden]);
            set!(norm1_b, "norm1.bias", [hidden]);
            linear!(qkv_w, "attn.qkv.weight", [3 * hidden, hidden]);
            set!(qkv_b, "attn.qkv.bias", [3 * hidden]);
            linear!(proj_w, "attn.proj.weight", [hidden, hidden]);
            set!(proj_b, "attn.proj.bias", [hidden]);
            set!(norm2_w, "norm2.weight", [hidden]);
            set!(norm2_b, "norm2.bias", [hidden]);
            linear!(fc1_w, "mlp.linear_fc1.weight", [intermediate, hidden]);
            set!(fc1_b, "mlp.linear_fc1.bias", [intermediate]);
            linear!(fc2_w, "mlp.linear_fc2.weight", [hidden, intermediate]);
            set!(fc2_b, "mlp.linear_fc2.bias", [hidden]);
        }
        let v = self
            .get(sink, "merger.norm.weight", &[hidden])
            .map_err(CopyError::Load)?;
        sink.fields_mut().merger_norm_w = v;
        let v = self
            .get(sink, "merger.norm.bias", &[hidden])
            .map_err(CopyError::Load)?;
        sink.fields_mut().merger_norm_b = v;
        let v = self
            .linear(sink, "merger.linear_fc1.weight", [merged, merged])
            .map_err(CopyError::Load)?;
        sink.fields_mut().fc1_w = v;
        let v = self
            .get(sink, "merger.linear_fc1.bias", &[merged])
            .map_err(CopyError::Load)?;
        sink.fields_mut().fc1_b = v;
        let v = self
            .linear(sink, "merger.linear_fc2.weight", [c.out_hidden(), merged])
            .map_err(CopyError::Load)?;
        sink.fields_mut().fc2_w = v;
        let v = self
            .get(sink, "merger.linear_fc2.bias", &[c.out_hidden()])
            .map_err(CopyError::Load)?;
        sink.fields_mut().fc2_b = v;
        if self.ck.unused() != 0 {
            return Err(CopyError::Load(Error::UnusedVisionTensors));
        }
        Ok(())
    }
}

/// Upstream: `qwen_cuda_weights.zig:110  fn refuse`.
fn refuse<E>(name: &str, kind: Kind) -> Error<E> {
    let kind_text = match kind {
        Kind::Mxfp8 => "mxfp8",
        Kind::Nvfp4 => "nvfp4",
    };
    logs::log(
        Level::Err,
        "default",
        "{s}: not a ModelOpt {t} vision linear of the tower's shape",
        &format!("{name}: not a ModelOpt {kind_text} vision linear of the tower's shape"),
    );
    Error::UnexpectedTensor(name.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision_weights_fixture::{self as fixture, Config, Options, TENSORS};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    impl TowerConfig for Config {
        fn hidden(&self) -> usize {
            self.hidden
        }
        fn intermediate(&self) -> usize {
            self.intermediate
        }
        fn out_hidden(&self) -> usize {
            self.out_hidden
        }
        fn depth(&self) -> usize {
            self.depth
        }
        fn merged(&self) -> usize {
            Config::merged(self)
        }
    }

    /// Upstream: `qwen_cuda_weights_fixture.zig:22  pub const Sink` (the
    /// recording byte sink the weight tests read).
    #[derive(Default)]
    struct TestSink {
        copies: Vec<Vec<u8>>,
        fail_at: Option<usize>,
        fields: SinkFields,
    }

    #[derive(Debug, PartialEq, Eq)]
    enum SinkErr {
        InjectedCopyFailure,
    }

    impl std::fmt::Display for SinkErr {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("InjectedCopyFailure")
        }
    }

    impl Sink for TestSink {
        type Error = SinkErr;

        fn put(&mut self, bytes: &[u8]) -> Result<u64, Self::Error> {
            if self.fail_at == Some(self.copies.len()) {
                return Err(SinkErr::InjectedCopyFailure);
            }
            self.copies.push(bytes.to_vec());
            Ok(self.copies.len() as u64)
        }

        fn fields_mut(&mut self) -> &mut SinkFields {
            &mut self.fields
        }
    }

    impl TestSink {
        fn new(depth: usize) -> TestSink {
            TestSink {
                copies: Vec::new(),
                fail_at: None,
                fields: SinkFields {
                    blocks: vec![Block::default(); depth],
                    ..SinkFields::default()
                },
            }
        }
    }

    static NEXT_TMP: AtomicUsize = AtomicUsize::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let n = NEXT_TMP.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "tensorfold-vision-weights-{tag}-{}-{n}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("a temp dir");
        dir
    }

    fn run(dir: &Path, fail_at: Option<usize>) -> Result<TestSink, Error<SinkErr>> {
        let mut sink = TestSink::new(fixture::CONFIG.depth);
        sink.fail_at = fail_at;
        load(dir, &fixture::CONFIG, &mut sink)?;
        Ok(sink)
    }

    fn expect_copies(sink: &TestSink) {
        assert_eq!(TENSORS.len(), sink.copies.len());
        assert_eq!(1, sink.fields.patch_w);
        assert_eq!(2, sink.fields.patch_b);
        assert_eq!(3, sink.fields.pos);
        let names = [
            "norm1_w", "norm1_b", "qkv_w", "qkv_b", "proj_w", "proj_b", "norm2_w", "norm2_b",
            "fc1_w", "fc1_b", "fc2_w", "fc2_b",
        ];
        for (row, block) in sink.fields.blocks.iter().enumerate() {
            for (i, name) in names.iter().enumerate() {
                let got = match *name {
                    "norm1_w" => block.norm1_w,
                    "norm1_b" => block.norm1_b,
                    "qkv_w" => block.qkv_w,
                    "qkv_b" => block.qkv_b,
                    "proj_w" => block.proj_w,
                    "proj_b" => block.proj_b,
                    "norm2_w" => block.norm2_w,
                    "norm2_b" => block.norm2_b,
                    "fc1_w" => block.fc1_w,
                    "fc1_b" => block.fc1_b,
                    "fc2_w" => block.fc2_w,
                    _ => block.fc2_b,
                };
                assert_eq!((i + 4 + row * 12) as u64, got);
            }
        }
        assert_eq!(28, sink.fields.merger_norm_w);
        assert_eq!(29, sink.fields.merger_norm_b);
        assert_eq!(30, sink.fields.fc1_w);
        assert_eq!(31, sink.fields.fc1_b);
        assert_eq!(32, sink.fields.fc2_w);
        assert_eq!(33, sink.fields.fc2_b);
        for (id, (tensor, bytes)) in TENSORS.iter().zip(sink.copies.iter()).enumerate() {
            assert_eq!(fixture::count(tensor.shape) * 2, bytes.len());
            for i in 0..bytes.len() / 2 {
                let source = if id == 0 {
                    (i / 1536) * 1536 + (i % 512) * 3 + (i / 512) % 3
                } else {
                    i
                };
                let got = u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]);
                assert_eq!(fixture::value(id, source), got);
            }
        }
    }

    fn matching(indexed: bool) {
        let mlx = temp_dir(&format!("mlx-matching-{indexed}"));
        let hf = temp_dir(&format!("hf-matching-{indexed}"));
        fixture::write(
            &mlx,
            Options {
                indexed,
                ..Options::default()
            },
        )
        .expect("mlx fixture");
        fixture::write(
            &hf,
            Options {
                indexed,
                hf: true,
                ..Options::default()
            },
        )
        .expect("hf fixture");
        let old = run(&mlx, None).expect("mlx load");
        let direct = run(&hf, None).expect("hf load");
        expect_copies(&old);
        expect_copies(&direct);
        for (a, b) in old.copies.iter().zip(direct.copies.iter()) {
            assert_eq!(a, b);
        }
        let _ = std::fs::remove_dir_all(&mlx);
        let _ = std::fs::remove_dir_all(&hf);
    }

    /// Upstream: `qwen_cuda_weights_test.zig:61  test "Qwen tower weights: existing MLX names and every byte match HF in one shard"`.
    #[test]
    fn existing_mlx_names_and_every_byte_match_hf_in_one_shard() {
        matching(false);
    }

    /// Upstream: `qwen_cuda_weights_test.zig:66  test "Qwen tower weights: indexed MLX fallback and sharded HF preserve every tensor"`.
    #[test]
    fn indexed_mlx_fallback_and_sharded_hf_preserve_every_tensor() {
        matching(true);
    }

    /// Upstream: `qwen_cuda_weights_test.zig:70  test "Qwen tower weights: malformed selected shape and dtype fail without a fallback"`.
    #[test]
    fn malformed_selected_shape_and_dtype_fail_without_a_fallback() {
        for options in [
            Options {
                hf: true,
                wrong_dtype: true,
                ..Options::default()
            },
            Options {
                hf: true,
                wrong_patch_shape: true,
                ..Options::default()
            },
            Options {
                wrong_dtype: true,
                ..Options::default()
            },
            Options {
                wrong_patch_shape: true,
                ..Options::default()
            },
        ] {
            let dir = temp_dir("malformed");
            fixture::write(&dir, options).expect("fixture");
            let err = run(&dir, None).err().expect("must refuse");
            assert!(matches!(
                err,
                Error::UnexpectedTensor(_) | Error::MissingTensor(_)
            ));
            assert_eq!(err.name(), "UnexpectedTensor");
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// Upstream: `qwen_cuda_weights_test.zig:82  test "Qwen tower weights: missing selected tensor and unused selected tensors fail closed"`.
    #[test]
    fn missing_selected_tensor_and_unused_selected_tensors_fail_closed() {
        for hf in [false, true] {
            for extra in [false, true] {
                let dir = temp_dir("missing");
                fixture::write(
                    &dir,
                    Options {
                        hf,
                        extra,
                        missing: if extra { None } else { Some(12) },
                        ..Options::default()
                    },
                )
                .expect("fixture");
                let err = run(&dir, None).err().expect("must refuse");
                if extra {
                    assert!(matches!(err, Error::UnusedVisionTensors));
                } else {
                    assert!(matches!(err, Error::MissingTensor(_)));
                }
                let _ = std::fs::remove_dir_all(&dir);
            }
        }
    }

    /// Upstream: `qwen_cuda_weights_test.zig:96  test "Qwen tower weights: HF patch keeps the authored precedence when both namespaces exist"`.
    #[test]
    fn hf_patch_keeps_the_authored_precedence_when_both_namespaces_exist() {
        let dir = temp_dir("mixed");
        fixture::write(
            &dir,
            Options {
                hf: true,
                mixed: true,
                ..Options::default()
            },
        )
        .expect("fixture");
        run(&dir, None).expect("loads hf over mlx");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Upstream: `qwen_cuda_weights_test.zig:105  test "Qwen tower weights: every copy refusal and MLX retry release their host owners"`.
    #[test]
    fn every_copy_refusal_and_mlx_retry_release_their_host_owners() {
        for hf in [false, true] {
            let dir = temp_dir("copy-refusal");
            fixture::write(
                &dir,
                Options {
                    hf,
                    indexed: true,
                    ..Options::default()
                },
            )
            .expect("fixture");
            for i in 0..TENSORS.len() {
                let err = run(&dir, Some(i)).err().expect("copy must fail");
                assert!(matches!(err, Error::Sink(SinkErr::InjectedCopyFailure)));
            }
            run(&dir, None).expect("retry after refusals");
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// Upstream: `qwen_cuda_weights_test.zig:118  test "Qwen tower weights: allocation failures balance the fallback reader and transpose scratch"`.
    ///
    /// Skipped: Rust has no `FailingAllocator` equivalent here; the
    /// allocation-error walk is not reproducible without a custom global
    /// allocator. The copy-refusal path (which owns the same cleanup) is
    /// covered above.
    #[test]
    #[ignore = "upstream uses Zig's FailingAllocator; no Rust equivalent in this crate"]
    fn allocation_failures_balance_the_fallback_reader_and_transpose_scratch() {}
}
