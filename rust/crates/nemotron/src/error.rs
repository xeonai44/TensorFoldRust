//! The family's errors, one set as Zig's anyerror flows them.
//!
//! Every error name the nemotron modules raise, with the CUDA runtime's
//! carried through `Cuda` — upstream's error unions have no boundary
//! between the family's refusals and the driver's.

use tensorfold_cuda::Error as CudaError;

#[derive(Debug)]
pub enum Error {
    Cuda(CudaError),
    /// config.json is missing a field or holds a non-integer where an
    /// integer belongs.
    BadConfig,
    NotNemotronH,
    UnsupportedBlock,
    /// A quantization block the native kernels do not read (not MLX
    /// affine at the checkpoint's width).
    UnsupportedQuantization,
    MixedQuantization,
    /// The shapes differ from the kernels built for Nemotron 3.5
    /// Lightning 30B-A3B.
    UnsupportedShapes,
    BoltNeedsRowKernels,
    DraftIdPastVocabulary,
    DraftIdsNotTiled,
    /// A norm row wider than the kernel's threads.
    RowTooWide,
    RouterTooWide,
    ScanShape,
    AttentionShape,
    /// Our keyed kernel takes the greedy rule only.
    KeyedRule,
    /// The decode plan kernel's fixed bounds exceeded.
    PlanTooWide,
    /// A tensor the loader did not expect (rank, dtype or shape).
    UnexpectedTensor,
    SharedExpertWidth,
    /// A tensor larger than a checkpoint-read slot.
    TensorLargerThanSlot,
    /// A page-locked slot that came back unaligned.
    UnalignedPinnedSlot,
    /// The checkpoint's read-side failures, carried from direct_io.
    FileNotFound,
    /// A carveout refusal, its own text.
    Carveout(String),
    UnusedCheckpointTensors,
    UnusedMtpTensors,
    NoMtpHead,
    /// Every lesson block's ranks are in use (upstream adapters.zig:140
    /// error.LearnedChangeFull).
    LearnedChangeFull,
    /// The Metal checkpoint's read-side failures, carried through
    /// (upstream's error propagation through learned.zig).
#[cfg(target_os = "macos")]
    CkTensor(tensorfold_core::checkpoint_metal::Error),
    /// A lesson's shard write failed (upstream learned.zig's bake).
    ShardEdit(tensorfold_core::shard_edit::ShardEditError),
    /// The model's GPU is absent (upstream model.zig's device open).
    NoMetalDevice,
    /// The checkpoint's time-step limits the kernels do not read
    /// (upstream model.zig:42 error.UnsupportedTimeStepLimit).
    UnsupportedTimeStepLimit,
    /// The weights' load failed (upstream model.zig's loadWeights).
#[cfg(target_os = "macos")]
    WeightsLoad(crate::weights::LoadError),
    /// The model folder's shard list failed (upstream shards.shardFiles).
    ShardFiles(String),
    /// The frag layout check failed (upstream frags.check's error).
#[cfg(target_os = "macos")]
    Frags(tensorfold_core::frags::FragsError),
    /// The simdgroup-attention check failed (upstream
    /// simd_attention.check).
#[cfg(target_os = "macos")]
    SimdAttention(crate::simd_attention::Error),
    /// A command buffer failed (upstream error.GpuFailed).
    GpuFailed,
    /// A shared verify took more than one tree, or a sampled tree
    /// (upstream backend.zig's verify refusals).
    PositionsNotAChain,
    SharedTreesNotBuilt,
    SampledTreesNotBuilt,
    /// The keep call had nothing to hold (upstream backend.zig:450
    /// error.NothingToKeep).
    NothingToKeep,
    /// The backend carries no draft head (upstream backend.zig:475
    /// error.NoDraftHead).
    NoDraftHead,
    /// A shared round's rows passed the scratch's (upstream
    /// backend.zig:74 error.BatchTooWide).
    BatchTooWide,
    /// The snapshot's copy did not fill its bytes (upstream
    /// snapshot.zig:66 error.SnapshotSize).
    SnapshotSize,
    /// The stream is not at the snapshot's step (upstream
    /// snapshot.zig:73 error.SnapshotOutOfStep).
    SnapshotOutOfStep,
    /// The GPU rounds draft greedy streams only (upstream gpu_round.zig
    /// :283 error.GreedyDraftsOnly).
    GreedyDraftsOnly,
    /// The trainer's shape the walks do not read (upstream train.zig:37
    /// error.UnsupportedShape).
    UnsupportedShape,
    /// The step's ids out of shape (upstream train.zig:93
    /// error.BadExample).
    BadExample,
    /// A step's loss went non-finite (upstream slide.zig:270
    /// error.NonfiniteStep).
    NonfiniteStep,
    /// `more` without a lesson's opened block (upstream slide.zig:111
    /// error.NothingToContinue).
    NothingToContinue,
    /// The lesson's examples out of shape (upstream slide.zig:101
    /// error.ExampleTooLong).
    ExampleTooLong,
    /// The step wants an open block and none is (upstream train.zig:95
    /// error.NoOpenBlock).
    NoOpenBlock,
    /// The probe's snapshot never landed (upstream learned_prompts.zig
    /// :92 error.SnapshotOutOfStep).
    ProbeOutOfStep,
    /// The lanes' prefill refused (the probe's own error set through
    /// the backend).
    Prefill(String),
    /// The snapshot's head does not match the stream's (upstream
    /// snapshot.zig:85 error.SnapshotLayout).
    SnapshotLayout,
    /// The lane core's own failures, carried (upstream's error set
    /// through the backend vtable).
    Lanes(String),
    /// The lessons' linear algebra failed (upstream slide.zig's
    /// choice.refit).
#[cfg(target_os = "macos")]
    Subspace(crate::subspace::SubspaceError),
    /// The queue's fence refused (upstream fence.zig's init).
    LanesFence(&'static str),
    /// The prompt pass restores; the store's restore call refuses
    /// (upstream snapshot.zig:119 error.BackendRestores).
    BackendRestores,
    BadSegments,
    ContextUnsupported,
    EmptyPrompt,
    BadReuse,
    ContextFull,
    BadWindow,
    WindowTooWide,
    BadKeep,
    Cancelled,
    BadDraftRequest,
    UnknownStream,
    PromptTooLong,
    NoSuchToken,
    EmptyPath,
    NoFirstToken,
    NoFirstRow,
    TreesNotBuilt,
    NotPipelined,
    NotAtMark,
    Backend(String),
    HeatBands,
    /// A checkpoint name that does not exist, its text.
    MissingTensor(String),
    BufferTooSmall,
    ReadFailed,
    EndOfFile,
    /// A kernel library or pipeline that failed to compile, its message.
    KernelCompile(String),
    /// The runtime compiler refuses the packed kernels' uint4b_format and
    /// no prebuilt metallib was built.
    PrebuiltMetallibMissing,
}

#[cfg(target_os = "macos")]
impl From<tensorfold_core::checkpoint_metal::Error> for Error {
    fn from(e: tensorfold_core::checkpoint_metal::Error) -> Error {
        Error::CkTensor(e)
    }
}

impl From<tensorfold_core::shard_edit::ShardEditError> for Error {
    fn from(e: tensorfold_core::shard_edit::ShardEditError) -> Error {
        Error::ShardEdit(e)
    }
}

#[cfg(target_os = "macos")]
impl From<crate::subspace::SubspaceError> for Error {
    fn from(e: crate::subspace::SubspaceError) -> Error {
        Error::Subspace(e)
    }
}

#[cfg(target_os = "macos")]
impl From<crate::weights::LoadError> for Error {
    fn from(e: crate::weights::LoadError) -> Error {
        Error::WeightsLoad(e)
    }
}

#[cfg(target_os = "macos")]
impl From<tensorfold_core::frags::FragsError> for Error {
    fn from(e: tensorfold_core::frags::FragsError) -> Error {
        Error::Frags(e)
    }
}

#[cfg(target_os = "macos")]
impl From<crate::simd_attention::Error> for Error {
    fn from(e: crate::simd_attention::Error) -> Error {
        Error::SimdAttention(e)
    }
}

impl From<crate::config::Error> for Error {
    fn from(e: crate::config::Error) -> Error {
        match e {
            crate::config::Error::BadConfig => Error::BadConfig,
            crate::config::Error::NotNemotronH => Error::NotNemotronH,
            crate::config::Error::UnsupportedBlock => Error::UnsupportedBlock,
            crate::config::Error::UnsupportedQuantization => Error::UnsupportedQuantization,
            crate::config::Error::MixedQuantization => Error::MixedQuantization,
            crate::config::Error::UnsupportedShapes => Error::UnsupportedShapes,
            crate::config::Error::BoltNeedsRowKernels => Error::BoltNeedsRowKernels,
        }
    }
}

impl From<tensorfold_core::checkpoint::MissingTensor> for Error {
    fn from(e: tensorfold_core::checkpoint::MissingTensor) -> Error {
        Error::MissingTensor(e.0)
    }
}

impl From<tensorfold_core::checkpoint::UnexpectedTensor> for Error {
    fn from(e: tensorfold_core::checkpoint::UnexpectedTensor) -> Error {
        Error::MissingTensor(e.0)
    }
}

impl From<tensorfold_core::checkpoint::CheckpointError> for Error {
    fn from(e: tensorfold_core::checkpoint::CheckpointError) -> Error {
        Error::MissingTensor(tensorfold_core::checkpoint::MissingTensor::from(e).0)
    }
}

/// The Linux carveout's own refusals; off Linux the host-only
/// Carveout refuses with the driver's error (carried by `Cuda`).
#[cfg(target_os = "linux")]
impl From<tensorfold_cuda::CarveoutError> for Error {
    fn from(e: tensorfold_cuda::CarveoutError) -> Error {
        // Upstream: the carveout's refusals flow as anyerror through
        // the state layer; the port keeps their text.
        Error::Carveout(e.to_string())
    }
}

impl From<tensorfold_core::heat::HeatError> for Error {
    fn from(e: tensorfold_core::heat::HeatError) -> Error {
        use tensorfold_core::heat::HeatError;
        match e {
            HeatError::HeatBands => Error::HeatBands,
            HeatError::Cancelled => Error::Cancelled,
            _ => Error::Cuda(tensorfold_cuda::Error::Invalid),
        }
    }
}

impl From<crate::uring::EnterError> for Error {
    fn from(_: crate::uring::EnterError) -> Error {
        Error::ReadFailed
    }
}

impl From<tensorfold_core::direct_io::ReadError> for Error {
    fn from(e: tensorfold_core::direct_io::ReadError) -> Error {
        use tensorfold_core::direct_io::ReadError;
        match e {
            ReadError::FileNotFound => Error::FileNotFound,
            ReadError::BufferTooSmall => Error::BufferTooSmall,
            ReadError::ReadFailed => Error::ReadFailed,
            ReadError::EndOfFile => Error::EndOfFile,
        }
    }
}

impl From<CudaError> for Error {
    fn from(e: CudaError) -> Error {
        Error::Cuda(e)
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Cuda(e) => write!(f, "{e}"),
            Error::BadConfig => write!(f, "config.json does not hold this field"),
            Error::NotNemotronH => write!(f, "not a Nemotron-H checkpoint"),
            Error::UnsupportedBlock => write!(f, "a block kind the loader does not read"),
            Error::UnsupportedQuantization => {
                write!(f, "the native Nemotron kernels read MLX affine checkpoints")
            }
            Error::MixedQuantization => write!(f, "the checkpoint quantizes at mixed widths"),
            Error::BoltNeedsRowKernels => write!(
                f,
                "the Puzzle runs on the row kernels only"
            ),
            Error::UnsupportedShapes => write!(
                f,
                "this Nemotron-H's shapes differ from the kernels built for Nemotron 3.5 Lightning 30B-A3B"
            ),
            Error::DraftIdPastVocabulary => write!(f, "a draft id is past the vocabulary"),
            Error::DraftIdsNotTiled => write!(f, "the draft ids are not a multiple of 64"),
            Error::RowTooWide => write!(f, "the norm row is too wide for the kernel"),
            Error::RouterTooWide => write!(f, "the router is too wide for the kernel"),
            Error::ScanShape => write!(f, "the scan's shapes are not what the kernel serves"),
            Error::AttentionShape => write!(f, "the attention shapes are not what the kernel serves"),
            Error::KeyedRule => write!(f, "our keyed kernel takes the greedy rule"),
            Error::PlanTooWide => write!(f, "the plan kernel's bounds are exceeded"),
            Error::UnexpectedTensor => write!(f, "a tensor the loader did not expect"),
            Error::SharedExpertWidth => write!(f, "the shared expert's width is unexpected"),
            Error::TensorLargerThanSlot => write!(f, "the tensor is larger than a read slot"),
            Error::UnalignedPinnedSlot => write!(f, "the page-locked slot is unaligned"),
            Error::FileNotFound => write!(f, "the file does not open"),
            Error::Carveout(text) => write!(f, "{text}"),
            Error::UnusedCheckpointTensors => {
                write!(f, "the checkpoint holds tensors the loader never read")
            }
            Error::UnusedMtpTensors => {
                write!(f, "the MTP head holds tensors the loader never read")
            }
            Error::MissingTensor(name) => write!(f, "checkpoint has no tensor {name}"),
            Error::NoMtpHead => write!(f, "the checkpoint carries no MTP head"),
            Error::LearnedChangeFull => write!(f, "every lesson block's ranks are in use"),
#[cfg(target_os = "macos")]
            Error::CkTensor(e) => write!(f, "{e}"),
            Error::ShardEdit(e) => write!(f, "{e}"),
            Error::NoMetalDevice => write!(f, "no Metal device"),
            Error::UnsupportedTimeStepLimit => {
                write!(f, "the checkpoint's time-step limits the kernels do not read")
            }
#[cfg(target_os = "macos")]
            Error::WeightsLoad(e) => write!(f, "{e}"),
            Error::ShardFiles(text) => write!(f, "{text}"),
#[cfg(target_os = "macos")]
            Error::Frags(e) => write!(f, "{e}"),
#[cfg(target_os = "macos")]
            Error::SimdAttention(e) => write!(f, "{e}"),
            Error::GpuFailed => write!(f, "a command buffer failed"),
            Error::PositionsNotAChain => write!(f, "a window's positions are not a chain"),
            Error::SharedTreesNotBuilt => write!(f, "trees verify one stream a round"),
            Error::SampledTreesNotBuilt => write!(f, "a sampled stream's window is a chain"),
            Error::NothingToKeep => write!(f, "the stream holds nothing to keep"),
            Error::NoDraftHead => write!(f, "the backend carries no draft head"),
            Error::BatchTooWide => write!(f, "the shared round's rows passed the scratch's"),
            Error::SnapshotSize => write!(f, "a snapshot's copy did not fill its bytes"),
            Error::SnapshotOutOfStep => write!(f, "the stream is not at the snapshot's step"),
            Error::GreedyDraftsOnly => write!(f, "the GPU rounds draft greedy streams only"),
            Error::UnsupportedShape => write!(f, "the model's shape the trainer does not read"),
            Error::BadExample => write!(f, "the step's ids are out of shape"),
            Error::NonfiniteStep => write!(f, "a step's loss went non-finite"),
            Error::NothingToContinue => write!(f, "more without a lesson's opened block"),
            Error::ExampleTooLong => write!(f, "the lesson's examples are out of shape"),
            Error::NoOpenBlock => write!(f, "the step wants an open block and none is"),
            Error::ProbeOutOfStep => write!(f, "the probe's snapshot never landed"),
            Error::Prefill(e) => write!(f, "{e}"),
            Error::SnapshotLayout => write!(f, "the snapshot's head does not match the stream's"),
            Error::Lanes(e) => write!(f, "{e}"),
#[cfg(target_os = "macos")]
            Error::Subspace(e) => write!(f, "{e:?}"),
            Error::LanesFence(e) => write!(f, "{e}"),
            Error::BackendRestores => write!(f, "the prompt pass restores, before its first chunk"),
            Error::BadSegments => write!(f, "the segment count is out of range"),
            Error::ContextUnsupported => write!(f, "no captured kernel covers this context"),
            Error::EmptyPrompt => write!(f, "the prompt is empty"),
            Error::BadReuse => write!(f, "the state does not resume at this point"),
            Error::ContextFull => write!(f, "the prompt does not fit the context"),
            Error::BadWindow => write!(f, "the window is out of range"),
            Error::WindowTooWide => write!(f, "the window's rows are too wide"),
            Error::BadKeep => write!(f, "the keep is out of range"),
            Error::Cancelled => write!(f, "the request was cancelled"),
            Error::BadDraftRequest => write!(f, "the draft request is out of range"),
            Error::UnknownStream => write!(f, "the backend does not hold this stream"),
            Error::PromptTooLong => write!(f, "the prompt does not leave room for the reply"),
            Error::NoSuchToken => write!(f, "no drawn token at that handle"),
            Error::EmptyPath => write!(f, "a window kept nothing"),
            Error::NoFirstToken => write!(f, "the draft request has no first token"),
            Error::NoFirstRow => write!(f, "the stream has no first logprob row"),
            Error::TreesNotBuilt => write!(f, "the backend does not build trees"),
            Error::NotPipelined => write!(f, "the backend does not pipeline"),
            Error::NotAtMark => write!(f, "the engine does not stand at that mark"),
            Error::Backend(text) => write!(f, "{text}"),
            Error::HeatBands => write!(f, "the heat bands are not a pair"),
            Error::BufferTooSmall => write!(f, "the buffer is too small for the read"),
            Error::ReadFailed => write!(f, "the read failed"),
            Error::EndOfFile => write!(f, "the read ran past the end of the file"),
            Error::KernelCompile(text) => write!(f, "{text}"),
            Error::PrebuiltMetallibMissing => write!(
                f,
                "no prebuilt packed metallib: this runtime compiler refuses uint4b_format"
            ),
        }
    }
}

impl std::error::Error for Error {}
