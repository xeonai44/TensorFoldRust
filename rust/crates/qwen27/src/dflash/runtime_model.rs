//! A native draft model borrows target bindings and owns its checkpoint,
//! callback backend and committed context.
//!
//! Port of `zig/src/families/qwen27/dflash/runtime_model.zig` (143 lines)
//! — the drafter's model over the target's bindings. macOS-gated. The
//! target rides the port's raw-pointer bridge (upstream `*Target`); the
//! graph's 'static tensors carry the keep-open contract the module's load
//! names (the model owns the checkpoint through their life).

#![cfg(target_os = "macos")]

use tensorfold_core::checkpoint as host_ck;
use tensorfold_core::checkpoint_metal::Checkpoint;
use tensorfold_metal::{Buffer, MTLResourceOptions};
use tensorfold_safetensors::Tensor;

use crate::affine::Spec;
use crate::checkpoint as ck;
use crate::dflash::config;
use crate::dflash::operators::{self, Context, Mode, Preparation};
use crate::dflash::runtime_backend::Backend;
use crate::dflash::runtime_frame::Ref;
use crate::dflash::selector::{Options, Tree};
use crate::dflash::session::{Batch, Session};
use crate::dflash::weights;

/// Selected tree nodes (upstream runtime_model.zig:18 max_nodes), independent of
/// the unchanged 16-row drafter block.
pub const MAX_NODES: u32 = 63;
use crate::model::Model as Target;

/// Why the drafter refused (upstream runtime_model.zig's error set over
/// the shared one).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelError {
    DraftPreparationUnqualified,
    TargetBinding,
    BadAffine,
    MissingTensor,
    MissingConfig,
    ReadFailed,
    OpenFailed,
    BadCommittedTaps,
    BadDraftContext,
    BadRuntimeBlock,
    BadDraftOptions,
    BadDraftSelector,
    BadDraftCosts,
    DraftContextNotReady,
    EmptyAcceptedDraft,
    BadGpu,
}

impl std::fmt::Display for ModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            ModelError::DraftPreparationUnqualified => "the draft preparation is unqualified",
            ModelError::TargetBinding => "the drafter does not bind this target",
            ModelError::BadAffine => "the drafter's affine metadata is wrong",
            ModelError::MissingTensor => "the checkpoint has no tensor",
            ModelError::MissingConfig => "the drafter's config.json is missing",
            ModelError::ReadFailed => "the drafter's config.json refused to read",
            ModelError::OpenFailed => "the drafter's checkpoint refused to open",
            ModelError::BadCommittedTaps => "the committed taps are wrong",
            ModelError::BadDraftContext => "the draft's context walk is wrong",
            ModelError::BadRuntimeBlock => "the runtime block's size is wrong",
            ModelError::BadDraftOptions => "the draft's options are wrong",
            ModelError::BadDraftSelector => "the selector's options are wrong",
            ModelError::BadDraftCosts => "the draft costs are malformed",
            ModelError::DraftContextNotReady => "the draft's context is not ready",
            ModelError::EmptyAcceptedDraft => "the accepted draft is empty",
            ModelError::BadGpu => "the drafter's GPU walk refused",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for ModelError {}

fn options() -> MTLResourceOptions {
    MTLResourceOptions::StorageModeShared | MTLResourceOptions::HazardTrackingModeUntracked
}

/// The drafter's model (upstream runtime_model.zig:14  Model).
pub struct Model {
    pub checkpoint: Checkpoint,
    pub backend: Backend,
    pub graph: weights::Graph,
    pub session: Session,
    pub preparation: Preparation,
    pub tree_block: u32,
    pub pending: Buffer,
    pub committed_end: u64,
}

impl Model {
    /// The drafter's load (upstream runtime_model.zig:21  load). The
    /// target rides the port's raw-pointer bridge (upstream `*Target`).
    #[allow(clippy::not_unsafe_ptr_arg_deref)] // upstream's *Target signature
    pub fn load(target: *mut Target, dir: &str, mode: Mode) -> Result<Box<Model>, ModelError> {
        if mode == Mode::PythonQ4g64 {
            return Err(ModelError::DraftPreparationUnqualified);
        }
        let path = std::path::Path::new(dir).join("config.json");
        let text = std::fs::read(&path).map_err(|e| match e.kind() {
            std::io::ErrorKind::NotFound => ModelError::MissingConfig,
            _ => ModelError::ReadFailed,
        })?;
        let c = config::parse(&text).map_err(|_| ModelError::MissingConfig)?;
        let t = unsafe { &*target };
        if t.config.hidden != c.hidden as usize
            || t.config.vocab != c.vocab as usize
            || t.config.layers as u32 != c.target_layers
        {
            return Err(ModelError::TargetBinding);
        }
        let device = t.device.clone();
        let mut checkpoint = Checkpoint::init();
        let shards =
            host_ck::shard_files(std::path::Path::new(dir)).map_err(|_| ModelError::OpenFailed)?;
        for file in &shards {
            checkpoint
                .add_file(&device, &file.to_string_lossy(), "")
                .map_err(|_| ModelError::OpenFailed)?;
        }
        let backend = Backend::init(target, &checkpoint, c).map_err(|e| match e {
            crate::dflash::runtime_backend::BackendError::DraftPreparationUnqualified => {
                ModelError::DraftPreparationUnqualified
            }
            crate::dflash::runtime_backend::BackendError::BadDraftHead => ModelError::BadAffine,
            _ => ModelError::BadGpu,
        })?;
        let graph = load_graph(target, &backend, &checkpoint).map_err(|_| ModelError::BadAffine)?;
        let mut backend = backend;
        if mode == Mode::PreparedQ4Reference {
            backend
                .prepare()
                .map_err(|_| ModelError::DraftPreparationUnqualified)?;
        }
        let pending =
            device.buffer_with_options(c.window as usize * c.tap_width() as usize * 2, options());
        let session = Session::init(c, 1, 0).map_err(|_| ModelError::BadDraftContext)?;
        Ok(Box::new(Model {
            checkpoint,
            backend,
            graph,
            session,
            preparation: Preparation {
                mode,
                quantization_verified: mode == Mode::PreparedQ4Reference,
                default_proposal_parity: false,
                source_sha256: if mode == Mode::PreparedQ4Reference {
                    tensorfold_core::affine4::signature()
                } else {
                    [0; 32]
                },
            },
            tree_block: 16,
            pending,
            committed_end: 0,
        }))
    }

    /// The context's reset (upstream runtime_model.zig:66  reset).
    pub fn reset(&mut self) -> Result<(), ModelError> {
        if self.backend.failed || self.backend.frame.active() || self.backend.transaction.is_some()
        {
            return Err(ModelError::BadDraftContext);
        }
        self.backend.context = Context {
            cache: 1,
            begin: 0,
            end: 0,
        };
        self.backend.frame.clear_external();
        self.session =
            Session::init(self.graph.config, 1, 0).map_err(|_| ModelError::BadDraftContext)?;
        self.committed_end = 0;
        Ok(())
    }

    /// The target's committed taps into the pending ring (upstream
    /// runtime_model.zig:75  absorb).
    pub fn absorb(&mut self, taps: &Ref, rows: u32) -> Result<(), ModelError> {
        if self.backend.failed
            || self.backend.frame.active()
            || self.backend.transaction.is_some()
            || rows == 0
            || rows > 128
        {
            return Err(ModelError::BadCommittedTaps);
        }
        let stride = self.graph.config.tap_width() as usize * 2;
        let bytes = rows as usize * stride;
        if taps.off > taps.buf.len() || bytes > taps.buf.len() - taps.off {
            return Err(ModelError::BadCommittedTaps);
        }
        let end = self
            .committed_end
            .checked_add(rows as u64)
            .ok_or(ModelError::BadCommittedTaps)?;
        let window = self.graph.config.window as usize;
        let mut first = 0usize;
        while first < rows as usize {
            let slot = (self.committed_end as usize + first) % window;
            let count = (rows as usize - first).min(window - slot);
            self.pending.bytes_mut()[slot * stride..][..count * stride]
                .copy_from_slice(&taps.buf.bytes()[taps.off + first * stride..][..count * stride]);
            first += count;
        }
        self.committed_end = end;
        Ok(())
    }

    /// The pending taps' committed rows into the drafter's caches (upstream
    /// runtime_model.zig:91  flush).
    pub fn flush(&mut self) -> Result<(), ModelError> {
        if self.backend.failed
            || self.backend.frame.active()
            || self.backend.transaction.is_some()
            || self.committed_end == 0
            || self.session.context.end > self.committed_end
        {
            return Err(ModelError::BadDraftContext);
        }
        let window = self.graph.config.window as u64;
        let begin = self.committed_end.saturating_sub(window - 1);
        if self.session.context.end < begin {
            self.session.context = Context {
                cache: 1,
                begin,
                end: begin,
            };
            self.session.ready = false;
            self.backend.context = self.session.context;
        }
        let stride = self.graph.config.tap_width() as usize * 2;
        while self.session.context.end < self.committed_end {
            let first = self.session.context.end;
            let slot = (first % self.graph.config.window as u64) as usize;
            let rows = (self.committed_end - first)
                .min(128)
                .min(self.graph.config.window as u64 - slot as u64) as u32;
            let mut positions = [0u64; 128];
            for (i, position) in positions.iter_mut().enumerate().take(rows as usize) {
                *position = first + i as u64;
            }
            let view = self
                .backend
                .frame
                .borrow(
                    Ref {
                        buf: self.pending.clone(),
                        off: slot * stride,
                    },
                    rows,
                    self.graph.config.tap_width(),
                )
                .map_err(|_| ModelError::BadDraftContext)?;
            let graph = &self.graph;
            let preparation = &self.preparation;
            let backend = &mut self.backend as &mut dyn operators::Ops;
            let batch = Batch {
                values: view,
                positions: &positions[..rows as usize],
                layers: graph.config.taps,
                target_end: first + rows as u64,
            };
            self.session
                .absorb(backend, graph, preparation, &batch)
                .map_err(|_| ModelError::BadDraftContext)?;
        }
        Ok(())
    }

    /// The tree block's size (upstream runtime_model.zig:113
    /// setTreeBlock).
    pub fn set_tree_block(&mut self, block: u32) -> Result<(), ModelError> {
        if block == 0
            || block > 16
            || self.backend.failed
            || self.backend.frame.active()
            || self.backend.transaction.is_some()
        {
            return Err(ModelError::BadRuntimeBlock);
        }
        self.tree_block = block;
        Ok(())
    }

    /// The pending tokens' proposal tree (upstream runtime_model.zig:307
    /// propose).
    pub fn propose(&mut self, pending: u32, nodes: u32) -> Result<Tree, ModelError> {
        let options = Options {
            nodes,
            ..Options::default()
        };
        self.propose_options(pending, &options)
    }

    /// A costed tree grows siblings from the same masked block, then keeps
    /// the most useful prefix (upstream runtime_model.zig:311 proposeOptions).
    pub fn propose_options(
        &mut self,
        pending: u32,
        options: &Options<'_>,
    ) -> Result<Tree, ModelError> {
        let nodes = options.nodes;
        if self.backend.failed
            || self.backend.frame.active()
            || self.backend.transaction.is_some()
            || pending >= self.graph.config.vocab
            || nodes > MAX_NODES
            || self.tree_block == 0
            || self.tree_block > 16
        {
            return Err(ModelError::BadDraftOptions);
        }
        if self.committed_end == 0 {
            return Err(ModelError::DraftContextNotReady);
        }
        let block = self.tree_block.min(nodes + 1);
        if block < 2 {
            return Ok(Tree {
                tokens: Vec::new(),
                parents: Vec::new(),
                scores: Vec::new(),
            });
        }
        let window = self.graph.config.window as u64;
        let behind = self.committed_end - self.session.context.end;
        let slot = (self.session.context.end % self.graph.config.window as u64) as usize;
        if self.session.ready
            && behind > 0
            && behind <= 128
            && slot as u64 + behind <= self.graph.config.window as u64
            && self.session.context.end >= self.committed_end.saturating_sub(window - 1)
        {
            let rows = behind as u32;
            let mut positions = [0u64; 128];
            for (i, position) in positions.iter_mut().enumerate().take(rows as usize) {
                *position = self.session.context.end + i as u64;
            }
            let stride = self.graph.config.tap_width() as usize * 2;
            let view = self
                .backend
                .frame
                .borrow(
                    Ref {
                        buf: self.pending.clone(),
                        off: slot * stride,
                    },
                    rows,
                    self.graph.config.tap_width(),
                )
                .map_err(|_| ModelError::BadDraftContext)?;
            let graph = &self.graph;
            let preparation = &self.preparation;
            let backend = &mut self.backend as &mut dyn operators::Ops;
            let batch = Batch {
                values: view,
                positions: &positions[..rows as usize],
                layers: graph.config.taps,
                target_end: self.session.context.end + rows as u64,
            };
            return self
                .session
                .absorb_tree_block(backend, graph, preparation, &batch, pending, block, options)
                .map_err(map_draft);
        }
        self.flush().map_err(|_| ModelError::BadDraftContext)?;
        let first = self
            .session
            .first_draw()
            .map_err(|_| ModelError::DraftContextNotReady)?;
        let graph = &self.graph;
        let preparation = &self.preparation;
        let backend = &mut self.backend as &mut dyn operators::Ops;
        self.session
            .tree_block(backend, graph, preparation, pending, first, block, options)
            .map_err(map_draft)
    }
}

fn map_draft(e: operators::Error) -> ModelError {
    match e {
        operators::Error::BadDraftSelector => ModelError::BadDraftSelector,
        operators::Error::BadDraftCosts => ModelError::BadDraftCosts,
        _ => ModelError::BadDraftContext,
    }
}

/// The graph over the drafter's checkpoint with the target's bindings
/// (upstream runtime_model.zig:162  loadGraph).
fn load_graph(
    target: *mut Target,
    backend: &Backend,
    checkpoint: &Checkpoint,
) -> Result<weights::Graph, ModelError> {
    let t = unsafe { &*target };
    let prefix: &str = if t.checkpoint.has("language_model.model.embed_tokens.weight") {
        "language_model."
    } else {
        ""
    };
    let embed = binding(target, prefix, "model.embed_tokens")?;
    let head = binding(target, prefix, "lm_head")?;
    let names: Vec<&str> = checkpoint
        .tensors()
        .keys()
        .map(|s| leak_str(s.as_str()))
        .collect();
    let source = weights::Inventory { names: &names };
    weights::load_with(
        &|name| {
            let t = checkpoint
                .get(name)
                .map_err(|_| tensorfold_core::checkpoint::MissingTensor(name.to_string()))?;
            // Safety: the tensor's bytes ride the buffer's own memory and
            // the shape leaks once per name; the drafter owns the
            // checkpoint through the graph's life (the keep-open contract).
            let data = unsafe {
                std::slice::from_raw_parts((t.buffer.as_ptr() as *const u8).add(t.offset), t.bytes)
            };
            let shape: &'static [usize] = Box::leak(t.shape.clone().into_boxed_slice());
            Ok(Tensor {
                dtype: t.dtype,
                shape,
                data,
            })
        },
        &source,
        &backend.config,
        &embed,
        &head,
    )
    .map_err(|_| ModelError::BadAffine)
}

/// A name's leaked form for the inventory's borrowed slices (the strings
/// live in the checkpoint for the graph's life).
fn leak_str(s: &str) -> &'static str {
    // Safety: the checkpoint's names outlive the graph (the keep-open
    // contract above).
    unsafe { std::mem::transmute::<&str, &'static str>(s) }
}

/// The target's module binding (upstream runtime_model.zig:179  binding).
fn binding(
    target: *mut Target,
    prefix: &str,
    module: &str,
) -> Result<crate::checkpoint::Linear<'static>, ModelError> {
    let t = unsafe { &*target };
    let stem = format!("{prefix}{module}");
    let w_t = t
        .checkpoint
        .get(&format!("{stem}.weight"))
        .map_err(|_| ModelError::MissingTensor)?;
    let s_t = t
        .checkpoint
        .get(&format!("{stem}.scales"))
        .map_err(|_| ModelError::MissingTensor)?;
    let b_t = t
        .checkpoint
        .get(&format!("{stem}.biases"))
        .map_err(|_| ModelError::MissingTensor)?;
    let w =
        crate::dflash::target::word_view(Backend::cpu(&w_t)).map_err(|_| ModelError::BadAffine)?;
    let s = Backend::cpu(&s_t);
    let b = Backend::cpu(&b_t);
    let linear = ck::validate(
        w,
        Some(s),
        Some(b),
        Some(Spec {
            bits: 4,
            group_size: 64,
        }),
        t.config.vocab,
        t.config.hidden,
    )
    .map_err(|_| ModelError::BadAffine)?;
    // Safety: the target's checkpoint outlives the drafter's graph (the
    // keep-open contract above).
    Ok(unsafe {
        std::mem::transmute::<crate::checkpoint::Linear<'_>, crate::checkpoint::Linear<'static>>(
            linear,
        )
    })
}
