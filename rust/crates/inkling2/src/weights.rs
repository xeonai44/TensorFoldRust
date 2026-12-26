//! Inkling 2 Mini's text checkpoint on one device rank: every tensor in one
//! 256-byte-aligned device arena, shared by every loop visit.
//!
//! Port of `zig/src/families/inkling2/weights.zig` (246 lines), with the
//! checkpoint header/byte view and a mockable device-buffer trait so the HIP
//! adapter and its tests need no GPU.

use std::collections::BTreeSet;

use crate::config::{self, Config};
use crate::modelopt;
use crate::names::{dtype_size, Header};
use crate::nvfp4_dense::DType;
use crate::plan::{Plan, Precision};

/// The shared loader's refusals (upstream's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    HipFailed,
    MissingTensor,
    UnexpectedTensor,
    BadExperts,
    UnsupportedExpertFormat,
    Inkling2LoopRequired,
    UnsupportedQuant,
    UnusedCheckpointTensor,
    LoopWeightsOverflow,
    Inkling2NotCoreLayer,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::HipFailed => "HipFailed",
            Error::MissingTensor => "MissingTensor",
            Error::UnexpectedTensor => "UnexpectedTensor",
            Error::BadExperts => "BadExperts",
            Error::UnsupportedExpertFormat => "UnsupportedExpertFormat",
            Error::Inkling2LoopRequired => "Inkling2LoopRequired",
            Error::UnsupportedQuant => "UnsupportedQuant",
            Error::UnusedCheckpointTensor => "UnusedCheckpointTensor",
            Error::LoopWeightsOverflow => "LoopWeightsOverflow",
            Error::Inkling2NotCoreLayer => "Inkling2NotCoreLayer",
        })
    }
}

impl std::error::Error for Error {}

/// One private anonymous mapping, unmap on drop (the tests' reserved,
/// unreadable-sized checkpoint space).
#[derive(Debug)]
struct Mapped {
    ptr: *mut u8,
    len: usize,
}

impl Drop for Mapped {
    fn drop(&mut self) {
        // SAFETY: `ptr`/`len` are the exact mapping returned by `mmap` in
        // `Checkpoint::mapped`; unmapping once here is the matching release.
        unsafe {
            libc::munmap(self.ptr.cast(), self.len);
        }
    }
}

#[derive(Clone, Debug)]
enum Data {
    Owned(std::rc::Rc<Vec<u8>>),
    Mapped(std::rc::Rc<Mapped>),
}

impl Data {
    fn len(&self) -> usize {
        match self {
            Data::Owned(v) => v.len(),
            Data::Mapped(m) => m.len,
        }
    }

    fn slice(&self, begin: usize, end: usize) -> &[u8] {
        match self {
            Data::Owned(v) => &v[begin..end],
            Data::Mapped(m) => {
                // SAFETY: the mapped range is `len` readable-zero bytes; the
                // caller bounded `begin..end` to `len` and the returned slice's
                // lifetime is tied to this `&self`.
                unsafe { std::slice::from_raw_parts(m.ptr.add(begin), end - begin) }
            }
        }
    }
}

/// One loaded checkpoint as the host loader reads it: the header's tensor
/// spans over its mapped bytes, and the names already taken or deliberately
/// skipped.
///
/// Upstream: `core.Checkpoint`'s `expect`, `skip` and `unused`.
#[derive(Clone, Debug)]
pub struct Checkpoint {
    pub entries: Header,
    data: Data,
    used: BTreeSet<String>,
    skipped: Vec<String>,
}

impl Default for Checkpoint {
    fn default() -> Checkpoint {
        Checkpoint {
            entries: Header::new(),
            data: Data::Owned(std::rc::Rc::new(Vec::new())),
            used: BTreeSet::new(),
            skipped: Vec::new(),
        }
    }
}

impl Checkpoint {
    /// A checkpoint over `entries` whose tensor bytes live in `data` at each
    /// entry's `begin..end`.
    #[must_use]
    pub fn new(entries: Header, data: Vec<u8>) -> Checkpoint {
        Checkpoint {
            entries,
            data: Data::Owned(std::rc::Rc::new(data)),
            used: BTreeSet::new(),
            skipped: Vec::new(),
        }
    }

    /// A checkpoint over `entries` whose bytes are a private anonymous
    /// mapping of `len` bytes (no physical pages are committed until read);
    /// the fixture tests' mmap'd release space.
    ///
    /// # Panics
    /// When the platform's `mmap` refuses the range.
    #[must_use]
    pub fn mapped(entries: Header, len: usize) -> Checkpoint {
        // SAFETY: an anonymous private no-reserve mapping owned and unmapped
        // once by `Mapped`'s `Drop`; a failed map returns MAP_FAILED and is
        // refused below.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_NORESERVE,
                -1,
                0,
            )
        };
        assert!(ptr != libc::MAP_FAILED, "mmap of {len} bytes failed");
        Checkpoint {
            entries,
            data: Data::Mapped(std::rc::Rc::new(Mapped {
                ptr: ptr.cast(),
                len,
            })),
            used: BTreeSet::new(),
            skipped: Vec::new(),
        }
    }

    /// Marks every name starting with `prefix` as used: a part the loader
    /// leaves out on purpose (`core.Checkpoint.skip`).
    pub fn skip(&mut self, prefix: &str) {
        self.skipped.push(prefix.to_owned());
    }

    /// The tensor named `name`, marked used; its dtype and shape must match.
    ///
    /// Upstream: `core.Checkpoint.expect` (`checkpoint.zig:150`).
    ///
    /// # Errors
    /// [`Error::MissingTensor`] when absent, [`Error::UnexpectedTensor`]
    /// when its dtype or shape differs.
    pub fn expect(
        &mut self,
        name: &str,
        dtype: DType,
        shape: &[usize],
    ) -> Result<&[u8], Error> {
        let Some(entry) = self.entries.get(name) else {
            return Err(Error::MissingTensor);
        };
        let entry = entry.clone();
        if entry.dtype != dtype
            || entry.rank != shape.len()
            || entry.shape.as_slice() != shape
        {
            return Err(Error::UnexpectedTensor);
        }
        let mut expected = dtype_size(dtype);
        for d in shape {
            expected = expected.checked_mul(*d).ok_or(Error::UnexpectedTensor)?;
        }
        if entry.end < entry.begin
            || entry.end - entry.begin != expected as u64
            || entry.end as usize > self.data.len()
        {
            return Err(Error::UnexpectedTensor);
        }
        self.used.insert(name.to_owned());
        Ok(self.data.slice(entry.begin as usize, entry.end as usize))
    }

    /// A tensor's bytes by name without marking it used (the test fixture's
    /// source address).
    #[must_use]
    pub fn bytes(&self, name: &str) -> Option<&[u8]> {
        let entry = self.entries.get(name)?;
        if entry.end < entry.begin || entry.end as usize > self.data.len() {
            return None;
        }
        Some(self.data.slice(entry.begin as usize, entry.end as usize))
    }

    /// Names no `expect` took and no `skip` covered (the loader refuses a
    /// checkpoint with leftovers).
    ///
    /// Upstream: `core.Checkpoint.unused` (`checkpoint.zig:209`).
    #[must_use]
    pub fn unused(&self) -> usize {
        self.entries
            .keys()
            .filter(|k| {
                !self.used.contains(*k)
                    && !self.skipped.iter().any(|prefix| k.starts_with(prefix))
            })
            .count()
    }
}

/// One device allocation as the shared loader takes it: a device address,
/// its length, upload into an offset and free (`weights.zig`'s `Buffer`).
pub trait Buffer: Sized {
    fn base(&self) -> u64;
    fn len(&self) -> usize;
    #[must_use]
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Uploads `bytes` at `offset` within the allocation.
    ///
    /// # Errors
    /// The backend's failure.
    fn upload(&self, offset: usize, bytes: &[u8]) -> Result<(), Error>;
    fn free(&mut self);
}

/// A device that allocates the loader's arena (`hip.Runtime`'s allocation).
pub trait Device: Sized {
    type Buffer: Buffer;
    /// Allocates `len` bytes.
    ///
    /// # Errors
    /// The backend's failure.
    fn alloc(&self, len: usize) -> Result<Self::Buffer, Error>;
}

/// A loop controller's three gate matrices (`weights.zig` Controller).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Controller {
    pub down: u64,
    pub forget: u64,
    pub gain: u64,
}

/// One layer's attention tensor addresses (`weights.zig` Attention).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Attention {
    pub wq: u64,
    pub wk: u64,
    pub wv: u64,
    pub wr: u64,
    pub wo: u64,
    pub gate: u64,
    pub sink: u64,
    pub q_scale: u64,
    pub rel_scale: u64,
    pub rel_proj: u64,
    pub k_conv: u64,
    pub v_conv: u64,
    pub k_dynamic: u64,
    pub v_dynamic: u64,
    /// Sliding layers use entry zero for q, k and v. Global layers use the
    /// three separate norms.
    pub norms: [u64; 3],
}

/// One physical weight layer (`weights.zig` Layer). Controller order is q,
/// k, v and MLP, matching the loop's message layout.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Layer {
    pub attn: Attention,
    pub attn_conv: u64,
    pub mlp_norm: u64,
    pub mlp_conv: u64,
    pub router: u64,
    pub router_bias: u64,
    pub experts: modelopt::Layer,
    pub controllers: [Controller; 4],
}

/// The device addresses of every text tensor (`weights.zig` Weights).
#[derive(Clone, Debug)]
pub struct Weights<B: Buffer> {
    pub c: Config,
    pub p: Plan,
    pub embed: u64,
    pub embed_norm: u64,
    pub norm: u64,
    pub unembed: u64,
    pub output_query: u64,
    pub attn_queries: Vec<u64>,
    pub mlp_queries: Vec<u64>,
    pub cross_qm: u64,
    pub cross_kv: u64,
    pub layers: Vec<Layer>,
    pub buffers: Vec<B>,
    pub bytes: usize,
}

impl<B: Buffer> Weights<B> {
    /// Frees every arena, in allocation order.
    pub fn deinit(&mut self) {
        for b in &mut self.buffers {
            b.free();
        }
        self.buffers.clear();
        self.layers.clear();
        self.attn_queries.clear();
        self.mlp_queries.clear();
    }
}

/// The arena bump allocator (`weights.zig` Loader).
pub struct Loader<'a, B: Buffer> {
    pub w: &'a mut Weights<B>,
    pub arena: B,
    pub used: usize,
}

impl<B: Buffer> Loader<'_, B> {
    /// Aligns `len` into the arena and returns its device address.
    ///
    /// Upstream: `weights.zig:100  pub fn alloc`.
    ///
    /// # Errors
    /// [`Error::LoopWeightsOverflow`] past the arena.
    pub fn alloc(&mut self, len: usize) -> Result<u64, Error> {
        let at = self.used.div_ceil(256) * 256;
        let end = at.checked_add(len).ok_or(Error::LoopWeightsOverflow)?;
        if end > self.arena.len() {
            return Err(Error::LoopWeightsOverflow);
        }
        self.used = end;
        self.w.bytes += len;
        Ok(self.arena.base() + at as u64)
    }

    /// Allocates and uploads `bytes`.
    ///
    /// Upstream: `weights.zig:109  pub fn put`.
    pub fn put(&mut self, bytes: &[u8]) -> Result<u64, Error> {
        let p = self.alloc(bytes.len())?;
        self.arena
            .upload((p - self.arena.base()) as usize, bytes)?;
        Ok(p)
    }

    /// Expects a named tensor and uploads it.
    ///
    /// Upstream: `weights.zig:115  pub fn tensor`.
    pub fn tensor(
        &mut self,
        ck: &mut Checkpoint,
        name: &str,
        dtype: DType,
        dims: &[usize],
    ) -> Result<u64, Error> {
        let bytes = ck.expect(name, dtype, dims)?;
        self.put(bytes)
    }

    /// The layer's two stored input projections, its format from the plan.
    ///
    /// Upstream: `weights.zig:91  pub fn experts`.
    pub fn experts(
        &mut self,
        ck: &mut Checkpoint,
        c: &Config,
        p: &Plan,
        i: u32,
        out: &mut Layer,
    ) -> Result<(), Error> {
        let format = match p.layers[i as usize].precision {
            Precision::Nvfp4 => modelopt::Format::Nvfp4,
            Precision::Mxfp8 => modelopt::Format::Mxfp8,
            _ => return Err(Error::UnsupportedExpertFormat),
        };
        let prefix = format!("model.llm.layers.{i}.mlp.experts.");
        out.experts = modelopt::load(
            self,
            ck,
            &prefix,
            format,
            c.text.experts as usize,
            c.text.hidden as usize,
            c.text.expert_inter as usize,
        )?;
        Ok(())
    }
}

/// The arena's size: every text tensor's bytes, each rounded up to the
/// loader's 256-byte alignment.
///
/// Upstream: `weights.zig:125  pub fn checkpointBytes`.
///
/// # Errors
/// [`Error::LoopWeightsOverflow`] on arithmetic overflow.
pub fn checkpoint_bytes(ck: &Checkpoint) -> Result<usize, Error> {
    let mut total: usize = 0;
    for (name, entry) in &ck.entries {
        if !name.starts_with("model.llm.") {
            continue;
        }
        let len = (entry.end - entry.begin) as usize;
        let padded = len.div_ceil(256) * 256;
        total = total.checked_add(padded).ok_or(Error::LoopWeightsOverflow)?;
    }
    Ok(total)
}

fn controllers(
    loader: &mut Loader<'_, impl Buffer>,
    ck: &mut Checkpoint,
    c: &config::Text,
    i: u32,
    rank: u32,
    out: &mut [Controller; 4],
) -> Result<(), Error> {
    let h = c.hidden as usize;
    let rank = rank as usize;
    for (role, g) in ["attn", "k", "v", "mlp"].into_iter().zip(out.iter_mut()) {
        let p = format!("model.llm.layers.{i}.controllers.{role}");
        let down_name = format!("{p}.down_weight");
        let forget_name = format!("{p}.forget_weight");
        let gain_name = format!("{p}.gain_weight");
        let down = loader.tensor(ck, &down_name, DType::BF16, &[rank, 2 * h])?;
        let forget = loader.tensor(ck, &forget_name, DType::BF16, &[h, rank])?;
        let gain = loader.tensor(ck, &gain_name, DType::BF16, &[h, rank])?;
        *g = Controller {
            down,
            forget,
            gain,
        };
    }
    Ok(())
}

/// Load every text tensor, including all four controller triplets and both
/// cross-pass query matrices.
///
/// Upstream: `weights.zig:154  pub fn load`.
///
/// # Errors
/// The loop/configuration admission, checkpoint expectation, arena overflow
/// and unused-tensor refusals.
pub fn load<D: Device>(
    device: &D,
    ck: &mut Checkpoint,
    c: &Config,
    p: Plan,
) -> Result<Weights<D::Buffer>, Error> {
    if c.text.loop_.is_none() {
        return Err(Error::Inkling2LoopRequired);
    }
    if c.quant != config::Quant::ModeloptNvfp4 {
        return Err(Error::UnsupportedQuant);
    }
    for layer in &p.layers[..c.text.layers as usize] {
        match layer.precision {
            Precision::Nvfp4 | Precision::Mxfp8 => {}
            _ => return Err(Error::UnsupportedExpertFormat),
        }
    }
    let total = checkpoint_bytes(ck)?;
    let arena = device.alloc(total.max(256))?;
    let mut w = Box::new(Weights {
        c: *c,
        p,
        embed: 0,
        embed_norm: 0,
        norm: 0,
        unembed: 0,
        output_query: 0,
        attn_queries: Vec::new(),
        mlp_queries: Vec::new(),
        cross_qm: 0,
        cross_kv: 0,
        layers: Vec::new(),
        buffers: Vec::new(),
        bytes: 0,
    });
    let plan = w.p.clone();
    let fill_result = {
        let mut loader = Loader {
            w: &mut w,
            arena,
            used: 0,
        };
        match fill(&mut loader, ck, c, &plan) {
            Ok(()) => {
                let Loader { w: _, arena, .. } = loader;
                w.buffers.push(arena);
                Ok(())
            }
            Err(err) => {
                loader.arena.free();
                Err(err)
            }
        }
    };
    fill_result?;
    Ok(*w)
}

/// Shared tensor traversal; the backend owns optional expert formats and
/// their cleanup.
///
/// Upstream: `weights.zig:179  pub fn fill`.
///
/// # Errors
/// The checkpoint expectation, expert-format and unused-tensor refusals.
pub fn fill(
    loader: &mut Loader<'_, impl Buffer>,
    ck: &mut Checkpoint,
    c: &Config,
    plan: &Plan,
) -> Result<(), Error> {
    let h = c.text.hidden as usize;
    let layers = c.text.layers as usize;
    loader.w.layers = vec![Layer::default(); layers];
    loader.w.attn_queries = vec![0; layers];
    loader.w.mlp_queries = vec![0; layers];

    let embed = loader.tensor(
        ck,
        "model.llm.embed.weight",
        DType::BF16,
        &[c.text.vocab as usize, h],
    )?;
    let embed_norm = loader.tensor(
        ck,
        "model.llm.embed_norm.weight",
        DType::BF16,
        &[h],
    )?;
    let norm = loader.tensor(ck, "model.llm.norm.weight", DType::BF16, &[h])?;
    let unembed = loader.tensor(
        ck,
        "model.llm.unembed.weight",
        DType::BF16,
        &[c.text.vocab as usize, h],
    )?;
    let output_query = loader.tensor(
        ck,
        "model.llm.attn_res.output_query",
        DType::F32,
        &[h],
    )?;
    let lp = c.text.loop_.ok_or(Error::Inkling2LoopRequired)?;
    let core_rows = 2 * (lp.core_end - lp.core_start) as usize;
    let cross_qm = loader.tensor(
        ck,
        "model.llm.middle_cycle_cross_pass_queries",
        DType::F32,
        &[core_rows, h],
    )?;
    let cross_kv = loader.tensor(
        ck,
        "model.llm.middle_cycle_cross_pass_kv_queries",
        DType::F32,
        &[core_rows, h],
    )?;
    loader.w.embed = embed;
    loader.w.embed_norm = embed_norm;
    loader.w.norm = norm;
    loader.w.unembed = unembed;
    loader.w.output_query = output_query;
    loader.w.cross_qm = cross_qm;
    loader.w.cross_kv = cross_kv;

    for k in 0..layers {
        let i = k as u32;
        let hd = c.text.heads(i);
        let q = hd.q as usize * hd.dim as usize;
        let kv = hd.kv as usize * hd.dim as usize;
        let conv = config::CONV_TAPS as usize;
        let d_rel = c.text.d_rel as usize;
        let extent = c.text.extent(i) as usize;
        let mlp_q = loader.tensor(
            ck,
            &format!("model.llm.attn_res.mlp_queries.{i}"),
            DType::F32,
            &[h],
        )?;
        loader.w.mlp_queries[k] = mlp_q;
        let attn_q = if i == 0 {
            0
        } else if config::is_global(i) {
            let name = format!("model.llm.attn_res.attn_queries.{}", i - 1);
            loader.tensor(ck, &name, DType::F32, &[3, h])?
        } else {
            let name = format!("model.llm.attn_res.attn_queries.{}", i - 1);
            loader.tensor(ck, &name, DType::F32, &[h])?
        };
        loader.w.attn_queries[k] = attn_q;

        let p = format!("model.llm.layers.{i}");
        let bf = DType::BF16;
        let mut attn = Attention {
            wq: loader.tensor(ck, &format!("{p}.attn.wq_du.weight"), bf, &[q, h])?,
            wk: loader.tensor(ck, &format!("{p}.attn.wk_dv.weight"), bf, &[kv, h])?,
            wv: loader.tensor(ck, &format!("{p}.attn.wv_dv.weight"), bf, &[kv, h])?,
            wr: loader.tensor(
                ck,
                &format!("{p}.attn.wr_du.weight"),
                bf,
                &[hd.q as usize * d_rel, h],
            )?,
            wo: loader.tensor(ck, &format!("{p}.attn.wo_ud.weight"), bf, &[h, q])?,
            gate: loader.tensor(ck, &format!("{p}.attn.gate_attn.weight"), bf, &[q, h])?,
            sink: loader.tensor(
                ck,
                &format!("{p}.attn.attn_sink_proj.weight"),
                bf,
                &[hd.q as usize, h],
            )?,
            q_scale: loader.tensor(
                ck,
                &format!("{p}.attn.q_l2_clip.scale"),
                bf,
                &[hd.q as usize, hd.dim as usize],
            )?,
            rel_scale: loader.tensor(
                ck,
                &format!("{p}.attn.rel_l2_clip.scale"),
                bf,
                &[hd.q as usize, d_rel],
            )?,
            rel_proj: loader.tensor(
                ck,
                &format!("{p}.attn.rel_logits_proj.proj"),
                bf,
                &[d_rel, extent],
            )?,
            k_conv: 0,
            v_conv: 0,
            k_dynamic: 0,
            v_dynamic: 0,
            norms: [0; 3],
        };
        if config::is_global(i) {
            for (j, kind) in ["k", "v"].into_iter().enumerate() {
                let conv_p = loader.tensor(
                    ck,
                    &format!("{p}.attn.{kind}_sconv.static_w"),
                    bf,
                    &[conv, kv],
                )?;
                let dyn_p = loader.tensor(
                    ck,
                    &format!("{p}.attn.{kind}_sconv.weight_proj"),
                    bf,
                    &[hd.kv as usize * conv, h],
                )?;
                if j == 0 {
                    attn.k_conv = conv_p;
                    attn.k_dynamic = dyn_p;
                } else {
                    attn.v_conv = conv_p;
                    attn.v_dynamic = dyn_p;
                }
                attn.norms[j + 1] = loader.tensor(
                    ck,
                    &format!("{p}.{kind}_input_norm.weight"),
                    bf,
                    &[h],
                )?;
            }
            attn.norms[0] = loader.tensor(
                ck,
                &format!("{p}.q_input_norm.weight"),
                bf,
                &[h],
            )?;
        } else {
            let k_conv = loader.tensor(
                ck,
                &format!("{p}.attn.k_sconv.weight"),
                bf,
                &[kv, 1, conv],
            )?;
            let v_conv = loader.tensor(
                ck,
                &format!("{p}.attn.v_sconv.weight"),
                bf,
                &[kv, 1, conv],
            )?;
            attn.k_conv = k_conv;
            attn.v_conv = v_conv;
            let shared_norm = loader.tensor(
                ck,
                &format!("{p}.attn_norm.weight"),
                bf,
                &[h],
            )?;
            attn.norms = [shared_norm; 3];
        }
        let attn_conv = loader.tensor(
            ck,
            &format!("{p}.attn_sconv.weight"),
            bf,
            &[h, 1, conv],
        )?;
        let mlp_norm = loader.tensor(ck, &format!("{p}.mlp_norm.weight"), bf, &[h])?;
        let mlp_conv = loader.tensor(
            ck,
            &format!("{p}.mlp_sconv.weight"),
            bf,
            &[h, 1, conv],
        )?;
        let router = loader.tensor(
            ck,
            &format!("{p}.mlp.gate.weight"),
            bf,
            &[c.text.experts as usize, h],
        )?;
        let router_bias = loader.tensor(
            ck,
            &format!("{p}.mlp.gate.bias"),
            DType::F32,
            &[c.text.experts as usize],
        )?;
        let mut layer = Layer {
            attn,
            attn_conv,
            mlp_norm,
            mlp_conv,
            router,
            router_bias,
            experts: modelopt::Layer::default(),
            controllers: [Controller::default(); 4],
        };
        loader.experts(ck, c, plan, i, &mut layer)?;
        if i >= lp.core_start && i < lp.core_end {
            let mut cs = [Controller::default(); 4];
            controllers(loader, ck, &c.text, i, lp.gate_rank, &mut cs)?;
            layer.controllers = cs;
        }
        loader.w.layers[k] = layer;
    }
    if ck.unused() != 0 {
        return Err(Error::UnusedCheckpointTensor);
    }
    Ok(())
}

/// A core layer's two cross-pass query rows in each matrix, as the loop's
/// messages read them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Queries {
    pub qm: u64,
    pub kv: u64,
}

/// Rows `2j` and `2j + 1` of both cross-pass query matrices, `j` the layer's
/// place in the core.
///
/// Upstream: `hip_weights.zig:47  pub fn crossQueries`.
///
/// # Errors
/// [`Error::Inkling2NotCoreLayer`] for a layer outside the core or a config
/// without the loop.
pub fn cross_queries<B: Buffer>(w: &Weights<B>, layer: u32) -> Result<Queries, Error> {
    let lp = w.c.text.loop_.ok_or(Error::Inkling2NotCoreLayer)?;
    if layer < lp.core_start || layer >= lp.core_end {
        return Err(Error::Inkling2NotCoreLayer);
    }
    let row = 2 * u64::from(layer - lp.core_start) * u64::from(w.c.text.hidden) * 4;
    Ok(Queries {
        qm: w.cross_qm + row,
        kv: w.cross_kv + row,
    })
}
