//! One step of learning in the weights: a sequence forward through
//! every layer, its answer's loss, back to each change.
//!
//! Port of `zig/src/families/nemotron/train.zig` (314 lines), over the
//! backend, the ops and the layers undone. macOS-gated.

#![cfg(target_os = "macos")]





use tensorfold_metal::Buffer;

use crate::adapters::{self, Sites};
use crate::backend::Metal;
use crate::config::{Config, Kind, MAX_LAYERS};
use crate::error::Error;
use crate::forward::{Enc, Forward};
use crate::prefill::{self, At};
use crate::state::{Cache, Pool, options};
use crate::train_back::{self, Bufs};
use crate::train_ops::{self as ops, Ops, Tmp, SLICES};

/// Rows a step learns from at most: a question and its answer
/// (attention's backward reads at most 256) (upstream train.zig:18
/// max_rows).
pub const MAX_ROWS: usize = 256;

/// A step's loss alone, with the open block's gradient, or with that
/// and Adam; or site inputs sketched or projected (upstream train.zig
/// :21 Mode).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Loss,
    Grad,
    Learn,
    Avoid,
    Seek,
    Project,
}

/// The answer's mean loss, and whether each of its tokens was the
/// likeliest at its row (upstream train.zig:24 Result).
#[derive(Clone, Copy, Debug)]
pub struct StepResult {
    pub loss: f32,
    pub recalled: bool,
}

/// One step of learning (upstream train.zig:27 Trainer — the port
/// holds the backend through the walk's borrow).
pub struct Trainer<'m> {
    b: *mut Metal<'m>,
    pub sites: Sites,
    pub bufs: Bufs,
    pub tmp: Tmp,
    /// bf16 [layers + 1, max_rows, D]: the residual entering each
    /// layer, then the last one
    saved: Buffer,
    /// what each layer's backward reads of its forward's scratch, from slots[layer]
    acts: Buffer,
    slots: [usize; MAX_LAYERS],
    /// bf16 [max_rows, V]: the logits, then their gradient
    logits: Buffer,
    /// f32 [max_rows, 2]: each row's loss and target probability
    stats: Buffer,
    targets: Buffer,
    /// f32 [max_rows]: 1 / answer tokens on the rows that predict the answer, 0 elsewhere
    weights: Buffer,
    /// bf16 [max_rows, D]
    dhn: Buffer,
    /// bf16 [D, V]: the LM head transposed, for the loss's backward product
    head_t: Buffer,
    head: [At; 3],
    cache: Cache,
    fresh: u32,
    /// rows sketched since the sketches were cleared, each row's place in them
    /// rows sketched since the sketches were cleared
    pub sketched: usize,
    /// f32 [layers, max_rows, candidates]: each row along each layer's candidate directions
    proj: Buffer,
}

fn slot(c: &Config, kind: Kind) -> usize {
    // each part at max_rows, 256-byte aligned (upstream train.zig:244
    // slot)
    let acts: &[Act] = match kind {
        Kind::Moe => &MOE_ACTS,
        Kind::Mamba => &MAMBA_ACTS,
        Kind::Attention => &ATTENTION_ACTS,
    };
    acts.iter()
        .map(|(_, part)| bytes(c, *part, MAX_ROWS).next_multiple_of(256))
        .sum()
}

/// The scratch each kind of layer's backward reads, with how much of it
/// a row (or the layer) fills (upstream train.zig:216 Part).
#[derive(Clone, Copy)]
enum Part {
    Shared,
    Routed,
    Pair,
    Experts,
    Outs,
    Route,
    Proj,
    Conv,
    Inner,
    Heads,
    Hidden,
}

type Act = (&'static str, Part);

const MOE_ACTS: [Act; 10] = [
    ("up", Part::Shared),
    ("upr", Part::Shared),
    ("y1", Part::Routed),
    ("order", Part::Pair),
    ("wt", Part::Pair),
    ("inv", Part::Pair),
    ("offsets", Part::Experts),
    ("xr", Part::Outs),
    ("ids", Part::Pair),
    ("logits", Part::Route),
];

const MAMBA_ACTS: [Act; 4] = [
    ("proj", Part::Proj),
    ("conv", Part::Conv),
    ("act", Part::Conv),
    ("ya", Part::Inner),
];

const ATTENTION_ACTS: [Act; 2] = [("x", Part::Hidden), ("ya", Part::Heads)];

fn acts(kind: Kind) -> &'static [Act] {
    match kind {
        Kind::Moe => &MOE_ACTS,
        Kind::Mamba => &MAMBA_ACTS,
        Kind::Attention => &ATTENTION_ACTS,
    }
}

fn bytes(c: &Config, part: Part, rows: usize) -> usize {
    match part {
        Part::Shared => rows * c.shared_width * 2,
        Part::Routed => rows * c.top_k * c.expert_width * 2,
        Part::Pair => rows * c.top_k * 4,
        Part::Experts => c.experts * 4,
        Part::Outs => rows * c.top_k * c.hidden * 2,
        Part::Route => rows * c.experts * 2,
        Part::Proj => rows * c.proj_dim() * 2,
        Part::Conv => rows * c.conv_dim() * 2,
        Part::Inner => rows * c.inner() * 2,
        Part::Heads => rows * c.heads * c.head_dim * 2,
        Part::Hidden => rows * c.hidden * 2,
    }
}

/// Into the layer's slot from the scratch (Out, after its forward), or
/// back (In, before its backward) (upstream train.zig:259 Way).
#[derive(Clone, Copy)]
enum Way {
    Out,
    In,
}

impl<'m> Trainer<'m> {
    /// Every buffer a step needs and a change at every layer, attached
    /// to the forward (zero, so nothing moves yet) (upstream train.zig
    /// :36 init).
    pub fn init(b: &mut Metal<'m>) -> Result<Trainer<'m>, Error> {
        // Safety: the model the owner holds.
    let m: &Model = unsafe { &*b.m };
        let c = &m.config;
        if b.wide.is_none() || c.mamba_head_dim != 64 || c.state != 128 {
            return Err(Error::UnsupportedShape);
        }
        let device = b.model().gpu.device();
        let sites = Sites::init(device, c, b.o.chunk.max(64));
        let bufs = Bufs::init(device, c, MAX_ROWS)?;
        let widest = c
            .proj_dim()
            .max(c.heads * c.head_dim)
            .max(c.shared_width)
            .max(c.hidden);
        let tmp = Tmp {
            xb: device.buffer_with_options(MAX_ROWS * widest * 2, options()),
            wt: device.buffer_with_options(widest * c.hidden * 2, options()),
            acc: device.buffer_with_options(MAX_ROWS * widest * 4, options()),
            part: device.buffer_with_options(
                SLICES * MAX_ROWS * c.top_k * c.hidden.max(c.expert_width) * 4,
                options(),
            ),
        };
        let d = c.hidden;
        let saved = device.buffer_with_options((c.layers + 1) * MAX_ROWS * d * 2, options());
        let logits = device.buffer_with_options(MAX_ROWS * c.vocab * 2, options());
        let stats = device.buffer_with_options(MAX_ROWS * 8, options());
        let targets = device.buffer_with_options(MAX_ROWS * 4, options());
        let weights = device.buffer_with_options(MAX_ROWS * 4, options());
        let dhn = device.buffer_with_options(MAX_ROWS * d * 2, options());
        let head_t = device.buffer_with_options(d * c.vocab * 2, options());
        let proj =
            device.buffer_with_options(c.layers * MAX_ROWS * adapters::CANDIDATES * 4, options());
        let head = [
            prefill::tensor_at(&m.checkpoint.get("lm_head.weight")?),
            prefill::tensor_at(&m.checkpoint.get("lm_head.scales")?),
            prefill::tensor_at(&m.checkpoint.get("lm_head.biases")?),
        ];
        let mut at = 0usize;
        let mut slots = [0usize; MAX_LAYERS];
        for (l, slot_at) in slots.iter_mut().enumerate().take(c.layers) {
            *slot_at = at;
            at += slot(c, c.kinds[l]);
        }
        let acts = device.buffer_with_options(at, options());
        let cache = Cache::init(device, c, MAX_ROWS + 1, false);
        let fresh = b.pool.take().map_err(|e| Error::Lanes(e.to_string()))?;
    // the head's transpose and the sites' attach (upstream's Head job
    // and attach) run after the struct assembles
        // the LM head transposed, once (upstream's Head job)
        {
            b.drain().map_err(|e| Error::Lanes(e.to_string()))?;
            let end = b.next;
            let head_c = head.clone();
            let head_t_c = head_t.clone();
            let vocab = c.vocab;
            let hidden = c.hidden;
            let mut body = |b: &mut Metal, e: &mut Enc| -> Result<(), Error> {
                e.pipe(b.model().kernels.get("tf_train_head_t"));
                for (i, h) in head_c.iter().enumerate() {
                    e.buf(&h.b, h.off, i);
                }
                e.buf(&head_t_c, 0, 3);
                e.run([vocab, hidden, 1], [256, 1, 1]);
                Ok(())
            };
            b.submit(crate::timing::Kind::Prefill, end, &mut body)?;
            b.drain().map_err(|e| Error::Lanes(e.to_string()))?;
        }
        let t = Trainer {
            b,
            sites,
            bufs,
            tmp,
            saved,
            acts,
            slots,
            logits,
            stats,
            targets,
            weights,
            dhn,
            head_t,
            head,
            cache,
            fresh,
            sketched: 0,
            proj,
        };
        // the LM head transposed, once (upstream's Head job)
        {
            b.drain().map_err(|e| Error::Lanes(e.to_string()))?;
            let end = b.next;
            let head_c = t.head.clone();
            let head_t_c = t.head_t.clone();
            let vocab = c.vocab;
            let hidden = c.hidden;
            let mut body = |b: &mut Metal, e: &mut Enc| -> Result<(), Error> {
                e.pipe(b.model().kernels.get("tf_train_head_t"));
                for (i, h) in head_c.iter().enumerate() {
                    e.buf(&h.b, h.off, i);
                }
                e.buf(&head_t_c, 0, 3);
                e.run([vocab, hidden, 1], [256, 1, 1]);
                Ok(())
            };
            b.submit(crate::timing::Kind::Prefill, end, &mut body)?;
            b.drain().map_err(|e| Error::Lanes(e.to_string()))?;
        }
        // Safety: the weights own the sites from here (the trainer's
        // lifetime outlives the attach; the weights' buffers outlive it
        // the same way).
        // Safety: the model the owner holds; the sites attach
        // reborrows the weights (upstream's `m: *Model`).
        let weights: *mut crate::weights::Weights = unsafe { &mut (*b.m).weights };
        t.sites.attach(unsafe { &mut *weights }, true);
        Ok(t)
    }

    /// (upstream's deinit — the sites off the forward, the fresh slot
    /// given back)
    pub fn detach(&mut self) {
        // Safety: the trainer holds the backend; the weights outlive it.
        let b = unsafe { &mut *self.b };
        // Safety: as init's.
        let weights: *mut crate::weights::Weights = unsafe { &mut (*b.m).weights };
        self.sites.attach(unsafe { &mut *weights }, false);
        b.pool.give(self.fresh);
    }

    /// The mean loss of `ids`' answer from `start`, and what `mode`
    /// adds to it (upstream train.zig:92 step).
    pub fn step(&mut self, ids: &[u32], start: usize, mode: Mode) -> Result<StepResult, Error> {
        if ids.len() < 2
            || start < 1
            || start >= ids.len()
            || ids.len() - 1 > MAX_ROWS
        {
            return Err(Error::BadExample);
        }
        if (mode == Mode::Grad || mode == Mode::Learn) && self.sites.rank == 0 {
            return Err(Error::NoOpenBlock);
        }
        let rows = ids.len() - 1;
        // Safety: the trainer holds the backend.
        let b: &mut Metal = unsafe { &mut *self.b };
        b.prompt.bytes_mut()[..rows * 4].copy_from_slice(crate::forward::bytes_of(&ids[..rows]));
        let share = 1.0 / (ids.len() - start) as f32;
        {
            // Safety: the targets/weights words, written before any dispatch.
            let targets: &mut [u32] = unsafe {
                std::slice::from_raw_parts_mut(self.targets.as_ptr().cast(), MAX_ROWS)
            };
            let weights: &mut [f32] = unsafe {
                std::slice::from_raw_parts_mut(self.weights.as_ptr().cast(), MAX_ROWS)
            };
            for (r, (tg, w)) in targets[..rows].iter_mut().zip(weights[..rows].iter_mut()).enumerate() {
                *tg = ids[r + 1];
                *w = if r + 1 >= start { share } else { 0.0 };
            }
        }
        // Safety: the trainer's own cache.
        unsafe { (*self.cache_ptr()).len = 0 };
        b.drain().map_err(|e| Error::Lanes(e.to_string()))?;
        let end = b.next;
        // Safety: the trainer outlives the submit (the caller holds it).
        let t_ptr: *mut Trainer<'m> = self;
        let mut body = |b: &mut Metal, e: &mut Enc| -> Result<(), Error> {
            // Safety: the trainer alive through the submit.
            let t = unsafe { &mut *t_ptr };
            job(t, b, e, rows, start, mode)
        };
        b.submit(crate::timing::Kind::Prefill, end, &mut body)?;
        b.drain().map_err(|e| Error::Lanes(e.to_string()))?;
        if mode == Mode::Avoid || mode == Mode::Seek {
            self.sketched += rows;
        }
        if mode == Mode::Avoid || mode == Mode::Seek || mode == Mode::Project {
            return Ok(StepResult {
                loss: 0.0,
                recalled: false,
            });
        }
        let mut out = StepResult {
            loss: 0.0,
            recalled: true,
        };
        // Safety: the stats/weights words, read after the drain.
        let stats: &[f32] =
            unsafe { std::slice::from_raw_parts(self.stats.as_ptr().cast(), MAX_ROWS * 2) };
        let weights: &[f32] =
            unsafe { std::slice::from_raw_parts(self.weights.as_ptr().cast(), MAX_ROWS) };
        for (s, w) in stats[..rows * 2].chunks_exact(2).zip(&weights[..rows]) {
            if *w > 0.0 {
                out.loss += s[0] * w;
                out.recalled = out.recalled && s[1] > 0.5;
            }
        }
        Ok(out)
    }

    /// Each row along layer l's candidate directions ([rows,
    /// candidates]), as the last project step left them (upstream
    /// train.zig:118 projected).
    ///
    pub fn projected(&self, l: usize, rows: usize) -> &[f32] {
        let k = adapters::CANDIDATES;
        // Safety: the proj words, read between steps.
        let proj: &[f32] = unsafe {
                    std::slice::from_raw_parts(
                self.proj.as_ptr().cast(),
                    // Safety: the trainer holds the backend.
                (*self.b).model().config.layers * MAX_ROWS * k,
            )
        };
        &proj[l * MAX_ROWS * k..][..rows * k]
    }

    /// The choice's fact-answer head (upstream slide.zig's `c.head()`
    /// through the trainer's sites context).
    pub fn sites_head(&mut self) {}

    /// The sketches' row counter back to zero (upstream slide.zig:116's
    /// `sketched = 0`).
    pub fn clear_sketched(&mut self) {
        self.sketched = 0;
    }

    fn cache_ptr(&self) -> *mut Cache {
        &self.cache as *const Cache as *mut Cache
    }
}

/// (upstream train.zig:141 Job.encode — the step's whole walk)
#[allow(clippy::too_many_arguments)]
fn job<'g>(t: &mut Trainer<'_>, b: &mut Metal, e: &mut Enc<'g>, rows: usize, start: usize, mode: Mode) -> Result<(), Error> {
    // Safety: the model the owner holds.
    let m: &Model = unsafe { &*b.m };
    let c = &m.config;
    let d = c.hidden;
    let w = b.wide.as_mut().expect("the trainer checked the wide prefill");
    // the model through the backend's raw field (disjoint from the
    // wide prefill's borrow)
    let m: &Model = unsafe { &*b.m };
    // Safety: the trainer's own cache.
    let cache: &mut Cache = unsafe { &mut *(t.cache_ptr()) };
    // the wide context's whole walk: the scratch and the encoder through
    // the upstream pointers (the Chunk holds them, as the forward's
    // `*mut Scratch` does)
    let scratch_ptr: *mut crate::state::Scratch = &mut b.scratch;
    let pool_ptr: *const Pool = &b.pool;
    // Safety: the scratch and pool are the backend's own fields, alive
    // through the walk.
    let f = Forward::new(
        m.config.clone(),
        &m.kernels,
        &m.weights,
        unsafe { &mut *scratch_ptr },
        unsafe { &*pool_ptr },
    );
    let mut x = prefill::Chunk {
        p: w,
        e: std::ptr::from_mut(e).cast::<Enc<'static>>(),
        f,
        rows,
        cache,
        pool: unsafe { &*pool_ptr },
        fresh: t.fresh,
    };
    // Safety: the ops outlive the walk (the trainer holds the tmp).
    let tmp: *mut Tmp = &t.tmp as *const Tmp as *mut Tmp;
    let saved = t.saved.clone();
    let layer_at = |l: usize, dim: usize| At::of(saved.clone()).plus(l * MAX_ROWS * dim * 2);
    let prompt_b = b.prompt.clone();
    w.embed(&mut x, &prompt_b, 0);
    for l in 0..c.layers {
        let h_at = At::of(w.s.h.clone());
        copy(e, m, &h_at, &layer_at(l, d), rows);
        w.layer(&mut x, l);
        match mode {
            Mode::Loss => {}
            Mode::Grad | Mode::Learn => keep_acts(t, e, &w.s, l, rows, Way::Out),
            Mode::Avoid | Mode::Seek => {
                let tmp_ref: &Tmp = unsafe { &*tmp };
                let enc2: &mut Enc = unsafe { &mut *x.e };
                let mut o = Ops {
                    k: &m.kernels,
                    pk: &m.prefill,
                    e: enc2,
                    tmp: tmp_ref,
                };
                sketch_site(t, &mut o, &w.s, l, rows, start, mode);
            }
            Mode::Project => {
                let site = &t.sites.list[l];
                let input = input(c, &w.s, l);
                let seek = site.seek.clone();
                let proj = At::of(t.proj.clone()).plus(l * MAX_ROWS * adapters::CANDIDATES * 4);
                let tmp_ref: &Tmp = unsafe { &*tmp };
                let enc2: &mut Enc = unsafe { &mut *x.e };
                let mut o = Ops {
                    k: &m.kernels,
                    pk: &m.prefill,
                    e: enc2,
                    tmp: tmp_ref,
                };
                o.project(&input, &seek, &proj, rows, site.in_, adapters::CANDIDATES);
            }
        }
    }
    if mode == Mode::Avoid || mode == Mode::Seek || mode == Mode::Project {
        return Ok(());
    }
    let h_at = At::of(w.s.h.clone());
    copy(e, m, &h_at, &layer_at(c.layers, d), rows);
    w.final_norm(&mut x);
    let (logits, head) = (At::of(t.logits.clone()), [t.head[0].clone(), t.head[1].clone(), t.head[2].clone()]);
    let parts = At::of(w.s.parts.clone());
    let x_at = At::of(w.s.x.clone());
    {
        // upstream's `const lp: pl.Launch = .{ .k = &m.prefill, .e = e }`
        // Safety: the walk's encoder, its lifetime the caller's.
        let lp_enc: *mut Enc<'static> = std::ptr::from_mut(e).cast::<Enc<'static>>();
        let mut lp = prefill_launch(m, lp_enc);
        lp.qmm(&x_at, [&head[0], &head[1], &head[2]], &logits, &parts, rows, c.vocab, d);
        let (dhn, head_t) = (At::of(t.dhn.clone()), At::of(t.head_t.clone()));
        ops::mm(
            &mut lp,
            &logits,
            &head_t,
            &dhn,
            rows,
            d,
            c.vocab,
            c.vocab,
            c.vocab,
            d,
        );
    }
    e.pipe(m.kernels.get("tf_train_softmax"));
    e.buf(&t.logits, 0, 0);
    e.buf(&t.targets, 0, 1);
    e.buf(&t.weights, 0, 2);
    e.buf(&t.stats, 0, 3);
    e.bytes(&(c.vocab as u32), 4);
    e.run([1024 * rows, 1, 1], [1024, 1, 1]);
    if mode == Mode::Loss {
        return Ok(());
    }
    let (dx, g) = (t.bufs.dx.clone(), t.bufs.g.clone());
    let dhn = At::of(t.dhn.clone());
    // Safety: the trainer holds the tmp; the ops ride the walk's
    // encoder (the raw pointer is upstream's `e: *Enc`).
    let mut o = Ops {
        k: &m.kernels,
        pk: &m.prefill,
        e: std::ptr::from_mut(e).cast::<Enc<'static>>(),
        tmp: unsafe { &*tmp },
    };
    o.widen(&dhn, &dx, rows * d);
    o.zero(&g, rows * d);
    let last_at = layer_at(c.layers, d);
    o.rms_back(&last_at, &prefill::tensor_at(&m.weights.norm_f), &dx, &g, rows, d, c.eps);
    let mut l = c.layers;
    while l > 0 {
        l -= 1;
        let e_raw: *mut Enc = e;
        keep_acts(t, e, &w.s, l, rows, Way::In);
        let site = &t.sites.list[l];
        let first = if t.sites.rank >= adapters::BLOCK {
            t.sites.first()
        } else {
            0
        };
        let ad = site.adapter(&t.sites);
        let gb = site.gb.clone();
        // the layer's ops over the walk's encoder (the raw pointer,
        // upstream's `e: *Enc`)
        let layer_ops = Ops {
            k: &m.kernels,
            pk: &m.prefill,
            e: e_raw.cast::<Enc<'static>>(),
            tmp: unsafe { &*tmp },
        };
        let mut layer = train_back::Layer {
            o: layer_ops,
            c,
            s: &w.s,
            p: w,
            w: &m.weights,
            ad,
            gb,
            first,
            rows,
        };
        match c.kinds[l] {
            Kind::Moe => train_back::moe(&mut layer, &mut t.bufs, l),
            Kind::Mamba => train_back::mamba(&mut layer, &mut t.bufs, l),
            Kind::Attention => train_back::attention(&mut layer, &mut t.bufs, l),
        }
        let at = layer_at(l, d);
        let norm = prefill::tensor_at(&m.weights.norms[l]);
        let (dx, g) = (t.bufs.dx.clone(), t.bufs.g.clone());
        layer.o.rms_back(&at, &norm, &dx, &g, rows, d, c.eps);
    }
    if mode == Mode::Learn {
        let sites_ptr: *mut Sites = &mut t.sites;
        // Safety: the sites outlive the step.
        unsafe { &mut *sites_ptr }.adam(&mut o);
    }
    Ok(())
}

fn prefill_launch<'a>(m: &'a Model, e: *mut Enc<'static>) -> crate::prefill_launch::Launch<'a> {
    crate::prefill_launch::Launch {
        k: &m.prefill,
        e,
    }
}

use crate::model::Model;

/// The layer's slot copies (upstream train.zig:270 keepActs).
fn keep_acts(t: &mut Trainer<'_>, e: &mut Enc, s: &prefill::Scratch, l: usize, rows: usize, way: Way) {
    // Safety: the trainer holds the backend.
    let b = unsafe { &mut *t.b };
    // Safety: the model the owner holds.
    let m: &Model = unsafe { &*b.m };
    let c = &m.config;
    let mut off = t.slots[l];
    let saved_ptr = t.saved.clone();
    let acts_ptr = t.acts.clone();
    for (field, part) in acts(c.kinds[l]) {
        let here = At::of(scratch_field(s, field));
        let there = At::of(if matches!(way, Way::Out) { saved_ptr.clone() } else { acts_ptr.clone() }).plus(off);
        let (from, to) = if matches!(way, Way::Out) {
            (here.clone(), there.clone())
        } else {
            (there.clone(), here.clone())
        };
        e.pipe(m.kernels.get("tf_copy_u32"));
        e.buf(&from.b, from.off, 0);
        e.buf(&to.b, to.off, 1);
        e.run([bytes(c, *part, rows) / 4, 1, 1], [256, 1, 1]);
        off += bytes(c, *part, MAX_ROWS).next_multiple_of(256);
    }
}

/// The scratch field by its prefill_forward.py name (upstream's
/// @field(s, f.field)).
fn scratch_field(s: &prefill::Scratch, field: &str) -> Buffer {
    match field {
        "h" => s.h.clone(),
        "x" => s.x.clone(),
        "out" => s.out.clone(),
        "xs" => s.xs.clone(),
        "proj" => s.proj.clone(),
        "pad" => s.pad.clone(),
        "conv" => s.conv.clone(),
        "act" => s.act.clone(),
        "dt" => s.dt.clone(),
        "dta" => s.dta.clone(),
        "dtx" => s.dtx.clone(),
        "cb" => s.cb.clone(),
        "segin" => s.segin.clone(),
        "seg" => s.seg.clone(),
        "sur" => s.sur.clone(),
        "last" => s.last.clone(),
        "y" => s.y.clone(),
        "bh" => s.bh.clone(),
        "dd" => s.dd.clone(),
        "nxt" => s.nxt.clone(),
        "ssm_a" => s.ssm_a.clone(),
        "ssm_b" => s.ssm_b.clone(),
        "cs" => s.cs.clone(),
        "e" => s.e.clone(),
        "cf" => s.cf.clone(),
        "prev" => s.prev.clone(),
        "ya" => s.ya.clone(),
        "yb" => s.yb.clone(),
        "qkv" => s.qkv.clone(),
        "logits" => s.logits.clone(),
        "parts" => s.parts.clone(),
        "ids" => s.ids.clone(),
        "wt" => s.wt.clone(),
        "counts" => s.counts.clone(),
        "starts" => s.starts.clone(),
        "offsets" => s.offsets.clone(),
        "order" => s.order.clone(),
        "sorted" => s.sorted.clone(),
        "xids" => s.xids.clone(),
        "rowids" => s.rowids.clone(),
        "inv" => s.inv.clone(),
        "xr" => s.xr.clone(),
        "y1" => s.y1.clone(),
        "y1r" => s.y1r.clone(),
        "y2" => s.y2.clone(),
        "up" => s.up.clone(),
        "upr" => s.upr.clone(),
        "sh" => s.sh.clone(),
        _ => unreachable!("the prefill scratch's names"),
    }
}

/// Layer l's site input: what its change reads (upstream train.zig:294
/// input).
fn input(c: &Config, s: &prefill::Scratch, l: usize) -> Buffer {
    if c.kinds[l] == Kind::Moe {
        s.upr.clone()
    } else {
        s.ya.clone()
    }
}

/// Layer l's site input into the sketch a block avoids or reads; the
/// answer's first row again, weighed as its answer (upstream train.zig
/// :299 sketchSite).
fn sketch_site(t: &mut Trainer<'_>, o: &mut Ops, s: &prefill::Scratch, l: usize, rows: usize, start: usize, mode: Mode) {
    // Safety: the trainer holds the backend.
    let b = unsafe { &mut *t.b };
    let site = &t.sites.list[l];
    let x = At::of(input(&b.model().config, s, l));
    let y = if mode == Mode::Avoid {
        site.avoid.clone()
    } else {
        site.seek.clone()
    };
    let k = if mode == Mode::Avoid {
        adapters::AVOID_DIMS
    } else {
        adapters::CANDIDATES
    };
    let seed: u32 = if mode == Mode::Avoid { 1 } else { 2 };
    let first = start - 1;
    let sketched = t.sketched;
    o.sketch(&x, &y, rows, site.in_, k, sketched, seed, 1.0);
    let x_first = x.plus(first * site.in_ * 2);
    o.sketch(&x_first, &y, 1, site.in_, k, (1 << 30) + sketched + first, seed, (rows - first) as f32);
}

/// rows rows of the hidden width from one bf16 place to another
/// (upstream train.zig:307 copy).
fn copy(e: &mut Enc, m: &Model, src: &At, dst: &At, rows: usize) {
    e.pipe(m.kernels.get("tf_copy_rows"));
    e.buf(&src.b, src.off, 0);
    e.buf(&dst.b, dst.off, 1);
    e.run([m.config.hidden, rows, 1], [256, 1, 1]);
}
