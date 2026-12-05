//! GLM-5.3-Flash's weights in the Python family's layout (stacked
//! projections and experts, repacked mixes), read by parallel preads.
//!
//! Port of `zig/src/families/glm/weights.zig` (537 lines). The port's `Ref`
//! is the canonical one (`core::moe_route::Ref`, the shape upstream names
//! here at weights.zig:7, with `at`/`addr`).
//!
//! One port seam, noted in place: upstream's `Weights` owns its buffers and
//! holds refs into them in one struct; the port cannot (the refs would
//! borrow the owner), so [`WeightsStore`] owns the buffers and
//! [`Weights`] borrows — the engine holds the pair, like the state's
//! `Arena` and its `State`/`Scratch`.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;

pub use tensorfold_core::moe_route::Ref; // upstream weights.zig:7 — the family names it from here
use tensorfold_core::paced_read;
use tensorfold_core::DType;
use tensorfold_metal::{Buffer, Gpu};

use crate::config::{Config, Kind, MAX_LAYERS};
use crate::weights_fix::{self, Fix, Src, Transform};

/// Upstream: weights.zig:73  `prefix`.
const PREFIX: &str = "model.language_model.";

/// A 4-bit affine matrix in groups of 64: w [n, k/8] u32, s and b [n, k/64]
/// bf16 (stacked: [e, n, ...]).
///
/// Upstream: weights.zig:21  Q4.
#[derive(Clone, Copy)]
pub struct Q4<'a> {
    pub w: Ref<'a>,
    pub s: Ref<'a>,
    pub b: Ref<'a>,
    pub n: u32,
    pub k: u32,
}

impl Q4<'_> {
    /// Upstream: `wBytes`.
    pub const fn w_bytes(n: usize, k: usize) -> usize {
        n * k / 2
    }

    /// Upstream: `sBytes`.
    pub const fn s_bytes(n: usize, k: usize) -> usize {
        n * (k / 64) * 2
    }
}

/// Upstream: weights.zig:37  Hc.
#[derive(Clone, Copy)]
pub struct Hc<'a> {
    pub fnp: Ref<'a>,
    pub base: Ref<'a>,
    pub scale: Ref<'a>,
}

/// Upstream: weights.zig:39  Kda.
#[derive(Clone, Copy)]
pub struct Kda<'a> {
    pub in_proj: Q4<'a>,
    pub f_b: Q4<'a>,
    pub g_b: Q4<'a>,
    pub o_proj: Q4<'a>,
    pub conv_w: Ref<'a>,
    pub a_log: Ref<'a>,
    pub a: Ref<'a>,
    pub dt_bias: Ref<'a>,
    pub o_norm: Ref<'a>,
}

/// Upstream: weights.zig:41  Mla (igate packed as a router).
#[derive(Clone, Copy)]
pub struct Mla<'a> {
    pub x_proj: Q4<'a>,
    pub qr_proj: Q4<'a>,
    pub kv_b: Q4<'a>,
    pub o_proj: Q4<'a>,
    pub q_norm: Ref<'a>,
    pub kv_norm: Ref<'a>,
    pub k_norm_w: Ref<'a>,
    pub k_norm_b: Ref<'a>,
    pub ape: Ref<'a>,
    pub igate: Ref<'a>,
}

/// Upstream: weights.zig:43  Dense.
#[derive(Clone, Copy)]
pub struct Dense<'a> {
    pub gate_up: Q4<'a>,
    pub down: Q4<'a>,
}

/// Upstream: weights.zig:45  Moe.
#[derive(Clone, Copy)]
pub struct Moe<'a> {
    pub router: Ref<'a>,
    pub bias: Ref<'a>,
    pub gate: Q4<'a>,
    pub up: Q4<'a>,
    pub down: Q4<'a>,
    pub sh_gate_up: Q4<'a>,
    pub sh_down: Q4<'a>,
}

/// Upstream: weights.zig:51  `attn: union(cfg.Kind)`.
#[derive(Clone, Copy)]
pub enum Attn<'a> {
    Kda(Kda<'a>),
    Mla(Mla<'a>),
}

/// Upstream: weights.zig:52  `mlp: union(enum)`.
#[derive(Clone, Copy)]
pub enum Mlp<'a> {
    Dense(Dense<'a>),
    Moe(Moe<'a>),
}

/// Upstream: weights.zig:47  Layer.
#[derive(Clone, Copy)]
pub struct Layer<'a> {
    /// attention's and the MLP's hyper-connections (none on the MTP layer)
    pub hc: Option<[Hc<'a>; 2]>,
    pub in_norm: Ref<'a>,
    pub post_norm: Ref<'a>,
    pub attn: Attn<'a>,
    pub mlp: Mlp<'a>,
}

/// Upstream: weights.zig:55  Mtp.
#[derive(Clone, Copy)]
pub struct Mtp<'a> {
    pub eh_proj: Q4<'a>,
    pub enorm: Ref<'a>,
    pub hnorm: Ref<'a>,
    pub norm: Ref<'a>,
}

/// Upstream: weights.zig:57  Weights — the backbone's layers, then the MTP
/// layer at index `c.layers` (the slots between are placeholders; upstream
/// leaves them `undefined`).
pub struct Weights<'a> {
    pub layers: Vec<Layer<'a>>,
    pub mtp: Option<Mtp<'a>>,
    pub embed: Q4<'a>,
    pub head: Q4<'a>,
    pub norm: Ref<'a>,
    pub bytes: usize,
}

/// The buffers a load fills (upstream: `Weights.buffers`; the port's owner
/// half of the split).
pub struct WeightsStore<'d> {
    gpu: &'d Gpu,
    /// Boxed: pushing must never move a buffer a live `Ref` points at.
    #[allow(clippy::vec_box)]
    buffers: RefCell<Vec<Box<Buffer>>>,
    bytes: Cell<usize>,
    /// The dry plan's take anchor (upstream's `undefined` id): a 16-byte
    /// buffer the plan never reads and never counts.
    dry_anchor: Cell<Option<*const Buffer>>,
}

impl<'d> WeightsStore<'d> {
    pub fn new(gpu: &'d Gpu) -> WeightsStore<'d> {
        WeightsStore {
            gpu,
            buffers: RefCell::new(Vec::new()),
            bytes: Cell::new(0),
            dry_anchor: Cell::new(None),
        }
    }

    fn anchor(&self) -> *const Buffer {
        if let Some(p) = self.dry_anchor.get() {
            return p;
        }
        let b = self.gpu.buffer_with_options(16, Gpu::shared_untracked());
        let mut buffers = self.buffers.borrow_mut();
        buffers.push(Box::new(b));
        let p = &**buffers.last().unwrap() as *const Buffer;
        self.dry_anchor.set(Some(p));
        p
    }

    /// The bytes every `begin` handed out (upstream's `w.bytes`).
    pub fn bytes(&self) -> usize {
        self.bytes.get()
    }
}

/// Why a load refused. Upstream's error set: `MissingTensor`,
/// `UnexpectedTensor`, `OpenFailed`, `UnsupportedDType`, `RankTooHigh`,
/// `BadSafetensors`, `ShortRead`, `TransformFailed`.
#[derive(Debug)]
pub enum Error {
    MissingTensor,
    UnexpectedTensor,
    OpenFailed,
    UnsupportedDtype,
    RankTooHigh,
    BadSafetensors,
    ShortRead,
    TransformFailed,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::MissingTensor => "the checkpoint has no tensor",
            Error::UnexpectedTensor => "a tensor is not what the kernels read",
            Error::OpenFailed => "a shard would not open",
            Error::UnsupportedDtype => "an unsupported dtype",
            Error::RankTooHigh => "a tensor's rank is too high",
            Error::BadSafetensors => "bad safetensors",
            Error::ShortRead => "a read ran short",
            Error::TransformFailed => "a transform failed",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for Error {}

impl From<tensorfold_safetensors::Error> for Error {
    fn from(e: tensorfold_safetensors::Error) -> Error {
        use tensorfold_safetensors::Error as E;
        match e {
            E::UnsupportedDType => Error::UnsupportedDtype,
            E::RankTooHigh => Error::RankTooHigh,
            _ => Error::BadSafetensors,
        }
    }
}

/// One copy: a shard's span into GPU memory (the destination as an address
/// so it crosses the read threads).
struct Copy {
    shard: u32,
    off: u64,
    len: u64,
    dst: usize,
}

// Safety: the destination is a distinct weights-buffer span; one worker
// writes it, nothing else touches it until the pool joins.
unsafe impl Send for Copy {}
unsafe impl Sync for Transform {}

/// The loader: every tensor's place, the takes, the copies and transforms.
///
/// Upstream: weights.zig:84  Loader.
struct Loader<'a, 'd> {
    store: &'a WeightsStore<'d>,
    c: &'a Config,
    dir: &'a str,
    names: HashMap<String, Src>,
    shards: Vec<String>,
    copies: Vec<Copy>,
    transforms: Vec<Transform>,
    dry: bool, // plan and check only: no buffers, no reads
    mtp: Option<Mtp<'a>>,
    // the buffer being filled and its next free byte (the raw target is
    // stable: the store's boxes never move)
    cur: Option<*const Buffer>,
    cur_len: usize,
    cur_at: usize,
}

impl<'a, 'd> Loader<'a, 'd> {
    fn new(store: &'a WeightsStore<'d>, dir: &'a str, c: &'a Config, dry: bool) -> Loader<'a, 'd> {
        Loader {
            store,
            c,
            dir,
            names: HashMap::new(),
            shards: Vec::new(),
            copies: Vec::new(),
            transforms: Vec::new(),
            dry,
            mtp: None,
            cur: None,
            cur_len: 0,
            cur_at: 0,
        }
    }

    /// Upstream: weights.zig:101  `src` — a tensor's place, refused by name.
    fn src(&self, name: &str) -> Result<Src, Error> {
        self.names.get(name).copied().ok_or_else(|| {
            eprintln!("glm: the checkpoint has no tensor {name}");
            Error::MissingTensor
        })
    }

    /// Upstream: weights.zig:110  `expect` — dtype and shape, refused with
    /// both sides named.
    fn expect(s: Src, name: &str, dtype: DType, shape: &[usize]) -> Result<(), Error> {
        if s.dtype == dtype
            && s.rank == shape.len() as u8
            && s.shape[..s.rank as usize] == *shape
        {
            return Ok(());
        }
        eprintln!(
            "glm: {} is {:?} {:?}; the kernels read {:?} {:?}",
            name,
            s.dtype,
            &s.shape[..s.rank as usize],
            dtype,
            shape
        );
        Err(Error::UnexpectedTensor)
    }

    /// A new buffer of `len` bytes that the next `take`s fill.
    ///
    /// Upstream: weights.zig:117  `begin`.
    fn begin(&mut self, len: usize) -> Result<(), Error> {
        if self.dry {
            // the plan's takes point at the anchor (upstream hands back an
            // undefined id); they are never dereferenced
            self.cur = Some(self.store.anchor());
        } else {
            let b = self.store.gpu.buffer_with_options(len.max(16), Gpu::shared_untracked());
            let mut cur = self.store.buffers.borrow_mut();
            cur.push(Box::new(b));
            self.cur = Some(&**cur.last().unwrap() as *const Buffer);
        }
        self.cur_len = len;
        self.cur_at = 0;
        self.store.bytes.set(self.store.bytes.get() + len);
        Ok(())
    }

    /// Upstream: weights.zig:129  `take` — the bump, 256-aligned, over the
    /// current buffer.
    fn take(&mut self, len: usize) -> Ref<'a> {
        let at = self.cur_at;
        self.cur_at = (at + len).next_multiple_of(256);
        if self.cur_at > self.cur_len {
            panic!("glm: a weights buffer of {} bytes is too small for {}", self.cur_len, self.cur_at);
        }
        let buf = self
            .cur
            .unwrap_or_else(|| panic!("glm: a take of {len} outside a buffer"));
        // SAFETY: the store's boxes live past the load and never move; in
        // dry mode the take's addresses are never dereferenced.
        Ref { buf: unsafe { &*buf }, off: at }
    }

    /// Upstream: weights.zig:136  `copyTo`.
    fn copy_to(&mut self, s: Src, dst: Ref<'a>) -> Result<(), Error> {
        if self.dry {
            return Ok(());
        }
        // SAFETY: the destination span is this take's own, nothing in
        // flight during a load.
        let at = unsafe { dst.addr() } as usize;
        self.copies.push(Copy { shard: s.shard, off: s.off, len: s.len, dst: at });
        Ok(())
    }

    /// A tensor as stored (bf16 norms, fp32 biases), checked.
    ///
    /// Upstream: weights.zig:142  `plain`.
    fn plain(&mut self, name: &str, dtype: DType, shape: &[usize]) -> Result<Ref<'a>, Error> {
        let s = self.src(name)?;
        Self::expect(s, name, dtype, shape)?;
        let r = self.take(s.len as usize);
        self.copy_to(s, r)?;
        Ok(r)
    }

    /// Upstream: weights.zig:151  `fixed` — a transform's destination.
    fn fixed(&mut self, s: Src, bytes: usize, fix: Fix) -> Result<Ref<'a>, Error> {
        let r = self.take(bytes);
        if !self.dry {
            // SAFETY: this take's own span, written by one transform worker.
            let dst = unsafe { r.addr() };
            self.transforms.push(Transform::new(s, dst, bytes, fix));
        }
        Ok(r)
    }

    /// 4-bit projections that read one input, stacked by rows in order;
    /// each part checked [n_i, k].
    ///
    /// Upstream: weights.zig:158  `q4`.
    fn q4(&mut self, k: usize, base: &str, parts: &[&str], ns: &[usize]) -> Result<Q4<'a>, Error> {
        let los = vec![0; parts.len()];
        self.q4_rows(k, base, parts, &los, ns, ns, 1)
    }

    /// 4-bit rows [lo, lo + n) of each part stored [all, k], stacked; room
    /// for `pad`-row tiles.
    ///
    /// Upstream: weights.zig:164  `q4Rows`.
#[allow(clippy::too_many_arguments)] // upstream's shape
    fn q4_rows(
        &mut self,
        k: usize,
        base: &str,
        parts: &[&str],
        los: &[usize],
        ns: &[usize],
        alls: &[usize],
        pad: usize,
    ) -> Result<Q4<'a>, Error> {
        let mut n: usize = 0;
        for &x in ns {
            n += x;
        }
        let room = n.next_multiple_of(pad);
        let out = Q4 {
            w: self.take(Q4::w_bytes(room, k)),
            s: self.take(Q4::s_bytes(room, k)),
            b: self.take(Q4::s_bytes(room, k)),
            n: n as u32,
            k: k as u32,
        };
        let mut row: usize = 0;
        for (pi, ((p, &lo), &rows)) in parts.iter().zip(los).zip(ns).enumerate() {
            let comps = ["weight", "scales", "biases"];
            let all = alls[pi];
            for (j, comp) in comps.iter().enumerate() {
                let nm = format!("{base}{p}.{comp}");
                let s = self.names.get(&nm).copied().ok_or_else(|| {
                    eprintln!("glm: the checkpoint has no tensor {nm}");
                    Error::MissingTensor
                })?;
                Self::expect(
                    s,
                    &nm,
                    if j == 0 { DType::U32 } else { DType::BF16 },
                    &[all, if j == 0 { k / 8 } else { k / 64 }],
                )?;
                let row_bytes: usize = if j == 0 { k / 2 } else { k / 64 * 2 };
                let dst = match j {
                    0 => out.w.at(Q4::w_bytes(row, k)),
                    1 => out.s.at(Q4::s_bytes(row, k)),
                    _ => out.b.at(Q4::s_bytes(row, k)),
                };
                self.copy_to(
                    Src {
                        shard: s.shard,
                        off: s.off + (lo * row_bytes) as u64,
                        len: (rows * row_bytes) as u64,
                        dtype: s.dtype,
                        shape: s.shape,
                        rank: s.rank,
                    },
                    dst,
                )?;
            }
            row += rows;
        }
        Ok(out)
    }

    /// One 4-bit matrix stored [n, k_all]: its input columns [lo, lo + k)
    /// (TP2: o_proj over one Mac's heads).
    ///
    /// Upstream: weights.zig:192  `q4Cols`.
    fn q4_cols(
        &mut self,
        base: &str,
        n: usize,
        k_all: usize,
        lo: usize,
        k: usize,
    ) -> Result<Q4<'a>, Error> {
        let out = Q4 {
            w: self.take(Q4::w_bytes(n, k)),
            s: self.take(Q4::s_bytes(n, k)),
            b: self.take(Q4::s_bytes(n, k)),
            n: n as u32,
            k: k as u32,
        };
        let comps = ["weight", "scales", "biases"];
        for (j, comp) in comps.iter().enumerate() {
            let nm = format!("{base}.{comp}");
            let s = self.names.get(&nm).copied().ok_or(Error::MissingTensor)?;
            Self::expect(
                s,
                &nm,
                if j == 0 { DType::U32 } else { DType::BF16 },
                &[n, if j == 0 { k_all / 8 } else { k_all / 64 }],
            )?;
            let row_all: usize = if j == 0 { k_all / 2 } else { k_all / 64 * 2 };
            let span: [usize; 2] = if j == 0 {
                [lo / 2, k / 2]
            } else {
                [lo / 64 * 2, k / 64 * 2]
            };
            if !self.dry {
                let dst = match j {
                    0 => out.w,
                    1 => out.s,
                    _ => out.b,
                };
                // SAFETY: this take's own span.
                let ptr = unsafe { dst.addr() };
                self.transforms.push(Transform {
                    src: s,
                    dst: ptr,
                    dst_len: if j == 0 { Q4::w_bytes(n, k) } else { Q4::s_bytes(n, k) },
                    fix: Fix::Cols,
                    extra: [None; 3],
                    arg: [row_all, span[0], span[1]],
                });
            }
        }
        Ok(out)
    }

    /// Elements [lo, lo + n) of a vector stored with `all` elements of
    /// `size` bytes (TP2: one Mac's heads).
    ///
    /// Upstream: weights.zig:210  `plainRange`.
    fn plain_range(
        &mut self,
        name: &str,
        dtype: DType,
        all: usize,
        lo: usize,
        n: usize,
        size: usize,
    ) -> Result<Ref<'a>, Error> {
        let s = self.src(name)?;
        Self::expect(s, name, dtype, &[all])?;
        let r = self.take(n * size);
        self.copy_to(
            Src {
                shard: s.shard,
                off: s.off + (lo * size) as u64,
                len: (n * size) as u64,
                dtype: s.dtype,
                shape: s.shape,
                rank: s.rank,
            },
            r,
        )?;
        Ok(r)
    }

    /// This Mac's routed experts' `proj` stacked [own, n, k]; by rows, gate/up
    /// keep rows `inter` and down keeps input columns `inter`.
    ///
    /// Upstream: weights.zig:220  `experts`.
    fn experts(
        &mut self,
        i: usize,
        proj: &str,
        n_all: usize,
        k_all: usize,
        part: Part,
    ) -> Result<Q4<'a>, Error> {
        let every = i == self.c.layers as usize; // the MTP layer: every expert whole on every Mac (its drafts need no exchange)
        let lo = if every { 0 } else { self.c.own[0] as usize };
        let e = (if every { self.c.experts } else { self.c.own[1] }) as usize - lo;
        let in_lo: usize = self.c.inter[0] as usize;
        let in_n: usize = (self.c.inter[1] - self.c.inter[0]) as usize;
        let n = if part == Part::Rows { in_n } else { n_all };
        let k = if part == Part::Cols { in_n } else { k_all };
        let out = Q4 {
            w: self.take(e * Q4::w_bytes(n, k)),
            s: self.take(e * Q4::s_bytes(n, k)),
            b: self.take(e * Q4::s_bytes(n, k)),
            n: n as u32,
            k: k as u32,
        };
        for x in 0..e {
            let comps = ["weight", "scales", "biases"];
            for (j, comp) in comps.iter().enumerate() {
                let name = format!("{PREFIX}layers.{i}.mlp.experts.{}.{}.{}", lo + x, proj, comp);
                let s = self.src(&name)?;
                Self::expect(
                    s,
                    &format!("experts.{i}.{}.{}.{}", x, proj, comp),
                    if j == 0 { DType::U32 } else { DType::BF16 },
                    &[n_all, if j == 0 { k_all / 8 } else { k_all / 64 }],
                )?;
                let row_all: usize = if j == 0 { k_all / 2 } else { k_all / 64 * 2 }; // a stored row's bytes
                let dst = match j {
                    0 => out.w.at(x * Q4::w_bytes(n, k)),
                    1 => out.s.at(x * Q4::s_bytes(n, k)),
                    _ => out.b.at(x * Q4::s_bytes(n, k)),
                };
                match part {
                    Part::Whole => self.copy_to(s, dst)?,
                    Part::Rows => self.copy_to(
                        Src {
                            shard: s.shard,
                            off: s.off + (in_lo * row_all) as u64,
                            len: (in_n * row_all) as u64,
                            dtype: s.dtype,
                            shape: s.shape,
                            rank: s.rank,
                        },
                        dst,
                    )?,
                    Part::Cols => {
                        if !self.dry {
                            // SAFETY: this take's own span.
                            let ptr = unsafe { dst.addr() };
                            self.transforms.push(Transform {
                                src: s,
                                dst: ptr,
                                dst_len: if j == 0 {
                                    Q4::w_bytes(n, k)
                                } else {
                                    Q4::s_bytes(n, k)
                                },
                                fix: Fix::Cols,
                                extra: [None; 3],
                                arg: [
                                    row_all,
                                    if j == 0 { in_lo / 2 } else { in_lo / 64 * 2 },
                                    if j == 0 { in_n / 2 } else { in_n / 64 * 2 },
                                ],
                            });
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    /// Upstream: weights.zig:247  `hc` — the boundary's packed function,
    /// base and scale.
    fn hc(&mut self, i: usize, site: &str) -> Result<Hc<'a>, Error> {
        let d = self.c.hidden as usize;
        let f = self.src(&format!("{PREFIX}layers.{i}.hc_{site}_fn"))?;
        Self::expect(f, "hc fn", DType::BF16, &[24, 4 * d])?;
        Ok(Hc {
            fnp: self.fixed(f, f.len as usize, Fix::HcPack)?,
            base: self.plain(&format!("{PREFIX}layers.{i}.hc_{site}_base"), DType::F32, &[24])?,
            scale: self.plain(&format!("{PREFIX}layers.{i}.hc_{site}_scale"), DType::F32, &[3])?,
        })
    }

    /// Upstream: weights.zig:258  `kda` — the KDA block's weights.
    fn kda(&mut self, i: usize) -> Result<Kda<'a>, Error> {
        let c = self.c;
        let d = c.hidden as usize;
        let w = c.kda_width() as usize; // this Mac's heads' channels
        let h = c.kda_heads as usize;
        let dk = c.kda_dim as usize;
        let h0 = (c.tp_rank * c.kda_heads) as usize; // TP2: this Mac's first head (0 on one Mac)
        let ch0 = h0 * dk;
        let wa = w * c.tp as usize; // every head's channels, as stored
        let ha = h * c.tp as usize;
        let a = format!("{PREFIX}layers.{i}.self_attn.");
        let conv_q = self.src(&format!("{a}q_conv1d.weight"))?;
        Self::expect(conv_q, "q_conv1d", DType::BF16, &[wa, 1, c.conv as usize])?;
        let conv = self.fixed(conv_q, 3 * w * c.conv as usize * 4, Fix::Conv)?;
        let extra = [
            Some(self.src(&format!("{a}k_conv1d.weight"))?),
            Some(self.src(&format!("{a}v_conv1d.weight"))?),
            None,
        ];
        if !self.dry {
            let t = self.transforms.last_mut().unwrap();
            t.extra = extra;
            t.arg = [ch0, w, 0];
        }
        let o_norm = self.src(&format!("{a}o_norm.weight"))?;
        Self::expect(o_norm, "o_norm", DType::BF16, &[dk])?;
        Ok(Kda {
            in_proj: self.q4_rows(
                d,
                &a,
                &["q_proj", "k_proj", "v_proj", "f_a_proj", "g_a_proj", "b_proj"],
                &[ch0, ch0, ch0, 0, 0, h0],
                &[w, w, w, dk, dk, h],
                &[wa, wa, wa, dk, dk, ha],
                64,
            )?,
            f_b: self.q4_rows(dk, &a, &["f_b_proj"], &[ch0], &[w], &[wa], 1)?,
            g_b: self.q4_rows(dk, &a, &["g_b_proj"], &[ch0], &[w], &[wa], 1)?,
            o_proj: if c.tp == 1 {
                self.q4(w, &a, &["o_proj"], &[d])?
            } else {
                self.q4_cols(&format!("{a}o_proj"), d, wa, ch0, w)?
            },
            conv_w: conv,
            a_log: self.plain_range(&format!("{a}A_log"), DType::F32, ha, h0, h, 4)?,
            a: self.take(h * 4),
            dt_bias: self.plain_range(&format!("{a}dt_bias"), DType::F32, wa, ch0, w, 4)?,
            o_norm: self.fixed(o_norm, dk * 4, Fix::ToF32)?,
        })
    }

    /// Upstream: weights.zig:293  `mla` — the MLA block's weights.
    fn mla(&mut self, i: usize) -> Result<Mla<'a>, Error> {
        let c = self.c;
        let d = c.hidden as usize;
        let a = format!("{PREFIX}layers.{i}.self_attn.");
        let h = c.mla_heads as usize; // this Mac's heads
        let h0 = (c.tp_rank * c.mla_heads) as usize; // TP2: its first head (0 on one Mac)
        let ha = h * c.tp as usize; // every head, as stored
        let gate = self.src(&format!("{a}indexer.index_kpool_compress_gate"))?;
        Self::expect(
            gate,
            "index_kpool_compress_gate",
            DType::BF16,
            &[c.i_dim as usize, d],
        )?;
        Ok(Mla {
            x_proj: self.q4_rows(
                d,
                &a,
                &["q_a_proj", "kv_a_proj_with_mqa", "indexer.wk", "indexer.weights_proj"],
                &[0, 0, 0, 0],
                &[c.q_lora as usize, c.kv_lora as usize, c.i_dim as usize, c.i_heads as usize],
                &[c.q_lora as usize, c.kv_lora as usize, c.i_dim as usize, c.i_heads as usize],
                64,
            )?,
            qr_proj: self.q4_rows(
                c.q_lora as usize,
                &a,
                &["q_b_proj", "indexer.wq_b"],
                &[h0 * c.nope as usize, 0],
                &[h * c.nope as usize, (c.i_heads * c.i_dim) as usize],
                &[ha * c.nope as usize, (c.i_heads * c.i_dim) as usize],
                1,
            )?,
            kv_b: self.q4_rows(
                c.kv_lora as usize,
                &a,
                &["kv_b_proj"],
                &[h0 * (c.nope + c.v_dim) as usize],
                &[h * (c.nope + c.v_dim) as usize],
                &[ha * (c.nope + c.v_dim) as usize],
                1,
            )?,
            o_proj: if c.tp == 1 {
                self.q4(h * c.v_dim as usize, &a, &["o_proj"], &[d])?
            } else {
                self.q4_cols(
                    &format!("{a}o_proj"),
                    d,
                    ha * c.v_dim as usize,
                    h0 * c.v_dim as usize,
                    h * c.v_dim as usize,
                )?
            },
            q_norm: self.plain(&format!("{a}q_a_layernorm.weight"), DType::BF16, &[c.q_lora as usize])?,
            kv_norm: self.plain(&format!("{a}kv_a_layernorm.weight"), DType::BF16, &[c.kv_lora as usize])?,
            k_norm_w: self.plain(&format!("{a}indexer.k_norm.weight"), DType::BF16, &[c.i_dim as usize])?,
            k_norm_b: self.plain(&format!("{a}indexer.k_norm.bias"), DType::BF16, &[c.i_dim as usize])?,
            ape: self.plain(
                &format!("{a}indexer.index_kpool_compress_ape"),
                DType::BF16,
                &[c.kpool as usize, c.i_dim as usize],
            )?,
            igate: self.fixed(gate, gate.len as usize, Fix::RouterPack)?, // core/moe_route.zig's layout: the gate is the same gemv_t
        })
    }

    /// Bytes of layer i's dense buffer (everything but routed experts),
    /// generously rounded.
    ///
    /// Upstream: weights.zig:316  `layerBytes`.
    fn layer_bytes(&self, i: usize) -> usize {
        fn q_b(rows: usize, k: usize) -> usize {
            Q4::w_bytes(rows, k) + 2 * Q4::s_bytes(rows, k) + 3 * 256
        }
        let c = self.c;
        let d = c.hidden as usize;
        let mut n: usize = 0;
        n += 2 * (24 * 4 * d * 2 + 1024) + 2 * (d * 2 + 256);
        match c.kind(i as u32) {
            Kind::Kda => {
                n += q_b(c.kda_proj().next_multiple_of(64) as usize, d)
                    + 2 * q_b(c.kda_width() as usize, c.kda_dim as usize)
                    + q_b(d, c.kda_width() as usize)
                    + 3 * c.kda_width() as usize * c.conv as usize * 4
                    + 8 * 1024
                    + c.kda_width() as usize * 4;
            }
            Kind::Mla => {
                n += q_b(c.x_proj().next_multiple_of(64) as usize, d)
                    + q_b(c.qr_proj() as usize, c.q_lora as usize)
                    + q_b(c.mla_heads as usize * (c.nope + c.v_dim) as usize, c.kv_lora as usize)
                    + q_b(d, c.mla_heads as usize * c.v_dim as usize)
                    + 16 * 1024
                    + c.i_dim as usize * d * 2;
            }
        }
        if c.is_moe(i as u32) {
            n += c.experts as usize * d * 2
                + c.experts as usize * 4
                + q_b(2 * c.moe_inter as usize, d)
                + q_b(d, c.moe_inter as usize)
                + 2048;
        } else {
            n += q_b(2 * c.dense_inter as usize, d) + q_b(d, c.dense_inter as usize);
        }
        if i == c.layers as usize {
            n += q_b(d, 2 * d) + 3 * (d * 2 + 256);
        }
        n
    }

    /// Upstream: weights.zig:338  `expertBytes`.
    fn expert_bytes(&self, i: usize) -> usize {
        let c = self.c;
        let d = c.hidden as usize;
        let every = i == c.layers as usize;
        let m: usize = if every {
            c.moe_inter as usize
        } else {
            (c.inter[1] - c.inter[0]) as usize
        };
        let per = 2 * (Q4::w_bytes(m, d) + 2 * Q4::s_bytes(m, d))
            + Q4::w_bytes(d, m)
            + 2 * Q4::s_bytes(d, m);
        (if every { c.experts } else { c.own[1] - c.own[0] }) as usize * per + 9 * 256
    }

    /// Upstream: weights.zig:347  `layer` — one layer's dense buffer, then
    /// its experts'.
    fn layer(&mut self, i: usize) -> Result<Layer<'a>, Error> {
        let c = self.c;
        let d = c.hidden as usize;
        let plain_layer = i == c.layers as usize; // the MTP block: no hyper-connections
        self.begin(self.layer_bytes(i))?;
        let hc = if plain_layer {
            None
        } else {
            Some([self.hc(i, "attn")?, self.hc(i, "ffn")?])
        };
        let in_norm = self.plain(
            &format!("{PREFIX}layers.{i}.input_layernorm.weight"),
            DType::BF16,
            &[d],
        )?;
        let post_norm = self.plain(
            &format!("{PREFIX}layers.{i}.post_attention_layernorm.weight"),
            DType::BF16,
            &[d],
        )?;
        let attn = match c.kind(i as u32) {
            Kind::Kda => Attn::Kda(self.kda(i)?),
            Kind::Mla => Attn::Mla(self.mla(i)?),
        };
        if plain_layer {
            // the MTP head's own tensors, in the layer's buffer (before the experts begin theirs)
            let p = format!("{PREFIX}layers.{i}.");
            self.mtp = Some(Mtp {
                eh_proj: self.q4(2 * d, &p, &["eh_proj"], &[d])?,
                enorm: self.plain(&format!("{p}enorm.weight"), DType::BF16, &[d])?,
                hnorm: self.plain(&format!("{p}hnorm.weight"), DType::BF16, &[d])?,
                norm: self.plain(&format!("{p}shared_head.norm.weight"), DType::BF16, &[d])?,
            });
        }
        let m = format!("{PREFIX}layers.{i}.mlp.");
        let mlp = if c.is_moe(i as u32) {
            let router = self.src(&format!("{m}gate.weight"))?;
            Self::expect(router, "mlp.gate.weight", DType::BF16, &[c.experts as usize, d])?;
            let router = self.fixed(router, router.len as usize, Fix::RouterPack)?;
            let bias = self.plain(
                &format!("{m}gate.e_score_correction_bias"),
                DType::F32,
                &[c.experts as usize],
            )?;
            let sh_gate_up = self.q4(
                d,
                &format!("{m}shared_experts."),
                &["gate_proj", "up_proj"],
                &[c.moe_inter as usize, c.moe_inter as usize],
            )?;
            let sh_down = self.q4(
                c.moe_inter as usize,
                &format!("{m}shared_experts."),
                &["down_proj"],
                &[d],
            )?;
            self.begin(self.expert_bytes(i))?;
            let by_rows = c.by_rows() && i != c.layers as usize;
            let gate = self.experts(i, "gate_proj", c.moe_inter as usize, d, if by_rows { Part::Rows } else { Part::Whole })?;
            let up = self.experts(i, "up_proj", c.moe_inter as usize, d, if by_rows { Part::Rows } else { Part::Whole })?;
            let down = self.experts(i, "down_proj", d, c.moe_inter as usize, if by_rows { Part::Cols } else { Part::Whole })?;
            Mlp::Moe(Moe { router, bias, gate, up, down, sh_gate_up, sh_down })
        } else {
            let n = c.dense_inter as usize; // this Mac's rows; TP2: rank r's half [r n, (r + 1) n)
            let lo = (c.tp_rank as usize) * n;
            Mlp::Dense(Dense {
                gate_up: self.q4_rows(
                    d,
                    &m,
                    &["gate_proj", "up_proj"],
                    &[lo, lo],
                    &[n, n],
                    &[n * c.tp as usize, n * c.tp as usize],
                    1,
                )?,
                down: if c.tp == 1 {
                    self.q4(n, &m, &["down_proj"], &[d])?
                } else {
                    self.q4_cols(&format!("{m}down_proj"), d, n * c.tp as usize, lo, n)?
                },
            })
        };
        Ok(Layer { hc, in_norm, post_norm, attn, mlp })
    }

    /// The index and every shard's header: each tensor's shard and byte
    /// range.
    ///
    /// Upstream: weights.zig:402  `index` — the language model's tensors
    /// only: the vision tower's (5-D patch kernels among them) are never
    /// read.
    fn index(&mut self) -> Result<(), Error> {
        let path = format!("{}/model.safetensors.index.json", self.dir);
        let bytes = std::fs::read(&path).map_err(|_| Error::OpenFailed)?;
        let doc: serde_json::Value =
            serde_json::from_slice(&bytes).map_err(|_| Error::BadSafetensors)?;
        let weight_map = doc.get("weight_map").and_then(|m| m.as_object()).ok_or(Error::BadSafetensors)?;
        let mut files: Vec<&str> = Vec::new();
        for v in weight_map.values() {
            let name = v.as_str().ok_or(Error::BadSafetensors)?;
            if !files.contains(&name) {
                files.push(name);
            }
        }
        for (si, name) in files.iter().enumerate() {
            let full = format!("{}/{}", self.dir, name);
            self.shards.push(full.clone());
            let mut f = std::fs::File::open(&full).map_err(|_| Error::OpenFailed)?;
            use std::io::Read;
            let end = f.metadata().map_err(|_| Error::OpenFailed)?.len();
            let mut head = [0u8; 8];
            f.read_exact(&mut head).map_err(|_| Error::ShortRead)?;
            let hlen = u64::from_le_bytes(head) as usize;
            let mut header = vec![0u8; hlen];
            f.read_exact(&mut header).map_err(|_| Error::ShortRead)?;
            let data = 8 + hlen as u64;
            let data_len = end.saturating_sub(data) as usize;
            let text = std::str::from_utf8(&header).map_err(|_| Error::BadSafetensors)?;
            for prefix in [PREFIX, "lm_head."] {
                let entries = tensorfold_safetensors::parse_header_prefix(text, data_len, Some(prefix))?;
                for (tensor, entry) in entries {
                    let mut shape = [1usize; tensorfold_safetensors::MAX_RANK];
                    for (j, dim) in entry.shape.iter().enumerate() {
                        shape[j] = *dim;
                    }
                    self.names.insert(
                        tensor,
                        Src {
                            shard: si as u32,
                            off: data + entry.start as u64,
                            len: (entry.end - entry.start) as u64,
                            dtype: entry.dtype,
                            shape,
                            rank: entry.shape.len() as u8,
                        },
                    );
                }
            }
        }
        Ok(())
    }
}

/// Upstream: weights.zig:220's `part` enum.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Part {
    Whole,
    Rows,
    Cols,
}

/// Every copy on `threads` threads, uncached and paced by free memory (a
/// large load otherwise fills the page cache too).
///
/// Upstream: weights.zig:467  `runCopies` — the copies pool first, then the
/// transforms on the same threads (each reads its own tensors whole).
fn run_copies(l: &mut Loader<'_, '_>, threads: usize) -> Result<(), Error> {
    let mut fds: Vec<i32> = Vec::with_capacity(l.shards.len());
    for path in &l.shards {
        let cpath = std::ffi::CString::new(path.as_str()).map_err(|_| Error::OpenFailed)?;
        // Safety: a valid path string.
        let fd = unsafe { libc::open(cpath.as_ptr(), libc::O_RDONLY) };
        if fd < 0 {
            return Err(Error::OpenFailed);
        }
        // Safety: a valid fd; F_NOCACHE (48) keeps the reads out of the
        // page cache.
        unsafe {
            libc::fcntl(fd, 48, 1);
        }
        fds.push(fd);
    }
    {
        let jobs = &l.copies;
        let next = std::sync::atomic::AtomicUsize::new(0);
        let failed = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|scope| {
            let chunk = jobs.len().div_ceil(threads.max(1));
            let mut rest = &jobs[..];
            while rest.len() > chunk {
                let (mine, tail) = rest.split_at(chunk);
                rest = tail;
                let fds = &fds;
                let next = &next;
                let failed = &failed;
                scope.spawn(move || {
                    copy_worker(fds, mine, next, failed);
                });
            }
            copy_worker(&fds, rest, &next, &failed);
        });
        if failed.load(std::sync::atomic::Ordering::Acquire) {
            return Err(Error::ShortRead);
        }
    }
    {
        let jobs = &l.transforms;
        let next = std::sync::atomic::AtomicUsize::new(0);
        let failed = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|scope| {
            let chunk = jobs.len().div_ceil(threads.max(1));
            let mut rest = &jobs[..];
            while rest.len() > chunk {
                let (mine, tail) = rest.split_at(chunk);
                rest = tail;
                let fds = &fds;
                let next = &next;
                let failed = &failed;
                scope.spawn(move || {
                    transform_worker(fds, mine, next, failed);
                });
            }
            transform_worker(&fds, rest, &next, &failed);
        });
        if failed.load(std::sync::atomic::Ordering::Acquire) {
            return Err(Error::TransformFailed);
        }
    }
    for fd in fds {
        // Safety: our own fd.
        unsafe {
            libc::close(fd);
        }
    }
    Ok(())
}

/// Upstream: weights.zig:451  `Pool.run`.
fn copy_worker(
    fds: &[i32],
    jobs: &[Copy],
    next: &std::sync::atomic::AtomicUsize,
    failed: &std::sync::atomic::AtomicBool,
) {
    let stage = match paced_read::stage(16 << 20) {
        Ok(s) => s,
        Err(_) => {
            failed.store(true, std::sync::atomic::Ordering::Release);
            return;
        }
    };
    loop {
        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if i >= jobs.len() {
            return;
        }
        let j = &jobs[i];
        // SAFETY: the destination is this copy's own span in a weights
        // buffer, written only here before the pool joins.
        let dst = unsafe { std::slice::from_raw_parts_mut(j.dst as *mut u8, j.len as usize) };
        if paced_read::read(fds[j.shard as usize], dst, j.off, &stage).is_err() {
            failed.store(true, std::sync::atomic::Ordering::Release);
        }
    }
}

/// Upstream: weights.zig:486-502  the `Tx` transform pool.
fn transform_worker(
    fds: &[i32],
    jobs: &[Transform],
    next: &std::sync::atomic::AtomicUsize,
    failed: &std::sync::atomic::AtomicBool,
) {
    type Reader<'f> = Box<dyn Fn(&mut [u8], u64) -> Result<usize, ()> + 'f>;
    let readers: Vec<Reader<'_>> = fds
        .iter()
        .map(|fd| {
            let fd = *fd;
            Box::new(move |buf: &mut [u8], at: u64| {
                // Safety: the caller's buffer and offset are valid.
                let n = unsafe { libc::pread(fd, buf.as_mut_ptr() as *mut libc::c_void, buf.len(), at as i64) };
                if n <= 0 {
                    Err(())
                } else {
                    Ok(n as usize)
                }
            }) as Reader<'_>
        })
        .collect();
    let mut alloc = |bytes: usize| {
        if bytes == 0 {
            None
        } else {
            Some(vec![0u8; bytes])
        }
    };
    loop {
        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if i >= jobs.len() {
            return;
        }
        if weights_fix::transform(&mut alloc, &readers, &jobs[i]).is_err() {
            failed.store(true, std::sync::atomic::Ordering::Release);
        }
    }
}

/// The first `c.run` layers, the MTP layer (when stored) and the head;
/// `dry`: check names, dtypes and shapes, read nothing.
///
/// Upstream: weights.zig:507  `load`.
pub fn load<'a, 'd>(
    store: &'a WeightsStore<'d>,
    dir: &'a str,
    c: &'a Config,
    threads: usize,
    dry: bool,
) -> Result<Weights<'a>, Error> {
    let mut l = Loader::new(store, dir, c, dry);
    l.index()?;
    let d = c.hidden as usize;
    let v = c.vocab as usize;
    l.begin(2 * (Q4::w_bytes(v, d) + 2 * Q4::s_bytes(v, d)) + d * 2 + 8 * 256)?;
    let embed = l.q4(d, &format!("{PREFIX}embed_tokens"), &[""], &[v])?;
    let vp = c.vocab_part(); // TP2: this Mac's half of the head's rows
    let head = l.q4_rows(
        d,
        "lm_head",
        &[""],
        &[vp[0] as usize],
        &[(vp[1] - vp[0]) as usize],
        &[v],
        1,
    )?;
    let norm = l.plain(&format!("{PREFIX}norm.weight"), DType::BF16, &[d])?;
    let base = l.take(0);
    let placeholder = Layer {
        hc: None,
        in_norm: base,
        post_norm: base,
        attn: Attn::Kda(Kda {
            in_proj: Q4 { w: base, s: base, b: base, n: 0, k: 0 },
            f_b: Q4 { w: base, s: base, b: base, n: 0, k: 0 },
            g_b: Q4 { w: base, s: base, b: base, n: 0, k: 0 },
            o_proj: Q4 { w: base, s: base, b: base, n: 0, k: 0 },
            conv_w: base,
            a_log: base,
            a: base,
            dt_bias: base,
            o_norm: base,
        }),
        mlp: Mlp::Dense(Dense {
            gate_up: Q4 { w: base, s: base, b: base, n: 0, k: 0 },
            down: Q4 { w: base, s: base, b: base, n: 0, k: 0 },
        }),
    };
    let mut layers: Vec<Layer<'a>> = vec![placeholder; MAX_LAYERS];
    for (i, slot) in layers.iter_mut().enumerate().take(c.run as usize) {
        *slot = l.layer(i)?;
    }
    let has_mtp = c.mtp > 0
        && l.names.contains_key(&format!("{PREFIX}layers.{}.eh_proj.weight", c.layers));
    if has_mtp {
        layers[c.layers as usize] = l.layer(c.layers as usize)?;
    }
    let mtp = l.mtp;
    let bytes = store.bytes();
    if dry {
        eprintln!(
            "glm plan: {} of {} layers{}, {:.2} GB in buffers, every tensor's name, dtype and shape checked",
            c.run,
            c.layers,
            if has_mtp { " and the MTP layer" } else { "" },
            bytes as f64 / 1e9
        );
        return Ok(Weights { layers, mtp, embed, head, norm, bytes });
    }
    run_copies(&mut l, threads)?;
    Ok(Weights { layers, mtp, embed, head, norm, bytes })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_checkpoint::{tensors_for, write_checkpoint};
    use crate::config::MAX_LAYERS;

    /// The port's own live gate: a dry load over a synthetic checkpoint
    /// with every tensor the pinned shape names — all names, dtypes and
    /// shapes checked, the whole layout taken, and the MTP layer found.
    #[test]
    fn a_dry_load_checks_every_tensor_and_takes_the_layout() {
        let mut c = Config::default();
        crate::config::subset(&mut c, 6).unwrap();
        let dir = std::env::temp_dir().join(format!("glm-weights-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        write_checkpoint(&dir, &tensors_for(&c, None, None));
        let gpu = Gpu::open().expect("a GPU");
        let store = WeightsStore::new(&gpu);
        let w = load(&store, dir.to_str().unwrap(), &c, 16, true).unwrap();
        assert_eq!(MAX_LAYERS, w.layers.len());
        assert_eq!(c.vocab, w.embed.n);
        assert_eq!(c.hidden, w.embed.k);
        assert_eq!(c.vocab, w.head.n);
        assert!(matches!(w.layers[0].attn, Attn::Kda(_)));
        assert!(matches!(w.layers[3].attn, Attn::Mla(_)));
        assert!(matches!(w.layers[4].attn, Attn::Kda(_)));
        assert!(matches!(w.layers[0].mlp, Mlp::Moe(_)) == (c.is_moe(0)));
        assert!(w.mtp.is_some());
        // the dry load took everything it counted: a short layerBytes or
        // expertBytes would have panicked inside begin/take
        assert!(w.bytes > 0);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The refusals: a missing tensor name, and a bent shape.
    #[test]
    fn a_missing_tensor_and_a_bent_shape_refuse() {
        let mut c = Config::default();
        crate::config::subset(&mut c, 2).unwrap();
        let base = std::env::temp_dir().join(format!("glm-weights-refuse-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let gpu = match Gpu::open() {
            Some(g) => g,
            None => return,
        };
        // missing: layer 1's o_norm
        let dir = base.join("missing");
        write_checkpoint(&dir, &tensors_for(&c, Some("model.language_model.layers.1.self_attn.o_norm.weight"), None));
        let store = WeightsStore::new(&gpu);
        assert!(matches!(
            load(&store, dir.to_str().unwrap(), &c, 16, true),
            Err(Error::MissingTensor)
        ));
        // bent: layer 0's q_conv1d gains a column
        let dir = base.join("bent");
        write_checkpoint(
            &dir,
            &tensors_for(
                &c,
                None,
                Some("model.language_model.layers.0.self_attn.q_conv1d.weight"),
            ),
        );
        assert!(matches!(
            load(&store, dir.to_str().unwrap(), &c, 16, true),
            Err(Error::UnexpectedTensor)
        ));
        std::fs::remove_dir_all(&base).ok();
    }
}
