//! Streams' caches: Mamba states in a slot pool every stream shares, each
//! stream's KV rows, and a forward's scratch.
//!
//! Port of `zig/src/families/nemotron/state.zig` (298 lines) — the slot
//! pool, the per-stream caches, and the forward scratch. macOS-gated.

#![cfg(target_os = "macos")]

use tensorfold_metal::{Buffer, Device, MTLResourceOptions};

use crate::config::{Config, Kind, MAX_LAYERS};

pub(crate) fn options() -> MTLResourceOptions {
    MTLResourceOptions::StorageModeShared | MTLResourceOptions::HazardTrackingModeUntracked
}

/// The rows a forward or a stream's window takes at most (upstream
/// state.zig:7  max_rows).
pub const MAX_ROWS: usize = 128;

/// A stream's replayed rows at most: a window's rows whose Mamba inputs the
/// next forward runs again first (upstream state.zig:10  replay_rows).
pub const REPLAY_ROWS: usize = 64;

/// Rows of a forward whose Mamba states a later tree row reloads (branch
/// parents), at most (upstream state.zig:13  tree_saves).
pub const TREE_SAVES: usize = 64;

/// Head levels whose best tokens a stream keeps (upstream state.zig:16
/// max_levels).
pub const MAX_LEVELS: usize = 72;

/// Why a state walk refused (upstream state.zig's error set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    StateSlotsFull,
    ReplayIdsFull,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::StateSlotsFull => "the Mamba state pool has no free slot",
            Error::ReplayIdsFull => "the replay ids are exhausted",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for Error {}

/// Mamba states by slot (slot 0: the zero state, never written), and by
/// replay id a stream's last rows' raw inputs (upstream state.zig:19
/// Pool).
pub struct Pool {
    /// [slots, KC-1, CD] bf16, by Mamba index
    pub conv: Vec<Buffer>,
    /// [slots, H, DH, DS] f32
    pub ssm: Vec<Buffer>,
    /// [rids, 2, replay_rows, CD] bf16
    pub raw: Vec<Buffer>,
    /// [rids, 2, replay_rows, H] bf16
    pub dtraw: Vec<Buffer>,
    /// f32 [tree_saves, H, DH, DS]: a forward's branch parents' states (any
    /// layer, in turn)
    pub tree: Buffer,
    pub layers: usize,
    pub slots: usize,
    free: Vec<u32>,
    rids: Vec<i32>,
}

impl Pool {
    pub fn init(
        device: &Device,
        c: &Config,
        slots: usize,
        streams: usize,
    ) -> Result<Pool, Error> {
        let layers = c.count(Kind::Mamba);
        let conv_bytes = slots * (c.conv_kernel - 1) * c.conv_dim() * 2;
        let ssm_bytes = slots * c.mamba_heads * c.mamba_head_dim * c.state * 4;
        let mut conv = Vec::with_capacity(layers);
        let mut ssm = Vec::with_capacity(layers);
        let mut raw = Vec::with_capacity(layers);
        let mut dtraw = Vec::with_capacity(layers);
        for _ in 0..layers {
            let mut conv_b = device.buffer_with_options(conv_bytes, options());
            let mut ssm_b = device.buffer_with_options(ssm_bytes, options());
            raw.push(device.buffer_with_options(
                streams * 2 * REPLAY_ROWS * c.conv_dim() * 2,
                options(),
            ));
            dtraw.push(device.buffer_with_options(
                streams * 2 * REPLAY_ROWS * c.mamba_heads * 2,
                options(),
            ));
            conv_b.bytes_mut()[..conv_bytes / slots].fill(0);
            ssm_b.bytes_mut()[..ssm_bytes / slots].fill(0);
            conv.push(conv_b);
            ssm.push(ssm_b);
        }
        let tree = device.buffer_with_options(
            TREE_SAVES * c.mamba_heads * c.mamba_head_dim * c.state * 4,
            options(),
        );
        let mut free = Vec::new();
        let mut s = slots;
        while s > 1 {
            s -= 1;
            free.push(s as u32);
        }
        let mut rids = Vec::new();
        let mut r = streams;
        while r > 0 {
            r -= 1;
            rids.push(r as i32);
        }
        Ok(Pool {
            conv,
            ssm,
            raw,
            dtraw,
            tree,
            layers,
            slots,
            free,
            rids,
        })
    }

    pub fn take(&mut self) -> Result<u32, Error> {
        self.free.pop().ok_or(Error::StateSlotsFull)
    }

    /// Return a slot (never the zero state's) (upstream state.zig:69
    /// give).
    pub fn give(&mut self, slot: u32) {
        if slot != 0 {
            self.free.push(slot);
        }
    }

    pub fn take_rid(&mut self) -> Result<i32, Error> {
        self.rids.pop().ok_or(Error::ReplayIdsFull)
    }

    pub fn give_rid(&mut self, rid: i32) {
        if rid >= 0 {
            self.rids.push(rid);
        }
    }
}

/// One attention cache: [KVH, capacity, HD] bf16 keys and values, `len`
/// rows written (upstream state.zig:82  Kv). The port's Clone is a handle
/// copy — the forward's Kvs rows hold one (upstream's value copy).
#[derive(Clone)]
pub struct Kv {
    pub k: Buffer,
    pub v: Buffer,
    pub capacity: usize,
}

impl Kv {
    pub fn init(device: &Device, c: &Config, capacity: usize) -> Kv {
        let bytes = c.kv_heads * capacity * c.head_dim * 2;
        Kv {
            k: device.buffer_with_options(bytes, options()),
            v: device.buffer_with_options(bytes, options()),
            capacity,
        }
    }
}

/// A forward's stored state (after its replayed rows, or all rows when
/// `full`) and its rows' input parity (upstream state.zig:94  Pending).
#[derive(Clone, Copy, Debug)]
pub struct Pending {
    pub rows: usize,
    pub slot: Option<u32>,
    pub parity: u8,
    pub full: bool,
}

/// A kept tree path whose key and value rows still sit at the window's
/// rows (len + path`[j]`, moving to len + j) (upstream state.zig:98
/// Compaction).
#[derive(Clone, Copy, Debug)]
pub struct Compaction {
    pub len: usize,
    pub n: usize,
    pub path: [u32; REPLAY_ROWS],
}

/// One stream's caches: its KV rows (backbone and draft head), its Mamba
/// slot, its window ids on the GPU (upstream state.zig:102  Cache).
pub struct Cache {
    /// by attention index
    pub kv: Vec<Kv>,
    pub mtp: Option<Kv>,
    pub attentions: usize,
    /// rows in the backbone caches
    pub len: usize,
    /// rows in the draft head's cache
    pub mtp_len: usize,
    /// the Mamba state before the `replay` rows
    pub slot: u32,
    /// rows of the last forward the next one runs first (their inputs at
    /// `parity`)
    pub replay: usize,
    /// each replayed row's saved input row (a tree's path)
    pub replay_map: [u8; REPLAY_ROWS],
    pub parity: u8,
    /// replay id (-1: none, rows are never saved)
    pub rid: i32,
    pub pending: Option<Pending>,
    /// a kept tree path's cache rows, moved by the stream's next command
    /// buffer
    pub compact: Option<Compaction>,
    /// u32 `[max_rows]`: a window's ids, the pending token then the held
    /// drafts
    pub windows: [Buffer; 2],
    pub wcur: u8,
    /// this stream's first row in the last forward it took part in
    pub start: usize,
    /// and its rows there
    pub rows: usize,
    /// u32 `[max_rows]`: the tokens after a round's kept rows, for the head
    pub follow: Buffer,
    /// the head's last drafts' best 4 by level: u32 ids [max_levels, 4],
    /// then f32 probabilities
    pub topk: Buffer,
    /// levels the head last drafted (a tree's trunk: its rank-0 path's
    /// steps)
    pub levels: usize,
    /// each trunk level's top-k slot
    pub trunk: [u8; MAX_LEVELS],
}

impl Cache {
    pub fn init(device: &Device, c: &Config, capacity: usize, head: bool) -> Cache {
        let mut kv = Vec::with_capacity(c.count(Kind::Attention));
        for _ in 0..c.count(Kind::Attention) {
            kv.push(Kv::init(device, c, capacity));
        }
        let mtp = if head { Some(Kv::init(device, c, capacity)) } else { None };
        Cache {
            attentions: c.count(Kind::Attention),
            kv,
            mtp,
            len: 0,
            mtp_len: 0,
            slot: 0,
            replay: 0,
            replay_map: iota(),
            parity: 0,
            rid: -1,
            pending: None,
            compact: None,
            windows: [
                device.buffer_with_options(MAX_ROWS * 4, options()),
                device.buffer_with_options(MAX_ROWS * 4, options()),
            ],
            wcur: 0,
            start: 0,
            rows: 0,
            follow: device.buffer_with_options(MAX_ROWS * 4, options()),
            topk: device.buffer_with_options(2 * MAX_LEVELS * 4 * 4, options()),
            levels: 0,
            trunk: iota(),
        }
    }

    /// After a prompt chunk of `rows` rows whose last row's Mamba states
    /// went to `slot` (nothing left to replay) (upstream state.zig:122
    /// advance).
    pub fn advance(&mut self, pool: &mut Pool, rows: usize, slot: u32) {
        assert_eq!(0, self.replay);
        pool.give(self.slot);
        self.slot = slot;
        self.len += rows;
    }

    /// Keep `keep` of a forward's rows: they replay first in the stream's
    /// next forward (none after a full store) (upstream state.zig:130
    /// commit).
    pub fn commit(&mut self, pool: &mut Pool, keep: usize) {
        let Some(p) = self.pending else { return };
        assert!(keep >= 1 && keep <= p.rows && (!p.full || keep == p.rows));
        if let Some(s) = p.slot {
            pool.give(self.slot);
            self.slot = s;
        }
        self.replay = if p.full { 0 } else { keep };
        self.replay_map = iota();
        self.parity = p.parity;
        self.len += keep;
        self.pending = None;
    }

    /// The stream's release (upstream state.zig:143  deinit; the port's
    /// explicit form — the pool's slots return, the caches drop).
    pub fn release(&mut self, pool: &mut Pool) {
        if let Some(p) = self.pending {
            if let Some(s) = p.slot {
                pool.give(s);
            }
        }
        pool.give(self.slot);
        pool.give_rid(self.rid);
        self.pending = None;
    }
}

/// [0, 1, 2, ...) (upstream's std.simd.iota).
pub(crate) fn iota<const N: usize>() -> [u8; N] {
    let mut out = [0u8; N];
    for (i, v) in out.iter_mut().enumerate() {
        *v = i as u8;
    }
    out
}

/// Activations of one forward of up to `rows` rows (MP = rows padded to
/// 16), and the head's logits (upstream state.zig:148  Scratch).
pub struct Scratch {
    pub rows: usize,
    /// u32 `[rows]`: a shared round's window ids
    pub ids: Buffer,
    /// residual [rows, D]
    pub h: Buffer,
    /// normed [rows, D]
    pub x: Buffer,
    /// [D/64, MP]
    pub xs: Buffer,
    /// [rows, PROJ]
    pub proj: Buffer,
    /// [replayed + rows, CD]
    pub xbc: Buffer,
    /// [rows, XD]
    pub y: Buffer,
    pub yn: Buffer,
    /// [XD/64, MP]
    pub ys: Buffer,
    /// [rows, D]
    pub delta: Buffer,
    /// [rows, E] bf16
    pub logits_e: Buffer,
    /// u32 [max(rows*K, 8)]
    pub idx: Buffer,
    /// f32 [max(rows*K, 8)]
    pub wt: Buffer,
    pub uids: Buffer,
    pub start: Buffer,
    pub count: Buffer,
    pub members: Buffer,
    pub ucount: Buffer,
    /// [rows*K, W]
    pub act: Buffer,
    /// [rows*K, D]
    pub ey: Buffer,
    /// [rows, SW]
    pub sh_act: Buffer,
    /// [SW/64, MP]
    pub sh_xs: Buffer,
    /// [rows, D]
    pub sh: Buffer,
    /// [rows, QKV]
    pub qkv: Buffer,
    /// [KVH, G*rows, HD]
    pub qp: Buffer,
    /// f32 [KVH * chunks * G*rows * HD]
    pub po: Buffer,
    pub pm: Buffer,
    pub pl: Buffer,
    /// [H, rows, HD]
    pub att: Buffer,
    /// [rows, H*HD]
    pub ax: Buffer,
    /// [H*HD/64, MP]
    pub axs: Buffer,
    /// head input row sums [D/64, 16]
    pub hx: Buffer,
    /// [rows, V] bf16
    pub logits: Buffer,
    /// f32 [SK, MP, N]: split-K partials of the narrow projections
    pub part: Buffer,
    /// i32 [max_rows, tree.max_depth]: a tree's rows' ancestors by depth
    pub tpaths: Buffer,
    /// i32 `[max_rows]`
    pub tdepths: Buffer,
    /// f32 [KVH, 2, rows, 16, HD]: tree rows' tail partials
    pub tpo: Buffer,
    pub tpm: Buffer,
    pub tpl: Buffer,
    /// [rows, D]: a tree's kept rows gathered in path order, for the head
    pub kept: Buffer,
    /// a probe's copy of each MoE layer's expert picks (u32 [layers,
    /// rows × K]) (upstream state.zig:226 route_log — set by the probe
    /// surface, read by the pass's MoE walk; None: no probe)
    pub route_log: Option<Buffer>,
    /// the probe's next MoE layer (upstream state.zig:227 route_at — the
    /// port's Cell: the pass increments it through a shared scratch,
    /// upstream through its `*Scratch`)
    pub route_at: std::cell::Cell<usize>,
}

impl Scratch {
    pub fn init(device: &Device, c: &Config, rows: usize, capacity: usize) -> Scratch {
        let mp = 16 * rows.div_ceil(16);
        let pairs = (rows * c.top_k).max(8);
        let g = c.heads / c.kv_heads;
        let chunks = capacity.div_ceil(512);
        let make = |bytes: usize| device.buffer_with_options(bytes.max(64), options());
        Scratch {
            rows,
            ids: make(rows.max(8) * 4),
            h: make(rows * c.hidden * 2),
            x: make(rows * c.hidden * 2),
            xs: make(c.hidden / 64 * mp * 4),
            proj: make(rows * c.proj_dim() * 2),
            xbc: make(2 * rows * c.conv_dim() * 2),
            y: make(rows * c.inner() * 2),
            yn: make(rows * c.inner() * 2),
            ys: make(c.inner() / 64 * mp * 4),
            delta: make(rows * c.hidden * 2),
            logits_e: make(rows * c.experts * 2),
            idx: make(pairs * 4),
            wt: make(pairs * 4),
            uids: make(pairs * 4),
            start: make(pairs * 4),
            count: make(pairs * 4),
            members: make(pairs * 4),
            ucount: make(16),
            act: make(pairs * c.expert_width * 2),
            ey: make(pairs * c.hidden * 2),
            sh_act: make(rows * c.shared_width * 2),
            sh_xs: make(c.shared_width / 64 * mp * 4),
            sh: make(rows * c.hidden * 2),
            qkv: make(rows * c.qkv_dim() * 2),
            qp: make(c.kv_heads * g * rows * c.head_dim * 2),
            po: make(c.kv_heads * chunks * g * mp * c.head_dim * 4),
            pm: make(c.kv_heads * chunks * g * mp * 4),
            pl: make(c.kv_heads * chunks * g * mp * 4),
            att: make(c.heads * rows * c.head_dim * 2),
            ax: make(rows * c.heads * c.head_dim * 2),
            axs: make(c.heads * c.head_dim / 64 * mp * 4),
            hx: make(c.hidden / 64 * 16 * 4),
            logits: make(rows * c.vocab * 2),
            tpaths: make(MAX_ROWS * 64 * 4),
            tdepths: make(MAX_ROWS * 4),
            tpo: make(c.kv_heads * 2 * mp * 16 * c.head_dim * 4),
            tpm: make(c.kv_heads * 2 * mp * 16 * 4),
            tpl: make(c.kv_heads * 2 * mp * 16 * 4),
            kept: make(rows * c.hidden * 2),
            part: make(part_cols(c) * mp * 4),
            route_log: None,
            route_at: std::cell::Cell::new(0),
        }
    }
}

/// The widest split-K partial row over the projections forward.coop splits
/// (in, out, the head's eh) (upstream state.zig:292  partCols; splitK from
/// forward.zig:329).
fn part_cols(c: &Config) -> usize {
    let shapes = [
        [c.proj_dim(), c.hidden],
        [c.hidden, c.inner()],
        [c.hidden, 2 * c.hidden],
    ];
    let mut most = 0usize;
    for nk in shapes {
        most = most.max(split_k(nk[0], nk[1]) * nk[0]);
    }
    most
}

/// The narrow projections' K splits (upstream forward.zig:329  splitK).
pub fn split_k(n: usize, k: usize) -> usize {
    let tiles = n.div_ceil(32);
    let mut sk = 1usize;
    while sk < 8 && tiles * sk < 1024 && (k / 64) / (sk * 2) >= 8 {
        sk *= 2;
    }
    sk
}

#[allow(unused)]
fn _max_layers_witness() -> usize {
    MAX_LAYERS
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The Lightning pool's sizes and the slot walk (upstream state.zig's
    /// init arithmetic over the pinned config, live).
    #[test]
    fn the_lightning_pool_walks_its_slots() {
        let mut why = crate::config::Why::default();
        let text = LIGHTNING_CONFIG.as_bytes();
        let c = crate::config::parse(text, &mut why).expect("the Lightning config");
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            eprintln!("no gpu; the pool test skips");
            return;
        };
        let slots = 4usize;
        let streams = 2usize;
        let mut pool = Pool::init(gpu.device(), &c, slots, streams).expect("the pool");
        assert_eq!(1, pool.layers); // the 3-block pattern's mamba count
        assert_eq!(slots - 1, pool.free.len());
        // the slots pop highest-first and return on give (never slot 0)
        let a = pool.take().unwrap();
        let b = pool.take().unwrap();
        assert_ne!(a, b);
        pool.give(a);
        assert_eq!(a, pool.take().unwrap());
        pool.give(a);
        // the replay ids pop lowest-last and return on give (never -1)
        let rid = pool.take_rid().unwrap();
        pool.give_rid(rid);
        assert_eq!(rid, pool.take_rid().unwrap());
        // a stream's advance + commit walk (upstream's cache state machine)
        let mut cache = Cache::init(gpu.device(), &c, 512, false);
        cache.advance(&mut pool, 8, b);
        assert_eq!(8, cache.len);
        cache.pending = Some(Pending {
            rows: 8,
            slot: Some(pool.take().unwrap()),
            parity: 0,
            full: false,
        });
        cache.commit(&mut pool, 4);
        assert_eq!(4, cache.replay);
        cache.release(&mut pool);
    }

    /// The Lightning config (crate::config's pinned shape; the state's
    /// test's own copy).
    const LIGHTNING_CONFIG: &str = r#"{"model_type": "nemotron_h", "hidden_size": 2688, "vocab_size": 131072, "mamba_num_heads": 64,
     "mamba_head_dim": 64, "n_groups": 8, "ssm_state_size": 128, "conv_kernel": 4, "num_attention_heads": 32,
     "num_key_value_heads": 2, "head_dim": 128, "n_routed_experts": 128, "num_experts_per_tok": 6,
     "moe_intermediate_size": 1856, "moe_shared_expert_intermediate_size": 3712, "routed_scaling_factor": 2.5,
     "layer_norm_epsilon": 1e-05, "eos_token_id": [2, 11], "layers_block_type": ["mamba", "moe", "attention"],
     "quantization": {"group_size": 64, "bits": 4}}"#;
}
