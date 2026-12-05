//! Per-stream caches: KDA state with its last drafted window logged (kept
//! rows replay next round), MLA latents.
//!
//! Port of `zig/src/families/kimi_k3/state.zig` (95 lines) — the per-kind
//! arenas and the streams' positions. macOS-gated.

#![cfg(target_os = "macos")]

use tensorfold_metal::{Buffer, Device, MTLResourceOptions};

use crate::config::{Config, Kind};
use crate::kernels::KdaState;

/// The caches' sizes (upstream state.zig:6  Limits).
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub slots: u32,
    pub log_rows: u32,
    pub max_ctx: u32,
}

impl Default for Limits {
    fn default() -> Self {
        Limits { slots: 1, log_rows: 16, max_ctx: 4096 }
    }
}

/// A stream's place: tokens committed, and rows of its last window to
/// replay before its next rows (upstream state.zig:9  Stream).
#[derive(Clone, Copy, Debug, Default)]
pub struct Stream {
    pub pos: u32,
    pub kept: u32,
}

/// A KDA layer's six caches (upstream state.zig:11  KdaArena).
pub struct KdaArena {
    pub s: Buffer,
    pub conv: Buffer,
    pub log_a: Buffer,
    pub log_k: Buffer,
    pub log_u: Buffer,
    pub log_x: Buffer,
}

fn options() -> MTLResourceOptions {
    MTLResourceOptions::StorageModeShared | MTLResourceOptions::HazardTrackingModeUntracked
}

/// The caches (upstream state.zig:13  State).
pub struct State {
    pub cfg: Config,
    pub limits: Limits,
    pub heads: u32,
    kda: Vec<Option<KdaArena>>,
    mla: Vec<Option<Buffer>>,
    pub streams: Vec<Stream>,
}

impl State {
    /// Caches for `layers` (a subset for tests) and `heads` local KDA
    /// heads; every slot starts empty (upstream state.zig:19  init).
    pub fn init(
        device: &Device,
        cfg: Config,
        limits: Limits,
        layers: &[u32],
        heads: u32,
    ) -> Result<State, crate::store::Error> {
        let n = limits.slots as usize;
        let sz = heads as usize * cfg.kda_dim as usize;
        let w3 = 3 * sz;
        let mut kda: Vec<Option<KdaArena>> = (0..cfg.layers).map(|_| None).collect();
        let mut mla: Vec<Option<Buffer>> = (0..cfg.layers).map(|_| None).collect();
        for &i in layers {
            match cfg.kind(i) {
                Kind::Kda => {
                    kda[i as usize] = Some(KdaArena {
                        s: device.buffer_with_options(
                            n * sz * cfg.kda_dim as usize * 4,
                            options(),
                        ),
                        conv: device.buffer_with_options(
                            n * (cfg.conv as usize - 1) * w3 * 2,
                            options(),
                        ),
                        log_a: device.buffer_with_options(
                            n * limits.log_rows as usize * sz * 4,
                            options(),
                        ),
                        log_k: device.buffer_with_options(
                            n * limits.log_rows as usize * sz * 4,
                            options(),
                        ),
                        log_u: device.buffer_with_options(
                            n * limits.log_rows as usize * sz * 4,
                            options(),
                        ),
                        log_x: device.buffer_with_options(
                            n * limits.log_rows as usize * w3 * 2,
                            options(),
                        ),
                    });
                }
                Kind::Mla => {
                    mla[i as usize] = Some(device.buffer_with_options(
                        n * limits.max_ctx as usize
                            * (cfg.kv_lora + cfg.rope) as usize
                            * 2,
                        options(),
                    ));
                }
            }
        }
        let mut s = State {
            cfg,
            limits,
            heads,
            kda,
            mla,
            streams: vec![Stream::default(); limits.slots as usize],
        };
        for slot in 0..limits.slots {
            s.reset(slot);
        }
        Ok(s)
    }

    /// A slot's caches emptied for a new stream (zero state, zero conv
    /// window) (upstream state.zig:46  reset).
    pub fn reset(&mut self, slot: u32) {
        self.streams[slot as usize] = Stream::default();
        let sz = self.heads as usize * self.cfg.kda_dim as usize;
        for k in self.kda.iter_mut().flatten() {
            k.s.bytes_mut()
                [slot as usize * sz * self.cfg.kda_dim as usize * 4
                    ..(slot as usize + 1) * sz * self.cfg.kda_dim as usize * 4]
                .fill(0);
            let conv = (self.cfg.conv as usize - 1) * 3 * sz;
            k.conv.bytes_mut()[slot as usize * conv..(slot as usize + 1) * conv].fill(0);
        }
    }

    /// The layer's cache pointers (upstream state.zig:55  kdaState).
    pub fn kda_state(&self, layer: u32) -> KdaState {
        let k = self.kda[layer as usize].as_ref().expect("a KDA layer");
        KdaState {
            s: k.s.gpu_address(),
            conv: k.conv.gpu_address(),
            log_a: k.log_a.gpu_address(),
            log_k: k.log_k.gpu_address(),
            log_u: k.log_u.gpu_address(),
            log_x: k.log_x.gpu_address(),
        }
    }

    /// The layer's latent cache (upstream state.zig:62  mlaCache).
    pub fn mla_cache(&self, layer: u32) -> u64 {
        self.mla[layer as usize]
            .as_ref()
            .expect("an MLA layer")
            .gpu_address()
    }

    /// After a round: a prompt chunk commits all its rows; a drafted window
    /// keeps its first `kept` rows (upstream state.zig:66  advance).
    pub fn advance(&mut self, slot: u32, rows: u32, commit: bool, kept: u32) {
        let st = &mut self.streams[slot as usize];
        if commit {
            st.pos += rows;
            st.kept = 0;
        } else {
            debug_assert!(kept <= rows);
            st.pos += kept;
            st.kept = kept;
        }
    }

    /// Every cache buffer, for a residency set (upstream state.zig:74
    /// buffers).
    pub fn buffers(&self) -> Vec<Buffer> {
        let mut out = Vec::new();
        for k in self.kda.iter().flatten() {
            out.push(k.s.clone());
            out.push(k.conv.clone());
            out.push(k.log_a.clone());
            out.push(k.log_k.clone());
            out.push(k.log_u.clone());
            out.push(k.log_x.clone());
        }
        for b in self.mla.iter().flatten() {
            out.push(b.clone());
        }
        out
    }
}
