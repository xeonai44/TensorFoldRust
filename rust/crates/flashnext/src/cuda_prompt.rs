//! The loaded engine and one stream's caches: the host slice `cuda_seq_parts`
//! and its tests drive (Engine fields, Seq caches, the zeroed carveout-view
//! allocation and deinit).
//!
//! Port of the host/sequence surface of
//! `zig/src/families/flashnext/cuda_prompt.zig` and `cuda_prompt_alloc.zig`
//! over the safe device seam. Model loading, kernels and the batched pass stay
//! device-bound.

use crate::cuda_carve::{Carved, Plan};
use crate::cuda_heads::Heads;
use crate::cuda_host::{free_buf, free_bufs, Device, DeviceBuf, DeviceError};
use crate::cuda_prompt_wt::VOCAB;

/// The owning compute stream (only an address in the host slice).
#[derive(Clone, Copy, Debug, Default)]
pub struct Stream;

/// The round graph cache's clear hook (`cuda_round_graph.Cache`).
#[derive(Clone, Copy, Debug, Default)]
pub struct RoundGraph;

impl RoundGraph {
    pub fn clear(&self) {}
}

/// One loaded checkpoint's host fields.
///
/// Upstream: `cuda_prompt.zig:73  pub const Engine`.
pub struct Engine<'a> {
    pub driver: &'a dyn Device,
    pub stream: &'a Stream,
    pub eos: i64,
    pub chunk: usize,
    pub heads: Heads,
    pub round_graph: RoundGraph,
    /// `TF_CUDA_CARVEOUT`: the carveout and the planes a contiguous cache
    /// keeps there; None: none.
    pub carve: Option<Plan<'a>>,
}

impl<'a> Engine<'a> {
    #[must_use]
    pub fn new(driver: &'a dyn Device, stream: &'a Stream, heads: Heads) -> Engine<'a> {
        Engine {
            driver,
            stream,
            eos: 0,
            chunk: 0,
            heads,
            round_graph: RoundGraph,
            carve: None,
        }
    }
}

/// `n` zeroed buffers, the first being `carved`'s borrowed planes (already
/// zeroed); a failure frees every buffer made so far.
///
/// Upstream: `cuda_prompt_alloc.zig:6  pub fn zeros`.
///
/// # Errors
/// The device allocation or fill refusal.
pub fn zeros(
    driver: &dyn Device,
    n: usize,
    len: usize,
    carved: &[DeviceBuf],
) -> Result<Vec<DeviceBuf>, DeviceError> {
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let buf = if i < carved.len() {
            carved[i]
        } else {
            match driver.alloc(len) {
                Ok(b) => b,
                Err(e) => {
                    free_bufs(driver, &mut out);
                    return Err(e);
                }
            }
        };
        out.push(buf);
        if i >= carved.len() {
            if let Err(e) = driver.fill8(buf.ptr, buf.len, 0) {
                free_bufs(driver, &mut out);
                return Err(e);
            }
        }
    }
    Ok(out)
}

/// One stream's caches. `fed` tokens have already gone through the model.
///
/// Upstream: `cuda_prompt.zig:480  pub const Seq`.
pub struct Seq<'a> {
    pub driver: &'a dyn Device,
    pub generation: u64,
    pub heads: Heads,
    pub conv: Vec<DeviceBuf>,
    pub state: Vec<DeviceBuf>,
    pub kc: Vec<DeviceBuf>,
    pub vc: Vec<DeviceBuf>,
    pub ikc: Vec<DeviceBuf>,
    pub pooled: Vec<DeviceBuf>,
    /// The carveout's planes, given back at deinit.
    pub carved: Carved<'a>,
    pub tail: DeviceBuf,
    pub history: [i64; 2],
    pub fed: usize,
    pub logits: Vec<u8>,
    pub cap: usize,
}

impl Seq<'_> {
    /// Frees owned buffers, returns carved planes and drops the logits slice.
    ///
    /// Upstream: `cuda_prompt.zig:507  pub fn deinit`.
    pub fn deinit(&mut self) {
        free_bufs(self.driver, &mut self.conv);
        free_bufs(self.driver, &mut self.state);
        free_bufs(self.driver, &mut self.kc);
        free_bufs(self.driver, &mut self.vc);
        free_bufs(self.driver, &mut self.ikc);
        free_bufs(self.driver, &mut self.pooled);
        self.carved.give();
        free_buf(self.driver, &mut self.tail);
        self.logits.clear();
    }
}

/// A fresh logits row buffer's size: `vocab * 2`.
pub const LOGITS_BYTES: usize = VOCAB * 2;
