//! The lane core's backend for Qwen27: one stream's DFlash2 trees
//! verified, kept and drafted on the shared round loop.
//!
//! Port of `zig/src/native/qwen27_lanes.zig` (443 lines) — the backend
//! vtable's qwen27 half. macOS-gated. The cost-cache timing walk rides
//! upstream's lanes.cost_cache/cost_rule (the port's lanes crate carries
//! both); this tranche ports the Metal backend's shape and walks, with
//! `measure`/`timeWindow` over the real cost cache next.

#![cfg(target_os = "macos")]

use tensorfold_core::tree_round as contract;
use tensorfold_core::tree_round_gpu;
use tensorfold_metal::{Buffer, MTLResourceOptions};
use tensorfold_lanes::backend::{self, Backend, DraftRequest, Feed, Window};
use tensorfold_lanes::stream::{Held, Stream};

use crate::dflash::draft::Draft;
use crate::decode_round::Runner;
use crate::dflash::selector::Tree;
use crate::round_plan::{Input, Round};

/// A window's rows at most: the pending row and a DFlash2 tree (upstream
/// qwen27_lanes.zig:9  max_rows).
pub const MAX_ROWS: usize = 16;
const RING: usize = 64;

fn options() -> MTLResourceOptions {
    MTLResourceOptions::StorageModeShared | MTLResourceOptions::HazardTrackingModeUntracked
}

/// Why the backend refused (upstream qwen27_lanes.zig's error set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    TargetBinding,
    StreamBusy,
    UnknownStream,
    CachePositionDiffers,
    SharedRoundsNotBuilt,
    HeldAndHostDrafts,
    WindowTooWide,
    PromptTooLong,
    NothingToKeep,
    NoDraftHead,
    TapsNotGathered,
    BadDraftPosition,
    DrawGpuFailure,
    NonfiniteLogits,
    KeepGpuFailure,
    NoSuchToken,
    Cancelled,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::TargetBinding => "the backend does not bind this runner",
            Error::StreamBusy => "the backend already holds a stream",
            Error::UnknownStream => "the stream is not this backend's",
            Error::CachePositionDiffers => "the stream's cache position differs",
            Error::SharedRoundsNotBuilt => "the backend is one stream's",
            Error::HeldAndHostDrafts => "a window carries both held and host drafts",
            Error::WindowTooWide => "the window is wider than the max rows",
            Error::PromptTooLong => "the prompt does not fit the runner",
            Error::NothingToKeep => "the keep names no rows",
            Error::NoDraftHead => "no drafter is attached",
            Error::TapsNotGathered => "the keep did not gather the taps",
            Error::BadDraftPosition => "the drafter's position differs from the runner's",
            Error::DrawGpuFailure => "the draw's command buffer failed",
            Error::NonfiniteLogits => "the logits carry a nonfinite score",
            Error::KeepGpuFailure => "the keep's command buffer failed",
            Error::NoSuchToken => "the handle names no drawn token",
            Error::Cancelled => "the stream was cancelled",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for Error {}

/// The backend (upstream qwen27_lanes.zig:13  Metal).
pub struct Metal {
    runner: *mut Runner,
    draft: Option<*mut Draft>,
    chunk: usize,
    nodes: u32,
    stream_set: bool,
    drawn: [u32; RING],
    next: u64,
    round: Option<Round>,
    ids: [u32; MAX_ROWS],
    parents: [i32; MAX_ROWS],
    pub rows: usize,
    tree: Option<Tree>,
    ops: tree_round_gpu::Ops,
    picks: Buffer,
    from_tree: usize,
    sampled: [u32; MAX_ROWS],
    gathered: usize,
    landing: [[f64; 2]; 16],
}

impl Metal {
    /// The runner rides the port's raw-pointer bridge (upstream `*Runner`).
    #[allow(clippy::not_unsafe_ptr_arg_deref)] // upstream's pointer signature
    pub fn init(runner: *mut Runner, draft: Option<*mut Draft>) -> Result<Metal, Error> {
        let r = unsafe { &*runner };
        if r.slots() != 1 {
            return Err(Error::TargetBinding);
        }
        let device = r.device();
        let ops = tree_round_gpu::Ops::init(&device).map_err(|_| Error::DrawGpuFailure)?;
        let picks = device.buffer_with_options(
            MAX_ROWS * std::mem::size_of::<contract::Pick>(),
            options(),
        );
        Ok(Metal {
            runner,
            draft,
            chunk: 128,
            nodes: MAX_ROWS as u32 - 1,
            stream_set: false,
            drawn: [0; RING],
            next: 0,
            round: None,
            ids: [0; MAX_ROWS],
            parents: [0; MAX_ROWS],
            rows: 0,
            tree: None,
            ops,
            picks,
            from_tree: 0,
            sampled: [0; MAX_ROWS],
            gathered: 0,
            landing: [[0.0; 2]; 16],
        })
    }

    /// What the round loop reads at setup: every round offers the drafter's
    /// whole tree (upstream qwen27_lanes.zig:53  facts).
    pub fn facts(&self) -> tensorfold_lanes::config::Model<'_> {
        let drafting = self.draft.is_some();
        tensorfold_lanes::config::Model {
            exact_width: if drafting { MAX_ROWS as u32 } else { 1 },
            mtp: drafting,
            speculate: drafting,
            speculate_early: false,
            drafts: self.nodes,
            draft_probabilities: true,
            window_costs: &[],
            batch_rows: MAX_ROWS as u32,
            max_streams: 1,
            ..tensorfold_lanes::config::Model::default()
        }
    }

    /// Take the stream whose prompt another driver prefilled into the
    /// runner and drafter (upstream qwen27_lanes.zig:61  attach).
    pub fn attach(&mut self, s: &mut Stream<'_>) -> Result<(), Error> {
        if self.stream_set {
            return Err(Error::StreamBusy);
        }
        let r = unsafe { &*self.runner };
        if r.offset(0) as usize != s.prompt_len {
            return Err(Error::CachePositionDiffers);
        }
        self.drop_round();
        self.drop_tree();
        self.stream_set = true;
        Ok(())
    }

    fn drop_round(&mut self) {
        self.round = None;
    }

    fn drop_tree(&mut self) {
        self.tree = None;
    }

    fn push(&mut self, token: u32) -> u64 {
        self.drawn[(self.next % RING as u64) as usize] = token;
        self.next += 1;
        self.next - 1
    }

    fn value(&self, feed: Feed) -> Result<u32, Error> {
        match feed {
            Feed::Value(v) => Ok(v),
            Feed::Handle(h) => {
                if h < self.next && self.next - h <= RING as u64 {
                    Ok(self.drawn[(h % RING as u64) as usize])
                } else {
                    Err(Error::NoSuchToken)
                }
            }
        }
    }

    /// Each of the first `rows` logits rows drawn at its position: argmax on
    /// the GPU, or the stream's keyed sampler (upstream qwen27_lanes.zig
    /// :172  draw).
    fn draw(
        &mut self,
        s: &Stream<'_>,
        rows: usize,
        positions: &[u64],
        out: &mut [u32],
    ) -> Result<(), Error> {
        let r = unsafe { &*self.runner };
        let (vocab, buffer) = r.logits();
        let vocab = vocab as u32;
        if let Some(sampling) = &s.sampling {
            for (rank, (t, &p)) in out[..rows]
                .iter_mut()
                .zip(positions[..rows].iter())
                .enumerate()
            {
                // the serial host's keyed sampler over the row's bf16 words
                // (upstream serial_host.choose's Logits.bf16 arm)
                let row_bytes = &buffer.bytes()[rank * vocab as usize * 2..]
                    [..vocab as usize * 2];
                let values: Vec<f64> = row_bytes
                    .chunks_exact(2)
                    .map(|b| {
                        f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16) as f64
                    })
                    .collect();
                let ids: Vec<u64> = (0..vocab as u64).collect();
                *t = tensorfold_engine::sampling::choose(
                    &values,
                    &ids,
                    p,
                    *sampling,
                )
                .map_err(|_| Error::NonfiniteLogits)? as u32;
            }
            return Ok(());
        }
        tensorfold_metal::pool(|| {
            let queue = r.queue_handle();
            let cb = tensorfold_metal::sync::CommandBuffer::from_queue(&queue);
            let pass = tensorfold_metal::sync::OwnedPass::compute(cb.clone());
            let e = pass.encoder();
            self.ops
                .argmax(
                    &e,
                    &tree_round_gpu::Ref { buf: buffer, off: 0 },
                    &tree_round_gpu::Ref { buf: &self.picks, off: 0 },
                    contract::Argmax {
                        rows: rows as u32,
                        vocab,
                        stride: vocab,
                    },
                )
                .map_err(|_| Error::DrawGpuFailure)?;
            pass.end();
            cb.commit();
            cb.wait();
            if cb.failure().is_some() {
                return Err(Error::DrawGpuFailure);
            }
            let picks_bytes = self.picks.bytes();
            for (i, t) in out[..rows].iter_mut().enumerate() {
                let raw: contract::Pick = unsafe {
                    std::ptr::read(picks_bytes.as_ptr().add(i * std::mem::size_of::<contract::Pick>()) as *const contract::Pick)
                };
                if raw.token == contract::INVALID_TOKEN || raw.nonfinite != 0 {
                    return Err(Error::NonfiniteLogits);
                }
                *t = raw.token;
            }
            Ok(())
        })
    }

    /// Keep the verified rows on `path`; the last kept row's logits become
    /// row 0, where a one-token step leaves them (upstream qwen27_lanes.zig
    /// :194  commitPath).
    fn commit_path(&mut self, path: &[u32]) -> Result<(), Error> {
        self.observe(path);
        self.drop_round();
        let Some(d_ptr) = self.draft else {
            let r = unsafe { &mut *self.runner };
            let round = self.round.take().expect("a held round");
            r.keep(&round, &[path]).map_err(|_| Error::NothingToKeep)?;
            let last = path[path.len() - 1];
            if last == 0 {
                return Ok(());
            }
            let (vocab, buffer) = r.logits();
            let bytes = vocab * 2;
            let moved: Vec<u8> = buffer.bytes()[last as usize * bytes..][..bytes].to_vec();
            // the frame's logits slab is the runner's own buffer; the copy
            // lands through the frame's field
            let mut buf = buffer.clone();
            buf.bytes_mut()[..bytes].copy_from_slice(&moved);
            return Ok(());
        };
        self.commit_device(unsafe { &mut *d_ptr }, path)
    }

    /// One command buffer keeps the path's cache rows, gathers its taps and
    /// moves its last logits to row 0 (upstream qwen27_lanes.zig:211
    /// commitDevice).
    fn commit_device(&mut self, d: &mut Draft, path: &[u32]) -> Result<(), Error> {
        let g = d.generation_mut().ok_or(Error::NoDraftHead)?;
        let r = unsafe { &mut *self.runner };
        let result = contract::RoundResult {
            status: 0,
            stop: 0,
            nonfinite: 0,
            consumed_count: path.len() as u32,
            emitted_count: path.len() as u32,
            matched_count: 0,
            bonus_emitted: 0,
            pending_valid: 0,
            pending_token: 0,
            reserved: 0,
            path: {
                let mut p = [0u32; contract::MAX_ROWS];
                p[..path.len()].copy_from_slice(path);
                p
            },
            tokens: [0u32; contract::MAX_ROWS],
        };
        g.write_matcher_result(&result);
        r.taps_complete().map_err(|_| Error::BadDraftPosition)?;
        // the queue and the taps' handles ride the closure without the
        // runner's borrow (upstream's direct field reads)
        let queue = r.queue_handle();
        let taps_buffer = r.taps_buffer();
        let (logit_words, buffer) = r.logits();
        let vocab = logit_words as u32;
        tensorfold_metal::pool(|| {

            let cb = tensorfold_metal::sync::CommandBuffer::from_queue(&queue);
            let pass = tensorfold_metal::sync::OwnedPass::compute(cb.clone());
            // the matcher and keep fence their own dependencies
            let e = pass.encoder();
            let result_buffer = g.matcher_buffer(4).clone();
            let result_ref =
                tensorfold_core::tree_commit_gpu::Ref { buf: &result_buffer, off: 0 };
            unsafe { &mut *self.runner }
                .keep_device(self.round.as_ref().expect("a held round"), &e, g.commit_ops(), &result_ref)
                .map_err(|_| Error::KeepGpuFailure)?;
            g.commit_taps_and_head(&e, &result_ref, buffer, taps_buffer, vocab, self.rows as u32)
                .map_err(|_| Error::KeepGpuFailure)?;
            pass.end();
            cb.commit();
            cb.wait();
            if cb.failure().is_some() {
                unsafe { &mut *self.runner }.fail();
                return Err(Error::KeepGpuFailure);
            }
            unsafe { &mut *self.runner }
                .complete_device_keep(self.round.as_ref().expect("a held round"), path)
                .map_err(|_| Error::KeepGpuFailure)?;
            self.gathered = path.len();
            Ok(())
        })
    }

    /// A verify whose rows all stayed keeps them before anything else
    /// (upstream qwen27_lanes.zig:236  settle).
    fn settle(&mut self) -> Result<(), Error> {
        if self.round.is_none() {
            return Ok(());
        }
        let path: Vec<u32> = (0..self.rows as u32).collect();
        self.commit_path(&path)
    }

    /// The drafter reads the target's taps of the kept rows, which the keep
    /// gathered in path order (upstream qwen27_lanes.zig:245  absorb).
    fn absorb(&mut self, d: &mut Draft, path: &[u32]) -> Result<(), Error> {
        if self.gathered != path.len() {
            return Err(Error::TapsNotGathered);
        }
        self.gathered = 0;
        d.absorb_gathered(path.len() as u32)
            .map_err(|_| Error::BadDraftPosition)
    }

    /// How many drafts are the held tree's first nodes with their own
    /// parents (0: copies, fills or a chain) (upstream qwen27_lanes.zig:298
    /// treeRows).
    fn tree_rows(&self, w: &Window<'_>) -> usize {
        let Some(t) = &self.tree else { return 0 };
        let n = w.tokens.len();
        if w.held > 0
            || n == 0
            || n > t.tokens.len()
            || w.tokens != &t.tokens[..n]
        {
            return 0;
        }
        let Some(parents) = w.parents else {
            return if is_chain(&t.parents[..n]) { n } else { 0 };
        };
        for (row, &node) in parents[1..].iter().zip(t.parents[..n].iter()) {
            if *row != node + 1 {
                return 0;
            }
        }
        n
    }

    /// A node's own log-probability under the drafter (its path score less
    /// its parent's) (upstream qwen27_lanes.zig:309  local).
    fn local(t: &Tree, i: usize) -> f64 {
        let parent = t.parents[i];
        t.scores[i] - if parent >= 0 { t.scores[parent as usize] } else { 0.0 }
    }

    fn bucket(own: f64) -> usize {
        15usize.min((0.0f64.max((own / -0.5).floor())) as usize)
    }

    /// Count every proposed node whose parent row was kept, and those the
    /// target drew, by own log-probability (upstream qwen27_lanes.zig:319
    /// observe).
    fn observe(&mut self, path: &[u32]) {
        let Some(t) = &self.tree else { return };
        if self.from_tree == 0 {
            return;
        }
        let mut kept = [false; MAX_ROWS];
        for &r in path {
            kept[r as usize] = true;
        }
        for (i, (&token, &parent)) in t.tokens.iter().zip(t.parents.iter()).enumerate() {
            let parent_row = (parent + 1) as usize;
            if parent_row > self.from_tree || !kept[parent_row] {
                continue;
            }
            let x = &mut self.landing[Self::bucket(Self::local(t, i))];
            x[0] += 1.0;
            if token == self.sampled[parent_row] {
                x[1] += 1.0;
            }
        }
    }

}

/// Held drafts the core reads as a chain: the tree's first-child path,
/// last token repeated (upstream qwen27_lanes.zig:331  heldChain).
fn held_chain(tree: Option<&Tree>, pending: u32, out: &mut [u32]) {
    let mut n = 0usize;
    if let Some(t) = tree {
        let mut parent = -1i32;
        for (i, (&token, &p)) in t.tokens.iter().zip(t.parents.iter()).enumerate() {
            if n == out.len() {
                break;
            }
            if p != parent {
                continue;
            }
            out[n] = token;
            n += 1;
            parent = i as i32;
        }
    }
    let fill = if n > 0 { out[n - 1] } else { pending };
    for x in out[n..].iter_mut() {
        *x = fill;
    }
}

/// The backend's refusals into the lanes error (the family's words ride
/// the Backend message).
fn to_lanes(e: Error) -> tensorfold_lanes::Error {
    tensorfold_lanes::Error::Backend(e.to_string())
}

impl From<Error> for tensorfold_lanes::Error {
    fn from(e: Error) -> Self {
        to_lanes(e)
    }
}

fn is_chain(parents: &[i32]) -> bool {
    for (i, &p) in parents.iter().enumerate() {
        if p != i as i32 - 1 {
            return false;
        }
    }
    true
}

impl Backend for Metal {
    #[allow(clippy::too_many_lines)]
    #[allow(clippy::not_unsafe_ptr_arg_deref)] // the crate's stream contract
    fn prefill(&mut self, s: *mut Stream<'_>) -> Result<(), tensorfold_lanes::Error> {
        let s = unsafe { &mut *s };
        let ids: Vec<u32> = s.prompt().to_vec();
        if ids.is_empty()
            || ids.len() + s.max_new as usize + MAX_ROWS
                > unsafe { (*self.runner).capacity() } as usize
        {
            return Err(to_lanes(Error::PromptTooLong));
        }
        self.stream_set = true;
        let _ = self.settle();
        self.drop_round();
        self.drop_tree();
        if s.is_cancelled() {
            return Err(to_lanes(Error::Cancelled));
        }
        let mut at = 0usize;
        while at < ids.len() {
            if s.is_cancelled() {
                return Err(to_lanes(Error::Cancelled));
            }
            let n = self.chunk.min(ids.len() - at);
            let last = at + n == ids.len();
            let part = &ids[at..][..n];
            match self.draft {
                Some(d) => unsafe { &mut *d }
                    .prompt_chunk(part, last)
                    .map_err(|_| Error::BadDraftPosition)?,
                None => {
                    let r = unsafe { &mut *self.runner };
                    let mut session = crate::session::Session {
                        runner: r,
                        reference_tree: false,
                    };
                    session
                        .prompt_chunk(part, last)
                        .map_err(|_| to_lanes(Error::PromptTooLong))?;
                }
            }
            at += n;
        }
        Ok(())
    }

    #[allow(clippy::not_unsafe_ptr_arg_deref)] // the crate's stream contract
    fn first(&mut self, s: *mut Stream<'_>, position: u64) -> Result<u64, tensorfold_lanes::Error> {
        let s = unsafe { &mut *s };
        if !self.stream_set {
            return Err(to_lanes(Error::UnknownStream));
        }
        let mut token = [0u32; 1];
        self.draw(s, 1, &[position], &mut token).map_err(to_lanes)?;
        Ok(self.push(token[0]))
    }

    #[allow(clippy::not_unsafe_ptr_arg_deref)] // the crate's stream contract
    fn queue(&mut self, s: *mut Stream<'_>, feed: Feed, position: u64) -> Result<u64, tensorfold_lanes::Error> {
        let s = unsafe { &mut *s };
        if !self.stream_set {
            return Err(to_lanes(Error::UnknownStream));
        }
        self.settle().map_err(to_lanes)?;
        let token = self.value(feed)?;
        match self.draft {
            Some(d) => unsafe { &mut *d }
                .advance(token)
                .map_err(|_| Error::BadDraftPosition)?,
            None => {
                let r = unsafe { &mut *self.runner };
                let mut session = crate::session::Session {
                    runner: r,
                    reference_tree: false,
                };
                session.step(token).map_err(|_| to_lanes(Error::NothingToKeep))?;
            }
        }
        let mut next = [0u32; 1];
        self.draw(s, 1, &[position], &mut next).map_err(to_lanes)?;
        Ok(self.push(next[0]))
    }

    fn read(&mut self, handle: u64) -> Result<u32, tensorfold_lanes::Error> {
        self.value(Feed::Handle(handle)).map_err(to_lanes)
    }

    /// The stream's window (pending token, then its drafts as a chain or
    /// tree) in one forward, every row drawn (upstream qwen27_lanes.zig:282
    /// verifyFn; the stream rides the port's raw-stream bridge).
    #[allow(clippy::not_unsafe_ptr_arg_deref)] // the crate's stream contract
    fn verify(&mut self, windows: &[Window<'_>], out: &mut [backend::Verified<'_>]) -> Result<(), tensorfold_lanes::Error> {
        if windows.len() != 1 {
            return Err(to_lanes(Error::SharedRoundsNotBuilt));
        }
        let w = &windows[0];
        if w.held > 0 && !w.tokens.is_empty() {
            return Err(to_lanes(Error::HeldAndHostDrafts));
        }
        self.settle().map_err(to_lanes)?;
        let rows = w.rows();
        if rows > MAX_ROWS {
            return Err(to_lanes(Error::WindowTooWide));
        }
        self.ids[0] = w.pending;
        if w.held > 0 {
            let pending = self.ids[0];
            let tree = self.tree.take();
            held_chain(tree.as_ref(), pending, &mut self.ids[1..rows]);
            self.tree = tree;
        } else {
            self.ids[1..rows].copy_from_slice(w.tokens);
        }
        self.from_tree = self.tree_rows(w);
        if let Some(p) = w.parents {
            self.parents[..rows].copy_from_slice(p);
        } else {
            for (r, p) in self.parents[..rows].iter_mut().enumerate() {
                *p = r as i32 - 1;
            }
        }
        let r = unsafe { &*self.runner };
        let round = Round::init(
            &[Input {
                slot: 0,
                start: r.offset(0),
                capacity: r.capacity(),
                ids: &self.ids[..rows],
                parents: Some(&self.parents[..rows]),
            }],
            r.conv_kernel() as u32,
            r.slots(),
            r.vocab(),
        )
        .map_err(|_| to_lanes(Error::WindowTooWide))?;
        unsafe { &mut *self.runner }
            .verify_head(&round, crate::forward::Head::All)
            .map_err(|_| to_lanes(Error::WindowTooWide))?;
        self.round = Some(round);
        self.rows = rows;
        let mut sampled = vec![0u32; rows];
        self.draw(unsafe { &*w.stream }, rows, w.positions, &mut sampled)?;
        out[0].sampled[..rows].copy_from_slice(&sampled);
        self.sampled[..rows].copy_from_slice(&sampled);
        out[0].drafts[..rows - 1].copy_from_slice(&self.ids[1..rows]);
        Ok(())
    }

    fn keep(&mut self, _windows: &[Window<'_>], paths: &[&[u32]]) -> Result<(), tensorfold_lanes::Error> {
        if self.round.is_none()
            || paths[0].is_empty()
            || paths[0][0] != 0
        {
            return Err(to_lanes(Error::NothingToKeep));
        }
        self.commit_path(paths[0]).map_err(to_lanes)
    }

    /// The drafter absorbs the kept rows, then proposes the next round's
    /// tree from the stream's pending token (upstream qwen27_lanes.zig:367
    /// draftFn).
    fn draft(&mut self, requests: &[DraftRequest<'_, '_>]) -> Result<(), tensorfold_lanes::Error> {
        if requests.len() != 1 {
            return Err(to_lanes(Error::SharedRoundsNotBuilt));
        }
        let r = &requests[0];
        let Some(d_ptr) = self.draft else {
            return Err(to_lanes(Error::NoDraftHead));
        };
        let d = unsafe { &mut *d_ptr };
        self.settle().map_err(to_lanes)?;
        self.drop_tree();
        if let Some(rows) = r.rows {
            self.absorb(d, rows).map_err(to_lanes)?;
        }
        let g = d.generation().ok_or(Error::NoDraftHead)?;
        if g.committed_end() != unsafe { &*self.runner }.offset(0) as u64 {
            return Err(to_lanes(Error::BadDraftPosition));
        }
        let room = unsafe { &*self.runner }.capacity() - unsafe { &*self.runner }.offset(0);
        if r.depth == 0 || room < 2 {
            return Ok(());
        }
        let pending = if r.rows.is_some() {
            *r.follow.last().ok_or(Error::NothingToKeep)?
        } else {
            self.value(r.first.ok_or(Error::NothingToKeep)?)?
        };
        let nodes = r.depth.min(self.nodes).min(room - 1);
        self.tree = Some(
            d.propose(pending, nodes)
                .map_err(|_| Error::BadDraftPosition)?,
        );
        Ok(())
    }

    /// Each held node's chance of landing: its own given its parent (e^own
    /// as the prior) times its parent's (upstream qwen27_lanes.zig:397
    /// probabilitiesFn).
    fn probabilities(&mut self, _s: *mut Stream<'_>, out: &mut [f64]) -> Result<bool, tensorfold_lanes::Error> {
        let Some(t) = &self.tree else { return Ok(false) };
        if out.len() > t.scores.len() {
            return Ok(false);
        }
        // the parents' own values first (a node's parent precedes it, so
        // one pass in order with a copy of the input works; upstream reads
        // out[parent] live, which the copy reproduces)
        let prior: Vec<f64> = out.to_vec();
        for (i, p) in out.iter_mut().enumerate() {
            let own = Self::local(t, i);
            let x = self.landing[Self::bucket(own)];
            let parent = t.parents[i];
            *p = (x[1] + 2.0 * own.exp()) / (x[0] + 2.0)
                * if parent >= 0 { prior[parent as usize] } else { 1.0 };
        }
        Ok(true)
    }

    fn tree(&mut self, _s: *mut Stream<'_>) -> Result<Option<Held>, tensorfold_lanes::Error> {
        let Some(t) = &self.tree else { return Ok(None) };
        Ok(Some(Held {
            count: t.tokens.len() as u32,
            tokens: Some(t.tokens.clone()),
            parents: Some(t.parents.clone()),
        }))
    }

    fn release(&mut self, _s: *mut Stream<'_>) {
        let _ = self.settle();
        self.drop_round();
        self.drop_tree();
        self.stream_set = false;
    }
}
