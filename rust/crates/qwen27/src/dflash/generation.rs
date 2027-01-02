//! Host-controlled draft rounds keep only consumed rows and leave the
//! final emitted bonus token pending.
//!
//! Port of `zig/src/families/qwen27/dflash/generation.zig` (197 lines) —
//! the drafter's generation over the target's runner. macOS-gated.

#![cfg(target_os = "macos")]

use tensorfold_core::tree_commit_gpu;
use tensorfold_core::tree_round::Decoded;
use tensorfold_core::tree_round_gpu;
use tensorfold_metal::sync::{CommandBuffer, OwnedPass};
use tensorfold_metal::{Buffer, MTLResourceOptions};

use crate::decode_round::Runner;
use crate::dflash::round_gpu::Matcher;
use crate::dflash::runtime_model::Model as Draft;
use crate::dflash::selector::Tree;
use crate::round_plan::{Input, Round};
use crate::session::{Session as TargetSession, SessionError};

/// Why a generation refused (upstream generation.zig's error set over the
/// shared one).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    TargetBinding,
    BadDraftContext,
    BadDraftOptions,
    BadDraftPosition,
    ContextFull,
    EmptyAcceptedDraft,
    DraftTapGpuFailure,
    DraftKeepGpuFailure,
    BadPrompt,
    RoundNotReady,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::TargetBinding => "the drafter does not bind this target",
            Error::BadDraftContext => "the draft's context walk is wrong",
            Error::BadDraftOptions => "the draft's options are wrong",
            Error::BadDraftPosition => "the draft's draw position is wrong",
            Error::ContextFull => "the target's context is full",
            Error::EmptyAcceptedDraft => "the accepted draft is empty",
            Error::DraftTapGpuFailure => "the taps' gather failed on the GPU",
            Error::DraftKeepGpuFailure => "the keep's gather failed on the GPU",
            Error::BadPrompt => "the prompt does not fit the runner",
            Error::RoundNotReady => "the runner is not ready for this round",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for Error {}

fn options() -> MTLResourceOptions {
    MTLResourceOptions::StorageModeShared | MTLResourceOptions::HazardTrackingModeUntracked
}

/// One round's accounting (upstream generation.zig:8  Result — the port
/// names it GenResult, std's Result is in scope).
#[derive(Debug, Default, Clone)]
pub struct GenResult {
    pub tokens: Vec<u32>,
    pub rounds: usize,
    pub verified: usize,
    pub matched: usize,
    pub min_rows: u32,
}

/// The drafter's generation (upstream generation.zig:10  Generation).
pub struct Generation {
    runner: *mut Runner,
    draft: *mut Draft,
    kept: Buffer,
    taps: Buffer,
    matcher: Matcher,
    commit: tree_commit_gpu::Ops,
    /// the accept's round result (the upstream inlined loop's local)
    last_accepted: Option<Decoded>,
}

impl Generation {
    /// The generation's binding (upstream generation.zig:14  init). The
    /// runner and the drafter ride the port's raw-pointer bridge.
    #[allow(clippy::not_unsafe_ptr_arg_deref)] // upstream's pointer signature
    pub fn init(runner: *mut Runner, draft: *mut Draft) -> Result<Generation, Error> {
        let r = unsafe { &mut *runner };
        let d = unsafe { &*draft };
        if !std::ptr::eq(r.model_ptr(), d.backend.target)
            || r.slots() != 1
            || r_hidden(r) != d.graph.config.hidden as usize
            || r_layers(r) != d.graph.config.target_layers
        {
            return Err(Error::TargetBinding);
        }
        r.capture_taps(true);
        unsafe { (*runner).taps_set_ids(d.graph.config.taps_usize_5()) };
        let device = unsafe { (*runner).device() };
        let kept = device.buffer_with_options(128 * 4, options());
        let taps =
            device.buffer_with_options(128 * d.graph.config.tap_width() as usize * 2, options());
        let matcher = Matcher::init(&device).map_err(|_| Error::DraftKeepGpuFailure)?;
        let commit = tree_commit_gpu::Ops::init(&device).map_err(|_| Error::DraftKeepGpuFailure)?;
        Ok(Generation {
            runner,
            draft,
            kept,
            taps,
            matcher,
            commit,
            last_accepted: None,
        })
    }

    /// The accepted path's taps into the drafter's ring (upstream
    /// generation.zig:31  absorb).
    fn absorb(&mut self, path: &[u32]) -> Result<(), Error> {
        let r = unsafe { &mut *self.runner };
        let d = unsafe { &mut *self.draft };
        self.kept.bytes_mut()[..path.len() * 4].copy_from_slice(by_u32(path));
        let queue = r.queue_handle();
        let cb = CommandBuffer::from_queue(&queue);
        let pass = OwnedPass::compute(cb.clone());
        let e = pass.encoder();
        let glue = r.glue();
        r.taps_accepted(glue, &e, path, &self.kept, &self.taps)
            .map_err(|_| Error::DraftTapGpuFailure)?;
        pass.end();
        cb.commit();
        cb.wait();
        if cb.failure().is_some() {
            return Err(Error::DraftTapGpuFailure);
        }
        d.absorb(
            &crate::dflash::runtime_frame::Ref::whole(self.taps.clone()),
            path.len() as u32,
        )
        .map_err(|_| Error::BadDraftContext)?;
        if d.committed_end != r.offset(0) as u64 {
            return Err(Error::BadDraftPosition);
        }
        Ok(())
    }

    /// One decoded token with its tap (upstream generation.zig:48
    /// advance).
    pub fn advance(&mut self, token: u32) -> Result<(), Error> {
        {
            let r = unsafe { &mut *self.runner };
            let mut session = TargetSession {
                runner: r,
                reference_tree: false,
            };
            session.step(token).map_err(map_session)?;
        }
        self.absorb(&[0])
    }

    /// One prompt chunk with its taps (upstream generation.zig:52
    /// promptChunk).
    pub fn prompt_chunk(&mut self, ids: &[u32], last: bool) -> Result<(), Error> {
        {
            let r = unsafe { &mut *self.runner };
            let d = unsafe { &*self.draft };
            if r.state().0
                || d.backend.failed
                || d.committed_end != r.offset(0) as u64
                || ids.is_empty()
                || ids.len() > 128
            {
                return Err(Error::BadDraftContext);
            }
            let mut session = TargetSession {
                runner: r,
                reference_tree: false,
            };
            session.prompt_chunk(ids, last).map_err(map_session)?;
        }
        let path: Vec<u32> = (0..ids.len() as u32).collect();
        self.absorb(&path)
    }

    /// `prompt_chunk` with decoded rows' arithmetic (upstream
    /// generation.zig:62  decodeChunk).
    pub fn decode_chunk(&mut self, ids: &[u32], last: bool) -> Result<(), Error> {
        {
            let r = unsafe { &mut *self.runner };
            let d = unsafe { &*self.draft };
            if r.state().0
                || d.backend.failed
                || d.committed_end != r.offset(0) as u64
                || ids.is_empty()
                || ids.len() > 128
            {
                return Err(Error::BadDraftContext);
            }
            let mut session = TargetSession {
                runner: r,
                reference_tree: false,
            };
            session.decode_chunk(ids, last).map_err(map_session)?;
        }
        let path: Vec<u32> = (0..ids.len() as u32).collect();
        self.absorb(&path)
    }

    /// Prompt chunks of up to `chunk` rows (upstream generation.zig:71
    /// prefill).
    pub fn prefill(&mut self, ids: &[u32], chunk: usize) -> Result<(), Error> {
        {
            let r = unsafe { &*self.runner };
            let d = unsafe { &*self.draft };
            if r.state().0
                || d.backend.failed
                || d.backend.frame.active()
                || d.backend.transaction.is_some()
                || d.committed_end != 0
                || r.offset(0) != 0
                || chunk == 0
                || chunk > 128
            {
                return Err(Error::BadDraftContext);
            }
        }
        let mut first = 0usize;
        while first < ids.len() {
            let count = (ids.len() - first).min(chunk);
            let last = first + count == ids.len();
            self.prompt_chunk(&ids[first..][..count], last)?;
            first += count;
        }
        Ok(())
    }

    /// The verified round's accept (upstream generation.zig:81  accept).
    /// The matcher's ops (the lanes backend's keep walk).
    pub fn commit_ops(&self) -> &tree_commit_gpu::Ops {
        &self.commit
    }

    /// The matcher's result buffer (the lanes backend's result write).
    pub fn matcher_buffer(&self, index: usize) -> &Buffer {
        self.matcher.buffer_ref(index)
    }

    /// The matcher's result bytes (the lanes backend's readback).
    pub fn matcher_result_bytes(&self) -> &[u8] {
        self.matcher.result_bytes()
    }

    /// The result's write (the lanes backend's host-built keep metadata).
    pub fn write_matcher_result(&mut self, result: &tensorfold_core::tree_round::RoundResult) {
        self.matcher.write_result(result);
    }

    /// The commit walks' taps + head (the lanes backend's keep).
    pub fn commit_taps_and_head(
        &self,
        e: &tensorfold_metal::Encoder<'_>,
        result: &tree_commit_gpu::Ref<'_>,
        logits: &tensorfold_metal::Buffer,
        taps: Buffer,
        vocab: u32,
        rows: u32,
    ) -> Result<(), Error> {
        self.commit
            .taps(
                e,
                result,
                &tree_commit_gpu::Ref {
                    buf: &self.runner_taps(),
                    off: 0,
                },
                &tree_commit_gpu::Ref { buf: &taps, off: 0 },
                tree_commit_gpu::Taps {
                    rows,
                    width: self.runner_taps_width(),
                    capacity: self.runner_taps_capacity(),
                    planes: 5,
                },
            )
            .map_err(|_| Error::DraftKeepGpuFailure)?;
        self.commit
            .head(
                e,
                result,
                &tree_commit_gpu::Ref {
                    buf: logits,
                    off: 0,
                },
                tree_commit_gpu::Head {
                    rows,
                    width: vocab,
                    stride: vocab,
                },
            )
            .map_err(|_| Error::DraftKeepGpuFailure)
    }

    fn runner_taps(&self) -> tensorfold_metal::Buffer {
        unsafe { (*self.runner).taps_buffer() }
    }

    fn runner_taps_width(&self) -> u32 {
        unsafe { (*self.runner).taps_width() }
    }

    fn runner_taps_capacity(&self) -> u32 {
        unsafe { (*self.runner).taps_capacity() }
    }

    /// The drafter's committed end (the lanes backend's position gate).
    pub fn committed_end(&self) -> u64 {
        unsafe { &*self.draft }.committed_end
    }

    /// The drafter's proposal tree (the lanes backend's draft walk).
    pub fn propose(
        &mut self,
        pending: u32,
        nodes: u32,
    ) -> Result<crate::dflash::selector::Tree, Error> {
        unsafe { &mut *self.draft }
            .propose(pending, nodes)
            .map_err(|_| Error::BadDraftOptions)
    }

    /// The committed path's taps into the drafter's ring (upstream's
    /// private absorb; the lanes backend's absorb reads it).
    pub fn absorb_ring(&mut self, taps: Buffer, rows: u32) -> Result<(), Error> {
        let model = unsafe { &mut *self.draft };
        model
            .absorb(&crate::dflash::runtime_frame::Ref::whole(taps), rows)
            .map_err(|_| Error::BadDraftContext)
    }

    /// The gathered taps' buffer (the lanes backend's absorb).
    pub fn taps_buffer(&self) -> Buffer {
        self.taps.clone()
    }

    fn accept(
        &mut self,
        round: &Round,
        ids: &[u32],
        parents: &[i32],
        budget: u32,
        eos: &[u32],
    ) -> Result<Decoded, Error> {
        let r = unsafe { &mut *self.runner };
        let result = (|| -> Result<Decoded, Error> {
            r.taps_complete().map_err(|_| Error::BadDraftContext)?;
            let queue = r.queue_handle();
            let cb = CommandBuffer::from_queue(&queue);
            let pass = OwnedPass::compute(cb.clone());
            // the matcher and keep fence their own dependencies; taps and
            // head read only the matcher's result
            let e = pass.encoder();
            let logits = r.logits_ref();
            let logits_ref = tree_commit_gpu_ref_of(&logits);
            let width = r_vocab(r);
            let shape = self
                .matcher
                .encode(&e, &logits_ref, ids, parents, width, budget, eos)
                .map_err(|_| Error::BadDraftOptions)?;
            let result_buffer = self.matcher.buffer(4);
            let result = tree_commit_gpu::Ref {
                buf: &result_buffer,
                off: 0,
            };
            let logits_commit = tree_commit_gpu::Ref {
                buf: &logits.buffer,
                off: logits.offset,
            };
            r.keep_device(round, &e, &self.commit, &result)
                .map_err(|_| Error::RoundNotReady)?;
            self.commit
                .taps(
                    &e,
                    &result,
                    &tree_commit_gpu::Ref {
                        buf: &r.taps_buffer(),
                        off: 0,
                    },
                    &tree_commit_gpu::Ref {
                        buf: &self.taps,
                        off: 0,
                    },
                    tree_commit_gpu::Taps {
                        rows: shape.rows,
                        width: r.taps_width(),
                        capacity: r.taps_capacity(),
                        planes: 5,
                    },
                )
                .map_err(|_| Error::DraftKeepGpuFailure)?;
            self.commit
                .head(
                    &e,
                    &result,
                    &logits_commit,
                    tree_commit_gpu::Head {
                        rows: shape.rows,
                        width,
                        stride: width,
                    },
                )
                .map_err(|_| Error::DraftKeepGpuFailure)?;
            pass.end();
            cb.commit();
            cb.wait();
            if cb.failure().is_some() {
                return Err(Error::DraftKeepGpuFailure);
            }
            let accepted = self.matcher.read(shape).map_err(|_| Error::RoundNotReady)?;
            r.complete_device_keep(round, &accepted.path)
                .map_err(|_| Error::RoundNotReady)?;
            let dr = unsafe { &mut *self.draft };
            dr.absorb(
                &crate::dflash::runtime_frame::Ref::whole(self.taps.clone()),
                accepted.path.len() as u32,
            )
            .map_err(|_| Error::BadDraftContext)?;
            if dr.committed_end != r.offset(0) as u64 {
                return Err(Error::BadDraftPosition);
            }
            Ok(accepted)
        })();
        if result.is_err() {
            unsafe { (*self.runner).fail() };
        }
        result
    }

    /// Greedy rounds to the count or an eos (upstream generation.zig:106
    /// run).
    pub fn run(
        &mut self,
        count: usize,
        force_length: bool,
        nodes: usize,
    ) -> Result<GenResult, Error> {
        self.run_impl(count, force_length, nodes, None, false)
    }

    /// The batched round's one proposal (upstream generation.zig:110
    /// runBatch).
    pub fn run_batch(
        &mut self,
        count: usize,
        nodes: usize,
        eos: &[u32],
        already_delivered: bool,
    ) -> Result<GenResult, Error> {
        if count == 0 || count > 16 || eos.len() > 16 {
            return Err(Error::BadDraftOptions);
        }
        self.run_impl(count, false, nodes, Some(eos), already_delivered)
    }

    /// One verified round (upstream generation.zig:115  runRound).
    pub fn run_round(
        &mut self,
        remaining: u32,
        nodes: usize,
        eos: &[u32],
        already_delivered: bool,
    ) -> Result<GenResult, Error> {
        {
            let r = unsafe { &*self.runner };
            let d = unsafe { &*self.draft };
            if r.state().0
                || r.state().1
                || r.offset(0) == 0
                || d.backend.failed
                || d.backend.frame.active()
                || d.backend.transaction.is_some()
                || d.committed_end != r.offset(0) as u64
                || d.committed_end == 0
                || nodes == 0
                || nodes > 15
                || eos.len() > 16
            {
                return Err(Error::BadDraftOptions);
            }
            if eos.iter().any(|&token| token >= r_vocab(r)) {
                return Err(Error::BadDraftOptions);
            }
        }
        if remaining == 0 {
            return Ok(GenResult::default());
        }
        let pending = {
            let r = unsafe { &mut *self.runner };
            let session = TargetSession {
                runner: r,
                reference_tree: false,
            };
            session.greedy().map_err(|_| Error::RoundNotReady)?
        };
        if !already_delivered {
            return Ok(GenResult {
                tokens: vec![pending],
                rounds: 0,
                verified: 0,
                matched: 0,
                min_rows: 0,
            });
        }
        if eos.contains(&pending) {
            return Ok(GenResult::default());
        }
        let (capacity, offset0) = {
            let r = unsafe { &*self.runner };
            (r.capacity(), r.offset(0))
        };
        let available = capacity - offset0;
        if available == 0 {
            return Err(Error::ContextFull);
        }
        let offered = nodes.min((available - 1) as usize) as u32;
        let mut tree = {
            let d = unsafe { &mut *self.draft };
            d.propose(pending, offered)
                .map_err(|_| Error::BadDraftOptions)?
        };
        let result = self.accept_tree(&mut tree, pending, remaining, eos);
        drop(tree);
        let (verified, matched, min_rows, rounds) = result?;
        let tokens = self
            .last_accepted
            .as_ref()
            .map(|a| a.tokens.clone())
            .unwrap_or_default();
        self.last_accepted = None;
        Ok(GenResult {
            tokens,
            rounds,
            verified,
            matched,
            min_rows,
        })
    }

    /// One round's accept walk over a built tree (the runImpl loop's body;
    /// the upstream inlines it).
    #[allow(clippy::type_complexity)]
    fn accept_tree(
        &mut self,
        tree: &mut Tree,
        pending: u32,
        remaining: u32,
        eos: &[u32],
    ) -> std::result::Result<(usize, usize, u32, usize), Error> {
        let r = unsafe { &mut *self.runner };
        let parents = tree.verify_parents().map_err(|_| Error::BadDraftOptions)?;
        let mut ids = Vec::with_capacity(tree.tokens.len() + 1);
        ids.push(pending);
        ids.extend_from_slice(&tree.tokens);
        let round = Round::init(
            &[Input {
                slot: 0,
                start: r.offset(0),
                capacity: r.capacity(),
                ids: &ids,
                parents: Some(&parents),
            }],
            r.conv_kernel() as u32,
            r.slots(),
            r_vocab(r),
        )
        .map_err(|_| Error::BadDraftOptions)?;
        r.verify_head(&round, crate::forward::Head::All)
            .map_err(|_| Error::RoundNotReady)?;
        let accepted = self.accept(&round, &ids, &parents, remaining, eos)?;
        if accepted.path.is_empty()
            || accepted.tokens.is_empty()
            || accepted.tokens.len() > 16.min(remaining as usize)
        {
            return Err(Error::EmptyAcceptedDraft);
        }
        self.last_accepted = Some(accepted);
        Ok((
            ids.len(),
            self.last_accepted.as_ref().unwrap().matched as usize,
            ids.len() as u32,
            1,
        ))
    }

    /// Greedy verified rounds to the count or an eos (upstream
    /// generation.zig:145  runImpl).
    fn run_impl(
        &mut self,
        count: usize,
        force_length: bool,
        nodes: usize,
        eos_override: Option<&[u32]>,
        already_delivered: bool,
    ) -> Result<GenResult, Error> {
        {
            let r = unsafe { &*self.runner };
            let d = unsafe { &*self.draft };
            if r.state().0
                || r.state().1
                || r.offset(0) == 0
                || d.backend.failed
                || d.backend.frame.active()
                || d.backend.transaction.is_some()
                || d.committed_end != r.offset(0) as u64
                || d.committed_end == 0
                || nodes == 0
                || nodes > 15
                || count > 65536
            {
                return Err(Error::BadDraftOptions);
            }
        }
        let r = unsafe { &*self.runner };
        let eos: Vec<u32> = if force_length {
            Vec::new()
        } else {
            match eos_override {
                Some(e) => e.to_vec(),
                None => r_eos(r),
            }
        };
        if eos.iter().any(|&token| token >= r_vocab(r)) {
            return Err(Error::BadDraftOptions);
        }
        let mut tokens: Vec<u32> = Vec::new();
        let mut rounds = 0usize;
        let mut verified = 0usize;
        let mut matched = 0usize;
        let mut min_rows = 0u32;
        if count == 0 {
            return Ok(GenResult {
                tokens,
                rounds: 0,
                verified: 0,
                matched: 0,
                min_rows: 0,
            });
        }
        let mut pending = {
            let r = unsafe { &mut *self.runner };
            let session = TargetSession {
                runner: r,
                reference_tree: false,
            };
            session.greedy().map_err(|_| Error::RoundNotReady)?
        };
        if !already_delivered {
            tokens.push(pending);
        }
        while tokens.len() < count && !eos.contains(&pending) {
            let (capacity, offset0) = {
                let r = unsafe { &*self.runner };
                (r.capacity(), r.offset(0))
            };
            let available = capacity - offset0;
            if available == 0 {
                return Err(Error::ContextFull);
            }
            let offered = nodes.min((available - 1) as usize) as u32;
            let mut tree = {
                let d = unsafe { &mut *self.draft };
                d.propose(pending, offered)
                    .map_err(|_| Error::BadDraftOptions)?
            };
            let step = self.accept_tree(&mut tree, pending, (count - tokens.len()) as u32, &eos);
            drop(tree);
            let (verified_n, matched_n, min_rows_n, _rounds) = step?;
            rounds += _rounds;
            verified += verified_n;
            matched += matched_n;
            min_rows = if min_rows == 0 {
                min_rows_n
            } else {
                min_rows.min(min_rows_n)
            };
            let last_round = self.last_accepted.take();
            match last_round {
                Some(accepted) => {
                    tokens.extend_from_slice(&accepted.tokens);
                    match accepted.pending {
                        Some(next) => pending = next,
                        None => break,
                    }
                }
                None => return Err(Error::EmptyAcceptedDraft),
            }
        }
        Ok(GenResult {
            tokens,
            rounds,
            verified,
            matched,
            min_rows,
        })
    }
}

/// The frame logits view's borrowed form (upstream's `.{ .buf, .off }`).
fn tree_commit_gpu_ref_of(r: &crate::attention::Ref) -> tree_round_gpu::Ref<'_> {
    tree_round_gpu::Ref {
        buf: &r.buffer,
        off: r.offset,
    }
}

fn map_session(e: SessionError) -> Error {
    match e {
        SessionError::BadPrompt => Error::BadPrompt,
        SessionError::RoundNotReady => Error::RoundNotReady,
        _ => Error::BadDraftContext,
    }
}

fn by_u32(slice: &[u32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u8, std::mem::size_of_val(slice)) }
}

fn r_hidden(r: &Runner) -> usize {
    r.hidden()
}

fn r_layers(r: &Runner) -> u32 {
    r.target_layers()
}

fn r_vocab(r: &Runner) -> u32 {
    r.vocab()
}

fn r_eos(r: &Runner) -> Vec<u32> {
    r.eos_list()
}

#[cfg(test)]
mod tests {
    use tensorfold_core::tree_round::{self, Match, Pick};

    /// True request budget keeps a verified non-prefix continuation across
    /// delivery boundaries (upstream generation.zig:358).
    #[test]
    fn true_request_budget_keeps_a_verified_non_prefix_continuation_across_delivery_boundaries() {
        let ids = [1u32, 9, 2, 9, 3, 9, 4];
        let parents = [-1i32, 0, 0, 2, 2, 4, 4];
        let picks: Vec<Pick> = [2u32, 0, 3, 0, 4, 0, 5]
            .into_iter()
            .map(Pick::new)
            .collect();
        let full_match = Match {
            rows: ids.len() as u32,
            vocab: 10,
            budget: 33,
            eos_count: 0,
        };
        let full = tree_round::oracle(full_match, &ids, &parents, &picks, &[]).unwrap();
        let accepted = tree_round::decode(&full, full_match).unwrap();
        assert_eq!(&[0u32, 2, 4, 6], &accepted.path[..]);
        assert_eq!(&[2u32, 3, 4, 5], &accepted.tokens[..]);
        assert_eq!(Some(5), accepted.pending);
        let clipped_match = Match {
            rows: ids.len() as u32,
            vocab: 10,
            budget: 3,
            eos_count: 0,
        };
        let clipped = tree_round::oracle(clipped_match, &ids, &parents, &picks, &[]).unwrap();
        let terminal = tree_round::decode(&clipped, clipped_match).unwrap();
        assert_eq!(&[0u32, 2, 4], &terminal.path[..]);
        assert_eq!(&[2u32, 3, 4], &terminal.tokens[..]);
        assert_eq!(None, terminal.pending);
    }
}
