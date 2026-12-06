//! Flash Next served from the replay engine: one reply at a time, its
//! prompt through prompt chunks (the MTP head's keys for every prompt
//! row), then GPU-side rounds whose drafts the depth rule sets; tokens
//! leave as rounds are read.
//!
//! Port of `zig/src/families/flashnext/engine.zig` — the single-Mac whole
//! this tranche: the load (the admission, the checked-in compile, the pack
//! cache and its identity check, the reference values, the model's
//! tensors), the GPU-side rounds' buffers, the host/GPU modes, and
//! generate/generateFrom's reply loop. Speed-up mode (TP, follow, the
//! handoff) is Phase 3 with the fabric; the snapshot pool rides the next
//! tranche with the snapshot's save/restore.
//!
//! The engine owns its Run, Model and Prompts for the process's life
//! (Box::leak — the GLM engine's named-bridge precedent; upstream frees
//! them in deinit).

#![cfg(target_os = "macos")]

use tensorfold_core::wyhash::Wyhash;
use tensorfold_metal::{Buffer, Gpu};

use crate::config;
use crate::load_admission;
use crate::marks::{hist_at, mark_seg, Driver, Passed, MARKS};
use crate::pack;
use crate::pack_io;
use crate::prompt::{chunk_marked, mtp_keys, Prompt};
use crate::gdn as gdn_step;
use crate::replay::{
    buf_i32, i32_buf, Buf, DepthRule, Error, GSelect, Model, Run, Select, Slot, AR_ABS_KV,
    AR_ABS_NK, AR_ABS_POS, AR_CHAIN, AR_CHAIN_STRIDE, AR_HLEN, AR_KV, AR_NK, AR_POS, AR_WORDS,
    CAP, CS_ROW, MAXR, PLE_TAIL, RING_WORDS, SEL_POOLED, SO_ROW, TOP, WIDE,
};

/// The embedded default draft vocabulary, written into the cache when a
/// checkpoint is served with no dump (upstream's draft_vocab_default.txt,
/// 79,591 ids).
pub const DEFAULT_DRAFT_VOCAB: &str =
    include_str!("../../../kernels/flashnext/draft_vocab_default.txt");

/// Rounds the token ring holds (fz_accept writes round & 511).
const RING: usize = 512;
/// Positions a reply keeps free past its last token: two rounds in flight.
pub const MARGIN: usize = 2 * MAXR;

/// A kept state's name on both Macs: the hash of its tokens through the
/// lookahead token (callers pass prompt[0 .. at + 1]; upstream engine.zig:59
/// keyOf).
pub fn key_of(tokens: &[u32]) -> u64 {
    let mut h = Wyhash::init(0);
    // Safety-free: a byte view of the ids, the same bytes upstream hashes.
    let bytes = unsafe {
        std::slice::from_raw_parts(tokens.as_ptr() as *const u8, tokens.len() * 4)
    };
    h.update(bytes);
    h.final_()
}

/// Prompt chunks run as two staggered segments once each gets this many
/// rows. Measured on the M5 Ultra, two segments against one chunk: 2k rows
/// a segment -7%, 3k level, 4k +1.6%, 8k +9% (upstream engine.zig:69).
pub const SEG_MIN: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reason {
    Stop,
    Length,
    Cancelled,
}

/// A reply's result (upstream engine.zig:76  Result).
#[derive(Debug)]
pub struct ReplyResult {
    pub reason: Reason,
    pub rounds: u64,
    pub drafted: u64,
    pub accepted: u64,
    pub min_rows: u32,
}

/// What a reply reports while it runs (called on the engine's thread;
/// upstream engine.zig:90  Out).
pub struct Out<'a> {
    /// The prompt is in the cache.
    pub prefilled: &'a dyn Fn(),
    /// Tokens committed, in order; true ends the reply as a stop (a stop
    /// string matched).
    pub tokens: &'a dyn Fn(&[u32]) -> bool,
    /// Checked between chunks and rounds.
    pub cancelled: &'a dyn Fn() -> bool,
    /// The prompt pass stands at one of generateFrom's marks (a chunk
    /// end): the prompt cache keeps its state here.
    pub marked: Option<&'a dyn Fn(usize)>,
}

/// Why a reply refused before its first token.
#[derive(Debug)]
pub enum GenerateError {
    EmptyPrompt,
    ContextFull,
    NotResumed,
    Marks,
    Gpu(String),
}

impl std::fmt::Display for GenerateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GenerateError::EmptyPrompt => write!(f, "the prompt is empty"),
            GenerateError::ContextFull => write!(f, "the prompt and the reply pass the cache"),
            GenerateError::NotResumed => write!(f, "the model's position is not where the reply resumes"),
            GenerateError::Marks => write!(f, "the marks are not between from and the prompt's end"),
            GenerateError::Gpu(m) => write!(f, "gpu: {m}"),
        }
    }
}

impl std::error::Error for GenerateError {}

type GenResult<T> = std::result::Result<T, GenerateError>;

/// The engine (upstream engine.zig:105  Engine, the single-Mac half).
pub struct Engine {
    pub gpu: Gpu,
    pub r: &'static mut Run,
    pub m: &'static mut Model,
    pub pr: &'static mut Prompt,
    /// the second staggered segment's buffers, selection and queue
    pub pr2: &'static mut Prompt,
    /// prompt chunks as two staggered segments (false: one serial chunk at
    /// a time)
    pub segments: bool,
    g_cs: Buffer,
    g_so: Buffer,
    o_cs: Buffer,
    o_so: Buffer,
    cins: [Buf; 2],
    ring: Buffer,
    /// the token history the copy drafts search
    hist: Buffer,
    /// copy drafts from the history when a long enough match exists
    pub copy: bool,
    pub copy_min: u32,
    /// shorter matches copy only when the head's first draft agrees
    pub copy_long: u32,
    /// a prompt call writes the DeltaNet states at marks inside it (false:
    /// calls end at marks)
    pub mark_taps: bool,
    /// FZ_CALL_LOG: one line a prompt pass with each call's rows, wall and
    /// GPU time
    pub call_log: bool,
    /// the mark a prompt call ran past, while the prompt cache keeps the
    /// state there
    pub passed: Option<Passed>,
    /// kept states' buffers, reused and readied ahead
    pub snap_pool: crate::snapshot::Pool,
    wids: Buf,
    rows_w: Vec<Buf>,
    mdims_w: Vec<Buf>,
    /// the host calls' metadata views (upstream's host struct)
    host_rows: Buf,
    host_mdims: Buf,
    host_pos8: Buf,
    host_nk8: Buf,
    host_kvmeta: Buf,
    host_slots: Vec<Slot>,
    gpu_slots: Vec<Slot>,
    tsel: Option<GSelect>,
    msel: Option<GSelect>,
}

impl Engine {
    /// Load `model_dir` from the checked-in kernels (the dump path is the
    /// recorder's debug path; upstream engine.zig:135  load → loadWith).
    pub fn load(model_dir: &str) -> Result<Box<Engine>, Error> {
        load_admission::check(model_dir).map_err(|e| Error::GpuFailed(e.to_string()))?;
        let gpu = Gpu::open().ok_or(Error::OpenFailed)?;
        let r = Box::leak(Box::new(Run::init(gpu.clone())));
        r.fused_xsum = true;
        r.serial = true;
        r.xnew = true;
        r.dense = true;
        r.hc_up = true;
        r.event = Some(r.device().shared_event().map_err(|e| Error::GpuFailed(e.to_string()))?);
        r.compile_checked()?;
        r.sel = std::cell::RefCell::new(Select::init(r, MAXR)?);
        r.lane_new = std::env::var("FZ_LANE").is_ok(); // core lane and fz_gdn on the target (the recorded bits)
        if let Ok(v) = std::env::var("FZ_GDN") {
            r.gdn_pipe = Some(gdn_step::compile(r, false)?);
            if v.starts_with('2') {
                r.gdn_kept = Some(gdn_step::compile(r, true)?); // GPU-side rounds keep one state a layer
            }
        }
        // the checkpoint's shard files, in the index's map
        let index_path = format!("{model_dir}/model.safetensors.index.json");
        let index_text = std::fs::read_to_string(&index_path).map_err(Error::Io)?;
        let index: serde_json::Value =
            serde_json::from_str(&index_text).map_err(|e| Error::Json(e.to_string()))?;
        let weight_map = index
            .get("weight_map")
            .and_then(|v| v.as_object())
            .ok_or_else(|| Error::Json("no weight_map".into()))?
            .clone();
        let mut files: Vec<String> = weight_map
            .values()
            .filter_map(|v| v.as_str())
            .map(str::to_string)
            .collect();
        files.sort();
        files.dedup();
        for name in &files {
            r.index_file(&format!("{model_dir}/{name}"))?;
        }
        // A pack from another checkpoint is refused, and every mapping
        // unmaps once the identity text exists.
        let mut shard_headers: Vec<pack_io::ShardHeader> = Vec::new();
        for name in &files {
            shard_headers.push(
                pack_io::ShardHeader::read(format!("{model_dir}/{name}"), name)
                    .map_err(|_| Error::OpenFailed)?,
            );
        }
        let index_bytes = std::fs::read(&index_path).map_err(Error::Io)?;
        let identity = pack_io::identity_from_headers(Some(&index_bytes), &shard_headers)
            .map_err(|_| Error::OpenFailed)?;
        // the pack cache beside the checkpoint is built once and rebuilt
        // when its source no longer matches
        let pack_dir = format!("{model_dir}/zig-pack");
        std::fs::create_dir_all(&pack_dir).map_err(Error::Io)?;
        if !pack_io::packs_ready(&pack_dir, &identity) {
            let vocab_path = format!("{pack_dir}/draft_vocab.txt");
            std::fs::write(&vocab_path, DEFAULT_DRAFT_VOCAB).map_err(Error::Io)?;
            pack::build(
                std::path::Path::new(model_dir),
                std::path::Path::new(&pack_dir),
                Some(&vocab_path),
            )
            .map_err(|e| Error::GpuFailed(e.to_string()))?;
        }
        let pack_path = format!("{pack_dir}/pack.safetensors");
        {
            let header =
                pack_io::ShardHeader::read(&pack_path, "pack").map_err(|_| Error::OpenFailed)?;
            pack_io::check_source_mapped(&header.head, &identity, &pack_path)
                .map_err(|_| Error::OpenFailed)?;
        }
        r.index_file(&pack_path)?;
        // the reference values: derived from the checkpoint's config (the
        // dump's ref.json is the recorder's path)
        let cfg = config::Config::read(model_dir).map_err(|e| Error::Json(e.to_string()))?;
        let ple_values = config::ple_ref(&cfg).map_err(|e| Error::Json(e.to_string()))?;
        let attention_scale = 1.0 / (cfg.head_dim as f64).sqrt();
        r.ngram = crate::index::ngram_spelling(&weight_map).to_string();
        let m: &'static mut Model = Box::leak(Box::new(Model::load(
            r,
            &ple_values,
            attention_scale,
        )?));
        let pr: &'static mut Prompt = Box::leak(Box::new(Prompt::init(r, &pack_dir)?));
        let pr2: &'static mut Prompt = Box::leak(Box::new(pr.sibling(r)?));
        // the GPU-side rounds' buffers: DeltaNet states (kept, window rows),
        // the PLE tail pair, the arena, the token ring, per-width row
        // counts, and the MTP slots reading their positions from the arena
        let rounds = rounds_buffers(r, m)?;
        let e = Box::new(Engine {
            gpu,
            r,
            m,
            pr,
            pr2,
            segments: true,
            g_cs: rounds.g_cs,
            g_so: rounds.g_so,
            o_cs: rounds.o_cs,
            o_so: rounds.o_so,
            cins: rounds.cins,
            ring: rounds.ring,
            hist: rounds.hist,
            copy: true,
            copy_min: 3,
            copy_long: 6,
            mark_taps: true,
            call_log: std::env::var("FZ_CALL_LOG").is_ok(),
            passed: None,
            snap_pool: crate::snapshot::Pool::default(),
            wids: rounds.wids,
            rows_w: rounds.rows_w,
            mdims_w: rounds.mdims_w,
            host_rows: rounds.host_rows,
            host_mdims: rounds.host_mdims,
            host_pos8: rounds.host_pos8,
            host_nk8: rounds.host_nk8,
            host_kvmeta: rounds.host_kvmeta,
            host_slots: rounds.host_slots,
            gpu_slots: rounds.gpu_slots,
            tsel: Some(rounds.tsel),
            msel: Some(rounds.msel),
        });
        Ok(e)
    }

    /// The snapshot pool (the states' back pointer reads it).
    pub fn snap_pool_ptr(&mut self) -> *mut crate::snapshot::Pool {
        &mut self.snap_pool
    }

    pub fn snap_pool_mut(&mut self) -> &mut crate::snapshot::Pool {
        &mut self.snap_pool
    }

    /// The host mode over the raw seam (the snapshot's copy path calls it
    /// beside the engine's own borrows).
    pub fn host_mode_raw(&mut self) {
        self.host_mode()
    }

    /// Host-driven calls (prompt chunks, the head's first drafts) read the
    /// host's metadata buffers (upstream engine.zig:476  hostMode).
    pub fn host_mode(&mut self) {
        let r = &mut *self.r;
        let m = &mut *self.m;
        r.gpu_round = false;
        r.gsel = std::cell::RefCell::new(None);
        m.mtp.gsel = None;
        m.t.rows = self.host_rows.clone();
        m.t.mdims = self.host_mdims.clone();
        m.t.pos8 = self.host_pos8.clone();
        m.t.nk8 = self.host_nk8.clone();
        m.t.kvmeta = self.host_kvmeta.clone();
        m.mtp.slots = self.host_slots.clone();
        m.ple.cin = self.cins[0].clone();
    }

    fn is_eos(eos: &[u32], tok: u32) -> bool {
        eos.contains(&tok)
    }

    /// One greedy reply (upstream engine.zig:513  generate).
    pub fn generate(
        &mut self,
        prompt: &[u32],
        max_tokens: usize,
        eos: &[u32],
        depth: Option<usize>,
        out: &Out<'_>,
    ) -> GenResult<ReplyResult> {
        self.generate_from(prompt, 0, &[], max_tokens, eos, depth, out)
    }

    /// One greedy reply. `depth` fixes the drafts a round (0: no drafts,
    /// one token a round); None: the depth rule (upstream engine.zig:518
    /// generateFrom).
    #[allow(clippy::too_many_arguments)] // upstream generateFrom's own shape
    pub fn generate_from(
        &mut self,
        prompt: &[u32],
        from: usize,
        marks: &[u32],
        max_tokens: usize,
        eos: &[u32],
        depth: Option<usize>,
        out: &Out<'_>,
    ) -> GenResult<ReplyResult> {
        if prompt.is_empty() {
            return Err(GenerateError::EmptyPrompt);
        }
        if prompt.len() + max_tokens + MARGIN > CAP {
            return Err(GenerateError::ContextFull);
        }
        if from >= prompt.len() || (from > 0 && self.m.pos != from) {
            return Err(GenerateError::NotResumed);
        }
        for (i, mk) in marks.iter().enumerate() {
            if *mk <= from as u32
                || *mk >= prompt.len() as u32
                || (i > 0 && *mk <= marks[i - 1])
            {
                return Err(GenerateError::Marks);
            }
        }
        self.host_mode();
        // the engine's aliasing seam (upstream's *Run/*Model fields): the
        // leaked references re-taken through raw pointers, the engine
        // single-threaded on them
        let r_raw = self.r as *mut Run;
        let m_raw = self.m as *mut Model;
        let r: &mut Run = unsafe { &mut *r_raw };
        let m: &mut Model = unsafe { &mut *m_raw };
        if from == 0 {
            m.reset();
        }
        m.mtp.pos = 0;
        m.mtp.drafted = 0;
        let mut pick: u32 = 0;
        let mut at = from;
        let mut last_n = 1usize;
        let mut dr = Driver::new(marks);
        let marked = out.marked;
        let mut res = ReplyResult {
            reason: Reason::Length,
            rounds: 0,
            drafted: 0,
            accepted: 0,
            min_rows: 0,
        };
        while at < prompt.len() {
            if (out.cancelled)() {
                res.reason = Reason::Cancelled;
                return Ok(res);
            }
            // a call runs on past marks and writes the DeltaNet states there
            // (up to MARKS); more marks end it at the next
            let taps = self.mark_taps && m.marks.is_some();
            let (mut rows, mut parts) = chunk_call(
                self.segments,
                self.pr.step,
                if taps { prompt.len() - at } else { dr.to_next(at, prompt.len()) },
            );
            let mut inside = [0u32; MARKS];
            let mut n_in = 0usize;
            if taps {
                let (n, cut) = dr.inside(at, rows, &mut inside);
                n_in = n;
                if let Some(cut) = cut {
                    (rows, parts) = chunk_call(self.segments, self.pr.step, cut);
                }
            }
            let hist0 = m.ple.hist; // the two tokens before the call
            let ps: Vec<&mut Prompt> = match parts {
                2 => vec![&mut *self.pr, &mut *self.pr2],
                _ => vec![&mut *self.pr],
            };
            pick = chunk_marked(r, ps, m, &prompt[at..at + rows], &inside[..n_in])
                .map_err(|e| GenerateError::Gpu(e.to_string()))?;
            // the MTP head's keys for each segment's rows, from its streams
            for k in 0..parts {
                let s = at + tensorfold_core::stagger::start(rows, parts, k);
                let n = tensorfold_core::stagger::rows(rows, parts, k);
                let nexts = if s + n < prompt.len() { n } else { n - 1 };
                let (p_last, p_ref) = if k == 0 {
                    (self.pr.last.clone(), &mut *self.pr)
                } else {
                    (self.pr2.last.clone(), &mut *self.pr2)
                };
                mtp_keys(r, p_ref, m, s, &prompt[s + 1..s + 1 + nexts], &p_last)
                    .map_err(|e| GenerateError::Gpu(e.to_string()))?;
                last_n = n;
            }
            for (j, row) in inside[..n_in].iter().enumerate() {
                // the passed marks: the cache keeps each from where the call left it
                let row = *row as usize;
                let (seg_k, seg_row) = mark_seg(
                    &(0..parts)
                        .map(|k| tensorfold_core::stagger::start(rows, parts, k))
                        .collect::<Vec<_>>(),
                    &(0..parts)
                        .map(|k| tensorfold_core::stagger::rows(rows, parts, k))
                        .collect::<Vec<_>>(),
                    row,
                );
                let tail = if seg_k == 0 {
                    Buf { b: self.pr.b.cin.b.clone(), off: self.pr.b.cin.off + seg_row * WIDE * 2 }
                } else {
                    Buf { b: self.pr2.b.cin.b.clone(), off: self.pr2.b.cin.off + seg_row * WIDE * 2 }
                };
                dr.passed(
                    &mut self.passed,
                    marked,
                    Passed {
                        at: at + row,
                        slot: j,
                        tail,
                        hist: hist_at(hist0, prompt, at, row),
                    },
                    at + rows == prompt.len(),
                );
            }
            at += rows;
            dr.after(&mut self.passed, marked, at, n_in);
        }
        (out.prefilled)();
        let first_stop = (out.tokens)(&[pick]) || Self::is_eos(eos, pick);
        dr.flush(&mut self.passed, marked); // after the first token: the slots, rows and tail stay put till the rounds
        if first_stop {
            res.reason = Reason::Stop;
            return Ok(res);
        }
        if max_tokens <= 1 {
            return Ok(res);
        }
        let mut emitted = 1usize;
        let ar = r.ar.as_ref().expect("the rounds' arena").clone();
        if m.state == 1 {
            // the state into the rounds' state buffers
            buf_i32(&mut { ar.b.clone() }, AR_WORDS)[0] = 1;
            let pass = r.gpu.command().compute();
            {
                let enc = pass.encoder();
                states_copy(
                    r,
                    &enc,
                    &self.o_so,
                    &self.g_so,
                    &self.o_cs,
                    &self.g_cs,
                    true,
                );
            }
            let (start, end) = pass.submit_spanned().map_err(GenerateError::Gpu)?;
            m.gpu_seconds += end - start;
            let _ = start;
            m.state = 0;
            m.state_row = 0;
        }
        let mut rule = DepthRule::default();
        let mut copy_rate = 0.6f64; // drafts landed over offered: copied rounds, the head's rounds
        let mut head_rate = 0.6f64;
        let fixed = depth;
        let depth0 = fixed.unwrap_or_else(|| rule.pick());
        {
            let mut b = self.wids.b.clone();
            let at = self.wids.off;
            let bytes = &mut b.as_mut_ptr_bytes()[at..at + 4];
            bytes.copy_from_slice(&pick.to_le_bytes());
        }
        if depth0 > 0 {
            // the head: the last prompt row with the first token, then its chain
            m.mtp.pos = prompt.len() - 1;
            let last_row = Buf { b: m.last.b.clone(), off: m.last.off + (last_n - 1) * WIDE * 2 };
            let d1 = m.mtp_run(r, &[pick], &last_row).map_err(|e| GenerateError::Gpu(e.to_string()))?;
            {
                let mut b = self.wids.b.clone();
                let at = self.wids.off;
                let bytes = &mut b.as_mut_ptr_bytes()[at + 4..at + 8];
                bytes.copy_from_slice(&d1.to_le_bytes());
            }
            for j in 2..depth0 + 1 {
                let d = m
                    .mtp_chain(r, w_read(&self.wids, j - 1))
                    .map_err(|e| GenerateError::Gpu(e.to_string()))?;
                w_write(&self.wids, j, d);
            }
        }
        let w0 = depth0 + 1;
        let t = m.pos as i32;
        let long = prompt.len() + max_tokens + 8 > 4 * TOP;
        if long {
            // selection on the GPU: every complete block the target and the head hold, pooled
            let pass = r.gpu.command().compute();
            {
                let enc = pass.encoder();
                let mut sel = r.sel.borrow_mut().take();
                if let Some(sel) = sel.as_mut() {
                    sel.catch_up(r, &enc, m, m.pos / 4)
                        .map_err(|e| GenerateError::Gpu(e.to_string()))?;
                }
                *r.sel.borrow_mut() = sel;
            }
            let (start, end) = pass.submit_spanned().map_err(GenerateError::Gpu)?;
            m.gpu_seconds += end - start;
            let _ = start;
            if let Some(tsel) = &mut self.tsel {
                buf_i32(&mut tsel.sel.b, 128)[SEL_POOLED] = (m.pos / 4) as i32;
            }
            if let Some(msel) = &mut self.msel {
                buf_i32(&mut msel.sel.b, 128)[SEL_POOLED] = (m.pos / 4) as i32;
            }
        }
        {
            let mut b = ar.b.clone();
            let words: &mut [i32] = buf_i32(&mut b, AR_WORDS);
            words.fill(0);
            words[1] = t;
        }
        {
            // the history: the prompt and the first token
            let mut b = self.hist.clone();
            let bytes = b.as_mut_ptr_bytes();
            let hs: &mut [u32] = unsafe {
                std::slice::from_raw_parts_mut(bytes.as_ptr() as *mut u32, CAP + 64)
            };
            hs[..prompt.len()].copy_from_slice(prompt);
            hs[prompt.len()] = pick;
        }
        {
            let mut b = ar.b.clone();
            let words: &mut [i32] = buf_i32(&mut b, AR_WORDS);
            words[AR_HLEN] = prompt.len() as i32 + 1;
            for i in 0..MAXR {
                words[AR_POS + i] = if i < w0 { t + i as i32 } else { 0 };
                words[AR_NK + i] = if i < w0 { t + i as i32 + 1 } else { 0 };
            }
            words[AR_KV] = t;
            words[AR_KV + 1] = CAP as i32;
            words[AR_KV + 2] = w0 as i32;
        }
        {
            let pm = {
                let mut b = m.t.ple_meta.b.clone();
                let at = m.t.ple_meta.off;
                let bytes = &mut b.as_mut_ptr_bytes()[at..at + 39 * 8];
                let pm: &mut [i64] =
                    unsafe { std::slice::from_raw_parts_mut(bytes.as_ptr() as *mut i64, 39) };
                pm.to_vec()
            };
            let _ = pm; // ple_ids_gpu writes the same values on the first round
        }
        gpu_mode(r, m, &self.gpu_slots, &self.tsel, &self.msel);
        let base = r.event_value;
        let mut cbs: [Option<tensorfold_metal::CommandBuffer>; 4] = [None, None, None, None];
        let mut widths = [0usize; 4];
        widths[0] = w0;
        let mut round = 0usize;
        let mut done = 0usize;
        let mut w_sum = 0usize;
        res.min_rows = w0 as u32;
        let mut next_depth = depth0;
        let event = r.event.clone().expect("the engine's event");
        loop {
            let wr = widths[round % 4];
            let cb = r.gpu.command();
            if round > 0 {
                cb.wait_event(&event, base + round as u64);
            }
            let pass = cb.compute();
            {
                let enc = pass.encoder();
                m.t.rows = self.rows_w[wr].clone();
                m.t.mdims = self.mdims_w[wr].clone();
                if round > 0 {
                    let wp = widths[(round - 1) % 4];
                    states_copy(
                        r,
                        &enc,
                        &self.o_so,
                        &self.g_so,
                        &self.o_cs,
                        &self.g_cs,
                        r.gdn_kept.is_none(),
                    ); // kept states replay the kept rows themselves
                    r.copy_kept(
                        &enc,
                        &self.cins[(round - 1) % 2],
                        &self.cins[round % 2],
                        PLE_TAIL * WIDE / 2,
                        WIDE / 2,
                        0,
                        0,
                        1,
                        0,
                    );
                    if wr > 1 {
                        m.mtp_encode(
                            r,
                            &enc,
                            MAXR - 1 + wp,
                            wp,
                            &m.t.picks.clone(),
                            &m.last.clone(),
                            &Buf { b: self.wids.b.clone(), off: 4 },
                        )
                        .map_err(|e| GenerateError::Gpu(e.to_string()))?;
                        for j in 1..wr - 1 {
                            m.mtp_encode(
                                r,
                                &enc,
                                j,
                                1,
                                &Buf { b: self.wids.b.clone(), off: 4 * j },
                                &m.mtp.h[1].clone(),
                                &Buf { b: self.wids.b.clone(), off: 4 * (j + 1) },
                            )
                            .map_err(|e| GenerateError::Gpu(e.to_string()))?;
                        }
                        if self.copy {
                            // copied drafts replace the head's when the history repeats its last tokens
                            let glue = r.glue.as_ref().expect("compileGlue");
                            enc.set_pipeline(&glue.lookup);
                            enc.set_buffer(&self.hist, 0, 0);
                            let ar_b = r.ar.as_ref().expect("the rounds' arena");
                            enc.set_buffer(&ar_b.b, ar_b.off, 1);
                            enc.set_buffer(&self.wids.b, self.wids.off, 2);
                            let lenient = copy_rate + 0.05 >= head_rate;
                            let lc = [
                                wr as u32,
                                if lenient { self.copy_min } else { 4 },
                                if lenient { self.copy_long } else { 9 },
                                if lenient { 1 } else { 2 },
                            ];
                            enc.set_value(&lc, 3);
                            enc.dispatch((1024, 1, 1), (1024, 1, 1));
                        }
                    }
                }
                m.ple.cin = self.cins[round % 2].clone();
                m.rec_slot = round % 2;
                let wids = self.wids.clone();
                m.ple_ids_gpu(r, &enc, wr, &wids);
                w_sum += wr;
                let ub = (t as usize + w_sum) / 4 + 2;
                if let Some(g) = r.gsel.borrow_mut().as_mut() {
                    g.nb_ub = ub;
                }
                if let Some(g) = m.mtp.gsel.as_mut() {
                    g.nb_ub = ub;
                }
                m.window_encode(r, &enc, wr, &wids)
                    .map_err(|e| GenerateError::Gpu(e.to_string()))?;
                // the widest windows while copies land whole; otherwise the head's rule
                let copying = self.copy && copy_rate + 0.05 >= head_rate && copy_rate > 0.9;
                let wn = (match fixed {
                    Some(d) => d,
                    None => {
                        if copying {
                            MAXR - 1
                        } else {
                            next_depth
                        }
                    }
                }) + 1;
                widths[(round + 1) % 4] = wn;
                let cfg = [wr as u32, wn as u32, CAP as u32, 0];
                let glue = r.glue.as_ref().expect("compileGlue");
                enc.set_pipeline(&glue.accept);
                for (j, b) in [&self.wids, &m.t.picks, &ar_b_ref(r), &Buf { b: self.ring.clone(), off: 0 }, &m.t.ple_meta]
                    .iter()
                    .enumerate()
                {
                    enc.set_buffer(&b.b, b.off, j);
                }
                enc.set_value(&cfg, 5);
                enc.set_buffer(&self.hist, 0, 6);
                enc.dispatch((1, 1, 1), (1, 1, 1));
            }
            let committed = pass.launch_signaled(&event, base + round as u64 + 1);
            cbs[round % 4] = Some(committed);
            round += 1;
            if round < 2 {
                continue;
            }
            let prev = cbs[done % 4].take().expect("the round's buffer");
            prev.wait();
            if let Some(msg) = prev.failure() {
                return Err(GenerateError::Gpu(msg));
            }
            let rg = round_slot(self.ring.bytes(), done % RING);
            let keep = word_at(rg, 0) as usize;
            let copied = word_at(rg, 1) != 0;
            let wd = widths[done % 4];
            if wd > 1 {
                let frac = (keep - 1) as f64 / (wd - 1) as f64;
                if copied {
                    copy_rate = 0.8 * copy_rate + 0.2 * frac;
                } else {
                    head_rate = 0.8 * head_rate + 0.2 * frac;
                }
                if !copied && wd == MAXR {
                    copy_rate *= 0.8; // a full window that found no copy: copies stopped landing
                }
            }
            if copied {
                res.rounds += 0; // the copy stats join the rounds' own below
            }
            if fixed.is_none() && wd > 1 && !copied {
                rule.update(wd - 1, keep - 1);
            }
            res.rounds += 1;
            res.drafted += wd as u64 - 1;
            res.accepted += keep as u64 - 1;
            res.min_rows = res.min_rows.min(wd as u32);
            done += 1;
            let mut got = [0u32; MAXR];
            for (index, token) in got.iter_mut().take(keep).enumerate() {
                *token = word_at(rg, index + 3);
            }
            let mut take = 0usize;
            let mut stop = false;
            while take < keep && emitted + take < max_tokens {
                take += 1;
                if Self::is_eos(eos, got[take - 1]) {
                    stop = true;
                    break;
                }
            }
            if take > 0 && (out.tokens)(&got[..take]) {
                stop = true;
            }
            emitted += take;
            let cancel = !stop && emitted < max_tokens && (out.cancelled)();
            let quit = stop || emitted >= max_tokens || cancel;
            if quit {
                res.reason = if stop {
                    Reason::Stop
                } else if emitted >= max_tokens {
                    Reason::Length
                } else {
                    Reason::Cancelled
                };
                break;
            }
            next_depth = rule.pick();
        }
        for c in &mut cbs {
            if let Some(cb) = c.take() {
                cb.wait();
            }
        }
        r.event_value = base + round as u64 + 1;
        Ok(res)
    }

    /// A short reply on fixed tokens: the kernels' first launches and the
    /// weights' first reads happen here, not in the first request
    /// (upstream engine.zig:860  warm).
    pub fn warm(&mut self) -> GenResult<()> {
        let toks: Vec<u32> = (0..96).map(|i| 1000 + i as u32).collect();
        let noop = |_: &[u32]| false;
        let no_cancel = || false;
        let prefilled = || {};
        let out = Out {
            prefilled: &prefilled,
            tokens: &noop,
            cancelled: &no_cancel,
            marked: None,
        };
        self.generate(&toks, 24, &[], None, &out).map(|_| ())
    }
}

// ---- the rounds' pipeline's small helpers ----

/// The kept row of every DeltaNet layer's window output into its state
/// (upstream engine.zig:498  statesCopy; the buffers are the engine's
/// fields, taken disjointly).
#[allow(clippy::too_many_arguments)]
fn states_copy(
    r: &Run,
    enc: &tensorfold_metal::Encoder<'_>,
    o_so: &Buffer,
    g_so: &Buffer,
    o_cs: &Buffer,
    g_cs: &Buffer,
    states: bool,
) {
    if states {
        r.copy_kept(
            enc,
            &Buf { b: o_so.clone(), off: 0 },
            &Buf { b: g_so.clone(), off: 0 },
            SO_ROW / 4,
            SO_ROW / 4,
            MAXR * SO_ROW / 4,
            SO_ROW / 4,
            36,
            -1,
        );
    }
    r.copy_kept(
        enc,
        &Buf { b: o_cs.clone(), off: 0 },
        &Buf { b: g_cs.clone(), off: 0 },
        CS_ROW / 4,
        CS_ROW / 4,
        MAXR * CS_ROW / 4,
        CS_ROW / 4,
        36,
        -1,
    );
}

/// GPU-side rounds read positions and widths the previous round's
/// verdict wrote into the arena (upstream engine.zig:487  gpuMode).
fn gpu_mode(
    r: &mut Run,
    m: &mut Model,
    gpu_slots: &[Slot],
    tsel: &Option<GSelect>,
    msel: &Option<GSelect>,
) {
    r.gpu_round = true;
    let ar = r.ar.as_ref().expect("the rounds' arena").clone();
    m.t.pos8 = Buf { b: ar.b.clone(), off: AR_POS * 4 };
    m.t.nk8 = Buf { b: ar.b.clone(), off: AR_NK * 4 };
    m.t.kvmeta = Buf { b: ar.b.clone(), off: AR_KV * 4 };
    m.mtp.slots = gpu_slots.to_vec();
    if let Some(tsel) = tsel {
        *r.gsel.borrow_mut() = Some(tsel.clone());
    }
    if let Some(msel) = msel {
        m.mtp.gsel = Some(msel.clone());
    }
}

/// A prompt call of up to `left` rows: one chunk, as two staggered
/// segments once each gets SEG_MIN rows (upstream engine.zig:506
/// chunkCall).
fn chunk_call(segments: bool, step: usize, left: usize) -> (usize, usize) {
    if segments {
        let c = tensorfold_core::stagger::next(left, step, SEG_MIN);
        (c.rows, c.parts)
    } else {
        (step.min(left), 1)
    }
}

fn w_read(wids: &Buf, j: usize) -> u32 {
    let mut b = wids.b.clone();
    let at = wids.off;
    let bytes = &b.as_mut_ptr_bytes()[at + 4 * j..at + 4 * j + 4];
    u32::from_le_bytes(bytes.try_into().unwrap())
}

fn w_write(wids: &Buf, j: usize, v: u32) {
    let mut b = wids.b.clone();
    let at = wids.off;
    let bytes = &mut b.as_mut_ptr_bytes()[at + 4 * j..at + 4 * j + 4];
    bytes.copy_from_slice(&v.to_le_bytes());
}

fn ar_b_ref(r: &Run) -> Buf {
    r.ar.as_ref().expect("the rounds' arena").clone()
}

fn round_slot(bytes: &[u8], slot: usize) -> &[u8] {
    let at = slot * RING_WORDS * 4;
    &bytes[at..at + RING_WORDS * 4]
}

fn word_at(slot: &[u8], index: usize) -> u32 {
    let at = index * 4;
    u32::from_le_bytes(slot[at..at + 4].try_into().unwrap())
}

/// The rounds' buffers (upstream engine.zig:430  rounds).
struct RoundsBuffers {
    g_cs: Buffer,
    g_so: Buffer,
    o_cs: Buffer,
    o_so: Buffer,
    cins: [Buf; 2],
    ring: Buffer,
    hist: Buffer,
    wids: Buf,
    rows_w: Vec<Buf>,
    mdims_w: Vec<Buf>,
    host_rows: Buf,
    host_mdims: Buf,
    host_pos8: Buf,
    host_nk8: Buf,
    host_kvmeta: Buf,
    host_slots: Vec<Slot>,
    gpu_slots: Vec<Slot>,
    tsel: GSelect,
    msel: GSelect,
}

fn rounds_buffers(r: &mut Run, m: &mut Model) -> Result<RoundsBuffers, Error> {
    let n_lin: usize = 36;
    let g_cs = r.gpu.buffer_with_len(n_lin * CS_ROW);
    let g_so = r.gpu.buffer_with_len(n_lin * SO_ROW);
    let o_cs = r.gpu.buffer_with_len(n_lin * MAXR * CS_ROW);
    let o_so = r.gpu.buffer_with_len(n_lin * MAXR * SO_ROW);
    let mut gi = 0usize;
    for l in &mut m.layers {
        if l.linear {
            l.cs[0] = Buf { b: g_cs.clone(), off: gi * CS_ROW };
            l.cs[1] = Buf { b: o_cs.clone(), off: gi * MAXR * CS_ROW };
            l.so[0] = Buf { b: g_so.clone(), off: gi * SO_ROW };
            l.so[1] = Buf { b: o_so.clone(), off: gi * MAXR * SO_ROW };
            gi += 1;
        }
    }
    if r.gdn_kept.is_some() {
        let rec = r.buffer(n_lin * gdn_step::RECORD)?;
        m.recs = Some([rec.clone(), rec]);
    }
    m.marks = Some(crate::marks::Slots::init(r, n_lin)?);
    let cin0 = m.ple.cin.clone();
    let cin1 = r.buffer((PLE_TAIL + MAXR) * WIDE * 2)?;
    let ar = r.buffer(4 * AR_WORDS)?;
    r.ar = Some(ar.clone());
    let ring = r.buffer(RING_WORDS * 4 * RING)?.b;
    let hist = r.buffer((CAP + 64) * 4)?.b;
    let wids = r.buffer(64)?;
    let mut rows_w = Vec::with_capacity(MAXR + 1);
    let mut mdims_w = Vec::with_capacity(MAXR + 1);
    for n in 1..MAXR + 1 {
        rows_w.push(i32_buf(r, &[n as i32])?);
        mdims_w.push(i32_buf(r, &[n as i32, 16, 0, 0, 0, 0, 0, 0])?);
    }
    let host_rows = m.t.rows.clone();
    let host_mdims = m.t.mdims.clone();
    let host_pos8 = m.t.pos8.clone();
    let host_nk8 = m.t.nk8.clone();
    let host_kvmeta = m.t.kvmeta.clone();
    let host_slots = m.mtp.slots.clone();
    let mut gpu_slots = m.mtp.slots.clone();
    for n in 1..MAXR + 1 {
        // the head absorbing a window of n rows: slot MAXR - 1 + n
        let sl = &mut gpu_slots[MAXR - 1 + n];
        m.mtp_meta_slot(sl, n)?;
        sl.pos8 = Buf { b: ar.b.clone(), off: AR_ABS_POS * 4 };
        sl.nk8 = Buf { b: ar.b.clone(), off: AR_ABS_NK * 4 };
        sl.kvmeta = Buf { b: ar.b.clone(), off: AR_ABS_KV * 4 };
    }
    for (j, sl) in gpu_slots.iter_mut().enumerate().take(MAXR - 1).skip(1) {
        // chained draft j: slot j
        m.mtp_meta_slot(sl, 1)?;
        let b = (AR_CHAIN + (j - 1) * AR_CHAIN_STRIDE) * 4;
        sl.pos8 = Buf { b: ar.b.clone(), off: b };
        sl.nk8 = Buf { b: ar.b.clone(), off: b + 16 * 4 };
        sl.kvmeta = Buf { b: ar.b.clone(), off: b + 32 * 4 };
    }
    let tsel = GSelect::init(r, 0)?;
    let msel = GSelect::init(r, 0)?;
    Ok(RoundsBuffers {
        g_cs,
        g_so,
        o_cs,
        o_so,
        cins: [cin0, cin1],
        ring,
        hist,
        wids,
        rows_w,
        mdims_w,
        host_rows,
        host_mdims,
        host_pos8,
        host_nk8,
        host_kvmeta,
        host_slots,
        gpu_slots,
        tsel,
        msel,
    })
}

#[cfg(test)]
mod ring_tests {
    use super::*;

    #[test]
    fn a_round_slot_borrows_only_its_own_words() {
        let mut bytes = vec![0u8; RING_WORDS * 4 * 2];
        for (index, value) in [7u32, 1, 0, 91, 92, 93].into_iter().enumerate() {
            let at = RING_WORDS * 4 + index * 4;
            bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
        }
        let slot = round_slot(&bytes, 1);
        assert_eq!(slot.len(), RING_WORDS * 4);
        assert_eq!(word_at(slot, 0), 7);
        assert_eq!(word_at(slot, 1), 1);
        assert_eq!(word_at(slot, 3), 91);
        assert_eq!(word_at(slot, 5), 93);
        assert!(std::ptr::eq(slot.as_ptr(), bytes[RING_WORDS * 4..].as_ptr()));
    }
}
