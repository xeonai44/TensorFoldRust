//! An exact disk tier below the radix store: safe-boundary staging,
//! file-only write-behind, checked read-ahead.
//!
//! Port of `zig/src/core/prompt_page_disk.zig` (368 lines). The tier lives in
//! this crate because it needs the paged tree's family and parts declaration;
//! the core store reaches it through the `PageDisk` hook seam
//! (`tensorfold_core::session_store::PageDisk`) and the tree through
//! `Radix::as_any_mut` (ADR-074's object-safe seam made downcastable).

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::atomic::Ordering;
use std::sync::Arc;

use sha2::{Digest, Sha256};

use tensorfold_core::page_disk_manifest::{self as manifest, Header, Part as ManifestPart, Ref as ManifestRef};
use tensorfold_core::prompt_radix::Query;
use tensorfold_core::prompt_rules::Rules;
use tensorfold_core::rows_chain::{self, Keying, Name};
use tensorfold_core::rows_file::Kind;
use tensorfold_core::session_store::{self as store_mod, PageDisk, Store};

use crate::page_disk_files as fs;
use crate::page_disk_worker as work;
use crate::prompt_cache::Saved;
use crate::prompt_radix_parts::{Make, Part};
use crate::prompt_radix_tree::{Entry, PagesAdapter, RadixTree};
use crate::rows_io as clock;

/// The page tier's refusal. Upstream's `anyerror` names become these
/// variants (the codec's own errors stay their message, counted as `io`).
///
/// Upstream: `prompt_page_disk.zig`'s error names (`PageDiskAlreadyAttached`,
/// `PageDiskStateCodec`, `PageDiskPageCodec`, `PageDiskExisting`,
/// `StagingBusy`, `Corrupt`, `Budget`) and `page_disk_files.zig`'s `Error`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    PageDiskAlreadyAttached,
    PageDiskStateCodec,
    PageDiskPageCodec,
    PageDiskExisting,
    StagingBusy,
    Corrupt,
    Budget,
    OutOfMemory,
    DiskTimeout,
    PageDiskPlatform,
    PageDiskDirectory,
    PageDiskLock,
    NoPage,
    PageDiskRead,
    KeyMismatch,
    PageDiskBudget,
    Io(String),
    Codec(String),
}

impl Error {
    /// Upstream's error name (used by callers and logs).
    pub fn name(&self) -> &str {
        match self {
            Error::PageDiskAlreadyAttached => "PageDiskAlreadyAttached",
            Error::PageDiskStateCodec => "PageDiskStateCodec",
            Error::PageDiskPageCodec => "PageDiskPageCodec",
            Error::PageDiskExisting => "PageDiskExisting",
            Error::StagingBusy => "StagingBusy",
            Error::Corrupt => "Corrupt",
            Error::Budget => "Budget",
            Error::OutOfMemory => "OutOfMemory",
            Error::DiskTimeout => "DiskTimeout",
            Error::PageDiskPlatform => "PageDiskPlatform",
            Error::PageDiskDirectory => "PageDiskDirectory",
            Error::PageDiskLock => "PageDiskLock",
            Error::NoPage => "NoPage",
            Error::PageDiskRead => "PageDiskRead",
            Error::KeyMismatch => "KeyMismatch",
            Error::PageDiskBudget => "PageDiskBudget",
            Error::Io(s) => s,
            Error::Codec(s) => s,
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

impl From<fs::Error> for Error {
    fn from(err: fs::Error) -> Error {
        match err {
            fs::Error::PageDiskPlatform => Error::PageDiskPlatform,
            fs::Error::PageDiskDirectory => Error::PageDiskDirectory,
            fs::Error::PageDiskLock => Error::PageDiskLock,
            fs::Error::NoPage => Error::NoPage,
            fs::Error::PageDiskRead => Error::PageDiskRead,
            fs::Error::Corrupt => Error::Corrupt,
            fs::Error::KeyMismatch => Error::KeyMismatch,
            fs::Error::Budget => Error::Budget,
            fs::Error::PageDiskBudget => Error::PageDiskBudget,
            fs::Error::Io(s) => Error::Io(s),
        }
    }
}

/// How a tier error counts as a miss (upstream `work.fs.reason`).
fn reason(err: &Error) -> fs::Reason {
    match err {
        Error::NoPage => fs::Reason::NoPage,
        Error::KeyMismatch => fs::Reason::KeyMismatch,
        Error::Budget => fs::Reason::Budget,
        Error::Corrupt | Error::PageDiskRead => fs::Reason::Corrupt,
        _ => fs::Reason::Io,
    }
}

fn reason_from_index(i: usize) -> fs::Reason {
    match i {
        0 => fs::Reason::NoPage,
        1 => fs::Reason::KeyMismatch,
        2 => fs::Reason::Budget,
        3 => fs::Reason::Corrupt,
        _ => fs::Reason::Io,
    }
}

/// One page, one state, or a cut's family state, as the tier's owner reads
/// and writes it.
///
/// Upstream: `prompt_page_disk.zig:11  pub const Codec` (a ctx pointer and a
/// vtable; the port's safe trait keeps the caller's state inside the codec).
/// The optional state hooks mirror upstream's nullable fields:
/// [`Codec::has_state`] says whether all five are present.
pub trait Codec {
    /// Bytes of one page.
    fn page_bytes(&self) -> u64;
    /// Reads page `id`'s bytes into `out`.
    fn read_page(&mut self, id: u32, out: &mut [u8]) -> Result<(), Error>;
    /// Writes `input` into page `id`.
    fn write_page(&mut self, id: u32, input: &[u8]) -> Result<(), Error>;
    /// Whether all five state hooks below are supplied (upstream's non-null
    /// `state_size`/`read_state`/`state_blank`/`write_state`/`state_finish`).
    fn has_state(&self) -> bool {
        false
    }
    /// A saved state's byte size.
    fn state_size(&mut self, _saved: &Saved) -> Result<u64, Error> {
        Err(Error::PageDiskStateCodec)
    }
    /// `out.len` bytes at `off` of `saved`.
    fn read_state(&mut self, _saved: &Saved, _off: u64, _out: &mut [u8]) -> Option<Result<(), Error>> {
        None
    }
    /// A blank saved state at `at` that will hold `len` bytes.
    fn state_blank(&mut self, _at: u32, _len: u64) -> Option<Result<Saved, Error>> {
        None
    }
    /// Writes `input` at `off` of `saved`.
    fn write_state(&mut self, _saved: &mut Saved, _off: u64, _input: &[u8]) -> Option<Result<(), Error>> {
        None
    }
    /// Completes a state written through [`Codec::write_state`].
    fn state_finish(&mut self, _saved: &mut Saved) -> Option<Result<(), Error>> {
        None
    }
}

/// What identifies one tier's durable cuts: the checkpoint and profile
/// digests.
///
/// Upstream: `prompt_page_disk.zig:22  pub const Identity`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Identity {
    pub checkpoint: Name,
    pub profile: Name,
}

/// A miss's class, counted by the tier.
///
/// Upstream: `prompt_page_disk.zig:23  pub const Counts`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub restored: u64,
    pub no_page: u64,
    pub key_mismatch: u64,
    pub budget: u64,
    pub corrupt: u64,
    pub io: u64,
}

/// A kept cut waiting for its staging pass.
struct Pending {
    node: u32,
    key: Vec<u32>,
    starts: Vec<u32>,
    prompt_len: u32,
    namespace: u64,
    salt: Option<u64>,
    frame: u32,
    prefilled: Option<u32>,
}

impl Pending {
    fn query(&self) -> Query<'_> {
        Query {
            key: &self.key,
            prompt_len: self.prompt_len,
            images: &[],
            frame: self.frame,
            salt: self.salt,
            namespace: self.namespace,
            starts: &self.starts,
            prefilled: self.prefilled,
        }
    }
}

struct Inner {
    codec: Box<dyn Codec>,
    identity: Identity,
    worker: Arc<work::Worker>,
    pending: Vec<Pending>,
    pending_bytes: u64,
    counts: Counts,
    /// A native adapter can hydrate before it enters a linked backend's prompt
    /// operation.
    external_restore: bool,
    wait_ns: i128,
    closed: bool,
}

/// The page tier's handle: a shared handle to its state; `Store` holds one
/// clone and the caller owns another.
///
/// Upstream: `prompt_page_disk.zig:25  pub const Tier` (upstream's raw
/// `store: *radix.Store` becomes the `&mut Store` each operation takes).
#[derive(Clone)]
pub struct Tier(Rc<RefCell<Inner>>);

impl Tier {
    /// Opens the tier and attaches it to `s`.
    ///
    /// Upstream: `prompt_page_disk.zig:37  pub fn open`.
    ///
    /// # Errors
    /// `PageDiskAlreadyAttached`, `PageDiskStateCodec`, `PageDiskPageCodec`
    /// or the worker's open error.
    pub fn open(
        s: &mut Store<'_>,
        root: &str,
        identity: Identity,
        codec: Box<dyn Codec>,
        limits: fs::Limits,
    ) -> Result<Tier, Error> {
        if s.page_disk.is_some() {
            return Err(Error::PageDiskAlreadyAttached);
        }
        let legacy = radix_tree(s).is_none_or(|rt| rt.legacy);
        if legacy && !codec.has_state() {
            return Err(Error::PageDiskStateCodec);
        }
        let page_bytes = codec.page_bytes();
        let holdable = {
            let Store { radix_pages, pool, .. } = s;
            let mut pages = store_mod::pages_at(radix_pages, pool);
            pages.get().holdable()
        };
        let page = s.rules.page;
        if page == 0 || page_bytes == 0 || !holdable {
            return Err(Error::PageDiskPageCodec);
        }
        let mut sha = Sha256::new();
        sha.update(b"page-tier-v1");
        sha.update(identity.checkpoint);
        sha.update(identity.profile);
        let id: [u8; 32] = sha.finalize().into();
        let mut dir = String::with_capacity(root.len() + 1 + 16);
        dir.push_str(root);
        dir.push('/');
        for b in &id[..8] {
            use std::fmt::Write as _;
            let _ = write!(dir, "{b:02x}");
        }
        let worker = work::Worker::open(root, &dir, limits, page, page_bytes)?;
        let tier = Tier(Rc::new(RefCell::new(Inner {
            codec,
            identity,
            worker,
            pending: Vec::new(),
            pending_bytes: 0,
            counts: Counts::default(),
            external_restore: false,
            wait_ns: 30 * 1_000_000_000,
            closed: false,
        })));
        s.page_disk = Some(Rc::new(tier.clone()));
        Ok(tier)
    }

    /// Whether a native adapter hydrates before the prompt operation.
    pub fn external_restore(&self) -> bool {
        self.0.borrow().external_restore
    }

    /// Sets upstream's `external_restore` flag.
    pub fn set_external_restore(&self, on: bool) {
        self.0.borrow_mut().external_restore = on;
    }

    /// The tier's miss/restore counters.
    pub fn counts(&self) -> Counts {
        self.0.borrow().counts
    }

    /// The tier's identity digests.
    pub fn identity(&self) -> Identity {
        self.0.borrow().identity
    }

    /// Replaces the identity digests (upstream tests mutate them in place).
    pub fn set_identity(&self, identity: Identity) {
        self.0.borrow_mut().identity = identity;
    }

    /// The worker this tier drives.
    pub fn worker(&self) -> Arc<work::Worker> {
        self.0.borrow().worker.clone()
    }

    /// Pinned cuts still waiting for staging.
    pub fn pending_len(&self) -> usize {
        self.0.borrow().pending.len()
    }

    /// Staged bytes pinned by pending cuts.
    pub fn pending_bytes(&self) -> u64 {
        self.0.borrow().pending_bytes
    }

    /// The state's request name (upstream `requestName`).
    ///
    /// Upstream: `prompt_page_disk.zig:73  pub fn requestName`.
    pub fn request_name(&self, s: &Store<'_>, q: &Query<'_>) -> Name {
        let inner = self.0.borrow();
        let per = s.tree.as_ref().map_or(1, |t| t.per());
        let keying = inner.keying(per, q, s.rules);
        rows_chain::state(keying, q.key, &[], q.starts, q.prompt_len)
    }

    /// Keeps callbacks only pin immutable sources; no disk or cross-rank
    /// operations can run inside a forward.
    ///
    /// Upstream: `prompt_page_disk.zig:77  pub fn kept`.
    pub fn kept(&self, s: &mut Store<'_>, q: &Query<'_>, node: u32) {
        let mut inner = self.0.borrow_mut();
        if !inner.allowed(q) {
            return;
        }
        let (has_entry, end) = {
            let Some(rt) = radix_tree(s) else { return };
            let Some(n) = rt.tree.nodes.get(node as usize) else { return };
            (n.entry.is_some(), n.end)
        };
        if (!has_entry && !s.page_only) || end % s.rules.page != 0 {
            return;
        }
        if inner.pending.iter().any(|p| p.node == node) {
            return;
        }
        let bytes = (q.key.len() + q.starts.len()) as u64 * 4;
        let limits = inner.worker.limits();
        if inner.pending.len() >= 64 || bytes > limits.staging.saturating_sub(inner.pending_bytes) {
            inner.counts.budget += 1;
            return;
        }
        let key = q.key.to_vec();
        let starts = q.starts.to_vec();
        inner.pending.push(Pending {
            node,
            key,
            starts,
            prompt_len: q.prompt_len,
            namespace: q.namespace,
            salt: q.salt,
            frame: q.frame,
            prefilled: q.prefilled,
        });
        if let Some(rt) = radix_tree_mut(s)
            && let Some(n) = rt.tree.nodes.get_mut(node as usize)
        {
            n.pins += 1;
        }
        inner.pending_bytes += bytes;
    }

    /// The outer backend returned: followers can now service state I/O, and
    /// staging owns bytes before unpinning.
    ///
    /// Upstream: `prompt_page_disk.zig:103  pub fn flush`.
    pub fn flush(&self, s: &mut Store<'_>) {
        let mut inner = self.0.borrow_mut();
        let failures = inner.worker.reap();
        for (i, &n) in failures.iter().enumerate() {
            for _ in 0..n {
                inner.miss(reason_from_index(i));
            }
        }
        let mut i = 0usize;
        while i < inner.pending.len() {
            let p = inner.pending.remove(i);
            let result = Inner::stage(&mut inner, s, &p);
            match result {
                Ok(()) => {}
                Err(Error::StagingBusy) => {
                    inner.pending.insert(i, p);
                    i += 1;
                    continue;
                }
                Err(err) => inner.miss(reason(&err)),
            }
            if let Some(rt) = radix_tree_mut(s)
                && let Some(n) = rt.tree.nodes.get_mut(p.node as usize)
            {
                n.pins = n.pins.saturating_sub(1);
            }
            let bytes = (p.key.len() + p.starts.len()) as u64 * 4;
            inner.pending_bytes = inner.pending_bytes.saturating_sub(bytes);
        }
    }

    /// Starts file-only read-ahead for `q`.
    ///
    /// Upstream: `prompt_page_disk.zig:205  pub fn prefetch`.
    pub fn prefetch(&self, s: &mut Store<'_>, q: &Query<'_>) {
        let mut inner = self.0.borrow_mut();
        Inner::prefetch(&mut inner, s, q);
    }

    /// Drops read-ahead jobs whose requests are no longer named.
    ///
    /// Upstream: `prompt_page_disk.zig:232  pub fn sweep`.
    pub fn sweep(&self, named: &dyn Fn(Name) -> bool) {
        let worker = self.0.borrow().worker.clone();
        worker.sweep(named);
    }

    /// Restores the longest checked cut for `q` into the tree.
    ///
    /// Upstream: `prompt_page_disk.zig:235  pub fn restore`.
    pub fn restore(&self, s: &mut Store<'_>, q: &Query<'_>) {
        let mut inner = self.0.borrow_mut();
        Inner::restore(&mut inner, s, q);
    }

    /// Memory pressure may abandon an unstaged cut; private writes can finish,
    /// and admission must keep working.
    ///
    /// Upstream: `prompt_page_disk.zig:348  pub fn pressure`.
    pub fn pressure(&self, s: &mut Store<'_>) {
        let mut inner = self.0.borrow_mut();
        Inner::pressure(&mut inner, s);
    }

    /// Abandons pending cuts, detaches from the store and closes the worker.
    ///
    /// Upstream: `prompt_page_disk.zig:360  pub fn close`.
    pub fn close(&self, s: &mut Store<'_>) {
        let (worker, closed) = {
            let mut inner = self.0.borrow_mut();
            if inner.closed {
                (None, true)
            } else {
                Inner::pressure(&mut inner, s);
                inner.pending = Vec::new();
                inner.closed = true;
                (Some(inner.worker.clone()), false)
            }
        };
        let _ = closed;
        s.page_disk = None;
        if let Some(w) = worker {
            w.close();
        }
    }
}

impl Inner {
    fn keying(&self, per: usize, q: &Query<'_>, rules: Rules) -> Keying {
        let mut sha = Sha256::new();
        sha.update(b"radix-page-context-v1");
        sha.update(self.identity.checkpoint);
        sha.update(self.identity.profile);
        let values: [u64; 7] = [
            q.namespace,
            u64::from(q.salt.is_some()),
            q.salt.unwrap_or(0),
            u64::from(q.frame),
            per as u64,
            self.codec.page_bytes(),
            u64::from(rules.grid),
        ];
        for v in values {
            sha.update(v.to_le_bytes());
        }
        let context: Name = sha.finalize().into();
        Keying {
            identity: 0,
            context: Some(context),
            block: rules.page,
            lookahead: rules.lookahead,
            planned: rules.planned,
            grid: rules.grid,
        }
    }

    fn allowed(&mut self, q: &Query<'_>) -> bool {
        if q.key.len() != q.prompt_len as usize
            || !q.images.is_empty()
            || q.frame != 0
        {
            self.counts.key_mismatch += 1;
            return false;
        }
        true
    }

    fn state_name(&self, per: usize, q: &Query<'_>, at: u32, rules: Rules) -> Name {
        let end = (at as usize).saturating_add(rules.lookahead as usize).min(q.key.len());
        rows_chain::state(
            self.keying(per, q, rules),
            &q.key[..end],
            &[],
            q.starts,
            at,
        )
    }

    fn request_name(&self, per: usize, q: &Query<'_>, rules: Rules) -> Name {
        rows_chain::state(
            self.keying(per, q, rules),
            q.key,
            &[],
            q.starts,
            q.prompt_len,
        )
    }

    fn miss(&mut self, why: fs::Reason) {
        match why {
            fs::Reason::NoPage => self.counts.no_page += 1,
            fs::Reason::KeyMismatch => self.counts.key_mismatch += 1,
            fs::Reason::Budget => self.counts.budget += 1,
            fs::Reason::Corrupt => self.counts.corrupt += 1,
            fs::Reason::Io => self.counts.io += 1,
        }
    }

    fn enqueue(
        &mut self,
        name: Name,
        kind: Kind,
        at: u32,
        payload: Vec<u8>,
        meta: Vec<u8>,
    ) -> Result<(), Error> {
        let j = Arc::new(work::Job::new_write(name, kind, at, payload, meta));
        if !self.worker.submit(j) {
            return Err(Error::StagingBusy);
        }
        Ok(())
    }

    fn page(&mut self, id: u32, name: Name) -> Result<(), Error> {
        if self.worker.has(name) {
            return Ok(());
        }
        let page_bytes = self.codec.page_bytes();
        if !self.worker.fits(page_bytes) {
            return Err(Error::StagingBusy);
        }
        let mut bytes = vec![0u8; page_bytes as usize];
        self.codec.read_page(id, &mut bytes)?;
        self.enqueue(name, Kind::Block, 0, bytes, Vec::new())
    }

    fn stage(inner: &mut Inner, s: &mut Store<'_>, p: &Pending) -> Result<(), Error> {
        let rules = s.rules;
        let per = s.tree.as_ref().map_or(1, |t| t.per());
        let page_bytes = inner.codec.page_bytes();
        if page_bytes == 0 {
            return Err(Error::PageDiskPageCodec);
        }
        let q = p.query();
        let keying = inner.keying(per, &q, rules);
        let end = {
            let rt = radix_tree(s).ok_or(Error::Corrupt)?;
            rt.tree
                .nodes
                .get(p.node as usize)
                .ok_or(Error::Corrupt)?
                .end
        };
        let state_end = (end as usize).checked_add(rules.lookahead as usize).ok_or(Error::Corrupt)?;
        if state_end > q.key.len() {
            return Err(Error::Corrupt);
        }
        let name = rows_chain::state(keying, &q.key[..state_end], &[], q.starts, end);
        if inner.worker.has(name) {
            return Ok(());
        }
        let n = end / rules.page;
        let mut ids: Vec<u32> = Vec::new();
        {
            let Store { tree, radix_pages, pool, .. } = s;
            let rt = tree
                .as_mut()
                .and_then(|t| t.as_any_mut().downcast_mut::<RadixTree>())
                .ok_or(Error::Corrupt)?;
            let mut pages_at = store_mod::pages_at(radix_pages, pool);
            let pages = pages_at.get();
            rt.tree.take(p.node, &mut ids, &mut PagesAdapter(pages));
            let result = (|| -> Result<(), Error> {
                let entry = rt.tree.nodes[p.node as usize].entry.as_ref();
                let parts_len = entry.map_or(0, |e| e.parts.len());
                let shared = entry.is_some_and(|e| e.shared);
                let mut names = vec![ManifestRef::default(); ids.len()];
                let mut temp = vec![[0u8; 32]; n as usize];
                for g in 0..per {
                    rows_chain::blocks(
                        keying,
                        q.key,
                        &[],
                        q.starts,
                        end,
                        g as u32,
                        n,
                        &mut temp,
                    );
                    for (i, v) in temp.iter().enumerate() {
                        names[i * per + g] = ManifestRef { name: *v, bytes: page_bytes };
                    }
                }
                for (id, key) in ids.iter().zip(names.iter()) {
                    inner.page(*id, key.name)?;
                }
                if let Some(e) = entry {
                    for (g, part) in e.parts.iter().enumerate() {
                        for (i, id) in part.ids.iter().enumerate() {
                            let key = cut_part_page_key(name, g as u64, i as u64);
                            inner.page(*id, key)?;
                            names.push(ManifestRef { name: key, bytes: page_bytes });
                        }
                    }
                }
                let saved = match entry.and_then(|e| e.saved.as_ref()) {
                    Some(sv) => inner.codec.state_size(sv)?,
                    None => 0,
                };
                let mut off: u64 = 0;
                while off < saved {
                    let len = page_bytes.min(saved - off);
                    let key = cut_saved_page_key(name, off);
                    names.push(ManifestRef { name: key, bytes: len });
                    if !inner.worker.has(key) {
                        if !inner.worker.fits(len) {
                            return Err(Error::StagingBusy);
                        }
                        let mut data = vec![0u8; len as usize];
                        let Some(sv) = entry.and_then(|e| e.saved.as_ref()) else {
                            return Err(Error::PageDiskStateCodec);
                        };
                        inner
                            .codec
                            .read_state(sv, off, &mut data)
                            .ok_or(Error::PageDiskStateCodec)??;
                        inner.enqueue(key, Kind::Block, 0, data, Vec::new())?;
                    }
                    off += len;
                }
                let size = std::mem::size_of::<Header>()
                    + parts_len * std::mem::size_of::<ManifestPart>();
                if !inner.worker.fits(
                    size as u64 + names.len() as u64 * std::mem::size_of::<ManifestRef>() as u64,
                ) {
                    return Err(Error::StagingBusy);
                }
                let mut payload = vec![0u8; size];
                let header = Header {
                    prefix: ids.len() as u32,
                    parts: parts_len as u32,
                    saved,
                    shared: u32::from(shared),
                    reserved: 0,
                };
                write_header(&mut payload[..std::mem::size_of::<Header>()], &header);
                if let Some(e) = entry {
                    for (i, part) in e.parts.iter().enumerate() {
                        let d = ManifestPart {
                            base: part.base,
                            count: part.ids.len() as u32,
                            bytes: part.bytes,
                        };
                        let off = std::mem::size_of::<Header>()
                            + i * std::mem::size_of::<ManifestPart>();
                        write_part(
                            &mut payload[off..off + std::mem::size_of::<ManifestPart>()],
                            &d,
                        );
                    }
                }
                let meta = encode_refs(&names);
                inner.enqueue(name, Kind::State, end, payload, meta)
            })();
            for id in &ids {
                pages.release(*id);
            }
            result
        }
    }

    fn prefetch(inner: &mut Inner, s: &mut Store<'_>, q: &Query<'_>) {
        if !inner.allowed(q) || !s.on() || q.key.len() <= s.rules.lookahead as usize + 1 {
            return;
        }
        let per = s.tree.as_ref().map_or(1, |t| t.per());
        let rules = s.rules;
        let request = inner.request_name(per, q, rules);
        if inner.worker.read_job(request).is_some() {
            return;
        }
        let from: u32 = s.find_prompt(q).map_or(0, |f| f.at);
        let mut candidates: Vec<work::Candidate> = Vec::new();
        let page_ = rules.page;
        if page_ == 0 {
            return;
        }
        let mut at = (q.prompt_len - rules.lookahead.max(1)) / page_ * page_;
        while at > from {
            let aligned = if !rules.planned {
                true
            } else if !q.starts.is_empty() {
                q.starts.contains(&at)
            } else {
                rules.grid != 0 && at % rules.grid == 0
            };
            if aligned {
                let pages = (at / page_) as usize * per;
                candidates.push(work::Candidate {
                    name: inner.state_name(per, q, at, rules),
                    at,
                    pages,
                });
            }
            if at < page_ {
                break;
            }
            at -= page_;
        }
        if candidates.is_empty() {
            return;
        }
        let j = Arc::new(work::Job::new_read(request, candidates));
        if !inner.worker.submit(j) {
            inner.counts.budget += 1;
        }
    }

    fn restore(inner: &mut Inner, s: &mut Store<'_>, q: &Query<'_>) {
        Inner::prefetch(inner, s, q);
        if !inner.allowed(q) {
            return;
        }
        let per = s.tree.as_ref().map_or(1, |t| t.per());
        let request = inner.request_name(per, q, s.rules);
        let Some(j) = inner.worker.read_job(request) else {
            return;
        };
        let until = clock::now_ns() + inner.wait_ns;
        while !j.is_done() && clock::now_ns() < until {
            clock::nap();
        }
        if !j.is_done() {
            inner.counts.budget += 1;
            return;
        }
        if let Some(why) = j.failure() {
            inner.miss(why);
            inner.worker.remove(&j);
            return;
        }
        let at = j.at.load(Ordering::Acquire);
        let outcome = {
            let guard = j.bundle.lock().unwrap_or_else(|e| e.into_inner());
            guard.as_ref().map(|b| Inner::hydrate(inner, s, q, b, at))
        };
        match outcome {
            None => {
                inner.miss(fs::Reason::NoPage);
                inner.worker.remove(&j);
            }
            Some(Ok(())) => {
                inner.counts.restored += 1;
                inner.worker.remove(&j);
            }
            Some(Err(err)) => {
                inner.worker.reject(&j);
                inner.miss(reason(&err));
                inner.worker.remove(&j);
            }
        }
    }

    fn hydrate(
        inner: &mut Inner,
        s: &mut Store<'_>,
        q: &Query<'_>,
        b: &work::Bundle,
        at: u32,
    ) -> Result<(), Error> {
        let page_bytes = inner.codec.page_bytes();
        if page_bytes == 0 {
            return Err(Error::PageDiskPageCodec);
        }
        let rules = s.rules;
        let page_only = s.page_only;
        let tails = s.tails;
        if b.state.len > b.state.bytes.len() || b.state.len < std::mem::size_of::<Header>() {
            return Err(Error::Corrupt);
        }
        let state_bytes = &b.state.bytes[..b.state.len];
        let header = read_header(&state_bytes[..std::mem::size_of::<Header>()]);
        let saved_pages = header.saved / page_bytes
            + u64::from(header.saved % page_bytes != 0);
        if saved_pages > b.pages.len() as u64 {
            return Err(Error::Corrupt);
        }
        let saved_pages = saved_pages as usize;
        let data_pages = b.pages.len() - saved_pages;
        let owner_bytes = page_owner_bytes(s);
        let (per, legacy, specs_len) = {
            let rt = radix_tree(s).ok_or(Error::Corrupt)?;
            (rt.tree.per, rt.legacy, rt.decl.specs.len())
        };
        let n = at as usize / rules.page as usize * per;
        let view = manifest::parse(state_bytes, n, specs_len, legacy, data_pages, owner_bytes)
            .map_err(|_| Error::Corrupt)?;
        for p in &b.pages[..data_pages] {
            if p.len as u64 != page_bytes {
                return Err(Error::Corrupt);
            }
        }
        {
            let rt = radix_tree(s).ok_or(Error::Corrupt)?;
            for (g, (d, spec)) in view.descriptors.iter().zip(rt.decl.specs.iter()).enumerate() {
                if spec.make == Make::Copied {
                    let expected = rt
                        .decl
                        .hooks
                        .as_ref()
                        .ok_or(Error::Corrupt)?
                        .bytes(g as u32, at);
                    if d.base != 0 || d.bytes != expected {
                        return Err(Error::Corrupt);
                    }
                } else if d.bytes != 0
                    || spec.rows == 0
                    || u64::from(d.base) * u64::from(spec.rows) > u64::from(at)
                {
                    return Err(Error::Corrupt);
                }
            }
        }
        if s.find_prompt(q).is_some_and(|f| f.at >= at) {
            return Ok(());
        }
        let ns = tensorfold_core::prompt_radix::Ns {
            namespace: q.namespace,
            frame: q.frame,
            salt: q.salt,
        };
        let key = tensorfold_core::prompt_radix::Key {
            tokens: q.key,
            images: q.images,
            ns,
        };
        let mut prefix: Vec<u32> = Vec::new();
        {
            let mut cuts = rules;
            if tails {
                cuts.page = 1;
            }
            let ok = |pos: u32| tensorfold_core::prompt_radix::usable(cuts, q, pos);
            let Store { tree, radix_pages, pool, .. } = s;
            let rt = tree
                .as_mut()
                .and_then(|t| t.as_any_mut().downcast_mut::<RadixTree>())
                .ok_or(Error::Corrupt)?;
            let mut pages_at = store_mod::pages_at(radix_pages, pool);
            let pages = pages_at.get();
            if let Some(hit) = rt.tree.deepest_page(&key, at as usize, &ok) {
                rt.tree.take_to(&hit, &mut prefix, &mut PagesAdapter(pages));
            }
        }
        let reused = prefix.len();
        let finish = (|| -> Result<(), Error> {
            if !s.disk_room(q) {
                return Err(Error::Budget);
            }
            let mut fresh: Vec<u32> = Vec::new();
            let mut fresh_held = false;
            let mut adopted_parts = false;
            let mut saved: Option<Saved> = None;
            {
                let Store { tree, radix_pages, pool, .. } = s;
                let rt = tree
                    .as_mut()
                    .and_then(|t| t.as_any_mut().downcast_mut::<RadixTree>())
                    .ok_or(Error::Corrupt)?;
                let mut pages_at = store_mod::pages_at(radix_pages, pool);
                let pages = pages_at.get();
                let result = (|| -> Result<(), Error> {
                    let fresh_len = data_pages
                        .checked_sub(reused)
                        .ok_or(Error::Corrupt)?;
                    fresh.resize(fresh_len, 0);
                    if !pages.hold(&mut fresh) {
                        return Err(Error::Budget);
                    }
                    fresh_held = true;
                    for (id, p) in fresh.iter().zip(b.pages[reused..data_pages].iter()) {
                        inner.codec.write_page(*id, &p.bytes[..p.len])?;
                    }
                    let path_fresh = n.checked_sub(reused).ok_or(Error::Corrupt)?;
                    if path_fresh > fresh.len() {
                        return Err(Error::Corrupt);
                    }
                    prefix.extend_from_slice(&fresh[..path_fresh]);
                    if legacy {
                        let sv = inner
                            .codec
                            .state_blank(at, header.saved)
                            .ok_or(Error::PageDiskStateCodec)??;
                        saved = Some(sv);
                    }
                    if let Some(sv) = saved.as_mut() {
                        let mut off: u64 = 0;
                        for p in &b.pages[data_pages..] {
                            let left = header.saved.checked_sub(off).ok_or(Error::Corrupt)?;
                            let want = page_bytes.min(left);
                            if p.len as u64 != want {
                                return Err(Error::Corrupt);
                            }
                            inner
                                .codec
                                .write_state(sv, off, &p.bytes[..p.len])
                                .ok_or(Error::PageDiskStateCodec)??;
                            off += p.len as u64;
                        }
                        inner
                            .codec
                            .state_finish(sv)
                            .ok_or(Error::PageDiskStateCodec)??;
                    }
                    let last: Vec<u32> = q.key.to_vec();
                    let mut ps: Vec<Part> = Vec::with_capacity(view.descriptors.len());
                    let mut index = n;
                    for d in &view.descriptors {
                        let start = index
                            .checked_sub(reused)
                            .ok_or(Error::Corrupt)?;
                        let end = start
                            .checked_add(d.count as usize)
                            .ok_or(Error::Corrupt)?;
                        if end > fresh.len() {
                            return Err(Error::Corrupt);
                        }
                        ps.push(Part {
                            base: d.base,
                            ids: fresh[start..end].to_vec(),
                            bytes: d.bytes,
                        });
                        index += d.count as usize;
                    }
                    rt.tree
                        .holds
                        .reserve(index - n)
                        .map_err(|_| Error::OutOfMemory)?;
                    let mut path = vec![0u32; n];
                    let key_end = at as usize + rules.lookahead as usize;
                    if key_end > q.key.len() {
                        return Err(Error::Corrupt);
                    }
                    let key_final = tensorfold_core::prompt_radix::Key {
                        tokens: &q.key[..key_end],
                        images: q.images,
                        ns,
                    };
                    let node = rt
                        .tree
                        .insert(&key_final, &prefix, &mut path, &mut PagesAdapter(pages));
                    if rt.tree.nodes[node as usize].entry.is_some() {
                        return Err(Error::PageDiskExisting);
                    }
                    if page_only {
                        return Ok(());
                    }
                    for id in &fresh[path_fresh..] {
                        rt.tree.holds.adopt_held_assume_capacity(*id);
                    }
                    let bytes = if legacy { rt.family.bytes(at) } else { 0 };
                    rt.tree.nodes[node as usize].entry = Some(Entry {
                        saved: saved.take(),
                        parts: ps,
                        bytes,
                        born: q.prompt_len,
                        used: rt.tree.clock,
                        last,
                        shared: header.shared != 0,
                        hit: false,
                        branched: false,
                        tail: None,
                    });
                    rt.tree.snaps += 1;
                    adopted_parts = true;
                    Ok(())
                })();
                if result.is_err()
                    && let Some(sv) = saved.take()
                {
                    rt.family.drop_saved(sv);
                }
                if fresh_held {
                    if adopted_parts {
                        for id in &fresh[..(n - reused)] {
                            pages.release(*id);
                        }
                    } else {
                        for id in &fresh {
                            pages.release(*id);
                        }
                    }
                }
                result
            }
        })();
        release_ids(s, &prefix[..reused]);
        finish
    }

    fn pressure(inner: &mut Inner, s: &mut Store<'_>) {
        let pending = std::mem::take(&mut inner.pending);
        if !pending.is_empty() {
            if let Some(rt) = radix_tree_mut(s) {
                for p in &pending {
                    if let Some(n) = rt.tree.nodes.get_mut(p.node as usize) {
                        n.pins = n.pins.saturating_sub(1);
                    }
                }
            }
        }
        inner.counts.budget += pending.len() as u64;
        inner.pending_bytes = 0;
    }
}

impl PageDisk for Tier {
    fn external_restore(&self) -> bool {
        Tier::external_restore(self)
    }

    fn restore(&self, store: &mut Store<'_>, q: &Query<'_>) {
        Tier::restore(self, store, q);
    }

    fn kept(&self, store: &mut Store<'_>, q: &Query<'_>, node: u32) {
        Tier::kept(self, store, q, node);
    }

    fn pressure(&self, store: &mut Store<'_>) {
        Tier::pressure(self, store);
    }

    fn close(&self, store: &mut Store<'_>) {
        Tier::close(self, store);
    }
    fn report_line(&self) -> Option<String> {
        let inner = self.0.borrow();
        let c = inner.counts;
        Some(format!(
            "prompt cache disk pages: restored {}, no page {}, key mismatch {}, budget {}, corrupt {}, I/O {}",
            c.restored, c.no_page, c.key_mismatch, c.budget, c.corrupt, c.io
        ))
    }
}

fn radix_tree<'a, 'b>(s: &'a Store<'b>) -> Option<&'a RadixTree> {
    s.tree.as_ref()?.as_any().downcast_ref::<RadixTree>()
}

fn radix_tree_mut<'a, 'b>(s: &'a mut Store<'b>) -> Option<&'a mut RadixTree> {
    s.tree.as_mut()?.as_any_mut().downcast_mut::<RadixTree>()
}

/// Bytes of one page on the store's page owner (upstream `pages.bytes`).
fn page_owner_bytes(s: &Store<'_>) -> u64 {
    if let Some(p) = s.radix_pages.as_deref() {
        return p.bytes();
    }
    s.pool.layout.page_bytes(s.pool.book.world)
}

fn release_ids(s: &mut Store<'_>, ids: &[u32]) {
    if ids.is_empty() {
        return;
    }
    let Store { radix_pages, pool, .. } = s;
    let mut at = store_mod::pages_at(radix_pages, pool);
    let pages = at.get();
    for id in ids {
        pages.release(*id);
    }
}

fn cut_part_page_key(state: Name, g: u64, i: u64) -> Name {
    let mut sha = Sha256::new();
    sha.update(b"cut-part-page-v1");
    sha.update(state);
    sha.update(g.to_le_bytes());
    sha.update(i.to_le_bytes());
    sha.finalize().into()
}

fn cut_saved_page_key(state: Name, off: u64) -> Name {
    let mut sha = Sha256::new();
    sha.update(b"cut-saved-page-v1");
    sha.update(state);
    sha.update(off.to_le_bytes());
    sha.finalize().into()
}

fn write_header(out: &mut [u8], h: &Header) {
    out[..4].copy_from_slice(&h.prefix.to_le_bytes());
    out[4..8].copy_from_slice(&h.parts.to_le_bytes());
    out[8..16].copy_from_slice(&h.saved.to_le_bytes());
    out[16..20].copy_from_slice(&h.shared.to_le_bytes());
    out[20..24].copy_from_slice(&h.reserved.to_le_bytes());
}

fn read_header(bytes: &[u8]) -> Header {
    let u32_at = |i: usize| u32::from_le_bytes(bytes[i..][..4].try_into().expect("4 bytes"));
    let u64_at = |i: usize| u64::from_le_bytes(bytes[i..][..8].try_into().expect("8 bytes"));
    Header {
        prefix: u32_at(0),
        parts: u32_at(4),
        saved: u64_at(8),
        shared: u32_at(16),
        reserved: u32_at(20),
    }
}

fn write_part(out: &mut [u8], p: &ManifestPart) {
    out[..4].copy_from_slice(&p.base.to_le_bytes());
    out[4..8].copy_from_slice(&p.count.to_le_bytes());
    out[8..16].copy_from_slice(&p.bytes.to_le_bytes());
}

fn encode_refs(refs: &[ManifestRef]) -> Vec<u8> {
    let mut out = Vec::with_capacity(std::mem::size_of_val(refs));
    for r in refs {
        out.extend_from_slice(&r.name);
        out.extend_from_slice(&r.bytes.to_ne_bytes());
    }
    out
}
