//! Drafter training data from serving: each committed row's token, position and
//! tapped features, files per stream.
//!
//! Port of `zig/src/core/lanes/recorder.zig` (347 lines). `std.Io.Dir` becomes
//! owned `std::fs` paths and files; the exclusive-create rule (`O_EXCL`, never
//! following a planted link) is `OpenOptions::create_new`.

use crate::backend::{Backend, Features, Space, Verified, Window};
use crate::stream::Stream;
use crate::Error;
use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

/// A stream's files, appended row by row: u32 tokens, u32 cache rows, u8 kinds
/// (1: a reply's row), the features.
///
/// Upstream: `recorder.zig:12  const exts`.
pub const EXTS: [&str; 4] = [".tok", ".pos", ".kind", ".st"];

/// Upstream: `recorder.zig:15  const Open`.
struct Open {
    base: String,
    files: Vec<File>,
    rows: u64,
    /// The cache length the last verify started from: its kept rows are written before the next.
    from: Option<u64>,
    /// The first rows' row_bytes and dtype; later rows must match.
    layout: Option<Features>,
    /// Why the stream's rows stopped there (static text).
    gap: Option<&'static str>,
}

/// Upstream: `recorder.zig:25  pub const Recorder`.
pub struct Recorder {
    /// An existing folder, for the free-space check.
    pub dir: PathBuf,
    /// This recorder's own new folder `<dir>/<pid>-<k>`; each stream writes `<n>.*` in it.
    pub space: PathBuf,
    /// That folder's name under `dir`.
    pub name: String,
    pub taps: Vec<u32>,
    /// A stream starts no files below this many free bytes.
    pub floor: u64,
    streams: HashMap<usize, Open>,
    made: u64,
}

// Safety: the recorder is owned on the kernel's one thread like the engine; the
// pointers in `streams` keys are only cast back during `deinit` before their
// owners drop (upstream's map holds `*Stream` directly).
unsafe impl Send for Recorder {}

impl Recorder {
    /// A folder no other recorder or file has under `dir`: created, never reused,
    /// opened without following links.
    ///
    /// Upstream: `recorder.zig:38  pub fn init`.
    pub fn init(dir: impl AsRef<Path>, taps: &[u32]) -> io::Result<Recorder> {
        Self::init_tries(dir, taps, 1 << 16)
    }

    /// `init` giving up after `tries` names that already exist.
    ///
    /// Upstream: `recorder.zig:43  pub fn initTries`.
    pub fn init_tries(dir: impl AsRef<Path>, taps: &[u32], tries: u32) -> io::Result<Recorder> {
        let root = dir.as_ref().to_path_buf();
        // `openDir` requires an existing directory (upstream error.FileNotFound).
        if !root.is_dir() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                "the recorder's folder does not exist",
            ));
        }
        let pid = std::process::id();
        let mut k: u32 = 0;
        loop {
            let name = format!("{pid}-{k}");
            let path = root.join(&name);
            match fs::create_dir(&path) {
                Ok(()) => {
                    let meta = fs::symlink_metadata(&path)?;
                    if !meta.is_dir() || meta.file_type().is_symlink() {
                        return Err(io::Error::other("the recorder's folder is not a real directory"));
                    }
                    return Ok(Recorder {
                        dir: root,
                        space: path,
                        name,
                        taps: taps.to_vec(),
                        floor: 25 << 30,
                        streams: HashMap::new(),
                        made: 0,
                    });
                }
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                    if k + 1 == tries {
                        return Err(e);
                    }
                    k += 1;
                }
                Err(e) => return Err(e),
            }
        }
    }

    /// Streams still open end their files here, without their last verify's rows
    /// (the target is gone).
    ///
    /// Upstream: `recorder.zig:64  pub fn deinit`.
    pub fn deinit(&mut self) {
        let entries: Vec<(usize, Open)> = self.streams.drain().collect();
        for (key, mut o) in entries {
            // Safety: the key was a live stream pointer when recorded; upstream
            // closes its files here while the owner still holds the stream.
            let s = key as *mut Stream<'_>;
            self.close(s, &mut o, Some("the recorder closed first"));
        }
    }

    /// Tells the target the taps before any forward; `Error::NoFeatures` if it
    /// gives no rows.
    ///
    /// Upstream: `recorder.zig:73  pub fn attach`.
    pub fn attach<B: Backend + ?Sized>(&self, target: &mut B) -> Result<(), Error> {
        if !target.has_features() {
            return Err(Error::NoFeatures);
        }
        // Upstream: a null `prepare_features` is skipped; the trait's default is
        // a no-op, so calling it covers both the present and absent slot.
        target.prepare_features(&self.taps)?;
        Ok(())
    }

    /// After the prompt pass: the stream's files, and the rows it computed (from
    /// `cached` on).
    ///
    /// Upstream: `recorder.zig:80  pub fn prompt`.
    pub fn prompt<B: Backend + ?Sized>(&mut self, target: &mut B, s: *mut Stream<'_>) {
        // Safety: `s` is the live stream the caller just prompted.
        let (yield_check, prompt_len, cached) = unsafe {
            let x = &*s;
            (x.yield_check.is_some(), x.prompt_len, x.cached as usize)
        };
        if yield_check {
            return; // a background pass: the request that reads it computes the rows it needs
        }
        let key = s as usize;
        if self.streams.contains_key(&key) {
            return;
        }
        if let Some(free) = crate::learned_disk::available(&self.dir.to_string_lossy()) {
            if free < self.floor {
                return;
            }
        }
        if let Err(_e) = self.open(s) {
            return;
        }
        if prompt_len > cached {
            let mut o = self.streams.remove(&key).expect("just opened");
            self.write(target, s, &mut o, cached as u64, (prompt_len - cached) as u32);
            self.streams.insert(key, o);
        }
    }

    /// Before a verify: each window's stream writes the rows its last verify kept,
    /// then counts from its cache length.
    ///
    /// Upstream: `recorder.zig:97  pub fn before`.
    pub fn before<B: Backend + ?Sized>(&mut self, target: &mut B, windows: &[Window<'_>]) {
        for w in windows {
            let key = w.stream as usize;
            let Some(mut o) = self.streams.remove(&key) else {
                continue;
            };
            self.flush(target, w.stream, &mut o);
            // Safety: the window's live stream.
            o.from = Some(unsafe { &*w.stream }.cache_len);
            self.streams.insert(key, o);
        }
    }

    /// A one-token round holds no rows for the recorder: the stream's files end
    /// before it.
    ///
    /// Upstream: `recorder.zig:105  pub fn untracked`.
    pub fn untracked(&mut self, s: *mut Stream<'_>) {
        if let Some(o) = self.streams.get_mut(&(s as usize)) {
            if o.gap.is_none() {
                o.gap = Some("a one-token round");
            }
        }
    }

    /// Before the target releases the stream: its last verify's rows, then its
    /// files closed with their summary.
    ///
    /// Upstream: `recorder.zig:113  pub fn finish`.
    pub fn finish<B: Backend + ?Sized>(&mut self, target: &mut B, s: *mut Stream<'_>) {
        let Some(mut o) = self.streams.remove(&(s as usize)) else {
            return;
        };
        self.flush(target, s, &mut o);
        self.close(s, &mut o, None);
    }

    fn open(&mut self, s: *mut Stream<'_>) -> io::Result<()> {
        let base = self.made.to_string();
        self.made += 1;
        let mut files = Vec::with_capacity(EXTS.len());
        for ext in EXTS {
            let path = self.space.join(format!("{base}{ext}"));
            match self.create_new(&path) {
                Ok(f) => files.push(f),
                Err(e) => {
                    // drop already-created files; names stay unused (never reused)
                    return Err(e);
                }
            }
        }
        self.streams.insert(
            s as usize,
            Open {
                base,
                files,
                rows: 0,
                from: None,
                layout: None,
                gap: None,
            },
        );
        Ok(())
    }

    fn flush<B: Backend + ?Sized>(&mut self, target: &mut B, s: *mut Stream<'_>, o: &mut Open) {
        let Some(from) = o.from else {
            return;
        };
        o.from = None;
        // Safety: the tracked stream is live.
        let cache_len = unsafe { &*s }.cache_len;
        if cache_len > from {
            self.write(target, s, o, from, (cache_len - from) as u32);
        }
    }

    /// Cache rows `[start, start + count)`: their tokens, rows, kinds and
    /// features, or the gap that stops the stream.
    ///
    /// Upstream: `recorder.zig:139  fn write`.
    fn write<B: Backend + ?Sized>(
        &mut self,
        target: &mut B,
        s: *mut Stream<'_>,
        o: &mut Open,
        start: u64,
        count: u32,
    ) {
        if o.gap.is_some() {
            return;
        }
        o.gap = self.append(target, s, o, start, count);
    }

    /// Upstream: `recorder.zig:147  fn append`.
    fn append<B: Backend + ?Sized>(
        &mut self,
        target: &mut B,
        s: *mut Stream<'_>,
        o: &mut Open,
        start: u64,
        count: u32,
    ) -> Option<&'static str> {
        // Safety: the tracked stream is live.
        let context_len = unsafe { &*s }.context.len();
        if start + count as u64 > context_len as u64 {
            return Some("rows past the stream's tokens");
        }
        let f = match target.features(s, &self.taps, start, count) {
            Ok(f) => f,
            Err(_) => return Some("the target gave no rows"),
        };
        if f.space != Space::Host || f.ready.is_some() {
            return Some("rows not ready on the host");
        }
        if f.rows != count {
            return Some("the target gave other rows");
        }
        if let Some(l) = o.layout {
            if l.row_bytes != f.row_bytes || l.dtype != f.dtype {
                return Some("the rows changed shape");
            }
        }
        o.layout = Some(f);
        // Safety: the tracked stream is live.
        let sref = unsafe { &*s };
        let from = start as usize;
        let to = from + count as usize;
        let tokens = &sref.context[from..to];
        let mut positions: Vec<u8> = Vec::with_capacity(count as usize * 4);
        for i in 0..count {
            // upstream: std.mem.sliceAsBytes(&@as(u32, @intCast(start + i)))
            positions.extend_from_slice(&((start + u64::from(i)) as u32).to_ne_bytes());
        }
        let mut kinds: Vec<u8> = Vec::with_capacity(count as usize);
        for i in 0..count {
            kinds.push(u8::from(start + u64::from(i) >= sref.prompt_len as u64));
        }
        let row_bytes = f.row_bytes as usize;
        let rows_len = count as usize * row_bytes;
        let rows: &[u8] = if rows_len == 0 {
            &[]
        } else {
            // Safety: upstream `Features` promises a host pointer valid through
            // the reads (`target.features` returned `.host` and no ready fence);
            // the bytes are copied into the file before returning.
            unsafe {
                std::slice::from_raw_parts((f.buffer + f.offset) as *const u8, rows_len)
            }
        };
        let token_bytes: Vec<u8> = tokens.iter().flat_map(|t| t.to_ne_bytes()).collect();
        let parts: [&[u8]; 4] = [&token_bytes, &positions, &kinds, rows];
        for (file, bytes) in o.files.iter_mut().zip(parts) {
            if file.write_all(bytes).is_err() {
                return Some("a write failed");
            }
        }
        o.rows += u64::from(count);
        None
    }

    /// The files closed, then `<base>.json`: rows, taps, layout, the first row,
    /// and the logprob rows if asked.
    ///
    /// Upstream: `recorder.zig:180  fn close`.
    fn close(&mut self, s: *mut Stream<'_>, o: &mut Open, why: Option<&'static str>) {
        o.files.clear();
        if let Some(w) = why {
            if o.gap.is_none() {
                o.gap = Some(w);
            }
        }
        let _ = self.summary(s, o);
    }

    /// Upstream: `recorder.zig:192  fn summary`.
    fn summary(&mut self, s: *mut Stream<'_>, o: &Open) -> io::Result<()> {
        // Safety: the tracked stream is live until release.
        let sref = unsafe { &*s };
        let top: u8 = match sref.logprobs {
            Some(k) if !sref.rows.is_empty() => k,
            _ => 0,
        };
        if top > 0 {
            self.top_k(s, o, top)?;
        }
        let mut text = String::new();
        text.push_str("{\"rows\":");
        text.push_str(&o.rows.to_string());
        text.push_str(",\"first_row\":");
        text.push_str(&sref.cached.to_string());
        text.push_str(",\"prompt_len\":");
        text.push_str(&sref.prompt_len.to_string());
        text.push_str(",\"taps\":[");
        for (i, t) in self.taps.iter().enumerate() {
            if i > 0 {
                text.push(',');
            }
            text.push_str(&t.to_string());
        }
        text.push_str("],\"row_bytes\":");
        text.push_str(&o.layout.map(|l| l.row_bytes).unwrap_or(0).to_string());
        text.push_str(",\"dtype\":\"");
        if let Some(l) = o.layout {
            text.push_str(l.dtype.name());
        } else {
            text.push_str("");
        }
        text.push_str("\",\"top_k\":");
        text.push_str(&top.to_string());
        text.push_str(",\"gap\":");
        match o.gap {
            Some(g) => {
                text.push('"');
                for ch in g.chars() {
                    match ch {
                        '"' => text.push_str("\\\""),
                        '\\' => text.push_str("\\\\"),
                        _ => text.push(ch),
                    }
                }
                text.push('"');
            }
            None => text.push_str("null"),
        }
        text.push('}');
        let path = self.space.join(format!("{}.json", o.base));
        self.create(&path, text.as_bytes())
    }

    /// A new file at `path`, never through a link there: Windows' exclusive create
    /// follows a dangling one.
    ///
    /// Upstream: `recorder.zig:223  fn createNew`. Rust's `create_new` maps to
    /// `O_CREAT | O_EXCL` and refuses an existing path or symlink on both Unix
    /// and Windows.
    fn create_new(&self, path: &Path) -> io::Result<File> {
        OpenOptions::new().write(true).create_new(true).open(path)
    }

    /// A new file in the recorder's folder with these bytes; one already there is
    /// an error, never overwritten.
    ///
    /// Upstream: `recorder.zig:232  fn create`.
    fn create(&self, path: &Path, bytes: &[u8]) -> io::Result<()> {
        let mut f = self.create_new(path)?;
        f.write_all(bytes)
    }

    /// Reply token j's logprob row (from cache row prompt_len - 1 + j): k u32 ids,
    /// then k f32 logprobs, zero-padded.
    ///
    /// Upstream: `recorder.zig:240  fn topK`.
    fn top_k(&self, s: *mut Stream<'_>, o: &Open, k: u8) -> io::Result<()> {
        // Safety: the tracked stream is live until release.
        let sref = unsafe { &*s };
        let k = k as usize;
        let mut out = vec![0u8; sref.rows.len() * k * 8];
        for (i, row) in sref.rows.iter().enumerate() {
            let at = i * k * 8;
            let n = usize::from(row.count).min(k);
            for (j, id) in row.ids[..n].iter().enumerate() {
                out[at + j * 4..at + j * 4 + 4].copy_from_slice(&id.to_ne_bytes());
            }
            for (j, lp) in row.logprobs[..n].iter().enumerate() {
                let dst = at + k * 4 + j * 4;
                out[dst..dst + 4].copy_from_slice(&lp.to_ne_bytes());
            }
        }
        let path = self.space.join(format!("{}.top", o.base));
        self.create(&path, &out)
    }
}

impl Drop for Recorder {
    fn drop(&mut self) {
        if !self.streams.is_empty() {
            self.deinit();
        }
    }
}

/// A target whose prompt passes, verifies, one-token rounds and releases are also
/// shown to the recorder.
///
/// Upstream: `recorder.zig:263  pub const Recorded`.
pub struct Recorded<'a, B: Backend + ?Sized> {
    pub inner: &'a mut B,
    recorder: *mut Recorder,
}

impl<'a, B: Backend + ?Sized> Recorded<'a, B> {
    /// The target told the taps; the entries it gives forwarded, and only those.
    ///
    /// Upstream: `recorder.zig:269  pub fn init`. The Rust wrapper borrows the
    /// target and recorder (upstream stores their pointers), so callers reach
    /// them again once the engine that borrowed this wrapper drops.
    pub fn new(inner: &'a mut B, recorder: &mut Recorder) -> Result<Recorded<'a, B>, Error> {
        recorder.attach(inner)?;
        Ok(Recorded {
            inner,
            recorder: recorder as *mut Recorder,
        })
    }

    /// `init` under upstream's name.
    pub fn init(inner: &'a mut B, recorder: &mut Recorder) -> Result<Recorded<'a, B>, Error> {
        Self::new(inner, recorder)
    }

    /// The wrapped target descriptor (in Rust the wrapper itself).
    pub fn backend(&mut self) -> &mut Self {
        self
    }

    /// The wrapped target.
    pub fn into_inner(self) -> &'a mut B {
        self.inner
    }

}

impl<B: Backend + ?Sized> Backend for Recorded<'_, B> {
    fn first_before_draft(&self) -> bool {
        self.inner.first_before_draft()
    }

    fn defer_lone_draft(&self) -> bool {
        self.inner.defer_lone_draft()
    }

    fn keep_full_lone(&self) -> bool {
        self.inner.keep_full_lone()
    }

    fn penalties(&self) -> bool {
        self.inner.penalties()
    }

    fn chunk_invariant(&self) -> bool {
        self.inner.chunk_invariant()
    }

    fn warm_images(&self) -> bool {
        self.inner.warm_images()
    }

    fn has_embedding(&self) -> bool {
        self.inner.has_embedding()
    }

    fn has_readout_finish(&self) -> bool {
        self.inner.has_readout_finish()
    }

    fn has_score(&self) -> bool {
        self.inner.has_score()
    }

    fn has_decide(&self) -> bool {
        self.inner.has_decide()
    }

    fn reports_fill(&self) -> bool {
        self.inner.reports_fill()
    }

    fn has_fill_step(&self) -> bool {
        self.inner.has_fill_step()
    }

    fn has_features(&self) -> bool {
        self.inner.has_features()
    }

    fn has_cancel_prefill(&self) -> bool {
        self.inner.has_cancel_prefill()
    }

    fn has_prefill_many(&self) -> bool {
        self.inner.has_prefill_many()
    }

    fn has_draft_capacity(&self) -> bool {
        self.inner.has_draft_capacity()
    }

    fn has_proposal_draft(&self) -> bool {
        self.inner.has_proposal_draft()
    }

    fn has_unspeculate(&self) -> bool {
        self.inner.has_unspeculate()
    }

    fn has_probabilities(&self) -> bool {
        self.inner.has_probabilities()
    }

    fn has_tree(&self) -> bool {
        self.inner.has_tree()
    }

    fn has_alternatives(&self) -> bool {
        self.inner.has_alternatives()
    }

    fn has_first_row(&self) -> bool {
        self.inner.has_first_row()
    }

    fn has_first_masked(&self) -> bool {
        self.inner.has_first_masked()
    }

    fn has_held(&self) -> bool {
        self.inner.has_held()
    }

    fn prefill(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        self.inner.prefill(s)?;
        let recorder = self.recorder;
        // Safety: the recorder outlives the wrapper (new's contract).
        unsafe { (*recorder).prompt(self.inner, s) };
        Ok(())
    }

    fn prefill_step(
        &mut self,
        s: *mut Stream<'_>,
        max_rows: u32,
    ) -> Result<Option<bool>, Error> {
        if !self.inner.has_fill_step() {
            return Ok(None);
        }
        let done = self.inner.prefill_step(s, max_rows)?;
        // The port's `prefill_step` answers `Some(true)` while rows remain and
        // `Some(false)` when the pass is done (upstream's `!done`).
        if done == Some(false) {
            let recorder = self.recorder;
            // Safety: as prefill.
            unsafe { (*recorder).prompt(self.inner, s) };
        }
        Ok(done)
    }

    fn cancel_prefill(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        if self.inner.has_cancel_prefill() {
            self.inner.cancel_prefill(s)
        } else {
            Ok(())
        }
    }

    fn prefill_many(&mut self, ss: &[*mut Stream<'_>]) -> Result<bool, Error> {
        if !self.inner.has_prefill_many() {
            return Ok(false);
        }
        if !self.inner.prefill_many(ss)? {
            return Ok(false);
        }
        let recorder = self.recorder;
        for &s in ss {
            // Safety: as prefill.
            unsafe { (*recorder).prompt(self.inner, s) };
        }
        Ok(true)
    }

    fn many_rows(&self) -> u32 {
        self.inner.many_rows()
    }

    fn first(&mut self, s: *mut Stream<'_>, position: u64) -> Result<u64, Error> {
        self.inner.first(s, position)
    }

    fn queue(
        &mut self,
        s: *mut Stream<'_>,
        feed: crate::backend::Feed,
        position: u64,
    ) -> Result<u64, Error> {
        let recorder = self.recorder;
        // Safety: as prefill; untracked touches only the recorder's map.
        unsafe { (*recorder).untracked(s) };
        self.inner.queue(s, feed, position)
    }

    fn read(&mut self, handle: u64) -> Result<u32, Error> {
        self.inner.read(handle)
    }

    fn verify(&mut self, windows: &[Window<'_>], out: &mut [Verified<'_>]) -> Result<(), Error> {
        let recorder = self.recorder;
        // Safety: as prefill.
        unsafe { (*recorder).before(self.inner, windows) };
        self.inner.verify(windows, out)
    }

    fn keep(&mut self, windows: &[Window<'_>], paths: &[&[u32]]) -> Result<(), Error> {
        self.inner.keep(windows, paths)
    }

    fn draft(&mut self, requests: &[crate::backend::DraftRequest<'_, '_>]) -> Result<(), Error> {
        self.inner.draft(requests)
    }

    fn draft_capacity(&mut self, s: *mut Stream<'_>) -> u32 {
        if self.inner.has_draft_capacity() {
            self.inner.draft_capacity(s)
        } else {
            0
        }
    }

    fn proposal_draft(
        &mut self,
        requests: &[crate::backend::DraftRequest<'_, '_>],
    ) -> Result<(), Error> {
        if self.inner.has_proposal_draft() {
            self.inner.proposal_draft(requests)
        } else {
            Err(Error::Backend("the backend has no proposal head".into()))
        }
    }

    fn clear_proposals(&mut self, s: *mut Stream<'_>) {
        self.inner.clear_proposals(s);
    }

    fn proposal_head(&self) -> Option<crate::proposal_head::Service<'static>> {
        self.inner.proposal_head()
    }

    fn unspeculate(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        if self.inner.has_unspeculate() {
            self.inner.unspeculate(s)
        } else {
            Err(Error::Backend("the backend does not unspeculate".into()))
        }
    }

    fn probabilities(&mut self, s: *mut Stream<'_>, out: &mut [f64]) -> Result<bool, Error> {
        if self.inner.has_probabilities() {
            self.inner.probabilities(s, out)
        } else {
            Ok(false)
        }
    }

    fn tree(&mut self, s: *mut Stream<'_>) -> Result<Option<crate::stream::Held>, Error> {
        if self.inner.has_tree() {
            self.inner.tree(s)
        } else {
            Ok(None)
        }
    }

    fn alternatives(
        &mut self,
        s: *mut Stream<'_>,
        out: &mut [crate::backend::Alternative],
    ) -> Result<usize, Error> {
        if self.inner.has_alternatives() {
            self.inner.alternatives(s, out)
        } else {
            Ok(0)
        }
    }

    fn prepare_features(&mut self, taps: &[u32]) -> Result<(), Error> {
        if self.inner.has_prepare_features() || self.inner.has_features() {
            self.inner.prepare_features(taps)
        } else {
            Ok(())
        }
    }

    fn features(
        &mut self,
        s: *mut Stream<'_>,
        taps: &[u32],
        start: u64,
        count: u32,
    ) -> Result<Features, Error> {
        self.inner.features(s, taps, start, count)
    }

    fn first_row(&mut self, s: *mut Stream<'_>) -> Result<tensorfold_engine::LogprobRow, Error> {
        self.inner.first_row(s)
    }

    fn first_masked(
        &mut self,
        s: *mut Stream<'_>,
        position: u64,
        mask: &[u32],
    ) -> Result<u64, Error> {
        self.inner.first_masked(s, position, mask)
    }

    fn score(
        &mut self,
        prompt: &[u32],
        labels: &[u32],
        logits: &mut [f64],
        mass: bool,
    ) -> Result<f64, Error> {
        self.inner.score(prompt, labels, logits, mass)
    }

    fn held_drafts(
        &mut self,
        s: *mut Stream<'_>,
        out: &mut [&mut [u32]],
    ) -> Result<bool, Error> {
        self.inner.held_drafts(s, out)
    }

    fn release(&mut self, s: *mut Stream<'_>) {
        let recorder = self.recorder;
        // Safety: as prefill; finish flushes the stream's rows and closes files.
        unsafe { (*recorder).finish(self.inner, s) };
        self.inner.release(s);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{Config, Cost, Model};
    use crate::engine::Engine;
    use crate::fake::Fake;
    use crate::proposer::{Params, SuffixLookup};
    use crate::stream::Spec;
    use crate::FixedClock;
    use std::sync::atomic::{AtomicU64, Ordering};
    use tensorfold_engine::Sampling;

    static NEXT_DIR: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(tag: &str) -> TempDir {
            let id = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
            let p = std::env::temp_dir().join(format!(
                "tensorfold-lanes-recorder-{}-{}-{}",
                std::process::id(),
                tag,
                id
            ));
            fs::create_dir_all(&p).unwrap();
            TempDir(p)
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    struct Case<'a> {
        prompt: &'a [u32],
        max_new: u32,
        drafts: bool,
        sampling: Option<Sampling>,
        logprobs: Option<u8>,
        restored: u32,
    }
    impl<'a> Case<'a> {
        fn new(prompt: &'a [u32]) -> Case<'a> {
            Case {
                prompt,
                max_new: 40,
                drafts: true,
                sampling: None,
                logprobs: None,
                restored: 0,
            }
        }
    }

    struct Mode {
        mtp: bool,
        pipelined: bool,
        shared: bool,
        chunks: usize,
        batched: bool,
        memory_lanes: Option<usize>,
    }
    impl Default for Mode {
        fn default() -> Mode {
            Mode {
                mtp: true,
                pipelined: false,
                shared: true,
                chunks: 0,
                batched: false,
                memory_lanes: None,
            }
        }
    }

    fn model(mode: &Mode, costs: &[Cost]) -> Config {
        Config::new(
            &Model {
                exact_width: 16,
                gpu_tokens: mode.pipelined,
                mtp: mode.mtp,
                speculate: mode.mtp,
                speculate_early: false,
                drafts: if mode.mtp { 4 } else { 0 },
                window_costs: costs,
                mtp_step_ms: 0.5,
                hidden_rows: true,
                batch_rows: 32,
                max_streams: 8,
                draft_streams: mode.shared,
                ..Model::default()
            },
            16,
            15,
        )
        .unwrap()
    }

    fn cost_table() -> Vec<Cost> {
        (1..=16)
            .map(|w| Cost {
                width: w,
                ms: 5.0 + 0.8 * w as f64,
            })
            .collect()
    }

    struct Files {
        tok: Vec<u8>,
        pos: Vec<u8>,
        kind: Vec<u8>,
        st: Vec<u8>,
        json: String,
        top: Option<Vec<u8>>,
    }

    fn read_files(base: &Path) -> Files {
        let read = |ext: &str| fs::read(format!("{}{}", base.display(), ext)).unwrap();
        Files {
            tok: read(".tok"),
            pos: read(".pos"),
            kind: read(".kind"),
            st: read(".st"),
            json: fs::read_to_string(format!("{}.json", base.display())).unwrap(),
            top: fs::read(format!("{}.top", base.display())).ok(),
        }
    }

    fn field(json: &str, key: &str) -> String {
        let needle = format!("\"{key}\":");
        let at = json.find(&needle).unwrap() + needle.len();
        let rest = &json[at..];
        if let Some(s) = rest.strip_prefix('"') {
            let end = s.find('"').unwrap();
            s[..end].to_string()
        } else if rest.starts_with('[') {
            let end = rest.find(']').unwrap();
            rest[..=end].to_string()
        } else {
            let end = rest.find([',', '}']).unwrap_or(rest.len());
            rest[..end].to_string()
        }
    }

    fn drive<'a>(
        engine: &mut Engine<'a>,
        streams: &mut [Box<Stream<'a>>],
        mode: &Mode,
    ) -> Result<(), Error> {
        if mode.batched {
            let ptrs: Vec<*mut Stream<'a>> =
                streams.iter_mut().map(|s| &mut **s as *mut Stream<'a>).collect();
            let mut errs: Vec<Option<Error>> = vec![None; streams.len()];
            let mut done = vec![false; streams.len()];
            unsafe { engine.add_streams(&ptrs, &mut errs, &mut done) };
            if let Some(e) = errs.into_iter().find_map(|e| e) {
                return Err(e);
            }
        } else {
            for s in streams.iter_mut() {
                if mode.chunks > 0 {
                    let mut first = true;
                    while !unsafe { engine.fill_stream(&mut **s, first, 0) }? {
                        first = false;
                    }
                } else {
                    unsafe { engine.add_stream(&mut **s) }?;
                }
            }
        }
        while engine.active_count() > 0 {
            engine.step()?;
        }
        Ok(())
    }

    fn save_early<'a>(
        cases: &[Case<'a>],
        saved: &mut [*mut Vec<u32>],
        target: &mut Fake,
    ) {
        for (i, c) in cases.iter().enumerate() {
            if c.restored > 0 {
                let mut early = Box::new(Stream::init(Spec::new(
                    "early",
                    &c.prompt[..c.restored as usize],
                    1,
                )));
                target.prefill(&mut *early).unwrap();
                saved[i] = unsafe { target.save_for_test(&mut *early, c.restored).unwrap() };
                target.release(&mut *early);
            }
        }
    }

    fn build_streams<'a>(
        cases: &[Case<'a>],
        saved: &[*mut Vec<u32>],
    ) -> Vec<Box<Stream<'a>>> {
        let mut streams = Vec::with_capacity(cases.len());
        for (i, c) in cases.iter().enumerate() {
            let proposer = SuffixLookup::new(Params {
                min_match: 4,
                ..Params::default()
            })
            .unwrap();
            let s = Stream::init(Spec {
                id: "s",
                prompt: c.prompt,
                max_new: c.max_new,
                eos: &[96],
                sampling: c.sampling,
                drafts: c.drafts,
                proposer: Some(Box::new(proposer)),
                logprobs: c.logprobs,
                reuse: crate::stream::Reuse {
                    saved: saved[i] as *mut core::ffi::c_void,
                    at: c.restored,
                    ..crate::stream::Reuse::default()
                },
                ..Spec::new("s", c.prompt, c.max_new)
            });
            streams.push(Box::new(s));
        }
        streams
    }

    fn run(cases: &[Case<'_>], mode: &Mode, record: bool) -> Vec<Vec<u32>> {
        let tmp = TempDir::new("run");
        let costs = cost_table();
        let cfg = model(mode, &costs);
        let mut target = Fake::new();
        target.prefill_chunks = mode.chunks;
        target.memory_lanes = mode.memory_lanes;
        if mode.batched {
            target.batched();
        } else if mode.chunks > 0 {
            target.stepped();
        }
        let mut saved = vec![std::ptr::null_mut(); cases.len()];
        save_early(cases, &mut saved, &mut target);
        let mut recorder = Recorder::init(&tmp.0, &[30, 31]).unwrap();
        recorder.floor = 0;
        let (out, passes) = if record {
            let mut recorded = Recorded::new(&mut target, &mut recorder).unwrap();
            let mut clock = FixedClock::default();
            let mut engine = Engine::init(&cfg, &mut recorded, &mut clock);
            let mut streams = build_streams(cases, &saved);
            drive(&mut engine, &mut streams, mode).unwrap();
            let out = streams.iter().map(|s| s.emitted().to_vec()).collect::<Vec<_>>();
            drop(engine);
            check(&recorder.space, cases, &streams, mode);
            drop(streams);
            (out, recorded.inner.many_passes)
        } else {
            let mut clock = FixedClock::default();
            let mut engine = Engine::init(&cfg, &mut target, &mut clock);
            let mut streams = build_streams(cases, &saved);
            drive(&mut engine, &mut streams, mode).unwrap();
            let out = streams.iter().map(|s| s.emitted().to_vec()).collect::<Vec<_>>();
            drop(engine);
            drop(streams);
            (out, target.many_passes)
        };
        if mode.batched {
            assert_eq!(
                passes,
                if mode.memory_lanes.is_none() { 1 } else { 0 }
            );
        }
        for k in saved {
            if !k.is_null() {
                unsafe { target.drop_saved(k) };
            }
        }
        out
    }

    fn check(space: &Path, cases: &[Case<'_>], streams: &[Box<Stream<'_>>], mode: &Mode) {
        for (n, (c, s)) in cases.iter().zip(streams.iter()).enumerate() {
            let f = read_files(&space.join(n.to_string()));
            let json = &f.json;
            assert_eq!(field(json, "first_row"), c.restored.to_string());
            assert_eq!(field(json, "taps"), "[30,31]");
            assert_eq!(field(json, "dtype"), "u32");
            let end = if mode.pipelined && !(mode.mtp && c.drafts) && c.logprobs.is_none() {
                s.prompt_len
            } else {
                s.cache_len as usize
            };
            if end != s.cache_len as usize {
                assert_eq!(field(json, "gap"), "a one-token round");
            } else {
                assert_eq!(field(json, "gap"), "null");
            }
            assert_eq!(field(json, "rows"), (end - c.restored as usize).to_string());
            let want: Vec<u8> = s.context[c.restored as usize..end]
                .iter()
                .flat_map(|t| t.to_ne_bytes())
                .collect();
            assert_eq!(f.tok, want);
            assert_eq!(f.tok, f.st);
            for (i, chunk) in f.pos.chunks_exact(4).enumerate() {
                let row = c.restored as usize + i;
                assert_eq!(
                    u32::from_ne_bytes(chunk.try_into().unwrap()) as usize,
                    row
                );
                assert_eq!(f.kind[i], u8::from(row >= s.prompt_len));
            }
            if let Some(k) = c.logprobs {
                assert_eq!(field(json, "top_k"), k.to_string());
                let top = f.top.expect("the .top file");
                let k = usize::from(k);
                assert_eq!(top.len(), s.rows.len() * k * 8);
                for (i, row) in s.rows.iter().enumerate() {
                    let at = i * k * 8;
                    for j in 0..usize::from(row.count).min(k) {
                        assert_eq!(
                            &top[at + j * 4..at + j * 4 + 4],
                            &row.ids[j].to_ne_bytes()
                        );
                    }
                }
            } else {
                assert!(f.top.is_none());
            }
        }
    }

    fn expect_same(cases: &[Case<'_>], mode: &Mode) {
        let plain = run(cases, mode, false);
        let recorded = run(cases, mode, true);
        assert_eq!(plain, recorded);
    }

    const P1: [u32; 11] = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5];
    const P2: [u32; 13] = [2, 7, 1, 8, 2, 8, 1, 8, 2, 8, 4, 5, 9];
    const LONG: [u32; 20] = [
        3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3, 2, 3, 8, 4,
    ];

    /// Mirrors `recorder_test.zig:128` test "recorded replies equal unrecorded ones,
    /// and a stream's files hold its rows: drafted, plain, greedy and sampled".
    #[test]
    fn recorded_replies_equal_unrecorded_ones_and_a_streams_files_hold_its_rows() {
        let sampled = Sampling {
            seed: 5,
            temperature: 0.7,
            top_k: 0,
            top_p: 0.95,
            min_p: 0.0,
        };
        for s in [None, Some(sampled)] {
            expect_same(
                &[Case {
                    sampling: s,
                    ..Case::new(&P1)
                }],
                &Mode::default(),
            );
            expect_same(
                &[Case {
                    sampling: s,
                    drafts: false,
                    ..Case::new(&P1)
                }],
                &Mode::default(),
            );
            expect_same(
                &[Case {
                    sampling: s,
                    ..Case::new(&P1)
                }],
                &Mode {
                    mtp: false,
                    ..Mode::default()
                },
            );
        }
    }

    /// Mirrors `recorder_test.zig:137` test "shared rounds: each stream's files hold
    /// its own rows, batched or not".
    #[test]
    fn shared_rounds_hold_each_streams_own_rows() {
        let sampled = Sampling {
            seed: 5,
            temperature: 0.7,
            top_k: 0,
            top_p: 0.95,
            min_p: 0.0,
        };
        for shared in [true, false] {
            expect_same(
                &[
                    Case::new(&P1),
                    Case {
                        sampling: Some(sampled),
                        ..Case::new(&P2)
                    },
                    Case {
                        drafts: false,
                        ..Case::new(&LONG)
                    },
                ],
                &Mode {
                    shared,
                    ..Mode::default()
                },
            );
        }
    }

    /// Mirrors `recorder_test.zig:178` test "batched prompts record each stream's
    /// own rows, also after a refused batch falls back to solo".
    #[test]
    fn batched_prompts_record_each_streams_own_rows_also_after_a_refused_batch_falls_back_to_solo() {
        let sampled = Sampling {
            seed: 5,
            temperature: 0.7,
            top_k: 0,
            top_p: 0.95,
            min_p: 0.0,
        };
        let cases = [
            Case::new(&P1),
            Case {
                sampling: Some(sampled),
                ..Case::new(&P2)
            },
            Case {
                drafts: false,
                ..Case::new(&LONG)
            },
        ];
        expect_same(
            &cases,
            &Mode {
                batched: true,
                ..Mode::default()
            },
        );
        let short = [
            Case {
                max_new: 1,
                ..Case::new(&P1)
            },
            Case {
                max_new: 1,
                ..Case::new(&P2)
            },
        ];
        expect_same(
            &short,
            &Mode {
                batched: true,
                memory_lanes: Some(1),
                ..Mode::default()
            },
        );
    }

    /// Mirrors `recorder_test.zig:146` test "a restored prompt's files start at the
    /// first row the pass computed".
    #[test]
    fn a_restored_prompts_files_start_at_the_first_computed_row() {
        expect_same(
            &[Case {
                restored: 12,
                ..Case::new(&LONG)
            }],
            &Mode::default(),
        );
        expect_same(
            &[
                Case {
                    restored: 7,
                    drafts: false,
                    ..Case::new(&LONG)
                },
                Case::new(&P2),
            ],
            &Mode::default(),
        );
    }

    /// Mirrors `recorder_test.zig:152` test "logprob rows land beside the rows, one a
    /// reply token".
    #[test]
    fn logprob_rows_land_beside_the_rows_one_a_reply_token() {
        let sampled = Sampling {
            seed: 5,
            temperature: 0.7,
            top_k: 0,
            top_p: 0.95,
            min_p: 0.0,
        };
        expect_same(
            &[
                Case {
                    logprobs: Some(5),
                    ..Case::new(&P1)
                },
                Case {
                    logprobs: Some(3),
                    sampling: Some(sampled),
                    ..Case::new(&P2)
                },
            ],
            &Mode::default(),
        );
    }

    /// Mirrors `recorder_test.zig:158` test "one-token rounds end a stream's rows
    /// after its prompt, and say so".
    #[test]
    fn one_token_rounds_end_a_streams_rows_after_its_prompt() {
        expect_same(
            &[
                Case {
                    drafts: false,
                    ..Case::new(&P1)
                },
                Case {
                    drafts: false,
                    ..Case::new(&P2)
                },
            ],
            &Mode {
                pipelined: true,
                ..Mode::default()
            },
        );
    }

    /// Mirrors `recorder_test.zig:163` test "a prompt filled a chunk a call is
    /// recorded when its last chunk completes: one chunk and several".
    #[test]
    fn a_chunked_prompt_is_recorded_when_its_last_chunk_completes() {
        for chunks in [1usize, 3] {
            expect_same(
                &[
                    Case::new(&P1),
                    Case {
                        drafts: false,
                        ..Case::new(&LONG)
                    },
                ],
                &Mode {
                    chunks,
                    ..Mode::default()
                },
            );
            expect_same(
                &[Case {
                    restored: 7,
                    ..Case::new(&LONG)
                }],
                &Mode {
                    chunks,
                    ..Mode::default()
                },
            );
        }
    }

    /// Mirrors `recorder_test.zig:173` test "each recorder makes its own new folder:
    /// two in one folder, and a link where one would go, never followed".
    #[cfg(unix)]
    #[test]
    fn each_recorder_makes_its_own_new_folder_never_following_a_link() {
        let tmp = TempDir::new("folders");
        let away = TempDir::new("away");
        let first = format!("{}-0", std::process::id());
        std::os::unix::fs::symlink(&away.0, tmp.0.join(&first)).unwrap();
        let mut one = Recorder::init(&tmp.0, &[1]).unwrap();
        let mut two = Recorder::init(&tmp.0, &[1]).unwrap();
        assert_ne!(one.name, first);
        assert_ne!(two.name, first);
        assert_ne!(one.name, two.name);
        let f = one.create_new(&one.space.join("0.tok")).unwrap();
        drop(f);
        assert!(one.create_new(&one.space.join("0.tok")).is_err());
        assert!(two.space.is_dir());
        assert!(fs::symlink_metadata(two.space.join("0.tok")).is_err());
        assert_eq!(fs::read_dir(&away.0).unwrap().count(), 0);
        one.deinit();
        two.deinit();
    }

    /// Mirrors `recorder_test.zig:209` test "a recorder that finds every name taken
    /// gives up once, owning its name".
    #[test]
    fn a_recorder_that_finds_every_name_taken_gives_up_once() {
        let tmp = TempDir::new("tries");
        for k in 0..3 {
            fs::create_dir(tmp.0.join(format!("{}-{k}", std::process::id()))).unwrap();
        }
        let err = Recorder::init_tries(&tmp.0, &[1], 3).err().expect("taken");
        assert_eq!(err.kind(), io::ErrorKind::AlreadyExists);
        let r = Recorder::init_tries(&tmp.0, &[1], 4).unwrap();
        assert_eq!(r.name, format!("{}-3", std::process::id()));
    }

    /// Mirrors `recorder_test.zig:224` test "a stream's files are only ever new ones:
    /// links planted in the recorder's folder are not written through".
    #[cfg(unix)]
    #[test]
    fn links_planted_in_the_recorders_folder_are_not_written_through() {
        let tmp = TempDir::new("planted");
        let away = TempDir::new("away");
        for name in ["0.tok", "0.st", "0.json"] {
            let costs = cost_table();
            let cfg = model(&Mode::default(), &costs);
            let mut target = Fake::new();
            let mut recorder = Recorder::init(&tmp.0, &[30, 31]).unwrap();
            recorder.floor = 0;
            std::os::unix::fs::symlink(away.0.join("x"), recorder.space.join(name)).unwrap();
            let mut clock = FixedClock::default();
            let mut recorded = Recorded::new(&mut target, &mut recorder).unwrap();
            let mut engine = Engine::init(&cfg, &mut recorded, &mut clock);
            let mut streams = build_streams(&[Case::new(&P1)], &[std::ptr::null_mut()]);
            drive(&mut engine, &mut streams, &Mode::default()).unwrap();
            drop(streams);
            drop(engine);
            let _ = recorded;
            assert_eq!(fs::read_dir(&away.0).unwrap().count(), 0);
            let _ = fs::remove_dir_all(&tmp.0);
            fs::create_dir_all(&tmp.0).unwrap();
        }
    }

    /// Mirrors `recorder_test.zig:244` test "a target that gives no rows cannot be
    /// recorded".
    #[test]
    fn a_target_that_gives_no_rows_cannot_be_recorded() {
        let tmp = TempDir::new("norows");
        let mut target = Fake::new();
        target.features_supported = false;
        let mut recorder = Recorder::init(&tmp.0, &[1]).unwrap();
        let err = Recorded::new(&mut target, &mut recorder).err().unwrap();
        assert_eq!(err, Error::NoFeatures);
    }

    /// Mirrors `recorder_test.zig:257` test "recorded backend preserves
    /// first-before-draft, penalties, chunk invariance and lone keep".
    #[test]
    fn recorded_backend_preserves_the_targets_flags() {
        let tmp = TempDir::new("flags");
        for enabled in [false, true] {
            let mut target = Fake::new();
            target.first_before_draft = enabled;
            target.penalties = enabled;
            target.chunk_invariant = enabled;
            target.keep_full_lone = enabled;
            let mut recorder = Recorder::init(&tmp.0, &[1]).unwrap();
            let recorded = Recorded::new(&mut target, &mut recorder).unwrap();
            assert_eq!(recorded.first_before_draft(), enabled);
            assert_eq!(recorded.penalties(), enabled);
            assert_eq!(recorded.chunk_invariant(), enabled);
            assert_eq!(recorded.keep_full_lone(), enabled);
        }
    }

    /// Mirrors `recorder_test.zig:278` test "recorded backend forwards optional
    /// prefill cancellation and its failure once".
    #[test]
    fn recorded_backend_forwards_optional_prefill_cancellation_once() {
        let tmp = TempDir::new("cancel");
        let mut target = Fake::new();
        target.stepped();
        target.cancel_prefill_hook = Some(Box::new(|_: *mut Stream<'_>| {
            Err(Error::Backend("SnapshotPeerFailed".into()))
        }));
        let mut recorder = Recorder::init(&tmp.0, &[1]).unwrap();
        let mut recorded = Recorded::new(&mut target, &mut recorder).unwrap();
        let mut s = Stream::init(Spec::new("s", &[1], 4));
        assert!(recorded.has_cancel_prefill());
        let err = recorded.cancel_prefill(&mut s).unwrap_err();
        assert_eq!(err, Error::Backend("SnapshotPeerFailed".into()));
        let _ = recorded;
        assert_eq!(target.prefill_count, 0);
        let mut plain = Fake::new();
        let mut rec2 = Recorder::init(&tmp.0, &[1]).unwrap();
        let recorded2 = Recorded::new(&mut plain, &mut rec2).unwrap();
        assert!(!recorded2.has_cancel_prefill());
    }

    /// Mirrors `recorder_test.zig:303` test "recorder: draft capacity keeps the inner
    /// context and optional capability".
    #[test]
    fn recorder_draft_capacity_keeps_the_inner_capability() {
        let tmp = TempDir::new("cap");
        for enabled in [false, true] {
            let mut target = Fake::new();
            target.probe_prompt = 15;
            target.draft_capacity_hook = if enabled {
                Some(Box::new(|_: *mut Stream<'_>| 15))
            } else {
                None
            };
            let mut stream = Stream::init(Spec::new("s", &[1], 4));
            let mut recorder = Recorder::init(&tmp.0, &[1]).unwrap();
            let mut recorded = Recorded::new(&mut target, &mut recorder).unwrap();
            assert_eq!(recorded.has_draft_capacity(), enabled);
            if enabled {
                assert_eq!(recorded.draft_capacity(&mut stream), 15);
            }
        }
    }
}
