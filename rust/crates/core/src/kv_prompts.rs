//! TF_KV_SHARE: what a family on the core pool calls of one prompt store over
//! its pages.
//!
//! Port of `zig/src/core/kv_prompts.zig` (295 lines): the store contract, its
//! resume and keep helpers, the held-page blobs and the sharing switches.

use crate::kv_pool;
use crate::profile::{self, Switch};
use crate::session_store::Store;
use crate::prompt_radix::{Identity, Query};
use crate::why::Why;

/// Where a pass resumes and the marks it keeps states at.
///
/// Upstream: `kv_prompts.zig:8  pub const Plan`.
#[derive(Clone, Debug, Default)]
pub struct Plan {
    pub from: u32,
    pub marks: Vec<u32>,
    pub why: Why,
}

/// An image's exact identity, as the store compares it beside the key.
///
/// Upstream: `kv_prompts.zig:11  pub const Image` (core's `cache_images`
/// identity, now in the radix contract).
pub type Image = Identity;

/// A prompt store's refusal: the radix store's own, or a page table's write.
///
/// Upstream: the vtable's `anyerror`.
#[derive(Debug)]
pub enum Error {
    /// The radix store refused.
    Radix(crate::prompt_radix::RadixError),
    /// The page table's write refused.
    Table(Box<dyn std::error::Error>),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Radix(e) => write!(f, "{e}"),
            Error::Table(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for Error {}

/// The store as a family sees it: a prompt pass begins, keeps at its marks,
/// and reports once its prompt is in.
///
/// Upstream: `kv_prompts.zig:38  pub const Prompts` (its ctx and vtable are
/// the port's trait).
pub trait Prompts {
    /// The deepest state `prompt` resumes: its pages into `adopt` (held once
    /// more), the rest restored into `owner`.
    ///
    /// Upstream: `kv_prompts.zig:44  begin`.
    fn begin(
        &mut self,
        q: &Query<'_>,
        history_len: u32,
        shared: &[u32],
        owner: *mut core::ffi::c_void,
        adopt: &mut Vec<u32>,
    ) -> Result<Plan, Error>;

    /// At `at` the store takes the pages of `mine` it lacks and the state;
    /// `path`'s first n replace the stream's.
    ///
    /// Upstream: `kv_prompts.zig:46  keep`.
    fn keep(
        &mut self,
        q: &Query<'_>,
        at: u32,
        owner: *mut core::ffi::c_void,
        mine: &[u32],
        path: &mut [u32],
    ) -> usize;

    /// One log line after a prompt pass: where it resumed and how many states
    /// it kept.
    ///
    /// Upstream: `kv_prompts.zig:48  report`.
    fn report(&mut self, prompt: usize, from: u32, kept: u64);

    /// The marks a plan allocated go back.
    ///
    /// Upstream: `kv_prompts.zig:49  free`.
    fn free(&mut self, marks: &[u32]);
}

/// `begin`, its marks kept for a lane to own.
///
/// Upstream: `kv_prompts.zig:69  pub fn plan` (the allocator argument is the
/// port's owned `Vec`, which cannot fail).
pub fn plan(
    p: &mut dyn Prompts,
    q: &Query<'_>,
    history_len: u32,
    shared: &[u32],
    owner: *mut core::ffi::c_void,
    adopt: &mut Vec<u32>,
) -> Result<Plan, Error> {
    let mut got = p.begin(q, history_len, shared, owner, adopt)?;
    // the lane owns its marks; the store's allocation goes back
    let marks = got.marks.clone();
    p.free(&got.marks);
    got.marks = marks;
    Ok(got)
}

/// At mark `at` the store takes the stream's pages and state; pages it held
/// replace `l`'s, the whole table written.
///
/// Upstream: `kv_prompts.zig:80  pub fn keepPages`.
#[expect(clippy::too_many_arguments, reason = "mirrors upstream's inputs")]
pub fn keep_pages(
    p: &mut dyn Prompts,
    pool: &mut kv_pool::Pool,
    l: &mut kv_pool::Lease,
    q: &Query<'_>,
    at: usize,
    owner: *mut core::ffi::c_void,
    page_tokens: usize,
    table: &mut dyn kv_pool::Table,
) -> Result<bool, Error> {
    let n = at / page_tokens;
    let mut path = vec![0u32; n];
    let mut mine = l.ids.clone();
    let shared = p.keep(q, at as u32, owner, &mine[..n], &mut path);
    if mine[..shared] == path[..shared] {
        return Ok(shared == n);
    }
    mine[..shared].copy_from_slice(&path[..shared]); // the same tokens' rows: a resume from any row is exact
    table.write(&mine, 0).map_err(Error::Table)?;
    for (i, id) in path[..shared].iter().enumerate() {
        pool.share(l, i, *id);
    }
    Ok(shared == n)
}

/// The paged session store as a family's [`Prompts`] (TF_KV_SHARE): its begin,
/// keep and report; the plan's marks are the lane's own, so free does nothing.
///
/// Upstream: `cuda_prompt_pages.zig:37  pub const Adapter` (the store half;
/// the family's attach and the pool's reclaim join with the family).
pub struct StorePrompts<'a>(pub Store<'a>);

impl Prompts for StorePrompts<'_> {
    fn begin(
        &mut self,
        q: &Query<'_>,
        history_len: u32,
        shared: &[u32],
        owner: *mut core::ffi::c_void,
        adopt: &mut Vec<u32>,
    ) -> Result<Plan, Error> {
        let p = self.0.begin(q, history_len, shared, owner, adopt).map_err(Error::Radix)?;
        Ok(Plan { from: p.from, marks: p.marks, why: p.why })
    }

    fn keep(
        &mut self,
        q: &Query<'_>,
        at: u32,
        owner: *mut core::ffi::c_void,
        mine: &[u32],
        path: &mut [u32],
    ) -> usize {
        self.0.keep(q, at, owner, mine, path).shared
    }

    fn report(&mut self, prompt: usize, from: u32, kept: u64) {
        self.0.report(prompt, from, kept);
    }

    fn free(&mut self, _marks: &[u32]) {}
}

/// Why a blob's pages were not free.
///
/// Upstream: `error.NoCachePages`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NoCachePages;

impl std::fmt::Display for NoCachePages {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("NoCachePages")
    }
}

impl std::error::Error for NoCachePages {}

/// `n` free pool pages the store holds for a state's copied rows.
///
/// Upstream: `kv_prompts.zig:96  pub fn holdBlob`.
pub fn hold_blob(pool: &mut kv_pool::Pool, n: usize) -> Result<Vec<u32>, NoCachePages> {
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut ids = vec![0u32; n];
    if !pool.hold(&mut ids) {
        return Err(NoCachePages);
    }
    Ok(ids)
}

/// A state's held pages back to the pool; queued copies out of them must be
/// done.
///
/// Upstream: `kv_prompts.zig:107  pub fn dropBlob`.
pub fn drop_blob(pool: &mut kv_pool::Pool, blob: &mut Vec<u32>) {
    for id in blob.iter() {
        pool.release(*id);
    }
    blob.clear();
}

/// The idle server's line: nothing promised, and every page free unless a
/// store holds some.
///
/// Upstream: `kv_prompts.zig:114  pub fn idleLine`.
pub fn idle_line(pool: &kv_pool::Pool, store: bool) {
    if cfg!(test) {
        return;
    }
    let c = pool.census();
    let ok = pool.idle() && (store || c.free == c.total);
    eprintln!(
        "kv pool idle{}: promised {}, free {} + store {} == total {}",
        if ok { "" } else { " (UNEVEN)" },
        c.promised,
        c.free,
        c.kept,
        c.total
    );
}

/// A kept state's copied rows in store-held pages: byte o in chunk c = o /
/// chunk, region c % regions, page c / regions.
///
/// Upstream: `kv_prompts.zig:122  pub const Blob`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Blob<'a> {
    pub ids: &'a [u32],
    /// The bytes one page holds in one region (a layer's K or V).
    pub chunk: u64,
    pub regions: usize,
}

/// Why a blob walk stopped: its pages ran out, or the caller refused.
#[derive(Debug)]
pub enum EachError<E> {
    /// A piece past the blob's pages.
    PastBlob,
    /// The caller's own refusal.
    Callback(E),
}

impl Blob<'_> {
    /// Pages that hold `bytes` this way.
    ///
    /// Upstream: `kv_prompts.zig:128  pub fn pagesFor`.
    pub fn pages_for(bytes: u64, chunk: u64, regions: usize) -> usize {
        let page = chunk * regions as u64;
        bytes.div_ceil(page) as usize
    }

    /// Bytes [off, off + len) as pieces inside one chunk, the caller told
    /// (region, page id, in-chunk offset, from `off`, len).
    ///
    /// Upstream: `kv_prompts.zig:134  pub fn each`.
    pub fn each<E>(
        &self,
        off: u64,
        len: u64,
        mut f: impl FnMut(usize, u32, u64, u64, u64) -> Result<(), E>,
    ) -> Result<(), EachError<E>> {
        let mut o = off;
        while o < off + len {
            let c = o / self.chunk;
            let within = o % self.chunk;
            let n = (off + len - o).min(self.chunk - within);
            let k = (c / self.regions as u64) as usize;
            let Some(id) = self.ids.get(k) else {
                return Err(EachError::PastBlob);
            };
            f((c % self.regions as u64) as usize, *id, within, o - off, n).map_err(EachError::Callback)?;
            o += n;
        }
        Ok(())
    }
}

/// Why TF_KV_SHARE's text was not a count.
///
/// Upstream: `error.BadKvShare`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BadKvShare;

impl std::fmt::Display for BadKvShare {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadKvShare")
    }
}

impl std::error::Error for BadKvShare {}

/// TF_KV_SHARE=n: keep prompts as pool pages and at most n states past them
/// (0, empty or unset: copies, as before).
///
/// Upstream: `kv_prompts.zig:149  pub fn sharing`.
pub fn sharing() -> Result<usize, BadKvShare> {
    let v = profile::given(Switch::TfKvShare);
    parse_share(v.as_deref())
}

/// The text's count: unset or blank is 0, a count is itself, anything else
/// refuses.
fn parse_share(v: Option<&str>) -> Result<usize, BadKvShare> {
    let Some(v) = v else { return Ok(0) };
    if v.trim().is_empty() {
        return Ok(0);
    }
    v.parse::<usize>().map_err(|_| BadKvShare)
}

/// The store's kept rows: each a chunk seam and a page edge, so a resume's
/// seams are a cold pass's (Bolt: 256).
///
/// Upstream: `kv_prompts.zig:155  pub fn shareGrid`.
pub fn share_grid(chunk: u32, page: u32) -> u32 {
    chunk / gcd(chunk, page) * page
}

fn gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// Why TF_KV_SHARE refuses a learn option: both write the host prompt cache,
/// which keeps no pool pages; None: neither was asked.
///
/// Upstream: `kv_prompts.zig:160  pub fn learnRefusal`.
pub fn learn_refusal(learn: bool, conversations: bool) -> Option<&'static str> {
    if conversations {
        return Some(
            "--learn-conversations writes the host prompt cache's states, and TF_KV_SHARE keeps prompts as pool pages instead: serve with one of the two",
        );
    }
    if learn {
        return Some(
            "--learn keeps learned prompt states on the host prompt cache, and TF_KV_SHARE keeps prompts as pool pages instead: serve with one of the two",
        );
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv_pool::{Lease, Pool, Table};

    /// A store that hands out fixed pages and marks.
    struct Stub {
        held: [u32; 2],
        freed: usize,
    }

    impl Prompts for Stub {
        fn begin(
            &mut self,
            _q: &Query<'_>,
            _history_len: u32,
            _shared: &[u32],
            _owner: *mut core::ffi::c_void,
            _adopt: &mut Vec<u32>,
        ) -> Result<Plan, Error> {
            Ok(Plan { from: 256, marks: vec![512], why: Why::default() })
        }
        fn keep(
            &mut self,
            _q: &Query<'_>,
            _at: u32,
            _owner: *mut core::ffi::c_void,
            mine: &[u32],
            path: &mut [u32],
        ) -> usize {
            path[..mine.len()].copy_from_slice(&self.held[..mine.len()]);
            mine.len()
        }
        fn report(&mut self, _prompt: usize, _from: u32, _kept: u64) {}
        fn free(&mut self, _marks: &[u32]) {
            self.freed += 1;
        }
    }

    /// The table records the last write.
    #[derive(Default)]
    struct Written {
        ids: Vec<u32>,
        from: usize,
    }

    impl Table for Written {
        fn write(&mut self, ids: &[u32], from: usize) -> Result<(), Box<dyn std::error::Error>> {
            self.from = from;
            self.ids = ids.to_vec();
            Ok(())
        }
    }

    /// Mirrors `kv_prompts.zig:242`: keeping swaps the store's pages in and
    /// writes the whole table -- a table of the prefix alone hides the rest.
    #[test]
    fn keeping_swaps_the_stores_pages_in_and_writes_the_whole_table() {
        let mut pool = Pool::init(8, 1);
        let mut held = [0u32; 2];
        assert!(pool.hold(&mut held));
        let mut l = Lease::default();
        pool.promise(&mut l, 4).unwrap();
        pool.cover(&mut l, 4, None).unwrap();
        let rest = [l.ids[2], l.ids[3]];
        let mut stub = Stub { held, freed: 0 };
        let mut w = Written::default();
        let q = Query::of(&[1, 2, 3]);
        let whole = keep_pages(&mut stub, &mut pool, &mut l, &q, 512, std::ptr::null_mut(), 256, &mut w).unwrap();
        assert!(whole);
        assert_eq!(w.from, 0);
        assert_eq!(w.ids, [held[0], held[1], rest[0], rest[1]]);
        assert_eq!(w.ids, l.ids);
        assert_eq!(pool.holders(held[0]), 2);
        for id in held {
            pool.release(id);
        }
    }

    /// Mirrors `kv_prompts.zig:266`: a plan's marks are the lane's own; a
    /// blob's pages come from the pool and go back.
    #[test]
    fn a_plans_marks_are_the_lanes_own_a_blobs_pages_come_and_go() {
        let mut pool = Pool::init(4, 1);
        let mut stub = Stub { held: [0, 0], freed: 0 };
        let mut adopt = Vec::new();
        let got = plan(&mut stub, &Query::of(&[1]), 1, &[], std::ptr::null_mut(), &mut adopt).unwrap();
        assert_eq!(got.from, 256);
        assert_eq!(got.marks, [512]);
        assert_eq!(stub.freed, 1); // the caller owns the marks; free is for a store's own
        let mut blob = hold_blob(&mut pool, 3).unwrap();
        assert_eq!(pool.available(), 1);
        assert_eq!(hold_blob(&mut pool, 2), Err(NoCachePages));
        drop_blob(&mut pool, &mut blob);
        assert_eq!(pool.available(), 4);
        assert!(blob.is_empty());
        assert!(hold_blob(&mut pool, 0).unwrap().is_empty());
    }

    /// Mirrors `kv_prompts.zig:287`: a blob's bytes walk its regions a chunk
    /// at a time, then its next page; a run past the pages refuses.
    #[test]
    fn a_blobs_bytes_walk_its_regions_then_its_next_page() {
        let b: Blob<'_> = Blob { ids: &[7, 3], chunk: 10, regions: 2 };
        assert_eq!(Blob::pages_for(21, 10, 2), 2);
        let mut got: Vec<[u64; 5]> = Vec::new();
        b.each(5, 30, |region, id, within, from, n| {
            got.push([region as u64, u64::from(id), within, from, n]);
            Ok::<(), ()>(())
        })
        .unwrap();
        assert_eq!(
            got,
            [
                [0, 7, 5, 0, 5],
                [1, 7, 0, 5, 10],
                [0, 3, 0, 15, 10],
                [1, 3, 0, 25, 5]
            ]
        );
        assert!(matches!(
            b.each(39, 2, |_, _, _, _, _| Ok::<(), ()>(())),
            Err(EachError::PastBlob)
        ));
    }

    /// Mirrors `kv_prompts.zig:169`: unset, empty or whitespace-only text
    /// keeps copies, a count keeps its meaning, other text is refused.
    #[test]
    fn tf_kv_share_text_parses_or_refuses() {
        for v in [None, Some(""), Some(" "), Some("\t"), Some(" \t\r\n")] {
            assert_eq!(parse_share(v), Ok(0));
        }
        for (v, n) in [("0", 0), ("16", 16), ("007", 7)] {
            assert_eq!(parse_share(Some(v)), Ok(n));
        }
        for v in ["on", " 16", "16 ", "-1"] {
            assert_eq!(parse_share(Some(v)), Err(BadKvShare));
        }
    }

    /// Mirrors `kv_prompts.zig:196`: --learn and --learn-conversations are
    /// refused by name, and serving without either is not.
    #[test]
    fn learn_flags_are_refused_by_name() {
        assert!(learn_refusal(true, false).unwrap().starts_with("--learn keeps learned prompt states"));
        assert!(learn_refusal(true, true).unwrap().starts_with("--learn-conversations writes"));
        assert!(learn_refusal(false, true).unwrap().starts_with("--learn-conversations writes"));
        assert!(learn_refusal(true, false).unwrap().ends_with("serve with one of the two"));
        assert_eq!(learn_refusal(false, false), None);
    }

    /// The grid is the chunk's seam and a page edge together.
    #[test]
    fn the_share_grid_is_the_chunk_seam_on_a_page_edge() {
        assert_eq!(share_grid(16, 256), 256);
        assert_eq!(share_grid(256, 256), 256);
        assert_eq!(share_grid(32, 256), 256);
        assert_eq!(share_grid(6, 4), 12);
    }
}
