//! TF_KV_SHARE on Metal: a prompt pass resumes on the store's kept pages
//! and keeps its own pages at the store's marks.
//!
//! Port of the host half of `zig/src/families/nemotron/prompt_pages.zig`
//! (97 lines): the store query, `Pass::{begin, held, keep_in_store, end}`
//! and its page-hold bookkeeping. Upstream's `b: anytype` backend is the
//! safe [`Host`] trait here (attached prompt store, pending clear and pool
//! page release). The Metal-cache halves `resume_`, `mark` and `keep`
//! (paged `state.Cache`/`kvp.Pages` lease adopt/share, `snapshot.restore`
//! and `b.drain()`) stay unported device gaps.

use tensorfold_core::kv_prompts::{Error, Prompts};
use tensorfold_core::prompt_radix::Query;
use tensorfold_lanes::stream::Stream;

/// What `Pass` reads of a backend: its attached prompt store, its pending
/// resume mark and the pool an adopted page goes back to.
///
/// Upstream: the fields `prompts`, `pending` and `kv_pages` of `b: anytype`.
pub trait Host {
    /// The attached prompt store (none: TF_KV_SHARE off); upstream
    /// `b.prompts`.
    fn prompts(&mut self) -> Option<&mut dyn Prompts>;

    /// Clear the pending resume state before a pass begins; upstream
    /// `b.pending = null`.
    fn clear_pending(&mut self);

    /// One adopted page back to the pool; upstream
    /// `b.kv_pages.?.pool.release(id)`.
    fn release_page(&mut self, id: u32);
}

/// The store's question for `s`: its prompt, and its own chunk starts, so
/// marks and resumes are its cold pass's seams.
///
/// Upstream: `prompt_pages.zig:11  fn query`.
fn query<'s, 'a>(s: &'s Stream<'a>) -> Query<'s> {
    let mut q = Query::of(s.prompt());
    q.starts = s.chunks;
    q
}

/// The owner pointer upstream passes as `@ptrCast(s)`.
fn owner(s: &Stream<'_>) -> *mut core::ffi::c_void {
    (s as *const Stream<'_> as *mut Stream<'_>).cast()
}

/// One prompt pass's plan from the store: the pages it adopts, where they
/// end, and the marks it keeps at.
///
/// Upstream: `prompt_pages.zig:18  pub const Pass`.
#[derive(Debug, Default)]
pub struct Pass {
    pub on: bool,
    /// Held once more for the stream until its lane adopts them.
    pub adopt: Vec<u32>,
    pub from: u32,
    /// The store's allocation, freed by `end`.
    pub marks: Vec<u32>,
    pub kept: u64,
}

impl Pass {
    /// The store's deepest kept state of `s`'s prompt (none without
    /// TF_KV_SHARE): its pages held, its state pending.
    ///
    /// Upstream: `prompt_pages.zig:26  begin`.
    ///
    /// # Errors
    /// The prompt store's refusal.
    pub fn begin(host: &mut impl Host, s: &mut Stream<'_>) -> Result<Pass, Error> {
        // taught states are not an untaught stream's own; a folded-memory
        // prompt's placeholders key no state of its own
        if s.untaught || s.memory_active {
            return Ok(Pass::default());
        }
        if host.prompts().is_none() {
            return Ok(Pass::default());
        }
        host.clear_pending();
        let mut p = Pass {
            on: true,
            ..Pass::default()
        };
        let got = {
            let pr = host.prompts().expect("the prompt store is attached");
            let q = query(s);
            pr.begin(&q, s.history_len, s.shared_prefixes, owner(s), &mut p.adopt)?
        };
        s.cache_why = Some(got.why);
        p.from = got.from;
        p.marks = got.marks;
        Ok(p)
    }

    /// Pages the lane holds from the store: its promise is that many fewer.
    ///
    /// Upstream: `prompt_pages.zig:41  held`.
    #[must_use]
    pub fn held(&self) -> usize {
        self.adopt.len()
    }

    /// The store's keep of `s`'s rows to `at`: its question carries the
    /// request's starts (the one call site).
    ///
    /// Upstream: `prompt_pages.zig:70  keepInStore`.
    pub fn keep_in_store(
        host: &mut impl Host,
        s: &Stream<'_>,
        at: usize,
        mine: &[u32],
        path: &mut [u32],
    ) -> usize {
        let q = query(s);
        host.prompts().expect("the prompt store is attached").keep(
            &q,
            at as u32,
            owner(s),
            mine,
            path,
        )
    }

    /// The pass's line, and the plan's memory back.
    ///
    /// Upstream: `prompt_pages.zig:89  end`.
    pub fn end(&mut self, host: &mut impl Host, s: &Stream<'_>, ok: bool) {
        if !self.on {
            return;
        }
        if ok {
            if let Some(pr) = host.prompts() {
                pr.report(s.prompt().len(), s.cached, self.kept);
            }
        }
        let adopt = std::mem::take(&mut self.adopt);
        for id in adopt {
            host.release_page(id); // pages a failed pass never adopted
        }
        if let Some(pr) = host.prompts() {
            pr.free(&self.marks);
        }
        *self = Pass::default();
    }
}

#[cfg(test)]
mod tests {
    //! Mirrors the five walks of `zig/src/nemotron_prompt_pages_test.zig`
    //! (227 lines). Labelled adaptations: upstream's recording `Store` and
    //! `Backend` share raw pointers into each other; the port shares
    //! `Rc<RefCell<_>>`/`Rc<Cell<_>>` handles, implements `Prompts` for the
    //! recording store and `Host` for the backend, and passes the stream
    //! owner as a raw pointer the stub never dereferences. Page holds use
    //! core's `kv_pool::Pool` and the store's question is core's
    //! `prompt_radix::Query`.

    use super::*;
    use std::cell::{Cell, RefCell};
    use std::ffi::c_void;
    use std::rc::Rc;
    use tensorfold_core::kv_pool::Pool;
    use tensorfold_core::kv_prompts::Plan;
    use tensorfold_lanes::stream::Spec;

    struct StoreState {
        pool: Rc<RefCell<Pool>>,
        pending: Rc<Cell<bool>>,
        key: Vec<u32>,
        at: u32,
        pages: [u32; 2],
        begins: usize,
        starts: Vec<u32>,
        keep_starts: Vec<u32>,
        keeps: usize,
        reports: usize,
    }

    /// One kept state of one prompt, its pages held by the store; `begin`
    /// hands them on as the real store does.
    ///
    /// Upstream: `nemotron_prompt_pages_test.zig:11  const Store`.
    struct Store(Rc<RefCell<StoreState>>);

    impl Prompts for Store {
        fn begin(
            &mut self,
            q: &Query<'_>,
            _history_len: u32,
            _shared: &[u32],
            _owner: *mut c_void,
            adopt: &mut Vec<u32>,
        ) -> Result<Plan, Error> {
            let mut x = self.0.borrow_mut();
            x.begins += 1;
            x.starts = q.starts.to_vec();
            let marks = vec![256u32];
            if x.at == 0 || !q.key.starts_with(&x.key) {
                return Ok(Plan {
                    marks,
                    ..Plan::default()
                });
            }
            let pool = x.pool.clone();
            let pages = x.pages;
            for id in pages {
                pool.borrow_mut().retain(id); // held once more for the stream
            }
            adopt.extend_from_slice(&pages);
            x.pending.set(true); // the state the stream's pass restores
            Ok(Plan {
                from: x.at,
                marks,
                ..Plan::default()
            })
        }

        fn keep(
            &mut self,
            q: &Query<'_>,
            at: u32,
            _owner: *mut c_void,
            mine: &[u32],
            path: &mut [u32],
        ) -> usize {
            let mut x = self.0.borrow_mut();
            x.keeps += 1;
            x.keep_starts = q.starts.to_vec();
            x.key = q.key[..at as usize].to_vec();
            x.at = at;
            let pool = x.pool.clone();
            for (i, &id) in mine.iter().enumerate() {
                pool.borrow_mut().retain(id);
                x.pages[i] = id;
            }
            path[..mine.len()].copy_from_slice(mine);
            mine.len()
        }

        fn report(&mut self, _prompt: usize, _from: u32, _kept: u64) {
            self.0.borrow_mut().reports += 1;
        }

        fn free(&mut self, marks: &[u32]) {
            assert_eq!(marks, [256]);
        }
    }

    /// What `Pass` reads of the Metal backend: the store, its pending
    /// resume and the pool its pages go back to.
    ///
    /// Upstream: `nemotron_prompt_pages_test.zig:49  const Backend`.
    struct Backend {
        prompts: Option<Store>,
        pending: Rc<Cell<bool>>,
        pool: Rc<RefCell<Pool>>,
    }

    impl Host for Backend {
        fn prompts(&mut self) -> Option<&mut dyn Prompts> {
            self.prompts.as_mut().map(|p| p as &mut dyn Prompts)
        }

        fn clear_pending(&mut self) {
            self.pending.set(false);
        }

        fn release_page(&mut self, id: u32) {
            self.pool.borrow_mut().release(id);
        }
    }

    type Harness = (
        Rc<RefCell<Pool>>,
        Rc<RefCell<StoreState>>,
        Rc<Cell<bool>>,
        Backend,
    );

    fn backend() -> Harness {
        let pool = Rc::new(RefCell::new(Pool::init(8, 1)));
        let pending = Rc::new(Cell::new(false));
        let state = Rc::new(RefCell::new(StoreState {
            pool: pool.clone(),
            pending: pending.clone(),
            key: Vec::new(),
            at: 0,
            pages: [0; 2],
            begins: 0,
            starts: Vec::new(),
            keep_starts: Vec::new(),
            keeps: 0,
            reports: 0,
        }));
        let b = Backend {
            prompts: Some(Store(state.clone())),
            pending: pending.clone(),
            pool: pool.clone(),
        };
        (pool, state, pending, b)
    }

    /// Mirrors `nemotron_prompt_pages_test.zig:69` "an untaught stream
    /// neither resumes from nor keeps a taught prompt's pages and state".
    #[test]
    fn an_untaught_stream_neither_resumes_from_nor_keeps_a_taught_prompts_pages_and_state() {
        let (pool, state, pending, mut b) = backend();
        let ids = [7u32; 300];
        // a taught pass keeps its first 256 rows: two of its lane's pages and its state
        let mut taught = Stream::init(Spec::new("taught", &ids, 1));
        let mut p = Pass::begin(&mut b, &mut taught).unwrap();
        assert!(p.on);
        assert_eq!(p.marks, [256]);
        let mut lane = [0u32; 2];
        assert!(pool.borrow_mut().hold(&mut lane));
        let mut path = [0u32; 2];
        let kept = {
            let q = Query::of(taught.prompt());
            b.prompts()
                .unwrap()
                .keep(&q, 256, owner(&taught), &lane, &mut path)
        };
        assert_eq!(kept, 2);
        p.end(&mut b, &taught, true);
        for id in lane {
            pool.borrow_mut().release(id); // the taught stream ends: the store's hold remains
        }
        assert_eq!(state.borrow().reports, 1);
        // the same prompt untaught: no resume from the taught state, no pages adopted, no marks to keep at
        let mut plain = Stream::init(Spec {
            untaught: true,
            ..Spec::new("untaught", &ids, 1)
        });
        let mut u = Pass::begin(&mut b, &mut plain).unwrap();
        assert!(!u.on);
        assert_eq!(u.from, 0);
        assert_eq!(u.held(), 0);
        assert_eq!(u.marks.len(), 0);
        assert!(!pending.get());
        u.end(&mut b, &plain, true);
        assert_eq!(state.borrow().begins, 1);
        assert_eq!(state.borrow().keeps, 1);
        assert_eq!(state.borrow().reports, 1);
        for id in lane {
            assert_eq!(pool.borrow().holders(id), 1); // the store's alone
        }
        // control: a taught stream of that prompt does resume there, its adopted pages back when its pass fails
        let mut again = Stream::init(Spec::new("again", &ids, 1));
        let mut c = Pass::begin(&mut b, &mut again).unwrap();
        assert_eq!(c.from, 256);
        assert_eq!(c.held(), 2);
        assert!(pending.get());
        c.end(&mut b, &again, false);
        for id in lane {
            assert_eq!(pool.borrow().holders(id), 1);
        }
        for id in lane {
            pool.borrow_mut().release(id);
        }
        assert_eq!(pool.borrow().available(), 8);
    }

    /// Mirrors `nemotron_prompt_pages_test.zig:116` "two folded-memory
    /// streams of one placeholder prompt neither keep nor resume each
    /// other's state".
    #[test]
    fn two_folded_memory_streams_of_one_placeholder_prompt_neither_keep_nor_resume_each_others_state()
     {
        let (pool, state, pending, mut b) = backend();
        // lane_stream.open's prompt for a memory: zeros where the snapshot goes, then the tail; two memories, one prompt
        let mut ids = [0u32; 300];
        ids[256..].fill(9);
        // memory A: no plan, so no mark to keep its state at
        let mut a = Stream::init(Spec {
            memory_active: true,
            ..Spec::new("memory a", &ids, 1)
        });
        let mut pa = Pass::begin(&mut b, &mut a).unwrap();
        assert!(!pa.on);
        assert_eq!(pa.marks.len(), 0);
        pa.end(&mut b, &a, true);
        // a state of that prompt in the store (as A kept it before the bypass)
        let mut lane = [0u32; 2];
        assert!(pool.borrow_mut().hold(&mut lane));
        let mut path = [0u32; 2];
        let kept = {
            let q = Query::of(a.prompt());
            b.prompts()
                .unwrap()
                .keep(&q, 256, owner(&a), &lane, &mut path)
        };
        assert_eq!(kept, 2);
        for id in lane {
            pool.borrow_mut().release(id);
        }
        // memory B, another snapshot behind the same placeholders: it takes nothing of A's, its own restore decides
        let mut mb = Stream::init(Spec {
            memory_active: true,
            ..Spec::new("memory b", &ids, 1)
        });
        let mut pb = Pass::begin(&mut b, &mut mb).unwrap();
        assert!(!pb.on);
        assert_eq!(pb.from, 0);
        assert_eq!(pb.held(), 0);
        assert!(!pending.get());
        pb.end(&mut b, &mb, true);
        assert_eq!(state.borrow().begins, 0);
        assert_eq!(state.borrow().reports, 0);
        for id in lane {
            assert_eq!(pool.borrow().holders(id), 1); // the store's alone
        }
        // control: the key is one key, so a stream without a memory of that prompt resumes on A's state
        let mut plain = Stream::init(Spec::new("plain", &ids, 1));
        let mut c = Pass::begin(&mut b, &mut plain).unwrap();
        assert_eq!(c.from, 256);
        assert_eq!(c.held(), 2);
        assert!(pending.get());
        c.end(&mut b, &plain, false);
        for id in lane {
            pool.borrow_mut().release(id);
        }
        assert_eq!(pool.borrow().available(), 8);
    }

    /// Mirrors `nemotron_prompt_pages_test.zig:161` "Bolt's 16-row chunks
    /// keep on the 256-row page grid, a 2,048-row chunk on its own".
    #[test]
    fn bolts_16_row_chunks_keep_on_the_256_row_page_grid_a_2048_row_chunk_on_its_own() {
        use tensorfold_core::kv_prompts::share_grid;
        const PAGE: u32 = 256; // core/metal_kv_pages.zig's page_tokens
        // Bolt (nemotron_h_puzzle): prompts take the decode kernels, 16 rows a chunk; the store keeps on whole pages
        assert_eq!(share_grid(16, PAGE), 256);
        // control: the other Nemotrons' 2,048-row chunk keeps its own grid, as before
        assert_eq!(share_grid(2048, PAGE), 2048);
        // every mark on Bolt's grid is a cold pass's 16-row seam and a page's edge, so a resume cuts as a cold pass
        let grid = share_grid(16, PAGE);
        let mut at: u32 = grid;
        while at <= 4096 {
            assert_eq!(at % 16, 0);
            assert_eq!(at % PAGE, 0);
            at += grid;
        }
    }

    /// Mirrors `nemotron_prompt_pages_test.zig:176` "a pass asks the store
    /// with its request's own chunk starts, not the store's grid".
    #[test]
    fn a_pass_asks_the_store_with_its_requests_own_chunk_starts_not_the_stores_grid() {
        let (_pool, state, _pending, mut b) = backend();
        let ids = [7u32; 5000];
        // a template's starts shift the cold pass off the 2,048-row grid: 4,096 is none of its seams
        let starts = [100u32, 2148, 4196];
        let mut s = Stream::init(Spec {
            chunks: &starts,
            ..Spec::new("shifted", &ids, 1)
        });
        let mut p = Pass::begin(&mut b, &mut s).unwrap();
        assert!(p.on);
        assert_eq!(state.borrow().starts, starts); // the store plans marks and resumes on these
        p.end(&mut b, &s, false);
        // control: a request without starts asks on the store's grid
        let mut g = Stream::init(Spec::new("grid", &ids, 1));
        let mut pg = Pass::begin(&mut b, &mut g).unwrap();
        assert!(state.borrow().starts.is_empty());
        pg.end(&mut b, &g, false);
    }

    /// Mirrors `nemotron_prompt_pages_test.zig:199` "the keep call site asks
    /// with the request's starts (Pass.keepInStore, the one call Pass.keep
    /// makes)".
    #[test]
    fn the_keep_call_site_asks_with_the_requests_starts() {
        let (pool, state, _pending, mut b) = backend();
        let ids = [7u32; 600];
        let starts = [16u32, 300, 540]; // a shifted schedule: 256 is no seam of it
        let s = Stream::init(Spec {
            chunks: &starts,
            ..Spec::new("k", &ids, 1)
        });
        let mut path = [0u32; 2];
        // the stream holds its pages (the lane's), then keeps them: the store's keep retains each once more
        let mut mine = [0u32; 2];
        assert!(pool.borrow_mut().hold(&mut mine));
        let _ = Pass::keep_in_store(&mut b, &s, 256, &mine, &mut path);
        assert_eq!(state.borrow().keeps, 1);
        assert_eq!(state.borrow().keep_starts, starts); // the keep carries the stream's starts, not the grid's
        // the stream ends: its hold goes; the store lets its holds go at the test's end
        for _ in 0..2 {
            for id in mine {
                pool.borrow_mut().release(id);
            }
        }
        // control: the stream without starts keeps on the grid
        let g = Stream::init(Spec::new("g", &ids, 1));
        let mut mine2 = [0u32; 2];
        assert!(pool.borrow_mut().hold(&mut mine2));
        let _ = Pass::keep_in_store(&mut b, &g, 256, &mine2, &mut path);
        assert_eq!(state.borrow().keeps, 2);
        assert!(state.borrow().keep_starts.is_empty());
        for _ in 0..2 {
            for id in mine2 {
                pool.borrow_mut().release(id);
            }
        }
    }
}
