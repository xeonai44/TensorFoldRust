//! Host tests from `zig/src/families/deepseek_v41/kv/resume_host_test.zig`
//! (212 lines): the actual RAM session resumes full and partial pages with
//! separate ring and carry ownership, over core's ported store, pool and
//! host page store.

#![cfg(test)]

use std::cell::RefCell;
use std::rc::Rc;

use tensorfold_core::session_disk::OwnedBlob;
use tensorfold_core::session_pagestore::{Error as StoreError, HostPool, PageStore};
use tensorfold_core::session_pool::{Family, Layout, Pool};
use tensorfold_core::session_store::{Bounded, BoundedError, Policy, Store};

static FAMS: [Family<'static>; 3] = [
    Family {
        name: "comp.2",
        ratio: 2,
        row_bytes: 4,
        split: false,
    },
    Family {
        name: "index_k.2",
        ratio: 2,
        row_bytes: 2,
        split: false,
    },
    Family {
        name: "comp.20",
        ratio: 1,
        row_bytes: 4,
        split: false,
    },
];

/// The store owns its `Box<dyn PageStore>` in this port; the test keeps a
/// shared handle to the same host pages, as upstream keeps its own `HostPool`
/// pointer beside the store.
struct SharedHost(Rc<RefCell<HostPool<'static>>>);

impl PageStore for SharedHost {
    fn read(&mut self, fam: u32, pages: &[u32], dst: &mut [u8]) -> Result<(), StoreError> {
        self.0.borrow_mut().read(fam, pages, dst)
    }
    fn write(&mut self, fam: u32, pages: &[u32], src: &[u8]) -> Result<(), StoreError> {
        self.0.borrow_mut().write(fam, pages, src)
    }
    fn copy_page(&mut self, fam: u32, src: u32, dst: u32) -> Result<(), StoreError> {
        self.0.borrow_mut().copy_page(fam, src, dst)
    }
    fn fence(&mut self) -> Result<u64, StoreError> {
        self.0.borrow_mut().fence()
    }
    fn wait_fence(&mut self, token: u64) -> Result<(), StoreError> {
        self.0.borrow_mut().wait_fence(token)
    }
    fn publish(&mut self) -> Result<(), StoreError> {
        self.0.borrow_mut().publish()
    }
}

struct BoundState {
    ring: [u8; 32],
    carry: [u8; 8],
    released: bool,
}

struct Bound {
    state: Rc<RefCell<BoundState>>,
}

impl Bounded for Bound {
    fn nbytes(&self) -> u64 {
        40
    }
    fn blobs(&mut self) -> Result<Vec<OwnedBlob>, BoundedError> {
        Err(BoundedError("Unused".to_string()))
    }
    fn release(&mut self) {
        self.state.borrow_mut().released = true;
    }
}

fn row(host: &Rc<RefCell<HostPool<'static>>>, pool: &Pool<'_>, slot: u32, fam: u32, pos: u32) -> Vec<u8> {
    let f = &FAMS[fam as usize];
    let mut h = host.borrow_mut();
    let pg = pool.slot(slot).table_at(&pool.book, pos / h.page);
    let off = ((pos % h.page) / f.ratio * f.row_bytes) as usize;
    let page = h.page_of(fam, pg);
    page[off..off + f.row_bytes as usize].to_vec()
}

fn fill(host: &Rc<RefCell<HostPool<'static>>>, pool: &Pool<'_>, slot: u32, from: u32, end: u32) {
    for (fi, f) in FAMS.iter().enumerate() {
        let mut pos = from.div_ceil(f.ratio) * f.ratio;
        while pos < end {
            let mut h = host.borrow_mut();
            let pg = pool.slot(slot).table_at(&pool.book, pos / h.page);
            let off = ((pos % h.page) / f.ratio * f.row_bytes) as usize;
            let page = h.page_of(fi as u32, pg);
            for j in 0..f.row_bytes as usize {
                page[off + j] = (pos * 7 + fi as u32 * 31 + j as u32) as u8;
            }
            pos += f.ratio;
        }
    }
}

/// Mirrors `resume_host_test.zig:41` test "Snapshot state: actual RAM session resumes full and partial pages with separate ring and carry ownership".
/// Port-adapted: the store's port transfers the bounded state's ownership on
/// restore, so the restored handle is released explicitly before the drop.
#[test]
fn resume_host_snapshot_state_ram_resume_full_and_partial_pages() {
    for seam in [1u32, 7, 8, 9, 15, 16, 17] {
        let pool = Pool::init(Layout { families: &FAMS, page: 8 }, 128, 1, 0).unwrap();
        let host = Rc::new(RefCell::new(HostPool::init(&pool)));
        let mut store = Store::new(pool, Policy::default())
            .with_pages(Box::new(SharedHost(Rc::clone(&host))));
        let live = store.pool.new_slot(48).unwrap();
        let resumed = store.pool.new_slot(48).unwrap();
        let fresh = store.pool.new_slot(48).unwrap();
        store.pool.ensure(live, u64::from(seam)).unwrap();
        fill(&host, &store.pool, live, 0, seam);
        let mut state = BoundState {
            ring: [0; 32],
            carry: [0; 8],
            released: false,
        };
        for (j, b) in state.ring.iter_mut().enumerate() {
            *b = (seam + j as u32) as u8;
        }
        for (j, b) in state.carry.iter_mut().enumerate() {
            *b = (seam * 3 + j as u32) as u8;
        }
        let expected_ring = state.ring;
        let expected_carry = state.carry;
        let snapshot = Rc::new(RefCell::new(state));
        let ids: Vec<i32> = (1..=40).collect();
        let id = store
            .save(
                live,
                Box::new(Bound {
                    state: Rc::clone(&snapshot),
                }),
                &ids[..seam as usize],
                41,
                0,
            )
            .unwrap()
            .unwrap();
        store.pool.release_all(live).unwrap();
        let mut restored = store.restore_ram(id, resumed).unwrap();
        {
            let s = snapshot.borrow();
            assert_eq!(&expected_ring[..], &s.ring[..]);
            assert_eq!(&expected_carry[..], &s.carry[..]);
        }
        store.pool.ensure(resumed, 40).unwrap();
        store.pool.ensure(fresh, 40).unwrap();
        fill(&host, &store.pool, resumed, seam, 40);
        fill(&host, &store.pool, fresh, 0, 40);
        for (fi, f) in FAMS.iter().enumerate() {
            let mut pos: u32 = 0;
            while pos < 40 {
                assert_eq!(
                    row(&host, &store.pool, fresh, fi as u32, pos),
                    row(&host, &store.pool, resumed, fi as u32, pos),
                    "seam {seam} family {} pos {pos}",
                    f.name
                );
                pos += f.ratio;
            }
        }
        if seam % 8 != 0 {
            let live_len = store.pool.slot(live).len;
            let resumed_page = store.pool.slot(resumed).table_at(&store.pool.book, seam / 8);
            let entry_page = store.entry(id).extra.pages[(seam / 8) as usize];
            assert_eq!(0, live_len);
            assert_ne!(resumed_page, entry_page);
        }
        store.pool.release_all(resumed).unwrap();
        store.pool.release_all(fresh).unwrap();
        restored.release();
        store.drop(id).unwrap();
        assert!(snapshot.borrow().released);
    }
}
