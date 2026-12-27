//! NVMe resend walk from `zig/src/families/deepseek_v41/kv/resend_test.zig`
//! (123 lines): 2 x 1M, 4 x 740K push the first chat to NVMe; its resend takes
//! the prompt as history (`NotInRam` from the index, the prompt checked as
//! `NotTheEntry`).

#![cfg(test)]

use std::cell::RefCell;
use std::rc::Rc;

use tensorfold_core::session_disk::{Disk, Options as DiskOptions, OwnedBlob};
use tensorfold_core::session_pagestore::{
    Error as StoreError, HostPool, PageStore,
};
use tensorfold_core::session_pool::{Family, Layout, Pool};
use tensorfold_core::session_prefix::Error as PrefixError;
use tensorfold_core::session_store::{
    Bounded, BoundedError, HistoryError, Policy, Store,
};

use crate::kv_sess;

const FAMS: [Family<'static>; 2] = [
    Family { name: "comp.4", ratio: 4, row_bytes: 8, split: false },
    Family { name: "index_k.4", ratio: 4, row_bytes: 4, split: false },
];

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

/// The snapshot's bounded state: its position and a 64 MiB measure
/// (`resend_test.zig:16  const Blob`).
struct Blob {
    pos: u64,
}

impl Bounded for Blob {
    fn nbytes(&self) -> u64 {
        64 << 20
    }
    fn blobs(&mut self) -> Result<Vec<OwnedBlob>, BoundedError> {
        Ok(vec![OwnedBlob {
            name: "slot".to_string(),
            bytes: self.pos.to_le_bytes().to_vec(),
        }])
    }
    fn release(&mut self) {}
}

/// A chat's ids (`resend_test.zig:47  fn chat`).
fn chat(ids: &mut [i32], salt: i32) {
    for (i, t) in ids.iter_mut().enumerate() {
        *t = salt * 7_000_000 + i as i32;
    }
}

/// A turn under the served admission: spills parked, pages reserved, the
/// prompt saved, the slot free (`resend_test.zig:52  fn turn`).
fn turn(
    store: &mut Store<'_>,
    slot: u32,
    ids: &[i32],
    tag: u32,
) -> Result<(), String> {
    let mut spills = Vec::new();
    let capacity = store.pool.slot(slot).capacity;
    let plan = kv_sess::admit(
        store,
        None,
        ids.len() as u64,
        512,
        capacity,
        &[],
        0,
        &mut spills,
    )
    .map_err(|e| e.to_string())?;
    assert!(!plan.wait);
    for id in spills {
        store.evict(id).map_err(|e| e.to_string())?;
    }
    store.settle_all().map_err(|e| e.to_string())?;
    store.pool.reserve(slot, Some(plan.need));
    store
        .pool
        .ensure(slot, ids.len() as u64)
        .map_err(|e| e.to_string())?;
    let _ = store
        .save(
            slot,
            Box::new(Blob {
                pos: ids.len() as u64,
            }),
            ids,
            tag,
            0,
        )
        .map_err(|e| e.to_string())?;
    store.pool.release_all(slot).map_err(|e| e.to_string())?;
    store.settle_all().map_err(|e| e.to_string())?;
    Ok(())
}

/// Mirrors `resend_test.zig:61` test "a 1M chat pushed to NVMe by 4 x 740K
/// resumes with the prompt's ids as its history (a served NotInRam)".
#[test]
fn kv_resend_first_chat_pushed_to_nvme_history_checks() {
    let root = std::env::temp_dir().join(format!(
        "tf-kv-resend-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    let _ = std::fs::remove_dir_all(&root);
    let root_text = root.to_string_lossy().into_owned();
    let result = (|| -> Result<(), String> {
        let page = 256u32;
        let pool = Pool::init(
            Layout {
                families: &FAMS,
                page,
            },
            11_718 * u64::from(page),
            1,
            0,
        )
        .map_err(|e| e.to_string())?;
        let host = Rc::new(RefCell::new(HostPool::init(&pool)));
        let disk = Disk::open(DiskOptions {
            root: &root_text,
            compat: [3; 16],
            min_tokens: 1024,
            chunk: 1 << 20,
            staging: 4,
            lanes: 2,
            direct: false,
            ..DiskOptions::default()
        })
        .map_err(|e| e.to_string())?;
        let mut st = Store::new(
            pool,
            Policy {
                ram_bytes: 256 << 20,
                skip_covered: false,
                delta: false,
                ..Policy::default()
            },
        )
        .with_tier(disk)
        .with_pages(Box::new(SharedHost(Rc::clone(&host))));
        let mut slots = [0u32; 4];
        for s in &mut slots {
            *s = st.pool.new_slot(1 << 20).map_err(|e| e.to_string())?;
        }
        let tag = 7u32;
        let mut first = vec![0i32; 1_000_000];
        chat(&mut first, 1);
        let mut second = vec![0i32; 1_000_000];
        chat(&mut second, 2);
        turn(&mut st, slots[0], &first, tag)?;
        turn(&mut st, slots[1], &second, tag)?;
        let mut long = vec![0i32; 740_000];
        for (k, &slot) in slots.iter().enumerate() {
            chat(&mut long, 3 + k as i32);
            turn(&mut st, slot, &long, tag)?;
        }
        assert!(st.stats.parks >= 1);
        // the first chat's prompt again, plus a new turn: found on NVMe, its tokens no longer indexed
        let mut again = vec![0i32; 1_000_100];
        again[..first.len()].copy_from_slice(&first);
        for (i, t) in again[first.len()..].iter_mut().enumerate() {
            *t = 900 + i as i32;
        }
        let hit = st.find(tag, &again).ok_or("no hit")?;
        assert!(!hit.ram && st.entry(hit.id).extra.file);
        assert_eq!(first.len() as u64, hit.pos);
        let mut hist = vec![0i32; hit.pos as usize];
        assert_eq!(
            Err(PrefixError::NotInRam),
            st.index.ids_of(hit.id, &mut hist)
        );
        // the admission for it: the hit held, the coldest RAM entries spilled,
        // the pages reserved, then the restore
        let mut spills = Vec::new();
        let capacity = st.pool.slot(slots[0]).capacity;
        let plan = kv_sess::admit(
            &st,
            Some(&hit),
            again.len() as u64,
            512,
            capacity,
            &[hit.id],
            0,
            &mut spills,
        )
        .map_err(|e| e.to_string())?;
        assert!(!plan.wait && !spills.is_empty());
        for id in spills {
            st.evict(id).map_err(|e| e.to_string())?;
        }
        st.settle_all().map_err(|e| e.to_string())?;
        st.pool.reserve(slots[0], Some(plan.need));
        let j = st
            .begin_restore(hit.id, slots[0])
            .map_err(|e| e.to_string())?;
        let got = st
            .settle(j)
            .map_err(|e| e.to_string())?
            .ok_or_else(|| "restore returned no blobs".to_string())?;
        assert_eq!(1, got.blobs.len());
        st.history_of(hit.id, Some(&again), &mut hist)
            .map_err(|e| e.to_string())?;
        assert_eq!(first, hist);
        // the leader's ids are the entry's: another prompt's are refused, and none at all is the old failure
        assert_eq!(
            Err(HistoryError::NotTheEntry),
            st.history_of(hit.id, Some(&second), &mut hist)
        );
        assert_eq!(
            Err(HistoryError::NotInRam),
            st.history_of(hit.id, None, &mut hist)
        );
        Ok(())
    })();
    let _ = std::fs::remove_dir_all(&root);
    result.expect("resend walk");
}
