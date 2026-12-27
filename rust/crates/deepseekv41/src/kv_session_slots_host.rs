//! Session golden replay from `zig/src/families/deepseek_v41/kv/session_slots_test.zig`
//! (358 lines): four live slots over the replicated and split-rank stores
//! replay `session_slots_golden.json` / `session_slots_split_golden.json`,
//! checking every decision, RAM/disk state, spilled entry, resume tier, saved
//! snapshot and row byte. Both golden files are copied byte-identically from
//! upstream (`cmp` verified). The Rust store runs tier I/O inline, so
//! `settle_all` is a no-op and the relocations are observed through `begin_restore`/
//! `settle`.

#![cfg(test)]

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use serde_json::Value;
use tensorfold_core::session_disk::{Disk, Options as DiskOptions};
use tensorfold_core::session_pagestore::{
    Error as StoreError, HostPool, PageStore,
};
use tensorfold_core::session_pool::{Family, Layout, Pool};
use tensorfold_core::session_store::{Bounded, BoundedError, Policy, Store};

use crate::kv_sess::{self, Measure};

const GOLDEN: &str = include_str!("../fixtures/session_slots_golden.json");
const SPLIT_GOLDEN: &str = include_str!("../fixtures/session_slots_split_golden.json");

const FAMS: [Family<'static>; 3] = [
    Family { name: "comp.2", ratio: 2, row_bytes: 584, split: false },
    Family { name: "index_k.2", ratio: 2, row_bytes: 132, split: false },
    Family { name: "comp.20", ratio: 1, row_bytes: 584, split: false },
];
const SPLIT_FAMS: [Family<'static>; 3] = [
    Family { name: "comp.2", ratio: 2, row_bytes: 584, split: true },
    Family { name: "index_k.2", ratio: 2, row_bytes: 132, split: false },
    Family { name: "comp.20", ratio: 1, row_bytes: 584, split: true },
];

#[derive(Clone, Debug)]
struct Saved {
    at: u64,
    nbytes: u64,
    ds_rows: u64,
    dup: bool,
}

#[derive(Clone, Debug, Default)]
struct Step {
    op: String,
    label: String,
    slot: u32,
    chat: u32,
    branch: u32,
    n: u64,
    max_new: u64,
    reply: u64,
    tier: String,
    cached: u64,
    need: u32,
    want: u32,
    spills: Vec<String>,
    saved: Option<Saved>,
    wait: Option<bool>,
    ram: Vec<String>,
    disk: Vec<String>,
    available: u32,
    free: u32,
}

#[derive(Clone, Copy, Debug)]
struct MeasureIn {
    decoder_start: u64,
    window: u64,
    carries: u64,
    head_dim: u64,
    hidden: u64,
    hc: u64,
    ds_blocks: u64,
}

#[derive(Clone, Debug)]
struct Golden {
    tag: u32,
    page: u32,
    pages: u32,
    slots: u32,
    capacity: u64,
    slack: u64,
    ram_bytes: u64,
    disk_min: u64,
    measure: MeasureIn,
    steps: Vec<Step>,
}

fn str_list(v: Option<&Value>) -> Result<Vec<String>, String> {
    let Some(v) = v else { return Ok(Vec::new()) };
    v.as_array()
        .ok_or_else(|| "expected array".to_string())?
        .iter()
        .map(|x| {
            x.as_str()
                .map(str::to_string)
                .ok_or_else(|| "expected string".to_string())
        })
        .collect()
}

fn u64_of(v: Option<&Value>, what: &str) -> Result<u64, String> {
    v.and_then(Value::as_u64)
        .ok_or_else(|| format!("golden missing {what}"))
}

fn parse_step(v: &Value) -> Result<Step, String> {
    let o = v.as_object().ok_or_else(|| "step not object".to_string())?;
    let get = |k: &str| o.get(k);
    let saved = match get("saved").and_then(Value::as_object) {
        Some(s) => Some(Saved {
            at: u64_of(s.get("at"), "saved.at")?,
            nbytes: u64_of(s.get("nbytes"), "saved.nbytes")?,
            ds_rows: u64_of(s.get("ds_rows"), "saved.ds_rows")?,
            dup: s.get("dup").and_then(Value::as_bool).unwrap_or(false),
        }),
        None => None,
    };
    Ok(Step {
        op: get("op")
            .and_then(Value::as_str)
            .ok_or_else(|| "step missing op".to_string())?
            .to_string(),
        label: get("label").and_then(Value::as_str).unwrap_or("").to_string(),
        slot: get("slot").and_then(Value::as_u64).unwrap_or(0) as u32,
        chat: get("chat").and_then(Value::as_u64).unwrap_or(0) as u32,
        branch: get("branch").and_then(Value::as_u64).unwrap_or(0) as u32,
        n: get("n").and_then(Value::as_u64).unwrap_or(0),
        max_new: get("max_new").and_then(Value::as_u64).unwrap_or(0),
        reply: get("reply").and_then(Value::as_u64).unwrap_or(0),
        tier: get("tier").and_then(Value::as_str).unwrap_or("").to_string(),
        cached: get("cached").and_then(Value::as_u64).unwrap_or(0),
        need: get("need").and_then(Value::as_u64).unwrap_or(0) as u32,
        want: get("want").and_then(Value::as_u64).unwrap_or(0) as u32,
        spills: str_list(get("spills"))?,
        saved,
        wait: get("wait").and_then(Value::as_bool),
        ram: str_list(get("ram"))?,
        disk: str_list(get("disk"))?,
        available: get("available").and_then(Value::as_u64).unwrap_or(0) as u32,
        free: get("free").and_then(Value::as_u64).unwrap_or(0) as u32,
    })
}

fn parse_golden(text: &str) -> Result<Golden, String> {
    let root: Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
    let o = root.as_object().ok_or_else(|| "golden not object".to_string())?;
    let m = o
        .get("measure")
        .and_then(Value::as_object)
        .ok_or_else(|| "golden missing measure".to_string())?;
    let mu = |k: &str| u64_of(m.get(k), k);
    let measure = MeasureIn {
        decoder_start: mu("decoder_start")?,
        window: mu("window")?,
        carries: mu("carries")?,
        head_dim: mu("head_dim")?,
        hidden: mu("hidden")?,
        hc: mu("hc")?,
        ds_blocks: mu("ds_blocks")?,
    };
    assert_eq!(584, mu("row_bytes")?);
    assert_eq!(127, mu("keep")?);
    assert_eq!(3, mu("lookback")?);
    let g = Golden {
        tag: u64_of(o.get("tag"), "tag")? as u32,
        page: u64_of(o.get("page"), "page")? as u32,
        pages: u64_of(o.get("pages"), "pages")? as u32,
        slots: u64_of(o.get("slots"), "slots")? as u32,
        capacity: u64_of(o.get("capacity"), "capacity")?,
        slack: u64_of(o.get("slack"), "slack")?,
        ram_bytes: u64_of(o.get("ram_bytes"), "ram_bytes")?,
        disk_min: u64_of(o.get("disk_min"), "disk_min")?,
        measure,
        steps: Vec::new(),
    };
    if g.slack != kv_sess::SLACK {
        return Err("golden slack mismatch".to_string());
    }
    let steps = o
        .get("steps")
        .and_then(Value::as_array)
        .ok_or_else(|| "golden missing steps".to_string())?
        .iter()
        .map(parse_step)
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Golden { steps, ..g })
}

/// A snapshot's bounded state in host memory: the drafter rows and stash start
/// at `pos`, with the golden's RAM measure (`session_slots_test.zig:47  HostBounded`).
struct HostBounded {
    pos: u64,
    ds_rows: u64,
    stash_from: u64,
    measure: u64,
}

impl Bounded for HostBounded {
    fn nbytes(&self) -> u64 {
        self.measure
    }
    fn blobs(&mut self) -> Result<Vec<tensorfold_core::session_disk::OwnedBlob>, BoundedError> {
        let mut b = Vec::with_capacity(24);
        b.extend_from_slice(&self.pos.to_le_bytes());
        b.extend_from_slice(&self.ds_rows.to_le_bytes());
        b.extend_from_slice(&self.stash_from.to_le_bytes());
        Ok(vec![tensorfold_core::session_disk::OwnedBlob {
            name: "slot".to_string(),
            bytes: b,
        }])
    }
    fn release(&mut self) {}
    fn logical_bytes(&self) -> Option<u64> {
        Some(self.measure)
    }
}

fn blob_fields(blobs: &[tensorfold_core::session_disk::OwnedBlob]) -> (u64, u64, u64) {
    let b = &blobs[0].bytes;
    assert!(b.len() >= 24);
    (
        u64::from_le_bytes(b[0..8].try_into().unwrap()),
        u64::from_le_bytes(b[8..16].try_into().unwrap()),
        u64::from_le_bytes(b[16..24].try_into().unwrap()),
    )
}

/// The store owns its `Box<dyn PageStore>` in this port; the world keeps a
/// shared handle to the same host pages, as upstream keeps its `HostPool`
/// beside the store.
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

/// A chat's ids (`session_slots_test.zig:83  fn chatIds`).
fn chat_ids(out: &mut [i32], chat: u32, branch: u32) {
    let n = out.len();
    for (i, t) in out.iter_mut().enumerate() {
        *t = (chat * 100_000) as i32 + i as i32;
    }
    if branch > 0 {
        let cut = n - 100;
        for (i, t) in out[cut..].iter_mut().enumerate() {
            *t = (chat * 100_000 + 50_000 + branch * 1000) as i32 + i as i32;
        }
    }
}

/// A row's bytes: a function of the id at its first position
/// (`session_slots_test.zig:95  fn rowByte`).
fn row_byte(id: i32, pos: u64, fi: usize, i: usize) -> u8 {
    let id = id as i64 as u64;
    id.wrapping_mul(31)
        .wrapping_add(pos.wrapping_mul(3))
        .wrapping_add((i as u64).wrapping_mul(7))
        .wrapping_add(fi as u64) as u8
}

struct World<'a> {
    g: &'a Golden,
    fams: &'static [Family<'static>],
    host: Rc<RefCell<HostPool<'static>>>,
    store: Store<'a>,
    slots: [u32; 4],
    /// per slot: drafter.valid and the stash's first position
    valid: [u64; 4],
    stash_from: [u64; 4],
    names: HashMap<u32, String>,
}

impl World<'_> {
    fn measure(&self) -> Measure {
        let m = self.g.measure;
        Measure {
            rings: m.decoder_start,
            window: m.window,
            carries: m.carries,
            head_dim: m.head_dim,
            hidden: m.hidden,
            hc: m.hc,
            ds_blocks: m.ds_blocks,
            replay: true,
        }
    }

    /// Writes the rows of positions [from, to) of the slot's pages
    /// (`session_slots_test.zig:119  fn write`).
    fn write(&mut self, slot: u32, ids: &[i32], from: u64, to: u64) {
        let page = u64::from(self.store.pool.book.page);
        let mapped = self.store.pool.slot(slot).mapped().to_vec();
        for (fi, f) in self.fams.iter().enumerate() {
            let ratio = u64::from(f.ratio);
            let rb = f.row_bytes as u64;
            let mut p = from - from % ratio;
            if from % ratio != 0 {
                p += ratio;
            }
            while p < to {
                let pg = mapped[(p / page) as usize];
                if !(f.split && !self.store.pool.book.owns(pg)) {
                    let fp = self.store.pool.book.family_page(*f, pg);
                    let at = ((p % page) / ratio * rb) as usize;
                    let mut h = self.host.borrow_mut();
                    let pagev = h.page_of(fi as u32, fp);
                    for i in 0..f.row_bytes as usize {
                        pagev[at + i] = row_byte(ids[p as usize], p, fi, i);
                    }
                }
                p += ratio;
            }
        }
    }

    /// Every row below `pos` holds what a fresh prefill of `ids` writes there
    /// (`session_slots_test.zig:138  fn check`).
    fn check(&mut self, slot: u32, ids: &[i32], pos: u64) -> Result<(), String> {
        let page = u64::from(self.store.pool.book.page);
        let mapped = self.store.pool.slot(slot).mapped().to_vec();
        for (fi, f) in self.fams.iter().enumerate() {
            let ratio = u64::from(f.ratio);
            let mut p: u64 = 0;
            while p + ratio <= pos {
                let pg = mapped[(p / page) as usize];
                if !(f.split && !self.store.pool.book.owns(pg)) {
                    let fp = self.store.pool.book.family_page(*f, pg);
                    let at = ((p % page) / ratio * u64::from(f.row_bytes)) as usize;
                    let mut h = self.host.borrow_mut();
                    let v = h.page_of(fi as u32, fp);
                    for i in 0..f.row_bytes as usize {
                        if v[at + i] != row_byte(ids[p as usize], p, fi, i) {
                            return Err(format!(
                                "row at position {p} (family {}) is not the prompt's",
                                f.name
                            ));
                        }
                    }
                }
                p += ratio;
            }
        }
        Ok(())
    }

    fn expect_state(&self, st: &Step) -> Result<(), String> {
        let mut ram: Vec<String> = Vec::new();
        let mut disk: Vec<String> = Vec::new();
        for (id, e) in self.store.index.entries.iter().enumerate() {
            if e.live {
                let name = self
                    .names
                    .get(&(id as u32))
                    .cloned()
                    .unwrap_or_else(|| "?".to_string());
                if e.ram {
                    ram.push(name.clone());
                }
                if e.extra.file {
                    disk.push(name);
                }
            }
        }
        ram.sort();
        disk.sort();
        let avail = self.store.pool.book.available();
        let free = self.store.pool.book.free_pages();
        if ram != st.ram || disk != st.disk || avail != st.available || free != st.free {
            return Err(format!(
                "step '{}' '{}' slot {}: RAM {ram:?} (ref {:?}), NVMe {disk:?} (ref {:?}), available {avail} (ref {}), free {free} (ref {})",
                st.op, st.label, st.slot, st.ram, st.disk, st.available, st.free
            ));
        }
        Ok(())
    }

    fn admit(&mut self, st: &Step) -> Result<(), String> {
        let mut ids = vec![0i32; st.n as usize];
        chat_ids(&mut ids, st.chat, st.branch);
        let hit = self.store.find(self.g.tag, &ids);
        let mut spills = Vec::new();
        let keep: Vec<u32> = hit.iter().map(|h| h.id).collect();
        let plan = kv_sess::admit(
            &self.store,
            hit.as_ref(),
            st.n,
            st.max_new,
            self.g.capacity,
            &keep,
            0,
            &mut spills,
        )
        .map_err(|e| e.to_string())?;
        if st.op == "probe" {
            assert_eq!(st.wait.unwrap_or(false), plan.wait);
            assert_eq!(st.need, plan.need);
            assert_eq!(st.want, plan.want);
            return Ok(());
        }
        assert!(!plan.wait, "admit '{}': wait", st.label);
        assert_eq!(st.need, plan.need);
        assert_eq!(st.want, plan.want);
        assert_eq!(st.spills.len(), spills.len(), "admit '{}' spills", st.label);
        let mut names: Vec<String> = spills
            .iter()
            .map(|id| {
                self.names
                    .get(id)
                    .cloned()
                    .unwrap_or_else(|| "?".to_string())
            })
            .collect();
        names.sort();
        assert_eq!(st.spills, names);
        for &id in &spills {
            self.store.evict(id).map_err(|e| e.to_string())?;
        }
        self.store.settle_all().map_err(|e| e.to_string())?;
        let slot = self.slots[st.slot as usize];
        assert_eq!(0, self.store.pool.slot(slot).len);
        self.store.pool.reserve(slot, Some(plan.need));
        self.valid[st.slot as usize] = 0;
        self.stash_from[st.slot as usize] = 0;
        let mut cached: u64 = 0;
        let mut tier = "none";
        if let Some(h) = hit {
            if h.ram {
                let mut b = self
                    .store
                    .restore_ram(h.id, slot)
                    .map_err(|e| e.to_string())?;
                let blobs = b.blobs().map_err(|e| e.to_string())?;
                let (pos, ds_rows, stash_from) = blob_fields(&blobs);
                assert_eq!(h.pos, pos);
                self.valid[st.slot as usize] = pos - ds_rows;
                self.stash_from[st.slot as usize] = stash_from;
                tier = "ram";
            } else {
                let j = self
                    .store
                    .begin_restore(h.id, slot)
                    .map_err(|e| e.to_string())?;
                let got = self
                    .store
                    .settle(j)
                    .map_err(|e| e.to_string())?
                    .ok_or_else(|| "restore returned no bounded state".to_string())?;
                let (pos, ds_rows, stash_from) = blob_fields(&got.blobs);
                assert_eq!(h.pos, pos);
                self.valid[st.slot as usize] = pos - ds_rows;
                self.stash_from[st.slot as usize] = stash_from;
                tier = "disk";
            }
            cached = h.pos;
            self.check(slot, &ids, cached)?;
        }
        assert_eq!(st.tier, tier);
        assert_eq!(st.cached, cached);
        // the prompt to its replay point, the snapshot there, the rest of it, the reply
        let mut at = cached;
        if let Some(save_at) = kv_sess::save_point(st.n, cached) {
            self.store
                .pool
                .ensure(slot, save_at)
                .map_err(|e| e.to_string())?;
            self.write(slot, &ids, at, save_at);
            at = save_at;
            let ds = kv_sess::ds_rows(save_at, self.valid[st.slot as usize], self.g.measure.window);
            let stash = kv_sess::stash_rows(save_at, self.stash_from[st.slot as usize]);
            let m = self.measure().bytes(save_at, stash, ds);
            let want = st.saved.as_ref().ok_or("reference saved nothing")?;
            assert_eq!(want.at, save_at);
            assert_eq!(want.ds_rows, ds);
            assert_eq!(want.nbytes, m);
            let hb = HostBounded {
                pos: save_at,
                ds_rows: ds,
                stash_from: save_at - stash,
                measure: m,
            };
            let id = self
                .store
                .save(slot, Box::new(hb), &ids[..save_at as usize], self.g.tag, 1)
                .map_err(|e| e.to_string())?;
            assert_eq!(want.dup, id.is_none());
            if let Some(x) = id {
                self.names.insert(
                    x,
                    format!("c{}b{}@{}", st.chat, st.branch, save_at),
                );
            }
            self.store.settle_all().map_err(|e| e.to_string())?;
        } else {
            assert!(st.saved.is_none());
        }
        self.store
            .pool
            .ensure(slot, st.n - 1)
            .map_err(|e| e.to_string())?;
        self.write(slot, &ids, at, st.n - 1);
        self.store
            .pool
            .ensure(slot, st.n + st.reply)
            .map_err(|e| e.to_string())?;
        Ok(())
    }
}

static NEXT_ROOT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

fn temp_root(tag: &str) -> (std::path::PathBuf, String) {
    let root = std::env::temp_dir().join(format!(
        "tf-session-slots-{tag}-{}-{}",
        std::process::id(),
        NEXT_ROOT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&root);
    let text = root.to_string_lossy().into_owned();
    (root, text)
}

/// The golden's steps on one rank of `world` (`session_slots_test.zig:275  fn replay`).
fn replay(
    g: &Golden,
    fams: &'static [Family<'static>],
    world: u32,
    rank: u32,
) -> Result<(), String> {
    let (root, root_text) = temp_root(&format!("{world}-{rank}"));
    let result = (|| -> Result<(), String> {
        let pool = Pool::init(
            Layout {
                families: fams,
                page: g.page,
            },
            u64::from(g.pages) * u64::from(g.page),
            world,
            rank,
        )
        .map_err(|e| e.to_string())?;
        let host = Rc::new(RefCell::new(HostPool::init(&pool)));
        let disk = Disk::open(DiskOptions {
            root: &root_text,
            compat: [9; 16],
            rank,
            world,
            min_tokens: g.disk_min,
            chunk: 1 << 20,
            staging: 4,
            lanes: 2,
            direct: false,
            ..DiskOptions::default()
        })
        .map_err(|e| e.to_string())?;
        let mut store = Store::new(
            pool,
            Policy {
                ram_bytes: g.ram_bytes,
                skip_covered: false,
                delta: false,
                ..Policy::default()
            },
        )
        .with_tier(disk)
        .with_pages(Box::new(SharedHost(Rc::clone(&host))));
        assert_eq!(4, g.slots);
        let mut slots = [0u32; 4];
        for s in &mut slots {
            *s = store.pool.new_slot(g.capacity).map_err(|e| e.to_string())?;
        }
        let mut w = World {
            g,
            fams,
            host,
            store,
            slots,
            valid: [0; 4],
            stash_from: [0; 4],
            names: HashMap::new(),
        };
        let mut spills: u32 = 0;
        let mut hits = [0u32; 2];
        for st in &g.steps {
            if st.op == "admit" || st.op == "probe" {
                w.admit(st)?;
                spills += st.spills.len() as u32;
                if st.tier == "ram" {
                    hits[0] += 1;
                }
                if st.tier == "disk" {
                    hits[1] += 1;
                }
            } else if st.op == "finish" {
                let slot = w.slots[st.slot as usize];
                w.store
                    .pool
                    .release_all(slot)
                    .map_err(|e| e.to_string())?;
            } else {
                return Err(format!("UnknownStep {}", st.op));
            }
            w.expect_state(st)?;
        }
        assert!(
            spills >= 2 && hits[0] >= 2 && hits[1] >= 3,
            "spills {spills} ram {} disk {}",
            hits[0],
            hits[1]
        );
        assert!(
            w.store.stats.parks >= 3 && w.store.stats.drops >= 2,
            "parks {} drops {}",
            w.store.stats.parks,
            w.store.stats.drops
        );
        Ok(())
    })();
    let _ = std::fs::remove_dir_all(&root);
    result
}

/// Mirrors `session_slots_test.zig:345` test "4 slots, interleaved resumes,
/// spills, RAM trims and NVMe parks decide as the reference's store, pool and
/// tier".
#[test]
fn session_slots_replicated_four_slots_match_golden() {
    let g = parse_golden(GOLDEN).expect("parse golden");
    replay(&g, &FAMS, 1, 0).expect("golden replay");
}

/// Mirrors `session_slots_test.zig:352` test "split KV over 2 ranks with 4
/// slots: each rank decides as kvsplit's store and pool, restoring only its
/// own rows".
#[test]
fn session_slots_split_two_ranks_match_golden() {
    let g = parse_golden(SPLIT_GOLDEN).expect("parse split golden");
    replay(&g, &SPLIT_FAMS, 2, 0).expect("rank 0 replay");
    replay(&g, &SPLIT_FAMS, 2, 1).expect("rank 1 replay");
}
