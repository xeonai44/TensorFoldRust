//! Scheduler golden replay from `zig/src/families/deepseek_v41/kv/sched_test.zig`
//! (440 lines): the round planner, session store, pool and tier replay
//! `sched_golden.json` (cmp-verified) round by round, checking admissions,
//! waits, pieces, snapshots, finals, damaged entries, rows and counters. The
//! Rust store runs tier I/O inline, so `settle_all` is a no-op.

#![cfg(test)]

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use serde_json::Value;
use tensorfold_core::session_disk::{
    Disk, Options as DiskOptions, OwnedBlob,
};
use tensorfold_core::session_pagestore::{
    Error as PageError, HostPool, PageStore,
};
use tensorfold_core::session_pool::{Family, Layout, Pool};
use tensorfold_core::session_store::{Bounded, BoundedError, Hit, Policy, Store};

use crate::kv_sched::{
    self, Adapt, Floor, Job, Look, Meminfo, Piece, Planner, PriceKnobs, Settings, Verdict,
};
use crate::kv_sess;

const SCHED_GOLDEN: &str = include_str!("../fixtures/sched_golden.json");

const FAMS: [Family<'static>; 2] = [
    Family { name: "comp.2", ratio: 2, row_bytes: 584, split: false },
    Family { name: "comp.20", ratio: 1, row_bytes: 584, split: false },
];

#[derive(Clone, Copy, Debug)]
struct SettingsIn {
    rows: u64,
    short: u64,
    share: f64,
    long_prompt: u64,
    concurrent: u64,
    session_min: u64,
    adapt_gib: f64,
    adapt_up_gib: f64,
    adapt_min: u64,
    floor_gib: f64,
    hard_gib: f64,
    refuse_s: f64,
    cache_keep_gib: f64,
    index_budget_mib: u64,
}

#[derive(Clone, Debug)]
struct JobIn {
    id: u32,
    chat: u32,
    n: u64,
    max_tokens: u64,
    background: bool,
    submitted: f64,
}

#[derive(Clone, Debug)]
struct AdmitIn {
    id: u32,
    tier: String,
    cached: u64,
    need: u32,
    damaged: bool,
}

#[derive(Clone, Debug)]
struct RoundIn {
    round: u32,
    clock: f64,
    free_gib: f64,
    arrive: Vec<u32>,
    cancel: Vec<u32>,
    damage: bool,
    admits: Vec<AdmitIn>,
    pieces: Vec<[u64; 3]>,
    ran: Vec<[u64; 3]>,
    saves: Vec<u32>,
    finals: Vec<u32>,
    windows: Vec<u32>,
    ended: Vec<u32>,
    rows: Option<u64>,
    piece_s: f64,
    queue: Vec<u32>,
    ram: Vec<u64>,
    disk: Vec<u64>,
    available: u32,
    debt: f64,
    fair_rounds: u64,
}

#[derive(Clone, Debug)]
struct Golden {
    settings: SettingsIn,
    tag: u32,
    page: u32,
    pages: u32,
    slots: u32,
    capacity: u64,
    slack: u64,
    ram_bytes: u64,
    disk_min: u64,
    bounded_bytes: u64,
    window_s: f64,
    jobs: Vec<JobIn>,
    rounds: Vec<RoundIn>,
    counts: HashMap<String, u64>,
}

fn num(v: Option<&Value>, what: &str) -> Result<f64, String> {
    v.and_then(Value::as_f64)
        .ok_or_else(|| format!("golden missing {what}"))
}

fn uint(v: Option<&Value>, what: &str) -> Result<u64, String> {
    v.and_then(Value::as_u64)
        .ok_or_else(|| format!("golden missing {what}"))
}

fn id_list(v: Option<&Value>) -> Result<Vec<u32>, String> {
    let Some(v) = v else { return Ok(Vec::new()) };
    v.as_array()
        .ok_or_else(|| "expected array".to_string())?
        .iter()
        .map(|x| {
            x.as_u64()
                .map(|n| n as u32)
                .ok_or_else(|| "expected u32".to_string())
        })
        .collect()
}

fn u64_list(v: Option<&Value>) -> Result<Vec<u64>, String> {
    let Some(v) = v else { return Ok(Vec::new()) };
    v.as_array()
        .ok_or_else(|| "expected array".to_string())?
        .iter()
        .map(|x| x.as_u64().ok_or_else(|| "expected u64".to_string()))
        .collect()
}

fn triples(v: Option<&Value>) -> Result<Vec<[u64; 3]>, String> {
    let Some(v) = v else { return Ok(Vec::new()) };
    v.as_array()
        .ok_or_else(|| "expected array".to_string())?
        .iter()
        .map(|x| {
            let a = x.as_array().ok_or_else(|| "expected triple".to_string())?;
            if a.len() != 3 {
                return Err("expected triple".to_string());
            }
            Ok([
                a[0].as_u64().ok_or_else(|| "triple".to_string())?,
                a[1].as_u64().ok_or_else(|| "triple".to_string())?,
                a[2].as_u64().ok_or_else(|| "triple".to_string())?,
            ])
        })
        .collect()
}

fn counts_map(v: Option<&Value>) -> Result<HashMap<String, u64>, String> {
    let Some(v) = v else { return Ok(HashMap::new()) };
    let o = v.as_object().ok_or_else(|| "counts not object".to_string())?;
    let mut out = HashMap::new();
    for (k, val) in o {
        if let Some(n) = val.as_u64() {
            out.insert(k.clone(), n);
        }
    }
    Ok(out)
}

fn parse_round(v: &Value) -> Result<RoundIn, String> {
    let o = v.as_object().ok_or_else(|| "round not object".to_string())?;
    let g = |k: &str| o.get(k);
    let admits = g("admits")
        .and_then(Value::as_array)
        .map(|xs| {
            xs.iter()
                .map(|x| {
                    let a = x.as_object().ok_or_else(|| "admit".to_string())?;
                    let gv = |k: &str| a.get(k);
                    Ok(AdmitIn {
                        id: uint(gv("id"), "admit.id")? as u32,
                        tier: gv("tier")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string(),
                        cached: uint(gv("cached"), "admit.cached")?,
                        need: uint(gv("need"), "admit.need")? as u32,
                        damaged: gv("damaged").and_then(Value::as_bool).unwrap_or(false),
                    })
                })
                .collect::<Result<Vec<_>, String>>()
        })
        .transpose()?
        .unwrap_or_default();
    Ok(RoundIn {
        round: uint(g("round"), "round")? as u32,
        clock: num(g("clock"), "clock")?,
        free_gib: num(g("free_gib"), "free_gib")?,
        arrive: id_list(g("arrive"))?,
        cancel: id_list(g("cancel"))?,
        damage: g("damage").and_then(Value::as_bool).unwrap_or(false),
        admits,
        pieces: triples(g("pieces"))?,
        ran: triples(g("ran"))?,
        saves: id_list(g("saves"))?,
        finals: id_list(g("finals"))?,
        windows: id_list(g("windows"))?,
        ended: id_list(g("ended"))?,
        rows: g("rows").and_then(Value::as_u64),
        piece_s: num(g("piece_s"), "piece_s")?,
        queue: id_list(g("queue"))?,
        ram: u64_list(g("ram"))?,
        disk: u64_list(g("disk"))?,
        available: uint(g("available"), "available")? as u32,
        debt: num(g("debt"), "debt")?,
        fair_rounds: uint(g("fair_rounds"), "fair_rounds")?,
    })
}

fn parse_golden(text: &str) -> Result<Golden, String> {
    let root: Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
    let o = root.as_object().ok_or_else(|| "golden not object".to_string())?;
    let g = |k: &str| o.get(k);
    let s = g("settings")
        .and_then(Value::as_object)
        .ok_or_else(|| "golden missing settings".to_string())?;
    let sv = |k: &str| s.get(k);
    let settings = SettingsIn {
        rows: uint(sv("rows"), "rows")?,
        short: uint(sv("short"), "short")?,
        share: num(sv("share"), "share")?,
        long_prompt: uint(sv("long_prompt"), "long_prompt")?,
        concurrent: uint(sv("concurrent"), "concurrent")?,
        session_min: uint(sv("session_min"), "session_min")?,
        adapt_gib: num(sv("adapt_gib"), "adapt_gib")?,
        adapt_up_gib: num(sv("adapt_up_gib"), "adapt_up_gib")?,
        adapt_min: uint(sv("adapt_min"), "adapt_min")?,
        floor_gib: num(sv("floor_gib"), "floor_gib")?,
        hard_gib: num(sv("hard_gib"), "hard_gib")?,
        refuse_s: num(sv("refuse_s"), "refuse_s")?,
        cache_keep_gib: num(sv("cache_keep_gib"), "cache_keep_gib")?,
        index_budget_mib: uint(sv("index_budget_mib"), "index_budget_mib")?,
    };
    let jobs = g("jobs")
        .and_then(Value::as_array)
        .ok_or_else(|| "golden missing jobs".to_string())?
        .iter()
        .map(|x| {
            let j = x.as_object().ok_or_else(|| "job".to_string())?;
            let jv = |k: &str| j.get(k);
            Ok(JobIn {
                id: uint(jv("id"), "job.id")? as u32,
                chat: uint(jv("chat"), "job.chat")? as u32,
                n: uint(jv("n"), "job.n")?,
                max_tokens: uint(jv("max_tokens"), "job.max_tokens")?,
                background: jv("background").and_then(Value::as_bool).unwrap_or(false),
                submitted: num(jv("submitted"), "job.submitted")?,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    let rounds = g("rounds")
        .and_then(Value::as_array)
        .ok_or_else(|| "golden missing rounds".to_string())?
        .iter()
        .map(parse_round)
        .collect::<Result<Vec<_>, String>>()?;
    Ok(Golden {
        settings,
        tag: uint(g("tag"), "tag")? as u32,
        page: uint(g("page"), "page")? as u32,
        pages: uint(g("pages"), "pages")? as u32,
        slots: uint(g("slots"), "slots")? as u32,
        capacity: uint(g("capacity"), "capacity")?,
        slack: uint(g("slack"), "slack")?,
        ram_bytes: uint(g("ram_bytes"), "ram_bytes")?,
        disk_min: uint(g("disk_min"), "disk_min")?,
        bounded_bytes: uint(g("bounded_bytes"), "bounded_bytes")?,
        window_s: num(g("window_s"), "window_s")?,
        jobs,
        rounds,
        counts: counts_map(g("counts"))?,
    })
}

/// A snapshot's bounded state: a fixed RAM measure and one blob with `pos`
/// (`sched_test.zig:56  const Fixed`).
struct Fixed {
    pos: u64,
    bytes: u64,
}

impl Bounded for Fixed {
    fn nbytes(&self) -> u64 {
        self.bytes
    }
    fn blobs(&mut self) -> Result<Vec<OwnedBlob>, BoundedError> {
        Ok(vec![OwnedBlob {
            name: "slot".to_string(),
            bytes: self.pos.to_le_bytes().to_vec(),
        }])
    }
    fn release(&mut self) {}
}

struct SharedHost(Rc<RefCell<HostPool<'static>>>);

impl PageStore for SharedHost {
    fn read(&mut self, fam: u32, pages: &[u32], dst: &mut [u8]) -> Result<(), PageError> {
        self.0.borrow_mut().read(fam, pages, dst)
    }
    fn write(&mut self, fam: u32, pages: &[u32], src: &[u8]) -> Result<(), PageError> {
        self.0.borrow_mut().write(fam, pages, src)
    }
    fn copy_page(&mut self, fam: u32, src: u32, dst: u32) -> Result<(), PageError> {
        self.0.borrow_mut().copy_page(fam, src, dst)
    }
    fn fence(&mut self) -> Result<u64, PageError> {
        self.0.borrow_mut().fence()
    }
    fn wait_fence(&mut self, token: u64) -> Result<(), PageError> {
        self.0.borrow_mut().wait_fence(token)
    }
    fn publish(&mut self) -> Result<(), PageError> {
        self.0.borrow_mut().publish()
    }
}

fn chat_ids(out: &mut [i32], chat: u32) {
    for (i, t) in out.iter_mut().enumerate() {
        *t = (chat * 100_000) as i32 + i as i32;
    }
}

struct World<'a> {
    g: &'a Golden,
    #[allow(dead_code)]
    host: Rc<RefCell<HostPool<'static>>>,
    store: Store<'a>,
    slots: [u32; 4],
    /// each slot's request (job id) and a release the next round runs
    owner: [Option<u32>; 4],
    releasing: [bool; 4],
    /// each request's decode position and reply tokens
    pos: HashMap<u32, u64>,
    out: HashMap<u32, u64>,
}

impl World<'_> {
    fn job(&self, id: u32) -> &JobIn {
        self.g.jobs.iter().find(|j| j.id == id).expect("job id")
    }

    fn ids(&self, id: u32) -> Vec<i32> {
        let j = self.job(id);
        let mut x = vec![0i32; j.n as usize];
        chat_ids(&mut x, j.chat);
        x
    }

    fn slot_of(&self, id: u32) -> Option<usize> {
        self.owner.iter().position(|o| *o == Some(id))
    }

    /// Every NVMe file damaged: a byte run in the middle of the file
    /// (`sched_test.zig:187  fn damage`).
    fn damage(&self) -> Result<(), String> {
        let root = self.store.disk.as_ref().ok_or("no disk")?.opts.root;
        let compat = [7u8; 8];
        let hex: String = compat.iter().map(|b| format!("{b:02x}")).collect();
        let dir = std::path::Path::new(root).join(hex).join("rank0");
        let entries = std::fs::read_dir(&dir).map_err(|e| e.to_string())?;
        for entry in entries {
            let entry = entry.map_err(|e| e.to_string())?;
            let name = entry.file_name().to_string_lossy().into_owned();
            if !name.ends_with(".tfs") {
                continue;
            }
            use std::io::{Seek, SeekFrom, Write};
            let mut f = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(entry.path())
                .map_err(|e| e.to_string())?;
            let size = f.metadata().map_err(|e| e.to_string())?.len();
            f.seek(SeekFrom::Start(size / 2)).map_err(|e| e.to_string())?;
            f.write_all(&[0xffu8; 32]).map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    fn lengths(&self, disk: bool) -> Vec<u64> {
        let mut l: Vec<u64> = self
            .store
            .index
            .entries
            .iter()
            .filter(|e| e.live && if disk { e.extra.file } else { e.ram })
            .map(|e| e.pos)
            .collect();
        l.sort_unstable();
        l
    }
}

struct WorldStore<'a, 'b> {
    world: &'a mut World<'b>,
}

impl kv_sched::Store for WorldStore<'_, '_> {
    fn look(&mut self, job: usize) -> Result<Look, kv_sched::StoreError> {
        let id = job as u32;
        let ids = self.world.ids(id);
        let tag = self.world.g.tag;
        let hit = self.world.store.find(tag, &ids);
        let miss = self.world.store.last;
        match hit {
            Some(h) if h.pos < self.world.job(id).n => Ok(Look { hit: Some(h), miss }),
            _ => Ok(Look { hit: None, miss }),
        }
    }

    fn pool(
        &mut self,
        job: usize,
        hit: Option<Hit>,
        keep: &[u32],
        extra: u32,
        spills: &mut Vec<u32>,
    ) -> Result<kv_sess::Plan, kv_sched::StoreError> {
        let j = self.world.job(job as u32);
        kv_sess::admit(
            &self.world.store,
            hit.as_ref(),
            j.n,
            j.max_tokens,
            self.world.g.capacity,
            keep,
            extra,
            spills,
        )
        .map_err(|_| kv_sched::StoreError::RequestTooLarge)
    }
}

fn sorted_u32(v: &[u32]) -> Vec<u32> {
    let mut x = v.to_vec();
    x.sort_unstable();
    x
}

/// Mirrors `sched_test.zig:215` test "the round planner decides as the
/// reference batcher: admissions, waits, pieces, snapshots, finals, damaged
/// entries, rows".
#[test]
fn sched_golden_round_planner_reference_replay() {
    let root = std::env::temp_dir().join(format!(
        "tf-sched-golden-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    let _ = std::fs::remove_dir_all(&root);
    let root_text = root.to_string_lossy().into_owned();
    let result = (|| -> Result<(), String> {
        let g = parse_golden(SCHED_GOLDEN)?;
        assert_eq!(kv_sess::SLACK, g.slack);
        let pool = Pool::init(
            Layout {
                families: &FAMS,
                page: g.page,
            },
            u64::from(g.pages) * u64::from(g.page),
            1,
            0,
        )
        .map_err(|e| e.to_string())?;
        let host = Rc::new(RefCell::new(HostPool::init(&pool)));
        let disk = Disk::open(DiskOptions {
            root: &root_text,
            compat: [7; 16],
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
        let mut world = World {
            g: &g,
            host,
            store,
            slots,
            owner: [None; 4],
            releasing: [false; 4],
            pos: HashMap::new(),
            out: HashMap::new(),
        };
        let s = g.settings;
        let mut p = Planner::new(Settings {
            rows: s.rows,
            short: s.short,
            share: s.share,
            long_prompt: s.long_prompt,
            concurrent: s.concurrent,
            session_min: s.session_min,
            sessions: true,
            adapt: Some(Adapt {
                gib: s.adapt_gib,
                up_gib: s.adapt_up_gib,
                min_rows: s.adapt_min,
            }),
            floor: Some(Floor {
                target_gib: s.floor_gib,
                hard_gib: s.hard_gib,
                free_gib: 0.0,
                refuse_s: s.refuse_s,
                keep_gib: s.cache_keep_gib,
                last: 0,
            }),
            price: PriceKnobs {
                budget_mib: s.index_budget_mib,
                ..PriceKnobs::default()
            },
        });
        let mut queue: Vec<u32> = Vec::new();
        let mut pieces: Vec<Piece> = Vec::new();
        let mut finals: Vec<usize> = Vec::new();
        let mut seen_damaged: u32 = 0;
        let mut snapshots: u32 = 0;
        for rd in &g.rounds {
            let r = rd.round;
            let mi = Meminfo {
                free: (rd.free_gib * kv_sched::GIB) as i64,
                available: ((rd.free_gib + 3.0) * kv_sched::GIB) as i64,
                dirty: 0,
                writeback: 0,
                mapped: 1 << 30,
            };
            // arrivals: foreground before background, each in arrival order
            for &id in &rd.arrive {
                let mut at = queue.len();
                if !world.job(id).background {
                    while at > 0 && world.job(queue[at - 1]).background {
                        at -= 1;
                    }
                }
                queue.insert(at, id);
            }
            if rd.damage {
                world.damage().map_err(|e| format!("round {r}: {e}"))?;
            }
            // cancellations: queued leaves; running ends (release next round)
            for &id in &rd.cancel {
                if let Some(i) = queue.iter().position(|x| *x == id) {
                    queue.remove(i);
                    p.dropped(id as usize);
                } else if let Some(slot) = world.slot_of(id) {
                    p.ended(id as usize);
                    world.owner[slot] = None;
                    world.releasing[slot] = true;
                }
            }
            struct Adm {
                id: u32,
                slot: usize,
                adm: kv_sched::Admission,
            }
            let mut adms: Vec<Adm> = Vec::new();
            let mut round = p.begin_admit();
            let mut free = world.owner.iter().filter(|o| o.is_none()).count();
            let mut i = 0usize;
            while i < queue.len() && free > 0 {
                let id = queue[i];
                let (n, max_tokens, submitted) = {
                    let j = world.job(id);
                    (j.n, j.max_tokens, j.submitted)
                };
                let verdict = {
                    let mut adapter = WorldStore {
                        world: &mut world,
                    };
                    p.admit(
                        &mut round,
                        Job {
                            key: id as usize,
                            n,
                            max_new: max_tokens,
                            submitted,
                        },
                        Some(&mut adapter),
                        rd.clock,
                        Some(mi),
                    )
                    .map_err(|e| format!("round {r} admit {id}: {e}"))?
                };
                match verdict {
                    Verdict::Admit(adm) => {
                        assert!(adm.miss.shared >= adm.miss.resumed);
                        if let Some(h) = adm.hit {
                            assert_eq!(h.pos, u64::from(adm.miss.resumed));
                        }
                        let slot = world
                            .owner
                            .iter()
                            .position(|o| o.is_none())
                            .ok_or("no free slot")?;
                        world.owner[slot] = Some(id);
                        free -= 1;
                        adms.push(Adm { id, slot, adm });
                        queue.remove(i);
                    }
                    Verdict::Wait => break,
                    Verdict::Skip => i += 1,
                    Verdict::Refuse(_) => {
                        queue.remove(i);
                        p.dropped(id as usize);
                    }
                }
            }
            // releases, the round's spills, then each admission
            for slot_i in 0..world.slots.len() {
                if world.releasing[slot_i] {
                    let slot = world.slots[slot_i];
                    world
                        .store
                        .pool
                        .release_all(slot)
                        .map_err(|e| format!("round {r}: {e}"))?;
                    world.releasing[slot_i] = false;
                }
            }
            for &id in &round.spills {
                world
                    .store
                    .evict(id)
                    .map_err(|e| format!("round {r}: {e}"))?;
            }
            world
                .store
                .settle_all()
                .map_err(|e| format!("round {r}: {e}"))?;
            assert_eq!(rd.admits.len(), adms.len(), "round {r} admits");
            for (x, want) in adms.iter().zip(&rd.admits) {
                let slot = world.slots[x.slot];
                assert_eq!(0, world.store.pool.slot(slot).len);
                world.store.pool.reserve(slot, Some(x.adm.need));
                let mut tier = "none";
                let mut bad = false;
                if let Some(h) = x.adm.hit {
                    tier = if h.ram { "ram" } else { "disk" };
                    if h.ram {
                        let _ = world
                            .store
                            .restore_ram(h.id, slot)
                            .map_err(|e| format!("round {r}: {e}"))?;
                    } else {
                        let ok = match world.store.begin_restore(h.id, slot) {
                            Err(_) => false,
                            Ok(job_) => matches!(world.store.settle(job_), Ok(Some(_))),
                        };
                        if !ok {
                            let _ = world.store.pool.truncate(slot, 0);
                            world
                                .store
                                .forget(h.id)
                                .map_err(|e| format!("round {r}: {e}"))?;
                            p.damaged(x.id as usize);
                            bad = true;
                            seen_damaged += 1;
                        }
                    }
                }
                assert_eq!(
                    want.id, x.id,
                    "round {r} admit {want:?}: id {}",
                    x.id
                );
                assert_eq!(want.tier, tier, "round {r} admit {} tier", x.id);
                assert_eq!(
                    want.cached,
                    x.adm.hit.map_or(0, |h| h.pos),
                    "round {r} admit {} cached",
                    x.id
                );
                assert_eq!(want.need, x.adm.need, "round {r} admit {} need", x.id);
                assert_eq!(want.damaged, bad, "round {r} admit {} damaged", x.id);
                assert_eq!(
                    world.store.pool.slot(slot).quota,
                    Some(x.adm.need),
                    "round {r} admit {} quota",
                    x.id
                );
            }
            // pieces, run unless damaged; snapshot right after its piece
            p.plan(Some(mi), &mut pieces, &mut finals);
            let mut planned: Vec<[u64; 3]> = Vec::new();
            let mut ran: Vec<[u64; 3]> = Vec::new();
            let mut saves: Vec<u32> = Vec::new();
            let mut rows: u64 = 0;
            for pc in &pieces {
                planned.push([pc.key as u64, pc.start, pc.end]);
                if !pc.run {
                    continue;
                }
                ran.push([pc.key as u64, pc.start, pc.end]);
                rows += pc.end - pc.start;
                let id = pc.key as u32;
                let slot_i = world.slot_of(id).ok_or("piece slot")?;
                let slot = world.slots[slot_i];
                world
                    .store
                    .pool
                    .ensure(slot, pc.end)
                    .map_err(|e| format!("round {r}: {e}"))?;
                if pc.save && pc.end >= s.session_min {
                    let ids = world.ids(id);
                    let _ = world
                        .store
                        .save(
                            slot,
                            Box::new(Fixed {
                                pos: pc.end,
                                bytes: g.bounded_bytes,
                            }),
                            &ids[..pc.end as usize],
                            g.tag,
                            1,
                        )
                        .map_err(|e| format!("round {r}: {e}"))?;
                    world
                        .store
                        .settle_all()
                        .map_err(|e| format!("round {r}: {e}"))?;
                    saves.push(id);
                    snapshots += 1;
                }
            }
            assert_eq!(rd.pieces, planned, "round {r} pieces");
            assert_eq!(rd.ran, ran, "round {r} ran");
            assert_eq!(rd.saves, saves, "round {r} saves");
            let mut fin: Vec<u32> = Vec::new();
            for &k in &finals {
                fin.push(k as u32);
                let id = k as u32;
                world.pos.insert(id, world.job(id).n - 1);
                world.out.insert(id, 0);
            }
            assert_eq!(
                sorted_u32(&rd.finals),
                sorted_u32(&fin),
                "round {r} finals"
            );
            let wins: Vec<u32> = p
                .seqs
                .iter()
                .filter(|x| x.decoding && !x.damaged)
                .map(|x| x.key as u32)
                .collect();
            let wsorted = sorted_u32(&wins);
            assert_eq!(rd.windows, wsorted, "round {r} windows");
            let mut ended: Vec<u32> = Vec::new();
            for &id in &wins {
                let slot_i = world.slot_of(id).ok_or("window slot")?;
                let slot = world.slots[slot_i];
                let at = world.pos.get_mut(&id).ok_or("pos")?;
                world
                    .store
                    .pool
                    .ensure(slot, *at + 1)
                    .map_err(|e| format!("round {r}: {e}"))?;
                *at += 1;
                let o = world.out.get_mut(&id).ok_or("out")?;
                *o += 1;
                if *o >= world.job(id).max_tokens {
                    ended.push(id);
                }
            }
            assert_eq!(
                sorted_u32(&rd.ended),
                sorted_u32(&ended),
                "round {r} ended"
            );
            for id in ended {
                let slot = world.slot_of(id).ok_or("ended slot")?;
                p.ended(id as usize);
                world.owner[slot] = None;
                world.releasing[slot] = true;
            }
            let piece_s = rows as f64 / 8192.0;
            assert_eq!(rd.piece_s, piece_s, "round {r} piece_s");
            p.after(piece_s, if wins.is_empty() { 0.0 } else { g.window_s });
            let ram_l = world.lengths(false);
            let disk_l = world.lengths(true);
            assert_eq!(rd.rows, p.rows_now, "round {r} rows");
            assert_eq!(rd.debt, p.fair.debt, "round {r} debt");
            assert_eq!(rd.fair_rounds, p.fair.rounds, "round {r} fair rounds");
            assert_eq!(rd.queue, queue, "round {r} queue");
            assert_eq!(
                rd.available,
                world.store.pool.book.available(),
                "round {r} available"
            );
            assert_eq!(rd.ram, ram_l, "round {r} ram");
            assert_eq!(rd.disk, disk_l, "round {r} disk");
        }
        let c = &p.counts;
        let want = |k: &str| *g.counts.get(k).unwrap_or(&0);
        assert_eq!(want("long_waits"), c.long_waits, "long_waits");
        assert_eq!(want("mem_waits"), c.mem_waits, "mem_waits");
        assert_eq!(want("pool_waits"), c.pool_waits, "pool_waits");
        assert_eq!(want("mem_refused"), c.mem_refused, "mem_refused");
        assert_eq!(want("rows_down"), c.rows_down, "rows_down");
        assert_eq!(want("rows_up"), c.rows_up, "rows_up");
        for x in c.rows {
            if x[0] != 0 {
                assert_eq!(
                    want(&format!("rows_{}", x[0])),
                    x[1],
                    "rows_{}",
                    x[0]
                );
            }
        }
        assert!(
            seen_damaged == 1
                && c.pool_waits > 0
                && c.mem_waits > 0
                && c.long_waits > 0
                && c.rows_down > 0
                && snapshots >= 8,
            "damaged {seen_damaged} pool {} mem {} long {} down {} snapshots {snapshots}",
            c.pool_waits,
            c.mem_waits,
            c.long_waits,
            c.rows_down
        );
        Ok(())
    })();
    let _ = std::fs::remove_dir_all(&root);
    result.expect("sched golden replay");
}
