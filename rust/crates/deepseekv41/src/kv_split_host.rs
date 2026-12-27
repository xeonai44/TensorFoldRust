//! Host tests from `zig/src/families/deepseek_v41/kv/split_test.zig` (327
//! lines): split KV's exchange on in-process host ranks over the fabric host
//! collective and `kv_split::HostMemory`, with every row read after the
//! exchange matching the replicated pool's. Random selections use a
//! deterministic SplitMix64 replica of the upstream PRNG's distribution (the
//! tests check the replicated values, not a fixed PRNG stream).

#![cfg(test)]

use std::collections::HashMap;

use tensorfold_core::session_pagestore::HostPool;
use tensorfold_core::session_pool::{Family, Layout, Pool};
use tensorfold_fabric::tp::host::{self, BodyError, Options};

use crate::kv_split::{
    self, Compact, Dedup, DenseArgs, Exchange, HistArgs, HostMemory, PackArgs, UnionIn,
};

const PAGE: u32 = 64;
const RB: u32 = 40;
const PSH: u32 = 5;
const PTS: u32 = 24;
const K: usize = 512;

const FAMS1: [Family<'static>; 1] = [Family {
    name: "comp.2",
    ratio: 2,
    row_bytes: RB,
    split: true,
}];

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Rng {
        Rng(seed ^ 0x9e37_79b9_7f4a_7c15)
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u32) -> u32 {
        if n == 0 {
            0
        } else {
            (self.next() % u64::from(n)) as u32
        }
    }
}

fn be(e: impl std::fmt::Display) -> BodyError {
    e.to_string().into()
}

/// The replicated pool's row `t` of slot `s` (`split_test.zig:15  fn value`).
fn value(s: usize, t: usize, i: usize) -> u8 {
    (s.wrapping_mul(61)
        .wrapping_add(t.wrapping_mul(7))
        .wrapping_add(i.wrapping_mul(3))
        .wrapping_add(1)) as u8
}

/// `split_test.zig:22  const Ctx`.
struct Ctx {
    seed: u64,
}

fn fill_family0(
    host: &mut HostPool<'static>,
    pool: &Pool<'static>,
    lens: &[u64; 3],
    page: u32,
) {
    for (si, &n) in lens.iter().enumerate() {
        let _ = n;
        let mapped = pool.slot(si as u32).mapped().to_vec();
        for (k, &pg) in mapped.iter().enumerate() {
            if !pool.book.owns(pg) {
                continue;
            }
            let lp = pool.book.local_page(pg);
            let rows = (page / 2) as usize;
            let v = host.page_of(0, lp);
            for r in 0..rows {
                for i in 0..RB as usize {
                    v[r * RB as usize + i] = value(si, k * rows + r, i);
                }
            }
        }
    }
}

/// Mirrors `split_test.zig:21  fn rank` for the dense row-mode and capped
/// union host exchanges.
fn rank(comm: tensorfold_fabric::tp::collective::Collective, me: u32, ctx: &Ctx) -> Result<(), BodyError> {
    let world = comm.world();
    let mut pool = Pool::init(
        Layout {
            families: &FAMS1,
            page: PAGE,
        },
        u64::from(world) * 32 * u64::from(PAGE),
        world,
        me,
    )
    .map_err(be)?;
    let mut host = HostPool::init(&pool);
    let lens: [u64; 3] = [
        11 * u64::from(PAGE) + 5,
        3 * u64::from(PAGE),
        17 * u64::from(PAGE) + 40,
    ];
    for &n in &lens {
        let id = pool.new_slot(24 * u64::from(PAGE)).map_err(be)?;
        pool.ensure(id, n).map_err(be)?;
    }
    fill_family0(&mut host, &pool, &lens, PAGE);
    let pts = PTS;
    let mut tables = vec![0i32; 3 * pts as usize];
    for si in 0..3u32 {
        for k in 0..pts {
            tables[si as usize * pts as usize + k as usize] =
                pool.slot(si).local_table_at(&pool.book, k) as i32;
        }
    }
    let base = host.tensors[0].clone();
    let mut rng = Rng::new(ctx.seed);
    let ex = kv_split::Exchange::init(comm, Compact::Off).map_err(be)?;

    // dense, row mode: 6 rows over 3 slots, 16 entries each, some -1
    let r = 6usize;
    let k = 16usize;
    let mut rslot = vec![0i32; r];
    for (row, s) in rslot.iter_mut().enumerate() {
        *s = (row % 3) as i32;
    }
    let mut sel = vec![0i32; r * k];
    for (i, t) in sel.iter_mut().enumerate() {
        let rows = (lens[rslot[i / k] as usize] / 2) as u32;
        *t = if rng.below(8) == 0 {
            -1
        } else {
            rng.below(rows) as i32
        };
    }
    let n = r * k;
    let mut mem = HostMemory {
        base: base.clone(),
        table: tables.clone(),
        sel: sel.clone(),
        rslot: rslot.clone(),
        send: vec![0u8; n * RB as usize],
        ..HostMemory::default()
    };
    let mut recv = vec![0u8; world as usize * n * RB as usize];
    let da = DenseArgs {
        rows: r as u32,
        k: k as u32,
        pts,
        rslot: 1,
        psh: PSH,
        row_bytes: RB,
        world,
        ..DenseArgs::default()
    };
    ex.dense(&mut mem, da, &mut recv, 0).map_err(be)?;
    for (i, &t) in sel.iter().enumerate() {
        if t < 0 {
            assert_eq!(-1, mem.tok[i]);
            continue;
        }
        let o = mem.tok[i] as usize;
        let row = &recv[o * RB as usize..][..RB as usize];
        let s = rslot[i / k] as usize;
        for (j, &b) in row.iter().enumerate() {
            assert_eq!(value(s, t as usize, j), b);
        }
    }

    // union over a 40-row prefill segment of slot 2, with a cap that splits it into blocks
    let s = 40usize;
    let mut useg = vec![0i32; s * k];
    for t in &mut useg {
        *t = if rng.below(10) == 0 {
            -1
        } else {
            rng.below((lens[2] / 2) as u32) as i32
        };
    }
    let table2: Vec<u32> = (0..pts)
        .map(|k| pool.slot(2).local_table_at(&pool.book, k))
        .collect();
    let blocks = kv_split::plan_union(UnionIn {
        sel: &useg,
        k: k as u32,
        table: &table2,
        psh: PSH,
        world,
        rank: me,
        row_bytes: RB,
        cap: 3 * 120 * u64::from(RB),
    })
    .map_err(be)?;
    assert!(blocks.len() > 1);
    for blk in &blocks {
        mem.send = vec![0u8; blk.m as usize * RB as usize];
        let mut r2 = vec![0u8; world as usize * blk.m as usize * RB as usize];
        ex.union_block(&mut mem, &blk.phys, RB, blk.m, &mut r2, 0)
            .map_err(be)?;
        for (&t, o) in useg[blk.a as usize * k..blk.b as usize * k]
            .iter()
            .zip(&blk.tokens)
        {
            if t < 0 {
                continue;
            }
            let row = &r2[*o as usize * RB as usize..][..RB as usize];
            for (j, &b) in row.iter().enumerate() {
                assert_eq!(value(2, t as usize, j), b);
            }
        }
    }
    Ok(())
}

/// Mirrors `split_test.zig:100` test "split == replicated: dense row-mode and
/// capped union exchanges on two and three ranks".
#[test]
fn split_equals_replicated_dense_row_mode_and_capped_union() {
    for world in [2u32, 3] {
        for seed in [1u64, 2, 3] {
            host::run(world, Ctx { seed }, rank).expect("host run");
        }
    }
}

// -- packed (TF_DSV41_KV_SPLIT_COMPACT): packed == dense == replicated behind every token, on 2 and 3 ranks ---------

const PFAMS: [Family<'static>; 2] = [
    Family {
        name: "comp.2",
        ratio: 2,
        row_bytes: RB,
        split: true,
    },
    Family {
        name: "comp.1",
        ratio: 1,
        row_bytes: RB,
        split: true,
    },
];

/// The replicated row of family `f`, slot `s`, row `t` (`split_test.zig:114  fn pvalue`).
fn pvalue(f: usize, s: usize, t: usize, i: usize) -> u8 {
    (f.wrapping_mul(101)
        .wrapping_add(s.wrapping_mul(61))
        .wrapping_add(t.wrapping_mul(7))
        .wrapping_add(i.wrapping_mul(3))
        .wrapping_add(1)) as u8
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Random,
    OneOwner,
    Padded,
}

struct PCtx {
    seed: u64,
    refuse: u32,
}

#[allow(clippy::too_many_arguments)]
fn dedup_check(
    x0: Exchange,
    pa0: PackArgs,
    base: &[u8],
    table: &[i32],
    sel: &[i32],
    rslot: &[i32],
    fi: usize,
    k: u32,
    psh: u32,
    rows_key: u64,
    world: u32,
) -> Result<(), BodyError> {
    let n = sel.len();
    let map_rows = 3 * rows_key;
    let mut mem = HostMemory {
        base: base.to_vec(),
        table: table.to_vec(),
        sel: sel.to_vec(),
        rslot: rslot.to_vec(),
        send: vec![0u8; n * RB as usize],
        map: vec![i32::MAX; map_rows as usize],
        ..HostMemory::default()
    };
    let mut x = x0;
    x.dedup = Some(Dedup {
        map: 0,
        map_rows,
        first: 0,
        place: 0,
        bcnt: 0,
        entries: n as u64,
        slots: 3,
    });
    let mut recv = vec![0xEEu8; world as usize * n * RB as usize];
    x.window(&mut mem, pa0, &mut recv, 0).map_err(be)?;
    let mut seen: HashMap<u64, i32> = HashMap::new();
    let mut unique = [0u32; kv_split::MAX_WORLD];
    for (i, &t) in sel.iter().enumerate() {
        let o = mem.tok[i];
        if t < 0 {
            assert_eq!(-1, o);
            continue;
        }
        let s = rslot[i / k as usize] as u64;
        let key = s * rows_key + t as u64;
        if let Some(&prev) = seen.get(&key) {
            assert_eq!(prev, o);
        } else {
            seen.insert(key, o);
            unique[kv_split::owner_of(t as u32, psh, world) as usize] += 1;
        }
        let rb = RB as usize;
        let row = &recv[o as usize * rb..][..rb];
        for (j, &b) in row.iter().enumerate() {
            assert_eq!(pvalue(fi, s as usize, t as usize, j), b);
        }
    }
    for (o, &u) in unique.iter().enumerate().take(world as usize) {
        assert_eq!((u * RB) as i32, mem.lens[o]);
    }
    assert!(mem.map.iter().all(|&m| m == i32::MAX));
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn history_check(
    ex: &Exchange,
    rng: &mut Rng,
    base: &[u8],
    table: &[i32],
    fi: usize,
    si: usize,
    psh: u32,
    rows: u32,
    pages: u32,
    world: u32,
    me: u32,
) -> Result<(), BodyError> {
    let r = 40usize;
    let k = 16usize;
    let sel: Vec<i32> = (0..r * k)
        .map(|_| {
            if rng.below(9) == 0 {
                -1
            } else {
                rng.below(rows) as i32
            }
        })
        .collect();
    let m = kv_split::history_rows(pages, psh, world);
    let mut most = 0u32;
    for o in 0..world {
        most = most.max(((pages + world - 1 - o) / world) << psh);
    }
    assert_eq!(most, m);
    let mut mem = HostMemory {
        base: base.to_vec(),
        table: table.to_vec(),
        sel: sel.clone(),
        send: vec![0u8; m as usize * RB as usize],
        ..HostMemory::default()
    };
    let mut recv = vec![0u8; world as usize * m as usize * RB as usize];
    let args = HistArgs {
        rows: r as u32,
        k: k as u32,
        pages,
        psh,
        rank: me,
        world,
        m,
        row_bytes: RB,
        ..HistArgs::default()
    };
    ex.history(&mut mem, args, &mut recv, 0).map_err(be)?;
    for (i, &t) in sel.iter().enumerate() {
        let o = mem.tok[i];
        if t < 0 {
            assert_eq!(-1, o);
            continue;
        }
        let u = t as u32;
        let own = kv_split::owner_of(u, psh, world);
        assert!(o >= (own * m) as i32 && o < ((own + 1) * m) as i32);
        let rb = RB as usize;
        let row = &recv[o as usize * rb..][..rb];
        for (j, &b) in row.iter().enumerate() {
            assert_eq!(pvalue(fi, si, u as usize, j), b);
        }
    }
    Ok(())
}

/// Mirrors `split_test.zig:122  fn packedRank`.
fn packed_rank(
    comm: tensorfold_fabric::tp::collective::Collective,
    me: u32,
    ctx: &PCtx,
) -> Result<(), BodyError> {
    let world = comm.world();
    let mut pool = Pool::init(
        Layout {
            families: &PFAMS,
            page: PAGE,
        },
        96 * u64::from(PAGE),
        world,
        me,
    )
    .map_err(be)?;
    let mut host = HostPool::init(&pool);
    let lens: [u64; 3] = [
        11 * u64::from(PAGE) + 5,
        3 * u64::from(PAGE),
        17 * u64::from(PAGE) + 40,
    ];
    for &n in &lens {
        let id = pool.new_slot(24 * u64::from(PAGE)).map_err(be)?;
        pool.ensure(id, n).map_err(be)?;
    }
    for (fi, f) in PFAMS.iter().enumerate() {
        let per = (PAGE / f.ratio) as usize;
        for si in 0..3 {
            let mapped = pool.slot(si as u32).mapped().to_vec();
            for (k, &pg) in mapped.iter().enumerate() {
                if !pool.book.owns(pg) {
                    continue;
                }
                let lp = pool.book.local_page(pg);
                let v = host.page_of(fi as u32, lp);
                for r in 0..per {
                    for i in 0..RB as usize {
                        v[r * RB as usize + i] = pvalue(fi, si, k * per + r, i);
                    }
                }
            }
        }
    }
    let pts = PTS;
    let mut tables = vec![0i32; 3 * pts as usize];
    for si in 0..3u32 {
        for k in 0..pts {
            tables[si as usize * pts as usize + k as usize] =
                pool.slot(si).local_table_at(&pool.book, k) as i32;
        }
    }
    let bases: Vec<Vec<u8>> = (0..2).map(|fi| host.tensors[fi].clone()).collect();
    let off = Exchange::init(comm, Compact::Off).map_err(be)?;
    let on = Exchange::init(comm, Compact::On).map_err(be)?;
    let force = Exchange::init(comm, Compact::Force).map_err(be)?;
    assert!(!off.packs(4096));
    assert_eq!(ctx.refuse == 0, on.var_ok);
    assert_eq!(ctx.refuse == 0, on.packs(4096));
    assert!(force.packs(4096));
    let mut rng = Rng::new(ctx.seed);
    for (fi, f) in PFAMS.iter().enumerate() {
        let per = PAGE / f.ratio;
        let fpsh = per.trailing_zeros();
        for r in [1u32, 6, 16] {
            for kind in [Kind::Random, Kind::OneOwner, Kind::Padded] {
                let n = r as usize * K;
                let mut rslot = vec![0i32; r as usize];
                for (row, s) in rslot.iter_mut().enumerate() {
                    *s = ((row + fi) % 3) as i32;
                }
                let one = rng.below(world);
                let mut sel = vec![0i32; n];
                for (i, t) in sel.iter_mut().enumerate() {
                    let rows = (lens[rslot[i / K] as usize] / u64::from(f.ratio)) as u32;
                    *t = match kind {
                        Kind::Random => {
                            if rng.below(8) == 0 {
                                -1
                            } else {
                                rng.below(rows) as i32
                            }
                        }
                        Kind::OneOwner => {
                            let pages = rows.div_ceil(per);
                            if one >= pages {
                                -1
                            } else {
                                let kpage = one + world * rng.below((pages - one).div_ceil(world));
                                let row = kpage * per + rng.below(per);
                                if row < rows {
                                    row as i32
                                } else {
                                    -1
                                }
                            }
                        }
                        Kind::Padded => {
                            if (i % K) >= ((i / K) * 29) % K {
                                -1
                            } else {
                                rng.below(rows) as i32
                            }
                        }
                    };
                }
                let mut dense_mem = HostMemory {
                    base: bases[fi].clone(),
                    table: tables.clone(),
                    sel: sel.clone(),
                    rslot: rslot.clone(),
                    send: vec![0u8; n * RB as usize],
                    ..HostMemory::default()
                };
                let da = DenseArgs {
                    rows: r,
                    k: K as u32,
                    pts,
                    rslot: 1,
                    psh: fpsh,
                    row_bytes: RB,
                    world,
                    ..DenseArgs::default()
                };
                let mut recv_d = vec![0u8; world as usize * n * RB as usize];
                force.dense(&mut dense_mem, da, &mut recv_d, 0).map_err(be)?;
                let mut packed_mem = HostMemory {
                    base: bases[fi].clone(),
                    table: tables.clone(),
                    sel: sel.clone(),
                    rslot: rslot.clone(),
                    send: vec![0u8; n * RB as usize],
                    lens: vec![-7; world as usize],
                    ..HostMemory::default()
                };
                let mut recv_p = vec![0xEEu8; world as usize * n * RB as usize];
                let pa = PackArgs::of(da, me, 0);
                if kind == Kind::Padded {
                    force
                        .window(&mut packed_mem, pa, &mut recv_p, 0)
                        .map_err(be)?;
                } else {
                    force
                        .dense_packed(&mut packed_mem, pa, &mut recv_p, 0)
                        .map_err(be)?;
                }
                let mut count = [0u32; kv_split::MAX_WORLD];
                for (i, &t) in sel.iter().enumerate() {
                    let od = dense_mem.tok[i];
                    let op = packed_mem.tok[i];
                    if t < 0 {
                        assert_eq!(-1, od);
                        assert_eq!(-1, op);
                        continue;
                    }
                    let o = kv_split::owner_of(t as u32, fpsh, world);
                    assert_eq!((o * n as u32 + count[o as usize]) as i32, op);
                    count[o as usize] += 1;
                    let rb = RB as usize;
                    let rd = &recv_d[od as usize * rb..][..rb];
                    let rp = &recv_p[op as usize * rb..][..rb];
                    let s = rslot[i / K] as usize;
                    for j in 0..rb {
                        let want = pvalue(fi, s, t as usize, j);
                        assert_eq!(want, rd[j]);
                        assert_eq!(want, rp[j]);
                    }
                }
                for (o, &c) in count.iter().enumerate().take(world as usize) {
                    assert_eq!((c * RB) as i32, packed_mem.lens[o]);
                }
                if kind == Kind::OneOwner {
                    for (o, &len) in packed_mem.lens.iter().enumerate() {
                        if o != one as usize {
                            assert_eq!(0, len);
                        }
                    }
                }
                dedup_check(
                    force,
                    pa,
                    &bases[fi],
                    &tables,
                    &sel,
                    &rslot,
                    fi,
                    K as u32,
                    fpsh,
                    u64::from(pts) * u64::from(per),
                    world,
                )?;
            }
        }
    }
    // TF_DSV41_KV_SPLIT_HISTORY: a one-slot union by history, every family and slot
    for (fi, f) in PFAMS.iter().enumerate() {
        for si in 0..3usize {
            let per = PAGE / f.ratio;
            let psh = per.trailing_zeros();
            let rows = (lens[si] / u64::from(f.ratio)) as u32;
            let pages = pool.slot(si as u32).len;
            let table = &tables[si * pts as usize..][..pts as usize];
            history_check(
                &force,
                &mut rng,
                &bases[fi],
                table,
                fi,
                si,
                psh,
                rows,
                pages,
                world,
                me,
            )?;
        }
    }
    Ok(())
}

/// Mirrors `split_test.zig:311` test "packed == dedup == dense == replicated,
/// history union: 1 / 6 / 16 rows x K 512, ratio 2 and 1, W 2 and 3".
#[test]
fn split_packed_dedup_dense_replicated_and_history_union() {
    for seed in [1u64, 2] {
        host::run(
            2,
            PCtx {
                seed,
                refuse: 0,
            },
            packed_rank,
        )
        .expect("host run");
        host::run(
            3,
            PCtx {
                seed,
                refuse: 0,
            },
            packed_rank,
        )
        .expect("host run");
    }
    host::run_with(
        2,
        Options { var_refuse: 1 },
        PCtx { seed: 3, refuse: 1 },
        packed_rank,
    )
    .expect("host run with refused var lengths");
    host::run_with(
        2,
        Options { var_refuse: 2 },
        PCtx { seed: 3, refuse: 1 },
        packed_rank,
    )
    .expect("host run with the second rank refusing var lengths");
}


/// Port-added: dedup coverage negatives, dedup fallback in `window`, `On`
/// with agreed lengths, `Off` with dedup present, and single-table rows.
#[test]
fn split_window_dedup_coverage_and_single_table_mode() {
    // Dedup::covers refuses short entries, a short map, rslot 0 and zero rows.
    let pa = PackArgs {
        rows: 1,
        k: 2,
        pts: 2,
        rslot: 1,
        psh: 1,
        ..PackArgs::default()
    };
    let full = Dedup {
        map_rows: 12,
        entries: 2,
        slots: 3,
        ..Dedup::default()
    };
    assert!(full.covers(&pa));
    assert!(!Dedup { entries: 1, ..full }.covers(&pa));
    assert!(!Dedup { map_rows: 11, ..full }.covers(&pa));
    assert!(!full.covers(&PackArgs { rslot: 0, ..pa }));
    assert!(!full.covers(&PackArgs { rows: 0, ..pa }));

    host::run(1, (), |comm, _me, _| {
        let base: Vec<u8> = (0..64u8).collect();
        let make = || HostMemory {
            base: base.clone(),
            table: vec![0, 1],
            sel: vec![0, 2],
            rslot: vec![9], // ignored: both records carry a.rslot == 0
            send: vec![0; 2 * 4],
            map: vec![i32::MAX; 12],
            ..HostMemory::default()
        };
        let da = DenseArgs {
            rows: 1,
            k: 2,
            pts: 2,
            rslot: 0,
            psh: 1,
            row_bytes: 4,
            world: 1,
            ..DenseArgs::default()
        };
        let pa = PackArgs::of(da, 0, 0);
        let on = Exchange::init(comm, Compact::On).expect("on");
        assert!(on.var_ok);
        assert!(on.packs(8));
        // dedup covers false: window falls back to densePacked
        let mut fallback = on;
        fallback.dedup = Some(Dedup { entries: 0, ..full });
        let mut mem = make();
        let mut recv = vec![0u8; 8];
        fallback.window(&mut mem, pa, &mut recv, 0).expect("fallback");
        assert_eq!(mem.tok, [0, 1]);
        assert_eq!(mem.lens, [8]);
        assert_eq!(&recv[0..4], &base[0..4]);
        assert_eq!(&recv[4..8], &base[8..12]);
        // dedup covers true: window runs the deduplicated pack and resets the map
        let mut covered = on;
        covered.dedup = Some(Dedup {
            slots: 1,
            ..full
        });
        let mut mem = make();
        let mut recv = vec![0u8; 8];
        covered.window(&mut mem, pa, &mut recv, 0).expect("dedup");
        assert_eq!(mem.tok, [0, 1]);
        assert_eq!(mem.lens, [8]);
        assert_eq!(&recv[0..4], &base[0..4]);
        assert_eq!(&recv[4..8], &base[8..12]);
        assert!(mem.map.iter().all(|&m| m == i32::MAX));
        // Off with dedup present stays dense and still releases its rows
        let off = Exchange::init(comm, Compact::Off).expect("off");
        assert!(!off.packs(8));
        let mut mem = make();
        let mut recv = vec![0u8; 8];
        off.window(&mut mem, pa, &mut recv, 0).expect("dense");
        assert_eq!(mem.tok, [0, 1]);
        assert_eq!(&recv[0..4], &base[0..4]);
        assert_eq!(&recv[4..8], &base[8..12]);
        Ok(())
    })
    .expect("host run");
}
