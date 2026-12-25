//! The NVMe tier's host file walks from `zig/src/sessions/disk_test.zig`:
//! whole/delta round-trips, split ranks, restore sink refusal, split
//! reconcile cleanup, fresh serving cleanup, namespace ownership, restart
//! scan refusals and logical charging. The Linux-only platform isolate walk
//! is a direct test here because a safe Rust build rejects the wrapping
//! subtraction instead of panicking.

use super::session_disk::{Blob, Disk, Error, Options, OwnedBlob, WriteSrc};
use super::session_disk_charge::charge;
use super::session_disk_pages::ReadSink;
use super::session_format::{self as format, Head, Seg, SegKind};
use super::session_pagestore::{HostPool, PageStore};
use super::session_pool::{Family, Layout, Pool};
use std::sync::atomic::{AtomicU64, Ordering};

const FAMS: [Family<'static>; 3] = [
    Family { name: "comp.2", ratio: 2, row_bytes: 584, split: true },
    Family { name: "index_k.2", ratio: 2, row_bytes: 132, split: false },
    Family { name: "comp.20", ratio: 1, row_bytes: 584, split: true },
];

static NEXT_ROOT: AtomicU64 = AtomicU64::new(1);

fn temp_root(tag: &str) -> (std::path::PathBuf, String) {
    let root = std::env::temp_dir().join(format!(
        "tf-sessions-{tag}-{}-{}",
        std::process::id(),
        NEXT_ROOT.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&root);
    let text = root.to_string_lossy().into_owned();
    (root, text)
}

/// Fills a page of every family with bytes that name (family, logical page,
/// byte).
fn fill(h: &mut HostPool<'_>, p: &Pool<'_>, logical: u32, pg: u32, salt: u8) {
    for (fi, f) in FAMS.iter().enumerate() {
        if f.split && !p.book.owns(pg) {
            continue;
        }
        let fp = p.book.family_page(*f, pg);
        let v = h.page_of(fi as u32, fp);
        for (i, b) in v.iter_mut().enumerate() {
            *b = (i * 131 + logical as usize * 7 + fi * 29 + salt as usize) as u8;
        }
    }
}

fn family_pages(
    p: &Pool<'_>,
    pages: &[u32],
    first: u32,
    owned_only: bool,
) -> Vec<Vec<u32>> {
    let mut out = Vec::with_capacity(FAMS.len());
    for f in &FAMS {
        let mut list = Vec::new();
        for (pg, k) in pages[first as usize..].iter().zip(first..) {
            if f.split && p.book.world > 1 && owned_only && k % p.book.world != p.book.rank {
                continue;
            }
            list.push(p.book.family_page(*f, *pg));
        }
        out.push(list);
    }
    out
}

fn page_refs(pages: &[Vec<u32>]) -> Vec<&[u32]> {
    pages.iter().map(|v| v.as_slice()).collect()
}

fn round_trip(world: u32, rank: u32) -> Result<(), Error> {
    let (root, root_text) = temp_root(&format!("rt-{world}-{rank}"));
    let result = (|| -> Result<(), Error> {
        let mut p = Pool::init(Layout { families: &FAMS, page: 256 }, 64 * 256, world, rank)
            .expect("pool");
        let mut h = HostPool::init(&p);
        // small chunks so pool segments span many chunks; few staging buffers
        // so the pump waits on the lanes
        let mut d = Disk::open(Options {
            root: &root_text,
            compat: [5; 16],
            rank,
            world,
            chunk: 3 * 74_752,
            staging: 3,
            lanes: 3,
            min_tokens: 1,
            ..Options::default()
        })?;
        let a = p.new_slot(32 * 256).worst("slot");
        let pos: u64 = 9 * 256 + 100;
        p.ensure(a, pos).worst("ensure");
        for (k, pg) in p.slot(a).mapped().iter().copied().enumerate() {
            fill(&mut h, &p, k as u32, pg, 1);
        }
        let ids: Vec<i32> = (0..pos).map(|i| (i as i32) * 3 + 1).collect();
        let blob: Vec<u8> = (0..5000).map(|i| (9 - i % 5) as u8).collect();
        let fp = family_pages(&p, p.slot(a).mapped(), 0, true);
        let mut refs = page_refs(&fp);
        let size = {
            let blobs = [Blob { name: "rings", bytes: &blob }];
            let mut src = WriteSrc {
                key: [1; 16],
                base: None,
                tag: 4,
                kind: 0,
                page: 256,
                pos,
                first_page: 0,
                npages: p.slot(a).len,
                ids: &ids,
                store: &mut h,
                fence: 0,
                families: &FAMS,
                pages: &refs,
                blobs: &blobs,
                measure: 0,
            };
            let size = d.write_file(&mut src).worst("write whole");
            d.register(&src, size).worst("register whole");
            size
        };
        refs.clear();
        // a newer turn stacks a delta on it: pages [9, 14) only (page 9 was
        // partial in the base)
        let pos2: u64 = 13 * 256 + 7;
        p.ensure(a, pos2).worst("ensure2");
        for (k, pg) in p.slot(a).mapped()[9..].iter().copied().enumerate() {
            fill(&mut h, &p, 9 + k as u32, pg, 2);
        }
        let ids2: Vec<i32> = (0..pos2).map(|i| (i as i32) * 3 + 1).collect();
        let fp2 = family_pages(&p, p.slot(a).mapped(), 9, true);
        let refs2 = page_refs(&fp2);
        let size2 = {
            let blobs = [Blob { name: "rings", bytes: &blob[..77] }];
            let mut src2 = WriteSrc {
                key: [2; 16],
                base: Some([1; 16]),
                tag: 4,
                kind: 0,
                page: 256,
                pos: pos2,
                first_page: 9,
                npages: p.slot(a).len,
                ids: &ids2[9 * 256..],
                store: &mut h,
                fence: 0,
                families: &FAMS,
                pages: &refs2,
                blobs: &blobs,
                measure: 0,
            };
            let size2 = d.write_file(&mut src2).worst("write delta");
            d.register(&src2, size2).worst("register delta");
            size2
        };
        assert!(size2 < size);
        assert!(matches!(d.remove([1; 16]), Err(Error::HasDependents)));
        // restore the delta onto other pages through its chain
        let b = p.new_slot(32 * 256).worst("slot b");
        p.ensure(b, pos2).worst("ensure b");
        let ext = d.extents([2; 16]).worst("extents");
        assert_eq!(ext.len(), 2);
        assert_eq!(ext[0].hi, 9);
        let tp = family_pages(&p, p.slot(b).mapped(), 0, false);
        let trefs = page_refs(&tp);
        {
            let mut sink = ReadSink {
                store: &mut h,
                families: &FAMS,
                page: 256,
                world,
                rank,
                pages: &trefs,
            };
            assert!(d.read_file(ext[0], &mut sink, false).worst("read base").is_none());
            let got = d
                .read_file(ext[1], &mut sink, true)
                .worst("read delta")
                .expect("blobs");
            assert_eq!(got.blobs, [OwnedBlob { name: "rings".into(), bytes: blob[..77].to_vec() }]);
        }
        for (&pa, &pb) in p.slot(a).mapped().iter().zip(p.slot(b).mapped()) {
            for (fi, f) in FAMS.iter().enumerate() {
                if f.split && !p.book.owns(pa) {
                    continue;
                }
                let fa = p.book.family_page(*f, pa);
                let fb = p.book.family_page(*f, pb);
                let x = h.page_of(fi as u32, fa).to_vec();
                let y = h.page_of(fi as u32, fb).to_vec();
                assert_eq!(x, y);
            }
        }
        // damage one chunk: the read refuses it before or as its rows land
        let name = Disk::file_name([2; 16], "tfs");
        {
            use std::os::unix::fs::FileExt;
            let f = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(d.dir.path().join(&name))
                .map_err(Error::Io)?;
            let mut one = [0u8; 1];
            f.read_exact_at(&mut one, 3 * 4096 + 100).map_err(Error::Io)?;
            one[0] ^= 0xff;
            f.write_all_at(&one, 3 * 4096 + 100).map_err(Error::Io)?;
        }
        let mut sink = ReadSink {
            store: &mut h,
            families: &FAMS,
            page: 256,
            world,
            rank,
            pages: &trefs,
        };
        assert!(matches!(d.read_file(ext[1], &mut sink, true), Err(Error::ChecksumMismatch)));
        Ok(())
    })();
    let _ = std::fs::remove_dir_all(&root);
    result
}

trait Worst<T> {
    fn worst(self, what: &str) -> T;
}

impl<T, E: std::fmt::Debug> Worst<T> for Result<T, E> {
    fn worst(self, what: &str) -> T {
        self.unwrap_or_else(|e| panic!("{what}: {e:?}"))
    }
}

/// Upstream: `disk_test.zig:118` "whole and delta files round-trip bit for
/// bit (replicated)".
#[test]
fn whole_and_delta_files_round_trip_bit_for_bit_replicated() {
    round_trip(1, 0).worst("round trip");
}

/// Upstream: `disk_test.zig:122` "split ranks write and restore their own
/// pages (rank 0 and 1 of 2)".
#[test]
fn split_ranks_write_and_restore_their_own_pages_rank_0_and_1_of_2() {
    round_trip(2, 0).worst("rank 0");
    round_trip(2, 1).worst("rank 1");
}

/// A restore's sink that refuses every page it is handed.
struct Refusing;

impl PageStore for Refusing {
    fn read(&mut self, _: u32, _: &[u32], _: &mut [u8]) -> Result<(), super::session_pagestore::Error> {
        Err(super::session_pagestore::Error::Backend("Unused".into()))
    }
    fn write(&mut self, _: u32, _: &[u32], _: &[u8]) -> Result<(), super::session_pagestore::Error> {
        Err(super::session_pagestore::Error::Backend("SinkRefused".into()))
    }
    fn copy_page(&mut self, _: u32, _: u32, _: u32) -> Result<(), super::session_pagestore::Error> {
        Err(super::session_pagestore::Error::Backend("Unused".into()))
    }
    fn fence(&mut self) -> Result<u64, super::session_pagestore::Error> {
        Ok(0)
    }
    fn wait_fence(&mut self, _: u64) -> Result<(), super::session_pagestore::Error> {
        Ok(())
    }
    fn publish(&mut self) -> Result<(), super::session_pagestore::Error> {
        Ok(())
    }
}

/// Upstream: `disk_test.zig:146` "a restore its sink refuses mid-stream gives
/// every staging buffer back, and the next restore runs".
#[test]
fn a_restore_its_sink_refuses_mid_stream_gives_every_staging_buffer_back() {
    let (root, root_text) = temp_root("refuse");
    let result = (|| -> Result<(), Error> {
        let mut p = Pool::init(Layout { families: &FAMS, page: 256 }, 64 * 256, 1, 0).worst("pool");
        let mut h = HostPool::init(&p);
        let mut d = Disk::open(Options {
            root: &root_text,
            compat: [4; 16],
            chunk: 3 * 74_752,
            staging: 4,
            lanes: 2,
            min_tokens: 1,
            ..Options::default()
        })?;
        let a = p.new_slot(32 * 256).worst("slot");
        let pos: u64 = 9 * 256 + 100;
        p.ensure(a, pos).worst("ensure");
        for (k, pg) in p.slot(a).mapped().iter().copied().enumerate() {
            fill(&mut h, &p, k as u32, pg, 3);
        }
        let ids: Vec<i32> = (0..pos).map(|i| i as i32).collect();
        let fp = family_pages(&p, p.slot(a).mapped(), 0, true);
        let refs = page_refs(&fp);
        let size = {
            let mut src = WriteSrc {
                key: [3; 16],
                base: None,
                tag: 4,
                kind: 0,
                page: 256,
                pos,
                first_page: 0,
                npages: p.slot(a).len,
                ids: &ids,
                store: &mut h,
                fence: 0,
                families: &FAMS,
                pages: &refs,
                blobs: &[],
                measure: 0,
            };
            let size = d.write_file(&mut src).worst("write");
            d.register(&src, size).worst("register");
            size
        };
        let _ = size;
        let ext = d.extents([3; 16]).worst("extents");
        let b = p.new_slot(32 * 256).worst("slot b");
        p.ensure(b, pos).worst("ensure b");
        let tp = family_pages(&p, p.slot(b).mapped(), 0, false);
        let trefs = page_refs(&tp);
        let mut refusing = Refusing;
        let mut refused = ReadSink {
            store: &mut refusing,
            families: &FAMS,
            page: 256,
            world: 1,
            rank: 0,
            pages: &trefs,
        };
        assert!(matches!(d.read_file(ext[0], &mut refused, false), Err(Error::Io(_))));
        assert_eq!(d.staging.free_count(), d.staging.count());
        let mut sink = ReadSink {
            store: &mut h,
            families: &FAMS,
            page: 256,
            world: 1,
            rank: 0,
            pages: &trefs,
        };
        assert!(d.read_file(ext[0], &mut sink, false).worst("next restore").is_none());
        assert_eq!(d.staging.free_count(), d.staging.count());
        Ok(())
    })();
    let _ = std::fs::remove_dir_all(&root);
    result.worst("refuse walk");
}

/// Upstream: `disk_test.zig:191` "split reconcile cleans temporary files and
/// charges logical bytes matching the park".
#[test]
fn split_reconcile_cleans_temporary_files_and_charges_logical_bytes() {
    let (root, root_text) = temp_root("split");
    let result = (|| -> Result<(), Error> {
        let lay = Layout { page: 256, families: &FAMS };
        let mut p = Pool::init(lay, 8 * 256, 2, 0).worst("pool");
        let mut h = HostPool::init(&p);
        let s = p.new_slot(6 * 256).worst("slot");
        let pos: u32 = 3 * 256 + 17;
        p.ensure(s, u64::from(pos)).worst("ensure");
        let ids: Vec<i32> = (0..pos).map(|i| (i + 1) as i32).collect();
        let fp = family_pages(&p, p.slot(s).mapped(), 0, true);
        let refs = page_refs(&fp);
        let expected_charge;
        {
            let mut d = Disk::open(Options {
                root: &root_text,
                compat: [9; 16],
                world: 2,
                rank: 0,
                ..Options::default()
            })?;
            let size;
            {
                let mut src = WriteSrc {
                    key: [11; 16],
                    base: None,
                    tag: 1,
                    kind: 0,
                    page: 256,
                    pos: u64::from(pos),
                    first_page: 0,
                    npages: p.slot(s).len,
                    ids: &ids,
                    store: &mut h,
                    fence: 0,
                    families: &FAMS,
                    pages: &refs,
                    blobs: &[],
                    measure: 3000,
                };
                size = d.write_file(&mut src).worst("write");
                d.register(&src, size).worst("register");
            }
            expected_charge = d.used;
            assert_ne!(expected_charge, size);
            std::fs::write(d.dir.path().join("interrupted.tmp"), b"x").map_err(Error::Io)?;
        }
        let mut d2 = Disk::open(Options {
            root: &root_text,
            compat: [9; 16],
            world: 2,
            rank: 0,
            fresh_start: false,
            ..Options::default()
        })?;
        assert!(!d2.dir.path().join("interrupted.tmp").exists());
        let mut found = Vec::new();
        d2.scan(&mut found).worst("scan");
        assert_eq!(found.len(), 1);
        assert_eq!(expected_charge, d2.used);
        Ok(())
    })();
    let _ = std::fs::remove_dir_all(&root);
    result.worst("split reconcile walk");
}

/// Upstream: `disk_test.zig:236` "logical charge counts delta pages and
/// bounded measure independently of blob and padded file bytes".
#[test]
fn logical_charge_counts_delta_pages_and_bounded_measure() {
    struct NoStore;
    impl PageStore for NoStore {
        fn read(&mut self, _: u32, _: &[u32], _: &mut [u8]) -> Result<(), super::session_pagestore::Error> {
            Ok(())
        }
        fn write(&mut self, _: u32, _: &[u32], _: &[u8]) -> Result<(), super::session_pagestore::Error> {
            Ok(())
        }
        fn copy_page(&mut self, _: u32, _: u32, _: u32) -> Result<(), super::session_pagestore::Error> {
            Ok(())
        }
        fn fence(&mut self) -> Result<u64, super::session_pagestore::Error> {
            Ok(0)
        }
        fn wait_fence(&mut self, _: u64) -> Result<(), super::session_pagestore::Error> {
            Ok(())
        }
        fn publish(&mut self) -> Result<(), super::session_pagestore::Error> {
            Ok(())
        }
    }
    let mut store = NoStore;
    let ids = [1i32, 2, 3];
    let src = WriteSrc {
        key: [0; 16],
        base: None,
        tag: 0,
        kind: 0,
        page: 64,
        pos: 0,
        first_page: 4,
        npages: 7,
        ids: &ids,
        store: &mut store,
        fence: 0,
        families: &FAMS,
        pages: &[],
        blobs: &[],
        measure: 3000,
    };
    let mut expected: u64 = 3012;
    for f in &FAMS {
        expected += 3 * f.page_bytes(64) / if f.split { 2 } else { 1 };
    }
    assert_eq!(charge(&src, 2, 999_999), expected);
    assert_eq!(charge(&src, 2, 4096), expected);
    assert_eq!(charge(&src, 1, 4096), 4096);
}

/// Upstream: `disk_test.zig:252` "fresh serving starts do not accumulate files
/// from previous processes".
#[test]
fn fresh_serving_starts_do_not_accumulate_files_from_previous_processes() {
    let (root, root_text) = temp_root("fresh");
    let result = (|| -> Result<(), Error> {
        let opts = Options {
            root: &root_text,
            compat: [5; 16],
            rank: 0,
            world: 2,
            fresh_start: true,
            ..Options::default()
        };
        {
            let d = Disk::open(opts)?;
            for i in 0..300 {
                std::fs::write(d.dir.path().join(format!("stale-{i}.tfs")), b"x").worst("stale");
            }
            for name in ["old.tfs", "interrupted.tmp", "keep.txt"] {
                std::fs::write(d.dir.path().join(name), b"x").worst("file");
            }
        }
        let other = Disk::open(Options {
            root: &root_text,
            compat: [5; 16],
            rank: 1,
            world: 2,
            ..Options::default()
        })?;
        std::fs::write(other.dir.path().join("peer.tfs"), b"x").worst("peer");
        let foreign = Disk::open(Options {
            root: &root_text,
            compat: [6; 16],
            ..Options::default()
        })?;
        std::fs::write(foreign.dir.path().join("foreign.tfs"), b"x").worst("foreign");
        let reopened = Disk::open(opts)?;
        assert!(!reopened.dir.path().join("old.tfs").exists());
        assert!(!reopened.dir.path().join("interrupted.tmp").exists());
        for entry in std::fs::read_dir(reopened.dir.path()).worst("read_dir") {
            let name = entry.worst("entry").file_name().to_string_lossy().into_owned();
            assert!(!name.ends_with(".tfs"));
            assert!(!name.ends_with(".tmp"));
        }
        assert!(reopened.dir.path().join("keep.txt").exists());
        assert!(other.dir.path().join("peer.tfs").exists());
        assert!(foreign.dir.path().join("foreign.tfs").exists());
        Ok(())
    })();
    let _ = std::fs::remove_dir_all(&root);
    result.worst("fresh walk");
}

/// Upstream: `disk_test.zig:302` "fresh namespace has one owner and an active
/// owner prevents cleanup".
#[test]
fn fresh_namespace_has_one_owner_and_an_active_owner_prevents_cleanup() {
    let (root, root_text) = temp_root("owner");
    let result = (|| -> Result<(), Error> {
        let opts = Options {
            root: &root_text,
            compat: [3; 16],
            fresh_start: true,
            ..Options::default()
        };
        let owner = Disk::open(opts)?;
        std::fs::write(owner.dir.path().join("active.tfs"), b"x").worst("active");
        assert!(matches!(Disk::open(opts), Err(Error::Namespace(_))));
        assert!(owner.dir.path().join("active.tfs").exists());
        Ok(())
    })();
    let _ = std::fs::remove_dir_all(&root);
    result.worst("owner walk");
}

/// Upstream: `disk_test.zig:367` "a restart file whose position is below its
/// first page is refused, not counted by a length that wraps".
#[test]
fn a_restart_file_whose_position_is_below_its_first_page_is_refused() {
    let (root, root_text) = temp_root("scan-back");
    let result = (|| -> Result<(), Error> {
        let mut d = Disk::open(Options {
            root: &root_text,
            compat: [4; 16],
            ..Options::default()
        })?;
        let key = [7u8; 16];
        let head = Head {
            key,
            compat: [4; 16],
            tag: 1,
            kind: 0,
            page: 256,
            world: 1,
            rank: 0,
            first_page: 1,
            npages: 1,
            pos: 0,
            ..Head::default()
        };
        let mut l = format::Layout::build(
            head,
            &[Seg {
                name: format::seg_name(b"ids"),
                kind: SegKind::IDS,
                family: 0,
                nbytes: 0,
                chunk: 4096,
                ..Seg::default()
            }],
        )
        .worst("layout");
        let mut buf = [0u8; 4096];
        l.encode(&mut buf);
        std::fs::write(d.dir.path().join(Disk::file_name(key, "tfs")), buf).worst("write");
        let mut found = Vec::new();
        d.scan(&mut found).worst("scan");
        assert_eq!(found.len(), 0);
        assert_eq!(d.stats.bad, 1);
        Ok(())
    })();
    let _ = std::fs::remove_dir_all(&root);
    result.worst("scan backwards");
}

/// Upstream: `disk_test.zig:371` "a restart keeps an older format's file byte
/// for byte and still deletes a damaged one".
#[test]
fn a_restart_keeps_an_older_formats_file_and_deletes_a_damaged_one() {
    let (root, root_text) = temp_root("old-format");
    let result = (|| -> Result<(), Error> {
        let mut d = Disk::open(Options {
            root: &root_text,
            compat: [4; 16],
            ..Options::default()
        })?;
        let old_key = [7u8; 16];
        let head = Head {
            key: old_key,
            compat: [4; 16],
            tag: 1,
            kind: 0,
            page: 256,
            world: 1,
            rank: 0,
            first_page: 0,
            npages: 1,
            pos: 0,
            ..Head::default()
        };
        let mut l = format::Layout::build(
            head,
            &[Seg {
                name: format::seg_name(b"ids"),
                kind: SegKind::IDS,
                family: 0,
                nbytes: 0,
                chunk: 4096,
                ..Seg::default()
            }],
        )
        .worst("layout");
        let mut old = [0u8; 4096];
        l.encode(&mut old);
        // the header a version-2 build wrote: same magic, version 2
        old[8..12].copy_from_slice(&2u32.to_le_bytes());
        let old_name = Disk::file_name(old_key, "tfs");
        let bad_name = Disk::file_name([8u8; 16], "tfs");
        std::fs::write(d.dir.path().join(&old_name), old).worst("old write");
        std::fs::write(d.dir.path().join(&bad_name), b"not a session file").worst("bad write");
        let mut found = Vec::new();
        d.scan(&mut found).worst("scan");
        assert_eq!(found.len(), 0);
        assert_eq!(d.stats.old_format, 1);
        assert_eq!(d.stats.bad, 1);
        assert_eq!(std::fs::read(d.dir.path().join(&old_name)).worst("old read"), old);
        assert!(!d.dir.path().join(&bad_name).exists());
        Ok(())
    })();
    let _ = std::fs::remove_dir_all(&root);
    result.worst("old format walk");
}
