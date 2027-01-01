//! World-three (3-way output-group) planning and rank-file host walks from
//! `world3_test.zig`.
//!
//! Upstream file: `zig/src/families/deepseek_v41/world3_test.zig` (476 lines,
//! 5 walks). The fixture pack is synthesized in-test exactly like upstream's
//! `writePack` (tiny header plus deterministic 16-bit payload with bit 14
//! clear), so no external fixture is copied or read.
//!
//! Labelled adaptations:
//! - `world3_test.zig:210` ("other uneven worlds and every serving path are
//!   still refused") also calls the unported `block.emit` emitter for its last
//!   three refusals; only the `plan.build`, `block_admission.serving` and
//!   `block_admission.native_prefill` host assertions are mirrored here.
//! - Temporary directories are created under `std::env::temp_dir()` with a
//!   process/timestamp suffix (Zig's `testing.tmpDir`), and SHA-256 digests
//!   format lowercase hex explicitly (Zig's `bytesToHex`).
//! - `prepared::Key` owns its `blocks` vector; `prepared::Cache` stores the
//!   same content as Zig and the pinned rank-file digests below are upstream's
//!   exact bytes.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use sha2::{Digest as _, Sha256};
use tensorfold_core::exl3_layout::{LayoutKind, Part, Span};

use crate::block_admission;
use crate::config::Config;
use crate::named::{Builder, Named};
use crate::names::{Proj, Slice};
use crate::pack::Pack;
use crate::partition::{self, Error as PartitionError};
use crate::plan::{self, Plan};
use crate::prepared;

/// `eightGroups`: tiny() with the default's eight output groups and whole
/// blocks for every world here (`world3_test.zig:19`).
fn eight_groups() -> Config {
    let mut c = Config::tiny();
    c.vocab = 640;
    c.heads = 8;
    c.head_dim = 128;
    c.o_groups = 8;
    c.expert_width = 768;
    c
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "tf-dsv41-world3-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// `writePack`: a pack for `c` on disk; bit 14 of each 16-bit word stays
/// clear, so every element is finite in F32, BF16 and F16
/// (`world3_test.zig:28`).
fn write_pack(dir: &Path, c: &Config) -> u64 {
    let (json, n) = crate::host_test::tiny_pack_widths(c, "", "", None);
    let mut payload = vec![0u8; n as usize];
    let mut word: u32 = 0x9e37_79b9;
    for i in 0..payload.len() / 2 {
        word = (word ^ (i as u32)).wrapping_mul(0x0100_0193);
        let half = ((word >> 16) & 0xbfff) as u16;
        payload[2 * i..2 * i + 2].copy_from_slice(&half.to_le_bytes());
    }
    let mut file = Vec::with_capacity(8 + json.len() + payload.len());
    file.extend_from_slice(&(json.len() as u64).to_le_bytes());
    file.extend_from_slice(json.as_bytes());
    file.extend_from_slice(&payload);
    std::fs::write(dir.join("model.safetensors"), file).unwrap();
    n
}

/// Adds the named file's tag and bytes to `h` (`world3_test.zig:52`).
fn hash_file(root: &Path, tag: &str, h: &mut Sha256) {
    let bytes = std::fs::read(root.join(format!("{tag}.bin"))).unwrap();
    h.update(tag.as_bytes());
    h.update(&bytes);
}

/// `keyOf` (`world3_test.zig:63`).
fn key_of(c: &Config, rank: u32, world: u32) -> prepared::Key {
    prepared::Key {
        rank,
        world,
        o_groups: c.o_groups,
        blocks: Vec::new(),
        dspark: true,
    }
}

/// Every rank's files as the loader writes them, a block at a time and then
/// the model-level tensors, as one digest (`world3_test.zig:69`).
fn rank_files(root: &Path, pack: &Pack, c: &Config, world: u32) -> String {
    let mut h = Sha256::new();
    for r in 0..world {
        let rank = r;
        let pl = plan::build(
            c,
            pack,
            &plan::Options {
                rank,
                world,
                ..plan::Options::default()
            },
        )
        .unwrap();
        let mut cache =
            prepared::Cache::open(root, [0u8; 32], &key_of(c, rank, world), true, false).unwrap();
        for (i, l) in pl.layers.iter().enumerate() {
            let mut b = Builder::new(pack);
            b.layer(l, c.o_groups, rank, world).unwrap();
            let tag = format!("L{i}");
            cache.put(&b, &tag).unwrap();
            hash_file(&cache.root, &tag, &mut h);
        }
        let mut b = Builder::new(pack);
        b.top(&pl).unwrap();
        b.dspark(&pl).unwrap();
        cache.put(&b, "top").unwrap();
        hash_file(&cache.root, "top", &mut h);
    }
    let digest = h.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        hex.push_str(&format!("{b:02x}"));
    }
    hex
}

/// A pack of the default configuration's headers, no payload
/// (`world3_test.zig:166`).
fn default_pack(c: &Config) -> Pack {
    let header = crate::host_test::tiny_pack(c, "", "");
    let mut p = Pack::new();
    p.add_header("model.safetensors", &header, u64::MAX)
        .unwrap();
    p
}

/// Mirrors `world3_test.zig:125  test "worlds one, two and four: rank files
/// keep their main bytes"`.
#[test]
fn worlds_one_two_and_four_rank_files_keep_their_main_bytes() {
    let c = eight_groups();
    let tmp = temp_dir("files");
    write_pack(&tmp, &c);
    let root = tmp.join("prepared");
    let pack = Pack::open(&tmp).unwrap();
    let pins = [
        (
            1u32,
            "93c42adbc0adb4e50036c743613c41cc7be72d17b38f1061e2912ec787ac85c6",
        ),
        (
            2u32,
            "54a3f8703840a210c409b673e96f4acfb665abba13c344aa62cb197b98376442",
        ),
        (
            4u32,
            "272a15e624d30215336f243f6789a62b6fdb2029680e78f701b63d9cbde74bcb",
        ),
    ];
    for (world, hex) in pins {
        assert_eq!(hex, rank_files(&root, &pack, &c, world));
    }
    std::fs::remove_dir_all(&tmp).unwrap();
}

/// Mirrors `world3_test.zig:152  test "world three: whole output groups set
/// the head split, and other widths keep whole blocks"`.
#[test]
fn world_three_whole_output_groups_set_the_head_split_and_other_widths_keep_whole_blocks() {
    let c = Config::default();
    let first = [0u32, 3, 6];
    let groups = [3u32, 3, 2];
    let heads = [24u32, 24, 16];
    let vocab = [337 * 128, 337 * 128, 336 * 128];
    for rank in 0..3usize {
        let g = partition::output_groups(c.o_groups, rank, 3).unwrap();
        assert_eq!(first[rank], g.lo);
        assert_eq!(groups[rank], g.len);
        assert_eq!(
            heads[rank],
            partition::output_share(c.heads, c.o_groups, rank, 3)
                .unwrap()
                .len
        );
        assert_eq!(
            heads[rank] * c.head_dim,
            partition::output_share(c.heads * c.head_dim, c.o_groups, rank, 3)
                .unwrap()
                .len
        );
        assert_eq!(
            groups[rank] * c.o_lora,
            partition::output_share(c.o_groups * c.o_lora, c.o_groups, rank, 3)
                .unwrap()
                .len
        );
        assert_eq!(768, partition::share(c.expert_width, rank, 3).unwrap().len);
        assert_eq!(vocab[rank], partition::share(c.vocab, rank, 3).unwrap().len);
    }
    // the even worlds' block shares and output-group shares are the same split
    for world in [1usize, 2, 4] {
        for rank in 0..world {
            for width in [c.heads * c.head_dim, c.o_groups * c.o_lora] {
                assert_eq!(
                    partition::share(width, rank, world).unwrap(),
                    partition::output_share(width, c.o_groups, rank, world).unwrap()
                );
            }
        }
    }
    assert_eq!(
        partition::output_groups(2, 0, 3),
        Err(PartitionError::SplitNotOnGroups)
    );
    assert_eq!(
        partition::output_share(9, 8, 0, 3),
        Err(PartitionError::SplitNotOnGroups)
    );
}

/// Mirrors `world3_test.zig:178  test "world three: the default configuration
/// plans every rank, each with its own output groups"`.
#[test]
fn world_three_default_configuration_plans_every_rank_each_with_its_own_output_groups() {
    let c = Config::default();
    let pack = default_pack(&c);
    for rank in 0..3u32 {
        let p = plan::build(
            &c,
            &pack,
            &plan::Options {
                rank,
                world: 3,
                ..plan::Options::default()
            },
        )
        .unwrap();
        assert_eq!(c.all_layers() as usize, p.layers.len());
        assert_eq!(0, p.leftovers.len());
        let own = partition::output_groups(c.o_groups, rank as usize, 3).unwrap();
        let per_group = c.heads / c.o_groups;
        let mut seen: u32 = 0;
        for g in &p.layers[2].groups {
            match g.proj {
                Proj::WoA => {
                    assert_eq!(own.lo + seen, g.slice);
                    seen += 1;
                }
                Proj::WqB => {
                    assert_eq!(own.len * per_group * c.head_dim, g.part.group.n());
                }
                Proj::WoB => {
                    assert_eq!(own.len * c.o_lora, g.part.group.k());
                }
                _ => {}
            }
        }
        assert_eq!(own.len, seen);
        let mut sink: Option<u64> = None;
        for v in &p.layers[2].natives {
            if v.slice == Slice::Heads {
                sink = Some(v.bytes);
            }
        }
        assert_eq!(Some(4 * u64::from(own.len) * u64::from(per_group)), sink);
    }
}

/// Mirrors the host assertions of `world3_test.zig:210  test "world three:
/// other uneven worlds and every serving path are still refused"`. The last
/// three `block.emit` refusals need the unported emitter and are omitted.
#[test]
fn world_three_other_uneven_worlds_and_every_serving_path_are_still_refused() {
    let c = Config::default();
    let pack = default_pack(&c);
    for world in [5u32, 6, 7] {
        assert_eq!(
            plan::build(
                &c,
                &pack,
                &plan::Options {
                    rank: 0,
                    world,
                    ..plan::Options::default()
                }
            ),
            Err(plan::Error::BadWorld)
        );
    }
    assert_eq!(
        plan::build(
            &c,
            &pack,
            &plan::Options {
                rank: 3,
                world: 3,
                ..plan::Options::default()
            }
        ),
        Err(plan::Error::BadWorld)
    );
    let two_groups = Config::tiny();
    assert_eq!(
        plan::build(
            &two_groups,
            &pack,
            &plan::Options {
                rank: 0,
                world: 3,
                ..plan::Options::default()
            }
        ),
        Err(plan::Error::BadWorld)
    );
    for world in [1u32, 2, 4] {
        assert_eq!(block_admission::serving(&c, world), Ok(()));
    }
    assert_eq!(
        block_admission::serving(&c, 3),
        Err(block_admission::Error::BadWorld)
    );
    assert_eq!(
        block_admission::native_prefill(&c, 3),
        Err(block_admission::Error::BadWorld)
    );
    // `block.emit` refusals for worlds 5/6/7, rank 3/world 3 and a narrow
    // two-group config need the unported emitter (documented gap).
}

type Seen = HashMap<String, Vec<u8>>;

/// Counts each stored byte of `name` the span reads (`world3_test.zig:236`).
fn mark(seen: &mut Seen, pack: &Pack, prefix: &str, part: &str, span: Span) {
    let name = format!("{prefix}.{part}");
    let info = pack.need(&name).unwrap();
    let counts = seen
        .entry(name)
        .or_insert_with(|| vec![0u8; info.nbytes as usize]);
    for i in 0..span.count {
        let at = (span.offset + i * span.stride) as usize;
        assert!(at + span.len as usize <= info.nbytes as usize);
        for b in &mut counts[at..at + span.len as usize] {
            *b += 1;
        }
    }
}

fn mark_part(seen: &mut Seen, pack: &Pack, prefix: &str, p: &Part) {
    mark(seen, pack, prefix, "trellis", p.trellis);
    mark(seen, pack, prefix, "suh", p.suh);
    mark(seen, pack, prefix, "svh", p.svh);
}

/// Across the three ranks every stored byte is read once when split, or by
/// all three when each holds it whole (`world3_test.zig:258`).
fn parts_tile_the_checkpoint(pack: &Pack, c: &Config) {
    let mut seen = Seen::new();
    for r in 0..3u32 {
        let p = plan::build(
            c,
            pack,
            &plan::Options {
                rank: r,
                world: 3,
                ..plan::Options::default()
            },
        )
        .unwrap();
        for l in &p.layers {
            for g in &l.groups {
                mark_part(&mut seen, pack, &g.prefix, &g.part);
            }
            for x in &l.experts {
                for (part, prefix) in x.parts.iter().zip(&x.prefixes) {
                    mark_part(&mut seen, pack, prefix, part);
                }
            }
        }
        if let Some(h) = &p.head {
            mark_part(&mut seen, pack, &h.prefix, &h.part);
        }
        if let Some(d) = &p.dspark {
            mark_part(&mut seen, pack, &d.main_proj.prefix, &d.main_proj.part);
        }
    }
    for counts in seen.values() {
        let n = counts[0];
        assert!(n == 1 || n == 3, "unexpected read count {n}");
        assert!(counts.iter().all(|&x| x == n));
    }
    let expected = [
        ("layers.2.attn.wq_b.trellis", 1u8),
        ("layers.2.attn.wq_b.svh", 1),
        ("layers.2.attn.wq_b.suh", 3),
        ("layers.2.attn.wo_b.trellis", 1),
        ("layers.2.attn.wo_b.suh", 1),
        ("layers.2.attn.wo_b.svh", 3),
        ("layers.2.attn.wo_a.slice.7.trellis", 1),
        ("layers.2.attn.wq_a.trellis", 3),
        ("layers.2.ffn.experts.0.w1.trellis", 1),
        ("head.trellis", 1),
    ];
    for (name, reads) in expected {
        assert_eq!(reads, seen.get(name).unwrap()[0], "{name}");
    }
}

/// A wo_a entry's output group and the text after it, when `name` is one
/// (`world3_test.zig:303`).
fn output_group_of(name: &str) -> Option<(&str, u32, &str)> {
    let mark_text = ".attn.wo_a.";
    let at = name.find(mark_text)?;
    let start = at + mark_text.len();
    let dot = name[start..].find('.').map(|x| start + x)?;
    let group = name[start..dot].parse::<u32>().ok()?;
    Some((&name[..start], group, &name[dot..]))
}

fn product(shape: &[usize]) -> usize {
    shape.iter().product()
}

/// `piece` is the span of `whole` starting at `from` along the one axis where
/// their shapes differ (`world3_test.zig:324`).
fn expect_slice(whole: &Named, piece: &Named, axis: usize, from: usize) {
    for i in 0..4 {
        if i != axis {
            assert_eq!(whole.shape[i], piece.shape[i]);
        }
    }
    let element = whole.bytes.len() / product(&whole.shape);
    let inner = product(&whole.shape[axis + 1..]) * element;
    let take = piece.shape[axis] * inner;
    for outer in 0..product(&whole.shape[..axis]) {
        let at = outer * whole.shape[axis] * inner + from * inner;
        assert_eq!(
            &whole.bytes[at..at + take],
            &piece.bytes[outer * take..(outer + 1) * take]
        );
    }
}

/// Reassembling the three ranks' entries gives world one's, whose bytes are
/// pinned to main above (`world3_test.zig:341`).
fn images_reassemble(c: &Config, pack: &Pack) {
    let whole_plan = plan::build(
        c,
        pack,
        &plan::Options {
            rank: 0,
            world: 1,
            ..plan::Options::default()
        },
    )
    .unwrap();
    let mut whole = Builder::new(pack);
    whole.all(&whole_plan, c.o_groups).unwrap();
    let mut plans: Vec<Plan> = Vec::new();
    let mut images: Vec<Builder<'_>> = Vec::new();
    for r in 0..3u32 {
        plans.push(
            plan::build(
                c,
                pack,
                &plan::Options {
                    rank: r,
                    world: 3,
                    ..plan::Options::default()
                },
            )
            .unwrap(),
        );
        let mut b = Builder::new(pack);
        b.all(plans.last().unwrap(), c.o_groups).unwrap();
        images.push(b);
    }
    let mut used = [0usize; 3];
    for want in &whole.out {
        if let Some((head, group, tail)) = output_group_of(&want.name) {
            // exactly one rank holds this output group, under its own local index
            let mut r = 0usize;
            while r < 3 {
                let own = partition::output_groups(c.o_groups, r, 3).unwrap();
                if group < own.lo || group >= own.lo + own.len {
                    r += 1;
                    continue;
                }
                let local = format!("{head}{}{tail}", group - own.lo);
                let got = images[r].find(&local).expect("missing local entry");
                assert_eq!(&want.shape, &got.shape);
                assert_eq!(&want.bytes, &got.bytes);
                used[r] += 1;
                break;
            }
            assert!(r < 3);
            continue;
        }
        let mut pieces: Vec<&Named> = Vec::with_capacity(3);
        for (image, n) in images.iter().zip(used.iter_mut()) {
            let piece = image.find(&want.name).expect("missing rank entry");
            assert_eq!(want.kind, piece.kind);
            *n += 1;
            pieces.push(piece);
        }
        if want.name.ends_with(".data") {
            // a ragged layout packs experts of different widths; raggedMatchesStored checks these bytes
            assert_eq!(
                want.bytes.len(),
                pieces[0].bytes.len() + pieces[1].bytes.len() + pieces[2].bytes.len()
            );
            continue;
        }
        let axis = (0..4).find(|&i| want.shape[i] != pieces[0].shape[i]);
        if let Some(split_axis) = axis {
            let mut from = 0usize;
            for piece in &pieces {
                expect_slice(want, piece, split_axis, from);
                from += piece.shape[split_axis];
            }
            assert_eq!(want.shape[split_axis], from);
        } else {
            for piece in &pieces {
                assert_eq!(&want.shape, &piece.shape);
                assert_eq!(&want.bytes, &piece.bytes);
            }
        }
    }
    for (n, image) in used.iter().zip(&images) {
        assert_eq!(&image.out.len(), n);
    }
}

/// A ragged projection's packed bytes are each expert's stored slice, back to
/// back, in expert order (`world3_test.zig:408`).
fn ragged_matches_stored(c: &Config, pack: &Pack) {
    let mut checked = 0usize;
    for r in 0..3u32 {
        let p = plan::build(
            c,
            pack,
            &plan::Options {
                rank: r,
                world: 3,
                ..plan::Options::default()
            },
        )
        .unwrap();
        let mut b = Builder::new(pack);
        b.all(&p, c.o_groups).unwrap();
        for l in &p.layers {
            for (x, w) in l.experts.iter().zip(["w1", "w2", "w3"]) {
                if x.layout.kind == LayoutKind::Stack {
                    continue;
                }
                let got = b
                    .find(&format!("L{}.moe.{w}.data", l.index))
                    .expect("missing ragged data entry");
                let mut at = 0usize;
                for (part, prefix) in x.parts.iter().zip(&x.prefixes) {
                    let mut bytes = vec![0u8; part.trellis.bytes() as usize];
                    pack.read(
                        pack.need(&format!("{prefix}.trellis")).unwrap(),
                        part.trellis,
                        &mut bytes,
                    )
                    .unwrap();
                    assert_eq!(&bytes, &got.bytes[at..at + bytes.len()]);
                    at += bytes.len();
                }
                assert_eq!(got.bytes.len(), at);
                checked += 1;
            }
        }
    }
    assert!(checked > 0);
}

/// The files the loader writes for three ranks read back byte for byte,
/// against the schema it would expect (`world3_test.zig:440`).
fn files_read_back(root: &Path, c: &Config, pack: &Pack) {
    let _ = rank_files(root, pack, c, 3);
    for rank in 0..3u32 {
        let p = plan::build(
            c,
            pack,
            &plan::Options {
                rank,
                world: 3,
                ..plan::Options::default()
            },
        )
        .unwrap();
        let mut cache =
            prepared::Cache::open(root, [0u8; 32], &key_of(c, rank, 3), false, true).unwrap();
        for (i, l) in p.layers.iter().enumerate() {
            let mut fresh = Builder::new(pack);
            fresh.layer(l, c.o_groups, rank, 3).unwrap();
            let mut schema = Builder::new(pack);
            schema.metadata_only = true;
            schema.layer(l, c.o_groups, rank, 3).unwrap();
            let mut back = Builder::new(pack);
            assert!(cache.get(&mut back, &format!("L{i}"), &schema.out).unwrap());
            expect_same_entries(&fresh, &back);
        }
        let mut fresh = Builder::new(pack);
        fresh.top(&p).unwrap();
        fresh.dspark(&p).unwrap();
        assert!(!fresh.out.is_empty());
        let mut schema = Builder::new(pack);
        schema.metadata_only = true;
        schema.top(&p).unwrap();
        schema.dspark(&p).unwrap();
        let mut back = Builder::new(pack);
        assert!(cache.get(&mut back, "top", &schema.out).unwrap());
        expect_same_entries(&fresh, &back);
    }
}

fn expect_same_entries(fresh: &Builder<'_>, back: &Builder<'_>) {
    assert_eq!(fresh.out.len(), back.out.len());
    for (x, y) in fresh.out.iter().zip(&back.out) {
        assert_eq!(x.name, y.name);
        assert_eq!(&x.shape, &y.shape);
        assert_eq!(&x.bytes, &y.bytes);
    }
}

/// Mirrors `world3_test.zig:466  test "world three: rank files tile the
/// checkpoint, rebuild world one's entries and read back"`.
#[test]
fn world_three_rank_files_tile_the_checkpoint_rebuild_world_ones_entries_and_read_back() {
    let c = eight_groups();
    let tmp = temp_dir("tile");
    write_pack(&tmp, &c);
    let root = tmp.join("prepared");
    let pack = Pack::open(&tmp).unwrap();
    parts_tile_the_checkpoint(&pack, &c);
    images_reassemble(&c, &pack);
    ragged_matches_stored(&c, &pack);
    files_read_back(&root, &c, &pack);
    std::fs::remove_dir_all(&tmp).unwrap();
}
