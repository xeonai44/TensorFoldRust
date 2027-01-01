//! World-three host planning walks from
//! `zig/src/families/deepseek_v41/world3_test.zig` (476 lines, 5 walks):
//! rank files and output-group splits on a synthetic pack, plus the
//! serving-path refusals.
#![allow(dead_code)]
//!
//! Labelled adaptations:
//! - The `block.emit` half of `world3_test.zig:210` ("other uneven worlds and
//!   every serving path are still refused", `:224-232`) calls the unported
//!   full call emitter and stays out; the host plan and admission refusals of
//!   that walk are mirrored.
//! - `world3_test.zig:125`'s `rankFiles` writes the prepared cache under a
//!   `[0; 32]` pack digest exactly as upstream and hashes each `.bin` file
//!   (tag bytes then file bytes); temporary packs/caches live in unique
//!   process temp folders and are removed by the test.
//! - The pack payload generator, hash helpers and `expectSlice` are safe Rust
//!   with checked index conversions instead of Zig slices/writes.

use sha2::{Digest as _, Sha256};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use tensorfold_core::exl3_layout::{LayoutKind, Part, Span};

use crate::config::Config;
use crate::host_test::tiny_pack_widths;
use crate::named::{Builder, Named};
use crate::pack::Pack;
use crate::partition;
use crate::plan::{self, Options, Plan};
use crate::prepared::{Cache, Key};

/// `tiny()` with the default's eight output groups and whole blocks for every
/// world here (`world3_test.zig:19`).
#[must_use]
pub fn eight_groups() -> Config {
    let mut c = Config::tiny();
    c.vocab = 640;
    c.heads = 8;
    c.head_dim = 128;
    c.o_groups = 8;
    c.expert_width = 768;
    c
}

fn tmp_dir(tag: &str) -> PathBuf {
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

/// A pack for `c` on disk; bit 14 of each 16-bit word stays clear, so every
/// element is finite in F32, BF16 and F16 (`world3_test.zig:30`).
fn write_pack(dir: &Path, c: &Config) {
    let (json, n) = tiny_pack_widths(c, "", "", None);
    let mut payload = vec![0u8; n as usize];
    let mut word: u32 = 0x9e37_79b9;
    for i in 0..payload.len() / 2 {
        word = (word ^ (i as u32)).wrapping_mul(0x0100_0193);
        let value = ((word >> 16) & 0xbfff) as u16;
        payload[2 * i..2 * i + 2].copy_from_slice(&value.to_le_bytes());
    }
    let mut file = Vec::with_capacity(8 + json.len() + payload.len());
    file.extend_from_slice(&(json.len() as u64).to_le_bytes());
    file.extend_from_slice(json.as_bytes());
    file.extend_from_slice(&payload);
    std::fs::write(dir.join("model.safetensors"), file).unwrap();
}

fn key_of(c: &Config, rank: u32, world: u32, dspark: bool) -> Key {
    Key {
        rank,
        world,
        o_groups: c.o_groups,
        blocks: Vec::new(),
        dspark,
    }
}

fn hash_file(root: &Path, tag: &str, h: &mut Sha256) {
    let bytes = std::fs::read(root.join(format!("{tag}.bin"))).unwrap();
    h.update(tag.as_bytes());
    h.update(&bytes);
}

/// Every rank's files as the loader writes them, a block at a time and then
/// the model-level tensors, as one digest (`world3_test.zig:63`).
fn rank_files(root: &Path, pack: &Pack, c: &Config, world: u32) -> String {
    let mut h = Sha256::new();
    for r in 0..world {
        let rank = r;
        let pl = plan::build(
            c,
            pack,
            &Options {
                rank,
                world,
                ..Options::default()
            },
        )
        .unwrap();
        let mut cache =
            Cache::open(root, [0u8; 32], &key_of(c, rank, world, true), true, false).unwrap();
        for (i, l) in pl.layers.iter().enumerate() {
            let mut b = Builder::new(pack);
            let tag = format!("L{i}");
            b.layer(l, c.o_groups, rank, world).unwrap();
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
    for byte in digest {
        hex.push_str(&format!("{byte:02x}"));
    }
    hex
}

struct Fixture {
    tmp: PathBuf,
    root: PathBuf,
    pack: Pack,
    c: Config,
}

fn fixture(tag: &str) -> Fixture {
    let c = eight_groups();
    let tmp = tmp_dir(tag);
    write_pack(&tmp, &c);
    let root = tmp.join("prepared");
    let pack = Pack::open(&tmp).unwrap();
    Fixture { tmp, root, pack, c }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.tmp);
    }
}

fn default_pack(c: &Config) -> Pack {
    let (header, _) = tiny_pack_widths(c, "", "", None);
    let mut p = Pack::new();
    p.add_header("model.safetensors", &header, u64::MAX)
        .unwrap();
    p
}

fn full_plan(c: &Config, pack: &Pack, rank: u32, world: u32) -> Plan {
    plan::build(
        c,
        pack,
        &Options {
            rank,
            world,
            ..Options::default()
        },
    )
    .unwrap()
}

/// `piece` is the span of `whole` starting at `from` along the one axis where
/// their shapes differ (`world3_test.zig:283`).
fn expect_slice(whole: &Named, piece: &Named, axis: usize, from: usize) {
    for i in 0..4 {
        if i != axis {
            assert_eq!(whole.shape[i], piece.shape[i]);
        }
    }
    let product = |shape: &[usize]| shape.iter().product::<usize>();
    let element = whole.bytes.len() / product(&whole.shape);
    let inner = product(&whole.shape[axis + 1..]) * element;
    let take = piece.shape[axis] * inner;
    for outer in 0..product(&whole.shape[..axis]) {
        let at = outer * whole.shape[axis] * inner + from * inner;
        assert_eq!(
            &whole.bytes[at..at + take],
            &piece.bytes[outer * take..outer * take + take]
        );
    }
}

/// A wo_a entry's output group and the text after it, when `name` is one
/// (`world3_test.zig:263`).
fn output_group_of(name: &str) -> Option<(&str, u32, &str)> {
    let mark = ".attn.wo_a.";
    let at = name.find(mark)?;
    let start = at + mark.len();
    let dot = name[start..].find('.')? + start;
    let group = name[start..dot].parse::<u32>().ok()?;
    Some((&name[..start], group, &name[dot..]))
}

fn mark_span(
    seen: &mut HashMap<String, Vec<u8>>,
    pack: &Pack,
    prefix: &str,
    part: &str,
    span: Span,
) {
    let name = format!("{prefix}.{part}");
    let info = pack.need(&name).unwrap();
    let bytes = seen
        .entry(name)
        .or_insert_with(|| vec![0u8; info.nbytes as usize]);
    for i in 0..span.count {
        let at = (span.offset + i * span.stride) as usize;
        assert!(at + span.len as usize <= info.nbytes as usize);
        for n in &mut bytes[at..at + span.len as usize] {
            *n += 1;
        }
    }
}

fn mark_part(seen: &mut HashMap<String, Vec<u8>>, pack: &Pack, prefix: &str, p: &Part) {
    mark_span(seen, pack, prefix, "trellis", p.trellis);
    mark_span(seen, pack, prefix, "suh", p.suh);
    mark_span(seen, pack, prefix, "svh", p.svh);
}

fn parts_tile_the_checkpoint(f: &Fixture) {
    let mut seen: HashMap<String, Vec<u8>> = HashMap::new();
    for r in 0..3u32 {
        let p = full_plan(&f.c, &f.pack, r, 3);
        for l in &p.layers {
            for g in &l.groups {
                mark_part(&mut seen, &f.pack, &g.prefix, &g.part);
            }
            for x in &l.experts {
                for (part, prefix) in x.parts.iter().zip(x.prefixes.iter()) {
                    mark_part(&mut seen, &f.pack, prefix, part);
                }
            }
        }
        if let Some(h) = &p.head {
            mark_part(&mut seen, &f.pack, &h.prefix, &h.part);
        }
        if let Some(d) = &p.dspark {
            mark_part(&mut seen, &f.pack, &d.main_proj.prefix, &d.main_proj.part);
        }
    }
    for bytes in seen.values() {
        let n = bytes[0];
        assert!(n == 1 || n == 3);
        for &x in bytes {
            assert_eq!(n, x);
        }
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

fn images_reassemble(f: &Fixture) {
    let whole_plan = full_plan(&f.c, &f.pack, 0, 1);
    let mut whole = Builder::new(&f.pack);
    whole.all(&whole_plan, f.c.o_groups).unwrap();
    let mut images = Vec::new();
    for r in 0..3u32 {
        let p = full_plan(&f.c, &f.pack, r, 3);
        let mut b = Builder::new(&f.pack);
        b.all(&p, f.c.o_groups).unwrap();
        images.push(b);
    }
    let mut used = [0usize; 3];
    for want in &whole.out {
        if let Some((head, group, tail)) = output_group_of(&want.name) {
            // exactly one rank holds this output group, under its own local index
            let mut r = 0usize;
            while r < 3 {
                let own = partition::output_groups(f.c.o_groups, r, 3).unwrap();
                if group >= own.lo && group < own.lo + own.len {
                    let local = format!("{head}{}{tail}", group - own.lo);
                    let got = images[r].find(&local).expect("local entry");
                    assert_eq!(want.shape, got.shape);
                    assert_eq!(want.bytes, got.bytes);
                    used[r] += 1;
                    break;
                }
                r += 1;
            }
            assert!(r < 3);
            continue;
        }
        let mut pieces = Vec::new();
        for (image, used_r) in images.iter().zip(used.iter_mut()) {
            let piece = image.find(&want.name).expect("piece entry");
            assert_eq!(want.kind, piece.kind);
            *used_r += 1;
            pieces.push(piece);
        }
        if want.name.ends_with(".data") {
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
                assert_eq!(want.shape, piece.shape);
                assert_eq!(want.bytes, piece.bytes);
            }
        }
    }
    for (n, image) in used.iter().zip(images.iter()) {
        assert_eq!(image.out.len(), *n);
    }
}

fn ragged_matches_stored(f: &Fixture) {
    let mut checked = 0usize;
    for r in 0..3u32 {
        let p = full_plan(&f.c, &f.pack, r, 3);
        let mut b = Builder::new(&f.pack);
        b.all(&p, f.c.o_groups).unwrap();
        for l in &p.layers {
            for (x, w) in l.experts.iter().zip(["w1", "w2", "w3"]) {
                if x.layout.kind == LayoutKind::Stack {
                    continue;
                }
                let got = b
                    .find(&format!("L{}.moe.{w}.data", l.index))
                    .expect("ragged data");
                let mut at = 0usize;
                for (part, prefix) in x.parts.iter().zip(x.prefixes.iter()) {
                    let bytes = part.trellis.bytes();
                    let mut out = vec![0u8; bytes as usize];
                    let info = f.pack.need(&format!("{prefix}.trellis")).unwrap();
                    f.pack.read(info, part.trellis, &mut out).unwrap();
                    assert_eq!(&out[..], &got.bytes[at..at + out.len()]);
                    at += out.len();
                }
                assert_eq!(got.bytes.len(), at);
                checked += 1;
            }
        }
    }
    assert!(checked > 0);
}

fn expect_same_entries(fresh: &Builder<'_>, back: &Builder<'_>) {
    assert_eq!(fresh.out.len(), back.out.len());
    for (x, y) in fresh.out.iter().zip(back.out.iter()) {
        assert_eq!(x.name, y.name);
        assert_eq!(x.shape, y.shape);
        assert_eq!(x.bytes, y.bytes);
    }
}

fn files_read_back(f: &Fixture) {
    let _ = rank_files(&f.root, &f.pack, &f.c, 3);
    for r in 0..3u32 {
        let p = full_plan(&f.c, &f.pack, r, 3);
        let mut cache =
            Cache::open(&f.root, [0u8; 32], &key_of(&f.c, r, 3, true), false, true).unwrap();
        for (i, l) in p.layers.iter().enumerate() {
            let mut fresh = Builder::new(&f.pack);
            fresh.layer(l, f.c.o_groups, r, 3).unwrap();
            let mut schema = Builder::new(&f.pack);
            schema.metadata_only = true;
            schema.layer(l, f.c.o_groups, r, 3).unwrap();
            let mut back = Builder::new(&f.pack);
            assert!(cache.get(&mut back, &format!("L{i}"), &schema.out).unwrap());
            expect_same_entries(&fresh, &back);
        }
        let mut fresh = Builder::new(&f.pack);
        fresh.top(&p).unwrap();
        fresh.dspark(&p).unwrap();
        assert!(!fresh.out.is_empty());
        let mut schema = Builder::new(&f.pack);
        schema.metadata_only = true;
        schema.top(&p).unwrap();
        schema.dspark(&p).unwrap();
        let mut back = Builder::new(&f.pack);
        assert!(cache.get(&mut back, "top", &schema.out).unwrap());
        expect_same_entries(&fresh, &back);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block_admission;
    use crate::names::{Proj, Slice};

    /// Mirrors `world3_test.zig:125` "worlds one, two and four: rank files
    /// keep their main bytes".
    #[test]
    fn worlds_one_two_and_four_rank_files_keep_their_main_bytes() {
        let f = fixture("main-bytes");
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
            assert_eq!(
                hex,
                rank_files(&f.root, &f.pack, &f.c, world),
                "world {world}"
            );
        }
        drop(f);
    }

    /// Mirrors `world3_test.zig:152` "world three: whole output groups set the
    /// head split, and other widths keep whole blocks".
    #[test]
    fn world_three_whole_output_groups_set_the_head_split() {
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
                heads[rank] as usize,
                partition::output_share(c.heads, c.o_groups, rank, 3)
                    .unwrap()
                    .len as usize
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
                        partition::share(width, rank, world),
                        partition::output_share(width, c.o_groups, rank, world)
                    );
                }
            }
        }
        assert_eq!(
            Err(partition::Error::SplitNotOnGroups),
            partition::output_groups(2, 0, 3).map(|_| ())
        );
        assert_eq!(
            Err(partition::Error::SplitNotOnGroups),
            partition::output_share(9, 8, 0, 3).map(|_| ())
        );
    }

    /// Mirrors `world3_test.zig:178` "world three: the default configuration
    /// plans every rank, each with its own output groups".
    #[test]
    fn world_three_default_config_plans_every_rank_with_its_output_groups() {
        let c = Config::default();
        let pack = default_pack(&c);
        for rank in 0..3u32 {
            let p = full_plan(&c, &pack, rank, 3);
            assert_eq!(c.all_layers() as usize, p.layers.len());
            assert_eq!(0, p.leftovers.len());
            let own = partition::output_groups(c.o_groups, rank as usize, 3).unwrap();
            let per_group = c.heads / c.o_groups;
            let mut seen = 0u32;
            for g in &p.layers[2].groups {
                match g.proj {
                    Proj::WoA => {
                        assert_eq!(own.lo + seen, g.slice);
                        seen += 1;
                    }
                    Proj::WqB => assert_eq!(own.len * per_group * c.head_dim, g.part.group.n()),
                    Proj::WoB => assert_eq!(own.len * c.o_lora, g.part.group.k()),
                    _ => {}
                }
            }
            assert_eq!(own.len, seen);
            let sink = p.layers[2]
                .natives
                .iter()
                .find(|v| v.slice == Slice::Heads)
                .map(|v| v.bytes);
            assert_eq!(Some(u64::from(4 * own.len * per_group)), sink);
        }
    }

    /// Mirrors the host plan and admission refusals of `world3_test.zig:210`
    /// "world three: other uneven worlds and every serving path are still
    /// refused". Labelled: the `block.emit` assertions (`:224-232`) need the
    /// unported full call emitter and are excluded.
    #[test]
    fn world_three_other_uneven_worlds_and_serving_paths_are_refused() {
        let c = Config::default();
        let pack = default_pack(&c);
        for world in [5u32, 6, 7] {
            assert_eq!(
                Err(plan::Error::BadWorld),
                plan::build(
                    &c,
                    &pack,
                    &Options {
                        rank: 0,
                        world,
                        ..Options::default()
                    }
                )
                .map(|_| ())
            );
        }
        assert_eq!(
            Err(plan::Error::BadWorld),
            plan::build(
                &c,
                &pack,
                &Options {
                    rank: 3,
                    world: 3,
                    ..Options::default()
                }
            )
            .map(|_| ())
        );
        let two_groups = Config::tiny();
        assert_eq!(
            Err(plan::Error::BadWorld),
            plan::build(
                &two_groups,
                &pack,
                &Options {
                    rank: 0,
                    world: 3,
                    ..Options::default()
                }
            )
            .map(|_| ())
        );
        for world in [1u32, 2, 4] {
            block_admission::serving(&c, world).unwrap();
        }
        assert_eq!(
            Err(block_admission::Error::BadWorld),
            block_admission::serving(&c, 3)
        );
        assert_eq!(
            Err(block_admission::Error::BadWorld),
            block_admission::native_prefill(&c, 3)
        );
    }

    /// Mirrors `world3_test.zig:466` "world three: rank files tile the
    /// checkpoint, rebuild world one's entries and read back".
    #[test]
    fn world_three_rank_files_tile_the_checkpoint_rebuild_world_one_and_read_back() {
        let f = fixture("tile");
        parts_tile_the_checkpoint(&f);
        images_reassemble(&f);
        ragged_matches_stored(&f);
        files_read_back(&f);
        drop(f);
    }

    /// Port-added: `eightGroups` keeps the tiny payload shape while widening
    /// the release's eight output groups and eight heads.
    #[test]
    fn port_added_eight_groups_config_shape() {
        let c = eight_groups();
        assert_eq!(c.vocab, 640);
        assert_eq!(c.heads, 8);
        assert_eq!(c.head_dim, 128);
        assert_eq!(c.o_groups, 8);
        assert_eq!(c.expert_width, 768);
        assert_eq!(c.heads % c.o_groups, 0);
        assert_eq!(partition::output_groups(8, 2, 3).unwrap().lo, 6);
    }

    /// Port-added: `output_group_of` parses only the wo_a slice names and
    /// refuses other names or non-decimal groups.
    #[test]
    fn port_added_output_group_parser() {
        let (head, group, tail) = output_group_of("L2.attn.wo_a.7.trellis").unwrap();
        assert_eq!(head, "L2.attn.wo_a.");
        assert_eq!(group, 7);
        assert_eq!(tail, ".trellis");
        assert_eq!(output_group_of("L2.attn.wq_a.trellis"), None);
        assert_eq!(output_group_of("L2.attn.wo_a.x.trellis"), None);
    }
}
