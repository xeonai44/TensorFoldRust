//! Real index offsets and published file hashes exercise failure
//! diagnostics before any device upload.
//!
//! Port of `families/qwen4/exlr8_corruption_test.zig` (164 lines): the
//! synthetic trellis fixture writer, its published digest sidecars, and the
//! one host walk that selects only the k4 width and then corrupts recorded
//! offsets, checksums and file bytes.
//!
//! Labelled adaptations: `std.Io.Dir` / `std.mem.Allocator` become
//! `std::fs` / owned `Vec`s; the Zig arena and `Builder`'s 65,536-byte padded
//! header are kept byte-for-byte so the index offsets and digests match the
//! upstream fixture; test scratch directories are process-unique temp paths
//! instead of `std.testing.tmpDir`.

use std::path::Path;

use sha2::{Digest, Sha256};
use tensorfold_core::exlr8_experts::Proj;
use tensorfold_core::exlr8_metadata::Store;
use tensorfold_core::exlr8_profiles::Document;
use tensorfold_core::xxhash64;

use crate::config::{self, Config};
use crate::exlr8_experts::{checked_unit, open_layer, selected_stores};
use crate::fields::Problem;

/// Upstream `exlr8_corruption_test.zig:9-10`.
const INDEX_PATH: &str = "experts/exlr8-layer-000.index.safetensors";
const WIDTH_PATH: &str = "experts/exlr8-layer-000.k4.safetensors";

/// One 64 KiB-header safetensors image (`exlr8_corruption_test.zig:11`).
struct Builder {
    header: String,
    data: Vec<u8>,
}

impl Builder {
    /// Upstream `Builder.init` (`exlr8_corruption_test.zig:14`).
    fn new(metadata: &str) -> Self {
        Self {
            header: format!("{{\"__metadata__\":{metadata}"),
            data: Vec::new(),
        }
    }

    /// Upstream `Builder.add` (`exlr8_corruption_test.zig:18`): the tensor's
    /// absolute file offset (`65536 + data offset`).
    fn add(&mut self, name: &str, dtype: &str, shape: &[usize], bytes: &[u8]) -> usize {
        let at = self.data.len();
        let shape: Vec<String> = shape.iter().map(usize::to_string).collect();
        let text = format!(
            "{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{at},{}]}}",
            shape.join(","),
            at + bytes.len()
        );
        self.header.push_str(&format!(",\"{name}\":{text}"));
        self.data.extend_from_slice(bytes);
        65536 + at
    }

    /// Upstream `Builder.write` (`exlr8_corruption_test.zig:28`): a padded
    /// 65,536-byte header whose length word is 65,528.
    fn write(mut self, dir: &Path, rel: &str) {
        self.header.push('}');
        assert!(self.header.len() <= 65528);
        let mut out = vec![b' '; 65536 + self.data.len()];
        out[..8].copy_from_slice(&(65528u64).to_le_bytes());
        out[8..8 + self.header.len()].copy_from_slice(self.header.as_bytes());
        out[65536..].copy_from_slice(&self.data);
        let path = dir.join(rel);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(path, out).unwrap();
    }
}

/// Upstream `publish` (`exlr8_corruption_test.zig:37`): the file's sha256 and
/// size in its `hashes/` sidecar.
fn publish(dir: &Path, rel: &str) {
    let bytes = std::fs::read(dir.join(rel)).unwrap();
    let digest: [u8; 32] = Sha256::digest(&bytes).into();
    let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    let target = tensorfold_core::exlr8_release::hash_path(rel).unwrap();
    let path = dir.join(target);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    std::fs::write(path, format!("{hex} {}\n", bytes.len())).unwrap();
}

/// The fixture of `exlr8_corruption_test.zig:45`: signs, three widths of
/// trellis records and side vectors, and published index/width digests. It
/// returns the k4 index-pair and checksum tensor offsets.
fn fixture(dir: &Path) -> (usize, usize) {
    std::fs::create_dir_all(dir.join("experts")).unwrap();
    std::fs::create_dir_all(dir.join("hashes")).unwrap();
    let input: Vec<i8> = (0..2048).map(|i| if i % 3 == 0 { -1 } else { 1 }).collect();
    let output: Vec<i8> = (0..2048).map(|i| if i % 5 == 0 { -1 } else { 1 }).collect();
    let mut index = Builder::new(
        "{\"format\":\"exlr8-v2\",\"contents\":\"index\",\"widths\":\"2,3,4\",\"shared_widths\":\"\"}",
    );
    let input_bytes: Vec<u8> = input.iter().map(|v| *v as u8).collect();
    let output_bytes: Vec<u8> = output.iter().map(|v| *v as u8).collect();
    index.add("signs.in", "I8", &[2048], &input_bytes);
    index.add("signs.out", "I8", &[2048], &output_bytes);
    let chan: Vec<u16> = (0..128)
        .map(|i| if i % 2 == 0 { 0x3800 } else { 0x3c00 })
        .collect();
    let block: Vec<u16> = (0..16)
        .map(|i| if i % 2 == 0 { 0x3c00 } else { 0x4000 })
        .collect();
    let chan_bytes: Vec<u8> = chan.iter().flat_map(|v| v.to_le_bytes()).collect();
    let block_bytes: Vec<u8> = block.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut pair_at = 0;
    let mut sum_at = 0;
    for width in [4u8, 6, 8] {
        let store = Store::Trellis(width);
        let n = store.unit_bytes(2048).unwrap();
        let bytes: Vec<u8> = (0..n).map(|i| (i * 37 + 11) as u8).collect();
        let mut weights = Builder::new(
            "{\"format\":\"exlr8-v2\",\"contents\":\"trellis\",\"codebook\":\"mul1 0x83DCD12D, E4M3 rounding\"}",
        );
        let mut pairs = [0i64; 24];
        let mut sums = [0u64; 12];
        for (p, proj) in ["gate", "up", "down"].iter().enumerate() {
            let mut joined = Vec::with_capacity(4 * n);
            for _ in 0..4 {
                joined.extend_from_slice(&bytes);
            }
            let offset = weights.add(
                &format!("trellis.{proj}.mul1"),
                "U8",
                &[joined.len()],
                &joined,
            );
            for u in 0..4 {
                let mut hash = xxhash64::Hasher::init(0);
                hash.update(&bytes);
                hash.update(&chan_bytes);
                hash.update(&block_bytes);
                sums[p * 4 + u] = hash.final_();
                pairs[(p * 4 + u) * 2] = (offset + u * n) as i64;
                pairs[(p * 4 + u) * 2 + 1] = n as i64;
            }
        }
        let prefix = store.name();
        let pairs_bytes: Vec<u8> = pairs.iter().flat_map(|v| v.to_le_bytes()).collect();
        let pa = index.add(
            &format!("{prefix}.index"),
            "I64",
            &[1, 3, 4, 2],
            &pairs_bytes,
        );
        let sums_bytes: Vec<u8> = sums.iter().flat_map(|v| v.to_le_bytes()).collect();
        let sa = index.add(
            &format!("{prefix}.checksum"),
            "U64",
            &[1, 3, 4],
            &sums_bytes,
        );
        for (p, proj) in ["gate", "up", "down"].iter().enumerate() {
            let mut channel = Vec::with_capacity(4 * 128);
            for _ in 0..4 {
                channel.extend_from_slice(&chan);
            }
            let channel_bytes: Vec<u8> = channel.iter().flat_map(|v| v.to_le_bytes()).collect();
            index.add(
                &format!("{prefix}.{proj}.{}", if p == 2 { "suh" } else { "svh" }),
                "F16",
                &[1, 512],
                &channel_bytes,
            );
            index.add(
                &format!(
                    "{prefix}.{proj}.{}",
                    if p == 2 { "sv_block" } else { "su_block" }
                ),
                "F16",
                &[1, 16],
                &block_bytes,
            );
        }
        if width == 8 {
            weights.write(dir, WIDTH_PATH);
            pair_at = pa;
            sum_at = sa;
        }
    }
    std::fs::write(
        dir.join("experts/exlr8-layer-000.k2.safetensors"),
        b"unselected invalid file must remain unopened",
    )
    .unwrap();
    index.write(dir, INDEX_PATH);
    publish(dir, INDEX_PATH);
    publish(dir, WIDTH_PATH);
    (pair_at, sum_at)
}

/// Upstream `config` (`exlr8_corruption_test.zig:97`): the tiny dense config
/// resized to the synthetic layer geometry.
fn config() -> Config {
    let mut p = Problem::new();
    let mut c = config::parse(include_bytes!("../tests/fixtures/tiny-dense.json"), &mut p).unwrap();
    c.hidden = 2048;
    c.intermediate = 512;
    c.experts = 1;
    c
}

fn temp_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "fz-qwen4-exlr8-corruption-{tag}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn flip(path: &Path, at: usize, byte: u8) {
    let mut bytes = std::fs::read(path).unwrap();
    bytes[at] = byte;
    std::fs::write(path, bytes).unwrap();
}

/// Mirrors `exlr8_corruption_test.zig:105` ("Qwen4 EXLR8 experts: selected
/// width only, exact records/checksums/digests and named failures"): four
/// fault passes over the same synthetic release.
#[test]
fn selected_width_only_exact_records_checksums_digests_and_named_failures() {
    let c = config();
    let doc = Document::parse(
        "{\"format\":\"exlr8-v2-manifest\",\"name\":\"k4\",\"layers\":{\"0\":{\"gate\":4,\"up\":4,\"down\":4}}}",
    )
    .unwrap();
    let mask = selected_stores(&doc, 0, 1, 4).unwrap();
    for fault in 0..4usize {
        let dir = temp_dir(&format!("fault-{fault}"));
        let (pair_at, sum_at) = fixture(&dir);
        if fault == 1 {
            let index = dir.join(INDEX_PATH);
            let mut bytes = std::fs::read(&index).unwrap();
            bytes[pair_at..pair_at + 8].fill(0xff);
            std::fs::write(&index, bytes).unwrap();
            publish(&dir, INDEX_PATH);
        }
        if fault == 2 {
            flip(&dir.join(INDEX_PATH), sum_at, 0);
            publish(&dir, INDEX_PATH);
        }
        if fault == 3 {
            flip(&dir.join(WIDTH_PATH), 65536, 0);
        }
        if fault == 3 {
            let mut p = Problem::new();
            let got = open_layer(&dir, 0, &c, &mut p, mask);
            assert!(got.is_err());
            assert!(p.name().contains(WIDTH_PATH), "{}", p.name());
            assert!(p.name().contains("Exlr8FileDigestMismatch"), "{}", p.name());
            let _ = std::fs::remove_dir_all(&dir);
            continue;
        }
        let mut p = Problem::new();
        let l = match open_layer(&dir, 0, &c, &mut p, mask) {
            Ok(l) => l,
            Err(_) => panic!("open_layer failed at fault {fault}: {}", p.name()),
        };
        assert!(l.files[4].is_none() && l.files[6].is_none() && l.files[8].is_some());
        if fault == 0 {
            for proj in [Proj::Gate, Proj::Up, Proj::Down] {
                for u in 0..4 {
                    let h = checked_unit(&l, &doc, 0, 0, proj, u, &mut p).unwrap();
                    assert!(h.verify());
                }
            }
            let conflict = Document::parse(
                "{\"format\":\"exlr8-v4-manifest\",\"name\":\"x\",\"requires\":{\"trellis\":[\"k4 pmcgx\"],\"stores\":[],\"mixing\":\"none\"},\"layers\":{\"0\":{\"gate\":[[4,4,4,4]],\"up\":[[4,4,4,4]],\"down\":[4]}}}",
            )
            .unwrap();
            let mut pc = Problem::new();
            assert!(checked_unit(&l, &conflict, 0, 0, Proj::Gate, 0, &mut pc).is_err());
            assert!(
                pc.name().contains("Exlr8RequirementMismatch"),
                "{}",
                pc.name()
            );
        } else {
            let mut pe = Problem::new();
            assert!(checked_unit(&l, &doc, 0, 0, Proj::Gate, 0, &mut pe).is_err());
            assert!(pe.name().contains("expert 0 gate unit 0"), "{}", pe.name());
            let want = if fault == 1 {
                "BadExlr8Offset"
            } else {
                "Exlr8ChecksumMismatch"
            };
            assert!(pe.name().contains(want), "{}", pe.name());
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
