//! What one EXLR8 node fetches by range: its halves of every expert at the
//! manifest's widths, as checked runs.
//!
//! Port of `zig/src/cli/pull_exlr8_plan.zig` (249 lines).

use crate::pull_exlr8::Entry;
use crate::pull_runs::{self, Run, Target as RunTarget};
use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use tensorfold_core::exlr8_experts::{Proj, SHARED};
use tensorfold_core::exlr8_layer::Layer;
use tensorfold_core::exlr8_manifest::{self, Manifest, WidthProj};
use tensorfold_core::exlr8_node::Node;
use tensorfold_core::exlr8_release;

/// Parallel workers scanning on-disk runs (upstream `pull_exlr8_plan.zig:130`).
pub const SCAN_WORKERS: usize = 8;

/// The header every width file starts with; trellis data begins here.
///
/// Upstream: `pull_exlr8_plan.zig:10  pub const header_bytes`.
pub const HEADER_BYTES: u64 = 65536;
/// A run's most bytes (a node of one: whole experts back to back).
const MAX_RUN: u64 = 16 << 20;

/// experts/exlr8-layer-LLL.kK.safetensors: a node holds only some of its bytes.
///
/// Upstream: `pull_exlr8_plan.zig:14  pub fn isWidthFile`.
#[must_use]
pub fn is_width_file(path: &str) -> bool {
    if !path.starts_with("experts/exlr8-layer-") {
        return false;
    }
    [".k2.safetensors", ".k3.safetensors", ".k4.safetensors"]
        .iter()
        .any(|s| path.ends_with(s))
}

/// A profile names a manifest file: letters, digits, '-' and '_' only.
///
/// Upstream: `pull_exlr8_plan.zig:22  pub fn profileOk`.
#[must_use]
pub fn profile_ok(p: &str) -> bool {
    !p.is_empty()
        && p.len() <= 64
        && p
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || c == b'-' || c == b'_')
}

/// A width file's header: a safetensors index of this layer's trellis at this
/// width, data from byte 65536.
///
/// Upstream: `pull_exlr8_plan.zig:133  fn headerOk`.
#[must_use]
pub fn header_ok(t: &Target, bytes: &[u8]) -> bool {
    if bytes.len() as u64 != HEADER_BYTES || t.size < HEADER_BYTES {
        return false;
    }
    let len =
        u64::from_le_bytes(bytes[..8].try_into().expect("8 bytes"));
    if len != HEADER_BYTES - 8 {
        return false;
    }
    let json = &bytes[8..];
    let Some(data_len) = t.size.checked_sub(HEADER_BYTES) else {
        return false;
    };
    if !safetensors_header_ok(json, data_len) {
        return false;
    }
    let Ok(serde_json::Value::Object(o)) = serde_json::from_slice::<serde_json::Value>(json)
    else {
        return false;
    };
    let Some(serde_json::Value::Object(meta)) = o.get("__metadata__") else {
        return false;
    };
    let want = [
        ("format", "exlr8-v2".to_string()),
        ("contents", "trellis".to_string()),
        ("layer", t.layer.to_string()),
        ("k", t.k.to_string()),
    ];
    for (key, value) in want {
        match meta.get(key) {
            Some(serde_json::Value::String(got)) if *got == value => {}
            _ => return false,
        }
    }
    true
}

/// The safetensors index's dtype/shape/data_offsets checks: an unknown dtype,
/// a shape disagreement or offsets past the data refuse the header.
fn safetensors_header_ok(json: &[u8], data_len: u64) -> bool {
    let Ok(serde_json::Value::Object(o)) = serde_json::from_slice::<serde_json::Value>(json)
    else {
        return false;
    };
    for (name, value) in &o {
        if name == "__metadata__" {
            continue;
        }
        let Some(t) = value.as_object() else {
            return false;
        };
        let Some(dtype) = t.get("dtype").and_then(serde_json::Value::as_str) else {
            return false;
        };
        let bytes_per: u64 = match dtype {
            "BOOL" | "U8" | "I8" | "F8_E4M3" | "F8_E5M2" => 1,
            "U16" | "I16" | "F16" | "BF16" => 2,
            "U32" | "I32" | "F32" => 4,
            "U64" | "I64" | "F64" => 8,
            _ => return false,
        };
        let Some(shape) = t.get("shape").and_then(serde_json::Value::as_array) else {
            return false;
        };
        let mut count: u64 = 1;
        for d in shape {
            let Some(dim) = d.as_u64() else {
                return false;
            };
            let Some(next) = count.checked_mul(dim) else {
                return false;
            };
            count = next;
        }
        let Some(offsets) = t.get("data_offsets").and_then(serde_json::Value::as_array) else {
            return false;
        };
        if offsets.len() != 2 {
            return false;
        }
        let (Some(begin), Some(end)) = (offsets[0].as_u64(), offsets[1].as_u64()) else {
            return false;
        };
        let Some(size) = count.checked_mul(bytes_per) else {
            return false;
        };
        if begin > end || end > data_len || end - begin != size {
            return false;
        }
    }
    true
}

/// One expert half's checks and bytes from the layer index.
#[derive(Clone, Debug)]
pub struct Unit {
    pub off: usize,
    pub len: usize,
    pub chan: Vec<u8>,
    pub block: Vec<u8>,
    pub checksum: u64,
    pub codebook_id: Option<u8>,
}

impl Unit {
    /// xxhash64 seed 0 of `trellis` (the half's bytes), its 128 channel
    /// values, then its 48 block scales.
    #[must_use]
    pub fn verify(&self, trellis: &[u8]) -> bool {
        let mut x = tensorfold_core::xxhash64::Hasher::init(0);
        x.update(trellis);
        x.update(&self.chan);
        x.update(&self.block);
        if let Some(id) = self.codebook_id {
            x.update(&[id]);
        }
        x.final_() == self.checksum
    }
}

/// The weight files' published hashes equal the hub's sha256 and sizes, and
/// give the manifest's set_id; returns it.
///
/// Upstream: `pull_exlr8_plan.zig:30  pub fn checkPublished`.
///
/// # Errors
/// A missing weight digest, a differing sidecar or set id, or the manifest's refusal.
pub fn check_published(
    dir: &Path,
    entries: &[Entry],
    manifest_rel: &str,
) -> Result<String, String> {
    let mut lines: Vec<String> = Vec::new();
    for e in entries {
        let weight = (e.path.starts_with("experts/") || e.path.starts_with("dense/"))
            && e.path.ends_with(".safetensors");
        if !weight {
            continue;
        }
        let hp = exlr8_release::hash_path(&e.path).map_err(|x| x.to_string())?;
        let text = std::fs::read_to_string(dir.join(hp)).map_err(|_| "Io")?;
        let want = exlr8_release::parse_published(&text).map_err(|x| x.to_string())?;
        let sha = e.sha256.ok_or_else(|| "WeightNotLfs".to_string())?;
        if want.size != e.size || want.sha256 != sha {
            return Err("PublishedHashDiffers".into());
        }
        lines.push(format!("{} {} {}", e.path, e.size, hex(&sha)));
    }
    lines.sort();
    let refs: Vec<&[u8]> = lines.iter().map(String::as_bytes).collect();
    let id = tensorfold_core::exlr8_node::set_id(&refs);
    let id_hex = hex(&id);
    let m = Manifest::load(&dir.join(manifest_rel)).map_err(|e| e.to_string())?;
    if m.set_id != id_hex {
        return Err("SetIdDiffers".into());
    }
    Ok(id_hex)
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// One width file the node fills in part.
///
/// Upstream: `pull_exlr8_plan.zig:59  pub const Target`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Target {
    pub rel: String,
    pub size: u64,
    pub layer: u16,
    pub k: u8,
}

/// Upstream: `pull_exlr8_plan.zig:61  pub const Plan`.
pub struct Plan {
    pub targets: Vec<Target>,
    pub units: Vec<Unit>,
    pub runs: Vec<Run>,
    pub layers: Vec<Layer<'static>>,
    pub expert_bytes: u64,
}

impl Plan {
    /// The node's halves of every MoE layer the manifest names, at its widths,
    /// in runs of adjacent halves.
    ///
    /// Upstream: `pull_exlr8_plan.zig:70  pub fn build`.
    ///
    /// # Errors
    /// The manifest's, the layer index's or an offset's refusal.
    pub fn build(
        dir: &Path,
        manifest_rel: &str,
        node: Node,
        widths: &HashMap<String, u64>,
    ) -> Result<Plan, String> {
        let mut p = Plan {
            targets: Vec::new(),
            units: Vec::new(),
            runs: Vec::new(),
            layers: Vec::new(),
            expert_bytes: 0,
        };
        let m = Manifest::load(&dir.join(manifest_rel)).map_err(|e| e.to_string())?;
        let root = dir.to_string_lossy();
        for li in 0..exlr8_manifest::LAYERS {
            if m.layers[li].is_none() {
                continue;
            }
            let number = li as u16;
            let layer = Layer::open_index(&root, number).map_err(|e| e.to_string())?;
            p.layers.push(layer);
            let mut per: [Vec<Unit>; 5] = std::array::from_fn(|_| Vec::new());
            for ei in 0..=SHARED {
                for proj in [Proj::Gate, Proj::Up, Proj::Down] {
                    for h in node.first()..node.end() {
                        let wp = match proj {
                            Proj::Gate => WidthProj::Gate,
                            Proj::Up => WidthProj::Up,
                            Proj::Down => WidthProj::Down,
                        };
                        let k = m
                            .width(li, ei, wp, h)
                            .ok_or_else(|| "BadExlr8Manifest".to_string())?;
                        let layer = p.layers.last().expect("just pushed");
                        let entry = layer
                            .entry(ei, proj, h, k)
                            .map_err(|e| e.to_string())?;
                        per[k as usize].push(Unit {
                            off: entry.off,
                            len: entry.len,
                            chan: entry.chan.to_vec(),
                            block: entry.block.to_vec(),
                            checksum: entry.checksum,
                            codebook_id: entry.codebook_id,
                        });
                    }
                }
            }
            for (ki, units) in per.iter().enumerate().skip(2) {
                if units.is_empty() {
                    continue;
                }
                let k = ki as u8;
                let rel = format!("experts/exlr8-layer-{number:03}.k{k}.safetensors");
                let size = *widths
                    .get(&rel)
                    .ok_or_else(|| "WidthFileNotListed".to_string())?;
                p.add(
                    Target {
                        rel,
                        size,
                        layer: number,
                        k,
                    },
                    units.clone(),
                )?;
            }
        }
        Ok(p)
    }

    fn add(&mut self, t: Target, mut units: Vec<Unit>) -> Result<(), String> {
        units.sort_by_key(|u| u.off);
        let file = self.targets.len() as u32;
        self.targets.push(t.clone());
        let unit0 = self.units.len() as u32;
        self.runs.push(Run {
            file,
            first: 0,
            end: HEADER_BYTES,
            units: [unit0, unit0],
        });
        let mut offs: Vec<[u64; 2]> = Vec::with_capacity(units.len());
        for (i, u) in units.iter().enumerate() {
            if (u.off as u64) < HEADER_BYTES || u.off as u64 + u.len as u64 > t.size {
                return Err("BadExlr8Offset".into());
            }
            if i > 0 && u.off < units[i - 1].off + units[i - 1].len {
                return Err("BadExlr8Offset".into());
            }
            offs.push([u.off as u64, u.len as u64]);
            self.expert_bytes += u.len as u64;
        }
        self.units.extend(units);
        pull_runs::coalesce(file, &offs, unit0, MAX_RUN, &mut self.runs);
        Ok(())
    }

    /// Runs whose bytes on disk fail their checks (all of a target's when its
    /// file is absent or the wrong size).
    ///
    /// Upstream: `pull_exlr8_plan.zig:116  pub fn missing`.
    ///
    /// # Errors
    /// [`ScanFailed`] when the run cannot be scanned.
    pub fn missing(&self, targets: &[RunTarget]) -> Result<Vec<Run>, String> {
        let check = |r: &Run, bytes: &[u8]| self.check_run(r, bytes);
        scan_missing(&self.runs, targets, &check, SCAN_WORKERS)
    }

    /// Upstream: `pull_exlr8_plan.zig:110  fn checkRun`.
    #[must_use]
    pub fn check_run(&self, r: &Run, bytes: &[u8]) -> bool {
        if r.units[0] == r.units[1] {
            return self
                .targets
                .get(r.file as usize)
                .is_some_and(|t| header_ok(t, bytes));
        }
        for idx in r.units[0]..r.units[1] {
            let Some(u) = self.units.get(idx as usize) else {
                return false;
            };
            let Some(start) = u.off.checked_sub(r.first as usize) else {
                return false;
            };
            let Some(end) = start.checked_add(u.len) else {
                return false;
            };
            if end > bytes.len() || !u.verify(&bytes[start..end]) {
                return false;
            }
        }
        true
    }

    /// The check closure for `pull_runs::fetch`.
    pub fn check(&self) -> impl Fn(&Run, &[u8]) -> bool + Sync + '_ {
        move |r, bytes| self.check_run(r, bytes)
    }
}

/// Scans `runs` across `workers` threads and returns the failing runs in
/// table order; an absent or wrong-sized target fails all of its runs.
///
/// Upstream: `pull_exlr8_plan.zig:126  Plan.missing` / `Scan.work`.
///
/// # Errors
/// [`ScanFailed`] for an out-of-range run, an oversized run or allocation
/// failure.
pub(crate) fn scan_missing(
    runs: &[Run],
    targets: &[RunTarget],
    check: &(dyn Fn(&Run, &[u8]) -> bool + Sync),
    workers: usize,
) -> Result<Vec<Run>, String> {
    if runs.is_empty() {
        return Ok(Vec::new());
    }
    for r in runs {
        targets
            .get(r.file as usize)
            .ok_or_else(|| "ScanFailed".to_string())?;
        if r.end < r.first || (r.end - r.first) > MAX_RUN {
            return Err("ScanFailed".into());
        }
    }
    let bad: Vec<AtomicBool> = (0..runs.len()).map(|_| AtomicBool::new(false)).collect();
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let n = workers.clamp(1, runs.len());
    std::thread::scope(|scope| {
        for _ in 0..n {
            let bad = &bad;
            let next = &next;
            let failed = &failed;
            scope.spawn(move || {
                let mut buf: Vec<u8> = Vec::new();
                if buf.try_reserve_exact(MAX_RUN as usize).is_err() {
                    failed.store(true, Ordering::Release);
                    return;
                }
                buf.resize(MAX_RUN as usize, 0);
                let mut open_file: Option<u32> = None;
                let mut file: Option<std::fs::File> = None;
                loop {
                    if failed.load(Ordering::Acquire) {
                        return;
                    }
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= runs.len() {
                        return;
                    }
                    let r = &runs[i];
                    if open_file != Some(r.file) {
                        open_file = Some(r.file);
                        file = None;
                        if let Some(t) = targets.get(r.file as usize) {
                            if let Ok(f) = std::fs::File::open(&t.path) {
                                if f.metadata().map(|m| m.len() == t.size).unwrap_or(false) {
                                    file = Some(f);
                                }
                            }
                        }
                    }
                    let len = (r.end - r.first) as usize;
                    let ok = match file.as_mut() {
                        Some(f) => {
                            f.seek(SeekFrom::Start(r.first)).is_ok()
                                && f.read_exact(&mut buf[..len]).is_ok()
                                && check(r, &buf[..len])
                        }
                        None => false,
                    };
                    if !ok {
                        bad[i].store(true, Ordering::Release);
                    }
                }
            });
        }
    });
    if failed.load(Ordering::Acquire) {
        return Err("ScanFailed".into());
    }
    Ok(runs
        .iter()
        .enumerate()
        .filter(|(i, _)| bad[*i].load(Ordering::Acquire))
        .map(|(_, r)| *r)
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `pull_exlr8_plan.zig:214  test "width files and profiles are told apart from the rest of the release"`.
    #[test]
    fn width_files_and_profiles_are_told_apart_from_the_rest_of_the_release() {
        assert!(is_width_file("experts/exlr8-layer-040.k3.safetensors"));
        assert!(!is_width_file("experts/exlr8-layer-040.index.safetensors"));
        assert!(!is_width_file("dense/exlr8-dense-040.safetensors"));
        assert!(profile_ok("home") && profile_ok("bit325") && !profile_ok("../x") && !profile_ok(""));
    }

    /// Upstream: `pull_exlr8_plan.zig:222  test "a width file's header names its layer and width"`.
    #[test]
    fn a_width_files_header_names_its_layer_and_width() {
        let mut bytes = vec![b' '; HEADER_BYTES as usize];
        let json = r#"{"__metadata__":{"format":"exlr8-v2","contents":"trellis","layer":"40","k":"3"}}"#;
        bytes[..8].copy_from_slice(&(HEADER_BYTES - 8).to_le_bytes());
        bytes[8..8 + json.len()].copy_from_slice(json.as_bytes());
        assert!(header_ok(
            &Target {
                rel: String::new(),
                size: HEADER_BYTES,
                layer: 40,
                k: 3
            },
            &bytes
        ));
        assert!(!header_ok(
            &Target {
                rel: String::new(),
                size: HEADER_BYTES,
                layer: 40,
                k: 4
            },
            &bytes
        ));
        assert!(!header_ok(
            &Target {
                rel: String::new(),
                size: HEADER_BYTES,
                layer: 3,
                k: 3
            },
            &bytes
        ));
    }

    /// Upstream: `pull_exlr8_plan.zig:234  test "a width file's header run is refetched when its length word or its tensor entries are corrupt"`.
    #[test]
    fn a_width_files_header_run_is_refetched_when_its_length_word_or_its_tensor_entries_are_corrupt() {
        let meta = r#"{"__metadata__":{"format":"exlr8-v2","contents":"trellis","layer":"40","k":"3"}"#;
        let t = Target {
            rel: String::new(),
            size: HEADER_BYTES + 4,
            layer: 40,
            k: 3,
        };
        let mut bytes = vec![b' '; HEADER_BYTES as usize];
        bytes[..8].copy_from_slice(&(HEADER_BYTES - 8).to_le_bytes());
        let full = format!("{meta}}}");
        bytes[8..8 + full.len()].copy_from_slice(full.as_bytes());
        assert!(header_ok(&t, &bytes));
        for n in [u64::MAX, u64::MAX - 7, HEADER_BYTES] {
            bytes[..8].copy_from_slice(&n.to_le_bytes());
            assert!(!header_ok(&t, &bytes));
        }
        bytes[..8].copy_from_slice(&(HEADER_BYTES - 8).to_le_bytes());
        for entry in [
            r#","t":0}"#,
            r#","t":{"dtype":"U8","shape":[4],"data_offsets":[0,999999]}}"#,
            r#","t":{"dtype":"Q4","shape":[4],"data_offsets":[0,4]}}"#,
        ] {
            bytes[8..].fill(b' ');
            bytes[8..8 + meta.len()].copy_from_slice(meta.as_bytes());
            bytes[8 + meta.len()..8 + meta.len() + entry.len()].copy_from_slice(entry.as_bytes());
            assert!(!header_ok(&t, &bytes), "{entry}");
        }
    }

    fn synthetic_unit(off: usize, trellis: &[u8]) -> Unit {
        let chan = vec![1u8; 4];
        let block = vec![2u8; 3];
        let mut x = tensorfold_core::xxhash64::Hasher::init(0);
        x.update(trellis);
        x.update(&chan);
        x.update(&block);
        Unit {
            off,
            len: trellis.len(),
            chan,
            block,
            checksum: x.final_(),
            codebook_id: None,
        }
    }

    /// Port-added: a run's units verify from their offset and refuse tampering
    /// or out-of-range slices; header runs use `header_ok`.
    #[test]
    fn check_run_verifies_units_and_header_runs() {
        let unit = synthetic_unit(16, b"abcd");
        let plan = Plan {
            targets: vec![Target {
                rel: "experts/exlr8-layer-001.k2.safetensors".into(),
                size: 64,
                layer: 1,
                k: 2,
            }],
            units: vec![unit],
            runs: vec![],
            layers: vec![],
            expert_bytes: 4,
        };
        let run = Run {
            file: 0,
            first: 0,
            end: 64,
            units: [0, 1],
        };
        let mut bytes = vec![0u8; 64];
        bytes[16..20].copy_from_slice(b"abcd");
        assert!(plan.check_run(&run, &bytes));
        bytes[17] ^= 1;
        assert!(!plan.check_run(&run, &bytes));
        assert!(!plan.check_run(&run, &bytes[..10]));
        let header_run = Run {
            file: 0,
            first: 0,
            end: HEADER_BYTES,
            units: [0, 0],
        };
        assert!(!plan.check_run(&header_run, &[0u8; 64]));
    }

    /// Port-added: the missing-run scan runs across workers and returns failing
    /// runs in table order, treating absent/wrong-size targets as missing.
    #[test]
    fn missing_scan_is_parallel_and_preserves_run_order() {
        let dir = std::env::temp_dir().join(format!(
            "tf-exlr8-scan-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let good = dir.join("good.bin");
        let bad = dir.join("bad.bin");
        let short = dir.join("short.bin");
        std::fs::write(&good, b"AAAAAAABBBBBBB").unwrap();
        std::fs::write(&bad, b"AAAAAAAXBBBBBB").unwrap();
        std::fs::write(&short, b"AAA").unwrap();
        let targets = vec![
            RunTarget {
                url: String::new(),
                path: good.to_string_lossy().into_owned(),
                size: 14,
            },
            RunTarget {
                url: String::new(),
                path: bad.to_string_lossy().into_owned(),
                size: 14,
            },
            RunTarget {
                url: String::new(),
                path: short.to_string_lossy().into_owned(),
                size: 14,
            },
            RunTarget {
                url: String::new(),
                path: dir.join("absent.bin").to_string_lossy().into_owned(),
                size: 14,
            },
        ];
        let runs = vec![
            Run {
                file: 0,
                first: 0,
                end: 7,
                units: [0, 0],
            },
            Run {
                file: 1,
                first: 0,
                end: 7,
                units: [0, 0],
            },
            Run {
                file: 0,
                first: 7,
                end: 14,
                units: [0, 0],
            },
            Run {
                file: 1,
                first: 7,
                end: 14,
                units: [0, 0],
            },
            Run {
                file: 2,
                first: 0,
                end: 3,
                units: [0, 0],
            },
            Run {
                file: 3,
                first: 0,
                end: 7,
                units: [0, 0],
            },
        ];
        let check = |r: &Run, bytes: &[u8]| -> bool {
            let want: &[u8] = if r.first == 0 { b"AAAAAAA" } else { b"BBBBBBB" };
            bytes == want
        };
        let missing = scan_missing(&runs, &targets, &check, 8).unwrap();
        let keys: Vec<(u32, u64)> = missing.iter().map(|r| (r.file, r.first)).collect();
        assert_eq!(
            keys,
            vec![
                (1, 7),
                (2, 0),
                (3, 0),
            ]
        );
        assert_eq!(
            scan_missing(&runs[..1], &targets[..1], &check, 1).unwrap(),
            Vec::new()
        );
        let mut too_big = runs.clone();
        too_big[0].end = u64::MAX;
        assert_eq!(
            scan_missing(&too_big, &targets, &check, 2),
            Err("ScanFailed".into())
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
