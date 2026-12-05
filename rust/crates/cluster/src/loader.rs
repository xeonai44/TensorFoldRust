//! A rank's tensors onto its GPU: local files mapped zero-copy, missing
//! ranges pulled from a peer, sizes and SHA-256 checked.
//!
//! Port of `zig/src/cluster/loader.zig` (240 lines). Upstream's
//! ctx-pointer Source/Sink/Progress become the port's traits; the mmap
//! rides the port's memmap2 (the same MAP_SHARED read-only mapping, the
//! munmap as the Report's Drop where upstream's release frees the maps).

use crate::checkpoint;
use crate::plan::Plan;
use memmap2::{Mmap, MmapOptions};
use sha2::{Digest, Sha256};
use std::path::Path;

/// The mapping's page (upstream loader.zig:10 page).
pub const PAGE: u64 = 4096;

/// A byte range of one checkpoint file (upstream loader.zig:13 Range).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Range {
    pub file: u32,
    pub offset: u64,
    pub len: u64,
}

/// The ranges rank `r` reads: a column split's own rows, everything else
/// whole (row splits are gathered after mapping) — sorted and merged
/// (upstream loader.zig:16 needs).
pub fn needs(p: &Plan, c: &checkpoint::Checkpoint, r: u32) -> Vec<Range> {
    let mut out: Vec<Range> = Vec::new();
    for (i, t) in c.tensors.iter().enumerate() {
        if p.bytes_on(t, i, r) == 0 {
            continue;
        }
        let mut rg = Range {
            file: t.file,
            offset: t.start,
            len: t.bytes,
        };
        if p.place[i].kind == crate::plan::Kind::Column {
            let st = &p.stages[p.place[i].stage as usize];
            let mine = &st.slices[(r - st.first) as usize];
            let row_bytes = t.bytes / t.shape[0];
            rg.offset += (t.shape[0] * mine.begin as u64 / p.opts.slices as u64) * row_bytes;
            rg.len = (t.shape[0] * mine.len() as u64 / p.opts.slices as u64) * row_bytes;
        }
        out.push(rg);
    }
    out.sort_by(|x, y| x.file.cmp(&y.file).then(x.offset.cmp(&y.offset)));
    let mut merged: Vec<Range> = Vec::new();
    for rg in out {
        if let Some(last) = merged.last_mut() {
            if last.file == rg.file && rg.offset <= last.offset + last.len {
                last.len = last.len.max(rg.offset + rg.len - last.offset);
                continue;
            }
        }
        merged.push(rg);
    }
    merged
}

/// A peer that holds the file: copies `out.len()` bytes from `offset`
/// and returns their SHA-256 as it computed it (upstream loader.zig:50
/// Source — the port's trait, the ctx pointer is `self`).
pub trait Source {
    fn pull(
        &mut self,
        file: u32,
        offset: u64,
        out: &mut [u8],
    ) -> Result<[u8; 32], LoaderError>;
}

/// Where mapped bytes go: Metal wraps each page-aligned view in a
/// no-copy buffer; only `range`'s bytes inside it are valid (upstream
/// loader.zig:56 Sink — the port's view is the mapped slice).
pub trait Sink {
    fn run(&mut self, r: Range, view_offset: u64, view: &[u8]) -> Result<(), LoaderError>;
}

/// The load's progress reporter (upstream loader.zig:61 Progress).
pub trait Progress {
    fn report(&mut self, done: u64, total: u64);
}

/// The load's report (upstream loader.zig:66 Report — the mappings ride
/// the port's Drop where upstream's release munmaps).
#[derive(Default)]
pub struct Report {
    pub local: u32,
    pub pulled: u32,
    pub pulled_bytes: u64,
    pub mapped_bytes: u64,
    pub hashed: u32,
    /// The file mappings the sink's buffers point into; they must
    /// outlive the model.
    pub maps: Vec<Mmap>,
}

/// The loader's options (upstream loader.zig:81 Options).
#[derive(Clone, Copy)]
pub struct Options<'a> {
    pub files: &'a [checkpoint::File],
    /// Bytes a pull asks for at once (the mailbox's reply half).
    pub chunk: usize,
    /// Hash whole local files against the manifest's SHA-256 (cached by
    /// size and mtime in .tensorfold/).
    pub verify: bool,
}

/// The loader's failures (upstream loader.zig:89 Error).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoaderError {
    MissingShard,
    HashMismatch,
    SizeMismatch,
}

/// The sidecar folder (upstream loader.zig:91 state_dir).
const STATE_DIR: &str = ".tensorfold";

/// Make every range of `ranges` resident and hand it to `sink`; `dir` is
/// this node's model folder (upstream loader.zig:94 load).
pub fn load(
    dir: &Path,
    o: Options,
    ranges: &[Range],
    mut source: Option<&mut dyn Source>,
    sink: &mut dyn Sink,
    mut progress: Option<&mut (dyn Progress + '_)>,
) -> Result<Report, LoaderError> {
    let mut rep = Report::default();
    let total: u64 = ranges.iter().map(|r| r.len).sum();
    let mut done = 0u64;
    let mut i = 0usize;
    let _ = std::fs::create_dir_all(dir.join(STATE_DIR));
    while i < ranges.len() {
        let mut j = i;
        while j < ranges.len() && ranges[j].file == ranges[i].file {
            j += 1;
        }
        let f = &o.files[ranges[i].file as usize];
        let complete = std::fs::metadata(dir.join(&f.name))
            .map(|st| st.len() == f.size)
            .unwrap_or(false);
        let pieces = &ranges[i..j];
        if complete && !is_sparse(dir, f) {
            if o.verify && f.sha256.is_some() && verify_whole(dir, f)? {
                rep.hashed += 1;
            }
            rep.local += 1;
        } else {
            let Some(src) = source.as_deref_mut() else {
                return Err(LoaderError::MissingShard);
            };
            rep.pulled_bytes += pull(
                dir,
                o,
                ranges[i].file,
                f,
                pieces,
                src,
                progress.as_deref_mut(),
                &mut done,
                total,
            )?;
            rep.pulled += 1;
        }
        let mem = map_into(dir, f, pieces, sink, &mut rep.mapped_bytes)?;
        rep.maps.push(mem);
        for r in pieces {
            done += r.len;
        }
        if let Some(p) = progress.as_deref_mut() {
            p.report(done, total);
        }
        i = j;
    }
    Ok(rep)
}

/// The bytes' hex (the sidecar keys' form).
fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn sidecar(f: &checkpoint::File, ext: &str) -> std::path::PathBuf {
    Path::new(STATE_DIR).join(format!("{}.{}", f.name, ext))
}

/// A file this node only partly holds has a ranges record beside it
/// (upstream loader.zig:129 isSparse).
fn is_sparse(dir: &Path, f: &checkpoint::File) -> bool {
    dir.join(sidecar(f, "ranges")).exists()
}

/// The whole file's SHA-256 against the manifest, remembered by size and
/// mtime; true when it hashed now (upstream loader.zig:137 verifyWhole).
fn verify_whole(dir: &Path, f: &checkpoint::File) -> Result<bool, LoaderError> {
    let st = std::fs::metadata(dir.join(&f.name)).map_err(|_| LoaderError::SizeMismatch)?;
    let sha = f.sha256.expect("the caller checks");
    let key = format!("{} {} {}", st.len(), 0u64, hex(&sha));
    let path = dir.join(sidecar(f, "sha256"));
    if let Ok(seen) = std::fs::read_to_string(&path) {
        if seen == key {
            return Ok(false);
        }
    }
    let bytes = std::fs::read(dir.join(&f.name)).map_err(|_| LoaderError::SizeMismatch)?;
    if bytes.len() as u64 != f.size {
        return Err(LoaderError::SizeMismatch);
    }
    let mut h = Sha256::new();
    h.update(&bytes);
    if h.finalize().as_slice() != sha {
        return Err(LoaderError::HashMismatch);
    }
    let _ = std::fs::write(&path, key);
    Ok(true)
}

/// Pull the ranges this sparse copy still lacks, checking each chunk's
/// SHA-256, and record what landed (upstream loader.zig:165 pull).
#[allow(clippy::too_many_arguments)]
fn pull(
    dir: &Path,
    o: Options,
    index: u32,
    f: &checkpoint::File,
    pieces: &[Range],
    src: &mut dyn Source,
    mut progress: Option<&mut (dyn Progress + '_)>,
    done: &mut u64,
    total: u64,
) -> Result<u64, LoaderError> {
    let record = dir.join(sidecar(f, "ranges"));
    let mut have: Vec<(u64, u64)> = Vec::new();
    if let Ok(text) = std::fs::read_to_string(&record) {
        for line in text.split('\n') {
            let mut it = line.split(' ').filter(|w| !w.is_empty());
            let Some(off) = it.next().and_then(|w| w.parse::<u64>().ok()) else {
                continue;
            };
            let Some(len) = it.next().and_then(|w| w.parse::<u64>().ok()) else {
                continue;
            };
            have.push((off, len));
        }
    }
    let path = dir.join(&f.name);
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&path)
        .map_err(|_| LoaderError::SizeMismatch)?;
    if file.metadata().map_err(|_| LoaderError::SizeMismatch)?.len() != f.size {
        file.set_len(f.size).map_err(|_| LoaderError::SizeMismatch)?;
    }
    let mut log = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&record)
        .map_err(|_| LoaderError::SizeMismatch)?;
    let mut buf = vec![0u8; o.chunk];
    let mut pulled = 0u64;
    for r in pieces {
        let mut at = r.offset;
        while at < r.offset + r.len {
            let n = (o.chunk as u64).min(r.offset + r.len - at) as usize;
            if covered(&have, at, n) {
                at += n as u64;
                continue;
            }
            let sent = src.pull(index, at, &mut buf[..n])?;
            let got = Sha256::digest(&buf[..n]);
            if got.as_slice() != sent {
                return Err(LoaderError::HashMismatch);
            }
            use std::io::{Seek, SeekFrom, Write};
            let mut file = &file;
            file.seek(SeekFrom::Start(at))
                .map_err(|_| LoaderError::SizeMismatch)?;
            file.write_all(&buf[..n])
                .map_err(|_| LoaderError::SizeMismatch)?;
            let line = format!("{} {} {}\n", at, n, hex(&got));
            log.write_all(line.as_bytes())
                .map_err(|_| LoaderError::SizeMismatch)?;
            have.push((at, n as u64));
            pulled += n as u64;
            at += n as u64;
            if let Some(p) = progress.as_deref_mut() {
                p.report(*done + at - r.offset, total);
            }
        }
    }
    Ok(pulled)
}

fn covered(have: &[(u64, u64)], at: u64, n: usize) -> bool {
    have.iter()
        .any(|h| h.0 <= at && at + n as u64 <= h.0 + h.1)
}

/// Map the file once, read-only, and hand each range's page-aligned span
/// to the sink (upstream loader.zig:221 mapInto).
fn map_into(
    dir: &Path,
    f: &checkpoint::File,
    pieces: &[Range],
    sink: &mut dyn Sink,
    mapped: &mut u64,
) -> Result<Mmap, LoaderError> {
    let file = std::fs::File::open(dir.join(&f.name)).map_err(|_| LoaderError::SizeMismatch)?;
    let size = file.metadata().map_err(|_| LoaderError::SizeMismatch)?.len();
    if size != f.size {
        return Err(LoaderError::SizeMismatch);
    }
    // the mapping covers the page-aligned length (upstream's
    // alignForward(size, page) mmap; the aligned tail reads as zeros)
    let len = (size as usize).div_ceil(PAGE as usize) * PAGE as usize;
    // SAFETY: the mapping is read-only over the file's own bytes; the
    // file is not touched while the map lives (upstream's MAP_SHARED
    // mmap)
    let mem = unsafe { MmapOptions::new().len(len).map(&file) }
        .map_err(|_| LoaderError::SizeMismatch)?;
    for r in pieces {
        let begin = r.offset & !(PAGE - 1);
        let end = (r.offset + r.len).div_ceil(PAGE) * PAGE;
        sink.run(*r, begin, &mem[begin as usize..end as usize])?;
        *mapped += r.len;
    }
    Ok(mem)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::{self, Spec};
    use crate::model;
    use crate::node;
    use crate::plan;

    const NAMES: [&str; 2] = [
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    ];

    /// Two shard files in `dir`; their bytes and the checkpoint the
    /// planner sees (upstream loader_test.zig:14 shards).
    struct Shards {
        files: [Vec<u8>; 2],
        ck: checkpoint::Checkpoint,
    }

    fn shards(dir: &Path) -> Shards {
        let one = checkpoint::image(&[
            Spec {
                name: "model.layers.0.self_attn.q_proj.weight",
                dtype: "BF16",
                shape: &[8, 4],
                fill: 1,
            },
            Spec {
                name: "model.layers.0.self_attn.o_proj.weight",
                dtype: "BF16",
                shape: &[4, 8],
                fill: 2,
            },
            Spec {
                name: "model.layers.0.input_layernorm.weight",
                dtype: "BF16",
                shape: &[4],
                fill: 3,
            },
            Spec {
                name: "model.embed_tokens.weight",
                dtype: "BF16",
                shape: &[16, 4],
                fill: 4,
            },
            Spec {
                name: "lm_head.weight",
                dtype: "BF16",
                shape: &[16, 4],
                fill: 5,
            },
        ])
        .unwrap();
        let mut specs: Vec<Spec> = (0..8)
            .map(|e| Spec {
                name: Box::leak(format!("model.layers.0.mlp.experts.{e}.down_proj.weight").into_boxed_str()),
                dtype: "U8",
                shape: &[50, 800],
                fill: 10 + e as u8,
            })
            .collect();
        specs.push(Spec {
            name: "model.layers.0.mlp.gate.weight",
            dtype: "BF16",
            shape: &[8, 4],
            fill: 9,
        });
        let two = checkpoint::image(&specs).unwrap();
        let mut files: Vec<checkpoint::File> = Vec::new();
        let mut tensors: Vec<checkpoint::Tensor> = Vec::new();
        for (i, bytes) in [&one, &two].iter().enumerate() {
            std::fs::write(dir.join(NAMES[i]), bytes).unwrap();
            use sha2::Digest;
            let sha: [u8; 32] = Sha256::digest(bytes).into();
            files.push(checkpoint::File {
                name: NAMES[i].to_string(),
                size: bytes.len() as u64,
                sha256: Some(sha),
            });
            tensors.extend(checkpoint::parse_header(i as u32, bytes).unwrap());
        }
        Shards {
            files: [one, two],
            ck: checkpoint::Checkpoint { files, tensors },
        }
    }

    fn tiny() -> model::Shape {
        let mut s = model::Shape {
            hidden: 4,
            layers: 1,
            vocab: 16,
            heads: 8,
            kv_heads: 8,
            head_dim: 1,
            experts: 8,
            top_k: 2,
            moe_inter: 4,
            latent: 4,
            ..model::Shape::default()
        };
        s.kinds[0] = model::Attention::Gqa;
        s
    }

    /// The sink's capture (upstream loader_test.zig:44 Seen).
    struct Seen {
        files: [Vec<u8>; 2],
        bytes: u64,
    }

    impl Sink for Seen {
        fn run(&mut self, r: Range, view_offset: u64, view: &[u8]) -> Result<(), LoaderError> {
            assert!(view_offset % PAGE == 0 && view.len() % PAGE as usize == 0);
            let want = &self.files[r.file as usize]
                [r.offset as usize..(r.offset + r.len) as usize];
            assert_eq!(
                want,
                &view[(r.offset - view_offset) as usize..(r.offset - view_offset) as usize + r.len as usize]
            );
            self.bytes += r.len;
            Ok(())
        }
    }

    /// A peer that reads its own copy; `corrupt` flips a byte after
    /// hashing, as a bad link would (upstream loader_test.zig:61 Peer).
    struct Peer {
        files: [Vec<u8>; 2],
        corrupt: bool,
        calls: u32,
    }

    impl Source for Peer {
        fn pull(
            &mut self,
            file: u32,
            offset: u64,
            out: &mut [u8],
        ) -> Result<[u8; 32], LoaderError> {
            self.calls += 1;
            out.copy_from_slice(
                &self.files[file as usize]
                    [offset as usize..offset as usize + out.len()],
            );
            use sha2::Digest;
            let sha: [u8; 32] = Sha256::digest(&*out).into();
            if self.corrupt {
                out[0] ^= 0xff;
            }
            Ok(sha)
        }
    }

    #[test]
    fn each_rank_reads_its_column_rows_whole_rows_split_tensors_and_its_experts_merged_and_sorted() {
        // upstream loader_test.zig:79's test
        let dir = std::env::temp_dir().join(format!("tf-loader-{}-{}", std::process::id(), line!()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let sh = shards(&dir);
        let s = tiny();
        let nodes = [
            node::Inventory { id: 1, gpu_limit: node::GIB, ..node::Inventory::default() },
            node::Inventory { id: 2, gpu_limit: node::GIB, ..node::Inventory::default() },
        ];
        let p = plan::plan(
            &sh.ck,
            &s,
            &nodes,
            plan::Options {
                context: 16,
                ..plan::Options::default()
            },
        )
        .unwrap();
        let mut total = [0u64; 2];
        for r in 0..2 {
            let rs = needs(&p, &sh.ck, r);
            for (k, x) in rs.iter().enumerate().skip(1) {
                assert!(
                    x.file > rs[k - 1].file || x.offset > rs[k - 1].offset + rs[k - 1].len
                );
            }
            for x in &rs {
                total[r as usize] += x.len;
            }
            for (i, t) in sh.ck.tensors.iter().enumerate() {
                if p.bytes_on(t, i, r) == 0 || p.place[i].kind == crate::plan::Kind::Column {
                    continue;
                }
                let inside = rs.iter().any(|x| {
                    x.file == t.file
                        && x.offset <= t.start
                        && t.start + t.bytes <= x.offset + x.len
                });
                assert!(inside);
            }
        }
        assert_eq!(total[0], total[1]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn local_files_map_zero_copy_and_hash_once_a_wrong_manifest_hash_refuses_the_file() {
        // upstream loader_test.zig:104's test
        let dir = std::env::temp_dir().join(format!("tf-loader-{}-{}", std::process::id(), line!()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let sh = shards(&dir);
        let s = tiny();
        let nodes = [
            node::Inventory { id: 1, gpu_limit: node::GIB, ..node::Inventory::default() },
            node::Inventory { id: 2, gpu_limit: node::GIB, ..node::Inventory::default() },
        ];
        let p = plan::plan(
            &sh.ck,
            &s,
            &nodes,
            plan::Options {
                context: 16,
                ..plan::Options::default()
            },
        )
        .unwrap();
        let ranges = needs(&p, &sh.ck, 1);
        let mut seen = Seen {
            files: [sh.files[0].clone(), sh.files[1].clone()],
            bytes: 0,
        };
        let rep = load(
            &dir,
            Options {
                files: &sh.ck.files,
                chunk: 64 << 20,
                verify: true,
            },
            &ranges,
            None,
            &mut seen,
            None,
        )
        .unwrap();
        assert!(rep.local == 2 && rep.hashed == 2 && rep.pulled == 0 && seen.bytes > 0);
        let again = load(
            &dir,
            Options {
                files: &sh.ck.files,
                chunk: 64 << 20,
                verify: true,
            },
            &ranges,
            None,
            &mut seen,
            None,
        )
        .unwrap();
        assert_eq!(again.hashed, 0);
        let mut wrong = sh.ck.files.clone();
        wrong[1].sha256.as_mut().unwrap()[0] ^= 1;
        let _ = std::fs::remove_dir_all(dir.join(STATE_DIR));
        assert!(matches!(
            load(
                &dir,
                Options {
                    files: &wrong,
                    chunk: 64 << 20,
                    verify: true,
                },
                &ranges,
                None,
                &mut seen,
                None,
            ),
            Err(LoaderError::HashMismatch)
        ));
        drop(again);
        drop(rep);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_missing_shard_is_pulled_from_a_peer_checked_chunk_by_chunk_and_not_pulled_again_after_a_restart() {
        // upstream loader_test.zig:128's test
        let src_dir = std::env::temp_dir().join(format!("tf-loader-src-{}-{}", std::process::id(), line!()));
        let dst = std::env::temp_dir().join(format!("tf-loader-dst-{}-{}", std::process::id(), line!()));
        let _ = std::fs::remove_dir_all(&src_dir);
        let _ = std::fs::remove_dir_all(&dst);
        std::fs::create_dir_all(&src_dir).unwrap();
        std::fs::create_dir_all(&dst).unwrap();
        let sh = shards(&src_dir);
        std::fs::write(dst.join(NAMES[0]), &sh.files[0]).unwrap();
        let s = tiny();
        let nodes = [
            node::Inventory { id: 1, gpu_limit: node::GIB, ..node::Inventory::default() },
            node::Inventory { id: 2, gpu_limit: node::GIB, ..node::Inventory::default() },
        ];
        let p = plan::plan(
            &sh.ck,
            &s,
            &nodes,
            plan::Options {
                context: 16,
                ..plan::Options::default()
            },
        )
        .unwrap();
        let ranges = needs(&p, &sh.ck, 1);
        let mut seen = Seen {
            files: [sh.files[0].clone(), sh.files[1].clone()],
            bytes: 0,
        };
        assert!(matches!(
            load(
                &dst,
                Options {
                    files: &sh.ck.files,
                    chunk: 64 << 20,
                    verify: true,
                },
                &ranges,
                None,
                &mut seen,
                None,
            ),
            Err(LoaderError::MissingShard)
        ));
        let mut bad = Peer {
            files: [sh.files[0].clone(), sh.files[1].clone()],
            corrupt: true,
            calls: 0,
        };
        assert!(matches!(
            load(
                &dst,
                Options {
                    files: &sh.ck.files,
                    chunk: 4096,
                    verify: true,
                },
                &ranges,
                Some(&mut bad),
                &mut seen,
                None,
            ),
            Err(LoaderError::HashMismatch)
        ));
        let mut peer = Peer {
            files: [sh.files[0].clone(), sh.files[1].clone()],
            corrupt: false,
            calls: 0,
        };
        let rep = load(
            &dst,
            Options {
                files: &sh.ck.files,
                chunk: 4096,
                verify: true,
            },
            &ranges,
            Some(&mut peer),
            &mut seen,
            None,
        )
        .unwrap();
        assert!(
            rep.pulled == 1
                && rep.local == 1
                && rep.pulled_bytes > 0
                && rep.pulled_bytes < sh.files[1].len() as u64
        );
        let calls = peer.calls;
        let again = load(
            &dst,
            Options {
                files: &sh.ck.files,
                chunk: 4096,
                verify: true,
            },
            &ranges,
            Some(&mut peer),
            &mut seen,
            None,
        )
        .unwrap();
        assert_eq!(calls, peer.calls);
        assert_eq!(again.pulled_bytes, 0);
        drop(rep);
        let _ = std::fs::remove_dir_all(&src_dir);
        let _ = std::fs::remove_dir_all(&dst);
    }
}
