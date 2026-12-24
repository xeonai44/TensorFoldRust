//! The snapshot --slide keeps before a folder's first lesson, the loader
//! passing it by, and the rollback that uses it.
//!
//! Port of `zig/src/core/originals_test.zig` (600 lines, 17 walks). Each test
//! cites its upstream line. Adaptations: upstream's `TmpDir` becomes a unique
//! directory under the system temp dir cleaned on drop; arena allocators are
//! gone; paths are Rust `String`/`Path`; the raw `pread`/`pwrite` flip and
//! in-place shard patch use `std::os::unix::fs::FileExt` or `Seek`+`Write`.
//! The lock walks use in-process leases (upstream's `originals_lock_test.zig`
//! cross-process walk is not among the 17 and is not ported; see the crate
//! tests' lease walk).

use crate::originals::{self, Error, Options};
use sha2::{Digest, Sha256};
use std::fs::{self, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

const SHARD1: &str = "model-00001-of-00002.safetensors";
const SHARD2: &str = "model-00002-of-00002.safetensors";
/// The files a lesson may write, as the snapshot lists them (name order),
/// then one it never writes.
const FILES: [&str; 6] = [
    "config.json",
    SHARD1,
    SHARD2,
    "model.safetensors.index.json",
    "mtp-4bit.safetensors",
    "tokenizer.json",
];
const KEPT_FILES: usize = FILES.len() - 1;
const UP: [f32; 6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
const INDEX_PULLED: &str = r#"{"metadata": {"total_size": 48}, "weight_map": {"layers.0.up.weight": "model-00001-of-00002.safetensors", "layers.1.down.weight": "model-00002-of-00002.safetensors"}}"#;
const INDEX_TAUGHT: &str = r#"{"metadata": {"total_size": 60}, "weight_map": {"layers.0.up.weight": "model-00001-of-00002.safetensors", "layers.1.down.weight": "model-00002-of-00002.safetensors"}}"#;

/// A fresh directory under the temp dir, cleaned on drop.
struct TempDir {
    root: PathBuf,
}

impl TempDir {
    fn new(name: &str) -> TempDir {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "tf-originals-{name}-{}-{n}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        TempDir { root }
    }

    /// A model folder as a pull leaves it. Upstream: `model`
    /// (originals_test.zig:51).
    fn model(&self) -> String {
        let dir = self.root.join("m");
        fs::create_dir_all(dir.join(".cache/huggingface")).unwrap();
        let d = dir.to_string_lossy().into_owned();
        put(&d, SHARD1, &tensor("layers.0.up.weight", &UP));
        put(
            &d,
            SHARD2,
            &tensor("layers.1.down.weight", &[7.0, 8.0, 9.0, 10.0]),
        );
        put(
            &d,
            "mtp-4bit.safetensors",
            &tensor("layers.1.mixer.weight", &[11.0, 12.0]),
        );
        put(&d, "model.safetensors.index.json", INDEX_PULLED.as_bytes());
        let config =
            r#"{"model_type": "nemotron_h", "moe_shared_expert_intermediate_size": 3712}"#;
        put(&d, "config.json", config.as_bytes());
        put(&d, "tokenizer.json", br#"{"model": {}}"#);
        put(&d, ".cache/huggingface/x.metadata", b"etag");
        d
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn path(dir: &str, name: &str) -> String {
    format!("{dir}/{name}")
}

/// A safetensors file of one f32 tensor, as a shard holds it. Upstream:
/// `tensor` (originals_test.zig:27).
fn tensor(name: &str, values: &[f32]) -> Vec<u8> {
    let head = format!(
        "{{\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[0,{}]}}}}",
        values.len(),
        values.len() * 4
    );
    let padded = head.len().div_ceil(8) * 8;
    let mut out = Vec::with_capacity(8 + padded + values.len() * 4);
    out.extend_from_slice(&(padded as u64).to_le_bytes());
    out.extend_from_slice(head.as_bytes());
    out.resize(8 + padded, b' ');
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn put(dir: &str, name: &str, bytes: &[u8]) {
    fs::write(path(dir, name), bytes).unwrap();
}

/// `bytes` written beside `name` and renamed over it, as the learner
/// rewrites a shard, the index or config.json. Upstream: `replace`
/// (originals_test.zig:44).
fn replace(dir: &str, name: &str, bytes: &[u8]) {
    let tmp = format!("{name}.tmp");
    put(dir, &tmp, bytes);
    fs::rename(path(dir, &tmp), path(dir, name)).unwrap();
}

/// A lesson's writes as the learner makes them: a shard rewritten, one
/// written in place, the index, config.json, more. Upstream: `teach`
/// (originals_test.zig:66).
fn teach(dir: &str) {
    replace(
        dir,
        SHARD1,
        &tensor(
            "layers.0.up.weight",
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.5, 0.0, 0.0],
        ),
    );
    let shard2 = path(dir, SHARD2);
    let len = fs::read(&shard2).unwrap().len();
    let end = len - 4;
    let moved = 99.0f32;
    let file = OpenOptions::new().write(true).open(&shard2).unwrap();
    assert_eq!(file.write_at(&moved.to_le_bytes(), end as u64).unwrap(), 4);
    replace(
        dir,
        "model.safetensors.index.json",
        INDEX_TAUGHT.as_bytes(),
    );
    let config = r#"{"model_type": "nemotron_h", "moe_shared_expert_intermediate_size": 3776, "tensorfold_learned_neurons": 64}"#;
    replace(dir, "config.json", config.as_bytes());
    put(
        dir,
        "living-weights-00001.safetensors",
        &tensor("layers.0.a", &[0.5]),
    );
    put(dir, &format!("{SHARD2}.tmp"), b"a write cut short");
}

fn read(dir: &str, name: &str) -> Vec<u8> {
    fs::read(path(dir, name)).unwrap()
}

/// Every file of `FILES` in `dir`, read now. Upstream: `bytesOf`
/// (originals_test.zig:87).
fn bytes_of(dir: &str) -> Vec<Vec<u8>> {
    FILES.iter().map(|name| read(dir, name)).collect()
}

fn same_bytes(x: &[Vec<u8>], y: &[Vec<u8>]) -> bool {
    x.len() == y.len() && x.iter().zip(y).all(|(p, q)| p == q)
}

fn exists(p: &str) -> bool {
    fs::symlink_metadata(p).is_ok()
}

fn has(text: &str, part: &str) -> bool {
    text.contains(part)
}

/// The first byte of `p` flipped, in place. Upstream: `flip`
/// (originals_test.zig:108).
fn flip(p: &str) {
    let Ok(mut file) = OpenOptions::new().read(true).write(true).open(p) else {
        return;
    };
    let mut b = [0u8; 1];
    if file.read_exact(&mut b).is_err() {
        return;
    }
    b[0] ^= 1;
    if file.seek(SeekFrom::Start(0)).is_err() {
        return;
    }
    let _ = file.write_all(&b);
}

fn short(_: &str) -> Option<u64> {
    Some(1)
}

fn plenty(_: &str) -> Option<u64> {
    Some(1 << 50)
}

/// A unique graph path written as a path relative to the process's working
/// directory, resolving to `abs` (as upstream's relative
/// `.zig-cache/tmp/...` graph does).
fn relative_to_cwd(abs: &Path) -> String {
    let cwd = fs::canonicalize(std::env::current_dir().unwrap()).unwrap();
    let parent = fs::canonicalize(abs.parent().unwrap()).unwrap();
    let abs = parent.join(abs.file_name().unwrap());
    let cwd_parts: Vec<_> = cwd.components().collect();
    let abs_parts: Vec<_> = abs.components().collect();
    let mut common = 0;
    while common < cwd_parts.len()
        && common < abs_parts.len()
        && cwd_parts[common] == abs_parts[common]
    {
        common += 1;
    }
    let mut out = String::new();
    for _ in common..cwd_parts.len() {
        out.push_str("../");
    }
    for part in &abs_parts[common..] {
        if let Component::Normal(s) = part {
            out.push_str(&s.to_string_lossy());
            out.push('/');
        }
    }
    if out.ends_with('/') {
        out.pop();
    }
    out
}

fn hex(digest: &[u8]) -> String {
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

/// Upstream: originals_test.zig:126.
#[test]
fn a_snapshot_is_made_once_before_the_first_lesson_and_later_lessons_reuse_it_as_it_was() {
    let tmp = TempDir::new("once");
    let dir = tmp.model();
    let before = bytes_of(&dir);
    let mut why = String::new();
    let first = originals::keep(&dir, None, &Options::default(), &mut why).unwrap();
    assert!(first.made);
    assert_eq!(first.files, KEPT_FILES);
    assert!(first.cloned == 0 || first.cloned == first.files); // one file system: all clones or none
    assert!(!first.taught);
    let snap = path(&dir, originals::FOLDER_NAME);
    let sums = String::from_utf8(read(&snap, "SHA256SUMS")).unwrap();
    for (name, bytes) in FILES[..KEPT_FILES].iter().zip(before[..KEPT_FILES].iter()) {
        let d = Sha256::digest(bytes);
        assert!(has(&sums, &format!("{}  {name}\n", hex(&d))));
        assert_eq!(bytes, &read(&snap, name));
    }
    assert!(!exists(&path(&snap, "tokenizer.json"))); // a lesson never writes it
    teach(&dir);
    assert!(!same_bytes(&before, &bytes_of(&dir)));
    let again = originals::keep(&dir, None, &Options::default(), &mut why).unwrap();
    assert!(!again.made);
    assert_eq!(sums, String::from_utf8(read(&snap, "SHA256SUMS")).unwrap());
    for (name, bytes) in FILES[..KEPT_FILES].iter().zip(before[..KEPT_FILES].iter()) {
        assert_eq!(bytes, &read(&snap, name));
    }
}

/// Upstream: originals_test.zig:161.
#[test]
fn the_snapshot_is_a_hidden_folder_and_the_folders_own_files_keep_their_bytes_inodes_and_single_links()
{
    let tmp = TempDir::new("hidden");
    let dir = tmp.model();
    let before = bytes_of(&dir);
    let stats: Vec<_> = FILES
        .iter()
        .map(|name| fs::symlink_metadata(path(&dir, name)).unwrap())
        .collect();
    let mut why = String::new();
    originals::keep(&dir, None, &Options::default(), &mut why).unwrap();
    assert!(originals::FOLDER_NAME.starts_with('.')); // loaders read a folder's own files, not hidden ones
    assert!(same_bytes(&before, &bytes_of(&dir)));
    for (name, was) in FILES.iter().zip(stats) {
        let now = fs::symlink_metadata(path(&dir, name)).unwrap();
        // never a link, which --slide refuses
        assert_eq!(now.ino(), was.ino());
        assert_eq!(now.nlink(), 1);
        assert!(now.file_type().is_file());
    }
    let seen = fs::read_dir(&dir).unwrap().count();
    assert_eq!(seen, FILES.len() + 2); // its files, .cache and the snapshot: nothing else at the top
}

/// Upstream: originals_test.zig:191.
#[test]
fn a_kept_file_that_does_not_match_its_original_removes_the_snapshot_and_refuses_the_lesson() {
    let tmp = TempDir::new("mismatch");
    let dir = tmp.model();
    let before = bytes_of(&dir);
    for clones in [true, false] {
        let mut why = String::new();
        let o = Options {
            clones,
            free: plenty,
            tamper: Some(flip),
            ..Options::default()
        };
        let e = originals::keep(&dir, None, &o, &mut why).unwrap_err();
        assert!(matches!(e, Error::Mismatch));
        assert!(
            has(&why, "does not match the original") && has(&why, "nothing was taught")
        );
        assert!(!exists(&path(&dir, originals::FOLDER_NAME)));
        assert!(!exists(&path(
            &dir,
            &format!("{}.partial", originals::FOLDER_NAME)
        )));
        assert!(same_bytes(&before, &bytes_of(&dir)));
    }
    let mut why = String::new();
    assert!(
        originals::keep(&dir, None, &Options::default(), &mut why)
            .unwrap()
            .made
    );
}

/// Upstream: originals_test.zig:213.
#[test]
fn without_clones_the_copy_is_refused_by_name_when_the_disk_is_short_and_checked_like_a_clone_when_it_fits()
{
    let tmp = TempDir::new("space");
    let dir = tmp.model();
    let before = bytes_of(&dir);
    let mut why = String::new();
    let tight = Options {
        clones: false,
        free: short,
        ..Options::default()
    };
    let e = originals::keep(&dir, None, &tight, &mut why).unwrap_err();
    assert!(matches!(e, Error::NoSpace));
    assert!(has(&why, &dir) && has(&why, "GB free"));
    assert!(!exists(&path(&dir, originals::FOLDER_NAME)));
    assert!(!exists(&path(
        &dir,
        &format!("{}.partial", originals::FOLDER_NAME)
    )));
    let k = originals::keep(
        &dir,
        None,
        &Options {
            clones: false,
            free: plenty,
            ..Options::default()
        },
        &mut why,
    )
    .unwrap();
    assert!(k.made && k.cloned == 0 && k.files == KEPT_FILES);
    let snap = path(&dir, originals::FOLDER_NAME);
    for (name, bytes) in FILES[..KEPT_FILES].iter().zip(before[..KEPT_FILES].iter()) {
        assert_eq!(bytes, &read(&snap, name));
    }
}

/// Upstream: originals_test.zig:236.
#[test]
fn a_rollback_puts_back_every_kept_file_byte_for_byte_removes_what_lessons_added_and_keeps_the_snapshot()
{
    for clones in [true, false] {
        let tmp = TempDir::new("rollback");
        let dir = tmp.model();
        let before = bytes_of(&dir);
        // relative here, kept absolute
        let graph = relative_to_cwd(&tmp.root.join("facts.json"));
        let mut why = String::new();
        let o = Options {
            clones,
            free: plenty,
            ..Options::default()
        };
        originals::keep(&dir, Some(&graph), &o, &mut why).unwrap();
        let facts = r#"{"facts": [{"id": 1, "text": "I like blue."}], "next": 2}"#;
        fs::write(&graph, facts).unwrap();
        teach(&dir);
        assert!(!same_bytes(&before, &bytes_of(&dir)));
        let r = originals::rollback(&dir, &o, &mut why).unwrap();
        assert_eq!(r.files, KEPT_FILES);
        if !clones {
            assert_eq!(r.cloned, 0);
        }
        assert!(same_bytes(&before, &bytes_of(&dir)));
        assert_eq!(r.removed.len(), 2);
        for name in &r.removed {
            let lesson = name == "living-weights-00001.safetensors";
            assert!(lesson || *name == format!("{SHARD2}.tmp"));
        }
        assert!(!exists(&path(&dir, "living-weights-00001.safetensors")));
        assert!(!exists(&path(&dir, &format!("{SHARD2}.tmp"))));
        assert_eq!(r.graphs.len(), 1);
        assert!(
            Path::new(&r.graphs[0].path).is_absolute()
                && r.graphs[0].err.is_none()
                && !exists(&graph)
        );
        assert!(
            r.left.is_empty()
                && !exists(&format!("{graph}{}", originals::TAUGHT_SUFFIX))
        );
        assert!(exists(&path(&dir, ".cache/huggingface/x.metadata")));
        assert!(!originals::keep(&dir, None, &o, &mut why).unwrap().made); // the next lesson reuses it
    }
}

/// Upstream: originals_test.zig:274.
#[test]
fn security_a_rollback_leaves_a_fact_graph_its_snapshot_lists_unless_the_graphs_own_side_names_the_folder()
{
    let tmp = TempDir::new("graph-side");
    let dir = tmp.model();
    let mut why = String::new();
    let o = Options {
        clones: false,
        free: plenty,
        ..Options::default()
    };
    originals::keep(&dir, None, &o, &mut why).unwrap();
    // two fact graphs of the user's: one no folder is tied to, one another folder learned from
    let root = fs::canonicalize(&tmp.root).unwrap();
    let mine = root.join("mine.json").to_string_lossy().into_owned();
    let other = root.join("other.json").to_string_lossy().into_owned();
    let others = format!("{other}{}", originals::TAUGHT_SUFFIX);
    let facts = r#"{"facts": [{"id": 1, "text": "I like blue."}], "next": 2}"#;
    for graph in [&mine, &other] {
        fs::write(graph, facts).unwrap();
    }
    fs::write(&others, "/another/model/folder\n").unwrap();
    // the folder's side of the story, as a repository could ship it: its snapshot lists both
    let list = format!("{mine}\n{other}\n");
    fs::write(
        path(
            &dir,
            &format!("{}/graphs", originals::FOLDER_NAME),
        ),
        list,
    )
    .unwrap();
    teach(&dir);
    let r = originals::rollback(&dir, &o, &mut why).unwrap();
    assert_eq!(r.graphs.len(), 0);
    assert_eq!(r.left.len(), 2);
    assert!(exists(&mine) && exists(&other));
    // once a server teaches the folder with `mine`, the graph's folders file names it and a rollback takes that one
    originals::keep(&dir, Some(&mine), &o, &mut why).unwrap();
    let again = originals::rollback(&dir, &o, &mut why).unwrap();
    assert_eq!(again.graphs.len(), 1);
    assert_eq!(again.graphs[0].path, mine);
    assert!(!exists(&mine) && exists(&other));
    assert_eq!(
        fs::read_to_string(&others).unwrap(),
        "/another/model/folder\n"
    );
}

/// A removed graph's folders file turned into a folder, which no unlink of a
/// file removes. Upstream: `stuck` (originals_test.zig:311).
fn stuck(taught: &str) {
    let _ = fs::remove_file(taught);
    let _ = fs::create_dir(taught);
}

/// Upstream: originals_test.zig:316.
#[test]
fn security_a_removed_fact_graph_takes_its_folders_file_along_and_one_that_stays_is_reported_not_fatal()
{
    let tmp = TempDir::new("graph-folders");
    let dir = tmp.model();
    let mut why = String::new();
    let root = fs::canonicalize(&tmp.root).unwrap();
    let graph = root.join("shared.json").to_string_lossy().into_owned();
    let taught = format!("{graph}{}", originals::TAUGHT_SUFFIX);
    let facts = r#"{"facts": [{"id": 1, "text": "I like blue."}], "next": 2}"#;
    // another folder learned from this graph too: a graph made here later must not inherit its name
    fs::write(&taught, "/another/model/folder\n").unwrap();
    let hooks: [Option<fn(&str)>; 2] = [None, Some(stuck)];
    for hook in hooks {
        let o = Options {
            clones: false,
            free: plenty,
            graph_gone: hook,
            ..Options::default()
        };
        originals::keep(&dir, Some(&graph), &o, &mut why).unwrap();
        fs::write(&graph, facts).unwrap();
        teach(&dir);
        let r = originals::rollback(&dir, &o, &mut why).unwrap();
        assert_eq!(r.files, KEPT_FILES);
        assert!(r.graphs.len() == 1 && r.left.is_empty() && !exists(&graph));
        // a folders file that stays is the rollback's to report, after the files are back
        assert_eq!(hook.is_some(), r.graphs[0].err.is_some());
        assert_eq!(hook.is_some(), exists(&taught));
    }
}

/// Upstream: originals_test.zig:345.
#[test]
fn security_a_folders_file_that_cannot_be_read_leaves_its_fact_graph_and_the_rollback_still_finishes()
{
    let tmp = TempDir::new("graph-unread");
    let dir = tmp.model();
    let mut why = String::new();
    let o = Options {
        clones: false,
        free: plenty,
        ..Options::default()
    };
    originals::keep(&dir, None, &o, &mut why).unwrap();
    let root = fs::canonicalize(&tmp.root).unwrap();
    let graph = root.join("mine.json").to_string_lossy().into_owned();
    fs::write(&graph, r#"{"facts": [], "next": 1}"#).unwrap();
    fs::create_dir(format!("{graph}{}", originals::TAUGHT_SUFFIX)).unwrap();
    let list = path(
        &dir,
        &format!("{}/graphs", originals::FOLDER_NAME),
    );
    fs::write(&list, format!("{graph}\n")).unwrap();
    teach(&dir);
    let r = originals::rollback(&dir, &o, &mut why).unwrap();
    assert_eq!(r.files, KEPT_FILES);
    assert!(
        r.graphs.is_empty()
            && r.left.len() == 1
            && r.left[0].err.is_some()
            && exists(&graph)
    );
}

/// Upstream: originals_test.zig:368.
#[test]
fn a_rollback_removes_only_what_tensorfold_writes_there_files_the_user_added_after_the_snapshot_stay() {
    let tmp = TempDir::new("user-files");
    let dir = tmp.model();
    let before = bytes_of(&dir);
    let mut why = String::new();
    originals::keep(&dir, None, &Options::default(), &mut why).unwrap();
    teach(&dir);
    let theirs = [
        "user-extra.safetensors",
        "other.tensorfold-rollback",
        "living-weights-mine.safetensors",
        "notes.tmp",
        "tokenizer.json.tmp",
    ];
    for name in theirs {
        put(&dir, name, b"the user's");
    }
    let ours = [
        "living-weights-00001.safetensors",
        &format!("{SHARD2}.tmp"),
        "living-weights.safetensors",
        "living-weights-00002.safetensors.tmp",
    ];
    for name in &ours[2..] {
        put(&dir, name, b"a lesson's");
    }
    let r = originals::rollback(&dir, &Options::default(), &mut why).unwrap();
    assert!(same_bytes(&before, &bytes_of(&dir)));
    for name in theirs {
        assert_eq!(read(&dir, name), b"the user's");
    }
    for name in ours {
        assert!(!exists(&path(&dir, name)));
    }
    assert_eq!(ours.len(), r.removed.len());
}

fn config_uncloned(src: &str) -> bool {
    src.ends_with("/config.json")
}

/// The put-back temps left in `dir`. Upstream: `temps`
/// (originals_test.zig:402).
fn temps(dir: &str) -> usize {
    fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap())
        .filter(|e| {
            e.file_name()
                .to_string_lossy()
                .ends_with(".tensorfold-rollback")
        })
        .count()
}

/// Upstream: originals_test.zig:411.
#[test]
fn a_rollback_refused_for_space_leaves_the_folder_as_it_was_though_other_files_were_cloned_before_the_check()
{
    let tmp = TempDir::new("rollback-space");
    let dir = tmp.model();
    let before = bytes_of(&dir);
    let mut why = String::new();
    originals::keep(&dir, None, &Options::default(), &mut why).unwrap();
    teach(&dir);
    let taught = bytes_of(&dir);
    let short_mixed = Options {
        free: short,
        uncloned: Some(config_uncloned),
        ..Options::default()
    }; // config.json is copied
    let e = originals::rollback(&dir, &short_mixed, &mut why).unwrap_err();
    assert!(matches!(e, Error::NoSpace));
    assert!(
        has(&why, "GB free")
            && has(&why, "roll back again")
            && !has(&why, "teach a copy")
    );
    assert!(same_bytes(&taught, &bytes_of(&dir)));
    assert_eq!(temps(&dir), 0);
    originals::rollback(
        &dir,
        &Options {
            free: plenty,
            uncloned: Some(config_uncloned),
            ..Options::default()
        },
        &mut why,
    )
    .unwrap();
    assert!(same_bytes(&before, &bytes_of(&dir)));
}

/// Upstream: originals_test.zig:433.
#[test]
fn a_rollback_whose_put_back_files_do_not_match_keeps_what_lessons_added_and_the_next_one_finishes() {
    for clones in [true, false] {
        let tmp = TempDir::new("rollback-tamper");
        let dir = tmp.model();
        let before = bytes_of(&dir);
        let graph = relative_to_cwd(&tmp.root.join("facts.json"));
        let mut why = String::new();
        originals::keep(
            &dir,
            Some(&graph),
            &Options {
                clones,
                free: plenty,
                ..Options::default()
            },
            &mut why,
        )
        .unwrap();
        fs::write(&graph, r#"{"facts": [], "next": 1}"#).unwrap();
        teach(&dir);
        let off = Options {
            clones,
            free: plenty,
            tamper: Some(flip),
            ..Options::default()
        };
        let e = originals::rollback(&dir, &off, &mut why).unwrap_err();
        assert!(matches!(e, Error::NotRestored));
        assert!(has(&why, "roll back again"));
        let lesson = path(&dir, "living-weights-00001.safetensors");
        let cut = path(&dir, &format!("{SHARD2}.tmp"));
        assert!(exists(&lesson) && exists(&cut) && exists(&graph));
        originals::rollback(
            &dir,
            &Options {
                clones,
                free: plenty,
                ..Options::default()
            },
            &mut why,
        )
        .unwrap();
        assert!(same_bytes(&before, &bytes_of(&dir)));
        assert!(!exists(&lesson) && !exists(&graph));
    }
}

/// Upstream: originals_test.zig:460.
#[test]
fn a_rollback_is_refused_while_any_server_holds_the_folder_and_a_slide_server_holds_it_alone() {
    let tmp = TempDir::new("locks");
    let dir = tmp.model();
    let before = bytes_of(&dir);
    let mut why = String::new();
    originals::keep(&dir, None, &Options::default(), &mut why).unwrap();
    teach(&dir);
    let taught = bytes_of(&dir);
    let plain = originals::hold(&dir, false).unwrap();
    let other = originals::hold(&dir, false).unwrap(); // two plain servers share a folder
    other.release();
    assert!(matches!(originals::hold(&dir, true), Err(Error::Busy))); // a --slide server refuses a folder in use
    let e = originals::rollback(&dir, &Options::default(), &mut why).unwrap_err();
    assert!(matches!(e, Error::Busy));
    assert!(has(&why, "open: stop it, then roll back"));
    plain.release();
    let slide = originals::hold(&dir, true).unwrap();
    assert!(matches!(originals::hold(&dir, false), Err(Error::Busy)));
    why.clear();
    assert!(matches!(
        originals::rollback(&dir, &Options::default(), &mut why),
        Err(Error::Busy)
    ));
    assert!(same_bytes(&taught, &bytes_of(&dir)));
    slide.release();
    originals::rollback(&dir, &Options::default(), &mut why).unwrap();
    assert!(same_bytes(&before, &bytes_of(&dir)));
}

/// Upstream: originals_test.zig:490.
#[test]
fn a_server_is_refused_beside_a_slide_server_or_a_rollback_and_slide_refuses_a_folder_that_cannot_lock()
{
    let tmp = TempDir::new("serving");
    let dir = tmp.model();
    let mut why = String::new();
    let rewriting = originals::hold(&dir, true).unwrap(); // a --slide server's hold, or a rollback's
    assert!(matches!(
        originals::serving(&dir, false, &mut why),
        Err(Error::Busy)
    ));
    assert!(has(&why, "--slide server") && has(&why, "rollback"));
    assert!(matches!(
        originals::serving(&dir, true, &mut why),
        Err(Error::Busy)
    ));
    assert!(has(&why, "teach a copy"));
    rewriting.release();
    let one = originals::serving(&dir, false, &mut why)
        .unwrap()
        .expect("a hold");
    let two = originals::serving(&dir, false, &mut why)
        .unwrap()
        .expect("a hold"); // servers share it
    assert!(matches!(
        originals::serving(&dir, true, &mut why),
        Err(Error::Busy)
    ));
    two.release();
    one.release();
    let unlockable = path(&dir, "no-such-folder"); // a folder flock cannot hold
    assert!(matches!(
        originals::serving(&unlockable, true, &mut why),
        Err(Error::Unlockable)
    ));
    assert!(has(&why, "disk that locks"));
    assert!(originals::serving(&unlockable, false, &mut why).unwrap().is_none()); // served unheld, and told
    assert!(has(&why, "cannot be locked"));
}

/// Upstream: originals_test.zig:517.
#[test]
fn a_damaged_snapshot_or_none_is_refused_by_rollback_and_by_the_next_lesson_and_nothing_changes() {
    let tmp = TempDir::new("damaged");
    let dir = tmp.model();
    let mut why = String::new();
    let e = originals::rollback(&dir, &Options::default(), &mut why).unwrap_err();
    assert!(matches!(e, Error::NoSnapshot));
    assert!(has(&why, "nothing to roll back to"));
    originals::keep(&dir, None, &Options::default(), &mut why).unwrap();
    teach(&dir);
    let taught = bytes_of(&dir);
    let snap = path(&dir, originals::FOLDER_NAME);
    flip(&path(&snap, SHARD1));
    why.clear();
    let e = originals::rollback(&dir, &Options::default(), &mut why).unwrap_err();
    assert!(matches!(e, Error::Damaged));
    assert!(has(&why, SHARD1) && has(&why, "left as it is"));
    assert!(same_bytes(&taught, &bytes_of(&dir)));
    flip(&path(&snap, SHARD1)); // whole again: the next check is a missing file alone
    fs::remove_file(path(&snap, SHARD2)).unwrap();
    why.clear();
    let e = originals::keep(&dir, None, &Options::default(), &mut why).unwrap_err();
    assert!(matches!(e, Error::Damaged));
    assert!(has(&why, SHARD2));
    fs::remove_file(path(&snap, "SHA256SUMS")).unwrap();
    why.clear();
    let e = originals::keep(&dir, None, &Options::default(), &mut why).unwrap_err();
    assert!(matches!(e, Error::Damaged));
    assert!(has(&why, "SHA256SUMS"));
    assert!(same_bytes(&taught, &bytes_of(&dir)));
}

/// Upstream: originals_test.zig:549.
#[test]
fn a_later_lesson_hashes_the_snapshot_it_finds_a_damaged_one_refuses_the_lesson_and_the_folder_stays_as_taught()
{
    let tmp = TempDir::new("late-damaged");
    let dir = tmp.model();
    let mut why = String::new();
    originals::keep(&dir, None, &Options::default(), &mut why).unwrap();
    teach(&dir);
    let taught = bytes_of(&dir);
    flip(&path(&path(&dir, originals::FOLDER_NAME), SHARD1));
    why.clear();
    let e = originals::keep(&dir, None, &Options::default(), &mut why).unwrap_err();
    assert!(matches!(e, Error::Damaged));
    assert!(has(&why, SHARD1) && has(&why, "the way back is broken"));
    assert!(same_bytes(&taught, &bytes_of(&dir)));
}

/// Upstream: originals_test.zig:568.
#[test]
fn the_process_that_made_or_hashed_the_snapshot_does_not_hash_it_again_at_its_later_lessons() {
    let tmp = TempDir::new("checked");
    let dir = tmp.model();
    let mut why = String::new();
    let first = originals::keep(&dir, None, &Options::default(), &mut why).unwrap();
    assert!(first.made && !first.checked);
    let found = originals::keep(&dir, None, &Options::default(), &mut why).unwrap(); // another process's first lesson
    assert!(
        !found.made
            && found.checked
            && found.files == KEPT_FILES
            && found.bytes == first.bytes
    );
    flip(&path(&path(&dir, originals::FOLDER_NAME), SHARD1));
    let later = originals::keep(
        &dir,
        None,
        &Options {
            checked: true,
            ..Options::default()
        },
        &mut why,
    )
    .unwrap();
    assert!(!later.made && !later.checked);
}

/// Upstream: originals_test.zig:586.
#[test]
fn a_folder_an_earlier_release_taught_is_kept_as_it_is_now_and_the_snapshot_says_so() {
    let tmp = TempDir::new("taught");
    let dir = tmp.model();
    teach(&dir);
    let taught = bytes_of(&dir);
    let mut why = String::new();
    let k = originals::keep(&dir, None, &Options::default(), &mut why).unwrap();
    assert!(k.made && k.taught && k.files == KEPT_FILES + 1); // its lesson file is kept as well
    assert!(same_bytes(&taught, &bytes_of(&dir)));
}
