//! What `tensorfold rm` takes from a repo's cache folder: snapshots, the
//! blobs only they reach, refs and bytes freed.
//!
//! Port of `zig/src/cli/rm_plan.zig` (281 lines). `std.Io`'s directory handles
//! and `File.Stat` become `std::fs` paths and `Metadata` (with `MetadataExt`
//! for the inode, link count and times the plan reads). Names are lossily
//! converted to `String`, as the cache's are plain ASCII.

use std::collections::{BTreeSet, HashMap};
use std::path::Path;

use crate::hub;

/// One entry below the repo's folder: its path from there, '/'-joined, and
/// its own metadata, a link not followed.
///
/// Upstream: `rm_plan.zig:10  const Entry`.
struct Entry {
    rel: String,
    stat: std::fs::Metadata,
}

/// A snapshot folder by name (a commit): the blobs its links and hard links
/// reach, its files and its links out.
///
/// Upstream: `rm_plan.zig:13  pub const Snapshot`.
pub struct Snapshot {
    pub name: String,
    pub blobs: Vec<String>,
    pub files: Vec<std::fs::Metadata>,
    pub outside: Vec<String>,
}

/// A file under refs/ by name ("main", "pr/1"), with the commit it names when
/// it holds one.
///
/// Upstream: `rm_plan.zig:16  pub const Ref`.
pub struct Ref {
    pub name: String,
    pub commit: Option<String>,
    pub stat: std::fs::Metadata,
}

/// A file directly in blobs/.
///
/// Upstream: `rm_plan.zig:19  pub const Blob`.
pub struct Blob {
    pub name: String,
    pub stat: std::fs::Metadata,
}

/// A repo's cache folder as read: its snapshots, blobs and refs by name, and
/// every file anywhere below it.
///
/// Upstream: `rm_plan.zig:22  pub const Repo`.
pub struct Repo {
    pub snapshots: Vec<Snapshot>,
    pub blobs: Vec<Blob>,
    pub refs: Vec<Ref>,
    pub files: Vec<std::fs::Metadata>,
    pub fingerprint: [u8; 32],
}

impl Repo {
    /// The snapshot `revision` names: a 40-hex commit with a snapshot folder,
    /// or a ref whose commit has one.
    ///
    /// Upstream: `rm_plan.zig:30  pub fn find`.
    pub fn find(&self, revision: &str) -> Option<usize> {
        let commit = if hub::hex_sha(revision) {
            revision
        } else {
            let mut named = None;
            for r in &self.refs {
                if r.name == revision {
                    named = Some(r.commit.as_deref()?);
                    break;
                }
            }
            named?
        };
        self.snapshots
            .iter()
            .position(|s| s.name.eq_ignore_ascii_case(commit))
    }

    /// The names of the refs that name snapshot `name`, sorted.
    ///
    /// Upstream: `rm_plan.zig:39  pub fn refsOf`.
    pub fn refs_of(&self, name: &str) -> Vec<String> {
        let mut out: Vec<String> = self
            .refs
            .iter()
            .filter(|r| {
                r.commit
                    .as_deref()
                    .is_some_and(|c| c.eq_ignore_ascii_case(name))
            })
            .map(|r| r.name.clone())
            .collect();
        out.sort();
        out
    }
}

/// A snapshot that goes, with the refs that name it.
///
/// Upstream: `rm_plan.zig:47  pub const Gone`.
pub struct Gone {
    pub name: String,
    pub refs: Vec<String>,
}

/// What a removal takes by name, the links out of the folder (only the links
/// go) and the bytes that frees.
///
/// Upstream: `rm_plan.zig:50  pub const Plan`.
pub struct Plan {
    pub whole: bool,
    pub snapshots: Vec<Gone>,
    pub blobs: Vec<String>,
    pub refs: Vec<String>,
    pub outside: Vec<String>,
    pub bytes: u64,
    pub kept_snapshots: usize,
    pub kept_blobs: usize,
}

/// Reads the repo's folder at `folder`; nothing below it is followed, and
/// links are resolved only to classify them.
///
/// Upstream: `rm_plan.zig:62  pub fn scan`.
///
/// # Errors
/// The folder's own I/O errors.
pub fn scan(folder: &Path) -> std::io::Result<Repo> {
    let mut all: Vec<Entry> = Vec::new();
    walk(folder, "", &mut all)?;
    let real = std::fs::canonicalize(folder)?;
    let mut blobs: Vec<Blob> = Vec::new();
    let mut refs: Vec<Ref> = Vec::new();
    let mut names: Vec<String> = Vec::new();
    let mut files: Vec<std::fs::Metadata> = Vec::new();
    for e in &all {
        let ft = e.stat.file_type();
        if ft.is_file() {
            files.push(e.stat.clone());
            if let Some(name) = child(&e.rel, "blobs") {
                blobs.push(Blob {
                    name: name.to_string(),
                    stat: e.stat.clone(),
                });
            }
            if let Some(name) = below(&e.rel, "refs") {
                refs.push(Ref {
                    name: name.to_string(),
                    commit: commit_in(folder, &e.rel)?,
                    stat: e.stat.clone(),
                });
            }
        } else if ft.is_dir() {
            if let Some(name) = child(&e.rel, "snapshots") {
                names.push(name.to_string());
            }
        }
    }
    names.sort();
    refs.sort_by(|l, r| l.name.cmp(&r.name));
    let mut snapshots = Vec::with_capacity(names.len());
    for name in &names {
        snapshots.push(snapshot(folder, &real, name, &all, &blobs)?);
    }
    let fingerprint = fingerprint(folder, &mut all, &refs)?;
    Ok(Repo {
        snapshots,
        blobs,
        refs,
        files,
        fingerprint,
    })
}

/// The removal of the whole folder (`only` none), or of snapshot `only` with
/// the blobs no other snapshot reaches.
///
/// Upstream: `rm_plan.zig:93  pub fn plan`.
pub fn plan(r: &Repo, only: Option<usize>) -> Plan {
    let mut gone: Vec<Gone> = Vec::new();
    let mut outside: Vec<String> = Vec::new();
    for (i, s) in r.snapshots.iter().enumerate() {
        if only.is_none() || only == Some(i) {
            gone.push(Gone {
                name: s.name.clone(),
                refs: r.refs_of(&s.name),
            });
            outside.extend(s.outside.iter().cloned());
        }
    }
    let Some(i) = only else {
        let blobs = r.blobs.iter().map(|b| b.name.clone()).collect();
        let refs = r.refs.iter().map(|r| r.name.clone()).collect();
        return Plan {
            whole: true,
            snapshots: gone,
            blobs,
            refs,
            outside,
            bytes: freed(&r.files),
            kept_snapshots: 0,
            kept_blobs: 0,
        };
    };
    let s = &r.snapshots[i];
    let mut kept: BTreeSet<&str> = BTreeSet::new();
    for (j, other) in r.snapshots.iter().enumerate() {
        if j != i {
            for b in &other.blobs {
                kept.insert(b);
            }
        }
    }
    let mut files: Vec<std::fs::Metadata> = s.files.clone();
    let mut blobs: Vec<String> = Vec::new();
    let mut kept_blobs: usize = 0;
    for name in &s.blobs {
        if kept.contains(name.as_str()) {
            kept_blobs += 1;
            continue;
        }
        blobs.push(name.clone());
        for b in &r.blobs {
            if &b.name == name {
                files.push(b.stat.clone());
            }
        }
    }
    let mut refs: Vec<String> = Vec::new();
    for rf in &r.refs {
        if rf
            .commit
            .as_deref()
            .is_some_and(|c| c.eq_ignore_ascii_case(&s.name))
        {
            refs.push(rf.name.clone());
            files.push(rf.stat.clone());
        }
    }
    Plan {
        whole: false,
        snapshots: gone,
        blobs,
        refs,
        outside,
        bytes: freed(&files),
        kept_snapshots: r.snapshots.len() - 1,
        kept_blobs,
    }
}

/// Every entry below `dir`, each before its contents; only real folders are
/// entered, never a link to one.
///
/// Upstream: `rm_plan.zig:140  fn walk`.
fn walk(dir: &Path, prefix: &str, out: &mut Vec<Entry>) -> std::io::Result<()> {
    for e in std::fs::read_dir(dir)? {
        let e = e?;
        let name = e.file_name().to_string_lossy().into_owned();
        let stat = match std::fs::symlink_metadata(e.path()) {
            Ok(st) => st,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue, // gone since it was listed
            Err(err) => return Err(err),
        };
        let rel = if prefix.is_empty() {
            name.clone()
        } else {
            format!("{prefix}/{name}")
        };
        let is_dir = stat.file_type().is_dir();
        out.push(Entry {
            rel: rel.clone(),
            stat,
        });
        if is_dir {
            walk(&e.path(), &rel, out)?;
        }
    }
    Ok(())
}

/// One snapshot's blobs, reached by its links into blobs/ or its hard links to
/// them, its files and its links out.
///
/// Upstream: `rm_plan.zig:157  fn snapshot`.
fn snapshot(
    folder: &Path,
    real: &Path,
    name: &str,
    all: &[Entry],
    blobs: &[Blob],
) -> std::io::Result<Snapshot> {
    let prefix = format!("snapshots/{name}/");
    let mut reached: BTreeSet<String> = BTreeSet::new();
    let mut files: Vec<std::fs::Metadata> = Vec::new();
    let mut outside: Vec<String> = Vec::new();
    for e in all {
        if !e.rel.starts_with(&prefix) {
            continue;
        }
        let ft = e.stat.file_type();
        if ft.is_file() {
            files.push(e.stat.clone());
            for b in blobs {
                if same_inode(&b.stat, &e.stat) {
                    reached.insert(b.name.clone());
                }
            }
        } else if ft.is_symlink() {
            match reach(real, &folder.join(&e.rel))? {
                Reach::Blob(target) => {
                    for b in blobs {
                        if b.name == target {
                            reached.insert(b.name.clone());
                        }
                    }
                }
                Reach::Outside => outside.push(e.rel.clone()),
                Reach::None => {}
            }
        }
    }
    outside.sort();
    Ok(Snapshot {
        name: name.to_string(),
        blobs: reached.into_iter().collect(),
        files,
        outside,
    })
}

/// Whether two entries are the same file, by inode.
fn same_inode(a: &std::fs::Metadata, b: &std::fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;
    a.ino() == b.ino()
}

/// Where a link lands with every link on the way followed: a file in blobs/,
/// outside the folder, or neither.
///
/// Upstream: `rm_plan.zig:184  const Reach`.
enum Reach {
    Blob(String),
    Outside,
    None,
}

/// Classify one link.
///
/// Upstream: `rm_plan.zig:186  fn reach`.
fn reach(real: &Path, link: &Path) -> std::io::Result<Reach> {
    let target = match std::fs::canonicalize(link) {
        Ok(t) => t,
        Err(_) => return Ok(Reach::None), // dangling or unreadable: it reaches nothing to count
    };
    let Some(rest) = inside(real, &target) else {
        return Ok(Reach::Outside);
    };
    let Some(name) = inside(Path::new("blobs"), rest) else {
        return Ok(Reach::None);
    };
    if name.components().count() == 1 {
        Ok(Reach::Blob(name.to_string_lossy().into_owned()))
    } else {
        Ok(Reach::None)
    }
}

/// `path`'s part below `root` when `path` lies strictly inside it.
///
/// Upstream: `rm_plan.zig:197  fn inside`.
fn inside<'a>(root: &Path, path: &'a Path) -> Option<&'a Path> {
    let rest = path.strip_prefix(root).ok()?;
    if rest.as_os_str().is_empty() {
        None
    } else {
        Some(rest)
    }
}

/// The name of `rel` when it is an entry directly in the folder `top`.
///
/// Upstream: `rm_plan.zig:203  fn child`.
fn child<'a>(rel: &'a str, top: &str) -> Option<&'a str> {
    let name = below(rel, top)?;
    if name.contains('/') { None } else { Some(name) }
}

/// `rel`'s path below the folder `top`.
///
/// Upstream: `rm_plan.zig:209  fn below`.
fn below<'a>(rel: &'a str, top: &str) -> Option<&'a str> {
    let rest = rel.strip_prefix(top)?.strip_prefix('/')?;
    if rest.is_empty() { None } else { Some(rest) }
}

/// The commit a ref file names, or none when it holds anything but one
/// 40-hex sha.
///
/// Upstream: `rm_plan.zig:215  fn commitIn`.
fn commit_in(folder: &Path, rel: &str) -> std::io::Result<Option<String>> {
    let text = match std::fs::read(folder.join(rel)) {
        Ok(t) => t,
        Err(_) => return Ok(None),
    };
    if text.len() > 256 {
        return Ok(None);
    }
    let text = String::from_utf8_lossy(&text);
    let sha = text.trim_matches(|c: char| c == ' ' || c == '\r' || c == '\n');
    Ok(if hub::hex_sha(sha) {
        Some(sha.to_string())
    } else {
        None
    })
}

/// Bytes freed when the names in `gone` are deleted: once per file, and only
/// when no name outside them keeps it.
///
/// Upstream: `rm_plan.zig:225  fn freed`.
fn freed(gone: &[std::fs::Metadata]) -> u64 {
    use std::os::unix::fs::MetadataExt;
    struct Names {
        count: u64,
        links: u64,
        size: u64,
    }
    let mut files: HashMap<u64, Names> = HashMap::new();
    for st in gone {
        let e = files.entry(st.ino()).or_insert(Names {
            count: 0,
            links: st.nlink(),
            size: st.len(),
        });
        e.count += 1;
    }
    files
        .values()
        .filter(|f| f.count >= f.links)
        .map(|f| f.size)
        .sum()
}

/// Canonical metadata plus ref/link contents detect changes while the user
/// considers the displayed plan.
///
/// Upstream: `rm_plan.zig:250  fn fingerprint`.
fn fingerprint(folder: &Path, entries: &mut [Entry], refs: &[Ref]) -> std::io::Result<[u8; 32]> {
    use sha2::{Digest, Sha256};
    use std::os::unix::fs::MetadataExt;
    entries.sort_by(|l, r| l.rel.cmp(&r.rel));
    let mut h = Sha256::new();
    let root = std::fs::symlink_metadata(folder)?;
    h.update(root.ino().to_ne_bytes());
    for e in entries.iter() {
        h.update(e.rel.as_bytes());
        h.update([0]);
        h.update(kind_tag(&e.stat).as_bytes());
        h.update(e.stat.ino().to_ne_bytes());
        h.update(e.stat.nlink().to_ne_bytes());
        h.update(e.stat.len().to_ne_bytes());
        h.update(e.stat.mtime().to_ne_bytes());
        h.update(e.stat.mtime_nsec().to_ne_bytes());
        h.update(e.stat.ctime().to_ne_bytes());
        h.update(e.stat.ctime_nsec().to_ne_bytes());
        if e.stat.file_type().is_symlink() {
            let target = std::fs::read_link(folder.join(&e.rel))?;
            h.update(target.to_string_lossy().as_bytes());
        }
    }
    for r in refs {
        h.update(r.name.as_bytes());
        h.update([0]);
        h.update(r.commit.as_deref().unwrap_or("").as_bytes());
        h.update([0]);
    }
    Ok(h.finalize().into())
}

/// A file kind's tag, as upstream hashes `@tagName`.
fn kind_tag(st: &std::fs::Metadata) -> &'static str {
    let ft = st.file_type();
    if ft.is_file() {
        "file"
    } else if ft.is_dir() {
        "directory"
    } else if ft.is_symlink() {
        "sym_link"
    } else {
        "other"
    }
}
