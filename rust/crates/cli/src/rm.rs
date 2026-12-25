//! The `rm` command: a checkpoint `pull` cached, or one of its snapshots, out
//! of the Hugging Face cache.
//!
//! Port of `zig/src/cli/rm.zig` (212 lines).

use crate::hub;
use crate::rm_plan as cache;
use crate::rm_remove as remove;
use std::collections::HashMap;
use std::io::Write;
use std::path::Path;
use tensorfold_core::checkpoint_names::revision_ok;
use tensorfold_core::folder_lock as locks;

pub type EnvMap = HashMap<String, String>;

/// The repo id with an optional @revision, and the two flags.
///
/// Upstream: `rm.zig:9  pub const Args`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Args {
    pub spec: String,
    pub yes: bool,
    pub dry_run: bool,
}

/// Where the question is asked: an answer line reader.
///
/// Upstream: `rm.zig:12  pub const Ask`.
pub trait Input {
    /// One line without its newline; empty on end of input.
    fn line(&mut self) -> String;
}

/// Production stdin input.
pub struct StdinInput;

impl Input for StdinInput {
    fn line(&mut self) -> String {
        let mut s = String::new();
        let _ = std::io::stdin().read_line(&mut s);
        s.trim_end_matches('\n').trim_end_matches('\r').to_string()
    }
}

pub struct Ask<'a> {
    pub interactive: bool,
    pub input: &'a mut dyn Input,
}

/// `REPO[@REVISION]` with `--yes` and `--dry-run` in any order; None for
/// anything else.
///
/// Upstream: `rm.zig:18  pub fn parseArgs`.
#[must_use]
pub fn parse_args(args: &[&str]) -> Option<Args> {
    let mut parsed = Args {
        spec: String::new(),
        yes: false,
        dry_run: false,
    };
    for &arg in args {
        if arg == "--yes" {
            parsed.yes = true;
        } else if arg == "--dry-run" {
            parsed.dry_run = true;
        } else if arg.is_empty() || arg.starts_with('-') || !parsed.spec.is_empty() {
            return None;
        } else {
            parsed.spec = arg.to_string();
        }
    }
    if parsed.spec.is_empty() {
        None
    } else {
        Some(parsed)
    }
}

fn cache_dir(env: Option<&EnvMap>, override_dir: Option<&str>) -> String {
    if let Some(o) = override_dir {
        return o.to_string();
    }
    let env_value = |name: &str| env.and_then(|m| m.get(name)).map(String::as_str);
    if let Some(c) = env_value("HF_HUB_CACHE") {
        return c.to_string();
    }
    if let Some(h) = env_value("HF_HOME") {
        return format!("{h}/hub");
    }
    let home = env_value("HOME")
        .or_else(|| env_value("USERPROFILE"))
        .unwrap_or("");
    format!("{home}/.cache/huggingface/hub")
}

/// Lists what `args.spec` takes from the cache, asks unless --yes or
/// --dry-run, then removes it; returns the exit code.
///
/// Upstream: `rm.zig:36  pub fn run`.
///
/// # Errors
/// Output writes and unexpected filesystem errors.
pub fn run(
    out: &mut dyn Write,
    err_out: &mut dyn Write,
    env: Option<&EnvMap>,
    override_dir: Option<&str>,
    args: &Args,
    ask: &mut Ask<'_>,
) -> std::io::Result<u8> {
    let at = args.spec.find('@');
    let repo = at.map_or(args.spec.as_str(), |i| &args.spec[..i]);
    if let Some(why) = refusal(repo) {
        writeln!(
            err_out,
            "tensorfold rm: {} is {why}; rm takes a cached repo id (owner/name), and tensorfold models lists what is cached",
            args.spec
        )?;
        return Ok(2);
    }
    let revision = at.map(|i| &args.spec[i + 1..]);
    if let Some(r) = revision {
        if !revision_ok(r) {
            writeln!(
                err_out,
                "tensorfold rm: {} names no revision: after @ comes a ref such as main, or a 40-hex commit",
                args.spec
            )?;
            return Ok(2);
        }
    }
    let root = cache_dir(env, override_dir);
    let Some(name) = hub::repo_dir_name(repo) else {
        writeln!(
            err_out,
            "tensorfold rm: {} is not a Hugging Face repo id (owner/name), and tensorfold models lists what is cached",
            args.spec
        )?;
        return Ok(2);
    };
    let folder = Path::new(&root).join(&name);
    let kind = match std::fs::symlink_metadata(&folder) {
        Ok(st) => st.file_type(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            writeln!(
                err_out,
                "tensorfold rm: {repo} is not in the Hugging Face cache at {root}; tensorfold models lists what is cached"
            )?;
            return Ok(1);
        }
        Err(e) => return unreadable(err_out, &folder, &e),
    };
    if !kind.is_dir() {
        let what = if kind.is_symlink() {
            "a link"
        } else {
            "not a folder"
        };
        writeln!(
            err_out,
            "tensorfold rm: {} is {what}, and rm deletes only inside a repo's own cache folder; remove it by hand",
            folder.display()
        )?;
        return Ok(1);
    }
    let mut mutation: Option<locks::Lease> = None;
    if !args.dry_run {
        match locks::hold(Path::new(&root), true) {
            Ok(l) => mutation = Some(l),
            Err(e) => return lock_failed(err_out, &root, e),
        }
    }
    let found = match cache::scan(&folder) {
        Ok(f) => f,
        Err(e) => return unreadable(err_out, &folder, &e),
    };
    let only = if let Some(r) = revision {
        match found.find(r) {
            Some(i) => Some(i),
            None => return uncached(err_out, &args.spec, repo, &found),
        }
    } else {
        None
    };
    let p = cache::plan(&found, only);
    show(out, &args.spec, &folder, &p)?;
    if args.dry_run {
        out.write_all(b"dry run: nothing was removed\n")?;
        return Ok(0);
    }
    if !args.yes {
        if let Some(l) = mutation.take() {
            l.release();
        }
        if !ask.interactive {
            out.flush()?;
            writeln!(
                err_out,
                "tensorfold rm: stdin is not a terminal to ask on; pass --yes to remove {}",
                args.spec
            )?;
            return Ok(2);
        }
        out.flush()?;
        err_out.write_all(b"Remove? [y/N] ")?; // stderr, so a redirected stdout cannot hide the question
        err_out.flush()?;
        let answer = ask.input.line();
        let answer = answer.trim_matches(|c| c == ' ' || c == '\t' || c == '\r' || c == '\n');
        if !answer.eq_ignore_ascii_case("y") && !answer.eq_ignore_ascii_case("yes") {
            out.write_all(b"nothing was removed\n")?;
            return Ok(1);
        }
    }
    if mutation.is_none() {
        match locks::hold(Path::new(&root), true) {
            Ok(l) => mutation = Some(l),
            Err(e) => return lock_failed(err_out, &root, e),
        }
    }
    let current = match cache::scan(&folder) {
        Ok(f) => f,
        Err(e) => return unreadable(err_out, &folder, &e),
    };
    let current_only = if let Some(r) = revision {
        match current.find(r) {
            Some(i) => Some(i),
            None => return uncached(err_out, &args.spec, repo, &current),
        }
    } else {
        None
    };
    let fresh = cache::plan(&current, current_only);
    if found.fingerprint != current.fingerprint {
        writeln!(
            err_out,
            "tensorfold rm: {} changed while awaiting confirmation; nothing was removed; run rm again to review the new plan",
            args.spec
        )?;
        return Ok(1);
    }
    let mut held: Vec<locks::Lease> = Vec::new();
    for snapshot in &fresh.snapshots {
        let path = folder.join("snapshots").join(&snapshot.name);
        match locks::no_follow(&path) {
            Ok(lease) => held.push(lease),
            Err(e) => {
                writeln!(
                    err_out,
                    "tensorfold rm: snapshot {repo}/{} is held by a server or cannot be locked ({}); nothing was removed; stop its server and retry",
                    snapshot.name,
                    lock_error_name(e)
                )?;
                return Ok(1);
            }
        }
    }
    if let Some(l) = mutation.take() {
        l.release();
    }
    let folder_gone = match remove::apply(Path::new(&root), &name, &fresh) {
        Ok(gone) => gone,
        Err(e) => {
            out.flush()?;
            writeln!(
                err_out,
                "tensorfold rm: removing from {} stopped ({e}); run it again to finish once that is fixed",
                folder.display()
            )?;
            return Ok(1);
        }
    };
    writeln!(
        out,
        "removed {}: {:.2} GiB ({} bytes) freed",
        args.spec,
        gib(p.bytes),
        p.bytes
    )?;
    if !p.whole && folder_gone {
        writeln!(
            out,
            "nothing of {repo} is left, so its folder went too"
        )?;
    }
    if !p.whole && !folder_gone && p.kept_snapshots == 0 {
        writeln!(
            out,
            "{repo} has no snapshots left; tensorfold rm {repo} removes the rest of its folder"
        )?;
    }
    Ok(0)
}

fn lock_error_name(e: locks::Error) -> &'static str {
    match e {
        locks::Error::Busy => "Busy",
        locks::Error::Unlockable => "Unlockable",
    }
}

/// Why `repo` cannot be a cached repo id (a path, a parent folder, an
/// absolute path), or None when it can.
fn refusal(repo: &str) -> Option<&'static str> {
    let bytes = repo.as_bytes();
    let drive = bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':';
    if repo.starts_with('/') || repo.starts_with('\\') || drive {
        return Some("an absolute path");
    }
    if repo.split(['/', '\\']).any(|part| part == "..") {
        return Some("a path into a parent folder");
    }
    if repo.split(['/', '\\']).any(|part| part == ".") {
        return Some("a path");
    }
    if repo.contains(['\\', '~']) || repo.matches('/').count() > 1 {
        return Some("a path");
    }
    if hub::is_repo_id_like(repo) {
        None
    } else {
        Some("not a Hugging Face repo id (owner/name)")
    }
}

/// What goes: each snapshot with its refs, the links out, then the counts and
/// the bytes freed.
fn show(
    out: &mut dyn Write,
    spec: &str,
    folder: &Path,
    p: &cache::Plan,
) -> std::io::Result<()> {
    writeln!(out, "{spec} in {}:", folder.display())?;
    for s in &p.snapshots {
        write!(out, "  {}", s.name)?;
        ref_list(out, &s.refs)?;
        out.write_all(b"\n")?;
    }
    for link in &p.outside {
        writeln!(
            out,
            "  {link} points outside the folder: only the link goes"
        )?;
    }
    out.write_all(b"goes: ")?;
    counted(out, p.snapshots.len(), "snapshot")?;
    out.write_all(b", ")?;
    counted(out, p.blobs.len(), "blob")?;
    out.write_all(if p.whole { b", " } else { b" and " })?;
    counted(out, p.refs.len(), "ref")?;
    if p.whole {
        out.write_all(b" and the folder")?;
    }
    writeln!(
        out,
        ", {:.2} GiB ({} bytes) freed",
        gib(p.bytes),
        p.bytes
    )?;
    if p.whole || p.kept_snapshots == 0 {
        return Ok(());
    }
    out.write_all(b"stays: ")?;
    counted(out, p.kept_snapshots, "snapshot")?;
    if p.kept_blobs > 0 {
        out.write_all(b" and ")?;
        counted(out, p.kept_blobs, "shared blob")?;
    }
    out.write_all(b"\n")
}

/// The refusal of a revision this cache holds no snapshot of, naming the
/// snapshots it does hold.
fn uncached(
    err_out: &mut dyn Write,
    spec: &str,
    repo: &str,
    found: &cache::Repo,
) -> std::io::Result<u8> {
    if found.snapshots.is_empty() {
        writeln!(
            err_out,
            "tensorfold rm: {spec} is not cached, and {repo} has no snapshots; tensorfold rm {repo} removes its folder"
        )?;
        return Ok(1);
    }
    write!(
        err_out,
        "tensorfold rm: {spec} is not cached; the snapshots of {repo} are"
    )?;
    for (i, s) in found.snapshots.iter().enumerate() {
        write!(err_out, "{} {}", if i == 0 { "" } else { "," }, s.name)?;
        ref_list(err_out, &found.refs_of(&s.name))?;
    }
    err_out.write_all(b"\n")?;
    Ok(1)
}

fn lock_failed(err_out: &mut dyn Write, root: &str, e: locks::Error) -> std::io::Result<u8> {
    writeln!(
        err_out,
        "tensorfold rm: cache {root} is busy or cannot be locked ({}); nothing was removed; retry after other pulls or removals finish",
        lock_error_name(e)
    )?;
    Ok(1)
}

fn unreadable(
    err_out: &mut dyn Write,
    folder: &Path,
    e: &dyn std::fmt::Display,
) -> std::io::Result<u8> {
    writeln!(err_out, "tensorfold rm: cannot read {} ({e})", folder.display())?;
    Ok(1)
}

fn ref_list(out: &mut dyn Write, refs: &[String]) -> std::io::Result<()> {
    for (i, r) in refs.iter().enumerate() {
        write!(out, "{}{r}", if i == 0 { " (" } else { ", " })?;
    }
    if !refs.is_empty() {
        out.write_all(b")")?;
    }
    Ok(())
}

fn counted(out: &mut dyn Write, n: usize, word: &str) -> std::io::Result<()> {
    write!(out, "{n} {word}{}", if n == 1 { "" } else { "s" })
}

fn gib(bytes: u64) -> f64 {
    bytes as f64 / hub::GIB as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    const REV_A: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const REV_B: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    const SHARED: &str = "1111111111111111111111111111111111111111111111111111111111111111";
    const ONLY_A: &str = "2222222222222222222222222222222222222222222222222222222222222222";
    const ONLY_B: &str = "3333333333333333333333333333333333333333333333333333333333333333";
    const REV_NEW: &str = "cccccccccccccccccccccccccccccccccccccccc";

    fn shared_body() -> Vec<u8> {
        vec![b's'; 100]
    }
    fn a_body() -> Vec<u8> {
        vec![b'a'; 1000]
    }
    fn b_body() -> Vec<u8> {
        vec![b'b'; 2000]
    }
    fn kept_body() -> Vec<u8> {
        vec![b'k'; 300]
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Layout {
        Links,
        HardLinks,
    }

    struct Run {
        code: u8,
        out: String,
        err: String,
    }

    static NEXT: AtomicU64 = AtomicU64::new(0);

    struct Cache {
        tmp: PathBuf,
        hub: PathBuf,
        folder: PathBuf,
    }

    impl Cache {
        fn init(layout: Layout) -> Cache {
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let tmp = std::env::temp_dir()
                .join(format!("tf-rm-{}-{n}", std::process::id()));
            let _ = std::fs::remove_dir_all(&tmp);
            let hub = tmp.join("hub");
            let folder = hub.join("models--Org--Name");
            let mut c = Cache { tmp, hub, folder };
            c.write(&format!("blobs/{SHARED}"), &shared_body());
            c.write(&format!("blobs/{ONLY_A}"), &a_body());
            c.write(
                &format!("snapshots/{REV_A}/.tensorfold-original/model.safetensors"),
                &kept_body(),
            );
            c.write(&format!(".no_exist/{REV_A}/generation_config.json"), b"");
            match layout {
                Layout::Links => {
                    c.write(&format!("blobs/{ONLY_B}"), &b_body());
                    c.link(
                        &format!("snapshots/{REV_A}/config.json"),
                        &["..", "..", "blobs", SHARED],
                    );
                    c.link(
                        &format!("snapshots/{REV_A}/model.safetensors"),
                        &["..", "..", "blobs", ONLY_A],
                    );
                    c.link(
                        &format!("snapshots/{REV_B}/config.json"),
                        &["..", "..", "blobs", SHARED],
                    );
                    c.link(
                        &format!("snapshots/{REV_B}/deep/model.safetensors"),
                        &["..", "..", "..", "blobs", ONLY_B],
                    );
                }
                Layout::HardLinks => {
                    c.hard_link(
                        &format!("blobs/{SHARED}"),
                        &format!("snapshots/{REV_A}/config.json"),
                    );
                    c.hard_link(
                        &format!("blobs/{ONLY_A}"),
                        &format!("snapshots/{REV_A}/model.safetensors"),
                    );
                    c.hard_link(
                        &format!("blobs/{SHARED}"),
                        &format!("snapshots/{REV_B}/config.json"),
                    );
                    c.write(&format!("snapshots/{REV_B}/deep/model.safetensors"), &b_body());
                }
            }
            for (name, rev) in [("main", REV_A), ("v1", REV_A), ("pr/1", REV_A), ("dev", REV_B)] {
                c.write(&format!("refs/{name}"), rev.as_bytes());
            }
            std::fs::create_dir_all(
                c.tmp
                    .join("hub/models--Org--Other/snapshots")
                    .join(REV_A),
            )
            .unwrap();
            std::fs::write(
                c.tmp
                    .join("hub/models--Org--Other/snapshots")
                    .join(REV_A)
                    .join("config.json"),
                "{}",
            )
            .unwrap();
            c
        }

        fn path(&self, rel: &str) -> PathBuf {
            self.folder.join(rel)
        }

        fn write(&mut self, rel: &str, data: &[u8]) {
            let at = self.path(rel);
            std::fs::create_dir_all(at.parent().unwrap()).unwrap();
            std::fs::write(at, data).unwrap();
        }

        fn link(&self, rel: &str, target: &[&str]) {
            let at = self.path(rel);
            std::fs::create_dir_all(at.parent().unwrap()).unwrap();
            std::os::unix::fs::symlink(target.join("/"), at).unwrap();
        }

        fn hard_link(&self, from: &str, rel: &str) {
            let at = self.path(rel);
            std::fs::create_dir_all(at.parent().unwrap()).unwrap();
            std::fs::hard_link(self.path(from), at).unwrap();
        }

        fn has(&self, rel: &str) -> bool {
            if rel.is_empty() {
                std::fs::symlink_metadata(&self.folder).is_ok()
            } else {
                std::fs::symlink_metadata(self.path(rel)).is_ok()
            }
        }

        fn read(&self, rel: &str) -> Vec<u8> {
            std::fs::read(self.tmp.join(rel)).unwrap()
        }

        fn other_stays(&self) {
            assert_eq!(
                self.read(&format!("hub/models--Org--Other/snapshots/{REV_A}/config.json")),
                b"{}"
            );
        }

        fn listing(&self) -> String {
            fn walk(base: &Path, dir: &Path, out: &mut Vec<String>) {
                let Ok(entries) = std::fs::read_dir(dir) else { return };
                for entry in entries.flatten() {
                    let path = entry.path();
                    let rel = path
                        .strip_prefix(base)
                        .unwrap()
                        .to_string_lossy()
                        .replace('\\', "/");
                    if rel == "hub/.tensorfold-lock" {
                        continue;
                    }
                    let st = std::fs::symlink_metadata(&path).unwrap();
                    let kind = if st.file_type().is_dir() {
                        "directory"
                    } else if st.file_type().is_symlink() {
                        "sym_link"
                    } else {
                        "file"
                    };
                    out.push(format!("{rel} {kind} {}", st.len()));
                    if st.file_type().is_dir() {
                        walk(base, &path, out);
                    }
                }
            }
            let mut lines = Vec::new();
            walk(&self.tmp, &self.tmp, &mut lines);
            lines.sort();
            lines.join("\n")
        }

        fn run_with(&self, args: &[&str], answer: Option<&str>) -> Run {
            struct FixedInput(Option<String>);
            impl Input for FixedInput {
                fn line(&mut self) -> String {
                    self.0.take().unwrap_or_default()
                }
            }
            let parsed = parse_args(args).expect("bad arguments in test");
            let mut out = Vec::new();
            let mut err = Vec::new();
            let mut input = FixedInput(answer.map(str::to_string));
            let mut ask = Ask {
                interactive: answer.is_some(),
                input: &mut input,
            };
            let hub = self.hub.to_string_lossy().into_owned();
            let code = run(&mut out, &mut err, None, Some(&hub), &parsed, &mut ask).unwrap();
            Run {
                code,
                out: String::from_utf8(out).unwrap(),
                err: String::from_utf8(err).unwrap(),
            }
        }
    }

    impl Drop for Cache {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.tmp);
        }
    }

    fn expect_has(text: &str, needle: &str) {
        assert!(text.contains(needle), "missing {needle:?} in:\n{text}");
    }

    /// Upstream: `rm.zig:209  test "rm takes one repo id and its two flags in any order, and nothing else"`.
    #[test]
    fn rm_takes_one_repo_id_and_its_two_flags_in_any_order_and_nothing_else() {
        let both = parse_args(&["--dry-run", "Org/Name@main", "--yes"]).unwrap();
        assert_eq!(both.spec, "Org/Name@main");
        assert!(both.yes && both.dry_run);
        let plain = parse_args(&["Org/Name"]).unwrap();
        assert!(!plain.yes && !plain.dry_run);
        for args in [
            &[][..],
            &["--yes"][..],
            &["Org/A", "Org/B"][..],
            &["Org/Name", "--force"][..],
            &["Org/Name", "-y"][..],
            &[""][..],
        ] {
            assert!(parse_args(args).is_none(), "{args:?}");
        }
    }

    /// Upstream: `rm_test.zig:168  test "rm REPO removes every snapshot, blob and ref with the folder, and frees a blob two snapshots share once"`.
    #[test]
    fn rm_repo_removes_every_snapshot_blob_and_ref_with_the_folder_and_frees_a_blob_two_snapshots_share_once() {
        for layout in [Layout::Links, Layout::HardLinks] {
            let c = Cache::init(layout);
            let r = c.run_with(&["Org/Name", "--yes"], None);
            assert_eq!(r.code, 0, "{} {}", r.out, r.err);
            expect_has(
                &r.out,
                &format!("  {REV_A} (main, pr/1, v1)\n  {REV_B} (dev)\n"),
            );
            expect_has(&r.out, "goes: 2 snapshots, ");
            expect_has(
                &r.out,
                ", 4 refs and the folder, 0.00 GiB (3560 bytes) freed\n",
            );
            expect_has(&r.out, "removed Org/Name: 0.00 GiB (3560 bytes) freed\n");
            assert!(!c.has(""));
            c.other_stays();
        }
    }

    /// Upstream: `rm_test.zig:185  test "rm REPO@COMMIT removes one snapshot and only the blobs no other snapshot links to"`.
    #[test]
    fn rm_repo_commit_removes_one_snapshot_and_only_the_blobs_no_other_snapshot_links_to() {
        for layout in [Layout::Links, Layout::HardLinks] {
            let c = Cache::init(layout);
            let r = c.run_with(&[&format!("Org/Name@{REV_A}"), "--yes"], None);
            assert_eq!(r.code, 0, "{} {}", r.out, r.err);
            expect_has(
                &r.out,
                "goes: 1 snapshot, 1 blob and 3 refs, 0.00 GiB (1420 bytes) freed\nstays: 1 snapshot and 1 shared blob\n",
            );
            for gone in [
                format!("snapshots/{REV_A}"),
                format!("blobs/{ONLY_A}"),
                ".no_exist".to_string(),
            ] {
                assert!(!c.has(&gone), "{gone}");
            }
            assert!(c.has(&format!("blobs/{SHARED}")));
            assert_eq!(
                c.read(&format!("hub/models--Org--Name/snapshots/{REV_B}/config.json")),
                shared_body()
            );
            assert_eq!(
                c.read(&format!(
                    "hub/models--Org--Name/snapshots/{REV_B}/deep/model.safetensors"
                )),
                b_body()
            );
            c.other_stays();
        }
    }

    /// Upstream: `rm_test.zig:202  test "rm REPO@REF removes the refs naming its snapshot, and the folder once nothing is left"`.
    #[test]
    fn rm_repo_ref_removes_the_refs_naming_its_snapshot_and_the_folder_once_nothing_is_left() {
        for layout in [Layout::Links, Layout::HardLinks] {
            let c = Cache::init(layout);
            let first = c.run_with(&["Org/Name@main", "--yes"], None);
            assert_eq!(first.code, 0, "{} {}", first.out, first.err);
            for gone in [
                "refs/main".to_string(),
                "refs/v1".to_string(),
                "refs/pr/1".to_string(),
                "refs/pr".to_string(),
                format!("snapshots/{REV_A}"),
            ] {
                assert!(!c.has(&gone), "{gone}");
            }
            assert!(c.has("refs/dev") && c.has(&format!("snapshots/{REV_B}")));
            let last = c.run_with(&["Org/Name@dev", "--yes"], None);
            assert_eq!(last.code, 0, "{} {}", last.out, last.err);
            expect_has(&last.out, " and 1 ref, 0.00 GiB (2140 bytes) freed\n");
            expect_has(
                &last.out,
                "nothing of Org/Name is left, so its folder went too\n",
            );
            assert!(!c.has(""));
            c.other_stays();
        }
    }

    /// Upstream: `rm_test.zig:221  test "rm --dry-run lists what would go and leaves every file as it was"`.
    #[test]
    fn rm_dry_run_lists_what_would_go_and_leaves_every_file_as_it_was() {
        for layout in [Layout::Links, Layout::HardLinks] {
            let c = Cache::init(layout);
            let before = c.listing();
            for (spec, bytes) in [
                ("Org/Name".to_string(), "(3560 bytes)"),
                (format!("Org/Name@{REV_A}"), "(1420 bytes)"),
            ] {
                let r = c.run_with(&[&spec, "--dry-run"], None);
                assert_eq!(r.code, 0, "{} {}", r.out, r.err);
                expect_has(&r.out, bytes);
                expect_has(&r.out, "dry run: nothing was removed\n");
                assert_eq!(before, c.listing());
            }
        }
    }

    /// Upstream: `rm_test.zig:238  test "rm refuses a path, a parent folder, an absolute path and a repo the cache does not hold, by name"`.
    #[test]
    fn rm_refuses_a_path_a_parent_folder_an_absolute_path_and_a_repo_the_cache_does_not_hold_by_name() {
        let c = Cache::init(Layout::HardLinks);
        let before = c.listing();
        for spec in [
            "./Org/Name",
            "../Org/Name",
            "Org/..",
            "..",
            "/models/Org/Name",
            "C:\\models\\Name",
            "Org\\Name",
            "Org/Name/x",
            "~/Org/Name",
            "plain",
        ] {
            let r = c.run_with(&[spec, "--yes"], None);
            assert_eq!(r.code, 2, "{spec}: {}", r.err);
            expect_has(&r.err, &format!("tensorfold rm: {spec} is "));
            expect_has(
                &r.err,
                "; rm takes a cached repo id (owner/name), and tensorfold models lists what is cached\n",
            );
        }
        let missing = c.run_with(&["Org/Missing", "--yes"], None);
        assert_eq!(missing.code, 1);
        expect_has(
            &missing.err,
            "tensorfold rm: Org/Missing is not in the Hugging Face cache at ",
        );
        expect_has(&missing.err, "; tensorfold models lists what is cached\n");
        let unknown = c.run_with(&["Org/Name@v9", "--yes"], None);
        assert_eq!(unknown.code, 1);
        expect_has(
            &unknown.err,
            &format!(
                "Org/Name@v9 is not cached; the snapshots of Org/Name are {REV_A} (main, pr/1, v1), {REV_B} (dev)\n"
            ),
        );
        let bad = c.run_with(&["Org/Name@../main", "--yes"], None);
        assert_eq!(bad.code, 2);
        expect_has(&bad.err, "Org/Name@../main names no revision");
        assert_eq!(before, c.listing());
    }

    /// Upstream: `rm_test.zig:264  test "rm asks on a terminal, and without one refuses by name unless --yes"`.
    #[test]
    fn rm_asks_on_a_terminal_and_without_one_refuses_by_name_unless_yes() {
        let c = Cache::init(Layout::HardLinks);
        let before = c.listing();
        let piped = c.run_with(&["Org/Name"], None);
        assert_eq!(piped.code, 2);
        expect_has(
            &piped.err,
            "tensorfold rm: stdin is not a terminal to ask on; pass --yes to remove Org/Name\n",
        );
        for answer in ["n\n", "", "maybe\n"] {
            let declined = c.run_with(&["Org/Name"], Some(answer));
            assert_eq!(declined.code, 1);
            assert_eq!(declined.err, "Remove? [y/N] ");
            expect_has(
                &declined.out,
                "goes: 2 snapshots, 2 blobs, 4 refs and the folder, 0.00 GiB (3560 bytes) freed\nnothing was removed\n",
            );
        }
        assert_eq!(before, c.listing());
        let one = c.run_with(&[&format!("Org/Name@{REV_A}")], Some("y\n"));
        assert_eq!(one.code, 0, "{} {}", one.out, one.err);
        assert!(
            !c.has(&format!("snapshots/{REV_A}")) && c.has(&format!("snapshots/{REV_B}"))
        );
        let rest = c.run_with(&["Org/Name"], Some("YES\r\n"));
        assert_eq!(rest.code, 0, "{} {}", rest.out, rest.err);
        assert!(!c.has(""));
    }

    /// Upstream: `rm_test.zig:288  test "security: rm never follows a link out of the repo folder"`.
    #[test]
    fn security_rm_never_follows_a_link_out_of_the_repo_folder() {
        let c = Cache::init(Layout::Links);
        std::fs::create_dir_all(c.tmp.join("outside/inner")).unwrap();
        std::fs::write(c.tmp.join("outside/keep.bin"), "keep me").unwrap();
        std::fs::write(c.tmp.join("outside/inner/x.bin"), "and me").unwrap();
        let outside = std::fs::canonicalize(c.tmp.join("outside")).unwrap();
        let outside_s = outside.to_string_lossy().into_owned();
        c.link(
            &format!("snapshots/{REV_A}/escape.bin"),
            &["..", "..", "..", "..", "outside", "keep.bin"],
        );
        std::os::unix::fs::symlink(&outside, c.path(&format!("snapshots/{REV_A}/escape"))).unwrap();
        c.link(
            &format!("snapshots/{REV_B}/far.bin"),
            &[&outside_s, "inner", "x.bin"],
        );
        let one = c.run_with(&[&format!("Org/Name@{REV_A}"), "--yes"], None);
        assert_eq!(one.code, 0, "{} {}", one.out, one.err);
        expect_has(
            &one.out,
            &format!(
                "  snapshots/{REV_A}/escape points outside the folder: only the link goes\n"
            ),
        );
        expect_has(
            &one.out,
            &format!(
                "  snapshots/{REV_A}/escape.bin points outside the folder: only the link goes\n"
            ),
        );
        expect_has(&one.out, "(1420 bytes) freed");
        let all = c.run_with(&["Org/Name", "--yes"], None);
        assert_eq!(all.code, 0, "{} {}", all.out, all.err);
        expect_has(
            &all.out,
            &format!(
                "  snapshots/{REV_B}/far.bin points outside the folder: only the link goes\n"
            ),
        );
        expect_has(&all.out, "(2140 bytes) freed");
        assert!(!c.has(""));
        assert_eq!(c.read("outside/keep.bin"), b"keep me");
        assert_eq!(c.read("outside/inner/x.bin"), b"and me");
    }

    /// Upstream: `rm_test.zig:314  test "security: a repo folder that is itself a link is refused, and what it points to stays"`.
    #[test]
    fn security_a_repo_folder_that_is_itself_a_link_is_refused_and_what_it_points_to_stays() {
        let c = Cache::init(Layout::HardLinks);
        let kept = format!("elsewhere/models--Org--Linked/snapshots/{REV_A}/config.json");
        std::fs::create_dir_all(c.tmp.join("elsewhere/models--Org--Linked/snapshots").join(REV_A))
            .unwrap();
        std::fs::write(c.tmp.join(&kept), "{}").unwrap();
        let target = std::fs::canonicalize(c.tmp.join("elsewhere/models--Org--Linked")).unwrap();
        std::os::unix::fs::symlink(&target, c.hub.join("models--Org--Linked")).unwrap();
        let r = c.run_with(&["Org/Linked", "--yes"], None);
        assert_eq!(r.code, 1);
        expect_has(
            &r.err,
            "models--Org--Linked is a link, and rm deletes only inside a repo's own cache folder; remove it by hand\n",
        );
        assert_eq!(c.read(&kept), b"{}");
    }

    struct PublishInput {
        folder: PathBuf,
        done: bool,
    }

    impl Input for PublishInput {
        fn line(&mut self) -> String {
            if self.done {
                return String::new();
            }
            self.done = true;
            let dir = self.folder.join("snapshots").join(REV_NEW);
            std::fs::create_dir_all(&dir).unwrap();
            std::os::unix::fs::symlink(
                format!("../../blobs/{ONLY_A}"),
                dir.join("model.safetensors"),
            )
            .unwrap();
            let refs = self.folder.join("refs");
            std::fs::create_dir_all(&refs).unwrap();
            std::fs::write(refs.join("new"), REV_NEW).unwrap();
            "y".to_string()
        }
    }

    /// Upstream: `rm_test.zig:361  test "rm refuses a changed plan after a pull links a new snapshot during confirmation"`.
    #[test]
    fn rm_refuses_a_changed_plan_after_a_pull_links_a_new_snapshot_during_confirmation() {
        let c = Cache::init(Layout::Links);
        let parsed = parse_args(&[&format!("Org/Name@{REV_A}")]).unwrap();
        let mut out = Vec::new();
        let mut err = Vec::new();
        let mut input = PublishInput {
            folder: c.folder.clone(),
            done: false,
        };
        let mut ask = Ask {
            interactive: true,
            input: &mut input,
        };
        let hub = c.hub.to_string_lossy().into_owned();
        let code = run(&mut out, &mut err, None, Some(&hub), &parsed, &mut ask).unwrap();
        assert!(input.done);
        assert_eq!(code, 1);
        assert!(String::from_utf8_lossy(&err).contains("changed"));
        assert!(c.has(&format!("snapshots/{REV_A}")));
        assert_eq!(
            c.read(&format!(
                "hub/models--Org--Name/snapshots/{REV_NEW}/model.safetensors"
            )),
            a_body()
        );
        let retry = c.run_with(&[&format!("Org/Name@{REV_A}"), "--yes"], None);
        assert_eq!(retry.code, 0, "{} {}", retry.out, retry.err);
        assert!(c.has(&format!("blobs/{ONLY_A}")));
        assert_eq!(
            c.read(&format!(
                "hub/models--Org--Name/snapshots/{REV_NEW}/model.safetensors"
            )),
            a_body()
        );
    }

    /// Upstream: `rm_test.zig:382  test "rm refuses a snapshot held by a server lease before removing refs or files"`.
    ///
    /// A shared folder lease stands in for the server's open snapshot (the
    /// same `flock` the upstream test takes).
    #[test]
    fn rm_refuses_a_snapshot_held_by_a_server_lease_before_removing_refs_or_files() {
        let c = Cache::init(Layout::HardLinks);
        let lease = locks::hold(&c.path(&format!("snapshots/{REV_A}")), false).unwrap();
        let before = c.listing();
        for spec in ["Org/Name@main", "Org/Name"] {
            let got = c.run_with(&[spec, "--yes"], None);
            assert_eq!(got.code, 1);
            assert!(got.err.contains(REV_A), "{}", got.err);
            assert!(got.err.contains("held"), "{}", got.err);
            assert_eq!(before, c.listing());
        }
        drop(lease);
    }

    /// Upstream: `rm_test.zig:403  test "rm refuses a cache held by a pull without removing data"`.
    #[test]
    fn rm_refuses_a_cache_held_by_a_pull_without_removing_data() {
        let c = Cache::init(Layout::HardLinks);
        let held = locks::hold(&c.hub, true).unwrap();
        let before = c.listing();
        let refused = c.run_with(&["Org/Name", "--yes"], None);
        assert_eq!(refused.code, 1);
        assert!(refused.err.contains("Busy"), "{}", refused.err);
        assert_eq!(before, c.listing());
        drop(held);
        assert_eq!(c.run_with(&["Org/Name", "--yes"], None).code, 0);
    }

    /// Upstream: `rm_test.zig:420  test "rm keeps a served snapshot and its blobs when removing another snapshot"`.
    #[test]
    fn rm_keeps_a_served_snapshot_and_its_blobs_when_removing_another_snapshot() {
        let c = Cache::init(Layout::HardLinks);
        let lease = locks::hold(&c.path(&format!("snapshots/{REV_B}")), false).unwrap();
        let got = c.run_with(&[&format!("Org/Name@{REV_A}"), "--yes"], None);
        assert_eq!(got.code, 0, "{} {}", got.out, got.err);
        assert!(c.has(&format!("blobs/{SHARED}")));
        assert_eq!(
            c.read(&format!("hub/models--Org--Name/snapshots/{REV_B}/config.json")),
            shared_body()
        );
        drop(lease);
    }
}
