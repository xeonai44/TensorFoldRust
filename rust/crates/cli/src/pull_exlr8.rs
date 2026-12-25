//! `pull REPO --exlr8 PROFILE --node R/N --dir DIR`: one node's share of an
//! EXLR8 release, every byte checked.
//!
//! Port of `zig/src/cli/pull_exlr8.zig` (212 lines), the planning half of
//! `pull_exlr8_plan.zig`, and its flag surface. The network transport uses
//! ureq; whole files and expert runs verify every hash before landing.

use crate::pull_auth::{Auth, EnvMap};
use crate::pull_runs::{self, Check, Run, Target as RunTarget};
use crate::pull_exlr8_plan as plan;
use plan::Plan;
use sha1::Digest as _;
use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::Path;
use tensorfold_core::exlr8_node::{Node, Record};

/// Upstream: `pull_exlr8.zig:13  pub const Options`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Options {
    pub profile: String,
    pub node: Node,
    pub dir: String,
}

/// Upstream: `pull_exlr8.zig:186  error{BadFlags, BadExlr8Node}`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadFlags,
    BadExlr8Node,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadFlags => "BadFlags",
            Error::BadExlr8Node => "BadExlr8Node",
        })
    }
}

impl std::error::Error for Error {}

/// A profile names a manifest file: letters, digits, '-' and '_' only.
///
/// Upstream: `pull_exlr8_plan.zig:22  pub fn profileOk`.
#[must_use]
pub fn profile_ok(p: &str) -> bool {
    plan::profile_ok(p)
}

/// One file in the hub's tree; upstream `pull_file.zig  Entry` as the exlr8
/// puller reads it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub path: String,
    pub size: u64,
    pub sha256: Option<[u8; 32]>,
    pub git_sha1: Option<[u8; 20]>,
}

/// `--exlr8 PROFILE --node R/N --dir DIR` after the repo; None when none of
/// them is there.
///
/// Upstream: `pull_exlr8.zig:187  pub fn parseFlags`.
///
/// # Errors
/// `BadFlags` for an odd pair, unknown flag, or missing/malformed profile or
/// directory; `BadExlr8Node` for a node split the release cannot use.
pub fn parse_flags(args: &[&str]) -> Result<Option<Options>, Error> {
    let mut profile = String::new();
    let mut node = Node::default();
    let mut dir = String::new();
    let mut any = false;
    let mut i = 0usize;
    while i < args.len() {
        if i + 1 >= args.len() {
            return Err(Error::BadFlags);
        }
        let v = args[i + 1];
        any = true;
        match args[i] {
            "--exlr8" => profile = v.to_string(),
            "--node" => node = Node::parse(v.as_bytes()).map_err(|_| Error::BadExlr8Node)?,
            "--dir" => dir = v.to_string(),
            _ => return Err(Error::BadFlags),
        }
        i += 2;
    }
    if !any {
        return Ok(None);
    }
    if profile.is_empty() || dir.is_empty() || !profile_ok(&profile) {
        return Err(Error::BadFlags);
    }
    Ok(Some(Options { profile, node, dir }))
}

/// Whole-file pieces (the index and dense files): fewer, larger requests than the expert runs.
const WHOLE_PIECE: u64 = 16 << 20;

fn agent() -> ureq::Agent {
    ureq::AgentBuilder::new().redirects(0).build()
}

fn request(
    method: &str,
    url: &str,
    auth: &Auth,
    headers: &[(&str, &str)],
) -> Result<ureq::Response, String> {
    let mut req = agent().request(method, url);
    if let Some(h) = auth.header(url) {
        req = req.set("Authorization", h);
    }
    req = req.set("Accept-Encoding", "identity");
    for (k, v) in headers {
        req = req.set(k, v);
    }
    match req.call() {
        Ok(r) => Ok(r),
        Err(ureq::Error::Status(_, r)) => Ok(r),
        Err(e) => Err(e.to_string()),
    }
}

fn resolve_link(auth: &Auth, url: &str) -> Result<String, String> {
    pull_runs::resolve(auth, url).map_err(|e| e.to_string())
}

fn resolve_revision(auth: &Auth, repo: &str, revision: &str) -> Result<String, String> {
    let url = format!(
        "{}/api/models/{}/revision/{}",
        auth.endpoint.trim_end_matches('/'),
        repo,
        revision
    );
    let response = request("GET", &url, auth, &[])?;
    let status = response.status();
    if status == 401 || status == 403 {
        return Err("HubDenied".into());
    }
    if status != 200 {
        return Err(format!("HubStatus {status}"));
    }
    let mut body = String::new();
    response
        .into_reader()
        .take(4 << 20)
        .read_to_string(&mut body)
        .map_err(|e| e.to_string())?;
    let value: serde_json::Value =
        serde_json::from_str(&body).map_err(|_| "ReplyNotJson".to_string())?;
    let sha = value.get("sha").and_then(serde_json::Value::as_str).unwrap_or("");
    if !crate::hub::hex_sha(sha) {
        return Err("NotARevision".into());
    }
    Ok(sha.to_string())
}

fn hex_bytes<const N: usize>(text: &str) -> Option<[u8; N]> {
    if text.len() != N * 2 {
        return None;
    }
    let mut out = [0u8; N];
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(&text[i * 2..i * 2 + 2], 16).ok()?;
    }
    Some(out)
}

fn list_tree(auth: &Auth, repo: &str, sha: &str) -> Result<Vec<Entry>, String> {
    let url = format!(
        "{}/api/models/{}/tree/{}?recursive=true",
        auth.endpoint.trim_end_matches('/'),
        repo,
        sha
    );
    let response = request("GET", &url, auth, &[])?;
    let status = response.status();
    if status == 401 || status == 403 {
        return Err("HubDenied".into());
    }
    if status != 200 {
        return Err(format!("HubStatus {status}"));
    }
    let mut body = Vec::new();
    response
        .into_reader()
        .take(64 << 20)
        .read_to_end(&mut body)
        .map_err(|e| e.to_string())?;
    let value: serde_json::Value =
        serde_json::from_slice(&body).map_err(|_| "TreeNotJson".to_string())?;
    let list = value.as_array().ok_or("TreeNotList")?;
    let mut out = Vec::with_capacity(list.len());
    for file in list {
        let Some(path) = file.get("path").and_then(serde_json::Value::as_str) else {
            continue;
        };
        let size = file.get("size").and_then(serde_json::Value::as_u64).unwrap_or(0);
        let lfs = file.get("lfs");
        let sha256 = lfs
            .and_then(|l| l.get("oid"))
            .and_then(serde_json::Value::as_str)
            .and_then(hex_bytes::<32>);
        let git_sha1 = if sha256.is_some() {
            None
        } else {
            file.get("oid")
                .and_then(serde_json::Value::as_str)
                .and_then(hex_bytes::<20>)
        };
        out.push(Entry {
            path: path.to_string(),
            size,
            sha256,
            git_sha1,
        });
    }
    if out.is_empty() {
        return Err("EmptyTree".into());
    }
    Ok(out)
}

fn gib(n: u64) -> f64 {
    n as f64 / (1u64 << 30) as f64
}

fn snapshot_path_ok(path: &str) -> bool {
    if path.is_empty() || path.starts_with('/') || path.contains('\\') || path.contains(':') {
        return false;
    }
    path.split('/').all(|part| {
        if part.is_empty() || part == "." || part == ".." || part.starts_with('.') {
            return false;
        }
        if part.ends_with(['.', ' ']) {
            return false;
        }
        !part.chars().any(|c| c < '\u{20}' || c == '\u{7f}')
    })
}

/// `pull REPO --exlr8 PROFILE --node R/N --dir DIR`: one node's share of an
/// EXLR8 release, every byte checked.
///
/// Upstream: `pull_exlr8.zig:20  pub fn run`.
///
/// # Errors
/// The writers' I/O error.
pub fn run(
    out: &mut dyn Write,
    err_out: &mut dyn Write,
    env: Option<&EnvMap>,
    spec: &str,
    o: Options,
) -> Result<u8, std::io::Error> {
    let (repo, revision) = match spec.find('@') {
        Some(i) => (&spec[..i], &spec[i + 1..]),
        None => (spec, "main"),
    };
    let Some(auth) = Auth::init(env, err_out)? else {
        return Ok(1);
    };
    if let Err(e) = crate::pull_route::configure(env) {
        crate::pull_route::refusal(err_out, e)?;
        return Ok(2);
    }
    let sha = match resolve_revision(&auth, repo, revision) {
        Ok(sha) => sha,
        Err(e) if e == "HubDenied" => return auth.refuse(err_out, repo),
        Err(e) => {
            writeln!(err_out, "{repo}@{revision}: the hub did not name a commit: {e}")?;
            return Ok(1);
        }
    };
    let entries = match list_tree(&auth, repo, &sha) {
        Ok(e) => e,
        Err(e) if e == "HubDenied" => return auth.refuse(err_out, repo),
        Err(e) => {
            writeln!(err_out, "{repo}@{revision}: the hub's file tree is unreachable ({e})")?;
            return Ok(1);
        }
    };
    let manifest_rel = format!("manifests/exlr8-manifest-{}.json", o.profile);
    let mut whole: Vec<Entry> = Vec::new();
    let mut widths: HashMap<String, u64> = HashMap::new();
    let mut has_manifest = false;
    for e in &entries {
        if e.path == manifest_rel {
            has_manifest = true;
        }
        if plan::is_width_file(&e.path) {
            widths.insert(e.path.clone(), e.size);
            continue;
        }
        if e.path.starts_with("index-slices/") || e.path.starts_with("assets/") {
            continue;
        }
        whole.push(e.clone());
    }
    if !has_manifest {
        writeln!(
            err_out,
            "{repo}@{sha}: no {manifest_rel}; a node pull needs an EXLR8 release and one of its profiles"
        )?;
        return Ok(1);
    }
    writeln!(
        out,
        "[tensorfold] EXLR8 {repo}, profile {}, node {}/{} (halves {}-{} of every expert) into {}",
        o.profile,
        o.node.rank,
        o.node.ranks,
        o.node.first(),
        o.node.end() - 1,
        o.dir
    )?;
    out.flush()?;
    let files = match fetch_whole(out, err_out, &auth, repo, &sha, &o.dir, &whole) {
        Ok(n) => n,
        Err(e) if e == "HubDenied" => return auth.refuse(err_out, repo),
        Err(e) => {
            writeln!(err_out, "  a whole file failed ({e}); pull again to resume")?;
            return Ok(1);
        }
    };
    let set_id = match plan::check_published(Path::new(&o.dir), &entries, &manifest_rel) {
        Ok(id) => id,
        Err(e) => {
            writeln!(
                err_out,
                "  the release's hashes do not hold together ({e}); refusing"
            )?;
            return Ok(1);
        }
    };
    writeln!(
        out,
        "  {files} whole files equal their sha256; set_id {set_id}"
    )?;
    out.flush()?;
    let p = match Plan::build(Path::new(&o.dir), &manifest_rel, o.node, &widths) {
        Ok(p) => p,
        Err(e) => {
            writeln!(err_out, "  planning the expert halves failed ({e})")?;
            return Ok(1);
        }
    };
    let endpoint = auth.endpoint.trim_end_matches('/');
    let targets: Vec<RunTarget> = p
        .targets
        .iter()
        .map(|pt| RunTarget {
            url: format!("{endpoint}/{repo}/resolve/{sha}/{}", pt.rel),
            path: Path::new(&o.dir).join(&pt.rel).to_string_lossy().into_owned(),
            size: pt.size,
        })
        .collect();
    let todo: Vec<Run> = if auth.bearer.is_some() {
        p.runs.clone()
    } else {
        match p.missing(&targets) {
            Ok(r) => r,
            Err(e) => {
                writeln!(err_out, "  scanning the expert halves failed ({e})")?;
                return Ok(1);
            }
        }
    };
    writeln!(
        out,
        "  {} width files, {} halves ({:.2} GiB); {} of {} runs to fetch",
        targets.len(),
        p.units.len(),
        gib(p.expert_bytes),
        todo.len(),
        p.runs.len()
    )?;
    out.flush()?;
    let check = p.check();
    let chk = Check { run: &check };
    if let Err(e) = pull_runs::fetch(&targets, &todo, &chk, &auth, Some(out)) {
        if e == pull_runs::Error::HubDenied {
            return auth.refuse(err_out, repo);
        }
        writeln!(
            err_out,
            "  the expert halves failed ({e}); pull again to fetch only what is missing"
        )?;
        return Ok(1);
    }
    let left = match p.missing(&targets) {
        Ok(l) => l,
        Err(e) => {
            writeln!(err_out, "  scanning the expert halves failed ({e})")?;
            return Ok(1);
        }
    };
    if !left.is_empty() {
        writeln!(
            err_out,
            "  {} runs still fail their checks on disk; refusing",
            left.len()
        )?;
        return Ok(1);
    }
    let record = Record {
        repo: repo.to_string(),
        revision: sha.clone(),
        set_id,
        profile: o.profile.clone(),
        node: o.node,
        expert_bytes: p.expert_bytes,
        whole_files: files,
    };
    if let Err(e) = record.write(Path::new(&o.dir)) {
        writeln!(err_out, "  writing the node record failed ({e})")?;
        return Ok(1);
    }
    writeln!(
        out,
        "stored node {}/{} of {repo}@{sha} ({}): every half equals its xxhash64, {:.2} GiB of experts",
        o.node.rank,
        o.node.ranks,
        o.profile,
        gib(p.expert_bytes)
    )?;
    Ok(0)
}

/// Every file the node needs whole, each equal to the hub's sha256 (LFS) or
/// git blob sha1; returns how many.
///
/// Upstream: `pull_exlr8.zig:110  pub fn fetchWhole`.
///
/// # Errors
/// A bad path, a hash or size mismatch, or a hub refusal.
pub fn fetch_whole(
    out: &mut dyn Write,
    err_out: &mut dyn Write,
    auth: &Auth,
    repo: &str,
    sha: &str,
    dir: &str,
    whole: &[Entry],
) -> Result<u32, String> {
    for e in whole {
        if !snapshot_path_ok(&e.path) {
            return Err("SnapshotPath".into());
        }
    }
    let dir = Path::new(dir);
    let tmp = dir.join(".pull");
    std::fs::create_dir_all(&tmp).map_err(|e| e.to_string())?;
    let endpoint = auth.endpoint.trim_end_matches('/');
    let mut big_count = 0usize;
    for e in whole {
        let final_path = dir.join(&e.path);
        if let Some(parent) = final_path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        if present(&final_path, e, auth) {
            continue;
        }
        let url = format!("{endpoint}/{repo}/resolve/{sha}/{}", e.path);
        if e.sha256.is_some() {
            let link = resolve_link(auth, &url)?;
            let part = format!("{}.part", final_path.display());
            let fetched = (|| -> Result<(), String> {
                let mut file = std::fs::File::create(&part).map_err(|e| e.to_string())?;
                let mut off = 0u64;
                let mut buf = vec![0u8; WHOLE_PIECE as usize];
                while off < e.size {
                    let len = ((e.size - off) as usize).min(buf.len());
                    pull_runs::get(auth, &link, off, &mut buf[..len])
                        .map_err(|x| x.to_string())?;
                    file.write_all(&buf[..len]).map_err(|x| x.to_string())?;
                    off += len as u64;
                }
                Ok(())
            })();
            if let Err(e) = fetched {
                let _ = std::fs::remove_file(&part);
                return Err(e);
            }
            let mut hasher = sha2::Sha256::new();
            hash_file(Path::new(&part), &mut |chunk| hasher.update(chunk))
                .map_err(|e| e.to_string())?;
            let got: [u8; 32] = hasher.finalize().into();
            if Some(got) != e.sha256 {
                let _ = std::fs::remove_file(&part);
                writeln!(err_out, "  {}: the bytes do not match the hub's sha256", e.path)
                    .map_err(|_| "Io".to_string())?;
                return Err("ShaMismatch".into());
            }
            std::fs::rename(&part, &final_path).map_err(|e| e.to_string())?;
            big_count += 1;
        } else {
            let link = resolve_link(auth, &url)?;
            let response = request("GET", &link, auth, &[])?;
            if response.status() == 401 || response.status() == 403 {
                return Err("HubDenied".into());
            }
            if response.status() != 200 {
                return Err(format!("HubStatus {}", response.status()));
            }
            let mut data = Vec::new();
            response
                .into_reader()
                .take((1u64 << 30) + 1)
                .read_to_end(&mut data)
                .map_err(|e| e.to_string())?;
            if data.len() as u64 > 1u64 << 30 {
                return Err("TooLarge".into());
            }
            let mut git = sha1::Sha1::new();
            git.update(format!("blob {}\0", data.len()).as_bytes());
            git.update(&data);
            let got: [u8; 20] = git.finalize().into();
            let Some(want) = e.git_sha1 else {
                return Err("NoGitHash".into());
            };
            if got != want {
                writeln!(err_out, "  {}: the bytes do not match the hub's sha1", e.path)
                    .map_err(|_| "Io".to_string())?;
                return Err("ShaMismatch".into());
            }
            let tmp_part = tmp.join(e.path.replace('/', "_"));
            std::fs::write(&tmp_part, &data).map_err(|e| e.to_string())?;
            std::fs::rename(&tmp_part, &final_path).map_err(|e| e.to_string())?;
        }
    }
    let _ = big_count;
    let _ = std::fs::remove_dir_all(&tmp);
    let _ = out;
    Ok(whole.len() as u32)
}

fn hash_file(path: &Path, sink: &mut dyn FnMut(&[u8])) -> std::io::Result<()> {
    let mut f = std::fs::File::open(path)?;
    let mut buf = vec![0u8; 4 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        sink(&buf[..n]);
    }
    Ok(())
}

fn present(path: &Path, e: &Entry, auth: &Auth) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    if meta.len() != e.size {
        return false;
    }
    if let Some(want) = e.sha256 {
        let mut hasher = sha2::Sha256::new();
        if hash_file(path, &mut |chunk| hasher.update(chunk)).is_err() {
            return false;
        }
        let got: [u8; 32] = hasher.finalize().into();
        if got != want {
            return false;
        }
    } else {
        let Some(want) = e.git_sha1 else {
            return false;
        };
        let mut git = sha1::Sha1::new();
        git.update(format!("blob {}\0", e.size).as_bytes());
        if hash_file(path, &mut |chunk| git.update(chunk)).is_err() {
            return false;
        }
        let got: [u8; 20] = git.finalize().into();
        if got != want {
            return false;
        }
    }
    !(auth.file_contains(path).unwrap_or(true))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `pull_exlr8.zig:203  test "node flags parse; a missing profile or directory, or a stray flag, is refused"`.
    #[test]
    fn node_flags_parse_a_missing_profile_or_directory_or_a_stray_flag_is_refused() {
        let o = parse_flags(&[
            "--exlr8",
            "home",
            "--node",
            "1/2",
            "--dir",
            "/tmp/x",
        ])
        .unwrap()
        .unwrap();
        assert_eq!(o.profile, "home");
        assert_eq!(o.node.rank, 1);
        assert!(parse_flags(&[]).unwrap().is_none());
        assert_eq!(parse_flags(&["--exlr8", "home"]), Err(Error::BadFlags));
        assert_eq!(
            parse_flags(&["--dir", "/tmp/x", "--exlr8", "../x"]),
            Err(Error::BadFlags)
        );
        assert_eq!(
            parse_flags(&["--exlr8", "home", "--dir", "/x", "--fast", "1"]),
            Err(Error::BadFlags)
        );
        assert_eq!(
            parse_flags(&["--exlr8", "home", "--dir", "/x", "--node", "2/3"]),
            Err(Error::BadExlr8Node)
        );
    }
}
