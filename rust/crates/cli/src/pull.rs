//! The `pull` command: a Hugging Face checkpoint into the same cache 0.6.6
//! uses, verified.
//!
//! Port of `zig/src/cli/pull.zig` (279 lines) + `pull_file.zig` (152) — the
//! correct single-stream download with per-file sha256 verification, placed in
//! the standard cache layout (blobs + snapshot symlinks + refs/main). The
//! 16-way piecewise ranged download (pull_parts.zig) is upstream's speed
//! optimization; the correctness contract — every file verified before it
//! becomes a blob — is the same here, noted in the map as deferred.

use crate::hub;
use crate::pull_auth::{Auth, EnvMap};
use crate::pull_meta;
use crate::pull_route;
use crate::pull_security_host::{self, CONFIG_JSON_BYTES, REVISION_JSON_BYTES, TREE_JSON_BYTES};
use sha2::{Digest, Sha256};
use std::fs;
use std::io::{Read, Write};
use std::path::Path;
use tensorfold_core::pipeline_registry as registry;

/// The error lines the route prints; the shape mirrors upstream's own error
/// paths (pull.zig:30-77).
pub struct PullError {
    pub message: String,
    pub code: u8,
}

/// Which admission rule applies to a hub tree's config.
///
/// Upstream: `pull.zig:23  pub const Admission`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Admission {
    Inference,
    Conversion,
}

/// Where files switch to shared pieces and how big a piece is.
///
/// Upstream: `pull.zig:25  pub const Sizes` (the admission field is passed
/// separately here as [`Admission`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sizes {
    pub threshold: u64,
    pub piece: u64,
}

impl Default for Sizes {
    fn default() -> Sizes {
        Sizes {
            threshold: crate::pull_parts::THRESHOLD,
            piece: crate::pull_parts::PIECE,
        }
    }
}

/// A ref publication or revocation refusal.
///
/// Upstream: `error.BadRevision` plus the directory's own I/O.
#[derive(Debug)]
pub enum RefsError {
    BadRevision,
    Io(std::io::Error),
}

impl std::fmt::Display for RefsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RefsError::BadRevision => f.write_str("BadRevision"),
            RefsError::Io(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for RefsError {}

impl From<std::io::Error> for RefsError {
    fn from(e: std::io::Error) -> Self {
        RefsError::Io(e)
    }
}

/// Downloads `repo[@revision]` into the cache and prints where it landed.
/// Upstream: `run`/`runWith` (pull.zig:22).
pub fn run(out: &mut dyn Write, spec: &str) -> u8 {
    run_with(out, None, None, spec)
}

/// Like [`run`], but reads its endpoint/cache overrides from the passed
/// environment/cache map (port-added for `tfq3`'s host seam; an explicit map
/// replaces the process environment, while `None` keeps the CLI's process
/// environment).
pub fn run_with(
    out: &mut dyn Write,
    env: Option<&EnvMap>,
    cache_override: Option<&str>,
    spec: &str,
) -> u8 {
    run_with_admission(out, env, cache_override, spec, Admission::Inference)
}

/// Like [`run_with`] with an explicit config admission rule.
/// Upstream: `pull.zig:56  pub fn runForConversion`.
#[allow(dead_code)] // public lib API; the duplicate binary module has no conversion caller yet
pub fn run_for_conversion(
    out: &mut dyn Write,
    env: Option<&EnvMap>,
    cache_override: Option<&str>,
    spec: &str,
) -> u8 {
    run_with_admission(out, env, cache_override, spec, Admission::Conversion)
}

/// [`run_with`] with the admission rule passed through to
/// [`admit_config`] (upstream `runWith(a, io, out, err, env, override, spec, sizes)`).
pub fn run_with_admission(
    out: &mut dyn Write,
    env: Option<&EnvMap>,
    cache_override: Option<&str>,
    spec: &str,
    admission: Admission,
) -> u8 {
    run_with_sizes_admission(out, env, cache_override, spec, admission, Sizes::default())
}

/// Like [`run_with`] with explicit piece thresholds.
///
/// Upstream: `pull.zig:81  pub fn runWith` taking `Sizes`.
#[allow(dead_code)] // public lib API exercised by integration walks; the binary uses `run_with`
pub fn run_with_sizes(
    out: &mut dyn Write,
    env: Option<&EnvMap>,
    cache_override: Option<&str>,
    spec: &str,
    sizes: Sizes,
) -> u8 {
    run_with_sizes_admission(out, env, cache_override, spec, Admission::Inference, sizes)
}

fn run_with_sizes_admission(
    out: &mut dyn Write,
    env: Option<&EnvMap>,
    cache_override: Option<&str>,
    spec: &str,
    admission: Admission,
    sizes: Sizes,
) -> u8 {
    // Pull's route settings are process-global (upstream `pull_route.settings`);
    // serialize live pulls in this process so two pulls cannot read each
    // other's proxy/stall configuration.
    static RUN_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _serial = RUN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    match try_run(out, env, cache_override, spec, admission, sizes) {
        Ok(code) => code,
        Err(e) => {
            let _ = writeln!(out, "{}", e.message);
            e.code
        }
    }
}

fn err(message: String) -> PullError {
    PullError { message, code: 1 }
}

/// An explicit environment map replaces the process environment; `None`
/// reads the pull/auth/route process variables.
fn effective_env(env: Option<&EnvMap>) -> Option<std::borrow::Cow<'_, EnvMap>> {
    match env {
        Some(m) => Some(std::borrow::Cow::Borrowed(m)),
        None => {
            let mut merged = crate::pull_auth::process_env();
            for (k, v) in pull_route::process_env() {
                merged.insert(k, v);
            }
            Some(std::borrow::Cow::Owned(merged))
        }
    }
}

fn try_run(
    out: &mut dyn Write,
    env: Option<&EnvMap>,
    cache_override: Option<&str>,
    spec: &str,
    admission: Admission,
    sizes: Sizes,
) -> Result<u8, PullError> {
    let (repo, revision) = match spec.find('@') {
        Some(i) => (&spec[..i], &spec[i + 1..]),
        None => (spec, "main"),
    };
    if !hub::is_repo_id_like(repo) {
        return Err(PullError {
            message: format!("{} is not a Hugging Face repo id (owner/name)", spec),
            code: 2,
        });
    }
    let env_map = effective_env(env);
    let env_ref = env_map.as_deref();
    let mut auth_err = Vec::new();
    let auth = match Auth::init(env_ref, &mut auth_err) {
        Ok(Some(auth)) => auth,
        Ok(None) => {
            return Err(err(String::from_utf8_lossy(&auth_err)
                .trim_end()
                .to_string()));
        }
        Err(e) => return Err(err(e.to_string())),
    };
    if let Err(e) = pull_route::configure(env_ref) {
        let mut message = Vec::new();
        let _ = pull_route::refusal(&mut message, e);
        return Err(PullError {
            message: format!("tensorfold pull: {}", String::from_utf8_lossy(&message)),
            code: 2,
        });
    }
    let settings = pull_route::settings();
    if !settings.skipped.is_empty() {
        let _ = writeln!(
            out,
            "tensorfold pull: {} names a socks or https:// proxy, which pull cannot use; connecting directly",
            settings.skipped
        );
    }
    let root = hub::cache_dir_with(env, cache_override);
    // The cache folder exists before the lock is taken: a pull refuses a cache
    // held by another mutation before any network request (pull.zig:80-85).
    if let Err(e) = fs::create_dir_all(&root) {
        return Err(err(format!(
            "tensorfold pull: the model cache folder {} cannot be made ({e}); move that file or set HF_HUB_CACHE to a folder",
            root.display()
        )));
    }
    let _mutation = tensorfold_core::folder_lock::hold(&root, true).map_err(|e| {
        err(format!(
            "tensorfold pull: cache {} is busy or cannot be locked ({e:?}); retry after other pulls or removals finish",
            root.display()
        ))
    })?;

    let sha = match resolve_revision(&auth, &settings, repo, revision) {
        Ok(sha) => sha,
        Err(failure) => {
            return finish_failure(out, &auth, repo, revision, MetaKind::Revision, failure);
        }
    };
    let entries = match list_tree(&auth, &settings, repo, &sha) {
        Ok(entries) => entries,
        Err(failure) => {
            return finish_failure(out, &auth, repo, &sha, MetaKind::Tree, failure);
        }
    };
    for entry in &entries {
        if !snapshot_path_ok(&entry.path) {
            return Err(err(format!(
                "{}: hub tree path {} is not a portable snapshot path; refusing",
                repo, entry.path
            )));
        }
    }

    // The family check runs on model_index.json for a Diffusers pipeline, else
    // config.json, before any weight moves (pull.zig:126).
    let index = entries.iter().find(|e| e.path == "model_index.json");
    let config = entries.iter().find(|e| e.path == "config.json");
    if index.is_some() {
        let index_bytes = match fetch_bytes(&auth, &settings, repo, &sha, "model_index.json") {
            Ok(bytes) => bytes,
            Err(failure) => {
                return finish_failure(out, &auth, repo, revision, MetaKind::Config, failure);
            }
        };
        let paths: Vec<&str> = entries.iter().map(|e| e.path.as_str()).collect();
        let mut refused = Vec::new();
        if !admit_pipeline_index_with_auth(out, &mut refused, &auth, repo, &index_bytes, &paths) {
            let message = String::from_utf8_lossy(&refused).trim_end().to_string();
            return Err(err(message));
        }
    } else {
        let Some(_config) = config else {
            return Err(err(format!(
                "{}: the hub tree has no config.json; refusing",
                repo
            )));
        };
        let config_bytes = match fetch_bytes(&auth, &settings, repo, &sha, "config.json") {
            Ok(bytes) => bytes,
            Err(failure) => {
                return finish_failure(out, &auth, repo, revision, MetaKind::Config, failure);
            }
        };
        let mut refused = Vec::new();
        if !admit_config_with_auth(out, &mut refused, &auth, repo, &config_bytes, admission) {
            let message = String::from_utf8_lossy(&refused).trim_end().to_string();
            return Err(err(message));
        }
    }

    let repo_dir = root.join(hub::repo_dir_name(repo).ok_or_else(|| {
        err(format!(
            "{} is not a Hugging Face repo id (owner/name)",
            repo
        ))
    })?);
    let blobs_dir = repo_dir.join("blobs");
    let snapshot_dir = repo_dir.join("snapshots").join(&sha);
    let refs_dir = repo_dir.join("refs");
    // A failed same-revision repair must not create directories or leave its
    // old completion marker behind (upstream pull.zig:158).
    revoke_refs(&refs_dir, revision, &sha).map_err(refs_error)?;
    fs::create_dir_all(&blobs_dir)
        .map_err(|e| err(format!("cannot create {}: {}", blobs_dir.display(), e)))?;
    fs::create_dir_all(&snapshot_dir)
        .map_err(|e| err(format!("cannot create {}: {}", snapshot_dir.display(), e)))?;
    fs::create_dir_all(&refs_dir)
        .map_err(|e| err(format!("cannot create {}: {}", refs_dir.display(), e)))?;

    // The large files as pieces on one queue; each matches its sha256
    // before it becomes a blob, else it comes once more (pull.zig:100).
    let mut big: Vec<Big> = Vec::new();
    for entry in &entries {
        let blob_path = blobs_dir.join(&entry.blob);
        // A cached blob is reused only when its size and advertised digest
        // still match and its bytes do not reflect the token; a poisoned,
        // stale or reflected one is removed and fetched again
        // (pull.zig:195-205, pull_file.zig:178 cachedMatches).
        if fs::metadata(&blob_path).is_ok() {
            let clean = !auth.file_contains(&blob_path).unwrap_or(true);
            if cached_blob_ok(&blob_path, entry) && clean {
                let _ = writeln!(out, "  {}: cached", entry.path);
                link_into_snapshot(&snapshot_dir, &entry.path, &entry.blob).map_err(err)?;
                continue;
            }
            let _ = fs::remove_file(&blob_path);
        }
        let url = format!("{}/{}/resolve/{}/{}", auth.endpoint, repo, sha, entry.path);
        if entry.sha256.is_some() && entry.size >= sizes.threshold {
            // The pieces land in a staging file beside the blob
            // (pull.zig:101's ".ranges")
            let staged = format!("{}.ranges", blob_path.display());
            big.push(Big {
                url,
                entry: TreeEntry {
                    path: entry.path.clone(),
                    size: entry.size,
                    blob: entry.blob.clone(),
                    sha256: entry.sha256.clone(),
                },
                staged,
            });
            continue;
        }
        match download_retrying(&url, &blobs_dir, out, entry, &auth, &settings) {
            Ok(()) => {}
            Err(DownloadFailure::HubDenied) => {
                let code = auth.refuse(out, repo).map_err(|e| err(e.to_string()))?;
                return Ok(code);
            }
            Err(failure) => {
                return Err(err(format!(
                    "  {}: {}",
                    entry.path,
                    describe_download_failure(&failure, &settings)
                )));
            }
        }
        link_into_snapshot(&snapshot_dir, &entry.path, &entry.blob).map_err(err)?;
    }
    if !fetch_big(
        out,
        big,
        &blobs_dir,
        &snapshot_dir,
        sizes.piece,
        &auth,
        &settings,
        repo,
    )? {
        return Ok(1);
    }
    publish_refs(&refs_dir, revision, &sha).map_err(refs_error)?;
    let _ = writeln!(out, "stored {}@{} at {}", repo, sha, snapshot_dir.display());
    Ok(0)
}

/// One file in the hub's tree. Upstream: pull_file.zig's `Entry`.
struct TreeEntry {
    path: String,
    size: u64,
    blob: String,
    sha256: Option<String>,
}

/// The large files as pieces: each matches its sha256 before it becomes
/// a blob, else it comes once more; a hub that answers a range with the
/// whole file falls back to one stream a file (pull.zig:117's fetchBig).
/// One large entry: its url, its tree entry, and the staging file the
/// pieces land in (pull.zig:100's Big).
struct Big {
    url: String,
    entry: TreeEntry,
    staged: String,
}

/// The large files as pieces: each matches its sha256 before it becomes
/// a blob, else it comes once more; a hub that answers a range with the
/// whole file falls back to one stream a file (pull.zig:117's fetchBig).
enum BigFailure {
    RangeUnsupported,
    HubDenied,
    HubCredentialBody,
    Failed(String),
}

fn big_failure(error: crate::pull_parts_auth::FetchError) -> BigFailure {
    match error {
        crate::pull_parts_auth::FetchError::RangeUnsupported => BigFailure::RangeUnsupported,
        crate::pull_parts_auth::FetchError::HubDenied => BigFailure::HubDenied,
        crate::pull_parts_auth::FetchError::HubCredentialBody => BigFailure::HubCredentialBody,
        crate::pull_parts_auth::FetchError::Failed(message) => BigFailure::Failed(message),
    }
}

fn plain_big_failure(error: crate::pull_parts::FetchError) -> BigFailure {
    match error {
        crate::pull_parts::FetchError::RangeUnsupported => BigFailure::RangeUnsupported,
        crate::pull_parts::FetchError::Failed(message) => BigFailure::Failed(message),
    }
}

#[allow(clippy::too_many_arguments)] // upstream fetchBig carries the same live context
fn fetch_big(
    out: &mut dyn Write,
    big: Vec<Big>,
    blobs_dir: &std::path::Path,
    snapshot_dir: &std::path::Path,
    piece: u64,
    auth: &Auth,
    settings: &pull_route::Settings,
    repo: &str,
) -> Result<bool, PullError> {
    if big.is_empty() {
        return Ok(true);
    }
    let files: Vec<crate::pull_parts::File> = big
        .iter()
        .map(|b| crate::pull_parts::File {
            url: b.url.clone(),
            path: b.staged.clone(),
            size: b.entry.size,
        })
        .collect();
    let outcome = if auth.bearer.is_some() {
        crate::pull_parts_auth::fetch_with_settings(files, piece, auth, Some(out), settings)
            .map_err(big_failure)
    } else {
        crate::pull_parts::fetch(files, piece, Some(out)).map_err(plain_big_failure)
    };
    if let Err(problem) = outcome {
        match problem {
            // The hub sent whole files: one stream each (pull.zig:122)
            BigFailure::RangeUnsupported => {
                for b in &big {
                    let file = crate::pull_parts::File {
                        url: b.url.clone(),
                        path: b.staged.clone(),
                        size: b.entry.size,
                    };
                    crate::pull_parts::discard(&file, piece);
                    match download_retrying(&b.url, blobs_dir, out, &b.entry, auth, settings) {
                        Ok(()) => {}
                        Err(DownloadFailure::HubDenied) => {
                            let _ = auth.refuse(out, repo).map_err(|e| err(e.to_string()))?;
                            return Ok(false);
                        }
                        Err(failure) => {
                            return Err(err(format!(
                                "  {}: {}",
                                b.entry.path,
                                describe_download_failure(&failure, settings)
                            )));
                        }
                    }
                    link_into_snapshot(snapshot_dir, &b.entry.path, &b.entry.blob).map_err(err)?;
                }
                return Ok(true);
            }
            BigFailure::HubDenied => {
                let _ = auth.refuse(out, repo).map_err(|e| err(e.to_string()))?;
                return Ok(false);
            }
            BigFailure::HubCredentialBody => {
                return Err(err(
                    "  the download reflected the request token; pull again to fetch only the missing pieces"
                        .into(),
                ));
            }
            BigFailure::Failed(message) => {
                return Err(err(format!(
                    "  the download failed ({}); pull again to fetch only the missing pieces",
                    message
                )));
            }
        }
    }
    for b in &big {
        let file = crate::pull_parts::File {
            url: b.url.clone(),
            path: b.staged.clone(),
            size: b.entry.size,
        };
        // Each matches its sha256 before it becomes a blob, else it comes
        // once more (pull.zig:140-150)
        let matches = match crate::pull_parts::digest(&b.staged, b.entry.size) {
            Ok(got) => b
                .entry
                .sha256
                .as_ref()
                .and_then(|want| hex_to_bytes(want))
                .is_some_and(|want| got == want),
            Err(_) => false,
        };
        if !matches {
            crate::pull_parts::discard(&file, piece);
            let one = vec![file.clone()];
            let outcome = if auth.bearer.is_some() {
                crate::pull_parts_auth::fetch_with_settings(one, piece, auth, Some(out), settings)
                    .map_err(big_failure)
            } else {
                crate::pull_parts::fetch(one, piece, Some(out)).map_err(plain_big_failure)
            };
            match outcome {
                Ok(()) => {}
                Err(BigFailure::RangeUnsupported) => {
                    return Err(err(format!(
                        "  {}: the hub stopped answering ranges",
                        b.entry.path
                    )));
                }
                Err(BigFailure::HubDenied) => {
                    let _ = auth.refuse(out, repo).map_err(|e| err(e.to_string()))?;
                    return Ok(false);
                }
                Err(BigFailure::HubCredentialBody) => {
                    return Err(err(format!(
                        "  {}: the download reflected the request token; refusing",
                        b.entry.path
                    )));
                }
                Err(BigFailure::Failed(message)) => {
                    return Err(err(format!("  {}: {}", b.entry.path, message)));
                }
            }
            let again = match crate::pull_parts::digest(&b.staged, b.entry.size) {
                Ok(got) => b
                    .entry
                    .sha256
                    .as_ref()
                    .and_then(|want| hex_to_bytes(want))
                    .is_some_and(|want| got == want),
                Err(_) => false,
            };
            if !again {
                crate::pull_parts::discard(&file, piece);
                return Err(err(format!(
                    "  {}: the bytes do not match the hub's sha256 twice; refusing",
                    b.entry.path
                )));
            }
        }
        // The staged whole becomes the blob (pull.zig:152's rename)
        let blob_path = blobs_dir.join(&b.entry.blob);
        fs::rename(&b.staged, &blob_path).map_err(|e| err(format!("  {}: {}", b.entry.path, e)))?;
        let _ = writeln!(
            out,
            "  {}: {:.2} MiB in {} pieces",
            b.entry.path,
            b.entry.size as f64 / (1 << 20) as f64,
            crate::pull_parts::count(b.entry.size, piece)
        );
        link_into_snapshot(snapshot_dir, &b.entry.path, &b.entry.blob).map_err(err)?;
    }
    Ok(true)
}

/// The hub's hex sha256 as raw bytes (the digest's own shape).
fn hex_to_bytes(hex: &str) -> Option<[u8; 32]> {
    let mut out = [0u8; 32];
    let bytes = hex.as_bytes();
    if bytes.len() != 64 {
        return None;
    }
    for (i, slot) in out.iter_mut().enumerate() {
        let hi = (bytes[i * 2] as char).to_digit(16)?;
        let lo = (bytes[i * 2 + 1] as char).to_digit(16)?;
        *slot = (hi * 16 + lo) as u8;
    }
    Some(out)
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum DownloadFailure {
    HubDenied,
    HubCredentialBody,
    Stalled,
    ShaMismatch,
    Message(String),
}

impl DownloadFailure {
    fn is_sha_mismatch(&self) -> bool {
        matches!(self, DownloadFailure::ShaMismatch)
    }
}

fn stalled_message(settings: &pull_route::Settings) -> String {
    let mut proxy = Vec::new();
    let _ = pull_route::proxy_in_use_with(settings, &mut proxy);
    format!(
        "no bytes arrived for {} s ({}), and {} range resumes stalled too; {}; pull again to resume",
        settings.stall_s,
        pull_route::STALL_NAME,
        MAX_RESUMES,
        String::from_utf8_lossy(&proxy)
    )
}

fn describe_download_failure(failure: &DownloadFailure, settings: &pull_route::Settings) -> String {
    match failure {
        DownloadFailure::HubDenied => "HubDenied".into(),
        DownloadFailure::HubCredentialBody => {
            "the download reflected the request token; refusing".into()
        }
        DownloadFailure::Stalled => stalled_message(settings),
        DownloadFailure::ShaMismatch => "sha256 mismatch".into(),
        DownloadFailure::Message(message) => message.clone(),
    }
}

/// Whether a socket read failed because the peer went quiet past the stall
/// timeout. ureq sets the read timeout from the route's `stall_s`.
fn is_stall_io(error: &std::io::Error) -> bool {
    matches!(
        error.kind(),
        std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
    ) || matches!(
        error.raw_os_error(),
        Some(11) | Some(35) | Some(110) | Some(60) | Some(10060)
    )
}

/// The single-stream download with upstream's retry shape (pull_file.zig:26):
/// five attempts with the wait doubling, a sha mismatch restarting once, and
/// a stall timeout resuming from the persisted `.incomplete` bytes up to
/// `MAX_RESUMES` times before failing with `Stalled`.
fn download_retrying(
    url: &str,
    blobs_dir: &Path,
    out: &mut dyn Write,
    entry: &TreeEntry,
    auth: &Auth,
    settings: &pull_route::Settings,
) -> Result<(), DownloadFailure> {
    let mut wait_ms: u64 = 250;
    let mut restarted = false;
    let mut attempt = 1usize;
    let mut resumes = 0usize;
    let partial = blobs_dir.join(format!("{}.incomplete", entry.blob));
    loop {
        let stalls = pull_route::stalls();
        match download_once(url, blobs_dir, out, entry, auth, settings) {
            Ok(()) => return Ok(()),
            Err(failure) => {
                if matches!(failure, DownloadFailure::HubCredentialBody) {
                    let _ = fs::remove_file(&partial);
                    return Err(failure);
                }
                if pull_route::stalls() != stalls {
                    resumes += 1;
                    if resumes > MAX_RESUMES {
                        return Err(DownloadFailure::Stalled);
                    }
                    continue;
                }
                if attempt == ATTEMPTS
                    || matches!(failure, DownloadFailure::HubDenied)
                    || (failure.is_sha_mismatch() && restarted)
                {
                    return Err(failure);
                }
                if failure.is_sha_mismatch() {
                    restarted = true;
                    let _ = fs::remove_file(&partial);
                }
                std::thread::sleep(std::time::Duration::from_millis(wait_ms));
                wait_ms *= 2;
                attempt += 1;
            }
        }
    }
}

enum HubFetchError {
    Hub(pull_meta::Error),
    Invalid(String),
    UnsafePath,
}

#[derive(Clone, Copy)]
enum MetaKind {
    Revision,
    Tree,
    Config,
}

fn finish_failure(
    out: &mut dyn Write,
    auth: &Auth,
    repo: &str,
    revision: &str,
    kind: MetaKind,
    failure: HubFetchError,
) -> Result<u8, PullError> {
    match failure {
        HubFetchError::UnsafePath => Err(err(format!(
            "{repo}@{revision}: the hub returned an unsafe file path"
        ))),
        HubFetchError::Invalid(message) => Err(err(message)),
        HubFetchError::Hub(pull_meta::Error::HubDenied) => {
            let code = auth.refuse(out, repo).map_err(|e| err(e.to_string()))?;
            Ok(code)
        }
        HubFetchError::Hub(error) => match error {
            pull_meta::Error::HubTooLarge => Err(err(match kind {
                MetaKind::Revision => {
                    format!(
                        "{repo}@{revision}: revision metadata exceeds its decompressed byte cap"
                    )
                }
                MetaKind::Tree => {
                    format!("{repo}@{revision}: file tree exceeds its decompressed byte cap")
                }
                MetaKind::Config => {
                    format!("{repo}: config.json exceeds its decompressed byte cap")
                }
            })),
            pull_meta::Error::HubUnreachable => {
                let mut why = Vec::new();
                let _ = pull_route::explain(&mut why, &error);
                let why = String::from_utf8_lossy(&why);
                let prefix = match kind {
                    MetaKind::Revision => format!(
                        "{repo}@{revision}: the hub at the configured HF_ENDPOINT is unreachable: "
                    ),
                    MetaKind::Tree => {
                        format!("{repo}@{revision}: the hub's file tree is unreachable: ")
                    }
                    MetaKind::Config => {
                        format!(
                            "{repo}: config.json is unreachable at the configured HF_ENDPOINT: "
                        )
                    }
                };
                let suffix = if matches!(kind, MetaKind::Revision) {
                    "; check the network, HF_ENDPOINT or the proxy settings"
                } else {
                    ""
                };
                Err(err(format!("{prefix}{why}{suffix}")))
            }
            pull_meta::Error::HubCredentialRedirect => Err(err(format!(
                "{repo}@{revision}: the hub returned a redirect reflecting the request token; refusing"
            ))),
            pull_meta::Error::HubCredentialBody => Err(err(format!(
                "{repo}@{revision}: the hub response reflected the request token; refusing"
            ))),
            pull_meta::Error::HubStatus => Err(err(format!(
                "{repo}@{revision}: the hub refused the request"
            ))),
            other => Err(err(format!(
                "{repo}@{revision}: the hub response was refused ({other})"
            ))),
        },
    }
}

/// Resolve `revision` (a branch, tag or commit) to the commit sha.
/// Upstream: pull.zig's `resolveRevision`.
fn resolve_revision(
    auth: &Auth,
    settings: &pull_route::Settings,
    repo: &str,
    revision: &str,
) -> Result<String, HubFetchError> {
    if !hub::revision_ok(revision) {
        return Err(HubFetchError::Invalid(format!(
            "{}@{}: not a revision Hugging Face names (a branch, tag or 40-hex commit)",
            repo, revision
        )));
    }
    let url = format!(
        "{}/api/models/{}/revision/{}",
        auth.endpoint, repo, revision
    );
    let body = pull_meta::get_json_with_settings(auth, &url, REVISION_JSON_BYTES, settings)
        .map_err(HubFetchError::Hub)?;
    let value: serde_json::Value = serde_json::from_slice(&body)
        .map_err(|_| HubFetchError::Invalid("the hub's reply is not JSON".to_string()))?;
    value
        .get("sha")
        .and_then(serde_json::Value::as_str)
        .filter(|sha| hub::hex_sha(sha))
        .map(str::to_string)
        .ok_or_else(|| {
            HubFetchError::Invalid(format!(
                "{}@{}: not a revision Hugging Face names (a branch, tag or 40-hex commit)",
                repo, revision
            ))
        })
}

fn valid_entry_text(path: &str) -> bool {
    !path.is_empty()
        && path
            .chars()
            .all(|cp| !(cp < '\u{20}' || ('\u{7f}'..='\u{9f}').contains(&cp)))
}

/// The hub's file tree. Upstream: pull.zig's `listTree` (the paginated
/// tree API).
fn list_tree(
    auth: &Auth,
    settings: &pull_route::Settings,
    repo: &str,
    sha: &str,
) -> Result<Vec<TreeEntry>, HubFetchError> {
    // The hub's tree API: one page covers every checkpoint the port serves
    // today (the model trees are within a page); upstream paginates via the
    // Link header (pull.zig's listTree), a TODO when the tree grows past one
    // page.
    let url = format!(
        "{}/api/models/{}/tree/{}?recursive=true",
        auth.endpoint, repo, sha
    );
    let body = pull_meta::get_json_with_settings(auth, &url, TREE_JSON_BYTES, settings)
        .map_err(HubFetchError::Hub)?;
    let value: serde_json::Value = serde_json::from_slice(&body)
        .map_err(|_| HubFetchError::Invalid("the hub's tree is not JSON".to_string()))?;
    let list = value
        .as_array()
        .ok_or_else(|| HubFetchError::Invalid("the hub's tree is not a list".to_string()))?;
    let mut entries = Vec::with_capacity(list.len());
    for file in list {
        let Some(object) = file.as_object() else {
            continue;
        };
        if object.get("type").and_then(serde_json::Value::as_str) != Some("file") {
            continue;
        }
        let Some(path) = object.get("path").and_then(serde_json::Value::as_str) else {
            continue;
        };
        if auth.reflects(path) {
            return Err(HubFetchError::UnsafePath);
        }
        if !valid_entry_text(path) {
            return Err(HubFetchError::UnsafePath);
        }
        let size = object
            .get("size")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        let lfs = object.get("lfs");
        let (blob, sha256) = match lfs {
            Some(lfs) => (
                lfs.get("oid").and_then(serde_json::Value::as_str),
                lfs.get("oid").and_then(serde_json::Value::as_str),
            ),
            None => (object.get("oid").and_then(serde_json::Value::as_str), None),
        };
        let Some(blob) = blob else { continue };
        entries.push(TreeEntry {
            path: path.to_string(),
            size,
            blob: blob.to_string(),
            sha256: sha256.map(str::to_string),
        });
    }
    if entries.is_empty() {
        return Err(HubFetchError::Invalid("the hub tree is empty".into()));
    }
    Ok(entries)
}

/// Fetch one bounded metadata file (config.json or model_index.json) through
/// the authenticated, capped seam. Upstream: `fetchOne` (pull.zig:449).
fn fetch_bytes(
    auth: &Auth,
    settings: &pull_route::Settings,
    repo: &str,
    sha: &str,
    path: &str,
) -> Result<Vec<u8>, HubFetchError> {
    let url = format!("{}/{}/resolve/{}/{}", auth.endpoint, repo, sha, path);
    pull_meta::get_json_with_settings(auth, &url, CONFIG_JSON_BYTES, settings)
        .map_err(HubFetchError::Hub)
}

/// One file from the hub into ``blobs`` with HTTP range resume, size and
/// sha256 checks, the authenticated redirect rules, a guarded body and the
/// route's proxy/stall settings. Upstream: `download` (pull_file.zig:36) —
/// the LFS files resume into their `.incomplete` file (the on-disk prefix
/// feeding the same digest), a hub that ignores the range restarting from
/// zero; the small files check git's blob sha1 (``sha1("blob SIZE\0" + bytes)``).
fn download_once(
    url: &str,
    blobs_dir: &Path,
    out: &mut dyn Write,
    entry: &TreeEntry,
    auth: &Auth,
    settings: &pull_route::Settings,
) -> Result<(), DownloadFailure> {
    use std::os::unix::fs::FileExt;
    let final_path = blobs_dir.join(&entry.blob);
    let partial_path = blobs_dir.join(format!("{}.incomplete", entry.blob));
    let mut resume_from: u64 = 0;
    if entry.sha256.is_some() {
        if let Ok(meta) = fs::metadata(&partial_path) {
            resume_from = meta.len();
        }
    }
    if resume_from >= entry.size {
        resume_from = 0;
    }
    if resume_from > 0 && auth.file_contains(&partial_path).unwrap_or(true) {
        return Err(DownloadFailure::HubCredentialBody);
    }
    let range_header = format!("bytes={resume_from}-");
    let mut headers: Vec<(&str, &str)> = Vec::new();
    if resume_from > 0 {
        headers.push(("Range", range_header.as_str()));
    }
    let response =
        pull_meta::send_with_settings(auth, "GET", url, &headers, Some("identity"), settings)
            .map_err(|e| match e {
                pull_meta::Error::HubDenied => DownloadFailure::HubDenied,
                pull_meta::Error::HubCredentialBody => DownloadFailure::HubCredentialBody,
                pull_meta::Error::HubCredentialRedirect => DownloadFailure::Message(
                    "the hub redirected to a URL reflecting the request token".into(),
                ),
                other => DownloadFailure::Message(format!("the download failed ({other})")),
            })?;
    let status = response.status();
    if status != 200 && status != 206 {
        return Err(DownloadFailure::Message(format!(
            "the hub answered {status}"
        )));
    }
    let mut restart = false;
    if resume_from > 0 && status != 206 {
        // The hub ignored the range; start over (pull_file.zig:58)
        restart = true;
        resume_from = 0;
    }
    // Read access too: a resumed blob feeds its on-disk prefix into the
    // same digest (pull_file.zig:62)
    let mut file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(restart)
        .open(&partial_path)
        .map_err(|e| DownloadFailure::Message(e.to_string()))?;
    let mut body = auth.body();
    let mut hasher = Sha256::new();
    let check_git = entry.sha256.is_none();
    let mut git = sha1::Sha1::new();
    if check_git {
        git.update(format!("blob {}\0", entry.size).as_bytes());
    }
    if resume_from > 0 {
        // The prefix on disk feeds the same digest in chunks: the check
        // spans the whole file, nothing allocated whole (pull_file.zig:70)
        let mut prefix = [0u8; 64 << 10];
        let mut at: u64 = 0;
        while at < resume_from {
            let want = (prefix.len() as u64).min(resume_from - at) as usize;
            let read = file.read_at(&mut prefix[..want], at).unwrap_or(0);
            if read == 0 {
                break;
            }
            hasher.update(&prefix[..read]);
            if check_git {
                git.update(&prefix[..read]);
            }
            if auth.bearer.is_some() {
                let safe_len = {
                    let safe = body
                        .feed(&prefix[..read])
                        .map_err(|_| DownloadFailure::HubCredentialBody)?;
                    safe.len()
                };
                body.commit(safe_len);
            }
            at += read as u64;
        }
    }
    let mut reader = response.into_reader();
    let mut chunk = [0u8; 32 << 10];
    let mut offset = resume_from;
    loop {
        let n = match reader.read(&mut chunk) {
            Ok(n) => n,
            Err(e) => {
                if is_stall_io(&e) {
                    pull_route::stalled();
                    return Err(DownloadFailure::Message("the read timed out".into()));
                }
                return Err(DownloadFailure::Message(e.to_string()));
            }
        };
        if n == 0 {
            break;
        }
        // A hub body past the manifest size is refused before any byte of it is
        // written (pull_file.zig:123: `if (bytes.len > e.size - offset) return error.SizeMismatch`).
        if n as u64 > entry.size.saturating_sub(offset) {
            return Err(DownloadFailure::Message(format!(
                "size mismatch: expected {} bytes, got more than {}",
                entry.size,
                entry.size.saturating_sub(offset)
            )));
        }
        hasher.update(&chunk[..n]);
        if check_git {
            git.update(&chunk[..n]);
        }
        write_guarded(&mut file, &mut body, &chunk[..n], offset).map_err(|e| {
            if e.kind() == std::io::ErrorKind::InvalidData {
                DownloadFailure::HubCredentialBody
            } else {
                DownloadFailure::Message(e.to_string())
            }
        })?;
        offset += n as u64;
    }
    let total = offset;
    if total != entry.size {
        return Err(DownloadFailure::Message(format!(
            "size mismatch: expected {} bytes, got {}",
            entry.size, total
        )));
    }
    let digest: [u8; 32] = hasher.finalize().into();
    if let Some(want) = &entry.sha256 {
        if let Some(want) = hex_to_bytes(want) {
            if digest != want {
                return Err(DownloadFailure::ShaMismatch);
            }
        } else {
            return Err(DownloadFailure::Message(
                "the hub's sha256 is not hex".into(),
            ));
        }
    } else if let Some(want) = hex_sha1_to_bytes(&entry.blob) {
        if git.finalize()[..] != want[..] {
            return Err(DownloadFailure::ShaMismatch);
        }
    }
    let tail = {
        let tail = body
            .finish()
            .map_err(|_| DownloadFailure::HubCredentialBody)?;
        tail.to_vec()
    };
    if !tail.is_empty() {
        file.write_all_at(&tail, total - tail.len() as u64)
            .map_err(|e| DownloadFailure::Message(e.to_string()))?;
        body.commit(tail.len());
    }
    file.set_len(total)
        .map_err(|e| DownloadFailure::Message(e.to_string()))?;
    let _ = file.sync_all();
    drop(file);
    fs::rename(&partial_path, &final_path).map_err(|e| DownloadFailure::Message(e.to_string()))?;
    let _ = writeln!(
        out,
        "  {}: {:.2} MiB",
        entry.path,
        total as f64 / (1 << 20) as f64
    );
    Ok(())
}

/// Single-attempt test seam over [`download_once`] with default auth and
/// route settings. Upstream: `download` (pull_file.zig:36).
#[cfg(test)]
fn download_one(
    url: &str,
    blobs_dir: &Path,
    out: &mut dyn Write,
    entry: &TreeEntry,
) -> Result<(), String> {
    let settings = pull_route::Settings::default();
    download_once(url, blobs_dir, out, entry, &Auth::default(), &settings).map_err(|failure| {
        match failure {
            DownloadFailure::HubDenied => "HubDenied".into(),
            DownloadFailure::HubCredentialBody => "HubCredentialBody".into(),
            DownloadFailure::Stalled => "Stalled".into(),
            DownloadFailure::ShaMismatch => "sha256 mismatch".into(),
            DownloadFailure::Message(message) => message,
        }
    })
}

/// The hub's 40-hex git sha1 as raw bytes (the non-LFS check's own shape).
fn hex_sha1_to_bytes(hex: &str) -> Option<[u8; 20]> {
    let bytes = hex.as_bytes();
    if bytes.len() != 40 {
        return None;
    }
    let mut out = [0u8; 20];
    for (i, slot) in out.iter_mut().enumerate() {
        let hi = (bytes[i * 2] as char).to_digit(16)?;
        let lo = (bytes[i * 2 + 1] as char).to_digit(16)?;
        *slot = (hi * 16 + lo) as u8;
    }
    Some(out)
}

/// The retry count of `downloadRetrying` before a failure is final.
///
/// Upstream: `pull_file.zig:12 attempts`.
pub(crate) const ATTEMPTS: usize = 5;

/// Resumes after no-progress timeouts before pull gives up on a file.
///
/// Upstream: `pull_file.zig:14 max_resumes`.
#[allow(dead_code)] // host helper exercised by tests; live pull names blobs via TreeEntry
pub(crate) const MAX_RESUMES: usize = 3;

/// Why a pull-file helper refused its entry.
///
/// Upstream: `pull_file.zig:18 blobName`'s `error.SnapshotPath`.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FileError {
    SnapshotPath,
}

impl std::fmt::Display for FileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SnapshotPath")
    }
}

impl std::error::Error for FileError {}

/// Lower-case hex of a digest's bytes.
#[allow(dead_code)]
fn hex_lower(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(out, "{b:02x}");
    }
    out
}

/// The blob's cache name, as huggingface_hub names it: the LFS sha256, else
/// the git blob sha1, else the path with `/` replaced by `_`.
///
/// Upstream: `pull_file.zig:17  pub fn blobName`.
///
/// # Errors
/// [`FileError::SnapshotPath`] for a path [`snapshot_path_ok`] refuses.
#[allow(dead_code)]
pub(crate) fn blob_name(
    path: &str,
    sha256: Option<&[u8; 32]>,
    git_sha1: Option<&[u8; 20]>,
) -> Result<String, FileError> {
    if !snapshot_path_ok(path) {
        return Err(FileError::SnapshotPath);
    }
    if let Some(digest) = sha256 {
        return Ok(hex_lower(digest));
    }
    if let Some(digest) = git_sha1 {
        return Ok(hex_lower(digest));
    }
    Ok(path.replace('/', "_"))
}

/// `blobs_dir/<blobName>.incomplete`.
///
/// Upstream: `pull_file.zig:28  fn partialPath`.
///
/// # Errors
/// [`FileError::SnapshotPath`] from [`blob_name`].
#[allow(dead_code)]
pub(crate) fn partial_path(
    blobs_dir: &Path,
    path: &str,
    sha256: Option<&[u8; 32]>,
    git_sha1: Option<&[u8; 20]>,
) -> Result<std::path::PathBuf, FileError> {
    let name = blob_name(path, sha256, git_sha1)?;
    let mut os = blobs_dir.join(name).into_os_string();
    os.push(".incomplete");
    Ok(std::path::PathBuf::from(os))
}

/// The file's byte count.
///
/// Upstream: `pull_file.zig:204  pub fn fileStat`.
///
/// # Errors
/// The file's metadata error.
pub(crate) fn file_stat(path: &Path) -> std::io::Result<u64> {
    Ok(fs::metadata(path)?.len())
}

/// Whether an existing cached blob still has the digest and byte count the
/// hub advertised.
///
/// Upstream: `pull_file.zig:178  pub fn cachedMatches`.
///
/// # Errors
/// The file's I/O error.
pub(crate) fn cached_matches(
    path: &Path,
    size: u64,
    sha256: Option<&[u8; 32]>,
    git_sha1: Option<&[u8; 20]>,
) -> std::io::Result<bool> {
    if file_stat(path)? != size {
        return Ok(false);
    }
    let mut file = fs::File::open(path)?;
    let mut hash = Sha256::new();
    let mut git = sha1::Sha1::new();
    if git_sha1.is_some() {
        git.update(format!("blob {size}\0").as_bytes());
    }
    let mut buf = [0u8; 64 << 10];
    let mut at: u64 = 0;
    while at < size {
        let want = ((size - at) as usize).min(buf.len());
        let n = file.read(&mut buf[..want])?;
        if n == 0 {
            return Ok(false);
        }
        hash.update(&buf[..n]);
        if git_sha1.is_some() {
            git.update(&buf[..n]);
        }
        at += n as u64;
    }
    if let Some(want) = sha256 {
        let got: [u8; 32] = hash.finalize().into();
        return Ok(got == *want);
    }
    if let Some(want) = git_sha1 {
        let got = git.finalize();
        return Ok(got[..] == want[..]);
    }
    Ok(false)
}

/// Whether a cached blob for `entry` matches its advertised digest.
fn cached_blob_ok(path: &Path, entry: &TreeEntry) -> bool {
    if let Some(want) = entry.sha256.as_deref().and_then(hex_to_bytes) {
        return cached_matches(path, entry.size, Some(&want), None).unwrap_or(false);
    }
    if let Some(want) = hex_sha1_to_bytes(&entry.blob) {
        return cached_matches(path, entry.size, None, Some(&want)).unwrap_or(false);
    }
    false
}

/// Write only the proven-safe prefix, retaining ambiguous bytes at
/// `offset - held` until later input.
///
/// Upstream: `pull_file.zig:168  fn writeGuarded`.
///
/// # Errors
/// The file's I/O error, or [`pull_auth::HubCredentialBody`] (as
/// `InvalidData`) when the bytes complete a credential.
#[allow(dead_code)]
pub(crate) fn write_guarded(
    file: &mut fs::File,
    body: &mut crate::pull_auth::Body,
    bytes: &[u8],
    offset: u64,
) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    if body.auth.bearer.is_none() {
        return file.write_all_at(bytes, offset);
    }
    let held = body.buffered() as u64;
    let safe = body
        .feed(bytes)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?
        .to_vec();
    if safe.is_empty() {
        return Ok(());
    }
    file.write_all_at(&safe, offset.saturating_sub(held))?;
    body.commit(safe.len());
    Ok(())
}

/// A snapshot's path a hub tree names: relative, and no traversal
/// segments. Upstream: `snapshotPathOk` (pull_file.zig:210).
pub(crate) fn snapshot_path_ok(path: &str) -> bool {
    if path.is_empty() || path.starts_with('/') {
        return false;
    }
    if path.contains(['\\', ':', '\0']) {
        return false;
    }
    path.split('/').all(|c| {
        if c.is_empty() || c.ends_with('.') || c.ends_with(' ') {
            return false;
        }
        if c == "." || c == ".." {
            return false;
        }
        // TensorFold's own names in a model folder (snapshot, save marker,
        // put-back copies) never come from a hub.
        !(c.to_ascii_lowercase().starts_with(".tensorfold")
            || c.to_ascii_lowercase().ends_with(".tensorfold-rollback"))
    })
}

/// The snapshot's path points at the blob, the way huggingface_hub's
/// cache links them: a relative symlink into blobs. Upstream:
/// `linkIntoSnapshot` (pull_file.zig:224).
pub(crate) fn link_into_snapshot(
    snapshot_dir: &Path,
    path: &str,
    blob_name: &str,
) -> Result<(), String> {
    if !snapshot_path_ok(path) {
        return Err(format!("{path}: not a path the cache links"));
    }
    if !snapshot_path_ok(blob_name) || blob_name.contains('/') {
        return Err(format!("{blob_name}: not a blob name"));
    }
    let target = snapshot_dir.join(path);
    if let Some(parent) = target.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("cannot create {}: {}", parent.display(), e))?;
    }
    let _ = fs::remove_file(&target);
    let mut link_target = "../".repeat(2 + path.matches('/').count());
    link_target.push_str("blobs/");
    link_target.push_str(blob_name);
    #[cfg(unix)]
    {
        // A redirected snapshot directory (a link to another disk) still
        // reaches the verified blob: the relative target is computed from
        // the real parent to the real blob.
        if let (Some(repo_dir), Some(parent)) = (
            snapshot_dir.parent().and_then(|p| p.parent()),
            target.parent(),
        ) {
            if let (Ok(repo), Ok(real_parent)) = (
                fs::canonicalize(repo_dir),
                fs::canonicalize(parent),
            ) {
                let expected = repo.join("blobs").join(blob_name);
                if let Ok(real_blob) = fs::canonicalize(&expected) {
                    let reached = normalize_path(&real_parent.join(&link_target));
                    if reached != real_blob {
                        if let Some(rel) = relative_path(&real_parent, &real_blob) {
                            link_target = rel;
                        }
                    }
                }
            }
        }
        std::os::unix::fs::symlink(&link_target, &target)
            .map_err(|e| format!("cannot link {}: {}", target.display(), e))?;
    }
    #[cfg(not(unix))]
    {
        let repo_dir = snapshot_dir
            .parent()
            .and_then(|p| p.parent())
            .ok_or_else(|| format!("{}: no repo folder", snapshot_dir.display()))?;
        fs::hard_link(repo_dir.join("blobs").join(blob_name), &target)
            .map_err(|e| format!("cannot link {}: {}", target.display(), e))?;
    }
    Ok(())
}

/// Lexically resolves `.` and `..` without touching the filesystem.
#[cfg(unix)]
fn normalize_path(path: &Path) -> std::path::PathBuf {
    use std::path::Component;
    let mut out = std::path::PathBuf::new();
    for c in path.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// A relative target from directory `from` to `to`, both canonical.
#[cfg(unix)]
fn relative_path(from: &Path, to: &Path) -> Option<String> {
    let f: Vec<_> = from.components().collect();
    let t: Vec<_> = to.components().collect();
    let common = f.iter().zip(&t).take_while(|(a, b)| a == b).count();
    let mut parts: Vec<String> = Vec::new();
    for _ in common..f.len() {
        parts.push("..".into());
    }
    for c in &t[common..] {
        parts.push(c.as_os_str().to_string_lossy().into_owned());
    }
    Some(parts.join("/"))
}

fn refs_error(e: RefsError) -> PullError {
    err(format!("refs: {e}"))
}

/// Checks config and inference admission before any weight or snapshot
/// mutation. Upstream: `pull.zig:207  pub fn admitConfig`.
#[allow(dead_code)] // public wrapper exercised by tests; the live path carries `Auth`
pub fn admit_config(
    out: &mut dyn Write,
    err_out: &mut dyn Write,
    repo: &str,
    config_bytes: &[u8],
    admission: Admission,
) -> bool {
    admit_config_with_auth(
        out,
        err_out,
        &Auth::default(),
        repo,
        config_bytes,
        admission,
    )
}

/// [`admit_config`] with the pull's authenticated string containment.
///
/// Upstream: `admitConfig` takes `Auth` (pull.zig:207).
pub fn admit_config_with_auth(
    out: &mut dyn Write,
    err_out: &mut dyn Write,
    auth: &Auth,
    repo: &str,
    config_bytes: &[u8],
    admission: Admission,
) -> bool {
    let parsed = serde_json::from_slice::<serde_json::Value>(config_bytes)
        .ok()
        .filter(serde_json::Value::is_object);
    let valid = parsed.is_some();
    if !valid && admission == Admission::Conversion {
        let _ = writeln!(err_out, "{repo}: config.json must be a JSON object; refusing");
        return false;
    }
    let model_type = parsed
        .as_ref()
        .and_then(|v| v.get("model_type"))
        .and_then(serde_json::Value::as_str)
        .map(|m| {
            tensorfold_core::checkpoint_config::canonical_model_type(m).to_string()
        })
        .unwrap_or_else(|| "unknown".to_string());
    let drafter = parsed
        .as_ref()
        .is_some_and(|v| v.get("dflash_config").is_some());
    if admission == Admission::Conversion {
        let _ = writeln!(
            out,
            "{repo}: conversion source ({})",
            pull_security_host::safe_model_type(&model_type, auth)
        );
        return true;
    }
    if drafter {
        let _ = writeln!(
            out,
            "{repo}: DFlash2 drafter ({}), for serve --drafter",
            pull_security_host::safe_model_type(&model_type, auth)
        );
        return true;
    }
    if let Some(family) = hub::family(&model_type) {
        let _ = writeln!(
            out,
            "{repo}: {} ({})",
            pull_security_host::safe_title(family.title, auth),
            pull_security_host::safe_model_type(&model_type, auth)
        );
        true
    } else {
        let _ = writeln!(
            err_out,
            "{repo}: no registered Zig family serves model_type {}; the 0.6 line may: tensorfold@0.6",
            pull_security_host::safe_model_type(&model_type, auth)
        );
        false
    }
}

/// Withdraws both aliases before repairing their shared snapshot, reading
/// them before any mutation. Upstream: `pull.zig:243  pub fn revokeRefs`.
///
/// # Errors
/// [`RefsError::BadRevision`] for a revision or sha the cache cannot name,
/// or the refs directory's I/O.
pub fn revoke_refs(refs: &Path, revision: &str, sha: &str) -> Result<(), RefsError> {
    if !tensorfold_core::checkpoint_names::revision_ok(revision) || !hub::hex_sha(sha) {
        return Err(RefsError::BadRevision);
    }
    let mut names: Vec<&str> = vec!["main"];
    if revision != "main" {
        names.push(revision);
    }
    let mut remove: Vec<(std::path::PathBuf, bool)> = Vec::new();
    for name in names {
        let path = refs.join(name);
        match fs::read_to_string(&path) {
            Ok(text) => remove.push((path, text.trim_matches([' ', '\r', '\n']) == sha)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(RefsError::Io(e)),
        }
    }
    for (path, yes) in remove {
        if yes {
            fs::remove_file(&path)?;
        }
    }
    Ok(())
}

/// Publishes the requested revision only after every snapshot file has passed
/// the ordinary download checks. Upstream: `pull.zig:262  pub fn publishRefs`.
///
/// # Errors
/// [`RefsError::BadRevision`] for an unsafe revision or sha, or the refs
/// file's I/O.
pub fn publish_refs(refs: &Path, revision: &str, sha: &str) -> Result<(), RefsError> {
    if !tensorfold_core::checkpoint_names::revision_ok(revision) || !hub::hex_sha(sha) {
        return Err(RefsError::BadRevision);
    }
    fs::write(refs.join(revision), sha)?;
    if revision != "main" {
        fs::write(refs.join("main"), sha)?;
    }
    Ok(())
}

/// Admits a hub tree's model_index.json and every subcomponent it names before
/// any weight moves. Upstream: `admitPipelineIndex` (pull.zig:229).
#[allow(dead_code)] // public wrapper exercised by tests; the live path carries `Auth`
pub fn admit_pipeline_index<P: AsRef<str>>(
    out: &mut dyn Write,
    err_out: &mut dyn Write,
    repo: &str,
    bytes: &[u8],
    paths: &[P],
) -> bool {
    admit_pipeline_index_with_auth(out, err_out, &Auth::default(), repo, bytes, paths)
}

/// [`admit_pipeline_index`] with the pull's authenticated containment.
///
/// Upstream: `admitPipelineIndex` takes `Auth` (pull.zig:229).
pub fn admit_pipeline_index_with_auth<P: AsRef<str>>(
    out: &mut dyn Write,
    err_out: &mut dyn Write,
    auth: &Auth,
    repo: &str,
    bytes: &[u8],
    paths: &[P],
) -> bool {
    let mut problem = String::new();
    match registry::admit_remote(bytes, paths, &mut problem) {
        Ok(admitted) => {
            let _ = writeln!(
                out,
                "{}: {} ({} Diffusers pipeline, {})",
                repo,
                pull_security_host::safe_model_type(&admitted.class_name, auth),
                admitted.spec.kind.tag_name(),
                admitted.spec.backend_note
            );
            true
        }
        Err(_) => {
            let _ = writeln!(
                err_out,
                "{}: {}",
                repo,
                pull_security_host::safe_problem(&problem, auth)
            );
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader};
    use std::net::{TcpListener, TcpStream};

    /// A small HTTP server over an in-memory file: a range answered 206
    /// (or 200 when `range_ok` is false), the requests recorded — the
    /// single-stream download's live source.
    struct Server {
        thread: Option<std::thread::JoinHandle<()>>,
        port: u16,
        requests: std::sync::Arc<std::sync::Mutex<Vec<String>>>,
    }

    impl Drop for Server {
        fn drop(&mut self) {
            if let Some(thread) = self.thread.take() {
                let _ = thread.join();
            }
        }
    }

    fn server(data: Vec<u8>, range_ok: bool) -> Server {
        let served_data = std::sync::Arc::new(data.clone());
        let requests = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let port = listener.local_addr().unwrap().port();
        let seen = std::sync::Arc::clone(&requests);
        let thread = std::thread::spawn(move || {
            let mut idle_ms: u32 = 0;
            let mut served = 0;
            'serve: loop {
                match listener.accept() {
                    Ok((stream, _)) => {
                        idle_ms = 0;
                        served += 1;
                        let data = std::sync::Arc::clone(&served_data);
                        let seen = std::sync::Arc::clone(&seen);
                        std::thread::spawn(move || serve(stream, &data, &seen, range_ok));
                        if served > 32 {
                            break 'serve;
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(std::time::Duration::from_millis(10));
                        idle_ms += 10;
                        if served > 0 && idle_ms > 800 {
                            break 'serve;
                        }
                        if idle_ms > 10_000 {
                            break 'serve;
                        }
                    }
                    Err(_) => break 'serve,
                }
            }
        });
        Server {
            thread: Some(thread),
            port,
            requests,
        }
    }

    fn serve(
        mut stream: TcpStream,
        data: &[u8],
        seen: &std::sync::Mutex<Vec<String>>,
        range_ok: bool,
    ) {
        use std::io::Write as _;
        // macOS inherits the listener's non-blocking flag through accept; the
        // request may not have arrived yet, so blocking reads must be restored
        // or the server can return before it has answered.
        let _ = stream.set_nonblocking(false);
        let _ = stream.set_nodelay(true);
        let mut reader = BufReader::new(&mut stream);
        let mut request_line = String::new();
        if reader.read_line(&mut request_line).is_err() {
            return;
        }
        let mut range: Option<(u64, Option<u64>)> = None;
        loop {
            let mut header = String::new();
            match reader.read_line(&mut header) {
                Ok(0) => return,
                Ok(_) if header.trim().is_empty() => break,
                Ok(_) => {
                    if let Some(value) = header
                        .strip_prefix("Range: ")
                        .or_else(|| header.strip_prefix("range: "))
                    {
                        let value = value.trim().strip_prefix("bytes=").unwrap_or(value.trim());
                        let mut parts = value.splitn(2, '-');
                        let from: u64 = parts.next().unwrap_or("0").parse().unwrap_or(0);
                        let to = parts
                            .next()
                            .and_then(|t| t.trim().parse::<u64>().ok());
                        range = Some((from, to));
                    }
                }
                Err(_) => return,
            }
        }
        seen.lock()
            .unwrap()
            .push(range.map(|(f, _)| f.to_string()).unwrap_or_default());
        let (from, slice): (u64, &[u8]) = match range {
            Some((from, _)) if range_ok => {
                let at = from.min(data.len() as u64) as usize;
                (from, &data[at..])
            }
            _ => (0, data),
        };
        let head = if range.is_some() && range_ok {
            format!(
                "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {}-{}/{}\r\nContent-Length: {}\r\n\r\n",
                from,
                from + slice.len() as u64 - 1,
                data.len(),
                slice.len()
            )
        } else {
            format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n",
                slice.len()
            )
        };
        // Write headers and body together so a short-body client sees the
        // complete response head and the declared length in one flush.
        let mut response = Vec::with_capacity(head.len() + slice.len());
        response.extend_from_slice(head.as_bytes());
        response.extend_from_slice(slice);
        let _ = stream.write_all(&response);
    }

    fn scratch(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("tf-pull-file-{}-{tag}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// A tree entry with the LFS sha256 over `data`.
    fn lfs_entry(path: &str, blob: &str, data: &[u8]) -> TreeEntry {
        TreeEntry {
            path: path.into(),
            size: data.len() as u64,
            blob: blob.into(),
            sha256: Some(format!("{:x}", Sha256::digest(data))),
        }
    }

    /// The whole download: the file verified by sha256, renamed into
    /// blobs, no `.incomplete` left.
    #[test]
    fn the_whole_download_verifies_and_renames() {
        let data: Vec<u8> = (0..=255u8).cycle().take(100_000).collect();
        let server = server(data.clone(), true);
        let dir = scratch("whole");
        let blobs = dir.join("blobs");
        fs::create_dir_all(&blobs).unwrap();
        let entry = lfs_entry("model.safetensors", "aaaa", &data);
        let url = format!("http://127.0.0.1:{}/model", server.port);
        let mut out = Vec::new();
        download_one(&url, &blobs, &mut out, &entry).expect("the download");
        let blob = blobs.join("aaaa");
        assert_eq!(fs::read(&blob).unwrap(), data, "the blob's bytes");
        assert!(
            !blobs.join("aaaa.incomplete").exists(),
            "the staging file renamed away"
        );
        assert!(
            String::from_utf8_lossy(&out).contains("model.safetensors: 0.10 MiB"),
            "the MiB line: {}",
            String::from_utf8_lossy(&out)
        );
        let _ = fs::remove_dir_all(&dir);
    }

    /// The range resume: a `.incomplete` file's prefix feeds the same
    /// digest, one request with `Range: bytes=N-`, and the bytes after it
    /// complete the file (pull_file.zig:50-76).
    #[test]
    fn the_incomplete_prefix_resumes() {
        let data: Vec<u8> = (0..=255u8).cycle().take(100_000).collect();
        let server = server(data.clone(), true);
        let dir = scratch("resume");
        let blobs = dir.join("blobs");
        fs::create_dir_all(&blobs).unwrap();
        let entry = lfs_entry("model.safetensors", "bbbb", &data);
        // The interrupted pull left 37,000 whole bytes behind
        fs::write(blobs.join("bbbb.incomplete"), &data[..37_000]).unwrap();
        let url = format!("http://127.0.0.1:{}/model", server.port);
        let mut out = Vec::new();
        download_one(&url, &blobs, &mut out, &entry).expect("the resumed download");
        assert_eq!(
            server.requests.lock().unwrap().as_slice(),
            &["37000".to_string()],
            "one request with the range: {:?}",
            server.requests.lock().unwrap()
        );
        assert_eq!(fs::read(blobs.join("bbbb")).unwrap(), data);
        let _ = fs::remove_dir_all(&dir);
    }

    /// A hub that ignores the range: the download starts over
    /// (pull_file.zig:58's restart).
    #[test]
    fn a_rangeless_hub_restarts() {
        let data: Vec<u8> = (0..=255u8).cycle().take(100_000).collect();
        let server = server(data.clone(), false);
        let dir = scratch("restart");
        let blobs = dir.join("blobs");
        fs::create_dir_all(&blobs).unwrap();
        let entry = lfs_entry("model.safetensors", "cccc", &data);
        fs::write(blobs.join("cccc.incomplete"), &data[..40_000]).unwrap();
        let url = format!("http://127.0.0.1:{}/model", server.port);
        let mut out = Vec::new();
        download_one(&url, &blobs, &mut out, &entry).expect("the restarted download");
        assert_eq!(fs::read(blobs.join("cccc")).unwrap(), data);
        let _ = fs::remove_dir_all(&dir);
    }

    /// The small files check git's blob sha1 (pull_file.zig:84-90: sha1 of
    /// "blob SIZE\0" and the bytes).
    #[test]
    fn the_small_file_checks_the_git_blob_sha1() {
        let data = b"hello world\n".to_vec();
        let server = server(data.clone(), true);
        let dir = scratch("git");
        let blobs = dir.join("blobs");
        fs::create_dir_all(&blobs).unwrap();
        let mut git = sha1::Sha1::new();
        git.update(format!("blob {}\0", data.len()).as_bytes());
        git.update(&data);
        let blob = format!("{:x}", git.finalize());
        let entry = TreeEntry {
            path: "config.json".into(),
            size: data.len() as u64,
            blob: blob.clone(),
            sha256: None,
        };
        let url = format!("http://127.0.0.1:{}/config", server.port);
        let mut out = Vec::new();
        download_one(&url, &blobs, &mut out, &entry).expect("the git-verified download");
        assert_eq!(fs::read(blobs.join(&blob)).unwrap(), data);
        // A wrong sha refuses
        let wrong = TreeEntry {
            path: "config.json".into(),
            size: data.len() as u64,
            blob: "0".repeat(40),
            sha256: None,
        };
        let err = download_one(&url, &blobs, &mut out, &wrong).unwrap_err();
        assert_eq!(err, "sha256 mismatch");
        let _ = fs::remove_dir_all(&dir);
    }

    /// A size mismatch refuses (pull_file.zig:82).
    #[test]
    fn a_short_body_refuses() {
        let data = b"abc".to_vec();
        let server = server(data.clone(), true);
        let dir = scratch("short");
        let blobs = dir.join("blobs");
        fs::create_dir_all(&blobs).unwrap();
        let entry = TreeEntry {
            path: "x".into(),
            size: 100,
            blob: "dddd".into(),
            sha256: Some("e".repeat(64)),
        };
        let url = format!("http://127.0.0.1:{}/x", server.port);
        let mut out = Vec::new();
        let err = download_one(&url, &blobs, &mut out, &entry).unwrap_err();
        assert!(err.starts_with("size mismatch"), "{err}");
        let _ = fs::remove_dir_all(&dir);
    }

    /// Upstream's table (pull_file.zig:150): a hub tree path stays inside
    /// the snapshot — relative, without `.` or `..` segments.
    #[test]
    fn a_hub_tree_path_stays_inside_the_snapshot() {
        for p in ["config.json", "deep/nested/model.1-of-2.safetensors", "a..b/c"] {
            assert!(snapshot_path_ok(p), "{p}");
        }
        for p in ["", "/etc/passwd", "../outside", "a/../b", "./a", "a/."] {
            assert!(!snapshot_path_ok(p), "{p}");
        }
    }

    /// The snapshot link is the relative one huggingface_hub's cache uses
    /// (pull_file.zig:135): `../../blobs/NAME`, working wherever the
    /// cache moves.
    #[test]
    fn the_snapshot_link_is_relative() {
        let dir = scratch("link");
        let snapshot = dir.join("snapshots").join("abc");
        fs::create_dir_all(&snapshot).unwrap();
        link_into_snapshot(&snapshot, "model/model.safetensors", "deadbeef").expect("the link");
        let link = snapshot.join("model/model.safetensors");
        assert_eq!(
            std::fs::read_link(&link).unwrap(),
            std::path::Path::new("../../../blobs/deadbeef"),
            "the relative target"
        );
        // A traversal path refuses
        assert!(link_into_snapshot(&snapshot, "../outside", "x").is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    /// Upstream: `pull_file.zig:276  test "security: remote snapshot paths are portable and cannot escape on Windows"`.
    #[test]
    fn security_remote_snapshot_paths_are_portable_and_cannot_escape_on_windows() {
        for path in [
            "..\\outside",
            "deep\\..\\outside",
            "C:/outside",
            "C:outside",
            "\\\\host\\share\\file",
            "config.json:stream",
            "a\0b",
            "deep/.. /outside",
            "deep/../outside",
            "deep//weights",
            "deep/weights/",
        ] {
            assert!(!snapshot_path_ok(path), "{path:?}");
        }
    }

    /// Upstream: `pull_file.zig:289  test "security: a hub repository cannot plant TensorFold's own snapshot, marker or put-back files"`.
    #[test]
    fn security_a_hub_repository_cannot_plant_tensorfolds_own_files() {
        for path in [
            ".tensorfold-original/SHA256SUMS",
            ".tensorfold-original/graphs",
            ".tensorfold-original.partial/config.json",
            ".tensorfold-save-pending",
            "config.json.tensorfold-rollback",
            "nested/.TensorFold-Original/graphs",
            ".tensorfold-benchmark/run.json",
            ".TENSORFOLD-SAVE-PENDING",
        ] {
            assert!(!snapshot_path_ok(path), "{path}");
        }
        for path in [
            ".gitattributes",
            "tensorfold/config.json",
            "model.tensorfold.safetensors",
            "a.tensorfold-rollback.txt",
        ] {
            assert!(snapshot_path_ok(path), "{path}");
        }
    }

    /// Upstream: `pull_file.zig:298  test "security: unsafe paths are refused before creating a blob name"`.
    #[test]
    fn security_unsafe_paths_are_refused_before_creating_a_blob_name() {
        for path in ["..\\outside", "C:/outside", "config.json:stream"] {
            assert_eq!(
                blob_name(path, None, None),
                Err(FileError::SnapshotPath),
                "{path}"
            );
        }
    }

    /// Port-added: blob naming follows sha256, then git sha1, then the
    /// slash-replaced path; partial paths append `.incomplete` (upstream
    /// `pull_file.zig:17 blobName`, `:28 partialPath`).
    #[test]
    fn blob_names_partial_paths_and_digest_matches_follow_the_cache_rules() {
        let data = b"verified content";
        let sha: [u8; 32] = Sha256::digest(data).into();
        let mut git = sha1::Sha1::new();
        git.update(format!("blob {}\0", data.len()).as_bytes());
        git.update(data);
        let git: [u8; 20] = git.finalize().into();
        let sha_hex = hex_lower(&sha);
        let git_hex = hex_lower(&git);
        assert_eq!(
            blob_name("deep/model.bin", Some(&sha), Some(&git)),
            Ok(sha_hex.clone())
        );
        assert_eq!(
            blob_name("deep/model.bin", None, Some(&git)),
            Ok(git_hex.clone())
        );
        assert_eq!(
            blob_name("deep/model.bin", None, None),
            Ok("deep_model.bin".to_string())
        );
        assert_eq!(
            partial_path(Path::new("/cache/blobs"), "a/b", None, None),
            Ok(std::path::PathBuf::from("/cache/blobs/a_b.incomplete"))
        );
        assert_eq!(MAX_RESUMES, 3);
        assert_eq!(ATTEMPTS, 5);

        let dir = scratch("cached-matches");
        let blob = dir.join("blob");
        fs::write(&blob, data).unwrap();
        assert_eq!(file_stat(&blob).unwrap(), data.len() as u64);
        assert!(cached_matches(&blob, data.len() as u64, Some(&sha), None).unwrap());
        assert!(cached_matches(&blob, data.len() as u64, None, Some(&git)).unwrap());
        assert!(!cached_matches(&blob, data.len() as u64, None, None).unwrap());
        assert!(!cached_matches(&blob, data.len() as u64 + 1, Some(&sha), None).unwrap());
        let _ = fs::remove_dir_all(&dir);
    }

    /// Port-added: poisoned cached LFS and git blobs fail `cachedMatches` at
    /// the same byte count so pull deletes and fetches them again (upstream
    /// `pull_security_test.zig:71` pure half, `pull_file.zig:178`).
    #[test]
    fn security_poisoned_cached_lfs_and_git_blobs_are_not_reused() {
        let data = b"config bytes";
        let sha: [u8; 32] = Sha256::digest(data).into();
        let mut git = sha1::Sha1::new();
        git.update(format!("blob {}\0", data.len()).as_bytes());
        git.update(data);
        let git: [u8; 20] = git.finalize().into();
        let dir = scratch("poisoned-cache");
        for (name, sha_arg, git_arg) in [
            ("lfs", Some(&sha), None),
            ("git", None, Some(&git)),
        ] {
            let path = dir.join(name);
            let mut bad = data.to_vec();
            bad[0] ^= 1;
            fs::write(&path, &bad).unwrap();
            assert!(
                !cached_matches(&path, data.len() as u64, sha_arg, git_arg).unwrap(),
                "{name}"
            );
            fs::write(&path, data).unwrap();
            assert!(cached_matches(&path, data.len() as u64, sha_arg, git_arg).unwrap());
        }
        let _ = fs::remove_dir_all(&dir);
    }

    /// Port-added: `writeGuarded` passes clean bytes through and refuses to
    /// write a complete reflected credential (upstream `pull_file.zig:168`).
    #[test]
    fn write_guarded_passes_clean_bytes_and_refuses_a_complete_credential() {
        use crate::pull_auth::{Auth, Body};
        use std::os::unix::fs::FileExt;
        let dir = scratch("write-guarded");
        let path = dir.join("partial");
        let mut file = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)
            .unwrap();
        let auth = Auth {
            bearer: Some("Bearer fixture-write-token".into()),
            source: "HF_TOKEN".into(),
            ..Auth::default()
        };
        let mut body = Body::new(auth.clone());
        write_guarded(&mut file, &mut body, b"clean-bytes", 0).unwrap();
        assert_eq!(body.buffered(), 0);
        let err = write_guarded(
            &mut file,
            &mut body,
            b"fixture-write-token-end",
            11,
        )
        .unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
        let mut written = vec![0u8; 64];
        let n = file.read_at(&mut written, 0).unwrap();
        let written = &written[..n];
        assert!(written.starts_with(b"clean-bytes"));
        assert!(!written
            .windows(b"fixture-write-token".len())
            .any(|w| w == b"fixture-write-token"));
        // Without a bearer the bytes are written directly.
        let mut anon = Body::new(Auth::default());
        write_guarded(&mut file, &mut anon, b"anon", 32).unwrap();
        let mut anon_bytes = [0u8; 4];
        file.read_at(&mut anon_bytes, 32).unwrap();
        assert_eq!(&anon_bytes, b"anon");
        let _ = fs::remove_dir_all(&dir);
    }

    /// Upstream: `pull_file.zig:314  test "security: nested snapshot links resolve to the verified blob"`.
    #[test]
    fn security_nested_snapshot_links_resolve_to_the_verified_blob() {
        let dir = scratch("nested-link");
        let repo = dir.join("repo");
        fs::create_dir_all(repo.join("blobs")).unwrap();
        fs::create_dir_all(repo.join("snapshots/revision")).unwrap();
        fs::write(repo.join("blobs/verified"), "verified content").unwrap();
        let snapshot = repo.join("snapshots/revision");
        for (path, target) in [
            ("config.json", "../../blobs/verified"),
            ("deep/tokenizer.json", "../../../blobs/verified"),
            ("deep/nested/weights.safetensors", "../../../../blobs/verified"),
        ] {
            link_into_snapshot(&snapshot, path, "verified").unwrap();
            assert_eq!(
                std::fs::read_link(snapshot.join(path)).unwrap(),
                std::path::Path::new(target),
                "{path}"
            );
            assert_eq!(
                fs::read_to_string(snapshot.join(path)).unwrap(),
                "verified content"
            );
        }
        let _ = fs::remove_dir_all(&dir);
    }

    /// Upstream: `pull_file.zig:332  test "snapshot links reach verified blobs through redirected directories"`.
    #[test]
    fn snapshot_links_reach_verified_blobs_through_redirected_directories() {
        use std::os::unix::fs::symlink;
        for redirect in [
            "snapshots",
            "snapshots/revision",
            "snapshots/revision/deep",
        ] {
            let dir = scratch(&format!("redirect-{}", redirect.replace('/', "-")));
            let root = fs::canonicalize(&dir).unwrap();
            fs::create_dir_all(dir.join("repo/blobs")).unwrap();
            fs::create_dir_all(dir.join("elsewhere/members")).unwrap();
            fs::write(dir.join("repo/blobs/verified"), "verified content").unwrap();
            let link = dir.join("repo").join(redirect);
            if let Some(parent) = link.parent() {
                fs::create_dir_all(parent).unwrap();
            }
            let target = dir.join("elsewhere/members");
            let _ = fs::remove_file(&link);
            symlink(&target, &link).unwrap();
            let snapshot = root.join("repo/snapshots/revision");
            for path in [
                "config.json",
                "deep/tokenizer.json",
                "deep/nested/weights.safetensors",
            ] {
                link_into_snapshot(&snapshot, path, "verified").unwrap();
                let member = snapshot.join(path);
                assert_eq!(
                    fs::read_to_string(&member).unwrap(),
                    "verified content",
                    "{redirect} {path}"
                );
                let blob = fs::canonicalize(dir.join("repo/blobs/verified")).unwrap();
                let resolved = fs::canonicalize(&member).unwrap();
                assert_eq!(resolved, blob, "{redirect} {path}");
            }
            let _ = fs::remove_dir_all(&dir);
        }
    }
}

#[cfg(test)]
#[path = "pull_conversion_test.rs"]
mod conversion_tests;
