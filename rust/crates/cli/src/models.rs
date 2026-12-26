//! The `models` command: the documented chat checkpoints that fit this
//! machine with a rough speed, and those on disk.
//!
//! Port of `zig/src/cli/models.zig` (598 lines). Machine facts come from
//! `tensorfold_core::platform::machine`, catalog entries from `catalog`, and
//! cache resolution from `hub`; writers are Rust `io::Write` and the
//! `--json` document keeps schema 1's cached checkpoints while adding the
//! machine and catalog.

// The start/on-disk helpers are upstream's public host API, exercised by the
// ported tests and available to start/device wiring; the CLI binary itself
// currently calls `run`/`run_with`.
#![allow(dead_code)]

use crate::catalog::{self, Entry};
use crate::hub;
use crate::pull_auth::EnvMap;
use crate::resident;
use std::io::Write;
use std::path::{Path, PathBuf};
use tensorfold_core::pipeline_registry as registry;
use tensorfold_core::platform::machine::{self, Backend, Machine};

const GIB: u64 = machine::GIB;
/// Room past the floor for a context and caches before a fit counts as
/// comfortable. Upstream: `models.zig:13  const room`.
const ROOM: u64 = 4 * GIB;
/// What a Mac keeps for macOS once its GPU limit is raised.
/// Upstream: `models.zig:15  const mac_reserve`.
const MAC_RESERVE: u64 = 8 * GIB;

/// Options `models` honours. Upstream: `models.zig:18  pub const Options`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Options {
    pub json: bool,
    pub all: bool,
}

/// One listed checkpoint: the facts a line prints, and the fields of a
/// `--json` entry. Upstream: `models.zig:21  const Listed`.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Listed {
    repo: String,
    family: String,
    model_type: String,
    kind: Option<registry::Kind>,
    backend: Option<&'static str>,
}

/// How a catalog checkpoint fits this machine. Upstream: `models.zig:24
/// pub const Fit` (the order is the sort order).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Fit {
    Fits,
    Tight,
    RaiseLimit,
    Untested,
    TooBig,
    Pair,
    OtherBackend,
    Unknown,
}

impl Fit {
    fn tag(self) -> &'static str {
        match self {
            Fit::Fits => "fits",
            Fit::Tight => "tight",
            Fit::RaiseLimit => "raise_limit",
            Fit::Untested => "untested",
            Fit::TooBig => "too_big",
            Fit::Pair => "pair",
            Fit::OtherBackend => "other_backend",
            Fit::Unknown => "unknown",
        }
    }
}

/// A speed shown for this machine: measured on its chip, or scaled from
/// another chip by memory bandwidth. Upstream: `models.zig:26  pub const
/// Estimate`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Estimate {
    pub tok_s: f64,
    pub measured: bool,
    pub from: &'static str,
    pub plain: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Disk {
    No,
    Yes,
    DrafterMissing,
}

struct Row {
    e: &'static Entry,
    need: u64,
    fit: Fit,
    speed: Option<Estimate>,
    disk: Disk,
}

/// The engine's floor: what it keeps resident plus the runtime margin `info`
/// reports. Upstream: `models.zig:32  pub fn need`.
#[must_use]
pub fn need(e: &Entry) -> u64 {
    e.resident_bytes() + tensorfold_core::memory_policy::MARGIN
}

/// Upstream: `models.zig:36  pub fn fitOf`.
#[must_use]
pub fn fit_of(e: &Entry, mc: &Machine) -> Fit {
    if mc.backend == Backend::None {
        return Fit::Unknown;
    }
    if e.machines > 1 {
        return Fit::Pair;
    }
    if !(if mc.backend == Backend::Metal { e.metal } else { e.cuda }) {
        return Fit::OtherBackend;
    }
    let n = need(e);
    if n > mc.gpu_limit {
        return if mc.backend == Backend::Metal && n + MAC_RESERVE <= mc.memory {
            Fit::RaiseLimit
        } else {
            Fit::TooBig
        };
    }
    if mc.backend == Backend::Metal && e.m5 == catalog::M5::Only && !is_m5(mc.chip()) {
        return Fit::Untested;
    }
    if n + ROOM <= mc.gpu_limit {
        Fit::Fits
    } else {
        Fit::Tight
    }
}

/// The one checkpoint `start` selects, with pinned pull specs and the
/// snapshot directories serve must use. Upstream: `models.zig:49  pub const
/// StartChoice`.
#[derive(Clone, Debug)]
pub struct StartChoice<'a> {
    pub entry: &'a Entry,
    pub model: String,
    pub drafter: Option<String>,
    #[allow(dead_code)] // the start/server callers outside this CLI slice read it
    pub model_dir: PathBuf,
    pub drafter_dir: Option<PathBuf>,
    pub download_bytes: u64,
    pub cached: bool,
}

fn pinned(repo: &str, revision: &str) -> String {
    format!("{repo}@{revision}")
}

/// A pinned entry is cached only after pull publishes its exact revision
/// through refs/main. Upstream: `models.zig:63  fn startSnapshot`.
fn start_snapshot(root: &Path, repo: &str, revision: &str) -> (PathBuf, bool) {
    let Some(repo_dir_name) = hub::repo_dir_name(repo) else {
        return (PathBuf::new(), false);
    };
    let repo_dir = root.join(repo_dir_name);
    let dir = repo_dir.join("snapshots").join(revision);
    let Ok(ref_text) = std::fs::read_to_string(repo_dir.join("refs").join("main")) else {
        return (dir, false);
    };
    if ref_text.trim() != revision || !dir.is_dir() {
        return (dir, false);
    }
    let Some(bytes) = tensorfold_core::checkpoint_config::optional(&dir) else {
        return (dir, false);
    };
    let ok = serde_json::from_slice::<serde_json::Value>(&bytes)
        .map(|v| v.is_object())
        .unwrap_or(false);
    (dir, ok)
}

/// Largest comfortably fitting fully pinned `models` row that `tensorfold
/// pull` can install; ties keep registry order.
///
/// Upstream: `models.zig:75  pub fn chooseForStart`.
#[must_use]
pub fn choose_for_start<'a>(
    env: Option<&EnvMap>,
    override_cache: Option<&Path>,
    entries: &'a [Entry],
    mc: &Machine,
) -> Option<StartChoice<'a>> {
    let mut best: Option<&'a Entry> = None;
    for e in entries {
        if e.hf_dir.is_some() {
            continue;
        }
        let Some(revision) = e.revision else { continue };
        if !hub::hex_sha(revision) {
            continue;
        }
        let drafting = start_uses_drafter(e, mc);
        if drafting
            && e.drafter_revision
                .is_none_or(|r| !hub::hex_sha(r))
        {
            continue;
        }
        if fit_of(e, mc) != Fit::Fits {
            continue;
        }
        if best.is_none_or(|b| need(e) > need(b)) {
            best = Some(e);
        }
    }
    let e = best?;
    let drafting = start_uses_drafter(e, mc);
    let root = override_cache
        .map(Path::to_path_buf)
        .unwrap_or_else(|| hub::cache_dir_with(env, None));
    let (model_dir, main_cached) = start_snapshot(&root, e.repo, e.revision?);
    let (drafter_dir, draft_cached) = if drafting {
        let (d, cached) = start_snapshot(
            &root,
            e.drafter.unwrap_or(""),
            e.drafter_revision.unwrap_or(""),
        );
        (Some(d), cached)
    } else {
        (None, true)
    };
    Some(StartChoice {
        entry: e,
        model: pinned(e.repo, e.revision?),
        drafter: if drafting {
            e.drafter
                .map(|d| pinned(d, e.drafter_revision.unwrap_or("")))
        } else {
            None
        },
        model_dir,
        drafter_dir,
        download_bytes: if drafting {
            e.download
        } else {
            e.download_main.unwrap_or(e.download)
        },
        cached: main_cached && draft_cached,
    })
}

/// `.m5 = .drafts` rows serve plain on pre-M5 Metal; M5 and CUDA keep their
/// pinned drafter. Upstream: `models.zig:105  fn startUsesDrafter`.
fn start_uses_drafter(e: &Entry, mc: &Machine) -> bool {
    e.drafter.is_some()
        && !(mc.backend == Backend::Metal && e.m5 == catalog::M5::Drafts && !is_m5(mc.chip()))
}

fn contains(haystack: &str, needle: &str) -> bool {
    haystack.contains(needle)
}

/// M5 GPUs have the tensor units some drafters need.
/// Upstream: `models.zig:394  fn m5`.
fn is_m5(chip: &str) -> bool {
    contains(chip, "M5")
}

/// An Apple chip's generation digit (M3 Ultra -> 3); 0 for other chips.
/// Upstream: `models.zig:400  fn generation`.
fn generation(chip: &str) -> u8 {
    let bytes = chip.as_bytes();
    let mut i = 0usize;
    while i + 1 < bytes.len() {
        if bytes[i] == b'M' && bytes[i + 1].is_ascii_digit() {
            return bytes[i + 1] - b'0';
        }
        i += 1;
    }
    0
}

/// A measurement on this chip, else the nearest on this backend (same chip
/// generation first) scaled by bandwidth. Upstream: `models.zig:108  pub fn
/// estimate`.
#[must_use]
pub fn estimate(e: &Entry, mc: &Machine) -> Option<Estimate> {
    if mc.backend == Backend::None {
        return None;
    }
    let plain =
        mc.backend == Backend::Metal && e.m5 == catalog::M5::Drafts && !is_m5(mc.chip());
    for s in e.speeds {
        let s_backend = match s.backend {
            catalog::Backend::Metal => Backend::Metal,
            catalog::Backend::Cuda => Backend::Cuda,
        };
        if s_backend == mc.backend && s.plain == plain && contains(mc.chip(), s.chip) {
            return Some(Estimate {
                tok_s: f64::from(s.tok_s),
                measured: true,
                from: s.chip,
                plain,
            });
        }
    }
    if mc.bandwidth == 0 {
        return None;
    }
    let here = mc.bandwidth as f64;
    let mut best: Option<&catalog::Speed> = None;
    let mut best_score = f64::INFINITY;
    for s in e.speeds {
        let s_backend = match s.backend {
            catalog::Backend::Metal => Backend::Metal,
            catalog::Backend::Cuda => Backend::Cuda,
        };
        if s_backend != mc.backend || s.plain != plain {
            continue;
        }
        let bw = machine::bandwidth_of(s.chip);
        if bw == 0 {
            continue;
        }
        let score = (bw as f64 / here).ln().abs()
            + if generation(s.chip) == generation(mc.chip()) {
                0.0
            } else {
                10.0
            };
        if score < best_score {
            best_score = score;
            best = Some(s);
        }
    }
    let s = best?;
    Some(Estimate {
        tok_s: f64::from(s.tok_s) * here / machine::bandwidth_of(s.chip) as f64,
        measured: false,
        from: s.chip,
        plain,
    })
}

/// Lists the catalog against this machine (or `given`) and the cache's
/// checkpoints; returns the process exit code.
///
/// Upstream: `models.zig:138  pub fn run`.
///
/// # Errors
/// The writer's I/O error.
pub fn run(
    out: &mut dyn Write,
    override_cache: Option<&Path>,
    env: Option<&EnvMap>,
    opts: Options,
    given: Option<&Machine>,
) -> std::io::Result<u8> {
    let root = override_cache
        .map(Path::to_path_buf)
        .unwrap_or_else(|| hub::cache_dir_with(env, None));
    let listed = cached(&root);
    let mc = given.cloned().unwrap_or_else(machine::detect);
    let mut rows: Vec<Row> = catalog::ENTRIES
        .iter()
        .map(|e| Row {
            e,
            need: need(e),
            fit: fit_of(e, &mc),
            speed: estimate(e, &mc),
            disk: disk_of(&root, env, e),
        })
        .collect();
    rows.sort_by(|x, y| {
        if x.fit != y.fit {
            x.fit.cmp(&y.fit)
        } else {
            y.need.cmp(&x.need)
        }
    });
    if opts.json {
        return print_json(out, &listed, &mc, &rows);
    }
    print_machine(out, &mc)?;
    let shown = runnable(&rows, mc.backend == Backend::None || opts.all);
    if shown == 0 {
        out.write_all(b"No catalog model fits here.\n")?;
    } else {
        writeln!(
            out,
            "{}, largest first:",
            if mc.backend == Backend::None {
                "Every model and the memory it needs"
            } else if mc.backend == Backend::Metal {
                "Models that fit this Mac"
            } else {
                "Models that fit this machine"
            }
        )?;
        print_rows(out, &rows[..shown], &mc, true)?;
    }
    if opts.all && shown < rows.len() && mc.backend != Backend::None {
        out.write_all(b"\nThe rest, with what each needs:\n")?;
        print_rows(out, &rows[shown..], &mc, false)?;
    }
    writeln!(
        out,
        "\nMemory is the weights and any drafter the engine keeps, plus a {} GiB margin; context and caches take more.",
        tensorfold_core::memory_policy::MARGIN >> 30
    )?;
    out.write_all(b"Speed is one stream with drafts as shipped: measured on that chip, or estimated from another by memory bandwidth.\n")?;
    out.write_all(b"Quality is the share of TensorFold Web's 228-item quality suite the checkpoint gets right (greedy, thinking off);\n")?;
    out.write_all(b"each score's receipt is in docs/receipts/quality-suite, and - is not rated yet.\n")?;
    catalog::quality_notice(out, catalog::QUALITY_DIGEST)?;
    if !opts.all && shown < rows.len() {
        writeln!(
            out,
            "{} more need more memory, two machines or the other backend: tensorfold models --all",
            rows.len() - shown
        )?;
    }
    print_cached(out, &root, &listed)?;
    Ok(0)
}

/// Rows sort runnable fits first; this counts them (every row when the
/// machine is unknown). Upstream: `models.zig:193  fn runnable`.
fn runnable(rows: &[Row], every: bool) -> usize {
    if every && !rows.is_empty() && rows[0].fit == Fit::Unknown {
        return rows.len();
    }
    let mut n = 0usize;
    for r in rows {
        if r.fit > Fit::Untested {
            break;
        }
        n += 1;
    }
    n
}

fn gibs(bytes: u64) -> f64 {
    bytes as f64 / GIB as f64
}

/// Upstream: `models.zig:208  fn printMachine`.
fn print_machine(out: &mut dyn Write, mc: &Machine) -> std::io::Result<()> {
    let name = if !mc.chip().is_empty() {
        mc.chip()
    } else {
        "This machine"
    };
    if mc.backend == Backend::None {
        return writeln!(out, "{name}: no Metal or CUDA GPU found.\n");
    }
    write!(out, "{name}")?;
    if mc.gpu_cores > 0 {
        write!(out, ", {}-core GPU", mc.gpu_cores)?;
    }
    if mc.gpus > 1 {
        write!(out, ", {} GPUs (one counted)", mc.gpus)?;
    }
    if mc.memory > 0 {
        write!(out, ", {:.0} GiB memory", gibs(mc.memory))?;
    }
    write!(
        out,
        ": {} may hold {:.1} GiB",
        if mc.backend == Backend::Metal {
            "Metal"
        } else {
            "CUDA"
        },
        gibs(mc.gpu_limit)
    )?;
    if mc.bandwidth > 0 {
        write!(out, ", {} GB/s", mc.bandwidth / 1_000_000_000)?;
    }
    out.write_all(b".\n\n")
}

/// Upstream: `models.zig:222  fn printRows`.
fn print_rows(out: &mut dyn Write, rows: &[Row], mc: &Machine, install: bool) -> std::io::Result<()> {
    let mut width = 0usize;
    for r in rows {
        width = width.max(r.e.title.len() + 2 + r.e.format.len());
    }
    for _ in 0..width + 4 {
        out.write_all(b" ")?;
    }
    writeln!(
        out,
        "    memory  quality  {}",
        if install {
            "speed, one stream"
        } else {
            "why not here"
        }
    )?;
    for r in rows {
        let name = format!("{}, {}", r.e.title, r.e.format);
        write!(out, "  {name}")?;
        for _ in 0..width - name.len() + 2 {
            out.write_all(b" ")?;
        }
        write!(out, "{:>6.1} GiB  ", gibs(r.need))?;
        if let Some(q) = r.e.quality {
            write!(out, "{:>6.0}%  ", share(q) * 100.0)?;
        } else {
            out.write_all(b"      -  ")?;
        }
        match r.fit {
            Fit::TooBig => out.write_all(b"more than the GPU may hold")?,
            Fit::Pair => out.write_all(b"served by two machines")?,
            Fit::OtherBackend => out.write_all(if mc.backend == Backend::Metal {
                b"CUDA only".as_slice()
            } else {
                b"Metal only".as_slice()
            })?,
            _ => print_speed(out, r, mc)?,
        }
        match r.disk {
            Disk::Yes => out.write_all(b"  [on disk]")?,
            Disk::DrafterMissing => out.write_all(b"  [on disk, drafter missing]")?,
            Disk::No => {}
        }
        out.write_all(b"\n")?;
        if install {
            writeln!(out, "      {}", install_line(r.e))?;
        } else {
            writeln!(out, "      {}", r.e.recipe)?;
        }
    }
    Ok(())
}

fn share(q: catalog::Quality) -> f64 {
    f64::from(q.passed) / f64::from(q.items)
}

/// Upstream: `models.zig:246  fn printSpeed`.
fn print_speed(out: &mut dyn Write, r: &Row, mc: &Machine) -> std::io::Result<()> {
    if let Some(s) = r.speed {
        write!(
            out,
            "{}{:.0} tok/s",
            if s.measured { "" } else { "~" },
            s.tok_s
        )?;
        if s.measured {
            write!(out, ", measured on {}", s.from)?;
        } else {
            write!(out, ", est. from {}", s.from)?;
        }
        if s.plain {
            out.write_all(b", no drafts before M5")?;
        }
    } else if mc.backend != Backend::None {
        out.write_all(b"speed not measured yet")?;
    }
    out.write_all(match r.fit {
        Fit::Tight => b"; little room for context".as_slice(),
        Fit::RaiseLimit => b"; raise iogpu.wired_limit_mb (serve names the value)".as_slice(),
        Fit::Untested => b"; untested on M1-M4".as_slice(),
        _ => b"".as_slice(),
    })
}

/// The commands the supported-models guide gives: `tensorfold pull` with any
/// drafter, or `hf download` into ~/models. Upstream: `models.zig:268  pub fn
/// installLine`.
#[must_use]
pub fn install_line(e: &Entry) -> String {
    let main = if let Some(d) = e.hf_dir {
        format!(
            "hf download {} --revision {} --local-dir ~/models/{d}",
            e.repo,
            e.revision.unwrap_or("main")
        )
    } else {
        format!(
            "tensorfold pull {}{}{}",
            e.repo,
            if e.revision.is_some() { "@" } else { "" },
            e.revision.unwrap_or("")
        )
    };
    let Some(d) = e.drafter else {
        return main;
    };
    format!(
        "{main} && tensorfold pull {d}{}{}",
        if e.drafter_revision.is_some() { "@" } else { "" },
        e.drafter_revision.unwrap_or("")
    )
}

/// Upstream: `models.zig:282  fn printCached`.
fn print_cached(out: &mut dyn Write, root: &Path, listed: &[Listed]) -> std::io::Result<()> {
    if listed.is_empty() {
        return writeln!(
            out,
            "\nNo checkpoints a native family serves are in the Hugging Face cache at {} yet.",
            root.display()
        );
    }
    out.write_all(b"\nIn the Hugging Face cache:\n")?;
    for m in listed {
        if let (Some(kind), Some(backend)) = (m.kind, m.backend) {
            writeln!(
                out,
                "{}: {} ({} pipeline, {})",
                m.repo,
                m.family,
                kind.tag_name(),
                backend
            )?;
        } else {
            writeln!(out, "{}: {} ({})", m.repo, m.family, m.model_type)?;
        }
    }
    Ok(())
}

struct Found {
    listed: Listed,
    snapshot: PathBuf,
}

/// The cache's checkpoints a family or Diffusers pipeline serves, with their
/// snapshot folders; None when the cache does not exist. Upstream:
/// `models.zig:305  fn find`.
fn find(root: &Path) -> Option<Vec<Found>> {
    let dir = std::fs::read_dir(root).ok()?;
    let mut found = Vec::new();
    let mut repos: Vec<String> = Vec::new();
    for entry in dir.flatten() {
        if !entry.path().is_dir() {
            continue;
        }
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        if let Some(repo) = repo_from_dir_name(name) {
            repos.push(repo);
        }
    }
    for repo in repos {
        let Some(snapshot) = hub::cached_snapshot(root, &repo) else {
            continue;
        };
        let snapshot_text = snapshot.to_string_lossy();
        let mut problem = String::new();
        match registry::admit_dir(&snapshot_text, &mut problem) {
            Ok(Some(adm)) => {
                found.push(Found {
                    listed: Listed {
                        repo,
                        family: adm.class_name.clone(),
                        model_type: adm.class_name,
                        kind: Some(adm.spec.kind),
                        backend: Some(adm.spec.backend_note),
                    },
                    snapshot,
                });
                continue;
            }
            Ok(None) => {}
            Err(_) => continue,
        }
        let model_type = hub::model_type(&snapshot);
        let Some(family) = hub::family(&model_type) else {
            continue;
        };
        found.push(Found {
            listed: Listed {
                repo,
                family: family.title.to_string(),
                model_type: family.model_type.to_string(),
                kind: None,
                backend: None,
            },
            snapshot,
        });
    }
    Some(found)
}

/// A listed checkpoint, its snapshot's size and the part its engine holds in
/// GPU memory, for `tensorfold device`. Upstream: `models.zig:335  pub const
/// OnDisk`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OnDisk {
    pub repo: String,
    pub family: String,
    pub model_type: String,
    pub bytes: u64,
    pub resident: u64,
}

/// Upstream: `models.zig:337  pub fn onDisk`.
#[must_use]
pub fn on_disk(env: Option<&EnvMap>, override_cache: Option<&Path>) -> Vec<OnDisk> {
    let root = override_cache
        .map(Path::to_path_buf)
        .unwrap_or_else(|| hub::cache_dir_with(env, None));
    let Some(found) = find(&root) else {
        return Vec::new();
    };
    found
        .into_iter()
        .map(|f| {
            let bytes = hub::size_of(&f.snapshot);
            let resident =
                resident::resident_bytes(&f.snapshot, &f.listed.model_type, bytes).unwrap_or(bytes);
            OnDisk {
                repo: f.listed.repo,
                family: f.listed.family,
                model_type: f.listed.model_type,
                bytes,
                resident,
            }
        })
        .collect()
}

/// The same cached checkpoints as `onDisk`, without their snapshot sizes.
/// Upstream: `models.zig:349  fn cached`.
fn cached(root: &Path) -> Vec<Listed> {
    find(root)
        .map(|found| found.into_iter().map(|f| f.listed).collect())
        .unwrap_or_default()
}

fn disk_of(root: &Path, env: Option<&EnvMap>, e: &Entry) -> Disk {
    let home = env.and_then(|m| m.get("HOME").or_else(|| m.get("USERPROFILE")));
    let main = if let Some(d) = e.hf_dir {
        home.is_some_and(|h| Path::new(h).join("models").join(d).is_dir())
    } else {
        hub::cached_snapshot(root, e.repo).is_some()
    };
    if !main {
        return Disk::No;
    }
    if let Some(d) = e.drafter {
        if hub::cached_snapshot(root, d).is_none() {
            return Disk::DrafterMissing;
        }
    }
    Disk::Yes
}

fn listed_json(m: &Listed) -> serde_json::Value {
    let mut object = serde_json::Map::new();
    object.insert("repo".into(), m.repo.clone().into());
    object.insert("family".into(), m.family.clone().into());
    object.insert("model_type".into(), m.model_type.clone().into());
    if let Some(kind) = m.kind {
        object.insert("kind".into(), kind.tag_name().into());
        object.insert("backend".into(), m.backend.unwrap_or_default().into());
    }
    serde_json::Value::Object(object)
}

/// `{"schema": 1, "models": [...]}` as before (the cache), plus this machine
/// and every catalog entry against it. Upstream: `models.zig:357  fn
/// printJson`.
fn print_json(
    out: &mut dyn Write,
    listed: &[Listed],
    mc: &Machine,
    rows: &[Row],
) -> std::io::Result<u8> {
    let entries: Vec<serde_json::Value> = rows
        .iter()
        .map(|r| {
            let quality = r.e.quality.map(|q| {
                serde_json::json!({
                    "passed": q.passed,
                    "items": q.items,
                    "share": (share(q) * 1000.0).round() / 1000.0,
                    "digest": catalog::QUALITY_DIGEST,
                    "current_digest": catalog::CURRENT_QUALITY_DIGEST,
                    "legacy": catalog::quality_is_legacy(catalog::QUALITY_DIGEST),
                    "receipt": q.receipt,
                })
            });
            serde_json::json!({
                "title": r.e.title,
                "format": r.e.format,
                "repo": r.e.repo,
                "revision": r.e.revision,
                "drafter": r.e.drafter,
                "need_bytes": r.need,
                "download_bytes": r.e.download,
                "fit": r.fit.tag(),
                "tok_s": r.speed.map(|s| (s.tok_s * 10.0).round() / 10.0),
                "tok_s_measured": r.speed.map(|s| s.measured),
                "tok_s_from": r.speed.map(|s| s.from),
                "quality": quality,
                "on_disk": r.disk == Disk::Yes,
                "install": install_line(r.e),
                "recipe": r.e.recipe,
            })
        })
        .collect();
    let m = serde_json::json!({
        "chip": mc.chip(),
        "backend": match mc.backend {
            Backend::Metal => "metal",
            Backend::Cuda => "cuda",
            Backend::None => "none",
        },
        "gpu_cores": mc.gpu_cores,
        "gpus": mc.gpus,
        "memory_bytes": mc.memory,
        "gpu_limit_bytes": mc.gpu_limit,
        "unified": mc.unified,
        "bandwidth_bytes_per_second": mc.bandwidth,
    });
    let models: Vec<serde_json::Value> = listed.iter().map(listed_json).collect();
    let document = serde_json::json!({
        "schema": 1,
        "models": models,
        "machine": m,
        "catalog": entries,
    });
    writeln!(
        out,
        "{}",
        serde_json::to_string(&document).unwrap_or_else(|_| "{}".into())
    )?;
    Ok(0)
}

/// models--Org--Name back to Org/Name: the first double dash separates them;
/// other entries do not name a repo. Upstream: `models.zig:405  fn
/// repoFromDirName`.
fn repo_from_dir_name(name: &str) -> Option<String> {
    let rest = name.strip_prefix("models--")?;
    let sep = rest.find("--")?;
    if sep == 0 || sep + 2 >= rest.len() {
        return None;
    }
    Some(format!("{}/{}", &rest[..sep], &rest[sep + 2..]))
}

/// Backwards-compatible wrapper used by the binary: lists the cache with no
/// explicit environment or machine override.
pub fn run_with(
    out: &mut dyn Write,
    override_cache: Option<&Path>,
    options: Options,
) -> i32 {
    run(out, override_cache, None, options, None).unwrap_or(1) as i32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "tf-models-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_snapshot(root: &Path, repo: &str, rev: &str, config: &str) {
        let name = format!("models--{}", repo.replace('/', "--"));
        let snap = root.join(&name).join("snapshots").join(rev);
        std::fs::create_dir_all(&snap).unwrap();
        std::fs::write(snap.join("config.json"), config).unwrap();
    }

    /// Upstream: `models.zig:443  fn syntheticCache`.
    fn synthetic_cache(root: &Path) {
        let name = "models--Org--Flash";
        std::fs::create_dir_all(root.join(name).join("snapshots/rev1")).unwrap();
        std::fs::create_dir_all(root.join(name).join("refs")).unwrap();
        std::fs::write(root.join(name).join("refs/main"), "rev1").unwrap();
        std::fs::write(
            root.join(name).join("snapshots/rev1/config.json"),
            r#"{"model_type": "qwen4_exp", "quantization": {"bits": 6, "group_size": 32}}"#,
        )
        .unwrap();
        write_snapshot(root, "Org/Draft", "rev2", r#"{"model_type": "gemma3n"}"#);
    }

    fn mac(chip: &str, cores: u32, memory: u64) -> Machine {
        let mut m = Machine::default();
        m.backend = Backend::Metal;
        m.unified = true;
        m.gpu_cores = cores;
        m.memory = memory;
        m.gpu_limit = machine::default_gpu_limit(memory);
        m.set_chip(chip);
        m.bandwidth = machine::bandwidth_for(chip, cores);
        m
    }

    fn pick(repo: &str, format: &str) -> &'static Entry {
        catalog::ENTRIES
            .iter()
            .find(|e| e.repo == repo && e.format == format)
            .expect("catalog entry")
    }

    fn has(text: &str, needle: &str) -> bool {
        if text.contains(needle) {
            return true;
        }
        eprintln!("missing {needle:?} in:\n{text}");
        false
    }

    /// Upstream: `models.zig:468  test "models lists serve-able checkpoints and
    /// skips families Zig cannot serve"`.
    #[test]
    fn models_lists_serveable_checkpoints_and_skips_families_zig_cannot_serve() {
        let root = scratch("serveable");
        synthetic_cache(&root);
        let mut out = Vec::new();
        let code = run(
            &mut out,
            Some(&root),
            None,
            Options::default(),
            Some(&mac("Apple M5 Max", 40, 128 * GIB)),
        )
        .unwrap();
        assert_eq!(code, 0);
        let listed = String::from_utf8(out).unwrap();
        assert!(
            has(&listed, "Org/Flash: Qwen3.8 Flash Next (qwen4_exp)"),
            "{listed}"
        );
        assert!(!listed.contains("Org/Draft"), "{listed}");
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Upstream: `models.zig:485  test "an M5 Max lists what fits largest
    /// first, measured and estimated speeds, and hides the rest without --all"`.
    #[test]
    fn an_m5_max_lists_what_fits_largest_first_measured_and_estimated_speeds_and_hides_the_rest_without_all()
    {
        let missing = scratch("m5max");
        let _ = std::fs::remove_dir_all(&missing);
        let mc = mac("Apple M5 Max", 40, 128 * GIB);
        let mut out = Vec::new();
        assert_eq!(
            run(&mut out, Some(&missing), None, Options::default(), Some(&mc)).unwrap(),
            0
        );
        let text = String::from_utf8(out).unwrap();
        assert!(
            has(
                &text,
                "Apple M5 Max, 40-core GPU, 128 GiB memory: Metal may hold 107.5 GiB, 614 GB/s."
            ),
            "{text}"
        );
        assert!(has(&text, "Models that fit this Mac, largest first:"), "{text}");
        assert!(has(&text, "Qwen3.8-27B, MLX 4-bit + DFlash2"), "{text}");
        assert!(has(&text, "64 tok/s, measured on M5 Max"), "{text}");
        assert!(has(&text, "    memory  quality  speed, one stream\n"), "{text}");
        assert!(
            has(&text, "19.3 GiB      84%  263 tok/s, measured on M5 Max"),
            "{text}"
        );
        assert!(has(&text, "GiB        -  speed not measured yet"), "{text}");
        assert!(
            has(&text, "Quality is the share of TensorFold Web's 228-item quality suite"),
            "{text}"
        );
        assert_eq!(
            catalog::quality_is_legacy(catalog::QUALITY_DIGEST),
            text.contains("Quality scores use legacy suite")
        );
        if catalog::QUALITY_DIGEST == "d21a62442423" {
            assert!(
                has(
                    &text,
                    "legacy suite d21a62442423 (MMLU: 32 tokens; long context: 48 tokens)"
                ),
                "{text}"
            );
        }
        assert!(
            has(
                &text,
                "tensorfold pull TensorFold/Qwen3.8-27B-MLX-4bit && tensorfold pull z-lab/Qwen3.8-27B-DFlash2"
            ),
            "{text}"
        );
        assert!(has(&text, "est. from M5 Ultra"), "{text}");
        assert!(!text.contains("MLX 6-bit + MTP"), "{text}");
        assert!(!text.contains("NVFP4"), "{text}");
        assert!(
            has(
                &text,
                "more need more memory, two machines or the other backend: tensorfold models --all"
            ),
            "{text}"
        );
        let flash_at = text.find("Qwen3.8 Flash Next, MLX 4-bit");
        let qwen_at = text.find("Qwen3.8-27B");
        assert!(flash_at.is_none() || flash_at < qwen_at);

        let mut all = Vec::new();
        let _ = run(
            &mut all,
            Some(&missing),
            None,
            Options { all: true, ..Options::default() },
            Some(&mc),
        )
        .unwrap();
        let text = String::from_utf8(all).unwrap();
        assert!(has(&text, "The rest, with what each needs:"), "{text}");
        assert!(has(&text, "MLX 6-bit + MTP"), "{text}");
        assert!(has(&text, "served by two machines"), "{text}");
        assert!(has(&text, "CUDA only"), "{text}");
        assert!(has(&text, "more than the GPU may hold"), "{text}");
    }

    /// Upstream: `models.zig:529  test "the fit rule: comfortable, tight, a
    /// raised Mac limit, too big, untested, and the other backend"`.
    #[test]
    fn the_fit_rule_comfortable_tight_a_raised_mac_limit_too_big_untested_and_the_other_backend() {
        let small = mac("Apple M4 Pro", 0, 24 * GIB);
        assert_eq!(
            fit_of(pick("mlx-community/Qwen3.5-2B-MLX-4bit", "MLX 4-bit"), &small),
            Fit::Fits
        );
        assert_eq!(
            fit_of(
                pick(
                    "TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit",
                    "MLX 4-bit + MTP"
                ),
                &small
            ),
            Fit::TooBig
        );
        assert_eq!(
            fit_of(
                pick("TensorFold/Qwen3.8-Flash-Next-MLX-6bit-MTP", "MLX 6-bit + MTP"),
                &small
            ),
            Fit::TooBig
        );
        assert_eq!(
            fit_of(pick("Aleph-Alpha/Kolibri-1", "block FP8"), &small),
            Fit::OtherBackend
        );
        assert_eq!(
            fit_of(
                pick("TensorFold/GLM-5.3-Flash-MLX-4bit-MTP", "MLX 4-bit + MTP"),
                &mac("Apple M5 Ultra", 0, 512 * GIB)
            ),
            Fit::Pair
        );

        let m32 = mac("Apple M5 Max", 32, 32 * GIB);
        assert_eq!(
            fit_of(pick("TensorFold/Qwen3.8-27B-MLX-4bit", "MLX 4-bit + DFlash2"), &m32),
            Fit::Tight
        );
        assert_eq!(
            fit_of(pick("mlx-community/gemma-4-31B-it-4bit", "MLX 4-bit + DFlash"), &m32),
            Fit::RaiseLimit
        );
        assert_eq!(
            fit_of(pick("RecursiveSI/flint-int4", "MLX INT4"), &mac("Apple M3 Ultra", 0, 256 * GIB)),
            Fit::Untested
        );
        assert_eq!(
            fit_of(pick("RecursiveSI/flint-int4", "MLX INT4"), &mac("Apple M5 Max", 40, 128 * GIB)),
            Fit::Fits
        );

        let mut spark = Machine::default();
        spark.memory = 128 * GIB;
        machine::apply_nvidia(&mut spark, "NVIDIA GB10, [N/A]\n");
        assert_eq!(
            fit_of(
                pick("TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP", "MLX 4-bit + MTP"),
                &spark
            ),
            Fit::Fits
        );
        assert_eq!(
            fit_of(
                pick("TensorFold/Qwen3.8-Flash-Next-MLX-6bit-MTP", "MLX 6-bit + MTP"),
                &spark
            ),
            Fit::OtherBackend
        );
    }

    /// Upstream: `models.zig:563  test "speeds: measured on this chip, scaled
    /// by bandwidth from the same generation, plain before M5, none unmeasured"`.
    #[test]
    fn speeds_measured_on_this_chip_scaled_by_bandwidth_from_the_same_generation_plain_before_m5_none_unmeasured()
    {
        let max = mac("Apple M5 Max", 40, 128 * GIB);
        let here = estimate(
            pick("TensorFold/Qwen3.8-27B-MLX-4bit", "MLX 4-bit + DFlash2"),
            &max,
        )
        .unwrap();
        assert!(here.measured && here.tok_s == 64.0);

        let gemma = pick("mlx-community/gemma-4-31B-it-4bit", "MLX 4-bit + DFlash");
        let scaled = estimate(gemma, &max).unwrap();
        assert!(!scaled.measured && !scaled.plain);
        assert!((scaled.tok_s - 150.0 * 614.0 / 1200.0).abs() < 1e-6);
        let old = estimate(gemma, &mac("Apple M3 Ultra", 0, 256 * GIB)).unwrap();
        assert!(old.plain);
        assert!((old.tok_s - 51.0 * 819.0 / 1200.0).abs() < 1e-6);

        let lfm = estimate(pick("LiquidAI/LFM2.5-24B-A2B-MLX-4bit", "MLX 4-bit"), &max).unwrap();
        assert_eq!(lfm.from, "M5 Ultra");
        assert_eq!(
            estimate(pick("mlx-community/Qwen3.5-2B-MLX-4bit", "MLX 4-bit"), &max),
            None
        );
        assert_eq!(
            estimate(
                pick("TensorFold/Qwen3.8-27B-MLX-4bit", "MLX 4-bit + DFlash2"),
                &mac("Apple M9", 0, 64 * GIB)
            ),
            None
        );
    }

    /// Upstream: `models.zig:582  test "models --json keeps schema 1's cached
    /// checkpoints and adds the machine and the catalog"`.
    #[test]
    fn models_json_keeps_schema_1s_cached_checkpoints_and_adds_the_machine_and_the_catalog() {
        let root = scratch("json");
        synthetic_cache(&root);
        let mc = mac("Apple M5 Max", 40, 128 * GIB);
        let mut out = Vec::new();
        assert_eq!(
            run(
                &mut out,
                Some(&root),
                None,
                Options { json: true, ..Options::default() },
                Some(&mc)
            )
            .unwrap(),
            0
        );
        let parsed: serde_json::Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(parsed["schema"], 1);
        let models = parsed["models"].as_array().unwrap();
        assert_eq!(models.len(), 1);
        assert_eq!(models[0]["repo"], "Org/Flash");
        assert_eq!(models[0]["family"], "Qwen3.8 Flash Next");
        assert_eq!(models[0]["model_type"], "qwen4_exp");
        assert_eq!(parsed["machine"]["backend"], "metal");
        let items = parsed["catalog"].as_array().unwrap();
        assert_eq!(items.len(), catalog::ENTRIES.len());
        assert_eq!(items[0]["fit"], "fits");
        let mut rated = 0usize;
        for item in items {
            match &item["quality"] {
                serde_json::Value::Null => {}
                serde_json::Value::Object(q) => {
                    rated += 1;
                    assert_eq!(q["digest"], catalog::QUALITY_DIGEST);
                    assert!(q.contains_key("current_digest") && q.contains_key("legacy"));
                    assert_eq!(q["current_digest"], catalog::CURRENT_QUALITY_DIGEST);
                    assert_eq!(
                        q["legacy"],
                        catalog::quality_is_legacy(catalog::QUALITY_DIGEST)
                    );
                    if item["repo"] == "TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit" {
                        assert_eq!(q["passed"], 192);
                    }
                }
                other => panic!("unexpected quality {other}"),
            }
        }
        assert!(rated > 0 && rated < items.len());

        let mut none = Vec::new();
        let missing = root.join("missing");
        assert_eq!(
            run(
                &mut none,
                Some(&missing),
                None,
                Options { json: true, ..Options::default() },
                Some(&Machine::default())
            )
            .unwrap(),
            0
        );
        let empty: serde_json::Value = serde_json::from_slice(&none).unwrap();
        assert_eq!(empty["models"].as_array().unwrap().len(), 0);
        assert_eq!(empty["catalog"][0]["fit"], "unknown");
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Upstream: `models.zig:624  test "onDisk sizes the checkpoints models
    /// lists, and an absent cache has none"`.
    #[test]
    fn on_disk_sizes_the_checkpoints_models_lists_and_an_absent_cache_has_none() {
        let root = scratch("ondisk");
        synthetic_cache(&root);
        let found = on_disk(None, Some(&root));
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].repo, "Org/Flash");
        assert_eq!(found[0].model_type, "qwen4_exp");
        assert!(found[0].bytes > 0);
        assert_eq!(found[0].bytes, found[0].resident);
        assert!(on_disk(None, Some(&root.join("missing"))).is_empty());
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Upstream: `models.zig:639  test "start CLI: a fake registry picks the
    /// largest pullable fit and refuses a machine that fits nothing"`.
    #[test]
    fn start_cli_a_fake_registry_picks_the_largest_pullable_fit_and_refuses_a_machine_that_fits_nothing()
    {
        let missing = scratch("start");
        let _ = std::fs::remove_dir_all(&missing);
        let entries = [
            Entry {
                title: "Small",
                format: "4-bit",
                repo: "Org/Small",
                revision: Some("1111111111111111111111111111111111111111"),
                drafter: None,
                drafter_revision: None,
                hf_dir: None,
                download: 2 * GIB,
                download_main: None,
                resident: None,
                metal: true,
                cuda: false,
                machines: 1,
                m5: catalog::M5::Any,
                speeds: &[],
                quality: None,
                recipe: "small",
            },
            Entry {
                title: "Large",
                format: "4-bit",
                repo: "Org/Large",
                revision: Some("2222222222222222222222222222222222222222"),
                drafter: Some("Org/Draft"),
                drafter_revision: Some("3333333333333333333333333333333333333333"),
                hf_dir: None,
                download: 9 * GIB,
                download_main: None,
                resident: None,
                metal: true,
                cuda: true,
                machines: 1,
                m5: catalog::M5::Drafts,
                speeds: &[],
                quality: None,
                recipe: "large",
            },
            Entry {
                title: "Unpinned",
                format: "4-bit",
                repo: "Org/Unpinned",
                revision: None,
                drafter: None,
                drafter_revision: None,
                hf_dir: None,
                download: 20 * GIB,
                download_main: None,
                resident: None,
                metal: true,
                cuda: false,
                machines: 1,
                m5: catalog::M5::Any,
                speeds: &[],
                quality: None,
                recipe: "unpinned",
            },
            Entry {
                title: "Tight",
                format: "8-bit",
                repo: "Org/Tight",
                revision: Some("4444444444444444444444444444444444444444"),
                drafter: None,
                drafter_revision: None,
                hf_dir: None,
                download: 61 * GIB,
                download_main: None,
                resident: None,
                metal: true,
                cuda: false,
                machines: 1,
                m5: catalog::M5::Any,
                speeds: &[],
                quality: None,
                recipe: "tight",
            },
            Entry {
                title: "External installer",
                format: "4-bit",
                repo: "Org/External",
                revision: None,
                drafter: None,
                drafter_revision: None,
                hf_dir: Some("External"),
                download: 12 * GIB,
                download_main: None,
                resident: None,
                metal: true,
                cuda: false,
                machines: 1,
                m5: catalog::M5::Any,
                speeds: &[],
                quality: None,
                recipe: "external",
            },
            Entry {
                title: "Too big",
                format: "8-bit",
                repo: "Org/TooBig",
                revision: None,
                drafter: None,
                drafter_revision: None,
                hf_dir: None,
                download: 100 * GIB,
                download_main: None,
                resident: None,
                metal: true,
                cuda: false,
                machines: 1,
                m5: catalog::M5::Any,
                speeds: &[],
                quality: None,
                recipe: "too-big",
            },
        ];
        let mut mc = Machine::default();
        mc.backend = Backend::Metal;
        mc.memory = 96 * GIB;
        mc.gpu_limit = 64 * GIB;
        mc.set_chip("Apple M5 Max");
        let picked = choose_for_start(None, Some(&missing), &entries, &mc).unwrap();
        assert_eq!(picked.entry.repo, "Org/Large");
        assert_eq!(
            picked.model,
            "Org/Large@2222222222222222222222222222222222222222"
        );
        assert_eq!(
            picked.drafter.as_deref(),
            Some("Org/Draft@3333333333333333333333333333333333333333")
        );
        assert!(picked.drafter_dir.is_some());
        assert_eq!(picked.download_bytes, 9 * GIB);
        assert!(!picked.cached);
        mc.set_chip("Apple M4 Max");
        let plain = choose_for_start(None, Some(&missing), &entries, &mc).unwrap();
        assert_eq!(plain.entry.repo, "Org/Large");
        assert!(plain.drafter.is_none() && plain.drafter_dir.is_none());
        let mut mc = Machine::default();
        mc.backend = Backend::Cuda;
        mc.memory = 96 * GIB;
        mc.gpu_limit = 64 * GIB;
        let cuda = choose_for_start(None, Some(&missing), &entries, &mc).unwrap();
        assert_eq!(cuda.entry.repo, "Org/Large");
        assert!(cuda.drafter.is_some() && cuda.drafter_dir.is_some());
        mc.gpu_limit = GIB;
        assert!(choose_for_start(None, Some(&missing), &entries, &mc).is_none());
        let mc = Machine::default();
        assert!(choose_for_start(None, Some(&missing), &entries, &mc).is_none());
    }
}
