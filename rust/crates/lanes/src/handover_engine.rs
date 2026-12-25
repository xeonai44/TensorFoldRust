//! #2349 on the engine thread: open and drop a scope's store, export its state,
//! import a checked bundle. Errors only.
//!
//! Port of `zig/src/core/handover_engine.zig` (197 lines). The Zig host's
//! `h.scoped: Stores` lives on the shared cache store here (`Store::scoped`),
//! since the lane host's cache is type erased; the operations stay on the
//! engine thread, reached through the cache's `imprint_answer` seam.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use tensorfold_core::handover_bundle as bundle;

use crate::cache_modes::Span;
use crate::handover_stores::Stores;
use crate::prompt_cache::{Entry, Seen, Snapshots, Store};
use crate::rows_ask::Ask;
use crate::rows_io;
use crate::rows_read;
use crate::rows_store::{Options, Rows};
use crate::rows_write;

/// How long an export may take to write its state before it is refused.
///
/// Upstream: `handover_engine.zig:11  const write_ns`.
pub const WRITE_NS: i128 = 120 * 1_000_000_000;

/// Where a claimed bundle goes: `<root>/.<id>.used-<16 hex>`. Ids never start
/// with a dot, so no import names it.
///
/// Upstream: `handover_engine.zig:153  const used_mark`.
pub const USED_MARK: &str = ".used-";

/// Upstream: `handover_engine.zig:17  pub fn answer` — answers one handover ask
/// and marks it done.
pub fn answer<F: Snapshots + Clone>(s: &mut Store<F>, a: &mut Ask, decoded_rows: bool) {
    let result = run(s, a, decoded_rows);
    a.finish_handover(result);
}

fn run<F: Snapshots + Clone>(
    s: &mut Store<F>,
    a: &mut Ask,
    decoded_rows: bool,
) -> Result<(), String> {
    let mut scoped = std::mem::take(&mut s.scoped);
    let result = match a.op {
        crate::rows_ask::Op::ScopeOpen => {
            scoped.open(s, a.scope).map(|_| ()).map_err(|e| e.to_string())
        }
        crate::rows_ask::Op::ScopeDrop => {
            scoped.drop(s, a.scope);
            if let Some(disk) = s.disk.as_ref()
                && !a.id_hex.is_empty()
            {
                delete_bundle(&disk.root, &a.id_hex);
            }
            Ok(())
        }
        crate::rows_ask::Op::ExportState => export_state(s, &mut scoped, a, decoded_rows),
        crate::rows_ask::Op::ImportState => import_state(s, &mut scoped, a, decoded_rows),
        _ => Err("HandoverUnsupported".to_string()),
    };
    s.scoped = scoped;
    result
}

/// The ask's reply spans keyed as the host's lookups key them: none on a
/// backend that keeps no reply rows' bits.
///
/// Upstream: `handover_engine.zig:37  fn spansOf`.
fn spans_of(decoded_rows: bool, a: &Ask) -> &[Span] {
    if decoded_rows { &a.spans } else { &[] }
}

/// Bundles sit beside the shared store, under its root:
/// `<root>/handovers/<id>`.
///
/// Upstream: `handover_engine.zig:42  pub fn bundlesRoot`.
pub fn bundles_root(gpa_root: &str) -> PathBuf {
    Path::new(gpa_root).join("handovers")
}

/// The disk facts a handover bundle inherits from the shared store.
struct DiskFacts {
    root: String,
    identity: u64,
    lookahead: u32,
    planned: bool,
    grid: u32,
}

fn disk_facts<F: Snapshots>(s: &Store<F>) -> Result<DiskFacts, String> {
    let disk = s.disk.as_ref().ok_or_else(|| "HandoverNoDisk".to_string())?;
    Ok(DiskFacts {
        root: disk.root.clone(),
        identity: disk.identity,
        lookahead: disk.keying.lookahead,
        planned: disk.keying.planned,
        grid: disk.grid,
    })
}

/// The store options a handover row store opens with: unbounded caps, no
/// eviction cadence, synchronous writes.
///
/// Upstream: `handover_engine.zig:13  fn optionsAt`.
fn options_at(root: &str, facts: &DiskFacts) -> Options {
    Options {
        root: root.to_string(),
        identity: facts.identity,
        cap: u64::MAX,
        floor: 0,
        daily: u64::MAX,
        lookahead: facts.lookahead,
        planned: facts.planned,
        grid: facts.grid,
        sync_writes: true,
        cadence: Some(crate::rows_cadence::Policy::default()),
        ..Options::default()
    }
}

fn delete_tree(path: &Path) {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_dir() => {
            let _ = std::fs::remove_dir_all(path);
        }
        Ok(_) => {
            let _ = std::fs::remove_file(path);
        }
        Err(_) => {}
    }
}

/// Longest state for the prompt, written to `<root>/handovers/.<id>.part` then
/// sealed as `<root>/handovers/<id>`.
///
/// Upstream: `handover_engine.zig:47  fn exportState`.
fn export_state<F: Snapshots + Clone>(
    s: &mut Store<F>,
    scoped: &mut Stores<F>,
    a: &mut Ask,
    decoded_rows: bool,
) -> Result<(), String> {
    let facts = disk_facts(s)?;
    let spans = spans_of(decoded_rows, a);
    let (slot_idx, entry_idx) = {
        let slot_idx = scoped
            .find_index(a.scope)
            .ok_or_else(|| "HandoverNoState".to_string())?;
        let slot = &scoped.slots[slot_idx];
        let id = slot
            .store
            .find(&a.prompt, &a.starts, spans)
            .ok_or_else(|| "HandoverNoState".to_string())?;
        let entry_idx = slot
            .store
            .entries
            .iter()
            .position(|e| e.id == id)
            .ok_or_else(|| "HandoverNoState".to_string())?;
        (slot_idx, entry_idx)
    };
    let root = bundles_root(&facts.root);
    let part = bundle::part_path(&root, &a.id_hex);
    delete_tree(&part);
    let outcome = (|| -> Result<(), String> {
        bundle::prepare(&root, &part).map_err(|e| e.to_string())?; // owner-only before the writer puts a byte in it
        let part_s = part
            .to_str()
            .ok_or_else(|| "HandoverWrite".to_string())?
            .to_string();
        let mut r = Rows::open(&mut s.family, options_at(&part_s, &facts))
            .map_err(|e| e.name().to_string())?;
        let store_name = {
            let slot = &mut scoped.slots[slot_idx];
            slot.store.entries[entry_idx].borrowers += 1; // the writer reads its saved state: no eviction while it does
            let res = (|| -> Result<String, String> {
                let _ = rows_write::queued(
                    &mut r,
                    &mut s.family,
                    &mut slot.store.entries,
                    entry_idx,
                    &a.starts,
                );
                let deadline = rows_io::now_ns() + WRITE_NS;
                while rows_write::pending(&r) && rows_io::now_ns() < deadline {
                    let _ = rows_write::step(&mut r, &mut s.family, &slot.store.entries);
                }
                let _ = rows_write::drain(
                    &mut r,
                    &mut s.family,
                    &slot.store.entries,
                    deadline,
                );
                if r.states.len() != 1 || r.counts.failed != 0 {
                    return Err("HandoverWrite".to_string());
                }
                a.at = r.states[0].at;
                let base = Path::new(&r.dir)
                    .file_name()
                    .and_then(|n| n.to_str())
                    .ok_or_else(|| "HandoverWrite".to_string())?;
                if base.len() != 16 {
                    return Err("HandoverWrite".to_string());
                }
                Ok(base.to_string())
            })();
            slot.store.entries[entry_idx].borrowers -= 1;
            res?
        };
        drop(r);
        a.identity = facts.identity;
        let m = bundle::Manifest {
            format: bundle::FORMAT,
            id: a.id_hex.clone(),
            token_sha256: a.token_sha256.clone(),
            identity: facts.identity,
            store: store_name,
            model: a.model.clone(),
            tokens: a.at,
            created_ms: a.now_ms,
            expires_ms: a.expires_ms,
            files: Vec::new(),
        };
        bundle::seal(&root, &part, &m).map_err(|e| e.to_string())?;
        Ok(())
    })();
    if outcome.is_err() {
        delete_tree(&part);
    }
    outcome
}

/// Import a checked owner-only bundle into the scope's store, or mark the
/// scope lost. Rows opens only the private copy.
///
/// Upstream: `handover_engine.zig:90  fn importState`.
fn import_state<F: Snapshots + Clone>(
    s: &mut Store<F>,
    scoped: &mut Stores<F>,
    a: &mut Ask,
    decoded_rows: bool,
) -> Result<(), String> {
    let facts = disk_facts(s)?;
    let root = bundles_root(&facts.root);
    let dir = root.join(&a.id_hex);
    let prior = scoped.find_index(a.scope);
    let spans: Vec<Span> = spans_of(decoded_rows, a).to_vec();
    let mut opened: Option<usize> = None;
    let outcome = (|| -> Result<(), String> {
        let checked = bundle::verify_proven(
            &dir,
            facts.identity,
            &a.token_sha256,
            a.now_ms,
            &mut a.detail,
            &mut a.proven,
        )
        .map_err(|e| e.to_string())?;
        let result = (|| -> Result<(), String> {
            let copy_s = checked
                .copy
                .to_str()
                .ok_or_else(|| "HandoverCorrupt".to_string())?
                .to_string();
            let mut r = Rows::open(&mut s.family, options_at(&copy_s, &facts))
                .map_err(|_| "HandoverCorrupt".to_string())?;
            if r.states.len() != 1 {
                return Err("HandoverCorrupt".to_string());
            }
            let st = r.states[0].clone();
            if st.at != checked.value.tokens {
                return Err("HandoverCorrupt".to_string());
            }
            if !r.matches(&st, &a.prompt, &a.starts, &spans) {
                return Err("HandoverPromptDiffers".to_string());
            }
            let slot_idx = scoped.open(s, a.scope).map_err(|e| e.to_string())?;
            opened = Some(slot_idx);
            let slot = &mut scoped.slots[slot_idx];
            let slot_store = &mut *slot.store;
            let bytes = r.blank_bytes(&mut s.family, st.at);
            if bytes > slot_store.budget {
                return Err("HandoverNoRoom".to_string());
            }
            while !rows_read::ready(slot_store, st.at, bytes) {
                let Some(i) = slot_store.victim_but(None, &[], 0) else {
                    return Err("HandoverNoRoom".to_string());
                };
                slot_store.remove(i);
                slot_store.counts.evicted += 1;
            }
            let used = claim(&root, &a.id_hex)?; // single use: no other import can name the bundle once the state is live
            let installed = (|| -> Result<(), String> {
                let saved = rows_read::read(&mut r, &mut s.family, 0)
                    .map_err(|_| "HandoverCorrupt".to_string())?;
                let mut charged = bytes;
                if s.family.has_charged() {
                    charged = s.family.charged(&saved, st.at);
                }
                slot_store.next_id += 1;
                let id = slot_store.next_id;
                slot_store.entries.push(Entry {
                    id,
                    serial: 0,
                    tokens: st.tokens.clone(),
                    salt: None,
                    decode_spans: st.spans.clone(),
                    at: st.at,
                    saved,
                    bytes: charged,
                    born: a.prompt.len() as u32,
                    used: slot_store.clock,
                    resume_credit: 0,
                    last: a.prompt.clone(),
                    shared: st.shared,
                    seen: Seen::now(),
                    branched: false,
                    rewind: false,
                    intermediate: false,
                    ext: Vec::new(),
                    borrowers: 0,
                    images: Vec::new(),
                    image_frame: 0,
                    image_noted: false,
                    expired: false,
                    removed_as: crate::prompt_cache_miss::Reason::None,
                    gone: crate::why::Reason::Evicted,
                });
                slot_store.held += charged;
                slot_store.index_add(id);
                crate::prompt_cache_policy::link(slot_store, id);
                Ok(())
            })();
            if let Err(e) = installed {
                let _ = std::fs::rename(&used, &dir); // a failed install gives the bundle back, as before
                return Err(e);
            }
            slot.imported = true;
            slot.lost = false;
            a.at = st.at;
            delete_tree(&used); // a leftover has a name no import can ask for; the scope's drop retries it
            Ok(())
        })();
        checked.deinit();
        result
    })();
    if outcome.is_err() && a.proven {
        if prior.is_some() {
            if let Some(slot) = scoped.find_mut(a.scope) {
                slot.lost = true; // its own bundle failed: never this scope's shorter RAM as a fallback
            }
        } else if let Some(i) = opened {
            if let Some(slot) = scoped.slots.get_mut(i) {
                slot.lost = true;
            }
            scoped.drop(s, a.scope); // a failed first import leaves no store holding slots
        }
    }
    outcome
}

static CLAIM_SEQ: AtomicU64 = AtomicU64::new(0);

/// `<root>/<id>` moved out of reach before an import goes live: one rename
/// wins; a failed one refuses the import.
///
/// Upstream: `handover_engine.zig:156  fn claim`.
fn claim(root: &Path, id_hex: &str) -> Result<PathBuf, String> {
    use sha2::{Digest as _, Sha256};
    let seq = CLAIM_SEQ.fetch_add(1, Ordering::Relaxed);
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    let mut h = Sha256::new();
    h.update(id_hex.as_bytes());
    h.update(std::process::id().to_le_bytes());
    h.update(now.to_le_bytes());
    h.update(seq.to_le_bytes());
    let digest = h.finalize();
    let mut rnd = String::with_capacity(16);
    for b in &digest[..8] {
        write!(rnd, "{b:02x}").expect("a string write");
    }
    let name = format!(".{id_hex}{USED_MARK}{rnd}");
    let used = root.join(name);
    let dir = root.join(id_hex);
    match std::fs::rename(&dir, &used) {
        Ok(()) => Ok(used),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            Err("HandoverNotFound".to_string()) // another import took it first
        }
        Err(_) => Err("HandoverClaim".to_string()),
    }
}

/// A dropped handover's bundle, if this engine wrote or holds it, and any
/// claimed leftover of it.
///
/// Upstream: `handover_engine.zig:174  fn deleteBundle`.
fn delete_bundle(disk_root: &str, id_hex: &str) {
    if !bundle::safe_name(id_hex) {
        return;
    }
    let root = bundles_root(disk_root);
    let Ok(rd) = std::fs::read_dir(&root) else {
        return;
    };
    let prefix = format!(".{id_hex}{USED_MARK}");
    let mut names: Vec<String> = Vec::new();
    for ent in rd.flatten() {
        let name = ent.file_name().to_string_lossy().into_owned();
        if name == id_hex || name.starts_with(&prefix) {
            names.push(name);
        }
    }
    for n in names {
        delete_tree(&root.join(n));
    }
}
