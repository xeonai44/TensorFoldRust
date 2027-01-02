//! Conversation notes and the fact graph are private files: owner-only, and
//! never written through a planted link; a server open clears crash temps.
//!
//! Mirrors the four walks of `zig/src/server/private_files_test.zig` over
//! the ported `compact_mem`, `slide_graph`, `stale_temps` and `AppState::new`
//! host paths. Adaptations: per-test PID-unique temp dirs replace Zig's
//! `tmpDir` + workspace-relative `.zig-cache/tmp` prefix; the upstream
//! `Server` construction is the port's `AppState::new(Config)`.

use crate::compact_mem;
use crate::slide_graph::Graph;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

struct TmpDir(PathBuf);

impl TmpDir {
    fn new(tag: &str) -> TmpDir {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "tf-private-files-{}-{}-{}",
            tag,
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("temp dir");
        TmpDir(path)
    }
}

impl Drop for TmpDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[cfg(unix)]
fn mode_of(path: &Path) -> u32 {
    use std::os::unix::fs::PermissionsExt;
    let metadata = std::fs::symlink_metadata(path).expect("stat");
    assert!(metadata.file_type().is_file(), "not a plain file");
    metadata.permissions().mode() & 0o777
}

/// Mirrors `private_files_test.zig:24`.
#[cfg(unix)]
#[test]
fn security_conversation_note_is_owner_only_and_avoids_planted_links() {
    use std::os::unix::fs::symlink;
    let tmp = TmpDir::new("note");
    let dir = tmp.0.join("notes");
    let victim = tmp.0.join("victim.txt");
    std::fs::write(&victim, "untouched").unwrap();
    let msgs: Vec<Value> = serde_json::from_str(r#"[{"role":"user","content":"hello"}]"#).unwrap();
    let key = compact_mem::conversation_key(&msgs);
    let key_text = String::from_utf8_lossy(&key).into_owned();
    std::fs::create_dir_all(&dir).unwrap();
    for ext in [".md.tmp", ".json.tmp"] {
        symlink(&victim, dir.join(format!("{key_text}{ext}"))).unwrap();
    }
    compact_mem::store_mem(&dir, &msgs, 1, "a private summary", 0);

    assert_eq!(std::fs::read_to_string(&victim).unwrap(), "untouched");
    for ext in [".md", ".json"] {
        assert_eq!(mode_of(&dir.join(format!("{key_text}{ext}"))), 0o600);
    }
    assert_eq!(
        std::fs::read_to_string(dir.join(format!("{key_text}.md"))).unwrap(),
        "a private summary"
    );
    assert_eq!(
        compact_mem::load_mem(&dir, &msgs, 0).unwrap().note,
        "a private summary"
    );
    assert!(compact_mem::load_mem(&dir, &msgs, 0x5a17).is_none());
    let other: Vec<Value> =
        serde_json::from_str(r#"[{"role":"user","content":"salted"}]"#).unwrap();
    compact_mem::store_mem(&dir, &other, 1, "a salted summary", 0x5a17);
    let salted = dir.join(format!(
        "{}.md",
        String::from_utf8_lossy(&compact_mem::conversation_key(&other))
    ));
    assert_eq!(
        std::fs::read_to_string(salted).unwrap_err().kind(),
        std::io::ErrorKind::NotFound
    );
}

/// Mirrors `private_files_test.zig:64`.
#[cfg(unix)]
#[test]
fn security_note_writer_creates_an_owner_only_folder() {
    let tmp = TmpDir::new("dir");
    let dir = tmp.0.join("fresh").join("notes");
    let msgs: Vec<Value> = serde_json::from_str(r#"[{"role":"user","content":"hello"}]"#).unwrap();
    compact_mem::store_mem(&dir, &msgs, 1, "note", 0);
    use std::os::unix::fs::PermissionsExt;
    let mode = std::fs::metadata(&dir).unwrap().permissions().mode();
    assert_eq!(mode & 0o077, 0);
}

/// Mirrors `private_files_test.zig:81`.
#[cfg(unix)]
#[test]
fn security_fact_graph_is_owner_only_and_avoids_planted_links() {
    use std::os::unix::fs::symlink;
    let tmp = TmpDir::new("graph");
    let path = tmp.0.join("graph.json");
    let victim = tmp.0.join("victim.txt");
    std::fs::write(&victim, "untouched").unwrap();
    symlink(&victim, tmp.0.join("graph.json.tmp")).unwrap();
    let g = Graph::init(Some(path.clone()));
    let id = g.add("My sister is called Ana.", "chat", 100);
    g.persist().expect("persist");
    assert_eq!(std::fs::read_to_string(&victim).unwrap(), "untouched");
    assert_eq!(mode_of(&path), 0o600);
    let again = Graph::init(Some(path));
    let fact = again.find(id).expect("fact");
    assert_eq!(fact.text, "My sister is called Ana.");
}

/// Mirrors `private_files_test.zig:105`.
#[cfg(unix)]
#[test]
fn server_open_clears_stale_temporaries_and_keeps_live_and_other_files() {
    let tmp = TmpDir::new("stale");
    let root = &tmp.0;
    std::fs::create_dir_all(root.join("notes")).unwrap();
    std::fs::create_dir_all(root.join("graphs")).unwrap();
    let live = format!(".tmp.{}.0", std::process::id());
    let stale = [
        "notes/k.md.tmp.999999999.0",
        "notes/k.json.tmp.999999999.12",
        "graphs/graph.json.tmp.999999999.3",
    ];
    let live_note = format!("notes/k.md{live}");
    let live_graph = format!("graphs/graph.json{live}");
    let kept = [
        "notes/k.md",
        "notes/k.md.tmp.not-a-pid.0",
        "notes/k.md.tmp.+999999999.0",
        "notes/k.md.tmp.999999999.0.extra",
        "notes/k.md.tmp.0999999999.0",
        "notes/k.md.tmp.999_999_999.0",
        "notes/k.md.tmp.0.0",
        "notes/k.md.tmp.4294967295.0",
        "notes/.tmp.999999999.0",
        "graphs/other.json.tmp.999999999.0",
        live_note.as_str(),
        live_graph.as_str(),
    ];
    for name in stale.iter().chain(kept.iter()) {
        std::fs::write(root.join(name), "x").unwrap();
    }
    let mut config = crate::Config::new("m".into());
    config.compact_memory = Some(root.join("notes"));
    config.slide_graph = Some(root.join("graphs").join("graph.json"));
    let _state = crate::state::AppState::new(config);
    for name in stale {
        assert!(!root.join(name).exists(), "{name} should be cleared");
    }
    for name in kept {
        assert!(root.join(name).exists(), "{name} should be kept");
    }
}
