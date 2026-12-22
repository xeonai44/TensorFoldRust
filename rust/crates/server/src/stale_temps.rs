//! A crash between a note's or the graph's write and its rename leaves a
//! temporary: cleared at server open.
//!
//! Port of `zig/src/server/stale_temps.zig` (7 lines).

use crate::Config;

/// Each temporary left in the stored note's folder and beside the fact graph,
/// removed.
///
/// Upstream: `stale_temps.zig:7  pub fn discard`.
pub fn discard(config: &Config) {
    if let Some(dir) = &config.compact_memory {
        tensorfold_core::atomic_file::discard_stale(dir, None);
    }
    if let Some(path) = &config.slide_graph {
        let dir = path.parent().unwrap_or_else(|| std::path::Path::new("."));
        // A non-UTF-8 name can never match: the staged-name parser reads UTF-8.
        if let Some(file) = path.file_name().and_then(|n| n.to_str()) {
            tensorfold_core::atomic_file::discard_stale(dir, Some(file));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("tf-stale-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// A pid no process holds: a child spawned and waited for.
    fn dead_pid() -> i32 {
        let mut child = std::process::Command::new("true").spawn().unwrap();
        let pid = child.id() as i32;
        child.wait().unwrap();
        pid
    }

    /// The port adds this walk (upstream has none): the note folder clears
    /// every stale temporary, the graph's directory only its own file's.
    #[test]
    fn the_note_folder_clears_all_and_the_graph_only_its_own() {
        let notes = scratch("notes");
        let graph = scratch("graph");
        let dead = dead_pid();
        let note_temp = notes.join(format!("note.tmp.{dead}.0"));
        let graph_temp = graph.join(format!("facts.json.tmp.{dead}.0"));
        let other_temp = graph.join(format!("other.json.tmp.{dead}.1"));
        for p in [&note_temp, &graph_temp, &other_temp] {
            std::fs::write(p, b"").unwrap();
        }
        let config = Config {
            compact_memory: Some(notes.clone()),
            slide_graph: Some(graph.join("facts.json")),
            ..Config::new("m".into())
        };
        discard(&config);
        assert!(!note_temp.exists());
        assert!(!graph_temp.exists());
        assert!(other_temp.exists());
    }
}
