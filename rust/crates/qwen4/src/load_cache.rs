//! Embedding and PLE rows are CPU lookups at runtime; only the remaining
//! checkpoint files are load-only.
//!
//! Port of `zig/src/families/qwen4/load_cache.zig` (64 lines): after a load,
//! the cache releases every file nothing reads at runtime, unless a live file
//! shares its inode.

/// The file's identity the cache compares.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stat {
    pub inode: usize,
}

/// One cached checkpoint file (upstream's `file` in the cache's list).
pub trait CacheFile {
    /// The tensor names the file holds (`file.names.keys()`).
    fn names(&self) -> &[&str];
    /// The file's identity, or the refusal.
    fn stat(&self) -> Option<Stat>;
    /// Release the file's mapping.
    fn release(&mut self);
}

/// The model's runtime-live tables: the embedding root and each layer's PLE
/// table.
pub trait LiveModel {
    fn embedding(&self) -> &str;
    fn ple_tables(&self) -> Vec<&str>;
}

/// A tensor `name` sits under `table` (a proper dotted prefix).
fn under(name: &str, table: &str) -> bool {
    name.len() > table.len() && name.as_bytes()[table.len()] == b'.' && name.starts_with(table)
}

fn live(names: &[&str], model: &impl LiveModel) -> bool {
    let embedding = model.embedding();
    let ple = model.ple_tables();
    for name in names {
        if under(name, embedding) {
            return true;
        }
        for table in &ple {
            if under(name, table) {
                return true;
            }
        }
    }
    false
}

/// Release every file the runtime does not read, keeping the ones whose
/// inode a live file shares (upstream load_cache.zig:15 release).
pub fn release<F: CacheFile>(files: &mut [F], model: &impl LiveModel) {
    let live_flags: Vec<bool> = files.iter().map(|f| live(f.names(), model)).collect();
    'files: for i in 0..files.len() {
        if live_flags[i] {
            continue;
        }
        let Some(id) = files[i].stat() else {
            continue;
        };
        for (j, is_live) in live_flags.iter().enumerate() {
            if *is_live {
                let Some(other) = files[j].stat() else {
                    continue 'files;
                };
                if id.inode == other.inode {
                    continue 'files;
                }
            }
        }
        files[i].release();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The upstream fixture's fake file.
    struct Fake {
        names: Vec<&'static str>,
        id: Option<usize>,
        reads: u32,
        released: bool,
    }

    impl CacheFile for Fake {
        fn names(&self) -> &[&str] {
            &self.names
        }
        fn stat(&self) -> Option<Stat> {
            self.id.map(|id| Stat { inode: id })
        }
        fn release(&mut self) {
            assert_eq!(self.reads, 3);
            self.released = true;
        }
    }

    struct Model;

    impl LiveModel for Model {
        fn embedding(&self) -> &str {
            "model.embed_tokens"
        }
        fn ple_tables(&self) -> Vec<&str> {
            vec!["model.layers.1.ple.table"]
        }
    }

    #[test]
    fn load_only_files_leave_after_reads_runtime_lookup_companions_mixed_shards_and_aliases_stay() {
        // upstream load_cache.zig:27's test
        let mut files = [
            Fake { names: vec!["model.layers.0.mlp.gate_proj.weight"], id: Some(1), reads: 3, released: false },
            Fake { names: vec!["model.embed_tokens.scales"], id: Some(2), reads: 3, released: false },
            Fake { names: vec!["model.layers.1.ple.table.biases", "model.norm.weight"], id: Some(3), reads: 3, released: false },
            // a mixed shard beside the embedding's inode
            Fake { names: vec!["other"], id: Some(2), reads: 3, released: false },
            // an unstat-able file
            Fake { names: vec!["other"], id: None, reads: 3, released: false },
        ];
        release(&mut files, &Model);
        assert!(files[0].released);
        for f in &files[1..] {
            assert!(!f.released);
        }
        // a live file that cannot stat keeps the load-only one too
        files[0].released = false;
        files[1].id = None;
        release(&mut files, &Model);
        for f in &files {
            assert!(!f.released);
        }
    }
}
