//! CUDA pack readers leave the prepared-image and device-upload order with
//! their existing owners.
//!
//! Port of `zig/src/families/deepseek_v41/cuda_load_prefetch.zig` (26
//! lines), host only. The core `checkpoint_read_ahead::pack` helper is the
//! minimal safe pack reader; the low-level all-model loader retains its
//! original builder path verbatim when disabled.

use std::path::Path;

use tensorfold_core::checkpoint_read_ahead::{self, PackEntry, Scope};

use crate::config::Config;
use crate::named::Builder;
use crate::names;
use crate::pack::Pack;
use crate::plan::Plan;

/// The read-ahead of one block's tensors in `pack`, `count` readers
/// (upstream `begin`, cuda_load_prefetch.zig:7).
///
/// Labelled adaptation: the allocator/Io arguments are omitted; the block
/// prefix is an owned `String`, and `pack.dir` absent (header-only pack)
/// uses the empty path as upstream's default `dir = ""`.
///
/// # Errors
/// [`checkpoint_read_ahead::Error`] for a bad reader count or thread start.
pub fn begin(
    pack: &Pack,
    cfg: &Config,
    index: u32,
    count: usize,
) -> Result<Scope, checkpoint_read_ahead::Error> {
    if count == 0 {
        return Ok(Scope::default());
    }
    let prefix = format!("{}.", names::block_prefix(cfg, index));
    let dir = pack.dir.as_deref().unwrap_or_else(|| Path::new(""));
    let entries = pack.names().map(|(name, info)| PackEntry {
        name,
        file: info.file,
        start: info.start,
        nbytes: info.nbytes,
    });
    checkpoint_read_ahead::pack(dir, &pack.files, entries, &prefix, count)
}

/// The low-level all-model loader: with `count == 0` it keeps its original
/// builder path verbatim; otherwise each planned layer reads ahead before
/// its build and checks after (`all`, cuda_load_prefetch.zig:16).
///
/// # Errors
/// The builder's refusal or [`checkpoint_read_ahead::Error::LoadPrefetchRead`]
/// when a reader failed.
pub fn all(
    b: &mut Builder<'_>,
    p: &Plan,
    cfg: &Config,
    count: usize,
) -> Result<(), AllError> {
    if count == 0 {
        b.all(p, cfg.o_groups).map_err(AllError::Build)?;
        return Ok(());
    }
    for layer in &p.layers {
        let mut reading = begin(b.pack, cfg, layer.index, count).map_err(AllError::Prefetch)?;
        b.layer(layer, cfg.o_groups, p.rank, p.world)
            .map_err(AllError::Build)?;
        let _ = reading.check().map_err(AllError::Prefetch)?;
    }
    b.top(p).map_err(AllError::Build)?;
    b.dspark(p).map_err(AllError::Build)?;
    Ok(())
}

/// The loader's refusals (upstream's inferred `anyerror`).
#[derive(Debug)]
pub enum AllError {
    Build(crate::named::Error),
    Prefetch(checkpoint_read_ahead::Error),
}

impl std::fmt::Display for AllError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AllError::Build(e) => e.fmt(f),
            AllError::Prefetch(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for AllError {}

impl From<crate::named::Error> for AllError {
    fn from(e: crate::named::Error) -> Self {
        AllError::Build(e)
    }
}

impl From<checkpoint_read_ahead::Error> for AllError {
    fn from(e: checkpoint_read_ahead::Error) -> Self {
        AllError::Prefetch(e)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_core::checkpoint_read_ahead::Error as AheadError;

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let base = std::env::temp_dir();
        let unique = format!(
            "tf-dsv41-prefetch-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let dir = base.join(unique);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    struct Fixture {
        dir: std::path::PathBuf,
        pack: Pack,
        cfg: Config,
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    /// Mirrors `load_prefetch_host.zig:21`'s deepseek fixture: layers.0.a,
    /// layers.1.a/b, mtp.0.a and layers.10.a, each 4 U8 bytes.
    fn fixture(tag: &str) -> Fixture {
        let dir = temp_dir(tag);
        let mut header = String::from("{");
        let entries = [
            ("layers.0.a", 0usize),
            ("layers.1.a", 1),
            ("layers.1.b", 2),
            ("mtp.0.a", 3),
            ("layers.10.a", 4),
        ];
        for (i, (name, off)) in entries.iter().enumerate() {
            if i > 0 {
                header.push(',');
            }
            header.push_str(&format!(
                "\"{name}\":{{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[{},{}]}}",
                off * 4,
                off * 4 + 4
            ));
        }
        header.push('}');
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(&[7u8; 20]);
        std::fs::write(dir.join("model.safetensors"), &bytes).unwrap();
        let pack = Pack::open(&dir).unwrap();
        let cfg = Config {
            layers: 2,
            ..Config::default()
        };
        Fixture { dir, pack, cfg }
    }

    /// Mirrors `load_prefetch_host.zig:70` test "load prefetch: every
    /// family's disabled adapter dereferences no source and starts no
    /// reader" for DeepSeek's pack reader.
    #[test]
    fn disabled_adapter_starts_no_reader_and_reads_zero_bytes() {
        let f = fixture("disabled");
        let mut reading = begin(&f.pack, &f.cfg, 0, 0).unwrap();
        assert_eq!(0, reading.check().unwrap());
    }

    /// Mirrors `load_prefetch_host.zig:80` test "load prefetch: actual family
    /// adapters isolate layer prefixes and join before drop" for DeepSeek.
    #[test]
    fn actual_family_adapters_isolate_layer_prefixes_and_join_before_drop() {
        let f = fixture("isolate");
        let before = std::fs::read(f.dir.join("model.safetensors")).unwrap();
        for layer in [0u32, 1, 2] {
            let mut reading = begin(&f.pack, &f.cfg, layer, 3).unwrap();
            let want = if layer == 1 { 8 } else { 4 };
            assert_eq!(want, reading.check().unwrap(), "layer {layer}");
        }
        let after = std::fs::read(f.dir.join("model.safetensors")).unwrap();
        assert_eq!(before, after);
    }

    /// Mirrors `load_prefetch_host.zig:161` test "load prefetch: each
    /// family's failed reader names its source and frees the scope" for
    /// DeepSeek.
    #[test]
    fn a_failed_reader_names_its_source_and_frees_the_scope() {
        let mut f = fixture("failed");
        f.pack.dir = Some(std::path::PathBuf::from("missing-load-prefetch-fixture"));
        let mut reading = begin(&f.pack, &f.cfg, 1, 3).unwrap();
        assert_eq!(Err(AheadError::LoadPrefetchRead), reading.check());
        let problem = reading.reader.problem().unwrap();
        assert!(
            problem
                .path
                .to_string_lossy()
                .contains("missing-load-prefetch-fixture"),
            "{}",
            problem.path.display()
        );
    }

    /// Mirrors `load_prefetch_host.zig:202` test "load prefetch: deepseek's
    /// pack reader allocates the same count every run" adapted: safe Rust
    /// has no FailingAllocator counters, so repeated runs must read the same
    /// bytes with a fresh reader each time.
    #[test]
    fn deepseeks_pack_reader_repeats_the_same_span_read_every_run() {
        let f = fixture("repeat");
        let mut first = begin(&f.pack, &f.cfg, 1, 3).unwrap();
        let a = first.check().unwrap();
        let mut second = begin(&f.pack, &f.cfg, 1, 3).unwrap();
        let b = second.check().unwrap();
        assert_eq!(a, b);
        assert_eq!(8, a);
    }

    /// Port-added: `all` disabled and enabled both build the same empty plan.
    #[test]
    fn all_disabled_and_enabled_agree_on_an_empty_plan() {
        let f = fixture("all");
        let plan = Plan {
            rank: 0,
            world: 1,
            layers: Vec::new(),
            top: Vec::new(),
            head: None,
            dspark: None,
            leftovers: Vec::new(),
        };
        let mut a = Builder::new(&f.pack);
        all(&mut a, &plan, &f.cfg, 0).unwrap();
        let mut b = Builder::new(&f.pack);
        all(&mut b, &plan, &f.cfg, 2).unwrap();
        assert_eq!(a.out.len(), b.out.len());
    }
}
