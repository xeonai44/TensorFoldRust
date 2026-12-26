//! The production cache lifecycle with tiny prepared pack files and injected
//! interruption. Mirrors `zig/src/families/flashnext/pack_cache_test.zig`
//! (420 lines, 14 tests).

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use tensorfold_flashnext::pack_cache::{self, Error, PackBuilder};
use tensorfold_flashnext::pack_io;
use tensorfold_flashnext::pack_route;
use tensorfold_flashnext::pack_source_binding;

struct Builder {
    identity: String,
    calls: usize,
    fail: bool,
    forbidden_final: Option<String>,
}

impl Builder {
    fn new(identity: &str) -> Builder {
        Builder {
            identity: identity.to_string(),
            calls: 0,
            fail: false,
            forbidden_final: None,
        }
    }

    fn unpublished(&self) -> Result<(), Error> {
        let Some(path) = &self.forbidden_final else {
            return Ok(());
        };
        if Path::new(path).exists() {
            return Err(Error::Builder("HalfPackPublished".into()));
        }
        Ok(())
    }

    fn write_pack(&self, dir: &str, name: &str) -> Result<(), Error> {
        let mut out = pack_io::Out::init();
        out.put("weights", "U8", &[4], b"test".to_vec());
        let path = format!("{dir}/{name}");
        out.write(&path, &self.identity).map_err(Error::Pack)
    }
}

impl PackBuilder for Builder {
    fn build(&mut self, _model: &str, dir: &str, _vocab: &str) -> Result<(), Error> {
        self.calls += 1;
        self.unpublished()?;
        for name in [
            "pack.safetensors",
            "pack_mlx.safetensors",
            "pack_mtp_mlx.safetensors",
        ] {
            self.write_pack(dir, name)?;
            self.unpublished()?;
            if self.fail {
                return Err(Error::Builder("StoppedBuild".into()));
            }
        }
        Ok(())
    }
}

static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

struct Paths {
    base: PathBuf,
    model: String,
    root: String,
    readonly: bool,
}

impl Paths {
    fn new(tag: &str) -> Paths {
        let id = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
        let base = std::env::temp_dir().join(format!(
            "tf-flashnext-cache-{}-{id}-{tag}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(base.join("model")).unwrap();
        let model = base.join("model").to_string_lossy().into_owned();
        let root = base.join("cache").to_string_lossy().into_owned();
        Paths {
            base,
            model,
            root,
            readonly: false,
        }
    }

    fn readonly(&mut self) {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&self.model, fs::Permissions::from_mode(0o555)).unwrap();
            self.readonly = true;
        }
    }
}

impl Drop for Paths {
    fn drop(&mut self) {
        if self.readonly {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = fs::set_permissions(&self.model, fs::Permissions::from_mode(0o755));
            }
        }
        let _ = fs::remove_dir_all(&self.base);
    }
}

fn write_source(model: &str, bytes: &[u8]) -> String {
    fs::write(
        format!("{model}/model.safetensors.index.json"),
        "{\"weight_map\":{\"weights\":\"model.safetensors\"}}",
    )
    .unwrap();
    let mut out = pack_io::Out::init();
    out.put("weights", "U8", &[bytes.len()], bytes.to_vec());
    out.write(&format!("{model}/model.safetensors"), "source")
        .unwrap();
    pack_io::source_identity_v5(model).unwrap()
}

/// Upstream: `pack_cache_test.zig:57`.
#[test]
fn read_only_checkpoint_builds_and_reuses_packs_without_writing_in_the_model_directory() {
    let mut paths = Paths::new("readonly");
    paths.readonly();
    let mut builder = Builder::new("checkpoint one");
    let dir = pack_cache::ensure(&paths.model, &paths.root, &builder.identity.clone(), &mut builder).unwrap();
    assert!(dir.starts_with(&paths.root));
    let reused =
        pack_cache::ensure(&paths.model, &paths.root, &builder.identity.clone(), &mut builder).unwrap();
    assert_eq!(dir, reused);
    assert_eq!(1, builder.calls);
    assert!(!Path::new(&format!("{}/zig-pack", paths.model)).exists());
}

/// Upstream: `pack_cache_test.zig:77`.
#[test]
fn an_interrupted_build_publishes_no_half_pack_and_the_next_open_rebuilds() {
    let paths = Paths::new("interrupted");
    let mut builder = Builder::new("checkpoint one");
    builder.fail = true;
    let final_dir = pack_cache::directory(&paths.root, &builder.identity);
    builder.forbidden_final = Some(final_dir);
    assert_eq!(
        pack_cache::ensure(&paths.model, &paths.root, &builder.identity.clone(), &mut builder),
        Err(Error::Builder("StoppedBuild".into()))
    );
    assert!(!Path::new(&format!("{}/zig-pack", paths.model)).exists());
    for entry in fs::read_dir(&paths.root).unwrap() {
        let entry = entry.unwrap();
        assert!(!entry.file_type().unwrap().is_dir());
    }
    builder.fail = false;
    builder.forbidden_final = None;
    let dir = pack_cache::ensure(&paths.model, &paths.root, &builder.identity.clone(), &mut builder).unwrap();
    assert!(pack_io::pack_ready(
        &format!("{dir}/pack.safetensors"),
        &builder.identity
    ));
}

/// Upstream: `pack_cache_test.zig:111`.
#[test]
fn a_checkpoint_header_or_size_change_gets_a_new_immutable_pack_directory() {
    let paths = Paths::new("changed");
    let old_identity = write_source(&paths.model, b"four");
    let mut builder = Builder::new(&old_identity);
    let first = pack_cache::ensure(&paths.model, &paths.root, &builder.identity.clone(), &mut builder).unwrap();
    let new_identity = write_source(&paths.model, b"changed size");
    builder.identity = new_identity.clone();
    let second =
        pack_cache::ensure(&paths.model, &paths.root, &builder.identity.clone(), &mut builder).unwrap();
    assert_ne!(first, second);
    assert_eq!(
        pack_cache::ready(&first, &old_identity),
        Ok(true)
    );
    assert_eq!(pack_cache::ready(&second, &new_identity), Ok(true));
}

/// Upstream: `pack_cache_test.zig:131`.
#[test]
fn matching_complete_legacy_packs_are_read_without_creating_a_writable_cache() {
    let mut paths = Paths::new("legacy");
    fs::create_dir_all(format!("{}/zig-pack", paths.model)).unwrap();
    let legacy = format!("{}/zig-pack", paths.model);
    let mut builder = Builder::new("checkpoint one");
    builder.build(&paths.model, &legacy, "").unwrap();
    paths.readonly();
    builder.fail = true;
    let dir = pack_cache::ensure(&paths.model, &paths.root, &builder.identity.clone(), &mut builder).unwrap();
    assert_eq!(legacy, dir);
    assert_eq!(1, builder.calls);
    assert!(!Path::new(&paths.root).exists());
}

/// Upstream: `pack_cache_test.zig:153`.
#[test]
fn incomplete_and_mismatched_legacy_packs_remain_untouched_and_rebuild_outside_the_model() {
    let paths = Paths::new("legacy-bad");
    fs::create_dir_all(format!("{}/zig-pack", paths.model)).unwrap();
    let legacy = format!("{}/zig-pack", paths.model);
    let mut old_builder = Builder::new("old checkpoint");
    old_builder
        .build(&paths.model, &legacy, "")
        .unwrap();
    fs::remove_file(format!("{legacy}/pack_mtp_mlx.safetensors")).unwrap();
    let mut builder = Builder::new("new checkpoint");
    let dir = pack_cache::ensure(&paths.model, &paths.root, &builder.identity.clone(), &mut builder).unwrap();
    assert!(dir.starts_with(&paths.root));
    assert!(pack_io::packs_ready(&legacy, "old checkpoint"));
    assert!(!Path::new(&format!("{legacy}/pack_mtp_mlx.safetensors")).exists());
}

/// Upstream: `pack_cache_test.zig:172`.
#[test]
fn cache_admission_rejects_malformed_or_unmarked_metadata_and_a_truncated_tensor_body() {
    let paths = Paths::new("admission");
    let headers = [
        "[]",
        "{\"__metadata__\":[],\"w\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[0,4]}}",
        "{\"w\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[0,4]}}",
        "{\"__metadata__\":{\"tf_source\":\"checkpoint\"},\"w\":{\"dtype\":\"U8\",\"shape\":[5],\"data_offsets\":[0,5]}}",
    ];
    let path = paths.base.join("pack");
    let path_str = path.to_string_lossy().into_owned();
    for head in headers {
        let mut image = Vec::new();
        image.extend_from_slice(&(head.len() as u64).to_le_bytes());
        image.extend_from_slice(head.as_bytes());
        image.extend_from_slice(&[0u8; 4]);
        fs::write(&path, &image).unwrap();
        assert!(!pack_io::pack_ready(&path_str, "checkpoint"));
    }
}

/// Upstream: `pack_cache_test.zig:196`.
#[test]
fn an_incomplete_cache_build_is_refused_and_only_owned_stale_temporary_directories_are_removed() {
    let paths = Paths::new("stale");
    fs::create_dir_all(&paths.root).unwrap();
    let dir = pack_cache::directory(&paths.root, "checkpoint one");
    let stale = format!("{dir}.part-00000000000000000000000000000000");
    let foreign = format!("{dir}.part-unowned");
    fs::create_dir_all(&stale).unwrap();
    fs::create_dir_all(&foreign).unwrap();
    fs::write(format!("{stale}/draft_vocab.txt"), "interrupted").unwrap();
    struct Incomplete;
    impl PackBuilder for Incomplete {
        fn build(&mut self, _: &str, _: &str, _: &str) -> Result<(), Error> {
            Ok(())
        }
    }
    let mut incomplete = Incomplete;
    assert_eq!(
        pack_cache::ensure(&paths.model, &paths.root, "checkpoint one", &mut incomplete),
        Err(Error::IncompletePackBuild)
    );
    assert!(!Path::new(&stale).exists());
    assert!(!Path::new(&dir).exists());
    assert!(Path::new(&foreign).exists());
}

/// Upstream: `pack_cache_test.zig:222`.
#[test]
fn a_truncated_current_cache_is_rebuilt_under_its_identity_without_reusing_a_partial_file() {
    let paths = Paths::new("truncated");
    let mut builder = Builder::new("checkpoint one");
    let first = pack_cache::ensure(&paths.model, &paths.root, &builder.identity.clone(), &mut builder).unwrap();
    fs::write(format!("{first}/pack_mtp_mlx.safetensors"), "partial").unwrap();
    let second =
        pack_cache::ensure(&paths.model, &paths.root, &builder.identity.clone(), &mut builder).unwrap();
    assert_eq!(first, second);
    assert_eq!(2, builder.calls);
    assert_eq!(pack_cache::ready(&second, &builder.identity), Ok(true));
}

struct SharedBuilder(Arc<Mutex<Builder>>);

impl PackBuilder for SharedBuilder {
    fn build(&mut self, model: &str, dir: &str, vocab: &str) -> Result<(), Error> {
        self.0.lock().unwrap().build(model, dir, vocab)
    }
}

/// Upstream: `pack_cache_test.zig:240`.
#[test]
fn concurrent_cache_builders_publish_one_complete_directory() {
    let paths = Paths::new("concurrent");
    let builder = Arc::new(Mutex::new(Builder::new("checkpoint one")));
    let barrier = Arc::new(Barrier::new(2));
    let model = paths.model.clone();
    let root = paths.root.clone();
    let mut handles = Vec::new();
    for _ in 0..2 {
        let shared = SharedBuilder(Arc::clone(&builder));
        let barrier = Arc::clone(&barrier);
        let model = model.clone();
        let root = root.clone();
        handles.push(std::thread::spawn(move || {
            let mut shared = shared;
            barrier.wait();
            let dir = pack_cache::ensure(&model, &root, "checkpoint one", &mut shared)?;
            Ok::<String, Error>(dir)
        }));
    }
    let mut dirs = Vec::new();
    for handle in handles {
        dirs.push(handle.join().unwrap().unwrap());
    }
    assert_eq!(dirs[0], dirs[1]);
    assert_eq!(1, builder.lock().unwrap().calls);
    assert_eq!(pack_cache::ready(&dirs[0], "checkpoint one"), Ok(true));
}

/// Upstream: `pack_cache_test.zig:278`.
#[test]
fn cache_readiness_reads_bounded_metadata_rather_than_copying_the_weight_body() {
    let paths = Paths::new("bounded");
    let body_len: u64 = 64 << 20;
    let header = "{\"__metadata__\":{\"tf_source\":\"checkpoint\"},\"w\":{\"dtype\":\"U8\",\"shape\":[67108864],\"data_offsets\":[0,67108864]}}";
    let path = paths.base.join("sparse-pack");
    let mut file = fs::File::create(&path).unwrap();
    use std::io::Write;
    file.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
    file.write_all(header.as_bytes()).unwrap();
    file.set_len(8 + header.len() as u64 + body_len).unwrap();
    assert!(pack_io::pack_ready(path.to_str().unwrap(), "checkpoint"));
}

/// Upstream: `pack_cache_test.zig:299`.
#[test]
fn packs_cached_or_left_in_the_model_folder_under_the_format_less_identity_are_rebuilt_never_reused() {
    let paths = Paths::new("formatless");
    let h = pack_io::hash_bytes(b"index");
    let shards = [pack_io::ShardId {
        name: "model-00001-of-00001.safetensors".into(),
        size: 4,
        header_sha256: h,
        ..Default::default()
    }];
    let current = pack_io::identity_string_v5(Some(h), Some(h), &shards);
    // the earlier format-less identity: no format line and no config line
    let old = pack_io::identity_string(None, &shards);
    assert!(old.starts_with("index absent\n"));
    let mut stale = Builder::new(&old);
    let old_dir = pack_cache::ensure(&paths.model, &paths.root, &old, &mut stale).unwrap();
    fs::create_dir_all(format!("{}/zig-pack", paths.model)).unwrap();
    let legacy = format!("{}/zig-pack", paths.model);
    let mut stale_direct = Builder::new(&old);
    stale_direct.build(&paths.model, &legacy, "").unwrap();
    let mut builder = Builder::new(&current);
    let dir = pack_cache::ensure(&paths.model, &paths.root, &current, &mut builder).unwrap();
    assert_eq!(1, builder.calls);
    assert_ne!(old_dir, dir);
    assert_ne!(legacy, dir);
}

/// Upstream: `pack_cache_test.zig:324`.
#[test]
fn flash_next_memory_metadata_route_lookup_is_read_only_validates_identities_and_skips_existing_pack_construction() {
    let paths = Paths::new("route");
    let identity = pack_io::source_identity_v5(&paths.model).unwrap();
    let home = paths.base.to_string_lossy().into_owned();
    let cold = pack_route::plan(&paths.model, None, &home).unwrap();
    assert!(cold.needs_build && cold.dir.is_none());
    assert!(!Path::new(cold.root.as_ref().unwrap()).exists());
    let legacy = format!("{}/zig-pack", paths.model);
    fs::create_dir_all(&legacy).unwrap();
    let mut builder = Builder::new(&identity);
    builder.build(&paths.model, &legacy, "unused").unwrap();
    let hit = pack_route::plan(&paths.model, None, &home).unwrap();
    assert!(!hit.needs_build);
    assert_eq!(Some(legacy.clone()), hit.dir);
    let supplied = pack_route::plan(&paths.model, Some(&legacy), &home).unwrap();
    assert!(!supplied.needs_build && supplied.root.is_none());
    fs::write(format!("{}/config.json", paths.model), "{\"changed\":true}").unwrap();
    assert!(matches!(
        pack_route::plan(&paths.model, Some(&legacy), &home),
        Err(Error::Pack(pack_io::PackError::PackSourceMismatch))
    ));
    let changed = pack_route::plan(&paths.model, None, &home).unwrap();
    assert!(changed.needs_build);
    assert_eq!(1, builder.calls);
}

/// Upstream: `pack_cache_test.zig:360`.
#[test]
fn known_source_content_strengthens_cache_readiness_independently_of_the_supplied_metadata_key() {
    let recorded = "flashnext pack 5\nindex cached\nshard a 4 header\npayload verified-a\n";
    let warm = "flashnext pack 5\nindex current\nshard a 4 header\npayload verified-a\n";
    let changed = "flashnext pack 5\nindex current\nshard a 4 header\npayload verified-b\n";
    assert!(pack_source_binding::matches_known(recorded, warm));
    assert!(!pack_source_binding::matches(recorded, warm));
    assert!(!pack_source_binding::matches_known(recorded, changed));
    assert!(!pack_source_binding::matches_known("shard a 4 header\n", warm));
    assert!(pack_source_binding::matches_known(recorded, "shard a 4 header\n"));
}

struct TextOnlyBuilder {
    identity: String,
    calls: usize,
}

impl PackBuilder for TextOnlyBuilder {
    fn build(&mut self, _model: &str, dir: &str, _vocab: &str) -> Result<(), Error> {
        self.calls += 1;
        for name in ["pack.safetensors", "pack_mlx.safetensors"] {
            let mut out = pack_io::Out::init();
            out.put("weights", "U8", &[4], b"test".to_vec());
            let path = format!("{dir}/{name}");
            out.write(&path, &self.identity).map_err(Error::Pack)?;
        }
        Ok(())
    }

    fn has_mtp(&self) -> bool {
        false
    }
}

/// Upstream: `pack_cache_test.zig:390`.
#[test]
fn text_only_pack_cache_builds_and_hits_two_file_entries_without_requiring_pack_mtp_mlx() {
    let paths = Paths::new("text-only");
    let identity = pack_io::source_identity_v5(&paths.model).unwrap();
    let mut builder = TextOnlyBuilder {
        identity: identity.clone(),
        calls: 0,
    };
    let dir = pack_cache::ensure(&paths.model, &paths.root, &identity, &mut builder).unwrap();
    assert_eq!(1, builder.calls);
    assert_eq!(pack_cache::ready_for(&dir, &identity, false), Ok(true));
    assert_eq!(pack_cache::ready_for(&dir, &identity, true), Ok(false));
    let reused =
        pack_cache::ensure(&paths.model, &paths.root, &identity, &mut builder).unwrap();
    assert_eq!(dir, reused);
    assert_eq!(1, builder.calls);
    let home = paths.base.to_string_lossy().into_owned();
    let cache_dir = pack_cache::default_root(&home).unwrap();
    let dir2 = pack_cache::ensure_for(
        &paths.model,
        &cache_dir,
        &identity,
        false,
        &mut builder,
    )
    .unwrap();
    assert!(dir2.starts_with(&cache_dir));
    let hit_no_mtp = pack_route::plan_for(&paths.model, None, &home, false).unwrap();
    assert!(!hit_no_mtp.needs_build);
    let miss_with_mtp = pack_route::plan_for(&paths.model, None, &home, true).unwrap();
    assert!(miss_with_mtp.needs_build);
}
