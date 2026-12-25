//! The execution witness's Metal path: Qwen3.5-2B, one Mac, MLX affine 4-bit, text only, every weight byte.
//!
//! Port of `zig/src/native/metal_witness.zig` (105 lines) and its device-free
//! tests (`metal_witness_test.zig`, 5 walks). The Metal device is a real
//! `Device` in `bind`, while tests give its facts directly through `set`.

use tensorfold_core::disk_identity::Profile;
use tensorfold_core::weights_witness::{self, Wanted, WitnessBackend};
use tensorfold_engine::open::Open;
use tensorfold_metal::{CompileOptions, Device};
use tensorfold_core::sha2::{Digest, Sha256};
use std::path::Path;

/// The one geometry `q.config` admits: the 2B, every module affine 4-bit in groups of 64, text only.
///
/// Upstream: `metal_witness.zig:12  pub const path`.
pub const PATH: &str = "qwen3_5-2b/metal/tp1/mlx-q4g64/text";

fn wanted_open<'a>(o: &'a Open<'a>) -> Wanted<'a> {
    Wanted {
        execution_witness: o.execution_witness,
        tp: o.tp,
        vision: o.vision.is_some(),
        glp: o.glp.is_some(),
        slide: o.slide,
        record: o.record.is_some(),
        learn: o.learn.is_some(),
        recall: o.recall,
        mtp_drafts: o.mtp_drafts,
        drafter: o.drafter,
    }
}

/// Whether `o` may take the path before the weights load: the flag, one Mac, text, nothing learned or drafted.
///
/// Upstream: `metal_witness.zig:15  pub const wanted`.
#[must_use]
pub fn wanted(o: &Open<'_>) -> bool {
    weights_witness::wanted(&wanted_open(o))
}

/// What the Metal path binds beside the weights: the kernels, how this OS compiles them, the GPU, the profile.
///
/// Upstream: `metal_witness.zig:18  pub const Metal`.
pub struct Metal {
    pub kernels: [u8; 32],
    pub device: String,
    pub tensor_units: bool,
    pub compile: [u64; 3],
    pub profile: Profile<'static>,
    pub words: [u64; 5],
}

impl Default for Metal {
    fn default() -> Metal {
        Metal {
            kernels: [0; 32],
            device: String::new(),
            tensor_units: false,
            compile: [0; 3],
            profile: Profile::new("qwen3_5", "metal"),
            words: [0; 5],
        }
    }
}

impl WitnessBackend for Metal {
    const DOMAIN: &'static str = "tensorfold metal engine witness v1";

    fn stamp(&mut self, _paths: &mut Vec<std::path::PathBuf>) {}

    fn keep(&mut self, h: &mut Sha256) {
        weights_witness::field(h, &self.kernels);
        for v in self.compile {
            weights_witness::field(h, &v.to_ne_bytes());
        }
        tensorfold_core::disk_identity::machine(h, &self.device);
        weights_witness::field(h, &[u8::from(self.tensor_units)]);
        tensorfold_core::disk_identity::profile(h, &self.profile);
    }

    fn tail(&self) -> Vec<u8> {
        self.words.iter().flat_map(|v| v.to_ne_bytes()).collect()
    }
}

/// One engine's attestation: stamps from before its load, facts from after it, the hash once the server is ready.
pub type Witness = weights_witness::Witness<Metal>;

/// Stamps config.json, the index and every shard it names, before the load.
///
/// Upstream: `metal_witness.zig:55  pub fn open`.
///
/// # Errors
/// Unreadable stamped files, a malformed index, or unindexed extra shards.
pub fn open(dir: &Path) -> Result<Witness, weights_witness::Error> {
    weights_witness::Witness::open(dir, Metal::default())
}

/// `open`, or when a file cannot be stamped a witness that reads hash_failed; only OutOfMemory fails the load.
///
/// Upstream: `metal_witness.zig:60  pub fn openOrFailed`.
pub fn open_or_failed(dir: &Path) -> Witness {
    weights_witness::Witness::open_or_failed(dir, Metal::default())
}

/// Every library `q.kernels.load` compiles: its source, its functions in pipeline order and a projection's tile.
///
/// Upstream: `metal_witness.zig:65  pub fn kernels`.
#[must_use]
pub fn kernels() -> [u8; 32] {
    let mut h = Sha256::new();
    for l in crate::kernels::libraries() {
        weights_witness::field(&mut h, l.source.as_bytes());
        for f in &l.functions {
            weights_witness::field(&mut h, f.as_bytes());
        }
        let tile = [l.columns, l.threads];
        for v in tile {
            weights_witness::field(&mut h, &v.to_ne_bytes());
        }
    }
    h.finalize().into()
}

/// After the load: the kernels, this Mac's GPU and compile options, and the served shape; false: no memory for them.
///
/// Upstream: `metal_witness.zig:76  pub fn bind`.
pub fn bind(w: &mut Witness, device: &Device, words: [u64; 5]) -> bool {
    let o: CompileOptions = crate::kernels::options();
    let compile = [
        o.math_mode as u64,
        o.math_functions as u64,
        o.language as u64,
    ];
    let name = device.name();
    set(w, kernels(), &name, device.tensor_units(), compile, words);
    true
}

/// The facts `bind` reads from the binary and the Mac, given directly.
///
/// Upstream: `metal_witness.zig:85  pub fn set`.
pub fn set(
    w: &mut Witness,
    kernel_digest: [u8; 32],
    device: &str,
    tensor_units: bool,
    compile: [u64; 3],
    words: [u64; 5],
) {
    let _ = PATH;
    w.path = Some(PATH);
    w.backend.kernels = kernel_digest;
    w.backend.device = device.to_string();
    w.backend.tensor_units = tensor_units;
    w.backend.compile = compile;
    w.backend.words = words;
}

/// The witness the load took onto the path, or null (no memory for the facts: unsupported_path).
///
/// Upstream: `metal_witness.zig:98  pub fn bound`.
pub fn bound<'a>(
    w: Option<&'a mut Witness>,
    device: &Device,
    words: [u64; 5],
) -> Option<&'a mut Witness> {
    let x = w?;
    if bind(x, device, words) { Some(x) } else { None }
}

/// A witness the host did not adopt (a refusal or failure after `open`), freed.
///
/// Upstream: `metal_witness.zig:104  pub const release`.
pub fn release(w: Option<Witness>) {
    weights_witness::Witness::release(w);
}

/// `Info.witness` for an adopted witness on its path; null otherwise (unsupported_path).
///
/// Upstream: `metal_witness.zig:107  pub const source`.
pub fn source(w: Option<&Witness>) -> Option<&Witness> {
    weights_witness::Witness::source_of(w)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicI8, Ordering};
    use tensorfold_core::engine_witness::{Facts, Reason};
    use tensorfold_core::profile::{Class, Entry, Switch, Syntax};
    use tensorfold_engine::open::Open;

    static ENV_VALUE: AtomicI8 = AtomicI8::new(0); // -1 unset, 0 none, 1 "1"
    fn env_read(_: &str) -> Option<String> {
        match ENV_VALUE.load(Ordering::SeqCst) {
            1 => Some("1".into()),
            _ => None,
        }
    }

    static ROW: Entry = Entry {
        id: Switch::TfQwenKvPagesAll,
        members: None,
        scopes: None,
        report_values: None,
        redact: false,
        families: &["qwen3_5"],
        backend: "metal",
        class: Class::Arithmetic,
        effect: "test arithmetic",
        evidence: "test fixture",
        syntax: Syntax::One,
        stable: None,
        on_with: None,
    };

    struct TempDir {
        root: PathBuf,
    }

    impl TempDir {
        fn new(tag: &str) -> TempDir {
            static NEXT: std::sync::atomic::AtomicUsize =
                std::sync::atomic::AtomicUsize::new(0);
            let root = std::env::temp_dir().join(format!(
                "tf-metal-witness-{}-{}-{tag}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            let _ = std::fs::remove_dir_all(&root);
            std::fs::create_dir_all(&root).unwrap();
            TempDir { root }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.root);
        }
    }

    struct Checkpoint {
        tmp: TempDir,
    }

    impl Checkpoint {
        fn init(size: usize) -> Checkpoint {
            let tmp = TempDir::new("ckpt");
            std::fs::write(tmp.root.join("config.json"), r#"{"model_type":"qwen3_5"}"#).unwrap();
            let c = Checkpoint { tmp };
            c.shard(size, 0, None);
            c
        }

        fn shard(&self, size: usize, at: usize, byte: Option<u8>) {
            let path = self.tmp.root.join("model.safetensors");
            let before = std::fs::metadata(&path)
                .ok()
                .and_then(|m| m.modified().ok());
            let header = format!(
                "{{\"w\":{{\"dtype\":\"U8\",\"shape\":[{size}],\"data_offsets\":[0,{size}]}}}}"
            );
            let mut bytes = Vec::with_capacity(8 + header.len() + size);
            bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
            bytes.extend_from_slice(header.as_bytes());
            bytes.resize(8 + header.len() + size, 0x11);
            if let Some(b) = byte {
                bytes[8 + header.len() + at] = b;
            }
            std::fs::write(&path, &bytes).unwrap();
            if let Some(before) = before {
                let f = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
                f.set_modified(before + std::time::Duration::from_secs(1)).unwrap();
            }
        }

        fn dir(&self) -> &Path {
            &self.tmp.root
        }
    }

    #[derive(Clone)]
    struct Mac {
        kernels: [u8; 32],
        device: &'static str,
        tensor_units: bool,
        compile: [u64; 3],
        words: [u64; 5],
    }

    impl Default for Mac {
        fn default() -> Mac {
            Mac {
                kernels: [0x4b; 32],
                device: "Apple M1 Max",
                tensor_units: false,
                compile: [0, 1, 0x40000],
                words: [4096, 8, 128, 4, 0],
            }
        }
    }

    fn opened(dir: &Path, mac: Mac) -> Witness {
        let mut w = open(dir).unwrap();
        set(
            &mut w,
            mac.kernels,
            mac.device,
            mac.tensor_units,
            mac.compile,
            mac.words,
        );
        w.backend.profile = Profile {
            family: "qwen3_5",
            backend: "metal",
            entries: std::slice::from_ref(&ROW),
            environment: env_read,
        };
        w
    }

    fn settle(w: &mut Witness) -> Facts {
        w.wait();
        w.facts()
    }

    /// Upstream: `metal_witness_test.zig` "execution witness: the Metal path wants the flag, one Mac, text and nothing learned, drafted or recorded".
    #[test]
    fn the_metal_path_wants_the_flag_one_mac_text_and_nothing_learned_drafted_or_recorded() {
        let mut on = Open::new(std::path::Path::new("m"), "qwen3_5");
        on.execution_witness = true;
        assert!(wanted(&on));
        let off = Open::new(std::path::Path::new("m"), "qwen3_5");
        assert!(!wanted(&off));
        type OpMut = for<'a> fn(&mut Open<'a>);
        let variants: [OpMut; 8] = [
            |o| o.tp = 2,
            |o| o.vision = Some(tensorfold_engine::VisionOpen::default()),
            |o| o.learn = Some("x"),
            |o| o.drafter = Some("d"),
            |o| o.slide = true,
            |o| o.record = Some("r"),
            |o| o.recall = true,
            |o| o.mtp_drafts = Some(2),
        ];
        for change in variants {
            let mut o = Open::new(std::path::Path::new("m"), "qwen3_5");
            o.execution_witness = true;
            change(&mut o);
            assert!(!wanted(&o));
        }
    }

    /// Upstream: `metal_witness_test.zig` "execution witness: the Metal kernel identity covers every pipeline the load compiles, in one stable digest".
    #[test]
    fn the_metal_kernel_identity_covers_every_pipeline_the_load_compiles_in_one_stable_digest() {
        let functions: usize = crate::kernels::libraries()
            .iter()
            .map(|l| l.functions.len())
            .sum();
        assert_eq!(functions, crate::kernels::TOTAL);
        assert_eq!(kernels(), kernels());
    }

    /// Upstream: `metal_witness_test.zig` "execution witness: a Metal shard rewrite, the kernels, the GPU, the compile options, the shape and the profile change the digest".
    #[test]
    fn a_metal_shard_rewrite_the_kernels_the_gpu_the_compile_options_the_shape_and_the_profile_change_the_digest() {
        let c = Checkpoint::init(1 << 20);
        ENV_VALUE.store(-1, Ordering::SeqCst);
        let mut first = opened(c.dir(), Mac::default());
        let base = first.digest().unwrap();
        assert_eq!(base, first.digest().unwrap());
        let variants = [
            Mac { kernels: [0x4c; 32], ..Mac::default() },
            Mac { device: "Apple M5 Max", ..Mac::default() },
            Mac { tensor_units: true, ..Mac::default() },
            Mac { compile: [0, 1, 0x40001], ..Mac::default() },
            Mac { words: [4096, 8, 128, 1, 0], ..Mac::default() },
            Mac { words: [4096, 8, 128, 4, 1], ..Mac::default() },
        ];
        for mac in variants {
            let mut other = opened(c.dir(), mac);
            assert_ne!(base, other.digest().unwrap());
        }
        ENV_VALUE.store(1, Ordering::SeqCst);
        assert_ne!(base, first.digest().unwrap());
        ENV_VALUE.store(-1, Ordering::SeqCst);
        c.shard(1 << 20, 700_000, Some(0x12)); // one byte deep in the payload, same size, same header
        assert!(matches!(first.digest(), Err(weights_witness::Error::FilesChanged)));
        let mut reloaded = opened(c.dir(), Mac::default());
        assert_ne!(base, reloaded.digest().unwrap());
        let _ = settle(&mut reloaded);
    }

    /// Upstream: `metal_witness_test.zig` "execution witness: a Metal engine reads known on its path once begun, a reload hashes again, a moved shard reads files_changed".
    #[test]
    fn a_metal_engine_reads_known_on_its_path_once_begun_a_reload_hashes_again_a_moved_shard_reads_files_changed() {
        let c = Checkpoint::init(4096);
        let mut startup = opened(c.dir(), Mac::default());
        assert_eq!(startup.facts(), Facts::Pending);
        startup.start();
        let first = match settle(&mut startup) {
            Facts::Known(k) => k,
            other => panic!("expected known, got {other:?}"),
        };
        assert_eq!(first.path, "qwen3_5-2b/metal/tp1/mlx-q4g64/text");
        let mut reloaded = opened(c.dir(), Mac::default());
        assert_eq!(reloaded.facts(), Facts::Pending);
        reloaded.start();
        let second = match settle(&mut reloaded) {
            Facts::Known(k) => k,
            other => panic!("expected known, got {other:?}"),
        };
        assert_eq!(first.digest, second.digest);
        let mut moved = opened(c.dir(), Mac::default());
        c.shard(4096, 10, Some(0x13));
        moved.start();
        assert_eq!(settle(&mut moved), Facts::Unknown(Reason::FilesChanged));
    }

    /// Upstream: `metal_witness_test.zig` "execution witness: Metal files that cannot be stamped read hash_failed and the load goes on".
    #[test]
    fn metal_files_that_cannot_be_stamped_read_hash_failed_and_the_load_goes_on() {
        let c = Checkpoint::init(4096);
        std::fs::write(c.dir().join("model.safetensors.index.json"), "{").unwrap();
        assert!(open(c.dir()).is_err());
        let mut w = open_or_failed(c.dir());
        let mac = Mac::default();
        set(&mut w, mac.kernels, mac.device, mac.tensor_units, mac.compile, mac.words);
        w.start();
        assert_eq!(settle(&mut w), Facts::Unknown(Reason::HashFailed));
        assert!(source(None).is_none());
    }
}
