//! The execution witness's server parts: the running binary, the text files
//! as loaded, preparation and environment.
//!
//! Port of `zig/src/server/witness_parts.zig` (178 lines). The safe port
//! keeps the open binary handle and its `digest_key::Key`, replaces Zig's
//! `std.Io` with synchronous `std::fs` and the environment map with a
//! `HashMap`, and shares the length-prefixed `field` helper with
//! [`crate::witness`].

use crate::qwen4_release_assets;
use serde_json::Value;
use sha2::{Digest as _, Sha256};
use std::collections::HashMap;
use std::fs::File;
#[cfg(not(unix))]
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use tensorfold_core::digest_key::Key;

/// Set at shutdown: a hash in progress ends at its next block with
/// `Stopped`.
///
/// Upstream: `witness_parts.zig:13  pub const Stop`.
pub type Stop = AtomicBool;

/// Why a witness part could not be stamped or digested.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WitnessError {
    FilesChanged,
    Stopped,
    Io,
    FileTooLarge,
    /// The pinned-release asset probe refused with its error name.
    Release(String),
}

impl std::fmt::Display for WitnessError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WitnessError::FilesChanged => f.write_str("FilesChanged"),
            WitnessError::Stopped => f.write_str("Stopped"),
            WitnessError::Io => f.write_str("Io"),
            WitnessError::FileTooLarge => f.write_str("FileTooLarge"),
            WitnessError::Release(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for WitnessError {}

/// Hash an open file from offset zero in bounded blocks, stopping when the
/// shutdown flag is raised. The file's descriptor identity and stamps are
/// checked by the caller before and after.
fn hash_file(
    file: &File,
    maximum: u64,
    stop: Option<&Stop>,
) -> Result<[u8; 32], WitnessError> {
    let size = file.metadata().map_err(|_| WitnessError::Io)?.len();
    if size > maximum {
        return Err(WitnessError::FileTooLarge);
    }
    let mut h = Sha256::new();
    let mut buf = [0u8; 32768];
    let mut at: u64 = 0;
    while at < size {
        if stop.is_some_and(|s| s.load(Ordering::Acquire)) {
            return Err(WitnessError::Stopped);
        }
        let want = (buf.len() as u64).min(size - at) as usize;
        #[cfg(unix)]
        let n = {
            use std::os::unix::fs::FileExt;
            file.read_at(&mut buf[..want], at).map_err(|_| WitnessError::Io)?
        };
        #[cfg(not(unix))]
        let n = {
            use std::io::{Seek, SeekFrom};
            let mut cloned = file.try_clone().map_err(|_| WitnessError::Io)?;
            cloned
                .seek(SeekFrom::Start(at))
                .map_err(|_| WitnessError::Io)?;
            cloned
                .read(&mut buf[..want])
                .map_err(|_| WitnessError::Io)?
        };
        if n == 0 {
            return Err(WitnessError::FilesChanged);
        }
        h.update(&buf[..n]);
        at += n as u64;
    }
    Ok(h.finalize().into())
}

/// The running executable, held open from startup: its open inode stays the
/// running code if its path is replaced.
///
/// Upstream: `witness_parts.zig:16  pub const Binary`.
pub struct Binary {
    pub file: File,
    pub key: Key,
}

impl Binary {
    /// Linux's `/proc/self/exe` names the running inode; elsewhere the path
    /// the process was started from.
    ///
    /// Upstream: `witness_parts.zig:21  pub fn openRunning`.
    pub fn open_running() -> Result<Binary, WitnessError> {
        #[cfg(target_os = "linux")]
        {
            Binary::open_path(Path::new("/proc/self/exe"))
        }
        #[cfg(not(target_os = "linux"))]
        {
            let path = std::env::current_exe().map_err(|_| WitnessError::Io)?;
            Binary::open_path(&path)
        }
    }

    /// Upstream: `witness_parts.zig:29  pub fn openPath`.
    pub fn open_path(path: &Path) -> Result<Binary, WitnessError> {
        let file = File::open(path).map_err(|_| WitnessError::Io)?;
        let key = Key::of(&file).map_err(|_| WitnessError::Io)?;
        Ok(Binary { file, key })
    }

    /// Upstream: `witness_parts.zig:36  pub fn close` (Rust's drop).
    pub fn close(self) {
        drop(self);
    }

    /// The file's plain SHA-256, with the stamps taken at open unchanged
    /// before and after the read (else `FilesChanged`).
    ///
    /// Upstream: `witness_parts.zig:40  pub fn digest`.
    pub fn digest(&self, stop: Option<&Stop>) -> Result<[u8; 32], WitnessError> {
        let now = Key::of(&self.file).map_err(|_| WitnessError::Io)?;
        if !Key::equal(self.key, now) {
            return Err(WitnessError::FilesChanged);
        }
        let bytes = hash_file(&self.file, 1 << 31, stop)?;
        let after = Key::of(&self.file).map_err(|_| WitnessError::Io)?;
        if !Key::equal(self.key, after) {
            return Err(WitnessError::FilesChanged);
        }
        Ok(bytes)
    }
}

/// Every file a checkpoint's text load may read (tokenizer, template,
/// special tokens, EOS); absent ones count too.
///
/// Upstream: `witness_parts.zig:49  pub const text_files`.
pub const TEXT_FILES: [&str; 11] = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "generation_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "chat_template.json",
    "tokenizer.model",
    "vocab.json",
    "merges.txt",
    "joint_head_config.json",
];

fn key_of(path: &Path) -> Result<Option<Key>, WitnessError> {
    match File::open(path) {
        Ok(file) => Key::of(&file).map(Some).map_err(|_| WitnessError::Io),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(_) => Err(WitnessError::Io),
    }
}

/// The text files' stamps from before the load reads them; `digest` hashes
/// them later only if no stamp moved.
///
/// Upstream: `witness_parts.zig:52  pub const Text`.
pub struct Text {
    labels: Vec<String>,
    paths: Vec<PathBuf>,
    keys: Vec<Option<Key>>,
}

impl Text {
    /// Stamps each file before the text load; `override_path` is
    /// `--chat-template`'s file, labelled as the flag.
    ///
    /// Upstream: `witness_parts.zig:59  pub fn stamp`.
    pub fn stamp(dir: &Path, override_path: Option<&Path>) -> Result<Text, WitnessError> {
        let release = match qwen4_release_assets::witness_files(dir) {
            Ok(files) => files,
            Err(e) => return Err(WitnessError::Release(e.to_string())),
        };
        let extra = release.as_ref().map_or(0, |r| r.labels.len());
        let total = TEXT_FILES.len() + extra + usize::from(override_path.is_some());
        let mut labels = Vec::with_capacity(total);
        let mut paths = Vec::with_capacity(total);
        for name in TEXT_FILES {
            labels.push(name.to_string());
            paths.push(dir.join(name));
        }
        if let Some(r) = release {
            for label in r.labels {
                labels.push(label.to_string());
            }
            paths.extend(r.paths);
        }
        if let Some(path) = override_path {
            labels.push("--chat-template".to_string());
            paths.push(path.to_path_buf());
        }
        let mut keys = Vec::with_capacity(total);
        for path in &paths {
            keys.push(key_of(path)?);
        }
        Ok(Text {
            labels,
            paths,
            keys,
        })
    }

    /// Upstream: `witness_parts.zig:86  pub fn deinit` (Rust's drop).
    pub fn deinit(self) {
        drop(self);
    }

    /// Each file's label and bytes (or its absence), when every stamp still
    /// equals the one taken before the load.
    ///
    /// Upstream: `witness_parts.zig:91  pub fn digest`.
    pub fn digest(&self, stop: Option<&Stop>) -> Result<[u8; 32], WitnessError> {
        let mut h = Sha256::new();
        h.update(b"text-v1");
        for ((label, path), want) in self.labels.iter().zip(&self.paths).zip(&self.keys) {
            crate::witness::field(&mut h, label.as_bytes());
            let Some(expected) = want else {
                if key_of(path)?.is_some() {
                    return Err(WitnessError::FilesChanged);
                }
                crate::witness::field(&mut h, b"absent");
                continue;
            };
            let file = File::open(path).map_err(|_| WitnessError::FilesChanged)?;
            let now = Key::of(&file).map_err(|_| WitnessError::Io)?;
            if !Key::equal(*expected, now) {
                return Err(WitnessError::FilesChanged);
            }
            let bytes = hash_file(&file, 1 << 30, stop)?;
            let after = Key::of(&file).map_err(|_| WitnessError::Io)?;
            if !Key::equal(*expected, after) {
                return Err(WitnessError::FilesChanged);
            }
            crate::witness::field(&mut h, &bytes);
        }
        Ok(h.finalize().into())
    }
}

/// What shapes a request before the engine: the server's defaults, and the
/// template and EOS the text resolved. The safe port passes the fields
/// explicitly instead of a `server.Config` handle and a `model_text.Text`
/// vtable, keeping `preparation` host-testable without a running server.
///
/// Upstream: `witness_parts.zig:125  pub fn preparation`.
#[derive(Clone, Copy)]
pub struct Preparation<'a> {
    pub default_max_tokens: i64,
    pub thinking_budget: i64,
    pub thinking_reserve: i64,
    pub seed_salt: i64,
    pub enable_thinking: bool,
    pub loop_guard: bool,
    pub loop_stop: bool,
    pub use_drafts: bool,
    pub prompt_seed: bool,
    pub reasoning_effort: Option<&'a str>,
    pub default_sampling: Option<&'a Value>,
    pub instruct_sampling: Option<&'a Value>,
    pub template_source: &'a str,
    pub eos_ids: &'a [u32],
    pub confidential: bool,
}

/// Hash the server's preparation inputs in upstream's exact field order.
///
/// Upstream: `witness_parts.zig:125  pub fn preparation`.
pub fn preparation(p: &Preparation<'_>) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"preparation-v1");
    for n in [
        p.default_max_tokens,
        p.thinking_budget,
        p.thinking_reserve,
        p.seed_salt,
    ] {
        crate::witness::field(&mut h, n.to_string().as_bytes());
    }
    for f in [
        p.enable_thinking,
        p.loop_guard,
        p.loop_stop,
        p.use_drafts,
        p.prompt_seed,
    ] {
        crate::witness::field(&mut h, if f { b"1" } else { b"0" });
    }
    crate::witness::field(&mut h, p.reasoning_effort.unwrap_or("").as_bytes());
    for v in [p.default_sampling, p.instruct_sampling] {
        let text = v.map_or_else(|| "none".to_string(), crate::json_write::dumps);
        crate::witness::field(&mut h, text.as_bytes());
    }
    crate::witness::field(&mut h, p.template_source.as_bytes());
    let mut eos = Vec::with_capacity(p.eos_ids.len() * 4);
    for id in p.eos_ids {
        eos.extend_from_slice(&id.to_ne_bytes());
    }
    crate::witness::field(&mut h, &eos);
    if p.confidential {
        crate::witness::field(&mut h, b"confidential");
    }
    h.finalize().into()
}

/// Every TF_* and TENSORFOLD_* variable but secrets, sorted by name, as the
/// process started with them.
///
/// Upstream: `witness_parts.zig:143  pub fn environment`.
pub fn environment(env: Option<&HashMap<String, String>>) -> [u8; 32] {
    let mut names: Vec<&str> = Vec::new();
    if let Some(map) = env {
        for name in map.keys() {
            if setting_name(name) && !secret(name) {
                names.push(name);
            }
        }
    }
    names.sort_unstable_by(|a, b| a.as_bytes().cmp(b.as_bytes()));
    let mut h = Sha256::new();
    h.update(b"environment-v1");
    if let Some(map) = env {
        for name in names {
            crate::witness::field(&mut h, name.as_bytes());
            crate::witness::field(&mut h, map[name].as_bytes());
        }
    }
    h.finalize().into()
}

/// Upstream: `witness_parts.zig:161  fn settingName`.
fn setting_name(name: &str) -> bool {
    name.starts_with("TF_") || name.starts_with("TENSORFOLD_")
}

/// Names whose values are credentials or point at them; they never change an
/// execution.
///
/// Upstream: `witness_parts.zig:166  pub fn secret`.
pub fn secret(name: &str) -> bool {
    const TAILS: [&str; 7] = [
        "_API_KEY",
        "_SECRET",
        "_PASSWORD",
        "_TOKEN",
        "_SIGNING_KEY",
        "_SECRET_FILE",
        "_KEY_FILE",
    ];
    TAILS.iter().any(|tail| name.ends_with(tail))
}

/// A length-prefixed field, so no two field lists hash alike.
///
/// Upstream: `witness_parts.zig:173  pub fn field` (shared with
/// `witness.zig:24`; delegates to [`crate::witness::field`]).
pub fn field(h: &mut Sha256, bytes: &[u8]) {
    crate::witness::field(h, bytes);
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::sync::atomic::AtomicUsize;

    static NEXT: AtomicUsize = AtomicUsize::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "tf-witness-parts-{tag}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir");
        dir
    }

    fn sha256(bytes: &[u8]) -> [u8; 32] {
        Sha256::digest(bytes).into()
    }

    /// Port-added: field is a little-endian u64 length followed by the bytes.
    #[test]
    fn field_prefixes_length_little_endian() {
        let mut h = Sha256::new();
        field(&mut h, b"ab");
        let got: [u8; 32] = h.finalize().into();
        let mut want = Sha256::new();
        want.update(2u64.to_le_bytes());
        want.update(b"ab");
        let want: [u8; 32] = want.finalize().into();
        assert_eq!(got, want);
    }

    /// Port-added: binary digest is the file's SHA-256, refuses a changed
    /// open inode and honors the stop flag.
    #[test]
    fn binary_digest_hashes_and_checks_identity_and_stop() {
        let dir = temp_dir("bin");
        let path = dir.join("bin");
        std::fs::write(&path, b"executable bytes").unwrap();
        let bin = Binary::open_path(&path).expect("binary");
        assert_eq!(bin.digest(None).unwrap(), sha256(b"executable bytes"));

        let stop = Stop::new(true);
        assert_eq!(bin.digest(Some(&stop)), Err(WitnessError::Stopped));
        stop.store(false, Ordering::Release);
        assert_eq!(bin.digest(Some(&stop)).unwrap(), sha256(b"executable bytes"));

        std::fs::write(&path, b"executable bytes changed").unwrap();
        assert_eq!(bin.digest(None), Err(WitnessError::FilesChanged));
        bin.close();

        let running = Binary::open_running().expect("running binary");
        assert_eq!(running.digest(None).unwrap().len(), 32);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Port-added: text stamp/digest counts absent files, hashes present
    /// ones, labels the override last and detects additions, edits and stop.
    #[test]
    fn text_digest_covers_present_and_absent_files_and_detects_changes() {
        let dir = temp_dir("text");
        std::fs::write(dir.join("config.json"), b"{}").unwrap();
        std::fs::write(dir.join("vocab.json"), b"{\"a\":1}").unwrap();
        let override_path = dir.join("custom.jinja");
        std::fs::write(&override_path, b"template").unwrap();
        let text = Text::stamp(&dir, Some(&override_path)).expect("stamp");
        assert_eq!(text.labels.len(), TEXT_FILES.len() + 1);
        assert_eq!(text.labels.last().map(String::as_str), Some("--chat-template"));
        let first = text.digest(None).expect("digest");
        assert_eq!(first, text.digest(None).expect("again"));
        // the digest binds the override's bytes
        let plain = Text::stamp(&dir, None).expect("stamp no override");
        assert_ne!(first, plain.digest(None).unwrap());
        // editing a present file refuses
        std::fs::write(dir.join("config.json"), b"{\"x\":1}").unwrap();
        assert_eq!(text.digest(None), Err(WitnessError::FilesChanged));
        // a fresh stamp sees the restored bytes, then adding a previously
        // absent file refuses
        std::fs::write(dir.join("config.json"), b"{}").unwrap();
        let fresh = Text::stamp(&dir, None).expect("fresh stamp");
        let baseline = fresh.digest(None).expect("baseline");
        std::fs::write(dir.join("merges.txt"), b"a b").unwrap();
        assert_eq!(fresh.digest(None), Err(WitnessError::FilesChanged));
        // stop flag ends a hash with Stopped
        let _ = std::fs::remove_file(dir.join("merges.txt"));
        let stopping = Text::stamp(&dir, None).expect("stopping stamp");
        let stop = Stop::new(true);
        assert_eq!(stopping.digest(Some(&stop)), Err(WitnessError::Stopped));
        stop.store(false, Ordering::Release);
        assert_eq!(stopping.digest(Some(&stop)).unwrap(), baseline);
        text.deinit();
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Port-added: preparation binds every field, and confidential only when
    /// on so old digests stay unchanged.
    #[test]
    fn preparation_binds_defaults_template_eos_and_confidential() {
        let sampling = json!({"temperature": 0.7, "top_p": 0.9});
        let base = Preparation {
            default_max_tokens: 4096,
            thinking_budget: 0,
            thinking_reserve: 0,
            seed_salt: 0,
            enable_thinking: true,
            loop_guard: false,
            loop_stop: false,
            use_drafts: true,
            prompt_seed: false,
            reasoning_effort: None,
            default_sampling: Some(&sampling),
            instruct_sampling: None,
            template_source: "{{ messages }}",
            eos_ids: &[151645, 151643],
            confidential: false,
        };
        let digest = preparation(&base);
        assert_eq!(digest, preparation(&base));
        assert_ne!(
            digest,
            preparation(&Preparation {
                confidential: true,
                ..base
            })
        );
        assert_ne!(
            digest,
            preparation(&Preparation {
                template_source: "other",
                ..base
            })
        );
        assert_ne!(
            digest,
            preparation(&Preparation {
                eos_ids: &[151645],
                ..base
            })
        );
        assert_ne!(
            digest,
            preparation(&Preparation {
                default_max_tokens: 1024,
                ..base
            })
        );
        assert_ne!(
            digest,
            preparation(&Preparation {
                loop_stop: true,
                ..base
            })
        );
        assert_ne!(
            digest,
            preparation(&Preparation {
                reasoning_effort: Some("high"),
                ..base
            })
        );
        let no_sampling = Preparation {
            default_sampling: None,
            ..base
        };
        assert_ne!(digest, preparation(&no_sampling));
    }

    /// Port-added: environment sorts by name, hashes only TF_/TENSORFOLD_
    /// settings and excludes secret suffixes.
    #[test]
    fn environment_sorts_settings_and_hides_secrets() {
        let mut env = HashMap::new();
        env.insert("TF_B".into(), "2".into());
        env.insert("TF_A".into(), "1".into());
        env.insert("TENSORFOLD_X".into(), "3".into());
        env.insert("OTHER".into(), "4".into());
        env.insert("TF_API_KEY".into(), "secret".into());
        env.insert("TENSORFOLD_MODEL_TOKEN".into(), "secret".into());
        env.insert("TF_SECRET_FILE".into(), "/path".into());
        let got = environment(Some(&env));
        let mut want_h = Sha256::new();
        want_h.update(b"environment-v1");
        for (k, v) in [("TENSORFOLD_X", "3"), ("TF_A", "1"), ("TF_B", "2")] {
            field(&mut want_h, k.as_bytes());
            field(&mut want_h, v.as_bytes());
        }
        let want: [u8; 32] = want_h.finalize().into();
        assert_eq!(got, want);
        // changing a secret, an unrelated variable or map order changes nothing
        env.insert("TF_API_KEY".into(), "other".into());
        env.insert("OTHER".into(), "9".into());
        assert_eq!(environment(Some(&env)), want);
        env.insert("TF_A".into(), "changed".into());
        assert_ne!(environment(Some(&env)), want);
        assert_eq!(environment(None), environment(Some(&HashMap::new())));
        for name in [
            "TF_API_KEY",
            "TF_SECRET",
            "TF_PASSWORD",
            "TF_TOKEN",
            "TF_SIGNING_KEY",
            "TF_SECRET_FILE",
            "TF_KEY_FILE",
        ] {
            assert!(secret(name), "{name}");
        }
        assert!(!secret("TF_TOKENS"));
        assert!(!secret("TF_LOOP_STOP"));
    }
}
