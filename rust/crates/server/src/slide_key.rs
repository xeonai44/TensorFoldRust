//! The `--slide` key gate: a server that rewrites its weights starts only
//! with a key its own key store accepts.
//!
//! Port of `zig/src/server/slide_key.zig` (84 lines). The CLI `Args`/
//! `Usage` parser is `clap` in the port, so the gate reads the same
//! fields directly; the key store is `crate::auth::Auth` (upstream
//! `auth.Store`), which is the store the server later serves with.

use crate::auth::Auth;
use std::path::Path;

/// Why `--slide` cannot start (no key, or one the server's store refuses;
/// `env_keys`: `TENSORFOLD_API_KEY`), or None (upstream `slideKeyless`).
pub fn slide_keyless(
    slide: bool,
    api_keys: &[String],
    api_key_file: Option<&Path>,
    env_keys: &str,
    model: &str,
) -> Result<Option<String>, String> {
    if !slide {
        return Ok(None);
    }
    // the store serve builds after the load, built here before it, so the
    // gate and the store agree
    let given = match Auth::init(api_keys, env_keys, None, false) {
        Ok(auth) => auth,
        Err(why) => {
            return Ok(Some(format!(
                "--slide needs a key this server accepts, and --api-key or TENSORFOLD_API_KEY gives one it refuses: {why}"
            )));
        }
    };
    if let Some(file) = api_key_file {
        let display = file.display();
        let read = match Auth::init(&[], "", Some(file), false) {
            Ok(auth) => auth,
            Err(why) => {
                return Ok(Some(format!(
                    "--slide needs a key this server can read, and --api-key-file {display} gives none: {why}"
                )));
            }
        };
        drop(read);
        return Ok(None);
    }
    if given.enabled() {
        return Ok(None);
    }
    Ok(Some(format!(
        "--slide lets any client that reaches this server rewrite the weights in {model} through /v1/slide/learn: add --api-key KEY or --api-key-file FILE so only your clients can teach it"
    )))
}

/// The upstream test reads the parsed CLI args; the port's gate reads the
/// same fields. `--slide` alone needs a key, separators alone are no key,
/// and serving without `--slide` needs none.
#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn has(text: &str, part: &str) -> bool {
        text.contains(part)
    }

    /// Mirrors `slide_key.zig` "--slide starts only with a key: --api-key,
    /// --api-key-file or TENSORFOLD_API_KEY".
    #[test]
    fn slide_starts_only_with_a_key_api_key_file_or_env() {
        let bare = slide_keyless(true, &[], None, "", "/models/copy")
            .unwrap()
            .unwrap();
        assert!(has(&bare, "/models/copy") && has(&bare, "--api-key KEY or --api-key-file FILE"));
        assert!(slide_keyless(true, &[], None, " , ", "/models/copy")
            .unwrap()
            .is_some()); // separators alone are no key
        assert!(slide_keyless(true, &[], None, "sk-env", "/models/copy")
            .unwrap()
            .is_none());
        let keyed = slide_keyless(true, &["sk-1".into()], None, "", "m")
            .unwrap();
        assert!(keyed.is_none());
        assert!(slide_keyless(false, &[], None, "", "m").unwrap().is_none());
    }

    /// Mirrors `slide_key.zig` "--slide refuses before any load a key file
    /// or a key the server's store would refuse, naming the file".
    #[test]
    fn slide_refuses_a_key_file_or_key_its_store_would_refuse_naming_the_file() {
        let dir = std::env::temp_dir().join(format!(
            "tf-slide-key-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file: PathBuf = dir.join("keys");
        let missing = slide_keyless(true, &[], Some(&file), "", "m")
            .unwrap()
            .unwrap();
        assert!(has(&missing, &file.display().to_string()));
        std::fs::write(&file, "ops: sk-file\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o644)).unwrap();
            let open = slide_keyless(true, &[], Some(&file), "", "m")
                .unwrap()
                .unwrap();
            assert!(has(&open, &file.display().to_string()) && has(&open, "chmod 600"));
            std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o600)).unwrap();
        }
        assert!(slide_keyless(true, &[], Some(&file), "", "m")
            .unwrap()
            .is_none());
        std::fs::write(&file, "").unwrap();
        let empty = slide_keyless(true, &[], Some(&file), "", "m")
            .unwrap()
            .unwrap();
        assert!(has(&empty, &file.display().to_string()) && has(&empty, "no keys"));
        for keys in ["\u{a0}", "sk-a, sk b", "\x1c"] {
            let why = slide_keyless(true, &[], None, keys, "m").unwrap().unwrap();
            assert!(
                has(&why, "TENSORFOLD_API_KEY") && has(&why, "without whitespace"),
                "{keys:?}: {why}"
            );
        }
        assert!(slide_keyless(true, &[" ".into()], None, "", "m")
            .unwrap()
            .is_some());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
