//! TENSORFOLD_TOOL_ID_KEY_FILE: an operator's tool-call id key from an
//! owner-only file, so ids outlive one process.
//!
//! Port of `zig/src/server/tool_id_key.zig` (135 lines, 2 tests).

use crate::ids::Key;

/// The setting's name.
///
/// Upstream: `name` (tool_id_key.zig:8).
pub const NAME: &str = "TENSORFOLD_TOOL_ID_KEY_FILE";
/// The fewest key bytes a file holds once one trailing line ending is dropped: 256 bits.
///
/// Upstream: `least_bytes` (tool_id_key.zig:10).
pub const LEAST_BYTES: usize = 32;
/// The most bytes a key file holds.
///
/// Upstream: `most_bytes` (tool_id_key.zig:12).
pub const MOST_BYTES: usize = 4096;

/// The refusal error; the wording is in `problem`.
///
/// Upstream: `Error` (tool_id_key.zig:15).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Refused,
}

/// The read buffer holds one more byte than the cap so an over-long file is seen.
const SECRET_LEN: usize = MOST_BYTES + 1;

fn refuse(problem: &mut String, why: &str) -> Error {
    *problem = format!("{NAME} {why}");
    Error::Refused
}

/// The platform's spelling of an open failure, as Zig's `@errorName`.
fn error_name(e: &std::io::Error) -> &'static str {
    match e.kind() {
        std::io::ErrorKind::NotFound => "FileNotFound",
        std::io::ErrorKind::PermissionDenied => "AccessDenied",
        std::io::ErrorKind::AlreadyExists => "PathAlreadyExists",
        std::io::ErrorKind::WouldBlock => "WouldBlock",
        std::io::ErrorKind::InvalidInput => "InvalidArgument",
        std::io::ErrorKind::InvalidData => "InvalidData",
        _ => "OpenFailed",
    }
}

#[cfg(unix)]
fn open_keys(path: &str) -> std::io::Result<std::fs::File> {
    use std::os::unix::fs::OpenOptionsExt;
    // NOFOLLOW: a symlink is not the key file (auth.rs opens its key file
    // the same way); libc supplies each platform's own O_NOFOLLOW/O_NONBLOCK.
    std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)
}

#[cfg(not(unix))]
fn open_keys(path: &str) -> std::io::Result<std::fs::File> {
    std::fs::File::open(path)
}

/// The key `raw` names, None when blank; a refusal names the setting, never
/// its text or the file's bytes.
///
/// Upstream: `load` (tool_id_key.zig:18).
pub fn load(raw: Option<&str>, problem: &mut String) -> Result<Option<Key>, Error> {
    let Some(raw) = raw else { return Ok(None) };
    // A blank value (whitespace-only, per the environment's .path rule) is unset.
    if raw.trim_matches(|c| matches!(c, ' ' | '\t' | '\r' | '\n')).is_empty() {
        return Ok(None);
    }
    if raw.chars().any(|c| {
        let cp = c as u32;
        cp < 0x20 || cp == 0x7f
    }) {
        return Err(refuse(
            problem,
            "is not a path: it holds control characters",
        ));
    }
    let file = open_keys(raw).map_err(|e| {
        let why = format!(
            "names a file that cannot be opened ({}); name an existing file, not a link",
            error_name(&e)
        );
        refuse(problem, &why)
    })?;
    let meta = file
        .metadata()
        .map_err(|_| refuse(problem, "names a file whose mode cannot be read"))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let mode = meta.mode();
        if mode & 0o170000 != 0o100000 {
            return Err(refuse(problem, "names something that is not a regular file"));
        }
        if mode & 0o077 != 0 {
            return Err(refuse(
                problem,
                &format!(
                    "names a file other users can read or write (mode 0{:o}); use chmod 600",
                    mode & 0o7777
                ),
            ));
        }
    }
    #[cfg(not(unix))]
    {
        if !meta.is_file() {
            return Err(refuse(problem, "names something that is not a regular file"));
        }
    }
    use std::io::Read;
    let mut secret = [0u8; SECRET_LEN];
    let mut got = 0usize;
    while got < secret.len() {
        let n = (&file)
            .read(&mut secret[got..])
            .map_err(|_| refuse(problem, "names a file that cannot be read (ReadFailed)"))?;
        if n == 0 {
            break;
        }
        got += n;
    }
    let result = if got > MOST_BYTES {
        Err(refuse(
            problem,
            &format!("names a file of more than {MOST_BYTES} bytes"),
        ))
    } else {
        let ending = if secret[..got].ends_with(b"\r\n") {
            2
        } else if secret[..got].ends_with(b"\n") {
            1
        } else {
            0
        };
        let key = &secret[..got - ending];
        if key.len() < LEAST_BYTES {
            Err(refuse(
                problem,
                &format!(
                    "names a file of fewer than {LEAST_BYTES} key bytes; write one with openssl rand -hex 32"
                ),
            ))
        } else {
            Ok(Key::of(key))
        }
    };
    secret.fill(0);
    result.map(Some)
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    const TEST_SECRET: &str = "SECRET-tool-id-key-0123456789abcdef-0123456789";

    static NEXT_DIR: AtomicU64 = AtomicU64::new(0);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(tag: &str) -> TempDir {
            let n = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "tf-tool-id-key-{tag}-{}-{n}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).unwrap();
            TempDir { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    fn skip_if_root() -> bool {
        // SAFETY: geteuid is a thread-safe POSIX query taking no arguments
        // and touching no memory.
        unsafe { libc::geteuid() == 0 }
    }

    fn put(dir: &TempDir, file: &str, data: &[u8], mode: u32) -> String {
        let path = dir.path.join(file);
        std::fs::write(&path, data).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(mode)).unwrap();
        path.to_string_lossy().into_owned()
    }

    /// What `load` says for `path`: it must refuse, name the setting first and
    /// echo neither the path nor a key.
    fn refusal(path: &str) -> String {
        let mut problem = String::new();
        let got = load(Some(path), &mut problem);
        assert_eq!(got.err(), Some(Error::Refused), "must refuse {path}");
        assert!(problem.starts_with(&format!("{NAME} ")), "{problem}");
        assert!(!problem.contains("SECRET"), "{problem}");
        assert!(!problem.contains(path), "{problem}");
        problem
    }

    /// Upstream: `tool_id_key.zig:89  test "a key file that is missing, locked, a link, a folder, open to others, short or long is refused by name, unechoed"`.
    #[test]
    fn a_key_file_that_is_missing_locked_a_link_a_folder_open_to_others_short_or_long_is_refused_by_name_unechoed()
    {
        if skip_if_root() {
            return;
        }
        let tmp = TempDir::new("refuse");
        let dir = tmp.path.to_string_lossy().into_owned();
        assert!(refusal(&format!("{dir}/missing")).contains("cannot be opened (FileNotFound)"));
        for mode in [0o644u32, 0o640, 0o604, 0o620, 0o602, 0o610] {
            let why = refusal(&put(&tmp, "shared", TEST_SECRET.as_bytes(), mode));
            assert!(
                why.contains(&format!(
                    "other users can read or write (mode 0{mode:o}); use chmod 600"
                )),
                "{why}"
            );
        }
        assert!(refusal(&put(
            &tmp,
            "short",
            format!("{}\n", &TEST_SECRET[..LEAST_BYTES - 1]).as_bytes(),
            0o600
        ))
        .contains("fewer than 32 key bytes"));
        assert!(refusal(&put(
            &tmp,
            "crlf-short",
            format!("{}\r\n", &TEST_SECRET[..LEAST_BYTES - 1]).as_bytes(),
            0o600
        ))
        .contains("fewer than 32 key bytes"));
        let mut long = TEST_SECRET.as_bytes().to_vec();
        long.resize(MOST_BYTES + 1, b'k');
        assert!(refusal(&put(&tmp, "long", &long, 0o600)).contains("more than 4096 bytes"));
        let folder = tmp.path.join("folder");
        std::fs::create_dir(&folder).unwrap();
        std::fs::set_permissions(&folder, std::fs::Permissions::from_mode(0o700)).unwrap();
        assert!(refusal(&folder.to_string_lossy()).contains("not a regular file"));
        let _ = put(&tmp, "good", TEST_SECRET.as_bytes(), 0o600);
        let link = tmp.path.join("link");
        std::os::unix::fs::symlink("good", &link).unwrap();
        assert!(refusal(&link.to_string_lossy()).contains("cannot be opened"));
        assert!(refusal(&put(&tmp, "locked", TEST_SECRET.as_bytes(), 0o000))
            .contains("cannot be opened (AccessDenied)"));
        // A key pasted into the setting: not a path (control character), then not a file.
        let mut problem = String::new();
        assert_eq!(
            load(Some(&format!("{TEST_SECRET}\x1b")), &mut problem).err(),
            Some(Error::Refused)
        );
        assert!(problem.starts_with(&format!("{NAME} ")) && !problem.contains("SECRET"));
        problem.clear();
        assert_eq!(
            load(Some(TEST_SECRET), &mut problem).err(),
            Some(Error::Refused)
        );
        assert!(problem.starts_with(&format!("{NAME} ")) && !problem.contains("SECRET"));
    }

    /// Upstream: `tool_id_key.zig:111  test "the same key file gives the same key on every load, one line ending dropped, and a blank setting gives none"`.
    #[test]
    fn the_same_key_file_gives_the_same_key_on_every_load_one_line_ending_dropped_and_a_blank_setting_gives_none()
    {
        let tmp = TempDir::new("same");
        let mut problem = String::new();
        let want_key = Key::of(TEST_SECRET.as_bytes());
        let want = crate::ids::derived(&want_key, "t_", 32, "x");
        for (i, data) in [
            TEST_SECRET.to_string(),
            format!("{TEST_SECRET}\n"),
            format!("{TEST_SECRET}\r\n"),
        ]
        .iter()
        .enumerate()
        {
            for _ in 0..2 {
                let path = put(&tmp, &format!("k{i}"), data.as_bytes(), 0o600);
                let key = load(Some(&path), &mut problem)
                    .unwrap()
                    .expect("a key file names a key");
                assert_eq!(crate::ids::derived(&key, "t_", 32, "x"), want);
            }
        }
        let other_path = put(&tmp, "other", format!("{TEST_SECRET}\n\n").as_bytes(), 0o400);
        let other = load(Some(&other_path), &mut problem).unwrap().unwrap();
        assert_ne!(crate::ids::derived(&other, "t_", 32, "x"), want);
        let least = put(&tmp, "least", &TEST_SECRET.as_bytes()[..LEAST_BYTES], 0o600);
        assert!(load(Some(&least), &mut problem).unwrap().is_some());
        let mut most = TEST_SECRET.as_bytes().to_vec();
        most.resize(MOST_BYTES, b'k');
        let most_path = put(&tmp, "most", &most, 0o600);
        assert!(load(Some(&most_path), &mut problem).unwrap().is_some());
        for raw in [None, Some(""), Some(" \t")] {
            assert!(load(raw, &mut problem).unwrap().is_none());
        }
    }
}
