//! A case's optional safetensors file: absent selects the path without it; any
//! other open or parse error fails the run.
//!
//! Port of `zig/src/families/idol/case_file.zig` (52 lines). Upstream mmaps the
//! file through `core/safetensors.zig`'s `File`; this safe-owned port reads the
//! image into a `Vec<u8>` and parses it with `tensorfold-safetensors`.

use std::fs;
use std::io;
use std::path::Path;

use tensorfold_safetensors::{Error as StError, SafeTensors};

/// The case-file reader's refusals.
#[derive(Debug)]
pub enum Error {
    BadSafetensors,
    Open(io::Error),
    Parse(StError),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::BadSafetensors => f.write_str("BadSafetensors"),
            Error::Open(e) => write!(f, "Open: {e}"),
            Error::Parse(e) => write!(f, "Parse: {e}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<StError> for Error {
    fn from(e: StError) -> Self {
        match e {
            StError::BadSafetensors | StError::BadHeaderLength => Error::BadSafetensors,
            other => Error::Parse(other),
        }
    }
}

/// One optional case file's validated bytes.
#[derive(Clone, Debug)]
pub struct CaseFile {
    bytes: Vec<u8>,
}

impl CaseFile {
    /// The parsed safetensors index over the owned image.
    ///
    /// # Errors
    /// Any [`StError`] from re-parsing the bytes.
    pub fn parse(&self) -> Result<SafeTensors<'_>, StError> {
        SafeTensors::parse(&self.bytes)
    }

    /// The file's bytes as read.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}

/// The file at `path`, or `None` when there is none; an unreadable or
/// malformed file is an error, not an absent one.
///
/// Upstream: `case_file.zig:6  pub fn optional`.
///
/// # Errors
/// [`Error::BadSafetensors`] for a malformed header or truncated file,
/// [`Error::Open`] for an I/O failure other than not-found, and
/// [`Error::Parse`] for another safetensors refusal.
pub fn optional(path: impl AsRef<Path>) -> Result<Option<CaseFile>, Error> {
    let bytes = match fs::read(path) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(Error::Open(e)),
    };
    // Validate the whole header and tensor ranges now, as File.open does.
    let parsed = SafeTensors::parse(&bytes)?;
    drop(parsed);
    Ok(Some(CaseFile { bytes }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(tag: &str) -> TempDir {
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let path =
                std::env::temp_dir().join(format!("tf-idol-{tag}-{}-{nanos}", std::process::id()));
            fs::create_dir_all(&path).expect("temp dir");
            TempDir { path }
        }

        fn join(&self, name: &str) -> PathBuf {
            self.path.join(name)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    /// Mirrors case_file.zig:13: only a missing optional case file is skipped;
    /// an unreadable or malformed one fails.
    #[test]
    fn only_a_missing_optional_case_file_is_skipped_an_unreadable_or_malformed_one_fails() {
        let tmp = TempDir::new("case-file");

        // missing: the stages are skipped
        let missing = tmp.join("birefnet_stages.safetensors");
        assert!(optional(&missing).expect("missing is None").is_none());

        // malformed: a header length past the file
        let malformed = tmp.join("malformed.safetensors");
        fs::write(&malformed, b"\xff\xff\xff\xff\x00\x00\x00\x00{}").expect("write malformed");
        assert!(matches!(optional(&malformed), Err(Error::BadSafetensors)));

        // truncated: under the 8-byte header length
        let short = tmp.join("short.safetensors");
        fs::write(&short, b"abc").expect("write short");
        assert!(matches!(optional(&short), Err(Error::BadSafetensors)));

        // unreadable: a directory where the file should be
        let dir = tmp.join("dir.safetensors");
        fs::create_dir(&dir).expect("create dir");
        assert!(optional(&dir).is_err());
    }

    /// Port-added: a well-formed empty safetensors image opens and parses, so
    /// the not-found/malformed checks above do not hide a broken happy path.
    #[test]
    fn a_well_formed_optional_case_file_opens_and_parses() {
        let tmp = TempDir::new("case-file-ok");
        let ok = tmp.join("ok.safetensors");
        // 8-byte little-endian header length 2, then the JSON object "{}"
        fs::write(&ok, [2u8, 0, 0, 0, 0, 0, 0, 0, b'{', b'}']).expect("write ok");
        let file = optional(&ok).expect("opens").expect("present");
        let parsed = file.parse().expect("parses");
        assert_eq!(0, parsed.names().count());
        assert_eq!(10, file.bytes().len());
    }
}
