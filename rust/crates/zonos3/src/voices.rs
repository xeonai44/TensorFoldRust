//! A release's default voices (gguf/voices/`<language>`/`<clip>`.codes.npy and
//! .embedding.npy), ready without an encoder.
//!
//! Port of `zig/src/families/zonos3/voices.zig` (87 lines). Upstream works in
//! bytes; the port skips a directory or file name that is not UTF-8.

use crate::config::{CODEBOOK_SIZE, CODEBOOKS, SPEAKER_DIM};
use crate::npy;
use std::path::Path;

pub const DIR: &str = "gguf/voices";
pub const MAX_VOICES: usize = 256;

/// One default voice.
///
/// Upstream: `voices.zig:9  pub const Voice`.
#[derive(Clone, Debug, PartialEq)]
pub struct Voice {
    /// The clip's first word in lower case, e.g. "savannah".
    pub name: String,
    /// The clip's file stem, e.g. "Savannah_en-American_F_1".
    pub clip: String,
    /// The folder it sits in.
    pub language: String,
    /// The clip in the codec's codes: the reference prefix.
    pub codes: Vec<[i32; CODEBOOKS]>,
    pub embedding: [f32; SPEAKER_DIM],
}

/// The voice loader's refusals (upstream's error set plus npy and the IO).
#[derive(Debug)]
pub enum Error {
    BadVoice,
    TooManyVoices,
    Npy(npy::Error),
    Io(std::io::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadVoice => "BadVoice",
            Error::TooManyVoices => "TooManyVoices",
            Error::Npy(e) => return e.fmt(f),
            Error::Io(e) => return e.fmt(f),
        })
    }
}

impl std::error::Error for Error {}

impl From<npy::Error> for Error {
    fn from(e: npy::Error) -> Self {
        Error::Npy(e)
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

/// One voice's two npy files.
///
/// Upstream: `voices.zig:23  fn one`.
fn one(folder: &Path, language: &str, stem: &str, max_frames: usize) -> Result<Voice, Error> {
    let code_bytes = std::fs::read(folder.join(format!("{stem}.codes.npy")))?;
    let codes = npy::parse(&code_bytes)?;
    if codes.rank != 2 || codes.shape[1] != CODEBOOKS || codes.shape[0] == 0 {
        return Err(Error::BadVoice);
    }
    let flat = codes.ints()?;
    let frames = codes.shape[0].min(max_frames);
    let mut rows = Vec::with_capacity(frames);
    for i in 0..frames {
        let mut row = [0i32; CODEBOOKS];
        row.copy_from_slice(&flat[i * CODEBOOKS..][..CODEBOOKS]);
        for code in row {
            if code < 0 || code >= CODEBOOK_SIZE as i32 {
                return Err(Error::BadVoice);
            }
        }
        rows.push(row);
    }
    let emb_bytes = std::fs::read(folder.join(format!("{stem}.embedding.npy")))?;
    let emb = npy::parse(&emb_bytes)?;
    if emb.kind != npy::Kind::F32 || emb.numel() != SPEAKER_DIM {
        return Err(Error::BadVoice);
    }
    let values = emb.floats();
    let mut embedding = [0f32; SPEAKER_DIM];
    embedding.copy_from_slice(&values[..SPEAKER_DIM]);
    for x in embedding {
        if !x.is_finite() {
            return Err(Error::BadVoice);
        }
    }
    let word = stem.split('_').next().unwrap_or(stem);
    Ok(Voice {
        name: word.to_ascii_lowercase(),
        clip: stem.to_string(),
        language: language.to_string(),
        codes: rows,
        embedding,
    })
}

/// Every voice under `root`'s voices folder, sorted by clip name; at most
/// `max_frames` of each clip.
///
/// Upstream: `voices.zig:48  pub fn load`.
///
/// # Errors
/// [`Error::TooManyVoices`] past [`MAX_VOICES`], and the per-voice refusals.
pub fn load(root: &Path, max_frames: usize) -> Result<Vec<Voice>, Error> {
    let path = root.join(DIR);
    let top = match std::fs::read_dir(&path) {
        Ok(top) => top,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(Error::Io(e)),
    };
    let mut voices: Vec<Voice> = Vec::new();
    for lang in top {
        let lang = lang?;
        if !lang.file_type()?.is_dir() {
            continue;
        }
        let Some(language) = lang.file_name().to_str().map(str::to_string) else {
            continue;
        };
        for entry in std::fs::read_dir(lang.path())? {
            let entry = entry?;
            let file_name = entry.file_name();
            let Some(file_name) = file_name.to_str() else {
                continue;
            };
            let tail = ".codes.npy";
            if !entry.file_type()?.is_file() || !file_name.ends_with(tail) {
                continue;
            }
            if voices.len() >= MAX_VOICES {
                return Err(Error::TooManyVoices);
            }
            let stem = &file_name[..file_name.len() - tail.len()];
            voices.push(one(&lang.path(), &language, stem, max_frames)?);
        }
    }
    voices.sort_by(|l, r| l.clip.as_bytes().cmp(r.clip.as_bytes()));
    // a first word two clips share names neither: those go by their whole stem
    for i in 0..voices.len() {
        let shared = {
            let name = &voices[i].name;
            (0..voices.len()).any(|j| {
                let other = &voices[j].clip;
                i != j
                    && other[..other.len().min(name.len())].eq_ignore_ascii_case(name)
                    && (other.len() == name.len() || other.as_bytes()[name.len()] == b'_')
            })
        };
        if shared {
            let full = voices[i].clip.to_ascii_lowercase();
            voices[i].name = full;
        }
    }
    Ok(voices)
}

/// The voice called `name` (case-insensitive) or clipped `name`.
///
/// Upstream: `voices.zig:84  pub fn find`.
pub fn find<'a>(voices: &'a [Voice], name: &str) -> Option<&'a Voice> {
    voices
        .iter()
        .find(|v| v.name.eq_ignore_ascii_case(name) || v.clip == name)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk for the loader; this one builds a two-voice release
    /// folder and pins the sort, the shared first word, the frame cap, `find`
    /// and the bad-code refusal.
    #[test]
    fn the_loader_sorts_names_caps_frames_and_refuses_bad_codes() {
        fn npy(descr: &str, shape: &[usize], payload: &[u8]) -> Vec<u8> {
            let dims: Vec<String> = shape.iter().map(usize::to_string).collect();
            let mut tuple = dims.join(", ");
            if shape.len() == 1 {
                tuple.push(',');
            }
            let head =
                format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': ({tuple}), }}");
            let mut out = Vec::new();
            out.extend_from_slice(b"\x93NUMPY");
            out.push(1);
            out.push(0);
            out.extend_from_slice(&(head.len() as u16).to_le_bytes());
            out.extend_from_slice(head.as_bytes());
            out.extend_from_slice(payload);
            out
        }
        fn codes_i32(rows: &[[i32; CODEBOOKS]]) -> Vec<u8> {
            let flat: Vec<i32> = rows.iter().flatten().copied().collect();
            let payload: Vec<u8> = flat.iter().flat_map(|v| v.to_le_bytes()).collect();
            npy("<i4", &[rows.len(), CODEBOOKS], &payload)
        }
        fn embedding_f32(values: &[f32; SPEAKER_DIM]) -> Vec<u8> {
            let payload: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            npy("<f4", &[SPEAKER_DIM], &payload)
        }
        let dir = std::env::temp_dir().join(format!("zonos3-voices-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let folder = dir.join(DIR).join("English");
        std::fs::create_dir_all(&folder).expect("temp folder");
        let rows = [
            [1i32, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            [11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
            [21, 22, 23, 24, 25, 26, 27, 28, 29, 30],
        ];
        let emb = [0.25f32; SPEAKER_DIM];
        for clip in ["Savannah_en_1", "Savannah_en_2"] {
            std::fs::write(folder.join(format!("{clip}.codes.npy")), codes_i32(&rows))
                .expect("codes");
            std::fs::write(
                folder.join(format!("{clip}.embedding.npy")),
                embedding_f32(&emb),
            )
            .expect("embedding");
        }
        let voices = load(&dir, 2).expect("two voices");
        assert_eq!(voices.len(), 2);
        // the shared first word sends both to their whole stem
        assert_eq!(voices[0].name, "savannah_en_1");
        assert_eq!(voices[0].clip, "Savannah_en_1");
        assert_eq!(voices[0].language, "English");
        assert_eq!(voices[0].codes.len(), 2); // capped from three frames
        assert_eq!(voices[0].codes[1][9], 20);
        assert_eq!(voices[0].embedding, emb);
        assert_eq!(
            find(&voices, "SAVANNAH_EN_2").map(|v| v.clip.as_str()),
            Some("Savannah_en_2")
        );
        assert_eq!(
            find(&voices, "Savannah_en_1").map(|v| v.name.as_str()),
            Some("savannah_en_1")
        );
        assert!(find(&voices, "nobody").is_none());

        let mut bad = rows;
        bad[0][0] = CODEBOOK_SIZE as i32;
        std::fs::write(folder.join("Bad_en_1.codes.npy"), codes_i32(&bad)).expect("codes");
        std::fs::write(folder.join("Bad_en_1.embedding.npy"), embedding_f32(&emb))
            .expect("embedding");
        assert!(matches!(load(&dir, 2), Err(Error::BadVoice)));

        std::fs::remove_dir_all(&dir).expect("cleanup");
    }

    /// Upstream has no walk for the missing folder; this one pins the empty result.
    #[test]
    fn a_missing_voices_folder_loads_nothing() {
        let dir = std::env::temp_dir().join(format!("zonos3-no-voices-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(load(&dir, 8).expect("no voices"), Vec::new());
    }
}
