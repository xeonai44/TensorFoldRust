//! The served voice catalog: --voices DIR at startup, then admin adds and
//! deletes, read under one lock.
//!
//! Port of `zig/src/server/drama_voice_store.zig` (141 lines). Readers clone
//! the references they need under the lock, so a change swaps the catalog
//! whole and no request sees it go.

use crate::drama_prompt::Reference;
use crate::drama_voice::{self, Voice, VoiceError};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// Upstream: `max_voices` (drama_voice_store.zig:86).
pub const MAX_VOICES: usize = 256;

/// Upstream: `Store` (drama_voice_store.zig:9).
pub struct Store {
    /// --voices DIR: where added voices are written and deleted ones
    /// removed; None keeps changes in memory.
    dir: Option<PathBuf>,
    voices: Mutex<Vec<Voice>>,
}

impl Store {
    pub fn new(dir: Option<PathBuf>) -> Store {
        Store {
            dir,
            voices: Mutex::new(Vec::new()),
        }
    }

    pub fn dir(&self) -> Option<&Path> {
        self.dir.as_deref()
    }

    /// The catalog in `dir`, sorted by name, as startup loads it.
    ///
    /// Upstream: `load` (drama_voice_store.zig:18).
    pub fn load(&self, dir: &Path) -> Result<(), VoiceError> {
        let loaded = drama_voice::load(dir)?;
        self.swap(loaded);
        Ok(())
    }

    /// The references `requested` selects (as drama_voice.select).
    ///
    /// Upstream: `select` (drama_voice_store.zig:30).
    pub fn select(&self, default: &str, requested: &str) -> Result<Vec<Reference>, VoiceError> {
        let guard = self.voices.lock().unwrap();
        drama_voice::select(&guard, default, requested)
    }

    /// GET /v1/voices's reply.
    ///
    /// Upstream: `listing` (drama_voice_store.zig:39).
    pub fn listing(&self) -> Value {
        let guard = self.voices.lock().unwrap();
        drama_voice::listing(&guard)
    }

    /// Upstream: `count` (drama_voice_store.zig:47).
    pub fn count(&self) -> usize {
        self.voices.lock().unwrap().len()
    }

    /// Adds or replaces `name`, first writing `file` (its attested voice
    /// file) when there is a directory; true: added.
    ///
    /// Upstream: `put` (drama_voice_store.zig:53).
    pub fn put(
        &self,
        name: &str,
        file: &str,
        refs: Vec<Reference>,
        description: &str,
    ) -> Result<bool, VoiceError> {
        if !drama_voice::valid_name(name) {
            return Err(VoiceError::BadVoiceName);
        }
        let mut guard = self.voices.lock().unwrap();
        let old_len = guard.len();
        let mut next: Vec<Voice> = guard
            .iter()
            .filter(|v| v.name != name)
            .cloned()
            .collect();
        let added = next.len() == old_len;
        if added && next.len() >= MAX_VOICES {
            return Err(VoiceError::TooManyVoices);
        }
        next.push(Voice {
            name: name.to_string(),
            references: refs,
            description: description.to_string(),
        });
        if let Some(dir) = &self.dir {
            write(dir, name, file)?;
        }
        swap_sorted(&mut guard, next);
        Ok(added)
    }

    /// Deletes `name`, and its file when there is a directory; the configured
    /// default voice stays.
    ///
    /// Upstream: `remove` (drama_voice_store.zig:70).
    pub fn remove(&self, name: &str, default: &str) -> Result<(), VoiceError> {
        if !drama_voice::valid_name(name) {
            return Err(VoiceError::UnknownVoice);
        }
        if name == default {
            return Err(VoiceError::DefaultVoice);
        }
        let mut guard = self.voices.lock().unwrap();
        if !guard.iter().any(|v| v.name == name) {
            return Err(VoiceError::UnknownVoice);
        }
        let next: Vec<Voice> = guard.iter().filter(|v| v.name != name).cloned().collect();
        if let Some(dir) = &self.dir {
            unlink(dir, name)?;
        }
        swap_sorted(&mut guard, next);
        Ok(())
    }

    /// Replaces the catalog with a sorted copy (callers hold the lock).
    ///
    /// Upstream: `swap` (drama_voice_store.zig:88).
    pub fn swap(&self, voices: Vec<Voice>) {
        let mut guard = self.voices.lock().unwrap();
        swap_sorted(&mut guard, voices);
    }
}

fn swap_sorted(slot: &mut Vec<Voice>, mut voices: Vec<Voice>) {
    voices.sort_by(|l, r| l.name.as_bytes().cmp(r.name.as_bytes()));
    *slot = voices;
}

/// NAME.json through a fresh hidden temporary in the same directory, renamed
/// over any older file.
///
/// Upstream: `write` (drama_voice_store.zig:102).
fn write(dir: &Path, name: &str, file: &str) -> Result<(), VoiceError> {
    if !std::fs::metadata(dir)?.is_dir() {
        // openDir on a non-directory is the IO error the Zig openDir gives.
        return Err(VoiceError::Io(std::io::Error::new(
            std::io::ErrorKind::NotADirectory,
            "not a directory",
        )));
    }
    let mut nonce = [0u8; 8];
    if getrandom::fill(&mut nonce).is_err() {
        return Err(VoiceError::Io(std::io::Error::other("random source")));
    }
    let temp = format!(
        ".{name}.json.{:x}",
        u64::from_le_bytes(nonce)
    );
    let final_name = format!("{name}.json");
    use std::io::Write as _;
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    let mut f = opts.open(dir.join(&temp))?;
    if let Err(e) = f.write_all(file.as_bytes()) {
        let _ = std::fs::remove_file(dir.join(&temp));
        return Err(VoiceError::Io(e));
    }
    drop(f);
    if let Err(e) = std::fs::rename(dir.join(&temp), dir.join(&final_name)) {
        let _ = std::fs::remove_file(dir.join(&temp));
        return Err(VoiceError::Io(e));
    }
    Ok(())
}

/// Upstream: `unlink` (drama_voice_store.zig:116).
fn unlink(dir: &Path, name: &str) -> Result<(), VoiceError> {
    match std::fs::remove_file(dir.join(format!("{name}.json"))) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(VoiceError::Io(e)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TONE: &str = "{\"format\":\"drama3-http-voice/1\",\"source\":{\"kind\":\"synthetic\",\"note\":\"Tone A.\"},\n\"references\":[{\"text\":\"One cloud.\",\"codes\":[[1,2,3,4,5,6,7,8,9,10]]}]}";
    const BRIGHT: &str = "{\"format\":\"drama3-http-voice/1\",\"source\":{\"kind\":\"synthetic\",\"note\":\"Tone B.\"},\"description\":\"Bright.\",\n\"references\":[{\"text\":\"Two clouds.\",\"codes\":[[2,2,3,4,5,6,7,8,9,10]]}]}";

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "tf-voice-store-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Upstream: `drama_voice_store_test.zig:18  test "voice store: a
    /// request's copy outlives a delete, and files follow adds and deletes"`.
    #[test]
    fn a_requests_copy_outlives_a_delete_and_files_follow_adds_and_deletes() {
        let dir = temp_dir("outlive");
        std::fs::write(dir.join("tone.json"), TONE).unwrap();
        let store = Store::new(Some(dir.clone()));
        store.load(&dir).unwrap();
        let held = store.select("default", "tone").unwrap();
        assert!(store
            .put("bright", BRIGHT, drama_voice::parse(BRIGHT.as_bytes()).unwrap(), "Bright.")
            .unwrap());
        assert!(!store
            .put("bright", BRIGHT, drama_voice::parse(BRIGHT.as_bytes()).unwrap(), "Bright.")
            .unwrap());
        store.remove("tone", "default").unwrap();
        assert_eq!(held[0].transcript, "One cloud.");
        assert_eq!(held[0].codes[0][0], 1);
        assert!(matches!(
            store.select("default", "tone"),
            Err(VoiceError::UnknownVoice)
        ));
        assert!(store.select("default", "default").unwrap().is_empty());
        assert!(!dir.join("tone.json").exists());
        assert_eq!(std::fs::read_to_string(dir.join("bright.json")).unwrap(), BRIGHT);
        let listed = serde_json::to_string(&store.listing()).unwrap();
        assert!(listed.contains("\"voices\":[\"default\",\"bright\"]"), "{listed}");
        assert!(listed.contains("\"description\":\"Bright.\""), "{listed}");
        assert!(matches!(
            store.remove("tone", "default"),
            Err(VoiceError::UnknownVoice)
        ));
        assert!(matches!(
            store.remove("bright", "bright"),
            Err(VoiceError::DefaultVoice)
        ));
        assert!(matches!(
            store.put("default", BRIGHT, Vec::new(), ""),
            Err(VoiceError::BadVoiceName)
        ));
        let again = Store::new(None);
        again.load(&dir).unwrap();
        assert_eq!(again.count(), 1);
        assert_eq!(again.select("default", "bright").unwrap()[0].transcript, "Two clouds.");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Upstream: `drama_voice_store_test.zig:56  test "voice store: without a
    /// directory changes stay in memory, and the catalog is capped"`.
    #[test]
    fn without_a_directory_changes_stay_in_memory_and_the_catalog_is_capped() {
        let store = Store::new(None);
        let refs = drama_voice::parse(TONE.as_bytes()).unwrap();
        for i in 0..MAX_VOICES {
            assert!(store
                .put(&format!("v{i}"), TONE, refs.clone(), "")
                .expect("room"));
        }
        assert!(matches!(
            store.put("one-more", TONE, refs.clone(), ""),
            Err(VoiceError::TooManyVoices)
        ));
        assert!(!store.put("v7", TONE, refs.clone(), "kept").unwrap());
        store.remove("v7", "default").unwrap();
        assert!(store.put("one-more", TONE, refs, "").unwrap());
    }
}
