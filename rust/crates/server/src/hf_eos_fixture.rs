//! Small real tokenizer files for the HfText and HTTP EOS regressions; no
//! model or socket is opened.
//!
//! Port of `zig/src/server/hf_eos_fixture.zig` (29 lines).

/// The generation document a walk may write (the source's `generation`).
pub const GENERATION: &str = r#"{"eos_token_id":[127906,127901],"pad_token_id":127901}"#;

/// A tiny BPE tokenizer with two special tokens.
const TOKENIZER: &str = r#"{"model":{"type":"BPE","vocab":{"H":0,"O":1,"K":2,"<|endoftext|>":127901,"<|im_end|>":127906},"merges":[]},"decoder":{"type":"Fuse"},
 "added_tokens":[{"id":127901,"content":"<|endoftext|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
 {"id":127906,"content":"<|im_end|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}]}"#;
const CONFIG: &str = r#"{"eos_token_id":127906,"pad_token_id":127901,"vocab_size":128000}"#;
const TOKENIZER_CONFIG: &str = r#"{"eos_token":"<|im_end|>","pad_token":"<|endoftext|>"}"#;

/// A written tokenizer directory, removed on [`Fixture::deinit`] (the Zig
/// `TmpDir` is Rust's own).
pub struct Fixture {
    path: std::path::PathBuf,
}

impl Fixture {
    /// Writes the tiny tokenizer files, the generation document when given,
    /// and returns the directory.
    ///
    /// # Errors
    /// The directory's write errors.
    pub fn init(generation_text: Option<&str>) -> std::io::Result<Fixture> {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "fz-hf-eos-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path)?;
        std::fs::write(path.join("tokenizer.json"), TOKENIZER)?;
        std::fs::write(path.join("config.json"), CONFIG)?;
        std::fs::write(path.join("tokenizer_config.json"), TOKENIZER_CONFIG)?;
        if let Some(text) = generation_text {
            std::fs::write(path.join("generation_config.json"), text)?;
        }
        Ok(Fixture { path })
    }

    /// The directory's path.
    pub fn path(&self) -> &std::path::Path {
        &self.path
    }

    /// Removes the directory.
    pub fn deinit(&self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The fixture writes a parseable tokenizer and only the generation file
    /// it is given (hf_eos_fixture.zig:8).
    #[test]
    fn the_fixture_writes_a_tokenizer() {
        let f = Fixture::init(Some(GENERATION)).unwrap();
        for name in [
            "tokenizer.json",
            "config.json",
            "tokenizer_config.json",
            "generation_config.json",
        ] {
            assert!(f.path().join(name).exists(), "{name}");
        }
        let text = std::fs::read_to_string(f.path().join("tokenizer.json")).unwrap();
        let json: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(json["added_tokens"][0]["id"], 127901);
        let generation: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(f.path().join("generation_config.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(generation["pad_token_id"], 127901);
        f.deinit();
        assert!(!f.path().exists());
        // without a generation document the file is absent
        let g = Fixture::init(None).unwrap();
        assert!(!g.path().join("generation_config.json").exists());
        g.deinit();
    }
}
