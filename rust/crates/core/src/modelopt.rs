//! ModelOpt checkpoint metadata.
//!
//! Partial port of `zig/src/core/modelopt.zig` (448 lines): the `Why` reason
//! record the format readers fill. The document's parsing (single formats,
//! per-module overrides, the NVFP4 checks) rides the checkpoint-breadth
//! tranche.

/// A refusal's reason, kept for the log or the error (upstream
/// modelopt.zig:61 Why).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Why {
    text: String,
}

impl Why {
    /// Keep the reason, cut short if it is long (upstream's fixed 320-byte
    /// buffer).
    pub fn set(&mut self, text: impl Into<String>) {
        let text = text.into();
        let mut end = text.len().min(320);
        while end > 0 && !text.is_char_boundary(end) {
            end -= 1;
        }
        self.text = text[..end].to_string();
    }

    pub fn text(&self) -> &str {
        &self.text
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_reason_is_kept_and_cut_at_its_bound() {
        let mut w = Why::default();
        w.set("short");
        assert_eq!(w.text(), "short");
        w.set("x".repeat(400));
        assert_eq!(w.text().len(), 320);
        // a multi-byte character at the bound is not split
        w.set("é".repeat(200));
        assert!(w.text().len() <= 320 && w.text().chars().all(|c| c == 'é'));
    }
}
