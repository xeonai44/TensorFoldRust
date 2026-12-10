//! The host adapter does not admit a GGUF file into the checkpoint
//! directory's serving path.

pub const MESSAGE: &str =
    "GGUF serving is coming. Use a supported checkpoint directory for this build.";

/// The refusal for a `.gguf` path (by its extension, any case), else none.
pub fn for_path(path: &str) -> Option<&'static str> {
    let tail = path.get(path.len().saturating_sub(5)..)?;
    if path.len() >= 5 && tail.eq_ignore_ascii_case(".gguf") {
        Some(MESSAGE)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_gguf_path_refuses_by_its_extension() {
        assert_eq!(for_path("model.gguf"), Some(MESSAGE));
        assert_eq!(for_path("dir/MODEL.GGUF"), Some(MESSAGE));
        assert_eq!(for_path("model.safetensors"), None);
        assert_eq!(for_path("gguf"), None);
        assert_eq!(for_path(""), None);
    }
}
