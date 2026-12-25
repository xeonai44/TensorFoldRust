//! Speech prompt admission: refuse a prompt past the model's row limit,
//! naming the request text and acoustic reference frames.
//!
//! Port of `zig/src/server/drama_admission.zig` (13 lines).

use crate::drama_prompt;
use crate::errors::Refused;

/// Refuses a prompt past `limit` rows; `text_tokens` is the request text's
/// share of `rows` as the prompt encoded it.
///
/// Upstream: `check` (drama_admission.zig:6).
pub fn check(
    text_tokens: usize,
    refs: &[drama_prompt::Reference],
    rows: usize,
    limit: usize,
) -> Result<(), Refused> {
    if rows <= limit {
        return Ok(());
    }
    let mut reference_frames: usize = 0;
    for r in refs {
        reference_frames = reference_frames
            .checked_add(r.codes.len())
            .ok_or_else(|| Refused::other("speech reference frame count overflow"))?;
    }
    Err(Refused::request(format!(
        "{} {rows} assembled prompt rows exceed the limit of {limit} assembled prompt rows; request text: {text_tokens} tokens; acoustic references: {reference_frames} frames; assembled rows also include transcripts and wrappers",
        drama_prompt::ERROR_PREFIX
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: rows within the limit pass; past it the refusal carries
    /// the counts (upstream has no standalone test for `check`).
    #[test]
    fn admission_refuses_with_the_counts_and_passes_within_the_limit() {
        let refs = vec![drama_prompt::Reference {
            transcript: "A.".into(),
            codes: vec![[1; 10], [2; 10]],
        }];
        assert_eq!(check(3, &refs, 8, 8), Ok(()));
        let err = check(3, &refs, 9, 8).unwrap_err();
        assert_eq!(
            err.message,
            "Drama 3 request: 9 assembled prompt rows exceed the limit of 8 assembled prompt rows; request text: 3 tokens; acoustic references: 2 frames; assembled rows also include transcripts and wrappers"
        );
    }
}
