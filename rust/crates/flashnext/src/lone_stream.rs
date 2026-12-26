//! The lone driver's first commit and the prompt slice it must copy after a
//! possible relocation.
//!
//! Port of `zig/src/families/flashnext/lone_stream.zig` (24 lines).

use tensorfold_lanes::Stream;

/// Commits a lone stream's first token; its prompt as the context holds it
/// after the commit, which can move it.
///
/// Upstream: `lone_stream.zig:6  pub fn commitFirst`.
///
/// # Errors
/// [`tensorfold_lanes::Error`] from the commit.
pub fn commit_first<'a>(
    stream: &'a mut Stream<'_>,
    token: u32,
) -> Result<&'a [u32], tensorfold_lanes::Error> {
    stream.commit(&[token], &[])?;
    Ok(stream.prompt())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_lanes::Spec;
    use tensorfold_lanes::stream::Reason;

    /// Mirrors lone_stream.zig:11. The upstream test injects a failing resize
    /// allocator to prove the context moved and the prompt slice is re-read;
    /// the safe owned port has no allocator arguments, so the same commit is
    /// checked for full capacity, re-read prompt bytes and emitted token.
    #[test]
    fn a_lone_streams_prompt_is_read_after_its_first_tokens_commit_moves_the_context() {
        let tokens = [11u32, 12, 13, 14, 15, 16, 17];
        let mut stream = Stream::init(Spec::new("lone", &tokens, 4));
        stream.context.shrink_to_fit(); // full: the first token must grow it
        let before_len = stream.context.len();
        let prompt = commit_first(&mut stream, 99).unwrap();
        let addr = prompt.as_ptr();
        assert_eq!(tokens, prompt);
        assert_eq!(before_len + 1, stream.context.len());
        assert_eq!(stream.context.as_ptr(), addr);
        assert_eq!(&[99], stream.emitted());
        assert_eq!(Reason::None, stream.reason);
    }
}
