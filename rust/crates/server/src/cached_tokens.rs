//! No reply or counter claims more cached tokens than its prompt holds
//! (issue #1899).

/// The engine's count clamped to the prompt: the reply, its done line and the
/// counter use one value.
pub fn within(cached: Option<u32>, prompt_len: usize) -> usize {
    (cached.unwrap_or(0) as usize).min(prompt_len)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cached_count_never_exceeds_the_prompt_len() {
        assert_eq!(within(Some(10), 100), 10);
        assert_eq!(within(Some(200), 100), 100);
        assert_eq!(within(None, 100), 0);
        assert_eq!(within(Some(0), 0), 0);
    }
}
