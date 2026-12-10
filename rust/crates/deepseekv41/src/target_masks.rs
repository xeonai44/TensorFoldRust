//! Remap tree grammar masks to the chain rows selected by the resolver.
//!
//! Port of `families/deepseek_v41/target_masks.zig` (11 lines).

/// Why the grammar masks are refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InvalidGrammarMasks;

impl std::fmt::Display for InvalidGrammarMasks {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("InvalidGrammarMasks")
    }
}

impl std::error::Error for InvalidGrammarMasks {}

/// The masks of the selected rows: `tree_rows` rows of `masks`, taken at each
/// of `rows` (target_masks.zig:4).
///
/// # Errors
/// [`InvalidGrammarMasks`] for a zero tree or a mask table that is not a
/// multiple of the tree's rows.
///
/// # Panics
/// When a selected row is past the tree, as upstream's indexing is.
pub fn chain(
    masks: &[u32],
    tree_rows: usize,
    rows: &[u8],
) -> Result<Vec<u32>, InvalidGrammarMasks> {
    if masks.is_empty() {
        return Ok(Vec::new());
    }
    if tree_rows == 0 || masks.len() % tree_rows != 0 {
        return Err(InvalidGrammarMasks);
    }
    let words = masks.len() / tree_rows;
    let mut out = Vec::with_capacity(rows.len() * words);
    for row in rows {
        out.extend_from_slice(&masks[*row as usize * words..][..words]);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_selected_rows_are_taken_in_order() {
        let masks = [1u32, 2, 3, 4, 5, 6];
        // three rows of two words
        assert_eq!(chain(&masks, 3, &[2, 0]).unwrap(), [5, 6, 1, 2]);
        assert_eq!(chain(&masks, 3, &[]).unwrap(), Vec::<u32>::new());
        // no masks is no work
        assert_eq!(chain(&[], 3, &[0]).unwrap(), Vec::<u32>::new());
        // a zero tree or a ragged table refuses
        assert_eq!(chain(&masks, 0, &[0]).err(), Some(InvalidGrammarMasks));
        assert_eq!(chain(&masks, 4, &[0]).err(), Some(InvalidGrammarMasks));
    }
}
