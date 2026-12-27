//! Flash Next's unchanged built-in table; common owners interpret each
//! existing backend recipe.
//!
//! Port of `zig/src/families/flashnext/proposal_table.zig` (2 lines).

/// The draft vocabulary table as shipped.
pub const TEXT: &str = include_str!("../../../kernels/flashnext/draft_vocab_default.txt");

#[cfg(test)]
mod tests {
    #[test]
    fn the_builtin_table_is_present() {
        assert!(!super::TEXT.is_empty());
    }
}
