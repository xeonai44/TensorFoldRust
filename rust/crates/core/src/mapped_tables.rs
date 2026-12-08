//! Payload bytes left in mapped Qwen4 lexical tables, shared by serving
//! admission and checkpoint reports.
//!
//! Port of `zig/src/core/mapped_tables.zig` (47 lines).

/// Whether the tensor name is a lexical n-gram table's
/// (upstream mapped_tables.zig:4 qwen4).
pub fn qwen4(name: &str) -> bool {
    name.contains(".ple.ple_embedding.ngram_embedding.")
}

/// The payload bytes of the lexical tensors in a header, each entry's span,
/// refusing a reversed range and an overflowing total (upstream
/// mapped_tables.zig:8 bytes).
pub fn bytes<'a>(
    header: impl Iterator<Item = (&'a str, (u64, u64))>,
) -> Result<u64, TablesError> {
    let mut total: u64 = 0;
    for (name, (begin, end)) in header {
        if !qwen4(name) {
            continue;
        }
        if end < begin {
            return Err(TablesError::MappedTableRange);
        }
        total = total
            .checked_add(end - begin)
            .ok_or(TablesError::Overflow)?;
    }
    Ok(total)
}

/// The mapped-table refusals (upstream's set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TablesError {
    MappedTableRange,
    Overflow,
}

impl std::fmt::Display for TablesError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            TablesError::MappedTableRange => "MappedTableRange",
            TablesError::Overflow => "Overflow",
        })
    }
}

impl std::error::Error for TablesError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn count_the_lexical_tensor_rule_without_counting_embeddings_or_projections() {
        // upstream mapped_tables.zig:22's test
        let header = [
            ("model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight", (64u64, 64 + 4096)),
            ("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight", (64, 64 + 2048)),
            ("model.embed_tokens.weight", (64, 64 + 512)),
            ("model.layers.1.ple.key_proj.weight", (64, 64 + 1024)),
        ];
        assert_eq!(bytes(header.into_iter()), Ok(6144));
        assert!(!qwen4("model.layers.1.ple.ple_embedding.ngram_heads_offsets"));
    }

    #[test]
    fn malformed_ranges_and_aggregate_overflow_are_refused() {
        // upstream mapped_tables.zig:36's test
        let first = "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight";
        assert_eq!(
            bytes([(first, (2u64, 1u64))].into_iter()),
            Err(TablesError::MappedTableRange)
        );
        assert_eq!(
            bytes(
                [
                    (first, (0u64, u64::MAX)),
                    ("model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight", (0, 1)),
                ]
                .into_iter()
            ),
            Err(TablesError::Overflow)
        );
    }
}
