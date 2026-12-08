//! Embedding batches borrow request storage until completion and declare
//! each independent input's token boundary.
//!
//! Port of `zig/src/core/lanes/embedding.zig` (65 lines).

/// The embedding surface's facts (upstream embedding.zig:4 Info).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Info<'a> {
    pub dimensions: u32,
    pub vocabulary: u32,
    pub max_batch_tokens: u32,
    pub max_inputs: u32,
    /// The declared MRL widths.
    pub mrl_dimensions: &'a [u32],
    /// Every width from this one to `dimensions` crops (a model trained
    /// for any MRL width); 0: only the list's.
    pub mrl_min: u32,
}

impl Default for Info<'_> {
    fn default() -> Info<'static> {
        Info {
            dimensions: 0,
            vocabulary: 0,
            max_batch_tokens: 0,
            max_inputs: 128,
            mrl_dimensions: &[],
            mrl_min: 0,
        }
    }
}

/// The embedding refusals (upstream's set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmbeddingError {
    UnsupportedEmbeddingDimension,
    MrlNotDeclared,
    InvalidEmbeddingBatch,
    InvalidEmbeddingToken,
    EmbeddingOutputAliasesInput,
    Overflow,
}

impl std::fmt::Display for EmbeddingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            EmbeddingError::UnsupportedEmbeddingDimension => "UnsupportedEmbeddingDimension",
            EmbeddingError::MrlNotDeclared => "MrlNotDeclared",
            EmbeddingError::InvalidEmbeddingBatch => "InvalidEmbeddingBatch",
            EmbeddingError::InvalidEmbeddingToken => "InvalidEmbeddingToken",
            EmbeddingError::EmbeddingOutputAliasesInput => "EmbeddingOutputAliasesInput",
            EmbeddingError::Overflow => "Overflow",
        })
    }
}

impl std::error::Error for EmbeddingError {}

impl Info<'_> {
    /// The width to reply with: the request's if the model declares it
    /// (the MRL list, the range's floor, or the full width), else the
    /// full one (upstream embedding.zig:11 dimension).
    pub fn dimension(&self, requested: Option<u32>) -> Result<u32, EmbeddingError> {
        let Some(n) = requested else {
            return Ok(self.dimensions);
        };
        if n == 0 || n > self.dimensions {
            return Err(EmbeddingError::UnsupportedEmbeddingDimension);
        }
        if self.mrl_dimensions.is_empty() && self.mrl_min == 0 {
            return Err(EmbeddingError::MrlNotDeclared);
        }
        if n == self.dimensions || self.mrl_dimensions.contains(&n) {
            return Ok(n);
        }
        if self.mrl_min > 0 && n >= self.mrl_min {
            return Ok(n);
        }
        Err(EmbeddingError::UnsupportedEmbeddingDimension)
    }
}

/// One batch: the inputs' token ends, the output width and its storage
/// (upstream embedding.zig:27 Batch).
pub struct Batch<'a> {
    pub ends: &'a [u32],
    pub dimensions: u32,
    pub output: &'a mut [f32],
}

fn overlap(a: &[u8], b: &[u8]) -> bool {
    if a.is_empty() || b.is_empty() {
        return false;
    }
    let ap = a.as_ptr() as usize;
    let bp = b.as_ptr() as usize;
    if ap <= bp {
        bp - ap < a.len()
    } else {
        ap - bp < b.len()
    }
}

impl Batch<'_> {
    /// The batch fits the surface: every end a growing token boundary over
    /// the context, every token in the vocabulary, the output one width an
    /// input, and no output aliasing the request's storage (upstream
    /// embedding.zig:33 validate).
    pub fn validate(
        &self,
        info: Info<'_>,
        tokens: &[u32],
        context: u32,
    ) -> Result<(), EmbeddingError> {
        if info.dimensions == 0
            || info.vocabulary == 0
            || info.max_batch_tokens == 0
            || self.dimensions != info.dimensions
            || self.ends.is_empty()
            || self.ends.len() > info.max_inputs as usize
            || tokens.is_empty()
            || tokens.len() > info.max_batch_tokens as usize
        {
            return Err(EmbeddingError::InvalidEmbeddingBatch);
        }
        let values = self
            .ends
            .len()
            .checked_mul(info.dimensions as usize)
            .ok_or(EmbeddingError::Overflow)?;
        if self.output.len() != values {
            return Err(EmbeddingError::InvalidEmbeddingBatch);
        }
        let mut at: usize = 0;
        for end in self.ends {
            if *end as usize <= at
                || *end as usize > tokens.len()
                || (context > 0 && *end as usize - at > context as usize)
            {
                return Err(EmbeddingError::InvalidEmbeddingBatch);
            }
            at = *end as usize;
        }
        if at != tokens.len() {
            return Err(EmbeddingError::InvalidEmbeddingBatch);
        }
        if tokens.iter().any(|t| *t >= info.vocabulary) {
            return Err(EmbeddingError::InvalidEmbeddingToken);
        }
        // the output's bytes against the request's (an erased caller could alias)
        let out_bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(self.output.as_ptr() as *const u8, self.output.len() * 4) };
        let token_bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(tokens.as_ptr() as *const u8, tokens.len() * 4) };
        let end_bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(self.ends.as_ptr() as *const u8, self.ends.len() * 4) };
        if overlap(out_bytes, token_bytes) || overlap(out_bytes, end_bytes) {
            return Err(EmbeddingError::EmbeddingOutputAliasesInput);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_mrl_range_takes_every_width_from_its_least_to_the_full_one_a_list_takes_its_own_widths() {
        // upstream embedding.zig:56's test
        let range = Info { dimensions: 4096, vocabulary: 10, max_batch_tokens: 8, mrl_min: 32, ..Info::default() };
        for n in [32u32, 384, 2049, 4096] {
            assert_eq!(range.dimension(Some(n)), Ok(n));
        }
        for n in [0u32, 31, 4097] {
            assert_eq!(range.dimension(Some(n)), Err(EmbeddingError::UnsupportedEmbeddingDimension));
        }
        assert_eq!(range.dimension(None), Ok(4096));
        let list = Info { dimensions: 8, vocabulary: 10, max_batch_tokens: 8, mrl_dimensions: &[2, 4], ..Info::default() };
        assert_eq!(list.dimension(Some(4)), Ok(4));
        assert_eq!(list.dimension(Some(3)), Err(EmbeddingError::UnsupportedEmbeddingDimension));
        let none = Info { dimensions: 8, vocabulary: 10, max_batch_tokens: 8, ..Info::default() };
        assert_eq!(none.dimension(Some(4)), Err(EmbeddingError::MrlNotDeclared));
        assert_eq!(none.dimension(None), Ok(8));
    }

    #[test]
    fn the_batch_validates_its_boundaries_tokens_and_output() {
        let info = Info { dimensions: 4, vocabulary: 10, max_batch_tokens: 8, ..Info::default() };
        let tokens = [1u32, 2, 3, 4];
        let mut output = [0f32; 8]; // two inputs x four
        let batch = Batch { ends: &[2, 4], dimensions: 4, output: &mut output };
        assert_eq!(batch.validate(info, &tokens, 0), Ok(()));
        // a non-growing or over-long end refuses
        let mut out2 = [0f32; 8];
        assert_eq!(
            Batch { ends: &[3, 3], dimensions: 4, output: &mut out2 }.validate(info, &tokens, 0),
            Err(EmbeddingError::InvalidEmbeddingBatch)
        );
        assert_eq!(
            Batch { ends: &[2], dimensions: 4, output: &mut out2[..4] }.validate(info, &tokens, 0),
            Err(EmbeddingError::InvalidEmbeddingBatch)
        );
        // a context bound cuts
        assert_eq!(batch.validate(info, &tokens, 1), Err(EmbeddingError::InvalidEmbeddingBatch));
        // an out-of-vocabulary token refuses
        let bad = [1u32, 2, 3, 10];
        assert_eq!(batch.validate(info, &bad, 0), Err(EmbeddingError::InvalidEmbeddingToken));
        // a wrong output size refuses
        let mut short = [0f32; 3];
        assert_eq!(
            Batch { ends: &[2, 4], dimensions: 4, output: &mut short }.validate(info, &tokens, 0),
            Err(EmbeddingError::InvalidEmbeddingBatch)
        );
    }
}
