//! MRL response normalization acts on completed float32 vectors,
//! independently for each input.
//!
//! Port of `zig/src/core/embedding_vector.zig` (14 lines).

/// The normalization's refusals (upstream's set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmbeddingError {
    NonFiniteEmbedding,
    ZeroEmbeddingNorm,
}

impl std::fmt::Display for EmbeddingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            EmbeddingError::NonFiniteEmbedding => "NonFiniteEmbedding",
            EmbeddingError::ZeroEmbeddingNorm => "ZeroEmbeddingNorm",
        })
    }
}

impl std::error::Error for EmbeddingError {}

/// Normalize one vector to unit length in float64 (upstream
/// embedding_vector.zig:4 normalize).
pub fn normalize(values: &mut [f32]) -> Result<(), EmbeddingError> {
    let mut square: f64 = 0.0;
    for value in values.iter() {
        if !value.is_finite() {
            return Err(EmbeddingError::NonFiniteEmbedding);
        }
        let x: f64 = *value as f64;
        square += x * x;
    }
    if square == 0.0 {
        return Err(EmbeddingError::ZeroEmbeddingNorm);
    }
    let norm = square.sqrt();
    for value in values.iter_mut() {
        *value = (*value as f64 / norm) as f32;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_vector_normalizes_or_refuses() {
        let mut v = [3.0f32, 4.0];
        normalize(&mut v).unwrap();
        assert!((v[0] - 0.6).abs() < 1e-7 && (v[1] - 0.8).abs() < 1e-7);
        assert_eq!(normalize(&mut [0.0, 0.0]), Err(EmbeddingError::ZeroEmbeddingNorm));
        assert_eq!(normalize(&mut [f32::NAN]), Err(EmbeddingError::NonFiniteEmbedding));
    }
}
