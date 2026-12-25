//! The family's refusal names shared by config, image, weights and HIP planning.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DotsError {
    BadDotsConfig,
    UnsupportedDotsConfig,
    BadEos,
}

impl DotsError {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            DotsError::BadDotsConfig => "BadDotsConfig",
            DotsError::UnsupportedDotsConfig => "UnsupportedDotsConfig",
            DotsError::BadEos => "BadEos",
        }
    }
}

impl std::fmt::Display for DotsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for DotsError {}
