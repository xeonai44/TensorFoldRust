//! Typed Cosmos3 operator geometry; checkpoint aliases and tensor names
//! require a publisher fixture first.
//!
//! Port of `zig/src/families/cosmos3/config.zig` (40 lines).

/// Why the geometry was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    TextGeometry,
    VisionGeometry,
    NormEpsilon,
    PatchGrid,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::TextGeometry => "TextGeometry",
            Error::VisionGeometry => "VisionGeometry",
            Error::NormEpsilon => "NormEpsilon",
            Error::PatchGrid => "PatchGrid",
        })
    }
}

impl std::error::Error for Error {}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Text {
    pub hidden: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub vocab: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vision {
    pub hidden: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub heads: usize,
    pub patch: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormSite {
    Patch,
    Merged,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    pub text: Text,
    pub vision: Vision,
    pub norm_site: NormSite,
    pub eps: f64,
}

impl Config {
    /// Upstream: `config.zig:15  pub fn validate`.
    ///
    /// # Errors
    /// [`Error::TextGeometry`], [`Error::VisionGeometry`] or
    /// [`Error::NormEpsilon`].
    pub fn validate(&self) -> Result<(), Error> {
        let text = self.text;
        if text.layers != 28
            || text.hidden == 0
            || text.intermediate == 0
            || text.vocab == 0
            || text.heads == 0
            || text.kv_heads == 0
            || text.head_dim == 0
            || text.heads % text.kv_heads != 0
            || text.head_dim % 2 != 0
        {
            return Err(Error::TextGeometry);
        }
        if text
            .heads
            .checked_mul(text.head_dim)
            .ok_or(Error::TextGeometry)?
            != text.hidden
        {
            return Err(Error::TextGeometry);
        }
        let vision = self.vision;
        if vision.hidden == 0
            || vision.intermediate == 0
            || vision.layers == 0
            || vision.heads == 0
            || vision.patch == 0
            || vision.hidden % vision.heads != 0
        {
            return Err(Error::VisionGeometry);
        }
        _ = self.merged_width()?;
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(Error::NormEpsilon);
        }
        Ok(())
    }

    /// Upstream: `config.zig:29  pub fn mergedWidth`.
    ///
    /// # Errors
    /// [`Error::VisionGeometry`] on multiplication overflow.
    pub fn merged_width(&self) -> Result<usize, Error> {
        self.vision
            .hidden
            .checked_mul(4)
            .ok_or(Error::VisionGeometry)
    }

    /// Upstream: `config.zig:33  pub fn normWidth`.
    ///
    /// # Errors
    /// [`Error::VisionGeometry`] on multiplication overflow.
    pub fn norm_width(&self) -> Result<usize, Error> {
        match self.norm_site {
            NormSite::Patch => Ok(self.vision.hidden),
            NormSite::Merged => self.merged_width(),
        }
    }

    /// Grid dimensions count encoder patches, before merging adjacent 2x2
    /// neighborhoods.
    ///
    /// Upstream: `config.zig:37  pub fn imageTokens`.
    ///
    /// # Errors
    /// The geometry refusals or [`Error::PatchGrid`].
    pub fn image_tokens(&self, rows: usize, cols: usize) -> Result<usize, Error> {
        self.validate()?;
        if rows == 0 || cols == 0 || rows % 2 != 0 || cols % 2 != 0 {
            return Err(Error::PatchGrid);
        }
        (rows / 2)
            .checked_mul(cols / 2)
            .ok_or(Error::PatchGrid)
    }
}
