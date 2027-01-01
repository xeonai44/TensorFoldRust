//! Step-5's model host metadata: glue table, format cache and attention flag.
//!
//! Port of the host half of `zig/src/families/step5/model.zig` (149 lines):
//! the `glue_names`/`Glue` table, the per-(bits, group) tensor-unit format
//! cache (`addMm`/`mmFor`, at most four and `TooManyStep5Formats`), the
//! `attend_nax` shape gate (192 dims, 16 query heads a KV group) and the
//! vision checkpoint key. Metal devices, pipelines, checkpoint buffers,
//! `vision.Vision.load`, `rows.Pipelines` and `route.source` need a device and
//! stay gaps.

use crate::config::Config;

/// The nineteen glue kernels compiled from `step5_glue ++ step5_sparse`, in
/// `pipe` order.
///
/// Upstream: `model.zig:18  pub const glue_names`.
pub const GLUE_NAMES: [&str; 19] = [
    "s5_embed",
    "s5_norm",
    "s5_final_norm",
    "s5_qk",
    "s5_copy",
    "s5_gate",
    "s5_swiglu",
    "s5_add",
    "s5_moe_add",
    "s5_index_weights",
    "s5_index_norm",
    "s5_summarize",
    "s5_score",
    "s5_select",
    "s5_attend",
    "s5_sort",
    "s5_rows_by_order",
    "s5_copy32",
    "s5_widen",
];

/// The glue entries; the enum's order is upstream's `@backingInt` order.
///
/// Upstream: `model.zig:19  pub const Glue`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Glue {
    Embed,
    Norm,
    FinalNorm,
    Qk,
    Copy,
    Gate,
    Swiglu,
    Add,
    MoeAdd,
    IndexWeights,
    IndexNorm,
    Summarize,
    Score,
    Select,
    Attend,
    Sort,
    RowsByOrder,
    Copy32,
    Widen,
}

impl Glue {
    /// Every glue entry in backing order.
    pub const ALL: [Glue; 19] = [
        Glue::Embed,
        Glue::Norm,
        Glue::FinalNorm,
        Glue::Qk,
        Glue::Copy,
        Glue::Gate,
        Glue::Swiglu,
        Glue::Add,
        Glue::MoeAdd,
        Glue::IndexWeights,
        Glue::IndexNorm,
        Glue::Summarize,
        Glue::Score,
        Glue::Select,
        Glue::Attend,
        Glue::Sort,
        Glue::RowsByOrder,
        Glue::Copy32,
        Glue::Widen,
    ];

    /// The pipeline slot `pipe` indexes.
    ///
    /// Upstream: `model.zig:132  pub fn pipe`.
    #[must_use]
    pub fn index(self) -> usize {
        self as usize
    }

    /// The kernel's name in `glue_names`.
    #[must_use]
    pub fn name(self) -> &'static str {
        GLUE_NAMES[self.index()]
    }

    /// The entry a kernel name names.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Glue> {
        GLUE_NAMES
            .iter()
            .position(|n| *n == name)
            .map(|i| Glue::ALL[i])
    }
}

/// One prompt chunk's tensor-unit matmul format: `bits` and `group`.
///
/// Upstream: `model.zig:15  pub const Mm` (the host half; `pipes` is device).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mm {
    pub bits: u8,
    pub group: usize,
}

/// The most formats a model compiles pipelines for.
///
/// Upstream: `model.zig:35  mm: [4]Mm`.
pub const MAX_FORMATS: usize = 4;

/// The model's format cache refusal.
///
/// Upstream: `model.zig:110  error.TooManyStep5Formats`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelError {
    TooManyStep5Formats,
}

impl std::fmt::Display for ModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("TooManyStep5Formats")
    }
}

impl std::error::Error for ModelError {}

/// The tensor-unit formats loaded so far, in compile order.
///
/// Upstream: `model.zig:35`-`:36` (`mm`, `mms`) and `:108`-`:129`
/// (`addMm`, `mmFor`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ModelFormats {
    entries: Vec<Mm>,
}

impl ModelFormats {
    /// The loaded formats in compile order.
    #[must_use]
    pub fn entries(&self) -> &[Mm] {
        &self.entries
    }

    /// How many distinct formats are loaded.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether no format is loaded yet.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The slot of `w`'s format, if loaded.
    ///
    /// Upstream: `model.zig:127  pub fn mmFor`.
    #[must_use]
    pub fn mm_for(&self, w: Mm) -> Option<usize> {
        self.entries
            .iter()
            .position(|f| f.bits == w.bits && f.group == w.group)
    }

    /// Add `w`'s format when not yet loaded; returns whether one was added.
    ///
    /// Upstream: `model.zig:108  fn addMm`.
    ///
    /// # Errors
    /// [`ModelError::TooManyStep5Formats`] when a fifth distinct format is
    /// requested.
    pub fn add_mm(&mut self, w: Mm) -> Result<bool, ModelError> {
        if self.mm_for(w).is_some() {
            return Ok(false);
        }
        if self.entries.len() == MAX_FORMATS {
            return Err(ModelError::TooManyStep5Formats);
        }
        self.entries.push(w);
        Ok(true)
    }
}

/// Whether the model compiles the prompt-attention tensor-unit pipeline:
/// 192 head dims and 16 query heads a KV group.
///
/// Upstream: `model.zig:85  if (c.head_dim == 192 and c.heads == 16 * c.kv_heads)`.
#[must_use]
pub fn attend_nax(c: &Config) -> bool {
    c.head_dim == 192 && c.heads == 16 * c.kv_heads
}

/// The checkpoint tensor whose presence loads the image tower.
///
/// Upstream: `model.zig:92  m.checkpoint.has("vision_model.conv1.weight")`.
pub const VISION_TENSOR: &str = "vision_model.conv1.weight";

/// Whether the checkpoint's tensor presence loads a vision tower.
///
/// Upstream: `model.zig:92`.
#[must_use]
pub fn has_vision(has_conv1: bool) -> bool {
    has_conv1
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: the glue table and enum indices agree with `model.zig:18`-`:19`
    /// and `pipe` (`model.zig:132`).
    #[test]
    fn port_added_glue_names_and_indices_follow_the_backing_order() {
        assert_eq!(GLUE_NAMES.len(), 19);
        assert_eq!(Glue::ALL.len(), 19);
        for (i, g) in Glue::ALL.iter().enumerate() {
            assert_eq!(g.index(), i);
            assert_eq!(g.name(), GLUE_NAMES[i]);
            assert_eq!(Glue::from_name(GLUE_NAMES[i]), Some(*g));
        }
        assert_eq!(Glue::Embed.name(), "s5_embed");
        assert_eq!(Glue::Widen.name(), "s5_widen");
        assert_eq!(Glue::from_name("s5_missing"), None);
        assert_eq!(GLUE_NAMES[13], "s5_select");
        assert_eq!(GLUE_NAMES[14], "s5_attend");
    }

    /// Port-added: the format cache deduplicates `(bits, group)`, keeps compile
    /// order and refuses a fifth format (`model.zig:108`-`:129`).
    #[test]
    fn port_added_model_formats_cache_and_refuse_a_fifth_format() {
        let mut m = ModelFormats::default();
        assert!(m.is_empty());
        let formats = [
            Mm { bits: 4, group: 32 },
            Mm { bits: 4, group: 64 },
            Mm { bits: 8, group: 32 },
            Mm { bits: 8, group: 64 },
        ];
        for (i, f) in formats.iter().enumerate() {
            assert_eq!(m.add_mm(*f), Ok(true));
            assert_eq!(m.mm_for(*f), Some(i));
            assert_eq!(m.add_mm(*f), Ok(false));
            assert_eq!(m.len(), i + 1);
        }
        assert_eq!(m.entries(), &formats);
        assert_eq!(
            m.add_mm(Mm { bits: 6, group: 64 }),
            Err(ModelError::TooManyStep5Formats)
        );
        assert_eq!(MAX_FORMATS, 4);
    }

    /// Port-added: `attend_nax` admits 192 dims at 16 query heads a KV group,
    /// and the vision key/predicate follow `model.zig:85`-`:92`.
    #[test]
    fn port_added_attend_nax_gate_and_vision_key() {
        let mut c = Config::default();
        assert_eq!((c.head_dim, c.heads, c.kv_heads), (192, 64, 4));
        assert!(attend_nax(&c));
        c.heads = 32;
        assert!(!attend_nax(&c));
        c.heads = 64;
        c.head_dim = 128;
        assert!(!attend_nax(&c));
        c.head_dim = 192;
        c.kv_heads = 8;
        assert!(!attend_nax(&c));
        c.heads = 128;
        assert!(attend_nax(&c));
        assert_eq!(VISION_TENSOR, "vision_model.conv1.weight");
        assert!(has_vision(true));
        assert!(!has_vision(false));
        assert_eq!(
            ModelError::TooManyStep5Formats.to_string(),
            "TooManyStep5Formats"
        );
    }
}
