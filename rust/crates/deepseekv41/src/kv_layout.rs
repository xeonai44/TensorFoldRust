//! DeepSeek-V4.1's paged cache families: `comp.L` (compressed KV) and
//! `index_k.L` (index keys) per KV source layer.
//!
//! Port of `zig/src/families/deepseek_v41/kv/layout.zig` (129 lines) and its
//! test (`layout.zig:110`). Families are built over names owned by this
//! [`Layout`], so the borrows core's [`PoolLayout`] needs stay valid while the
//! layout is alive.

use tensorfold_core::session_pool::{Family, Layout as PoolLayout};

/// Upstream: `layout.zig:7  pub const KvFormat`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KvFormat {
    #[default]
    Fp8,
    Fp4,
}

/// Upstream: `layout.zig:8  pub const IndexFormat`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum IndexFormat {
    #[default]
    Fp8,
    Bf16,
}

/// Upstream: `layout.zig:10  pub fn compRowBytes`.
#[must_use]
pub fn comp_row_bytes(f: KvFormat) -> u32 {
    match f {
        KvFormat::Fp8 => 584,
        KvFormat::Fp4 => 384,
    }
}

/// Upstream: `layout.zig:17  pub fn indexRowBytes`.
#[must_use]
pub fn index_row_bytes(f: IndexFormat) -> u32 {
    match f {
        IndexFormat::Fp8 => 132,
        IndexFormat::Bf16 => 256,
    }
}

/// Upstream: `layout.zig:24  pub const Options`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Options {
    pub kv: KvFormat,
    pub index: IndexFormat,
    /// `TF_DSV41_KV_SPLIT`: the comp families sharded by logical page over the
    /// TP ranks.
    pub split: bool,
    pub page: u32,
}

impl Default for Options {
    fn default() -> Self {
        Options { kv: KvFormat::Fp8, index: IndexFormat::Fp8, split: false, page: 256 }
    }
}

/// Upstream: `layout.zig:32  pub const max_sources`.
pub const MAX_SOURCES: usize = 8;

/// The layout's refusal.
///
/// Upstream: `fromConfig` / `add`'s error set (`layout.zig:44`, `layout.zig:56`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayoutError {
    NoKvSources,
    TooManySources,
    BadRatio,
}

impl std::fmt::Display for LayoutError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            LayoutError::NoKvSources => "NoKvSources",
            LayoutError::TooManySources => "TooManySources",
            LayoutError::BadRatio => "BadRatio",
        })
    }
}

impl std::error::Error for LayoutError {}

/// The config fields [`Layout::from_config`] reads (`layers`, `isKvSource`,
/// `compressRatio` upstream).
pub trait KvConfig {
    fn layers(&self) -> u32;
    fn is_kv_source(&self, layer: u32) -> bool;
    fn compress_ratio(&self, layer: u32) -> u32;
}

/// One family's geometry without its name (the name lives in
/// [`Layout::names`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FamSpec {
    ratio: u32,
    row_bytes: u32,
    split: bool,
}

/// One KV source layer's families, split families included.
///
/// Upstream: `layout.zig:34  pub const Layout`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    pub opts: Options,
    fams: Vec<FamSpec>,
    names: Vec<String>,
    /// The KV source layers, in order.
    pub sources: Vec<u32>,
}

impl Default for Layout {
    fn default() -> Self {
        self::Layout::new(Options::default())
    }
}

impl Layout {
    fn new(opts: Options) -> Layout {
        Layout { opts, fams: Vec::new(), names: Vec::new(), sources: Vec::new() }
    }

    /// The families of every KV source layer of a config.
    ///
    /// Upstream: `layout.zig:44  pub fn fromConfig`.
    ///
    /// # Errors
    /// [`LayoutError::NoKvSources`] when no layer is a KV source, or the
    /// errors of [`Layout::add`].
    pub fn from_config<C: KvConfig>(cfg: &C, opts: Options) -> Result<Layout, LayoutError> {
        let mut l = Layout::new(opts);
        for layer in 0..cfg.layers() {
            if !cfg.is_kv_source(layer) {
                continue;
            }
            l.add(layer, cfg.compress_ratio(layer))?;
        }
        if l.sources.is_empty() {
            return Err(LayoutError::NoKvSources);
        }
        Ok(l)
    }

    /// One KV source layer at a compression ratio (1 or 2).
    ///
    /// Upstream: `layout.zig:56  pub fn add`.
    ///
    /// # Errors
    /// [`LayoutError::TooManySources`] past [`MAX_SOURCES`], or
    /// [`LayoutError::BadRatio`] when the ratio is zero or does not divide the
    /// page.
    pub fn add(&mut self, layer: u32, ratio: u32) -> Result<(), LayoutError> {
        if self.sources.len() == MAX_SOURCES {
            return Err(LayoutError::TooManySources);
        }
        if ratio == 0 || self.opts.page % ratio != 0 {
            return Err(LayoutError::BadRatio);
        }
        self.sources.push(layer);
        self.push("comp", layer, FamSpec { ratio, row_bytes: comp_row_bytes(self.opts.kv), split: self.opts.split });
        self.push("index_k", layer, FamSpec { ratio, row_bytes: index_row_bytes(self.opts.index), split: false });
        Ok(())
    }

    fn push(&mut self, kind: &str, layer: u32, f: FamSpec) {
        self.names.push(format!("{kind}.{layer}"));
        self.fams.push(f);
    }

    /// The families, named from this layout's own storage (a fresh `Vec` of
    /// borrowed families, re-bound on every call like upstream's `families`).
    ///
    /// Upstream: `layout.zig:73  pub fn families`.
    #[must_use]
    pub fn families(&self) -> Vec<Family<'_>> {
        self.fams
            .iter()
            .zip(self.names.iter())
            .map(|(f, name)| Family { name: name.as_str(), ratio: f.ratio, row_bytes: f.row_bytes, split: f.split })
            .collect()
    }

    /// The pool's layout over these families.
    ///
    /// Upstream: `layout.zig:79  pub fn pool`. The returned families borrow
    /// `self`, so use it before mutating the layout.
    #[must_use]
    pub fn pool_vec(&self) -> (Vec<Family<'_>>, u32) {
        (self.families(), self.opts.page)
    }

    /// The pool's layout as core's [`PoolLayout`] (built over `families`).
    #[must_use]
    pub fn pool_with<'a>(families: &'a [Family<'a>], page: u32) -> PoolLayout<'a> {
        PoolLayout { families, page }
    }

    /// The family index of `comp.L` / `index_k.L`.
    ///
    /// Upstream: `layout.zig:84  pub fn compOf`.
    #[must_use]
    pub fn comp_of(&self, layer: u32) -> Option<u32> {
        self.sources.iter().position(|&s| s == layer).map(|i| (2 * i) as u32)
    }

    /// Upstream: `layout.zig:89  pub fn indexOf`.
    #[must_use]
    pub fn index_of(&self, layer: u32) -> Option<u32> {
        self.comp_of(layer).map(|c| c + 1)
    }

    /// A rank's pool bytes a token (world: the TP ranks the split families
    /// shard over).
    ///
    /// Upstream: `layout.zig:94  pub fn bytesPerToken`.
    #[must_use]
    pub fn bytes_per_token(&self, world: u32) -> f64 {
        let fams = self.families();
        let pool = Self::pool_with(&fams, self.opts.page);
        pool.bytes_per_token(if self.opts.split { world } else { 1 })
    }
}

/// The release topology (config.json's `kv_source_layer_ids` and
/// `compress_ratios`), for tests and offline pricing.
///
/// Upstream: `layout.zig:100  pub const Release`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Release {
    pub layers: u32,
}

impl Release {
    #[must_use]
    pub fn new() -> Release {
        Release { layers: 43 }
    }
}

impl KvConfig for Release {
    fn layers(&self) -> u32 {
        self.layers
    }

    fn is_kv_source(&self, layer: u32) -> bool {
        layer == 2 || layer == 8 || layer == 14 || layer == 20
    }

    fn compress_ratio(&self, layer: u32) -> u32 {
        if !(2..40).contains(&layer) {
            0
        } else if layer < 20 {
            2
        } else {
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `layout.zig:110`: the release's families: 1,790 B a token
    /// replicated, 1,060 split, the FP4 and bf16 variants.
    #[test]
    fn the_releases_families_byte_counts() {
        let rel = Release::new();
        let l = Layout::from_config(&rel, Options { page: 256, ..Options::default() }).unwrap();
        let fams = l.families();
        assert_eq!(fams.len(), 8);
        assert_eq!(fams[0].name, "comp.2");
        assert_eq!(fams[7].name, "index_k.20");
        assert_eq!(fams[6].ratio, 1);
        assert!((l.bytes_per_token(2) - 1790.0).abs() < 1e-9);
        let s = Layout::from_config(&rel, Options { split: true, page: 256, ..Options::default() }).unwrap();
        assert!((s.bytes_per_token(2) - 1060.0).abs() < 1e-9);
        assert!((s.bytes_per_token(1) - 1790.0).abs() < 1e-9);
        let f4 = Layout::from_config(
            &rel,
            Options { kv: KvFormat::Fp4, split: true, page: 256, ..Options::default() },
        )
        .unwrap();
        assert!((f4.bytes_per_token(2) - 810.0).abs() < 1e-9); // A + FP4 comp
        let bf = Layout::from_config(
            &rel,
            Options { index: IndexFormat::Bf16, page: 256, ..Options::default() },
        )
        .unwrap();
        assert!((bf.bytes_per_token(1) - 2100.0).abs() < 1e-9);
        assert_eq!(l.comp_of(20), Some(6));
        assert_eq!(l.index_of(8), Some(3));
        // names are re-bound from the value's own storage on every call (the
        // upstream `moved`/`m = moved` check)
        let m = l.clone();
        assert_eq!(m.families()[4].name, "comp.14");
    }

    /// Port-added: refusal paths (`NoKvSources`, `BadRatio`, `TooManySources`).
    #[test]
    fn layout_refuses_bad_configs() {
        struct Empty;
        impl KvConfig for Empty {
            fn layers(&self) -> u32 {
                4
            }
            fn is_kv_source(&self, _: u32) -> bool {
                false
            }
            fn compress_ratio(&self, _: u32) -> u32 {
                0
            }
        }
        assert_eq!(
            Layout::from_config(&Empty, Options { page: 256, ..Options::default() }),
            Err(LayoutError::NoKvSources)
        );
        let rel = Release::new();
        let mut l = Layout::new(Options { page: 256, ..Options::default() });
        assert_eq!(l.add(2, 0), Err(LayoutError::BadRatio));
        assert_eq!(l.add(2, 3), Err(LayoutError::BadRatio));
        for i in 0..MAX_SOURCES {
            l.add(i as u32, 1).unwrap();
        }
        assert_eq!(l.add(99, 1), Err(LayoutError::TooManySources));
        assert_eq!(Layout::from_config(&rel, Options { page: 1, ..Options::default() }).err(), Some(LayoutError::BadRatio));
    }
}
