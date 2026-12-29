//! The load's layers, each read into the page cache by TF_LOAD_PREFETCH threads while the loader packs it.
//!
//! Port of `zig/src/families/glm/cuda_load_ahead.zig` (61 lines):
//! `layers` (:7), `layersWithCount` (:15), `default_readers` (:32),
//! `readers` (:35), `configured` (:50) and both inline walks (:40, :54).
//! The prefetch ranges come from `cuda_load_prefetch` over the ported core
//! `checkpoint_read_ahead`.

use tensorfold_core::checkpoint::Checkpoint;
use tensorfold_core::checkpoint_prefetch;
use tensorfold_core::checkpoint_read_ahead;

use crate::cuda_load_prefetch::{Cut, begin};
use crate::cuda_shard::Span;

/// Readers when TF_GLM_LOAD_PREFETCH is unset.
///
/// Upstream: `cuda_load_ahead.zig:32  pub const default_readers`.
pub const DEFAULT_READERS: usize = 16;

/// Why a load-ahead walk refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadSetting,
    BadLoadPrefetch,
    BadLayer,
    ReadAhead(checkpoint_read_ahead::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::BadSetting => f.write_str("BadSetting"),
            Error::BadLoadPrefetch => f.write_str("BadLoadPrefetch"),
            Error::BadLayer => f.write_str("BadLayer"),
            Error::ReadAhead(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

impl From<checkpoint_read_ahead::Error> for Error {
    fn from(e: checkpoint_read_ahead::Error) -> Error {
        Error::ReadAhead(e)
    }
}

/// TF_GLM_LOAD_PREFETCH as a reader count: unset for `default_readers`, 0 for none (the loader faults every page in).
///
/// Upstream: `cuda_load_ahead.zig:35  pub fn readers`.
///
/// # Errors
/// [`Error::BadSetting`] for a word or a count past the reader limit.
pub fn readers(value: Option<&str>) -> Result<usize, Error> {
    let n = match value {
        None => return Ok(DEFAULT_READERS),
        Some(v) => v.parse::<usize>().map_err(|_| Error::BadSetting)?,
    };
    if n <= checkpoint_prefetch::MAX_READERS {
        Ok(n)
    } else {
        Err(Error::BadSetting)
    }
}

/// The universal option takes precedence; an unset option retains the existing GLM reader setting.
///
/// Upstream: `cuda_load_ahead.zig:50  pub fn configured`.
///
/// # Errors
/// [`Error::BadLoadPrefetch`] for a bad universal value, [`Error::BadSetting`] for a bad legacy value.
pub fn configured(global: Option<&str>, legacy: Option<&str>) -> Result<usize, Error> {
    match global {
        Some(v) => checkpoint_prefetch::reader_count(Some(v)).map_err(|_| Error::BadLoadPrefetch),
        None => readers(legacy),
    }
}

/// The loader interface upstream takes as `anytype` (`L.w.config.layers`,
/// `L.w.share.moeAt`, `L.layer(i)` and `L.ck.release()`).
pub trait AheadLoader {
    type Layer;
    type Error: From<Error>;

    fn layer_count(&self) -> u32;
    fn moe_at(&self, i: u32) -> Option<Span>;
    fn checkpoint(&self) -> &Checkpoint;
    fn checkpoint_mut(&mut self) -> &mut Checkpoint;
    fn layer(&mut self, i: u32) -> Result<Self::Layer, Self::Error>;
}

/// Layers `ids` into `out` through `L` (cuda_weights' loader), each layer's checkpoint pages released after it.
///
/// Upstream: `cuda_load_ahead.zig:7  pub fn layers`.
///
/// # Errors
/// A bad prefetch setting, a layer index past the config, or the loader's
/// own/read-ahead error.
pub fn layers<L: AheadLoader>(
    l: &mut L,
    prefix: &str,
    ids: &[u32],
    out: &mut [L::Layer],
) -> Result<(), L::Error> {
    let global = crate::cuda_ranks::environment("TF_LOAD_PREFETCH");
    let legacy = crate::cuda_ranks::environment("TF_GLM_LOAD_PREFETCH");
    let count = match configured(global.as_deref(), legacy.as_deref()) {
        Ok(c) => c,
        Err(err) => {
            eprintln!(
                "TF_LOAD_PREFETCH (legacy TF_GLM_LOAD_PREFETCH): 0 to {} reader threads",
                checkpoint_prefetch::MAX_READERS
            );
            return Err(err.into());
        }
    };
    layers_with_count(l, prefix, ids, out, count)
}

/// Upstream: `cuda_load_ahead.zig:15  pub fn layersWithCount`.
///
/// # Errors
/// As [`layers`], plus [`Error::BadLoadPrefetch`]/[`Error::ReadAhead`] from
/// starting or checking a layer's readers.
pub fn layers_with_count<L: AheadLoader>(
    l: &mut L,
    prefix: &str,
    ids: &[u32],
    out: &mut [L::Layer],
    count: usize,
) -> Result<(), L::Error> {
    if ids.len() != out.len() {
        return Err(Error::BadLayer.into());
    }
    let mut ahead: u64 = 0;
    for (n, &i) in ids.iter().enumerate() {
        if i >= l.layer_count() {
            return Err(Error::BadLayer.into());
        }
        let slot = &mut out[n];
        {
            // a prefetch never refuses a load
            let moe = l.moe_at(i).unwrap_or(Span { lo: 0, hi: 0 });
            let mut reading = begin(
                l.checkpoint(),
                prefix,
                i as usize,
                count,
                Cut {
                    lo: moe.lo,
                    hi: moe.hi,
                },
            )
            .map_err(Error::from)?;
            *slot = l.layer(i)?;
            ahead += reading.check().map_err(Error::from)?;
        }
        // a rank reads about half the checkpoint: its pages would crowd the GPU's allocations out
        l.checkpoint_mut().release();
    }
    if count > 0 {
        eprintln!(
            "weights: {count} readers read {:.1} GiB ahead of the loader",
            ahead as f64 / (1u64 << 30) as f64
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `cuda_load_ahead.zig:40`'s walk.
    #[test]
    fn tf_glm_load_prefetch_16_when_unset_none_at_0_a_count_up_to_the_limit_a_refusal_past_it_or_for_a_word()
     {
        assert_eq!(readers(None), Ok(16));
        assert_eq!(readers(Some("0")), Ok(0));
        assert_eq!(readers(Some("8")), Ok(8));
        assert_eq!(readers(Some("16")), Ok(16));
        assert_eq!(readers(Some("17")), Err(Error::BadSetting));
        assert_eq!(readers(Some("eight")), Err(Error::BadSetting));
    }

    /// Upstream: `cuda_load_ahead.zig:54`'s walk.
    #[test]
    fn load_prefetch_glm_universal_option_overrides_the_legacy_setting_including_zero() {
        assert_eq!(configured(None, None), Ok(16));
        assert_eq!(configured(Some("0"), Some("16")), Ok(0));
        assert_eq!(configured(Some("4"), Some("0")), Ok(4));
        assert_eq!(configured(None, Some("0")), Ok(0));
        assert_eq!(
            configured(Some("17"), Some("0")),
            Err(Error::BadLoadPrefetch)
        );
        assert_eq!(configured(None, Some("word")), Err(Error::BadSetting));
    }

    struct Fake {
        count: u32,
        ck: Checkpoint,
        released: usize,
    }

    impl AheadLoader for Fake {
        type Layer = u32;
        type Error = Error;

        fn layer_count(&self) -> u32 {
            self.count
        }
        fn moe_at(&self, _: u32) -> Option<Span> {
            None
        }
        fn checkpoint(&self) -> &Checkpoint {
            &self.ck
        }
        fn checkpoint_mut(&mut self) -> &mut Checkpoint {
            &mut self.ck
        }
        fn layer(&mut self, i: u32) -> Result<u32, Error> {
            self.released += 1;
            Ok(i)
        }
    }

    /// Port-added: the layer walk fills `out` in order, refuses `BadLayer`,
    /// and releases the checkpoint after each layer (count 0 keeps read-ahead
    /// off, so no spans are read).
    #[test]
    fn layers_with_count_fills_out_refuses_bad_layers_and_releases_each_layer() {
        let mut fake = Fake {
            count: 3,
            ck: Checkpoint::empty(),
            released: 0,
        };
        let mut out = [99u32; 2];
        layers_with_count(&mut fake, "p.", &[0, 2], &mut out, 0).unwrap();
        assert_eq!(out, [0, 2]);
        assert_eq!(fake.released, 2);
        assert_eq!(
            layers_with_count(&mut fake, "p.", &[3], &mut [0], 0),
            Err(Error::BadLayer)
        );
        assert_eq!(
            layers_with_count(&mut fake, "p.", &[0], &mut [0, 0], 0),
            Err(Error::BadLayer)
        );
    }
}
