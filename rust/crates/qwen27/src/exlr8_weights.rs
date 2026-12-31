//! EXLR8 release admission: the text geometry and attention layer schedule a
//! config must keep before an EXLR8 folder is loaded.
//!
//! Host subset of `zig/src/families/qwen27/exlr8_weights.zig`: `admit` `:93`
//! and `admitRelease` `:95-99`. The Metal weight placement (`load` `:65-86`)
//! and device operator runtimes stay device-bound gaps; `scaffold` calls
//! `widths.Widths.uniformAll` and is left to the widths surface.

use tensorfold_core::exlr8_shapes::{self, Dims};

use crate::config::{Config, Kind};

/// The EXLR8 admission refusals (upstream error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    QwenExlr8TensorParallel,
    QwenExlr8Geometry,
    QwenExlr8LayerPattern,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::QwenExlr8TensorParallel => "QwenExlr8TensorParallel",
            Error::QwenExlr8Geometry => "QwenExlr8Geometry",
            Error::QwenExlr8LayerPattern => "QwenExlr8LayerPattern",
        })
    }
}

impl std::error::Error for Error {}

/// Admit a config against the Qwen27 release dims.
///
/// Upstream: `exlr8_weights.zig:93  pub fn admit`.
///
/// # Errors
/// The refusals of [`admit_release`].
pub fn admit(c: &Config, ranks: u32) -> Result<(), Error> {
    admit_release(c, ranks, &exlr8_shapes::QWEN27)
}

/// The release's text geometry: query heads carry the output gate, linear
/// heads 128 wide with 16 key heads; every fourth layer (1-based) is full
/// attention.
///
/// Upstream: `exlr8_weights.zig:95  pub fn admitRelease`.
///
/// # Errors
/// [`Error::QwenExlr8TensorParallel`] for `ranks != 1`,
/// [`Error::QwenExlr8Geometry`] for a mismatched text shape or width, and
/// [`Error::QwenExlr8LayerPattern`] when an attention layer is not
/// `(id + 1) % 4 == 0`.
pub fn admit_release(c: &Config, ranks: u32, d: &Dims) -> Result<(), Error> {
    if ranks != 1 {
        return Err(Error::QwenExlr8TensorParallel);
    }
    if c.looped
        || c.hidden != d.hidden
        || c.intermediate != d.intermediate
        || c.layers != d.layers
        || c.vocab != 248_320
        || c.heads != d.q / 512
        || c.kv_heads != 4
        || c.head_dim != 256
        || c.k_heads != (d.qkv - d.z) / 256
        || c.v_heads != d.linear_heads
        || c.dk != 128
        || c.dv != 128
        || c.conv_kernel != 4
    {
        return Err(Error::QwenExlr8Geometry);
    }
    for id in 0..d.layers {
        if (c.kind(id) == Kind::Attention) != ((id + 1) % 4 == 0) {
            return Err(Error::QwenExlr8LayerPattern);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn qwen27_config() -> Config {
        let mut c = Config::default();
        for id in 0..c.layers {
            c.kinds[id] = if (id + 1) % 4 == 0 {
                Kind::Attention
            } else {
                Kind::Linear
            };
        }
        c
    }

    /// Port-added (exlr8_weights.zig has no inline walks): the 27B config
    /// with every fourth layer full attention admits at one rank.
    #[test]
    fn the_27b_release_admits_at_one_rank() {
        let c = qwen27_config();
        assert_eq!(Ok(()), admit(&c, 1));
        assert_eq!(Err(Error::QwenExlr8TensorParallel), admit(&c, 2));
    }

    /// Port-added: geometry and width changes refuse before the schedule is
    /// read, and a wrong layer kind refuses by name (`:95-99`).
    #[test]
    fn geometry_and_schedule_refuse_by_name() {
        let base = qwen27_config();
        let mut c = base.clone();
        c.hidden += 1;
        assert_eq!(Err(Error::QwenExlr8Geometry), admit(&c, 1));
        let mut c = qwen27_config();
        c.k_heads = 8;
        assert_eq!(Err(Error::QwenExlr8Geometry), admit(&c, 1));
        let mut c = qwen27_config();
        c.vocab = 152064;
        assert_eq!(Err(Error::QwenExlr8Geometry), admit(&c, 1));
        let mut c = qwen27_config();
        c.looped = true;
        assert_eq!(Err(Error::QwenExlr8Geometry), admit(&c, 1));
        let mut c = qwen27_config();
        c.kinds[3] = Kind::Linear;
        assert_eq!(Err(Error::QwenExlr8LayerPattern), admit(&c, 1));
        let mut c = qwen27_config();
        c.kinds[0] = Kind::Attention;
        assert_eq!(Err(Error::QwenExlr8LayerPattern), admit(&c, 1));
        let mut c = qwen27_config();
        c.kv_heads = 2;
        assert_eq!(Err(Error::QwenExlr8Geometry), admit(&c, 1));
    }

    /// Port-added: a second release's dims admit its own matching config.
    #[test]
    fn an_ornith_shaped_release_admits_its_geometry() {
        let d = exlr8_shapes::ORNITH9B;
        let mut c = Config::default_with(4096, 12288, 32, 248_320, 16, 4, 256, 16, 32, 128, 128, 4);
        for id in 0..c.layers {
            c.kinds[id] = if (id + 1) % 4 == 0 {
                Kind::Attention
            } else {
                Kind::Linear
            };
        }
        assert_eq!(Ok(()), admit_release(&c, 1, &d));
        // the Qwen27 dims refuse it
        assert_eq!(Err(Error::QwenExlr8Geometry), admit(&c, 1));
        // a 27B config refuses the Ornith dims
        assert_eq!(
            Err(Error::QwenExlr8Geometry),
            admit_release(&qwen27_config(), 1, &d)
        );
    }
}
