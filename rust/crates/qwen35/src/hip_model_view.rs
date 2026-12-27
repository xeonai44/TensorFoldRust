//! Host pieces of the Qwen 3.5 HIP forward's model view: normalize_qk's
//! constants, image-feature clipping across prompt chunks, and the drafter's
//! tap bookkeeping.
//!
//! Host subset of `zig/src/families/qwen3_5/backend/hip/model/view.zig` (152
//! lines) and its two host tests. The device weight projections and model
//! layers stay device-bound gaps.

use crate::spec::Spec;

/// The conv's channels: q, k and v of the linear attention
/// (`view.zig:13  pub fn convChannels`).
#[must_use]
pub fn conv_channels(s: &Spec) -> usize {
    2 * s.key_width() + s.value_width()
}

/// normalize_qk's constant norm weights (key_dim ** -0.5 squared for q, once
/// for k) and its eps (`view.zig:76  pub const QkNorm`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QkNorm {
    pub q_weight: u64,
    pub k_weight: u64,
    pub eps: f32,
}

/// The f32 values `qkConstants` computes before they become device weights
/// (`view.zig:147  qkConstants`'s anonymous return).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QkConstants {
    pub q: f32,
    pub k: f32,
    pub eps: f32,
}

/// Where an image's features sit in one prompt chunk (`view.zig:81  ImageRun.clip`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Clip {
    pub first: usize,
    pub rows: usize,
    pub features: u64,
}

/// An image's rows placed over the prompt's token positions
/// (`view.zig:81  pub const ImageRun`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageRun {
    pub at: usize,
    pub rows: usize,
    pub features: u64,
}

impl ImageRun {
    /// The part of the run that falls in the chunk `[first, first + rows)`,
    /// and where its features start there (`view.zig:87  pub fn clip`).
    #[must_use]
    pub fn clip(&self, first: usize, rows: usize, hidden: usize) -> Option<Clip> {
        let lo = self.at.max(first);
        let hi = (self.at + self.rows).min(first + rows);
        if lo >= hi {
            return None;
        }
        Some(Clip {
            first: lo - first,
            rows: hi - lo,
            features: self.features + (lo - self.at) as u64 * hidden as u64 * 2,
        })
    }
}

/// A prompt's image features (`view.zig:96  pub const ImageFrame`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageFrame<'a> {
    pub positions: u64,
    pub runs: &'a [ImageRun],
}

/// The layers a drafter taps and the rows a stream's ring keeps (`Caches.tap`,
/// row = position % rows) (`view.zig:128  pub const Taps`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Taps {
    pub layers: [u32; 8],
    pub n: usize,
    pub rows: usize,
}

impl Taps {
    /// The tap index of layer `layer`, or None when it is not tapped
    /// (`view.zig:134  pub fn of`).
    #[must_use]
    pub fn of(&self, layer: usize) -> Option<usize> {
        self.layers[..self.n].iter().position(|&l| l as usize == layer)
    }

    /// Bytes of one stream's ring: `rows` rows of every tapped layer's
    /// `hidden` 16-bit values (`view.zig:141  pub fn ringBytes`).
    #[must_use]
    pub fn ring_bytes(&self, hidden: usize) -> usize {
        self.rows * self.n * hidden * 2
    }
}

/// q and k's normalize_qk weights and eps exactly as Python makes them:
/// double arithmetic, then fp32 (`view.zig:147  pub fn qkConstants`).
#[must_use]
pub fn qk_constants(key_dim: usize, eps: f64) -> QkConstants {
    let inv = (key_dim as f64).powf(-0.5);
    QkConstants {
        q: (inv * inv) as f32,
        k: inv as f32,
        eps: (eps * inv * inv) as f32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `view.zig:139` test "normalize_qk constants for a 128-wide key".
    #[test]
    fn model_view_qk_constants_for_128_wide_key() {
        let c = qk_constants(128, 1e-6);
        assert_eq!(0.0078125f32, c.q);
        assert!((c.k - 0.088_388_35f32).abs() < 1e-8);
    }

    /// Mirrors `view.zig:145` test "Qwen HIP image features splice correctly across prompt chunks".
    #[test]
    fn model_view_image_features_splice_across_chunks() {
        let run = ImageRun {
            at: 100,
            rows: 300,
            features: 0x10000,
        };
        assert_eq!(
            Some(Clip {
                first: 36,
                rows: 28,
                features: 0x10000
            }),
            run.clip(64, 64, 1024)
        );
        assert_eq!(
            Some(Clip {
                first: 0,
                rows: 128,
                features: 0x10000 + 28 * 2048
            }),
            run.clip(128, 128, 1024)
        );
        assert_eq!(
            Some(Clip {
                first: 0,
                rows: 16,
                features: 0x10000 + 284 * 2048
            }),
            run.clip(384, 128, 1024)
        );
        assert_eq!(None, run.clip(0, 100, 1024));
        assert_eq!(None, run.clip(400, 100, 1024));
    }

    /// Port-added: conv channels are twice the key width plus the value width.
    #[test]
    fn model_view_conv_channels() {
        let s = crate::spec::Spec::sample();
        assert_eq!(2 * s.key_width() + s.value_width(), conv_channels(&s));
        assert_eq!(8192, conv_channels(&s));
    }

    /// Port-added: tap lookup and ring bytes follow the first `n` layers.
    #[test]
    fn model_view_taps_lookup_and_ring_bytes() {
        let taps = Taps {
            layers: [3, 7, 0, 0, 0, 0, 0, 0],
            n: 2,
            rows: 2048,
        };
        assert_eq!(Some(0), taps.of(3));
        assert_eq!(Some(1), taps.of(7));
        assert_eq!(None, taps.of(0));
        assert_eq!(2048 * 2 * 5120 * 2, taps.ring_bytes(5120));
    }
}
