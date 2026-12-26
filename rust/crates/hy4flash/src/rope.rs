//! Adjacent rotary pairs with interleaved time, height and width positions.
//!
//! Port of `zig/src/families/hy4_flash/rope.zig` (57 lines).

/// Upstream: `rope.zig:4  pub const pairs`.
pub const PAIRS: usize = 32;

/// The module's refusals (upstream's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnsupportedHy4Rotary,
    BadHy4RotaryView,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::UnsupportedHy4Rotary => "UnsupportedHy4Rotary",
            Error::BadHy4RotaryView => "BadHy4RotaryView",
        })
    }
}

impl std::error::Error for Error {}

/// Upstream: `rope.zig:5  pub const Config`.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub rope_type: String,
    pub rope_theta: f32,
    pub mrope_interleaved: bool,
    pub mrope_section: [u32; 3],
}

/// Upstream: `rope.zig:27  pub const Parameters`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Parameters {
    pub frequencies: [f32; PAIRS],
    pub axes: [u32; PAIRS],
}

impl Config {
    /// Upstream: `rope.zig:12  Config.parameters`.
    ///
    /// # Errors
    /// [`Error::UnsupportedHy4Rotary`] unless the width is 64, the layout is
    /// interleaved `default` with a positive finite theta, and the section
    /// counts match the axes the interleaving produces.
    pub fn parameters(&self, width: u32) -> Result<Parameters, Error> {
        if width != (PAIRS * 2) as u32
            || !self.mrope_interleaved
            || self.rope_type != "default"
            || !self.rope_theta.is_finite()
            || self.rope_theta <= 0.0
        {
            return Err(Error::UnsupportedHy4Rotary);
        }
        let mut result = Parameters {
            frequencies: [0.0; PAIRS],
            axes: [0; PAIRS],
        };
        let mut counts = [0u32; 3];
        for i in 0..PAIRS {
            let axis = match i % 3 {
                1 if (i / 3) < self.mrope_section[1] as usize => 1,
                2 if (i / 3) < self.mrope_section[2] as usize => 2,
                _ => 0,
            };
            result.axes[i] = axis;
            counts[axis as usize] += 1;
            result.frequencies[i] = 1.0 / self.rope_theta.powf(i as f32 / PAIRS as f32);
        }
        if counts != self.mrope_section {
            return Err(Error::UnsupportedHy4Rotary);
        }
        Ok(result)
    }
}

/// Strides are in BF16 elements; both base pointers address the first
/// rotary element of head zero.
///
/// Upstream: `rope.zig:34  pub const View`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct View {
    pub rows: u32,
    pub heads: u32,
    pub input_stride: u32,
    pub output_stride: u32,
}

impl View {
    /// Upstream: `rope.zig:41  View.check`.
    ///
    /// # Errors
    /// [`Error::BadHy4RotaryView`] for zero/too many rows or heads or a
    /// stride narrower than the rotary width.
    pub fn check(self) -> Result<(), Error> {
        if self.rows == 0
            || self.rows > u32::from(u16::MAX)
            || self.heads == 0
            || self.heads > 64
            || self.input_stride < (2 * PAIRS) as u32
            || self.output_stride < (2 * PAIRS) as u32
        {
            return Err(Error::BadHy4RotaryView);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: rope.zig:46 "checkpoint rotary tables use distinct frequency
    /// bases and exactly twelve time pairs".
    #[test]
    fn checkpoint_rotary_tables_use_distinct_bases_and_twelve_time_pairs() {
        let parsed = crate::config::parse(include_bytes!("../fixtures/config_fixture.json"))
            .expect("fixture parses");
        let sliding = parsed
            .text_config
            .rotary(crate::config::Attention::SlidingAttention)
            .unwrap();
        let sparse = parsed
            .text_config
            .rotary(crate::config::Attention::DeepseekSparseAttention)
            .unwrap();
        assert_eq!(sliding.axes, sparse.axes);
        assert_eq!(&sliding.axes[0..3], &[0, 1, 2]);
        assert_eq!(&sliding.axes[27..32], &[0, 1, 2, 0, 0]);
        assert!((sliding.frequencies[16] - 0.01).abs() < 0.000_000_1);
        assert!((sparse.frequencies[16] - 0.000_316_227_77).abs() < 0.000_000_1);
    }

    /// Port-added: a view narrower than 64 elements and a non-default rope
    /// type are refused.
    #[test]
    fn port_added_rope_refuses_bad_view_and_type() {
        let view = View {
            rows: 1,
            heads: 1,
            input_stride: 63,
            output_stride: 64,
        };
        assert_eq!(view.check(), Err(Error::BadHy4RotaryView));
        let config = Config {
            rope_type: "yarn".to_owned(),
            rope_theta: 10_000.0,
            mrope_interleaved: true,
            mrope_section: [12, 10, 10],
        };
        assert_eq!(config.parameters(64), Err(Error::UnsupportedHy4Rotary));
    }
}
