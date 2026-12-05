//! Prompt operator records keep scaled Q/K epsilon and staged activation
//! modes separate from decode.
//!
//! Port of `zig/src/families/qwen27/prompt_glue.zig` (50 lines) — the
//! prompt glue's ABI records, the builders, and the bounds checks.

use crate::config::Config;

/// Why a prompt glue record refused (upstream prompt_glue.zig's error set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    BadPromptProduct,
    UnsupportedPromptQk,
    BadPromptDecay,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::BadPromptProduct => "the prompt product's extents are unsupported",
            Error::UnsupportedPromptQk => "the prompt QK's shape or storage is unsupported",
            Error::BadPromptDecay => "the prompt decay's shape is unsupported",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for Error {}

/// The activation modes (upstream prompt_glue.zig:5  Mode).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum Mode {
    #[default]
    StagedBf16 = 0,
    PreciseF32 = 1,
    DividedControl = 2,
}

/// The staged activation's record (upstream prompt_glue.zig:6  Product).
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
#[derive(Default)]
pub struct Product {
    pub width: u32,
    pub rows: u32,
    pub mode: Mode,
    pub pad: u32,
}

/// The scaled Q/K record (upstream prompt_glue.zig:7  Qk).
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
#[derive(Default)]
pub struct Qk {
    pub rows: u32,
    pub heads: u32,
    pub width: u32,
    pub stride: u32,
    pub offset: u32,
    pub eps: f32,
    pub scale: f32,
    pub pad: u32,
}

/// The GDN decay record (upstream prompt_glue.zig:8  Decay).
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
#[derive(Default)]
pub struct Decay {
    pub rows: u32,
    pub heads: u32,
    pub weight_flags: u32,
    pub pad: u32,
}

/// The staged activation's bounds (upstream prompt_glue.zig:10  product).
pub fn product(width: usize, rows: usize, mode: Mode) -> Result<Product, Error> {
    if width == 0
        || width > 32768
        || rows == 0
        || rows > 262144
        || width as u64 * rows as u64 > 67108864
    {
        return Err(Error::BadPromptProduct);
    }
    Ok(Product {
        width: width as u32,
        rows: rows as u32,
        mode,
        pad: 0,
    })
}

/// The scaled Q/K record from the config (upstream prompt_glue.zig:14  qk).
pub fn qk(c: &Config, rows: usize, query: bool) -> Result<Qk, Error> {
    if c.dk != 128
        || c.dv != c.dk
        || c.k_heads == 0
        || c.k_heads > 128
        || rows == 0
        || rows > 2048
    {
        return Err(Error::UnsupportedPromptQk);
    }
    let width: f64 = c.dk as f64;
    Ok(Qk {
        rows: rows as u32,
        heads: c.k_heads as u32,
        width: c.dk as u32,
        stride: c.gdn_qkv_dim() as u32,
        offset: if query { 0 } else { (c.k_heads * c.dk) as u32 },
        eps: (1e-6 / width) as f32,
        scale: if query { 1.0 / width } else { 1.0 / width.sqrt() } as f32,
        pad: 0,
    })
}

/// The scaled Q/K bounds (upstream prompt_glue.zig:24  check).
pub fn check(a: Qk) -> Result<(), Error> {
    if a.width != 128
        || a.rows == 0
        || a.rows > 2048
        || a.heads == 0
        || a.heads > 128
        || a.offset > a.stride
        || a.heads * a.width > a.stride - a.offset
        || a.pad != 0
        || !a.eps.is_finite()
        || a.eps <= 0.0
        || !a.scale.is_finite()
        || a.scale <= 0.0
    {
        return Err(Error::UnsupportedPromptQk);
    }
    Ok(())
}

/// The GDN decay bounds (upstream prompt_glue.zig:31  checkDecay).
pub fn check_decay(a: Decay) -> Result<(), Error> {
    if a.rows == 0
        || a.rows > 2048
        || a.heads == 0
        || a.heads > 128
        || a.weight_flags > 15
        || a.pad != 0
    {
        return Err(Error::BadPromptDecay);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Prompt QK epsilon and ABI differ explicitly from the decode epsilon
    /// (upstream prompt_glue.zig's first test).
    #[test]
    fn prompt_qk_epsilon_and_abi_differ_explicitly_from_the_decode_epsilon() {
        assert_eq!(16, std::mem::size_of::<Product>());
        assert_eq!(32, std::mem::size_of::<Qk>());
        assert_eq!(16, std::mem::size_of::<Decay>());
        assert_eq!(20, std::mem::offset_of!(Qk, eps));
        let a = Qk {
            rows: 35,
            heads: 16,
            width: 128,
            stride: 10240,
            offset: 0,
            eps: 1e-6 / 128.0,
            scale: 1.0 / 128.0,
            pad: 0,
        };
        check(a).unwrap();
        assert!(a.eps < 1e-6);
        let mut bad = a;
        bad.width = 64;
        assert_eq!(Err(Error::UnsupportedPromptQk), check(bad));
        let mut bad = a;
        bad.offset = 10240;
        assert_eq!(Err(Error::UnsupportedPromptQk), check(bad));
    }

    /// Unsupported prompt product extents refuse without changing
    /// activation modes (upstream prompt_glue.zig's second test).
    #[test]
    fn unsupported_prompt_product_extents_refuse() {
        assert_eq!(
            Mode::PreciseF32,
            product(128, 48, Mode::PreciseF32).unwrap().mode
        );
        assert_eq!(6144, product(128, 128 * 48, Mode::PreciseF32).unwrap().rows);
        assert_eq!(Err(Error::BadPromptProduct), product(0, 1, Mode::StagedBf16));
        assert_eq!(
            Err(Error::BadPromptProduct),
            product(17408, 65536, Mode::StagedBf16)
        );
    }
}
