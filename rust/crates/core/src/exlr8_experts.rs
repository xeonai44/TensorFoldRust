//! An EXLR8 MoE layer's index (offsets, side data, checksums) and its
//! K2/K3/K4 trellis files, mapped read-only.
//!
//! Port of `zig/src/core/exlr8_experts.zig` (131 lines).

use tensorfold_safetensors::Tensor;

use crate::exlr8_codebooks::Trellis;
use crate::exlr8_codec as codec;
use crate::exl3_format::f64_of_f16_bits;
use crate::exlr8_metadata::View;
use crate::exlr8_native::Native;
use crate::xxhash64;

pub const HIDDEN: usize = 6144;
pub const HALVES: usize = 16;
pub const ROUTED: usize = 256;
/// The shared expert's number in index slices and in this API.
pub const SHARED: usize = 256;

/// A projection of a layer (exlr8_experts.zig:11).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Proj {
    Gate,
    Up,
    Down,
}

impl Proj {
    pub fn name(self) -> &'static str {
        match self {
            Proj::Gate => "gate",
            Proj::Up => "up",
            Proj::Down => "down",
        }
    }
}

/// Bytes of one 128-channel half at width k: 3,072 tiles.
pub fn half_bytes(k: u8) -> usize {
    3072 * codec::tile_bytes(u32::from(k))
}

fn f16_at(bytes: &[u8], i: usize) -> u16 {
    u16::from_le_bytes(bytes[2 * i..][..2].try_into().expect("2 bytes"))
}

fn f16_values(bytes: &[u8]) -> Vec<u16> {
    bytes
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes(c.try_into().expect("2 bytes")))
        .collect()
}

/// One half's trellis bytes and side data, decoded on its own with its
/// width's vectors (exlr8_experts.zig:29 Half).
pub struct Half<'a> {
    pub k: u8,
    pub half_width: u8,
    pub book: crate::exlr8_codebooks::Codebook,
    pub dims: usize,
    pub codebook_id: Option<u8>,
    pub proj: Proj,
    pub trellis: &'a [u8],
    /// gate/up: svh of the half's 128 output channels; down: suh of its 128
    /// input channels (fp16 bits).
    pub chan: &'a [u16],
    /// gate/up: su_block, down: sv_block; one scale per 128 hidden channels
    /// (fp16 bits).
    pub block: &'a [u16],
    /// gate/up: signs.in; down: signs.out.
    pub signs: &'a [i8],
    pub checksum: u64,
    pub base_verified: bool,
}

impl Half<'_> {
    pub fn rows(&self) -> usize {
        if self.proj == Proj::Down {
            128
        } else {
            self.dims
        }
    }

    pub fn cols(&self) -> usize {
        if self.proj == Proj::Down {
            self.dims
        } else {
            128
        }
    }

    pub fn order(&self) -> codec::Order {
        if self.proj == Proj::Down {
            codec::Order::InMajor
        } else {
            codec::Order::OutMajor
        }
    }

    pub fn spec(&self) -> Result<Trellis, crate::exlr8_codebooks::Error> {
        let halves = if self.half_width == 0 {
            2u8.checked_mul(self.k)
                .ok_or(crate::exlr8_codebooks::Error::UnsupportedExlr8Width)?
        } else {
            self.half_width
        };
        Trellis::init(halves, self.book)
    }

    /// xxhash64 seed 0 of the trellis bytes, the 128 channel values, then the
    /// 48 block scales (exlr8_experts.zig:51).
    pub fn verify(&self) -> bool {
        if self.base_verified {
            return true;
        }
        let mut x = xxhash64::Hasher::init(0);
        x.update(self.trellis);
        x.update(&self.chan.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
        x.update(&self.block.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
        if let Some(id) = self.codebook_id {
            x.update(&[id]);
        }
        x.final_() == self.checksum
    }

    /// The hidden side's scales: the layer's signs times the expert's block
    /// scale (exact in fp16) (exlr8_experts.zig:63).
    fn hidden_scales(&self, out: &mut [f32]) {
        for (i, v) in out.iter_mut().enumerate() {
            *v = f32::from(self.signs[i]) * f64_of_f16_bits(self.block[i / 128]) as f32;
        }
    }

    pub fn suh(&self, out: &mut [f32]) {
        if self.proj == Proj::Down {
            for (v, c) in out.iter_mut().zip(self.chan) {
                *v = f64_of_f16_bits(*c) as f32;
            }
        } else {
            self.hidden_scales(out);
        }
    }

    pub fn svh(&self, out: &mut [f32]) {
        if self.proj == Proj::Down {
            self.hidden_scales(out);
        } else {
            for (v, c) in out.iter_mut().zip(self.chan) {
                *v = f64_of_f16_bits(*c) as f32;
            }
        }
    }
}

/// A half's place in its width file and what its checksum covers after the
/// trellis bytes: chan, then block (exlr8_experts.zig:81 Entry).
pub struct Entry<'a> {
    pub off: usize,
    pub len: usize,
    pub chan: &'a [u8],
    pub block: &'a [u8],
    pub checksum: u64,
    pub codebook_id: Option<u8>,
}

impl Entry<'_> {
    /// xxhash64 seed 0 of `trellis` (the half's bytes), its 128 channel
    /// values, then its 48 block scales (exlr8_experts.zig:87).
    pub fn verify(&self, trellis: &[u8]) -> bool {
        let mut x = xxhash64::Hasher::init(0);
        x.update(trellis);
        x.update(self.chan);
        x.update(self.block);
        if let Some(id) = self.codebook_id {
            x.update(&[id]);
        }
        x.final_() == self.checksum
    }
}

/// `experts/exlr8-layer-LLL.kK.safetensors` under `root`
/// (exlr8_experts.zig:96).
pub fn width_path(root: &str, number: u16, k: u8) -> String {
    format!("{root}/experts/exlr8-layer-{number:03}.k{k}.safetensors")
}

// pub use crate::exlr8_unit_decode::decode as decode_unit;
// pub use crate::exlr8_layer::{Layer, Unit};
// (the layer and unit-decode modules are the next units of this cluster)

/// The header's `__metadata__` strings (the safetensors index skips them),
/// which the port's view already holds.
pub fn metadata(view: &View<'_>) -> std::collections::HashMap<String, String> {
    view.meta
        .iter()
        .filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_owned())))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A half's shape follows its projection, and its width spec is its halves.
    #[test]
    fn the_half_shapes_follow_the_projection() {
        let chan = [0x3C00u16; 128]; // 1.0
        let block = [0x4000u16; 48]; // 2.0
        let signs = [1i8; 128];
        let base = Half {
            k: 2,
            half_width: 0,
            book: crate::exlr8_codebooks::Codebook::Mcg,
            dims: HIDDEN,
            codebook_id: None,
            proj: Proj::Gate,
            trellis: &[0u8; 4],
            chan: &chan,
            block: &block,
            signs: &signs,
            checksum: 0,
            base_verified: false,
        };
        assert_eq!((base.rows(), base.cols()), (HIDDEN, 128));
        assert_eq!(base.order(), codec::Order::OutMajor);
        assert_eq!(base.spec().unwrap().halves, 4);
        let down = Half {
            proj: Proj::Down,
            ..base
        };
        assert_eq!((down.rows(), down.cols()), (128, HIDDEN));
        assert_eq!(down.order(), codec::Order::InMajor);
        // the scales: a down half reads the hidden side from signs x block
        let mut suh = [0f32; HIDDEN];
        down.suh(&mut suh);
        assert_eq!(suh[0], 2.0);
        assert_eq!(suh[127], 2.0);
        // and a gate half's svh is its channel values
        let mut svh = [0f32; 128];
        base.svh(&mut svh);
        assert!(svh.iter().all(|v| *v == 1.0));
        assert_eq!(half_bytes(2), 3072 * 32 * 2);
    }
}
