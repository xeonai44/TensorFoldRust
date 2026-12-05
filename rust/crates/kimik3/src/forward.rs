//! A round through one node's layers: embedding on the first stage, the
//! layers, drafter taps, head on the last.
//!
//! Port of `zig/src/families/kimi_k3/forward.zig` (49 lines) — the
//! pipeline stages over the round scratch. macOS-gated.

#![cfg(target_os = "macos")]

use tensorfold_metal::{Buffer, Encoder};

use crate::config::Config;
use crate::layer::{self, Ctx};
use crate::store::{Error, Tensor};
use crate::weights::Layer as WeightsLayer;

/// Layers whose output (the residual block's prefix sum) a drafter reads,
/// one bf16 plane of rows each (upstream forward.zig:7  Taps).
pub struct Taps {
    pub layers: Vec<u32>,
    pub out: Buffer,
}

impl Taps {
    /// DSpark (RadixArk/Kimi-K3-DSpark) reads layers 7, 23, 51, 67 and 83
    /// (upstream forward.zig:11  dspark).
    pub const DSPARK: [u32; 5] = [7, 23, 51, 67, 83];

    /// DFlash2 (lightseekorg/kimi-k3-dflash2) reads layers 19, 37, 66, 78
    /// and 90 (upstream forward.zig:13  dflash2).
    pub const DFLASH2: [u32; 5] = [19, 37, 66, 78, 90];
}

/// A node's pipeline stage: layers [first, last) present in `layers`
/// (indexed by layer), the head on the last stage (upstream forward.zig:17
/// Stage).
pub struct Stage<'a> {
    pub first: u32,
    pub last: u32,
    pub layers: &'a [WeightsLayer],
    pub head: Option<&'a crate::weights::Head>,
    pub embed: Option<&'a Tensor>,
}

impl<'a> Stage<'a> {
    /// The round's rows through this stage; a later stage takes over
    /// prefix, delta and the block planes (upstream forward.zig:23
    /// encode).
    pub fn encode(
        &self,
        x: &mut Ctx<'_>,
        e: &Encoder<'_>,
        taps: Option<&Taps>,
    ) -> Result<(), Error> {
        if self.first == 0 {
            let embed = self.embed.as_ref().ok_or(Error::TensorShape)?;
            x.k.embed_rows(
                e,
                &x.sc.ref_of(&x.sc.ids),
                &embed.ref_,
                &x.sc.ref_of(&x.sc.prefix),
                x.sc.rows,
                x.c.hidden,
            );
        }
        for li in self.first..self.last {
            let i = li;
            layer::encode(x, e, i, &self.layers[(li - self.first) as usize])?;
            let Some(t) = taps else { continue };
            for (j, &tl) in t.layers.iter().enumerate() {
                if tl == i {
                    let plane = x.sc.rows_max as usize * x.c.hidden as usize * 2;
                    x.k.add(
                        e,
                        &x.sc.ref_of(&x.sc.prefix),
                        &x.sc.ref_of(&x.sc.delta),
                        &crate::store::Ref {
                            buf: t.out.clone(),
                            off: j * plane,
                        },
                        x.sc.rows * x.c.hidden,
                    );
                }
            }
        }
        if let Some(h) = self.head {
            layer::head(x, e, h, self.last);
            x.k.greedy(
                e,
                &x.sc.ref_of(&x.sc.logits),
                &x.sc.ref_of(&x.sc.tokens),
                x.sc.rows,
                x.c.vocab,
            );
        }
        Ok(())
    }
}

/// The config the stages read (the family's single shape; upstream's
/// callers hold it beside the layers).
pub type Shape = Config;

#[cfg(test)]
mod tests {
    use super::*;

    /// The drafter taps name completed target blocks (upstream's two
    /// constant tables, pinned).
    #[test]
    fn the_drafter_taps_pin_their_layers() {
        assert_eq!([7, 23, 51, 67, 83], Taps::DSPARK);
        assert_eq!([19, 37, 66, 78, 90], Taps::DFLASH2);
    }
}
