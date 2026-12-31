//! A channel's u8 value to the tower's float as each image processor
//! computes it: one 256-entry table a channel.
//!
//! Port of `zig/src/core/picture/normalize.zig` (32 lines; the module
//! lives at `picture/normalize.zig` upstream and at the crate root here).

/// How a processor computes the float (upstream normalize.zig:4 Mode).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// transformers' PIL processors: x * rescale in f64 to f32, then
    /// (x - mean) / std; ToTensor's x / 255 too
    Unfused,
    /// torchvision's (transformers' fast processors): (x - f32(mean /
    /// rescale)) / f32(std / rescale) in f32
    Fused,
    /// transformers' PIL processors: x * rescale in f64 to f32, then
    /// (x - mean) / std; also ToTensor's x / 255
    FusedF32,
    /// GLM5-Next's images (0.6.6): x * f32(rescale) in f32, then
    /// (x - mean) / std
    RescaleF32,
}

/// One 256-entry table a channel.
pub type Table = [[f32; 256]; 3];

/// Every value's float for `mode`; `rescale` is the processor's factor
/// (1 / 255) (upstream normalize.zig:14 table).
pub fn table(mode: Mode, rescale: f64, mean: [f32; 3], sd: [f32; 3]) -> Table {
    let mut t = [[0f32; 256]; 3];
    let by: f32 = (1.0 / rescale) as f32;
    for (ch, row) in t.iter_mut().enumerate() {
        for (i, v) in row.iter_mut().enumerate() {
            let x: f32 = i as f32;
            *v = match mode {
                Mode::Unfused => ((i as f64 * rescale) as f32 - mean[ch]) / sd[ch],
                Mode::Fused => {
                    (x - (mean[ch] as f64 / rescale) as f32) / (sd[ch] as f64 / rescale) as f32
                }
                Mode::FusedF32 => (x - mean[ch] * by) / (sd[ch] * by),
                Mode::RescaleF32 => (x * rescale as f32 - mean[ch]) / sd[ch],
            };
        }
    }
    t
}

#[cfg(test)]
mod tests {
    use super::*;

    // Upstream: `zig/src/core/picture/normalize_test.zig` (88 lines, 5 walks).
    const THIRD: f64 = 1.0 / 255.0;
    const HALF: [f32; 3] = [0.5; 3];
    const CLIP_MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
    const CLIP_SD: [f32; 3] = [0.268_629_54, 0.261_302_6, 0.275_777_1];

    /// Every one of the 256 values of every channel against the expression
    /// (upstream `normalize_test.zig:11 same`).
    fn same(t: &Table, f: impl Fn(u8, usize) -> f32) {
        for (ch, row) in t.iter().enumerate() {
            for (i, got) in row.iter().enumerate() {
                let want = f(i as u8, ch);
                assert_eq!(want.to_bits(), got.to_bits(), "channel {ch} value {i}");
            }
        }
    }

    /// Upstream: `normalize_test.zig:17` — patches.zig's PIL path and
    /// Gemma 4's [0, 1] (mean 0, std 1).
    #[test]
    fn unfused_patches_pil_path_and_gemma4_unit_range() {
        let q = |v: u8, ch: usize| {
            let scaled = (f64::from(v) * THIRD) as f32;
            (scaled - HALF[ch]) / HALF[ch]
        };
        same(&table(Mode::Unfused, THIRD, HALF, HALF), q);
        let gemma = |v: u8, _: usize| (f64::from(v) * (1.0 / 255.0)) as f32;
        same(&table(Mode::Unfused, THIRD, [0.0; 3], [1.0; 3]), gemma);
    }

    /// Upstream: `normalize_test.zig:31` — patches.zig's and Qwen-VL
    /// video's torchvision path, LFM2's (x - 127.5) / 127.5.
    #[test]
    fn fused_patches_and_qwen_video_torchvision_path_lfm2() {
        let f = |v: u8, ch: usize| {
            let m = (f64::from(HALF[ch]) / THIRD) as f32;
            let s = (f64::from(HALF[ch]) / THIRD) as f32;
            (f32::from(v) - m) / s
        };
        same(&table(Mode::Fused, THIRD, HALF, HALF), f);
        let clip = |v: u8, ch: usize| {
            let m = (f64::from(CLIP_MEAN[ch]) / THIRD) as f32;
            let s = (f64::from(CLIP_SD[ch]) / THIRD) as f32;
            (f32::from(v) - m) / s
        };
        same(&table(Mode::Fused, THIRD, CLIP_MEAN, CLIP_SD), clip);
        let lfm2 = |v: u8, _: usize| (f32::from(v) - 127.5) / 127.5;
        same(&table(Mode::Fused, THIRD, HALF, HALF), lfm2);
    }

    /// Upstream: `normalize_test.zig:52` — fused_f32 and rescale_f32:
    /// GLM5-Next's video and image paths.
    #[test]
    fn fused_f32_and_rescale_f32_glm5_next_video_and_image_paths() {
        let video = |v: u8, ch: usize| {
            let by = (1.0f64 / (1.0 / 255.0)) as f32;
            (f32::from(v) - CLIP_MEAN[ch] * by) / (CLIP_SD[ch] * by)
        };
        same(&table(Mode::FusedF32, THIRD, CLIP_MEAN, CLIP_SD), video);
        let image = |v: u8, ch: usize| {
            let rescale = (1.0f64 / 255.0) as f32;
            (f32::from(v) * rescale - CLIP_MEAN[ch]) / CLIP_SD[ch]
        };
        same(&table(Mode::RescaleF32, THIRD, CLIP_MEAN, CLIP_SD), image);
    }

    /// Upstream: `normalize_test.zig:67` — unfused is also Step-5's
    /// ToTensor and Normalize: x / 255 in f32 is x * rescale in f64 to f32.
    #[test]
    fn unfused_is_also_step5_totensor_and_normalize_every_u8() {
        for i in 0..256u32 {
            let div = i as f32 / 255.0;
            let mul = (f64::from(i) * THIRD) as f32;
            assert_eq!(mul.to_bits(), div.to_bits(), "value {i}");
        }
        let f = |v: u8, ch: usize| (f32::from(v) / 255.0 - CLIP_MEAN[ch]) / CLIP_SD[ch];
        same(&table(Mode::Unfused, THIRD, CLIP_MEAN, CLIP_SD), f);
    }

    /// Upstream: `normalize_test.zig:81` — unfused, fused and rescale_f32
    /// each miss the others' bits.
    #[test]
    fn unfused_fused_and_rescale_f32_each_miss_the_others_bits() {
        let modes = [Mode::Unfused, Mode::Fused, Mode::RescaleF32];
        let tables = modes.map(|m| table(m, THIRD, CLIP_MEAN, CLIP_SD));
        for a in 0..modes.len() {
            for b in a + 1..modes.len() {
                let identical = tables[a]
                    .iter()
                    .flatten()
                    .zip(tables[b].iter().flatten())
                    .all(|(x, y)| x.to_bits() == y.to_bits());
                assert!(!identical, "modes {a} and {b} must differ");
            }
        }
    }
}
