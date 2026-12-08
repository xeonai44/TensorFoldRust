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
                Mode::Fused => (x - (mean[ch] as f64 / rescale) as f32) / (sd[ch] as f64 / rescale) as f32,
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

    #[test]
    fn the_modes_agree_where_the_arithmetic_is_exact() {
        // upstream carries no test in the file; the walk pins the tables
        let mean = [0.5f32, 0.5, 0.5];
        let sd = [0.25f32, 0.25, 0.25];
        let rescale = 1.0 / 255.0;
        let unfused = table(Mode::Unfused, rescale, mean, sd);
        let f32w = table(Mode::FusedF32, rescale, mean, sd);
        // x = 0: -mean / sd = -2 in both
        assert_eq!(unfused[0][0], -2.0);
        assert_eq!(f32w[0][0], -2.0);
        // the fused form differs only in rounding
        let fused = table(Mode::Fused, rescale, mean, sd);
        assert!((fused[1][128] - unfused[1][128]).abs() < 1e-5);
        let rescale_f32 = table(Mode::RescaleF32, rescale, mean, sd);
        assert!((rescale_f32[2][255] - unfused[2][255]).abs() < 1e-4);
    }
}
