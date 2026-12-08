//! Static rotary tables for one loaded engine.
//!
//! Port of `zig/src/families/flashnext/rotary_config.zig` (40 lines): the
//! table's 35 stored words, with the YaRN frequencies from the core's
//! shared table (the same `_compute_yarn_parameters`).

pub use tensorfold_core::rope_yarn::yarn;

/// The stored table's words: log2 base, a flag, the scale, then 32 frequencies.
pub const WORDS: usize = 35;

/// The table: the log2 base first, the scale at word 2, and (when the
/// factor widens) the YaRN frequencies from word 3 (upstream
/// rotary_config.zig:29 table).
pub fn table(log2base: f32, factor: f64, trained: usize) -> [f32; WORDS] {
    let mut out = [0f32; WORDS];
    out[0] = log2base;
    out[2] = 1.0;
    if factor > 1.0 {
        let y = yarn(2f64.powf(log2base as f64), factor, trained);
        out[1] = 1.0;
        out[2] = y.scale;
        out[3..35].copy_from_slice(&y.freq);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_table_stores_the_base_and_the_yarn_words() {
        // upstream carries no test in the table; the walk pins its shape
        let plain = table(3.0, 1.0, 1 << 18);
        assert_eq!(plain[0], 3.0);
        assert_eq!(plain[1], 0.0);
        assert_eq!(plain[2], 1.0);
        assert!(plain[3..].iter().all(|w| *w == 0.0));
        let yarned = table(3.0, 4.0, 1 << 18);
        assert_eq!(yarned[1], 1.0);
        let y = yarn(8.0, 4.0, 1 << 18);
        assert_eq!(yarned[2], y.scale);
        assert_eq!(yarned[3..35], y.freq);
    }
}
