//! What Dory holds on the GPU: weight bytes as stored, KV bytes by loops,
//! context and streams (per-loop caches).
//!
//! Port of `zig/src/families/dory/memory.zig` (85 lines).

use crate::config::{Config, Kind, Quant};
use crate::schedule;

/// A projection's bytes as stored: NVFP4 codes, scales and the fp32 scale,
/// MXFP8 codes and u8 scales, or bf16.
///
/// Upstream: `memory.zig:8  pub fn projBytes`.
pub fn proj_bytes(c: &Config, n: usize, k: usize) -> usize {
    match c.quant {
        Quant::Nvfp4 => n * k / 2 + n * k / 16 + 4,
        Quant::Mxfp8 => n * k + n * k / 32,
        Quant::Bf16 => n * k * 2,
    }
}

/// Every tensor's bytes, as the checkpoint stores them (the loader's packs pad
/// rows to 128 on top).
///
/// Upstream: `memory.zig:17  pub fn weightBytes`.
pub fn weight_bytes(c: &Config) -> usize {
    let d = c.hidden;
    let mut total = 2 * (2 * c.vocab * d) + 2 * c.vocab; // embeddings, head, logit_scale
    for &k in &c.kinds[..c.sublayers] {
        total += 2 * d
            + if k == Kind::Mlp {
                2 * proj_bytes(c, c.intermediate, d)
                    + proj_bytes(c, d, c.intermediate)
                    + 2 * 2 * c.intermediate
            } else {
                2 * proj_bytes(c, c.q_dim(), d)
                    + 2 * proj_bytes(c, c.kv_dim(), d)
                    + proj_bytes(c, d, c.q_dim())
                    + 2 * 2 * c.q_dim()
            };
    }
    total
}

/// Parameters, counting each NVFP4 or bf16 weight once (scales not counted).
///
/// Upstream: `memory.zig:31  pub fn parameters`.
pub fn parameters(c: &Config) -> usize {
    let d = c.hidden;
    let mut total = 2 * c.vocab * d + c.vocab;
    for &k in &c.kinds[..c.sublayers] {
        total += d
            + if k == Kind::Mlp {
                3 * c.intermediate * d + 2 * c.intermediate
            } else {
                2 * c.q_dim() * d
                    + 2 * c.kv_dim() * d
                    + d * c.q_dim()
                    + 2 * c.q_dim()
            };
    }
    total
}

/// bf16 K and V of one token in one cache.
///
/// Upstream: `memory.zig:44  pub fn tokenBytes`.
pub fn token_bytes(c: &Config) -> usize {
    2 * c.kv_dim() * 2
}

/// One stream's KV at `c.loops`: full caches hold `context` positions, sliding
/// caches a ring of `ring` keys.
///
/// Upstream: `memory.zig:49  pub fn streamBytes`.
pub fn stream_bytes(c: &Config, context: usize, ring: usize) -> usize {
    let s = schedule::build(c);
    (s.cache_count(Kind::Full) * context + s.cache_count(Kind::Sliding) * ring) * token_bytes(c)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{self, Why};

    fn pinned() -> Config {
        let text = config::pinned_text();
        let mut why = Why::default();
        config::parse(&text, &mut why).unwrap()
    }

    /// Mirrors memory.zig:59: 3.97B parameters; the tensors' bytes equal each
    /// pinned checkpoint's data (file size less its header).
    #[test]
    fn parameters_and_checkpoints_tensors_bytes_match_the_pinned_files() {
        let c = pinned();
        for quant in [Quant::Nvfp4, Quant::Mxfp8, Quant::Bf16] {
            let mut q = c.clone();
            q.quant = quant;
            assert_eq!(3_975_229_440, parameters(&q));
        }
        // model.safetensors at 41f02335: 8 bytes of length, a 121,192-byte
        // header, then the tensors
        assert_eq!(3_202_498_032 - 8 - 121_192, weight_bytes(&c));
        // the published MXFP8 model.safetensors: 8 bytes of length, a
        // 91,616-byte header, then the tensors
        let mut mx = c.clone();
        mx.quant = Quant::Mxfp8;
        assert_eq!(4_750_755_304 - 8 - 91_616, weight_bytes(&mx));
        // the published BF16 model.safetensors: 8 bytes of length, a
        // 56,584-byte header, then the tensors
        let mut bf = c;
        bf.quant = Quant::Bf16;
        assert_eq!(7_950_515_472 - 8 - 56_584, weight_bytes(&bf));
    }

    /// Mirrors memory.zig:74: KV a token: 36, 56, 96 KiB at 1, 2, 4 loops;
    /// 7 GiB at 128K and two loops, plus fixed sliding rings.
    #[test]
    fn kv_a_token_is_36_56_96_kib_at_1_2_4_loops_and_7_gib_at_128k_and_two_loops_plus_fixed_sliding_rings()
    {
        let c = pinned();
        assert_eq!(4096, token_bytes(&c));
        for (loops, kib) in [(1usize, 36usize), (2, 56), (4, 96)] {
            let cl = c.with_loops(loops).unwrap();
            assert_eq!(kib * 1024, stream_bytes(&cl, 1, 0));
        }
        // 14 full caches over 128K keys, 42 sliding rings of 1,024 keys:
        // 7 GiB + 168 MiB
        assert_eq!(
            (7usize << 30) + (168 << 20),
            stream_bytes(&c.with_loops(2).unwrap(), 128 << 10, 1024)
        );
        assert_eq!(
            (24usize << 30) + (288 << 20),
            stream_bytes(&c.with_loops(4).unwrap(), 256 << 10, 1024)
        );
    }
}
