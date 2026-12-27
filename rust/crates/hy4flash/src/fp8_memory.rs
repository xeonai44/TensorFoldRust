//! What Hy4-flash holds on a rank: weight bytes by the TP split, Engram rows, KV a token and the sliding rings.
//!
//! Port of `zig/src/families/hy4_flash/fp8/memory.zig` (109 lines) and
//! `memory_test.zig` (105 lines). The host byte arithmetic is complete; no
//! device allocation is involved.
#![allow(non_upper_case_globals)]

use crate::fp8_config::{Config, engram_layers};
use crate::fp8_partition as part;

/// A 128 x 128 block scale's bytes: bf16 as the checkpoint stores it, fp32 as the GPU packs hold it.
///
/// Upstream: `memory.zig:8  pub const Scale`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scale {
    Stored = 2,
    Packed = 4,
}

impl Scale {
    #[must_use]
    pub fn bytes(self) -> usize {
        self as usize
    }
}

/// Upstream: `memory.zig:10  pub const Format`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Bf16,
    Fp8,
}

/// An [n, k] projection's bytes: bf16, or e4m3 codes plus a scale a block.
///
/// Upstream: `memory.zig:13  pub fn projBytes`.
#[must_use]
pub fn proj_bytes(f: Format, n: usize, k: usize, scale: Scale) -> usize {
    match f {
        Format::Bf16 => n * k * 2,
        Format::Fp8 => {
            n * k
                + n.div_ceil(part::block)
                    * k.div_ceil(part::block)
                    * scale.bytes()
        }
    }
}

/// The release's formats: layer 0's attention is all bf16; later layers keep q_b, linear_gate and o_proj in e4m3.
///
/// Upstream: `memory.zig:20  fn attnFormat`.
fn attn_format(layer: usize) -> Format {
    if layer == 0 {
        Format::Bf16
    } else {
        Format::Fp8
    }
}

fn attn_bytes(c: &Config, layer: usize, rank: usize, world: usize, scale: Scale) -> Result<usize, crate::fp8_config::Error> {
    let d = c.hidden;
    let a = part::Attn::of(c, layer, rank, world)?;
    let f = attn_format(layer);
    let mut n = 2 * (c.q_lora * d + c.q_lora + (c.kv_lora + c.heads(layer).rope) * d + c.kv_lora + d); // q_a, kv_a, norms
    n += 2 * a.kv_rows.len * c.kv_lora + 4 * a.heads.len; // kv_b, sinks
    n += proj_bytes(f, a.q_rows.len, c.q_lora, scale)
        + proj_bytes(f, a.gate_rows.len, d, scale)
        + proj_bytes(f, d, a.o_cols.len, scale);
    if c.kind[layer] == crate::fp8_config::Attention::Indexed {
        // the indexer, replicated
        let t = c.index_dim;
        n += 2 * (c.index_heads * d + c.index_heads * t * c.q_lora + t + t * d)
            + 4 * (c.index_ratio * t + 2 * t * t + t);
    }
    Ok(n)
}

fn ffn_bytes(c: &Config, layer: usize, rank: usize, world: usize, scale: Scale) -> Result<usize, crate::fp8_config::Error> {
    let d = c.hidden;
    if c.dense[layer] {
        return Ok(2 * 3 * part::ffn(c.dense_width, rank, world)?.len * d + 2 * d); // and post_fc2_norm
    }
    let w = part::expert(c, rank, world)?.len;
    let l = c.latent;
    let mut n = 2 * c.experts * d + 4 * c.experts + 2 * 2 * l * d; // router, its bias, latent down and up
    n += 2 * 3 * part::ffn(c.shared_width, rank, world)?.len * d + 2 * d; // shared expert, combine_output_norm
    Ok(n + c.experts * (proj_bytes(Format::Fp8, 2 * w, l, scale) + proj_bytes(Format::Fp8, l, w, scale)))
}

/// Engram's tensors besides its table: the token map, per-head norms, the value and key projections, the gate's norms.
///
/// Upstream: `memory.zig:55  fn engramBytes`.
fn engram_bytes(c: &Config, rank: usize, world: usize) -> Result<usize, crate::fp8_config::Error> {
    let d = c.hidden;
    let e = part::Engram::of(c, rank, world)?;
    let projections = 1 + c.hc_mult; // value_proj and a key_proj a stream
    Ok(4 * c.engram_map
        + 2 * e.heads.len * c.engram_dim
        + projections * 2 * (d * e.cols.len + d)
        + 2 * d * (3 * c.hc_mult + 1))
}

/// One decoder layer on a rank, Engram's table excluded.
///
/// Upstream: `memory.zig:63  pub fn layerBytes`.
///
/// # Errors
/// Propagates the partition split refusals.
pub fn layer_bytes(
    c: &Config,
    layer: usize,
    rank: usize,
    world: usize,
    scale: Scale,
) -> Result<usize, crate::fp8_config::Error> {
    let d = c.hidden;
    let hc = c.hc_mult;
    let mut n = 2 * 2 * d + 2 * (4 * 2 * hc * hc * d + 4 * 2 * hc + 4 * 2); // the two sandwich norms, iHC pre and post twice
    n += attn_bytes(c, layer, rank, world, scale)? + ffn_bytes(c, layer, rank, world, scale)?;
    if c.engram_slot(layer).is_some() {
        n += engram_bytes(c, rank, world)?;
    }
    Ok(n)
}

/// Embeddings (replicated), lm_head (split by vocabulary), the final norm and hc_head.
///
/// Upstream: `memory.zig:74  pub fn topBytes`.
///
/// # Errors
/// Propagates the vocabulary split refusal.
pub fn top_bytes(c: &Config, rank: usize, world: usize) -> Result<usize, crate::fp8_config::Error> {
    let d = c.hidden;
    Ok(2 * c.vocab * d
        + 2 * part::vocab(c, rank, world)?.len * d
        + 2 * d
        + 4 * (c.hc_mult * c.hc_mult * d + c.hc_mult + 1))
}

/// Every weight a rank holds in GPU memory: everything but the Engram tables.
///
/// Upstream: `memory.zig:81  pub fn weightBytes`.
///
/// # Errors
/// Propagates the partition split refusals.
pub fn weight_bytes(
    c: &Config,
    rank: usize,
    world: usize,
    scale: Scale,
) -> Result<usize, crate::fp8_config::Error> {
    let mut n = top_bytes(c, rank, world)?;
    for l in 0..c.layers {
        n += layer_bytes(c, l, rank, world, scale)?;
    }
    Ok(n)
}

/// How an Engram table is laid out per row.
///
/// Upstream: `memory.zig:89  pub fn engramTableBytes` row enum.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowFormat {
    Stored,
    Packed,
}

/// A rank's Engram rows across the four layers: bf16 as stored, or packed (e4m3 codes and an fp32 scale a row).
///
/// Upstream: `memory.zig:89  pub fn engramTableBytes`.
///
/// # Errors
/// Propagates the Engram split refusal.
pub fn engram_table_bytes(
    c: &Config,
    rank: usize,
    world: usize,
    row: RowFormat,
) -> Result<usize, crate::fp8_config::Error> {
    let e = part::Engram::of(c, rank, world)?;
    let per_row = match row {
        RowFormat::Stored => 2 * c.engram_dim,
        RowFormat::Packed => c.engram_dim + 4,
    };
    let mut n = 0usize;
    for s in 0..engram_layers {
        n += e.rows(c, s).len * per_row;
    }
    Ok(n)
}

/// KV a token on each rank: the indexed layers' latent and roped columns (bf16, whole on both ranks) and token key.
///
/// Upstream: `memory.zig:98  pub fn tokenBytes`.
#[must_use]
pub fn token_bytes(c: &Config) -> usize {
    let mut n = 0usize;
    for k in &c.kind[..c.layers] {
        if *k == crate::fp8_config::Attention::Indexed {
            n += 2 * (c.kv_lora + c.indexed.rope + c.index_dim);
        }
    }
    n
}

/// A stream's sliding rings: `window` latent rows in each sliding layer, whatever the context.
///
/// Upstream: `memory.zig:108  pub fn ringBytes`.
#[must_use]
pub fn ring_bytes(c: &Config) -> usize {
    let mut n = 0usize;
    for k in &c.kind[..c.layers] {
        if *k == crate::fp8_config::Attention::Sliding {
            n += 2 * (c.kv_lora + c.sliding.rope) * c.window;
        }
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fp8_config::{Why, parse};
    use crate::fp8_partition as part;

    const GIB: usize = 1 << 30;

    fn release() -> Config {
        let mut why = Why::default();
        parse(
            std::str::from_utf8(include_bytes!("../fixtures/fp8_config.json")).expect("utf8"),
            &mut why,
        )
        .expect("release parses")
    }

    const EXPERTS_BYTES: usize = 3_624_321_024; // a layer's routed expert stacks: e4m3 codes and bf16 scales
    const ENGRAM_BYTES: usize = 47_782_856; // an Engram layer's tensors besides its table

    /// Upstream: `memory_test.zig:17  test "one rank holds the release's text weights as stored, byte for byte (headers, DFly2 and vision skipped)"`.
    #[test]
    fn one_rank_holds_release_text_weights_as_stored() {
        let c = release();
        assert_eq!(
            layer_bytes(&c, 0, 0, 1, Scale::Stored).expect("layer 0"),
            402_782_160
        ); // dense, bf16 attention
        assert_eq!(
            layer_bytes(&c, 1, 0, 1, Scale::Stored).expect("layer 1"),
            139_598_800 + EXPERTS_BYTES + ENGRAM_BYTES
        );
        assert_eq!(
            layer_bytes(&c, 2, 0, 1, Scale::Stored).expect("layer 2"),
            207_793_488 + EXPERTS_BYTES
        ); // sliding
        assert_eq!(
            layer_bytes(&c, 5, 0, 1, Scale::Stored).expect("layer 5"),
            139_598_800 + EXPERTS_BYTES
        ); // indexed
        assert_eq!(
            weight_bytes(&c, 0, 1, Scale::Stored).expect("weights"),
            158_445_453_396
        );
        assert_eq!(
            engram_table_bytes(&c, 0, 1, RowFormat::Stored).expect("engram rows"),
            126_721_231_872
        );
    }

    /// Upstream: `memory_test.zig:34  test "two ranks: equal halves of every split, on whole heads and 128-row blocks"`.
    #[test]
    fn two_ranks_equal_halves_of_every_split() {
        let c = release();
        let mut why = Why::default();
        part::check(&c, 2, &mut why).expect("world 2 splits");
        for l in 0..c.layers {
            let a = [
                part::Attn::of(&c, l, 0, 2).expect("rank 0"),
                part::Attn::of(&c, l, 1, 2).expect("rank 1"),
            ];
            let h = c.heads(l);
            assert_eq!(a[0].heads.len, h.count / 2);
            assert_eq!(a[0].q_rows.len, a[1].q_rows.lo);
            assert_eq!(h.count * (h.nope + h.rope), a[1].q_rows.lo + a[1].q_rows.len);
            assert_eq!(h.count * (h.nope + h.v), a[1].kv_rows.lo + a[1].kv_rows.len);
            assert_eq!(a[1].o_cols.lo % part::block, 0);
        }
        assert_eq!(
            part::expert(&c, 1, 2).expect("expert"),
            part::Share { lo: 768, len: 768 }
        );
        assert_eq!(
            part::vocab(&c, 1, 2).expect("vocab"),
            part::Share {
                lo: 60_416,
                len: 60_416
            }
        );
        let e = [
            part::Engram::of(&c, 0, 2).expect("engram 0"),
            part::Engram::of(&c, 1, 2).expect("engram 1"),
        ];
        assert!(e[0].bias && !e[1].bias);
        assert_eq!(e[1].heads, part::Share { lo: 8, len: 8 }); // the 3-gram heads
        for s in 0..engram_layers {
            let r = [e[0].rows(&c, s), e[1].rows(&c, s)];
            assert_eq!(r[0].len, r[1].lo);
            let all: usize = c.engram_sizes[s].iter().map(|&p| p as usize).sum();
            assert_eq!(all, r[1].lo + r[1].len);
        }
    }

    /// Upstream: `memory_test.zig:59  test "two ranks: about 75 GiB of weights each, 30 GiB of Engram rows packed, 16.5 KiB of KV a token"`.
    #[test]
    fn two_ranks_packed_weights_engram_and_kv() {
        let c = release();
        let w = [
            weight_bytes(&c, 0, 2, Scale::Packed).expect("rank 0"),
            weight_bytes(&c, 1, 2, Scale::Packed).expect("rank 1"),
        ];
        assert_eq!(w[0], w[1]);
        assert!(w[0] > 74 * GIB && w[0] < 76 * GIB);
        assert!(w[0] + w[1] > weight_bytes(&c, 0, 1, Scale::Packed).expect("world 1"));
        let rows = [
            engram_table_bytes(&c, 0, 2, RowFormat::Packed).expect("rank 0 rows"),
            engram_table_bytes(&c, 1, 2, RowFormat::Packed).expect("rank 1 rows"),
        ];
        assert_eq!(rows[0] + rows[1], 660_006_416 * 100);
        assert!(rows[0] > 30 * GIB && rows[0] < 31 * GIB);
        assert_eq!(token_bytes(&c), 12 * (1_152 + 256));
        assert_eq!(ring_bytes(&c), 30 * 512 * 1_152);
    }

    /// Upstream: `memory_test.zig:75  test "four ranks: equal quarters on whole heads and 128-row blocks, ~38.4 GiB weights and ~15.4 GiB Engram each"`.
    #[test]
    fn four_ranks_equal_quarters() {
        let c = release();
        let mut why = Why::default();
        part::check(&c, 4, &mut why).expect("world 4 splits");
        assert_eq!(
            part::Attn::of(&c, 0, 3, 4).expect("indexed rank 3").heads,
            part::Share { lo: 24, len: 8 } // indexed: 32 -> 4 x 8
        );
        assert_eq!(
            part::Attn::of(&c, 2, 3, 4).expect("sliding rank 3").heads,
            part::Share { lo: 48, len: 16 } // sliding: 64 -> 4 x 16
        );
        assert_eq!(
            part::expert(&c, 3, 4).expect("expert rank 3"),
            part::Share {
                lo: 1_152,
                len: 384
            } // 12 blocks -> 4 x 3 blocks
        );
        assert_eq!(
            part::vocab(&c, 3, 4).expect("vocab rank 3"),
            part::Share {
                lo: 90_624,
                len: 30_208
            }
        );
        let mut w_sum = 0usize;
        let mut row_sum = 0usize;
        for r in 0..4 {
            let w = weight_bytes(&c, r, 4, Scale::Packed).expect("weights");
            assert_eq!(weight_bytes(&c, 0, 4, Scale::Packed).expect("rank 0"), w);
            assert!(w > 38 * GIB && w < 39 * GIB);
            w_sum += w;
            let e = part::Engram::of(&c, r, 4).expect("engram");
            assert_eq!(e.heads.len, 4);
            assert_eq!(r == 0, e.bias);
            let rows = engram_table_bytes(&c, r, 4, RowFormat::Packed).expect("rows");
            assert!(rows > 15 * GIB && rows < 16 * GIB);
            row_sum += rows;
        }
        assert!(w_sum > weight_bytes(&c, 0, 1, Scale::Packed).expect("world 1"));
        assert_eq!(row_sum, 660_006_416 * 100);
    }

    /// Upstream: `memory_test.zig:92  test "worlds the split refuses: three ranks, zero, five, or a width off the blocks"`.
    #[test]
    fn worlds_the_split_refuses() {
        let mut c = release();
        let mut why = Why::default();
        assert_eq!(part::check(&c, 0, &mut why), Err(crate::fp8_config::Error::UnsupportedWorld));
        assert_eq!(part::check(&c, 3, &mut why), Err(crate::fp8_config::Error::UnsupportedWorld));
        assert_eq!(part::check(&c, 5, &mut why), Err(crate::fp8_config::Error::UnsupportedWorld));
        assert_eq!(
            part::Attn::of(&c, 0, 2, 2),
            Err(crate::fp8_config::Error::UnsupportedWorld)
        );
        c.expert_width = 1_408;
        assert_eq!(
            part::check(&c, 2, &mut why),
            Err(crate::fp8_config::Error::SplitNotOnBlocks)
        );
        assert!(why.text().contains("routed expert width 1408"), "{}", why.text());
        part::check(&c, 1, &mut why).expect("world 1 has no split");
    }
}
