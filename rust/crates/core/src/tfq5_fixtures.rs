//! Shared TFQ5 test fixtures: wire writers and synthetic shards.
//!
//! The shapes upstream's `tfq5_vectors_test.zig` and the validator tests
//! build in one place, over the port's own small word patterns.

use crate::tfq5_format::{
    ALIGN_16K, FLAG_HAS_SU, FLAG_HAS_SV, FORMAT_VERSION, MAGIC_TFP5, Tfp5TensorMeta,
};

pub fn put_u32(bytes: &mut [u8], off: usize, value: u32) {
    bytes[off..off + 4].copy_from_slice(&value.to_le_bytes());
}

pub fn put_u64(bytes: &mut [u8], off: usize, value: u64) {
    bytes[off..off + 8].copy_from_slice(&value.to_le_bytes());
}

/// One metadata record onto the wire at `off`.
pub fn write_meta(buf: &mut [u8], off: usize, m: &Tfp5TensorMeta) {
    buf[off..off + 56].copy_from_slice(&m.name);
    for (i, v) in [
        m.r,
        m.c,
        m.orig_r,
        m.orig_c,
        m.rate_x2,
        m.flags,
        m.sc_off,
        m.su_off,
        m.sv_off,
        m.snr_db.to_bits(),
    ]
    .into_iter()
    .enumerate()
    {
        put_u32(buf, off + 56 + 4 * i, v);
    }
    for (i, v) in [m.word_off, m.word_count, m.weight_xxh64, m.block_meta_off]
        .into_iter()
        .enumerate()
    {
        put_u64(buf, off + 96 + 8 * i, v);
    }
}

/// A one-tensor shard at rate 6: 128x128 words, one scale, su and sv,
/// everything at its aligned offset (the shape of upstream's
/// `buildSyntheticTfp5`, with a local word pattern instead of the frozen
/// block vector).
pub fn one_tensor_shard() -> Vec<u8> {
    use crate::tfq5_format::tensor_u32_words;
    let word_count = tensor_u32_words(128, 128, 6).unwrap();
    let off_meta = 64u64;
    let off_scales = ALIGN_16K as u64;
    let off_su_sv = ALIGN_16K as u64 * 2;
    let off_weights = ALIGN_16K as u64 * 3;
    let total = usize::try_from(off_weights + word_count * 4).unwrap();
    let mut buf = vec![0u8; total];
    put_u32(&mut buf, 0, MAGIC_TFP5);
    put_u32(&mut buf, 4, FORMAT_VERSION);
    put_u32(&mut buf, 8, 1);
    put_u64(&mut buf, 16, off_meta);
    put_u64(&mut buf, 24, off_scales);
    put_u64(&mut buf, 32, off_su_sv);
    put_u64(&mut buf, 40, off_weights);
    put_u64(&mut buf, 48, 1);
    put_u64(&mut buf, 56, word_count);
    let weights: Vec<u8> = (0..word_count as u32)
        .flat_map(|i| i.wrapping_mul(2_654_435_761).to_le_bytes())
        .collect();
    let mut name = [0u8; 56];
    let text = b"layers.0.mlp.down_proj";
    name[..text.len()].copy_from_slice(text);
    let m = Tfp5TensorMeta {
        name,
        r: 128,
        c: 128,
        orig_r: 128,
        orig_c: 128,
        rate_x2: 6,
        flags: FLAG_HAS_SU | FLAG_HAS_SV,
        sc_off: 0,
        su_off: 0,
        sv_off: 128,
        snr_db: 21.5,
        word_off: 0,
        word_count,
        weight_xxh64: crate::xxhash64::hash(0, &weights),
        block_meta_off: 0,
    };
    write_meta(&mut buf, off_meta as usize, &m);
    buf[off_scales as usize..][..2].copy_from_slice(&0x3C00u16.to_le_bytes());
    for i in 0..128 {
        buf[off_su_sv as usize + i * 2..][..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        buf[off_su_sv as usize + 256 + i * 2..][..2].copy_from_slice(&0x3C00u16.to_le_bytes());
    }
    buf[off_weights as usize..][..weights.len()].copy_from_slice(&weights);
    buf
}

/// One expert's three projections at rate 6, 128x128, over one shard.
pub fn moe_shard() -> Vec<u8> {
    let words = 1536u64;
    let off_meta = 64u64;
    let off_scales = ALIGN_16K as u64;
    let off_su_sv = ALIGN_16K as u64 * 2;
    let off_weights = ALIGN_16K as u64 * 3;
    let mut buf = vec![0u8; (off_weights + 3 * words * 4) as usize];
    put_u32(&mut buf, 0, MAGIC_TFP5);
    put_u32(&mut buf, 4, FORMAT_VERSION);
    put_u32(&mut buf, 8, 3);
    put_u64(&mut buf, 16, off_meta);
    put_u64(&mut buf, 24, off_scales);
    put_u64(&mut buf, 32, off_su_sv);
    put_u64(&mut buf, 40, off_weights);
    put_u64(&mut buf, 48, 3);
    put_u64(&mut buf, 56, 3 * words);
    for i in 0..3usize {
        let leaf: &[u8] = [b"gate".as_slice(), b"up", b"down"][i];
        let mut name = [0u8; 56];
        name[..2].copy_from_slice(b"e0");
        name[2] = b'.';
        name[3..3 + leaf.len()].copy_from_slice(leaf);
        let m = Tfp5TensorMeta {
            name,
            r: 128,
            c: 128,
            orig_r: 128,
            orig_c: 128,
            rate_x2: 6,
            flags: FLAG_HAS_SU | FLAG_HAS_SV,
            sc_off: i as u32,
            su_off: i as u32 * 128,
            sv_off: i as u32 * 128,
            word_off: i as u64 * words,
            word_count: words,
            weight_xxh64: crate::xxhash64::hash(0, &[0u8; 4 * 1536]),
            ..Tfp5TensorMeta::default()
        };
        write_meta(&mut buf, off_meta as usize + 128 * i, &m);
    }
    buf
}
