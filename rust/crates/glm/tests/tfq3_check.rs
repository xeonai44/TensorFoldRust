//! TFQ3 file checks against valid controls and named refusals, and the fusion
//! and KDA predicates (no GPU).
//!
//! Port of `zig/src/families/glm/tfq3_check_test.zig` (327 lines).

use tensorfold_core::tfq3_format::{
    ExpertMeta, LayerHeader, NonMoeHeader, FORMAT_VERSION, MAGIC_LAYER, MAGIC_NONMOE, MAGIC_TABLES,
};
use tensorfold_glm::tfq3_check as check;

const NM_SCALES: usize = 16384;
const NM_WEIGHTS: usize = 32768;

fn put32(b: &mut [u8], at: usize, v: u32) {
    b[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

fn put64(b: &mut [u8], at: usize, v: u64) {
    b[at..at + 8].copy_from_slice(&v.to_le_bytes());
}

fn nm_meta(name: &str, r: u32, c: u32, bits: u32) -> check::NonMoeTensorMeta {
    let mut m = check::NonMoeTensorMeta {
        name: [0; 80],
        r,
        c,
        b_bits: bits,
        sc_off: 0,
        word_off: 0,
        word_count: u64::from(r) * u64::from(c) * u64::from(bits) / 32,
        snr_db: 0.0,
        pad: [0; 3],
    };
    m.name[..name.len()].copy_from_slice(name.as_bytes());
    m
}

fn meta_bytes(m: &check::NonMoeTensorMeta) -> [u8; 128] {
    let mut b = [0u8; 128];
    b[..80].copy_from_slice(&m.name);
    put32(&mut b, 80, m.r);
    put32(&mut b, 84, m.c);
    put32(&mut b, 88, m.b_bits);
    put32(&mut b, 92, m.sc_off);
    put64(&mut b, 96, m.word_off);
    put64(&mut b, 104, m.word_count);
    put32(&mut b, 112, m.snr_db.to_bits());
    for (i, v) in m.pad.iter().enumerate() {
        put32(&mut b, 116 + 4 * i, *v);
    }
    b
}

fn non_moe_header_bytes(h: &NonMoeHeader) -> [u8; 64] {
    let mut b = [0u8; 64];
    put32(&mut b, 0, h.magic);
    put32(&mut b, 4, h.version);
    put32(&mut b, 8, h.num_tensors);
    put32(&mut b, 12, h.pad0);
    put64(&mut b, 16, h.off_meta);
    put64(&mut b, 24, h.off_scales);
    put64(&mut b, 32, h.off_weights);
    put64(&mut b, 40, h.total_scale_halfs);
    put64(&mut b, 48, h.total_weight_words);
    put64(&mut b, 56, h.pad1);
    b
}

fn layer_header_bytes(h: &LayerHeader) -> [u8; 144] {
    let mut b = [0u8; 144];
    put32(&mut b, 0, h.magic);
    put32(&mut b, 4, h.version);
    put32(&mut b, 8, h.layer_idx);
    put32(&mut b, 12, h.num_experts);
    put32(&mut b, 16, h.num_tensors);
    put32(&mut b, 20, h.hidden_size);
    put32(&mut b, 24, h.moe_inter);
    put32(&mut b, 28, h.reserved0);
    put64(&mut b, 32, h.raw_fp8_bytes);
    put64(&mut b, 40, h.stream_words);
    put64(&mut b, 48, h.scale_halfs);
    put64(&mut b, 56, h.off_meta);
    put64(&mut b, 64, h.off_scales);
    put64(&mut b, 72, h.off_weights);
    for (i, v) in h.reserved1.iter().enumerate() {
        put64(&mut b, 80 + 8 * i, *v);
    }
    b[112..144].copy_from_slice(&h.meta_tag);
    b
}

fn expert_meta_bytes(e: &ExpertMeta) -> [u8; 64] {
    let mut b = [0u8; 64];
    put32(&mut b, 0, e.b_bits);
    put32(&mut b, 4, e.heat_rank);
    put64(&mut b, 8, e.gate_word_off);
    put64(&mut b, 16, e.up_word_off);
    put64(&mut b, 24, e.down_word_off);
    put32(&mut b, 32, e.gate_sc_off);
    put32(&mut b, 36, e.up_sc_off);
    put32(&mut b, 40, e.down_sc_off);
    put32(&mut b, 44, e.gate_snr_db.to_bits());
    put32(&mut b, 48, e.up_snr_db.to_bits());
    put32(&mut b, 52, e.down_snr_db.to_bits());
    put32(&mut b, 56, e.reserved[0]);
    put32(&mut b, 60, e.reserved[1]);
    b
}

/// `len` bytes carrying the nonmoe header and one record at 128.
fn non_moe_bytes(len: usize, h: NonMoeHeader, m: check::NonMoeTensorMeta) -> Vec<u8> {
    let mut bytes = vec![0u8; len];
    bytes[..64].copy_from_slice(&non_moe_header_bytes(&h));
    bytes[128..256].copy_from_slice(&meta_bytes(&m));
    bytes
}

/// A valid nonmoe.tffpw's header and record: one 128 x 128 4-bit tensor,
/// records at 128, scales and weights on 16 KiB boundaries.
fn non_moe_file() -> (NonMoeHeader, check::NonMoeTensorMeta) {
    let h = NonMoeHeader {
        magic: MAGIC_NONMOE,
        version: FORMAT_VERSION,
        num_tensors: 1,
        pad0: 0,
        off_meta: 128,
        off_scales: NM_SCALES as u64,
        off_weights: NM_WEIGHTS as u64,
        total_scale_halfs: 1,
        total_weight_words: 2048,
        pad1: 0,
    };
    (h, nm_meta("lm_head", 128, 128, 4))
}

const NM_LEN: usize = NM_WEIGHTS + 2048 * 4;

/// Mirrors `tfq3_check_test.zig:29`: nonmoe.tffpw's valid control passes and
/// each bad header, section or record is refused by name.
#[test]
fn nonmoes_valid_control_passes_and_each_bad_header_section_or_record_is_refused() {
    let (h, m) = non_moe_file();
    let ok = check::non_moe(&non_moe_bytes(NM_LEN, h, m)).unwrap();
    assert_eq!(ok.count, 1);
    assert_eq!(ok.scales.off, NM_SCALES);
    let buf = non_moe_bytes(NM_LEN, h, m);
    assert_eq!(check::non_moe(&buf[..32]).err(), Some(check::Error::Tfq3Truncated));
    // E326's witness: a 64-byte file whose one record sits at 16384
    let short = NonMoeHeader { off_meta: 16384, ..h };
    assert_eq!(
        check::non_moe(&non_moe_bytes(NM_LEN, short, m)[..64]).err(),
        Some(check::Error::Tfq3Truncated)
    );
    struct Case {
        want: check::Error,
        h: NonMoeHeader,
        m: check::NonMoeTensorMeta,
    }
    let mut cases: [Case; 14] = std::array::from_fn(|_| Case {
        want: check::Error::Tfq3Truncated,
        h,
        m,
    });
    cases[0].h.magic = 0xDEAD_BEEF;
    cases[0].want = check::Error::UnsupportedQuantization;
    cases[1].h.off_meta = u64::MAX;
    cases[1].want = check::Error::Tfq3Overflow;
    cases[2].h.off_meta = 129;
    cases[2].want = check::Error::Tfq3Misaligned;
    cases[3].h.off_scales = NM_SCALES as u64 - 384;
    cases[3].want = check::Error::Tfq3Misaligned;
    cases[4].h.off_weights = NM_SCALES as u64;
    cases[4].want = check::Error::Tfq3Overlap;
    cases[5].h.total_weight_words = 4096; // past the file
    cases[6].h.total_scale_halfs = u64::MAX / 2 + 1;
    cases[6].want = check::Error::Tfq3Overflow;
    cases[7].m.b_bits = 3;
    cases[7].want = check::Error::Tfq3Bits;
    cases[8].m = nm_meta("lm_head", 100, 128, 4);
    cases[8].want = check::Error::Tfq3Geometry;
    cases[9].m.word_count = 2047;
    cases[9].want = check::Error::Tfq3Geometry;
    cases[10].m.word_off = 4; // its 2048 words run one uint4 past the stream
    cases[11].m.sc_off = 1;
    cases[12].h.num_tensors = 0;
    cases[12].want = check::Error::Tfq3Geometry;
    cases[13].h.num_tensors = 200; // records running into the scales
    cases[13].want = check::Error::Tfq3Overlap;
    for (i, c) in cases.iter().enumerate() {
        assert_eq!(
            check::non_moe(&non_moe_bytes(NM_LEN, c.h, c.m)).err(),
            Some(c.want),
            "case {i}"
        );
    }
}

const LW: check::LayerWant =
    check::LayerWant { layer: 3, experts: 1, hidden: 4096, inter: 2048 };
const L_META: usize = 144;
const L_SCALES: usize = 32768;
const L_WEIGHTS: usize = 49152;

/// A valid layer file of `want.experts` experts at `bits`, gate, up and down
/// back to back, scales in the same order.
fn layer_file(bits: u32) -> (Vec<u8>, LayerHeader, ExpertMeta) {
    let words: usize = 2048 * 4096 * bits as usize / 32;
    let h = LayerHeader {
        magic: MAGIC_LAYER,
        version: FORMAT_VERSION,
        layer_idx: 3,
        num_experts: 1,
        num_tensors: 3,
        hidden_size: 4096,
        moe_inter: 2048,
        stream_words: 3 * words as u64,
        scale_halfs: 3 * 512,
        off_meta: L_META as u64,
        off_scales: L_SCALES as u64,
        off_weights: L_WEIGHTS as u64,
        ..LayerHeader::default()
    };
    let e = ExpertMeta {
        b_bits: bits,
        up_word_off: words as u64,
        down_word_off: 2 * words as u64,
        up_sc_off: 512,
        down_sc_off: 1024,
        ..ExpertMeta::default()
    };
    (vec![0u8; L_WEIGHTS + 3 * words * 4], h, e)
}

fn layer_bytes(mut base: Vec<u8>, h: LayerHeader, e: ExpertMeta) -> Vec<u8> {
    base[..L_WEIGHTS].fill(0);
    base[..144].copy_from_slice(&layer_header_bytes(&h));
    base[144..208].copy_from_slice(&expert_meta_bytes(&e));
    base
}

/// Mirrors `tfq3_check_test.zig:113`: a layer file's valid control passes and
/// each bad index, width, offset or extent is refused.
#[test]
fn a_layer_files_valid_control_passes_and_each_bad_field_is_refused() {
    let (buf, h, e) = layer_file(4);
    assert!(!check::layer(&layer_bytes(buf.clone(), h, e), LW).unwrap().has_5b);
    let five = ExpertMeta { b_bits: 5, ..e }; // 5-bit extents overrun a 4-bit stream
    assert_eq!(
        check::layer(&layer_bytes(buf.clone(), h, five), LW).err(),
        Some(check::Error::Tfq3Truncated)
    );
    let want7 = check::LayerWant { layer: 7, ..LW }; // E326: layer_07.tffpw holding layer 3's header
    assert_eq!(
        check::layer(&layer_bytes(buf.clone(), h, e), want7).err(),
        Some(check::Error::Tfq3Layer)
    );
    let more = check::LayerWant { experts: 2, ..LW };
    assert_eq!(
        check::layer(&layer_bytes(buf.clone(), h, e), more).err(),
        Some(check::Error::Tfq3Layer)
    );
    // E326's witness: a 144-byte layer file with one expert's record at 16384
    assert_eq!(
        check::layer(&layer_bytes(buf.clone(), h, e)[..144], LW).err(),
        Some(check::Error::Tfq3Truncated)
    );
    struct Case {
        want: check::Error,
        h: LayerHeader,
        e: ExpertMeta,
    }
    let mut cases: [Case; 10] = std::array::from_fn(|_| Case {
        want: check::Error::Tfq3Truncated,
        h,
        e,
    });
    cases[0].h.version = 2;
    cases[0].want = check::Error::UnsupportedQuantization;
    cases[1].h.num_tensors = 4;
    cases[1].want = check::Error::Tfq3Geometry;
    cases[2].h.off_meta = L_META as u64 + 1;
    cases[2].want = check::Error::Tfq3Misaligned;
    cases[3].h.off_weights = L_SCALES as u64;
    cases[3].want = check::Error::Tfq3Overlap;
    cases[4].h.stream_words = u64::MAX / 2;
    cases[4].want = check::Error::Tfq3Overflow;
    cases[5].e.b_bits = 6;
    cases[5].want = check::Error::Tfq3Bits;
    cases[6].e.down_word_off += 4; // down's last uint4 past the stream
    cases[7].e.down_sc_off += 1;
    cases[8].h.scale_halfs = 3 * 512 - 1;
    cases[9].h.off_meta = 0;
    cases[9].want = check::Error::Tfq3Overlap;
    for (i, c) in cases.iter().enumerate() {
        assert_eq!(
            check::layer(&layer_bytes(buf.clone(), c.h, c.e), LW).err(),
            Some(c.want),
            "case {i}"
        );
    }
}

/// Mirrors `tfq3_check_test.zig:155`: a 5-bit expert sets the routed
/// specialization.
#[test]
fn a_5_bit_expert_sets_the_routed_specialization() {
    let (buf, h, e) = layer_file(5);
    assert!(check::layer(&layer_bytes(buf, h, e), LW).unwrap().has_5b);
}

/// Mirrors `tfq3_check_test.zig:163`: the table file needs the kernels' whole
/// table, finite.
#[test]
fn the_table_file_needs_the_kernels_whole_table_finite() {
    let mut tbl = [0u8; check::tables_bytes];
    put32(&mut tbl, 0, MAGIC_TABLES);
    put32(&mut tbl, 4, FORMAT_VERSION);
    check::tables(&tbl).unwrap();
    assert_eq!(
        check::tables(&tbl[..check::tables_bytes - 2]).err(),
        Some(check::Error::Tfq3Table)
    );
    assert_eq!(check::tables(&tbl[..4]).err(), Some(check::Error::Tfq3Truncated));
    let mut bad = tbl;
    put32(&mut bad, 1088, 0x7e00); // a NaN in lut4
    assert_eq!(check::tables(&bad).err(), Some(check::Error::Tfq3Table));
    let mut bad = tbl;
    put32(&mut bad, 8, f32::INFINITY.to_bits());
    assert_eq!(check::tables(&bad).err(), Some(check::Error::Tfq3Table));
    let mut bad = tbl;
    put32(&mut bad, 0, 0xDEAD_BEEF);
    assert_eq!(check::tables(&bad).err(), Some(check::Error::UnsupportedQuantization));
}

/// Mirrors `tfq3_check_test.zig:186`: shared fusion only at the routed width
/// for both projections, the kernels' shapes and every stage.
#[test]
fn shared_fusion_needs_the_routed_width_shapes_and_every_stage() {
    fn gu(bits: u8) -> check::Proj {
        check::Proj { runs: 1, bits, group: 512, n: 4096, k: 4096 }
    }
    fn down(bits: u8) -> check::Proj {
        check::Proj { runs: 1, bits, group: 512, n: 4096, k: 2048 }
    }
    // the eight width cases: fused only where gate/up, down and the routed
    // specialization agree
    for has_5b in [false, true] {
        for gb in [4u8, 5] {
            for db in [4u8, 5] {
                let want = gb == db && gb == if has_5b { 5 } else { 4 };
                assert_eq!(
                    want,
                    check::shared_fusion(gu(gb), down(db), has_5b, 4096, 2048, true, true)
                );
            }
        }
    }
    assert!(!check::shared_fusion(gu(4), down(4), false, 4096, 2048, false, true)); // a stage off
    assert!(!check::shared_fusion(gu(4), down(4), false, 4096, 2048, true, false)); // combine unfused
    let mut two = gu(4);
    two.runs = 2;
    assert!(!check::shared_fusion(two, down(4), false, 4096, 2048, true, true));
    let mut g64 = down(4);
    g64.group = 64;
    assert!(!check::shared_fusion(gu(4), g64, false, 4096, 2048, true, true));
    let mut wide = gu(4);
    wide.n = 2 * 3072;
    assert!(!check::shared_fusion(wide, down(4), false, 4096, 2048, true, true));
    assert!(!check::shared_fusion(gu(4), down(4), false, 4096, 3072, true, true));
}

/// Mirrors `tfq3_check_test.zig:215`: dense GLU fuses only when up's words,
/// scales and table follow gate's.
#[test]
fn dense_glu_fuses_only_when_ups_words_scales_and_table_follow_gates() {
    let n: usize = 12288;
    let k: usize = 4096;
    let gate = check::RunAt {
        w_buf: 1,
        w_off: 0,
        s_buf: 2,
        s_off: 0,
        t_buf: 3,
        t_off: 0,
        row: 0,
        n,
        bits: 4,
        group: 512,
    };
    let mut up = gate;
    up.row = n;
    up.w_off = n * k * 4 / 8;
    up.s_off = (n / 128) * (k / 128) * 2;
    assert!(check::glu_contiguous(gate, up, n, k));
    let mut gap = up;
    gap.w_off += 4096 * 4; // E326's witness: a 4096-word gap after gate
    assert!(!check::glu_contiguous(gate, gap, n, k));
    let mut scale = up;
    scale.s_off += 2;
    assert!(!check::glu_contiguous(gate, scale, n, k));
    let mut other = up;
    other.w_buf = 9;
    assert!(!check::glu_contiguous(gate, other, n, k));
    let mut table = up;
    table.t_off = 16384;
    assert!(!check::glu_contiguous(gate, table, n, k));
    let mut bits = up;
    bits.bits = 5;
    assert!(!check::glu_contiguous(gate, bits, n, k));
}

/// Mirrors `tfq3_check_test.zig:252`: without a TFQ3 layer the KDA keeps
/// main's pipeline in every case.
#[test]
fn without_a_tfq3_layer_the_kda_keeps_mains_pipeline() {
    for q8 in [false, true] {
        for built in [false, true] {
            for split in [false, true] {
                for tp in [1u32, 2] {
                    for rows in 1..9u32 {
                        assert_eq!(
                            check::kda_q8(false, q8, built, split, tp, rows),
                            check::KdaQ8::None
                        );
                        let got = check::kda_q8(true, q8, built, split, tp, rows);
                        let want = if !q8 || !built || tp != 1 {
                            check::KdaQ8::None
                        } else if split {
                            check::KdaQ8::Parts
                        } else if rows > 1 {
                            check::KdaQ8::Window
                        } else {
                            check::KdaQ8::None
                        };
                        assert_eq!(want, got);
                    }
                }
            }
        }
    }
}

/// Mirrors `tfq3_check_test.zig:275`: a record serves a tensor only whole and
/// at the model's shape.
#[test]
fn a_record_serves_a_tensor_only_whole_and_at_the_models_shape() {
    check::record_fits(154880, 4096, 0, 154880, 154880, 4096).unwrap();
    assert_eq!(
        check::record_fits(128, 128, 0, 154880, 154880, 4096).err(),
        Some(check::Error::Tfq3RecordShape) // E329b's witness
    );
    assert_eq!(
        check::record_fits(154880, 2048, 0, 154880, 154880, 4096).err(),
        Some(check::Error::Tfq3RecordShape)
    );
    assert_eq!(
        check::record_fits(154880, 4096, 77440, 77440, 154880, 4096).err(),
        Some(check::Error::Tfq3RecordSlice) // TP2 rank 1's head
    );
    assert_eq!(
        check::record_fits(154880, 4096, 0, 77440, 154880, 4096).err(),
        Some(check::Error::Tfq3RecordSlice)
    );

    check::record_slice_fits(154880, 4096, 0, 77440, 154880, 4096).unwrap();
    check::record_slice_fits(154880, 4096, 77440, 77440, 154880, 4096).unwrap();
    check::record_slice_fits(12288, 4096, 3072, 3072, 12288, 4096).unwrap();
    assert_eq!(
        check::record_slice_fits(12288, 4096, 64, 3072, 12288, 4096).err(),
        Some(check::Error::Tfq3RecordSlice)
    );
    assert_eq!(
        check::record_slice_fits(12288, 4096, 0, 192, 12288, 4096).err(),
        Some(check::Error::Tfq3RecordSlice)
    );
    assert_eq!(
        check::record_slice_fits(12288, 4096, 0, 3072, 12288, 2048).err(),
        Some(check::Error::Tfq3RecordShape)
    );
}

/// Mirrors `tfq3_check_test.zig:298`: a 4-bit record's words start on the 16
/// bytes the kernels' uint4 loads read.
#[test]
fn a_4_bit_records_words_start_on_uint4() {
    let (mut nh, nm) = non_moe_file();
    // a stream twice the tensor, so each offset below stays inside it: only
    // its alignment is wrong
    nh.total_weight_words = 4096;
    let len = NM_WEIGHTS + 4096 * 4;
    check::non_moe(&non_moe_bytes(len, nh, nm)).unwrap();
    for off in [1u64, 2, 3] {
        let mut m = nm;
        m.word_off = off;
        assert_eq!(
            check::non_moe(&non_moe_bytes(len, nh, m)).err(),
            Some(check::Error::Tfq3Misaligned)
        );
    }
    let (buf, h, e) = layer_file(4);
    for p in 0..3 {
        let x = match p {
            0 => ExpertMeta { gate_word_off: 1, ..e },
            1 => ExpertMeta { up_word_off: e.up_word_off + 1, ..e },
            _ => ExpertMeta { down_word_off: e.down_word_off - 2, ..e },
        };
        assert_eq!(
            check::layer(&layer_bytes(buf.clone(), h, x), LW).err(),
            Some(check::Error::Tfq3Misaligned)
        );
    }
    // 5-bit words are read one at a time: an odd offset inside the stream is
    // no refusal
    let (buf5, h5, e5) = layer_file(5);
    let e5 = ExpertMeta { gate_word_off: 1, up_word_off: 1, ..e5 }; // up an exact copy of gate's words
    check::layer(&layer_bytes(buf5, h5, e5), LW).unwrap();
}

/// Mirrors `tfq3_check_test.zig:330`: experts' projections or dense records on
/// partly the same words are refused; an exact copy stays.
#[test]
fn partly_shared_ranges_are_refused_an_exact_copy_stays() {
    let (bytes, h, e) = layer_file(4);
    check::layer(&layer_bytes(bytes.clone(), h, e), LW).unwrap();
    let words: usize = 2048 * 4096 * 4 / 32;
    let copy = ExpertMeta { up_word_off: 0, ..e }; // up an exact copy of gate's words
    check::layer(&layer_bytes(bytes.clone(), h, copy), LW).unwrap();
    let half = ExpertMeta { up_word_off: (words / 2) as u64, ..e };
    assert_eq!(
        check::layer(&layer_bytes(bytes, h, half), LW).err(),
        Some(check::Error::Tfq3SharedRange)
    );

    let nh = NonMoeHeader {
        magic: MAGIC_NONMOE,
        version: FORMAT_VERSION,
        num_tensors: 2,
        pad0: 0,
        off_meta: 128,
        off_scales: NM_SCALES as u64,
        off_weights: NM_WEIGHTS as u64,
        total_scale_halfs: 2,
        total_weight_words: 2 * 2048,
        pad1: 0,
    };
    let a = nm_meta("lm_head", 128, 128, 4);
    let mut b = a;
    for (word_off, ok) in [(2048u64, true), (0, true), (1024, false)] {
        b.word_off = word_off;
        b.sc_off = if word_off == 2048 { 1 } else { 0 };
        let mut nm = vec![0u8; NM_WEIGHTS + 2 * 2048 * 4];
        nm[..64].copy_from_slice(&non_moe_header_bytes(&nh));
        nm[128..256].copy_from_slice(&meta_bytes(&a));
        nm[256..384].copy_from_slice(&meta_bytes(&b));
        if ok {
            check::non_moe(&nm).unwrap();
        } else {
            assert_eq!(check::non_moe(&nm).err(), Some(check::Error::Tfq3SharedRange));
        }
    }
}
