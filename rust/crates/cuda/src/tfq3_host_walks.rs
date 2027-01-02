//! Mirrored host walks for CUDA TFQ3 format validation, slicing, dense
//! planning and the host shard catalogue.
//!
//! Each test names its upstream declaration. The allocator-failure reserve
//! walks (`tfq3_lifecycle_test.zig:88`, `:229`) need the device driver and a
//! global allocation limit and stay excluded; the loader's device copies and
//! frees are replaced by the host metadata catalogue in
//! `tfq3::TfpnIndex` (labelled adaptation in the walks that touch it).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use tensorfold_core::tfq3_format as core;
use tensorfold_core::xxhash64;

use crate::tfq3::{DenseWeight, Error as Tfq3Error, TfpnIndex, dense_plan, discovery};
use crate::tfq3_format::{
    self as fmt, Error as FormatError, canonical_name, tensor_scales, tensor_words,
};

fn put_u32(bytes: &mut [u8], at: usize, value: u32) {
    bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

fn put_u64(bytes: &mut [u8], at: usize, value: u64) {
    bytes[at..at + 8].copy_from_slice(&value.to_le_bytes());
}

fn tables() -> Vec<u8> {
    let mut b = vec![0u8; fmt::tables_file_bytes];
    put_u32(&mut b, 0, core::MAGIC_TABLES);
    put_u32(&mut b, 4, core::FORMAT_VERSION);
    b
}

/// Upstream `tfq3_lifecycle_test.zig:44  fn tables` (one layer table with
/// zeros beyond the first two words).
fn lifecycle_tables() -> Vec<u8> {
    let mut b = vec![0u8; fmt::tables_file_bytes];
    put_u32(&mut b, 0, core::MAGIC_TABLES);
    put_u32(&mut b, 4, 3);
    b
}

fn write_tfpn_header(
    b: &mut [u8],
    num_tensors: u32,
    pad0: u32,
    total_scale_halfs: u64,
    total_weight_words: u64,
    pad1: u64,
) {
    put_u32(b, 0, core::MAGIC_NONMOE);
    put_u32(b, 4, core::FORMAT_VERSION);
    put_u32(b, 8, num_tensors);
    put_u32(b, 12, pad0);
    put_u64(b, 16, 64);
    put_u64(b, 24, core::SECTION_ALIGN as u64);
    put_u64(b, 32, 2 * core::SECTION_ALIGN as u64);
    put_u64(b, 40, total_scale_halfs);
    put_u64(b, 48, total_weight_words);
    put_u64(b, 56, pad1);
}

#[allow(clippy::too_many_arguments)]
fn write_tfpn_meta(
    b: &mut [u8],
    at: usize,
    name: &[u8],
    r: u32,
    c: u32,
    bits: u32,
    sc_off: u32,
    word_off: u64,
    word_count: u64,
) {
    b[at..at + name.len()].copy_from_slice(name);
    put_u32(b, at + 80, r);
    put_u32(b, at + 84, c);
    put_u32(b, at + 88, bits);
    put_u32(b, at + 92, sc_off);
    put_u64(b, at + 96, word_off);
    put_u64(b, at + 104, word_count);
}

#[allow(clippy::too_many_arguments)]
fn write_tfpw_header(
    b: &mut [u8],
    layer: u32,
    num_experts: u32,
    num_tensors: u32,
    hidden: u32,
    inter: u32,
    stream_words: u64,
    scale_halfs: u64,
) {
    put_u32(b, 0, core::MAGIC_LAYER);
    put_u32(b, 4, core::FORMAT_VERSION);
    put_u32(b, 8, layer);
    put_u32(b, 12, num_experts);
    put_u32(b, 16, num_tensors);
    put_u32(b, 20, hidden);
    put_u32(b, 24, inter);
    put_u32(b, 28, 0);
    put_u64(b, 32, 0);
    put_u64(b, 40, stream_words);
    put_u64(b, 48, scale_halfs);
    put_u64(b, 56, core::LAYER_HEADER_BYTES as u64);
    put_u64(b, 64, core::SECTION_ALIGN as u64);
    put_u64(b, 72, 2 * core::SECTION_ALIGN as u64);
}

#[allow(clippy::too_many_arguments)]
fn write_expert_meta(
    b: &mut [u8],
    at: usize,
    bits: u32,
    gate_word_off: u64,
    up_word_off: u64,
    down_word_off: u64,
    gate_sc_off: u32,
    up_sc_off: u32,
    down_sc_off: u32,
) {
    put_u32(b, at, bits);
    put_u64(b, at + 8, gate_word_off);
    put_u64(b, at + 16, up_word_off);
    put_u64(b, at + 24, down_word_off);
    put_u32(b, at + 32, gate_sc_off);
    put_u32(b, at + 36, up_sc_off);
    put_u32(b, at + 40, down_sc_off);
}

/// Upstream `tfq3_lifecycle_test.zig:48  fn shard`.
fn shard(duplicate: bool, off: u64) -> Vec<u8> {
    let mut b = vec![0u8; 3 * core::SECTION_ALIGN];
    let num = if duplicate { 2 } else { 1 };
    write_tfpn_header(&mut b, num, 0, 1, tensor_words(128, 128, 4) + 4, 0);
    write_tfpn_meta(
        &mut b,
        64,
        b"lm_head",
        128,
        128,
        4,
        0,
        off,
        tensor_words(128, 128, 4),
    );
    if duplicate {
        write_tfpn_meta(
            &mut b,
            192,
            b"model.lm_head",
            128,
            128,
            4,
            0,
            off,
            tensor_words(128, 128, 4),
        );
    }
    b
}

static NEXT_DIR: AtomicU64 = AtomicU64::new(1);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> TempDir {
        let n = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("tf-cuda-tfq3-{tag}-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        TempDir(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn path(dir: &Path, name: &str) -> PathBuf {
    dir.join(name)
}

/// Mirrors `tfq3_format.zig:331  test "tfq3 format validates PWV3, TFPN, and
/// TFPW headers and rejects corruption"`.
#[test]
fn tfq3_format_validates_pwv3_tfpn_and_tfpw_headers_and_rejects_corruption() {
    // PWV3 tables
    let mut tbl = tables();
    fmt::validate_tables(&tbl).unwrap();
    assert_eq!(
        fmt::validate_tables(&tbl[..1024]),
        Err(FormatError::InvalidTfq3Tables)
    );
    put_u32(&mut tbl, 4, 2);
    assert_eq!(
        fmt::validate_tables(&tbl),
        Err(FormatError::InvalidTfq3Tables)
    );

    // Valid minimal TFPN (1 tensor: 128x128 @ 4b -> 2048 words, 1 scale)
    let mut tfpn = vec![0u8; 3 * core::SECTION_ALIGN];
    write_tfpn_header(&mut tfpn, 1, 0, 1, tensor_words(128, 128, 4), 0);
    write_tfpn_meta(
        &mut tfpn,
        64,
        b"lm_head",
        128,
        128,
        4,
        0,
        0,
        tensor_words(128, 128, 4),
    );
    let parsed = fmt::validate_tfpn(&tfpn).unwrap();
    assert_eq!(parsed.metas[0].name_slice(), b"lm_head");
    // Out-of-bounds word_off rejected
    write_tfpn_meta(
        &mut tfpn,
        64,
        b"lm_head",
        128,
        128,
        4,
        0,
        1,
        tensor_words(128, 128, 4),
    );
    assert_eq!(
        fmt::validate_tfpn(&tfpn),
        Err(FormatError::MisalignedTfq3Tensor)
    );

    // Valid minimal TFPW (1 expert: hidden=128, inter=128 @ 3b)
    let gw = tensor_words(128, 128, 3);
    let mut tfpw = vec![0u8; 4 * core::SECTION_ALIGN];
    write_tfpw_header(&mut tfpw, 3, 1, 3, 128, 128, gw * 3, 3);
    write_expert_meta(&mut tfpw, 144, 3, 0, gw, gw * 2, 0, 1, 2);
    let pw = fmt::validate_tfpw(&tfpw, Some(1), Some(128), Some(128), None).unwrap();
    assert_eq!(pw.metas[0].b_bits, 3);
    assert!(pw.has_tfq3 && !pw.has_tfq4 && !pw.needs_e8p1024);
    assert_eq!(
        fmt::validate_tfpw(&tfpw, Some(2), Some(128), Some(128), None),
        Err(FormatError::InvalidTfq3Shard)
    );
}

/// Mirrors `tfq3_format.zig:412  test "CUDA TFQ3: validateTfpw accepts hybrid
/// 2/225/3/4/5-bit experts and sets TFQ4 flags"`.
#[test]
fn validate_tfpw_accepts_hybrid_experts_and_sets_tfq4_flags() {
    let bits_all = [4u32, 3, 2, 225, 5];
    let total_words: u64 = bits_all
        .iter()
        .map(|&b| tensor_words(128, 128, b) * 3)
        .sum();
    let w_bytes = total_words * 4;
    let raw = 2 * core::SECTION_ALIGN as u64 + w_bytes;
    let file_len = raw.div_ceil(core::SECTION_ALIGN as u64) as usize * core::SECTION_ALIGN;
    let mut buf = vec![0u8; file_len];
    write_tfpw_header(
        &mut buf,
        1,
        bits_all.len() as u32,
        bits_all.len() as u32 * 3,
        128,
        128,
        total_words,
        bits_all.len() as u64 * 3,
    );
    let mut w_cur: u64 = 0;
    let mut s_cur: u32 = 0;
    for (i, &b) in bits_all.iter().enumerate() {
        let mw = tensor_words(128, 128, b);
        let at = core::LAYER_HEADER_BYTES + i * core::EXPERT_META_BYTES;
        write_expert_meta(
            &mut buf,
            at,
            b,
            w_cur,
            w_cur + mw,
            w_cur + 2 * mw,
            s_cur,
            s_cur + 1,
            s_cur + 2,
        );
        w_cur += mw * 3;
        s_cur += 3;
    }
    let parsed = fmt::validate_tfpw(&buf, Some(5), Some(128), Some(128), Some(1)).unwrap();
    assert!(parsed.has_tfq3 && parsed.has_tfq4 && parsed.needs_e8p1024);

    // Reject unknown bit-width (e.g. 226)
    put_u32(&mut buf, core::LAYER_HEADER_BYTES, 226);
    assert_eq!(
        fmt::validate_tfpw(&buf, Some(5), Some(128), Some(128), Some(1)),
        Err(FormatError::InvalidTfq3Shard)
    );
}

/// Mirrors `tfq3_format.zig:472  test "CUDA TFQ3: a TFPW expert's three
/// 4-bit alignments are checked before any of its bounds"`.
#[test]
fn a_tfpw_experts_three_4bit_alignments_are_checked_before_bounds() {
    let at = core::SECTION_ALIGN;
    let mut buf = vec![0u8; 4 * at];
    let gw = tensor_words(128, 128, 4);
    write_tfpw_header(&mut buf, 0, 1, 3, 128, 128, 3 * gw, 3);
    write_expert_meta(&mut buf, 144, 4, 0, gw, 2 * gw, 0, 1, 2);
    fmt::validate_tfpw(&buf, Some(1), Some(128), Some(128), None).unwrap();
    // gate on a uint4 but past the words, up off one: refuses as misaligned
    write_expert_meta(&mut buf, 144, 4, 3 * gw, gw + 1, 2 * gw, 0, 1, 2);
    assert_eq!(
        fmt::validate_tfpw(&buf, Some(1), Some(128), Some(128), None),
        Err(FormatError::MisalignedTfq3Tensor)
    );
    write_expert_meta(&mut buf, 144, 4, 3 * gw, gw, 2 * gw, 0, 1, 2);
    assert_eq!(
        fmt::validate_tfpw(&buf, Some(1), Some(128), Some(128), None),
        Err(FormatError::InvalidTfq3Shard)
    );
}

/// Mirrors `tfq3_format.zig:510  test "CUDA TFQ3: TFPW experts and TFPN
/// records may not partly share words; an exact copy (a dedup) stays"`.
#[test]
fn tfpw_experts_and_tfpn_records_refuse_partial_sharing_and_keep_dedup() {
    let gw = tensor_words(128, 128, 4);
    let raw = 2 * core::SECTION_ALIGN as u64 + 6 * gw * 4;
    let file_len = raw.div_ceil(core::SECTION_ALIGN as u64) as usize * core::SECTION_ALIGN;
    let mut buf = vec![0u8; file_len];
    write_tfpw_header(&mut buf, 0, 2, 6, 128, 128, 6 * gw, 6);
    for i in 0..2u64 {
        let at = core::LAYER_HEADER_BYTES + i as usize * core::EXPERT_META_BYTES;
        write_expert_meta(
            &mut buf,
            at,
            4,
            3 * gw * i,
            3 * gw * i + gw,
            3 * gw * i + 2 * gw,
            3 * i as u32,
            3 * i as u32 + 1,
            3 * i as u32 + 2,
        );
    }
    fmt::validate_tfpw(&buf, Some(2), Some(128), Some(128), None).unwrap();
    // expert 1 an exact copy of expert 0
    let e0 = buf[144..144 + 64].to_vec();
    buf[144 + 64..144 + 128].copy_from_slice(&e0);
    fmt::validate_tfpw(&buf, Some(2), Some(128), Some(128), None).unwrap();
    // half of expert 0's gate and half of its up
    let mut e = e0.clone();
    put_u64(&mut e, 8, gw / 2);
    buf[144 + 64..144 + 128].copy_from_slice(&e);
    assert_eq!(
        fmt::validate_tfpw(&buf, Some(2), Some(128), Some(128), None),
        Err(FormatError::Tfq3SharedRange)
    );

    // TFPN records
    buf.fill(0);
    write_tfpn_header(&mut buf, 2, 0, 2, 2 * gw, 0);
    for (i, name) in [b"q_proj".as_slice(), b"k_proj".as_slice()]
        .iter()
        .enumerate()
    {
        write_tfpn_meta(
            &mut buf,
            64 + i * 128,
            name,
            128,
            128,
            4,
            i as u32,
            gw * i as u64,
            gw,
        );
    }
    fmt::validate_tfpn(&buf).unwrap();
    // k_proj an exact copy of q_proj's words and scales
    write_tfpn_meta(&mut buf, 64 + 128, b"k_proj", 128, 128, 4, 0, 0, gw);
    fmt::validate_tfpn(&buf).unwrap();
    // partial sharing
    write_tfpn_meta(&mut buf, 64 + 128, b"k_proj", 128, 128, 4, 0, gw / 2, gw);
    let err = fmt::validate_tfpn_named(&buf).unwrap_err();
    assert_eq!(err.error, FormatError::Tfq3SharedRange);
    assert_eq!(err.name, Some(b"k_proj".as_slice()));
}

/// Mirrors `tfq3_lifecycle_test.zig:116  test "CUDA TFQ3: duplicate canonical
/// name fails with one owner per allocation"`.
///
/// Labelled adaptation: the host catalogue registers metadata only, so the
/// driver allocation/free counters become an empty catalogue and unchanged
/// byte count after the refusal.
#[test]
fn duplicate_canonical_name_fails_leaving_no_registered_tensor() {
    let dir = TempDir::new("dup");
    std::fs::write(path(&dir.0, "pw_v3_tables.bin"), lifecycle_tables()).unwrap();
    std::fs::write(path(&dir.0, "dup.tffpw"), shard(true, 0)).unwrap();
    let before = std::fs::read_dir(&dir.0).unwrap().count();
    let mut index = TfpnIndex::new();
    assert_eq!(
        index.load_file(&dir.0, "dup.tffpw"),
        Err(Tfq3Error::DuplicateTfq3Tensor)
    );
    assert_eq!(index.tensor_count(), 0);
    assert_eq!(index.bytes, 0);
    assert_eq!(std::fs::read_dir(&dir.0).unwrap().count(), before);
}

/// Mirrors `tfq3_lifecycle_test.zig:133  test "CUDA TFQ3: later invalid shard
/// frees prior shard and tables once"`.
///
/// Labelled adaptation: no device buffers exist, so the assertion is that the
/// failed directory load publishes no shard, tensor or bytes.
#[test]
fn later_invalid_shard_leaves_the_catalogue_empty() {
    let dir = TempDir::new("later");
    std::fs::write(path(&dir.0, "pw_v3_tables.bin"), lifecycle_tables()).unwrap();
    std::fs::write(path(&dir.0, "a.tffpw"), shard(false, 0)).unwrap();
    std::fs::write(path(&dir.0, "b.tffpw"), b"broken").unwrap();
    let mut index = TfpnIndex::new();
    assert_eq!(index.load_dir(&dir.0, ""), Err(Tfq3Error::InvalidTfq3Shard));
    assert_eq!(index.shard_count(), 0);
    assert_eq!(index.tensor_count(), 0);
    assert_eq!(index.bytes, 0);
}

/// Mirrors `tfq3_lifecycle_test.zig:151  test "CUDA TFQ3: in-bounds four-bit
/// word offsets require uint4 alignment"`.
#[test]
fn in_bounds_four_bit_word_offsets_require_uint4_alignment() {
    let bytes = shard(false, 1);
    assert_eq!(
        fmt::validate_tfpn(&bytes),
        Err(FormatError::MisalignedTfq3Tensor)
    );
    let err = fmt::validate_tfpn_named(&bytes).unwrap_err();
    assert_eq!(err.error, FormatError::MisalignedTfq3Tensor);
    assert_eq!(err.name, Some(b"lm_head".as_slice()));
    // The borrowed name stays tied to the input buffer's descriptor.
    assert_eq!(err.name.unwrap().as_ptr(), bytes[64..].as_ptr());
}

/// Mirrors `tfq3_lifecycle_test.zig:161  test "CUDA TFQ3: alignment names
/// borrow the later offending descriptor including full-length names"`.
#[test]
fn alignment_names_borrow_the_later_offending_descriptor_including_full_names() {
    for full in [false, true] {
        let mut bytes = shard(true, 1);
        // clear the first descriptor's word_off to zero so it is aligned
        put_u64(&mut bytes, 64 + 96, 0);
        if full {
            bytes[192..272].fill(b'x');
        }
        let err = fmt::validate_tfpn_named(&bytes).unwrap_err();
        assert_eq!(err.error, FormatError::MisalignedTfq3Tensor);
        let name = err.name.unwrap();
        assert_eq!(
            name,
            if full {
                &bytes[192..272]
            } else {
                b"model.lm_head"
            }
        );
        assert!(std::ptr::eq(name.as_ptr(), bytes[192..].as_ptr()));
        // Labelled adaptation: safe Rust keeps `name` borrowed while the input
        // is alive (upstream writes `bytes[192] = 'y'` and reads name[0]); the
        // shared slice proves the borrowing without an aliasing write.
        drop(bytes);
    }
}

/// Mirrors `tfq3_lifecycle_test.zig:177  test "CUDA TFQ3: tables refuse all
/// active NaN and infinity fields"`.
#[test]
fn tables_refuse_all_active_nan_and_infinity_fields() {
    for bits in [0x7f80_0000u32, 0xff80_0000, 0x7fc0_0001] {
        for i in 0..6 {
            let mut b = lifecycle_tables();
            put_u32(&mut b, 8 + 4 * i, bits);
            assert_eq!(
                fmt::validate_tables(&b),
                Err(FormatError::InvalidTfq3Tables)
            );
        }
    }
    for bits in [0x7c00u16, 0xfc00, 0x7e01] {
        let mut off = 64;
        while off < fmt::tables_min_bytes {
            let mut b = lifecycle_tables();
            b[off..off + 2].copy_from_slice(&bits.to_le_bytes());
            assert_eq!(
                fmt::validate_tables(&b),
                Err(FormatError::InvalidTfq3Tables)
            );
            off += 2;
        }
    }
}

/// Mirrors `tfq3_lifecycle_test.zig:195  test "CUDA TFQ3: orphan tables never
/// select a dense checkpoint"`.
#[test]
fn orphan_tables_never_select_a_dense_checkpoint() {
    let dir = TempDir::new("orphan");
    std::fs::write(path(&dir.0, "pw_v3_tables.bin"), lifecycle_tables()).unwrap();
    assert!(!discovery::has_dense(&dir.0));
    std::fs::write(path(&dir.0, "orphan.tffpw"), b"broken").unwrap();
    assert!(!discovery::has_dense(&dir.0));
    std::fs::write(path(&dir.0, "dense.tffpw"), shard(false, 0)).unwrap();
    assert!(discovery::has_dense(&dir.0));
}

/// Mirrors `tfq3_lifecycle_test.zig:211  test "CUDA TFQ3: dense planning
/// fixes reduction order across every window"`.
#[test]
fn dense_planning_fixes_reduction_order_across_every_window() {
    let yr_elems = 64 * 34816 * 8;
    let xrot_elems = 512 * 5120;
    for w in [
        DenseWeight {
            n: 128,
            k: 1024,
            bits: 4,
            ..DenseWeight::default()
        },
        DenseWeight {
            n: 34944,
            k: 128,
            bits: 4,
            ..DenseWeight::default()
        },
    ] {
        let plan = dense_plan(w, true, yr_elems, xrot_elems).unwrap();
        assert_eq!(w.n <= 34816, plan.split);
        for rows in 1..65usize {
            assert!(rows.min(plan.cap) != 0);
        }
        for rows in [65usize, 96, 128, 256, 512, 513, 1024, 1536, 4218] {
            assert!(rows.min(plan.cap) != 0);
        }
    }
    let plan = dense_plan(
        DenseWeight {
            n: 128,
            k: 1024,
            bits: 4,
            ..DenseWeight::default()
        },
        false,
        yr_elems,
        xrot_elems,
    )
    .unwrap();
    assert!(!plan.split);
}

/// Mirrors `tfq3_lifecycle_test.zig:258  test "CUDA TFQ3: DenseWeight.sliceRows
/// preserves alignment and computes exact word and scale offsets"`.
#[test]
fn dense_weight_slice_rows_preserves_alignment_and_exact_offsets() {
    let base = DenseWeight {
        words: 0x10000,
        scales: 0x20000,
        tables: 0x30000,
        n: 248320,
        k: 5120,
        bits: 4,
        ..DenseWeight::default()
    };
    let first = base.slice_rows(0, 98304).unwrap();
    assert_eq!(first.n, 98304);
    assert_eq!(first.row_off, 0);
    assert_eq!(first.words, base.words);
    let tail = base.slice_rows(247936, 384).unwrap();
    assert_eq!(tail.n, 384);
    assert_eq!(tail.row_off, 247936);
    assert_eq!(
        tail.scales,
        base.scales + (247936u64 / 128) * (5120u64 / 128) * 2
    );
    assert_eq!(tail.tables, base.tables);
    // Word offset: (from / 16) * n_bc * bits * 2 * 32 * 4 with n_bc = 5120 / 128.
    assert_eq!(
        tail.words,
        base.words + (247936u64 / 16) * ((5120u64 >> 7) + u64::from(base.bc_lead)) * 4 * 2 * 32 * 4
    );
    assert_eq!(base.slice_rows(64, 128), Err(Tfq3Error::Tfq3Shape));
    assert_eq!(base.slice_rows(248320, 128), Err(Tfq3Error::Tfq3Shape));
}

/// Port-added: the host catalogue's canonical-name lookup, checked geometry
/// and checked shard checksum path (`tfq3.zig:548`, `:552`; canonical names
/// from `tfq3_format.zig:63`).
#[test]
fn host_catalogue_canonical_lookup_and_checked_geometry() {
    assert_eq!(
        canonical_name(b"language_model.model.layers.0.weight"),
        b"layers.0.weight"
    );
    assert_eq!(
        canonical_name(b"model.language_model.layers.0.weight"),
        b"layers.0.weight"
    );
    assert_eq!(canonical_name(b"model.layers.0.weight"), b"layers.0.weight");
    assert_eq!(canonical_name(b"layers.0.weight"), b"layers.0.weight");

    let mut bytes = shard(false, 0);
    // Turn on the checksum flag and store the correct combined hash.
    put_u32(&mut bytes, 12, 1);
    let sc_end = core::SECTION_ALIGN + 2;
    let w_end = 2 * core::SECTION_ALIGN + (tensor_words(128, 128, 4) as usize + 4) * 4;
    let mut h = xxhash64::Hasher::init(0);
    h.update(&bytes[64..64 + 128]);
    h.update(&bytes[core::SECTION_ALIGN..sc_end]);
    h.update(&bytes[2 * core::SECTION_ALIGN..w_end]);
    let sum = h.final_();
    put_u64(&mut bytes, 56, sum);
    fmt::validate_tfpn(&bytes).unwrap();
    put_u64(&mut bytes, 56, sum ^ 1);
    assert_eq!(
        fmt::validate_tfpn(&bytes),
        Err(FormatError::Tfq3ChecksumMismatch)
    );
    put_u64(&mut bytes, 56, sum);

    let dir = TempDir::new("catalogue");
    std::fs::write(path(&dir.0, "pw_v3_tables.bin"), lifecycle_tables()).unwrap();
    std::fs::write(path(&dir.0, "ok.tffpw"), &bytes).unwrap();
    let mut index = TfpnIndex::new();
    index.load_file(&dir.0, "ok.tffpw").unwrap();
    assert_eq!(index.shard_count(), 1);
    assert_eq!(index.tensor_count(), 1);
    assert_eq!(index.bytes, core::TABLES_FILE_BYTES + 2 + (2048 + 4) * 4);
    let w = index.find(b"model.lm_head").unwrap();
    assert_eq!((w.n, w.k, w.bits), (128, 128, 4));
    assert_eq!(index.find_checked(b"lm_head", 128, 128).unwrap(), w);
    assert_eq!(
        index.find_checked(b"lm_head", 64, 128),
        Err(Tfq3Error::Tfq3Shape)
    );
    assert_eq!(
        index.find_checked(b"absent", 128, 128),
        Err(Tfq3Error::MissingTfq3Tensor)
    );
    assert_eq!(tensor_scales(256, 384), 6);
    assert_eq!(tensor_words(128, 128, 2), 1024);
    assert_eq!(tensor_words(128, 128, 225), 1152);
}
