//! FlashNext TFQ3 shard/table validation against upstream's valid control
//! and named refusal cases.

use tensorfold_core::tfq3_format::{ExpertMeta, LayerHeader};
use tensorfold_flashnext::{tfq3_check as check, tfq3_files as files};

const AT_META: usize = 16_384;
const AT_SCALES: usize = 49_152;
const AT_WEIGHTS: usize = 65_536;
const PROJ_WORDS: usize = 640 * 2560 * 5 / 32;
const FILE_LEN: usize = AT_WEIGHTS + 6 * PROJ_WORDS * 4;

fn w32(bytes: &mut [u8], off: usize, value: u32) {
    bytes[off..off + 4].copy_from_slice(&value.to_le_bytes());
}
fn w64(bytes: &mut [u8], off: usize, value: u64) {
    bytes[off..off + 8].copy_from_slice(&value.to_le_bytes());
}

fn header(layer: u32) -> LayerHeader {
    LayerHeader {
        magic: check::LAYER_MAGIC,
        version: check::VERSION,
        layer_idx: layer,
        num_experts: check::NUM_EXPERTS,
        num_tensors: 3 * check::NUM_EXPERTS,
        hidden_size: check::HIDDEN_SIZE,
        moe_inter: check::MOE_INTER,
        reserved0: 0,
        raw_fp8_bytes: 0,
        stream_words: (6 * PROJ_WORDS) as u64,
        scale_halfs: 300,
        off_meta: AT_META as u64,
        off_scales: AT_SCALES as u64,
        off_weights: AT_WEIGHTS as u64,
        reserved1: [0; 4],
        meta_tag: [0; 32],
    }
}

fn expert(bits: u32) -> ExpertMeta {
    ExpertMeta {
        b_bits: bits,
        heat_rank: 0,
        gate_word_off: 0,
        up_word_off: PROJ_WORDS as u64,
        down_word_off: (2 * PROJ_WORDS) as u64,
        gate_sc_off: 0,
        up_sc_off: 100,
        down_sc_off: 200,
        gate_snr_db: 0.0,
        up_snr_db: 0.0,
        down_snr_db: 0.0,
        reserved: [0; 2],
    }
}

fn write_header(bytes: &mut [u8], h: &LayerHeader) {
    w32(bytes, 0, h.magic);
    w32(bytes, 4, h.version);
    w32(bytes, 8, h.layer_idx);
    w32(bytes, 12, h.num_experts);
    w32(bytes, 16, h.num_tensors);
    w32(bytes, 20, h.hidden_size);
    w32(bytes, 24, h.moe_inter);
    w32(bytes, 28, h.reserved0);
    w64(bytes, 32, h.raw_fp8_bytes);
    w64(bytes, 40, h.stream_words);
    w64(bytes, 48, h.scale_halfs);
    w64(bytes, 56, h.off_meta);
    w64(bytes, 64, h.off_scales);
    w64(bytes, 72, h.off_weights);
    for (i, value) in h.reserved1.iter().enumerate() {
        w64(bytes, 80 + i * 8, *value);
    }
    bytes[112..144].copy_from_slice(&h.meta_tag);
}

fn write_expert(bytes: &mut [u8], e: &ExpertMeta) {
    w32(bytes, 0, e.b_bits);
    w32(bytes, 4, e.heat_rank);
    w64(bytes, 8, e.gate_word_off);
    w64(bytes, 16, e.up_word_off);
    w64(bytes, 24, e.down_word_off);
    w32(bytes, 32, e.gate_sc_off);
    w32(bytes, 36, e.up_sc_off);
    w32(bytes, 40, e.down_sc_off);
    w32(bytes, 44, e.gate_snr_db.to_bits());
    w32(bytes, 48, e.up_snr_db.to_bits());
    w32(bytes, 52, e.down_snr_db.to_bits());
    w32(bytes, 56, e.reserved[0]);
    w32(bytes, 60, e.reserved[1]);
}

fn shard_with_len(h: LayerHeader, e: ExpertMeta, len: usize) -> Vec<u8> {
    let mut bytes = vec![0u8; len];
    write_header(&mut bytes, &h);
    let off = usize::try_from(h.off_meta).unwrap_or(0).min(len);
    for i in 0..check::NUM_EXPERTS as usize {
        let mut record = e;
        if i == 7 && e.b_bits == 4 {
            record = ExpertMeta {
                b_bits: 5,
                gate_word_off: (3 * PROJ_WORDS) as u64,
                up_word_off: (4 * PROJ_WORDS) as u64,
                down_word_off: (5 * PROJ_WORDS) as u64,
                ..e
            };
        }
        let at = off + i * 64;
        if at + 64 <= len {
            write_expert(&mut bytes[at..at + 64], &record);
        }
    }
    bytes
}

fn shard(h: LayerHeader, e: ExpertMeta) -> Vec<u8> {
    shard_with_len(h, e, FILE_LEN)
}

#[test]
fn valid_shards_and_named_refusals_pin() {
    let ok = check::layer(&shard(header(3), expert(4)), Some(3)).unwrap();
    assert!(ok.has_5b);
    assert_eq!(AT_WEIGHTS, ok.weights.off);
    assert!(
        !check::layer(&shard(header(3), expert(3)), Some(3))
            .unwrap()
            .has_5b
    );
    check::layer(&shard(header(47), expert(4)), None).unwrap();
    let mut odd = header(3);
    odd.off_meta = 145;
    check::layer(&shard(odd, expert(4)), Some(3)).unwrap();
    assert_eq!(
        check::layer(&shard(header(1), expert(4)), Some(0)).unwrap_err(),
        check::Error::Tfq3Layer
    );

    let mut cases = Vec::new();
    let mut add = |error, h: LayerHeader, e: ExpertMeta| cases.push((error, h, e));
    add(
        check::Error::UnsupportedQuantization,
        LayerHeader {
            magic: 0xDEADBEEF,
            ..header(3)
        },
        expert(4),
    );
    add(
        check::Error::Tfq3Geometry,
        LayerHeader {
            num_tensors: 1,
            ..header(3)
        },
        expert(4),
    );
    add(
        check::Error::Tfq3Geometry,
        LayerHeader {
            num_experts: 256,
            ..header(3)
        },
        expert(4),
    );
    add(
        check::Error::Tfq3Geometry,
        LayerHeader {
            hidden_size: 4096,
            ..header(3)
        },
        expert(4),
    );
    add(
        check::Error::Tfq3Overflow,
        LayerHeader {
            off_meta: u64::MAX - 16_383,
            ..header(3)
        },
        expert(4),
    );
    add(
        check::Error::Tfq3Overflow,
        LayerHeader {
            scale_halfs: 1 << 63,
            ..header(3)
        },
        expert(4),
    );
    add(
        check::Error::Tfq3Overflow,
        LayerHeader {
            stream_words: 1 << 62,
            ..header(3)
        },
        expert(4),
    );
    add(
        check::Error::Tfq3Overlap,
        LayerHeader {
            off_weights: AT_SCALES as u64,
            ..header(3)
        },
        expert(4),
    );
    add(
        check::Error::Tfq3Overlap,
        LayerHeader {
            off_meta: 100,
            ..header(3)
        },
        expert(4),
    );
    add(
        check::Error::Tfq3Truncated,
        LayerHeader {
            stream_words: (6 * PROJ_WORDS + 1) as u64,
            ..header(3)
        },
        expert(4),
    );
    add(check::Error::Tfq3Bits, header(3), expert(6));
    add(
        check::Error::Tfq3Truncated,
        header(3),
        ExpertMeta {
            down_word_off: (6 * PROJ_WORDS - 640 * 2560 * 4 / 32 + 4) as u64,
            ..expert(4)
        },
    );
    add(
        check::Error::Tfq3Truncated,
        header(3),
        ExpertMeta {
            down_sc_off: 201,
            ..expert(4)
        },
    );
    for (want, h, e) in cases {
        assert_eq!(want, check::layer(&shard(h, e), Some(3)).unwrap_err());
    }
}

#[test]
fn tiny_shard_cannot_back_expert_matrices() {
    let mut h = header(0);
    h.scale_halfs = 1;
    h.stream_words = 1;
    let zero = ExpertMeta {
        b_bits: 0,
        heat_rank: 0,
        gate_word_off: 0,
        up_word_off: 0,
        down_word_off: 0,
        gate_sc_off: 0,
        up_sc_off: 0,
        down_sc_off: 0,
        gate_snr_db: 0.0,
        up_snr_db: 0.0,
        down_snr_db: 0.0,
        reserved: [0; 2],
    };
    assert_eq!(
        check::Error::Tfq3Bits,
        check::layer(&shard_with_len(h, zero, 65_540), Some(0)).unwrap_err()
    );
    assert_eq!(
        check::Error::Tfq3Truncated,
        check::layer(&shard_with_len(h, expert(4), 65_540), Some(0)).unwrap_err()
    );
}

#[test]
fn table_version_markers_lengths_and_finite_values_pin() {
    let mut table = vec![0u8; 16_384];
    w32(&mut table, 0, check::V3_TABLE_MAGIC);
    w32(&mut table, 4, check::VERSION);
    check::tables(&table, table.len()).unwrap();
    check::tables(&table[..check::TABLE_BYTES], check::TABLE_BYTES).unwrap();
    assert_eq!(
        check::Error::Tfq3Table,
        check::tables(&table[..check::TABLE_BYTES - 2], check::TABLE_BYTES - 2).unwrap_err()
    );

    let mut bad = table.clone();
    bad[8..12].copy_from_slice(&f32::NAN.to_bits().to_le_bytes());
    assert_eq!(
        check::Error::Tfq3Table,
        check::tables(&bad, bad.len()).unwrap_err()
    );
    let mut bad = table.clone();
    bad[9280..9282].copy_from_slice(&0x7c00u16.to_le_bytes());
    assert_eq!(
        check::Error::Tfq3Table,
        check::tables(&bad, bad.len()).unwrap_err()
    );
    let mut bad = table.clone();
    bad[32..36].copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(
        check::Error::InvalidTfq3RowSigns,
        check::tables(&bad, bad.len()).unwrap_err()
    );
    w32(&mut table, 4, 2);
    assert_eq!(
        check::Error::UnsupportedQuantization,
        check::tables(&table, table.len()).unwrap_err()
    );
}

#[test]
fn alignment_projection_order_and_shared_ranges_pin() {
    for p in 0..3 {
        let mut e = expert(4);
        match p {
            0 => e.gate_word_off = 1,
            1 => e.up_word_off += 1,
            _ => e.down_word_off += 2,
        }
        assert_eq!(
            check::Error::Tfq3Misaligned,
            check::layer(&shard(header(3), e), Some(3)).unwrap_err()
        );
    }
    let mut aligned = expert(4);
    aligned.gate_word_off = 4;
    check::layer(&shard(header(3), aligned), Some(3)).unwrap();
    for bits in [3, 5] {
        let mut odd = expert(bits);
        odd.gate_word_off = 1;
        odd.up_word_off += 1;
        odd.down_word_off = (3 * PROJ_WORDS - 640 * 2560 * bits as usize / 32 + 1) as u64;
        check::layer(&shard(header(3), odd), Some(3)).unwrap();
    }
    let mut ordered = expert(4);
    ordered.gate_word_off = (6 * PROJ_WORDS) as u64;
    ordered.up_word_off += 1;
    assert_eq!(
        check::Error::Tfq3Truncated,
        check::layer(&shard(header(3), ordered), Some(3)).unwrap_err()
    );

    let mut bytes = shard(header(3), expert(4));
    check::layer(&bytes, Some(3)).unwrap(); // exact copies may deduplicate
    let partial = ExpertMeta {
        gate_word_off: (PROJ_WORDS / 2) as u64,
        ..expert(4)
    };
    write_expert(&mut bytes[AT_META + 3 * 64..AT_META + 4 * 64], &partial);
    assert_eq!(
        check::Error::Tfq3SharedRange,
        check::layer(&bytes, Some(3)).unwrap_err()
    );
}

fn write_inventory_checkpoint(dir: &std::path::Path) {
    let name = "model.embed_tokens.weight";
    let header = format!("{{\"{name}\":{{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[0,2]}}}}");
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend_from_slice(&0x3F80u16.to_le_bytes());
    std::fs::write(dir.join("model.safetensors"), bytes).unwrap();
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        format!("{{\"weight_map\":{{\"{name}\":\"model.safetensors\"}}}}"),
    ).unwrap();
    std::fs::write(dir.join("config.json"), r#"{
      "model_type":"qwen4_exp","hidden_size":32,"num_attention_heads":2,"head_dim":8,
      "vocab_size":128,"num_hidden_layers":2,"rms_norm_eps":1e-6,"num_key_value_heads":1,
      "linear_num_key_heads":1,"linear_key_head_dim":8,"linear_num_value_heads":1,
      "linear_value_head_dim":32,"linear_conv_kernel_dim":4,"num_experts":4,
      "num_experts_per_tok":1,"moe_intermediate_size":16,"shared_expert_intermediate_size":16,
      "hc_count":1,"hc_lowrank":32,"ngram_size":3,"heads_per_ngram":1,
      "split_ngram_parts":16,"ple_embed_dim":8,"ple_layer_ids":[2],
      "layer_types":["linear_attention","full_attention"],
      "quantization":{"bits":6,"group_size":32,"quant_method":"mlx"}
    }"#).unwrap();
}

fn write_table(dir: &std::path::Path) {
    let mut table = vec![0u8; check::TABLE_BYTES];
    w32(&mut table, 0, check::V3_TABLE_MAGIC);
    w32(&mut table, 4, check::VERSION);
    std::fs::write(dir.join("pw_v3_tables.bin"), table).unwrap();
}

#[test]
fn sidecar_scan_admits_only_checked_records_and_counts_them_once() {
    let dir = std::env::temp_dir().join(format!("flash-tfq3-files-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("pw_v3_tables.bin"), b"not a table").unwrap();
    assert!(!files::has_records(&dir, 48));
    assert!(!files::scan(&dir, 48).unwrap().any);

    std::fs::write(dir.join("layer_00.tffpw"), shard(header(0), expert(4))).unwrap();
    assert!(files::has_records(&dir, 48));
    assert!(matches!(
        files::scan(&dir, 48),
        Err(files::Error::Check {
            source: check::Error::Tfq3Table,
            ..
        })
    ));
    write_table(&dir);
    std::fs::write(dir.join("mtp_00.tffpw"), shard(header(48), expert(4))).unwrap();
    let presence = files::scan(&dir, 48).unwrap();
    assert!(presence.any && presence.layers[0] && !presence.layers[1] && presence.mtp);
    assert_eq!((2 * FILE_LEN) as u64, presence.routed_bytes);
    assert_eq!(
        (2 * FILE_LEN + check::TABLE_BYTES) as u64,
        presence.total_bytes
    );
    write_inventory_checkpoint(&dir);
    let inventory = tensorfold_flashnext::load_weights::read(&dir).unwrap();
    assert_eq!(2 + (2 * FILE_LEN) as u64, inventory.raw);

    std::fs::write(dir.join("layer_01.tffpw"), b"0123456789abcdef").unwrap();
    assert!(matches!(
        files::scan(&dir, 48),
        Err(files::Error::Check {
            source: check::Error::Tfq3Truncated,
            ..
        })
    ));
    std::fs::write(dir.join("layer_01.tffpw"), shard(header(0), expert(4))).unwrap();
    assert!(matches!(
        files::scan(&dir, 48),
        Err(files::Error::Check {
            source: check::Error::Tfq3Layer,
            ..
        })
    ));
    // A layer past the model's configured count is not scanned.
    assert!(files::scan(&dir, 1).unwrap().layers[0]);
    let _ = std::fs::remove_dir_all(&dir);
}
