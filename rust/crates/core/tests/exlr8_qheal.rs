//! Base-first overlay controls deliberately distinguish valid qheal from a
//! checksum over already-healed values.
//!
//! Port of `zig/src/core/exlr8_qheal_test.zig` (159 lines). The Zig umbrella
//! `exlr8_manifest.zig` re-exports `Overlay` and `File`; here they are their
//! own modules.

use std::path::PathBuf;

use serde_json::json;

use tensorfold_core::exlr8_codec::{self as codec, Codebook};
use tensorfold_core::exlr8_dense::Matrix;
use tensorfold_core::exlr8_fixture::{self as f, Item};
use tensorfold_core::exlr8_job::NONE;
use tensorfold_core::exlr8_metadata::Store;
use tensorfold_core::exlr8_pack::{Linear, Pack};
use tensorfold_core::exlr8_profile_file::{self as profile_file, File};
use tensorfold_core::exlr8_profiles::Proj;
use tensorfold_core::exlr8_qheal::{self as qheal, Overlay};
use tensorfold_core::tfq4_format::half_to_f32;
use tensorfold_core::xxhash64;

/// A fresh fixture directory under the system temp dir.
fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("tf-exlr8-qheal-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// The little-endian bytes of fp16 bit patterns.
fn half_bytes(values: &[u16]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// The little-endian bytes of u64 words.
fn word_bytes(values: &[u64]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// The little-endian bytes of f32 values.
fn value_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// The fp16 bits of a value this walk uses, exactly representable: the small
/// integers and halves. Rust's f16 is unstable, so the port keeps u16 bits.
fn f16_bits(v: f32) -> u16 {
    match v {
        -3.0 => 0xC200,
        -2.0 => 0xC000,
        -1.0 => 0xBC00,
        -0.5 => 0xB800,
        0.0 => 0x0000,
        1.0 => 0x3C00,
        2.0 => 0x4000,
        3.0 => 0x4200,
        _ => panic!("not a value of this walk: {v}"),
    }
}

/// Upstream: `exlr8_qheal_test.zig:8  test "EXLR8 qheal: base checksum
/// precedes substitution and a wrong overlay order is detected"`.
#[test]
fn base_checksum_precedes_substitution_and_a_wrong_overlay_order_is_detected() {
    let rec = f::record([3, 1, 32, 0, 0, 0, 0, 0]);
    let q = [0x38u8; 32];
    let exponent = [128u8];
    let healed = [127u8];
    let mut h = xxhash64::Hasher::init(0);
    h.update(&q);
    h.update(&exponent);
    let sum = word_bytes(&[h.final_()]);
    let base = f::view(
        &json!({"format": "exlr8-v4"}),
        &[
            Item {
                name: "m.record",
                dtype: "I64",
                shape: &[8],
                bytes: &rec,
            },
            Item {
                name: "m.fp8",
                dtype: "U8",
                shape: &[1, 32],
                bytes: &q,
            },
            Item {
                name: "m.e8m0",
                dtype: "U8",
                shape: &[1, 1],
                bytes: &exponent,
            },
            Item {
                name: "m.checksum",
                dtype: "U64",
                shape: &[1],
                bytes: &sum,
            },
        ],
    )
    .unwrap();
    let payload = f::view(
        &json!({"format": "exlr8-v4-manifest"}),
        &[Item {
            name: "vocab.m.e8m0",
            dtype: "U8",
            shape: &[1, 1],
            bytes: &healed,
        }],
    )
    .unwrap();
    let overlay = Overlay::init(payload).unwrap();
    let m = Matrix::from_view(&base, "m").unwrap();
    let mut values = [0f32; 32];
    let updated = overlay.matrix(&base, "vocab", &m).unwrap();
    updated.rows(0, 1, &mut values).unwrap();
    for v in values {
        assert_eq!(v, 1.0);
    }
    assert_eq!(m.data[1].as_ref().unwrap().data[0], 128);
    let mut h = xxhash64::Hasher::init(0);
    h.update(&q);
    h.update(&healed);
    let planted = word_bytes(&[h.final_()]);
    // Plant the hash of healed bytes into the base: a decoder that
    // substitutes before hashing would accept it.
    let base_planted = f::view(
        &json!({"format": "exlr8-v4"}),
        &[
            Item {
                name: "m.record",
                dtype: "I64",
                shape: &[8],
                bytes: &rec,
            },
            Item {
                name: "m.fp8",
                dtype: "U8",
                shape: &[1, 32],
                bytes: &q,
            },
            Item {
                name: "m.e8m0",
                dtype: "U8",
                shape: &[1, 1],
                bytes: &exponent,
            },
            Item {
                name: "m.checksum",
                dtype: "U64",
                shape: &[1],
                bytes: &planted,
            },
        ],
    )
    .unwrap();
    let m_planted = Matrix::from_view(&base_planted, "m").unwrap();
    let Err(err) = overlay.matrix(&base_planted, "vocab", &m_planted) else {
        panic!("the planted checksum is refused");
    };
    assert_eq!(err, qheal::Error::Exlr8ChecksumMismatch);
}

/// Upstream: `exlr8_qheal_test.zig:47  test "EXLR8 qheal: protected codes,
/// absent targets, shapes and nonfinite values refuse"`.
#[test]
fn protected_codes_absent_targets_shapes_and_nonfinite_values_refuse() {
    let one = value_bytes(&[1.0]);
    let inf = value_bytes(&[f32::INFINITY]);
    let base = f::view(
        &json!({"format": "exlr8-v4"}),
        &[Item {
            name: "norm.weight",
            dtype: "F32",
            shape: &[1],
            bytes: &one,
        }],
    )
    .unwrap();
    let payload = f::view(
        &json!({"format": "exlr8-v4-manifest"}),
        &[Item {
            name: "dense.L007.norm.weight",
            dtype: "F32",
            shape: &[1],
            bytes: &inf,
        }],
    )
    .unwrap();
    let overlay = Overlay::init(payload).unwrap();
    assert_eq!(
        overlay.validate(&base, "dense.L007"),
        Err(qheal::Error::NonfiniteExlr8Overlay)
    );
    let Err(err) = overlay.replace(&base, "dense.L007", "absent") else {
        panic!("an absent target is refused");
    };
    assert_eq!(err, qheal::Error::Exlr8OverlayTargetMissing);
    for name in [
        "vocab.m.trellis.pmcgx",
        "vocab.m.record",
        "experts.L007.signs.in",
        "experts.L007.k2.err_gate",
    ] {
        let bad = f::view(
            &json!({"format": "exlr8-v4-manifest"}),
            &[Item {
                name,
                dtype: "U8",
                shape: &[1],
                bytes: &[0],
            }],
        )
        .unwrap();
        let Err(err) = Overlay::init(bad) else {
            panic!("{name} is ineligible");
        };
        assert_eq!(err, qheal::Error::IneligibleExlr8Overlay, "name {name}");
    }
}

/// Upstream: `exlr8_qheal_test.zig:72  test "EXLR8 manifests: owned scalar
/// profile and duplicate JSON/safetensors identity refusal"`.
#[test]
fn owned_scalar_profile_and_duplicate_json_safetensors_identity_refusal() {
    let dir = temp_dir("owned");
    std::fs::create_dir_all(dir.join("manifests")).unwrap();
    let text = "{\"format\":\"exlr8-v2-manifest\",\"name\":\"k4\",\"layers\":{\"0\":{\"gate\":4,\"up\":4,\"down\":4}}}";
    std::fs::write(dir.join("manifests/exlr8-manifest-k4.json"), text).unwrap();
    let profile = File::open(&dir, "k4").unwrap();
    assert_eq!(
        profile
            .document
            .selected(0, Some(255), Proj::Gate, 3)
            .unwrap(),
        Store::Trellis(8)
    );
    std::fs::write(dir.join("manifests/exlr8-manifest-k4.safetensors"), "").unwrap();
    let Err(err) = File::open(&dir, "k4") else {
        panic!("both files are ambiguous");
    };
    assert_eq!(err, profile_file::Error::AmbiguousExlr8Manifest);
    let Err(err) = File::open(&dir, "../k4") else {
        panic!("a traversal name is refused");
    };
    assert_eq!(err, profile_file::Error::BadExlr8ProfileName);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Upstream: `exlr8_qheal_test.zig:91  test "EXLR8 qheal: a healed suh that
/// breaks a shared rotation packs in the own-rotation form, exactly"`.
#[test]
fn a_healed_suh_that_breaks_a_shared_rotation_packs_in_the_own_rotation_form_exactly() {
    let rec = f::record([1, 128, 128, 2, 1, 128, 1, 0]);
    let tiles: Vec<u8> = (0..4096usize)
        .map(|i| ((i.wrapping_mul(2654435761)) >> 7) as u8)
        .collect();
    let suh = [0x3C00u16; 128];
    let svh: [u16; 128] = std::array::from_fn(|i| f16_bits((i % 7) as f32 - 3.0));
    let mut h = xxhash64::Hasher::init(0);
    h.update(&tiles);
    h.update(&half_bytes(&svh));
    h.update(&half_bytes(&suh));
    let sum = word_bytes(&[h.final_()]);
    let base = f::view(
        &json!({"format": "exlr8-v2"}),
        &[
            Item {
                name: "m.record",
                dtype: "I64",
                shape: &[8],
                bytes: &rec,
            },
            Item {
                name: "m.trellis",
                dtype: "U8",
                shape: &[1, 4096],
                bytes: &tiles,
            },
            Item {
                name: "m.suh",
                dtype: "F16",
                shape: &[128],
                bytes: &half_bytes(&suh),
            },
            Item {
                name: "m.svh",
                dtype: "F16",
                shape: &[128],
                bytes: &half_bytes(&svh),
            },
            Item {
                name: "m.checksum",
                dtype: "U64",
                shape: &[1],
                bytes: &sum,
            },
        ],
    )
    .unwrap();
    let mut healed_suh = suh;
    healed_suh[0] = f16_bits(2.0);
    healed_suh[5] = f16_bits(-0.5);
    let payload = f::view(
        &json!({"format": "exlr8-v4-manifest"}),
        &[Item {
            name: "vocab.m.suh",
            dtype: "F16",
            shape: &[128],
            bytes: &half_bytes(&healed_suh),
        }],
    )
    .unwrap();
    let m = Matrix::from_view(&base, "m").unwrap();
    assert!(m.verify().unwrap());
    let healed = Overlay::init(payload)
        .unwrap()
        .matrix(&base, "vocab", &m)
        .unwrap();
    let mut book = Codebook { codes: [0; 65536] };
    book.init();
    // Control first: the unhealed, block-constant matrix keeps the shared form.
    for (matrix, shared) in [(&m, true), (&healed, false)] {
        let mut p = Pack::init();
        let Linear::Trellis(t) = p.linear(matrix, [0, 128], [0, 128]).unwrap() else {
            panic!("a trellis matrix");
        };
        assert_eq!(t.sign != NONE, shared);
        assert_eq!(t.scale != NONE, !shared);
        // The input vector the pack hands the kernels: signs times block
        // magnitudes, or suh itself.
        let job = &p.jobs[t.jobs.lo as usize];
        let mut packed_suh = [0f32; 128];
        for (c, v) in packed_suh.iter_mut().enumerate() {
            *v = if shared {
                f32::from(p.signs[t.sign as usize + c])
                    * half_to_f32(p.halves[job.in_scale as usize + c / 128])
            } else {
                half_to_f32(p.halves[t.scale as usize + c])
            };
        }
        let mut want_suh = [0f32; 128];
        matrix.suh(&mut want_suh);
        let mut sv = [0f32; 128];
        for (v, x) in sv
            .iter_mut()
            .zip(&p.halves[job.out_scale as usize..][..128])
        {
            *v = half_to_f32(*x);
        }
        let mut want_sv = [0f32; 128];
        matrix.svh(&mut want_sv);
        let mut codes = vec![0u8; 128 * 128];
        matrix.trellis_codes(&book, &mut codes).unwrap();
        let packed_matrix: Matrix<'_> = Matrix {
            data: [
                Some(tensorfold_safetensors::Tensor {
                    dtype: matrix.data[0].as_ref().unwrap().dtype,
                    shape: matrix.data[0].as_ref().unwrap().shape,
                    data: &p.bytes[p.bases[job.base as usize] as usize..][..4096],
                }),
                matrix.data[1].clone(),
                matrix.data[2].clone(),
            ],
            ..matrix.clone()
        };
        let mut packed_codes = vec![0u8; 128 * 128];
        packed_matrix
            .trellis_codes(&book, &mut packed_codes)
            .unwrap();
        let mut want = vec![0f32; 128 * 128];
        let mut got = vec![0f32; 128 * 128];
        codec::reconstruct_f32(&codes, 128, 128, &want_suh, &want_sv, &mut want).unwrap();
        codec::reconstruct_f32(&packed_codes, 128, 128, &packed_suh, &sv, &mut got).unwrap();
        for (w, g) in want.iter().zip(&got) {
            assert_eq!(w.to_bits(), g.to_bits());
        }
    }
}
