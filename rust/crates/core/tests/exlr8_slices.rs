//! Packed TP slices exercise actual offsets, cyclic ownership and immutable
//! unit checksums.
//!
//! Port of `zig/src/core/exlr8_slices_test.zig` (121 lines). Upstream writes
//! into the fixture arena through `@constCast`; the port rebuilds the view
//! with the one byte patched instead (`patched`), since the fixture memory is
//! shared immutably.

use serde_json::{Value, json};
use tensorfold_safetensors::Tensor;

use tensorfold_core::exlr8_experts::Proj;
use tensorfold_core::exlr8_fixture::{self as f, Item};
use tensorfold_core::exlr8_layer::Unit;
use tensorfold_core::exlr8_metadata::{Store, View};
use tensorfold_core::exlr8_qheal::Overlay;
use tensorfold_core::exlr8_slices::{self as slices, Error, Slice};
use tensorfold_core::xxhash64;

/// The little-endian bytes of fp16 bit patterns.
fn half_bytes(values: &[u16]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// The little-endian bytes of u64 words.
fn u64_bytes(values: &[u64]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// The little-endian bytes of i64 words.
fn i64_bytes(values: &[i64]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// The little-endian bytes of i16 words.
fn i16_bytes(values: &[i16]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// The fp16 bits of a value this walk uses, exactly representable. Rust's f16
/// is unstable, so the port keeps u16 bits with a documented exact table.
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

/// A copy of `view`'s image with `patch` written at `at` -- the port's safe
/// stand-in for upstream's `@constCast` writes into the fixture arena.
fn patched(view: &View<'_>, at: usize, patch: &[u8]) -> View<'static> {
    let mut memory = view.memory.to_vec();
    memory[at..at + patch.len()].copy_from_slice(patch);
    let memory: &'static [u8] = Box::leak(memory.into_boxed_slice());
    View::parse(memory).unwrap()
}

/// A tensor's byte offset in its view's image.
fn offset_of(view: &View<'_>, tensor: &Tensor<'_>) -> usize {
    tensor.data.as_ptr() as usize - view.memory.as_ptr() as usize
}

/// Upstream: `exlr8_slices_test.zig:8  test "EXLR8 TP slices: routed trellis
/// and both native stores, bundled identity and corruption controls"`.
#[test]
fn routed_trellis_and_both_native_stores_bundled_identity_and_corruption_controls() {
    for store in [Store::Trellis(8), Store::Mxfp4, Store::Fp8b32] {
        let trellis = store == Store::Trellis(8);
        let bytes: Vec<u8> = (0..store.unit_bytes(128).unwrap())
            .map(|i| (37 * i + 11) as u8)
            .collect();
        let weight_shape = [bytes.len()];
        let weight_name = if trellis {
            "trellis.gate.mul1"
        } else if store == Store::Mxfp4 {
            "mxfp4.gate"
        } else {
            "fp8b32.gate"
        };
        let weights = f::view(
            &json!({"format": "exlr8-v4", "codebook": "mul1 0x83DCD12D, E4M3 rounding"}),
            &[Item {
                name: weight_name,
                dtype: "U8",
                shape: &weight_shape,
                bytes: &bytes,
            }],
        )
        .unwrap();
        let units = [0i16; 2];
        let offsets = [weights.data as i64; 3];
        let chan = [0x3C00u16; 3 * 128];
        let block = [0x3C00u16; 3 * 3];
        let signs = [1u8; 256];
        let mut h = xxhash64::Hasher::init(0);
        h.update(&bytes);
        if trellis {
            h.update(&half_bytes(&chan[..128]));
            h.update(&half_bytes(&block[..1]));
        }
        let sums = [h.final_(); 3];
        let units_bytes = i16_bytes(&units);
        let offsets_bytes = i64_bytes(&offsets);
        let sums_bytes = u64_bytes(&sums);
        let chan_bytes = half_bytes(&chan);
        let block_bytes = half_bytes(&block);
        let mut items = vec![
            Item {
                name: "L000.units",
                dtype: "I16",
                shape: &[1, 2],
                bytes: &units_bytes,
            },
            Item {
                name: "L000.offset",
                dtype: "I64",
                shape: &[1, 3],
                bytes: &offsets_bytes,
            },
            Item {
                name: "L000.checksum",
                dtype: "U64",
                shape: &[1, 3],
                bytes: &sums_bytes,
            },
        ];
        if trellis {
            items.extend([
                Item {
                    name: "L000.chan",
                    dtype: "F16",
                    shape: &[1, 3, 128],
                    bytes: &chan_bytes,
                },
                Item {
                    name: "L000.block",
                    dtype: "F16",
                    shape: &[3, 3, 1],
                    bytes: &block_bytes,
                },
                Item {
                    name: "L000.signs",
                    dtype: "I8",
                    shape: &[2, 128],
                    bytes: &signs,
                },
            ]);
        }
        let md = json!({
            "format": "exlr8-v4-index-slice",
            "tp": "2",
            "rank": "0",
            "k": "4",
            "store": if trellis { "k4" } else if store == Store::Mxfp4 { "mxfp4" } else { "fp8b32" },
            "hidden_size": "128",
            "moe_intermediate_size": "128",
            "n_routed_experts": "2",
            "num_hidden_layers": "1",
            "first_moe_layer": "0",
            "half_bytes": "8192",
            "unit_bytes": bytes.len().to_string(),
            "set_id": "one",
            "codebooks": "{\"0\":\"mul1 0x83DCD12D, E4M3 rounding\"}",
        });
        let view = f::view(&md, &items).unwrap();
        let slice = Slice::init(view.clone(), Some("one")).unwrap();
        let layer = slice.layer(0).unwrap();
        match layer.unit(&weights, 0, Proj::Gate).unwrap() {
            Unit::Trellis(half) => {
                assert!(trellis);
                assert!(half.verify());
            }
            Unit::Native(native) => {
                assert!(!trellis);
                assert!(native.verify());
            }
        }
        let Err(err) = Slice::init(view.clone(), Some("wrong")) else {
            panic!("a wrong set id is refused");
        };
        assert_eq!(err, Error::Exlr8SliceIdentity);
        let identity = format!("tp2/{}/rank0", store.name());
        let metadata = json!({ identity.clone(): md.clone() });
        let bundled_names: Vec<String> = items
            .iter()
            .map(|item| format!("slices.tp2.{}.rank0.{}", store.name(), item.name))
            .collect();
        let bundled_items: Vec<Item<'_>> = items
            .iter()
            .zip(&bundled_names)
            .map(|(item, name)| Item {
                name: name.as_str(),
                dtype: item.dtype,
                shape: item.shape,
                bytes: item.bytes,
            })
            .collect();
        let container = f::view(
            &json!({
                "format": "exlr8-v4-manifest",
                "slices": serde_json::to_string(&metadata).unwrap(),
            }),
            &bundled_items,
        )
        .unwrap();
        let bundled = slices::bundled(&container, 2, store, 0, Some("one"))
            .unwrap()
            .unwrap();
        match bundled
            .layer(0)
            .unwrap()
            .unit(&weights, 0, Proj::Gate)
            .unwrap()
        {
            Unit::Trellis(half) => assert!(half.verify()),
            Unit::Native(native) => assert!(native.verify()),
        }
        if trellis {
            let base_offsets: [i64; 12] = std::array::from_fn(|i| {
                if i % 2 == 0 {
                    weights.data as i64
                } else {
                    bytes.len() as i64
                }
            });
            let base_sums = [sums[0]; 6];
            let base_chan = [0x3C00u16; 256];
            let base_block = [0x3C00u16; 2];
            let base_offsets_bytes = i64_bytes(&base_offsets);
            let base_sums_bytes = u64_bytes(&base_sums);
            let base_chan_bytes = half_bytes(&base_chan);
            let base_block_bytes = half_bytes(&base_block);
            let base_index = f::view(
                &md,
                &[
                    Item {
                        name: "k4.index",
                        dtype: "I64",
                        shape: &[2, 3, 1, 2],
                        bytes: &base_offsets_bytes,
                    },
                    Item {
                        name: "k4.checksum",
                        dtype: "U64",
                        shape: &[2, 3, 1],
                        bytes: &base_sums_bytes,
                    },
                    Item {
                        name: "k4.gate.svh",
                        dtype: "F16",
                        shape: &[2, 128],
                        bytes: &base_chan_bytes,
                    },
                    Item {
                        name: "k4.gate.su_block",
                        dtype: "F16",
                        shape: &[2, 1],
                        bytes: &base_block_bytes,
                    },
                    Item {
                        name: "signs.in",
                        dtype: "I8",
                        shape: &[128],
                        bytes: &signs[..128],
                    },
                ],
            )
            .unwrap();
            let chan_tensor = container.get("slices.tp2.k4.rank0.L000.chan").unwrap();
            let container_chan = patched(
                &container,
                offset_of(&container, &chan_tensor),
                &f16_bits(2.0).to_le_bytes(),
            );
            let healed_slice =
                slices::bundled(&container_chan, 2, Store::Trellis(8), 0, Some("one"))
                    .unwrap()
                    .unwrap();
            let healed_layer = healed_slice.layer(0).unwrap();
            let overlay = Overlay::init(container_chan.clone()).unwrap();
            let Err(err) = healed_layer.unit(&weights, 0, Proj::Gate) else {
                panic!("the patched channel breaks the slice checksum");
            };
            assert_eq!(err, Error::Exlr8ChecksumMismatch);
            let healed = healed_layer
                .healed_unit(&weights, &base_index, &overlay, 0, Proj::Gate)
                .unwrap();
            match healed {
                Unit::Trellis(half) => {
                    assert_eq!(half.chan[0], f16_bits(2.0));
                    assert!(half.verify());
                }
                Unit::Native(_) => panic!("a trellis unit"),
            }
            let weights_bad = patched(&weights, weights.data, &[weights.memory[weights.data] ^ 1]);
            let Err(err) =
                healed_layer.healed_unit(&weights_bad, &base_index, &overlay, 0, Proj::Gate)
            else {
                panic!("a flipped weight byte is refused");
            };
            assert_eq!(err, Error::Exlr8ChecksumMismatch);
            let sum_tensor = container_chan
                .get("slices.tp2.k4.rank0.L000.checksum")
                .unwrap();
            let container_sum = patched(
                &container_chan,
                offset_of(&container_chan, &sum_tensor),
                &(sums[0] ^ 1).to_le_bytes(),
            );
            let sum_slice = slices::bundled(&container_sum, 2, Store::Trellis(8), 0, Some("one"))
                .unwrap()
                .unwrap();
            let sum_layer = sum_slice.layer(0).unwrap();
            let sum_overlay = Overlay::init(container_sum.clone()).unwrap();
            let Err(err) =
                sum_layer.healed_unit(&weights, &base_index, &sum_overlay, 0, Proj::Gate)
            else {
                panic!("a wrong bundled checksum is refused");
            };
            assert_eq!(err, Error::Exlr8SliceBaseMismatch);
        }
        let weights_bad = patched(&weights, weights.data, &[weights.memory[weights.data] ^ 1]);
        let Err(err) = layer.unit(&weights_bad, 0, Proj::Gate) else {
            panic!("a flipped weight byte is refused");
        };
        assert_eq!(err, Error::Exlr8ChecksumMismatch);
        let units_tensor = view.get("L000.units").unwrap();
        let view_bad = patched(&view, offset_of(&view, &units_tensor), &[1]);
        let Err(err) = Slice::init(view_bad, Some("one")) else {
            panic!("a bad unit identity is refused");
        };
        assert_eq!(err, Error::BadExlr8Shard);
    }
}

/// Upstream: `exlr8_slices_test.zig:99  test "EXLR8 TP slices: an expert count
/// whose block rows overflow refuses before any tensor shape"`.
#[test]
fn an_expert_count_whose_block_rows_overflow_refuses_before_any_tensor_shape() {
    let units = [0i16; 2];
    let offsets = [0i64; 3];
    let sums = [0u64; 3];
    let chan = [0x3C00u16; 3 * 128];
    let signs = [1u8; 256];
    let units_bytes = i16_bytes(&units);
    let offsets_bytes = i64_bytes(&offsets);
    let sums_bytes = u64_bytes(&sums);
    let chan_bytes = half_bytes(&chan);
    let md = json!({
        "format": "exlr8-v4-index-slice",
        "tp": "1",
        "rank": "0",
        "k": "4",
        "store": "k4",
        "hidden_size": "128",
        "moe_intermediate_size": "128",
        "n_routed_experts": "18446744073709551615",
        "num_hidden_layers": "1",
        "first_moe_layer": "0",
        "half_bytes": "8192",
        "set_id": "one",
        "codebooks": "{\"0\":\"mul1 0x83DCD12D, E4M3 rounding\"}",
    });
    let items = [
        Item {
            name: "L000.units",
            dtype: "I16",
            shape: &[1, 2],
            bytes: &units_bytes,
        },
        Item {
            name: "L000.offset",
            dtype: "I64",
            shape: &[1, 3],
            bytes: &offsets_bytes,
        },
        Item {
            name: "L000.checksum",
            dtype: "U64",
            shape: &[1, 3],
            bytes: &sums_bytes,
        },
        Item {
            name: "L000.chan",
            dtype: "F16",
            shape: &[1, 3, 128],
            bytes: &chan_bytes,
        },
        Item {
            name: "L000.block",
            dtype: "F16",
            shape: &[0, 3, 1],
            bytes: &[],
        },
        Item {
            name: "L000.signs",
            dtype: "I8",
            shape: &[2, 128],
            bytes: &signs,
        },
    ];
    let view = f::view(&md, &items).unwrap();
    let Err(err) = Slice::init(view, Some("one")) else {
        panic!("the block rows overflow");
    };
    assert_eq!(err, Error::BadExlr8Geometry);
    // A per-layer count is checked the same way: 2^63 - 1 experts fit but
    // their block element count does not.
    let mut wide = md;
    wide["n_routed_experts"] = Value::String("2".to_owned());
    wide["layer_experts"] = Value::String("{\"0\":9223372036854775807}".to_owned());
    let view = f::view(&wide, &items).unwrap();
    let Err(err) = Slice::init(view, Some("one")) else {
        panic!("the block elements overflow");
    };
    assert_eq!(err, Error::BadExlr8Geometry);
}
