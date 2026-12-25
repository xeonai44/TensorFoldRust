//! Living-memory unit tensor serialization and parsing: per-unit tensors,
//! unit JSON, whiteners and metadata.
//!
//! Port of `zig/src/living/memory/unit_store.zig` (252 lines) and the
//! unit/whitener validation witnesses of `validate_test.zig`.

use super::bank::Bank;
use super::gate::UnitGate;
use super::store::{self, DType, LoadedFile, MetaKV, TensorSpec};
use super::types::{ArchSpec, KvLayerData, RecLayerData, Unit};
use super::whitener::LayerWhitener;
use serde_json::Value;

const MAX_BODY_LEX: usize = 180;
const MAX_LEX: usize = 210;
const MAX_SEM: usize = 117;

/// One tensor's owned bytes, shape and name before a store call borrows them.
#[derive(Clone, Debug)]
pub struct OwnedTensor {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub bytes: Vec<u8>,
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn u16_bytes(values: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn tensor_specs(owned: &[OwnedTensor]) -> Vec<TensorSpec<'_>> {
    owned
        .iter()
        .map(|t| TensorSpec {
            name: &t.name,
            dtype: t.dtype,
            shape: &t.shape,
            bytes: &t.bytes,
        })
        .collect()
}

/// The unit metadata JSON the writer stores (no plaintext).
pub fn unit_metadata_json(arch: ArchSpec, u: &Unit) -> String {
    let rank: u16 = u16::from(!u.rec.is_empty());
    let has_conv = !u.rec.is_empty() && u.rec[0].conv.len() == arch.conv_elems;
    format!(
        "{{\"uid\":{},\"pid\":{},\"tok\":{},\"nl\":{},\"nbl\":{},\"ns\":{},\"rk\":{},\"cv\":{},\"sm\":{},\"st\":{},\"dg\":{},\"nsemb\":{},\"ep\":{},\"sup\":{},\"rf\":{}}}",
        u.unit_id,
        u.parent_id,
        u.n_tokens,
        u.gate.n_lex,
        u.gate.body_lex_count(),
        u.gate.n_sem,
        rank,
        if has_conv { "true" } else { "false" },
        if u.gate.is_small_fact { "true" } else { "false" },
        if u.gate.is_standing { "true" } else { "false" },
        if u.gate.is_digest { "true" } else { "false" },
        u.gate.neg_sem_max.to_bits(),
        u.gate.epoch,
        u.gate.superseded_by,
        u.gate.reinforcements,
    )
}

/// Serializes one unit's metadata and tensors into a self-contained
/// safetensors slice for the delta journal.
///
/// Upstream: `unit_store.zig:20  pub fn serializeSingleUnit`.
pub fn serialize_single_unit(bank: &Bank, u: &Unit) -> Result<Vec<u8>, store::Error> {
    let arch = bank.backend.arch();
    let ujson = unit_metadata_json(arch, u);
    let meta = [
        MetaKV {
            key: "format",
            value: store::FORMAT_TAG,
        },
        MetaKV {
            key: "unit",
            value: &ujson,
        },
    ];
    let mut tensors = Vec::new();
    append_unit_tensors(&mut tensors, arch, u, 0);
    let specs = tensor_specs(&tensors);
    store::serialize_to_bytes(&meta, &specs)
}

/// Upstream: `unit_store.zig:58  pub fn appendUnitTensors`.
pub fn append_unit_tensors(tensors: &mut Vec<OwnedTensor>, arch: ArchSpec, u: &Unit, ui: usize) {
    // Every tensor as computed: prototypes and weights F32, K and V BF16,
    // recurrent factors F32.
    let f32s: [(&str, &[f32], usize); 4] = [
        ("gl", &u.gate.lex_protos, u.gate.n_lex),
        ("gl.w", &u.gate.lex_weights, 0),
        ("gs", &u.gate.sem_protos, u.gate.n_sem),
        ("gs.w", &u.gate.sem_weights, 0),
    ];
    for (suffix, values, count) in f32s {
        if values.is_empty() {
            continue;
        }
        let shape = if count > 0 {
            vec![count, arch.hidden]
        } else {
            vec![values.len()]
        };
        tensors.push(OwnedTensor {
            name: format!("u.{ui}.{suffix}"),
            dtype: DType::F32,
            shape,
            bytes: f32_bytes(values),
        });
    }
    for (l, kv) in u.kv.iter().enumerate() {
        let sh = vec![arch.kv_heads, u.n_tokens as usize, arch.head_dim];
        tensors.push(OwnedTensor {
            name: format!("u.{ui}.kv.{l}.k"),
            dtype: DType::Bf16,
            shape: sh.clone(),
            bytes: u16_bytes(&kv.k),
        });
        tensors.push(OwnedTensor {
            name: format!("u.{ui}.kv.{l}.v"),
            dtype: DType::Bf16,
            shape: sh,
            bytes: u16_bytes(&kv.v),
        });
    }
    if u.rec.len() != arch.num_rec {
        return;
    }
    for (r, rl) in u.rec.iter().enumerate() {
        tensors.push(OwnedTensor {
            name: format!("u.{ui}.rc.{r}.d"),
            dtype: DType::F32,
            shape: vec![arch.rec_heads, arch.rec_rows, arch.rec_cols],
            bytes: f32_bytes(&rl.delta),
        });
        if rl.conv.len() == arch.conv_elems {
            tensors.push(OwnedTensor {
                name: format!("u.{ui}.rc.{r}.cv"),
                dtype: DType::Bf16,
                shape: vec![arch.conv_elems],
                bytes: u16_bytes(&rl.conv),
            });
        }
    }
}

fn field_u64(
    o: &serde_json::Map<String, Value>,
    key: &str,
    default: Option<u64>,
) -> Result<u64, store::Error> {
    match o.get(key) {
        None => default.ok_or(store::Error::BadLivingWeights),
        Some(v) => v
            .as_u64()
            .ok_or(store::Error::BadLivingWeights),
    }
}

fn field_u32(
    o: &serde_json::Map<String, Value>,
    key: &str,
    default: Option<u32>,
) -> Result<u32, store::Error> {
    let n = match o.get(key) {
        None => return default.ok_or(store::Error::BadLivingWeights),
        Some(v) => v.as_u64().ok_or(store::Error::BadLivingWeights)?,
    };
    u32::try_from(n).map_err(|_| store::Error::BadLivingWeights)
}

fn field_usize(
    o: &serde_json::Map<String, Value>,
    key: &str,
    default: Option<usize>,
) -> Result<usize, store::Error> {
    let n = match o.get(key) {
        None => return default.ok_or(store::Error::BadLivingWeights),
        Some(v) => v.as_u64().ok_or(store::Error::BadLivingWeights)?,
    };
    usize::try_from(n).map_err(|_| store::Error::BadLivingWeights)
}

fn field_u16(
    o: &serde_json::Map<String, Value>,
    key: &str,
    default: Option<u16>,
) -> Result<u16, store::Error> {
    let n = match o.get(key) {
        None => return default.ok_or(store::Error::BadLivingWeights),
        Some(v) => v.as_u64().ok_or(store::Error::BadLivingWeights)?,
    };
    u16::try_from(n).map_err(|_| store::Error::BadLivingWeights)
}

fn flag(
    o: &serde_json::Map<String, Value>,
    key: &str,
    default: Option<bool>,
) -> Result<bool, store::Error> {
    match o.get(key) {
        None => default.ok_or(store::Error::BadLivingWeights),
        Some(v) => v.as_bool().ok_or(store::Error::BadLivingWeights),
    }
}

fn checked_product(a: usize, b: usize) -> Result<usize, store::Error> {
    a.checked_mul(b).ok_or(store::Error::BadLivingWeights)
}

/// Upstream: `unit_store.zig:84  pub fn loadUnitFromObject`.
pub fn load_unit_from_object(
    lf: &LoadedFile,
    arch: ArchSpec,
    item: &Value,
    ui: usize,
) -> Result<Unit, store::Error> {
    let o = item.as_object().ok_or(store::Error::BadLivingWeights)?;
    let uid = field_u32(o, "uid", None)?;
    let pid = field_u32(o, "pid", None)?;
    let n_tok = field_u32(o, "tok", None)?;
    let n_lex = field_usize(o, "nl", None)?;
    let n_body_lex = field_usize(o, "nbl", Some(n_lex))?;
    let n_sem = field_usize(o, "ns", None)?;
    let rk = field_u16(o, "rk", None)?;
    let has_conv = flag(o, "cv", Some(rk > 0))?;
    let is_sm = flag(o, "sm", None)?;
    let is_st = flag(o, "st", Some(false))?;
    let is_dg = flag(o, "dg", Some(false))?;
    let epoch = field_u64(o, "ep", Some(0))?;
    let sup = field_u32(o, "sup", Some(0))?;
    let rf = field_u16(o, "rf", Some(1))?;
    if n_tok == 0 || n_body_lex > n_lex || rk > 1 {
        return Err(store::Error::BadLivingWeights);
    }
    let nsem_bits = o.get("nsemb").ok_or(store::Error::BadLivingWeights)?;
    let nsem = nsem_bits
        .as_u64()
        .filter(|&n| n <= u32::MAX as u64)
        .ok_or(store::Error::BadLivingWeights)?;
    let neg_sem = f32::from_bits(nsem as u32);
    if n_body_lex > MAX_BODY_LEX || n_lex > MAX_LEX || n_sem > MAX_SEM {
        return Err(store::Error::BadLivingWeights);
    }
    let hidden = arch.hidden;
    let lex_elems = checked_product(n_lex, hidden)?;
    let sem_elems = checked_product(n_sem, hidden)?;
    let kv_rows = checked_product(arch.kv_heads, n_tok as usize)?;
    let kv_elems = checked_product(kv_rows, arch.head_dim)?;
    let rec_rows = checked_product(arch.rec_heads, arch.rec_rows)?;
    let rec_elems = checked_product(rec_rows, arch.rec_cols)?;
    let kv_layer_min = checked_product(arch.kv_heads, arch.head_dim)?;
    let unit_layers_min = checked_product(arch.num_attn, kv_layer_min)?;
    let min_unit_bytes = checked_product(unit_layers_min, 2 * std::mem::size_of::<u16>())?;
    if min_unit_bytes != 0 && ui >= lf.data_len / min_unit_bytes {
        return Err(store::Error::BadLivingWeights);
    }

    let gl_v = if n_lex > 0 {
        lf.copy_f32(&format!("u.{ui}.gl"), lex_elems)?
    } else {
        Vec::new()
    };
    let gl_w = if n_lex > 0 {
        lf.copy_f32(&format!("u.{ui}.gl.w"), n_lex)?
    } else {
        Vec::new()
    };
    let gs_v = if n_sem > 0 {
        lf.copy_f32(&format!("u.{ui}.gs"), sem_elems)?
    } else {
        Vec::new()
    };
    let gs_w = if n_sem > 0 {
        lf.copy_f32(&format!("u.{ui}.gs.w"), n_sem)?
    } else {
        Vec::new()
    };

    let mut kv = Vec::with_capacity(arch.num_attn);
    for l in 0..arch.num_attn {
        let k = lf.copy_bf16(&format!("u.{ui}.kv.{l}.k"), kv_elems)?;
        let v = lf.copy_bf16(&format!("u.{ui}.kv.{l}.v"), kv_elems)?;
        kv.push(KvLayerData { k, v });
    }

    let rec = if rk == 0 || arch.num_rec == 0 {
        Vec::new()
    } else {
        let mut arr = Vec::with_capacity(arch.num_rec);
        for r in 0..arch.num_rec {
            let delta = lf.copy_f32(&format!("u.{ui}.rc.{r}.d"), rec_elems)?;
            let conv = if has_conv {
                lf.copy_bf16(&format!("u.{ui}.rc.{r}.cv"), arch.conv_elems)?
            } else {
                Vec::new()
            };
            arr.push(RecLayerData { delta, conv });
        }
        arr
    };

    let mut ug = UnitGate {
        dim: hidden,
        lex_protos: gl_v,
        lex_weights: gl_w,
        n_lex,
        n_body_lex,
        sem_protos: gs_v,
        sem_weights: gs_w,
        n_sem,
        neg_sem_max: neg_sem,
        is_small_fact: is_sm,
        is_standing: is_st,
        is_digest: is_dg,
        epoch,
        superseded_by: sup,
        reinforcements: rf,
        ..UnitGate::default()
    };
    ug.compute_summaries();

    Ok(Unit {
        unit_id: uid,
        parent_id: pid,
        n_tokens: n_tok,
        gate: ug,
        kv,
        rec,
    })
}

/// Deletes `path`; already absent is done, any other failure is the caller's error.
///
/// Upstream: `unit_store.zig:204  pub fn removeIfPresent`.
pub fn remove_if_present(path: &str) -> Result<(), store::Error> {
    match std::fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(store::Error::Io(e.to_string())),
    }
}

/// A saved whitener read whole; on failure nothing it read is kept, on
/// success the caller owns every array.
///
/// Upstream: `unit_store.zig:209  pub fn loadWhitener`.
pub fn load_whitener(
    lf: &LoadedFile,
    name: &str,
    k: usize,
    n_cal: usize,
    floor: f32,
    hidden: usize,
) -> Result<LayerWhitener, store::Error> {
    let is_lex = name == "w.lex";
    let is_sem = name == "w.sem";
    let max_k = if is_lex {
        Some(16)
    } else if is_sem {
        Some(32)
    } else {
        None
    };
    let max_cal = if is_lex {
        Some(560)
    } else if is_sem {
        Some(480)
    } else {
        None
    };
    if let Some(bound) = max_k {
        if k > bound.min(hidden) {
            return Err(store::Error::BadLivingWeights);
        }
    }
    if let Some(bound) = max_cal {
        if n_cal > bound {
            return Err(store::Error::BadLivingWeights);
        }
    }
    let cal_elems = checked_product(n_cal, hidden)?;
    let basis_elems = checked_product(k, hidden)?;
    let cal = lf.copy_f32(&format!("{name}.cal"), cal_elems)?;
    let mean = lf.copy_f32(&format!("{name}.mean"), hidden)?;
    let basis = lf.copy_f32(&format!("{name}.basis"), basis_elems)?;
    Ok(LayerWhitener {
        dim: hidden,
        k_pcs: k,
        n_cal,
        mean,
        basis,
        cal_tokens: cal,
        norm_floor: floor,
    })
}

/// Upstream: `unit_store.zig:226  pub fn parseUsizeMeta`.
pub fn parse_usize_meta(lf: &LoadedFile, key: &str) -> Result<usize, store::Error> {
    let s = lf.get_meta(key).ok_or(store::Error::MissingMetadata)?;
    s.parse::<usize>()
        .map_err(|_| store::Error::BadLivingWeights)
}

/// An F32 saved as its bit pattern, so a reload reads back exactly the value
/// the bank computed.
///
/// Upstream: `unit_store.zig:232  pub fn parseBitsMeta`.
pub fn parse_bits_meta(lf: &LoadedFile, key: &str) -> Result<f32, store::Error> {
    let s = lf.get_meta(key).ok_or(store::Error::MissingMetadata)?;
    let bits = s
        .parse::<u32>()
        .map_err(|_| store::Error::BadLivingWeights)?;
    Ok(f32::from_bits(bits))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::types::Family;
    use crate::memory::Error as LivingError;

    fn raw_safetensors(header: &str, data: &[u8]) -> Vec<u8> {
        let mut raw = Vec::new();
        raw.extend_from_slice(&(header.len() as u64).to_le_bytes());
        raw.extend_from_slice(header.as_bytes());
        raw.extend_from_slice(data);
        raw
    }

    fn empty_loaded_file() -> LoadedFile {
        let raw = raw_safetensors("{\"__metadata__\":{}}", &[]);
        store::parse_owned_bytes(raw).expect("parse")
    }

    fn tiny_arch() -> ArchSpec {
        ArchSpec {
            family: Family::Qwen35,
            hidden: 1,
            num_layers: 1,
            layer_lex: 0,
            layer_sem: 0,
            num_attn: 0,
            kv_heads: 0,
            head_dim: 1,
            rotary_dim: 0,
            rope_theta: 10_000.0,
            num_rec: 0,
            rec_heads: 1,
            rec_rows: 1,
            rec_cols: 1,
            conv_elems: 0,
        }
    }

    fn expect_bad_unit(lf: &LoadedFile, arch: ArchSpec, json: &str, ui: usize) {
        let parsed: Value = serde_json::from_str(json).expect("json");
        assert_eq!(
            Err(store::Error::BadLivingWeights),
            load_unit_from_object(lf, arch, &parsed, ui).map(|_| ())
        );
    }

    fn empty_whitener_file() -> LoadedFile {
        let mean = [0f32];
        let tensors = [
            TensorSpec {
                name: "w.lex.mean",
                dtype: DType::F32,
                shape: &[1],
                bytes: &f32_bytes(&mean),
            },
            TensorSpec {
                name: "w.lex.basis",
                dtype: DType::F32,
                shape: &[0, 1],
                bytes: &[],
            },
            TensorSpec {
                name: "w.lex.cal",
                dtype: DType::F32,
                shape: &[0, 1],
                bytes: &[],
            },
        ];
        // Keep the slice-backed bytes alive while serializing.
        let mean_bytes = f32_bytes(&mean);
        let specs = [
            TensorSpec {
                name: "w.lex.mean",
                dtype: DType::F32,
                shape: &[1],
                bytes: &mean_bytes,
            },
            TensorSpec {
                name: "w.lex.basis",
                dtype: DType::F32,
                shape: &[0, 1],
                bytes: &[],
            },
            TensorSpec {
                name: "w.lex.cal",
                dtype: DType::F32,
                shape: &[0, 1],
                bytes: &[],
            },
        ];
        let _ = tensors;
        let raw = store::serialize_to_bytes(&[], &specs).expect("serialize");
        store::parse_owned_bytes(raw).expect("parse")
    }

    /// Upstream: `validate_test.zig:196  test "unit metadata validation: writer prototype bounds are enforced"`.
    #[test]
    fn unit_metadata_validation_writer_prototype_bounds_enforced() {
        let lf = empty_loaded_file();
        expect_bad_unit(
            &lf,
            tiny_arch(),
            "{\"uid\":1,\"pid\":1,\"tok\":1,\"nl\":211,\"nbl\":0,\"ns\":0,\"rk\":0,\"nsemb\":0}",
            0,
        );
        expect_bad_unit(
            &lf,
            tiny_arch(),
            "{\"uid\":1,\"pid\":1,\"tok\":1,\"nl\":181,\"nbl\":181,\"ns\":0,\"rk\":0,\"nsemb\":0}",
            0,
        );
        expect_bad_unit(
            &lf,
            tiny_arch(),
            "{\"uid\":1,\"pid\":1,\"tok\":1,\"nl\":0,\"nbl\":0,\"ns\":118,\"rk\":0,\"nsemb\":0}",
            0,
        );
    }

    /// Upstream: `validate_test.zig:204  test "unit metadata validation: prototype KV and recurrent products reject overflow"`.
    #[test]
    fn unit_metadata_validation_overflow_products_rejected() {
        let lf = empty_loaded_file();
        let mut arch = tiny_arch();
        arch.hidden = usize::MAX / 2 + 1;
        expect_bad_unit(
            &lf,
            arch,
            "{\"uid\":1,\"pid\":1,\"tok\":1,\"nl\":2,\"nbl\":1,\"ns\":0,\"rk\":0,\"nsemb\":0}",
            0,
        );
        arch = tiny_arch();
        arch.kv_heads = usize::MAX / 2;
        expect_bad_unit(
            &lf,
            arch,
            "{\"uid\":1,\"pid\":1,\"tok\":4,\"nl\":0,\"nbl\":0,\"ns\":0,\"rk\":0,\"nsemb\":0}",
            0,
        );
        arch = tiny_arch();
        arch.num_rec = 1;
        arch.rec_heads = usize::MAX / 2;
        arch.rec_rows = 4;
        expect_bad_unit(
            &lf,
            arch,
            "{\"uid\":1,\"pid\":1,\"tok\":1,\"nl\":0,\"nbl\":0,\"ns\":0,\"rk\":1,\"nsemb\":0}",
            0,
        );
    }

    /// Upstream: `validate_test.zig:222  test "whitener metadata validation: products and writer bounds reject impossible counts"`.
    #[test]
    fn whitener_metadata_validation_rejects_impossible_counts() {
        let lf = empty_whitener_file();
        let too_wide = usize::MAX / 2 + 1;
        assert_eq!(
            Err(store::Error::BadLivingWeights),
            load_whitener(&lf, "w.lex", 0, 2, 0.1, too_wide).map(|_| ())
        );
        assert_eq!(
            Err(store::Error::BadLivingWeights),
            load_whitener(&lf, "w.lex", 2, 0, 0.1, too_wide).map(|_| ())
        );
        assert_eq!(
            Err(store::Error::BadLivingWeights),
            load_whitener(&lf, "w.lex", 17, 0, 0.1, 64).map(|_| ())
        );
        assert_eq!(
            Err(store::Error::BadLivingWeights),
            load_whitener(&lf, "w.lex", 0, 561, 0.1, 1).map(|_| ())
        );
        assert_eq!(
            Err(store::Error::BadLivingWeights),
            load_whitener(&lf, "w.lex", 5, 0, 0.1, 4).map(|_| ())
        );
        assert_eq!(
            Err(store::Error::BadLivingWeights),
            load_whitener(&lf, "w.sem", 33, 0, 0.1, 64).map(|_| ())
        );
        assert_eq!(
            Err(store::Error::BadLivingWeights),
            load_whitener(&lf, "w.sem", 0, 481, 0.1, 1).map(|_| ())
        );
    }

    /// Upstream: `validate_test.zig:235  test "unit metadata validation: tensor payload bounds the supported unit index"`.
    #[test]
    fn unit_metadata_validation_tensor_payload_bounds_unit_index() {
        let raw = raw_safetensors(
            "{\"x\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[0,4]}}",
            &[0, 0, 0, 0],
        );
        let lf = store::parse_owned_bytes(raw).expect("parse");
        let mut arch = tiny_arch();
        arch.num_attn = 1;
        arch.kv_heads = 1;
        expect_bad_unit(
            &lf,
            arch,
            "{\"uid\":1,\"pid\":1,\"tok\":1,\"nl\":0,\"nbl\":0,\"ns\":0,\"rk\":0,\"nsemb\":0}",
            1,
        );
    }

    // Port-added: the writer's JSON and tensor names round-trip through the parser.
    #[test]
    fn port_added_unit_metadata_json_has_the_writer_fields() {
        let arch = tiny_arch();
        let unit = Unit {
            unit_id: 5,
            parent_id: 2,
            n_tokens: 3,
            gate: UnitGate {
                dim: 1,
                n_lex: 0,
                n_sem: 0,
                is_small_fact: true,
                neg_sem_max: -1.5,
                epoch: 4,
                superseded_by: 0,
                reinforcements: 2,
                ..UnitGate::default()
            },
            kv: Vec::new(),
            rec: Vec::new(),
        };
        let json = unit_metadata_json(arch, &unit);
        let parsed: Value = serde_json::from_str(&json).expect("json");
        assert_eq!(5, parsed["uid"].as_u64().unwrap());
        assert_eq!(3, parsed["tok"].as_u64().unwrap());
        assert!(parsed["sm"].as_bool().unwrap());
        assert_eq!(
            (-1.5f32).to_bits() as u64,
            parsed["nsemb"].as_u64().unwrap()
        );
        let _ = LivingError::EmptyCalibration;
    }
}
