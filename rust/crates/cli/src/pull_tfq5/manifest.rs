//! `tfq-profiles-v1` JSON manifest parser and canonical 16 KiB-aligned
//! `TFP5` v5 shard writer.
//!
//! Port of `zig/src/cli/pull_tfq5_manifest.zig` (458 lines).

use super::Error;
use serde_json::Value;

pub const SCHEMA_VERSION: &str = "tfq-profiles-v1";
/// Upstream: `pull_tfq5_manifest.zig:7  pub const magic_tfp5`.
pub const MAGIC_TFP5: u32 = 0x3550_4654;
/// Upstream: `pull_tfq5_manifest.zig:8  pub const tfq5_version`.
pub const TFQ5_VERSION: u32 = 5;
/// Upstream: `pull_tfq5_manifest.zig:9  pub const align_16k`.
pub const ALIGN_16K: u64 = 16384;
/// Upstream: `pull_tfq5_manifest.zig:10  pub const block_align`.
pub const BLOCK_ALIGN: u32 = 128;
/// Upstream: `pull_tfq5_manifest.zig:11  pub const flag_has_su`.
pub const FLAG_HAS_SU: u32 = 1 << 0;
/// Upstream: `pull_tfq5_manifest.zig:12  pub const flag_has_sv`.
pub const FLAG_HAS_SV: u32 = 1 << 1;
/// Upstream: `pull_tfq5_manifest.zig:13  pub const flag_per_rowblk_rate`.
pub const FLAG_PER_ROWBLK_RATE: u32 = 1 << 2;
/// Upstream: `pull_tfq5_manifest.zig:14  pub const no_vec`.
pub const NO_VEC: u32 = 0xFFFF_FFFF;

/// Upstream: `pull_tfq5_manifest.zig:16  pub const TpDim`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TpDim {
    #[default]
    None,
    Col,
    Row,
}

impl TpDim {
    /// Upstream: `pull_tfq5_manifest.zig:27  pub fn parse`.
    #[must_use]
    pub fn parse(s: &str) -> TpDim {
        if s.eq_ignore_ascii_case("col") {
            TpDim::Col
        } else if s.eq_ignore_ascii_case("row") {
            TpDim::Row
        } else {
            TpDim::None
        }
    }
}

/// Upstream: `pull_tfq5_manifest.zig:33  pub const FileEntry`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileEntry {
    pub filename: String,
    pub bytes: u64,
    pub xxh64: Option<u64>,
}

/// Upstream: `pull_tfq5_manifest.zig:39  pub const RateEntry`.
#[derive(Clone, Debug, PartialEq)]
pub struct RateEntry {
    pub rate_x2: u8,
    pub bpw: f64,
    pub snr_db: f64,
    pub flags: u32,
    pub per_rowblk_rate: bool,
    pub shard: String,
    pub scales_byte_off: u64,
    pub scales_bytes: u64,
    pub scales_xxh64: Option<u64>,
    pub su_byte_off: Option<u64>,
    pub su_bytes: u64,
    pub su_xxh64: Option<u64>,
    pub sv_byte_off: Option<u64>,
    pub sv_bytes: u64,
    pub sv_xxh64: Option<u64>,
    pub words_byte_off: u64,
    pub words_bytes: u64,
    pub weight_xxh64: Option<u64>,
    pub rowblk_xxh64: Vec<u64>,
    pub block_xxh64: Vec<u64>,
    pub rowblk_rates: Vec<u8>,
    pub rowblk_word_offs: Vec<u64>,
}

/// Upstream: `pull_tfq5_manifest.zig:65  pub const TensorEntry`.
#[derive(Clone, Debug, PartialEq)]
pub struct TensorEntry {
    pub name: String,
    pub layer_idx: Option<u32>,
    pub role: String,
    pub tp_dim: TpDim,
    pub r: u32,
    pub c: u32,
    pub orig_r: u32,
    pub orig_c: u32,
    pub rates: Vec<RateEntry>,
}

impl TensorEntry {
    /// Upstream: `pull_tfq5_manifest.zig:79  pub fn findRate`.
    #[must_use]
    pub fn find_rate(&self, rate_x2: u8) -> Option<&RateEntry> {
        self.rates.iter().find(|re| re.rate_x2 == rate_x2)
    }
}

/// Upstream: `pull_tfq5_manifest.zig:86  pub const PresetEntry`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PresetEntry {
    pub name: String,
    pub default_rate_x2: u8,
    pub boundary_boost_x2: u8,
    pub prefer_mixed: bool,
    pub role_rates: Vec<RoleRate>,
    pub tensor_rates: Vec<TensorRate>,
}

/// Upstream: `pull_tfq5_manifest.zig:95  pub const RoleRate`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RoleRate {
    pub role: String,
    pub rate_x2: u8,
}

/// Upstream: `pull_tfq5_manifest.zig:95  pub const TensorRate`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorRate {
    pub name: String,
    pub rate_x2: u8,
}

/// Upstream: `pull_tfq5_manifest.zig:99  pub const Manifest`.
#[derive(Clone, Debug, PartialEq)]
pub struct Manifest {
    pub model_name: String,
    pub num_layers: u32,
    pub tables: Option<FileEntry>,
    pub residuals: Vec<FileEntry>,
    pub profiles: Vec<PresetEntry>,
    pub tensors: Vec<TensorEntry>,
}

fn str_of<'a>(o: &'a serde_json::Map<String, Value>, k: &str) -> Option<&'a str> {
    o.get(k).and_then(Value::as_str)
}

fn bool_of(o: &serde_json::Map<String, Value>, k: &str) -> Option<bool> {
    o.get(k).and_then(Value::as_bool)
}

fn as_u64(v: &Value) -> Option<u64> {
    v.as_u64()
}

fn u64_of(o: &serde_json::Map<String, Value>, k: &str) -> Option<u64> {
    o.get(k).and_then(as_u64)
}

fn f64_of(o: &serde_json::Map<String, Value>, k: &str) -> Option<f64> {
    match o.get(k)? {
        Value::Number(n) => n.as_f64(),
        _ => None,
    }
}

impl Manifest {
    /// Parses a `tfq-profiles-v1` JSON manifest.
    ///
    /// Upstream: `pull_tfq5_manifest.zig:108  pub fn parse`.
    ///
    /// # Errors
    /// The manifest schema, geometry or value refusals.
    pub fn parse(json_bytes: &[u8]) -> Result<Manifest, Error> {
        let root: Value =
            serde_json::from_slice(json_bytes).map_err(|_| Error::InvalidTfq5Manifest)?;
        let Some(obj) = root.as_object() else {
            return Err(Error::InvalidTfq5Manifest);
        };
        let sch = str_of(obj, "schema").ok_or(Error::InvalidTfq5Manifest)?;
        if sch != SCHEMA_VERSION {
            return Err(Error::UnsupportedTfq5Schema);
        }
        let model_name = str_of(obj, "model_name").unwrap_or("").to_string();
        let num_layers = u32::try_from(u64_of(obj, "num_layers").unwrap_or(0))
            .map_err(|_| Error::InvalidTfq5Manifest)?;
        let tables = match obj.get("tables") {
            None | Some(Value::Null) => None,
            Some(Value::Object(to)) => Some(parse_file_entry(to)?),
            Some(_) => return Err(Error::InvalidTfq5Manifest),
        };
        let mut residuals = Vec::new();
        if let Some(rv) = obj.get("residuals") {
            let Some(items) = rv.as_array() else {
                return Err(Error::InvalidTfq5Manifest);
            };
            for it in items {
                let Some(io) = it.as_object() else {
                    return Err(Error::InvalidTfq5Manifest);
                };
                residuals.push(parse_file_entry(io)?);
            }
        }
        let mut profiles = Vec::new();
        if let Some(pv) = obj.get("profiles") {
            let Some(po) = pv.as_object() else {
                return Err(Error::InvalidTfq5Manifest);
            };
            for (name, value) in po {
                let Some(so) = value.as_object() else {
                    return Err(Error::InvalidTfq5Manifest);
                };
                profiles.push(parse_preset(name, so)?);
            }
        }
        let t_val = obj.get("tensors").ok_or(Error::InvalidTfq5Manifest)?;
        let Some(t_o) = t_val.as_object() else {
            return Err(Error::InvalidTfq5Manifest);
        };
        let mut tensors = Vec::new();
        for (name, value) in t_o {
            let Some(so) = value.as_object() else {
                return Err(Error::InvalidTfq5Manifest);
            };
            tensors.push(parse_tensor(name, so)?);
        }
        tensors.sort_by(|a, b| a.name.as_bytes().cmp(b.name.as_bytes()));
        Ok(Manifest {
            model_name,
            num_layers,
            tables,
            residuals,
            profiles,
            tensors,
        })
    }
}

fn parse_file_entry(o: &serde_json::Map<String, Value>) -> Result<FileEntry, Error> {
    let filename = str_of(o, "filename")
        .ok_or(Error::InvalidTfq5Manifest)?
        .to_string();
    let bytes = u64_of(o, "bytes").ok_or(Error::InvalidTfq5Manifest)?;
    let xxh64 = parse_opt_hex64(o.get("xxh64"))?;
    Ok(FileEntry {
        filename,
        bytes,
        xxh64,
    })
}

fn parse_preset(
    name: &str,
    o: &serde_json::Map<String, Value>,
) -> Result<PresetEntry, Error> {
    let mut role_rates = Vec::new();
    if let Some(rv) = o.get("role_rates_x2") {
        if let Some(ro) = rv.as_object() {
            for (role, value) in ro {
                let r = as_u64(value).ok_or(Error::InvalidTfq5Manifest)?;
                role_rates.push(RoleRate {
                    role: role.clone(),
                    rate_x2: u8::try_from(r).map_err(|_| Error::InvalidTfq5Manifest)?,
                });
            }
        }
    }
    let mut tensor_rates = Vec::new();
    if let Some(tv) = o.get("tensor_rates_x2") {
        if let Some(to) = tv.as_object() {
            for (tname, value) in to {
                let r = as_u64(value).ok_or(Error::InvalidTfq5Manifest)?;
                tensor_rates.push(TensorRate {
                    name: tname.clone(),
                    rate_x2: u8::try_from(r).map_err(|_| Error::InvalidTfq5Manifest)?,
                });
            }
        }
    }
    let default_rate_x2 = u8::try_from(u64_of(o, "default_rate_x2").unwrap_or(6))
        .map_err(|_| Error::InvalidTfq5Manifest)?;
    let boundary_boost_x2 = u8::try_from(u64_of(o, "boundary_boost_x2").unwrap_or(0))
        .map_err(|_| Error::InvalidTfq5Manifest)?;
    let prefer_mixed = bool_of(o, "prefer_mixed").unwrap_or(false);
    Ok(PresetEntry {
        name: name.to_string(),
        default_rate_x2,
        boundary_boost_x2,
        prefer_mixed,
        role_rates,
        tensor_rates,
    })
}

fn parse_tensor(
    name: &str,
    o: &serde_json::Map<String, Value>,
) -> Result<TensorEntry, Error> {
    let r = u32::try_from(u64_of(o, "R").ok_or(Error::InvalidTfq5Manifest)?)
        .map_err(|_| Error::InvalidTfq5Manifest)?;
    let c = u32::try_from(u64_of(o, "C").ok_or(Error::InvalidTfq5Manifest)?)
        .map_err(|_| Error::InvalidTfq5Manifest)?;
    if r == 0 || c == 0 || r % BLOCK_ALIGN != 0 || c % BLOCK_ALIGN != 0 {
        return Err(Error::InvalidTfq5Geometry);
    }
    let orig_r = match o.get("orig_R") {
        Some(v) => u32::try_from(as_u64(v).ok_or(Error::InvalidTfq5Manifest)?)
            .map_err(|_| Error::InvalidTfq5Manifest)?,
        None => r,
    };
    let orig_c = match o.get("orig_C") {
        Some(v) => u32::try_from(as_u64(v).ok_or(Error::InvalidTfq5Manifest)?)
            .map_err(|_| Error::InvalidTfq5Manifest)?,
        None => c,
    };
    let lidx = match o.get("layer_idx") {
        None | Some(Value::Null) => None,
        Some(lv) => Some(
            u32::try_from(as_u64(lv).ok_or(Error::InvalidTfq5Manifest)?)
                .map_err(|_| Error::InvalidTfq5Manifest)?,
        ),
    };
    let rv = o.get("rates").ok_or(Error::InvalidTfq5Manifest)?;
    let Some(ro) = rv.as_object() else {
        return Err(Error::InvalidTfq5Manifest);
    };
    let mut rates = Vec::new();
    for (key, value) in ro {
        let Some(so) = value.as_object() else {
            return Err(Error::InvalidTfq5Manifest);
        };
        let r2 = key
            .parse::<u8>()
            .map_err(|_| Error::InvalidTfq5Manifest)?;
        rates.push(parse_rate(r2, r, c, so)?);
    }
    if rates.is_empty() {
        return Err(Error::InvalidTfq5Manifest);
    }
    rates.sort_by(|a, b| {
        a.bpw
            .total_cmp(&b.bpw)
            .then_with(|| a.rate_x2.cmp(&b.rate_x2))
    });
    Ok(TensorEntry {
        name: name.to_string(),
        layer_idx: lidx,
        role: str_of(o, "role").unwrap_or("other").to_string(),
        tp_dim: TpDim::parse(str_of(o, "tp_dim").unwrap_or("none")),
        r,
        c,
        orig_r,
        orig_c,
        rates,
    })
}

fn parse_rate(
    rate_x2: u8,
    r: u32,
    c: u32,
    o: &serde_json::Map<String, Value>,
) -> Result<RateEntry, Error> {
    let per_rb = bool_of(o, "per_rowblk_rate").unwrap_or(rate_x2 == 0);
    if !per_rb && !(3..=10).contains(&rate_x2) {
        return Err(Error::InvalidTfq5Manifest);
    }
    let nbr = r as usize / BLOCK_ALIGN as usize;
    let nbc = c as u64 / BLOCK_ALIGN as u64;
    let mut rb_rates: Vec<u8> = Vec::new();
    let mut rb_offs: Vec<u64> = Vec::new();
    if per_rb {
        let rr_v = o
            .get("rowblk_rates")
            .ok_or(Error::InvalidTfq5Manifest)?;
        let ro_v = o
            .get("rowblk_word_offs")
            .ok_or(Error::InvalidTfq5Manifest)?;
        let (Some(rr_items), Some(ro_items)) = (rr_v.as_array(), ro_v.as_array()) else {
            return Err(Error::InvalidTfq5Manifest);
        };
        if rr_items.len() != nbr || ro_items.len() != nbr + 1 {
            return Err(Error::InvalidTfq5Manifest);
        }
        rb_rates = vec![0u8; nbr];
        rb_offs = vec![0u64; nbr + 1];
        let mut acc: u64 = 0;
        rb_offs[0] = as_u64(&ro_items[0]).ok_or(Error::InvalidTfq5Manifest)?;
        if rb_offs[0] != 0 {
            return Err(Error::InvalidTfq5Manifest);
        }
        for br in 0..nbr {
            let rv = u8::try_from(as_u64(&rr_items[br]).ok_or(Error::InvalidTfq5Manifest)?)
                .map_err(|_| Error::InvalidTfq5Manifest)?;
            if !(3..=10).contains(&rv) {
                return Err(Error::InvalidTfq5Manifest);
            }
            rb_rates[br] = rv;
            acc += nbc * 256 * u64::from(rv);
            rb_offs[br + 1] = as_u64(&ro_items[br + 1]).ok_or(Error::InvalidTfq5Manifest)?;
            if rb_offs[br + 1] != acc {
                return Err(Error::InvalidTfq5Manifest);
            }
        }
    }
    let bpw = f64_of(o, "bpw").unwrap_or(f64::from(rate_x2) * 0.5);
    let snr_db = f64_of(o, "snr_db").unwrap_or(0.0);
    let flags = u32::try_from(u64_of(o, "flags").unwrap_or(0))
        .map_err(|_| Error::InvalidTfq5Manifest)?;
    let shard = str_of(o, "shard")
        .ok_or(Error::InvalidTfq5Manifest)?
        .to_string();
    Ok(RateEntry {
        rate_x2,
        bpw,
        snr_db,
        flags,
        per_rowblk_rate: per_rb,
        shard,
        scales_byte_off: u64_of(o, "scales_byte_off").ok_or(Error::InvalidTfq5Manifest)?,
        scales_bytes: u64_of(o, "scales_bytes").ok_or(Error::InvalidTfq5Manifest)?,
        scales_xxh64: parse_opt_hex64(o.get("scales_xxh64"))?,
        su_byte_off: parse_opt_u64(o.get("su_byte_off"))?,
        su_bytes: u64_of(o, "su_bytes").unwrap_or(0),
        su_xxh64: parse_opt_hex64(o.get("su_xxh64"))?,
        sv_byte_off: parse_opt_u64(o.get("sv_byte_off"))?,
        sv_bytes: u64_of(o, "sv_bytes").unwrap_or(0),
        sv_xxh64: parse_opt_hex64(o.get("sv_xxh64"))?,
        words_byte_off: u64_of(o, "words_byte_off").ok_or(Error::InvalidTfq5Manifest)?,
        words_bytes: u64_of(o, "words_bytes").ok_or(Error::InvalidTfq5Manifest)?,
        weight_xxh64: parse_opt_hex64(o.get("weight_xxh64"))?,
        rowblk_xxh64: parse_hex_array(o.get("rowblk_xxh64"))?,
        block_xxh64: parse_hex_array(o.get("block_xxh64"))?,
        rowblk_rates: rb_rates,
        rowblk_word_offs: rb_offs,
    })
}

fn parse_opt_u64(v: Option<&Value>) -> Result<Option<u64>, Error> {
    match v {
        None | Some(Value::Null) => Ok(None),
        Some(value) => Ok(Some(as_u64(value).ok_or(Error::InvalidTfq5Manifest)?)),
    }
}

/// Upstream: `pull_tfq5_manifest.zig:413  pub const ShardTensorInput`.
#[derive(Clone, Copy, Debug)]
pub struct ShardTensorInput<'a> {
    pub name: &'a str,
    pub r: u32,
    pub c: u32,
    pub orig_r: u32,
    pub orig_c: u32,
    pub rate_x2: u8,
    pub snr_db: f32,
    pub scales_bytes: &'a [u8],
    pub words_bytes: &'a [u8],
    pub su_bytes: &'a [u8],
    pub sv_bytes: &'a [u8],
    pub rowblk_rates: Option<&'a [u8]>,
}

struct Prep {
    tflags: u32,
    rate_x2: u32,
    sc_off: u32,
    su_off: u32,
    sv_off: u32,
    w_off: u64,
    w_cnt: u64,
    w_hash: u64,
    rel_bm: Option<u64>,
}

/// Writes a canonical 16 KiB-aligned `.tffp5` (`TFP5` v5) shard atomically (uniform & mixed-rowblk).
///
/// Upstream: `pull_tfq5_manifest.zig:425  pub fn writeTfp5Shard`.
///
/// # Errors
/// A bad geometry or an I/O failure.
pub fn write_tfp5_shard(
    out_path: &std::path::Path,
    items: &[ShardTensorInput<'_>],
) -> Result<u64, Error> {
    let mut sc_all: Vec<u8> = Vec::new();
    let mut susv_all: Vec<u8> = Vec::new();
    let mut bm_all: Vec<u8> = Vec::new();
    let mut w_all: Vec<u8> = Vec::new();
    let mut preps: Vec<Prep> = Vec::with_capacity(items.len());

    for it in items {
        let sc_off = u32::try_from(sc_all.len() / 2).map_err(|_| Error::InvalidTfq5Geometry)?;
        let w_off = (w_all.len() / 4) as u64;
        let w_cnt = (it.words_bytes.len() / 4) as u64;
        let mut tflags: u32 = 0;
        let mut su_off = NO_VEC;
        if !it.su_bytes.is_empty() {
            tflags |= FLAG_HAS_SU;
            su_off = u32::try_from(susv_all.len() / 2)
                .map_err(|_| Error::InvalidTfq5Geometry)?;
            susv_all.extend_from_slice(it.su_bytes);
        }
        let mut sv_off = NO_VEC;
        if !it.sv_bytes.is_empty() {
            tflags |= FLAG_HAS_SV;
            sv_off = u32::try_from(susv_all.len() / 2)
                .map_err(|_| Error::InvalidTfq5Geometry)?;
            susv_all.extend_from_slice(it.sv_bytes);
        }
        let mut rel_bm: Option<u64> = None;
        let mut r2 = u32::from(it.rate_x2);
        if let Some(rb) = it.rowblk_rates {
            let nbr = it.r as usize / BLOCK_ALIGN as usize;
            let nbc = u64::from(it.c / BLOCK_ALIGN);
            if rb.len() != nbr {
                return Err(Error::InvalidTfq5Geometry);
            }
            rel_bm = Some(bm_all.len() as u64);
            bm_all.extend_from_slice(rb);
            let pad = (8 - (nbr & 7)) & 7;
            bm_all.extend(std::iter::repeat_n(0u8, pad));
            let mut acc: u64 = 0;
            bm_all.extend_from_slice(&0u64.to_le_bytes());
            for rr in rb {
                acc += nbc * 256 * u64::from(*rr);
                bm_all.extend_from_slice(&acc.to_le_bytes());
            }
            if acc != w_cnt {
                return Err(Error::InvalidTfq5Geometry);
            }
            tflags |= FLAG_PER_ROWBLK_RATE;
            r2 = 0;
        }
        sc_all.extend_from_slice(it.scales_bytes);
        w_all.extend_from_slice(it.words_bytes);
        preps.push(Prep {
            tflags,
            rate_x2: r2,
            sc_off,
            su_off,
            sv_off,
            w_off,
            w_cnt,
            w_hash: super::plan::xxh64(it.words_bytes),
            rel_bm,
        });
    }

    let off_meta: u64 = 64;
    let off_scales = align16k(off_meta + items.len() as u64 * 128);
    let off_su_sv = align16k(off_scales + sc_all.len() as u64);
    let bm_sec = align8(off_su_sv + susv_all.len() as u64);
    let off_weights = align16k(bm_sec + bm_all.len() as u64);
    let total_size = align16k(off_weights + w_all.len() as u64);

    let total = usize::try_from(total_size).map_err(|_| Error::InvalidTfq5Geometry)?;
    let mut buf = vec![0u8; total];
    write_u32(&mut buf[0..4], MAGIC_TFP5);
    write_u32(&mut buf[4..8], TFQ5_VERSION);
    write_u32(&mut buf[8..12], u32::try_from(items.len()).map_err(|_| Error::InvalidTfq5Geometry)?);
    write_u64(&mut buf[16..24], off_meta);
    write_u64(&mut buf[24..32], off_scales);
    write_u64(&mut buf[32..40], off_su_sv);
    write_u64(&mut buf[40..48], off_weights);
    write_u64(&mut buf[48..56], sc_all.len() as u64 / 2);
    write_u64(&mut buf[56..64], w_all.len() as u64 / 4);

    for (idx, (it, p)) in items.iter().zip(preps.iter()).enumerate() {
        let at = (off_meta + idx as u64 * 128) as usize;
        let rec = &mut buf[at..at + 128];
        let nlen = it.name.len().min(55);
        rec[..nlen].copy_from_slice(&it.name.as_bytes()[..nlen]);
        write_u32(&mut rec[56..60], it.r);
        write_u32(&mut rec[60..64], it.c);
        write_u32(&mut rec[64..68], it.orig_r);
        write_u32(&mut rec[68..72], it.orig_c);
        write_u32(&mut rec[72..76], p.rate_x2);
        write_u32(&mut rec[76..80], p.tflags);
        write_u32(&mut rec[80..84], p.sc_off);
        write_u32(&mut rec[84..88], p.su_off);
        write_u32(&mut rec[88..92], p.sv_off);
        write_u32(&mut rec[92..96], it.snr_db.to_bits());
        write_u64(&mut rec[96..104], p.w_off);
        write_u64(&mut rec[104..112], p.w_cnt);
        write_u64(&mut rec[112..120], p.w_hash);
        let bm = p.rel_bm.map_or(0, |rb| bm_sec + rb);
        write_u64(&mut rec[120..128], bm);
    }
    let at = off_scales as usize;
    buf[at..at + sc_all.len()].copy_from_slice(&sc_all);
    let at = off_su_sv as usize;
    buf[at..at + susv_all.len()].copy_from_slice(&susv_all);
    if !bm_all.is_empty() {
        let at = bm_sec as usize;
        buf[at..at + bm_all.len()].copy_from_slice(&bm_all);
    }
    let at = off_weights as usize;
    buf[at..at + w_all.len()].copy_from_slice(&w_all);

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|_| Error::Io)?;
        }
    }
    let tmp = format!("{}.tmp", out_path.display());
    {
        use std::io::Write;
        let mut f = std::fs::File::create(&tmp).map_err(|_| Error::Io)?;
        if f.write_all(&buf).is_err() {
            let _ = std::fs::remove_file(&tmp);
            return Err(Error::Io);
        }
    }
    if std::fs::rename(&tmp, out_path).is_err() {
        let _ = std::fs::remove_file(&tmp);
        return Err(Error::Io);
    }
    Ok(total_size)
}

/// Upstream: `pull_tfq5_manifest.zig:384  pub fn align8`.
#[must_use]
pub fn align8(n: u64) -> u64 {
    (n + 7) & !7u64
}

/// Upstream: `pull_tfq5_manifest.zig:387  pub fn align16k`.
#[must_use]
pub fn align16k(n: u64) -> u64 {
    (n + ALIGN_16K - 1) & !(ALIGN_16K - 1)
}

fn write_u32(dst: &mut [u8], v: u32) {
    dst[..4].copy_from_slice(&v.to_le_bytes());
}

fn write_u64(dst: &mut [u8], v: u64) {
    dst[..8].copy_from_slice(&v.to_le_bytes());
}

fn parse_hex64(s: &str) -> Result<u64, Error> {
    let clean = s
        .strip_prefix("0x")
        .or_else(|| s.strip_prefix("0X"))
        .unwrap_or(s);
    u64::from_str_radix(clean, 16).map_err(|_| Error::InvalidTfq5Manifest)
}

fn parse_opt_hex64(v: Option<&Value>) -> Result<Option<u64>, Error> {
    match v {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(parse_hex64(s)?)),
        Some(value) => Ok(Some(as_u64(value).ok_or(Error::InvalidTfq5Manifest)?)),
    }
}

fn parse_hex_array(v: Option<&Value>) -> Result<Vec<u64>, Error> {
    match v {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for it in items {
                out.push(
                    parse_opt_hex64(Some(it))?.ok_or(Error::InvalidTfq5Manifest)?,
                );
            }
            Ok(out)
        }
        Some(_) => Err(Error::InvalidTfq5Manifest),
    }
}
