//! The gates every Qwen3 GPU check shares, GPU-free: the oracle's pins and
//! references, the batching and the bar.
//!
//! Port of `zig/src/families/qwen3/checks.zig` (386 lines, host logic).

use std::path::Path;

use serde_json::Value;
use sha2::{Digest, Sha256};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    ReferenceMismatch,
    IncompleteReference,
    UnpinnedReference,
    InputPastWindow,
    Io,
    BadHex,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::ReferenceMismatch => "ReferenceMismatch",
            Error::IncompleteReference => "IncompleteReference",
            Error::UnpinnedReference => "UnpinnedReference",
            Error::InputPastWindow => "InputPastWindow",
            Error::Io => "Io",
            Error::BadHex => "BadHex",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// Upstream: `checks.zig  pub fn widen`.
#[must_use]
pub fn widen(bits: u16) -> f64 {
    f64::from(f32::from_bits(u32::from(bits) << 16))
}

/// Upstream: `checks.zig  pub fn readJson`.
pub fn read_json(path: &Path) -> Result<Value, Error> {
    let bytes = std::fs::read_to_string(path).map_err(|_| Error::Io)?;
    serde_json::from_str(&bytes).map_err(|_| Error::IncompleteReference)
}

/// Upstream: `checks.zig  pub fn idsOf`.
pub fn ids_of(v: &Value) -> Result<Vec<i32>, Error> {
    let items = v.as_array().ok_or(Error::IncompleteReference)?;
    items
        .iter()
        .map(|x| i32::try_from(x.as_i64().ok_or(Error::IncompleteReference)?).map_err(|_| Error::IncompleteReference))
        .collect()
}

/// Upstream: `checks.zig  pub fn tokensOf`.
pub fn tokens_of(v: &Value) -> Result<Vec<u32>, Error> {
    let items = v.as_array().ok_or(Error::IncompleteReference)?;
    items
        .iter()
        .map(|x| u32::try_from(x.as_i64().ok_or(Error::IncompleteReference)?).map_err(|_| Error::IncompleteReference))
        .collect()
}

/// Upstream: `checks.zig  pub fn number`.
#[must_use]
pub fn number(v: &Value) -> f64 {
    v.as_f64().unwrap_or(f64::NAN)
}

/// Upstream: `checks.zig  pub fn cosine`.
#[must_use]
pub fn cosine(x: &[f64], y: &[f64]) -> f64 {
    let mut xy = 0.0;
    let mut xx = 0.0;
    let mut yy = 0.0;
    for (p, q) in x.iter().zip(y) {
        xy += p * q;
        xx += p * p;
        yy += q * q;
    }
    xy / (xx * yy).sqrt()
}

pub const EMBED_REVISION: &str = "1d8ad4ca9b3dd8059ad90a75d4983776a23d44af";
pub const TRANSFORMERS_TREE: &str = "b08cead6d1b841ef9723106a81a92ec37d67aff3e43a198e56b7dc76538d377b";

/// One fidelity input as the oracle's INPUTS pins it.
#[derive(Clone, Copy, Debug)]
pub struct InputPin {
    pub tokens: usize,
    pub text: &'static str,
    pub ids: &'static str,
}

/// The card's 4 inputs, then 5 long inputs of 2K to 32K tokens cut from pinned files.
pub const EMBED_INPUTS: [InputPin; 9] = [
    InputPin { tokens: 27, text: "b11f8d3ae64c3c7029275c5d8d82172ef31a9a354223c12845b61047a0c972e8", ids: "3c1537f6fc0a496f2b68c1aaa38484d8a82030338ae52bbd955b45b50c9efc24" },
    InputPin { tokens: 23, text: "bd6e4e8bb1b5c2e15db6003175c53f084690aeb6c09b34f1808161ef3353d524", ids: "a08f60368f1da49a05dd929f406c503bcd0864ee464f25807866753bffe3062c" },
    InputPin { tokens: 8, text: "b6d0a6ed3a94d5e532ae83127502407102e51342d1db011caf4c5b9808a1e131", ids: "c1e33d8973efc767e95f15a7b31af3c68eccc5ca89e0c2648f5337fec3c8f2c6" },
    InputPin { tokens: 31, text: "ba5bd6b5de9d9f827336e76d982b5dbae8aa3cc075c115f57405ba370bba8dbc", ids: "4bd9685251a5e3587a645c0bf96dbc76ca70998073523b5537a1513c15f4c8ea" },
    InputPin { tokens: 2044, text: "f60c57fd5911f2c10704c555aef3a6e38543afa78604385ad5d8dde87050e0ff", ids: "e10c109c63916e2cacd0143d8295fa5fa449c9eb09b7d3126405bfec9a6c9d92" },
    InputPin { tokens: 4043, text: "93c6978d85521f7b15d47dfedd386b72f063fd25ea5ada5ccf38fefdc88e7766", ids: "a87db7cfe361a40e15c9b209796f6260bfb74017bc1e897e6e5be3d1a557cdbf" },
    InputPin { tokens: 8177, text: "3f5c76527fb4d032b31c827e5ec4d171a9feb94e7ab2ab96341028b1dd412505", ids: "17c5b8a1cb0f288b40b9810549881b901eea58c83edb6e6d1b89ac1beab603eb" },
    InputPin { tokens: 16383, text: "c0a043846083a03ec205a34af84d7b1053a8d1a4ea4f3d3c028bb4c048ef1366", ids: "528fda3905d2fc0340f8d5ca34f4bd91703613d76b40e5ac0835fab641acf173" },
    InputPin { tokens: 32759, text: "009256a9df975a6f67e5984760078c1dbcb0bd0b9aefbce0bdb8373ebd386dd7", ids: "1dfcec470654b993960be543f8e84c461bc28d743aa5a50ee63bd81a9b8e15a8" },
];

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Refuses references whose texts and token IDs are not exactly the pinned inputs, in order.
///
/// Upstream: `checks.zig  pub fn checkInputs`.
pub fn check_inputs(reference: &Value, pins: &[InputPin]) -> Result<(), Error> {
    let Some(obj) = reference.as_object() else {
        return Err(Error::IncompleteReference);
    };
    let texts = obj.get("texts").ok_or(Error::IncompleteReference)?;
    let ids = obj.get("ids").ok_or(Error::IncompleteReference)?;
    let (Some(texts), Some(ids)) = (texts.as_array(), ids.as_array()) else {
        return Err(Error::ReferenceMismatch);
    };
    if texts.len() != pins.len() || ids.len() != pins.len() {
        return Err(Error::ReferenceMismatch);
    }
    for ((x, one), pin) in texts.iter().zip(ids).zip(pins) {
        let Some(s) = x.as_str() else {
            return Err(Error::ReferenceMismatch);
        };
        let Some(items) = one.as_array() else {
            return Err(Error::ReferenceMismatch);
        };
        if items.len() != pin.tokens {
            return Err(Error::ReferenceMismatch);
        }
        let mut h = Sha256::new();
        for id in items {
            let Some(n) = id.as_i64() else {
                return Err(Error::ReferenceMismatch);
            };
            if !(0..=i64::from(u32::MAX)).contains(&n) {
                return Err(Error::ReferenceMismatch);
            }
            h.update((n as u32).to_le_bytes());
        }
        if hex(&h.finalize()) != pin.ids {
            return Err(Error::ReferenceMismatch);
        }
        if hex(&Sha256::digest(s.as_bytes())) != pin.text {
            return Err(Error::ReferenceMismatch);
        }
    }
    Ok(())
}

/// Upstream: `checks.zig  pub fn text`.
#[must_use]
pub fn text<'a>(v: &'a Value, key: &str) -> Option<&'a str> {
    v.as_object()?.get(key)?.as_str()
}

/// Upstream: `checks.zig  pub fn same`.
pub fn same(expected: &str, got: Option<&str>) -> Result<(), Error> {
    if got != Some(expected) {
        return Err(Error::ReferenceMismatch);
    }
    Ok(())
}

/// Upstream: `checks.zig  pub fn jsonEqual`.
#[must_use]
pub fn json_equal(p: &Value, q: &Value) -> bool {
    match (p, q) {
        (Value::String(x), Value::String(y)) => x == y,
        (Value::Number(x), Value::Number(y)) => match (x.as_i64(), y.as_i64()) {
            (Some(a), Some(b)) => a == b,
            _ => false,
        },
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(a, b)| json_equal(a, b))
        }
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len()
                && x.iter()
                    .all(|(k, v)| y.get(k).is_some_and(|w| json_equal(v, w)))
        }
        _ => false,
    }
}

/// Refuses, before any GPU work, references that are not the fp32 target and BF16 bar of the same pinned inputs.
///
/// Upstream: `checks.zig  pub fn checkReferences`.
pub fn check_references(reference: &Value, bar: &Value) -> Result<(), Error> {
    same("float32", text(reference, "dtype"))?;
    same("bfloat16", text(bar, "dtype"))?;
    for r in [reference, bar] {
        let pins = r.as_object().and_then(|o| o.get("pins")).ok_or(Error::UnpinnedReference)?;
        let pobj = pins.as_object().ok_or(Error::UnpinnedReference)?;
        let get = |k: &str| pobj.get(k);
        same("Qwen/Qwen3-Embedding-8B", get("repo").and_then(Value::as_str))?;
        same(EMBED_REVISION, get("revision").and_then(Value::as_str))?;
        same("5.22.1", get("transformers").and_then(Value::as_str))?;
        same(TRANSFORMERS_TREE, get("transformers_tree").and_then(Value::as_str))?;
        for key in ["checkpoint", "weights", "library"] {
            let files = pobj
                .get(key)
                .and_then(Value::as_object)
                .ok_or(Error::UnpinnedReference)?;
            if files.is_empty() {
                return Err(Error::UnpinnedReference);
            }
            for hash in files.values() {
                if hash.as_str().is_none_or(|s| s.len() != 64) {
                    return Err(Error::UnpinnedReference);
                }
            }
        }
    }
    let rp = reference.as_object().unwrap().get("pins").unwrap();
    let bp = bar.as_object().unwrap().get("pins").unwrap();
    if !json_equal(rp, bp) {
        return Err(Error::ReferenceMismatch);
    }
    for key in ["texts", "ids"] {
        let x = reference.as_object().unwrap().get(key).ok_or(Error::IncompleteReference)?;
        let y = bar.as_object().unwrap().get(key).ok_or(Error::IncompleteReference)?;
        let (Some(xs), Some(ys)) = (x.as_array(), y.as_array()) else {
            return Err(Error::ReferenceMismatch);
        };
        if xs.len() != ys.len() {
            return Err(Error::ReferenceMismatch);
        }
        for (p, q) in xs.iter().zip(ys) {
            if !json_equal(p, q) {
                return Err(Error::ReferenceMismatch);
            }
        }
    }
    for r in [reference, bar] {
        let vectors = r
            .as_object()
            .and_then(|o| o.get("vectors"))
            .and_then(Value::as_array)
            .ok_or(Error::IncompleteReference)?;
        for v in vectors {
            let items = v.as_array().ok_or(Error::ReferenceMismatch)?;
            let mut square = 0.0f64;
            for x in items {
                let f = number(x);
                if !f.is_finite() {
                    return Err(Error::ReferenceMismatch);
                }
                square += f * f;
            }
            if square.is_nan() || square <= 0.0 {
                return Err(Error::ReferenceMismatch);
            }
        }
    }
    Ok(())
}

/// The SHA256 of a file, as lowercase hex.
///
/// Upstream: `checks.zig  pub fn fileSha256`.
pub fn file_sha256(path: &Path) -> Result<String, Error> {
    let bytes = std::fs::read(path).map_err(|_| Error::Io)?;
    Ok(hex(&Sha256::digest(&bytes)))
}

/// The references' pinned files are the checkpoint the test loads.
///
/// Upstream: `checks.zig  pub fn checkFiles`.
pub fn check_files(dir: &Path, pins: &Value) -> Result<(), Error> {
    let pobj = pins.as_object().ok_or(Error::UnpinnedReference)?;
    for key in ["checkpoint", "weights"] {
        let files = pobj
            .get(key)
            .and_then(Value::as_object)
            .ok_or(Error::UnpinnedReference)?;
        for (name, hash) in files {
            let got = file_sha256(&dir.join(name))?;
            if Some(got.as_str()) != hash.as_str() {
                return Err(Error::ReferenceMismatch);
            }
        }
    }
    let index = read_json(&dir.join("model.safetensors.index.json"))?;
    let shards = index
        .as_object()
        .and_then(|o| o.get("weight_map"))
        .and_then(Value::as_object)
        .ok_or(Error::ReferenceMismatch)?;
    let weights = pobj
        .get("weights")
        .and_then(Value::as_object)
        .ok_or(Error::UnpinnedReference)?;
    for file in shards.values() {
        let Some(name) = file.as_str() else {
            return Err(Error::ReferenceMismatch);
        };
        if !weights.contains_key(name) {
            return Err(Error::ReferenceMismatch);
        }
    }
    if !pobj
        .get("checkpoint")
        .and_then(Value::as_object)
        .is_some_and(|c| c.contains_key("model.safetensors.index.json"))
    {
        return Err(Error::ReferenceMismatch);
    }
    Ok(())
}

/// The oracle's requests: consecutive inputs, at most 128 and `window` tokens in all.
///
/// Upstream: `checks.zig  pub fn groupEnds`.
pub fn group_ends(lengths: &[usize], window: usize) -> Result<Vec<usize>, Error> {
    let mut out = Vec::new();
    let mut used = 0usize;
    let mut count = 0usize;
    for (i, &n) in lengths.iter().enumerate() {
        if n > window {
            return Err(Error::InputPastWindow);
        }
        if count > 0 && (used + n > window || count == 128) {
            out.push(i);
            used = 0;
            count = 0;
        }
        used += n;
        count += 1;
    }
    out.push(lengths.len());
    Ok(out)
}

/// `x` in [1e-20, 10) rounded up to two significant digits.
///
/// Upstream: `checks.zig  pub fn roundUp`.
#[must_use]
pub fn round_up(x: f64) -> f64 {
    let mut scale = 1.0f64;
    let k = 1i32 - (x.log10().floor() as i32);
    for _ in 0..k.max(0) {
        scale *= 10.0;
    }
    let mut up = (x * scale).ceil();
    while (up - 1.0) / scale >= x {
        up -= 1.0;
    }
    while up / scale < x {
        up += 1.0;
    }
    up / scale
}
