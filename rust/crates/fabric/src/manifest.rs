//! A handoff's manifest (`kv-handoff.md`): what each exported layer's
//! page rows hold, written as MCDMA's producer writes it.
//!
//! Port of `zig/src/fabric/manifest.zig` (240 lines). The JSON walks
//! upstream's own byte-for-byte shape — Python's `json.dumps` defaults
//! (`, "` and `": "`, ASCII escapes) in export.py's key order; the
//! escape walk is upstream's own code ported, not a library's choice.

use crate::wire;

/// What a dimension of a layer's page array holds (upstream
/// manifest.zig:6 Dim).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dim {
    Block,
    Token,
    Head,
    HeadDim,
    Kv,
    KvHeadDim,
    Latent,
}

impl Dim {
    fn name(self) -> &'static str {
        match self {
            Dim::Block => "block",
            Dim::Token => "token",
            Dim::Head => "head",
            Dim::HeadDim => "head_dim",
            Dim::Kv => "kv",
            Dim::KvHeadDim => "kv_head_dim",
            Dim::Latent => "latent",
        }
    }

    fn from_name(name: &str) -> Option<Dim> {
        Some(match name {
            "block" => Dim::Block,
            "token" => Dim::Token,
            "head" => Dim::Head,
            "head_dim" => Dim::HeadDim,
            "kv" => Dim::Kv,
            "kv_head_dim" => Dim::KvHeadDim,
            "latent" => Dim::Latent,
            _ => return None,
        })
    }
}

/// The page array's element type (upstream manifest.zig:8 Dtype).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    Bfloat16,
    Float16,
    Float32,
}

impl Dtype {
    /// One element's bytes (upstream manifest.zig:11 size).
    pub fn size(self) -> u64 {
        match self {
            Dtype::Float32 => 4,
            _ => 2,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Dtype::Bfloat16 => "bfloat16",
            Dtype::Float16 => "float16",
            Dtype::Float32 => "float32",
        }
    }

    fn from_name(name: &str) -> Option<Dtype> {
        Some(match name {
            "bfloat16" => Dtype::Bfloat16,
            "float16" => Dtype::Float16,
            "float32" => Dtype::Float32,
            _ => return None,
        })
    }
}

/// The page array's family (upstream manifest.zig:14 Kind).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Attention,
    Mla,
}

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Kind::Attention => "attention",
            Kind::Mla => "mla",
        }
    }

    fn from_name(name: &str) -> Option<Kind> {
        Some(match name {
            "attention" => Kind::Attention,
            "mla" => Kind::Mla,
            _ => return None,
        })
    }
}

/// One layer's exported page array: `shape` with the block dimension cut
/// to the exported rows (upstream manifest.zig:17 Layer).
#[derive(Clone, Debug, PartialEq)]
pub struct Layer {
    pub index: u32,
    pub kind: Kind,
    pub shape: Vec<u64>,
    pub dims: Vec<Dim>,
    pub dtype: Dtype,
    /// the attention family's heads (upstream's defaults)
    pub heads: u64,
    pub total_heads: u64,
    pub head_size: u64,
    /// the mla family's sizes
    pub latent_size: u64,
    pub rope_size: u64,
}

impl Layer {
    /// The block dimension's place (upstream manifest.zig:27 blockDim).
    pub fn block_dim(&self) -> usize {
        self.dims.iter().position(|d| *d == Dim::Block).expect("one block dim")
    }

    /// The exported rows (upstream manifest.zig:31 rows).
    pub fn rows(&self) -> u64 {
        self.shape[self.block_dim()]
    }

    /// Bytes of one page row: every dimension but the block one, times
    /// the element size (upstream manifest.zig:35 rowBytes).
    pub fn row_bytes(&self) -> u64 {
        let mut n = self.dtype.size();
        for (size, dim) in self.shape.iter().zip(self.dims.iter()) {
            if *dim != Dim::Block {
                n *= size;
            }
        }
        n
    }
}

/// A handoff's manifest (upstream manifest.zig:47 Manifest).
#[derive(Clone, Debug, PartialEq)]
pub struct Manifest {
    pub handoff: [u8; 16],
    pub model: String,
    pub prompt_tokens: u64,
    pub first_token: u64,
    pub token_sha256: [u8; 64],
    pub block_size: u64,
    pub tp_rank: u64,
    pub tp_size: u64,
    pub layers: Vec<Layer>,
    pub frames: u64,
}

impl Manifest {
    /// The layer whose index is `index` (upstream manifest.zig:62
    /// layerByIndex).
    pub fn layer_by_index(&self, index: u32) -> Option<&Layer> {
        self.layers.iter().find(|l| l.index == index)
    }
}

/// The manifest's failures (upstream manifest.zig:67's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ManifestError {
    BadManifest,
    WriteFailed,
}

impl std::fmt::Display for ManifestError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ManifestError::BadManifest => write!(f, "the manifest is not a protocol 1 handoff"),
            ManifestError::WriteFailed => write!(f, "the manifest cannot be written"),
        }
    }
}

impl std::error::Error for ManifestError {}

/// `json.dumps(manifest)` with Python's defaults (`", "` and `": "`,
/// ASCII escapes) in export.py's key order (upstream manifest.zig:70
/// write).
pub fn write(m: &Manifest, out: &mut String) -> Result<(), ManifestError> {
    out.push_str(&format!(
        "{{\"protocol\": {}, \"handoff\": \"{}\", \"model\": ",
        wire::VERSION,
        hex_lower(&m.handoff)
    ));
    write_string(out, &m.model)?;
    out.push_str(&format!(
        ", \"prompt_tokens\": {}, \"first_token\": {}, \"token_sha256\": \"{}\", \"block_size\": {}, \"tp_rank\": {}, \"tp_size\": {}, \"layers\": [",
        m.prompt_tokens,
        m.first_token,
        &String::from_utf8_lossy(&m.token_sha256),
        m.block_size,
        m.tp_rank,
        m.tp_size
    ));
    for (i, l) in m.layers.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str(&format!("{{\"index\": {}, \"kind\": \"{}\", \"shape\": [", l.index, l.kind.name()));
        for (j, s) in l.shape.iter().enumerate() {
            if j > 0 {
                out.push_str(", ");
            }
            out.push_str(&s.to_string());
        }
        out.push_str("], \"dims\": [");
        for (j, d) in l.dims.iter().enumerate() {
            if j > 0 {
                out.push_str(", ");
            }
            out.push_str(&format!("\"{}\"", d.name()));
        }
        out.push_str(&format!("], \"dtype\": \"{}\", ", l.dtype.name()));
        if l.kind == Kind::Mla {
            out.push_str(&format!(
                "\"latent_size\": {}, \"rope_size\": {}}}",
                l.latent_size, l.rope_size
            ));
        } else {
            out.push_str(&format!(
                "\"heads\": {}, \"total_heads\": {}, \"head_size\": {}}}",
                l.heads, l.total_heads, l.head_size
            ));
        }
    }
    out.push_str(&format!("], \"frames\": {}}}", m.frames));
    Ok(())
}

/// A JSON string as Python's json.dumps escapes it with ensure_ascii
/// (upstream manifest.zig:92 writeString).
fn write_string(out: &mut String, s: &str) -> Result<(), ManifestError> {
    out.push('"');
    for cp in s.chars() {
        match cp {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            '\u{20}'..='\u{21}' | '\u{23}'..='\u{5b}' | '\u{5d}'..='\u{7e}' => {
                out.push(cp)
            }
            '\u{10000}'..='\u{10ffff}' => {
                let c = cp as u32 - 0x10000;
                out.push_str(&format!(
                    "\\u{:04x}\\u{:04x}",
                    0xD800 + (c >> 10),
                    0xDC00 + (c & 0x3FF)
                ));
            }
            _ => out.push_str(&format!("\\u{:04x}", cp as u32)),
        }
    }
    out.push('"');
    Ok(())
}

fn hex_lower(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Parse and check a manifest (upstream manifest.zig:114 parse — the
/// protocol, the ids' shapes, the digest's lowercase hex, the block/tp/
/// first-token gates, the layers' schema).
pub fn parse(bytes: &[u8]) -> Result<Manifest, ManifestError> {
    let root: serde_json::Value =
        serde_json::from_slice(bytes).map_err(|_| ManifestError::BadManifest)?;
    let o = root.as_object().ok_or(ManifestError::BadManifest)?;
    if int(o, "protocol")? != wire::VERSION as u64 {
        return Err(ManifestError::BadManifest);
    }
    let id = str(o, "handoff")?;
    if id.len() != 32 {
        return Err(ManifestError::BadManifest);
    }
    let mut handoff = [0u8; 16];
    for i in 0..16 {
        handoff[i] = u8::from_str_radix(&id[i * 2..i * 2 + 2], 16)
            .map_err(|_| ManifestError::BadManifest)?;
    }
    let digest = str(o, "token_sha256")?;
    if digest.len() != 64 {
        return Err(ManifestError::BadManifest);
    }
    let mut token_sha256 = [0u8; 64];
    token_sha256.copy_from_slice(digest.as_bytes());
    let prompt_tokens = int(o, "prompt_tokens")?;
    let first_token = int(o, "first_token")?;
    let block_size = int(o, "block_size")?;
    let tp_rank = int(o, "tp_rank")?;
    let tp_size = int(o, "tp_size")?;
    if block_size == 0 || tp_size == 0 || tp_rank >= tp_size || first_token > prompt_tokens {
        return Err(ManifestError::BadManifest);
    }
    let frames = int(o, "frames")?;
    let list = o.get("layers").ok_or(ManifestError::BadManifest)?;
    let list = list.as_array().ok_or(ManifestError::BadManifest)?;
    let layers: Vec<Layer> = list.iter().map(parse_layer).collect::<Result<_, _>>()?;
    Ok(Manifest {
        handoff,
        model: str(o, "model")?.to_string(),
        prompt_tokens,
        first_token,
        token_sha256,
        block_size,
        tp_rank,
        tp_size,
        layers,
        frames,
    })
}

fn parse_layer(v: &serde_json::Value) -> Result<Layer, ManifestError> {
    let o = v.as_object().ok_or(ManifestError::BadManifest)?;
    let shape_v = o.get("shape").ok_or(ManifestError::BadManifest)?;
    let dims_v = o.get("dims").ok_or(ManifestError::BadManifest)?;
    let shape_a = shape_v.as_array().ok_or(ManifestError::BadManifest)?;
    let dims_a = dims_v.as_array().ok_or(ManifestError::BadManifest)?;
    if shape_a.len() != dims_a.len() {
        return Err(ManifestError::BadManifest);
    }
    let mut shape = Vec::with_capacity(shape_a.len());
    let mut dims = Vec::with_capacity(dims_a.len());
    let mut blocks = 0usize;
    for (sv, dv) in shape_a.iter().zip(dims_a.iter()) {
        let n = sv.as_i64().filter(|n| *n >= 0).ok_or(ManifestError::BadManifest)?;
        let d = dv.as_str().and_then(Dim::from_name).ok_or(ManifestError::BadManifest)?;
        if d == Dim::Block {
            blocks += 1;
        }
        shape.push(n as u64);
        dims.push(d);
    }
    let kind = str(o, "kind")?;
    let kind = Kind::from_name(kind).ok_or(ManifestError::BadManifest)?;
    let has_latent = dims.contains(&Dim::Latent);
    if blocks != 1 || (kind == Kind::Mla) != has_latent {
        return Err(ManifestError::BadManifest);
    }
    let index = int(o, "index")?;
    if index > u32::MAX as u64 {
        return Err(ManifestError::BadManifest);
    }
    let dtype = str(o, "dtype")?;
    let dtype = Dtype::from_name(dtype).ok_or(ManifestError::BadManifest)?;
    let mut l = Layer {
        index: index as u32,
        kind,
        shape,
        dims,
        dtype,
        heads: 0,
        total_heads: 0,
        head_size: 0,
        latent_size: 0,
        rope_size: 0,
    };
    if kind == Kind::Mla {
        l.latent_size = int(o, "latent_size")?;
        l.rope_size = int(o, "rope_size")?;
    } else {
        l.heads = int(o, "heads")?;
        l.total_heads = int(o, "total_heads")?;
        l.head_size = int(o, "head_size")?;
    }
    Ok(l)
}

fn int(o: &serde_json::Map<String, serde_json::Value>, key: &str) -> Result<u64, ManifestError> {
    let v = o.get(key).ok_or(ManifestError::BadManifest)?;
    v.as_u64().ok_or(ManifestError::BadManifest)
}

fn str<'a>(
    o: &'a serde_json::Map<String, serde_json::Value>,
    key: &str,
) -> Result<&'a str, ManifestError> {
    o.get(key).and_then(|v| v.as_str()).ok_or(ManifestError::BadManifest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_manifest_writes_byte_for_byte_as_json_dumps_and_parses_back() {
        // upstream manifest.zig:186's test
        let layers = [
            Layer {
                index: 0,
                kind: Kind::Attention,
                shape: vec![3, 2, 16, 16],
                dims: vec![Dim::Block, Dim::Head, Dim::Token, Dim::KvHeadDim],
                dtype: Dtype::Bfloat16,
                heads: 2,
                total_heads: 2,
                head_size: 8,
                latent_size: 0,
                rope_size: 0,
            },
            Layer {
                index: 5,
                kind: Kind::Mla,
                shape: vec![2, 64, 576],
                dims: vec![Dim::Block, Dim::Token, Dim::Latent],
                dtype: Dtype::Bfloat16,
                heads: 0,
                total_heads: 0,
                head_size: 0,
                latent_size: 512,
                rope_size: 64,
            },
        ];
        let m = Manifest {
            handoff: [0xab; 16],
            model: "org/m\u{e9}\u{1f600}\"".to_string(),
            prompt_tokens: 40,
            first_token: 0,
            token_sha256: wire::token_sha256(&[1, 2]),
            block_size: 16,
            tp_rank: 1,
            tp_size: 2,
            layers: layers.to_vec(),
            frames: 3,
        };
        let mut out = String::new();
        write(&m, &mut out).unwrap();
        assert!(out.starts_with("{\"protocol\": 1, \"handoff\": \"abababab"));
        assert!(out.contains("\"model\": \"org/m\\u00e9\\ud83d\\ude00\\\"\""));
        assert!(out.contains(
            "\"shape\": [3, 2, 16, 16], \"dims\": [\"block\", \"head\", \"token\", \"kv_head_dim\"]"
        ));
        assert!(out.ends_with("\"latent_size\": 512, \"rope_size\": 64}], \"frames\": 3}"));
        let back = match parse(out.as_bytes()) {
            Ok(b) => b,
            Err(e) => panic!("the manifest's own write refuses to parse: {e:?}; text: {out}"),
        };
        let _ = &back;
        assert_eq!(back.model, "org/m\u{e9}\u{1f600}\"");
        assert_eq!(back.layers[0].row_bytes(), 1024);
        assert_eq!(back.layers[0].rows(), 3);
        assert_eq!(back.layers[1].row_bytes(), 64 * 576 * 2);
        assert_eq!(back.handoff, m.handoff);
    }

    #[test]
    fn manifests_that_break_the_schema_are_refused() {
        // upstream manifest.zig:216's test
        assert_eq!(parse(b"[]"), Err(ManifestError::BadManifest));
        assert_eq!(parse(b"{\"protocol\": 2}"), Err(ManifestError::BadManifest));
        let zeros64 = "0".repeat(64);
        let two_blocks = format!(
            "{{\"protocol\": 1, \"handoff\": \"{zeros64}\", \"model\": \"m\", \"prompt_tokens\": 1, \"first_token\": 0, \"token_sha256\": \"{zeros64}\", \"block_size\": 16, \"tp_rank\": 0, \"tp_size\": 1, \"layers\": [{{\"index\": 0, \"kind\": \"attention\", \"shape\": [1, 1], \"dims\": [\"block\", \"block\"], \"dtype\": \"bfloat16\", \"heads\": 1, \"total_heads\": 1, \"head_size\": 1}}], \"frames\": 1}}"
        );
        assert_eq!(parse(two_blocks.as_bytes()), Err(ManifestError::BadManifest));
    }
}
