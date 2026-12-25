//! Dense Qwen EXLR8 tensor placement shared by the Metal and CUDA adapters; no
//! device allocation occurs here.
//!
//! Port of `zig/src/families/qwen_shared/exlr8_plan.zig` (343 lines).

use serde_json::{Map, Value};
use tensorfold_core::exlr8_shapes::{
    self, ALL, Dims, by_profile, extra_names, linear, mtp_shape, plain_shape, projection,
    vision_shape, width,
};

pub const HIDDEN: usize = exlr8_shapes::HIDDEN;
pub const INTERMEDIATE: usize = exlr8_shapes::INTERMEDIATE;
pub const VOCAB: usize = exlr8_shapes::VOCAB;
pub const LAYERS: usize = exlr8_shapes::LAYERS;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Target,
    Vocab,
    Mtp,
    Vision,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub file: String,
    pub stored: String,
    pub canonical: String,
    pub role: Role,
    pub layer: Option<usize>,
    pub shape: Vec<usize>,
    pub width: u8,
    pub packed_head: bool,
}

impl Entry {
    /// Upstream: `exlr8_plan.zig:20  pub fn matrix`.
    #[must_use]
    pub fn matrix(&self) -> bool {
        self.width != 0 || self.packed_head
    }
}

/// Why a plan refused, with the caller's diagnostic text.
///
/// Upstream: `exlr8_plan.zig:23  pub const Problem`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Problem {
    text: String,
}

impl Problem {
    /// Upstream: `exlr8_plan.zig:27  pub fn text`.
    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Upstream: `exlr8_plan.zig:30  pub fn set`.
    pub fn set(&mut self, file: &str, tensor: &str, reason: &str) {
        let msg = format!("EXLR8 {file}: {tensor}: {reason}");
        if msg.len() <= 512 {
            self.text = msg;
        } else {
            let mut cut = 512;
            while !msg.is_char_boundary(cut) {
                cut -= 1;
            }
            self.text = msg[..cut].to_string();
        }
    }
}

#[derive(Clone, Debug)]
pub struct Plan {
    pub entries: Vec<Entry>,
    pub physical: usize,
    pub matrices: usize,
    pub profile: String,
    pub dims: Dims,
    pub unselected: usize,
}

impl PartialEq for Plan {
    fn eq(&self, other: &Plan) -> bool {
        let a = &self.dims;
        let b = &other.dims;
        self.entries == other.entries
            && self.physical == other.physical
            && self.matrices == other.matrices
            && self.profile == other.profile
            && self.unselected == other.unselected
            && a.hidden == b.hidden
            && a.intermediate == b.intermediate
            && a.layers == b.layers
            && a.linear_heads == b.linear_heads
            && a.qkv == b.qkv
            && a.z == b.z
            && a.q == b.q
            && a.attn_out == b.attn_out
            && a.matrices == b.matrices
            && a.profiles == b.profiles
            && a.widths == b.widths
            && a.text_only == b.text_only
    }
}

impl Plan {
    /// Upstream: `exlr8_plan.zig:44  pub fn find`.
    #[must_use]
    pub fn find(&self, canonical: &str) -> Option<&Entry> {
        self.entries.iter().find(|e| e.canonical == canonical)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanError {
    QwenExlr8Metadata,
    QwenExlr8Shape,
    QwenExlr8MissingTensor,
    QwenExlr8UnknownTensor,
    QwenExlr8Width,
    QwenExlr8Profile,
    QwenExlr8Book,
    QwenExlr8Layers,
    QwenExlr8Experts,
    QwenExlr8File,
    QwenExlr8Version,
    QwenExlr8Geometry,
    QwenExlr8Hash,
    NotQwenExlr8Manifest,
}

impl std::fmt::Display for PlanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            PlanError::QwenExlr8Metadata => "QwenExlr8Metadata",
            PlanError::QwenExlr8Shape => "QwenExlr8Shape",
            PlanError::QwenExlr8MissingTensor => "QwenExlr8MissingTensor",
            PlanError::QwenExlr8UnknownTensor => "QwenExlr8UnknownTensor",
            PlanError::QwenExlr8Width => "QwenExlr8Width",
            PlanError::QwenExlr8Profile => "QwenExlr8Profile",
            PlanError::QwenExlr8Book => "QwenExlr8Book",
            PlanError::QwenExlr8Layers => "QwenExlr8Layers",
            PlanError::QwenExlr8Experts => "QwenExlr8Experts",
            PlanError::QwenExlr8File => "QwenExlr8File",
            PlanError::QwenExlr8Version => "QwenExlr8Version",
            PlanError::QwenExlr8Geometry => "QwenExlr8Geometry",
            PlanError::QwenExlr8Hash => "QwenExlr8Hash",
            PlanError::NotQwenExlr8Manifest => "NotQwenExlr8Manifest",
        })
    }
}

impl std::error::Error for PlanError {}

fn object(v: Option<&Value>) -> Result<&Map<String, Value>, PlanError> {
    match v {
        Some(Value::Object(o)) => Ok(o),
        _ => Err(PlanError::QwenExlr8Metadata),
    }
}

fn string(v: Option<&Value>) -> Result<&str, PlanError> {
    match v {
        Some(Value::String(s)) => Ok(s),
        _ => Err(PlanError::QwenExlr8Metadata),
    }
}

fn shape(t: &Value) -> Result<Vec<usize>, PlanError> {
    let o = object(Some(t))?;
    let ar = o.get("shape").ok_or(PlanError::QwenExlr8Shape)?;
    let Value::Array(items) = ar else {
        return Err(PlanError::QwenExlr8Shape);
    };
    if items.is_empty() || items.len() > 5 {
        return Err(PlanError::QwenExlr8Shape);
    }
    let mut dims = Vec::with_capacity(items.len());
    for item in items {
        let Some(i) = item.as_i64() else {
            return Err(PlanError::QwenExlr8Shape);
        };
        if i <= 0 {
            return Err(PlanError::QwenExlr8Shape);
        }
        dims.push(usize::try_from(i).map_err(|_| PlanError::QwenExlr8Shape)?);
    }
    Ok(dims)
}

fn matches(
    header: &Map<String, Value>,
    name: &str,
    dtype: &str,
    dims: &[usize],
    why: &mut Problem,
    file: &str,
) -> Result<(), PlanError> {
    let Some(t) = header.get(name) else {
        why.set(file, name, "missing tensor");
        return Err(PlanError::QwenExlr8MissingTensor);
    };
    let actual_shape = match shape(t) {
        Ok(s) => s,
        Err(e) => {
            why.set(file, name, "malformed shape");
            return Err(e);
        }
    };
    let actual_dtype = match object(Some(t)).and_then(|o| string(o.get("dtype"))) {
        Ok(s) => s,
        Err(e) => {
            why.set(file, name, "missing dtype");
            return Err(e);
        }
    };
    if actual_dtype != dtype || actual_shape != dims {
        why.set(file, name, "dtype or shape");
        return Err(PlanError::QwenExlr8Shape);
    }
    Ok(())
}

struct Builder<'a> {
    why: &'a mut Problem,
    entries: Vec<Entry>,
    physical: usize,
    matrices: usize,
    unselected: usize,
}

impl Builder<'_> {
    fn plain(
        &mut self,
        d: Dims,
        file: &str,
        name: &str,
        h: &Map<String, Value>,
        role: Role,
        layer: Option<usize>,
    ) -> Result<(), PlanError> {
        let dims = match role {
            Role::Target => plain_shape(d, name, layer.expect("target layer")),
            Role::Vocab => {
                if name == "lm_head.weight" || name == "model.language_model.embed_tokens.weight" {
                    Some(vec![VOCAB, d.hidden])
                } else if name == "model.language_model.norm.weight" {
                    Some(vec![d.hidden])
                } else {
                    None
                }
            }
            Role::Mtp => mtp_shape(d, name),
            Role::Vision => vision_shape(d, name),
        };
        let Some(dims) = dims else {
            self.why.set(file, name, "no family slot");
            return Err(PlanError::QwenExlr8UnknownTensor);
        };
        matches(h, name, "BF16", &dims, self.why, file)?;
        let canonical = match role {
            Role::Target => format!("model.layers.{}.{name}", layer.expect("target layer")),
            Role::Vocab if name.starts_with("model.language_model.") => {
                format!("model.{}", &name[21..])
            }
            _ => name.to_string(),
        };
        self.entries.push(Entry {
            file: file.to_string(),
            stored: name.to_string(),
            canonical,
            role,
            layer,
            shape: dims,
            width: 0,
            packed_head: false,
        });
        self.physical += 1;
        Ok(())
    }

    fn head(
        &mut self,
        d: Dims,
        file: &str,
        h: &Map<String, Value>,
        consumed: &mut std::collections::HashSet<String>,
    ) -> Result<(), PlanError> {
        let names = ["lm_head.record", "lm_head.q4", "lm_head.s4"];
        let dims: [Vec<usize>; 3] = [
            vec![8],
            vec![VOCAB, d.hidden / 2],
            vec![VOCAB, d.hidden / 32],
        ];
        for ((name, shape_), dtype) in names
            .into_iter()
            .zip(dims.iter())
            .zip(["I64", "U8", "F16"])
        {
            matches(h, name, dtype, shape_, self.why, file)?;
            consumed.insert(name.to_string());
        }
        self.entries.push(Entry {
            file: file.to_string(),
            stored: "lm_head".to_string(),
            canonical: "lm_head.weight".to_string(),
            role: Role::Vocab,
            layer: None,
            shape: vec![VOCAB, d.hidden],
            width: 0,
            packed_head: true,
        });
        self.physical += 3;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn matrix(
        &mut self,
        d: Dims,
        file: &str,
        base: &str,
        h: &Map<String, Value>,
        widths: &Map<String, Value>,
        layer: usize,
        consumed: &mut std::collections::HashSet<String>,
    ) -> Result<(), PlanError> {
        let dot = base.rfind('.').ok_or(PlanError::QwenExlr8Width)?;
        let module = &base[..dot];
        let Some(dims) = projection(d, module, layer) else {
            self.why.set(file, base, "no projection slot");
            return Err(PlanError::QwenExlr8UnknownTensor);
        };
        let Some(kv) = widths.get(module) else {
            self.why.set(file, base, "missing profile selection");
            return Err(PlanError::QwenExlr8Profile);
        };
        let Some(k) = kv.as_i64() else {
            self.why.set(file, base, "unsupported profile width");
            return Err(PlanError::QwenExlr8Width);
        };
        if !width(d, k) {
            self.why.set(file, base, "unsupported profile width");
            return Err(PlanError::QwenExlr8Width);
        }
        let suffix = format!("k{k}");
        let mut stored = k;
        if base[dot + 1..] != suffix {
            // another stored width of a selected matrix: header-checked at its own width, then never read
            let chosen = format!("{module}.{suffix}.record");
            let other = stored_width(&base[dot + 1..]);
            if !h.contains_key(&chosen) || other.is_none() || !width(d, other.unwrap_or(0)) {
                self.why.set(file, base, "profile selects another width");
                return Err(PlanError::QwenExlr8Width);
            }
            stored = other.unwrap_or(0);
        }
        let data_name = format!("{base}.trellis.pmcgx");
        let Some(data) = h.get(&data_name) else {
            self.why.set(file, &data_name, "missing pmcgx bytes");
            return Err(PlanError::QwenExlr8Book);
        };
        let data_shape = shape(data)?;
        let n = dims[0];
        let kdim = dims[1];
        if data_shape.len() != 2
            || (data_shape[0] != n / 128 && data_shape[0] != kdim / 128)
            || data_shape[0] * data_shape[1] != n * kdim * stored as usize / 8
        {
            self.why.set(file, base, "trellis entry geometry");
            return Err(PlanError::QwenExlr8Shape);
        }
        let fields = ["record", "checksum", "trellis.pmcgx", "suh", "svh"];
        let dtypes = ["I64", "U64", "U8", "F16", "F16"];
        for (i, field) in fields.iter().enumerate() {
            let name = format!("{base}.{field}");
            let want: Vec<usize> = match i {
                0 => vec![8],
                1 => vec![data_shape[0]],
                2 => data_shape.clone(),
                3 => vec![dims[1]],
                _ => vec![dims[0]],
            };
            matches(h, &name, dtypes[i], &want, self.why, file)?;
            consumed.insert(name);
        }
        if stored != k {
            self.unselected += 1;
            return Ok(());
        }
        self.entries.push(Entry {
            file: file.to_string(),
            stored: base.to_string(),
            canonical: format!("model.layers.{layer}.{module}.weight"),
            role: Role::Target,
            layer: Some(layer),
            shape: dims.to_vec(),
            width: k as u8,
            packed_head: false,
        });
        self.physical += 5;
        self.matrices += 1;
        Ok(())
    }
}

fn stored_width(suffix: &str) -> Option<i64> {
    let rest = suffix.strip_prefix('k')?;
    if rest.is_empty() {
        return None;
    }
    rest.parse::<i64>().ok()
}

fn known_book(d: Dims, book: &str) -> bool {
    d.widths
        .iter()
        .any(|w| format!("k{w} pmcgx") == book)
}

/// Upstream: `exlr8_plan.zig:230  pub fn inspect`.
///
/// # Errors
/// [`PlanError`] with `why` filled for the first refusal.
pub fn inspect(
    headers: &Value,
    manifest: &Value,
    profile: &str,
    why: &mut Problem,
) -> Result<Plan, PlanError> {
    *why = Problem::default();
    let m = object(Some(manifest))?;
    let format = string(m.get("format"))?;
    if format != "exlr8-v2-manifest" && format != "exlr8-v4-manifest" {
        return Err(PlanError::NotQwenExlr8Manifest);
    }
    let release = by_profile(profile);
    if string(m.get("name"))? != profile || release.is_none() {
        why.set("manifest", profile, "unknown profile");
        return Err(PlanError::QwenExlr8Profile);
    }
    let idx = release.expect("checked above");
    inspect_with(ALL[idx], headers, m, profile, why)
}

fn inspect_with(
    d: Dims,
    headers: &Value,
    m: &Map<String, Value>,
    profile: &str,
    why: &mut Problem,
) -> Result<Plan, PlanError> {
    let layers = object(m.get("layers"))?;
    if !layers.is_empty() {
        return Err(PlanError::QwenExlr8Experts);
    }
    if let Some(required) = m.get("requires") {
        let req = object(Some(required))?;
        if let Some(mixing) = req.get("mixing") {
            if string(Some(mixing))? != "none" {
                why.set("manifest", "requires.mixing", "unsupported mixing");
                return Err(PlanError::QwenExlr8Profile);
            }
        }
        if let Some(stores) = req.get("stores") {
            let Value::Array(items) = stores else {
                return Err(PlanError::QwenExlr8Profile);
            };
            if !items.is_empty() {
                why.set("manifest", "requires.stores", "no native expert stores");
                return Err(PlanError::QwenExlr8Profile);
            }
        }
        if let Some(trellis) = req.get("trellis") {
            let Value::Array(items) = trellis else {
                return Err(PlanError::QwenExlr8Profile);
            };
            for item in items {
                let book = string(Some(item))?;
                if !known_book(d, book) {
                    why.set("manifest", book, "unsupported required codebook");
                    return Err(PlanError::QwenExlr8Book);
                }
            }
        }
    }
    let dense = object(m.get("dense"))?;
    if dense.len() != d.layers {
        return Err(PlanError::QwenExlr8Layers);
    }
    let mut b = Builder {
        why,
        entries: Vec::new(),
        physical: 0,
        matrices: 0,
        unselected: 0,
    };
    let catalog = object(Some(headers))?;
    let mut seen = vec![false; d.layers];
    for (path, header) in catalog {
        let mut role = Role::Target;
        let mut layer: Option<usize> = None;
        if path.starts_with("dense/exlr8-dense-") && path.ends_with(".safetensors") {
            let num = &path[18..path.len() - 12];
            let id: usize = num.parse().map_err(|_| PlanError::QwenExlr8File)?;
            if id >= d.layers || seen[id] {
                return Err(PlanError::QwenExlr8Layers);
            }
            seen[id] = true;
            layer = Some(id);
        } else if path == "dense/exlr8-vocab.safetensors" {
            role = Role::Vocab;
        } else if path == "dense/exlr8-extra-mtp.safetensors" {
            role = Role::Mtp;
        } else if path == "dense/exlr8-extra-vision.safetensors" {
            role = Role::Vision;
        } else {
            b.why.set(path, "file", "no family slot");
            return Err(PlanError::QwenExlr8File);
        }
        if d.text_only && (role == Role::Mtp || role == Role::Vision) {
            b.why.set(
                path,
                "file",
                "Tessa text-only release has no extra tensors (FORMAT.md)",
            );
            return Err(PlanError::QwenExlr8File);
        }
        let h = object(Some(header))?;
        let meta = object(h.get("__metadata__"))?;
        let version = string(meta.get("format"))?;
        if version != "exlr8-v2" && version != "exlr8-v4" {
            return Err(PlanError::QwenExlr8Version);
        }
        let n_layers = d.layers.to_string();
        let hidden = d.hidden.to_string();
        let expected_meta = [
            ("hidden_size", hidden.as_str()),
            ("moe_intermediate_size", "0"),
            ("n_routed_experts", "0"),
            ("num_hidden_layers", n_layers.as_str()),
            ("first_moe_layer", n_layers.as_str()),
            ("model", "Qwen3_5ForConditionalGeneration"),
            ("tensor_prefix", "model.language_model.layers."),
        ];
        for (key, want) in expected_meta {
            if string(meta.get(key))? != want {
                b.why.set(path, key, "family metadata mismatch");
                return Err(PlanError::QwenExlr8Geometry);
            }
        }
        let mut consumed = std::collections::HashSet::new();
        if role == Role::Target {
            let layer = layer.expect("target layer");
            let definitions = string(meta.get("codebooks").or_else(|| meta.get("codebook")))?;
            if definitions != "pmcgx V2 L20 0xCBAC1FED 0xBCA14C51, E4M3 rounding" {
                b.why.set(path, "codebooks", "unsupported book");
                return Err(PlanError::QwenExlr8Book);
            }
            let selections = object(dense.get(layer.to_string().as_str()))?;
            let want = if linear(layer) { 6 } else { 7 };
            if selections.len() != want {
                return Err(PlanError::QwenExlr8Profile);
            }
            for name in h.keys() {
                if let Some(base) = name.strip_suffix(".record") {
                    b.matrix(d, path, base, h, selections, layer, &mut consumed)?;
                }
            }
            for (module, v) in selections {
                if projection(d, module, layer).is_none() {
                    b.why.set(path, module, "no projection slot");
                    return Err(PlanError::QwenExlr8UnknownTensor);
                }
                let Some(k) = v.as_i64() else {
                    b.why.set(path, module, "profile width");
                    return Err(PlanError::QwenExlr8Width);
                };
                if !width(d, k) {
                    b.why.set(path, module, "profile width");
                    return Err(PlanError::QwenExlr8Width);
                }
                let record = format!("{module}.k{k}.record");
                if !h.contains_key(&record) {
                    b.why.set(path, &record, "missing tensor");
                    return Err(PlanError::QwenExlr8MissingTensor);
                }
            }
        }
        if role == Role::Target {
            let layer = layer.expect("target layer");
            let names = [
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "linear_attn.A_log",
                "linear_attn.dt_bias",
                "linear_attn.norm.weight",
                "linear_attn.conv1d.weight",
                "linear_attn.in_proj_a.weight",
                "linear_attn.in_proj_b.weight",
                "self_attn.q_norm.weight",
                "self_attn.k_norm.weight",
            ];
            for name in names {
                if let Some(dims) = plain_shape(d, name, layer) {
                    matches(h, name, "BF16", &dims, b.why, path)?;
                }
            }
        }
        if role == Role::Vocab {
            if d.text_only {
                b.head(d, path, h, &mut consumed)?;
            }
            for name in [
                "model.language_model.embed_tokens.weight",
                "model.language_model.norm.weight",
                "lm_head.weight",
            ] {
                if d.text_only && name == "lm_head.weight" {
                    continue;
                }
                if !h.contains_key(name) {
                    b.why.set(path, name, "missing tensor");
                    return Err(PlanError::QwenExlr8MissingTensor);
                }
            }
        }
        if role == Role::Mtp || role == Role::Vision {
            for name in extra_names(role == Role::Mtp) {
                if !h.contains_key(&name) {
                    b.why.set(path, &name, "missing tensor");
                    return Err(PlanError::QwenExlr8MissingTensor);
                }
            }
        }
        let plain_count_before = b.entries.len();
        for name in h.keys() {
            if name == "__metadata__" || name.starts_with("__pad.") || consumed.contains(name) {
                continue;
            }
            b.plain(d, path, name, h, role, layer)?;
        }
        let expected: Option<usize> = match role {
            Role::Mtp => Some(15),
            Role::Vision => Some(333),
            _ => None,
        };
        if let Some(count) = expected {
            if b.entries.len() - plain_count_before != count {
                b.why
                    .set(path, "plain tensors", "missing required family slots");
                return Err(PlanError::QwenExlr8MissingTensor);
            }
        }
    }
    for path in [
        "dense/exlr8-extra-mtp.safetensors",
        "dense/exlr8-extra-vision.safetensors",
        "dense/exlr8-vocab.safetensors",
    ] {
        if d.text_only && path != "dense/exlr8-vocab.safetensors" {
            continue;
        }
        if !catalog.contains_key(path) {
            b.why.set(path, "file", "missing family tensors");
            return Err(PlanError::QwenExlr8MissingTensor);
        }
    }
    for (id, present) in seen.iter().enumerate() {
        if !present {
            b.why.set(
                &format!("dense/exlr8-dense-{id:03}.safetensors"),
                "file",
                "missing layer",
            );
            return Err(PlanError::QwenExlr8Layers);
        }
    }
    if b.matrices != d.matrices {
        return Err(PlanError::QwenExlr8MissingTensor);
    }
    Ok(Plan {
        entries: b.entries,
        physical: b.physical,
        matrices: b.matrices,
        profile: profile.to_string(),
        dims: d,
        unselected: b.unselected,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Port-added: a wrong manifest format or unknown profile refuses with the upstream error names.
    #[test]
    fn port_added_wrong_manifest_format_and_unknown_profile_refuse() {
        let mut why = Problem::default();
        let headers = json!({});
        let bad_format = json!({"format": "exlr8-manifest", "name": "bit235"});
        assert_eq!(
            inspect(&headers, &bad_format, "bit235", &mut why),
            Err(PlanError::NotQwenExlr8Manifest)
        );
        let unknown = json!({"format": "exlr8-v2-manifest", "name": "nope"});
        assert_eq!(
            inspect(&headers, &unknown, "nope", &mut why),
            Err(PlanError::QwenExlr8Profile)
        );
        assert_eq!(why.text(), "EXLR8 manifest: nope: unknown profile");
    }

    /// Port-added: manifest checks refuse native expert layers, mixing and unknown required codebooks.
    #[test]
    fn port_added_manifest_requires_mixing_stores_and_books() {
        let mut why = Problem::default();
        let headers = json!({});
        let experts = json!({
            "format": "exlr8-v2-manifest",
            "name": "bit235",
            "layers": {"0": {}},
        });
        assert_eq!(
            inspect(&headers, &experts, "bit235", &mut why),
            Err(PlanError::QwenExlr8Experts)
        );
        let mixing = json!({
            "format": "exlr8-v2-manifest",
            "name": "bit235",
            "layers": {},
            "requires": {"mixing": "linear"},
        });
        assert_eq!(
            inspect(&headers, &mixing, "bit235", &mut why),
            Err(PlanError::QwenExlr8Profile)
        );
        assert_eq!(
            why.text(),
            "EXLR8 manifest: requires.mixing: unsupported mixing"
        );
        let book = json!({
            "format": "exlr8-v4-manifest",
            "name": "bit235",
            "layers": {},
            "requires": {"trellis": ["k9 pmcgx"]},
        });
        assert_eq!(
            inspect(&headers, &book, "bit235", &mut why),
            Err(PlanError::QwenExlr8Book)
        );
        assert_eq!(
            why.text(),
            "EXLR8 manifest: k9 pmcgx: unsupported required codebook"
        );
        let ok_requires = json!({
            "format": "exlr8-v4-manifest",
            "name": "bit235",
            "layers": {},
            "requires": {"mixing": "none", "stores": [], "trellis": ["k2 pmcgx", "k3 pmcgx"]},
            "dense": {},
        });
        // dense has zero layers, wall clock refused as layer count mismatch
        assert_eq!(
            inspect(&headers, &ok_requires, "bit235", &mut why),
            Err(PlanError::QwenExlr8Layers)
        );
    }

    /// Port-added: entry matrix classification and plan lookup mirror `Entry.matrix` / `Plan.find`.
    #[test]
    fn port_added_entry_matrix_and_plan_find() {
        let e = Entry {
            file: "dense/exlr8-dense-000.safetensors".into(),
            stored: "mlp.gate_proj.k2.record".into(),
            canonical: "model.layers.0.mlp.gate_proj.weight".into(),
            role: Role::Target,
            layer: Some(0),
            shape: vec![17408, 5120],
            width: 2,
            packed_head: false,
        };
        assert!(e.matrix());
        let plain = Entry {
            width: 0,
            packed_head: false,
            ..e.clone()
        };
        assert!(!plain.matrix());
        let head = Entry {
            width: 0,
            packed_head: true,
            ..e.clone()
        };
        assert!(head.matrix());
        let plan = Plan {
            entries: vec![e.clone()],
            physical: 5,
            matrices: 1,
            profile: "bit235".into(),
            dims: ALL[0],
            unselected: 0,
        };
        assert_eq!(plan.find(&e.canonical), Some(&e));
        assert_eq!(plan.find("absent"), None);
    }
}
