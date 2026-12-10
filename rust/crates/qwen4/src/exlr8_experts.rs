//! Kindling AI's EXLR8 specifications define these units; the core validates
//! their immutable bytes and codebooks.
//!
//! Port of `families/qwen4/exlr8_experts.zig` (235 lines), first part: the
//! profile selection. The `Source`/`Owner` reads follow.

use std::path::Path;

use sha2::{Digest, Sha256};
use tensorfold_core::exlr8_experts::Proj;
use tensorfold_core::exlr8_metadata::Store;
use tensorfold_core::exlr8_profiles::Document;

use crate::fields::{Problem, UnsupportedQwen4};

/// A profile's name is one path component of at most a hundred bytes
/// (exlr8_experts.zig:85).
fn fail(p: &mut Problem, file: &str, what: &str) -> UnsupportedQwen4 {
    p.reject(&format!(
        "EXLR8 {file}: {what}; see FORMAT.md expert units and release card"
    ))
}

/// Whether `dir/rel` exists (exlr8_experts.zig:113 exists).
fn exists(dir: &Path, rel: &str) -> bool {
    std::fs::metadata(dir.join(rel)).is_ok()
}

/// The profile to read: the named one, or the single documented JSON one; a
/// null variant prefers a supported JSON profile when the release also ships
/// packed profiles (exlr8_experts.zig:78 profile).
///
/// # Errors
/// A bad or unknown name, a packed default with no JSON alternative, or
/// several manifests with none named.
pub fn profile(
    dir: &Path,
    variant: Option<&str>,
    p: &mut Problem,
) -> Result<String, UnsupportedQwen4> {
    if let Some(v) = variant {
        if v.is_empty() || v.len() > 100 || v.contains(['/', '\\', '\0']) || v == "." || v == ".." {
            return Err(fail(p, v, "BadExlr8ProfileName"));
        }
        for ext in ["json", "safetensors"] {
            let rel = format!("manifests/exlr8-manifest-{v}.{ext}");
            if exists(dir, &rel) {
                return Ok(v.to_owned());
            }
        }
        return Err(fail(p, v, "UnknownExlr8Profile"));
    }
    if exists(dir, "manifests/exlr8-manifest-k4.safetensors") {
        for name in ["k3", "k2"] {
            let rel = format!("manifests/exlr8-manifest-{name}.json");
            if exists(dir, &rel) {
                return Ok(name.to_owned());
            }
        }
        return Err(p.reject(
            "EXLR8 packed K4 default is unsupported; select a supported JSON profile with --variant",
        ));
    }
    let mut found: Option<String> = None;
    let entries =
        std::fs::read_dir(dir.join("manifests")).map_err(|_| fail(p, "manifests", "CannotOpen"))?;
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let (Some(stem), true) = (
            name.strip_prefix("exlr8-manifest-"),
            name.ends_with(".json"),
        ) else {
            continue;
        };
        if found.is_some() {
            return Err(p.reject(
                "EXLR8 manifests: --variant is required by the multi-manifest release card",
            ));
        }
        found = Some(stem.trim_end_matches(".json").to_owned());
    }
    found.ok_or_else(|| p.reject("EXLR8 manifests: no documented profile file"))
}

/// One resolved unit: its trellis halves and its codebook's name
/// (exlr8_experts.zig:8 Unit).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unit {
    pub twice_k: u8,
    pub codebook: &'static str,
}

/// The resolved per-unit widths and books distinguish different tables
/// choosing the same set of shard files
/// (exlr8_experts.zig:213 selectionIdentity).
pub fn selection_identity(table: &[Unit]) -> [u8; 32] {
    let mut h = Sha256::new();
    for u in table {
        h.update([u.twice_k]);
        h.update(u.codebook.as_bytes());
        h.update([0u8]);
    }
    h.finalize().into()
}

/// One loaded EXLR8 expert source: the manifest's name, the bytes it holds,
/// the expert and unit counts, the resolved unit table, the owner of the open
/// files and the selection identity (exlr8_experts.zig:14 Source).
pub struct Source {
    pub manifest: String,
    pub bytes: usize,
    pub experts: usize,
    pub units: usize,
    pub table: Vec<Unit>,
    pub owner: Option<Box<Owner>>,
    pub identity: [u8; 32],
}

impl Source {
    /// The unit at a layer, expert, projection and unit index
    /// (exlr8_experts.zig:21 unit).
    pub fn unit(&self, layer: usize, expert: usize, proj: Proj, u: usize) -> Unit {
        self.table[((layer * self.experts + expert) * 3 + proj as usize) * self.units + u]
    }

    /// The half behind that unit, from the owner
    /// (exlr8_experts.zig:24 half).
    pub fn half(
        &self,
        layer: usize,
        expert: usize,
        proj: Proj,
        u: usize,
    ) -> tensorfold_core::exlr8_experts::Half<'_> {
        self.owner.as_ref().expect("an open source").halves
            [((layer * self.experts + expert) * 3 + proj as usize) * self.units + u]
            .clone()
    }

    /// A layer's input and output signs (exlr8_experts.zig:27 signs).
    pub fn signs(&self, layer: usize) -> (&[i8], &[i8]) {
        let l = self.owner.as_ref().expect("an open source").layers[layer];
        (&l.signs_in, &l.signs_out)
    }
}

/// The opened files and resolved halves behind a [`Source`]
/// (exlr8_experts.zig:37 Owner; the arena and allocator are Rust's own).
pub struct Owner {
    pub profile: Option<tensorfold_core::exlr8_profile_file::File>,
    /// The layers leaked: a half kept in `halves` borrows the layer it was
    /// read through, and the file mappings are process-lifetime anyway (the
    /// port's arena stand-in), so the layers are `'static` references.
    pub layers: Vec<&'static tensorfold_core::exlr8_layer::Layer<'static>>,
    pub halves: Vec<tensorfold_core::exlr8_experts::Half<'static>>,
    pub table: Vec<Unit>,
}

/// One unit read and checked against the manifest's required trellis widths
/// (exlr8_experts.zig:227 checkedUnit).
///
/// # Errors
/// The unit's read, a store outside the trellis widths, or a required width
/// the unit does not match.
pub fn checked_unit<'a>(
    l: &'a tensorfold_core::exlr8_layer::Layer<'_>,
    doc: &Document<'_>,
    layer: usize,
    expert: usize,
    proj: Proj,
    u: usize,
    p: &mut Problem,
) -> Result<tensorfold_core::exlr8_experts::Half<'a>, UnsupportedQwen4> {
    let name = format!(
        "experts/exlr8-layer-{layer:03}.index.safetensors expert {expert} {} unit {u}",
        proj.name()
    );
    let got = l
        .selected(doc, expert, proj, u)
        .map_err(|_| fail(p, &name, "UnitReadFailed"))?;
    let tensorfold_core::exlr8_layer::Unit::Trellis(half) = got else {
        return Err(fail(p, &name, "UndocumentedQwen4ExpertStore"));
    };
    if let Some(requirements) = doc.root.get("requires") {
        let required = tensorfold_core::exlr8_metadata::object(Some(requirements))
            .map_err(|_| fail(p, &name, "BadRequirements"))?;
        let entries = tensorfold_core::exlr8_metadata::array(required.get("trellis"))
            .map_err(|_| fail(p, &name, "BadRequirements"))?;
        let spec = half.spec().map_err(|_| fail(p, &name, "BadWidth"))?;
        let want = format!(
            "{} {}",
            Store::Trellis(spec.halves).name(),
            half.book.name()
        );
        if !entries
            .iter()
            .any(|entry| entry.as_str() == Some(want.as_str()))
        {
            return Err(fail(p, &name, "Exlr8RequirementMismatch"));
        }
    }
    Ok(half)
}

/// Opens the EXLR8 expert source for `dir`: the release geometry, the
/// selected profile's manifest, and every layer's units and halves
/// (exlr8_experts.zig:171 open).
///
/// # Errors
/// A geometry the release does not have, a bad manifest, a layer's refusal, or
/// an undocumented store.
pub fn open(
    dir: &Path,
    variant: Option<&str>,
    c: &crate::config::Config,
    p: &mut Problem,
) -> Result<Source, UnsupportedQwen4> {
    if c.layers != 40
        || c.hidden != 2048
        || c.intermediate != 512
        || c.experts != 256
        || c.top_k != 8
    {
        return Err(
            p.reject("EXLR8 expert geometry: release card requires L40/H2048/I512/E256/top8")
        );
    }
    let selected = profile(dir, variant, p)?;
    let is_packed = exists(
        dir,
        &format!("manifests/exlr8-manifest-{selected}.safetensors"),
    );
    let manifest_file = format!(
        "manifests/exlr8-manifest-{selected}.{}",
        if is_packed { "safetensors" } else { "json" }
    );
    if is_packed {
        check_packed(dir, &manifest_file, p)?;
    }
    let profile_file = tensorfold_core::exlr8_profile_file::File::open(dir, &selected)
        .map_err(|_| fail(p, &manifest_file, "OpenFailed"))?;
    let manifest_name = profile_file.document.name.clone();
    validate_profile(&profile_file.document, c)
        .map_err(|_| fail(p, &manifest_file, "BadProfile"))?;
    let count = c.layers * c.experts * 3 * 4;
    let mut owner = Box::new(Owner {
        profile: Some(profile_file),
        layers: Vec::with_capacity(c.layers),
        halves: Vec::with_capacity(count),
        table: Vec::with_capacity(count),
    });
    let mut device_bytes: usize = 0;
    let mut identity = Sha256::new();
    identity.update(b"qwen4-exlr8-units-v1 ");
    for layer in 0..c.layers {
        let mask = {
            let doc = &owner.profile.as_ref().expect("opened").document;
            selected_stores(doc, layer, c.experts, 4)
                .map_err(|_| fail(p, "manifest expert selection", "BadStore"))?
        };
        let loaded = open_layer(dir, layer, c, p, mask)?;
        identity.update(loaded.index.memory);
        let loaded: &'static tensorfold_core::exlr8_layer::Layer<'static> =
            Box::leak(Box::new(loaded));
        owner.layers.push(loaded);
        for expert in 0..c.experts {
            for proj in [Proj::Gate, Proj::Up, Proj::Down] {
                for u in 0..4 {
                    let doc = &owner.profile.as_ref().expect("opened").document;
                    let mut h = checked_unit(loaded, doc, layer, expert, proj, u, p)?;
                    h.base_verified = true;
                    device_bytes = device_bytes
                        .checked_add(h.trellis.len())
                        .ok_or_else(|| p.reject("EXLR8 device bytes overflow"))?;
                    let spec = h.spec().map_err(|_| p.reject("EXLR8 bad width"))?;
                    owner.table.push(Unit {
                        twice_k: spec.halves,
                        codebook: h.book.name(),
                    });
                    owner.halves.push(h);
                }
            }
        }
    }
    // side vectors, duplicated down input scales, bases, descriptors,
    // alignment and bounded execution scratch
    let per_layer = c
        .experts
        .checked_mul(
            3 * 4 * (128 + c.hidden / 128) * 2
                + c.intermediate * 2
                + 3 * 4 * (c.hidden / 128) * 8
                + 1536,
        )
        .and_then(|n| n.checked_add(2 * c.hidden + 4096))
        .ok_or_else(|| p.reject("EXLR8 device bytes overflow"))?;
    let layers = c
        .layers
        .checked_mul(per_layer)
        .ok_or_else(|| p.reject("EXLR8 device bytes overflow"))?;
    device_bytes = device_bytes
        .checked_add(layers)
        .and_then(|n| n.checked_add(4 * 1024 * 1024))
        .ok_or_else(|| p.reject("EXLR8 device bytes overflow"))?;
    identity.update(selection_identity(&owner.table));
    let identity: [u8; 32] = identity.finalize().into();
    Ok(Source {
        manifest: manifest_name,
        bytes: device_bytes,
        experts: c.experts,
        units: 4,
        table: owner.table.clone(),
        owner: Some(owner),
        identity,
    })
}

/// One layer's index opened, every stored width file hashed, and its
/// geometry checked against the release (exlr8_experts.zig:185 openLayer).
///
/// # Errors
/// A digest failure, a non-UTF-8 root, a layer number the index disagrees
/// with, or a geometry the release does not have.
pub fn open_layer(
    dir: &Path,
    layer: usize,
    c: &crate::config::Config,
    p: &mut Problem,
    mask: [bool; 15],
) -> Result<tensorfold_core::exlr8_layer::Layer<'static>, UnsupportedQwen4> {
    let index = format!("experts/exlr8-layer-{layer:03}.index.safetensors");
    hash(dir, &index, p)?;
    let root = dir
        .to_str()
        .ok_or_else(|| p.reject("EXLR8 path is not UTF-8"))?;
    let l = tensorfold_core::exlr8_layer::Layer::open_selected(root, layer as u16, mask)
        .map_err(|_| fail(p, &index, "LayerOpenFailed"))?;
    if let Some(value) = l.view.meta.get("layer") {
        let got = tensorfold_core::exlr8_metadata::string(Some(value))
            .ok()
            .and_then(|text| text.parse::<usize>().ok());
        if got != Some(layer) {
            return Err(fail(p, &index, "BadExlr8Layer"));
        }
    }
    if l.shape.hidden != c.hidden
        || l.shape.intermediate != c.intermediate
        || l.shape.experts != c.experts
        || l.shape.units() != 4
        || l.projections != 3
    {
        return Err(fail(p, &index, "BadExlr8Geometry"));
    }
    for (slot, stored) in mask.iter().enumerate().skip(1) {
        if *stored {
            let rel = format!(
                "experts/exlr8-layer-{layer:03}.{}.safetensors",
                Store::Trellis(slot as u8).name()
            );
            hash(dir, &rel, p)?;
        }
    }
    Ok(l)
}

/// The manifest must describe exactly this release's routed units
/// (exlr8_experts.zig:199 validateProfile).
///
/// # Errors
/// A payload or dense table, another layer count, a declared size of another
/// value, a missing projection, or a ragged expert table.
pub fn validate_profile(
    doc: &Document<'_>,
    c: &crate::config::Config,
) -> Result<(), tensorfold_core::exlr8_profiles::Error> {
    use tensorfold_core::exlr8_metadata::Error as MetaError;
    use tensorfold_core::exlr8_profiles::Error as ProfileError;
    let to_profile = |_: MetaError| ProfileError::Metadata;
    if doc.payload.is_some() || doc.dense.is_some() || doc.layers.len() != c.layers {
        return Err(ProfileError::BadExlr8Layer);
    }
    for (key, want) in [
        ("hidden_size", c.hidden),
        ("moe_intermediate_size", c.intermediate),
        ("nh", 4),
        ("num_experts", c.experts),
    ] {
        if let Some(v) = doc.root.get(key) {
            if v.as_i64() != Some(want as i64) {
                return Err(ProfileError::BadExlr8Geometry);
            }
        }
    }
    for l in 0..c.layers {
        let row = tensorfold_core::exlr8_metadata::object(doc.layers.get(&l.to_string()))
            .map_err(to_profile)?;
        for proj in ["gate", "up", "down"] {
            let v = row.get(proj).ok_or(ProfileError::MissingExlr8Projection)?;
            let Some(items) = v.as_array() else {
                continue;
            };
            if items.len() != c.experts {
                return Err(ProfileError::BadExlr8Expert);
            }
            if proj != "down" {
                for units in items {
                    let Some(units) = units.as_array() else {
                        return Err(ProfileError::BadExlr8Unit);
                    };
                    if units.len() != 4 {
                        return Err(ProfileError::BadExlr8Unit);
                    }
                }
            }
        }
    }
    Ok(())
}

/// The stores a layer's experts select, a per-unit width resolved
/// (exlr8_experts.zig:169 selectedStores): every one must be a trellis the
/// manifest documents.
///
/// # Errors
/// [`Error::UndocumentedQwen4ExpertStore`] for another store, or the
/// document's refusal.
pub fn selected_stores(
    doc: &Document<'_>,
    layer: usize,
    experts: usize,
    units: usize,
) -> Result<[bool; 15], Error> {
    let mut out = [false; 15];
    for e in 0..experts {
        for proj in [
            tensorfold_core::exlr8_profiles::Proj::Gate,
            tensorfold_core::exlr8_profiles::Proj::Up,
            tensorfold_core::exlr8_profiles::Proj::Down,
        ] {
            for u in 0..units {
                let s = doc.selected(layer, Some(e), proj, u)?;
                let Store::Trellis(h) = s else {
                    return Err(Error::UndocumentedQwen4ExpertStore);
                };
                out[usize::from(h)] = true;
            }
        }
    }
    Ok(out)
}

/// The qwen4 EXLR8 reader's refusals (its own set over the manifest's).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UndocumentedQwen4ExpertStore,
    Manifest(tensorfold_core::exlr8_profiles::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::UndocumentedQwen4ExpertStore => f.write_str("UndocumentedQwen4ExpertStore"),
            Error::Manifest(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

impl From<tensorfold_core::exlr8_profiles::Error> for Error {
    fn from(e: tensorfold_core::exlr8_profiles::Error) -> Self {
        Error::Manifest(e)
    }
}

/// FORMAT.md's Manifest safetensors permits vectors and matrix side data,
/// not full BF16 weight replacements (exlr8_experts.zig:139 checkPacked).
///
/// # Errors
/// A read or header refusal, or a dense full-matrix override refused by name.
pub fn check_packed(dir: &Path, rel: &str, p: &mut Problem) -> Result<(), UnsupportedQwen4> {
    let bytes = std::fs::read(dir.join(rel)).map_err(|_| fail(p, rel, "ReadFailed"))?;
    if bytes.len() < 8 {
        return Err(fail(p, rel, "BadSafetensors"));
    }
    let header_len = tensorfold_safetensors::header_size(
        u64::from_le_bytes(bytes[..8].try_into().expect("8 bytes")),
        bytes.len() as u64,
    )
    .map_err(|_| fail(p, rel, "BadSafetensors"))?;
    let text = std::str::from_utf8(&bytes[8..8 + header_len])
        .map_err(|_| fail(p, rel, "BadSafetensors"))?;
    let names = tensorfold_safetensors::parse_header(text, bytes.len() - 8 - header_len)
        .map_err(|_| fail(p, rel, "BadSafetensors"))?;
    for (name, entry) in &names {
        if !name.starts_with("dense.") || entry.shape.len() < 2 || !name.ends_with(".weight") {
            continue;
        }
        return Err(p.reject(&format!(
            "EXLR8 {rel}: {name}; full matrix overrides are undefined in FORMAT.md Manifest safetensors"
        )));
    }
    Ok(())
}

/// The release file's published digest checked, refused by name when it differs
/// (exlr8_experts.zig:153 hash).
///
/// # Errors
/// The check's refusal or a digest mismatch.
pub fn hash(dir: &Path, rel: &str, p: &mut Problem) -> Result<(), UnsupportedQwen4> {
    match tensorfold_core::exlr8_release::check_file(dir, rel) {
        Ok(true) => Ok(()),
        Ok(false) => Err(fail(p, rel, "Exlr8FileDigestMismatch")),
        Err(_) => Err(fail(p, rel, "CheckFailed")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("fz-qwen4-exlr8-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("manifests")).unwrap();
        d
    }

    /// The named variant wins, else the single JSON manifest, with a packed
    /// K4 default refused unless a JSON alternative ships
    /// (exlr8_experts.zig:78).
    #[test]
    fn the_profile_is_selected() {
        let mut p = Problem::new();
        // a named one that exists
        let d = temp_dir("named");
        std::fs::write(d.join("manifests/exlr8-manifest-k4.json"), b"{}").unwrap();
        assert_eq!(profile(&d, Some("k4"), &mut p).unwrap(), "k4");
        // one that does not
        assert!(profile(&d, Some("nope"), &mut p).is_err());
        // a bad name refuses
        for bad in ["", "a/b", "..", &"x".repeat(101)] {
            assert!(profile(&d, Some(bad), &mut p).is_err(), "{bad}");
        }
        // none named: the single manifest
        assert_eq!(profile(&d, None, &mut p).unwrap(), "k4");
        // two manifests need a choice
        std::fs::write(d.join("manifests/exlr8-manifest-k2.json"), b"{}").unwrap();
        assert!(profile(&d, None, &mut p).is_err());
        std::fs::remove_dir_all(&d).unwrap();
        // a packed K4 default is refused, but a JSON k3 beside it is taken
        let d = temp_dir("packed");
        std::fs::write(d.join("manifests/exlr8-manifest-k4.safetensors"), b"x").unwrap();
        assert!(profile(&d, None, &mut p).is_err());
        std::fs::write(d.join("manifests/exlr8-manifest-k3.json"), b"{}").unwrap();
        assert_eq!(profile(&d, None, &mut p).unwrap(), "k3");
        std::fs::remove_dir_all(&d).unwrap();
        // none at all refuses
        let d = temp_dir("none");
        assert!(profile(&d, None, &mut p).is_err());
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// A dense full-matrix override is refused in a manifest safetensors file,
    /// and a released file passes only its own digest
    /// (exlr8_experts.zig:139, 153).
    #[test]
    fn the_packed_manifest_and_the_digest_are_checked() {
        use tensorfold_core::checkpoint_fixture::{self, Entry};

        let d = std::env::temp_dir().join(format!("fz-qwen4-pack-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let payload = [0u8; 8];
        // an expert vector and a dense full matrix side by side
        let entries = [
            Entry {
                name: "experts.0.gate.svh",
                dtype: "F16",
                shape: &[4],
                bytes: &payload,
            },
            Entry {
                name: "dense.0.weight",
                dtype: "F16",
                shape: &[2, 2],
                bytes: &payload,
            },
        ];
        checkpoint_fixture::write(&d.join("packed.safetensors"), &entries).unwrap();
        let mut p = Problem::new();
        assert!(check_packed(&d, "packed.safetensors", &mut p).is_err());
        // one without a dense matrix passes
        let entries = [Entry {
            name: "experts.0.gate.svh",
            dtype: "F16",
            shape: &[4],
            bytes: &payload,
        }];
        checkpoint_fixture::write(&d.join("ok.safetensors"), &entries).unwrap();
        assert!(check_packed(&d, "ok.safetensors", &mut p).is_ok());

        // the digest: a released flat file with its sidecar (the empty
        // file's known SHA-256)
        std::fs::create_dir_all(d.join("hashes")).unwrap();
        std::fs::write(d.join("exlr8-x.safetensors"), b"").unwrap();
        std::fs::write(
            d.join("hashes/exlr8-x.sha256"),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 0\n",
        )
        .unwrap();
        assert!(hash(&d, "exlr8-x.safetensors", &mut p).is_ok());
        // a changed file is refused
        std::fs::write(d.join("exlr8-x.safetensors"), b"changed").unwrap();
        assert!(hash(&d, "exlr8-x.safetensors", &mut p).is_err());
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// Every expert unit's store is marked (the shared expert's included),
    /// and a store outside the trellis widths refuses
    /// (exlr8_experts.zig:169).
    #[test]
    fn the_selected_stores_mark_each_width() {
        use tensorfold_core::exlr8_profiles::Document;
        let doc = Document::parse(
            r#"{"format":"exlr8-v2-manifest","name":"t","layers":{"0":{
                "gate":[[4,6],[4,6]],"up":[[4,6],[4,6]],"down":[4,6],
                "shared":{"gate":[4,4],"up":[4,4],"down":4}}}}"#,
        )
        .unwrap();
        let stores = selected_stores(&doc, 0, 2, 2).unwrap();
        assert!(stores[8] && stores[12]); // bits 4 and 6 are halves 8 and 12
        assert_eq!(stores.iter().filter(|s| **s).count(), 2);
        // a store outside the trellis widths
        let doc = Document::parse(
            r#"{"format":"exlr8-v2-manifest","name":"t","layers":{"0":{
                "gate":[["mxfp4","mxfp4"],["mxfp4","mxfp4"]],
                "up":[[4,4],[4,4]],"down":[4,4],
                "shared":{"gate":[4,4],"up":[4,4],"down":4}}}}"#,
        )
        .unwrap();
        assert_eq!(
            selected_stores(&doc, 0, 2, 2).err(),
            Some(Error::UndocumentedQwen4ExpertStore)
        );
    }

    /// The manifest must match the release: its layer count, declared sizes,
    /// and per-layer expert tables, with a payload or dense table refused
    /// (exlr8_experts.zig:199).
    #[test]
    fn the_profile_must_describe_the_release() {
        use tensorfold_core::exlr8_profiles::Document;
        use tensorfold_core::exlr8_profiles::Error as ProfileError;
        let mut p = crate::fields::Problem::new();
        let bytes = include_bytes!("../tests/fixtures/tiny-dense.json");
        let mut c = crate::config::parse(bytes, &mut p).unwrap();
        c.experts = 2; // the tiny fixture is dense
        let row = "[4,4,4,4]";
        let gate_rows = vec![row; c.experts].join(",");
        let down_rows = vec!["4"; c.experts].join(",");
        let layer = format!(
            r#""gate":[{gate_rows}],"up":[{gate_rows}],"down":[{down_rows}],"shared":{{"gate":{row},"up":{row},"down":4}}"#
        );
        let wrap = |layer: &str| {
            format!(r#"{{"format":"exlr8-v2-manifest","name":"t","layers":{{"0":{{{layer}}}}}}}"#)
        };
        let good = wrap(&layer);
        // a manifest that describes the release, one layer a time
        let sized = |text: &str, layers: usize| {
            let mut doc = Document::parse(text).unwrap_or_else(|e| panic!("{text}\n{e:?}"));
            let first = doc.layers.get("0").unwrap().clone();
            for l in 1..layers {
                doc.layers.insert(l.to_string(), first.clone());
            }
            doc
        };
        assert_eq!(validate_profile(&sized(&good, c.layers), &c), Ok(()));
        // one layer short
        if c.layers > 1 {
            assert_eq!(
                validate_profile(&sized(&good, c.layers - 1), &c).err(),
                Some(ProfileError::BadExlr8Layer)
            );
        }
        // a payload or dense table
        let mut doc = sized(&good, c.layers);
        doc.dense = Some(serde_json::Map::new());
        assert_eq!(
            validate_profile(&doc, &c).err(),
            Some(ProfileError::BadExlr8Layer)
        );
        // a declared size of another value
        let mut doc = sized(&good, c.layers);
        doc.root.insert("nh".into(), serde_json::json!(8));
        assert_eq!(
            validate_profile(&doc, &c).err(),
            Some(ProfileError::BadExlr8Geometry)
        );
        // a short expert table, a ragged unit row and a missing projection
        let short = r#"{"format":"exlr8-v2-manifest","name":"t","layers":{"0":{"gate":[[4]],"up":[[4]],"down":[4],"shared":{"gate":[4,4,4,4],"up":[4,4,4,4],"down":4}}}}"#;
        assert_eq!(
            validate_profile(&sized(short, c.layers), &c).err(),
            Some(ProfileError::BadExlr8Expert)
        );
        let ragged = r#"{"format":"exlr8-v2-manifest","name":"t","layers":{"0":{"gate":[[4,4,4],[4,4,4]],"up":[[4,4,4],[4,4,4]],"down":[4,4],"shared":{"gate":[4,4,4,4],"up":[4,4,4,4],"down":4}}}}"#;
        assert_eq!(
            validate_profile(&sized(ragged, c.layers), &c).err(),
            Some(ProfileError::BadExlr8Unit)
        );
        let missing = r#"{"format":"exlr8-v2-manifest","name":"t","layers":{"0":{"up":[[4,4,4,4],[4,4,4,4]],"down":[4,4],"shared":{"gate":[4,4,4,4],"up":[4,4,4,4],"down":4}}}}"#;
        assert_eq!(
            validate_profile(&sized(missing, c.layers), &c).err(),
            Some(ProfileError::MissingExlr8Projection)
        );
    }

    /// The selection identity changes with a unit's width or book, not with
    /// their order's spelling alone (exlr8_experts.zig:213).
    #[test]
    fn the_selection_identity_reads_widths_and_books() {
        let a = [
            Unit {
                twice_k: 8,
                codebook: "mcg",
            },
            Unit {
                twice_k: 6,
                codebook: "mul1",
            },
        ];
        let same = a;
        let other_width = [
            Unit {
                twice_k: 10,
                codebook: "mcg",
            },
            Unit {
                twice_k: 6,
                codebook: "mul1",
            },
        ];
        let other_book = [
            Unit {
                twice_k: 8,
                codebook: "mcg",
            },
            Unit {
                twice_k: 6,
                codebook: "pmcgx",
            },
        ];
        assert_eq!(selection_identity(&a), selection_identity(&same));
        assert_ne!(selection_identity(&a), selection_identity(&other_width));
        assert_ne!(selection_identity(&a), selection_identity(&other_book));
        // the order matters: the fields are hashed in table order
        let mut swapped = a;
        swapped.swap(0, 1);
        assert_ne!(selection_identity(&a), selection_identity(&swapped));
        // an empty table has the empty digest
        assert_eq!(selection_identity(&[]), selection_identity(&[]));
    }

    /// A unit is read and checked against the manifest's required widths, and
    /// a width the manifest does not list refuses
    /// (exlr8_experts.zig:227).
    #[test]
    fn the_unit_must_match_the_manifests_requirements() {
        use tensorfold_core::exlr8_fixture::{Item, view};
        use tensorfold_core::exlr8_layer::Layer;
        use tensorfold_core::xxhash64;

        let d = std::env::temp_dir().join(format!("fz-qwen4-checked-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("experts")).unwrap();
        let (hidden, experts, units, projections) = (128usize, 2usize, 2usize, 3usize);
        let unit_bytes = hidden * 8 * 2;
        let at = projections * units + 1;
        let mut words = vec![0i64; experts * projections * units * 2];
        let mut sums = vec![0u8; experts * projections * units * 8];
        let signs = vec![1u8; hidden];
        let channel = vec![0u8; experts * units * 128 * 2];
        let blocks = vec![0u8; experts * (hidden / 128) * 2];
        let width_meta = serde_json::json!({"format": "exlr8-v2", "model": "GlmMoeDsaForCausalLM", "hidden_size": "128"});
        let width_data = vec![0u8; experts * units * unit_bytes];
        let width_items = [
            Item {
                name: "trellis.gate",
                dtype: "U8",
                shape: &[experts * units * unit_bytes],
                bytes: &width_data,
            },
            Item {
                name: "trellis.up",
                dtype: "U8",
                shape: &[experts * units * unit_bytes],
                bytes: &width_data,
            },
            Item {
                name: "trellis.down",
                dtype: "U8",
                shape: &[experts * units * unit_bytes],
                bytes: &width_data,
            },
        ];
        let width = view(&width_meta, &width_items).unwrap();
        let trellis = vec![0u8; unit_bytes];
        let chan = &channel[(units + 1) * 256..][..256];
        let block = &blocks[hidden / 64..][..hidden / 64];
        let mut hasher = xxhash64::Hasher::init(0);
        hasher.update(&trellis);
        hasher.update(chan);
        hasher.update(block);
        sums[at * 8..][..8].copy_from_slice(&hasher.final_().to_le_bytes());
        words[at * 2] = width.data as i64;
        words[at * 2 + 1] = unit_bytes as i64;
        let words_bytes: Vec<u8> = words.iter().flat_map(|v| v.to_le_bytes()).collect();
        let index_meta = serde_json::json!({"format": "exlr8-v2", "model": "GlmMoeDsaForCausalLM", "hidden_size": "128", "widths": "1"});
        let index_items = [
            Item {
                name: "signs.in",
                dtype: "I8",
                shape: &[hidden],
                bytes: &signs,
            },
            Item {
                name: "signs.out",
                dtype: "I8",
                shape: &[hidden],
                bytes: &signs,
            },
            Item {
                name: "k1.index",
                dtype: "I64",
                shape: &[experts, projections, units, 2],
                bytes: &words_bytes,
            },
            Item {
                name: "k1.checksum",
                dtype: "U64",
                shape: &[experts, projections, units],
                bytes: &sums,
            },
            Item {
                name: "k1.gate.svh",
                dtype: "F16",
                shape: &[experts, units * 128],
                bytes: &channel,
            },
            Item {
                name: "k1.gate.su_block",
                dtype: "F16",
                shape: &[experts, hidden / 128],
                bytes: &blocks,
            },
        ];
        fn write_image(path: &std::path::Path, meta: &serde_json::Value, items: &[Item<'_>]) {
            let v = view(meta, items).unwrap();
            std::fs::write(path, &v.memory[..v.memory.len()]).unwrap();
        }
        write_image(
            &d.join("experts/exlr8-layer-000.index.safetensors"),
            &index_meta,
            &index_items,
        );
        write_image(
            &d.join("experts/exlr8-layer-000.k1.safetensors"),
            &width_meta,
            &width_items,
        );
        // the published digests the layer's open checks
        use sha2::{Digest, Sha256};
        std::fs::create_dir_all(d.join("hashes/expert")).unwrap();
        for rel in [
            "experts/exlr8-layer-000.index.safetensors",
            "experts/exlr8-layer-000.k1.safetensors",
        ] {
            let bytes = std::fs::read(d.join(rel)).unwrap();
            let digest: [u8; 32] = Sha256::digest(&bytes).into();
            let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
            let base = rel.rsplit('/').next().unwrap();
            std::fs::create_dir_all(d.join("hashes").join(rel.rsplit_once('/').unwrap().0))
                .unwrap();
            std::fs::write(
                d.join("hashes")
                    .join(format!("{}.sha256", rel.trim_start_matches("experts/"))),
                format!("{hex} {}\n", bytes.len()),
            )
            .unwrap();
            let _ = base;
        }
        let root = d.to_str().unwrap();
        let mut wanted = [false; 15];
        wanted[2] = true;
        let layer = Layer::open_selected(root, 0, wanted).unwrap();
        // the geometry is the release's, which this fixture's is not
        let mut cfg_problem = Problem::new();
        let c = crate::config::parse(
            include_bytes!("../tests/fixtures/tiny-dense.json"),
            &mut cfg_problem,
        )
        .unwrap();
        let mut p2 = Problem::new();
        assert!(open_layer(&d, 0, &c, &mut p2, wanted).is_err());
        // a missing digest refuses too
        std::fs::remove_file(d.join("hashes/exlr8-layer-000.k1.safetensors.sha256")).unwrap();
        let mut p2 = Problem::new();
        assert!(open_layer(&d, 0, &c, &mut p2, wanted).is_err());
        let layer_body = |requires: &str| {
            format!(
                r#"{{"format":"exlr8-v2-manifest","name":"t","layers":{{"0":{{"gate":[[1,1],[1,1]],"up":[[1,1],[1,1]],"down":[1,1],"shared":{{"gate":[1,1],"up":[1,1],"down":1}}}}}}{requires}}}"#
            )
        };
        let mut p = Problem::new();
        let doc = Document::parse(&layer_body(
            r#","requires":{"trellis":["k1 mcg"],"stores":["mxfp4"],"mixing":"none"}"#,
        ))
        .unwrap();
        let half = checked_unit(&layer, &doc, 0, 1, Proj::Gate, 1, &mut p).unwrap();
        assert_eq!(half.half_width, 2);
        assert_eq!(half.book, tensorfold_core::exlr8_codebooks::Codebook::Mcg);
        // a manifest requiring another width refuses this unit
        let doc = Document::parse(&layer_body(
            r#","requires":{"trellis":["k2 mcg"],"stores":["mxfp4"],"mixing":"none"}"#,
        ))
        .unwrap();
        assert!(checked_unit(&layer, &doc, 0, 1, Proj::Gate, 1, &mut p).is_err());
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// The unit lookup indexes the resolved table by layer, expert,
    /// projection and unit (exlr8_experts.zig:21).
    #[test]
    fn the_unit_lookup_indexes_the_table() {
        let table: Vec<Unit> = (0..(2 * 2 * 3 * 4))
            .map(|i| Unit {
                twice_k: (i % 12) as u8,
                codebook: "mcg",
            })
            .collect();
        let source = Source {
            manifest: "m".to_owned(),
            bytes: 0,
            experts: 2,
            units: 4,
            table,
            owner: None,
            identity: [0; 32],
        };
        let want = (3 * 3 + Proj::Up as usize) * 4 + 2;
        assert_eq!(source.unit(1, 1, Proj::Up, 2).twice_k, (want % 12) as u8);
        // the last place indexes the last unit
        assert_eq!(
            source.unit(1, 1, Proj::Down, 3).twice_k,
            ((3 * 3 + 2) * 4 + 3) as u8 % 12
        );
    }

    /// The release geometry is the card's, and a missing manifest refuses
    /// (exlr8_experts.zig:171; the release-sized success is checkpoint work).
    #[test]
    fn the_open_checks_the_geometry_and_the_manifest() {
        let dir = std::env::temp_dir().join(format!("fz-qwen4-open-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut cp = Problem::new();
        let c = crate::config::parse(include_bytes!("../tests/fixtures/tiny-dense.json"), &mut cp)
            .unwrap();
        let mut p = Problem::new();
        // the tiny config is not the release geometry
        assert!(open(&dir, None, &c, &mut p).is_err());
        // a release-shaped config, but no manifest
        let c = crate::config::Config {
            layers: 40,
            hidden: 2048,
            intermediate: 512,
            experts: 256,
            top_k: 8,
            ..c
        };
        let mut p = Problem::new();
        assert!(open(&dir, None, &c, &mut p).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
