//! One tensor table over a checkpoint's safetensors files, with the Python
//! loader's `_Shards` key stripping and widths.
//!
//! Port of `zig/src/families/qwen3_5/weights/table.zig` (425 lines).

use std::collections::HashMap;
use std::path::Path;

use tensorfold_core::quant::{aggregate, mlx_widths};
use tensorfold_safetensors::{Entry, Tensor};

use crate::shard::Shard;

/// The table's refusals: the config's, the shard's, the directory's, and its
/// own (table.zig:12).
#[derive(Debug)]
pub enum Error {
    Config(crate::Error),
    Shard(tensorfold_safetensors::Error),
    Io(std::io::Error),
    Json,
    MissingTensor,
    NoSafetensors,
    MtpHeadWithoutNorm,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Config(e) => e.fmt(f),
            Error::Shard(e) => e.fmt(f),
            Error::Io(e) => e.fmt(f),
            Error::Json => f.write_str("Json"),
            Error::MissingTensor => f.write_str("MissingTensor"),
            Error::NoSafetensors => f.write_str("NoSafetensors"),
            Error::MtpHeadWithoutNorm => f.write_str("MtpHeadWithoutNorm"),
        }
    }
}

impl std::error::Error for Error {}

impl From<crate::Error> for Error {
    fn from(e: crate::Error) -> Self {
        Error::Config(e)
    }
}

impl From<tensorfold_safetensors::Error> for Error {
    fn from(e: tensorfold_safetensors::Error) -> Self {
        Error::Shard(e)
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

/// One tensor's place: its shard, the stored name there and its used flag's
/// index (table.zig:14).
#[derive(Clone, Debug)]
struct Where {
    file: usize,
    stored: String,
    idx: usize,
}

/// One tensor table over the checkpoint's shards (table.zig:16).
pub struct Table {
    pub files: Vec<Shard>,
    where_: HashMap<String, Where>,
    /// One flag a key, set when `get` hands its tensor out: what a full read
    /// leaves is a leftover. Interior mutability keeps `get` a shared read,
    /// as upstream's `*const Table` is.
    used: std::cell::RefCell<Vec<bool>>,
    /// A key prefix the table drops (`language_model.`).
    strip: String,
    pub quant: aggregate::Config,
    /// A bf16 chat checkpoint's projections read as fp32 dense.
    pub widen: bool,
    /// A ModelOpt checkpoint's own bf16 layers read dense.
    pub modelopt: bool,
}

impl Table {
    /// Maps `paths` (later files win a repeated name, as the Python dict
    /// does) (table.zig:31 open).
    ///
    /// # Errors
    /// A shard's refusal or the directory's.
    pub fn open(paths: &[String], strip: &str, quant: aggregate::Config) -> Result<Table, Error> {
        let mut files = Vec::with_capacity(paths.len());
        for p in paths {
            files.push(Shard::open(Path::new(p))?);
        }
        let mut where_: HashMap<String, Where> = HashMap::new();
        let mut n: usize = 0;
        for (i, f) in files.iter().enumerate() {
            for key in f.names.keys() {
                let short = if !strip.is_empty() && key.starts_with(strip) {
                    &key[strip.len()..]
                } else {
                    key.as_str()
                };
                match where_.get_mut(short) {
                    None => {
                        where_.insert(
                            short.to_owned(),
                            Where {
                                file: i,
                                stored: key.clone(),
                                idx: n,
                            },
                        );
                        n += 1;
                    }
                    Some(slot) => {
                        slot.file = i;
                        slot.stored = key.clone();
                    }
                }
            }
        }
        Ok(Table {
            files,
            where_,
            used: std::cell::RefCell::new(vec![false; n]),
            strip: strip.to_owned(),
            quant,
            widen: false,
            modelopt: false,
        })
    }

    /// Releases the mapped pages of every tensor whose key starts with
    /// `key_prefix` (table.zig:68).
    pub fn release(&self, key_prefix: &str) {
        for (key, w) in &self.where_ {
            if !key.starts_with(key_prefix) {
                continue;
            }
            let shard = &self.files[w.file];
            if let Some(e) = shard.names.get(&w.stored) {
                shard.release(e.start, e.end);
            }
        }
    }

    pub fn has(&self, key: &str) -> bool {
        self.where_.contains_key(key)
    }

    /// Whether the table holds an MTP head: one of its first norms
    /// (table.zig:83).
    pub fn has_mtp_norm(&self) -> bool {
        MTP_NORMS.iter().any(|n| self.has(n))
    }

    /// The tensor under `key`, marked used; a missing one is
    /// [`Error::MissingTensor`], logged by name (table.zig:89).
    ///
    /// # Errors
    /// [`Error::MissingTensor`] for a key the checkpoint does not hold.
    pub fn get(&self, key: &str) -> Result<Tensor<'_>, Error> {
        let Some(w) = self.where_.get(key) else {
            eprintln!("checkpoint has no tensor {key}");
            return Err(Error::MissingTensor);
        };
        self.used.borrow_mut()[w.idx] = true;
        Ok(self.files[w.file]
            .get(&w.stored)
            .expect("the table's names are the shard's"))
    }

    /// The tensor under `key` without marking it: the dtype peek
    /// (table.zig:99).
    pub fn peek(&self, key: &str) -> Option<Tensor<'_>> {
        let w = self.where_.get(key)?;
        self.files[w.file].get(&w.stored)
    }

    /// Marks every key starting `prefix` as used: a part another loader owns
    /// (table.zig:105).
    pub fn skip(&mut self, prefix: &str) {
        for (key, w) in &self.where_ {
            if key.starts_with(prefix) {
                self.used.borrow_mut()[w.idx] = true;
            }
        }
    }

    /// The count of tensors no [`Table::get`] read, naming the first five
    /// outside tests (table.zig:113).
    pub fn unused(&self) -> usize {
        let used = self.used.borrow();
        let mut n = 0;
        for (key, w) in &self.where_ {
            if used[w.idx] {
                continue;
            }
            n += 1;
            if n <= 5 && !cfg!(test) {
                eprintln!("unused checkpoint tensor {key}");
            }
        }
        n
    }

    /// Every key of the table (stripped names), in no order.
    pub fn keys(&self) -> impl Iterator<Item = &String> {
        self.where_.keys()
    }

    /// The tensor's own width when the config names it (`key`, then the
    /// stripped prefix back on), else the global one (table.zig:130).
    ///
    /// # Errors
    /// [`crate::Error::UnsupportedQwenQuantization`] for a non-MLX format or a
    /// refused entry.
    pub fn width(&self, key: &str) -> Result<mlx_widths::Width, crate::Error> {
        let aggregate::Config::Mlx(q) = &self.quant else {
            return Err(crate::Error::UnsupportedQwenQuantization);
        };
        if let Some(w) = q.overrides.get(key) {
            return w.ok_or(crate::Error::UnsupportedQwenQuantization);
        }
        if !self.strip.is_empty() {
            let full = format!("{}{key}", self.strip);
            if let Some(w) = q.overrides.get(&full) {
                return w.ok_or(crate::Error::UnsupportedQwenQuantization);
            }
        }
        Ok(q.global)
    }
}

impl tensorfold_core::quant::aggregate::Registry for Table {
    fn get(&self, key: &str) -> Result<Tensor<'_>, tensorfold_core::quant::types::Error> {
        Table::get(self, key).map_err(|_| tensorfold_core::quant::types::Error::UnexpectedTensor)
    }
    fn has(&self, key: &str) -> bool {
        Table::has(self, key)
    }
    fn width(
        &self,
        key: &str,
    ) -> Result<tensorfold_core::quant::mlx_widths::Width, tensorfold_core::quant::types::Error>
    {
        Table::width(self, key).map_err(|_| tensorfold_core::quant::types::Error::UnexpectedTensor)
    }
}

impl tensorfold_core::quant::bf16::Source for Table {
    fn get(&self, key: &str) -> Result<Tensor<'_>, tensorfold_core::quant::types::Error> {
        Table::get(self, key).map_err(|_| tensorfold_core::quant::types::Error::UnexpectedTensor)
    }
    fn has(&self, key: &str) -> bool {
        Table::has(self, key)
    }
}

impl tensorfold_core::quant::fp8::Store for Table {
    /// The reader's shared tensor lookup (the used flag marks through the
    /// interior mutability).
    fn get(&self, name: &str) -> Result<Tensor<'_>, tensorfold_core::quant::types::Error> {
        Table::get(self, name).map_err(|_| tensorfold_core::quant::types::Error::UnexpectedTensor)
    }
}

/// The checkpoint's safetensors paths, sorted: the model's own files, and the
/// `mtp*.safetensors` side files (table.zig:146).
#[derive(Clone, Debug, Default)]
pub struct Files {
    pub model: Vec<String>,
    pub side: Vec<String>,
}

impl Files {
    /// `root.glob("*.safetensors")`: a file whose name holds "mtp" is not the
    /// model's; `mtp*` ones are the side files (table.zig:157).
    ///
    /// # Errors
    /// The directory's.
    pub fn list(dir: &str) -> Result<Files, Error> {
        let mut model = Vec::new();
        let mut side = Vec::new();
        for entry in std::fs::read_dir(dir)? {
            let entry = entry?;
            let name = entry.file_name().to_string_lossy().into_owned();
            if !name.ends_with(".safetensors") {
                continue;
            }
            let path = format!("{dir}/{name}");
            if is_mtp_name(&name) {
                side.push(path);
            } else {
                model.push(path);
            }
        }
        model.sort();
        side.sort();
        Ok(Files { model, side })
    }

    /// The shards of `model.safetensors.index.json` (else
    /// `model.safetensors`) holding a text-tower or head tensor
    /// (table.zig:178).
    ///
    /// # Errors
    /// The directory's, a malformed index, or [`Error::NoSafetensors`].
    pub fn indexed(dir: &str, mtp: bool) -> Result<Files, Error> {
        let mut side = Vec::new();
        if mtp {
            mtp_side(dir, &mut side)?;
        }
        let index = format!("{dir}/model.safetensors.index.json");
        let text = match std::fs::read_to_string(&index) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Ok(Files {
                    model: vec![format!("{dir}/model.safetensors")],
                    side,
                });
            }
            Err(e) => return Err(e.into()),
        };
        let doc: serde_json::Value = serde_json::from_str(&text).map_err(|_| Error::Json)?;
        let Some(map) = doc.get("weight_map").and_then(serde_json::Value::as_object) else {
            return Err(Error::NoSafetensors);
        };
        let mut names: Vec<String> = Vec::new();
        for (k, v) in map {
            let Some(v) = v.as_str() else {
                return Err(Error::NoSafetensors);
            };
            if v.contains('/') {
                return Err(Error::NoSafetensors);
            }
            // one classification rule for the side set and the index
            if mtp && is_mtp_name(v) {
                continue;
            }
            // a shard of only vision tensors is not the backbone's
            let tower = k.starts_with("model.language_model.") || k.starts_with("lm_head.");
            let head = mtp && k.starts_with("mtp.");
            if (tower || head) && !names.iter().any(|n| n == v) {
                names.push(v.to_owned());
            }
        }
        let mut model: Vec<String> = names.into_iter().map(|n| format!("{dir}/{n}")).collect();
        model.sort();
        Ok(Files { model, side })
    }

    /// The one MTP source: side files, then model shards, holding a first
    /// norm; bare `mtp.` refused (table.zig:213).
    ///
    /// # Errors
    /// A shard's refusal, or [`Error::MtpHeadWithoutNorm`].
    pub fn mtp_source(&self) -> Result<Option<MtpSource>, Error> {
        if !self.side.is_empty() {
            let side = scan_mtp(&self.side)?;
            if side.own_norm || side.stripped_norm {
                return Ok(Some(MtpSource {
                    paths: self.side.clone(),
                    side: true,
                    main: false,
                }));
            }
            if let Some(path) = side.stray {
                return refuse_mtp(&path);
            }
        }
        let model = scan_mtp(&self.model)?;
        // an unprefixed head is the main table's own; a `language_model.` one
        // needs that strip
        if model.own_norm {
            return Ok(Some(MtpSource {
                paths: self.model.clone(),
                side: false,
                main: true,
            }));
        }
        if model.stripped_norm {
            return Ok(Some(MtpSource {
                paths: self.model.clone(),
                side: false,
                main: false,
            }));
        }
        if let Some(path) = model.stray {
            return refuse_mtp(&path);
        }
        Ok(None)
    }
}

/// The names a head's first norm takes, flash and gated (table.zig:229).
pub const MTP_NORMS: [&str; 2] = ["mtp.norm_e.weight", "mtp.pre_fc_norm_embedding.weight"];

/// Whether `key`, as the loader reads it, is a head's first norm
/// (table.zig:232).
pub fn is_mtp_norm(key: &str) -> bool {
    MTP_NORMS.contains(&key)
}

/// What a shard set holds of an MTP head (table.zig:238).
#[derive(Clone, Debug, Default)]
struct MtpScan {
    own_norm: bool,
    stripped_norm: bool,
    stray: Option<String>,
}

fn scan_mtp(paths: &[String]) -> Result<MtpScan, Error> {
    let mut out = MtpScan::default();
    for path in paths {
        let shard = Shard::open(Path::new(path))?;
        for key in shard.names.keys() {
            if is_mtp_norm(key) {
                out.own_norm = true;
            }
            if is_mtp_norm(strip_prefix(key)) {
                out.stripped_norm = true;
            }
            if out.stray.is_none() && is_mtp_key(strip_prefix(key)) {
                out.stray = Some(path.clone());
            }
        }
    }
    Ok(out)
}

/// A file with `mtp.` tensors and neither first norm (table.zig:257).
fn refuse_mtp(path: &str) -> Result<Option<MtpSource>, Error> {
    eprintln!(
        "{path} holds mtp. tensors but neither {} nor {}: not a whole MTP head, so the checkpoint is refused",
        MTP_NORMS[0], MTP_NORMS[1]
    );
    Err(Error::MtpHeadWithoutNorm)
}

/// Drops the side file's `language_model.` strip prefix (table.zig:263).
fn strip_prefix(key: &str) -> &str {
    key.strip_prefix("language_model.").unwrap_or(key)
}

/// Head names as the loader reads them (table.zig:268).
fn is_mtp_key(key: &str) -> bool {
    key.starts_with("mtp.")
}

/// Which set of shards the MTP head is read from (table.zig:273).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MtpSource {
    pub paths: Vec<String>,
    pub side: bool,
    pub main: bool,
}

/// The bytes of a bf16 checkpoint's text tower and head as stored
/// (table.zig:282).
///
/// # Errors
/// The files' or a shard's refusal.
pub fn text_bytes(dir: &str, mtp_layers: usize) -> Result<u64, Error> {
    let files = Files::indexed(dir, false)?;
    let source = if mtp_layers == 0 {
        files.mtp_source()?
    } else {
        None
    };
    let own = source.as_ref().is_some_and(|s| s.main);
    let mut total: u64 = 0;
    for path in &files.model {
        let shard = Shard::open(Path::new(path))?;
        for (key, e) in &shard.names {
            let text = key.starts_with("model.language_model.");
            let head = key.starts_with("lm_head.");
            if !text && !head {
                // a head these shards hold counts only when the main table is
                // its source, and once
                if !own || !is_mtp_key(key) {
                    continue;
                }
            }
            total += (e.end - e.start) as u64;
        }
    }
    if let Some(s) = source {
        if !s.main {
            total += head_bytes(&s.paths, false)?;
        }
    }
    Ok(total)
}

/// Selects the MTP source once, then counts the device bytes
/// (table.zig:310).
///
/// # Errors
/// The files' or a shard's refusal.
pub fn device_bytes_at(dir: &str) -> Result<u64, Error> {
    let files = Files::indexed(dir, true)?;
    let source = files.mtp_source()?;
    device_bytes(dir, source)
}

/// The bytes a ModelOpt checkpoint takes on the device (table.zig:317).
///
/// # Errors
/// The files' or a shard's refusal.
pub fn device_bytes(dir: &str, source: Option<MtpSource>) -> Result<u64, Error> {
    let files = Files::indexed(dir, true)?;
    let own = source.as_ref().is_some_and(|s| s.main);
    let mut total: u64 = 0;
    for path in &files.model {
        let shard = Shard::open(Path::new(path))?;
        for (key, e) in &shard.names {
            if !loaded(key) {
                continue;
            }
            // the head is counted from its own source below, never from these
            // shards as well
            if !own && (is_mtp_key(key) || is_mtp_key(strip_prefix(key))) {
                continue;
            }
            total += device_size(key, e);
        }
    }
    if let Some(s) = source {
        if !s.main {
            total += head_bytes(&s.paths, true)?;
        }
    }
    Ok(total)
}

/// The selected head's bytes, one entry per name as `Table::open` maps
/// repeats (table.zig:341).
fn head_bytes(paths: &[String], device: bool) -> Result<u64, Error> {
    let mut bytes: HashMap<String, u64> = HashMap::new();
    for path in paths {
        let shard = Shard::open(Path::new(path))?;
        for (key, e) in &shard.names {
            let name = strip_prefix(key);
            if !is_mtp_key(name) {
                continue;
            }
            let stored = (e.end - e.start) as u64;
            bytes.insert(
                name.to_owned(),
                if device { device_size(name, e) } else { stored },
            );
        }
    }
    Ok(bytes.values().sum())
}

/// Whether a ModelOpt checkpoint's loader reads this tensor
/// (table.zig:366).
fn loaded(key: &str) -> bool {
    key.starts_with("model.language_model.")
        || key.starts_with("lm_head.")
        || is_mtp_key(key)
        || is_mtp_key(strip_prefix(key))
}

/// The bytes one tensor takes on the device (table.zig:373).
fn device_size(key: &str, e: &Entry) -> u64 {
    let stored = (e.end - e.start) as u64;
    let values = stored / e.dtype.size() as u64;
    // an E4M3 group table is widened to BF16 at read
    if key.ends_with(".weight_scale") {
        return if e.dtype == tensorfold_safetensors::DType::F8E4M3 {
            2 * values
        } else {
            stored
        };
    }
    if widened(key) { 4 * values } else { stored }
}

/// Whether the loader reads this tensor as fp32 on the device
/// (table.zig:382).
fn widened(key: &str) -> bool {
    if key.ends_with("conv1d.weight") {
        return true;
    }
    if key.ends_with(".A_log") || key.ends_with(".dt_bias") {
        return true;
    }
    // every RMS weight, including `pre_fc_norm_embedding` and `norm_e`
    key.ends_with(".weight") && key.contains("norm")
}

/// The `mtp*.safetensors` files in `dir`, sorted (table.zig:390).
fn mtp_side(dir: &str, out: &mut Vec<String>) -> Result<(), Error> {
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e.into()),
    };
    for entry in entries {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if is_mtp_name(&name) {
            out.push(format!("{dir}/{name}"));
        }
    }
    out.sort();
    Ok(())
}

fn contains_lower(name: &str, needle: &str) -> bool {
    let name = name.as_bytes();
    let needle = needle.as_bytes();
    (0..=name.len().saturating_sub(needle.len()))
        .any(|i| name[i..i + needle.len()].eq_ignore_ascii_case(needle))
}

/// One classification for the side collector, the directory listing and the
/// index's weight map (table.zig:414).
pub fn is_mtp_name(name: &str) -> bool {
    name.ends_with(".safetensors") && contains_lower(name, "mtp")
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_core::checkpoint_fixture::{self, Entry as FixtureEntry};

    #[test]
    fn mtp_in_a_file_name_keeps_it_out_of_the_models_files() {
        assert!(contains_lower("Model-MTP-4bit.safetensors", "mtp"));
        assert!(!contains_lower("model-00001-of-00004.safetensors", "mtp"));
    }

    fn dir(tag: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("fz-table-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn write_shard(path: &std::path::Path, names: &[&str]) {
        let payload = [0u8; 8];
        let entries: Vec<FixtureEntry> = names
            .iter()
            .map(|n| FixtureEntry {
                name: n,
                dtype: "U8",
                shape: &[8],
                bytes: &payload,
            })
            .collect();
        checkpoint_fixture::write(path, &entries).unwrap();
    }

    /// A directory lists its model shards apart from its MTP side files, and
    /// the index keeps only the backbone's.
    #[test]
    fn the_files_split_the_model_from_the_head() {
        let d = dir("files");
        let text = d.join("model-00001-of-00002.safetensors");
        write_shard(&text, &["model.language_model.a.weight", "vision.x"]);
        write_shard(
            &d.join("model-00002-of-00002.safetensors"),
            &["lm_head.weight"],
        );
        write_shard(
            &d.join("Model-MTP-4bit.safetensors"),
            &["mtp.norm_e.weight"],
        );
        let dir = d.to_str().unwrap();
        let all = Files::list(dir).unwrap();
        assert_eq!(all.model.len(), 2);
        assert_eq!(all.side.len(), 1);
        assert!(all.side[0].ends_with("Model-MTP-4bit.safetensors"));
        // the index keeps the text tower and head shards
        let index = serde_json::json!({"weight_map": {
            "model.language_model.a.weight": "model-00001-of-00002.safetensors",
            "vision.x": "model-00001-of-00002.safetensors",
            "lm_head.weight": "model-00002-of-00002.safetensors"
        }});
        std::fs::write(d.join("model.safetensors.index.json"), index.to_string()).unwrap();
        let indexed = Files::indexed(dir, false).unwrap();
        assert_eq!(indexed.model.len(), 2);
        // a head key pulls its shard in too when MTP is read
        let mtp = Files::indexed(dir, true).unwrap();
        assert_eq!(mtp.model.len(), 2);
        assert_eq!(mtp.side.len(), 1);
        // the side file holds the head's first norm
        let source = mtp.mtp_source().unwrap().unwrap();
        assert!(source.side && !source.main);
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// The table is a shared `Store`: a reader asks by reference and the used
    /// flag still marks.
    #[test]
    fn the_table_reads_as_a_shared_store() {
        use tensorfold_core::quant::fp8::Store;
        let d = dir("store");
        let path = d.join("model.safetensors");
        write_shard(&path, &["a.weight"]);
        let t = Table::open(
            &[path.to_str().unwrap().to_owned()],
            "",
            aggregate::Config::Bf16(()),
        )
        .unwrap();
        let e = Store::get(&t, "a.weight").unwrap();
        assert_eq!(e.data.len(), 8);
        assert_eq!(t.unused(), 0);
        assert!(Store::get(&t, "missing").is_err());
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// The table strips the loader's prefix, hands out tensors marking them used,
    /// and widths come from the MLX table.
    #[test]
    fn the_table_strips_and_tracks_its_tensors() {
        let d = dir("table");
        let path = d.join("model-00001-of-00002.safetensors");
        write_shard(
            &path,
            &[
                "language_model.model.layers.0.mlp.gate.weight",
                "language_model.lm_head.weight",
            ],
        );
        let paths = vec![path.to_str().unwrap().to_owned()];
        let quant = aggregate::Config::Mlx(mlx_widths::Config {
            global: mlx_widths::Width { bits: 4, group: 64 },
            overrides: HashMap::from([(
                "model.layers.0.mlp.gate".to_owned(),
                Some(mlx_widths::Width { bits: 8, group: 32 }),
            )]),
            modules: HashMap::new(),
        });
        let mut t = Table::open(&paths, "language_model.", quant).unwrap();
        assert!(t.has("model.layers.0.mlp.gate.weight"));
        assert!(!t.has("language_model.model.layers.0.mlp.gate.weight"));
        assert_eq!(
            t.width("model.layers.0.mlp.gate").unwrap(),
            mlx_widths::Width { bits: 8, group: 32 }
        );
        // the stripped prefix back on finds the same entry
        assert_eq!(
            t.width("layers.0.mlp.gate").unwrap(),
            mlx_widths::Width { bits: 4, group: 64 }
        );
        let _ = t.get("model.layers.0.mlp.gate.weight").unwrap();
        assert_eq!(t.unused(), 1);
        t.skip("lm_head");
        assert_eq!(t.unused(), 0);
        assert_eq!(t.keys().count(), 2);
        std::fs::remove_dir_all(&d).unwrap();
    }
}
