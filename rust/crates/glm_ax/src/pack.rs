//! A GLM-5.3 MLX folder read for admission: config.json and each shard's
//! header, no tensor byte mapped or read.
//!
//! Port of `zig/src/families/glm_ax/pack.zig` (77 lines).

use std::collections::BTreeMap;
use std::path::Path;

use crate::config::{self, Config};
use crate::map::{self, Entry, Options, Refusal, Report};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Config(config::Error),
    DuplicateGlmTensor,
    NoSafetensors,
    BadSafetensors,
    DuplicateName,
    Io,
}

impl Error {
    fn name(self) -> &'static str {
        match self {
            Error::Config(e) => e.name(),
            Error::DuplicateGlmTensor => "DuplicateGlmTensor",
            Error::NoSafetensors => "NoSafetensors",
            Error::BadSafetensors => "BadSafetensors",
            Error::DuplicateName => "DuplicateName",
            Error::Io => "Io",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

#[derive(Debug)]
pub struct Pack {
    pub config: Config,
    pub entries: BTreeMap<String, Entry>,
    pub report: Report,
    pub files: usize,
}

impl Pack {
    /// The named reason the family refuses this folder, or nothing.
    ///
    /// Upstream: `pack.zig  pub fn admit`.
    pub fn admit(&self, o: Options) -> Result<(), Refusal> {
        match self.report.refusal(o) {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
}

/// `dir`'s config and its headers against the map.
///
/// Upstream: `pack.zig  pub fn open`.
pub fn open(dir: &Path, o: Options) -> Result<Pack, Error> {
    let config = config::read(dir).map_err(Error::Config)?;
    let mut shards: Vec<_> = std::fs::read_dir(dir)
        .map_err(|_| Error::Io)?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("safetensors"))
        .collect();
    shards.sort();
    if shards.is_empty() {
        return Err(Error::NoSafetensors);
    }
    let mut entries = BTreeMap::new();
    for path in &shards {
        let bytes = std::fs::read(path).map_err(|_| Error::Io)?;
        if bytes.len() < 8 {
            return Err(Error::BadSafetensors);
        }
        let hlen = u64::from_le_bytes(bytes[..8].try_into().unwrap());
        let body = usize::try_from(hlen).map_err(|_| Error::BadSafetensors)?;
        if body > bytes.len() - 8 {
            return Err(Error::BadSafetensors);
        }
        let header = std::str::from_utf8(&bytes[8..8 + body])
            .map_err(|_| Error::BadSafetensors)?;
        let parsed = tensorfold_safetensors::safetensors::parse_header(
            header,
            bytes.len() - 8 - body,
        )
        .map_err(|_| Error::BadSafetensors)?;
        for (name, e) in &parsed {
            if entries.contains_key(name) {
                return Err(Error::DuplicateGlmTensor);
            }
            entries.insert(
                name.clone(),
                Entry {
                    dtype: e.dtype,
                    shape: e.shape.clone(),
                    bytes: e.end - e.start,
                },
            );
        }
    }
    let report = map::check(&config, &entries, o).map_err(|_| Error::DuplicateName)?;
    let head = report.head;
    let config = config::headed(config, head).map_err(Error::Config)?;
    Ok(Pack {
        config,
        entries,
        report,
        files: shards.len(),
    })
}

fn listed(names: &[String]) -> String {
    match names.len() {
        0 => String::new(),
        1 => names[0].clone(),
        n => format!("{} and {} more", names[0], n - 1),
    }
}

/// A named refusal the server sentence describes (upstream's `anyerror`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Failure {
    Config(config::Error),
    Shard(Error),
    Refusal(Refusal),
    NoSafetensors,
}

impl Failure {
    fn name(self) -> &'static str {
        match self {
            Failure::Config(e) => e.name(),
            Failure::Shard(e) => e.name(),
            Failure::Refusal(e) => e.name(),
            Failure::NoSafetensors => "NoSafetensors",
        }
    }
}

/// What the server says for `e` from `open` or `admit` on `dir`.
///
/// Upstream: `pack.zig  pub fn sentence`.
#[must_use]
pub fn sentence(dir: &str, e: Failure, report: Option<&Report>) -> String {
    let only = "GLM-5.3 on MLX weights is read at 4 bits in groups of 64 (mlx-q4g64) and nothing else";
    match e {
        Failure::Config(config::Error::NotGlmMoeDsa) => {
            format!("{dir} is not a glm_moe_dsa checkpoint")
        }
        Failure::Config(config::Error::NotMlxAffine) => {
            format!("{dir}'s config.json has no MLX affine quantization block: {only}")
        }
        Failure::Config(config::Error::UnsupportedGlmQuantization) => {
            let names: &[String] = report.map_or(&[], |r| r.names(Refusal::UnsupportedGlmQuantization));
            if names.is_empty() {
                format!("{dir}'s config.json names another width: {only}")
            } else {
                format!("{dir} stores {}: {only}", listed(names))
            }
        }
        Failure::Config(config::Error::UnsupportedGlmShape) => {
            format!("{dir}'s config.json is not GLM-5.3's shape (UnsupportedGlmShape)")
        }
        Failure::Config(config::Error::UnsupportedRope) => {
            format!("{dir}'s config.json is not GLM-5.3's shape (UnsupportedRope)")
        }
        Failure::Config(config::Error::BadConfig) => {
            format!("{dir}'s config.json is not GLM-5.3's shape (BadConfig)")
        }
        Failure::Refusal(r) => match r {
            Refusal::UnsupportedGlmQuantization => {
                let names: &[String] = report.map_or(&[], |rp| rp.names(r));
                if names.is_empty() {
                    format!("{dir}'s config.json names another width: {only}")
                } else {
                    format!("{dir} stores {}: {only}", listed(names))
                }
            }
            Refusal::MissingGlmTensor => {
                format!("{dir} has no tensor {}", listed(report.map_or(&[], |rp| rp.names(r))))
            }
            Refusal::UnexpectedGlmTensor => format!(
                "{dir} holds {} in a dtype or shape GLM-5.3's config does not give",
                listed(report.map_or(&[], |rp| rp.names(r)))
            ),
            Refusal::UnknownGlmTensor => format!(
                "{dir} holds a tensor GLM-5.3's weight map does not name: {}",
                listed(report.map_or(&[], |rp| rp.names(r)))
            ),
            Refusal::GlmMtpHeadMissing => format!(
                "drafts are on but {dir} has no GLM-5.3 MTP head under mtp.* names: serve it with --no-drafts, or the folder that holds the head"
            ),
        },
        other => format!(
            "the native GLM-5.3 (MLX affine) engine cannot load {dir} ({})",
            other.name()
        ),
    }
}
