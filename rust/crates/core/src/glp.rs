//! A GLP control vector, read and written; implements the GLP format defined
//! by the `weightless` project (@msuiche).
//!
//! Port of `zig/src/core/glp.zig` (485 lines) and its walks
//! (`glp_test.zig` 594 lines, `glp_publication_test.zig` 182 lines). The
//! container's arena becomes Rust borrowing for metadata and owned vectors for
//! the directions; `Why` keeps upstream's 320-byte bound as an owned string.

use std::fmt::Write as _;

use sha2::{Digest, Sha256};

use crate::glp_container::{self, Entry, File, OutTensor, Problem, Value};

/// Why a file was refused, in one sentence the server prints.
///
/// Upstream: `glp.zig:7  pub const Why`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Why {
    text: String,
}

impl Why {
    /// Records the sentence, cut at upstream's 320-byte buffer bound.
    ///
    /// Upstream: `glp.zig:11  pub fn set`.
    pub fn set(&mut self, text: impl Into<String>) {
        let text = text.into();
        let mut end = text.len().min(320);
        while end > 0 && !text.is_char_boundary(end) {
            end -= 1;
        }
        self.text = text[..end].to_string();
    }

    /// The recorded sentence.
    ///
    /// Upstream: `glp.zig:17  pub fn text`.
    pub fn text(&self) -> &str {
        &self.text
    }
}

/// Why a vector was refused.
///
/// Upstream: `glp.zig:22  pub const Error` (`BadGlpVector` plus the allocator
/// error, which Rust ownership removes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadGlpVector,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("bad GLP vector")
    }
}

impl std::error::Error for Error {}

/// The mode word a file may carry and this reader applies: h += alpha*d,
/// llama.cpp's control vector, a bias.
///
/// Upstream: `glp.zig:25  const add_mode`.
const ADD_MODE: &[u8] = b"add";

/// One layer's direction: its zero-based layer id and the vector itself.
///
/// Upstream: `glp.zig:28  pub const Layer`.
#[derive(Clone, Debug, PartialEq)]
pub struct Layer {
    pub id: u32,
    pub dir: Vec<f32>,
}

/// What the file says about itself: the keys a consumer reads before it reads
/// the directions.
///
/// Upstream: `glp.zig:34  pub const Publication`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Publication<'a> {
    /// What the file calls itself: general.name.
    pub name: Option<&'a [u8]>,
    /// What the file says it is: general.description.
    pub description: Option<&'a [u8]>,
    /// Who derived it: general.author.
    pub author: Option<&'a [u8]>,
    /// The licence the file is under: general.license.
    pub license: Option<&'a [u8]>,
    /// The model family a consumer matches against: controlvector.model_hint.
    pub model_hint: Option<&'a [u8]>,
    /// What the strength does, as it was measured: glp.measured_effect.
    pub measured_effect: Option<&'a [u8]>,
    /// The day the file was made: glp.created.
    pub created: Option<&'a [u8]>,
}

/// A vector read whole and accepted.
///
/// Upstream: `glp.zig:52  pub const Vector`.
#[derive(Clone, Debug, PartialEq)]
pub struct Vector<'a> {
    pub alpha: f32,
    pub hook_point: &'a [u8],
    pub derived_at: &'a [u8],
    pub base_model: &'a [u8],
    pub base_revision: &'a [u8],
    pub method: &'a [u8],
    pub contrast: &'a [u8],
    pub width: usize,
    pub layers: Vec<Layer>,
    pub sha256: [u8; 32],
    /// Whether the file's own content digest key was parsed and checked against
    /// its tensors.
    pub claims_digest: bool,
    /// The SHA-256 of the file's exact bytes, as the reader was handed them.
    pub file_sha256: [u8; 32],
    pub transferred: bool,
    pub publication: Publication<'a>,
}

/// The control vector a serve applies to the residual stream (--glp).
///
/// Upstream: `glp.zig:72  pub const Glp`.
#[derive(Clone, Debug, PartialEq)]
pub struct Glp<'a> {
    /// The file's vector: one direction per layer and the checkpoint it was
    /// derived from.
    pub vector: Vector<'a>,
    /// The strength in force: --glp-alpha, or the file's own alpha_default.
    pub alpha: f32,
}

/// The residual site this reader applies at, the one llama.cpp's control
/// vectors name.
///
/// Upstream: `glp.zig:80  pub const residual_site`.
pub const RESIDUAL_SITE: &str = "residual_stream_post_layer";

/// Records the refusal sentence and returns the bad-vector error.
///
/// Upstream: `glp.zig:82  fn refuse`.
fn refuse(why: &mut Why, message: impl Into<String>) -> Error {
    why.set(message);
    Error::BadGlpVector
}

fn show(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

fn trim_spaces(mut b: &[u8]) -> &[u8] {
    while let Some(rest) = b.strip_prefix(b" ") {
        b = rest;
    }
    while let Some(rest) = b.strip_suffix(b" ") {
        b = rest;
    }
    b
}

fn parse_u32_decimal(bytes: &[u8]) -> Option<u32> {
    std::str::from_utf8(bytes).ok()?.parse::<u32>().ok()
}

/// The direction's layer id, or null when the tensor is not one.
///
/// Upstream: `glp.zig:88  fn directionId`.
fn direction_id(name: &[u8]) -> Option<u32> {
    let tail = name.strip_prefix(b"direction.")?;
    if tail.is_empty() || !tail.iter().all(u8::is_ascii_digit) {
        return None;
    }
    parse_u32_decimal(tail)
}

/// The digest over the tensor bytes; the file's own key names the vectors it
/// covers.
///
/// Upstream: `glp.zig:97  fn digest`.
fn digest(file: &File<'_>, only_directions: bool) -> Option<[u8; 32]> {
    let mut h = Sha256::new();
    for t in &file.tensors {
        if only_directions && direction_id(t.name).is_none() {
            continue;
        }
        let raw = file.bytes_of(t)?;
        h.update(raw);
    }
    Some(h.finalize().into())
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[usize::from(b >> 4)] as char);
        out.push(HEX[usize::from(b & 0x0f)] as char);
    }
    out
}

/// Read a vector whole and accept it, or refuse it with a reason; the strings
/// borrow `bytes` and the layers own their directions.
///
/// Upstream: `glp.zig:110  pub fn read`.
pub fn read<'b>(bytes: &'b [u8], why: &mut Why) -> Result<Vector<'b>, Error> {
    if bytes.len() < 8 {
        return Err(refuse(
            why,
            "the file is too short to be a control vector",
        ));
    }
    let file = parse_container(bytes, why)?;

    let mut glp_keys: usize = 0;
    for e in &file.entries {
        // The keys whose meaning the spec version decides; alpha and the digest
        // mean the same in every version.
        let interpretation = e.key == b"glp.mode".as_slice()
            || e.key == b"glp.rank".as_slice()
            || e.key == b"glp.orthonormal".as_slice()
            || e.key == b"glp.hook_point".as_slice()
            || e.key == b"glp.derived_at".as_slice()
            || e.key == b"glp.dir_scales".as_slice()
            || e.key == b"glp.layer_scales".as_slice();
        if interpretation {
            glp_keys += 1;
        }
    }

    // Only an add vector is applied: a mode the file names, in either key, has
    // to be the word add.
    for key in [b"glp.mode".as_slice(), b"dspark.mode".as_slice()] {
        if file.find(key).is_none() {
            continue;
        }
        let Some(mode) = file.str(key) else {
            return Err(refuse(
                why,
                format!(
                    "the file's {} is not text; this reader applies add vectors only",
                    show(key)
                ),
            ));
        };
        if mode == b"project".as_slice() {
            return Err(refuse(
                why,
                "the file's mode is project; this reader applies add vectors only",
            ));
        }
        if mode != ADD_MODE {
            return Err(refuse(
                why,
                "the file's mode is not one this reader applies; it applies add vectors only",
            ));
        }
    }

    // Absent is the only pass to the unversioned path: a present value that is
    // not an integer is refused below.
    if file.find(b"glp.spec_version").is_some() {
        let Some(version) = file.num(b"glp.spec_version") else {
            return Err(refuse(why, "glp.spec_version is not an unsigned integer"));
        };
        if version != 1 {
            return Err(refuse(
                why,
                format!("glp.spec_version {version}; this reader implements version 1"),
            ));
        }
    } else if glp_keys > 0 {
        return Err(refuse(
            why,
            "the file carries glp keys but no glp.spec_version",
        ));
    }
    for k in [b"glp.dir_scales".as_slice(), b"glp.layer_scales".as_slice()] {
        if file.find(k).is_some() {
            return Err(refuse(
                why,
                format!(
                    "the file carries {}: per-direction and per-layer scales are not implemented",
                    show(k)
                ),
            ));
        }
    }

    if glp_keys > 0 {
        let rank = match file.num(b"glp.rank") {
            Some(rank) => rank,
            None => {
                if file.find(b"glp.rank").is_some() {
                    return Err(refuse(why, "glp.rank is not an integer"));
                }
                1
            }
        };
        if rank != 1 {
            return Err(refuse(
                why,
                format!("glp.rank {rank}; this reader implements rank 1"),
            ));
        }
        let Some(site) = strict_text(&file, b"glp.hook_point", why)? else {
            return Err(refuse(why, "the file names no glp.hook_point"));
        };
        if site != RESIDUAL_SITE.as_bytes() {
            return Err(refuse(
                why,
                format!(
                    "the file's hook point is {}; this reader applies at {RESIDUAL_SITE}",
                    show(site)
                ),
            ));
        }
    }

    let mut layers: Vec<Layer> = Vec::new();
    let mut width: usize = 0;
    for t in &file.tensors {
        let Some(id) = direction_id(t.name) else {
            continue;
        };
        if id == 0 {
            return Err(refuse(
                why,
                "the file holds direction.0; layer 0 is not steerable",
            ));
        }
        if t.kind != glp_container::F32_TYPE {
            return Err(refuse(
                why,
                format!("{} is not fp32", show(t.name)),
            ));
        }
        if t.dims.len() != 1 {
            return Err(refuse(
                why,
                format!("{} is not one dimensional", show(t.name)),
            ));
        }
        let dim = t.dims[0] as usize;
        if width == 0 {
            width = dim;
        } else if width != dim {
            return Err(refuse(
                why,
                format!(
                    "{} is {dim} wide; the other directions are {width}",
                    show(t.name)
                ),
            ));
        }
        let Some(raw) = file.bytes_of(t) else {
            return Err(refuse(
                why,
                format!("{} points past the file", show(t.name)),
            ));
        };
        let dir: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        layers.push(Layer { id, dir });
    }
    if layers.is_empty() {
        return Err(refuse(why, "the file holds no direction tensors"));
    }
    layers.sort_by_key(|l| l.id);
    // "direction.5" and "direction.05" both parse as layer 5; refuse a file that
    // names one layer twice.
    for pair in layers.windows(2) {
        if pair[0].id == pair[1].id {
            return Err(refuse(
                why,
                format!("the file holds two directions for layer {}", pair[0].id),
            ));
        }
    }

    if let Some(list) = strict_text(&file, b"glp.layer_ids_zero_based", why)? {
        let mut i: usize = 0;
        for part in list.split(|&b| b == b',') {
            if i >= layers.len() {
                return Err(refuse(why, "the file names more layers than it holds"));
            }
            let Some(id) = parse_u32_decimal(trim_spaces(part)) else {
                return Err(refuse(
                    why,
                    "the file's layer id list is not a number list",
                ));
            };
            if id != layers[i].id {
                return Err(refuse(
                    why,
                    format!(
                        "the file's layer id {id} does not match its tensor's {}",
                        layers[i].id
                    ),
                ));
            }
            i += 1;
        }
        if i != layers.len() {
            return Err(refuse(
                why,
                format!("the file names {i} layers and holds {}", layers.len()),
            ));
        }
    }

    // A direction is applied as it stands, so a NaN or an infinity is refused.
    for l in &layers {
        for &v in &l.dir {
            if !v.is_finite() {
                return Err(refuse(
                    why,
                    format!("layer {}'s direction holds a value that is not finite", l.id),
                ));
            }
        }
    }

    // The digest a file reports as verified is the one its parsed key holds,
    // never a string that merely reads like it.
    let (sha, claims_digest) = if let Some(claimed) = file.str(b"glp.content_sha256") {
        let all = match digest(&file, false) {
            Some(all) => all,
            None => return Err(refuse(why, "the file's tensors point past its end")),
        };
        let dirs = match digest(&file, true) {
            Some(dirs) => dirs,
            None => return Err(refuse(why, "the file's tensors point past its end")),
        };
        // The file may claim the digest over every tensor or over the directions
        // alone; the match decides.
        let hex_all = hex_lower(&all);
        let hex_dirs = hex_lower(&dirs);
        let sha = if hex_all.as_bytes() == claimed {
            all
        } else if hex_dirs.as_bytes() == claimed {
            dirs
        } else {
            return Err(refuse(
                why,
                "the file's content digest does not match its vectors",
            ));
        };
        (sha, true)
    } else {
        if file.find(b"glp.content_sha256").is_some() {
            return Err(refuse(why, "glp.content_sha256 is not text"));
        }
        (digest(&file, true).unwrap_or([0; 32]), false)
    };

    let hook = match strict_text(&file, b"glp.hook_point", why)? {
        Some(hook) => hook,
        None => RESIDUAL_SITE.as_bytes(),
    };
    let derived = match strict_text(&file, b"glp.derived_at", why)? {
        Some(derived) => derived,
        None => hook,
    };
    let base_model_key = strict_text(&file, b"glp.base_model", why)?;
    let base_repo_url = strict_text(&file, b"general.base_model.0.repo_url", why)?;
    let base_revision = strict_text(&file, b"glp.base_revision", why)?;

    let file_sha256: [u8; 32] = Sha256::digest(bytes).into();

    let alpha = match file.find(b"glp.alpha_default") {
        Some(Value::F32(x)) => *x,
        Some(Value::F64(x)) => *x as f32,
        Some(_) => {
            return Err(refuse(
                why,
                "glp.alpha_default is not a floating-point strength",
            ));
        }
        None => 1.0,
    };

    Ok(Vector {
        file_sha256,
        alpha,
        hook_point: hook,
        derived_at: derived,
        base_model: base_model_key.or(base_repo_url).unwrap_or(b""),
        base_revision: base_revision.unwrap_or(b""),
        method: file.str(b"glp.method").unwrap_or(b""),
        contrast: file.str(b"glp.contrast").unwrap_or(b""),
        width,
        layers,
        sha256: sha,
        claims_digest,
        transferred: derived != hook,
        publication: Publication {
            name: file.str(b"general.name"),
            description: file.str(b"general.description"),
            author: file.str(b"general.author"),
            license: file.str(b"general.license"),
            model_hint: file.str(b"controlvector.model_hint"),
            measured_effect: file.str(b"glp.measured_effect"),
            created: file.str(b"glp.created"),
        },
    })
}

/// Check the vector against the model it would steer: its width and the
/// checkpoint it came from.
///
/// Upstream: `glp.zig:256  pub fn checkModel`.
pub fn check_model(
    v: &Vector<'_>,
    hidden: usize,
    base_model: &[u8],
    why: &mut Why,
) -> Result<(), Error> {
    if v.width != hidden {
        return Err(refuse(
            why,
            format!(
                "the vector's directions are {} wide; the model is {hidden}",
                v.width
            ),
        ));
    }
    if !base_model.is_empty() && !v.base_model.is_empty() && !same_model(v.base_model, base_model)
    {
        return Err(refuse(
            why,
            format!(
                "the vector is for {}; the model is {}",
                show(v.base_model),
                show(base_model)
            ),
        ));
    }
    Ok(())
}

/// The text a key holds, null when the key is absent; a present non-string value
/// is refused, not skipped.
///
/// Upstream: `glp.zig:264  fn strictText`.
fn strict_text<'b>(
    file: &File<'b>,
    key: &[u8],
    why: &mut Why,
) -> Result<Option<&'b [u8]>, Error> {
    let Some(value) = file.find(key) else {
        return Ok(None);
    };
    match value {
        Value::String(s) => Ok(Some(*s)),
        _ => Err(refuse(why, format!("{} is not text", show(key)))),
    }
}

/// The hub's URL prefix: a base model named by URL names the repo that follows
/// it.
///
/// Upstream: `glp.zig:273  pub const hub_prefix`.
pub const HUB_PREFIX: &str = "https://huggingface.co/";

/// A repo id, whether the file names the model as an id or as the hub's URL for
/// it.
///
/// Upstream: `glp.zig:276  pub fn repoId`.
pub fn repo_id(name: &[u8]) -> &[u8] {
    match name.strip_prefix(HUB_PREFIX.as_bytes()) {
        Some(rest) => rest,
        None => name,
    }
}

/// The shortest revision prefix accepted as a match when both names are long
/// enough.
///
/// Upstream: `glp.zig:280  const short_commit`.
const SHORT_COMMIT: usize = 7;

fn starts_with_ignore_ascii_case(haystack: &[u8], prefix: &[u8]) -> bool {
    haystack.len() >= prefix.len() && haystack[..prefix.len()].eq_ignore_ascii_case(prefix)
}

/// Upstream: `glp.zig:282  fn revisionMatches`.
fn revision_matches(a: &[u8], b: &[u8]) -> bool {
    if a.eq_ignore_ascii_case(b) {
        return true;
    }
    if a.len().min(b.len()) < SHORT_COMMIT {
        return false;
    }
    starts_with_ignore_ascii_case(a, b) || starts_with_ignore_ascii_case(b, a)
}

/// Reject a snapshot revision mismatch when both vector and served model name
/// the same cached repository.
///
/// Upstream: `glp.zig:289  pub fn checkRevision`.
pub fn check_revision(
    v: &Vector<'_>,
    base_model: &[u8],
    revision: &[u8],
    why: &mut Why,
) -> Result<(), Error> {
    if base_model.is_empty()
        || v.base_model.is_empty()
        || v.base_revision.is_empty()
        || revision.is_empty()
    {
        return Ok(());
    }
    if !repo_id(v.base_model).eq_ignore_ascii_case(repo_id(base_model)) {
        return Ok(());
    }
    if !revision_matches(v.base_revision, revision) {
        return Err(refuse(
            why,
            format!(
                "the vector is for revision {}; the model is revision {}",
                zig_string_escape(v.base_revision),
                zig_string_escape(revision)
            ),
        ));
    }
    Ok(())
}

/// The served checkpoint is the vector's model when it is that model or a
/// conversion of it.
///
/// Upstream: `glp.zig:298  fn sameModel`.
fn same_model(base: &[u8], served: &[u8]) -> bool {
    if base == served {
        return true;
    }
    name_of(served).starts_with(name_of(base))
}

/// A repo id's model name: what follows its owner.
///
/// Upstream: `glp.zig:304  fn nameOf`.
fn name_of(repo: &[u8]) -> &[u8] {
    match repo.iter().rposition(|&b| b == b'/') {
        Some(i) => &repo[i + 1..],
        None => repo,
    }
}

/// The container's metadata and tensor headers.
///
/// Upstream: `glp.zig:310  fn parseContainer`.
fn parse_container<'b>(bytes: &'b [u8], why: &mut Why) -> Result<File<'b>, Error> {
    let mut problem = Problem::default();
    match glp_container::parse(bytes, &mut problem) {
        Ok(file) => Ok(file),
        Err(_) => {
            // A cursor that runs out of bytes names no rule: say so rather than
            // print an empty reason.
            if problem.text().is_empty() {
                problem.set("the file ends before its metadata is complete".to_string());
            }
            Err(refuse(why, problem.text().to_string()))
        }
    }
}

/// Upstream's `std.zig.fmtString` escaping: tabs, newlines, carriage returns,
/// backslashes and quotes are named; control characters, invalid UTF-8,
/// non-ASCII line endings and byte order marks are hex-encoded; everything else
/// passes through.
fn zig_string_escape(bytes: &[u8]) -> String {
    fn hex(out: &mut String, b: u8) {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        out.push_str("\\x");
        out.push(HEX[usize::from(b >> 4)] as char);
        out.push(HEX[usize::from(b & 0x0f)] as char);
    }

    fn sequence_len(b: u8) -> usize {
        match b {
            0xc2..=0xdf => 2,
            0xe0..=0xef => 3,
            0xf0..=0xf4 => 4,
            _ => 1,
        }
    }

    let mut out = String::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        match b {
            b'\t' => {
                out.push_str("\\t");
                i += 1;
            }
            b'\n' => {
                out.push_str("\\n");
                i += 1;
            }
            b'\r' => {
                out.push_str("\\r");
                i += 1;
            }
            b'\\' => {
                out.push_str("\\\\");
                i += 1;
            }
            b'"' => {
                out.push_str("\\\"");
                i += 1;
            }
            0x00..=0x08 | 0x0b | 0x0c | 0x0e..=0x1f | 0x7f => {
                hex(&mut out, b);
                i += 1;
            }
            0x20 | 0x21 | 0x23..=0x5b | 0x5d..=0x7e => {
                out.push(b as char);
                i += 1;
            }
            0x80..=0xff => {
                let len = sequence_len(b);
                if len > 1 && i + len <= bytes.len() {
                    if let Ok(s) = std::str::from_utf8(&bytes[i..i + len]) {
                        let special = matches!(
                            s.chars().next(),
                            Some('\u{feff}' | '\u{0085}' | '\u{2028}' | '\u{2029}')
                        );
                        if special {
                            for &raw in &bytes[i..i + len] {
                                hex(&mut out, raw);
                            }
                        } else {
                            out.push_str(s);
                        }
                        i += len;
                        continue;
                    }
                }
                hex(&mut out, b);
                i += 1;
            }
        }
    }
    out
}

/// The checkpoint a vector names, escaped, with its revision when it names one;
/// never raw log text.
///
/// Upstream: `glp.zig:322  pub fn baseLine`. Upstream writes into a fixed
/// buffer; Rust returns the same text owned.
pub fn base_line(v: &Vector<'_>) -> String {
    if v.base_model.is_empty() {
        "an unnamed checkpoint".to_string()
    } else {
        let mut out = zig_string_escape(v.base_model);
        if !v.base_revision.is_empty() {
            out.push_str(" @ ");
            out.push_str(&zig_string_escape(v.base_revision));
        }
        out
    }
}

/// What a producer writes: the vector's fields and one direction per layer.
///
/// Upstream: `glp.zig:334  pub const WriteSpec`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WriteSpec<'a> {
    pub alpha: f32,
    pub hook_point: &'a [u8],
    pub derived_at: Option<&'a [u8]>,
    pub base_model: &'a [u8],
    pub base_revision: &'a [u8],
    pub method: &'a [u8],
    pub contrast: &'a [u8],
    /// What the file says about itself; the keys a consumer reads before it
    /// reads the directions.
    pub publication: Publication<'a>,
    pub layers: &'a [Layer],
}

impl Default for WriteSpec<'_> {
    fn default() -> Self {
        WriteSpec {
            alpha: 1.0,
            hook_point: RESIDUAL_SITE.as_bytes(),
            derived_at: None,
            base_model: b"",
            base_revision: b"",
            method: b"",
            contrast: b"",
            publication: Publication::default(),
            layers: &[],
        }
    }
}

/// Write a vector file the way the spec names it; the returned bytes are owned
/// by the caller.
///
/// Upstream: `glp.zig:348  pub fn write`.
pub fn write(spec: WriteSpec<'_>) -> Result<Vec<u8>, Error> {
    if spec.layers.is_empty() {
        return Err(Error::BadGlpVector);
    }
    if spec.hook_point != RESIDUAL_SITE.as_bytes() {
        return Err(Error::BadGlpVector);
    }

    // The file lists its layers in ascending order, whatever order the caller
    // hands them over in.
    let mut sorted: Vec<&Layer> = spec.layers.iter().collect();
    sorted.sort_by_key(|l| l.id);

    let width = sorted[0].dir.len();
    for (i, l) in sorted.iter().enumerate() {
        if i > 0 && l.id == sorted[i - 1].id {
            return Err(Error::BadGlpVector);
        }
        if l.id == 0 || l.dir.is_empty() || l.dir.len() != width {
            return Err(Error::BadGlpVector);
        }
        if l.dir.iter().any(|v| !v.is_finite()) {
            return Err(Error::BadGlpVector);
        }
    }

    let mut payload: Vec<u8> = Vec::new();
    for l in &sorted {
        for &v in &l.dir {
            payload.extend_from_slice(&v.to_bits().to_le_bytes());
        }
    }

    // The digest covers the concatenated tensor bytes, which is what the reader
    // hashes to check the file.
    let sha: [u8; 32] = Sha256::digest(&payload).into();
    let hex = hex_lower(&sha);

    let mut ids = String::new();
    for (i, l) in sorted.iter().enumerate() {
        if i > 0 {
            ids.push(',');
        }
        let id = l.id;
        write!(ids, "{id}").expect("a string write");
    }

    let dims = [width as u64];
    let names: Vec<Vec<u8>> = sorted
        .iter()
        .map(|l| {
            let id = l.id;
            format!("direction.{id}").into_bytes()
        })
        .collect();
    let mut tensors: Vec<OutTensor<'_>> = Vec::with_capacity(sorted.len());
    let mut start: usize = 0;
    for (i, l) in sorted.iter().enumerate() {
        let len = l.dir.len() * 4;
        tensors.push(OutTensor {
            name: names[i].as_slice(),
            dims: &dims,
            kind: glp_container::F32_TYPE,
            data: &payload[start..start + len],
        });
        start += len;
    }

    let url_owned = if spec.base_model.starts_with(b"http") {
        None
    } else {
        let mut url = HUB_PREFIX.as_bytes().to_vec();
        url.extend_from_slice(spec.base_model);
        Some(url)
    };
    let url: &[u8] = match &url_owned {
        Some(url) => url.as_slice(),
        None => spec.base_model,
    };
    let is_url = url_owned.is_none();

    let mut written: Vec<Entry<'_>> = vec![
        Entry {
            key: b"general.architecture",
            value: Value::String(b"controlvector"),
        },
        Entry {
            key: b"general.alignment",
            value: Value::U32(32),
        },
        Entry {
            key: b"controlvector.layer_count",
            value: Value::U32(sorted.len() as u32),
        },
        Entry {
            key: b"glp.spec_version",
            value: Value::U32(1),
        },
        Entry {
            key: b"glp.mode",
            value: Value::String(ADD_MODE),
        },
        Entry {
            key: b"glp.rank",
            value: Value::U32(1),
        },
        Entry {
            key: b"glp.alpha_default",
            value: Value::F32(spec.alpha),
        },
        Entry {
            key: b"glp.hook_point",
            value: Value::String(spec.hook_point),
        },
        Entry {
            key: b"glp.derived_at",
            value: Value::String(spec.derived_at.unwrap_or(spec.hook_point)),
        },
        Entry {
            key: b"glp.base_model",
            value: Value::String(spec.base_model),
        },
        Entry {
            key: b"glp.base_revision",
            value: Value::String(spec.base_revision),
        },
        Entry {
            key: b"glp.method",
            value: Value::String(spec.method),
        },
        Entry {
            key: b"glp.contrast",
            value: Value::String(spec.contrast),
        },
        Entry {
            key: b"glp.layer_ids_zero_based",
            value: Value::String(ids.as_bytes()),
        },
        Entry {
            key: b"glp.content_sha256",
            value: Value::String(hex.as_bytes()),
        },
    ];
    // The model the vector came from, in the shape a consumer reads: the repo it
    // was derived from.
    if !spec.base_model.is_empty() {
        let owner = spec.base_model.iter().rposition(|&b| b == b'/');
        written.push(Entry {
            key: b"general.base_model.count",
            value: Value::U32(1),
        });
        if !is_url {
            let (org, repo_name): (&[u8], &[u8]) = match owner {
                Some(i) => (&spec.base_model[..i], &spec.base_model[i + 1..]),
                None => (b"", spec.base_model),
            };
            written.push(Entry {
                key: b"general.base_model.0.name",
                value: Value::String(repo_name),
            });
            written.push(Entry {
                key: b"general.base_model.0.organization",
                value: Value::String(org),
            });
        }
        written.push(Entry {
            key: b"general.base_model.0.version",
            value: Value::String(spec.base_revision),
        });
        written.push(Entry {
            key: b"general.base_model.0.repo_url",
            value: Value::String(url),
        });
    }
    // What the file says about itself, when the producer named it.
    let about = spec.publication;
    append_text(&mut written, b"general.name", about.name);
    append_text(&mut written, b"general.description", about.description);
    append_text(&mut written, b"general.author", about.author);
    append_text(&mut written, b"general.license", about.license);
    append_text(&mut written, b"controlvector.model_hint", about.model_hint);
    append_text(&mut written, b"glp.measured_effect", about.measured_effect);
    append_text(&mut written, b"glp.created", about.created);

    glp_container::write(&written, &tensors).map_err(|_| Error::BadGlpVector)
}

/// One more metadata key, when the producer named one.
///
/// Upstream: `glp.zig:461  fn appendText`.
fn append_text<'a>(written: &mut Vec<Entry<'a>>, key: &'a [u8], text: Option<&'a [u8]>) {
    let Some(text) = text else { return };
    written.push(Entry {
        key,
        value: Value::String(text),
    });
}

/// Write a vector read earlier back out, so a file can be rewritten with the
/// same fields.
///
/// Upstream: `glp.zig:467  pub fn writeVector`.
pub fn write_vector(v: &Vector<'_>) -> Result<Vec<u8>, Error> {
    write(WriteSpec {
        alpha: v.alpha,
        hook_point: v.hook_point,
        derived_at: Some(v.derived_at),
        base_model: v.base_model,
        base_revision: v.base_revision,
        method: v.method,
        contrast: v.contrast,
        publication: v.publication,
        layers: &v.layers,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glp_container::{Array, Type};

    /// What a container holds, so a test can bend one rule at a time.
    ///
    /// Upstream: `glp_test.zig:8  const Shape`.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum NumericText {
        Alpha,
        Rank,
        Version,
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum DigestMode {
        Correct,
        Wrong,
        Absent,
    }

    struct Shape<'a> {
        mode: Option<&'a [u8]>,
        spec_version: Option<u32>,
        rank: Option<u32>,
        hook_point: Option<&'a [u8]>,
        derived_at: Option<&'a [u8]>,
        alpha: f32,
        numeric_text: Option<NumericText>,
        layers: &'a [u32],
        width: usize,
        unit: bool,
        /// Every component's value, when a test needs one that is not finite.
        value: Option<f32>,
        digest: DigestMode,
        /// A digest key holding a number, which no file reports as verified.
        digest_not_text: bool,
        base_model: Option<&'a [u8]>,
        layer_ids_key: bool,
        layer_ids: Option<&'a [u8]>,
        /// Tensor names to write instead of "direction.<id>", so a test can name
        /// one layer twice.
        tensor_names: Option<&'a [&'a [u8]]>,
        /// A general.description value, so its text can read like a metadata key.
        description: Option<&'a [u8]>,
        extra_key: Option<&'a [u8]>,
    }

    impl Default for Shape<'_> {
        fn default() -> Self {
            Shape {
                mode: Some(b"add"),
                spec_version: Some(1),
                rank: Some(1),
                hook_point: Some(RESIDUAL_SITE.as_bytes()),
                derived_at: None,
                alpha: 1.0,
                numeric_text: None,
                layers: &[10, 11],
                width: 8,
                unit: true,
                value: None,
                digest: DigestMode::Correct,
                digest_not_text: false,
                base_model: Some(b"Qwen/Qwen3.8-27B"),
                layer_ids_key: true,
                layer_ids: None,
                tensor_names: None,
                description: None,
                extra_key: None,
            }
        }
    }

    /// The metadata a fixture writes: the key's bytes and how many keys there are.
    ///
    /// Upstream: `glp_test.zig:35  const Kv`.
    struct Kv {
        bytes: Vec<u8>,
        count: u64,
    }

    impl Kv {
        fn new() -> Kv {
            Kv {
                bytes: Vec::new(),
                count: 0,
            }
        }

        fn key(&mut self, name: &[u8]) {
            self.bytes
                .extend_from_slice(&(name.len() as u64).to_le_bytes());
            self.bytes.extend_from_slice(name);
            self.count += 1;
        }

        fn text(&mut self, name: &[u8], value: &[u8]) {
            self.key(name);
            self.bytes.extend_from_slice(&8u32.to_le_bytes());
            self.bytes
                .extend_from_slice(&(value.len() as u64).to_le_bytes());
            self.bytes.extend_from_slice(value);
        }

        fn number(&mut self, name: &[u8], value: u32) {
            self.key(name);
            self.bytes.extend_from_slice(&4u32.to_le_bytes());
            self.bytes.extend_from_slice(&value.to_le_bytes());
        }

        fn real(&mut self, name: &[u8], value: f32) {
            self.key(name);
            self.bytes.extend_from_slice(&6u32.to_le_bytes());
            self.bytes.extend_from_slice(&value.to_bits().to_le_bytes());
        }
    }

    /// Write a container holding one direction per listed layer.
    ///
    /// Upstream: `glp_test.zig:75  fn writeFixture`.
    fn write_fixture(shape: Shape<'_>) -> Vec<u8> {
        let mut payload: Vec<u8> = Vec::new();
        let mut offsets: Vec<u64> = Vec::new();
        for _ in shape.layers {
            offsets.push(payload.len() as u64);
            for _ in 0..shape.width {
                let v = shape.value.unwrap_or(if shape.unit {
                    1.0 / (shape.width as f32).sqrt()
                } else {
                    0.25
                });
                payload.extend_from_slice(&v.to_bits().to_le_bytes());
            }
        }

        let sha: [u8; 32] = Sha256::digest(&payload).into();
        let hex = hex_lower(&sha);

        let mut kv = Kv::new();
        kv.text(b"general.architecture", b"controlvector");
        kv.text(b"general.alignment", b"32");
        if let Some(m) = shape.mode {
            kv.text(b"glp.mode", m);
        }
        if shape.numeric_text == Some(NumericText::Version) {
            kv.text(b"glp.spec_version", b"1");
        } else if let Some(v) = shape.spec_version {
            kv.number(b"glp.spec_version", v);
        }
        if shape.numeric_text == Some(NumericText::Rank) {
            kv.text(b"glp.rank", b"1");
        } else if let Some(v) = shape.rank {
            kv.number(b"glp.rank", v);
        }
        if shape.numeric_text == Some(NumericText::Alpha) {
            kv.text(b"glp.alpha_default", b"1");
        } else {
            kv.real(b"glp.alpha_default", shape.alpha);
        }
        if let Some(h) = shape.hook_point {
            kv.text(b"glp.hook_point", h);
        }
        if let Some(d) = shape.derived_at {
            kv.text(b"glp.derived_at", d);
        }
        if let Some(b) = shape.base_model {
            kv.text(b"glp.base_model", b);
        }
        if shape.layer_ids_key {
            if let Some(ids) = shape.layer_ids {
                kv.text(b"glp.layer_ids_zero_based", ids);
            } else {
                let mut list = String::new();
                for (i, id) in shape.layers.iter().enumerate() {
                    if i > 0 {
                        list.push(',');
                    }
                    write!(list, "{id}").expect("a string write");
                }
                kv.text(b"glp.layer_ids_zero_based", list.as_bytes());
            }
        }
        if shape.digest_not_text {
            kv.number(b"glp.content_sha256", 0);
        } else {
            match shape.digest {
                DigestMode::Correct => kv.text(b"glp.content_sha256", hex.as_bytes()),
                DigestMode::Wrong => kv.text(
                    b"glp.content_sha256",
                    b"0000000000000000000000000000000000000000000000000000000000000000",
                ),
                DigestMode::Absent => {}
            }
        }
        if let Some(d) = shape.description {
            kv.text(b"general.description", d);
        }
        if let Some(k) = shape.extra_key {
            kv.text(k, b"0.5");
        }

        let mut out: Vec<u8> = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(shape.layers.len() as u64).to_le_bytes());
        out.extend_from_slice(&kv.count.to_le_bytes());
        out.extend_from_slice(&kv.bytes);
        for (i, id) in shape.layers.iter().enumerate() {
            let name_owned;
            let name: &[u8] = match shape.tensor_names {
                Some(names) => names[i],
                None => {
                    name_owned = format!("direction.{id}").into_bytes();
                    &name_owned
                }
            };
            out.extend_from_slice(&(name.len() as u64).to_le_bytes());
            out.extend_from_slice(name);
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&(shape.width as u64).to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&offsets[i].to_le_bytes());
        }
        while out.len() % 32 != 0 {
            out.push(0);
        }
        out.extend_from_slice(&payload);
        out
    }

    /// Upstream: `glp_test.zig:161  pub fn readOk`.
    fn read_ok(bytes: &[u8]) -> Vector<'_> {
        let mut why = Why::default();
        read(bytes, &mut why).expect("a vector")
    }

    /// Fail unless the file was refused.
    ///
    /// Upstream: `glp_test.zig:170  fn refused`.
    fn refused(bytes: &[u8]) {
        let mut why = Why::default();
        if let Err(Error::BadGlpVector) = read(bytes, &mut why) {
            return;
        }
        panic!("NotRefused");
    }

    /// The reason a file was refused.
    ///
    /// Upstream: `glp_test.zig:182  fn reason`.
    fn reason(bytes: &[u8]) -> String {
        let mut why = Why::default();
        match read(bytes, &mut why) {
            Ok(_) => panic!("NotRefused"),
            Err(Error::BadGlpVector) => why.text().to_string(),
        }
    }

    /// A unit vector of a given width, pointing along one axis.
    ///
    /// Upstream: `glp_test.zig:195  pub fn unitDir`.
    fn unit_dir(width: usize, axis: usize) -> Vec<f32> {
        let mut dir = vec![0.0; width];
        dir[axis] = 1.0;
        dir
    }

    /// The container a file holds, read with the generic reader.
    ///
    /// Upstream: `glp_test.zig:213  pub fn parseFile`.
    fn parse_file(bytes: &[u8]) -> File<'_> {
        let mut problem = Problem::default();
        match glp_container::parse(bytes, &mut problem) {
            Ok(file) => file,
            Err(_) => panic!("parse: {}", problem.text()),
        }
    }

    /// The vector a producer writes for two layers, handed over in the order a
    /// caller would hold them.
    ///
    /// Upstream: `glp_test.zig:222  fn writeSample`.
    fn write_sample() -> Vec<u8> {
        let dir10 = unit_dir(8, 0);
        let dir11 = unit_dir(8, 1);
        let layers = vec![
            Layer {
                id: 11,
                dir: dir11,
            },
            Layer {
                id: 10,
                dir: dir10,
            },
        ];
        write(WriteSpec {
            alpha: 0.75,
            base_model: b"Qwen/Qwen3.8-27B",
            base_revision: b"1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
            method: b"difference_of_means_per_layer",
            contrast: b"matched_prompts_unpaired",
            layers: &layers,
            ..WriteSpec::default()
        })
        .expect("a vector")
    }

    #[test]
    fn a_vector_with_the_metadata_a_producer_writes_is_accepted() {
        // Upstream: `glp_test.zig:240`.
        let bytes = write_fixture(Shape::default());
        let v = read_ok(&bytes);
        let want: [u8; 32] = Sha256::digest(&bytes).into();
        assert_eq!(want, v.file_sha256);
        assert_eq!(v.alpha, 1.0);
        assert_eq!(v.width, 8);
        assert_eq!(v.layers.len(), 2);
        assert_eq!(v.layers[0].id, 10);
        assert_eq!(v.layers[1].id, 11);
        assert_eq!(v.hook_point, RESIDUAL_SITE.as_bytes());
        assert_eq!(v.base_model, b"Qwen/Qwen3.8-27B");
        assert!(!v.transferred);
    }

    #[test]
    fn a_file_with_no_glp_keys_is_llama_cpps_additive_control_vector() {
        // Upstream: `glp_test.zig:259`.
        let bytes = write_fixture(Shape {
            mode: None,
            spec_version: None,
            rank: None,
            hook_point: None,
            layer_ids_key: false,
            digest: DigestMode::Absent,
            ..Shape::default()
        });
        let v = read_ok(&bytes);
        assert_eq!(v.layers.len(), 2);
    }

    #[test]
    fn a_mode_other_than_add_is_refused_project_by_name() {
        // Upstream: `glp_test.zig:268`.
        for mode in [b"scale".as_slice(), b"project".as_slice()] {
            let bytes = write_fixture(Shape {
                mode: Some(mode),
                ..Shape::default()
            });
            let why = reason(&bytes);
            assert!(why.contains("add vectors only"), "{why}");
        }
    }

    #[test]
    fn a_spec_version_this_reader_does_not_implement_is_refused() {
        // Upstream: `glp_test.zig:278`.
        let bytes = write_fixture(Shape {
            spec_version: Some(2),
            ..Shape::default()
        });
        refused(&bytes);
    }

    #[test]
    fn a_text_spec_version_with_no_other_counted_glp_key_is_refused_not_unversioned() {
        // Upstream: `glp_test.zig:284`.
        let bytes = write_fixture(Shape {
            mode: None,
            rank: None,
            hook_point: None,
            numeric_text: Some(NumericText::Version),
            layer_ids_key: false,
            digest: DigestMode::Absent,
            ..Shape::default()
        });
        refused(&bytes);
    }

    #[test]
    fn a_rank_above_one_is_refused() {
        // Upstream: `glp_test.zig:290`.
        let bytes = write_fixture(Shape {
            rank: Some(2),
            ..Shape::default()
        });
        refused(&bytes);
    }

    #[test]
    fn numeric_glp_metadata_cannot_be_text() {
        // Upstream: `glp_test.zig:296`.
        for kind in [
            NumericText::Alpha,
            NumericText::Rank,
            NumericText::Version,
        ] {
            let bytes = write_fixture(Shape {
                numeric_text: Some(kind),
                ..Shape::default()
            });
            let why = reason(&bytes);
            let key = match kind {
                NumericText::Alpha => "glp.alpha_default",
                NumericText::Rank => "glp.rank",
                NumericText::Version => "glp.spec_version",
            };
            assert!(why.contains(key), "{why}");
        }
    }

    #[test]
    fn a_hook_point_this_reader_does_not_apply_at_is_refused() {
        // Upstream: `glp_test.zig:311`.
        let bytes = write_fixture(Shape {
            hook_point: Some(b"ffn_out_pre_residual"),
            ..Shape::default()
        });
        refused(&bytes);
    }

    #[test]
    fn layer_zero_is_not_steerable() {
        // Upstream: `glp_test.zig:317`.
        let bytes = write_fixture(Shape {
            layers: &[0, 11],
            ..Shape::default()
        });
        refused(&bytes);
    }

    #[test]
    fn an_additive_direction_needs_no_unit_length() {
        // Upstream: `glp_test.zig:323`.
        let bytes = write_fixture(Shape {
            unit: false,
            ..Shape::default()
        });
        let v = read_ok(&bytes);
        assert_eq!(v.layers.len(), 2);
    }

    #[test]
    fn a_direction_that_is_not_finite_is_refused() {
        // Upstream: `glp_test.zig:331`.
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let bytes = write_fixture(Shape {
                value: Some(value),
                ..Shape::default()
            });
            let why = reason(&bytes);
            assert!(why.contains("not finite"), "{why}");
        }
    }

    #[test]
    fn a_content_digest_that_does_not_cover_the_vectors_is_refused() {
        // Upstream: `glp_test.zig:341`.
        let bytes = write_fixture(Shape {
            digest: DigestMode::Wrong,
            ..Shape::default()
        });
        refused(&bytes);
    }

    #[test]
    fn a_layer_id_list_that_disagrees_with_the_tensors_is_refused() {
        // Upstream: `glp_test.zig:347`.
        let bytes = write_fixture(Shape {
            layers: &[10, 11],
            layer_ids: Some(b"9,10"),
            ..Shape::default()
        });
        let why = reason(&bytes);
        assert!(why.contains("layer id"), "{why}");
    }

    #[test]
    fn a_vector_derived_at_another_site_is_a_warning_not_a_refusal() {
        // Upstream: `glp_test.zig:355`.
        let bytes = write_fixture(Shape {
            derived_at: Some(b"ffn_out_pre_residual"),
            ..Shape::default()
        });
        let v = read_ok(&bytes);
        assert!(v.transferred);
    }

    #[test]
    fn a_vector_whose_width_is_not_the_models_is_refused() {
        // Upstream: `glp_test.zig:364`.
        let bytes = write_fixture(Shape::default());
        let v = read_ok(&bytes);
        let mut why = Why::default();
        assert_eq!(
            check_model(&v, 4096, b"Qwen/Qwen3.8-27B", &mut why),
            Err(Error::BadGlpVector)
        );
        assert!(why.text().contains("wide"), "{}", why.text());
    }

    #[test]
    fn a_vector_for_another_checkpoint_is_refused() {
        // Upstream: `glp_test.zig:375`.
        let bytes = write_fixture(Shape::default());
        let v = read_ok(&bytes);
        let mut why = Why::default();
        assert_eq!(
            check_model(&v, 8, b"Qwen/Qwen3.5-2B", &mut why),
            Err(Error::BadGlpVector)
        );
        assert!(why.text().contains("the model is"), "{}", why.text());
    }

    #[test]
    fn a_truncated_file_is_refused_not_read_past() {
        // Upstream: `glp_test.zig:386`.
        let bytes = write_fixture(Shape::default());
        refused(&bytes[..bytes.len() - 64]);
    }

    #[test]
    fn a_file_that_ends_inside_its_metadata_is_refused_with_a_reason() {
        // Upstream: `glp_test.zig:394`.
        let mut b = Vec::new();
        // A GGUF header whose one metadata key is longer than the bytes that
        // follow it.
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes());
        b.extend_from_slice(&100u64.to_le_bytes());
        let why = reason(&b);
        assert!(!why.is_empty());
        assert!(why.contains("ends before its metadata"), "{why}");
    }

    #[test]
    fn a_written_vectors_digest_covers_its_tensor_bytes() {
        // Upstream: `glp_test.zig:410`.
        let bytes = write_sample();
        let parsed = parse_file(&bytes);
        let claimed = parsed.str(b"glp.content_sha256").expect("a digest");
        let mut h = Sha256::new();
        for t in &parsed.tensors {
            h.update(parsed.bytes_of(t).expect("tensor bytes"));
        }
        let sha: [u8; 32] = h.finalize().into();
        assert_eq!(hex_lower(&sha).as_bytes(), claimed);
    }

    #[test]
    fn a_written_vector_derived_at_another_site_is_transferred() {
        // Upstream: `glp_test.zig:425`.
        let dir = unit_dir(4, 0);
        let layers = vec![Layer { id: 10, dir }];
        let bytes = write(WriteSpec {
            hook_point: RESIDUAL_SITE.as_bytes(),
            derived_at: Some(b"ffn_out_pre_residual"),
            layers: &layers,
            ..WriteSpec::default()
        })
        .expect("a vector");
        let v = read_ok(&bytes);
        assert!(v.transferred);
        assert_eq!(v.derived_at, b"ffn_out_pre_residual");
        assert_eq!(v.hook_point, RESIDUAL_SITE.as_bytes());
    }

    #[test]
    fn a_vector_restamped_for_another_checkpoint_keeps_its_directions() {
        // Upstream: `glp_test.zig:440`.
        let bytes = write_sample();
        let read = read_ok(&bytes);
        // The same weights under another name: the directions stay, the
        // checkpoint they name changes.
        let again = write(WriteSpec {
            alpha: read.alpha,
            hook_point: read.hook_point,
            derived_at: Some(read.derived_at),
            base_model: b"mlx-community/Qwen3.8-27B-4bit",
            base_revision: b"10c35caafbb80f7dc6a7a432cdd11af10a6d4818",
            method: read.method,
            contrast: read.contrast,
            publication: read.publication,
            layers: &read.layers,
        })
        .expect("a vector");
        let reread = read_ok(&again);
        assert_eq!(reread.base_model, b"mlx-community/Qwen3.8-27B-4bit");
        assert_eq!(
            reread.base_revision,
            b"10c35caafbb80f7dc6a7a432cdd11af10a6d4818"
        );
        // The numbers and the digest over them are what they were: only the name
        // moved.
        assert_eq!(read.sha256, reread.sha256);
        assert_eq!(read.layers.len(), reread.layers.len());
        for (before, after) in read.layers.iter().zip(&reread.layers) {
            assert_eq!(before.id, after.id);
            assert_eq!(before.dir, after.dir);
        }
        // The binding moved with it: the new checkpoint takes the vector, the old
        // one does not.
        let mut why = Why::default();
        assert_eq!(
            check_model(&reread, 8, b"mlx-community/Qwen3.8-27B-4bit", &mut why),
            Ok(())
        );
        assert_eq!(
            check_model(&reread, 8, b"Qwen/Qwen3.8-27B", &mut why),
            Err(Error::BadGlpVector)
        );
    }

    #[test]
    fn a_producer_refuses_a_direction_that_is_not_finite() {
        // Upstream: `glp_test.zig:476`.
        let layers = vec![Layer {
            id: 10,
            dir: vec![f32::NAN; 4],
        }];
        assert_eq!(
            write(WriteSpec {
                layers: &layers,
                ..WriteSpec::default()
            }),
            Err(Error::BadGlpVector)
        );
    }

    #[test]
    fn a_producer_refuses_a_layer_the_reader_cannot_steer() {
        // Upstream: `glp_test.zig:485`.
        let layers = vec![Layer {
            id: 0,
            dir: unit_dir(4, 0),
        }];
        assert_eq!(
            write(WriteSpec {
                layers: &layers,
                ..WriteSpec::default()
            }),
            Err(Error::BadGlpVector)
        );
    }

    #[test]
    fn the_container_keeps_every_value_type_it_is_given() {
        // Upstream: `glp_test.zig:493`.
        let entries = [
            Entry {
                key: b"a.u8",
                value: Value::U8(7),
            },
            Entry {
                key: b"a.i8",
                value: Value::I8(-7),
            },
            Entry {
                key: b"a.u16",
                value: Value::U16(1000),
            },
            Entry {
                key: b"a.i16",
                value: Value::I16(-1000),
            },
            Entry {
                key: b"a.u32",
                value: Value::U32(100000),
            },
            Entry {
                key: b"a.i32",
                value: Value::I32(-100000),
            },
            Entry {
                key: b"a.f32",
                value: Value::F32(0.5),
            },
            Entry {
                key: b"a.bool",
                value: Value::Bool(true),
            },
            Entry {
                key: b"a.string",
                value: Value::String(b"hello"),
            },
            Entry {
                key: b"a.array",
                value: Value::Array(Array {
                    elem: Type::U32,
                    items: vec![Value::U32(1), Value::U32(2)],
                }),
            },
            Entry {
                key: b"a.u64",
                value: Value::U64(1 << 40),
            },
            Entry {
                key: b"a.i64",
                value: Value::I64(-(1 << 40)),
            },
            Entry {
                key: b"a.f64",
                value: Value::F64(0.25),
            },
        ];
        let bytes = glp_container::write(&entries, &[]).expect("a container");
        let parsed = parse_file(&bytes);
        assert_eq!(parsed.entries.len(), 13);
        assert_eq!(parsed.find(b"a.u8"), Some(&Value::U8(7)));
        assert_eq!(parsed.find(b"a.i8"), Some(&Value::I8(-7)));
        assert_eq!(parsed.find(b"a.u16"), Some(&Value::U16(1000)));
        assert_eq!(parsed.find(b"a.i16"), Some(&Value::I16(-1000)));
        assert_eq!(parsed.find(b"a.u32"), Some(&Value::U32(100000)));
        assert_eq!(parsed.find(b"a.i32"), Some(&Value::I32(-100000)));
        assert_eq!(parsed.find(b"a.f32"), Some(&Value::F32(0.5)));
        assert_eq!(parsed.find(b"a.bool"), Some(&Value::Bool(true)));
        assert_eq!(
            parsed.find(b"a.string"),
            Some(&Value::String(b"hello"))
        );
        assert_eq!(
            parsed.find(b"a.array"),
            Some(&Value::Array(Array {
                elem: Type::U32,
                items: vec![Value::U32(1), Value::U32(2)],
            }))
        );
        assert_eq!(parsed.find(b"a.u64"), Some(&Value::U64(1 << 40)));
        assert_eq!(parsed.find(b"a.i64"), Some(&Value::I64(-(1 << 40))));
        assert_eq!(parsed.find(b"a.f64"), Some(&Value::F64(0.25)));
    }

    #[test]
    fn a_conversion_of_the_vectors_model_takes_the_vector() {
        // Upstream: `glp_test.zig:531`.
        let bytes = write_fixture(Shape::default());
        let v = read_ok(&bytes);
        let mut why = Why::default();
        assert_eq!(
            check_model(&v, 8, b"TensorFold/Qwen3.8-27B-MLX-4bit", &mut why),
            Ok(())
        );
        assert_eq!(check_model(&v, 8, b"Qwen/Qwen3.8-27B", &mut why), Ok(()));
    }

    #[test]
    fn a_different_model_of_the_same_size_is_refused() {
        // Upstream: `glp_test.zig:542`.
        let bytes = write_fixture(Shape::default());
        let v = read_ok(&bytes);
        let mut why = Why::default();
        assert_eq!(
            check_model(&v, 8, b"Qwen/Qwen3.5-2B", &mut why),
            Err(Error::BadGlpVector)
        );
    }

    #[test]
    fn a_file_that_names_one_layer_twice_is_refused() {
        // Upstream: `glp_test.zig:552`.
        let names: [&[u8]; 2] = [b"direction.5", b"direction.05"];
        let bytes = write_fixture(Shape {
            layers: &[5, 5],
            tensor_names: Some(&names),
            ..Shape::default()
        });
        refused(&bytes);
        let why = reason(&bytes);
        assert!(why.contains("two directions for layer 5"), "{why}");
    }

    #[test]
    fn a_description_that_names_the_digest_key_is_not_a_claimed_digest() {
        // Upstream: `glp_test.zig:562`.
        let absent = write_fixture(Shape {
            digest: DigestMode::Absent,
            description: Some(b"the file carries glp.content_sha256 in its description"),
            ..Shape::default()
        });
        let no_digest = read_ok(&absent);
        assert!(!no_digest.claims_digest);

        let present = write_fixture(Shape {
            description: Some(b"the file carries glp.content_sha256 in its description"),
            ..Shape::default()
        });
        let digest = read_ok(&present);
        assert!(digest.claims_digest);
    }

    #[test]
    fn a_digest_key_that_is_not_text_is_refused() {
        // Upstream: `glp_test.zig:576`.
        let bytes = write_fixture(Shape {
            digest_not_text: true,
            ..Shape::default()
        });
        refused(&bytes);
        let why = reason(&bytes);
        assert!(why.contains("glp.content_sha256 is not text"), "{why}");
    }

    #[test]
    fn version_1_vectors_declaring_dir_scales_or_layer_scales_are_refused() {
        // Upstream: `glp_test.zig:585`.
        for scale_key in [b"glp.dir_scales".as_slice(), b"glp.layer_scales".as_slice()] {
            let bytes = write_fixture(Shape {
                extra_key: Some(scale_key),
                ..Shape::default()
            });
            refused(&bytes);
            let why = reason(&bytes);
            assert!(why.contains(show(scale_key).as_str()), "{why}");
        }
    }

    #[test]
    fn a_file_that_names_itself_carries_what_it_said_and_the_model_it_came_from() {
        // Upstream: `glp_publication_test.zig:8`.
        let dir = unit_dir(8, 0);
        let layers = vec![Layer { id: 10, dir }];
        let bytes = write(WriteSpec {
            base_model: b"TensorFold/Qwen3.8-27B-MLX-4bit",
            base_revision: b"22d8d538154e0e5b6f8dcb1fcc74a60a0798104c",
            publication: Publication {
                name: Some(b"Qwen3.8-27B-sample-cvec-per_layer-L10-58-a1"),
                description: Some(b"A sample control vector."),
                author: Some(b"TensorFold"),
                license: Some(b"MIT"),
                model_hint: Some(b"qwen3_5"),
                measured_effect: Some(b"a sample note on the strength"),
                created: Some(b"2026-10-27"),
            },
            layers: &layers,
            ..WriteSpec::default()
        })
        .expect("a vector");
        let v = read_ok(&bytes);
        let p = v.publication;
        assert_eq!(
            p.name,
            Some(b"Qwen3.8-27B-sample-cvec-per_layer-L10-58-a1".as_slice())
        );
        assert_eq!(p.description, Some(b"A sample control vector.".as_slice()));
        assert_eq!(p.author, Some(b"TensorFold".as_slice()));
        assert_eq!(p.license, Some(b"MIT".as_slice()));
        assert_eq!(p.model_hint, Some(b"qwen3_5".as_slice()));
        assert_eq!(
            p.measured_effect,
            Some(b"a sample note on the strength".as_slice())
        );
        assert_eq!(p.created, Some(b"2026-10-27".as_slice()));

        // The container itself carries the keys a consumer reads, not only the
        // reader.
        let parsed = parse_file(&bytes);
        assert_eq!(
            parsed.str(b"general.name"),
            Some(b"Qwen3.8-27B-sample-cvec-per_layer-L10-58-a1".as_slice())
        );
        assert_eq!(
            parsed.str(b"general.author"),
            Some(b"TensorFold".as_slice())
        );
        assert_eq!(
            parsed.str(b"controlvector.model_hint"),
            Some(b"qwen3_5".as_slice())
        );
        assert_eq!(parsed.num(b"controlvector.layer_count"), Some(1));
        assert_eq!(parsed.num(b"general.base_model.count"), Some(1));
        assert_eq!(
            parsed.str(b"general.base_model.0.name"),
            Some(b"Qwen3.8-27B-MLX-4bit".as_slice())
        );
        assert_eq!(
            parsed.str(b"general.base_model.0.organization"),
            Some(b"TensorFold".as_slice())
        );
        assert_eq!(
            parsed.str(b"general.base_model.0.version"),
            Some(b"22d8d538154e0e5b6f8dcb1fcc74a60a0798104c".as_slice())
        );
        assert_eq!(
            parsed.str(b"general.base_model.0.repo_url"),
            Some(b"https://huggingface.co/TensorFold/Qwen3.8-27B-MLX-4bit".as_slice())
        );
    }

    #[test]
    fn a_vector_written_again_keeps_what_the_file_said_about_itself() {
        // Upstream: `glp_publication_test.zig:53`.
        let dir = unit_dir(8, 0);
        let layers = vec![Layer { id: 10, dir }];
        let bytes = write(WriteSpec {
            base_model: b"Qwen/Qwen3.8-27B",
            publication: Publication {
                name: Some(b"a name"),
                author: Some(b"an author"),
                ..Publication::default()
            },
            layers: &layers,
            ..WriteSpec::default()
        })
        .expect("a vector");
        let v = read_ok(&bytes);
        let again = write_vector(&v).expect("a vector");
        let reread = read_ok(&again);
        assert_eq!(reread.publication.name, Some(b"a name".as_slice()));
        assert_eq!(reread.publication.author, Some(b"an author".as_slice()));
    }

    #[test]
    fn a_file_that_names_no_model_of_its_own_keeps_the_base_model_out_of_the_header() {
        // Upstream: `glp_publication_test.zig:74`.
        let dir = unit_dir(8, 0);
        let layers = vec![Layer { id: 10, dir }];
        let bytes = write(WriteSpec {
            layers: &layers,
            ..WriteSpec::default()
        })
        .expect("a vector");
        let parsed = parse_file(&bytes);
        assert!(parsed.str(b"general.base_model.0.repo_url").is_none());
        assert_eq!(parsed.num(b"controlvector.layer_count"), Some(1));
    }

    #[test]
    fn a_file_that_names_no_other_site_names_the_site_it_is_applied_at() {
        // Upstream: `glp_publication_test.zig:87`.
        let dir = unit_dir(8, 0);
        let layers = vec![Layer { id: 10, dir }];
        let bytes = write(WriteSpec {
            hook_point: RESIDUAL_SITE.as_bytes(),
            layers: &layers,
            ..WriteSpec::default()
        })
        .expect("a vector");
        let parsed = parse_file(&bytes);
        // glp.derived_at is the site the direction was captured at, not a time.
        assert_eq!(
            parsed.str(b"glp.derived_at"),
            Some(RESIDUAL_SITE.as_bytes())
        );
        let v = read_ok(&bytes);
        assert!(!v.transferred);
    }

    /// Upstream: `glp_publication_test.zig:103  fn readReasonWithBadKey`.
    fn read_reason_with_bad_key(base_model: &[u8], bad_key: &[u8]) -> String {
        let layers = vec![Layer {
            id: 10,
            dir: unit_dir(8, 0),
        }];
        let base_bytes = write(WriteSpec {
            base_model,
            base_revision: b"1111111111111111111111111111111111111111",
            layers: &layers,
            ..WriteSpec::default()
        })
        .expect("a vector");
        let parsed = parse_file(&base_bytes);
        let mut entries: Vec<Entry> = Vec::new();
        let mut replaced = false;
        for e in &parsed.entries {
            if e.key == bad_key {
                entries.push(Entry {
                    key: bad_key,
                    value: Value::U32(7),
                });
                replaced = true;
            } else {
                entries.push(e.clone());
            }
        }
        if !replaced {
            entries.push(Entry {
                key: bad_key,
                value: Value::U32(7),
            });
        }
        let mut tensors: Vec<OutTensor> = Vec::new();
        for ten in &parsed.tensors {
            tensors.push(OutTensor {
                name: ten.name,
                dims: &ten.dims,
                kind: ten.kind,
                data: parsed.bytes_of(ten).expect("tensor bytes"),
            });
        }
        let forged = glp_container::write(&entries, &tensors).expect("a container");
        let mut why = Why::default();
        match read(&forged, &mut why) {
            Ok(_) => panic!("NotRefused"),
            Err(Error::BadGlpVector) => why.text().to_string(),
        }
    }

    #[test]
    fn non_string_executable_metadata_keys_are_refused_instead_of_skipped() {
        // Upstream: `glp_publication_test.zig:145`.
        let keys = [
            b"glp.base_model".as_slice(),
            b"general.base_model.0.repo_url".as_slice(),
            b"glp.base_revision".as_slice(),
            b"glp.hook_point".as_slice(),
            b"glp.derived_at".as_slice(),
            b"glp.layer_ids_zero_based".as_slice(),
        ];
        for bad_key in keys {
            for model in [b"Qwen/Qwen3.8-27B".as_slice(), b"".as_slice()] {
                let why = read_reason_with_bad_key(model, bad_key);
                assert!(why.contains(show(bad_key).as_str()), "{why}");
                assert!(why.contains("is not text"), "{why}");
            }
        }
    }

    #[test]
    fn valid_string_revision_still_rejects_a_mismatched_snapshot_revision() {
        // Upstream: `glp_publication_test.zig:165`.
        let dir = unit_dir(8, 0);
        let layers = vec![Layer { id: 10, dir }];
        let bytes = write(WriteSpec {
            base_model: b"Qwen/Qwen3.8-27B",
            base_revision: b"22d8d538154e0e5b6f8dcb1fcc74a60a0798104c",
            layers: &layers,
            ..WriteSpec::default()
        })
        .expect("a vector");
        let v = read_ok(&bytes);
        let mut why = Why::default();
        assert_eq!(
            check_revision(&v, b"Qwen/Qwen3.8-27B", b"22d8d538154e", &mut why),
            Ok(())
        );
        assert_eq!(
            check_revision(
                &v,
                b"Qwen/Qwen3.8-27B",
                b"0000000000000000000000000000000000000000",
                &mut why
            ),
            Err(Error::BadGlpVector)
        );
        assert!(why.text().contains("revision"), "{}", why.text());
    }
}
