//! The control vector a serve starts with: the file it reads, the checks that
//! refuse one, and the line that reports it.
//!
//! Port of `zig/src/server/glp_startup.zig` (254 lines). The upstream
//! arena-backed `glp.Vector` borrows the file's bytes; this port owns those
//! bytes (and the layers) in [`Vector`] and rebuilds a borrowed view for
//! `tensorfold_core::glp`'s model/revision checks.

use std::io::Read as _;
use std::vec::Vec as StdVec;

use tensorfold_core::glp::{self, Layer, Publication};

/// Whether this platform's engine steers: only the Metal engine is built
/// with steering.
///
/// Upstream: `glp_startup.zig:9  pub const steers`.
pub const STEERS: bool = cfg!(target_os = "macos");

/// The flags the control vector adds to the server's own; a platform without
/// steering refuses them by name.
///
/// Upstream: `glp_startup.zig:12  pub const flags`.
pub const FLAGS: [crate::cli_flag::Flag<'static>; 2] = [
    crate::cli_flag::Flag {
        name: "--glp",
        kind: crate::cli_flag::Kind::Value,
        choices: &[],
        native: true,
        advertised: STEERS,
        native_values: None,
        path: true,
    },
    crate::cli_flag::Flag {
        name: "--glp-alpha",
        kind: crate::cli_flag::Kind::Value,
        choices: &[],
        native: true,
        advertised: STEERS,
        native_values: None,
        path: false,
    },
];

/// The model type of the family that takes a control vector: Qwen3.8-27B.
/// Upstream: `glp_startup.zig:19  const steer_type`.
const STEER_TYPE: &str = "qwen3_5";

/// The hidden size of that family: Qwen3.8-27B is 5120 wide.
/// Upstream: `glp_startup.zig:22  const steer_hidden`.
const STEER_HIDDEN: usize = 5120;

/// The bytes a control vector file may hold; a 64-layer 5120-wide vector is
/// about 1.3 MiB. Upstream: `glp_startup.zig:25  const file_limit`.
const FILE_LIMIT: u64 = 64 << 20;

/// One vector's metadata and directions, owned.
#[derive(Clone, Debug, PartialEq)]
pub struct Vector {
    pub alpha: f32,
    pub hook_point: StdVec<u8>,
    pub derived_at: StdVec<u8>,
    pub base_model: StdVec<u8>,
    pub base_revision: StdVec<u8>,
    pub method: StdVec<u8>,
    pub contrast: StdVec<u8>,
    pub width: usize,
    pub layers: StdVec<Layer>,
    pub sha256: [u8; 32],
    pub claims_digest: bool,
    pub file_sha256: [u8; 32],
    pub transferred: bool,
    pub publication: OwnedPublication,
}

/// Owned mirror of `glp.Publication`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OwnedPublication {
    pub name: Option<StdVec<u8>>,
    pub description: Option<StdVec<u8>>,
    pub author: Option<StdVec<u8>>,
    pub license: Option<StdVec<u8>>,
    pub model_hint: Option<StdVec<u8>>,
    pub measured_effect: Option<StdVec<u8>>,
    pub created: Option<StdVec<u8>>,
}

impl OwnedPublication {
    fn from_glp(p: Publication<'_>) -> OwnedPublication {
        OwnedPublication {
            name: p.name.map(|b| b.to_vec()),
            description: p.description.map(|b| b.to_vec()),
            author: p.author.map(|b| b.to_vec()),
            license: p.license.map(|b| b.to_vec()),
            model_hint: p.model_hint.map(|b| b.to_vec()),
            measured_effect: p.measured_effect.map(|b| b.to_vec()),
            created: p.created.map(|b| b.to_vec()),
        }
    }

    fn view(&self) -> Publication<'_> {
        Publication {
            name: self.name.as_deref(),
            description: self.description.as_deref(),
            author: self.author.as_deref(),
            license: self.license.as_deref(),
            model_hint: self.model_hint.as_deref(),
            measured_effect: self.measured_effect.as_deref(),
            created: self.created.as_deref(),
        }
    }
}

impl Vector {
    fn from_glp(v: glp::Vector<'_>) -> Vector {
        Vector {
            alpha: v.alpha,
            hook_point: v.hook_point.to_vec(),
            derived_at: v.derived_at.to_vec(),
            base_model: v.base_model.to_vec(),
            base_revision: v.base_revision.to_vec(),
            method: v.method.to_vec(),
            contrast: v.contrast.to_vec(),
            width: v.width,
            layers: v.layers,
            sha256: v.sha256,
            claims_digest: v.claims_digest,
            file_sha256: v.file_sha256,
            transferred: v.transferred,
            publication: OwnedPublication::from_glp(v.publication),
        }
    }

    fn view(&self) -> glp::Vector<'_> {
        glp::Vector {
            alpha: self.alpha,
            hook_point: &self.hook_point,
            derived_at: &self.derived_at,
            base_model: &self.base_model,
            base_revision: &self.base_revision,
            method: &self.method,
            contrast: &self.contrast,
            width: self.width,
            layers: self.layers.clone(),
            sha256: self.sha256,
            claims_digest: self.claims_digest,
            file_sha256: self.file_sha256,
            transferred: self.transferred,
            publication: self.publication.view(),
        }
    }
}

/// What the --glp flags hold: the file the operator named, the strength and
/// the vector the file carries.
///
/// Upstream: `glp_startup.zig:28  pub const Vec`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Vec {
    /// The file's path, as the operator wrote it (`None`: no file named).
    pub path: Option<String>,
    /// The strength the operator gave (`None`: the file's own alpha_default).
    pub alpha: Option<f64>,
    /// The vector the file carries, read once at startup (`None`: not read).
    pub vector: Option<Vector>,
}

/// The `--glp` file with the path the operator gave; `None` when the operator
/// named none.
///
/// Upstream: `glp_startup.zig:37  pub fn withPath`.
pub fn with_path(g: Option<Vec>, path: &str) -> Vec {
    Vec {
        path: Some(path.to_string()),
        alpha: g.and_then(|v| v.alpha),
        vector: None,
    }
}

/// The `--glp` file with the strength the operator gave; `None` when the
/// operator named none.
///
/// Upstream: `glp_startup.zig:42  pub fn withAlpha`.
pub fn with_alpha(g: Option<Vec>, alpha: f64) -> Vec {
    Vec {
        path: g.and_then(|v| v.path),
        alpha: Some(alpha),
        vector: None,
    }
}

/// A finite strength above 0, as --glp-alpha gives it; `None` for anything
/// else.
///
/// Upstream: `glp_startup.zig:47  pub fn strength`.
pub fn strength(v: &str) -> Option<f64> {
    let x: f64 = v.trim().parse().ok()?;
    let applied = x as f32;
    if !applied.is_finite() || applied <= 0.0 {
        return None;
    }
    Some(x)
}

/// Read the file the operator named and accept it; the message says why not,
/// or `None` when it is read.
///
/// Upstream: `glp_startup.zig:53  pub fn read`.
pub fn read(g: &mut Option<Vec>) -> Option<String> {
    let v = g.as_ref()?;
    let Some(path) = v.path.clone() else {
        return Some("argument --glp-alpha: needs --glp".to_string());
    };
    let mut why = glp::Why::default();
    match load(&path, v.alpha, &mut why) {
        Ok(vector) => {
            let alpha = v.alpha;
            *g = Some(Vec {
                path: Some(path),
                alpha,
                vector: Some(vector),
            });
            None
        }
        Err(_) => Some(format!("argument --glp: {}", why.text())),
    }
}

/// Upstream: `glp_startup.zig:70  fn load`.
fn load(path: &str, alpha: Option<f64>, why: &mut glp::Why) -> Result<Vector, ()> {
    let bytes = match read_limited(path) {
        Ok(bytes) => bytes,
        Err(reason) => {
            why.set(format!("cannot read '{path}': {reason}"));
            return Err(());
        }
    };
    let vector = glp::read(&bytes, why).map_err(|_| ())?;
    if alpha.is_none() && (!vector.alpha.is_finite() || vector.alpha <= 0.0) {
        why.set(format!(
            "the file's own alpha_default is {}; the strength must be above 0: pass --glp-alpha",
            vector.alpha
        ));
        return Err(());
    }
    Ok(Vector::from_glp(vector))
}

/// Upstream: `glp_startup.zig:90  fn reason`.
fn read_reason(e: &std::io::Error) -> &'static str {
    match e.kind() {
        std::io::ErrorKind::NotFound => "no such file",
        std::io::ErrorKind::PermissionDenied => "permission denied",
        std::io::ErrorKind::IsADirectory => "the path is a directory",
        std::io::ErrorKind::InvalidFilename => "the path is not a file name",
        _ => {
            #[cfg(unix)]
            {
                if let Some(code) = e.raw_os_error() {
                    if code == libc::ENAMETOOLONG {
                        return "the path is too long";
                    } else if code == libc::EISDIR {
                        return "the path is a directory";
                    } else if code == libc::EACCES || code == libc::EPERM {
                        return "permission denied";
                    }
                }
            }
            "the file cannot be read"
        }
    }
}

fn read_limited(path: &str) -> Result<StdVec<u8>, &'static str> {
    let mut file = match std::fs::File::open(path) {
        Ok(file) => file,
        Err(e) => return Err(read_reason(&e)),
    };
    let len = match file.metadata() {
        Ok(meta) => meta.len(),
        Err(_) => return Err("the file cannot be read"),
    };
    if len > FILE_LIMIT {
        return Err("the file is over the size limit");
    }
    let mut bytes = StdVec::new();
    if let Err(e) = file.by_ref().take(FILE_LIMIT + 1).read_to_end(&mut bytes) {
        return Err(read_reason(&e));
    }
    if bytes.len() as u64 > FILE_LIMIT {
        return Err("the file is over the size limit");
    }
    Ok(bytes)
}

/// The control vector the engine applies, after the checks that refuse one.
///
/// Upstream: `glp_startup.zig:111  pub fn engine`.
pub fn engine(
    dir: &str,
    model_type: &str,
    backend: &str,
    g: Option<Vec>,
) -> Result<Option<Glp>, GlpRefused> {
    let Some(v) = g else {
        return Ok(None);
    };
    if v.vector.is_none() {
        return Ok(None);
    }
    if let Some(why) = refusal(dir, model_type, backend, &v) {
        eprintln!("tensorfold: {why}");
        return Err(GlpRefused);
    }
    report(&v);
    let alpha = alpha_of(&v);
    Ok(Some(Glp {
        vector: v.vector.expect("checked above"),
        alpha,
    }))
}

/// The applied control vector. Upstream returns `engine_api.glp.Glp` with a
/// borrowed vector; the port owns the vector's bytes instead.
#[derive(Clone, Debug, PartialEq)]
pub struct Glp {
    pub vector: Vector,
    pub alpha: f32,
}

/// Why the engine refused a control vector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GlpRefused;

impl std::fmt::Display for GlpRefused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("GlpRefused")
    }
}

impl std::error::Error for GlpRefused {}

/// Why this checkpoint cannot take the vector, as the operator reads it;
/// `None`: it can.
///
/// Upstream: `glp_startup.zig:124  pub fn refusal`.
pub fn refusal(dir: &str, model_type: &str, backend: &str, v: &Vec) -> Option<String> {
    let vector = v.vector.as_ref()?;
    // The family's own refusal comes first: a Gemma checkpoint is never
    // steered, whatever the vector's shape.
    if is_gemma(model_type) {
        return Some("--glp: Gemma checkpoints are never steered: serve it without --glp".into());
    }
    let model = model_of(dir);
    let mut why = glp::Why::default();
    let view = vector.view();
    if let Some(hidden) = model.hidden {
        if glp::check_model(&view, hidden, model.repo.as_bytes(), &mut why).is_err() {
            return Some(format!("--glp: {}", why.text()));
        }
    }
    if glp::check_revision(
        &view,
        model.repo.as_bytes(),
        model.revision.as_bytes(),
        &mut why,
    )
    .is_err()
    {
        return Some(format!("--glp: {}", why.text()));
    }
    if let Some(layers) = model.layers {
        for l in &vector.layers {
            if l.id as usize >= layers {
                return Some(format!(
                    "--glp: the vector steers layer {} of a model with {layers} layers: its deepest layer is {}",
                    l.id,
                    layers - 1
                ));
            }
        }
    }
    if model_type != STEER_TYPE {
        return Some(format!(
            "--glp: {model_type} checkpoints are not steered: only Qwen3.8-27B takes a control vector"
        ));
    }
    if let Some(hidden) = model.hidden {
        if hidden != STEER_HIDDEN {
            return Some(
                "--glp: this checkpoint is not Qwen3.8-27B: only the 5120-wide one takes a control vector"
                    .into(),
            );
        }
    }
    if !metal(backend) {
        return Some(format!(
            "--glp: only the Metal engine steers: this server runs the {} engine",
            backend_name(backend)
        ));
    }
    None
}

/// The checkpoint's hidden size, depth and provenance.
#[derive(Clone, Debug, Default)]
struct Model {
    hidden: Option<usize>,
    layers: Option<usize>,
    repo: String,
    revision: String,
}

/// Upstream: `glp_startup.zig:151  fn modelOf`.
fn model_of(dir: &str) -> Model {
    let src = cached_source(dir);
    let mut m = Model {
        repo: src.repo,
        revision: src.revision,
        ..Model::default()
    };
    let mut problem = String::new();
    let Ok(Some(bytes)) = tensorfold_core::checkpoint_config::read(std::path::Path::new(dir), &mut problem)
    else {
        return m;
    };
    let Ok(doc) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
        return m;
    };
    let Some(doc_obj) = doc.as_object() else {
        return m;
    };
    let text = match doc_obj.get("text_config") {
        Some(t) if t.is_object() => t.as_object().expect("checked"),
        _ => doc_obj,
    };
    if let Some(v) = text.get("hidden_size") {
        if let Some(n) = v.as_i64() {
            if n > 0 {
                m.hidden = Some(n as usize);
            }
        }
    }
    if let Some(v) = text
        .get("num_hidden_layers")
        .or_else(|| doc_obj.get("num_hidden_layers"))
    {
        if let Some(n) = v.as_i64() {
            if n > 0 {
                m.layers = Some(n as usize);
            }
        }
    }
    m
}

/// The repo id and revision a cached checkpoint came from; empty strings when
/// not a cache snapshot.
///
/// Upstream: `glp_startup.zig:169  fn cachedSource`.
fn cached_source(dir: &str) -> Model {
    let mut out = Model::default();
    let Some(at) = dir.rfind("models--") else {
        return out;
    };
    let rest = &dir[at + "models--".len()..];
    let Some(sep) = rest.find("/snapshots/") else {
        return out;
    };
    let owner = &rest[..sep];
    let Some(dash) = owner.find("--") else {
        return out;
    };
    let tail = &rest[sep + "/snapshots/".len()..];
    let rev = tail.split('/').next().unwrap_or(tail);
    let repo = format!("{}/{}", &owner[..dash], &owner[dash + 2..]);
    if !repo.is_empty() {
        out.repo = repo;
        out.revision = rev.to_string();
    }
    out
}

/// Gemma checkpoints are never steered.
///
/// Upstream: `glp_startup.zig:186  fn isGemma`.
fn is_gemma(model_type: &str) -> bool {
    model_type.starts_with("gemma")
}

/// The backend that steers: the Metal engine; the CUDA engines carry no
/// control vector. Upstream: `glp_startup.zig:191  fn metal`.
fn metal(backend: &str) -> bool {
    if !STEERS {
        return false;
    }
    backend == "auto" || backend == "mlx"
}

/// The engine a backend names, as the operator reads it.
///
/// Upstream: `glp_startup.zig:198  fn backendName`.
fn backend_name(backend: &str) -> &str {
    if backend == "auto" {
        return if cfg!(target_os = "macos") {
            "Metal"
        } else {
            "CUDA"
        };
    }
    match backend {
        "mlx" => "Metal",
        "cuda" => "CUDA",
        "rocm" => "ROCm",
        other => other,
    }
}

/// The strength in force: the operator's, or the file's own.
///
/// Upstream: `glp_startup.zig:209  pub fn alphaOf`.
pub fn alpha_of(v: &Vec) -> f32 {
    if let Some(x) = v.alpha {
        return x as f32;
    }
    v.vector.as_ref().expect("vector present").alpha
}

/// The line(s) that report what is in force, without the log prefix.
fn report_text(v: &Vec) -> String {
    let Some(vector) = v.vector.as_ref() else {
        return String::new();
    };
    let sha = hex(&vector.sha256);
    let file_sha = hex(&vector.file_sha256);
    let mut out = format!(
        "glp on: replies are steered by the control vector in \"{}\" (file sha256: {}; alpha: {:.2}; layers: {} ({}); base: {}; tensor digest: {} ({}))\n",
        zig_escape(v.path.as_deref().unwrap_or("")),
        file_sha,
        alpha_of(v),
        vector.layers.len(),
        layer_ids(&vector.layers),
        base_text(vector),
        &sha[..12],
        if vector.claims_digest { "verified" } else { "the file claims none" },
    );
    if vector.transferred {
        out.push_str(&format!(
            "warning: this vector was derived at {}, not at {}: it is applied at the residual stream\n",
            zig_escape(bytes_text(&vector.derived_at)),
            zig_escape(bytes_text(&vector.hook_point))
        ));
    }
    out
}

/// The line that reports what is in force: the file (escaped), its SHA-256,
/// that replies are steered, and the rest.
///
/// Upstream: `glp_startup.zig:219  pub fn report`.
pub fn report(v: &Vec) {
    for line in report_text(v).lines() {
        crate::log::line(line);
    }
}

/// A formatted string; Rust owns the allocation, so this never falls back.
///
/// Upstream: `glp_startup.zig:244  fn fmt`.
fn base_text(v: &Vector) -> String {
    if v.base_model.is_empty() {
        return "an unnamed checkpoint".to_string();
    }
    if v.base_revision.is_empty() {
        return zig_escape(bytes_text(&v.base_model));
    }
    format!(
        "{} @ {}",
        zig_escape(bytes_text(&v.base_model)),
        zig_escape(bytes_text(&v.base_revision))
    )
}

/// The layer ids a vector covers: "1-63" when they run and "1, 3, 5" when they
/// do not.
///
/// Upstream: `glp_startup.zig:232  fn layerIds`.
fn layer_ids(layers: &[Layer]) -> String {
    if layers.is_empty() {
        return "none".to_string();
    }
    let run = layers
        .windows(2)
        .all(|pair| pair[1].id == pair[0].id + 1);
    if run {
        return format!("{}-{}", layers[0].id, layers[layers.len() - 1].id);
    }
    layers
        .iter()
        .map(|l| l.id.to_string())
        .collect::<StdVec<_>>()
        .join(", ")
}

fn bytes_text(bytes: &[u8]) -> &str {
    std::str::from_utf8(bytes).unwrap_or("")
}

fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(DIGITS[usize::from(b >> 4)] as char);
        out.push(DIGITS[usize::from(b & 0x0f)] as char);
    }
    out
}

/// Upstream's `std.zig.fmtString` escaping for the quoted path and checkpoint
/// names: control bytes become escapes and everything else printable stays.
fn zig_escape(text: &str) -> String {
    let mut out = String::new();
    for byte in text.bytes() {
        match byte {
            b'\\' => out.push_str("\\\\"),
            b'"' => out.push_str("\\\""),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\t' => out.push_str("\\t"),
            0x20..=0x7e => out.push(byte as char),
            _ => out.push_str(&format!("\\x{byte:02x}")),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use tensorfold_core::glp::WriteSpec;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn temp_root(label: &str) -> PathBuf {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "tensorfold-glp-{label}-{}-{n}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("temp dir");
        path
    }

    /// A checkpoint folder with a config.json, a vector file beside it and
    /// the vector read.
    struct Fixture {
        root: PathBuf,
        model: String,
        g: Option<Vec>,
    }

    impl Fixture {
        fn make(
            w: usize,
            hidden: usize,
            ids: &[u32],
            spec: WriteSpec<'_>,
            alpha: Option<f64>,
        ) -> Fixture {
            Fixture::make_depth(w, hidden, 64, ids, spec, alpha)
        }

        fn make_depth(
            w: usize,
            hidden: usize,
            layers: usize,
            ids: &[u32],
            spec: WriteSpec<'_>,
            alpha: Option<f64>,
        ) -> Fixture {
            let root = temp_root("fixture");
            let json = format!(
                "{{\"model_type\":\"qwen3_5\",\"hidden_size\":{hidden},\"num_hidden_layers\":{layers},\"text_config\":{{\"hidden_size\":{hidden}}}}}"
            );
            std::fs::write(root.join("config.json"), json).expect("config");
            let bytes = vector_bytes(w, ids, spec);
            std::fs::write(root.join("vector.gguf"), bytes).expect("vector");
            let model = root.to_string_lossy().into_owned();
            let vector_path = root.join("vector.gguf").to_string_lossy().into_owned();
            let mut g = Some(with_path(None, &vector_path));
            if let Some(x) = alpha {
                g = Some(with_alpha(g, x));
            }
            if let Some(why) = read(&mut g) {
                panic!("refused: {why}");
            }
            Fixture { root, model, g }
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.root);
        }
    }

    fn refused(g: &mut Option<Vec>) -> String {
        read(g).expect("unexpectedly accepted")
    }

    /// A vector file with one direction per layer, each a unit vector the
    /// reader accepts.
    fn vector_bytes(w: usize, ids: &[u32], spec: WriteSpec<'_>) -> StdVec<u8> {
        let layers: StdVec<Layer> = ids
            .iter()
            .map(|&id| {
                let mut dir = vec![0f32; w];
                dir[0] = 1.0;
                Layer { id, dir }
            })
            .collect();
        let s = WriteSpec {
            layers: &layers,
            ..spec
        };
        glp::write(s).expect("vector bytes")
    }

    /// Mirrors `glp_startup_test.zig:93`.
    #[test]
    fn a_missing_file_is_refused_with_the_path_and_the_reason() {
        let mut g = Some(with_path(None, "/nonexistent/no-such-vector.gguf"));
        let why = refused(&mut g);
        assert!(why.contains("argument --glp:"));
        assert!(why.contains("cannot read"));
        assert!(why.contains("no such file"));
        assert!(why.contains("no-such-vector.gguf"));
    }

    /// Mirrors `glp_startup_test.zig:105`.
    #[test]
    fn a_file_the_reader_refuses_is_refused_with_the_readers_reason() {
        let root = temp_root("badfile");
        let vector_path = root.join("vector.gguf");
        std::fs::write(&vector_path, "not a control vector").expect("write");
        let mut g = Some(with_path(None, &vector_path.to_string_lossy()));
        let why = refused(&mut g);
        assert!(why.contains("argument --glp:"));
        assert!(why.contains("not a GGUF container"), "{why}");
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Mirrors `glp_startup_test.zig:117`.
    #[test]
    fn glp_alpha_without_glp_is_refused() {
        let mut g = Some(with_alpha(None, 0.5));
        let why = refused(&mut g);
        assert!(why.contains("needs --glp"));
    }

    /// Mirrors `glp_startup_test.zig:128`.
    #[test]
    fn the_strength_must_be_finite_and_above_0() {
        assert!(strength("0.5").is_some());
        assert!(strength("0").is_none());
        assert!(strength("-1").is_none());
        assert!(strength("inf").is_none());
        assert!(strength("nan").is_none());
        assert!(strength("1e100").is_none());
        assert!(strength("1e-100").is_none());
        assert!(strength("abc").is_none());
    }

    /// Mirrors `glp_startup_test.zig:141`.
    #[test]
    fn the_line_shows_the_file_name_escaped_so_a_name_cannot_add_a_line_of_its_own() {
        let f = Fixture::make(5120, 5120, &[1, 2], WriteSpec::default(), None);
        let mut named = f.g.clone().expect("g");
        named.path = Some("dir/a\nglp off: \"x\".gguf".into());
        let text = report_text(&named);
        assert!(text.contains("dir/a\\nglp off: \\\"x\\\".gguf"));
        assert_eq!(text.matches('\n').count(), 1);
    }

    /// Mirrors `glp_startup_test.zig:155`.
    #[test]
    fn a_good_vector_is_accepted_where_the_engine_steers() {
        let spec = WriteSpec {
            alpha: 0.5,
            base_model: b"TensorFold/Qwen3.8-27B-MLX-4bit",
            base_revision: b"8f2c1d4e",
            ..WriteSpec::default()
        };
        let f = Fixture::make(5120, 5120, &[1, 2], spec, None);
        let why = refusal(&f.model, "qwen3_5", "auto", f.g.as_ref().expect("g"));
        if STEERS {
            assert!(why.is_none());
        } else {
            let why = why.expect("refused");
            assert!(why.contains("Metal"));
        }
    }

    /// Mirrors `glp_startup_test.zig:171`.
    #[test]
    fn the_operators_strength_is_the_one_in_force() {
        let spec = WriteSpec {
            alpha: 0.5,
            ..WriteSpec::default()
        };
        let f = Fixture::make(5120, 5120, &[1, 2], spec, Some(0.25));
        if !STEERS {
            assert!(matches!(
                engine(&f.model, "qwen3_5", "auto", f.g.clone()),
                Err(GlpRefused)
            ));
            return;
        }
        let g = engine(&f.model, "qwen3_5", "auto", f.g.clone())
            .expect("accepted")
            .expect("some");
        assert_eq!(g.alpha, 0.25);
        assert_eq!(g.vector.layers.len(), 2);
    }

    /// Mirrors `glp_startup_test.zig:188`.
    #[test]
    fn a_family_that_is_not_steered_is_refused_by_name() {
        let f = Fixture::make(5120, 5120, &[1, 2], WriteSpec::default(), None);
        let why = refusal(&f.model, "glm5_next", "auto", f.g.as_ref().expect("g"))
            .expect("refused");
        assert!(why.contains("glm5_next"));
        assert!(why.contains("Qwen3.8-27B"));
    }

    /// Mirrors `glp_startup_test.zig:199`.
    #[test]
    fn a_gemma_family_is_refused_outright() {
        let f = Fixture::make(5120, 5120, &[1, 2], WriteSpec::default(), None);
        let why = refusal(&f.model, "gemma4", "auto", f.g.as_ref().expect("g"))
            .expect("refused");
        assert!(why.contains("Gemma"));
        // The family speaks before the vector's width does, even when the two
        // disagree.
        let other = Fixture::make(4096, 5120, &[1, 2], WriteSpec::default(), None);
        let family = refusal(&other.model, "gemma4", "auto", other.g.as_ref().expect("g"))
            .expect("refused");
        assert!(family.contains("Gemma"));
        assert!(!family.contains("4096"));
    }

    /// Mirrors `glp_startup_test.zig:217`.
    #[test]
    fn a_vector_the_models_width_does_not_match_is_refused() {
        let f = Fixture::make(4096, 5120, &[1, 2], WriteSpec::default(), None);
        let why = refusal(&f.model, "qwen3_5", "auto", f.g.as_ref().expect("g"))
            .expect("refused");
        assert!(why.contains("4096"));
        assert!(why.contains("5120"));
    }

    /// Mirrors `glp_startup_test.zig:229`.
    #[test]
    fn a_vector_that_names_a_layer_past_the_models_depth_is_refused_before_the_model_loads() {
        let f = Fixture::make_depth(5120, 5120, 4, &[1, 4], WriteSpec::default(), None);
        let why = refusal(&f.model, "qwen3_5", "auto", f.g.as_ref().expect("g"))
            .expect("refused");
        assert!(why.contains("layer 4"));
        assert!(why.contains("4 layers"));
        assert!(why.contains("deepest layer is 3"));
    }

    /// Mirrors `glp_startup_test.zig:242`.
    #[test]
    fn a_nested_configs_depth_is_read_from_text_config() {
        let f = Fixture::make_depth(5120, 5120, 4, &[1, 4], WriteSpec::default(), None);
        let json = "{\"model_type\":\"qwen3_5\",\"text_config\":{\"hidden_size\":5120,\"num_hidden_layers\":4}}";
        std::fs::write(f.root.join("config.json"), json).expect("config");
        let why = refusal(&f.model, "qwen3_5", "auto", f.g.as_ref().expect("g"))
            .expect("refused");
        assert!(why.contains("layer 4"));
        assert!(why.contains("4 layers"));
    }

    /// Mirrors `glp_startup_test.zig:258`.
    #[test]
    fn a_vector_that_stops_at_the_models_deepest_layer_is_accepted() {
        let f = Fixture::make_depth(5120, 5120, 4, &[1, 3], WriteSpec::default(), None);
        let why = refusal(&f.model, "qwen3_5", "auto", f.g.as_ref().expect("g"));
        if STEERS {
            assert!(why.is_none());
        } else {
            let why = why.expect("refused");
            assert!(why.contains("Metal"));
        }
    }

    /// Mirrors `glp_startup_test.zig:272`.
    #[test]
    fn the_cuda_engine_does_not_steer() {
        let f = Fixture::make(5120, 5120, &[1, 2], WriteSpec::default(), None);
        let why = refusal(&f.model, "qwen3_5", "cuda", f.g.as_ref().expect("g"))
            .expect("refused");
        assert!(why.contains("Metal"));
        assert!(why.contains("CUDA"));
    }

    /// Mirrors `glp_startup_test.zig:282`.
    #[test]
    fn the_rocm_engine_does_not_steer() {
        let f = Fixture::make(5120, 5120, &[1, 2], WriteSpec::default(), None);
        let why = refusal(&f.model, "qwen3_5", "rocm", f.g.as_ref().expect("g"))
            .expect("refused");
        assert!(why.contains("ROCm"));
    }

    /// Mirrors `glp_startup_test.zig:292`.
    #[test]
    fn a_vector_derived_at_another_site_is_reported() {
        let spec = WriteSpec {
            derived_at: Some(b"ffn_out_pre_residual"),
            ..WriteSpec::default()
        };
        let f = Fixture::make(5120, 5120, &[1, 2], spec, None);
        let text = report_text(f.g.as_ref().expect("g"));
        assert!(text.contains("warning:"));
        assert!(text.contains("ffn_out_pre_residual"));
    }

    /// Mirrors `glp_startup_test.zig:308`.
    #[test]
    fn a_vector_derived_at_another_site_is_not_refused_where_the_engine_steers() {
        let spec = WriteSpec {
            derived_at: Some(b"ffn_out_pre_residual"),
            ..WriteSpec::default()
        };
        let f = Fixture::make(5120, 5120, &[1, 2], spec, None);
        let why = refusal(&f.model, "qwen3_5", "auto", f.g.as_ref().expect("g"));
        if STEERS {
            assert!(why.is_none());
        } else {
            let why = why.expect("refused");
            assert!(why.contains("Metal"));
        }
    }

    /// Mirrors `glp_startup_test.zig:324`.
    #[test]
    fn the_control_vectors_flags_are_the_serve_tables_flag_type() {
        let _: crate::cli_flag::Flag = FLAGS[0];
    }

    /// Mirrors `glp_startup_test.zig:331`.
    #[test]
    fn the_report_says_verified_only_when_the_parsed_digest_was_checked() {
        let f = Fixture::make(5120, 5120, &[1, 2], WriteSpec::default(), None);
        let mut unchecked = f.g.clone().expect("g");
        unchecked.vector.as_mut().expect("vector").claims_digest = false;
        let text = report_text(&unchecked);
        assert!(text.contains("the file claims none"));
        assert!(!text.contains("(verified)"));
        let text = report_text(f.g.as_ref().expect("g"));
        assert!(text.contains("(verified)"));
    }

    /// Remove the file's parsed digest key, leaving any text that merely
    /// reads like it.
    fn drop_digest_key(bytes: &mut [u8]) {
        let needle = b"glp.content_sha256";
        let at = bytes
            .windows(needle.len())
            .position(|w| w == needle)
            .expect("digest key");
        bytes[at + needle.len() - 1] = b'7';
    }

    /// Mirrors `glp_startup_test.zig:357`.
    #[test]
    fn a_description_that_reads_like_a_digest_does_not_make_the_loaded_file_verified() {
        let spec = WriteSpec {
            publication: Publication {
                description: Some(b"the file carries glp.content_sha256 in its description"),
                ..Publication::default()
            },
            ..WriteSpec::default()
        };
        let root = temp_root("desc");
        let mut bytes = vector_bytes(5120, &[1, 2], spec);
        drop_digest_key(&mut bytes);
        let vector_path = root.join("vector.gguf");
        std::fs::write(&vector_path, &bytes).expect("write");
        let mut g = Some(with_path(None, &vector_path.to_string_lossy()));
        assert_eq!(read(&mut g), None);
        assert!(!g.as_ref().expect("g").vector.as_ref().expect("v").claims_digest);
        let text = report_text(g.as_ref().expect("g"));
        assert!(text.contains("the file claims none"));
        assert!(!text.contains("(verified)"));
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Mirrors `glp_startup_test.zig:376`.
    #[test]
    fn the_control_vector_flags_are_the_serve_tables_type_and_a_file_flag() {
        for f in FLAGS {
            assert_eq!(f.advertised, STEERS);
        }
        assert!(FLAGS[0].path);
    }

    /// Mirrors `glp_startup_test.zig:383`.
    #[test]
    fn qwen38_27b_rejects_a_different_snapshot_revision_on_the_same_cached_repo_while_accepting_conversions()
    {
        let spec = WriteSpec {
            alpha: 1.0,
            base_model: b"Qwen/Qwen3.8-27B",
            base_revision: b"aaaa1111bbbb",
            ..WriteSpec::default()
        };
        let f = Fixture::make(5120, 5120, &[1, 2], spec, Some(1.0));
        let cfg_bytes = "{\"model_type\":\"qwen3_5\",\"hidden_size\":5120,\"num_hidden_layers\":64,\"text_config\":{\"hidden_size\":5120}}";
        let sub_dirs = [
            ("cache/models--Qwen--Qwen3.8-27B/snapshots/aaaa1111bbbb", false),
            ("cache/models--Qwen--Qwen3.8-27B/snapshots/cccc2222dddd", true),
            (
                "cache/models--mlx-community--Qwen3.8-27B-4bit/snapshots/cccc2222dddd",
                false,
            ),
        ];
        for (rel, expect_mismatch) in sub_dirs {
            let sub = f.root.join(rel);
            std::fs::create_dir_all(&sub).expect("subdir");
            std::fs::write(sub.join("config.json"), cfg_bytes).expect("config");
            let full = sub.to_string_lossy().into_owned();
            let why = refusal(&full, "qwen3_5", "auto", f.g.as_ref().expect("g"));
            if STEERS && expect_mismatch {
                let why = why.expect("refused");
                assert!(why.contains("revision"), "{why}");
            } else if STEERS {
                assert!(why.is_none());
            } else {
                assert!(why.is_some());
            }
        }
    }
}
