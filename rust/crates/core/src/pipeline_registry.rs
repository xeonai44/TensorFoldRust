//! Diffusers pipelines this build admits: model_index.json classes, their
//! subcomponents and their backend status.
//!
//! Port of `zig/src/core/pipeline_registry.zig` (570 lines). Upstream's
//! allocator arguments become owned `String`s and a `&mut String` for the
//! refusal message; `std.json` becomes serde_json. Filesystem checks follow
//! `std::fs` symlink-metadata and canonical-path calls, mirroring the Zig
//! `statFile`/`realPathFileAlloc` pairs.

use std::fmt;
use std::fs;
use std::io::Read;
use std::path::Path;

use serde_json::Value as Json;

/// The largest model_index.json any hub repository or checkpoint may carry.
///
/// Upstream: `pipeline_registry.zig:6  pub const limit`.
pub const LIMIT: usize = 1 << 20;
/// The diffusers class MOSS-Image serves; no other checkpoint opens as the
/// picture engine.
///
/// Upstream: `pipeline_registry.zig:8  pub const moss_image_class`.
pub const MOSS_IMAGE_CLASS: &str = "MOSSImagePipeline";

/// What a pipeline makes, and so what the CLI reports and the backend must
/// serve.
///
/// Upstream: `pipeline_registry.zig:11  pub const Kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Image,
    Video,
}

impl Kind {
    /// The Zig `@tagName` spelling the CLI prints.
    pub fn tag_name(self) -> &'static str {
        match self {
            Kind::Image => "image",
            Kind::Video => "video",
        }
    }
}

impl fmt::Display for Kind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.tag_name())
    }
}

/// One subcomponent directory: any one marker file proves the component is
/// present.
///
/// Upstream: `pipeline_registry.zig:14  pub const Component`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Component {
    pub name: &'static str,
    pub markers: &'static [&'static str],
}

/// A registered model_index.json class: exact name, modality, backend status
/// and required components.
///
/// Upstream: `pipeline_registry.zig:20  pub const Pipeline`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pipeline {
    pub class_name: &'static str,
    pub kind: Kind,
    pub backend_ready: bool,
    pub backend_note: &'static str,
    pub components: &'static [Component],
}

const CONFIG_FILES: &[&str] = &["config.json"];
const TOKENIZER_FILES: &[&str] = &["tokenizer.json", "tokenizer_config.json"];
const SCHEDULER_FILES: &[&str] = &["scheduler_config.json"];
const PREPROCESSOR_FILES: &[&str] = &["preprocessor_config.json"];

const TRANSFORMER: Component = Component {
    name: "transformer",
    markers: CONFIG_FILES,
};
const TEXT_ENCODER: Component = Component {
    name: "text_encoder",
    markers: CONFIG_FILES,
};
const TOKENIZER: Component = Component {
    name: "tokenizer",
    markers: TOKENIZER_FILES,
};
const VAE: Component = Component {
    name: "vae",
    markers: CONFIG_FILES,
};
const SCHEDULER: Component = Component {
    name: "scheduler",
    markers: SCHEDULER_FILES,
};
const IMAGE_ENCODER: Component = Component {
    name: "image_encoder",
    markers: CONFIG_FILES,
};
const IMAGE_PROCESSOR: Component = Component {
    name: "image_processor",
    markers: PREPROCESSOR_FILES,
};
const TEXT_ENCODER_2: Component = Component {
    name: "text_encoder_2",
    markers: CONFIG_FILES,
};
const TOKENIZER_2: Component = Component {
    name: "tokenizer_2",
    markers: TOKENIZER_FILES,
};

const VIDEO_COMPONENTS: &[Component] = &[
    SCHEDULER,
    TEXT_ENCODER,
    TOKENIZER,
    TRANSFORMER,
    VAE,
];

const WAN_I2V_COMPONENTS: &[Component] = &[
    SCHEDULER,
    TEXT_ENCODER,
    TOKENIZER,
    TRANSFORMER,
    VAE,
    IMAGE_ENCODER,
    IMAGE_PROCESSOR,
];

const HUNYUAN_COMPONENTS: &[Component] = &[
    SCHEDULER,
    TEXT_ENCODER,
    TOKENIZER,
    TRANSFORMER,
    VAE,
    TEXT_ENCODER_2,
    TOKENIZER_2,
];

/// Every Diffusers class this build admits by name, and the subcomponents
/// each needs.
///
/// Upstream: `pipeline_registry.zig:33  pub const pipelines`.
pub const PIPELINES: &[Pipeline] = &[
    Pipeline {
        class_name: MOSS_IMAGE_CLASS,
        kind: Kind::Image,
        backend_ready: true,
        backend_note: "served natively on CUDA",
        components: &[TRANSFORMER, TEXT_ENCODER, TOKENIZER, VAE, SCHEDULER],
    },
    Pipeline {
        class_name: "WanPipeline",
        kind: Kind::Video,
        backend_ready: false,
        backend_note: "not served by this build yet",
        components: VIDEO_COMPONENTS,
    },
    Pipeline {
        class_name: "WanImageToVideoPipeline",
        kind: Kind::Video,
        backend_ready: false,
        backend_note: "not served by this build yet",
        components: WAN_I2V_COMPONENTS,
    },
    Pipeline {
        class_name: "LTXPipeline",
        kind: Kind::Video,
        backend_ready: false,
        backend_note: "not served by this build yet",
        components: VIDEO_COMPONENTS,
    },
    Pipeline {
        class_name: "HunyuanVideoPipeline",
        kind: Kind::Video,
        backend_ready: false,
        backend_note: "not served by this build yet",
        components: HUNYUAN_COMPONENTS,
    },
    Pipeline {
        class_name: "CogVideoXPipeline",
        kind: Kind::Video,
        backend_ready: false,
        backend_note: "not served by this build yet",
        components: VIDEO_COMPONENTS,
    },
];

const _: () = {
    let mut i = 0;
    while i < PIPELINES.len() {
        assert!(PIPELINES[i].components.len() <= 64);
        i += 1;
    }
};

/// What a model_index.json admitted: the registered spec and the class it
/// named.
///
/// Upstream: `pipeline_registry.zig:77  pub const Admission`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Admission {
    pub spec: &'static Pipeline,
    pub class_name: String,
}

/// Why admission stopped, each case named so a caller prints the file and the
/// entry it refused.
///
/// Upstream: `pipeline_registry.zig:80  pub const Error`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// Upstream's allocator error; Rust allocation failure aborts, so this is
    /// never returned.
    OutOfMemory,
    IndexUnreadable,
    IndexTooLarge,
    IndexNotObject,
    IndexMalformed,
    IndexMissingClassName,
    IndexUnknownClassName,
    IndexOutsideRoot,
    ComponentNameUnsafe,
    ComponentNotPair,
    ComponentMissing,
    ComponentNotDirectory,
    ComponentOutsideRoot,
    ComponentFileMissing,
    ComponentFileOutsideRoot,
    RemotePathUnsafe,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Error::OutOfMemory => "OutOfMemory",
            Error::IndexUnreadable => "IndexUnreadable",
            Error::IndexTooLarge => "IndexTooLarge",
            Error::IndexNotObject => "IndexNotObject",
            Error::IndexMalformed => "IndexMalformed",
            Error::IndexMissingClassName => "IndexMissingClassName",
            Error::IndexUnknownClassName => "IndexUnknownClassName",
            Error::IndexOutsideRoot => "IndexOutsideRoot",
            Error::ComponentNameUnsafe => "ComponentNameUnsafe",
            Error::ComponentNotPair => "ComponentNotPair",
            Error::ComponentMissing => "ComponentMissing",
            Error::ComponentNotDirectory => "ComponentNotDirectory",
            Error::ComponentOutsideRoot => "ComponentOutsideRoot",
            Error::ComponentFileMissing => "ComponentFileMissing",
            Error::ComponentFileOutsideRoot => "ComponentFileOutsideRoot",
            Error::RemotePathUnsafe => "RemotePathUnsafe",
        })
    }
}

impl std::error::Error for Error {}

/// What a directory's model_index.json says, without requiring its
/// subcomponents: for backend dispatch.
///
/// Upstream: `pipeline_registry.zig:100  pub const Detection`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Detection {
    None,
    Known(&'static Pipeline),
    Unknown(String),
    Broken(String),
}

/// The registered pipeline whose class name is exactly `class_name`.
///
/// Upstream: `pipeline_registry.zig:107  pub fn find`.
pub fn find(class_name: &str) -> Option<&'static Pipeline> {
    PIPELINES.iter().find(|p| p.class_name == class_name)
}

/// Whether `p` is the MOSS-Image class.
///
/// Upstream: `pipeline_registry.zig:112  pub fn isMossImage`.
pub fn is_moss_image(p: &Pipeline) -> bool {
    p.class_name == MOSS_IMAGE_CLASS
}

/// The registered class `dir`'s model_index.json names, its unknown class, or
/// a broken index; [`Detection::None`] without one.
///
/// Upstream: `pipeline_registry.zig:117  pub fn detect`.
pub fn detect(dir: &str) -> Detection {
    let mut problem = String::new();
    let bytes = match read_index(dir, &mut problem) {
        Ok(Some(bytes)) => bytes,
        Ok(None) => return Detection::None,
        Err(_) => {
            let why = if problem.is_empty() {
                "model_index.json cannot be read".to_string()
            } else {
                problem
            };
            return Detection::Broken(why);
        }
    };
    let parsed: Json = match serde_json::from_slice(&bytes) {
        Ok(value) => value,
        Err(e) => {
            return Detection::Broken(format!(
                "model_index.json is not valid JSON ({}); refusing",
                json_error_name(&e)
            ));
        }
    };
    let Some(object) = parsed.as_object() else {
        return Detection::Broken("model_index.json must be a JSON object; refusing".to_string());
    };
    let Some(found) = object.get("_class_name") else {
        return Detection::Broken("model_index.json has no _class_name; refusing".to_string());
    };
    let Some(name) = found.as_str() else {
        return Detection::Broken(
            "model_index.json's _class_name is not a string; refusing".to_string(),
        );
    };
    if name.is_empty() {
        return Detection::Broken(
            "model_index.json's _class_name is not a string; refusing".to_string(),
        );
    }
    match find(name) {
        Some(p) => Detection::Known(p),
        None => Detection::Unknown(name.to_string()),
    }
}

/// Whether `dir` is the MOSS-Image checkpoint: the registry's own recognition,
/// unchanged.
///
/// Upstream: `pipeline_registry.zig:140  pub fn recognizeMoss`.
pub fn recognize_moss(dir: &str) -> bool {
    matches!(detect(dir), Detection::Known(p) if is_moss_image(p))
}

/// Admits `dir` when it holds a model_index.json: `Ok(None)` when it holds
/// none, else its class and validated tree.
///
/// Upstream: `pipeline_registry.zig:150  pub fn admitDir`.
///
/// # Errors
/// The index or tree refusal, with its sentence in `problem`.
pub fn admit_dir(dir: &str, problem: &mut String) -> Result<Option<Admission>, Error> {
    let Some(text) = read_index(dir, problem)? else {
        return Ok(None);
    };
    let admitted = admit_text(&text, problem)?;
    check_tree(dir, admitted.spec, problem)?;
    Ok(Some(admitted))
}

/// Admits a model_index.json's bytes and the hub file list `paths` that
/// downloads would bring.
///
/// Upstream: `pipeline_registry.zig:160  pub fn admitRemote`.
///
/// # Errors
/// An unsafe hub path, the index's refusal, or a missing component/marker,
/// with its sentence in `problem`.
pub fn admit_remote<P: AsRef<str>>(
    text: &[u8],
    paths: &[P],
    problem: &mut String,
) -> Result<Admission, Error> {
    for path in paths {
        let path = path.as_ref();
        if !remote_path_ok(path) {
            let shown = shown_name(path);
            *problem = format!("the hub tree names an unsafe path \"{shown}\"; refusing");
            return Err(Error::RemotePathUnsafe);
        }
    }
    let admitted = admit_text(text, problem)?;
    for c in admitted.spec.components {
        let prefix = format!("{}/", c.name);
        let present = paths.iter().any(|p| p.as_ref().starts_with(&prefix));
        if !present {
            return Err(remote_missing(problem, admitted.spec, c));
        }
        let mut found = false;
        for marker in c.markers {
            let want = format!("{}/{}", c.name, marker);
            for path in paths {
                if path.as_ref() == want {
                    found = true;
                    break;
                }
            }
            if found {
                break;
            }
        }
        if !found {
            return Err(remote_file_missing(problem, admitted.spec, c));
        }
    }
    Ok(admitted)
}

/// Parses a model_index.json strictly and checks each required subcomponent
/// entry.
///
/// Upstream: `pipeline_registry.zig:194  pub fn admitText`.
///
/// # Errors
/// The index refusal, with its sentence in `problem`.
pub fn admit_text(text: &[u8], problem: &mut String) -> Result<Admission, Error> {
    if text.len() > LIMIT {
        *problem = format!("model_index.json is over the {LIMIT}-byte limit; refusing");
        return Err(Error::IndexTooLarge);
    }
    let parsed: Json = match serde_json::from_slice(text) {
        Ok(value) => value,
        Err(e) => {
            *problem = format!(
                "model_index.json is not valid JSON ({}); refusing",
                json_error_name(&e)
            );
            return Err(Error::IndexMalformed);
        }
    };
    let Some(object) = parsed.as_object() else {
        *problem = "model_index.json must be a JSON object; refusing".to_string();
        return Err(Error::IndexNotObject);
    };
    let Some(class_value) = object.get("_class_name") else {
        *problem = "model_index.json has no _class_name; refusing".to_string();
        return Err(Error::IndexMissingClassName);
    };
    let Some(class_name) = class_value.as_str() else {
        *problem = "model_index.json's _class_name is not a string; refusing".to_string();
        return Err(Error::IndexMissingClassName);
    };
    if class_name.is_empty() {
        *problem = "model_index.json's _class_name is not a string; refusing".to_string();
        return Err(Error::IndexMissingClassName);
    }
    let Some(spec) = find(class_name) else {
        let shown = shown_name(class_name);
        *problem = format!(
            "model_index.json names _class_name \"{shown}\", which is not a registered Diffusers pipeline; refusing"
        );
        return Err(Error::IndexUnknownClassName);
    };
    let mut seen: u64 = 0;
    for (key, value) in object {
        let key = key.as_str();
        if key.as_bytes().first() == Some(&b'_') {
            continue; // _class_name, _diffusers_version, _name_or_path
        }
        if !safe_name(key) {
            let shown = shown_name(key);
            *problem = format!(
                "model_index.json entry \"{shown}\" is not a safe single directory name; refusing"
            );
            return Err(Error::ComponentNameUnsafe);
        }
        let required = component_index(spec, key);
        if value.is_null() {
            if required.is_some() {
                *problem = format!(
                    "model_index.json marks \"{key}\" as null, and {} needs it; refusing",
                    spec.class_name
                );
                return Err(Error::ComponentMissing);
            }
            continue;
        }
        if value.is_array() {
            if required.is_some() {
                if !component_pair(value) {
                    *problem = format!(
                        "model_index.json's \"{key}\" entry for {} is not a [library, class] pair; refusing",
                        spec.class_name
                    );
                    return Err(Error::ComponentNotPair);
                }
            } else if !optional_pair(value) {
                *problem = format!(
                    "model_index.json's \"{key}\" entry is not null, [null, null] or a [library, class] pair; refusing"
                );
                return Err(Error::ComponentNotPair);
            }
        } else if required.is_some() || !scalar(value) {
            let why = if required.is_some() {
                "a required subcomponent"
            } else {
                "not a scalar config value"
            };
            *problem = format!("model_index.json's \"{key}\" entry is {why}; refusing");
            return Err(Error::ComponentNotPair);
        }
        if let Some(i) = required {
            seen |= 1u64 << i;
        }
    }
    for (i, c) in spec.components.iter().enumerate() {
        if seen & (1u64 << i) == 0 {
            *problem = format!(
                "model_index.json has no \"{}\" entry for {}; refusing",
                c.name, spec.class_name
            );
            return Err(Error::ComponentMissing);
        }
    }
    Ok(Admission {
        spec,
        class_name: class_name.to_string(),
    })
}

/// A registered class the backend cannot serve yet: a named refusal, never a
/// text-model attempt.
///
/// Upstream: `pipeline_registry.zig:267  pub fn notServed`.
pub fn not_served(spec: &Pipeline) -> String {
    format!(
        "{} is a Diffusers {} pipeline, and {}: it never opens as a text model",
        spec.class_name,
        spec.kind.tag_name(),
        spec.backend_note
    )
}

/// A class no entry registers: a named refusal that says the model_index.json
/// decided.
///
/// Upstream: `pipeline_registry.zig:272  pub fn unknownClass`.
pub fn unknown_class(class_name: &str) -> String {
    let shown = shown_name(class_name);
    format!(
        "model_index.json names _class_name \"{shown}\", and no Diffusers pipeline in this build registers it: refusing to open it as a text model"
    )
}

/// The token-engine serve flags the refusals read (upstream's `anytype`,
/// shaped like `engine_api.Open`). Defaults match an engine opened with no
/// token-engine flags.
pub trait TextFlags {
    fn drafter(&self) -> Option<&str> {
        None
    }
    fn mtp_drafts(&self) -> Option<u32> {
        None
    }
    fn mtp_confidence(&self) -> Option<f64> {
        None
    }
    fn prompt_cache_gib(&self) -> Option<f64> {
        None
    }
    fn prompt_cache_over_cap(&self) -> bool {
        false
    }
    fn keep(&self) -> Option<i64> {
        None
    }
    /// Whether `--spill-gib` is on (upstream `spill != .off`).
    fn spill(&self) -> bool {
        false
    }
    fn learn(&self) -> Option<&str> {
        None
    }
    fn learn_conversations(&self) -> bool {
        false
    }
    fn slide(&self) -> bool {
        false
    }
    fn recall(&self) -> bool {
        false
    }
    /// Whether `--vision` is set (upstream `vision != null`).
    fn vision(&self) -> bool {
        false
    }
    fn tp(&self) -> u32 {
        1
    }
    fn rank(&self) -> u32 {
        0
    }
    fn record(&self) -> Option<&str> {
        None
    }
    fn kv8(&self) -> bool {
        false
    }
    fn prompt_int8(&self) -> bool {
        false
    }
    fn context(&self) -> Option<i64> {
        None
    }
    fn max_frames(&self) -> Option<u32> {
        None
    }
    fn cfg_enabled(&self) -> bool {
        false
    }
    fn cfg_batched(&self) -> bool {
        false
    }
    fn lanes(&self) -> u32 {
        8
    }
    fn lanes_fixed(&self) -> bool {
        false
    }
    fn segments(&self) -> Option<u32> {
        None
    }
    fn device(&self) -> Option<u32> {
        None
    }
    fn policy(&self) -> &str {
        ""
    }
    fn speed_up(&self) -> Option<&str> {
        None
    }
    fn decode_share(&self) -> Option<f64> {
        None
    }
    fn loops(&self) -> Option<u32> {
        None
    }
    /// Whether `--precision` is set (upstream `precision != null`).
    fn precision(&self) -> bool {
        false
    }
    fn rope_yarn(&self) -> Option<f64> {
        None
    }
}

/// The first token-engine flag a non-LLM Diffusers pipeline cannot honour,
/// through [`pipeline_flag_refusal`].
///
/// Upstream: `pipeline_registry.zig:279  pub fn firstTextFlag`.
pub fn first_text_flag(o: &impl TextFlags) -> Option<&'static str> {
    if o.drafter().is_some() {
        return Some("--drafter");
    }
    if o.mtp_drafts().is_some() || o.mtp_confidence().is_some() {
        return Some("--mtp-drafts");
    }
    if o.prompt_cache_gib().is_some_and(|v| v != 0.0) {
        return Some("--prompt-cache-gib");
    }
    if o.prompt_cache_over_cap() {
        return Some("--prompt-cache-over-cap");
    }
    if o.keep().is_some_and(|v| v != 0) {
        return Some("--checkpoint-slots");
    }
    if o.spill() {
        return Some("--spill-gib");
    }
    if o.learn().is_some() {
        return Some("--learn");
    }
    if o.learn_conversations() {
        return Some("--learn-conversations");
    }
    if o.slide() {
        return Some("--slide");
    }
    if o.recall() {
        return Some("--recall");
    }
    if o.vision() {
        return Some("--vision");
    }
    if o.tp() != 1 || o.rank() != 0 {
        return Some("--tp");
    }
    if o.record().is_some() {
        return Some("--record");
    }
    if o.kv8() {
        return Some("--kv-cache");
    }
    if o.prompt_int8() {
        return Some("--prompt-precision");
    }
    if o.context().is_some() {
        return Some("--context");
    }
    if o.max_frames().is_some() {
        return Some("--max-frames");
    }
    if o.cfg_enabled() || o.cfg_batched() {
        return Some("--cfg");
    }
    if o.lanes_fixed() && o.lanes() != 1 {
        return Some("--parallel");
    }
    if o.segments().is_some_and(|v| v != 1) {
        return Some("--segments");
    }
    if o.device().is_some_and(|v| v != 0) {
        return Some("--device");
    }
    if !o.policy().is_empty() {
        return Some("--policy");
    }
    if o.speed_up().is_some() {
        return Some("--speed-up");
    }
    if o.decode_share().is_some() {
        return Some("--decode-share");
    }
    if o.loops().is_some() {
        return Some("--loops");
    }
    if o.precision() {
        return Some("--precision");
    }
    if o.rope_yarn().is_some() {
        return Some("--rope-yarn");
    }
    None
}

/// A registered video or image pipeline refused a text-engine flag by name,
/// or None for a bare open.
///
/// Upstream: `pipeline_registry.zig:311  pub fn pipelineFlagRefusal`.
pub fn pipeline_flag_refusal(spec: &Pipeline, o: &impl TextFlags) -> Option<String> {
    let flag = first_text_flag(o)?;
    Some(format!(
        "{} is a Diffusers {} pipeline with no token engine: serve it without {flag}",
        spec.class_name,
        spec.kind.tag_name()
    ))
}

/// Every text-engine option a MOSS-Image host refuses by name, or None when
/// `o` only asks for a picture engine.
///
/// Upstream: `pipeline_registry.zig:320  pub fn mossImageRefusal`.
pub fn moss_image_refusal(o: &impl TextFlags) -> Option<&'static str> {
    let refusals: [(&str, bool); 27] = [
        (
            "--drafter loads a separate draft model, and MOSS-Image drafts no tokens: serve it without --drafter",
            o.drafter().is_some(),
        ),
        (
            "--mtp-drafts and --mtp-confidence tune a token family's MTP head, and MOSS-Image has none: serve it without them",
            o.mtp_drafts().is_some() || o.mtp_confidence().is_some(),
        ),
        (
            "--prompt-cache-gib keeps prompt states between token requests, and MOSS-Image keeps none: serve it with --prompt-cache-gib 0 or without it",
            o.prompt_cache_gib().is_some_and(|v| v != 0.0),
        ),
        (
            "--prompt-cache-over-cap lifts a Mac's cache cap, and MOSS-Image keeps no prompt cache: serve it without --prompt-cache-over-cap",
            o.prompt_cache_over_cap(),
        ),
        (
            "--checkpoint-slots keeps prompt states between token requests, and MOSS-Image keeps none: serve it with --checkpoint-slots 0 or without it",
            o.keep().is_some_and(|v| v != 0),
        ),
        (
            "--spill-gib writes evicted prompt states to disk, and MOSS-Image keeps no prompt states: serve it without --spill-gib",
            o.spill(),
        ),
        (
            "--learn keeps shared prompt prefixes across sessions, and MOSS-Image has none: serve it without --learn, --learn-dir or --learn-gib",
            o.learn().is_some(),
        ),
        (
            "--learn-conversations writes conversation states to disk, and MOSS-Image reads no conversations: serve it without --learn-conversations",
            o.learn_conversations(),
        ),
        (
            "--slide learns into the served weights live, and this host loads MOSS-Image read-only: serve it without --slide",
            o.slide(),
        ),
        (
            "--recall drafts from a record of token rows, and MOSS-Image drafts no tokens: serve it without --recall, --recall-dir or --recall-gib",
            o.recall(),
        ),
        (
            "--vision loads a checkpoint's image tower, and MOSS-Image generates pictures and reads none of a request's: serve it without --vision",
            o.vision(),
        ),
        (
            "--tp runs a token family over several ranks, and MOSS-Image's encoder, transformer and decoder load on one CUDA device: serve it without --tp",
            o.tp() != 1 || o.rank() != 0,
        ),
        (
            "--record writes a token family's committed rows, and MOSS-Image commits no tokens: serve it without --record",
            o.record().is_some(),
        ),
        (
            "--kv-cache fp8 keeps a token family's attention caches in fp8, and MOSS-Image keeps none: serve it without --kv-cache",
            o.kv8(),
        ),
        (
            "--prompt-precision int8 sets a token family's prompt matmul precision, and MOSS-Image's recipe is bf16: serve it without --prompt-precision",
            o.prompt_int8(),
        ),
        (
            "--context sizes a token family's window, and MOSS-Image takes a prompt's tokens from the request: serve it without --context",
            o.context().is_some(),
        ),
        (
            "--max-frames sizes a speech reply, and MOSS-Image serves pictures: serve it without --max-frames",
            o.max_frames().is_some(),
        ),
        (
            "--cfg and --cfg-batched run a speech engine's guidance, and MOSS-Image's guidance is the request's --guidance: serve it without them",
            o.cfg_enabled() || o.cfg_batched(),
        ),
        (
            "--parallel sizes a token family's streams, and this host serves one picture at a time: serve it without --parallel",
            o.lanes_fixed() && o.lanes() != 1,
        ),
        (
            "--segments splits a token prompt into chunks, and MOSS-Image encodes a prompt whole: serve it with --segments 1",
            o.segments().is_some_and(|v| v != 1),
        ),
        (
            "--device: MOSS-Image's prompt encoder and image decoder load on CUDA device 0; serve it without --device or with 0",
            o.device().is_some_and(|v| v != 0),
        ),
        (
            "--policy runs a token engine's policy, and MOSS-Image serves one pipeline: serve it without --policy",
            !o.policy().is_empty(),
        ),
        (
            "--speed-up links two Macs, and MOSS-Image serves on one CUDA device: serve it without --speed-up",
            o.speed_up().is_some(),
        ),
        (
            "--decode-share splits a fill step between live token decoders, and MOSS-Image has none: serve it without --decode-share",
            o.decode_share().is_some(),
        ),
        (
            "--loops sets a looped token model's recurrent passes, and MOSS-Image's transformer is fixed: serve it without --loops",
            o.loops().is_some(),
        ),
        (
            "--precision picks a quantized token model's math, and MOSS-Image runs the checkpoint's bf16: serve it without --precision",
            o.precision(),
        ),
        (
            "--rope-yarn stretches a token family's rope, and MOSS-Image's rotary is the checkpoint's: serve it without --rope-yarn",
            o.rope_yarn().is_some(),
        ),
    ];
    for (why, asked) in refusals {
        if asked {
            return Some(why);
        }
    }
    None
}

/// The checkpoint folder's model_index.json bytes, None without one.
///
/// Upstream: `pipeline_registry.zig:354  fn readIndex`.
fn read_index(dir: &str, problem: &mut String) -> Result<Option<Vec<u8>>, Error> {
    let path = Path::new(dir).join("model_index.json");
    match fs::symlink_metadata(&path) {
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => {
            *problem = format!(
                "model_index.json cannot be read ({}); refusing",
                io_error_name(&e)
            );
            return Err(Error::IndexUnreadable);
        }
    }
    let real = match fs::canonicalize(&path) {
        Ok(real) => real,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            *problem = "model_index.json is a broken link; refusing".to_string();
            return Err(Error::IndexUnreadable);
        }
        Err(e) => {
            *problem = format!(
                "model_index.json cannot be read ({}); refusing",
                io_error_name(&e)
            );
            return Err(Error::IndexUnreadable);
        }
    };
    let root = match fs::canonicalize(dir) {
        Ok(root) => root,
        Err(e) => {
            *problem = format!(
                "the checkpoint folder cannot be resolved ({}); refusing",
                io_error_name(&e)
            );
            return Err(Error::IndexUnreadable);
        }
    };
    let root_s = path_to_string(&root);
    let real_s = path_to_string(&real);
    let blobs = snapshot_blobs(&root_s);
    if !target_allowed(&root_s, blobs.as_deref(), &real_s) {
        *problem =
            "model_index.json resolves outside the checkpoint and its blobs; refusing".to_string();
        return Err(Error::IndexOutsideRoot);
    }
    let file = match fs::File::open(&real) {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => {
            *problem = format!(
                "model_index.json cannot be read ({}); refusing",
                io_error_name(&e)
            );
            return Err(Error::IndexUnreadable);
        }
    };
    let mut bytes = Vec::new();
    if let Err(e) = file.take((LIMIT as u64) + 1).read_to_end(&mut bytes) {
        *problem = format!(
            "model_index.json cannot be read ({}); refusing",
            io_error_name(&e)
        );
        return Err(Error::IndexUnreadable);
    }
    if bytes.len() > LIMIT {
        *problem = format!("model_index.json is over the {LIMIT}-byte limit; refusing");
        return Err(Error::IndexTooLarge);
    }
    Ok(Some(bytes))
}

/// Checks each required subcomponent's folder and marker, staying inside the
/// checkpoint and its snapshot blobs.
///
/// Upstream: `pipeline_registry.zig:399  fn checkTree`.
fn check_tree(dir: &str, spec: &'static Pipeline, problem: &mut String) -> Result<(), Error> {
    let root = match fs::canonicalize(dir) {
        Ok(root) => root,
        Err(e) => {
            *problem = format!(
                "{}: the checkpoint folder cannot be resolved ({}); refusing",
                spec.class_name,
                io_error_name(&e)
            );
            return Err(Error::ComponentMissing);
        }
    };
    let root = path_to_string(&root);
    let blobs = snapshot_blobs(&root);
    for c in spec.components {
        let component = Path::new(dir).join(c.name);
        let stat = match fs::symlink_metadata(&component) {
            Ok(stat) => stat,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Err(tree_missing(problem, spec, c, dir));
            }
            Err(e) => {
                *problem = format!(
                    "{} needs the checkpoint's {}/ folder, and it cannot be read ({}); refusing",
                    spec.class_name,
                    c.name,
                    io_error_name(&e)
                );
                return Err(Error::ComponentMissing);
            }
        };
        let kind = stat.file_type();
        if !kind.is_dir() && !kind.is_symlink() {
            *problem = format!(
                "{} needs the checkpoint's {}/ folder, and {} is not a folder; refusing",
                spec.class_name, c.name, c.name
            );
            return Err(Error::ComponentNotDirectory);
        }
        let real = match fs::canonicalize(&component) {
            Ok(real) => real,
            Err(e) => {
                *problem = format!(
                    "{} needs the checkpoint's {}/ folder, and it cannot be resolved ({}); refusing",
                    spec.class_name,
                    c.name,
                    io_error_name(&e)
                );
                return Err(Error::ComponentMissing);
            }
        };
        let real = path_to_string(&real);
        if real == root || !path_within(&root, &real) {
            *problem = format!(
                "{}'s {}/ folder resolves outside the checkpoint; refusing",
                spec.class_name, c.name
            );
            return Err(Error::ComponentOutsideRoot);
        }
        let resolved = match fs::metadata(&component) {
            Ok(resolved) => resolved,
            Err(e) => {
                *problem = format!(
                    "{} needs the checkpoint's {}/ folder, and it cannot be read ({}); refusing",
                    spec.class_name,
                    c.name,
                    io_error_name(&e)
                );
                return Err(Error::ComponentMissing);
            }
        };
        if !resolved.is_dir() {
            *problem = format!(
                "{} needs the checkpoint's {}/ folder, and it resolves to a file; refusing",
                spec.class_name, c.name
            );
            return Err(Error::ComponentNotDirectory);
        }
        let mut found = false;
        for marker in c.markers {
            let path = component.join(marker);
            let file = match fs::metadata(&path) {
                Ok(file) => file,
                Err(_) => continue,
            };
            let kind = file.file_type();
            if !kind.is_file() && !kind.is_symlink() {
                continue;
            }
            let file_real = match fs::canonicalize(&path) {
                Ok(file_real) => file_real,
                Err(_) => continue,
            };
            let file_real = path_to_string(&file_real);
            if !target_allowed(&root, blobs.as_deref(), &file_real) {
                *problem = format!(
                    "{}'s {}/{marker} resolves outside the checkpoint and its blobs; refusing",
                    spec.class_name, c.name
                );
                return Err(Error::ComponentFileOutsideRoot);
            }
            found = true;
            break;
        }
        if !found {
            return Err(file_missing(problem, spec, c));
        }
    }
    Ok(())
}

/// The canonical sibling `blobs/` of a genuine HF snapshot
/// `<repo>/snapshots/<rev>`, or None.
///
/// Upstream: `pipeline_registry.zig:458  fn snapshotBlobs`.
fn snapshot_blobs(root: &str) -> Option<String> {
    let parent = Path::new(root).parent()?;
    if parent.file_name()? != std::ffi::OsStr::new("snapshots") {
        return None;
    }
    let repo = parent.parent()?;
    let blobs = repo.join("blobs");
    let stat = fs::symlink_metadata(&blobs).ok()?;
    if !stat.file_type().is_dir() {
        return None; // a symlinked blobs/ is never a snapshot's own store
    }
    let real = fs::canonicalize(&blobs).ok()?;
    let repo_s = path_to_string(repo);
    let real_s = path_to_string(&real);
    if !path_within(&repo_s, &real_s) {
        return None;
    }
    Some(real_s)
}

/// Whether canonical `path` is `root` or below it; both arguments must
/// already be canonical.
///
/// Upstream: `pipeline_registry.zig:475  pub fn pathWithin`.
pub fn path_within(root: &str, path: &str) -> bool {
    if root == path {
        return true;
    }
    if path.len() <= root.len() || root.is_empty() {
        return false;
    }
    let rb = root.as_bytes();
    let pb = path.as_bytes();
    if pb[..rb.len()] != *rb {
        return false;
    }
    is_sep(rb[rb.len() - 1]) || is_sep(pb[rb.len()])
}

fn is_sep(byte: u8) -> bool {
    std::path::is_separator(char::from(byte))
}

/// Whether a canonical file target stays in the checkpoint or, for a real HF
/// snapshot, its sibling blobs.
///
/// Upstream: `pipeline_registry.zig:483  pub fn targetAllowed`.
pub fn target_allowed(root: &str, blobs: Option<&str>, target: &str) -> bool {
    if path_within(root, target) {
        return true;
    }
    if let Some(b) = blobs {
        return path_within(b, target);
    }
    false
}

/// A hub file path that a snapshot may hold: relative, ASCII-printable, and
/// no traversal or reserved segment.
///
/// Upstream: `pipeline_registry.zig:490  pub fn remotePathOk`.
pub fn remote_path_ok(path: &str) -> bool {
    let bytes = path.as_bytes();
    if bytes.is_empty() || bytes[0] == b'/' {
        return false;
    }
    for &ch in bytes {
        if !(0x20..0x7f).contains(&ch) || ch == b'\\' || ch == b':' {
            return false;
        }
    }
    for part in path.split('/') {
        let pb = part.as_bytes();
        if pb.is_empty() {
            return false;
        }
        if pb[pb.len() - 1] == b'.' || pb[pb.len() - 1] == b' ' {
            return false;
        }
        if part == "." || part == ".." {
            return false;
        }
    }
    true
}

fn remote_missing(problem: &mut String, spec: &Pipeline, c: &Component) -> Error {
    *problem = format!(
        "{} needs a {}/ folder, and the hub tree has none; refusing",
        spec.class_name, c.name
    );
    Error::ComponentMissing
}

fn tree_missing(problem: &mut String, spec: &Pipeline, c: &Component, dir: &str) -> Error {
    *problem = format!(
        "{} needs the checkpoint's {}/ folder, and {} has none; refusing",
        spec.class_name, c.name, dir
    );
    Error::ComponentMissing
}

fn remote_file_missing(problem: &mut String, spec: &Pipeline, c: &Component) -> Error {
    *problem = format!(
        "{}'s {}/ has none of {}; refusing",
        spec.class_name,
        c.name,
        c.markers.first().copied().unwrap_or("")
    );
    Error::ComponentFileMissing
}

fn file_missing(problem: &mut String, spec: &Pipeline, c: &Component) -> Error {
    *problem = format!(
        "{}'s {}/ has none of {}; refusing",
        spec.class_name,
        c.name,
        c.markers.first().copied().unwrap_or("")
    );
    Error::ComponentFileMissing
}

/// A component name from a hub file, printable and short enough to name in a
/// refusal.
///
/// Upstream: `pipeline_registry.zig:526  fn shownName`.
fn shown_name(name: &str) -> String {
    if name.is_empty() {
        return "<empty>".to_string();
    }
    if name.len() > 64 {
        return "<over 64 bytes>".to_string();
    }
    if name.bytes().any(|ch| !(0x20..0x7f).contains(&ch)) {
        return "<unprintable>".to_string();
    }
    name.to_string()
}

/// Upstream: `pipeline_registry.zig:533  fn safeName`.
fn safe_name(name: &str) -> bool {
    let bytes = name.as_bytes();
    if bytes.is_empty() || bytes.len() > 128 {
        return false;
    }
    if bytes[0] == b'.' || bytes[0] == b' ' {
        return false;
    }
    let last = bytes[bytes.len() - 1];
    if last == b'.' || last == b' ' {
        return false;
    }
    if name == "." || name == ".." {
        return false;
    }
    for &ch in bytes {
        if !(0x21..0x7f).contains(&ch) {
            return false;
        }
        if ch == b'/' || ch == b'\\' || ch == b':' {
            return false;
        }
    }
    true
}

/// Upstream: `pipeline_registry.zig:544  fn componentPair`.
fn component_pair(value: &Json) -> bool {
    let Some(items) = value.as_array() else {
        return false;
    };
    if items.len() != 2 {
        return false;
    }
    items
        .iter()
        .all(|item| item.as_str().is_some_and(|text| !text.is_empty()))
}

/// Upstream: `pipeline_registry.zig:550  fn optionalPair`.
fn optional_pair(value: &Json) -> bool {
    if component_pair(value) {
        return true;
    }
    let Some(items) = value.as_array() else {
        return false;
    };
    items.len() == 2 && items[0].is_null() && items[1].is_null()
}

/// Upstream: `pipeline_registry.zig:556  fn scalar`.
fn scalar(value: &Json) -> bool {
    matches!(value, Json::Bool(_) | Json::Number(_) | Json::String(_))
}

/// Upstream: `pipeline_registry.zig:563  fn componentIndex`.
fn component_index(spec: &Pipeline, name: &str) -> Option<usize> {
    spec.components
        .iter()
        .position(|c| c.name == name)
}

fn path_to_string(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

/// Zig's `@errorName` for a JSON parse error, as close as serde_json's
/// categories allow.
fn json_error_name(e: &serde_json::Error) -> &'static str {
    if e.is_eof() {
        return "UnexpectedEndOfInput";
    }
    let text = e.to_string();
    if text.contains("recursion limit") {
        "ValueTooLarge"
    } else if text.contains("invalid unicode code point") {
        "InvalidUTF8"
    } else {
        "SyntaxError"
    }
}

/// Zig's `@errorName` for a filesystem error.
fn io_error_name(err: &std::io::Error) -> &'static str {
    use std::io::ErrorKind;
    match err.kind() {
        ErrorKind::NotFound => "FileNotFound",
        ErrorKind::PermissionDenied => "AccessDenied",
        ErrorKind::AlreadyExists => "PathAlreadyExists",
        ErrorKind::InvalidInput => "InvalidArgument",
        ErrorKind::UnexpectedEof => "EndOfStream",
        ErrorKind::TimedOut => "Timeout",
        ErrorKind::Interrupted => "Interrupted",
        _ => {
            #[cfg(unix)]
            if let Some(code) = err.raw_os_error() {
                if code == libc::ELOOP {
                    return "SymLinkLoop";
                }
                if code == libc::ENOTDIR {
                    return "NotDir";
                }
                if code == libc::EISDIR {
                    return "IsDir";
                }
                if code == libc::ENAMETOOLONG {
                    return "NameTooLong";
                }
                if code == libc::EACCES || code == libc::EPERM {
                    return "AccessDenied";
                }
            }
            "SystemError"
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

    /// A unique test folder under the system temp directory, cleaned on drop.
    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(tag: &str) -> TempDir {
            let n = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "tf-pipeline-registry-{}-{tag}-{n}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).expect("temp dir");
            TempDir { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    /// A model_index.json naming `spec` with every required component as a
    /// valid diffusers pair.
    ///
    /// Upstream: `pipeline_registry_test.zig:8  fn indexFor`.
    fn index_for(spec: &Pipeline) -> String {
        let mut out = format!(
            "{{\"_class_name\":\"{}\",\"_diffusers_version\":\"0.38.0\"",
            spec.class_name
        );
        for c in spec.components {
            out.push_str(&format!(
                ",\"{}\":[\"pipeline_test\",\"{}Component\"]",
                c.name, c.name
            ));
        }
        out.push('}');
        out
    }

    /// Writes `spec`'s complete checkpoint under `tmp`: model_index.json and
    /// every component's first marker.
    ///
    /// Upstream: `pipeline_registry_test.zig:17  fn fixture`.
    fn fixture(tmp: &TempDir, spec: &Pipeline) -> String {
        for c in spec.components {
            let dir = tmp.path().join(c.name);
            fs::create_dir_all(&dir).expect("component dir");
            fs::write(dir.join(c.markers[0]), "{}").expect("marker file");
        }
        fs::write(tmp.path().join("model_index.json"), index_for(spec)).expect("model_index.json");
        let real = fs::canonicalize(tmp.path()).expect("real path");
        path_to_string(&real)
    }

    /// Upstream: `pipeline_registry_test.zig:26  fn componentPaths`.
    fn component_paths(spec: &Pipeline) -> Vec<String> {
        spec.components
            .iter()
            .map(|c| format!("{}/{}", c.name, c.markers[0]))
            .collect()
    }

    fn as_refs(paths: &[String]) -> Vec<&str> {
        paths.iter().map(String::as_str).collect()
    }

    fn symlink_file(target: &Path, link: &Path) -> bool {
        match std::os::unix::fs::symlink(target, link) {
            Ok(()) => true,
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::PermissionDenied | std::io::ErrorKind::Unsupported
                ) =>
            {
                false // Windows without the symlink privilege
            }
            Err(e) => panic!("symlink {} -> {}: {e}", link.display(), target.display()),
        }
    }

    /// The flags `moss_image_refusal` reads, shaped like upstream's Flags
    /// (itself shaped like engine_api.Open without importing the engine API).
    ///
    /// Upstream: `pipeline_registry_test.zig:220  const Flags`.
    #[derive(Clone, Debug)]
    struct Flags {
        drafter: Option<String>,
        mtp_drafts: Option<u32>,
        mtp_confidence: Option<f32>,
        prompt_cache_gib: Option<u32>,
        prompt_cache_over_cap: bool,
        keep: Option<u32>,
        spill: Spill,
        learn: Option<String>,
        learn_conversations: bool,
        slide: bool,
        recall: bool,
        vision: Option<u8>,
        tp: u32,
        rank: u32,
        record: Option<String>,
        kv8: bool,
        prompt_int8: bool,
        context: Option<i64>,
        max_frames: Option<u32>,
        cfg_enabled: bool,
        cfg_batched: bool,
        lanes: u32,
        lanes_fixed: bool,
        segments: Option<u32>,
        device: Option<u32>,
        policy: String,
        speed_up: Option<u8>,
        decode_share: Option<u8>,
        loops: Option<u32>,
        precision: Option<u8>,
        rope_yarn: Option<u8>,
    }

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    enum Spill {
        #[default]
        Off,
        On,
    }

    impl TextFlags for Flags {
        fn drafter(&self) -> Option<&str> {
            self.drafter.as_deref()
        }
        fn mtp_drafts(&self) -> Option<u32> {
            self.mtp_drafts
        }
        fn mtp_confidence(&self) -> Option<f64> {
            self.mtp_confidence.map(f64::from)
        }
        fn prompt_cache_gib(&self) -> Option<f64> {
            self.prompt_cache_gib.map(f64::from)
        }
        fn prompt_cache_over_cap(&self) -> bool {
            self.prompt_cache_over_cap
        }
        fn keep(&self) -> Option<i64> {
            self.keep.map(i64::from)
        }
        fn spill(&self) -> bool {
            self.spill != Spill::Off
        }
        fn learn(&self) -> Option<&str> {
            self.learn.as_deref()
        }
        fn learn_conversations(&self) -> bool {
            self.learn_conversations
        }
        fn slide(&self) -> bool {
            self.slide
        }
        fn recall(&self) -> bool {
            self.recall
        }
        fn vision(&self) -> bool {
            self.vision.is_some()
        }
        fn tp(&self) -> u32 {
            self.tp
        }
        fn rank(&self) -> u32 {
            self.rank
        }
        fn record(&self) -> Option<&str> {
            self.record.as_deref()
        }
        fn kv8(&self) -> bool {
            self.kv8
        }
        fn prompt_int8(&self) -> bool {
            self.prompt_int8
        }
        fn context(&self) -> Option<i64> {
            self.context
        }
        fn max_frames(&self) -> Option<u32> {
            self.max_frames
        }
        fn cfg_enabled(&self) -> bool {
            self.cfg_enabled
        }
        fn cfg_batched(&self) -> bool {
            self.cfg_batched
        }
        fn lanes(&self) -> u32 {
            self.lanes
        }
        fn lanes_fixed(&self) -> bool {
            self.lanes_fixed
        }
        fn segments(&self) -> Option<u32> {
            self.segments
        }
        fn device(&self) -> Option<u32> {
            self.device
        }
        fn policy(&self) -> &str {
            &self.policy
        }
        fn speed_up(&self) -> Option<&str> {
            self.speed_up.map(|_| "")
        }
        fn decode_share(&self) -> Option<f64> {
            self.decode_share.map(f64::from)
        }
        fn loops(&self) -> Option<u32> {
            self.loops
        }
        fn precision(&self) -> bool {
            self.precision.is_some()
        }
        fn rope_yarn(&self) -> Option<f64> {
            self.rope_yarn.map(f64::from)
        }
    }

    impl Default for Flags {
        fn default() -> Flags {
            Flags {
                drafter: None,
                mtp_drafts: None,
                mtp_confidence: None,
                prompt_cache_gib: None,
                prompt_cache_over_cap: false,
                keep: None,
                spill: Spill::Off,
                learn: None,
                learn_conversations: false,
                slide: false,
                recall: false,
                vision: None,
                tp: 1,
                rank: 0,
                record: None,
                kv8: false,
                prompt_int8: false,
                context: None,
                max_frames: None,
                cfg_enabled: false,
                cfg_batched: false,
                lanes: 8,
                lanes_fixed: false,
                segments: None,
                device: None,
                policy: String::new(),
                speed_up: None,
                decode_share: None,
                loops: None,
                precision: None,
                rope_yarn: None,
            }
        }
    }

    impl Flags {
        fn empty() -> Flags {
            Flags::default()
        }
    }

    /// Upstream: `pipeline_registry_test.zig:34  test "pipeline registry:
    /// MOSS-Image is native and every named video class is registered but not
    /// served"`.
    #[test]
    fn moss_image_is_native_and_every_named_video_class_is_registered_but_not_served() {
        let moss = find("MOSSImagePipeline").unwrap_or_else(|| panic!("NotRegistered"));
        assert!(is_moss_image(moss));
        assert_eq!(Kind::Image, moss.kind);
        assert!(moss.backend_ready);
        assert!(moss.backend_note.contains("CUDA"));
        for name in [
            "WanPipeline",
            "WanImageToVideoPipeline",
            "LTXPipeline",
            "HunyuanVideoPipeline",
            "CogVideoXPipeline",
        ] {
            let p = find(name).unwrap_or_else(|| panic!("NotRegistered"));
            assert_eq!(Kind::Video, p.kind);
            assert!(!p.backend_ready);
            assert!(p.backend_note.contains("not served"));
        }
        assert!(find("QwenImage21Pipeline").is_none());
        assert!(find("MOSSImagePipeline2").is_none());
        assert!(find("").is_none());
    }

    /// Upstream: `pipeline_registry_test.zig:51  test "pipeline registry:
    /// every registered class admits its complete tree without a root
    /// config.json"`.
    #[test]
    fn every_registered_class_admits_its_complete_tree_without_a_root_config_json() {
        for spec in PIPELINES {
            let tmp = TempDir::new("complete");
            let dir = fixture(&tmp, spec);
            let mut problem = String::new();
            let admitted = admit_dir(&dir, &mut problem)
                .unwrap_or_else(|e| panic!("{} refused: {e}", spec.class_name))
                .unwrap_or_else(|| panic!("NotAdmitted"));
            assert_eq!(spec.class_name, admitted.class_name);
            assert_eq!(spec.kind, admitted.spec.kind);
            assert_eq!(0, problem.len());
        }
    }

    /// Upstream: `pipeline_registry_test.zig:68  test "pipeline registry: a
    /// folder without model_index.json is not a pipeline, and one with a broken
    /// index is named"`.
    #[test]
    fn a_folder_without_model_index_json_is_not_a_pipeline_and_one_with_a_broken_index_is_named() {
        let tmp = TempDir::new("broken");
        fs::write(
            tmp.path().join("config.json"),
            "{\"model_type\":\"qwen3_5\"}",
        )
        .unwrap();
        let dir = path_to_string(&fs::canonicalize(tmp.path()).unwrap());
        let mut problem = String::new();
        assert!(admit_dir(&dir, &mut problem).unwrap().is_none());
        assert!(problem.is_empty());
        assert!(matches!(detect(&dir), Detection::None));

        fs::write(
            tmp.path().join("model_index.json"),
            "{\"_class_name\": 4}",
        )
        .unwrap();
        assert_eq!(
            admit_dir(&dir, &mut problem),
            Err(Error::IndexMissingClassName)
        );
        assert!(problem.contains("not a string"));
        match detect(&dir) {
            Detection::Broken(why) => assert!(why.contains("not a string")),
            other => panic!("wrong detection: {other:?}"),
        }
    }

    /// Upstream: `pipeline_registry_test.zig:89  test "pipeline registry:
    /// required, null, malformed, unknown, malformed-JSON and traversing
    /// entries are refused by name"`.
    #[test]
    fn required_null_malformed_unknown_malformed_json_and_traversing_entries_are_refused_by_name() {
        let base = "{\"_class_name\":\"MOSSImagePipeline\",\"transformer\":[\"pipeline_moss_image\",\"MOSSImageTransformer\"],\"text_encoder\":[\"transformers\",\"Qwen3_5Model\"],\"tokenizer\":[\"transformers\",\"Qwen2Tokenizer\"],\"vae\":[\"diffusers\",\"AutoencoderKLFlux2\"],\"scheduler\":[\"pipeline_moss_image\",\"MOSSImageScheduler\"]";
        let no_transformer = "{\"_class_name\":\"MOSSImagePipeline\",\"text_encoder\":[\"transformers\",\"Qwen3_5Model\"],\"tokenizer\":[\"transformers\",\"Qwen2Tokenizer\"],\"vae\":[\"diffusers\",\"AutoencoderKLFlux2\"],\"scheduler\":[\"pipeline_moss_image\",\"MOSSImageScheduler\"]";
        let cases: [(String, Error, &str); 12] = [
            (
                "{\"_class_name\":\"MOSSImagePipeline\",\"text_encoder\":[\"a\",\"B\"],\"tokenizer\":[\"a\",\"B\"],\"vae\":[\"a\",\"B\"],\"scheduler\":[\"a\",\"B\"]}".to_string(),
                Error::ComponentMissing,
                "transformer",
            ),
            (
                format!("{no_transformer},\"transformer\":null}}"),
                Error::ComponentMissing,
                "null",
            ),
            (
                format!("{no_transformer},\"transformer\":\"MOSSImageTransformer\"}}"),
                Error::ComponentNotPair,
                "transformer",
            ),
            (
                format!("{base},\"../escape\":[\"diffusers\",\"X\"]}}"),
                Error::ComponentNameUnsafe,
                "../escape",
            ),
            (
                format!("{base},\"foo/bar\":[\"diffusers\",\"X\"]}}"),
                Error::ComponentNameUnsafe,
                "foo/bar",
            ),
            (
                format!("{base},\"a\\\\b\":[\"diffusers\",\"X\"]}}"),
                Error::ComponentNameUnsafe,
                "a\\b",
            ),
            (
                format!("{base},\"\":[\"diffusers\",\"X\"]}}"),
                Error::ComponentNameUnsafe,
                "<empty>",
            ),
            (
                "{\"_class_name\":\"WanPipeline\"}".to_string(),
                Error::ComponentMissing,
                "scheduler",
            ),
            (
                "{\"_class_name\":\"UnknownPipeline\"}".to_string(),
                Error::IndexUnknownClassName,
                "UnknownPipeline",
            ),
            ("[]".to_string(), Error::IndexNotObject, "JSON object"),
            ("{".to_string(), Error::IndexMalformed, "JSON"),
            (
                "{\"transformer\":[\"a\",\"B\"]}".to_string(),
                Error::IndexMissingClassName,
                "_class_name",
            ),
        ];
        for (text, want, name) in cases {
            let mut problem = String::new();
            let got = admit_text(text.as_bytes(), &mut problem);
            assert_eq!(got, Err(want), "text {text:?}");
            if !problem.contains(name) {
                panic!("missing \"{name}\" in \"{problem}\"");
            }
        }
    }

    /// Upstream: `pipeline_registry_test.zig:119  test "pipeline registry: the
    /// disk tree must hold each component folder and marker, and stay inside
    /// the checkpoint"`.
    #[test]
    fn the_disk_tree_must_hold_each_component_folder_and_marker_and_stay_inside_the_checkpoint() {
        let moss = find("MOSSImagePipeline").unwrap();

        let missing_file = TempDir::new("missing-file");
        let dir = fixture(&missing_file, moss);
        fs::remove_file(missing_file.path().join("vae/config.json")).unwrap();
        let mut problem = String::new();
        assert_eq!(
            admit_dir(&dir, &mut problem),
            Err(Error::ComponentFileMissing)
        );
        assert!(problem.contains("vae") && problem.contains("config.json"));

        let missing_dir = TempDir::new("missing-dir");
        let dir2 = fixture(&missing_dir, moss);
        fs::remove_dir_all(missing_dir.path().join("scheduler")).unwrap();
        problem.clear();
        assert_eq!(admit_dir(&dir2, &mut problem), Err(Error::ComponentMissing));
        assert!(problem.contains("scheduler"));

        let outside = TempDir::new("outside");
        fs::create_dir_all(outside.path().join("transformer")).unwrap();
        fs::write(outside.path().join("transformer/config.json"), "{}").unwrap();
        let target = fs::canonicalize(outside.path().join("transformer")).unwrap();
        let linked = TempDir::new("linked");
        let dir3 = fixture(&linked, moss);
        fs::remove_dir_all(linked.path().join("transformer")).unwrap();
        if !symlink_file(&target, &linked.path().join("transformer")) {
            return; // Windows without the symlink privilege
        }
        problem.clear();
        assert_eq!(
            admit_dir(&dir3, &mut problem),
            Err(Error::ComponentOutsideRoot)
        );
        assert!(problem.contains("outside the checkpoint"));
    }

    /// Upstream: `pipeline_registry_test.zig:160  test "pipeline registry: the
    /// hub file list admits the same tree and names a missing component or
    /// marker"`.
    #[test]
    fn the_hub_file_list_admits_the_same_tree_and_names_a_missing_component_or_marker() {
        let moss = find("MOSSImagePipeline").unwrap();
        let text = index_for(moss);

        let paths = component_paths(moss);
        let mut problem = String::new();
        let admitted = admit_remote(text.as_bytes(), &as_refs(&paths), &mut problem).unwrap();
        assert_eq!("MOSSImagePipeline", admitted.class_name);

        let no_component: Vec<&str> = paths
            .iter()
            .filter(|p| !p.starts_with("vae/"))
            .map(String::as_str)
            .collect();
        assert_eq!(
            admit_remote(text.as_bytes(), &no_component, &mut problem),
            Err(Error::ComponentMissing)
        );
        assert!(problem.contains("vae"));

        let mut no_marker: Vec<&str> = vec!["transformer/weights.safetensors"];
        for p in &paths {
            if p != "transformer/config.json" && !p.is_empty() && p != "model_index.json" {
                no_marker.push(p);
            }
        }
        assert_eq!(
            admit_remote(text.as_bytes(), &no_marker, &mut problem),
            Err(Error::ComponentFileMissing)
        );
        assert!(problem.contains("transformer"));
    }

    /// Upstream: `pipeline_registry_test.zig:184  test "pipeline registry: an
    /// oversized model_index.json is refused with its limit"`.
    #[test]
    fn an_oversized_model_index_json_is_refused_with_its_limit() {
        let tmp = TempDir::new("oversized");
        let file = fs::File::create(tmp.path().join("model_index.json")).unwrap();
        file.set_len((LIMIT + 1) as u64).unwrap();
        drop(file);
        let dir = path_to_string(&fs::canonicalize(tmp.path()).unwrap());
        let mut problem = String::new();
        assert_eq!(admit_dir(&dir, &mut problem), Err(Error::IndexTooLarge));
        assert!(problem.contains("over the 1048576-byte limit"));
    }

    /// Upstream: `pipeline_registry_test.zig:200  test "pipeline registry:
    /// backend dispatch refuses a video class and an unknown class by name"`.
    #[test]
    fn backend_dispatch_refuses_a_video_class_and_an_unknown_class_by_name() {
        let tmp = TempDir::new("dispatch");
        fs::write(
            tmp.path().join("model_index.json"),
            "{\"_class_name\":\"WanPipeline\"}",
        )
        .unwrap();
        let dir = path_to_string(&fs::canonicalize(tmp.path()).unwrap());
        let Detection::Known(wan) = detect(&dir) else {
            panic!("WanPipeline not detected");
        };
        let why = not_served(wan);
        assert!(why.contains("WanPipeline"));
        assert!(why.contains("video"));
        assert!(why.contains("never opens as a text model"));
        let unknown = unknown_class("MadeUpPipeline");
        assert!(unknown.contains("MadeUpPipeline"));
        assert!(unknown.contains("refusing to open it as a text model"));
    }

    /// Upstream: `pipeline_registry_test.zig:255  test "pipeline registry:
    /// MOSS-Image's refusal sentences are the ones origin/main serves, word
    /// for word"`.
    #[test]
    fn moss_images_refusal_sentences_are_the_ones_origin_main_serves_word_for_word() {
        assert_eq!(moss_image_refusal(&Flags::empty()), None);
        assert_eq!(
            moss_image_refusal(&Flags {
                prompt_cache_gib: Some(0),
                keep: Some(0),
                segments: Some(1),
                device: Some(0),
                ..Flags::empty()
            }),
            None
        );
        assert_eq!(
            moss_image_refusal(&Flags {
                spill: Spill::On,
                ..Flags::empty()
            })
            .unwrap(),
            "--spill-gib writes evicted prompt states to disk, and MOSS-Image keeps no prompt states: serve it without --spill-gib"
        );
        assert_eq!(
            moss_image_refusal(&Flags {
                drafter: Some("dir".to_string()),
                ..Flags::empty()
            })
            .unwrap(),
            "--drafter loads a separate draft model, and MOSS-Image drafts no tokens: serve it without --drafter"
        );
        assert_eq!(
            moss_image_refusal(&Flags {
                context: Some(8192),
                ..Flags::empty()
            })
            .unwrap(),
            "--context sizes a token family's window, and MOSS-Image takes a prompt's tokens from the request: serve it without --context"
        );
        assert_eq!(
            moss_image_refusal(&Flags {
                device: Some(1),
                ..Flags::empty()
            })
            .unwrap(),
            "--device: MOSS-Image's prompt encoder and image decoder load on CUDA device 0; serve it without --device or with 0"
        );
        assert_eq!(
            moss_image_refusal(&Flags {
                vision: Some(1),
                ..Flags::empty()
            })
            .unwrap(),
            "--vision loads a checkpoint's image tower, and MOSS-Image generates pictures and reads none of a request's: serve it without --vision"
        );
        let flags: [(Flags, &str); 13] = [
            (
                Flags {
                    mtp_drafts: Some(4),
                    ..Flags::empty()
                },
                "--mtp-drafts",
            ),
            (
                Flags {
                    prompt_cache_gib: Some(4),
                    ..Flags::empty()
                },
                "--prompt-cache-gib",
            ),
            (
                Flags {
                    keep: Some(8),
                    ..Flags::empty()
                },
                "--checkpoint-slots",
            ),
            (
                Flags {
                    learn: Some("dir".to_string()),
                    ..Flags::empty()
                },
                "--learn",
            ),
            (
                Flags {
                    learn_conversations: true,
                    ..Flags::empty()
                },
                "--learn-conversations",
            ),
            (
                Flags {
                    slide: true,
                    ..Flags::empty()
                },
                "--slide",
            ),
            (
                Flags {
                    recall: true,
                    ..Flags::empty()
                },
                "--recall",
            ),
            (
                Flags {
                    tp: 2,
                    ..Flags::empty()
                },
                "--tp",
            ),
            (
                Flags {
                    record: Some("dir".to_string()),
                    ..Flags::empty()
                },
                "--record",
            ),
            (
                Flags {
                    kv8: true,
                    ..Flags::empty()
                },
                "--kv-cache",
            ),
            (
                Flags {
                    lanes: 4,
                    lanes_fixed: true,
                    ..Flags::empty()
                },
                "--parallel",
            ),
            (
                Flags {
                    segments: Some(4),
                    ..Flags::empty()
                },
                "--segments",
            ),
            (
                Flags {
                    policy: "x".to_string(),
                    ..Flags::empty()
                },
                "--policy",
            ),
        ];
        for (flags, flag) in flags {
            let why = moss_image_refusal(&flags).unwrap();
            assert!(why.contains(flag), "{why:?} does not name {flag:?}");
        }
    }

    /// Upstream: `pipeline_registry_test.zig:292  test "pipeline registry: a
    /// video pipeline's shared flag refusal names the class and the first text
    /// flag"`.
    #[test]
    fn a_video_pipelines_shared_flag_refusal_names_the_class_and_the_first_text_flag() {
        let wan = find("WanPipeline").unwrap();
        assert_eq!(pipeline_flag_refusal(wan, &Flags::empty()), None);
        let why = pipeline_flag_refusal(
            wan,
            &Flags {
                drafter: Some("dir".to_string()),
                recall: true,
                ..Flags::empty()
            },
        )
        .unwrap();
        assert!(why.contains("WanPipeline"));
        assert!(why.contains("video"));
        assert!(why.contains("--drafter"));
        assert_eq!(
            first_text_flag(&Flags {
                prompt_int8: true,
                ..Flags::empty()
            })
            .unwrap(),
            "--prompt-precision"
        );
    }

    /// Upstream: `pipeline_registry_test.zig:305  test "pipeline registry: real
    /// Wan2.2 optional kwargs and [null, null] entries admit, required ones
    /// still refuse"`.
    #[test]
    fn real_wan22_optional_kwargs_and_null_null_entries_admit_required_ones_still_refuse() {
        let required = "\"scheduler\":[\"diffusers\",\"FlowMatchEulerDiscreteScheduler\"],\"text_encoder\":[\"transformers\",\"UMT5EncoderModel\"],\"tokenizer\":[\"transformers\",\"T5TokenizerFast\"],\"transformer\":[\"diffusers\",\"WanTransformer3DModel\"],\"vae\":[\"diffusers\",\"AutoencoderKLWan\"]";
        let no_transformer = "\"scheduler\":[\"diffusers\",\"FlowMatchEulerDiscreteScheduler\"],\"text_encoder\":[\"transformers\",\"UMT5EncoderModel\"],\"tokenizer\":[\"transformers\",\"T5TokenizerFast\"],\"vae\":[\"diffusers\",\"AutoencoderKLWan\"]";
        let wan22 = format!(
            "{{\"_class_name\":\"WanPipeline\",{required},\"boundary_ratio\":0.875,\"expand_timesteps\":false,\"transformer_2\":[null,null],\"safety_checker\":[null,null],\"feature_extractor\":[null,null],\"guidance_scale\":5}}"
        );
        let mut problem = String::new();
        let admitted = admit_text(wan22.as_bytes(), &mut problem).unwrap();
        assert_eq!("WanPipeline", admitted.class_name);
        for text in [
            format!(
                "{{\"_class_name\":\"WanPipeline\",{no_transformer},\"transformer\":[null,null]}}"
            ),
            format!("{{\"_class_name\":\"WanPipeline\",{required},\"extra\":[1,2]}}"),
            format!("{{\"_class_name\":\"WanPipeline\",{required},\"extra\":{{\"x\":1}}}}"),
        ] {
            problem.clear();
            assert_eq!(
                admit_text(text.as_bytes(), &mut problem),
                Err(Error::ComponentNotPair),
                "text {text:?}"
            );
        }
    }

    /// Upstream: `pipeline_registry_test.zig:325  test "pipeline registry:
    /// unsafe hub paths are refused before admission"`.
    #[test]
    fn unsafe_hub_paths_are_refused_before_admission() {
        let moss = find("MOSSImagePipeline").unwrap();
        let text = index_for(moss);
        for path in [
            "../escape/x",
            "foo/../transformer/config.json",
            "transformer/../../etc/passwd",
            "/etc/passwd",
            "a\\\\b",
            "a:b",
            "a//b",
            "a/./b",
            "a/b.",
            "a/b ",
            "a/\u{1}",
            "a/é",
        ] {
            let mut problem = String::new();
            assert!(!remote_path_ok(path), "{path:?}");
            assert_eq!(
                admit_remote(text.as_bytes(), &[path], &mut problem),
                Err(Error::RemotePathUnsafe),
                "path {path:?}"
            );
            assert!(problem.contains("unsafe path"));
        }
        assert!(remote_path_ok("transformer/config copy.json"));
    }

    /// Upstream: `pipeline_registry_test.zig:353  test "pipeline registry:
    /// canonical containment allows the checkpoint and, only for a snapshot,
    /// its blobs"`.
    #[test]
    fn canonical_containment_allows_the_checkpoint_and_only_for_a_snapshot_its_blobs() {
        assert!(path_within(
            "/repo/snapshots/rev",
            "/repo/snapshots/rev/transformer"
        ));
        assert!(path_within(
            "/repo/snapshots/rev",
            "/repo/snapshots/rev"
        ));
        assert!(!path_within(
            "/repo/snapshots/rev",
            "/repo/snapshots/revision/x"
        ));
        assert!(target_allowed(
            "/repo/snapshots/rev",
            Some("/repo/blobs"),
            "/repo/blobs/model_index"
        ));
        assert!(target_allowed(
            "/repo/snapshots/rev",
            None,
            "/repo/snapshots/rev/config.json"
        ));
        assert!(!target_allowed(
            "/repo/snapshots/rev",
            Some("/repo/blobs"),
            "/etc/passwd"
        ));
        assert!(!target_allowed(
            "/repo/snapshots/rev",
            None,
            "/repo/blobs/model_index"
        ));
    }

    /// A real HF cache directory under `tmp`: `<repo>/snapshots/<sha>/...`
    /// symlinked into `<repo>/blobs/`.
    ///
    /// Upstream: `pipeline_registry_test.zig:364  fn hfCache`.
    fn hf_cache(tmp: &TempDir, sha: &str) -> Option<String> {
        let repo = "models--Org--Repo";
        let snap = format!("{repo}/snapshots/{sha}");
        let blobs = format!("{repo}/blobs");
        fs::create_dir_all(tmp.path().join(&blobs)).unwrap();
        let moss = find("MOSSImagePipeline").unwrap();
        fs::write(tmp.path().join(&blobs).join("h1"), index_for(moss)).unwrap();
        fs::write(tmp.path().join(&blobs).join("h2"), "{}").unwrap();
        let root_real = fs::canonicalize(tmp.path()).unwrap();
        let snap_real = root_real.join(&snap);
        let model_real = root_real.join(&blobs).join("h1");
        let marker_real = root_real.join(&blobs).join("h2");
        fs::create_dir_all(&snap_real).unwrap();
        for c in moss.components {
            let component_dir = snap_real.join(c.name);
            fs::create_dir_all(&component_dir).unwrap();
            if !symlink_file(&marker_real, &component_dir.join(c.markers[0])) {
                return None;
            }
        }
        if !symlink_file(&model_real, &snap_real.join("model_index.json")) {
            return None;
        }
        Some(path_to_string(&snap_real))
    }

    /// Upstream: `pipeline_registry_test.zig:385  test "pipeline registry: a
    /// genuine HF snapshot whose files link into sibling blobs is admitted"`.
    #[test]
    fn a_genuine_hf_snapshot_whose_files_link_into_sibling_blobs_is_admitted() {
        let sha = "0123456789abcdef0123456789abcdef01234567";
        let tmp = TempDir::new("hf-snapshot");
        let Some(snap) = hf_cache(&tmp, sha) else {
            return; // Windows without the symlink privilege
        };
        let mut problem = String::new();
        let admitted = admit_dir(&snap, &mut problem)
            .unwrap_or_else(|e| panic!("refused: {e}: {problem}"))
            .unwrap_or_else(|| panic!("NotAdmitted"));
        assert_eq!("MOSSImagePipeline", admitted.class_name);
    }

    /// Upstream: `pipeline_registry_test.zig:402  test "pipeline registry: a
    /// model_index or component marker or folder escaping the snapshot and its
    /// blobs is refused"`.
    #[test]
    fn a_model_index_or_component_marker_or_folder_escaping_the_snapshot_and_its_blobs_is_refused()
    {
        let sha = "0123456789abcdef0123456789abcdef01234567";

        let outside = TempDir::new("snapshot-outside");
        fs::write(outside.path().join("secret.json"), "{}").unwrap();
        fs::create_dir_all(outside.path().join("tree")).unwrap();
        fs::write(outside.path().join("tree/config.json"), "{}").unwrap();
        let outside_real = fs::canonicalize(outside.path()).unwrap();
        let secret = outside_real.join("secret.json");
        let tree = outside_real.join("tree");

        let index_case = TempDir::new("snapshot-index");
        let Some(snap1) = hf_cache(&index_case, sha) else {
            return;
        };
        let snap_rel = format!("models--Org--Repo/snapshots/{sha}");
        let index_link = index_case
            .path()
            .join(&snap_rel)
            .join("model_index.json");
        fs::remove_file(&index_link).unwrap();
        if !symlink_file(&secret, &index_link) {
            return;
        }
        let mut problem = String::new();
        assert_eq!(
            admit_dir(&snap1, &mut problem),
            Err(Error::IndexOutsideRoot)
        );
        assert!(problem.contains("outside the checkpoint and its blobs"));

        let folder_case = TempDir::new("snapshot-folder");
        let Some(snap2) = hf_cache(&folder_case, sha) else {
            return;
        };
        let folder_link = folder_case.path().join(&snap_rel).join("transformer");
        fs::remove_dir_all(&folder_link).unwrap();
        if !symlink_file(&tree, &folder_link) {
            return;
        }
        problem.clear();
        assert_eq!(
            admit_dir(&snap2, &mut problem),
            Err(Error::ComponentOutsideRoot)
        );

        let file_folder = TempDir::new("snapshot-file-folder");
        let Some(snap3) = hf_cache(&file_folder, sha) else {
            return;
        };
        let vae_link = file_folder.path().join(&snap_rel).join("vae");
        fs::remove_dir_all(&vae_link).unwrap();
        let plain = file_folder.path().join(&snap_rel).join("plain.txt");
        fs::write(&plain, "x").unwrap();
        let plain_real = fs::canonicalize(&plain).unwrap();
        if !symlink_file(&plain_real, &vae_link) {
            return;
        }
        problem.clear();
        assert_eq!(
            admit_dir(&snap3, &mut problem),
            Err(Error::ComponentNotDirectory)
        );

        let marker_case = TempDir::new("snapshot-marker");
        let Some(snap4) = hf_cache(&marker_case, sha) else {
            return;
        };
        let marker_link = marker_case
            .path()
            .join(&snap_rel)
            .join("transformer/config.json");
        fs::remove_file(&marker_link).unwrap();
        if !symlink_file(&secret, &marker_link) {
            return;
        }
        problem.clear();
        assert_eq!(
            admit_dir(&snap4, &mut problem),
            Err(Error::ComponentFileOutsideRoot)
        );
    }

    /// Upstream: `pipeline_registry_test.zig:464  test "pipeline registry: a
    /// symlinked blobs directory outside the repo cannot widen containment"`.
    #[test]
    fn a_symlinked_blobs_directory_outside_the_repo_cannot_widen_containment() {
        let sha = "0123456789abcdef0123456789abcdef01234567";
        let outside = TempDir::new("blobs-outside");
        fs::create_dir_all(outside.path().join("blobs")).unwrap();
        let moss = find("MOSSImagePipeline").unwrap();
        fs::write(outside.path().join("blobs/h1"), index_for(moss)).unwrap();
        let outside_blobs = fs::canonicalize(outside.path().join("blobs")).unwrap();
        let h1 = outside_blobs.join("h1");
        let tmp = TempDir::new("blobs-linked");
        let snap_rel = format!("models--Org--Repo/snapshots/{sha}");
        fs::create_dir_all(tmp.path().join(&snap_rel)).unwrap();
        if !symlink_file(
            &outside_blobs,
            &tmp.path().join("models--Org--Repo/blobs"),
        ) {
            return; // Windows without the symlink privilege
        }
        if !symlink_file(&h1, &tmp.path().join(&snap_rel).join("model_index.json")) {
            return;
        }
        let snap = path_to_string(&fs::canonicalize(tmp.path().join(&snap_rel)).unwrap());
        let mut problem = String::new();
        assert_eq!(
            admit_dir(&snap, &mut problem),
            Err(Error::IndexOutsideRoot)
        );
        assert!(problem.contains("outside the checkpoint and its blobs"));
    }

    /// Upstream: `pipeline_registry_test.zig:491  test "pipeline registry:
    /// non-arena callers release every allocation"`.
    ///
    /// Adaptation: Rust's APIs own their returned strings with no allocator
    /// parameter, so a caller cannot observe a leak. This walk keeps
    /// upstream's sequence of calls, checks each owned result, and drops it as
    /// a caller would.
    #[test]
    fn non_arena_callers_release_every_allocation() {
        let tmp = TempDir::new("release");
        let moss = find("MOSSImagePipeline").unwrap();
        let dir = fixture(&tmp, moss);
        let text = index_for(moss);
        let paths = component_paths(moss);
        let refs = as_refs(&paths);
        let mut problem = String::new();

        let from_text = admit_text(text.as_bytes(), &mut problem).unwrap();
        assert_eq!(from_text.class_name, "MOSSImagePipeline");
        drop(from_text);
        assert!(problem.is_empty());
        let from_remote = admit_remote(text.as_bytes(), &refs, &mut problem).unwrap();
        assert_eq!(from_remote.class_name, "MOSSImagePipeline");
        drop(from_remote);
        let from_dir = admit_dir(&dir, &mut problem).unwrap().unwrap();
        assert_eq!(from_dir.class_name, "MOSSImagePipeline");
        drop(from_dir);

        assert_eq!(
            admit_text(b"{\"_class_name\":\"WanPipeline\"}", &mut problem),
            Err(Error::ComponentMissing)
        );
        assert!(!problem.is_empty());
        problem.clear();

        fs::write(
            tmp.path().join("model_index.json"),
            "{\"_class_name\":\"MadeUpPipeline\"}",
        )
        .unwrap();
        match detect(&dir) {
            Detection::Unknown(name) => {
                assert_eq!(name, "MadeUpPipeline");
                drop(name);
            }
            other => panic!("WrongDetection: {other:?}"),
        }
        fs::write(tmp.path().join("model_index.json"), "{").unwrap();
        match detect(&dir) {
            Detection::Broken(why) => {
                assert!(why.contains("not valid JSON"));
                drop(why);
            }
            other => panic!("WrongDetection: {other:?}"),
        }
        let unknown = unknown_class("MadeUpPipeline");
        assert!(unknown.contains("MadeUpPipeline"));
        drop(unknown);
        let not_served_msg = not_served(find("WanPipeline").unwrap());
        assert!(not_served_msg.contains("WanPipeline"));
        drop(not_served_msg);
        let flag = pipeline_flag_refusal(
            moss,
            &Flags {
                recall: true,
                ..Flags::empty()
            },
        )
        .unwrap();
        assert!(flag.contains("--recall"));
        drop(flag);
    }
}
