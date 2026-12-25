//! The drafters made for known targets, and the one serve pairs by itself:
//! found in local files only, never downloaded.
//!
//! Port of `zig/src/server/drafter.zig` (128 lines, 6 applicable tests).
//! `hub.resolve` is the local cache resolution the server can perform without
//! the CLI crate; explicit missing names report the same pull advice.

use serde_json::Value;
use std::path::{Path, PathBuf};

/// The canonical `model_type` (`qwen4_moe` reads `qwen4_exp`), else
/// `text_config.model_type`, non-empty.
///
/// Upstream: `drafter.zig:11  pub fn modelType`.
pub fn model_type(config: &Value) -> Option<String> {
    if let Some(t) = config.get("model_type") {
        if crate::pyrepr::truthy(t) {
            let s = t.as_str()?;
            return Some(
                tensorfold_core::checkpoint_config::canonical_model_type(s).to_string(),
            );
        }
    }
    let text = config.get("text_config")?;
    let t = text.get("model_type")?;
    let s = t.as_str()?;
    Some(tensorfold_core::checkpoint_config::canonical_model_type(s).to_string())
}

struct Known {
    model_type: &'static str,
    hidden: i64,
    layers: i64,
    repo: &'static str,
    target: &'static str,
}

const KNOWN_DRAFTERS: [Known; 1] = [Known {
    model_type: "qwen3_5",
    hidden: 5120,
    layers: 64,
    repo: "z-lab/Qwen3.8-27B-DFlash2",
    target: "TensorFold/Qwen3.8-27B-MLX-4bit",
}];

/// The repo ID of the drafter made for this checkpoint's family and shape
/// (Qwen3.8-27B's DFlash2), else None.
///
/// Upstream: `drafter.zig:28  pub fn knownDrafter`.
pub fn known_drafter(config: &Value) -> Option<&'static str> {
    let kind = model_type(config)?;
    for d in &KNOWN_DRAFTERS {
        if kind != d.model_type {
            continue;
        }
        for source in [Some(config), config.get("text_config")] {
            let Some(src) = source else { continue };
            let hidden = src.get("hidden_size").and_then(Value::as_i64);
            let layers = src.get("num_hidden_layers").and_then(Value::as_i64);
            if hidden == Some(d.hidden) && layers == Some(d.layers) {
                return Some(d.repo);
            }
        }
    }
    None
}

/// A DFlash2 drafter's folder (config.json has dflash_config) given as the
/// model: the line serve refuses it with.
///
/// Upstream: `drafter.zig:45  pub fn servedAsModel`.
pub fn served_as_model(model: &str, dir: &str) -> std::io::Result<Option<String>> {
    let Some(bytes) = optional_config(dir)? else {
        return Ok(None);
    };
    let Ok(parsed) = serde_json::from_slice::<Value>(&bytes) else {
        return Ok(None);
    };
    if !parsed.is_object() || parsed.get("dflash_config").is_none() {
        return Ok(None);
    }
    let at_root = Path::new(dir).join("tokenizer.json");
    let in_folder = Path::new(dir).join("tokenizer").join("tokenizer.json");
    let has = at_root.exists() || in_folder.exists();
    let missing = if has {
        String::new()
    } else {
        format!(
            " and holds no tokenizer ({} or {})",
            at_root.to_string_lossy(),
            in_folder.to_string_lossy()
        )
    };
    for d in &KNOWN_DRAFTERS {
        let cached = format!("models--{}", d.repo.replace('/', "--"));
        if model != d.repo && !dir.contains(&cached) {
            continue;
        }
        return Ok(Some(format!(
            "{model} is a DFlash2 drafter, not a model{missing}: tensorfold pull {target}, then tensorfold serve {target} --drafter {model}",
            target = d.target
        )));
    }
    Ok(Some(format!(
        "{model} is a DFlash2 drafter, not a model{missing}: serve the model it drafts for with --drafter {model}"
    )))
}

fn optional_config(dir: &str) -> std::io::Result<Option<Vec<u8>>> {
    match std::fs::read(Path::new(dir).join("config.json")) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

/// The drafter's directory and the name it was given; `automatic` when serve
/// took it from the table by itself.
///
/// Upstream: `drafter.zig:69  pub const Selection`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Selection {
    pub dir: Option<String>,
    pub name: Option<String>,
    pub automatic: bool,
}

/// Loop CUDA serves plain by default. The mtp keyword opens the target's own
/// head.
///
/// Upstream: `drafter.zig:93  pub fn loopSelection`.
pub fn loop_selection(
    model_type: &str,
    backend: &str,
    name: Option<&str>,
    target: &str,
) -> Option<Selection> {
    if model_type != "sensenova_loop" || backend != "cuda" {
        return None;
    }
    let explicit = match name {
        Some(n) => n,
        None => return Some(Selection::default()),
    };
    if explicit == "none" {
        return Some(Selection::default());
    }
    if explicit != "mtp" {
        return None;
    }
    Some(Selection {
        dir: Some(target.to_string()),
        name: Some(explicit.to_string()),
        automatic: false,
    })
}

fn env_value(env: &std::collections::HashMap<String, String>, key: &str) -> Option<String> {
    env.get(key).cloned()
}

fn parse_bool_env(value: Option<&str>) -> Result<bool, ()> {
    let Some(v) = value else { return Ok(true) };
    match v.trim() {
        "1" | "true" | "True" => Ok(true),
        "0" | "false" | "False" => Ok(false),
        _ => Err(()),
    }
}

fn bundled_inkling_drafter(
    env: &std::collections::HashMap<String, String>,
    target: &str,
) -> Result<Option<Selection>, ()> {
    let enabled = parse_bool_env(env_value(env, "TF_INK_AUTO_DRAFTER").as_deref())?;
    if !enabled {
        return Ok(None);
    }
    for sub in ["drafter", "dflash2"] {
        let dir = Path::new(target).join(sub);
        let Ok(bytes) = std::fs::read(dir.join("config.json")) else {
            continue;
        };
        let Ok(Value::Object(parsed)) = serde_json::from_slice::<Value>(&bytes) else {
            continue;
        };
        match parsed.get("dflash_config") {
            Some(Value::Object(_)) => {}
            _ => continue,
        }
        if !dir.join("model.safetensors").is_file() {
            continue;
        }
        return Ok(Some(Selection {
            dir: Some(dir.to_string_lossy().to_string()),
            name: Some(sub.to_string()),
            automatic: true,
        }));
    }
    Ok(None)
}

fn cache_dir(env: &std::collections::HashMap<String, String>) -> PathBuf {
    if let Some(v) = env.get("HF_HUB_CACHE") {
        return PathBuf::from(v);
    }
    if let Some(home) = env.get("HF_HOME") {
        return PathBuf::from(home).join("hub");
    }
    let home = env.get("HOME").cloned().unwrap_or_default();
    PathBuf::from(home).join(".cache/huggingface/hub")
}

fn is_repo_id_like(text: &str) -> bool {
    let Some(slash) = text.find('/') else {
        return false;
    };
    !(text.rfind('/') != Some(slash) || slash == 0 || slash + 1 == text.len())
}

/// Local cache resolution (upstream `hub.resolve`): an existing folder as
/// given, else a cached repo snapshot.
fn resolve_local(
    name: &str,
    env: &std::collections::HashMap<String, String>,
    problem: &mut String,
) -> Option<PathBuf> {
    let path = PathBuf::from(name);
    if path.is_dir() {
        return Some(path);
    }
    if is_repo_id_like(name) {
        if let Some(slash) = name.find('/') {
            let dir_name = format!(
                "models--{}--{}",
                &name[..slash],
                &name[slash + 1..]
            );
            let root = cache_dir(env).join(dir_name);
            if let Ok(text) = std::fs::read_to_string(root.join("refs/main")) {
                let rev = text.trim();
                if rev.len() == 40 && rev.chars().all(|c| c.is_ascii_hexdigit()) {
                    let snapshot = root.join("snapshots").join(rev);
                    if snapshot.is_dir() {
                        return Some(snapshot);
                    }
                }
            }
        }
    }
    *problem = format!("{name} is not in the local cache: run tensorfold pull {name} first");
    None
}

/// `--drafter` as given (None: no drafter), else a bundled sidecar or known
/// local drafter; None: `problem`.
///
/// Upstream: `drafter.zig:108  pub fn select`.
pub fn select(
    target: &str,
    explicit: Option<&str>,
    no_drafts: bool,
    backend: &str,
    env: &std::collections::HashMap<String, String>,
    problem: &mut String,
) -> Result<Option<Selection>, &'static str> {
    if let Some(name) = explicit {
        if name == "none" {
            return Ok(Some(Selection::default()));
        }
        let Some(dir) = resolve_local(name, env, problem) else {
            return Ok(None);
        };
        return Ok(Some(Selection {
            dir: Some(dir.to_string_lossy().to_string()),
            name: Some(name.to_string()),
            automatic: false,
        }));
    }
    if no_drafts || backend == "rocm" {
        return Ok(Some(Selection::default()));
    }
    let Ok(bytes) = std::fs::read(Path::new(target).join("config.json")) else {
        return Ok(Some(Selection::default()));
    };
    let Ok(parsed) = serde_json::from_slice::<Value>(&bytes) else {
        return Ok(Some(Selection::default()));
    };
    if backend == "metal" && model_type(&parsed).as_deref() == Some("inkling2_loop") {
        match bundled_inkling_drafter(env, target) {
            Ok(Some(bundled)) => return Ok(Some(bundled)),
            Ok(None) => {}
            Err(()) => return Err("InvalidEnvironment"),
        }
    }
    let Some(name) = known_drafter(&parsed) else {
        return Ok(Some(Selection::default()));
    };
    let mut uncached = String::new();
    let Some(dir) = resolve_local(name, env, &mut uncached) else {
        return Ok(Some(Selection::default()));
    };
    Ok(Some(Selection {
        dir: Some(dir.to_string_lossy().to_string()),
        name: Some(name.to_string()),
        automatic: true,
    }))
}

#[cfg(test)]
static LAST_LINE: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

fn log_line(text: &str) {
    #[cfg(test)]
    {
        *LAST_LINE.lock().unwrap() = Some(text.to_string());
    }
    crate::log::line(text);
}

/// `open`'s engine; a drafter serve chose by itself that does not open is
/// dropped, and the target opens alone.
///
/// Upstream: `drafter.zig:126  pub fn openOrPlain`.
pub fn open_or_plain<T, E, F>(
    mut open: F,
    args: &mut crate::cli_args::Args,
    automatic: bool,
    problem: &mut String,
) -> Result<Option<T>, E>
where
    F: FnMut(&crate::cli_args::Args, &mut String) -> Result<Option<T>, E>,
    E: std::fmt::Display,
{
    if !automatic {
        return open(args, problem);
    }
    match open(args, problem) {
        Ok(Some(opened)) => return Ok(Some(opened)),
        Ok(None) => {}
        Err(e) => {
            if problem.is_empty() {
                *problem = format!("{e}");
            }
        }
    }
    let why = problem.clone();
    let name = args.drafter_name.clone().unwrap_or_default();
    args.drafter = None;
    args.drafter_name = None;
    problem.clear();
    let Some(plain) = open(args, problem)? else {
        return Ok(None);
    };
    log_line(&format!(
        "drafter {name} did not open ({why}): serving without it"
    ));
    Ok(Some(plain))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    const TARGET_CONFIG: &str =
        "{\"model_type\":\"qwen3_5\",\"hidden_size\":5120,\"num_hidden_layers\":64}";
    const REPO: &str = "z-lab/Qwen3.8-27B-DFlash2";
    const REVISION: &str = "0123456789abcdef0123456789abcdef01234567";
    const CACHE_REPO: &str = "models--z-lab--Qwen3.8-27B-DFlash2";

    struct Tmp {
        root: std::path::PathBuf,
    }

    impl Tmp {
        fn new(tag: &str) -> Tmp {
            let root = std::env::temp_dir().join(format!(
                "tf-drafter-{tag}-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            let _ = std::fs::remove_dir_all(&root);
            std::fs::create_dir_all(&root).unwrap();
            Tmp { root }
        }

        fn write(&self, rel: &str, data: &str) {
            let path = self.root.join(rel);
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent).unwrap();
            }
            std::fs::write(path, data).unwrap();
        }

        fn dir(&self, rel: &str) -> std::path::PathBuf {
            let path = self.root.join(rel);
            std::fs::create_dir_all(&path).unwrap();
            path
        }
    }

    impl Drop for Tmp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.root);
        }
    }

    /// Upstream: `drafter_test.zig:13  test "serve drafter: mtp keyword selects only the Loop CUDA target"`.
    #[test]
    fn serve_drafter_mtp_keyword_selects_only_the_loop_cuda_target() {
        let selected = loop_selection("sensenova_loop", "cuda", Some("mtp"), "target").unwrap();
        assert_eq!(selected.dir.as_deref(), Some("target"));
        assert_eq!(selected.name.as_deref(), Some("mtp"));
        assert!(loop_selection("sensenova_loop", "metal", Some("mtp"), "target").is_none());
        assert!(loop_selection("qwen3_5", "cuda", Some("mtp"), "target").is_none());
        assert_eq!(
            loop_selection("sensenova_loop", "cuda", Some("none"), "target")
                .unwrap()
                .dir,
            None
        );
        assert_eq!(
            loop_selection("sensenova_loop", "cuda", None, "target")
                .unwrap()
                .dir,
            None
        );
        assert!(
            loop_selection("sensenova_loop", "cuda", Some("/explicit/head"), "target").is_none()
        );
    }

    /// Upstream: `drafter_test.zig:27  test "serve drafter: the shared table matches only its target family and complete shape"`.
    #[test]
    fn serve_drafter_the_shared_table_matches_only_its_target_family_and_complete_shape() {
        let cases = [
            (TARGET_CONFIG, true),
            (
                "{\"text_config\":{\"model_type\":\"qwen3_5\",\"hidden_size\":5120,\"num_hidden_layers\":64}}",
                true,
            ),
            (
                "{\"model_type\":\"qwen3_5\",\"text_config\":{\"hidden_size\":5120,\"num_hidden_layers\":64}}",
                true,
            ),
            (
                "{\"model_type\":\"qwen3_5\",\"hidden_size\":5120,\"num_hidden_layers\":63}",
                false,
            ),
            (
                "{\"model_type\":\"qwen3_5\",\"hidden_size\":4096,\"num_hidden_layers\":64}",
                false,
            ),
            (
                "{\"model_type\":\"other\",\"hidden_size\":5120,\"num_hidden_layers\":64}",
                false,
            ),
            ("{\"model_type\":\"qwen3_5\",\"hidden_size\":5120}", false),
            ("[]", false),
        ];
        for (body, found) in cases {
            let parsed: Value = serde_json::from_str(body).unwrap();
            let selected = known_drafter(&parsed);
            if found {
                assert_eq!(selected, Some(REPO), "for {body}");
            } else {
                assert_eq!(selected, None, "for {body}");
            }
        }
    }

    /// Upstream: `drafter_test.zig:57  test "serve drafter: local cache hits pair, misses and unreadable configs stay plain, and explicit choices win"`.
    #[test]
    fn serve_drafter_local_cache_hits_pair_misses_and_unreadable_configs_stay_plain_and_explicit_choices_win() {
        let tmp = Tmp::new("cache");
        tmp.write("target/config.json", TARGET_CONFIG);
        let target = tmp.dir("target");
        let mut env = HashMap::new();
        env.insert(
            "HF_HUB_CACHE".into(),
            tmp.root.join("cache").to_string_lossy().to_string(),
        );
        let mut problem = String::new();
        let absent = select(
            target.to_str().unwrap(),
            None,
            false,
            "cuda",
            &env,
            &mut problem,
        )
        .unwrap()
        .unwrap();
        assert!(!absent.automatic && absent.dir.is_none() && absent.name.is_none());
        assert_eq!(problem, "");
        tmp.write(&format!("cache/{CACHE_REPO}/refs/main"), &format!("{REVISION}\n"));
        tmp.dir(&format!("cache/{CACHE_REPO}/snapshots/{REVISION}"));
        for backend in ["cuda", "mlx"] {
            let found = select(
                target.to_str().unwrap(),
                None,
                false,
                backend,
                &env,
                &mut problem,
            )
            .unwrap()
            .unwrap();
            assert!(found.automatic);
            assert_eq!(found.name.as_deref(), Some(REPO));
            assert_eq!(
                found.dir.as_deref(),
                Some(
                    tmp.root
                        .join("cache")
                        .join(CACHE_REPO)
                        .join("snapshots")
                        .join(REVISION)
                        .to_str()
                        .unwrap()
                )
            );
        }
        tmp.dir("other/config.json");
        tmp.dir("plain");
        tmp.write(
            "plain/config.json",
            "{\"model_type\":\"qwen3_5\",\"hidden_size\":2048}",
        );
        for sub in ["plain", "other", "other/config.json"] {
            let none = select(
                tmp.root.join(sub).to_str().unwrap(),
                None,
                false,
                "cuda",
                &env,
                &mut problem,
            )
            .unwrap()
            .unwrap();
            assert!(none.dir.is_none() && !none.automatic, "for {sub}");
        }
        for no_drafts in [false, true] {
            let off = select(
                target.to_str().unwrap(),
                Some("none"),
                no_drafts,
                "cuda",
                &env,
                &mut problem,
            )
            .unwrap()
            .unwrap();
            assert!(off.dir.is_none() && off.name.is_none() && !off.automatic);
        }
        assert!(
            select(
                target.to_str().unwrap(),
                None,
                true,
                "cuda",
                &env,
                &mut problem
            )
            .unwrap()
            .unwrap()
            .dir
            .is_none()
        );
        assert!(
            select(
                target.to_str().unwrap(),
                None,
                false,
                "rocm",
                &env,
                &mut problem
            )
            .unwrap()
            .unwrap()
            .dir
            .is_none()
        );
        let override_dir = tmp.dir("override");
        let explicit = override_dir.to_str().unwrap();
        let chosen = select(
            target.to_str().unwrap(),
            Some(explicit),
            false,
            "cuda",
            &env,
            &mut problem,
        )
        .unwrap()
        .unwrap();
        assert!(!chosen.automatic);
        assert_eq!(chosen.dir.as_deref(), Some(explicit));
        assert_eq!(chosen.name.as_deref(), Some(explicit));
        assert_eq!(problem, "");
        problem.clear();
        assert!(select(
            target.to_str().unwrap(),
            Some("example/missing-drafter"),
            false,
            "cuda",
            &env,
            &mut problem
        )
        .unwrap()
        .is_none());
        assert!(problem.contains("run tensorfold pull example/missing-drafter first"));
        problem.clear();
        for reference in ["../../outside", "ffffffffffffffffffffffffffffffffffffffff"] {
            tmp.write(&format!("cache/{CACHE_REPO}/refs/main"), reference);
            let none = select(
                target.to_str().unwrap(),
                None,
                false,
                "cuda",
                &env,
                &mut problem,
            )
            .unwrap()
            .unwrap();
            assert!(none.dir.is_none());
            assert_eq!(problem, "");
        }
    }

    /// Upstream: `drafter_test.zig:128  test "serve drafter: inkling2_loop auto-loads bundled drafter/ or dflash2/ sidecars and respects overrides"`.
    #[test]
    fn serve_drafter_inkling2_loop_auto_loads_bundled_sidecars_and_respects_overrides() {
        let tmp = Tmp::new("ink");
        tmp.write("ink/config.json", "{\"model_type\":\"inkling2_loop\"}");
        let pack = tmp.dir("ink");
        let env = HashMap::new();
        let mut problem = String::new();
        assert!(select(
            pack.to_str().unwrap(),
            None,
            false,
            "metal",
            &env,
            &mut problem
        )
        .unwrap()
        .unwrap()
        .dir
        .is_none());
        tmp.write("ink/dflash2/config.json", "{\"dflash_config\":{}}");
        assert!(select(
            pack.to_str().unwrap(),
            None,
            false,
            "metal",
            &env,
            &mut problem
        )
        .unwrap()
        .unwrap()
        .dir
        .is_none());
        tmp.write("ink/dflash2/model.safetensors", "");
        let df2 = select(
            pack.to_str().unwrap(),
            None,
            false,
            "metal",
            &env,
            &mut problem,
        )
        .unwrap()
        .unwrap();
        assert!(df2.automatic);
        assert_eq!(df2.name.as_deref(), Some("dflash2"));
        assert_eq!(
            df2.dir.as_deref(),
            Some(pack.join("dflash2").to_str().unwrap())
        );
        tmp.write("ink/drafter/config.json", "{\"dflash_config\":{}}");
        tmp.write("ink/drafter/model.safetensors", "");
        let dr = select(
            pack.to_str().unwrap(),
            None,
            false,
            "metal",
            &env,
            &mut problem,
        )
        .unwrap()
        .unwrap();
        assert!(dr.automatic);
        assert_eq!(dr.name.as_deref(), Some("drafter"));
        assert_eq!(
            dr.dir.as_deref(),
            Some(pack.join("drafter").to_str().unwrap())
        );
        assert!(select(
            pack.to_str().unwrap(),
            Some("none"),
            false,
            "metal",
            &env,
            &mut problem
        )
        .unwrap()
        .unwrap()
        .dir
        .is_none());
        assert!(select(
            pack.to_str().unwrap(),
            None,
            true,
            "metal",
            &env,
            &mut problem
        )
        .unwrap()
        .unwrap()
        .dir
        .is_none());
        assert!(select(
            pack.to_str().unwrap(),
            None,
            false,
            "cuda",
            &env,
            &mut problem
        )
        .unwrap()
        .unwrap()
        .dir
        .is_none());
        let mut disabled = env.clone();
        disabled.insert("TF_INK_AUTO_DRAFTER".into(), "0".into());
        assert!(select(
            pack.to_str().unwrap(),
            None,
            false,
            "metal",
            &disabled,
            &mut problem
        )
        .unwrap()
        .unwrap()
        .dir
        .is_none());
        let mut bad = env.clone();
        bad.insert("TF_INK_AUTO_DRAFTER".into(), "2".into());
        assert_eq!(
            select(
                pack.to_str().unwrap(),
                None,
                false,
                "metal",
                &bad,
                &mut problem
            ),
            Err("InvalidEnvironment")
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn folder(tmp: &Tmp, sub: &str, config: &str, layout: &str) -> String {
        tmp.dir(sub);
        tmp.write(&format!("{sub}/config.json"), config);
        match layout {
            "root" => tmp.write(&format!("{sub}/tokenizer.json"), "{}"),
            "folder" => tmp.write(&format!("{sub}/tokenizer/tokenizer.json"), "{}"),
            _ => {}
        }
        tmp.root.join(sub).to_string_lossy().to_string()
    }

    /// Upstream: `drafter_test.zig:194  test "serve drafter: a DFlash2 drafter given as the model is refused in one line, naming a missing tokenizer"`.
    #[test]
    fn serve_drafter_a_dflash2_drafter_given_as_the_model_is_refused_in_one_line_naming_a_missing_tokenizer() {
        let tmp = Tmp::new("served");
        let config = "{\"model_type\":\"qwen3\",\"dflash_config\":{\"block_size\":16}}";
        let advice = "tensorfold pull TensorFold/Qwen3.8-27B-MLX-4bit, then tensorfold serve TensorFold/Qwen3.8-27B-MLX-4bit --drafter ";
        for (i, layout) in ["none", "root", "folder"].iter().enumerate() {
            let sub = format!("cache/{CACHE_REPO}/snapshots/{i}");
            let dir = folder(&tmp, &sub, config, layout);
            let missing = format!("{dir}/tokenizer/tokenizer.json");
            for model in [REPO, dir.as_str()] {
                let line = served_as_model(model, &dir).unwrap().unwrap();
                assert!(!line.contains('\n'));
                assert!(line.contains(&format!("{advice}{model}")), "{line}");
                assert_eq!(
                    line.contains(&missing),
                    *layout == "none",
                    "layout {layout}: {line}"
                );
            }
        }
        let other = folder(&tmp, "elsewhere/my-drafter", config, "none");
        let line = served_as_model(&other, &other).unwrap().unwrap();
        assert!(!line.contains("tensorfold pull"));
        assert!(line.ends_with(&format!("serve the model it drafts for with --drafter {other}")));
    }

    /// Upstream: `drafter_test.zig:218  test "serve drafter: a target folder in every tokenizer layout, or one without config.json, serves as before"`.
    #[test]
    fn serve_drafter_a_target_folder_in_every_tokenizer_layout_or_one_without_config_serves_as_before() {
        let tmp = Tmp::new("target");
        for (i, layout) in ["none", "root", "folder"].iter().enumerate() {
            let dir = folder(&tmp, &format!("target{i}"), TARGET_CONFIG, layout);
            assert_eq!(served_as_model(&dir, &dir).unwrap(), None);
        }
        tmp.dir("bare");
        assert_eq!(
            served_as_model("bare", &tmp.root.join("bare").to_string_lossy()).unwrap(),
            None
        );
    }

    struct FakeOpen {
        mode: &'static str,
        calls: u32,
    }

    const FAKE_ERROR: &str = "DrafterFailed";

    impl FakeOpen {
        fn open(
            &mut self,
            args: &crate::cli_args::Args,
            problem: &mut String,
        ) -> Result<Option<u8>, &'static str> {
            self.calls += 1;
            if args.drafter.is_none() {
                return Ok(Some(7));
            }
            match self.mode {
                "opens" => Ok(Some(9)),
                "refuses" => {
                    *problem = "it does not fit".into();
                    Ok(None)
                }
                _ => Err(FAKE_ERROR),
            }
        }
    }

    /// Upstream: `drafter_test.zig:155  test "serve drafter: a paired drafter that does not open leaves the target serving alone with one line"`.
    #[test]
    fn serve_drafter_a_paired_drafter_that_does_not_open_leaves_the_target_serving_alone_with_one_line() {
        type Case = (&'static str, bool, Option<u8>, u32, Option<&'static str>);
        let cases: [Case; 4] = [
            ("opens", true, Some(9), 1, None),
            (
                "refuses",
                true,
                Some(7),
                2,
                Some(
                    "[tensorfold] drafter example/d did not open (it does not fit): serving without it\n",
                ),
            ),
            (
                "fails",
                true,
                Some(7),
                2,
                Some(
                    "[tensorfold] drafter example/d did not open (DrafterFailed): serving without it\n",
                ),
            ),
            ("refuses", false, None, 1, None),
        ];
        for (mode, automatic, want, calls, line) in cases {
            *LAST_LINE.lock().unwrap() = None;
            let mut args = crate::cli_args::Args {
                drafter: Some("/cache/d".into()),
                drafter_name: Some("example/d".into()),
                ..Default::default()
            };
            let mut problem = String::new();
            let mut fake = FakeOpen { mode, calls: 0 };
            let got = open_or_plain(
                |a, p| fake.open(a, p),
                &mut args,
                automatic,
                &mut problem,
            );
            assert_eq!(got, Ok(want), "mode {mode}");
            assert_eq!(fake.calls, calls);
            let logged = LAST_LINE.lock().unwrap().clone();
            match line {
                Some(want_line) => {
                    let got_line = format!("[tensorfold] {}\n", logged.expect("logged"));
                    assert_eq!(got_line, want_line);
                }
                None => assert!(logged.is_none()),
            }
            assert_eq!(
                calls == 2,
                args.drafter.is_none() && args.drafter_name.is_none()
            );
            assert_eq!(problem, if want.is_none() { "it does not fit" } else { "" });
        }
        let mut named = crate::cli_args::Args {
            drafter: Some("d".into()),
            ..Default::default()
        };
        let mut problem = String::new();
        let mut fake = FakeOpen {
            mode: "fails",
            calls: 0,
        };
        assert_eq!(
            open_or_plain(
                |a, p| fake.open(a, p),
                &mut named,
                false,
                &mut problem
            ),
            Err(FAKE_ERROR)
        );
        assert_eq!(named.drafter.as_deref(), Some("d"));
    }
}
