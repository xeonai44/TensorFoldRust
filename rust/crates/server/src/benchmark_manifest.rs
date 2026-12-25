//! A server-attested benchmark manifest: an attached run stays unranked
//! unless every field passes the receipt checks.
//!
//! Port of `zig/src/server/benchmark_manifest.zig` (300 lines).

use crate::benchmark_check;
use crate::benchmark_form_factor::FormFactor;
use crate::benchmark_host;
use crate::benchmark_model;
use crate::benchmark_receipt::{self, Gpu, Hardware, Runtime};
use crate::benchmark_stream::{self, Fetch, FetchFailed};
use crate::json_parse;
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use std::path::Path;

/// Upstream: `benchmark_manifest.zig:13  pub const Facts`.
#[derive(Clone, Debug, PartialEq)]
pub struct Facts {
    pub runtime: Runtime,
    pub hardware: Hardware,
    pub revision: Option<String>,
    pub config_sha256: Option<String>,
    pub tokenizer_sha256: Option<String>,
    pub family: Option<String>,
    pub quantization: Option<String>,
    pub rank_count: Option<u8>,
    pub group: Option<Value>,
}

fn hex_text(s: &str, lengths: &[usize]) -> bool {
    lengths.contains(&s.len())
        && s.bytes()
            .all(|ch| ch.is_ascii_digit() || (b'a'..=b'f').contains(&ch))
}

fn opt_hex(v: &Value, key: &str, lengths: &[usize]) -> Option<String> {
    let f = v.get(key)?;
    if f.is_null() {
        return None;
    }
    let s = f.as_str()?;
    if !hex_text(s, lengths) {
        return None;
    }
    Some(s.to_string())
}

/// Parse a manifest body. Null means the client must keep the attached run unranked.
///
/// Upstream: `benchmark_manifest.zig:43  pub fn parse`.
pub fn parse(bytes: &[u8], backend: &str) -> Option<Facts> {
    let Ok(root) = json_parse::parse(bytes) else {
        return None;
    };
    if !root.is_object() {
        return None;
    }
    let schema = root.get("schema_version")?;
    if schema.as_i64() != Some(1) {
        return None;
    }
    let runtime_v = root.get("runtime")?;
    if !runtime_v.is_object() {
        return None;
    }
    let version = crate::json::str_field(runtime_v, "tensorfold_version")?.to_string();
    let got_backend = crate::json::str_field(runtime_v, "backend")?.to_string();
    let python = crate::json::str_field(runtime_v, "python_version")?.to_string();
    let platform = crate::json::str_field(runtime_v, "platform")?.to_string();
    if !benchmark_check::version(&version) || !benchmark_check::version(&python) {
        return None;
    }
    if got_backend != backend {
        return None;
    }
    if platform != "linux" && platform != "macos" {
        return None;
    }
    let driver = match runtime_v.get("driver") {
        Some(d) if d.is_null() => None,
        Some(d) => {
            let s = d.as_str()?;
            if !benchmark_check::version(s) {
                return None;
            }
            Some(s.to_string())
        }
        None => None,
    };
    let mut rank_count: Option<u8> = None;
    if let Some(r) = root.get("rank_count") {
        if !r.is_null() {
            let n = r.as_i64()?;
            let max = if root.get("group").is_some() { 8 } else { 2 };
            if !(1..=max).contains(&n) {
                return None;
            }
            rank_count = Some(n as u8);
        }
    }
    let mut topology: Option<Value> = None;
    if let Some(g) = root.get("group") {
        if g.is_null() {
            rank_count = None;
        } else {
            let mut why = String::new();
            if !benchmark_check::group(g, rank_count, &mut why) {
                return None;
            }
            topology = Some(g.clone());
        }
    }
    let model_v = root.get("model")?;
    if !model_v.is_object() {
        return None;
    }
    let revision = opt_hex(model_v, "revision", &[40, 64]);
    if let Some(r) = model_v.get("revision") {
        if !r.is_null() && revision.is_none() {
            return None;
        }
    }
    let config_sha = opt_hex(model_v, "config_sha256", &[64]);
    if let Some(r) = model_v.get("config_sha256") {
        if !r.is_null() && config_sha.is_none() {
            return None;
        }
    }
    let tok_sha = opt_hex(model_v, "tokenizer_sha256", &[64]);
    if let Some(r) = model_v.get("tokenizer_sha256") {
        if !r.is_null() && tok_sha.is_none() {
            return None;
        }
    }
    let family = match model_v.get("family") {
        Some(f) if f.is_null() => None,
        Some(f) => {
            let s = f.as_str()?;
            if !benchmark_check::name(s) {
                return None;
            }
            Some(s.to_string())
        }
        None => None,
    };
    let quant = match model_v.get("quantization") {
        Some(f) if f.is_null() => None,
        Some(f) => {
            let s = f.as_str()?;
            if !benchmark_check::name(s) {
                return None;
            }
            Some(s.to_string())
        }
        None => None,
    };
    let hardware = hardware_of(root.get("hardware")?)?;
    if hardware.source == "unavailable" {
        return None;
    }
    Some(Facts {
        runtime: Runtime {
            tensorfold_version: version,
            backend: got_backend,
            python_version: python,
            platform,
            driver,
        },
        hardware,
        revision,
        config_sha256: config_sha,
        tokenizer_sha256: tok_sha,
        family,
        quantization: quant,
        rank_count: if topology.is_some() { rank_count } else { None },
        group: topology,
    })
}

fn hardware_of(v: &Value) -> Option<Hardware> {
    if !v.is_object() {
        return None;
    }
    let source = crate::json::str_field(v, "source")?;
    if source != "detected" && source != "partial" {
        return None;
    }
    let memory_type = crate::json::str_field(v, "memory_type")?;
    let form_factor = match v.get("form_factor") {
        Some(f) if f.is_null() => None,
        Some(f) => {
            let label = f.as_str()?;
            Some(FormFactor::from_label(label)?)
        }
        None => None,
    };
    if memory_type != "unified" && memory_type != "dedicated" && memory_type != "unknown" {
        return None;
    }
    let cpu = match v.get("cpu_model") {
        Some(c) if c.is_null() => None,
        Some(c) => {
            let s = c.as_str()?;
            if !benchmark_check::name(s) {
                return None;
            }
            Some(s.to_string())
        }
        None => None,
    };
    let memory = match v.get("system_memory_bytes") {
        Some(m) if m.is_null() => None,
        Some(m) => {
            let n = m.as_i64()?;
            if n < 0 {
                return None;
            }
            Some(n as u64)
        }
        None => None,
    };
    let gpus_v = v.get("gpus")?;
    let gpus_arr = gpus_v.as_array()?;
    if gpus_arr.len() > 256 {
        return None;
    }
    let mut gpus: Vec<Gpu> = Vec::new();
    for g in gpus_arr {
        if !g.is_object() {
            return None;
        }
        let name = crate::json::str_field(g, "name")?.to_string();
        if !benchmark_check::name(&name) {
            return None;
        }
        let mem = match g.get("memory_bytes") {
            Some(m) if m.is_null() => None,
            Some(m) => {
                let n = m.as_i64()?;
                if n < 0 {
                    return None;
                }
                Some(n as u64)
            }
            None => None,
        };
        let cores = match g.get("cores") {
            Some(c) if c.is_null() => None,
            Some(c) => {
                let n = c.as_i64()?;
                if !(0..=100000).contains(&n) {
                    return None;
                }
                Some(n as u64)
            }
            None => None,
        };
        gpus.push(Gpu {
            name,
            memory_bytes: mem,
            cores,
        });
    }
    let count = v.get("gpu_count")?;
    if !count.is_null() {
        let n = count.as_i64()?;
        if n != gpus.len() as i64 {
            return None;
        }
    }
    Some(Hardware {
        cpu_model: cpu,
        form_factor,
        system_memory_bytes: memory,
        memory_type: memory_type.to_string(),
        gpus,
        source: source.to_string(),
    })
}

fn file_sha(path: &Path) -> Option<String> {
    let meta = std::fs::metadata(path).ok()?;
    if meta.len() > 16 << 20 {
        return None;
    }
    let bytes = std::fs::read(path).ok()?;
    if bytes.len() > 16 << 20 {
        return None;
    }
    Some(benchmark_receipt::sha256_hex(&bytes))
}

fn revision_from_env(env: &BTreeMap<String, String>) -> Option<String> {
    let raw = env.get("TF_CHECKPOINT_REVISION")?;
    if !hex_text(raw, &[40, 64]) {
        return None;
    }
    Some(raw.clone())
}

/// The attested revision: the snapshot directory's name, else TF_CHECKPOINT_REVISION; a mismatch gives none.
///
/// Upstream: `benchmark_manifest.zig:201  pub fn attestedRevision`.
pub fn attested_revision(env: &BTreeMap<String, String>, model_dir: &str) -> Option<String> {
    let told = revision_from_env(env);
    let loaded = if !model_dir.is_empty() {
        benchmark_model::snapshot_revision(model_dir)
    } else {
        None
    };
    let Some(loaded) = loaded else {
        return told;
    };
    if let Some(t) = told {
        if t != loaded {
            return None;
        }
    }
    Some(loaded)
}

/// The receipt's name for an engine backend, as the board names them: HIP is ``rocm``, Metal is ``mlx``.
///
/// Upstream: `benchmark_manifest.zig:209  pub fn receiptBackend`.
pub fn receipt_backend(engine: &str) -> &str {
    if engine == "hip" {
        return "rocm";
    }
    if engine == "metal" {
        return "mlx";
    }
    engine
}

/// The document a running server can attest, under the receipt's backend name. Hardware is this process's own probe.
///
/// Upstream: `benchmark_manifest.zig:216  pub fn serveDocument`.
pub fn serve_document(
    env: &BTreeMap<String, String>,
    version: &str,
    engine: &str,
    model_dir: &str,
    loaded: &tensorfold_core::benchmark_info::Snapshot,
) -> Value {
    let backend = receipt_backend(engine);
    let probe = benchmark_host::detect(env, backend);
    let mut top = Map::new();
    top.insert("schema_version".into(), Value::from(1u8));
    let rank_count = loaded
        .ranks
        .filter(|n| (1..=8).contains(n));
    top.insert(
        "rank_count".into(),
        rank_count.map(Value::from).unwrap_or(Value::Null),
    );
    let mut runtime = Map::new();
    runtime.insert(
        "tensorfold_version".into(),
        Value::String(if version.is_empty() { "unknown" } else { version }.into()),
    );
    runtime.insert("backend".into(), Value::String(backend.into()));
    runtime.insert("python_version".into(), Value::String("none".into()));
    runtime.insert(
        "platform".into(),
        Value::String(if cfg!(target_os = "macos") { "macos" } else { "linux" }.into()),
    );
    if let Some(d) = &probe.driver {
        runtime.insert("driver".into(), Value::String(d.clone()));
    }
    top.insert("runtime".into(), Value::Object(runtime));
    let mut model = Map::new();
    if let Some(rev) = attested_revision(env, model_dir) {
        model.insert("revision".into(), Value::String(rev));
    }
    if !model_dir.is_empty() {
        let dir = Path::new(model_dir);
        if let Some(h) = file_sha(&dir.join("config.json")) {
            model.insert("config_sha256".into(), Value::String(h));
        }
        if let Some(h) = benchmark_model::tokenizer_hash(dir) {
            model.insert("tokenizer_sha256".into(), Value::String(h));
        }
    }
    top.insert("model".into(), Value::Object(model));
    let hw = benchmark_receipt::hardware_value(&probe.hardware);
    top.insert("hardware".into(), hw.clone());
    let mut topology = Value::Null;
    if let Some(bytes) = &loaded.group {
        if let Ok(parsed) = json_parse::parse(bytes.as_bytes()) {
            topology = parsed;
        }
    } else if loaded.ranks == Some(1) && !probe.hardware.gpus.is_empty() {
        topology = single(&hw);
    }
    let mut why = String::new();
    let count: Option<u8> = loaded
        .ranks
        .and_then(|n| if (1..=8).contains(&n) { Some(n as u8) } else { None });
    if !topology.is_null() && !benchmark_check::group(&topology, count, &mut why) {
        topology = Value::Null;
    }
    if !topology.is_null() {
        if let Some(node_hw) = topology
            .get("nodes")
            .and_then(Value::as_array)
            .and_then(|n| n.first())
            .and_then(|n| n.get("hardware"))
        {
            top.insert("hardware".into(), node_hw.clone());
        }
    }
    top.insert("group".into(), topology);
    Value::Object(top)
}

fn single(hardware: &Value) -> Value {
    let mut node = Map::new();
    node.insert("id".into(), Value::from(0u8));
    node.insert("ranks".into(), Value::Array(vec![Value::from(0u8)]));
    node.insert("hardware".into(), hardware.clone());
    let mut g = Map::new();
    g.insert("schema_version".into(), Value::from(1u8));
    g.insert("source".into(), Value::String("loaded-group".into()));
    g.insert("rank_count".into(), Value::from(1u8));
    g.insert("category".into(), Value::String("single-node".into()));
    g.insert("nodes".into(), Value::Array(vec![Value::Object(node)]));
    Value::Object(g)
}

/// Read the server's manifest. Null keeps the attached run unranked.
///
/// Upstream: `benchmark_manifest.zig:293  pub fn fetch`.
pub fn fetch(base: &str, backend: &str) -> Option<Facts> {
    let url = format!("{base}/v1/benchmark/manifest");
    let got = benchmark_stream::fetch(&Fetch::get(&url, 64 << 10, 5.0));
    if got.failed != FetchFailed::None || got.status != 200 || got.body.is_empty() {
        return None;
    }
    parse(&got.body, backend)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::benchmark_receipt::test_support::tmp_dir;

    fn snapshot() -> tensorfold_core::benchmark_info::Snapshot {
        tensorfold_core::benchmark_info::Snapshot {
            ranks: Some(1),
            group: None,
        }
    }

    /// Upstream: `benchmark_manifest.zig:271  test "a legacy manifest keeps
    /// metadata but cannot attest its two-rank hint"`.
    #[test]
    fn a_legacy_manifest_keeps_metadata_but_cannot_attest_its_two_rank_hint() {
        let body = "{\"schema_version\":1,\"rank_count\":2,\"runtime\":{\"tensorfold_version\":\"1.0.12\",\"backend\":\"cuda\",\"python_version\":\"none\",\"platform\":\"linux\"},\"model\":{\"revision\":\"82d93699acd3be9e4617c53360fe5b3f5dbeb1b3\"},\"hardware\":{\"cpu_model\":\"ARM Cortex\",\"system_memory_bytes\":130000000000,\"memory_type\":\"unified\",\"gpus\":[{\"name\":\"NVIDIA GB10\",\"memory_bytes\":null,\"cores\":null}],\"gpu_count\":1,\"source\":\"partial\"}}";
        let facts = parse(body.as_bytes(), "cuda").expect("parse");
        assert_eq!(facts.rank_count, None);
        assert_eq!(facts.hardware.source, "partial");
        assert!(facts.revision.is_some());
    }

    /// Upstream: `benchmark_manifest.zig:283  test "a manifest for the wrong backend is rejected"`.
    #[test]
    fn a_manifest_for_the_wrong_backend_is_rejected() {
        let body = "{\"schema_version\":1,\"runtime\":{\"tensorfold_version\":\"1.0.12\",\"backend\":\"mlx\",\"python_version\":\"none\",\"platform\":\"macos\"},\"model\":{},\"hardware\":{\"memory_type\":\"unknown\",\"gpus\":[],\"gpu_count\":null,\"source\":\"partial\"}}";
        assert!(parse(body.as_bytes(), "cuda").is_none());
    }

    /// Upstream: `benchmark_facts_test.zig:67  test "a server's manifest
    /// names the checkpoint a managed run records: the snapshot's revision
    /// and the same hashes"`.
    #[test]
    fn a_servers_manifest_names_the_checkpoint_a_managed_run_records() {
        let root = tmp_dir("manifest");
        let rev = "0123456789abcdef0123456789abcdef01234567";
        let dir = root.join("models--example--model").join("snapshots").join(rev);
        std::fs::create_dir_all(&dir).unwrap();
        let config = "{\"model_type\": \"qwen3_5\", \"quantization\": {\"bits\": 4, \"group_size\": 64}}";
        std::fs::write(dir.join("config.json"), config).unwrap();
        std::fs::write(dir.join("tokenizer.json"), "{\"version\":\"1.0\"}").unwrap();
        let families = [tensorfold_engine::open::Family::new("qwen3_5", &[])];
        let managed =
            benchmark_model::describe("example/model", &dir, false, &families, None).unwrap();
        let env = BTreeMap::new();
        let doc = serve_document(
            &env,
            "9.8.7",
            "rocm",
            &dir.to_string_lossy(),
            &snapshot(),
        );
        let text = crate::json::stringify(&doc, &crate::json_write::Options::default());
        let attached = parse(text.as_bytes(), "rocm").expect("manifest");
        assert_eq!(
            managed.revision.as_deref(),
            attached.revision.as_deref()
        );
        assert_eq!(
            managed.config_sha256.as_deref(),
            attached.config_sha256.as_deref()
        );
        assert_eq!(
            managed.tokenizer_sha256.as_deref(),
            attached.tokenizer_sha256.as_deref()
        );
        let probe = benchmark_host::detect(&env, "rocm");
        assert_eq!(probe.hardware.gpus.len(), attached.hardware.gpus.len());
        for (want, got) in probe.hardware.gpus.iter().zip(&attached.hardware.gpus) {
            assert_eq!(want.name, got.name);
            assert_eq!(want.memory_bytes, got.memory_bytes);
            assert_eq!(want.cores, got.cores);
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Upstream: `benchmark_facts_test.zig:92  test "a HIP or Metal server's
    /// manifest names the receipt's backend, so an attached rocm or mlx run
    /// reads it"`.
    #[test]
    fn a_hip_or_metal_servers_manifest_names_the_receipts_backend() {
        let env = BTreeMap::new();
        for (engine, want) in [("hip", "rocm"), ("metal", "mlx"), ("cuda", "cuda")] {
            assert_eq!(receipt_backend(engine), want);
            let doc = serve_document(&env, "9.8.7", engine, "", &snapshot());
            assert_eq!(
                doc.get("runtime").and_then(|r| r.get("backend")).and_then(Value::as_str),
                Some(want)
            );
            let text = crate::json::stringify(&doc, &crate::json_write::Options::default());
            let facts = parse(text.as_bytes(), want).expect("manifest");
            assert_eq!(facts.runtime.backend, want);
            let probe = benchmark_host::detect(&env, want);
            assert_eq!(probe.hardware.gpus.len(), facts.hardware.gpus.len());
        }
        assert_eq!(receipt_backend(""), "");
    }

    /// Upstream: `benchmark_facts_test.zig:110  test "the attested revision:
    /// the loaded snapshot's; the environment's only where the directory
    /// names none; never a disagreeing one"`.
    #[test]
    fn the_attested_revision_is_the_loaded_snapshots_or_the_environments_never_a_disagreeing_one() {
        let rev = "0123456789abcdef0123456789abcdef01234567";
        let other = "fedcba9876543210fedcba9876543210fedcba98";
        let snapshot_dir = format!("/cache/models--example--model/snapshots/{rev}");
        let mut env = BTreeMap::new();
        assert_eq!(attested_revision(&env, &snapshot_dir).as_deref(), Some(rev));
        assert!(attested_revision(&env, "/models/private-checkpoint").is_none());
        assert!(attested_revision(&env, "").is_none());
        assert!(attested_revision(&env, "/cache/snapshots/main").is_none());
        env.insert("TF_CHECKPOINT_REVISION".into(), rev.into());
        assert_eq!(attested_revision(&env, &snapshot_dir).as_deref(), Some(rev));
        env.insert("TF_CHECKPOINT_REVISION".into(), other.into());
        assert!(attested_revision(&env, &snapshot_dir).is_none());
        assert_eq!(
            attested_revision(&env, "/models/private-checkpoint").as_deref(),
            Some(other)
        );
        assert_eq!(attested_revision(&env, "").as_deref(), Some(other));
        assert_eq!(
            benchmark_model::snapshot_revision(&snapshot_dir).as_deref(),
            Some(rev)
        );
        for no in [
            format!("/cache/snapshots/{}", "0123456789ABCDEF0123456789abcdef01234567"),
            "/cache/snapshots/0123".into(),
            format!("/cache/other/{rev}"),
            rev.to_string(),
        ] {
            assert!(benchmark_model::snapshot_revision(&no).is_none(), "{no}");
        }
    }

    /// Upstream: `benchmark_facts_test.zig:131  test "a manifest's GPU cores
    /// reach the attached receipt; cores past the board's range refuse the manifest"`.
    #[test]
    fn a_manifests_gpu_cores_reach_the_attached_receipt_and_cores_past_the_boards_range_refuse_the_manifest() {
        let body = "{\"schema_version\":1,\"runtime\":{\"tensorfold_version\":\"1.1.1\",\"backend\":\"rocm\",\"python_version\":\"none\",\"platform\":\"linux\"},\"model\":{},\"hardware\":{\"cpu_model\":\"AMD RYZEN AI MAX+ 395 with Radeon 8060S\",\"system_memory_bytes\":134217728000,\"memory_type\":\"unified\",\"gpus\":[{\"name\":\"AMD Radeon 8060S Graphics\",\"memory_bytes\":128849018880,\"cores\":40}],\"gpu_count\":1,\"source\":\"detected\"}}";
        let facts = parse(body.as_bytes(), "rocm").expect("manifest");
        assert_eq!(facts.hardware.gpus[0].cores, Some(40));
        let too_many = body.replace("\"cores\":40", "\"cores\":100001");
        assert!(parse(too_many.as_bytes(), "rocm").is_none());
    }
}
