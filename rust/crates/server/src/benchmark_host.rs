//! The hardware allowlist per OS; on ROCm the GPUs come from rocminfo's
//! agents and no driver version.
//!
//! Port of `zig/src/server/benchmark_host.zig` (385 lines).

use crate::benchmark_form_factor::from_product;
use crate::benchmark_receipt::{Gpu, Hardware};
use crate::json_parse;
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::Path;

/// Upstream: `benchmark_host.zig:10  pub const unavailable`.
pub fn unavailable() -> Hardware {
    Hardware::default()
}

/// What the probes found: the hardware block, and on Linux the single driver version nvidia-smi reports.
///
/// Upstream: `benchmark_host.zig:13  pub const Probe`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Probe {
    pub hardware: Hardware,
    pub driver: Option<String>,
}

/// The host's allowlisted facts for a backend; no hostname, serial, UUID or model identifier is recorded.
///
/// Upstream: `benchmark_host.zig:16  pub fn detect`.
pub fn detect(env: &BTreeMap<String, String>, backend: &str) -> Probe {
    if cfg!(target_os = "macos") {
        let cpu = model_name(&sysctl_string("machdep.cpu.brand_string").unwrap_or_default());
        let memory = sysctl_u64("hw.memsize");
        let out = run(&["/usr/sbin/system_profiler", "SPDisplaysDataType", "-json"]);
        return mac(
            cpu.as_deref(),
            memory,
            out.as_deref().unwrap_or(""),
            sysctl_string("hw.product").as_deref(),
        );
    }
    let cpu = cpuinfo(&read_proc("/proc/cpuinfo").unwrap_or_default());
    let memory = meminfo(&read_proc("/proc/meminfo").unwrap_or_default());
    let out = gpu_query(backend)
        .and_then(run)
        .unwrap_or_default();
    if backend == "rocm" {
        let visible = rocm_visible(env);
        return rocm(cpu.as_deref(), memory, &out, visible.as_deref());
    }
    linux(
        cpu.as_deref(),
        memory,
        &out,
        env.get("CUDA_VISIBLE_DEVICES").map(String::as_str),
    )
}

/// macOS probe results retain only an allowlisted family, never the raw product identifier.
///
/// Upstream: `benchmark_host.zig:31  pub fn mac`.
pub fn mac(cpu: Option<&str>, memory: Option<u64>, displays: &str, product: Option<&str>) -> Probe {
    let gpus = mac_gpus(displays, memory);
    let mut hardware = summarize(cpu, memory, &gpus, true);
    hardware.form_factor = from_product(product.unwrap_or(""));
    Probe {
        hardware,
        driver: None,
    }
}

/// The GPU query behind a backend's facts: nvidia-smi for cuda, rocminfo for rocm; none otherwise.
///
/// Upstream: `benchmark_host.zig:38  pub fn gpuQuery`.
pub fn gpu_query(backend: &str) -> Option<&'static [&'static str]> {
    if backend == "rocm" {
        return Some(&["rocminfo"]);
    }
    if backend != "cuda" {
        return None;
    }
    Some(&[
        "nvidia-smi",
        "--query-gpu=name,memory.total,driver_version",
        "--format=csv,noheader,nounits",
    ])
}

/// HIP's device list as clr reads it (rocdevice.cpp): HIP_VISIBLE_DEVICES, else CUDA_VISIBLE_DEVICES; null for none.
///
/// Upstream: `benchmark_host.zig:45  pub fn rocmVisible`.
pub fn rocm_visible(env: &BTreeMap<String, String>) -> Option<String> {
    // ROCR_VISIBLE_DEVICES is not read: ROCr applies it inside rocminfo, which lists only those GPUs, in its order
    let hip = clr_string(env.get("HIP_VISIBLE_DEVICES").map(String::as_str));
    let list = if !hip.is_empty() {
        hip
    } else {
        clr_string(env.get("CUDA_VISIBLE_DEVICES").map(String::as_str))
    };
    if list.is_empty() {
        None
    } else {
        Some(list)
    }
}

/// A string variable as clr's flags.cpp reads it: unset is "", set but empty is " ", and one pair of quotes is dropped.
fn clr_string(value: Option<&str>) -> String {
    let Some(v) = value else {
        return String::new();
    };
    if v.is_empty() {
        return " ".into();
    }
    let quoted = v.trim_start_matches(' ').trim_end_matches(' ');
    if quoted.len() < 2 || !quoted.starts_with('"') || !quoted.ends_with('"') {
        return v.to_string();
    }
    quoted[1..quoted.len() - 1].to_string()
}

/// ROCm facts from the GPU agents rocminfo lists that HIP keeps; an APU ("... Graphics") is ``unified``.
///
/// Upstream: `benchmark_host.zig:62  pub fn rocm`.
pub fn rocm(cpu: Option<&str>, memory: Option<u64>, text: &str, visible: Option<&str>) -> Probe {
    let none = Probe {
        hardware: summarize(cpu, memory, &[], false),
        driver: None,
    };
    let mut sure = true;
    let agents = amd_agents(text);
    let Some(visible_agents) = hip_visible(&agents, visible, &mut sure) else {
        return none;
    };
    let mut kept: Vec<Gpu> = Vec::new();
    for agent in &visible_agents {
        let Some(g) = &agent.gpu else {
            sure = false;
            continue;
        };
        kept.push(g.clone());
    }
    let mut h = summarize(cpu, memory, &kept, false);
    if !sure && h.source == "detected" {
        h.source = "partial".into();
    }
    if !kept.is_empty() {
        h.memory_type = if kept.iter().any(|g| !g.name.ends_with(" Graphics")) {
            "dedicated".into()
        } else {
            "unified".into()
        };
    }
    Probe {
        hardware: h,
        driver: None,
    }
}

/// A rocminfo GPU agent: its facts (null when the name fails the allowlist) and its Uuid, which only selects.
///
/// Upstream: `benchmark_host.zig:86  pub const Agent`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Agent {
    pub gpu: Option<Gpu>,
    pub uuid: Option<String>,
}

/// Every rocminfo GPU agent in order (vendor-prefixed name, first GLOBAL pool, compute units, Uuid).
///
/// Upstream: `benchmark_host.zig:89  pub fn amdAgents`.
pub fn amd_agents(text: &str) -> Vec<Agent> {
    let mut out = Vec::new();
    for block in text.split("*******") {
        let mut marketing = "";
        let mut vendor = "";
        let mut uuid: Option<String> = None;
        let mut gpu = false;
        let mut g = Gpu::default();
        let mut segment_global = false;
        for l in block.split('\n') {
            let Some(colon) = l.find(':') else {
                continue;
            };
            let key = l[..colon].trim_matches(|c| c == ' ' || c == '\t');
            let value = l[colon + 1..].trim_matches(|c| c == ' ' || c == '\t' || c == '\r');
            match key {
                "Marketing Name" => marketing = value,
                "Vendor Name" => vendor = value,
                "Uuid" => {
                    if uuid.is_none() {
                        uuid = Some(value.to_string());
                    }
                }
                "Device Type" => gpu = value == "GPU",
                "Compute Unit" => {
                    if g.cores.is_none() {
                        g.cores = value.parse::<u64>().ok();
                    }
                }
                "Segment" => segment_global = value.starts_with("GLOBAL"),
                "Size" if segment_global && g.memory_bytes.is_none() => {
                    g.memory_bytes = kib(value);
                }
                _ => {}
            }
        }
        if !gpu {
            continue;
        }
        let full = if !vendor.is_empty() && !marketing.starts_with(vendor) {
            format!("{vendor} {marketing}")
        } else {
            marketing.to_string()
        };
        let facts = model_name(&full).map(|n| Gpu {
            name: n,
            memory_bytes: g.memory_bytes,
            cores: g.cores,
        });
        out.push(Agent { gpu: facts, uuid });
    }
    out
}

/// rocminfo's ``125829120(0x7800000) KB`` in bytes.
fn kib(value: &str) -> Option<u64> {
    let end = value.bytes().position(|b| !b.is_ascii_digit()).unwrap_or(value.len());
    if end == 0 || !value.ends_with(" KB") {
        return None;
    }
    let n = value[..end].parse::<u64>().ok()?;
    if n > 0 && n < (1u64 << 43) {
        Some(n * 1024)
    } else {
        None
    }
}

/// The agents HIP keeps (clr Device::init): the first bad or out-of-range entry ends the list; a repeat is skipped.
fn hip_visible(agents: &[Agent], list: Option<&str>, sure: &mut bool) -> Option<Vec<Agent>> {
    let ordinals = list.unwrap_or("");
    if ordinals.is_empty() {
        return Some(agents.to_vec());
    }
    let mut seen = vec![false; agents.len()];
    let mut kept = Vec::new();
    let mut pos = 0usize;
    while pos < ordinals.len() {
        let end = ordinals[pos..]
            .find(',')
            .map(|i| pos + i)
            .unwrap_or(ordinals.len());
        let id = &ordinals[pos..end];
        pos = end + 1;
        let n = if id.contains("GPU-") {
            uuid_index(agents, id, sure)
        } else {
            hip_index(id)
        };
        let Some(n) = n else {
            break;
        };
        if n >= agents.len() {
            break;
        }
        if seen[n] {
            continue;
        }
        seen[n] = true;
        kept.push(agents[n].clone());
    }
    Some(kept)
}

/// The first GPU agent whose Uuid contains ``id``, as clr matches it; null, and not sure, past an agent with no Uuid.
fn uuid_index(agents: &[Agent], id: &str, sure: &mut bool) -> Option<usize> {
    for (i, agent) in agents.iter().enumerate() {
        let Some(uuid) = &agent.uuid else {
            *sure = false;
            return None;
        };
        if uuid.contains(id) {
            return Some(i);
        }
    }
    None
}

/// An index clr accepts, one ``std::to_string(atoi(id))`` writes back: digits only, no sign, space or leading zero.
fn hip_index(id: &str) -> Option<usize> {
    if id.is_empty() || (id.starts_with('0') && id.len() > 1) {
        return None;
    }
    if !id.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    id.parse::<usize>().ok()
}

/// Linux facts from the CPU and memory probes and the nvidia-smi rows, empty when no query ran.
///
/// Upstream: `benchmark_host.zig:174  pub fn linux`.
pub fn linux(cpu: Option<&str>, memory: Option<u64>, csv: &str, visible: Option<&str>) -> Probe {
    let rows = nvidia_rows(csv, visible);
    let gpus: Vec<Gpu> = rows
        .iter()
        .map(|r| Gpu {
            name: r.name.clone(),
            memory_bytes: r.memory_bytes,
            cores: None,
        })
        .collect();
    Probe {
        hardware: summarize(cpu, memory, &gpus, false),
        driver: driver(&rows),
    }
}

/// The evidence rule: ``detected`` needs CPU, memory and GPUs with their memory; any fact is ``partial``.
///
/// Upstream: `benchmark_host.zig:182  pub fn summarize`.
pub fn summarize(cpu: Option<&str>, memory: Option<u64>, gpus: &[Gpu], mlx: bool) -> Hardware {
    let mut memory_type = "unknown";
    if mlx {
        for g in gpus {
            if g.name.starts_with("Apple M") {
                memory_type = "unified";
            }
        }
    } else if !gpus.is_empty() {
        memory_type = if gpus.iter().any(|g| {
            g.name != "NVIDIA GB10" && !g.name.starts_with("NVIDIA RTX Spark")
        }) {
            "dedicated"
        } else {
            "unified"
        };
    }
    let complete = cpu.is_some()
        && memory.is_some()
        && !gpus.is_empty()
        && gpus.iter().all(|g| g.memory_bytes.is_some());
    let evidence = cpu.is_some() || memory.is_some() || !gpus.is_empty();
    Hardware {
        cpu_model: cpu.map(str::to_string),
        form_factor: None,
        system_memory_bytes: memory,
        memory_type: memory_type.to_string(),
        gpus: gpus.to_vec(),
        source: if complete {
            "detected".into()
        } else if evidence {
            "partial".into()
        } else {
            "unavailable".into()
        },
    }
}

/// An allowlisted CPU or GPU name: spaces collapsed, "w/" as "with", clock suffix dropped; else null.
///
/// Upstream: `benchmark_host.zig:201  pub fn modelName`.
pub fn model_name(text: &str) -> Option<String> {
    let mut words = String::new();
    for w in text.split_whitespace() {
        if !words.is_empty() {
            words.push(' ');
        }
        words.push_str(if w == "w/" { "with" } else { w });
    }
    let name = drop_clock(&words);
    if name.len() > 120 || name == "NVIDIA NPU" {
        return None;
    }
    if apple_chip(name) {
        return Some(name.to_string());
    }
    for prefix in [
        "Intel",
        "AMD",
        "NVIDIA",
        "Tesla",
        "Quadro",
        "GeForce",
        "ARM",
        "Ampere",
        "Qualcomm",
    ] {
        let Some(rest) = name.strip_prefix(prefix) else {
            continue;
        };
        if rest.len() > 110 {
            continue;
        }
        if rest
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || " ().+_-".contains(ch))
        {
            return Some(name.to_string());
        }
    }
    None
}

fn apple_chip(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("Apple M") else {
        return false;
    };
    let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
    if digits == 0 {
        return false;
    }
    let tail = &rest[digits..];
    tail.is_empty() || tail == " Pro" || tail == " Max" || tail == " Ultra"
}

/// Drops a trailing `` @ 2.40GHz`` (any case, G or M) after collapsing whitespace.
fn drop_clock(name: &str) -> &str {
    let bytes = name.as_bytes();
    if bytes.len() < 3 || !name[bytes.len() - 2..].eq_ignore_ascii_case("hz") {
        return name;
    }
    let unit = name.as_bytes()[bytes.len() - 3].to_ascii_lowercase();
    if unit != b'g' && unit != b'm' {
        return name;
    }
    let mut i = bytes.len() - 3;
    if i > 0 && bytes[i - 1] == b' ' {
        i -= 1;
    }
    let number_end = i;
    while i > 0 && (bytes[i - 1].is_ascii_digit() || bytes[i - 1] == b'.') {
        i -= 1;
    }
    if i == number_end || i < 3 || &name[i - 3..i] != " @ " {
        return name;
    }
    &name[..i - 3]
}

/// Python's ``int(v)`` for profiler fields, kept only when positive.
fn positive_int(v: Option<&Value>) -> Option<u64> {
    let x = v?;
    let n: i64 = match x {
        Value::Number(num) => {
            if let Some(i) = num.as_i64() {
                i
            } else {
                let f = num.as_f64()?;
                if f.is_finite() && f.abs() < 9.2e18 {
                    f as i64
                } else {
                    return None;
                }
            }
        }
        Value::String(s) => s
            .trim_matches(|c| c == ' ' || c == '\t' || c == '\n' || c == '\r')
            .parse::<i64>()
            .ok()?,
        Value::Bool(b) => i64::from(*b),
        _ => return None,
    };
    if n > 0 {
        Some(n as u64)
    } else {
        None
    }
}

/// GPUs from ``system_profiler SPDisplaysDataType -json``: only the model and core count leave this function.
///
/// Upstream: `benchmark_host.zig:260  pub fn macGpus`.
pub fn mac_gpus(profiler_json: &str, memory: Option<u64>) -> Vec<Gpu> {
    let Ok(doc) = json_parse::parse(profiler_json.as_bytes()) else {
        return Vec::new();
    };
    let Some(Value::Array(displays)) = doc.get("SPDisplaysDataType") else {
        return Vec::new();
    };
    let mut out: Vec<Gpu> = Vec::new();
    for d in displays {
        if !d.is_object() {
            continue;
        }
        let Some(name) = model_name(crate::json::str_or(d.get("sppci_model"))) else {
            continue;
        };
        out.push(Gpu {
            name,
            memory_bytes: None,
            cores: positive_int(d.get("sppci_cores")),
        });
    }
    let unified = out.iter().any(|g| g.name.starts_with("Apple M"));
    if unified {
        for g in &mut out {
            g.memory_bytes = memory;
        }
    }
    out
}

/// Upstream: `benchmark_host.zig:282  pub const Row`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Row {
    pub name: String,
    pub memory_bytes: Option<u64>,
    pub driver: Option<String>,
}

/// nvidia-smi rows of exactly name, memory MiB and driver, filtered by ``CUDA_VISIBLE_DEVICES`` indices.
///
/// Upstream: `benchmark_host.zig:285  pub fn nvidiaRows`.
pub fn nvidia_rows(csv: &str, visible: Option<&str>) -> Vec<Row> {
    let mut rows: Vec<Row> = Vec::new();
    for raw in csv.split('\n') {
        let l = raw.trim_end_matches('\r');
        if l.is_empty() || l.matches(',').count() != 2 {
            continue;
        }
        let mut cols = l.split(',');
        let (Some(c0), Some(c1), Some(c2)) = (cols.next(), cols.next(), cols.next()) else {
            continue;
        };
        let Some(name) = model_name(c0) else {
            continue;
        };
        let mib = c1.trim_matches(' ').parse::<u64>().unwrap_or(0);
        let ver = c2.trim_matches(' ');
        rows.push(Row {
            name,
            memory_bytes: if mib > 0 && mib < (1u64 << 43) {
                Some(mib << 20)
            } else {
                None
            },
            driver: if driver_version(ver) {
                Some(ver.to_string())
            } else {
                None
            },
        });
    }
    let Some(v) = visible else {
        return rows;
    };
    let sel = v.trim_matches(|c| matches!(c, ' ' | '\t' | '\n' | '\r'));
    if sel.is_empty() || sel == "-1" {
        return Vec::new();
    }
    let mut kept = Vec::new();
    for raw in v.split(',') {
        let index = raw.trim_matches(|c| c == ' ' || c == '\t');
        if !index.bytes().all(|b| b.is_ascii_digit()) {
            return Vec::new();
        }
        let Ok(n) = index.parse::<usize>() else {
            return Vec::new();
        };
        if n < rows.len() {
            kept.push(rows[n].clone());
        }
    }
    kept
}

fn driver_version(s: &str) -> bool {
    if s.is_empty() || s.len() > 80 || !s.as_bytes()[0].is_ascii_digit() {
        return false;
    }
    s[1..]
        .bytes()
        .all(|ch| ch.is_ascii_alphanumeric() || b".+_-".contains(&ch))
}

/// The one driver version every kept row agrees on, else null.
///
/// Upstream: `benchmark_host.zig:318  pub fn driver`.
pub fn driver(rows: &[Row]) -> Option<String> {
    let mut found: Option<&str> = None;
    for r in rows {
        if let Some(d) = r.driver.as_deref() {
            if let Some(f) = found {
                if f != d {
                    return None;
                }
            }
            found = Some(d);
        }
    }
    found.map(str::to_string)
}

/// The first ``model name`` or ``Hardware`` value in /proc/cpuinfo that passes the allowlist.
///
/// Upstream: `benchmark_host.zig:328  pub fn cpuinfo`.
pub fn cpuinfo(text: &str) -> Option<String> {
    for l in text.split('\n') {
        let Some(colon) = l.find(':') else {
            continue;
        };
        let key = l[..colon].trim_matches(|c| c == ' ' || c == '\t');
        if key != "model name" && key != "Hardware" {
            continue;
        }
        if let Some(n) = model_name(&l[colon + 1..]) {
            return Some(n);
        }
    }
    None
}

/// /proc/meminfo's MemTotal in bytes.
///
/// Upstream: `benchmark_host.zig:340  pub fn meminfo`.
pub fn meminfo(text: &str) -> Option<u64> {
    for l in text.split('\n') {
        if !l.starts_with("MemTotal:") {
            continue;
        }
        let mut parts = l.split_whitespace();
        let _ = parts.next();
        let n = parts.next()?.parse::<u64>().ok()?;
        let unit = parts.next()?;
        return if unit == "kB" && n > 0 && n < (1u64 << 53) {
            Some(n * 1024)
        } else {
            None
        };
    }
    None
}

fn read_proc(path: &str) -> Option<String> {
    let bytes = std::fs::read(Path::new(path)).ok()?;
    if bytes.len() > 4 << 20 {
        return None;
    }
    Some(String::from_utf8_lossy(&bytes).into_owned())
}

fn run(argv: &[&str]) -> Option<String> {
    let (exe, args) = argv.split_first()?;
    let output = std::process::Command::new(exe).args(args).output().ok()?;
    if output.status.success() {
        Some(String::from_utf8_lossy(&output.stdout).into_owned())
    } else {
        None
    }
}

fn sysctl_string(name: &str) -> Option<String> {
    let out = std::process::Command::new("sysctl")
        .args(["-n", name])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout).trim_end_matches('\0').to_string();
    if text.is_empty() {
        None
    } else {
        Some(text)
    }
}

fn sysctl_u64(name: &str) -> Option<u64> {
    let out = std::process::Command::new("sysctl")
        .args(["-n", name])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let v = text.trim().parse::<u64>().ok()?;
    if v == 0 {
        None
    } else {
        Some(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROCMINFO_STRIX: &str = "ROCk module is loaded\nHSA Agents\n*******\nAgent 1\n*******\n  Name:                    AMD RYZEN AI MAX+ 395 w/ Radeon 8060S\n  Uuid:                    CPU-XX\n  Marketing Name:          AMD RYZEN AI MAX+ 395 w/ Radeon 8060S\n  Vendor Name:             CPU\n  Device Type:             CPU\n  Compute Unit:            32\n  Pool Info:\n    Pool 1\n      Segment:                 GLOBAL; FLAGS: FINE GRAINED\n      Size:                    127838212(0x79ea604) KB\n*******\nAgent 2\n*******\n  Name:                    gfx1151\n  Uuid:                    GPU-XX\n  Marketing Name:          Radeon 8060S Graphics\n  Vendor Name:             AMD\n  Device Type:             GPU\n  Chip ID:                 5510(0x1586)\n  Compute Unit:            40\n  Pool Info:\n    Pool 1\n      Segment:                 GLOBAL; FLAGS: COARSE GRAINED\n      Size:                    125829120(0x7800000) KB\n    Pool 2\n      Segment:                 GROUP\n      Size:                    64(0x40) KB\n  ISA Info:\n    ISA 1\n      Name:                    amdgcn-amd-amdhsa--gfx1151\n";

    const ROCMINFO_TWO: &str = "*******\nAgent 2\n*******\n  Marketing Name:          AMD Radeon PRO W7800\n  Vendor Name:             AMD\n  Device Type:             GPU\n  Compute Unit:            70\n      Segment:                 GLOBAL; FLAGS: COARSE GRAINED\n      Size:                    50331648(0x3000000) KB\n*******\nAgent 3\n*******\n  Marketing Name:          AMD Radeon PRO V620\n  Vendor Name:             AMD\n  Device Type:             GPU\n  Compute Unit:            72\n      Segment:                 GLOBAL; FLAGS: COARSE GRAINED\n      Size:                    31440896(0x1dfc000) KB\n";

    const ROCMINFO_UNNAMED_FIRST: &str = "*******\nAgent 2\n*******\n  Marketing Name:          /home/example/private\n  Vendor Name:             AMD\n  Device Type:             GPU\n  Compute Unit:            70\n      Segment:                 GLOBAL; FLAGS: COARSE GRAINED\n      Size:                    50331648(0x3000000) KB\n*******\nAgent 3\n*******\n  Marketing Name:          AMD Radeon PRO V620\n  Vendor Name:             AMD\n  Device Type:             GPU\n  Compute Unit:            72\n      Segment:                 GLOBAL; FLAGS: COARSE GRAINED\n      Size:                    31440896(0x1dfc000) KB\n";

    /// Upstream: `benchmark_facts_test.zig:198  test "hardware names pass
    /// only the allowlist; Mac and NVIDIA probes keep only names, memory and cores"`.
    #[test]
    fn hardware_names_pass_only_the_allowlist_mac_and_nvidia_probes_keep_only_names_memory_and_cores() {
        assert_eq!(
            model_name("  Intel(R)  Xeon(R) CPU E5-2680 v4 @ 2.40GHz\n").as_deref(),
            Some("Intel(R) Xeon(R) CPU E5-2680 v4")
        );
        assert_eq!(model_name("Apple M5 Max").as_deref(), Some("Apple M5 Max"));
        let long = format!("NVIDIA {}", "a".repeat(121));
        for bad in [
            "private-machine",
            "/home/example/private",
            "NVIDIA /home/example/private",
            "NVIDIA NPU",
            "AMD w/home/example",
            "AMD Ryzen w/ /home",
            long.as_str(),
            "Apple M5 Max Extra",
            "Apple M",
            "Intel user@example.test",
        ] {
            assert!(model_name(bad).is_none(), "{bad}");
        }
        let gib128: u64 = 128 << 30;
        let profiler = "{\"SPDisplaysDataType\": [{\"sppci_model\": \"Apple M5 Max\", \"sppci_cores\": \"40\", \"serial_number\": \"private-device-value\", \"_name\": \"private-computer\", \"sppci_device_id\": \"private-id\"}]}";
        let gpus = mac_gpus(profiler, Some(gib128));
        let mac = summarize(Some("Apple M5 Max"), Some(gib128), &gpus, true);
        assert_eq!(mac.source, "detected");
        assert_eq!(mac.memory_type, "unified");
        assert!(mac.gpus.len() == 1 && mac.gpus[0].cores == Some(40) && mac.gpus[0].memory_bytes == Some(gib128));
        assert!(mac_gpus("{bad json", None).is_empty());
        assert!(mac_gpus("{\"SPDisplaysDataType\": \"not-a-list\"}", None).is_empty());
        let smi = "NVIDIA RTX 4090, 24564, 580.65.06\nNVIDIA GB10, N/A, 580.65.06\n";
        let rows = nvidia_rows(smi, None);
        assert!(rows.len() == 2 && rows[0].memory_bytes == Some(24564 << 20) && rows[1].memory_bytes.is_none());
        assert_eq!(driver(&rows).as_deref(), Some("580.65.06"));
        let gpus = [
            Gpu {
                name: rows[0].name.clone(),
                memory_bytes: rows[0].memory_bytes,
                cores: None,
            },
            Gpu {
                name: rows[1].name.clone(),
                memory_bytes: None,
                cores: None,
            },
        ];
        let cuda = summarize(Some("AMD EPYC 9004"), Some(256 << 30), &gpus, false);
        assert!(cuda.memory_type == "dedicated" && cuda.source == "partial");
        let one = nvidia_rows(smi, Some("1"));
        assert!(one.len() == 1);
        assert_eq!(
            summarize(
                None,
                Some(1),
                &[Gpu {
                    name: one[0].name.clone(),
                    memory_bytes: None,
                    cores: None,
                }],
                false
            )
            .memory_type,
            "unified"
        );
        let spark = nvidia_rows(
            "NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU), 64000, 617.42\nNVIDIA NPU, [N/A], 617.42\n",
            None,
        );
        assert!(spark.len() == 1 && spark[0].memory_bytes == Some(64000 << 20));
        assert_eq!(
            summarize(
                Some("ARMv8"),
                Some(gib128),
                &[Gpu {
                    name: spark[0].name.clone(),
                    memory_bytes: spark[0].memory_bytes,
                    cores: None,
                }],
                false
            )
            .memory_type,
            "unified"
        );
        for sel in ["GPU-private-selector", "-1", "", " "] {
            assert!(nvidia_rows(smi, Some(sel)).is_empty(), "{sel}");
        }
        assert!(nvidia_rows("/home/example/private-device, 1234, 123\n", None).is_empty());
        let none = summarize(None, None, &[], false);
        assert!(none.source == "unavailable" && none.memory_type == "unknown");
    }

    /// Upstream: `benchmark_facts_test.zig:231  test "/proc text gives the CPU name and memory"`.
    #[test]
    fn proc_text_gives_the_cpu_name_and_memory() {
        assert_eq!(
            cpuinfo("processor\t: 0\nvendor_id\t: x\nmodel name\t: AMD EPYC 9004\n").as_deref(),
            Some("AMD EPYC 9004")
        );
        assert!(cpuinfo("processor\t: 0\nCPU part\t: 0xd4f\n").is_none());
        assert_eq!(meminfo("MemTotal:       131072 kB\nMemFree: 1 kB\n"), Some(131072 * 1024));
        assert_eq!(meminfo("MemTotal: 5 MB\n"), None);
    }

    /// Upstream: `benchmark_facts_test.zig:302  test "a rocm probe names
    /// rocminfo's GPU agents, runs no nvidia-smi, reports no driver, and passes the save rules"`.
    #[test]
    fn a_rocm_probe_names_rocminfos_gpu_agents_runs_no_nvidia_smi_reports_no_driver() {
        assert_eq!(gpu_query("rocm").unwrap()[0], "rocminfo");
        assert_eq!(gpu_query("cuda").unwrap()[0], "nvidia-smi");
        let cpu = cpuinfo("model name\t: AMD RYZEN AI MAX+ 395 w/ Radeon 8060S\n");
        assert_eq!(cpu.as_deref(), Some("AMD RYZEN AI MAX+ 395 with Radeon 8060S"));
        assert!(crate::benchmark_check::name(cpu.as_deref().unwrap()));
        let probe = rocm(cpu.as_deref(), Some(128 << 30), ROCMINFO_STRIX, None);
        assert!(probe.driver.is_none() && probe.hardware.gpus.len() == 1);
        let g = &probe.hardware.gpus[0];
        assert_eq!(g.name, "AMD Radeon 8060S Graphics");
        assert_eq!(g.memory_bytes, Some(125829120 * 1024));
        assert_eq!(g.cores, Some(40));
        assert!(probe.hardware.source == "detected" && probe.hardware.memory_type == "unified");
        assert_eq!(
            rocm(None, Some(128 << 30), ROCMINFO_STRIX, None).hardware.source,
            "partial"
        );
    }

    /// Upstream: `benchmark_facts_test.zig:357  test "rocm GPUs: discrete
    /// cards are dedicated, visible-device indices select, and missing rocminfo
    /// leaves the GPUs unknown"`.
    #[test]
    fn rocm_gpus_discrete_cards_are_dedicated_visible_device_indices_select_and_missing_rocminfo_leaves_the_gpus_unknown() {
        let both = rocm(Some("AMD EPYC 9004"), Some(128 << 30), ROCMINFO_TWO, None);
        assert!(both.hardware.gpus.len() == 2 && both.hardware.memory_type == "dedicated");
        assert_eq!(both.hardware.gpus[1].name, "AMD Radeon PRO V620");
        let second = rocm(Some("AMD EPYC 9004"), Some(128 << 30), ROCMINFO_TWO, Some("1"));
        assert!(second.hardware.gpus.len() == 1 && second.hardware.gpus[0].cores == Some(72));
        for sel in ["-1", " ", "x"] {
            assert!(rocm(None, None, ROCMINFO_TWO, Some(sel)).hardware.gpus.is_empty());
        }
        let none = rocm(Some("AMD EPYC 9004"), Some(128 << 30), "", None);
        assert!(
            none.hardware.gpus.is_empty()
                && none.hardware.source == "partial"
                && none.hardware.memory_type == "unknown"
        );
    }

    /// Upstream: `benchmark_facts_test.zig:394  test "rocm visible-device
    /// indices count every GPU agent: selecting an unreportable agent lists
    /// no GPU, never the next one"`.
    #[test]
    fn rocm_visible_device_indices_count_every_gpu_agent() {
        let cases: [(&str, &str, &[&str], &str); 6] = [
            ("", "", &["AMD Radeon PRO V620"], "partial"),
            ("HIP_VISIBLE_DEVICES", "1", &["AMD Radeon PRO V620"], "detected"),
            ("HIP_VISIBLE_DEVICES", "0", &[], "partial"),
            ("HIP_VISIBLE_DEVICES", "0,1", &["AMD Radeon PRO V620"], "partial"),
            ("CUDA_VISIBLE_DEVICES", "1", &["AMD Radeon PRO V620"], "detected"),
            ("CUDA_VISIBLE_DEVICES", "0", &[], "partial"),
        ];
        for (key, visible, want, source) in cases {
            let mut env = BTreeMap::new();
            if !key.is_empty() {
                env.insert(key.to_string(), visible.to_string());
            }
            let hw = rocm(
                Some("AMD EPYC 9004"),
                Some(128 << 30),
                ROCMINFO_UNNAMED_FIRST,
                rocm_visible(&env).as_deref(),
            )
            .hardware;
            let names: Vec<&str> = hw.gpus.iter().map(|g| g.name.as_str()).collect();
            assert_eq!(names, want, "{key}={visible}");
            assert_eq!(hw.source, source, "{key}={visible}");
            if hw.gpus.len() == 1 {
                assert_eq!(hw.gpus[0].cores, Some(72));
            }
        }
        let mut env = BTreeMap::new();
        env.insert("ROCR_VISIBLE_DEVICES".into(), "0".into());
        assert!(rocm_visible(&env).is_none());
        env.insert("CUDA_VISIBLE_DEVICES".into(), "0".into());
        env.insert("HIP_VISIBLE_DEVICES".into(), "1".into());
        assert_eq!(rocm_visible(&env).as_deref(), Some("1"));
    }

    #[derive(Clone, Copy)]
    struct Card {
        name: &'static str,
        uuid: Option<&'static str>,
    }

    fn rocminfo(a: &mut String, cards: &[Card]) {
        a.push_str("*******\nAgent 1\n*******\n  Uuid:  CPU-XX\n  Marketing Name:  AMD EPYC 9004\n  Vendor Name:  CPU\n  Device Type:  CPU\n");
        for (i, c) in cards.iter().enumerate() {
            a.push_str(&format!("*******\nAgent {}\n*******\n", i + 2));
            if let Some(u) = c.uuid {
                a.push_str(&format!("  Uuid:  {u}\n"));
            }
            a.push_str(&format!(
                "  Marketing Name:  {}\n  Vendor Name:  AMD\n  Device Type:  GPU\n  Compute Unit:  64\n      Segment:  GLOBAL; FLAGS: COARSE GRAINED\n      Size:  33554432(0x2000000) KB\n",
                c.name
            ));
        }
    }

    fn listed(vars: &[(&str, &str)], text: &str) -> String {
        let env: BTreeMap<String, String> = vars
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect();
        let hw = rocm(
            Some("AMD EPYC 9004"),
            Some(128 << 30),
            text,
            rocm_visible(&env).as_deref(),
        )
        .hardware;
        let names: Vec<&str> = hw.gpus.iter().map(|g| g.name.as_str()).collect();
        format!("[{}] {}", names.join(", "), hw.source)
    }

    /// Upstream: `benchmark_rocm_test.zig:57  test "rocminfo lists only the
    /// GPUs ROCR_VISIBLE_DEVICES leaves, renumbered; the probe applies HIP's list on top, once"`.
    #[test]
    #[allow(clippy::type_complexity)]
    fn rocminfo_lists_only_the_gpus_rocr_visible_devices_leaves_renumbered() {
        let a = Card {
            name: "AMD Radeon PRO W7800",
            uuid: Some("GPU-a1a1a1a1a1a1a1a1"),
        };
        let b = Card {
            name: "AMD Radeon PRO V620",
            uuid: Some("GPU-b2b2b2b2b2b2b2b2"),
        };
        let c = Card {
            name: "AMD Instinct MI210",
            uuid: Some("GPU-c3c3c3c3c3c3c3c3"),
        };
        let mut rocr_1 = String::new();
        rocminfo(&mut rocr_1, &[b]);
        let mut rocr_12 = String::new();
        rocminfo(&mut rocr_12, &[b, c]);
        let mut all = String::new();
        rocminfo(&mut all, &[a, b, c]);
        let cases: Vec<(Vec<(&str, &str)>, &str, &str)> = vec![
            (vec![("ROCR_VISIBLE_DEVICES", "1")], &rocr_1, "[AMD Radeon PRO V620] detected"),
            (vec![("ROCR_VISIBLE_DEVICES", "1,2")], &rocr_12, "[AMD Radeon PRO V620, AMD Instinct MI210] detected"),
            (vec![("ROCR_VISIBLE_DEVICES", "1,2"), ("HIP_VISIBLE_DEVICES", "1")], &rocr_12, "[AMD Instinct MI210] detected"),
            (vec![("CUDA_VISIBLE_DEVICES", "1")], &all, "[AMD Radeon PRO V620] detected"),
            (vec![("CUDA_VISIBLE_DEVICES", "1"), ("HIP_VISIBLE_DEVICES", "2")], &all, "[AMD Instinct MI210] detected"),
            (vec![("HIP_VISIBLE_DEVICES", ""), ("CUDA_VISIBLE_DEVICES", "1")], &all, "[] partial"),
            (vec![("HIP_VISIBLE_DEVICES", "\"1\"")], &all, "[AMD Radeon PRO V620] detected"),
        ];
        for (vars, text, want) in cases {
            assert_eq!(listed(&vars, text), want, "{vars:?}");
        }
    }

    /// Upstream: `benchmark_rocm_test.zig:77  test "HIP's list: the first
    /// bad or out-of-range entry ends it, a repeat is skipped, and GPU- text
    /// matches rocminfo's Uuid"`.
    #[test]
    fn hips_list_the_first_bad_or_out_of_range_entry_ends_it_a_repeat_is_skipped_and_gpu_text_matches_rocminfos_uuid() {
        let a = Card {
            name: "AMD Radeon PRO W7800",
            uuid: Some("GPU-a1a1a1a1a1a1a1a1"),
        };
        let b = Card {
            name: "AMD Radeon PRO V620",
            uuid: Some("GPU-b2b2b2b2b2b2b2b2"),
        };
        let c = Card {
            name: "AMD Instinct MI210",
            uuid: Some("GPU-c3c3c3c3c3c3c3c3"),
        };
        let mut all = String::new();
        rocminfo(&mut all, &[a, b, c]);
        let mut no_uuid = String::new();
        rocminfo(
            &mut no_uuid,
            &[
                Card {
                    name: "AMD Radeon PRO W7800",
                    uuid: None,
                },
                Card {
                    name: "AMD Radeon PRO V620",
                    uuid: None,
                },
            ],
        );
        let cases: Vec<(&str, &str, &str)> = vec![
            ("0,3,2", &all, "[AMD Radeon PRO W7800] detected"),
            ("0,0", &all, "[AMD Radeon PRO W7800] detected"),
            ("2,0,2", &all, "[AMD Instinct MI210, AMD Radeon PRO W7800] detected"),
            ("1,x,0", &all, "[AMD Radeon PRO V620] detected"),
            ("1,,0", &all, "[AMD Radeon PRO V620] detected"),
            ("0,", &all, "[AMD Radeon PRO W7800] detected"),
            (" 1", &all, "[] partial"),
            ("01", &all, "[] partial"),
            ("-1", &all, "[] partial"),
            ("GPU-c3c3c3c3c3c3c3c3", &all, "[AMD Instinct MI210] detected"),
            ("GPU-c3c3,0", &all, "[AMD Instinct MI210, AMD Radeon PRO W7800] detected"),
            ("1,GPU-0000000000000000,0", &all, "[AMD Radeon PRO V620] detected"),
            ("GPU-C3C3C3C3C3C3C3C3", &all, "[] partial"),
            ("1,0", &no_uuid, "[AMD Radeon PRO V620, AMD Radeon PRO W7800] detected"),
            ("1,GPU-b2b2", &no_uuid, "[AMD Radeon PRO V620] partial"),
        ];
        for (visible, text, want) in cases {
            assert_eq!(
                listed(&[("HIP_VISIBLE_DEVICES", visible)], text),
                want,
                "{visible}"
            );
        }
    }
}
