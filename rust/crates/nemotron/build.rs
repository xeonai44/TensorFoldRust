//! Compiles the Nemotron packed kernels ahead of time, the way upstream's
//! build.zig does (`build.zig:30  nemotron_packed`, `build.zig:80  metallib`).
//!
//! The packed kernels' tensor-inline construct is refused by macOS 26.3's
//! runtime compiler (#451): at open time the engine probes the compiler
//! (`kernels.rs  tensorInlineOk`) and falls back to this metallib when the
//! probe refuses. Upstream builds it on every macOS build and embeds the
//! bytes; the port does the same, cached by a hash of the source contents —
//! the compile is skipped while the inputs are unchanged. Without a Metal
//! toolchain the build still succeeds with a placeholder (empty) metallib:
//! `packed_metallib` reports false and the engine refuses only when the
//! probe refuses too (`PrebuiltMetallibMissing`, upstream's own rule).

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Upstream: `build.zig:30  nemotron_packed` — the generated sources whose
/// kernels use uint4b_format. Keep in step with
/// tools/zig/gen_nemotron_kernels.py.
const PACKED: &[&str] = &[
    "coop_down_1_0.metal",
    "coop_down_2_0.metal",
    "coop_down_2_1.metal",
    "coop_draft_1_0.metal",
    "coop_draft_2_0.metal",
    "coop_draft_2_1.metal",
    "coop_eh_1_0.metal",
    "coop_eh_1_0_sk.metal",
    "coop_eh_2_0.metal",
    "coop_eh_2_0_sk.metal",
    "coop_eh_2_1.metal",
    "coop_eh_2_1_sk.metal",
    "coop_head_1_0.metal",
    "coop_head_2_0.metal",
    "coop_head_2_1.metal",
    "coop_in_1_0.metal",
    "coop_in_1_0_sk.metal",
    "coop_in_2_0.metal",
    "coop_in_2_0_sk.metal",
    "coop_in_2_1.metal",
    "coop_in_2_1_sk.metal",
    "coop_out_1_0.metal",
    "coop_out_1_0_sk.metal",
    "coop_out_2_0.metal",
    "coop_out_2_0_sk.metal",
    "coop_out_2_1.metal",
    "coop_out_2_1_sk.metal",
    "coop_qkv_1_0.metal",
    "coop_qkv_2_0.metal",
    "coop_qkv_2_1.metal",
    "coop_up_1_0.metal",
    "coop_up_2_0.metal",
    "coop_up_2_1.metal",
    "up_relu2_1_0.metal",
    "up_relu2_2_0.metal",
    "up_relu2_2_1.metal",
];

/// Upstream: `build.zig:70  fn mlxMetalStd` — the same rule the metal
/// crate's build.rs runs.
fn metal_std() -> &'static str {
    if let Ok(out) = Command::new("sw_vers").arg("-productVersion").output() {
        let text = String::from_utf8_lossy(&out.stdout);
        let major: u64 = text
            .trim()
            .split('.')
            .next()
            .and_then(|part| part.parse().ok())
            .unwrap_or(15);
        return match major {
            m if m >= 27 => "metal4.1",
            26 => "metal4.0",
            15..=25 => "metal3.2",
            _ => "metal3.1",
        };
    }
    "metal3.2"
}

/// FNV-1a over every packed source's bytes: the cache key.
fn hash(sources: &[(PathBuf, Vec<u8>)], flags: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for byte in flags.as_bytes() {
        h ^= *byte as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    for (_, bytes) in sources {
        for byte in bytes {
            h ^= *byte as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

fn main() {
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let dir = manifest.join("../../kernels/metal/nemotron");
    let dir = dir
        .canonicalize()
        .unwrap_or_else(|_| Path::new("kernels/metal/nemotron").to_path_buf());

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let lib = out_dir.join("nemotron_packed.metallib");

    let std_flag = format!("-std={}", metal_std());
    let flags = format!("{std_flag} -fmetal-math-mode=safe -fmetal-math-fp32-functions=fast");

    // rerun when any packed source, the build script or the flags change
    println!("cargo:rerun-if-changed=build.rs");
    for name in PACKED {
        println!("cargo:rerun-if-changed={}", dir.join(name).display());
    }

    let sources: Vec<(PathBuf, Vec<u8>)> = PACKED
        .iter()
        .map(|name| {
            let path = dir.join(name);
            let bytes = fs::read(&path).unwrap_or_default();
            (path, bytes)
        })
        .collect();

    // the cache: OUT_DIR survives between builds, the hash rides the name
    let cached = out_dir.join(format!("packed.{:016x}.metallib", hash(&sources, &flags)));
    if cached.is_file() && fs::metadata(&cached).map(|m| m.len() > 0).unwrap_or(false) {
        fs::copy(&cached, &lib).expect("copying the cached packed metallib");
        println!("cargo:rustc-env=TF_NEMOTRON_PACKED_PATH={}", lib.display());
        println!("cargo:rustc-env=TF_NEMOTRON_PACKED=1");
        return;
    }

    // xcrun metal -c each source to .air with the MLX flags, then link
    let mut airs: Vec<PathBuf> = Vec::with_capacity(PACKED.len());
    for (path, _) in &sources {
        let air = out_dir.join(format!(
            "{}.air",
            path.file_stem().and_then(|s| s.to_str()).unwrap_or("k")
        ));
        let run = Command::new("xcrun")
            .args(["-sdk", "macosx", "metal"])
            .arg(&std_flag)
            .args(["-fmetal-math-mode=safe", "-fmetal-math-fp32-functions=fast", "-c"])
            .arg(path)
            .arg("-o")
            .arg(&air)
            .output();
        match run {
            Ok(out) if out.status.success() => airs.push(air),
            Ok(out) => {
                eprintln!("packed kernel compile failed: {}", path.display());
                eprintln!("{}", String::from_utf8_lossy(&out.stderr));
                break;
            }
            Err(err) => {
                eprintln!("could not run xcrun: {err}");
                break;
            }
        }
    }
    if airs.len() == PACKED.len() {
        let mut link = Command::new("xcrun");
        link.args(["-sdk", "macosx", "metallib", "-o"]).arg(&lib);
        for air in &airs {
            link.arg(air);
        }
        if let Ok(out) = link.output() {
            if out.status.success() && fs::metadata(&lib).is_ok() {
                fs::copy(&lib, &cached).expect("caching the packed metallib");
                println!("cargo:rustc-env=TF_NEMOTRON_PACKED_PATH={}", lib.display());
                println!("cargo:rustc-env=TF_NEMOTRON_PACKED=1");
                return;
            }
            eprintln!("metallib link failed: {}", String::from_utf8_lossy(&out.stderr));
        }
    }
    println!(
        "cargo:warning=no Nemotron packed metallib: the packed kernels load only where the runtime compiler accepts uint4b_format"
    );
    fs::write(&lib, []).expect("writing the placeholder packed metallib");
    println!("cargo:rustc-env=TF_NEMOTRON_PACKED_PATH={}", lib.display());
    println!("cargo:rustc-env=TF_NEMOTRON_PACKED=0");
}
