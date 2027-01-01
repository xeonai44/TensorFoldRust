//! What the HIP engine may serve: the CUDA path's memory rules and the
//! window and weights it reads.
//!
//! Host port of `zig/src/hip/admission.zig` (270 lines): the pure-host
//! planning subset — `Source` (`:81`), `Env` (`:84`), `envTexts` (`:87`),
//! `Plan` (`:92`), `PlanError` (`:94`), `badSetting` (`:97`), `plan`
//! (`:126`), `sourceOf` (`:143`), `vramPath` (`:162`), `contextWindow`
//! (`:31`), `modelContext` (`:20`) and `weightBytes` (`:40`) — with all six
//! inline walks (`:111`, `:195`, `:205`, `:232`, `:239`, `:263`).
//!
//! Labelled adaptations: the host arithmetic helpers `meminfo`,
//! `reserveBytes`, `limitBytes` and `counts` are kept local (mirroring
//! `zig/src/native/cuda_memory.zig:59`, `:170`, `:181`, `:303`) instead of
//! adding a `tensorfold-nemotron` dependency for
//! `tensorfold_nemotron::cuda_memory`; `envTexts` reads through
//! `tensorfold_core::environment_read::raw_text`; the device-only
//! `budget`/`sharesHost`/`procText` helpers (Context attributes, sysfs and
//! `/proc` runtime probes) stay out of this host module.

use serde_json::Value;
use std::path::Path;
use tensorfold_core::environment_read;

/// A count of bytes on the device or host; upstream `cuda_memory.zig:57`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemInfo {
    pub total: u64,
    pub available: u64,
}

/// The memory admission pool; upstream `cuda_memory.zig:147`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pool {
    pub free: u64,
    pub total: u64,
    pub reserve: u64,
    pub limit: Option<u64>,
    pub unified: bool,
}

/// Where a budget's count comes from: a discrete card, an integrated
/// GPU's firmware carve-out, or the host's pages (upstream `:81`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Card,
    CarveOut,
    Host,
}

/// The reserve and cap variables' text, unset as `None` (upstream `:84`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Env {
    pub reserve: Option<String>,
    pub limit: Option<String>,
}

/// The two settings' texts, registered in the platform environment table
/// (upstream `:87`).
pub fn env_texts() -> Env {
    Env {
        reserve: environment_read::raw_text("TENSORFOLD_MEMORY_RESERVE_GIB"),
        limit: environment_read::raw_text("TENSORFOLD_HIP_MEMORY_LIMIT_GB"),
    }
}

/// The chosen pool and its source (upstream `:92`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub pool: Pool,
    pub source: Source,
}

/// The refusal set of `plan` (upstream `:94`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanError {
    HostMemoryUnavailable,
    BadReserve,
    BadLimit,
}

/// The refusal set of `contextWindow` (upstream `:31`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowError {
    Negative,
    NoNative,
    PastNative,
}

/// The model's window: `config.json`'s `max_position_embeddings`, or
/// `text_config`'s first (upstream `:20`). Unreadable or absent is 0.
pub fn model_context(dir: &Path) -> i64 {
    let path = dir.join("config.json");
    let Ok(bytes) = std::fs::read(path) else {
        return 0;
    };
    if bytes.len() as u64 > 16 << 20 {
        return 0;
    }
    let Ok(doc) = serde_json::from_slice::<Value>(&bytes) else {
        return 0;
    };
    if !doc.is_object() {
        return 0;
    }
    let text = match doc.get("text_config") {
        Some(t) if t.is_object() => t,
        _ => &doc,
    };
    let limit = text
        .get("max_position_embeddings")
        .or_else(|| doc.get("max_position_embeddings"));
    match limit.and_then(Value::as_i64) {
        Some(n) if n > 0 => n,
        _ => 0,
    }
}

/// Prompt plus reply tokens a request may use: `--context` (0: the
/// model's window), else the family default within it (upstream `:31`).
pub fn context_window(
    requested: Option<i64>,
    native: i64,
    default: i64,
) -> Result<i64, WindowError> {
    let Some(r) = requested else {
        return Ok(if native > 0 {
            default.min(native)
        } else {
            default
        });
    };
    if r < 0 {
        return Err(WindowError::Negative);
    }
    if r == 0 {
        return if native > 0 {
            Ok(native)
        } else {
            Err(WindowError::NoNative)
        };
    }
    if native > 0 && r > native {
        return Err(WindowError::PastNative);
    }
    Ok(r)
}

/// The bytes of the checkpoint's safetensors files, near enough to
/// refuse early (upstream `:40`).
pub fn weight_bytes(dir: &Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    let mut total: u64 = 0;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        if !name.ends_with(".safetensors") {
            continue;
        }
        let Ok(st) = entry.metadata() else {
            continue;
        };
        total = total.saturating_add(st.len());
    }
    total
}

/// User-facing malformed budget text, kept separate from the pure
/// admission error for host tests (upstream `:97`). `None` for the
/// non-setting refusal (`HostMemoryUnavailable`), which upstream marks
/// unreachable.
pub fn bad_setting(err: PlanError, env: &Env) -> Option<String> {
    let (name, raw, forms) = match err {
        PlanError::BadReserve => (
            "TENSORFOLD_MEMORY_RESERVE_GIB",
            env.reserve.as_deref(),
            "a number of GiB from 0.5 (2 on shared memory) to the memory's size",
        ),
        PlanError::BadLimit => (
            "TENSORFOLD_HIP_MEMORY_LIMIT_GB",
            env.limit.as_deref(),
            "a positive number of GiB whose byte count fits in a 64-bit size",
        ),
        PlanError::HostMemoryUnavailable => return None,
    };
    Some(format!(
        "{name}=\"{}\": expected {forms}",
        zig_fmt_string(raw.unwrap_or(""))
    ))
}

/// Zig's `std.zig.fmtString` for the short setting texts.
fn zig_fmt_string(text: &str) -> String {
    let mut out = String::new();
    for ch in text.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => out.push_str(&format!("\\x{:02x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

/// The pool from the card's count, `/proc/meminfo`'s text and the
/// device's dedicated VRAM (sysfs), without I/O (upstream `:126`).
pub fn plan(
    integrated: bool,
    card: MemInfo,
    text: Option<&str>,
    vram: Option<u64>,
    env: &Env,
) -> Result<Plan, PlanError> {
    let source = source_of(integrated, card, vram);
    let c = if source == Source::Host {
        counts(true, card, text).ok_or(PlanError::HostMemoryUnavailable)?
    } else {
        card
    };
    let shared = source == Source::Host;
    let reserve = reserve_bytes(env.reserve.as_deref(), c.total, shared)
        .map_err(|_| PlanError::BadReserve)?;
    let limit = limit_bytes(env.limit.as_deref()).map_err(|_| PlanError::BadLimit)?;
    let pool = Pool {
        free: c.available,
        total: c.total,
        reserve,
        limit,
        unified: shared,
    };
    Ok(Plan { pool, source })
}

/// An integrated GPU counts its own memory only when the card's total is
/// the firmware's dedicated VRAM, within a 32nd (upstream `:143`).
pub fn source_of(integrated: bool, card: MemInfo, vram: Option<u64>) -> Source {
    if !integrated {
        return Source::Card;
    }
    let Some(v) = vram else {
        return Source::Host;
    };
    if v > 0 && card.total <= v && card.total >= v - v / 32 {
        Source::CarveOut
    } else {
        Source::Host
    }
}

/// The refusal set of `vramPath` (upstream `:162`; `error.Invalid`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VramPathError {
    Invalid,
}

/// sysfs's dedicated-VRAM file for the GPU at PCI domain:bus:device,
/// function 0 (upstream `:162`).
pub fn vram_path(domain: i32, bus: i32, dev: i32) -> Result<String, VramPathError> {
    if domain < 0 || bus < 0 || dev < 0 {
        return Err(VramPathError::Invalid);
    }
    Ok(format!(
        "/sys/bus/pci/devices/{domain:04x}:{bus:02x}:{dev:02x}.0/mem_info_vram_total"
    ))
}

// The shared memory-admission arithmetic, mirrored from
// `zig/src/native/cuda_memory.zig` (`meminfo` `:59`, `floor` `:165`,
// `reserveBytes` `:170`, `limitBytes` `:181`, `scaledBytes` `:188`,
// `counts` `:303`) without adding a dependency for it.

const GIB: f64 = 1_073_741_824.0;

/// What `/proc/meminfo` says: MemTotal and MemAvailable in bytes
/// (upstream `cuda_memory.zig:59`).
pub fn meminfo(text: &str) -> Option<MemInfo> {
    let mut total: Option<u64> = None;
    let mut available: Option<u64> = None;
    for row in text.split('\n') {
        let words: Vec<&str> = row
            .split([':', ' ', '\t'])
            .filter(|w| !w.is_empty())
            .collect();
        let Some(&key) = words.first() else {
            continue;
        };
        let is_total = key == "MemTotal";
        if !is_total && key != "MemAvailable" {
            continue;
        }
        if words.len() != 3 {
            return None;
        }
        let kib: u64 = words[1].parse().ok()?;
        if words[2] != "kB" {
            return None;
        }
        let bytes = kib.checked_mul(1024)?;
        if is_total {
            if total.is_some() {
                return None;
            }
            total = Some(bytes);
        } else {
            if available.is_some() {
                return None;
            }
            available = Some(bytes);
        }
    }
    let t = total?;
    let a = available?;
    if t > 0 && a <= t {
        Some(MemInfo {
            total: t,
            available: a,
        })
    } else {
        None
    }
}

fn floor(unified: bool) -> (f64, u64, u64) {
    if unified {
        (2.0, 4 << 30, 10)
    } else {
        (0.5, 1 << 30, 32)
    }
}

fn scaled_bytes(g: f64) -> Result<u64, ()> {
    let bytes = g * GIB;
    let upper: f64 = 18_446_744_073_709_551_616.0; // 2^64
    if !(bytes.is_finite() && bytes >= 1.0 && bytes < upper) {
        return Err(());
    }
    Ok(bytes as u64)
}

fn reserve_bytes(text: Option<&str>, total: u64, unified: bool) -> Result<u64, ()> {
    let (least, at_least, share) = floor(unified);
    let t = text.unwrap_or("").trim_matches(' ');
    if t.is_empty() {
        return Ok(at_least.max(total / share));
    }
    let g: f64 = t.parse().map_err(|_| ())?;
    if g.is_nan() || g < least {
        return Err(());
    }
    let bytes = scaled_bytes(g)?;
    if bytes <= total { Ok(bytes) } else { Err(()) }
}

fn limit_bytes(text: Option<&str>) -> Result<Option<u64>, ()> {
    let t = match text {
        None => return Ok(None),
        Some(t) => t.trim_matches(' '),
    };
    if t.is_empty() {
        return Ok(None);
    }
    let g: f64 = t.parse().map_err(|_| ())?;
    Ok(Some(scaled_bytes(g)?))
}

fn counts(unified: bool, card: MemInfo, text: Option<&str>) -> Option<MemInfo> {
    if unified {
        return meminfo(text?);
    }
    Some(card)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hip_environment_reserve_and_limit_refusals_name_the_actual_text_and_accepted_form() {
        // upstream admission.zig:111
        let card = MemInfo {
            total: 16 << 30,
            available: 15 << 30,
        };
        assert_eq!(
            plan(
                false,
                card,
                None,
                None,
                &Env {
                    reserve: Some("bad-reserve".into()),
                    limit: None,
                }
            ),
            Err(PlanError::BadReserve)
        );
        assert_eq!(
            plan(
                false,
                card,
                None,
                None,
                &Env {
                    reserve: None,
                    limit: Some("bad-limit".into()),
                }
            ),
            Err(PlanError::BadLimit)
        );
        let both = Env {
            reserve: Some("bad-reserve".into()),
            limit: Some("bad-limit".into()),
        };
        for err in [PlanError::BadReserve, PlanError::BadLimit] {
            let text = bad_setting(err, &both).unwrap();
            let needle = if err == PlanError::BadReserve {
                "TENSORFOLD_MEMORY_RESERVE_GIB=\"bad-reserve\""
            } else {
                "TENSORFOLD_HIP_MEMORY_LIMIT_GB=\"bad-limit\""
            };
            assert!(text.contains(needle), "{text}");
            assert!(text.contains("expected"), "{text}");
            assert!(text.contains("GiB"), "{text}");
        }
    }

    #[test]
    fn context_windows_the_family_default_inside_the_models_0_for_the_models_never_past_it() {
        // upstream admission.zig:195
        assert_eq!(context_window(None, 262144, 16384), Ok(16384));
        assert_eq!(context_window(None, 4096, 16384), Ok(4096));
        assert_eq!(context_window(Some(0), 262144, 16384), Ok(262144));
        assert_eq!(context_window(Some(65536), 262144, 16384), Ok(65536));
        assert_eq!(
            context_window(Some(300000), 262144, 16384),
            Err(WindowError::PastNative)
        );
        assert_eq!(
            context_window(Some(-5), 262144, 16384),
            Err(WindowError::Negative)
        );
        assert_eq!(
            context_window(Some(0), 0, 16384),
            Err(WindowError::NoNative)
        );
    }

    #[test]
    fn a_budget_counts_an_integrated_gpus_own_memory_only_when_it_fits_the_firmware_carve_out() {
        // upstream admission.zig:205
        let g: u64 = 1 << 30;
        let pages = "MemTotal: 32505856 kB\nMemAvailable: 26214400 kB\n"; // 31 GiB, 25 GiB available
        let carve = plan(
            true,
            MemInfo {
                total: 96 * g,
                available: 95 * g,
            },
            Some(pages),
            Some(96 * g),
            &Env::default(),
        )
        .unwrap();
        assert_eq!(carve.source, Source::CarveOut);
        assert_eq!(carve.pool.free, 95 * g);
        assert_eq!(carve.pool.reserve, 3 * g); // discrete card's share, not unified memory's
        assert!(!carve.pool.unified);
        let big = "MemTotal: 127926272 kB\nMemAvailable: 115343360 kB\n"; // 122 GiB, 110 GiB available
        // a GTT pool past MemTotal beside a small carve-out
        let gtt = plan(
            true,
            MemInfo {
                total: 128 * g,
                available: 127 * g,
            },
            Some(big),
            Some(g / 2),
            &Env::default(),
        )
        .unwrap();
        assert_eq!(gtt.source, Source::Host);
        assert_eq!(gtt.pool.free, 110 * g);
        assert!(gtt.pool.unified);
        let mid = "MemTotal: 98566144 kB\nMemAvailable: 94371840 kB\n"; // 94 GiB, 90 GiB available
        let medium = plan(
            true,
            MemInfo {
                total: 32 * g,
                available: 31 * g,
            },
            Some(mid),
            Some(32 * g),
            &Env::default(),
        )
        .unwrap(); // a 32 GiB carve-out
        assert_eq!(medium.source, Source::CarveOut);
        assert_eq!(medium.pool.free, 31 * g);
        let unread = plan(
            true,
            MemInfo {
                total: 96 * g,
                available: 95 * g,
            },
            Some(pages),
            None,
            &Env::default(),
        )
        .unwrap();
        assert_eq!(unread.source, Source::Host); // no sysfs reading: the host's pages
        let discrete = plan(
            false,
            MemInfo {
                total: 48 * g,
                available: 47 * g,
            },
            None,
            None,
            &Env {
                reserve: Some("3".into()),
                limit: None,
            },
        )
        .unwrap();
        assert_eq!(discrete.source, Source::Card);
        assert_eq!(discrete.pool.reserve, 3 * g);
        let blind = plan(
            true,
            MemInfo {
                total: 8 * g,
                available: 8 * g,
            },
            None,
            None,
            &Env::default(),
        );
        assert_eq!(blind, Err(PlanError::HostMemoryUnavailable));
    }

    #[test]
    fn sysfss_dedicated_vram_path_names_the_gpus_pci_address() {
        // upstream admission.zig:232
        let want = "/sys/bus/pci/devices/0000:c3:00.0/mem_info_vram_total";
        assert_eq!(vram_path(0, 0xc3, 0).unwrap(), want);
        assert!(vram_path(0, -1, 0).is_err());
    }

    #[test]
    fn a_carve_out_needs_the_cards_total_to_be_the_dedicated_vram_not_past_it_not_a_smaller_gtt_pool()
     {
        // upstream admission.zig:239
        let g: u64 = 1 << 30;
        let of = |total: u64, vram: u64| {
            source_of(
                true,
                MemInfo {
                    total,
                    available: 0,
                },
                Some(vram),
            )
        };
        assert_eq!(of(96 * g, 96 * g), Source::CarveOut);
        assert_eq!(of(95 * g, 96 * g), Source::CarveOut);
        assert_eq!(of(96 * g + 1, 96 * g), Source::Host);
        assert_eq!(of(15 * g, 96 * g), Source::Host); // a GTT-sized pool beside a large carve-out
        assert_eq!(of(60 * g, g / 2), Source::Host); // a GTT pool beside a small carve-out
        assert_eq!(of(0, 0), Source::Host);
        assert_eq!(
            source_of(
                false,
                MemInfo {
                    total: 48 * g,
                    available: 0,
                },
                Some(96 * g)
            ),
            Source::Card
        );
        let one = MemInfo {
            total: 96 * g,
            available: 95 * g,
        };
        let blind = plan(true, one, None, Some(96 * g), &Env::default()).unwrap(); // a carve-out needs no /proc/meminfo
        assert_eq!(blind.pool.free, 95 * g);
        let half = plan(
            true,
            one,
            None,
            Some(96 * g),
            &Env {
                reserve: Some("0.5".into()),
                limit: None,
            },
        )
        .unwrap();
        assert_eq!(half.pool.reserve, g / 2); // a carve-out takes the discrete floor
        let big = "MemTotal: 127926272 kB\nMemAvailable: 115343360 kB\n";
        let shared = plan(
            true,
            MemInfo {
                total: 60 * g,
                available: 59 * g,
            },
            Some(big),
            Some(g / 2),
            &Env {
                reserve: Some("1".into()),
                limit: None,
            },
        );
        assert_eq!(shared, Err(PlanError::BadReserve)); // shared memory keeps its floor of 2
    }

    #[test]
    fn hip_memory_settings_the_platform_parses_unset_valid_and_malformed_text() {
        // upstream admission.zig:263
        for name in [
            "TENSORFOLD_MEMORY_RESERVE_GIB",
            "TENSORFOLD_HIP_MEMORY_LIMIT_GB",
        ] {
            assert_eq!(environment_read::value(name, None, 7.0f64), Ok(7.0));
            assert_eq!(environment_read::value(name, Some("2.5"), 7.0f64), Ok(2.5));
            assert!(environment_read::check(name, Some("none")).is_err());
        }
    }

    #[test]
    fn port_added_model_context_and_weight_bytes_read_the_folder() {
        let dir = std::env::temp_dir().join(format!(
            "tf-hip-admission-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            r#"{"text_config":{"max_position_embeddings":262144}}"#,
        )
        .unwrap();
        std::fs::write(dir.join("a.safetensors"), [0u8; 12]).unwrap();
        std::fs::write(dir.join("b.safetensors"), [0u8; 8]).unwrap();
        std::fs::write(dir.join("notes.txt"), [0u8; 100]).unwrap();
        assert_eq!(model_context(&dir), 262144);
        assert_eq!(weight_bytes(&dir), 20);
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(model_context(&dir), 0);
        assert_eq!(weight_bytes(&dir), 0);
    }
}
