//! GLM-5.3-Flash's load plan: the checkpoint's identity, the bytes its
//! weights and caches take, the chunk height, the limit.
//!
//! Port of `zig/src/families/glm/load_plan.zig` (107 lines). This tranche
//! carries the whole limit half (`Limit`, `limitFor`, `loadLimit`) and the
//! checkpoint identity (`modelHash`); the plan's counting halves port with
//! the layers they count — `planBytes` with `weights.zig` (`wts.load`),
//! `leastArena`/`chunkHeight` with `state.zig` and `prompt.zig` (the Arena
//! and the chunk heights they read).

use crate::config::Config;
use tensorfold_core::wyhash::Wyhash;

/// The checkpoint's identity for a peer: its config and weight index, hashed.
///
/// Upstream: `load_plan.zig:11  modelHash` — `Wyhash.init(0x474c4d)`, the
/// config bytes then the whole index file. Upstream maps the file through
/// `mtl.MappedFile`; the port maps through memmap2 — the same bytes, so the
/// digest is identical without a Metal dependency.
pub fn model_hash(dir: &str, config: &[u8]) -> std::io::Result<u64> {
    let path = format!("{dir}/model.safetensors.index.json");
    let file = std::fs::File::open(&path)?;
    // Safety: the map is read-only and dropped before the file closes.
    let map = unsafe { memmap2::Mmap::map(&file)? };
    let mut h = Wyhash::init(0x0047_4c4d);
    h.update(config);
    h.update(&map[..]);
    Ok(h.final_())
}

/// The weights' plan from the headers: names, dtypes, shapes and bytes,
/// nothing read.
///
/// Upstream: `load_plan.zig:23  planBytes` — the dry load's byte count.
#[cfg(target_os = "macos")]
pub fn plan_bytes(
    gpu: &tensorfold_metal::Gpu,
    dir: &str,
    c: &Config,
) -> Result<usize, crate::weights::Error> {
    let store = crate::weights::WeightsStore::new(gpu);
    let w = crate::weights::load(&store, dir, c, 16, true)?;
    Ok(w.bytes)
}

/// The fewest bytes of caches and buffers a load of `cap` tokens takes (the
/// shortest prompt chunks), counted, not allocated.
///
/// Upstream: `load_plan.zig:31  leastArena` — the dry arena's count plus
/// the prompt ids and the pick ring and the tallest chunk's buffers. The
/// port counts through the same pieces: the dry `init`'s count (proven
/// equal by the state's live test) plus `cap * 4` plus 256 plus
/// `chunk_bytes` at the tallest height. The port's dry arenas anchor their
/// takes on a 16-byte buffer (upstream's undefined id), so the count needs
/// the gpu for the anchor alone — macOS, like the engine that calls it.
#[cfg(target_os = "macos")]
pub fn least_arena(gpu: &tensorfold_metal::Gpu, c: &Config, cap: u32, chunked: bool) -> usize {
    let dry = crate::state::Arena::dry(gpu);
    let (_state, scratch) = crate::state::init(&dry, c, cap);
    let chunk = if chunked {
        crate::prompt::chunk_bytes(gpu, c, &scratch, cap, crate::prompt::HEIGHTS[crate::prompt::HEIGHTS.len() - 1])
    } else {
        0
    };
    dry.bytes() + cap as usize * 4 + 256 + chunk
}

/// The tallest prompt chunk whose buffers fit under `limit` beside `used`
/// bytes (expert parallel: one exchange's rows).
///
/// Upstream: `load_plan.zig:39  chunkHeight` — macOS, like the engine.
#[cfg(target_os = "macos")]
pub fn chunk_height(
    gpu: &tensorfold_metal::Gpu,
    c: &Config,
    sc: &crate::state::Scratch<'_>,
    cap: u32,
    used: usize,
    limit: usize,
    ep: bool,
) -> u32 {
    for &h in &crate::prompt::HEIGHTS {
        if ep && h > crate::ep::PROMPT_ROWS {
            continue;
        }
        if used + crate::prompt::chunk_bytes(gpu, c, sc, cap, h) <= limit {
            return h;
        }
    }
    crate::prompt::HEIGHTS[crate::prompt::HEIGHTS.len() - 1]
}

/// Why a load limit was refused.
#[derive(Debug, PartialEq)]
pub struct BadLoadLimit;

impl std::fmt::Display for BadLoadLimit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "not a load limit")
    }
}

impl std::error::Error for BadLoadLimit {}

/// The one-Mac load limit, read once a load: the load check, stream admission
/// and the cache budget all read `bytes`.
///
/// Upstream: `load_plan.zig:48  Limit`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limit {
    pub bytes: usize,
    /// 70% of RAM in GiB read as GB (179.2 at 256 GiB).
    pub default: usize,
    /// GLM_LOAD_LIMIT_GB set it.
    pub asked: bool,
    /// GLM_LOAD_LIMIT_GB asked for more than the GPU's recommended working
    /// set.
    pub capped: bool,
}

impl Limit {
    /// Where the limit came from, for the refusal and the MTP head's note.
    ///
    /// Upstream: `load_plan.zig:55  source`.
    pub fn source(&self) -> &'static str {
        if self.asked {
            "GLM_LOAD_LIMIT_GB"
        } else {
            "70% of RAM"
        }
    }
}

/// 70% of `ram`, or GLM_LOAD_LIMIT_GB's GB (`text`) up to the GPU's working
/// set; text that isn't a number is refused.
///
/// Upstream: `load_plan.zig:61  limitFor`.
pub fn limit_for(ram: u64, working_set: u64, text: Option<&str>) -> Result<Limit, BadLoadLimit> {
    let default: usize = (ram as f64 / (1u64 << 30) as f64 * 0.7 * 1e9) as usize;
    let t = (text.unwrap_or("")).trim_matches([' ', '\t']);
    if t.is_empty() {
        return Ok(Limit { bytes: default, default, asked: false, capped: false });
    }
    let gb: f64 = t.parse().map_err(|_| BadLoadLimit)?;
    if !gb.is_finite() || gb <= 0.0 {
        return Err(BadLoadLimit);
    }
    let most: f64 = std::cmp::min(ram, working_set) as f64;
    Ok(Limit {
        bytes: (gb * 1e9).min(most) as usize,
        default,
        asked: true,
        capped: gb * 1e9 > most,
    })
}

/// Upstream: `load_plan.zig:86  toGb`.
fn to_gb(bytes: usize) -> f64 {
    bytes as f64 / 1e9
}

/// This Mac's limit (RAM, GPU working set, GLM_LOAD_LIMIT_GB); past the 70%
/// default the log names the panic risk.
///
/// Upstream: `load_plan.zig:72  loadLimit` — `sysctlbyname("hw.memsize")`
/// for the RAM (zero on any failure: a zero limit refuses every load),
/// GLM_LOAD_LIMIT_GB from the environment, the same three log lines.
#[cfg(target_os = "macos")]
pub fn load_limit(device: &tensorfold_metal::Device) -> Result<Limit, BadLoadLimit> {
    let mut mem: u64 = 0;
    let mut len = std::mem::size_of::<u64>();
    // Safety: sysctlbyname writes into `mem` only when `len` matches.
    let ok = unsafe {
        libc::sysctlbyname(
            c"hw.memsize".as_ptr(),
            &mut mem as *mut u64 as *mut libc::c_void,
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if ok != 0 {
        mem = 0; // RAM unknown: a zero limit refuses every load
    }
    // upstream `std.c.getenv` spans any bytes; the port's environment is a
    // String, so non-UTF-8 values arrive lossy — both refuse the same way.
    let text: Option<String> =
        std::env::var_os("GLM_LOAD_LIMIT_GB").map(|v| v.to_string_lossy().into_owned());
    let l = match limit_for(mem, device.max_working_set(), text.as_deref()) {
        Ok(l) => l,
        Err(err) => {
            eprintln!(
                "glm: GLM_LOAD_LIMIT_GB={} is not a load limit: give a number of GB above 0, or unset it for 70% of RAM",
                text.as_deref().unwrap_or("")
            );
            return Err(err);
        }
    };
    if l.capped {
        eprintln!(
            "glm: GLM_LOAD_LIMIT_GB={} passes this GPU's recommended working set; the limit is {:.1} GB",
            text.as_deref().unwrap_or(""),
            to_gb(l.bytes)
        );
    }
    if l.bytes > l.default {
        eprintln!(
            "glm: GLM_LOAD_LIMIT_GB lets this Mac load {:.1} GB, past the default {:.1} GB (70% of RAM): a load that wires most of the RAM can stall macOS until its watchdog restarts the Mac, so run nothing else large beside it",
            to_gb(l.bytes),
            to_gb(l.default)
        );
    }
    Ok(l)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `load_plan.zig:90  test "the load limit: 70% of RAM, or
    /// GLM_LOAD_LIMIT_GB up to the GPU's working set; bad text refused"`.
    #[test]
    fn the_load_limit() {
        let ram: u64 = 256 << 30;
        let ws: u64 = 239_000_000_000;
        let default = limit_for(ram, ws, None).unwrap();
        assert_eq!(179_200_000_000, default.bytes);
        assert!(!default.asked && "70% of RAM" == default.source());
        assert_eq!(default, limit_for(ram, ws, Some(" ")).unwrap());
        let lower = limit_for(ram, ws, Some("40")).unwrap();
        assert!(lower.asked && lower.bytes == 40_000_000_000 && lower.bytes <= lower.default);
        assert_eq!(183_500_000_000, limit_for(ram, ws, Some("183.5")).unwrap().bytes);
        let past = limit_for(ram, ws, Some(" 210 ")).unwrap();
        assert!(past.bytes == 210_000_000_000 && past.bytes > past.default && !past.capped);
        assert!(past.bytes > (ram as f64 * 0.7) as usize); // past 70% of the RAM's bytes too
        let most = limit_for(ram, ws, Some("1000")).unwrap();
        assert!(most.bytes == ws as usize && most.capped && "GLM_LOAD_LIMIT_GB" == most.source());
        for bad in ["abc", "0", "-5", "nan", "inf", "1e400", "12GB"] {
            assert_eq!(Err(BadLoadLimit), limit_for(ram, ws, Some(bad)));
        }
        assert_eq!(0, limit_for(0, ws, Some("100")).unwrap().bytes); // RAM unknown: nothing loads
    }

    /// The port's own live gate: the checkpoint identity over a real file —
    /// the digest of a fixed config against a written index, and that the
    /// digest changes when either half does (the peer-matching property).
    #[test]
    fn the_checkpoint_identity_hashes_both_halves() {
        let dir = std::env::temp_dir().join(format!("glm-modelhash-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("model.safetensors.index.json");
        std::fs::write(&path, br#"{"the": "index", "bytes": [1, 2, 3]}"#).unwrap();
        let a = model_hash(dir.to_str().unwrap(), b"config text").unwrap();
        let b = model_hash(dir.to_str().unwrap(), b"config text").unwrap();
        assert_eq!(a, b); // idempotent
        let other_config = model_hash(dir.to_str().unwrap(), b"other config").unwrap();
        assert_ne!(a, other_config);
        std::fs::write(&path, br#"{"the": "index", "bytes": [1, 2, 4]}"#).unwrap();
        let other_index = model_hash(dir.to_str().unwrap(), b"config text").unwrap();
        assert_ne!(a, other_index);
        // and a pinned one-shot digest of the two halves through the same
        // hasher, exactly the way modelHash streams them
        let mut h = Wyhash::init(0x0047_4c4d);
        h.update(b"config text");
        h.update(br#"{"the": "index", "bytes": [1, 2, 4]}"#);
        assert_eq!(h.final_(), other_index);
        std::fs::remove_dir_all(&dir).ok();
    }
}
