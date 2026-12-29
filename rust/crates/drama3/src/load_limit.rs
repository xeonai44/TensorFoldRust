//! The one-Mac load ceiling for Drama 3: 70% of RAM, or DRAMA_LOAD_LIMIT_GB up to the GPU's working set.
//!
//! Port of `zig/src/families/drama3/metal/load_limit.zig` (166 lines) and its
//! two inline walks (`:106`, `:123`). Host-only despite the `metal/` upstream
//! directory: the device is the [`WorkingSet`] seam, and RAM comes from the
//! core's safe machine reading (`tensorfold_core::platform::machine::detect`).

use std::path::Path;

use tensorfold_core::{Checkpoint, DType};

use crate::config::{
    self, CONV_CHANNELS, Config, HEAD_DIM, KV_HEADS, LIN_DIM, LIN_V_HEADS, TOWER_LAYERS,
};

/// The row buffers, the codec and the frames the load holds beside the weights and the caches.
pub const MARGIN: u64 = 64 << 20;

/// The load-limit refusals and the plan's config/checkpoint failures.
#[derive(Debug)]
pub enum Error {
    BadLoadLimit,
    OverMemoryLimit,
    BadStateCount,
    Config(config::Error),
    Checkpoint(tensorfold_core::CheckpointOpenError),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::BadLoadLimit => f.write_str("BadLoadLimit"),
            Error::OverMemoryLimit => f.write_str("OverMemoryLimit"),
            Error::BadStateCount => f.write_str("BadStateCount"),
            Error::Config(e) => write!(f, "config: {e}"),
            Error::Checkpoint(e) => write!(f, "checkpoint: {e}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<config::Error> for Error {
    fn from(e: config::Error) -> Error {
        Error::Config(e)
    }
}

impl From<tensorfold_core::CheckpointOpenError> for Error {
    fn from(e: tensorfold_core::CheckpointOpenError) -> Error {
        Error::Checkpoint(e)
    }
}

/// The device's recommended working set (upstream `mtl.Device.maxWorkingSet`).
pub trait WorkingSet {
    fn max_working_set(&self) -> u64;
}

/// Upstream: `load_limit.zig:10  pub const Limit`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Limit {
    pub bytes: usize,
    /// 70% of RAM in GiB read as GB (179.2 at 256 GiB)
    pub default: usize,
    /// DRAMA_LOAD_LIMIT_GB set it
    pub asked: bool,
    /// DRAMA_LOAD_LIMIT_GB asked for more than the GPU's recommended working set
    pub capped: bool,
}

impl Limit {
    /// Where the limit came from, for the refusal.
    ///
    /// Upstream: `load_limit.zig:17  pub fn source`.
    pub fn source(&self) -> &'static str {
        if self.asked {
            "DRAMA_LOAD_LIMIT_GB"
        } else {
            "70% of RAM"
        }
    }
}

/// 70% of `ram`, or DRAMA_LOAD_LIMIT_GB's GB (`text`) up to the GPU's working set; text that isn't a number is refused.
///
/// Upstream: `load_limit.zig:23  pub fn limitFor`.
pub fn limit_for(ram: u64, working_set: u64, text: Option<&str>) -> Result<Limit, Error> {
    let default = (ram as f64 / f64::from(1u32 << 30) * 0.7 * 1e9) as usize;
    let t = text.unwrap_or("").trim_matches(|c| c == ' ' || c == '\t');
    if t.is_empty() {
        return Ok(Limit {
            bytes: default,
            default,
            asked: false,
            capped: false,
        });
    }
    let gb: f64 = t.parse().map_err(|_| Error::BadLoadLimit)?;
    if !gb.is_finite() || gb <= 0.0 {
        return Err(Error::BadLoadLimit);
    }
    let most = ram.min(working_set) as f64;
    let cap = gb * 1e9;
    Ok(Limit {
        bytes: cap.min(most) as usize,
        default,
        asked: true,
        capped: cap > most,
    })
}

fn to_gb(bytes: u64) -> f64 {
    bytes as f64 / 1e9
}

/// This Mac's limit (RAM, GPU working set, DRAMA_LOAD_LIMIT_GB); past the 70%
/// default the log names the panic risk.
///
/// Labelled adaptation: upstream reads `hw.memsize` through `sysctlbyname` and
/// takes a `mtl.Device`; the port reads the core's safe machine memory and
/// takes any [`WorkingSet`] device, with the same diagnostics on stderr.
pub fn load_limit<D: WorkingSet>(device: &D) -> Result<Limit, Error> {
    let ram = tensorfold_core::platform::machine::detect().memory;
    let text = std::env::var("DRAMA_LOAD_LIMIT_GB").ok();
    let l = limit_for(ram, device.max_working_set(), text.as_deref()).map_err(|_| {
        eprintln!(
            "drama3: DRAMA_LOAD_LIMIT_GB={} is not a load limit: give a number of GB above 0, or unset it for 70% of RAM",
            text.as_deref().unwrap_or("")
        );
        Error::BadLoadLimit
    })?;
    if l.capped {
        eprintln!(
            "drama3: DRAMA_LOAD_LIMIT_GB={} passes this GPU's recommended working set; the limit is {:.1} GB",
            text.as_deref().unwrap_or(""),
            to_gb(l.bytes as u64)
        );
    }
    if l.bytes > l.default {
        eprintln!(
            "drama3: DRAMA_LOAD_LIMIT_GB lets this Mac load {:.1} GB, past the default {:.1} GB (70% of RAM): a load that wires most of the RAM can stall macOS until its watchdog restarts the Mac, so run nothing else large beside it",
            to_gb(l.bytes as u64),
            to_gb(l.default as u64)
        );
    }
    Ok(l)
}

/// The caches a load holds: the KV cache of every full-attention layer and the tower's, and the linear state.
///
/// Upstream: `load_limit.zig:49  pub fn cacheBytes`.
pub fn cache_bytes(c: &Config, context: u32) -> u64 {
    let kvb = u64::from(context) * KV_HEADS as u64 * HEAD_DIM as u64 * 2;
    let mut full = 0u64;
    let mut gdn = 0u64;
    for &f in &c.full_attention {
        if f {
            full += 1;
        } else {
            gdn += 1;
        }
    }
    let kv = (full + TOWER_LAYERS as u64) * 2 * kvb;
    let state = gdn
        * (CONV_CHANNELS as u64 * 3 * 2 + LIN_V_HEADS as u64 * LIN_DIM as u64 * LIN_DIM as u64 * 4);
    kv + state + MARGIN
}

/// The bytes a load needs: the checkpoint's tensors (read in place, the bf16 ones copied too) and the caches.
///
/// Upstream: `load_limit.zig:62  pub fn planBytes`.
pub fn plan_bytes(dir: &str, context: u32) -> Result<u64, Error> {
    plan_bytes_states(dir, context, 1)
}

/// Upstream: `load_limit.zig:66  pub fn planBytesStates`.
///
/// Labelled adaptation: the core `Checkpoint::open` replaces drama3's
/// `shards.Shards.open` (both map the checkpoint's safetensors headers); the
/// entry byte spans are `start..end` in the core entry.
pub fn plan_bytes_states(dir: &str, context: u32, states: u32) -> Result<u64, Error> {
    if states == 0 {
        return Err(Error::BadStateCount);
    }
    let c = Config::load(dir)?;
    let shards = Checkpoint::open(Path::new(dir))?;
    let mut resident: u64 = 0;
    for (_, e) in shards.entries() {
        let bytes = (e.end - e.start) as u64;
        resident += bytes;
        if e.dtype == DType::BF16 {
            resident += bytes;
        }
    }
    Ok(resident + cache_bytes(&c, context) * u64::from(states))
}

/// A plan past the limit is refused before a weight is read.
///
/// Upstream: `load_limit.zig:81  pub fn admitUnder`.
pub fn admit_under(plan: u64, limit: Limit) -> Result<(), Error> {
    if plan > limit.bytes as u64 {
        return Err(Error::OverMemoryLimit);
    }
    Ok(())
}

/// This Mac's ceiling and the load's plan: a load that does not fit is refused before a weight is read.
///
/// Upstream: `load_limit.zig:86  pub fn admit`.
pub fn admit<D: WorkingSet>(dir: &str, context: u32, device: &D) -> Result<(), Error> {
    admit_states(dir, context, 1, device)
}

/// Independent guidance/serving states share weights, but each owns its caches and row scratch.
///
/// Upstream: `load_limit.zig:91  pub fn admitStates`.
pub fn admit_states<D: WorkingSet>(
    dir: &str,
    context: u32,
    states: u32,
    device: &D,
) -> Result<(), Error> {
    let limit = load_limit(device)?;
    let plan = plan_bytes_states(dir, context, states)?;
    if plan > limit.bytes as u64 {
        eprintln!(
            "drama3: {:.1} GB of weights and caches pass this Mac's {:.1} GB load limit ({}); free memory, or set DRAMA_LOAD_LIMIT_GB (past 70% of RAM a load risks a watchdog panic)",
            to_gb(plan),
            to_gb(limit.bytes as u64),
            limit.source()
        );
        return Err(Error::OverMemoryLimit);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Mirrors `load_limit.zig:106`.
    #[test]
    fn the_drama3_load_limit_is_70_percent_of_ram_or_drama_load_limit_gb_up_to_the_gpus_working_set()
     {
        let ram: u64 = 256 << 30;
        let ws: u64 = 239_000_000_000;
        let default = limit_for(ram, ws, None).unwrap();
        assert_eq!(default.bytes, 179_200_000_000);
        assert!(!default.asked && default.source() == "70% of RAM");
        let asked = limit_for(ram, ws, Some("10")).unwrap();
        assert_eq!(asked.bytes, 10_000_000_000);
        assert!(asked.asked && asked.source() == "DRAMA_LOAD_LIMIT_GB");
        let capped = limit_for(ram, ws, Some("1000")).unwrap();
        assert_eq!(capped.bytes, 239_000_000_000);
        assert!(capped.capped);
        assert!(matches!(
            limit_for(ram, ws, Some("x")),
            Err(Error::BadLoadLimit)
        ));
        assert!(matches!(
            limit_for(ram, ws, Some("0")),
            Err(Error::BadLoadLimit)
        ));
        assert!(matches!(
            limit_for(ram, ws, Some("-1")),
            Err(Error::BadLoadLimit)
        ));
    }

    fn temp_dir() -> std::path::PathBuf {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "tf-drama3-load-limit-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Mirrors `load_limit.zig:123`.
    #[test]
    fn the_drama3_plan_counts_the_checkpoints_tensors_and_its_caches_and_a_plan_past_the_limit_is_refused()
     {
        let dir = temp_dir();
        fs::write(dir.join("config.json"), CONFIG_TEXT).unwrap();
        fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"model.embed_tokens.weight":"model-00001-of-00001.safetensors"}}"#,
        )
        .unwrap();
        let header =
            r#"{"model.embed_tokens.weight":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}"#;
        let mut shard = Vec::new();
        shard.extend_from_slice(&(header.len() as u64).to_le_bytes());
        shard.extend_from_slice(header.as_bytes());
        shard.extend_from_slice(&[0u8; 4]);
        fs::write(dir.join("model-00001-of-00001.safetensors"), &shard).unwrap();
        let dir_text = dir.to_str().unwrap().to_string();
        let result = std::panic::catch_unwind(|| {
            let plan = plan_bytes(&dir_text, 8192).unwrap();
            let c = Config::parse(CONFIG_TEXT).unwrap();
            // the tensor's 4 bytes are counted twice (the mapped pages and the device copy) beside the caches
            assert_eq!(plan, cache_bytes(&c, 8192) + 8);
            assert!(matches!(
                admit_under(
                    plan,
                    Limit {
                        bytes: (plan - 1) as usize,
                        default: 1,
                        asked: false,
                        capped: false,
                    }
                ),
                Err(Error::OverMemoryLimit)
            ));
            assert!(
                admit_under(
                    plan,
                    Limit {
                        bytes: plan as usize,
                        default: 1,
                        asked: false,
                        capped: false,
                    }
                )
                .is_ok()
            );
        });
        let _ = fs::remove_dir_all(&dir);
        result.unwrap();
    }

    const CONFIG_TEXT: &str = r#"{"eos_token_id": 248046, "pad_token_id": 248044, "semantic_start_token_id": 248099,
 "semantic_end_token_id": 252194, "audio_pad_token_id": 248076,
 "text_config": {"hidden_size": 2048, "num_hidden_layers": 40, "vocab_size": 252288,
  "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256, "num_experts": 256,
  "num_experts_per_tok": 8, "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512,
  "linear_num_key_heads": 16, "linear_num_value_heads": 32, "linear_key_head_dim": 128,
  "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
  "layer_types": ["linear_attention","linear_attention","linear_attention","full_attention",
   "linear_attention","linear_attention","linear_attention","full_attention",
   "linear_attention","linear_attention","linear_attention","full_attention",
   "linear_attention","linear_attention","linear_attention","full_attention",
   "linear_attention","linear_attention","linear_attention","full_attention",
   "linear_attention","linear_attention","linear_attention","full_attention",
   "linear_attention","linear_attention","linear_attention","full_attention",
   "linear_attention","linear_attention","linear_attention","full_attention",
   "linear_attention","linear_attention","linear_attention","full_attention",
   "linear_attention","linear_attention","linear_attention","full_attention"]},
 "audio_decoder_config": {"dim": 2048, "n_head": 16, "n_local_heads": 2, "head_dim": 256,
  "intermediate_size": 6144, "num_codebooks": 10, "vocab_size": 4096, "shared_enrichment_layers": 4,
  "vq_backbone_codebooks": 1, "rotary_interleaved": true}}"#;
}
