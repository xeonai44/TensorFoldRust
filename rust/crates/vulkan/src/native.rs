//! The native Vulkan host's pure flag refusals and context window rules.
//!
//! Port of `zig/src/native/vulkan.zig` (279 lines): `backends`, `serves`,
//! `families`, `refused` and `contextFor` plus the model-bound opens' shared
//! constants. The Zig host's `open` (device and lane host) is not ported here.

/// Every backend name the native server registers for Vulkan.
///
/// Upstream: `vulkan.zig:12  pub const backends`.
pub const BACKENDS: &[&str] = &["vulkan"];
/// The serve flag that selects this backend.
///
/// Upstream: `vulkan.zig:13  pub const serves`.
pub const SERVES: &[&str] = &["--backend=vulkan"];
/// The one model type and format the Vulkan engine serves.
///
/// Upstream: `vulkan.zig:14  pub const families`.
pub const FAMILIES: &[(&str, &[&str])] = &[("qwen3_5", &["mlx-q4g64"])];

/// The most visible keys the Vulkan attention arm holds.
///
/// Upstream: `zig/src/families/qwen3_5/backend/vulkan/state.zig:19
/// pub const max_capacity`.
pub const MAX_CAPACITY: usize = 7168;

/// The serve options `refused` and `context_for` read (upstream's `api.Open`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct OpenFlags {
    pub context: Option<i64>,
    pub tp: u32,
    pub drafter: bool,
    pub speed_up: bool,
    pub kv8: bool,
    pub prompt_int8: bool,
    pub learn: bool,
    pub slide: bool,
    pub vision: bool,
    pub loops: bool,
    pub mtp_drafts: bool,
    pub mtp_confidence: bool,
    pub prompt_cache_gib: Option<f64>,
    pub prompt_cache_over_cap: bool,
    pub keep: Option<i64>,
    pub device: Option<u32>,
    pub cfg_enabled: bool,
    pub cfg_batched: bool,
}

/// A flags' default with `tp = 1` (upstream's `api.Open` defaults).
impl OpenFlags {
    #[must_use]
    pub fn new() -> OpenFlags {
        OpenFlags {
            tp: 1,
            ..OpenFlags::default()
        }
    }
}

/// Flags no family on this engine serves, refused before any device work;
/// `None` when the options may open.
///
/// Upstream: `vulkan.zig:33  pub fn refused`.
#[must_use]
pub fn refused(o: &OpenFlags) -> Option<&'static str> {
    if o.tp != 1 {
        return Some("the Vulkan engine has no tensor-parallel ranks: serve without --tp");
    }
    if o.drafter {
        return Some("--drafter loads a DFlash2 drafter; the Vulkan engine drafts with no head: serve without --drafter");
    }
    if o.speed_up {
        return Some("--speed-up links two Macs: serve without --speed-up on Vulkan");
    }
    if o.kv8 {
        return Some("--kv-cache fp8: the Vulkan engine keeps bf16 caches; serve without it");
    }
    if o.prompt_int8 {
        return Some("--prompt-precision int8: the Vulkan engine's prompt matmuls take bf16 inputs; serve without it");
    }
    if o.learn {
        return Some("--learn keeps learned prompt states for the Mac engines; the Vulkan engine keeps none: serve without --learn");
    }
    if o.slide {
        return Some("--slide learns into the served weights on Metal; the Vulkan engine has no learner: serve without --slide");
    }
    if o.vision {
        return Some("--vision: the Vulkan engine reads no images; serve it without --vision");
    }
    if o.loops {
        return Some("--loops sets a looped model's recurrent passes (Dory's): the Vulkan engine has none; serve without it");
    }
    if o.mtp_drafts {
        return Some("--mtp-drafts: the Vulkan engine drafts with no head; serve without --mtp-drafts");
    }
    if o.mtp_confidence {
        return Some("--mtp-confidence tunes a draft head, and the Vulkan engine has none: serve without --mtp-confidence");
    }
    if o.prompt_cache_gib.unwrap_or(0.0) > 0.0 {
        return Some("--prompt-cache-gib keeps prompt states between requests; the Vulkan engine resets its state for every prompt: serve without it");
    }
    if o.prompt_cache_over_cap {
        return Some("--prompt-cache-over-cap lifts the Mac prompt-cache cap; the Vulkan engine keeps no prompt cache: serve without it");
    }
    if o.keep.unwrap_or(0) > 0 {
        return Some("--checkpoint-slots keeps prompt states; the Vulkan engine resets its state for every prompt: serve without --checkpoint-slots");
    }
    if o.device.is_some() {
        return Some("--device picks among several GPUs; the Vulkan engine opens its one eligible device: serve without --device");
    }
    if o.cfg_enabled || o.cfg_batched {
        return Some("--cfg-* guidance belongs to the Drama 3 speech model; the Vulkan engine reads no speech model");
    }
    None
}

/// Explicit `--context` must fit the model's window and the attention arm's
/// visible keys; by default the model window is capped at the arm's keys.
///
/// Upstream: `vulkan.zig:60  fn contextFor`.
///
/// # Errors
/// The refusal message: `--context` is not positive, past the model's window
/// or past [`MAX_CAPACITY`], or no native window was given.
pub fn context_for(o: &OpenFlags, native: i64) -> Result<usize, String> {
    if let Some(asked) = o.context {
        if asked < 1 {
            return Err(format!("--context {asked}: give a positive token count"));
        }
        if native > 0 && asked > native {
            return Err(format!(
                "--context {asked} exceeds this model's {native}-token window"
            ));
        }
        if asked > MAX_CAPACITY as i64 {
            return Err(format!(
                "--context {asked}: the Vulkan attention arm sees at most {MAX_CAPACITY} visible keys; serve with --context {MAX_CAPACITY} or less"
            ));
        }
        return Ok(asked as usize);
    }
    if native < 1 {
        return Err(
            "the checkpoint's config.json names no context window; give --context as a positive token count".to_string(),
        );
    }
    Ok(native.min(MAX_CAPACITY as i64) as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `vulkan.zig` "the registry names qwen3_5 over mlx-q4g64 on
    /// the vulkan backend".
    #[test]
    fn registry_names_qwen3_5_over_mlx_q4g64_on_the_vulkan_backend() {
        assert_eq!(BACKENDS.len(), 1);
        assert_eq!(BACKENDS[0], "vulkan");
        assert_eq!(FAMILIES[0].0, "qwen3_5");
        assert_eq!(FAMILIES[0].1.len(), 1);
        assert_eq!(FAMILIES[0].1[0], "mlx-q4g64");
        for s in SERVES {
            assert_ne!(*s, "--backend=rocm");
        }
        assert!(SERVES.contains(&"--backend=vulkan"));
    }

    /// Upstream: `vulkan.zig` "flags nothing on this engine serves are
    /// refused, not ignored".
    #[test]
    fn flags_nothing_on_this_engine_serves_are_refused_not_ignored() {
        let base = OpenFlags::new();
        assert_eq!(refused(&base), None);
        let cases: [(&OpenFlags, &str); 16] = [
            (&OpenFlags { tp: 2, ..base.clone() }, "the Vulkan engine has no tensor-parallel ranks"),
            (&OpenFlags { drafter: true, ..base.clone() }, "--drafter"),
            (&OpenFlags { speed_up: true, ..base.clone() }, "--speed-up"),
            (&OpenFlags { kv8: true, ..base.clone() }, "--kv-cache fp8"),
            (&OpenFlags { prompt_int8: true, ..base.clone() }, "--prompt-precision int8"),
            (&OpenFlags { learn: true, ..base.clone() }, "--learn"),
            (&OpenFlags { slide: true, ..base.clone() }, "--slide"),
            (&OpenFlags { vision: true, ..base.clone() }, "--vision"),
            (&OpenFlags { loops: true, ..base.clone() }, "--loops"),
            (&OpenFlags { mtp_drafts: true, ..base.clone() }, "--mtp-drafts"),
            (&OpenFlags { mtp_confidence: true, ..base.clone() }, "--mtp-confidence"),
            (&OpenFlags { prompt_cache_gib: Some(4.0), ..base.clone() }, "--prompt-cache-gib"),
            (&OpenFlags { prompt_cache_over_cap: true, ..base.clone() }, "--prompt-cache-over-cap"),
            (&OpenFlags { keep: Some(2), ..base.clone() }, "--checkpoint-slots"),
            (&OpenFlags { device: Some(1), ..base.clone() }, "--device"),
            (&OpenFlags { cfg_enabled: true, ..base.clone() }, "--cfg-*"),
        ];
        for (o, want) in cases {
            let got = refused(o).unwrap_or("");
            assert!(got.starts_with(want), "{got:?} should start with {want:?}");
        }
        assert_eq!(refused(&OpenFlags { prompt_cache_gib: Some(0.0), ..base }), None);
    }

    /// Upstream: `vulkan.zig` "the context window clamps to the model's own and
    /// the arm's visible keys".
    #[test]
    fn context_window_clamps_to_the_models_own_and_the_arms_visible_keys() {
        assert_eq!(
            context_for(&OpenFlags { context: Some(256), ..OpenFlags::new() }, 4096),
            Ok(256)
        );
        assert_eq!(context_for(&OpenFlags::new(), 4096), Ok(4096));
        assert_eq!(
            context_for(&OpenFlags { context: Some(MAX_CAPACITY as i64), ..OpenFlags::new() }, 0),
            Ok(MAX_CAPACITY)
        );
        assert!(context_for(&OpenFlags { context: Some(8000), ..OpenFlags::new() }, 4096).is_err());
        assert!(context_for(&OpenFlags::new(), 0).is_err());
        assert!(
            context_for(
                &OpenFlags { context: Some(MAX_CAPACITY as i64 + 1), ..OpenFlags::new() },
                0
            )
            .is_err()
        );
    }

    /// Upstream: `vulkan.zig` "the pinned checkpoint's wide native window clamps
    /// by default, and an explicit over-cap ask is refused".
    #[test]
    fn pinned_checkpoints_wide_native_window_clamps_by_default_and_an_explicit_over_cap_ask_is_refused() {
        // config.json names 262144 (the pinned checkpoint's): a default open serves the arm's 7168.
        assert_eq!(context_for(&OpenFlags::new(), 262_144), Ok(MAX_CAPACITY));
        assert!(context_for(&OpenFlags { context: Some(262_144), ..OpenFlags::new() }, 262_144).is_err());
    }
}
