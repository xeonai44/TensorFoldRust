//! Rank 0 keeps MTP prices and each drafter's expert forms by window width
//! per build and timing identity.
//!
//! Port of `zig/src/families/glm/cuda_lane_costs.zig` (402 lines): the pure
//! host half — [`Table`], `table`, `usable`, `tableFor`, `reuses`,
//! `pinnedForm`, `untimed`, `named`, `words`, the startup lines and the
//! `keyShape` identity (`:34-183`) — and all five inline walks (`:261`,
//! `:319`, `:330`, `:352`, `:392`). [`Kept`] is reused from
//! [`crate::cuda_lane_cost_measure`] (upstream `measurements.Kept`).
//!
//! Labelled adaptations:
//! - `Table.window` is `[tensorfold_lanes::Cost; WINDOW_ROWS]` where
//!   `Cost` is upstream `lanes.config.Cost` (`{ width, ms }`) and
//!   `WINDOW_ROWS` is `cuda_pages::WINDOW_ROWS` (upstream `fw.window_rows`).
//! - `words` returns an owned `String` instead of writing into a caller
//!   buffer; the three startup lines are formatting functions returning
//!   `String` (upstream `std.log.info` with a comptime format). `report`
//!   returns the line instead of logging it.
//! - `keyShape` takes [`KeyFacts`] (the host fields of `engine.Engine` it
//!   reads: `settings`, `checkpoint_digest`, `share.world`, `drafter`,
//!   `m.experts.nvfp4.warps`, `m.mm.pdl`, `m.dsel`, `m.experts.wide_tile`)
//!   and an injected NCCL-environment lookup, and returns an owned `String`
//!   with the upstream 512-byte cap enforced as [`KeyShapeError::TooLong`].
//!   `cacheShape`'s warning log is omitted (it returns `None`).
//! - `untimed` takes the [`Leader`] trait (`expertForm`/`idle`) instead of
//!   Zig's `anytype` and omits the info log (the returned line is available
//!   through [`untimed_line`]).
//! - `pinnedForm` reads the shared environment registry in its Rust type
//!   (`Option<u64>` with `classic` = 0, `factored` = 1); [`pinned_form_with`]
//!   is the injectable form.
//! - The cache walk uses safe explicit-root helpers [`save_at`]/[`load_at`]
//!   with the shared cache envelope (`TFWC2\n` + the `Kept` fields in
//!   little-endian order) instead of `cost_cache.saveAt`/`loadAt`, which
//!   the Rust `cost_cache` does not carry.
//!
//! Exact device blockers (unported, host seam only):
//! - `price` (`:60`): needs the CUDA driver (`cuda.Context`), the CUDA
//!   engine's `follow.Leader` (`expertForm`, `idle`, `release`, `bind`,
//!   `beginOn`, `prefill`, `verify`, `keep`, `draft`, `block`) and its
//!   `Scratch` stream/timing loop (`:184-259`), the core tokenizer
//!   (`core.tokenizer.loadTokenizer`), `lanes.cost_rule.drifted/again`, and
//!   `lanes.cost_cache.key/load/save/referenceKey` over the real executable.
//!   None of the CUDA device engine (`cuda_engine.zig`), tokenizer loader,
//!   or device cache orchestration is ported in this crate (GLM's Rust
//!   `Engine` is the Metal engine); the `Scratch` structure and the
//!   `Windows` adapter therefore have no host consumer here.
//! - `keyParts` (`:154`): needs `cuda.Context.capability()`, `.d.version()`
//!   and `.name()`; its pure part (`keyShape` + `cacheShape`) is ported.

use std::path::Path;

use tensorfold_core::environment;
use tensorfold_core::environment_read;
use tensorfold_lanes::Cost;

use crate::cuda_lane_cost_measure::{self as measurements, Kept};
use crate::cuda_pages::WINDOW_ROWS;

/// Timed widths, with straight-line prices between adjacent measurements.
///
/// Upstream: `cuda_lane_costs.zig:16  pub const widths`.
pub const WIDTHS: [u32; 10] = measurements::WIDTHS;

/// The text's tokens before the timed windows.
///
/// Upstream: `cuda_lane_costs.zig:18  const prefix`.
pub const PREFIX: usize = 16;
/// Rows a scratch sequence runs at most before it begins again, within one
/// KV page or two.
///
/// Upstream: `cuda_lane_costs.zig:20  const room`.
pub const ROOM: usize = 512;

const _: () = assert!(WIDTHS[0] == 1 && WIDTHS[WIDTHS.len() - 1] == WINDOW_ROWS as u32);

/// What the lane core prices by: a window's ms at every width and one
/// draft's.
///
/// Upstream: `cuda_lane_costs.zig:28  pub const Table`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Table {
    pub window: [Cost; WINDOW_ROWS],
    pub step_ms: f64,
}

/// Every width's ms, straight between the timed ones and never falling as
/// rows grow.
///
/// Upstream: `cuda_lane_costs.zig:34  pub fn table`.
#[must_use]
pub fn table(k: Kept) -> Table {
    let mut window = [Cost { width: 0, ms: 0.0 }; WINDOW_ROWS];
    let mut seg: usize = 0;
    let mut last: f64 = 0.0;
    for (w, c) in (1..=WINDOW_ROWS).zip(window.iter_mut()) {
        while seg + 1 < WIDTHS.len() && (WIDTHS[seg + 1] as usize) < w {
            seg += 1;
        }
        let lo = WIDTHS[seg] as f64;
        let hi = WIDTHS[seg + 1] as f64;
        let at = (w as f64 - lo) / (hi - lo);
        last = last.max(k.ms[seg] + at * (k.ms[seg + 1] - k.ms[seg]));
        *c = Cost {
            width: w as u32,
            ms: last,
        };
    }
    Table {
        window,
        step_ms: k.step_ms,
    }
}

/// Whether a table read back holds prices at all.
///
/// Upstream: `cuda_lane_costs.zig:50  pub fn usable`.
#[must_use]
pub fn usable(k: Kept) -> bool {
    measurements::reusable(k, false)
}

/// DFlash2 retains its seed prices; only MTP publishes a measured table to
/// the lane core.
///
/// Upstream: `cuda_lane_costs.zig:55  pub fn tableFor`.
#[must_use]
pub fn table_for(k: Kept, block: bool) -> Option<Table> {
    if block { None } else { Some(table(k)) }
}

/// A kept record stands for this load when it holds prices and, under a
/// named form, was kept at that form.
///
/// Upstream: `cuda_lane_costs.zig:96  fn reuses`.
#[must_use]
pub fn reuses(kept: Kept, block: bool, pin: Option<bool>) -> bool {
    measurements::reusable(kept, block)
        && match pin {
            None => true,
            Some(f) => kept.fact == measurements::every(f),
        }
}

/// TF_GLM_EXPERT_FORM on rank 0, which chooses every rank's form: null
/// races classic and factored, else the one named.
///
/// Upstream: `cuda_lane_costs.zig:101  fn pinnedForm`.
///
/// # Errors
/// [`environment::Error`] for a value the registry row does not take.
pub fn pinned_form() -> Result<Option<bool>, environment::Error> {
    let raw = environment_read::raw_text("TF_GLM_EXPERT_FORM");
    pinned_form_with(raw.as_deref())
}

/// [`pinned_form`] from injected raw text.
///
/// # Errors
/// [`environment::Error`] for a value the registry row does not take.
pub fn pinned_form_with(raw: Option<&str>) -> Result<Option<bool>, environment::Error> {
    let i = environment_read::value::<Option<u64>>("TF_GLM_EXPERT_FORM", raw, None)?;
    Ok(i.map(|i| i == 1))
}

/// The stream-side calls `untimed` makes (upstream's `anytype x`).
pub trait Leader {
    type Error;
    fn expert_form(&mut self, forms: u64) -> Result<(), Self::Error>;
    fn idle(&mut self) -> Result<(), Self::Error>;
}

/// A load that times nothing still sends a named form to every rank;
/// unnamed, the forms stay classic.
///
/// Upstream: `cuda_lane_costs.zig:107  fn untimed`.
///
/// # Errors
/// The leader's own error from `expert_form`/`idle`.
pub fn untimed<L: Leader>(x: &mut L, pin: Option<bool>) -> Result<Option<Table>, L::Error> {
    let Some(f) = pin else {
        return Ok(None);
    };
    x.expert_form(measurements::rows(measurements::every(f)))?;
    x.idle()?;
    Ok(None)
}

/// The startup window line; a named form puts ` (TF_GLM_EXPERT_FORM)` right
/// after the form's word.
///
/// Upstream: `cuda_lane_costs.zig:116  const window_line`.
#[must_use]
pub fn window_line(
    how: &str,
    ms1: f64,
    ms4: f64,
    ms32: f64,
    step_ms: f64,
    form: &str,
    named_suffix: &str,
) -> String {
    format!(
        "glm: windows ({how}): {ms1:.2} ms at 1 row, {ms4:.2} at 4, {ms32:.2} at 32, a draft {step_ms:.2} ms; experts {form}{named_suffix}"
    )
}

/// Upstream: `cuda_lane_costs.zig:117  const form_line`.
#[must_use]
pub fn form_line(how: &str, form: &str, named_suffix: &str) -> String {
    format!(
        "glm: expert form ({how}): {form}{named_suffix}; DFlash2 keeps its seed window and step prices"
    )
}

/// Upstream: `cuda_lane_costs.zig:118  const untimed_line`.
#[must_use]
pub fn untimed_line(form: &str) -> String {
    format!("glm: expert form (untimed): {form} (TF_GLM_EXPERT_FORM)")
}

/// The startup line `report` logs upstream.
///
/// Upstream: `cuda_lane_costs.zig:120  fn report`.
#[must_use]
pub fn report(k: Kept, how: &str, block: bool, pinned: bool) -> String {
    let form = words(k.fact);
    if block {
        form_line(how, &form, named(pinned))
    } else {
        window_line(
            how,
            k.ms[0],
            k.ms[3],
            k.ms[WIDTHS.len() - 1],
            k.step_ms,
            &form,
            named(pinned),
        )
    }
}

/// Upstream: `cuda_lane_costs.zig:130  fn named`.
#[must_use]
pub fn named(pinned: bool) -> &'static str {
    if pinned { " (TF_GLM_EXPERT_FORM)" } else { "" }
}

/// One word when every width shares a form, else the more common form and
/// the widths where the other runs.
///
/// Upstream: `cuda_lane_costs.zig:135  fn words`.
#[must_use]
pub fn words(fact: u64) -> String {
    if fact == 0 {
        return "classic".to_owned();
    }
    if fact == measurements::ALL {
        return "factored".to_owned();
    }
    let most = fact.count_ones() as usize * 2 > WIDTHS.len();
    let other = if most {
        measurements::ALL & !fact
    } else {
        fact
    };
    let mut out = format!(
        "{}, {} at",
        if most { "factored" } else { "classic" },
        if most { "classic" } else { "factored" }
    );
    let head_len = out.len();
    let mut left = other.count_ones() as usize;
    for (i, &w) in WIDTHS.iter().enumerate() {
        if (other >> i) & 1 == 0 {
            continue;
        }
        left -= 1;
        let sep = if out.len() == head_len {
            " "
        } else if left == 0 {
            " and "
        } else {
            ", "
        };
        out.push_str(&format!("{sep}{w}"));
    }
    out.push_str(if other == 1 { " row" } else { " rows" });
    out
}

/// The host fields of the CUDA engine's `Engine` that `keyShape` reads.
///
/// Upstream: `cuda_lane_costs.zig:168-181  fn keyShape` over
/// `engine.Engine` (`e.settings`, `e.checkpoint_digest`, `e.share.world`,
/// `e.drafter`, `e.m.experts.nvfp4.warps`, `e.m.experts.wide_tile`,
/// `e.m.mm.pdl`, `e.m.dsel`).
#[derive(Clone, Debug, PartialEq)]
pub struct KeyFacts {
    pub settings: crate::cuda_ranks::Settings,
    pub checkpoint_digest: [u8; 32],
    pub world: usize,
    pub drafter: Option<DrafterKey>,
    pub nvfp4_warps: usize,
    pub pdl: bool,
    pub dsel: bool,
    pub wide_tile: bool,
}

/// The drafter fields the key reads (`dflash.Drafter`'s `bits` and
/// `checkpoint_digest`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DrafterKey {
    pub bits: u8,
    pub checkpoint_digest: [u8; 32],
}

/// Why an identity could not be written into its 512-byte shape buffer.
///
/// Upstream: `keyShape`'s `bufPrint` `error.NoSpaceLeft`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyShapeError {
    TooLong,
}

impl std::fmt::Display for KeyShapeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("NoSpaceLeft")
    }
}

impl std::error::Error for KeyShapeError {}

/// Cache identity: the GPU and driver, this checkpoint and drafter, the
/// settings a window's time follows, a named form.
///
/// Upstream: `cuda_lane_costs.zig:168  fn keyShape`.
///
/// # Errors
/// [`KeyShapeError::TooLong`] when the formatted identity exceeds the
/// upstream 512-byte buffer.
pub fn key_shape(
    facts: &KeyFacts,
    sm: usize,
    driver: i32,
    pin: Option<bool>,
) -> Result<String, KeyShapeError> {
    key_shape_with(facts, sm, driver, pin, |name| std::env::var(name).ok())
}

/// [`key_shape`] with an injected `sys.getenv` lookup for the three NCCL
/// strings.
///
/// # Errors
/// [`KeyShapeError::TooLong`] when the formatted identity exceeds the
/// upstream 512-byte buffer.
pub fn key_shape_with<E: Fn(&str) -> Option<String>>(
    facts: &KeyFacts,
    sm: usize,
    driver: i32,
    pin: Option<bool>,
    env: E,
) -> Result<String, KeyShapeError> {
    let set = &facts.settings;
    let hex = hex_lower(&facts.checkpoint_digest);
    let draft_digest = facts
        .drafter
        .as_ref()
        .map_or([0u8; 32], |d| d.checkpoint_digest);
    let draft_hex = hex_lower(&draft_digest);
    let tail: &str = match pin {
        Some(true) => " form factored",
        Some(false) => " form classic",
        None => "",
    };
    let p2p = env("NCCL_P2P_LEVEL");
    let min_ch = env("NCCL_MIN_NCHANNELS");
    let max_ch = env("NCCL_MAX_NCHANNELS");
    let p2p = p2p.as_deref().unwrap_or("");
    let min_ch = min_ch.as_deref().unwrap_or("");
    let max_ch = max_ch.as_deref().unwrap_or("");
    let decode = u8::from(set.gather_post) | (u8::from(set.shared_expert) << 1);
    let wide = if facts.wide_tile { " expertTile64" } else { "" };
    let out = format!(
        "sm{sm} cuda{driver} ranks{} {} drafter{}/{}/{} layers{} l2{}/{}/{}/{}/{} warps{} kda{} mm{} bits{}/{} kv8{} pages{} host{} roce{} p2p{}/{}/{} pad{} pdl{} dsel{} wide{} decode{}{}{}",
        facts.world,
        hex,
        u8::from(facts.drafter.is_some()),
        facts.drafter.as_ref().map_or(0, |d| d.bits),
        draft_hex,
        set.layers,
        u8::from(set.l2pf.on),
        u8::from(set.l2pf.named),
        set.l2pf.mb,
        set.l2pf.ctas,
        set.l2pf.pace_gbps,
        facts.nvfp4_warps,
        u8::from(set.kda_wide),
        u8::from(set.tiled),
        set.dense_bits,
        set.head_bits,
        u8::from(set.kv8),
        u8::from(set.pages),
        set.kv_host,
        u8::from(set.roce_multi),
        p2p,
        min_ch,
        max_ch,
        u8::from(set.kda_pad),
        u8::from(facts.pdl),
        u8::from(facts.dsel),
        u8::from(set.roce_wide),
        decode,
        wide,
        tail
    );
    if out.len() > 512 {
        Err(KeyShapeError::TooLong)
    } else {
        Ok(out)
    }
}

/// An oversized identity disables caching; it does not reject a valid model
/// or truncate a key.
///
/// Upstream: `cuda_lane_costs.zig:160  fn cacheShape`.
#[must_use]
pub fn cache_shape<E: Fn(&str) -> Option<String>>(
    facts: &KeyFacts,
    sm: usize,
    driver: i32,
    pin: Option<bool>,
    env: E,
) -> Option<String> {
    key_shape_with(facts, sm, driver, pin, env).ok()
}

fn hex_lower(bytes: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0xf) as usize] as char);
    }
    out
}

const CACHE_MAGIC: &[u8; 6] = b"TFWC2\n";
const KEPT_BYTES: usize = 10 * 8 + 8 + 8;

fn encode_kept(k: &Kept) -> Vec<u8> {
    let mut out = Vec::with_capacity(CACHE_MAGIC.len() + KEPT_BYTES);
    out.extend_from_slice(CACHE_MAGIC);
    for m in k.ms {
        out.extend_from_slice(&m.to_le_bytes());
    }
    out.extend_from_slice(&k.step_ms.to_le_bytes());
    out.extend_from_slice(&k.fact.to_le_bytes());
    out
}

fn decode_kept(bytes: &[u8]) -> Option<Kept> {
    if bytes.len() != CACHE_MAGIC.len() + KEPT_BYTES || &bytes[..CACHE_MAGIC.len()] != CACHE_MAGIC {
        return None;
    }
    let body = &bytes[CACHE_MAGIC.len()..];
    let mut ms = [0.0f64; WIDTHS.len()];
    for (i, m) in ms.iter_mut().enumerate() {
        *m = f64::from_le_bytes(body[i * 8..][..8].try_into().ok()?);
    }
    let step_ms = f64::from_le_bytes(body[80..88].try_into().ok()?);
    let fact = u64::from_le_bytes(body[88..96].try_into().ok()?);
    Some(Kept { ms, step_ms, fact })
}

/// Explicit-root cache write (upstream `cost_cache.saveAt`, used by
/// `cuda_lane_costs.zig:376`), safe and little-endian.
pub fn save_at(root: &Path, key: &[u8; 32], value: &Kept) {
    let path = root.join(format!("{}.bin", hex_lower(key)));
    let temp = path.with_extension(format!("{}.tmp", std::process::id()));
    let bytes = encode_kept(value);
    if std::fs::write(&temp, bytes).is_err() {
        return;
    }
    if std::fs::rename(&temp, &path).is_err() {
        let _ = std::fs::remove_file(&temp);
    }
}

/// Explicit-root cache read (upstream `cost_cache.loadAt`, used by
/// `cuda_lane_costs.zig:378`).
#[must_use]
pub fn load_at(root: &Path, key: &[u8; 32]) -> Option<Kept> {
    let path = root.join(format!("{}.bin", hex_lower(key)));
    let bytes = std::fs::read(path).ok()?;
    decode_kept(&bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_ranks::Settings;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tensorfold_lanes::cost_cache;

    fn base_facts() -> KeyFacts {
        KeyFacts {
            settings: Settings::default(),
            checkpoint_digest: [1; 32],
            world: 2,
            drafter: Some(DrafterKey {
                bits: 4,
                checkpoint_digest: [2; 32],
            }),
            nvfp4_warps: 4,
            pdl: true,
            dsel: true,
            wide_tile: false,
        }
    }

    fn temp_dir(label: &str) -> PathBuf {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "tf-glm-lane-costs-{label}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Mirrors `cuda_lane_costs.zig:261` test "GLM cost identity: the consumed
    /// key includes drafter precision and all timing knobs".
    #[test]
    fn cost_identity_includes_drafter_precision_and_all_timing_knobs() {
        let base = base_facts();
        let before = key_shape_with(&base, 121, 13000, None, |_| None).unwrap();
        for which in 0..18 {
            let mut e = base.clone();
            match which {
                0 => e.drafter.as_mut().unwrap().bits = 0,
                1 => e.drafter.as_mut().unwrap().checkpoint_digest[31] ^= 1,
                2 => e.settings.layers = 1,
                3 => e.settings.l2pf.on = false,
                4 => e.settings.l2pf.named = true,
                5 => e.settings.l2pf.mb += 1,
                6 => e.settings.l2pf.ctas += 1,
                7 => e.settings.l2pf.pace_gbps += 1,
                8 => e.nvfp4_warps = 1,
                9 => e.drafter = None,
                10 => e.checkpoint_digest[31] ^= 1,
                11 => e.settings.kda_pad = true,
                12 => e.pdl = false,
                13 => e.dsel = false,
                14 => e.settings.roce_wide = true,
                15 => e.wide_tile = true,
                16 => e.settings.gather_post = false,
                17 => e.settings.shared_expert = false,
                _ => unreachable!(),
            }
            let changed = key_shape_with(&e, 121, 13000, None, |_| None).unwrap();
            assert_ne!(before, changed, "which {which}");
        }
        // a named form only ends the identity, so the race's key stays as it was
        let classic = key_shape_with(&base, 121, 13000, Some(false), |_| None).unwrap();
        let factored = key_shape_with(&base, 121, 13000, Some(true), |_| None).unwrap();
        assert!(classic.starts_with(&before) && classic.len() > before.len());
        assert_ne!(classic, factored);
    }

    /// Mirrors `cuda_lane_costs.zig:319` test "GLM cost identity: a named
    /// form's startup line ends at (TF_GLM_EXPERT_FORM), and a raced one as
    /// it did".
    #[test]
    fn named_form_startup_line_ends_at_tf_glm_expert_form_and_raced_as_before() {
        let raced = window_line("timed", 29.73, 44.02, 130.65, 1.53, "classic", named(false));
        assert!(raced.ends_with("130.65 at 32, a draft 1.53 ms; experts classic"));
        let kept = window_line("kept", 29.73, 44.02, 130.65, 1.53, "factored", named(true));
        assert!(kept.ends_with("a draft 1.53 ms; experts factored (TF_GLM_EXPERT_FORM)"));
        let form = form_line("timed", "classic", named(true));
        assert!(
            form.starts_with("glm: expert form (timed): classic (TF_GLM_EXPERT_FORM); DFlash2")
        );
        assert_eq!(
            "glm: expert form (untimed): factored (TF_GLM_EXPERT_FORM)",
            untimed_line("factored")
        );
    }

    /// Mirrors `cuda_lane_costs.zig:330` test "GLM cost identity: a load that
    /// times nothing sends a named form to every rank once, and nothing
    /// unnamed".
    #[test]
    fn a_load_that_times_nothing_sends_a_named_form_once_and_nothing_unnamed() {
        #[derive(Default)]
        struct MockLeader {
            form: Option<u64>,
            sent: usize,
            idles: usize,
        }
        impl Leader for MockLeader {
            type Error = ();
            fn expert_form(&mut self, forms: u64) -> Result<(), ()> {
                self.form = Some(forms);
                self.sent += 1;
                Ok(())
            }
            fn idle(&mut self) -> Result<(), ()> {
                self.idles += 1;
                Ok(())
            }
        }
        for pin in [None, Some(false), Some(true)] {
            let mut l = MockLeader::default();
            assert!(untimed(&mut l, pin).unwrap().is_none());
            assert_eq!(
                pin.map(|f| measurements::rows(measurements::every(f))),
                l.form
            );
            assert_eq!(usize::from(pin.is_some()), l.sent);
            assert_eq!(l.sent, l.idles);
        }
    }

    /// Mirrors `cuda_lane_costs.zig:352` test "GLM cost identity: a record
    /// kept at one named form is not reused at the other".
    #[test]
    fn a_record_kept_at_one_named_form_is_not_reused_at_the_other() {
        let root = temp_dir("reuse");
        let mut e = base_facts();
        e.drafter = None;
        let mut keys = [[0u8; 32]; 2];
        for (i, fact) in [false, true].into_iter().enumerate() {
            let shape = key_shape_with(&e, 121, 13000, Some(fact), |_| None).unwrap();
            let parts = ["glm-cuda", "gpu", shape.as_str()];
            keys[i] = cost_cache::build_key(b"engine", &parts);
        }
        let mut ms = [0.0f64; WIDTHS.len()];
        for (m, w) in ms.iter_mut().zip(WIDTHS) {
            *m = 20.0 + f64::from(w);
        }
        save_at(
            &root,
            &keys[0],
            &Kept {
                ms,
                step_ms: 1.5,
                fact: 0,
            },
        );
        // a load that names factored looks under its own key and finds nothing to reuse
        assert!(load_at(&root, &keys[1]).is_none());
        // the classic load reads the record back and reuses it, as the race
        // does; factored would refuse even this record
        let classic = load_at(&root, &keys[0]).unwrap();
        assert!(reuses(classic, false, Some(false)) && reuses(classic, false, None));
        assert!(!reuses(classic, false, Some(true)));
        let mut factored = classic;
        factored.fact = measurements::every(true);
        assert!(reuses(factored, false, Some(true)) && !reuses(factored, false, Some(false)));
        // a record raced by width stands for the race alone, not for either named form
        let mut mixed = classic;
        mixed.fact = 1;
        assert!(
            reuses(mixed, false, None)
                && !reuses(mixed, false, Some(true))
                && !reuses(mixed, false, Some(false))
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Mirrors `cuda_lane_costs.zig:392` test "GLM cost identity: a raced line
    /// names the more common form and the widths where the other runs".
    #[test]
    fn a_raced_line_names_the_more_common_form_and_the_other_widths() {
        let all = measurements::ALL;
        assert_eq!("classic", words(0));
        assert_eq!("factored", words(all));
        assert_eq!(
            "factored, classic at 4 and 6 rows",
            words(all & !0b11000u64)
        );
        assert_eq!("factored, classic at 32 rows", words(all >> 1));
        assert_eq!("classic, factored at 1 row", words(1));
        assert_eq!(
            "classic, factored at 1, 2 and 32 rows",
            words(0b10_0000_0011)
        );
        assert_eq!(
            "classic, factored at 8, 12, 16, 24 and 32 rows",
            words(0b11_1110_0000)
        );
    }

    /// Port-added: table interpolation is flat between adjacent timed
    /// widths, never falls as rows grow, keeps the step price, and tableFor
    /// hides it for blocked (DFlash2) loads.
    #[test]
    fn port_added_table_interpolates_and_blocked_loads_hide_it() {
        let mut k = Kept {
            ms: [0.0; WIDTHS.len()],
            step_ms: 1.5,
            fact: 0,
        };
        for (m, w) in k.ms.iter_mut().zip(WIDTHS) {
            *m = 20.0 + f64::from(w);
        }
        assert!(usable(k));
        let t = table(k);
        assert_eq!(1.5, t.step_ms);
        assert_eq!(32, t.window.len());
        assert_eq!(21.0, t.window[0].ms);
        assert_eq!(1, t.window[0].width);
        assert_eq!(24.0, t.window[3].ms); // width 4 timed directly
        assert_eq!(52.0, t.window[31].ms); // width 32 timed directly
        assert!((t.window[4].ms - 25.0).abs() < 1e-12); // width 5 between 4 and 6
        for i in 1..t.window.len() {
            assert!(t.window[i].ms >= t.window[i - 1].ms);
            assert_eq!(i as u32 + 1, t.window[i].width);
        }
        assert!(table_for(k, false).is_some());
        assert!(table_for(k, true).is_none());
        let mut bad = k;
        bad.step_ms = f64::NAN;
        assert!(!usable(bad));
        assert_eq!(Ok(None), pinned_form_with(None));
        assert_eq!(Ok(Some(false)), pinned_form_with(Some("classic")));
        assert_eq!(Ok(Some(true)), pinned_form_with(Some("factored")));
        assert!(pinned_form_with(Some("nope")).is_err());
    }
}
