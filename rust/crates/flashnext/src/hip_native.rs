//! Flash Next for the native server on HIP: the checkpoint and its rank's
//! bytes admitted before anything loads.
//!
//! Host subset of `zig/src/families/flashnext/hip/native.zig` (375 lines):
//! the public constants, `Verdict`, `admit` (format/group check, index
//! admission, weight/token/stream byte plan and window fit with `admit`'s
//! refusal wording), `prompt_cache_bytes`, `capacity` and their host tests.
//! `open`, `follow`, `prepare`, `engineOf`, `cardRoom`, `lanesOf` and
//! `check` (whose long fit refusal, config/index file reads and `gibs` stay
//! device/file gaps) are not ported.

use crate::affine::{self, Spec};
use crate::config::{self, Config};
use crate::hip_facts;
use crate::hip_plan;
use crate::index;

/// Upstream: `native.zig:14  pub const model_type`.
pub const MODEL_TYPE: &str = "qwen4_exp";
/// Most MTP drafts `--mtp-drafts` may ask of the head (`native.zig:16`).
pub const MTP_MAX_DRAFTS: u32 = hip_facts::MTP_MAX_DRAFTS;
/// The MLX affine checkpoints the plan admits (`native.zig:18  pub const formats`).
pub const FORMATS: &[&str] = &["mlx-q3g32", "mlx-q4g32", "mlx-q6g32"];
/// Positions a stream holds when neither `--context` nor the config names a
/// window (`native.zig:20  pub const default_context`).
pub const DEFAULT_CONTEXT: i64 = 32768;
/// The engine cuts prompts itself (`native.zig:22  pub const prefill_step`).
pub const PREFILL_STEP: u32 = 0;
/// Flash Next's MTP floor on one RDNA 3.5 GPU serving alone
/// (`native.zig:24  pub const mtp_confidence_rdna3_5`).
pub const MTP_CONFIDENCE_RDNA3_5: f64 = 0.8;
/// Device bytes a rank keeps for the forward's scratch until the engine
/// counts its own (`native.zig:26  pub const scratch_bytes`).
pub const SCRATCH_BYTES: u64 = 2 << 30;

/// The refusal marker (`native.zig:39  pub const Refused = error{Refused}`);
/// the reason is written into the caller's `problem` string.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refused {
    Refused,
}

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Refused")
    }
}

impl std::error::Error for Refused {}

fn refuse(problem: &mut String, text: String) -> Result<Verdict, Refused> {
    *problem = text;
    Err(Refused::Refused)
}

/// The checkpoint's verdict: its format and tensors, and whether a rank's
/// share and one stream fit `room`.
///
/// Upstream: `native.zig:51  pub const Verdict`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Verdict {
    pub spec: Spec,
    pub weights: u64,
    pub host: u64,
    /// The longest window one stream may hold beside the weights and scratch.
    pub most: u64,
    pub fits: bool,
}

fn affine_error_name(e: &affine::Error) -> &'static str {
    match e {
        affine::Error::UnsupportedAffineBits => "UnsupportedAffineBits",
        affine::Error::UnsupportedAffineGroup => "UnsupportedAffineGroup",
        affine::Error::InvalidAffineWidth => "InvalidAffineWidth",
        affine::Error::UnsupportedFlashAffineKernel => "UnsupportedFlashAffineKernel",
    }
}

fn config_error_name(e: &config::Error) -> String {
    match e {
        config::Error::Affine(a) => affine_error_name(a).to_owned(),
        // Port adaptation: JSON syntax errors collapse into `InvalidFlashIndex`;
        // the index now keeps `MissingFlashTensor`, `IncompleteFlashAffine` and
        // `UnsupportedQuantization` distinct like upstream.
        config::Error::MissingFlashTensor => "MissingFlashTensor".to_owned(),
        config::Error::IncompleteFlashAffine => "IncompleteFlashAffine".to_owned(),
        config::Error::UnsupportedQuantization => "UnsupportedQuantization".to_owned(),
        other => format!("{other:?}"),
    }
}

fn index_error_name(e: &index::IndexError) -> String {
    match e {
        index::IndexError::InvalidFlashIndex => "InvalidFlashIndex".to_owned(),
        index::IndexError::UnsafeFlashShard => "UnsafeFlashShard".to_owned(),
        index::IndexError::Config(c) => config_error_name(c),
    }
}

fn plan_error_name(e: &hip_plan::PlanError) -> String {
    match e {
        hip_plan::PlanError::UnevenSplit => "UnevenSplit".to_owned(),
        hip_plan::PlanError::Config(c) => config_error_name(c),
    }
}

/// Admits `c` with the index text `index_json` on rank `rank` of `world` at
/// `window` positions in `room` bytes (`native.zig:61  pub fn admit`).
///
/// `problem` receives the refusal's wording when this returns
/// [`Refused::Refused`].
///
/// # Errors
/// [`Refused::Refused`] for a non-group-32 checkpoint, an index that lacks a
/// Flash Next tensor, an uneven tensor-parallel split, unreadable layer types
/// or DeltaNet heads.
#[allow(clippy::too_many_arguments, reason = "mirrors upstream admit's rank/window/room arguments")]
pub fn admit(
    c: &Config,
    index_json: &[u8],
    world: u32,
    rank: u32,
    window: u64,
    room: u64,
    problem: &mut String,
) -> Result<Verdict, Refused> {
    let spec = c.global_affine;
    if spec.group != 32 {
        return refuse(
            problem,
            format!(
                "Flash Next on HIP reads group-32 MLX affine checkpoints; this one has groups of {}",
                spec.group
            ),
        );
    }
    if let Err(err) = index::admit(index_json, c) {
        return refuse(
            problem,
            format!(
                "the checkpoint's index lacks a Flash Next tensor ({})",
                index_error_name(&err)
            ),
        );
    }
    let w = match hip_plan::weights(c, spec, world) {
        Ok(w) => w,
        Err(err) => {
            return refuse(
                problem,
                format!(
                    "--tp {world} does not split Flash Next's heads, experts and vocabulary evenly ({})",
                    plan_error_name(&err)
                ),
            );
        }
    };
    let token = match hip_plan::token_bytes(c, world, 2) {
        Ok(t) => t,
        Err(_) => {
            return refuse(
                problem,
                "Flash Next's layer types are unreadable".to_owned(),
            );
        }
    };
    let stream = match hip_plan::stream_bytes(c, world) {
        Ok(s) => s,
        Err(_) => {
            return refuse(
                problem,
                format!("Flash Next's DeltaNet heads do not split over --tp {world}"),
            );
        }
    };
    let most = hip_plan::Fit::window(room, w.device(rank), SCRATCH_BYTES, token, stream);
    Ok(Verdict {
        spec,
        weights: w.device(rank),
        host: w.host,
        most,
        fits: most >= window,
    })
}

/// The positions a stream holds: the window and a verify's rows past it, on
/// 64 (`native.zig:114  fn capacity`).
#[must_use]
pub fn capacity(window: usize) -> usize {
    let rows = window + crate::hip_cache::MAX_WINDOW + 1;
    (rows + 63) & !63
}

/// The prompt cache's bytes: the flag's, else 16 GiB; on shared pages no more
/// than the room the streams leave (`native.zig:217  fn promptCacheBytes`).
///
/// Port adaptation: Rust's float-to-int cast is saturating where Zig's
/// `@intFromFloat` panics on negative/NaN/out-of-range flags.
#[must_use]
pub fn prompt_cache_bytes(flag: Option<f64>, shared: bool, room: u64, streams: u64) -> u64 {
    if let Some(g) = flag {
        return (g * (1u64 << 30) as f64) as u64;
    }
    let most: u64 = 16 << 30;
    if shared {
        most.min(room.saturating_sub(streams))
    } else {
        most
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURE: &[u8] = include_bytes!("../fixtures/config.json");
    const INDEX: &str = include_str!("../fixtures/index.json");

    fn fixture(bits: u8) -> Config {
        let text = std::str::from_utf8(FIXTURE)
            .unwrap()
            .replace("\"bits\": 6", &format!("\"bits\": {bits}"));
        config::parse(text.as_bytes()).unwrap()
    }

    /// Mirrors `native.zig:342` test "admission: the 4-bit checkpoint on four
    /// V620s takes the model's window, on one it is refused with a reason".
    #[test]
    fn admission_four_bit_on_four_v620s_and_refusals() {
        let gib: u64 = 1 << 30;
        let c = fixture(4);
        let mut problem = String::new();
        let four = admit(&c, INDEX.as_bytes(), 4, 0, 262144, 28 * gib, &mut problem).unwrap();
        assert!(four.fits && four.most >= 262144);
        let one = admit(&c, INDEX.as_bytes(), 1, 0, 4096, 28 * gib, &mut problem).unwrap();
        assert!(!one.fits && one.most == 0);
        assert_eq!(
            Err(Refused::Refused),
            admit(&c, INDEX.as_bytes(), 3, 0, 4096, 28 * gib, &mut problem)
        );
        assert!(problem.contains("--tp 3"), "problem: {problem}");
        assert_eq!(
            Err(Refused::Refused),
            admit(
                &c,
                br#"{"weight_map": {"x": "a.safetensors"}}"#,
                4,
                0,
                4096,
                28 * gib,
                &mut problem
            )
        );
        assert!(problem.contains("lacks"), "problem: {problem}");
    }

    /// Mirrors `native.zig:360` test "admission: on two W7800s the 3-bit
    /// checkpoint takes the model's window and the 4-bit one a shorter window".
    #[test]
    fn admission_two_w7800s_three_bit_fits_four_bit_shorter() {
        let gib: u64 = 1 << 30;
        let mut problem = String::new();
        let q3 = fixture(3);
        let q4 = fixture(4);
        let three = admit(&q3, INDEX.as_bytes(), 2, 0, 262144, 43 * gib, &mut problem).unwrap();
        let four = admit(&q4, INDEX.as_bytes(), 2, 0, 262144, 43 * gib, &mut problem).unwrap();
        assert!(three.fits);
        assert!(!four.fits && four.most >= 65536);
        assert!(four.weights > three.weights && four.host > three.host);
    }

    /// Mirrors `native.zig:223  test promptCacheBytes`.
    #[test]
    fn prompt_cache_bytes_uses_flag_or_shared_room() {
        let g: u64 = 1 << 30;
        // a card: host RAM is apart
        assert_eq!(16 * g, prompt_cache_bytes(None, false, 20 * g, 16 * g));
        // shared: what the streams leave
        assert_eq!(4 * g, prompt_cache_bytes(None, true, 20 * g, 16 * g));
        // shared, roomy: the default
        assert_eq!(16 * g, prompt_cache_bytes(None, true, 40 * g, 8 * g));
        // nothing left: no cache
        assert_eq!(0, prompt_cache_bytes(None, true, 16 * g, 16 * g));
        // the flag wins
        assert_eq!(12 * g, prompt_cache_bytes(Some(12.0), true, 16 * g, 16 * g));
    }

    /// Port-added: stream capacity aligns the window plus one verify past it
    /// up to 64 rows (`native.zig:136  capacity`).
    #[test]
    fn capacity_aligns_window_and_verify_rows_to_64() {
        assert_eq!(64, capacity(0));
        assert_eq!(64, capacity(55));
        assert_eq!(128, capacity(56));
        assert_eq!(262208, capacity(262144));
    }
    /// Port-added: `admit`'s refusal wording matches upstream's exact messages
    /// for a non-group-32 checkpoint, an uneven TP split and a missing tensor.
    #[test]
    fn admit_refusal_wording_matches_upstream() {
        let gib: u64 = 1 << 30;
        let mut problem = String::new();
        let text = std::str::from_utf8(FIXTURE)
            .unwrap()
            .replace("\"group_size\": 32", "\"group_size\": 64");
        let c64 = config::parse(text.as_bytes()).unwrap();
        assert_eq!(
            Err(Refused::Refused),
            admit(&c64, INDEX.as_bytes(), 1, 0, 4096, 28 * gib, &mut problem)
        );
        assert_eq!(
            "Flash Next on HIP reads group-32 MLX affine checkpoints; this one has groups of 64",
            problem
        );
        let c = fixture(4);
        assert_eq!(
            Err(Refused::Refused),
            admit(&c, INDEX.as_bytes(), 3, 0, 4096, 28 * gib, &mut problem)
        );
        assert_eq!(
            "--tp 3 does not split Flash Next's heads, experts and vocabulary evenly (UnevenSplit)",
            problem
        );
        assert_eq!(
            Err(Refused::Refused),
            admit(
                &c,
                br#"{"weight_map": {"x": "a.safetensors"}}"#,
                4,
                0,
                4096,
                28 * gib,
                &mut problem
            )
        );
        assert_eq!(
            "the checkpoint's index lacks a Flash Next tensor (MissingFlashTensor)",
            problem
        );
    }
}
