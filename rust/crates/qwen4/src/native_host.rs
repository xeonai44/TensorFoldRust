//! Qwen4's serve admission surface: the host formats, the default MTP
//! depth, and the refusal names for unsupported switches before any backend
//! is constructed.
//!
//! Port of the pure host half of `zig/src/families/qwen4/native_host.zig`
//! (lines 1-25): `formats`, `refusal` and `default_mtp_depth`. Upstream's
//! `Host` (the generic lane-host/platform wiring) stays unported with the
//! Qwen4 serving engine; only the admission surface is host-portable.
//!
//! Upstream takes `o: anytype` and reads fields of `Api.Open`; the Rust port
//! takes the existing `tensorfold_engine::open::Open` directly, whose fields
//! carry the same names and defaults. All refusal strings are static, so the
//! return type is `Option<&'static str>` (upstream `?[]const u8`).
//!
//! Mirrored upstream test: `lane_snapshots_test.zig:39  test "Qwen4 native
//! serve admission: unsupported switches name their refusal before backend
//! construction"`. The port adds a walk asserting every refusal wording,
//! the valid boundary values, `formats` and `default_mtp_depth`.

use tensorfold_engine::open::{Open, Precision};

/// The checkpoint formats Qwen4 serves (`native_host.zig:4  pub const formats`).
pub const FORMATS: [&str; 10] = [
    "exlr8",
    "bf16",
    "mlx-q4g32",
    "mlx-q4g64",
    "mlx-q4g128",
    "mlx-q8g32",
    "mlx-q8g64",
    "mlx-q8g128",
    "modelopt-fp8",
    "modelopt-nvfp4",
];

/// The MTP head's draft cap per round when `--mtp-drafts` is not given
/// (`native_host.zig:24  pub const default_mtp_depth`).
pub const DEFAULT_MTP_DEPTH: u32 = 4;

/// `--prompt-cache-gib`'s upper bound, exclusive: `0x1p34` GiB.
pub const PROMPT_CACHE_GIB_LIMIT: f64 = 17_179_869_184.0;

/// The first unsupported switch's refusal, or `None` when the open options
/// are admitted (`native_host.zig:5  pub fn refusal`).
#[must_use]
pub fn refusal(o: &Open<'_>) -> Option<&'static str> {
    if o.tp != 1 || o.rank != 0 {
        return Some("Qwen4: --tp and --rank need the single-device path (1 and 0)");
    }
    if o.vision.is_some() {
        return Some("Qwen4: --vision needs a published dense image schema");
    }
    if o.kv8 {
        return Some("Qwen4: --kv-cache fp8 is unsupported; the exact cache stores bf16");
    }
    if o.prompt_int8 {
        return Some("Qwen4: --prompt-precision int8 is unsupported; activations stay bf16");
    }
    if let Some(p) = o.precision {
        if p != Precision::Full {
            return Some(
                "Qwen4: --precision checkpoint is unsupported; use full for bf16 activations",
            );
        }
    }
    if o.drafter.is_some() {
        return Some(
            "Qwen4: --drafter needs a published draft-model schema; a pack's own MTP head drafts by default",
        );
    }
    if o.mtp_confidence.is_some() {
        return Some(
            "Qwen4: --mtp-confidence is unsupported; the MTP head drafts at a fixed depth",
        );
    }
    if let Some(n) = o.mtp_drafts {
        if n > 15 {
            return Some("Qwen4: --mtp-drafts must be 0 (off) through 15");
        }
    }
    if o.slide {
        return Some("Qwen4: --slide is unsupported");
    }
    if o.learn.is_some() || o.learn_conversations {
        return Some("Qwen4: --learn and --learn-conversations are unsupported");
    }
    if o.recall || o.record.is_some() {
        return Some("Qwen4: --recall and --record are unsupported");
    }
    if o.speed_up.is_some() || !o.policy.is_empty() {
        return Some("Qwen4: --speed-up and --policy are unsupported");
    }
    if let Some(n) = o.segments {
        if n != 1 {
            return Some(
                "Qwen4: --segments must be 1; shared windows already pack independent streams",
            );
        }
    }
    if let Some(n) = o.keep {
        if n < 0 {
            return Some("Qwen4: --checkpoint-slots must be nonnegative");
        }
    }
    if o.lanes == 0 || o.lanes > 128 {
        return Some("Qwen4: --parallel must be 1 through 128");
    }
    if let Some(g) = o.prompt_cache_gib {
        if !g.is_finite() || g < 0.0 || g >= PROMPT_CACHE_GIB_LIMIT {
            return Some("Qwen4: --prompt-cache-gib must be a finite nonnegative budget");
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;
    use tensorfold_engine::VisionOpen;

    type Case = (&'static str, fn(&mut Open<'static>));

    fn base_open() -> Open<'static> {
        Open::new(Path::new("fixture"), "qwen4")
    }

    /// Mirrors `lane_snapshots_test.zig:39  test "Qwen4 native serve admission:
    /// unsupported switches name their refusal before backend construction"`.
    #[test]
    fn unsupported_switches_name_their_refusal_before_backend_construction() {
        let base = base_open();
        assert_eq!(refusal(&base), None);
        let cases: [Case; 6] = [
            ("--tp", |o| o.tp = 2),
            ("--prompt-precision", |o| o.prompt_int8 = true),
            ("--precision", |o| o.precision = Some(Precision::Checkpoint)),
            ("--prompt-cache-gib", |o| {
                o.prompt_cache_gib = Some(f64::NAN)
            }),
            ("--parallel", |o| o.lanes = 0),
            ("--mtp", |o| o.mtp_confidence = Some(0.5)),
        ];
        for (field, set) in cases {
            let mut value = base_open();
            set(&mut value);
            let why = refusal(&value).expect("refusal");
            assert!(why.contains(field), "{field}: {why}");
        }
    }

    /// Port-added: every refusal branch's exact wording and precedence.
    #[test]
    fn every_refusal_wording_is_exact() {
        let cases: [Case; 16] = [
            (
                "Qwen4: --tp and --rank need the single-device path (1 and 0)",
                |o| o.tp = 2,
            ),
            (
                "Qwen4: --tp and --rank need the single-device path (1 and 0)",
                |o| o.rank = 1,
            ),
            (
                "Qwen4: --vision needs a published dense image schema",
                |o| o.vision = Some(VisionOpen::default()),
            ),
            (
                "Qwen4: --kv-cache fp8 is unsupported; the exact cache stores bf16",
                |o| o.kv8 = true,
            ),
            (
                "Qwen4: --prompt-precision int8 is unsupported; activations stay bf16",
                |o| o.prompt_int8 = true,
            ),
            (
                "Qwen4: --precision checkpoint is unsupported; use full for bf16 activations",
                |o| o.precision = Some(Precision::Checkpoint),
            ),
            (
                "Qwen4: --drafter needs a published draft-model schema; a pack's own MTP head drafts by default",
                |o| o.drafter = Some("drafter-dir"),
            ),
            (
                "Qwen4: --mtp-confidence is unsupported; the MTP head drafts at a fixed depth",
                |o| o.mtp_confidence = Some(0.5),
            ),
            ("Qwen4: --mtp-drafts must be 0 (off) through 15", |o| {
                o.mtp_drafts = Some(16)
            }),
            ("Qwen4: --slide is unsupported", |o| o.slide = true),
            (
                "Qwen4: --learn and --learn-conversations are unsupported",
                |o| o.learn = Some("learn-dir"),
            ),
            (
                "Qwen4: --learn and --learn-conversations are unsupported",
                |o| o.learn_conversations = true,
            ),
            ("Qwen4: --recall and --record are unsupported", |o| {
                o.recall = true
            }),
            ("Qwen4: --recall and --record are unsupported", |o| {
                o.record = Some("record-dir")
            }),
            ("Qwen4: --speed-up and --policy are unsupported", |o| {
                o.speed_up = Some("pair.json")
            }),
            (
                "Qwen4: --segments must be 1; shared windows already pack independent streams",
                |o| o.segments = Some(2),
            ),
        ];
        for (want, set) in cases {
            let mut o = base_open();
            set(&mut o);
            assert_eq!(refusal(&o), Some(want));
        }
        // Remaining branches: policy text, segments 0, negative slots,
        // lanes, and each invalid prompt-cache budget.
        let mut o = base_open();
        o.policy = "a=b";
        assert_eq!(
            refusal(&o),
            Some("Qwen4: --speed-up and --policy are unsupported")
        );
        let mut o = base_open();
        o.segments = Some(0);
        assert_eq!(
            refusal(&o),
            Some("Qwen4: --segments must be 1; shared windows already pack independent streams")
        );
        let mut o = base_open();
        o.keep = Some(-1);
        assert_eq!(
            refusal(&o),
            Some("Qwen4: --checkpoint-slots must be nonnegative")
        );
        for lanes in [0, 129, u32::MAX] {
            let mut o = base_open();
            o.lanes = lanes;
            assert_eq!(refusal(&o), Some("Qwen4: --parallel must be 1 through 128"));
        }
        for g in [
            -0.5,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            PROMPT_CACHE_GIB_LIMIT,
            PROMPT_CACHE_GIB_LIMIT * 2.0,
        ] {
            let mut o = base_open();
            o.prompt_cache_gib = Some(g);
            assert_eq!(
                refusal(&o),
                Some("Qwen4: --prompt-cache-gib must be a finite nonnegative budget"),
                "{g}"
            );
        }
        // tp 0 also fails the single-device path
        let mut o = base_open();
        o.tp = 0;
        assert_eq!(
            refusal(&o),
            Some("Qwen4: --tp and --rank need the single-device path (1 and 0)")
        );
        // rank 2 refused even with tp 1
        let mut o = base_open();
        o.rank = 2;
        assert_eq!(
            refusal(&o),
            Some("Qwen4: --tp and --rank need the single-device path (1 and 0)")
        );
        // mtp_drafts 15 is the admitted upper bound, 0 turns drafting off
        let mut o = base_open();
        o.mtp_drafts = Some(15);
        assert_eq!(refusal(&o), None);
    }

    /// Port-added: every admitted boundary and valid combination.
    #[test]
    fn valid_options_and_boundaries_are_admitted() {
        assert_eq!(refusal(&base_open()), None);
        let mut o = base_open();
        o.tp = 1;
        o.rank = 0;
        o.precision = Some(Precision::Full);
        o.mtp_drafts = Some(0);
        o.segments = Some(1);
        o.keep = Some(0);
        o.lanes = 1;
        o.prompt_cache_gib = Some(0.0);
        assert_eq!(refusal(&o), None);
        o.mtp_drafts = Some(15);
        o.keep = Some(64);
        o.lanes = 128;
        o.prompt_cache_gib = Some(1.25);
        assert_eq!(refusal(&o), None);
        o.prompt_cache_gib = Some(PROMPT_CACHE_GIB_LIMIT - 1024.0);
        assert_eq!(refusal(&o), None);
    }

    /// Port-added: the formats table and default MTP depth mirror upstream.
    #[test]
    fn formats_and_default_mtp_depth_match_upstream() {
        assert_eq!(DEFAULT_MTP_DEPTH, 4);
        assert_eq!(
            FORMATS,
            [
                "exlr8",
                "bf16",
                "mlx-q4g32",
                "mlx-q4g64",
                "mlx-q4g128",
                "mlx-q8g32",
                "mlx-q8g64",
                "mlx-q8g128",
                "modelopt-fp8",
                "modelopt-nvfp4"
            ]
        );
        // upstream `formats` is an ordered slice, not a set
        assert_eq!(FORMATS.len(), 10);
        assert_eq!(FORMATS[0], "exlr8");
        assert_eq!(FORMATS[9], "modelopt-nvfp4");
    }
}
