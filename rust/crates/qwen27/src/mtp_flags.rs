//! --mtp-drafts and --mtp-confidence on a Mac: Qwen3.8-27B's MTP head,
//! opt-in, exclusive with DFlash2.
//!
//! Port of `zig/src/native/qwen27_mtp_flags.zig` (84 lines), in the family
//! crate under ADR-044's fold-into-the-owner principle.

use std::hash::Hasher;

/// Drafts a chain holds at most: a verify window's rows less the pending
/// token.
///
/// Upstream: `qwen27_mtp_flags.zig:5  pub const max_drafts`.
pub const MAX_DRAFTS: u32 = 15;

/// Why the flags are refused for this checkpoint (`target`: Qwen3.8-27B), or
/// none.
///
/// Upstream: `qwen27_mtp_flags.zig:8  pub fn refusal`.
pub fn refusal(
    drafts: Option<u32>,
    confidence: Option<f64>,
    drafter: bool,
    target: bool,
) -> Option<String> {
    if drafts.is_none() && confidence.is_none() {
        return None;
    }
    if !target {
        return Some("--mtp-drafts and --mtp-confidence draft with Qwen3.8-27B's MTP head on a Mac; serve this checkpoint without them".to_string());
    }
    if let Some(c) = confidence {
        if !(0.0..=1.0).contains(&c) {
            return Some("--mtp-confidence must be from 0 to 1".to_string());
        }
    }
    let Some(n) = drafts else {
        return Some("--mtp-confidence stops the MTP head's chains, which --mtp-drafts N turns on: serve with both or neither".to_string());
    };
    if n > MAX_DRAFTS {
        return Some(format!(
            "--mtp-drafts: Qwen3.8-27B on a Mac drafts at most {MAX_DRAFTS} a round"
        ));
    }
    if n > 0 && drafter {
        return Some(
            "--mtp-drafts drafts with the MTP head, and --drafter with DFlash2: serve with one of them".to_string(),
        );
    }
    None
}

/// A device that cannot run the MTP head.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceError {
    MtpOnTensorUnits,
    MtpWithKvPages,
}

impl DeviceError {
    /// The error's name (upstream `@errorName`).
    pub fn name(self) -> &'static str {
        match self {
            DeviceError::MtpOnTensorUnits => "MtpOnTensorUnits",
            DeviceError::MtpWithKvPages => "MtpWithKvPages",
        }
    }
}

/// A device refusal: the error and its words.
///
/// Upstream: `qwen27_mtp_flags.zig:28  pub const Refused`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Refused {
    pub err: DeviceError,
    pub why: &'static str,
}

/// Why the MTP head is refused on this Mac: an M5's tensor units, or K/V
/// pages its chained rows do not cover.
///
/// Upstream: `qwen27_mtp_flags.zig:19  pub fn deviceRefusal`.
pub fn device_refusal(drafts: Option<u32>, tensor_units: bool, pages: bool) -> Option<Refused> {
    release_device_refusal(drafts, tensor_units, pages, false)
}

/// [`device_refusal`] with the EXLR8 release's BF16 projections admitted.
///
/// Upstream: `qwen27_mtp_flags.zig:22  pub fn releaseDeviceRefusal`.
pub fn release_device_refusal(
    drafts: Option<u32>,
    tensor_units: bool,
    pages: bool,
    exlr8: bool,
) -> Option<Refused> {
    if drafts.unwrap_or(0) == 0 {
        return None;
    }
    if tensor_units && !exlr8 {
        return Some(Refused {
            err: DeviceError::MtpOnTensorUnits,
            why: "--mtp-drafts: the MTP head drafts on Macs without tensor units (M1 to M4); an M5 serves Qwen3.8-27B with DFlash2 or plain rounds",
        });
    }
    if pages {
        return Some(Refused {
            err: DeviceError::MtpWithKvPages,
            why: "--mtp-drafts: the MTP head's chained rows do not take K/V pages yet; unset TF_QWEN27_METAL_KV_PAGES or serve without --mtp-drafts",
        });
    }
    None
}

/// Why --drafter is refused before the target or the drafter loads; `err` is
/// the error's name (upstream `anyerror`).
///
/// Upstream: `qwen27_mtp_flags.zig:31  pub fn drafterRefusal`.
pub fn drafter_refusal(dir: &str, drafter: &str, err: &str) -> String {
    if err == "DraftForAnotherTarget" {
        return format!(
            "--drafter {drafter} drafts for another target: its width, vocabulary or tapped layers do not fit {dir} (DraftForAnotherTarget)"
        );
    }
    format!(
        "--drafter {drafter} is not a drafter the native Qwen engine serves for {dir} ({err}): it takes z-lab/Qwen3.8-27B-DFlash2 as released, for Qwen3.8-27B"
    )
}

/// Hashes the disk identity's mode words; the head's word joins only when it
/// is on, as main keys the rest.
///
/// Upstream: `qwen27_mtp_flags.zig:37  pub fn identityWords` (its Wyhash is
/// the caller's hasher here).
pub fn identity_words(w: &mut impl Hasher, words: &[u64], head: bool) {
    for &word in words {
        w.write(&word.to_ne_bytes());
    }
    if head {
        w.write(&1u64.to_ne_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::hash_map::DefaultHasher;

    /// Mirrors qwen27_mtp_flags.zig:42: a server without the head keys disk
    /// states as main does, and one with it does not.
    #[test]
    fn the_head_word_joins_only_when_on() {
        let words = [0x5eedu64, 1, 0, 1, 0x9e37];
        let mut main = DefaultHasher::new();
        for &word in &words {
            main.write(&word.to_ne_bytes());
        }
        let mut off = DefaultHasher::new();
        identity_words(&mut off, &words, false);
        let mut on = DefaultHasher::new();
        identity_words(&mut on, &words, true);
        assert_eq!(main.finish(), off.finish());
        assert_ne!(main.finish(), on.finish());
    }

    /// Mirrors qwen27_mtp_flags.zig:54: the 27B takes them, each misuse is
    /// refused by name, and no flag changes nothing.
    #[test]
    fn the_27b_takes_them_and_each_misuse_is_refused() {
        assert!(refusal(None, None, true, false).is_none());
        assert!(refusal(Some(3), None, false, true).is_none());
        assert!(refusal(Some(3), Some(0.4), false, true).is_none());
        // 0 turns the head off, so DFlash2 may draft.
        assert!(refusal(Some(0), None, true, true).is_none());
        assert!(refusal(Some(MAX_DRAFTS), Some(1.0), false, true).is_none());
        assert!(
            refusal(Some(3), None, false, false)
                .expect("refused")
                .starts_with("--mtp-drafts and --mtp-confidence draft with Qwen3.8-27B's")
        );
        assert!(
            refusal(None, Some(0.5), false, true)
                .expect("refused")
                .starts_with("--mtp-confidence stops")
        );
        assert!(
            refusal(Some(3), Some(1.5), false, true)
                .expect("refused")
                .starts_with("--mtp-confidence must be")
        );
        assert!(
            refusal(Some(3), Some(f64::NAN), false, true)
                .expect("refused")
                .starts_with("--mtp-confidence must be")
        );
        assert!(
            refusal(Some(MAX_DRAFTS + 1), None, false, true)
                .expect("refused")
                .starts_with("--mtp-drafts: Qwen3.8-27B on a Mac drafts at most 15")
        );
        assert!(
            refusal(Some(2), None, true, true)
                .expect("refused")
                .starts_with("--mtp-drafts drafts with the MTP head, and --drafter")
        );
    }

    /// Mirrors qwen27_mtp_flags.zig:68: the head is refused by name on an M5
    /// and with K/V pages, and taken otherwise.
    #[test]
    fn the_head_is_refused_by_name_on_an_m5_and_with_kv_pages() {
        assert!(device_refusal(None, true, true).is_none());
        // 0 turns the head off.
        assert!(device_refusal(Some(0), true, true).is_none());
        assert!(device_refusal(Some(3), false, false).is_none());
        let m5 = device_refusal(Some(3), true, false).expect("m5");
        assert_eq!(m5.err, DeviceError::MtpOnTensorUnits);
        assert!(
            m5.why
                .starts_with("--mtp-drafts: the MTP head drafts on Macs without tensor units")
        );
        let paged = device_refusal(Some(3), false, true).expect("paged");
        assert_eq!(paged.err, DeviceError::MtpWithKvPages);
        assert!(paged.why.contains("TF_QWEN27_METAL_KV_PAGES"));
    }

    /// Mirrors qwen27_mtp_flags.zig:80: raw EXLR8 BF16 projections admit
    /// tensor units but keep the paged-state refusal.
    #[test]
    fn exlr8_admits_tensor_units_but_keeps_the_paged_refusal() {
        assert!(release_device_refusal(Some(3), true, false, true).is_none());
        assert!(release_device_refusal(Some(3), true, false, false).is_some());
        assert_eq!(
            release_device_refusal(Some(3), true, true, true)
                .expect("paged")
                .err,
            DeviceError::MtpWithKvPages
        );
    }
}
