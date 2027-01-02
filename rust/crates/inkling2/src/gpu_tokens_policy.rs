//! Opt-in plain token flights; tap consumers and constrained rows retain
//! synchronous host selection.
//!
//! Host-only port of `zig/src/families/inkling2/metal/gpu_tokens_policy.zig`
//! (23 lines): the DSpark visit taps, target gate and request gate. The Metal
//! backend storing `Options` and launching the flights stays with the
//! unported device runtime.

use tensorfold_lanes::Stream;

use crate::config::Config;

/// The backend's GPU token-flight options. Upstream's `images: ?img.Encoder`
/// is omitted because the Metal image encoder is not ported.
///
/// Upstream: `gpu_tokens_policy.zig:7  pub const Options`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Options {
    pub capacity: usize,
    pub streams: u32,
    pub budget: u64,
    pub gpu_tokens: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            capacity: 0,
            streams: 4,
            budget: 0,
            gpu_tokens: false,
        }
    }
}

/// Mini's DSpark ABI is fixed: four visit taps in checkpoint order.
///
/// Upstream: `gpu_tokens_policy.zig:10  pub fn validateTaps`.
///
/// # Errors
/// [`Error::UnsupportedInkling2Taps`] unless the checkpoint carries the four
/// expected taps and the request asks for the same four.
pub fn validate_taps(c: &Config, taps: &[u32]) -> Result<(), Error> {
    const EXPECTED: [u32; 4] = [5, 23, 41, 48];
    let Some(mtp) = c.mtp else {
        return Err(Error::UnsupportedInkling2Taps);
    };
    if mtp.taps_n != EXPECTED.len() as u32
        || mtp.taps[..mtp.taps_n as usize] != EXPECTED
        || taps != EXPECTED
    {
        return Err(Error::UnsupportedInkling2Taps);
    }
    Ok(())
}

/// The target gate: enabled, no draft rows prepared, and no drafter.
///
/// Upstream: `gpu_tokens_policy.zig:17  pub fn target`.
#[must_use]
pub fn target(enabled: bool, prepared: bool, drafter: bool) -> bool {
    enabled && !prepared && !drafter
}

/// The request gate: the target gate plus no grammar or logprobs request.
///
/// Upstream: `gpu_tokens_policy.zig:21  pub fn request`.
#[must_use]
pub fn request(enabled: bool, prepared: bool, drafter: bool, stream: &Stream<'_>) -> bool {
    target(enabled, prepared, drafter) && stream.grammar.is_none() && stream.logprobs.is_none()
}

/// The policy error (upstream's `UnsupportedInkling2Taps`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnsupportedInkling2Taps,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("UnsupportedInkling2Taps")
    }
}

impl std::error::Error for Error {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{Heads, Mtp, Quant, Text, Vision};
    use tensorfold_lanes::stream::Spec;

    fn base() -> Config {
        Config {
            text: Text {
                hidden: 0,
                layers: 0,
                vocab: 0,
                unpadded_vocab: 0,
                local: Heads::default(),
                global: Heads::default(),
                window: 0,
                d_rel: 0,
                rel_extent: 0,
                log_floor: 0,
                log_alpha: 0.0,
                eps: 0.0,
                qk_clip: 0.0,
                rel_clip: 0.0,
                block: 0,
                experts: 0,
                topk: 0,
                expert_inter: 0,
                route_scale: 0.0,
                gate_cap: 0.0,
                up_cap: 0.0,
                logit_cap: 0.0,
                max_context: 0,
                loop_: None,
            },
            vision: Vision {
                hidden: 0,
                layers: 0,
                heads: 0,
                patch: 0,
                merge: 0,
                grid: 0,
                mlp_ratio: 0,
                proj_hidden: 0,
                text_hidden: 0,
                eps: 0.0,
            },
            mtp: None,
            eos: 0,
            image_token: 0,
            quant: Quant::default(),
        }
    }

    fn config(taps: &[u32]) -> Config {
        let mut mtp = Mtp::default();
        for (i, &tap) in taps.iter().enumerate() {
            if i < mtp.taps.len() {
                mtp.taps[i] = tap;
            }
        }
        mtp.taps_n = taps.len() as u32;
        Config {
            mtp: Some(mtp),
            ..base()
        }
    }

    /// Port-added (upstream has no walk): the four DSpark taps are required in
    /// checkpoint order and by the request, and a missing MTP head refuses.
    #[test]
    fn validate_taps_requires_the_four_dspark_taps() {
        let good = config(&[5, 23, 41, 48]);
        assert_eq!(Ok(()), validate_taps(&good, &[5, 23, 41, 48]));
        assert_eq!(
            Err(Error::UnsupportedInkling2Taps),
            validate_taps(&good, &[5, 23, 41])
        );
        assert_eq!(
            Err(Error::UnsupportedInkling2Taps),
            validate_taps(&good, &[5, 23, 48, 41])
        );
        let reordered = config(&[23, 5, 41, 48]);
        assert_eq!(
            Err(Error::UnsupportedInkling2Taps),
            validate_taps(&reordered, &[5, 23, 41, 48])
        );
        let missing = base();
        assert_eq!(
            Err(Error::UnsupportedInkling2Taps),
            validate_taps(&missing, &[5, 23, 41, 48])
        );
    }

    /// Port-added: the target and request gates reject prepared rows, a
    /// drafter, a grammar constraint and logprobs.
    #[test]
    fn target_and_request_gates_follow_the_three_flags_and_stream_constraints() {
        assert!(target(true, false, false));
        assert!(!target(false, false, false));
        assert!(!target(true, true, false));
        assert!(!target(true, false, true));

        let prompt = [1u32, 2];
        let s = Stream::init(Spec::new("s", &prompt, 4));
        assert!(request(true, false, false, &s));
        assert!(!request(false, false, false, &s));
        assert!(!request(true, true, false, &s));
        assert!(!request(true, false, true, &s));

        let mut lp = Spec::new("s", &prompt, 4);
        lp.logprobs = Some(2);
        let s = Stream::init(lp);
        assert!(!request(true, false, false, &s));
    }
}
