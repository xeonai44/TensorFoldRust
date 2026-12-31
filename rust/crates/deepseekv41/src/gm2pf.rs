//! x3gm v2 on prefill (TF_DSV41_GM_V2) host metadata: the mode, its launch
//! classification and the tuning constants.
//!
//! Host subset of `zig/src/families/deepseek_v41/gm2pf.zig` (157 lines):
//! constants `:12`-`:28`, [`mode`] (`:33`), [`of_launches`] (`:38`), and
//! [`Routed`] (`:48`). The call emitter (`emit`, `planOf`, `gateup`,
//! `gateupCfg`, `down`) needs `block.zig`'s `Emitter` and stays with the
//! unported prefill emitter.
//!
//! Labelled adaptation: upstream's `env or "0"` reader becomes the validated
//! `TF_DSV41_GM_V2` rule (`off`/`one`/`split` -> 0/1/2); `Get` is
//! [`crate::serve_knobs::Get`].

use crate::block_calls::Arg;
use crate::knob_types::GmMode;
use crate::serve_knobs::{Error as KnobError, Get};

/// x3gm.MAX_WIDTHS (`gm2pf.zig:12`).
pub const MAX_WIDTHS: i64 = 7;
/// x3gm.BM (`gm2pf.zig:14`).
pub const BM: i64 = 64;
/// x3gm.tuned2(shx False) without TF_DSV41_GM_CFG (`gm2pf.zig:16`).
pub const CFG_GU: i64 = 1;
/// TF_DSV41_GM_GU2: gate / up at x3gm.cu's GU2 (`gm2pf.zig:18`).
pub const CFG_GU2: i64 = 2;
/// bm2: GU2's 128-member passes (`gm2pf.zig:19`).
pub const BM2: i64 = 128;
/// GU2 runs where passes fill (`gm2pf.zig:21`).
pub const GU2_ROWS: i64 = 4096;
/// x3gm.cu down2's cfg (`gm2pf.zig:25`).
pub const CFG_DN: i64 = 0;
/// x3gm.K2S: the widths gm2_kernel dispatches (`gm2pf.zig:27`).
pub const K2S: u32 = (1 << 3) | (1 << 4) | (1 << 5) | (1 << 6) | (1 << 7) | (1 << 8) | (1 << 10);

/// TF_DSV41_GM_V2 by x3gm.config's rule (`gm2pf.zig:33  mode`).
///
/// # Errors
/// [`KnobError::InvalidEnvironment`] for anything but 0 / 1 / split.
pub fn mode(get: &Get<'_>) -> Result<GmMode, KnobError> {
    let raw = get("TF_DSV41_GM_V2");
    match tensorfold_core::environment_read::parse("TF_DSV41_GM_V2", raw.as_deref())? {
        None | Some(0) => Ok(GmMode::Off),
        Some(1) => Ok(GmMode::One),
        Some(2) => Ok(GmMode::Split),
        Some(_) => Err(KnobError::InvalidEnvironment),
    }
}

/// The mode a capture's prefill ran, read from its launches: no `gateup2` is
/// off, one a rotation `one`, more `split` (`gm2pf.zig:38  ofLaunches`).
pub fn of_launches<'a, I: IntoIterator<Item = &'a str>>(names: I) -> GmMode {
    let mut rot: usize = 0;
    let mut gu2: usize = 0;
    for n in names {
        if n == "tf_dsv41_x3gm_v1.rot" {
            rot += 1;
        }
        if n == "tf_dsv41_x3gm_v1.gateup2" {
            gu2 += 1;
        }
    }
    if gu2 == 0 {
        GmMode::Off
    } else if gu2 > rot {
        GmMode::Split
    } else {
        GmMode::One
    }
}

/// One MoE call's routed experts after the rotation and the ticket's zeroing
/// (`gm2pf.zig:48  Routed`). Host metadata only; the calls that read it are
/// emitted by the unported `emit`.
#[derive(Clone, Debug, PartialEq)]
pub struct Routed<'a> {
    pub l: u32,
    pub pre: &'a str,
    pub p: i64,
    pub et: i64,
    pub d: i64,
    pub i: i64,
    pub pk: Arg<'a>,
    pub xg: Arg<'a>,
    pub xu: Arg<'a>,
    pub xd: Arg<'a>,
    pub y: Arg<'a>,
    pub ticket: Arg<'a>,
    pub limit: f64,
    pub widths: Option<[u32; 2]>,
}

/// x3gm's supported width check used by `emit` (`gm2pf.zig:78`): no width
/// outside [`K2S`], both halves present.
#[must_use]
pub fn widths_supported(widths: [u32; 2]) -> bool {
    ((widths[0] | widths[1]) & !K2S) == 0 && widths[0] != 0 && widths[1] != 0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |name: &str| {
            pairs
                .iter()
                .find(|(k, _)| *k == name)
                .map(|(_, v)| (*v).to_string())
        }
    }

    /// Port-added: `mode` validates the three word forms; `of_launches` turns
    /// launch names into off/one/split (`gm2pf.zig:33`-`:47`).
    #[test]
    fn gm_v2_mode_and_launch_classification() {
        assert_eq!(mode(&table(&[])), Ok(GmMode::Off));
        assert_eq!(mode(&table(&[("TF_DSV41_GM_V2", "0")])), Ok(GmMode::Off));
        assert_eq!(mode(&table(&[("TF_DSV41_GM_V2", "1")])), Ok(GmMode::One));
        assert_eq!(
            mode(&table(&[("TF_DSV41_GM_V2", "split")])),
            Ok(GmMode::Split)
        );
        assert_eq!(
            mode(&table(&[("TF_DSV41_GM_V2", "2")])),
            Err(KnobError::InvalidEnvironment)
        );
        assert_eq!(
            mode(&table(&[("TF_DSV41_GM_V2", "on")])),
            Err(KnobError::InvalidEnvironment)
        );
        assert_eq!(of_launches(Vec::<&str>::new()), GmMode::Off);
        assert_eq!(
            of_launches(["tf_dsv41_x3gm_v1.rot", "tf_dsv41_x3gm_v1.rot"]),
            GmMode::Off
        );
        assert_eq!(
            of_launches([
                "tf_dsv41_x3gm_v1.rot",
                "tf_dsv41_x3gm_v1.gateup2",
                "tf_dsv41_x3gm_v1.rot",
                "tf_dsv41_x3gm_v1.gateup2",
            ]),
            GmMode::One
        );
        assert_eq!(
            of_launches([
                "tf_dsv41_x3gm_v1.rot",
                "tf_dsv41_x3gm_v1.gateup2",
                "tf_dsv41_x3gm_v1.gateup2",
            ]),
            GmMode::Split
        );
        assert_eq!(
            of_launches(["tf_dsv41_x3gm_v1.gateup2"]),
            GmMode::Split
        );
    }

    /// Port-added: constants and the supported width bitmask (`gm2pf.zig:12`-`:28`).
    #[test]
    fn gm_v2_constants_and_width_mask() {
        assert_eq!((MAX_WIDTHS, BM, CFG_GU, CFG_GU2, BM2, GU2_ROWS, CFG_DN), (7, 64, 1, 2, 128, 4096, 0));
        assert_eq!(K2S, 0x5f8);
        assert!(widths_supported([1 << 4, 1 << 10]));
        assert!(widths_supported([(1 << 4) | (1 << 6) | (1 << 8), (1 << 4) | (1 << 10)]));
        assert!(!widths_supported([0, 1 << 4]));
        assert!(!widths_supported([1 << 4, 0]));
        assert!(!widths_supported([1 << 9, 1 << 4]));
        assert!(!widths_supported([1 << 11, 1 << 4]));
    }
}
