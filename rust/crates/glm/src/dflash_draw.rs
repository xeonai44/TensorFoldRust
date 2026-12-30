//! DFlash2's opt-in knobs: a sampled pick keyed to the target's draw, and
//! the chain cut by stream count; default off.
//!
//! Port of `zig/src/families/glm/dflash_draw.zig` (115 lines): the four
//! environment settings, the `streams:cut` table parser and `cutFor`. The
//! sampled `Keyed`/`gumbel`/`draftPosition`/`holdChain` helpers already live
//! in `dflash_select.rs`.

use tensorfold_core::environment::Error;
use tensorfold_core::environment_read;

/// Upstream: `dflash_draw.zig:8  pub const noise_name`.
pub const NOISE_NAME: &str = "TF_GLM_DRAFT_NOISE";
/// Upstream: `dflash_draw.zig:9  pub const edge_name`.
pub const EDGE_NAME: &str = "TF_GLM_DRAFT_EDGE";
/// Upstream: `dflash_draw.zig:10  pub const beta_name`.
pub const BETA_NAME: &str = "TF_GLM_DRAFT_BETA";
/// Upstream: `dflash_draw.zig:11  pub const cuts_name`.
pub const CUTS_NAME: &str = "TF_GLM_DRAFT_CUTS";

/// The sampler's own floor on a temperature (sample.cu's rule), so a tiny one
/// cannot divide by zero.
///
/// Upstream: `dflash_draw.zig:14  pub const temperature_floor`.
pub const TEMPERATURE_FLOOR: f64 = 1e-6;

/// A pass serves at most this many streams (dflash.MAX_S), so a table of cuts
/// needs no more entries.
///
/// Upstream: `dflash_draw.zig:17  pub const max_cuts`.
pub const MAX_CUTS: usize = 16;

/// Upstream: `dflash_draw.zig:19  pub const Cut`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Cut {
    pub streams: u32,
    pub cut: f64,
}

/// Upstream: `dflash_draw.zig:21  pub const Knobs`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Knobs {
    pub noise: f64,
    pub edge: f64,
    pub beta: Option<f64>,
    pub cuts: [Cut; MAX_CUTS],
    pub n_cuts: usize,
}

impl Default for Knobs {
    fn default() -> Knobs {
        Knobs {
            noise: 0.0,
            edge: 1.0,
            beta: None,
            cuts: [Cut::default(); MAX_CUTS],
            n_cuts: 0,
        }
    }
}

impl Knobs {
    /// The four settings from their raw text (null: unset). A bad value is
    /// refused by name.
    ///
    /// Upstream: `dflash_draw.zig:29  pub fn parse`.
    ///
    /// # Errors
    /// [`Error`] for a text the setting's registry row refuses or
    /// a cuts entry `parse_cuts` refuses.
    pub fn parse(
        noise: Option<&str>,
        edge: Option<&str>,
        beta: Option<&str>,
        cuts: Option<&str>,
    ) -> Result<Knobs, Error> {
        let mut k = Knobs {
            noise: environment_read::value::<f64>(NOISE_NAME, noise, 0.0)?,
            edge: environment_read::value::<f64>(EDGE_NAME, edge, 1.0)?,
            beta: environment_read::value::<Option<f64>>(BETA_NAME, beta, None)?,
            ..Knobs::default()
        };
        if let Some(text) = cuts {
            environment_read::check(CUTS_NAME, Some(text))?;
            k.n_cuts = parse_cuts(text, &mut k.cuts)?;
        }
        Ok(k)
    }

    /// Read once at the drafter's load, the same on every rank.
    ///
    /// Upstream: `dflash_draw.zig:42  pub fn read`.
    ///
    /// # Errors
    /// [`Error`] for a refused setting.
    pub fn read() -> Result<Knobs, Error> {
        let noise = environment_read::raw_text(NOISE_NAME);
        let edge = environment_read::raw_text(EDGE_NAME);
        let beta = environment_read::raw_text(BETA_NAME);
        let cuts = environment_read::raw_text(CUTS_NAME);
        Knobs::parse(
            noise.as_deref(),
            edge.as_deref(),
            beta.as_deref(),
            cuts.as_deref(),
        )
    }

    /// The chain cut for a pass drafting for `streams` streams: the value of
    /// the largest configured count not above it.
    ///
    /// Upstream: `dflash_draw.zig:48  pub fn cutFor`.
    #[must_use]
    pub fn cut_for(&self, streams: usize, fallback: f64) -> f64 {
        let mut best: Option<Cut> = None;
        for c in &self.cuts[..self.n_cuts] {
            if c.streams as usize > streams {
                continue;
            }
            if best.is_none() || c.streams > best.expect("a best cut").streams {
                best = Some(*c);
            }
        }
        best.map_or(fallback, |c| c.cut)
    }
}

/// `streams:cut` pairs into `out`: how many. Refuses an empty list, a bad
/// pair, a repeated count or more than 16 pairs.
///
/// Upstream: `dflash_draw.zig:59  pub fn parseCuts`.
///
/// # Errors
/// [`Error`] for any malformed or out-of-range entry.
pub fn parse_cuts(text: &str, out: &mut [Cut; MAX_CUTS]) -> Result<usize, Error> {
    let text = text.trim_matches([' ', '\t']);
    let mut n = 0usize;
    for entry in text.split(',') {
        let at = entry.find(':').ok_or(Error)?;
        let count = entry[..at].trim_matches([' ', '\t']);
        let cut = entry[at + 1..].trim_matches([' ', '\t']);
        let streams: u32 = count.parse().map_err(|_| refuse(text))?;
        let value: f64 = cut.parse().map_err(|_| refuse(text))?;
        if streams < 1 || !value.is_finite() || !(0.0..=1.0).contains(&value) {
            return Err(refuse(text));
        }
        for c in &out[..n] {
            if c.streams == streams {
                return Err(refuse(text));
            }
        }
        if n == MAX_CUTS {
            return Err(refuse(text));
        }
        out[n] = Cut {
            streams,
            cut: value,
        };
        n += 1;
    }
    Ok(n)
}

fn refuse(text: &str) -> Error {
    if !cfg!(test) {
        eprintln!("{}", environment_read::describe(CUTS_NAME, text));
    }
    Error
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors the knobs-reader half of `cuda_env_test.zig:189` (the GLM
    /// strict-env draft-knobs walk): unset or blank keeps main's defaults;
    /// the loader refuses a pair the shape check let through.
    #[test]
    fn the_draft_knobs_take_their_accepted_forms_refuse_the_rest_and_keep_defaults_unset() {
        let unset = Knobs::parse(None, None, None, None).unwrap();
        assert_eq!(0.0, unset.noise);
        assert_eq!(1.0, unset.edge);
        assert_eq!(None, unset.beta);
        assert_eq!(0, unset.n_cuts);
        let blank = Knobs::parse(Some(" "), Some(" "), Some(" "), None).unwrap();
        assert_eq!(0.0, blank.noise);
        assert_eq!(None, blank.beta);
        assert_eq!(
            Ok(Knobs {
                noise: 0.5,
                edge: -0.6,
                beta: Some(2.0),
                ..Knobs::default()
            }),
            Knobs::parse(Some("0.5"), Some("-0.6"), Some("2"), None)
        );
        for raw in ["0:0.3", "1:2", "1:0.3,1:0.4", "a:b", "1:nan"] {
            assert!(
                Knobs::parse(None, None, None, Some(raw)).is_err(),
                "{raw:?}"
            );
        }
        assert!(Knobs::parse(Some("-0.1"), None, None, None).is_err());
        assert!(Knobs::parse(None, None, Some("0"), None).is_err());
    }

    /// Port-added: `parseCuts` accepts trimmed pairs up to 16, and `cutFor`
    /// picks the largest configured stream count not above the pass's.
    #[test]
    fn parse_cuts_accepts_trimmed_pairs_up_to_16_and_cut_for_picks_the_largest_floor() {
        let mut out = [Cut::default(); MAX_CUTS];
        assert_eq!(
            2,
            parse_cuts(" 1 : 0.3 , 4 : 0.5 ", &mut out).unwrap()
        );
        assert_eq!(
            Cut {
                streams: 1,
                cut: 0.3
            },
            out[0]
        );
        assert_eq!(
            Cut {
                streams: 4,
                cut: 0.5
            },
            out[1]
        );
        let k = Knobs::parse(None, None, None, Some("1:0.3,4:0.5")).unwrap();
        assert_eq!(0.3, k.cut_for(2, 0.9));
        assert_eq!(0.5, k.cut_for(4, 0.9));
        assert_eq!(0.5, k.cut_for(8, 0.9));
        let k = Knobs::parse(None, None, None, Some("1:0.3,4:0.5")).unwrap();
        assert_eq!(2, k.n_cuts);
        assert_eq!(0.9, k.cut_for(0, 0.9));
        for raw in ["1:0", "2:1", "1:0.3"] {
            assert!(parse_cuts(raw, &mut out).is_ok(), "{raw:?}");
        }
        for raw in ["", " ", "1", "1:", ":0.3", "1:0.3,", ",1:0.3", "1:0.3:0.4", "1-0.3"] {
            assert_eq!(Err(Error), parse_cuts(raw, &mut out), "{raw:?}");
        }
        let seventeen = (1..=17)
            .map(|s| format!("{s}:0.5"))
            .collect::<Vec<_>>()
            .join(",");
        assert_eq!(Err(Error), parse_cuts(&seventeen, &mut out));
    }
}
