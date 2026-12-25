//! Reference-conditioned semantic CFG; built-in voices remain unguided and
//! disabled mode ignores the header.
//!
//! Port of `zig/src/server/drama_cfg.zig` (117 lines). The CLI flag table
//! (`--cfg-gamma`, `--cfg-allow-request-gamma`, `--cfg-force-guided`,
//! `--cfg-batched`) keeps its pure parse and option builder here; the native
//! serve CLI stays outside the server crate.

use crate::drama_prompt;
use crate::errors::Refused;
use crate::Text;

/// Upstream: `drama_cfg.zig:7  pub const flags`.
pub const FLAGS: [crate::cli_flag::Flag<'static>; 4] = [
    crate::cli_flag::Flag { name: "--cfg-gamma", kind: crate::cli_flag::Kind::Value, choices: &[], native: true, advertised: true, native_values: None, path: false },
    crate::cli_flag::Flag { name: "--cfg-allow-request-gamma", kind: crate::cli_flag::Kind::StoreTrue, choices: &[], native: true, advertised: true, native_values: None, path: false },
    crate::cli_flag::Flag { name: "--cfg-force-guided", kind: crate::cli_flag::Kind::StoreTrue, choices: &[], native: true, advertised: true, native_values: None, path: false },
    crate::cli_flag::Flag { name: "--cfg-batched", kind: crate::cli_flag::Kind::StoreTrue, choices: &[], native: true, advertised: true, native_values: None, path: false },
];

/// Why guidance was refused: CFG options need the Drama speech model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GuidanceRequiresDrama;

impl std::fmt::Display for GuidanceRequiresDrama {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("GuidanceRequiresDrama")
    }
}

impl std::error::Error for GuidanceRequiresDrama {}

/// Applies the CFG flags to an engine open request.
///
/// Upstream: `drama_cfg.zig:43  pub fn withGuidance`.
///
/// # Errors
/// [`GuidanceRequiresDrama`] when guidance is enabled for another model.
pub fn with_guidance<'a>(
    f: Flags,
    request: tensorfold_engine::Open<'a>,
) -> Result<tensorfold_engine::Open<'a>, GuidanceRequiresDrama> {
    if f.options().is_some() && request.model_type != "fish_omni" {
        return Err(GuidanceRequiresDrama);
    }
    let mut out = request;
    out.cfg_enabled = f.options().is_some();
    out.cfg_batched = f.batched;
    Ok(out)
}

/// Upstream: `Options` (drama_cfg.zig:13).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Options {
    pub gamma: f32,
    pub request_gamma: bool,
    pub force_guided: bool,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            gamma: 1.0,
            request_gamma: false,
            force_guided: false,
        }
    }
}

/// Upstream: `Flags` (drama_cfg.zig:14).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Flags {
    pub gamma: f32,
    pub request_gamma: bool,
    pub force_guided: bool,
    pub batched: bool,
}

/// `flags.set`'s refusal: a `--cfg-gamma` outside 0 (off) or 1..=5.
///
/// Upstream: `error{BadGamma}`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BadGamma;

impl std::fmt::Display for BadGamma {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadGamma")
    }
}

impl std::error::Error for BadGamma {}

impl Flags {
    /// Upstream: `options` (drama_cfg.zig:20).
    pub fn options(self) -> Option<Options> {
        if self.gamma == 0.0 && !self.request_gamma {
            return None;
        }
        Some(Options {
            gamma: if self.gamma == 0.0 { 1.0 } else { self.gamma },
            request_gamma: self.request_gamma,
            force_guided: self.force_guided,
        })
    }

    /// Upstream: `set` (drama_cfg.zig:25).
    pub fn set(&mut self, name: &str, text: &str) -> Result<bool, BadGamma> {
        if name == "--cfg-gamma" {
            let g = crate::tool_params::py_float(text).ok_or(BadGamma)?;
            if !(g == 0.0 || valid(g)) {
                return Err(BadGamma);
            }
            self.gamma = g as f32;
        } else if name == "--cfg-allow-request-gamma" {
            self.request_gamma = true;
        } else if name == "--cfg-force-guided" {
            self.force_guided = true;
        } else if name == "--cfg-batched" {
            self.batched = true;
        } else {
            return Ok(false);
        }
        Ok(true)
    }
}

/// Upstream: `valid` (drama_cfg.zig:45).
pub fn valid(g: f64) -> bool {
    (1.0..=5.0).contains(&g)
}

/// Upstream: `gamma` (drama_cfg.zig:49).
pub fn gamma(options: Options, sent: Option<&str>) -> Option<f32> {
    if !options.request_gamma {
        return Some(options.gamma);
    }
    let Some(text) = sent else {
        return Some(options.gamma);
    };
    let g = crate::tool_params::py_float(text)?;
    if valid(g) {
        Some(g as f32)
    } else {
        None
    }
}

/// Upstream: `active` (drama_cfg.zig:55).
pub fn active(options: Option<Options>, g: f32, referenced: bool) -> bool {
    let Some(o) = options else {
        return false;
    };
    referenced && (g != 1.0 || o.force_guided)
}

/// Upstream: `Guide` (drama_cfg.zig:60).
#[derive(Clone, Debug, PartialEq)]
pub struct Guide {
    pub rows: Vec<[i32; 11]>,
    pub gamma: f32,
}

/// Upstream: `guide` (drama_cfg.zig:62). Returns empty rows and gamma 1 when
/// guidance is inactive.
pub fn guide(
    text: &Text,
    options: Option<Options>,
    g: f32,
    input: &str,
    referenced: bool,
) -> Result<Guide, Refused> {
    if !active(options, g, referenced) {
        return Ok(Guide {
            rows: Vec::new(),
            gamma: 1.0,
        });
    }
    let tokens = drama_prompt::encode_counted(text, input).ids;
    let rows = drama_prompt::rows(&tokens).map_err(|_| {
        Refused::server("the tokenizer cannot encode the unconditional prompt")
    })?;
    Ok(Guide { rows, gamma: g })
}

/// The explicit default with gamma 1 (Zig's `Guide{ .rows = &.{}, .gamma = 1 }`).
impl Guide {
    pub fn unguided() -> Guide {
        Guide {
            rows: Vec::new(),
            gamma: 1.0,
        }
    }
}

impl Default for Guide {
    fn default() -> Guide {
        Guide::unguided()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::drama_prompt;

    /// Upstream: `drama_cfg.zig:76  test "CFG header validation and fixed
    /// policy match the CUDA recipe"`.
    #[test]
    fn cfg_header_validation_and_fixed_policy_match_the_cuda_recipe() {
        let fixed = Options {
            gamma: 1.5,
            request_gamma: false,
            force_guided: false,
        };
        assert_eq!(gamma(fixed, Some("nonsense")), Some(1.5));
        let open = Options {
            gamma: 1.5,
            request_gamma: true,
            force_guided: false,
        };
        assert_eq!(gamma(open, None), Some(1.5));
        for (sent, want) in [
            ("1", 1.0f32),
            (" 1.5 ", 1.5),
            ("3", 3.0),
            ("5", 5.0),
        ] {
            assert_eq!(gamma(open, Some(sent)), Some(want));
        }
        for bad in ["0", "0.99", "5.01", "nan", "inf", "", "2x"] {
            assert_eq!(gamma(open, Some(bad)), None, "{bad}");
        }
    }

    /// Upstream: `drama_cfg.zig:88  test "CFG activation requires reference
    /// and configured policy including forced gamma one"`.
    #[test]
    fn cfg_activation_requires_reference_and_configured_policy() {
        assert!(Flags::default().options().is_none());
        let options = Flags {
            gamma: 1.5,
            ..Flags::default()
        }
        .options();
        assert!(active(options, 1.5, true));
        assert!(!active(options, 1.5, false));
        assert!(!active(options, 1.0, true));
        assert!(!active(None, 1.5, true));
        assert!(active(
            Some(Options {
                force_guided: true,
                ..Options::default()
            }),
            1.0,
            true
        ));
        assert!(!active(
            Some(Options {
                force_guided: true,
                ..Options::default()
            }),
            1.0,
            false
        ));
    }

    /// Upstream: `drama_cfg.zig:101` — the flag parse half of the native CLI
    /// test: defaults, valid gamma, bad gamma and unknown flag.
    #[test]
    fn cfg_flags_validate_gamma_and_report_unknown_flags() {
        let mut f = Flags::default();
        assert_eq!(f.set("--other", "x"), Ok(false));
        assert_eq!(f.set("--cfg-gamma", "nan"), Err(BadGamma));
        assert_eq!(f.set("--cfg-gamma", "6"), Err(BadGamma));
        assert_eq!(f.set("--cfg-gamma", "0"), Ok(true));
        assert!(f.options().is_none());
        assert_eq!(f.set("--cfg-gamma", "1.5"), Ok(true));
        assert_eq!(f.set("--cfg-batched", ""), Ok(true));
        let o = f.options().unwrap();
        assert_eq!(o.gamma, 1.5);
        assert!(f.batched);
        let request = crate::drama_cfg::Options {
            request_gamma: true,
            ..Options::default()
        };
        assert_eq!(gamma(request, None), Some(1.0));
    }

    /// Port-added: guidance rows are the plain prompt's rows and only active
    /// with a reference and a guiding gamma.
    #[test]
    fn guide_rows_follow_drama_prompt_and_activity() {
        let inner = tokenizers::Tokenizer::from_bytes(
            br#"{"version":"1.0","truncation":null,"padding":null,"normalizer":null,"pre_tokenizer":{"type":"WhitespaceSplit"},"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"[UNK]":0},"unk_token":"[UNK]"}}"#,
        )
        .unwrap();
        let tokenizer = tensorfold_core::Tokenizer::for_tests(inner);
        let dir = std::env::temp_dir().join(format!(
            "tf-cfg-guide-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("chat_template.jinja"), "{{ messages }}").unwrap();
        let template = tensorfold_core::ChatTemplate::open(&dir).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let text = Text::read(tokenizer, template, vec![]);
        let opts = Options {
            gamma: 1.5,
            request_gamma: false,
            force_guided: false,
        };
        let on = guide(&text, Some(opts), 1.5, "hi", true).unwrap();
        let want = drama_prompt::rows(&drama_prompt::encode_counted(&text, "hi").ids).unwrap();
        assert_eq!(on.rows, want);
        assert_eq!(on.gamma, 1.5);
        let off = guide(&text, Some(opts), 1.5, "hi", false).unwrap();
        assert!(off.rows.is_empty());
        assert_eq!(off.gamma, 1.0);
        let one = guide(
            &text,
            Some(Options {
                gamma: 1.0,
                ..opts
            }),
            1.0,
            "hi",
            true,
        )
        .unwrap();
        assert!(one.rows.is_empty());
    }
}
