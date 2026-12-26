//! The serving line names available proposals without promising a request
//! will use one.
//!
//! Port of `zig/src/server/draft_line.zig` (72 lines).

use tensorfold_engine::{DraftKv, DraftSources, Info, KvDtype, KvScope};

/// The serving line's draft sources and draft KV, from the engine's info.
///
/// Upstream: `shown` (draft_line.zig:5).
#[must_use]
pub fn shown(no_drafts: bool, info: &Info) -> Shown {
    Shown {
        off: no_drafts || info.plain_only,
        sources: info.draft_sources.clone(),
        kv: info.draft_kv,
    }
}

/// What the serving line prints after `drafts:`.
///
/// Upstream: `Shown` (draft_line.zig:9).
#[derive(Clone, Debug, PartialEq)]
pub struct Shown {
    pub off: bool,
    pub sources: DraftSources,
    pub kv: Option<DraftKv>,
}

impl Shown {
    /// The serving line's text.
    ///
    /// Upstream: `Shown.format` (draft_line.zig:14).
    #[must_use]
    pub fn format(&self) -> String {
        if self.off {
            return "off".to_string();
        }
        let head = self.sources.mtp || self.sources.drafter.is_some();
        let mut out = String::new();
        if self.sources.mtp {
            out.push_str("MTP");
        }
        if let Some(d) = &self.sources.drafter {
            if self.sources.mtp {
                out.push_str(" + ");
            }
            one_line(&mut out, &d.kind);
            if !d.name.is_empty() {
                out.push_str(" (");
                one_line(&mut out, &d.name);
                out.push(')');
            }
        }
        if self.sources.copies {
            out.push_str(if head { " + copies" } else { "copies only" });
        }
        if !head && !self.sources.copies {
            out.push_str("none");
        }
        if let Some(kv) = self.kv {
            let scope = match kv.scope {
                KvScope::Stream => "per stream",
                KvScope::StreamLimit => "per stream at maximum context",
                KvScope::Rank => "per rank",
            };
            let dtype = match kv.dtype {
                KvDtype::Bf16 => "bf16",
                KvDtype::F16 => "f16",
                KvDtype::Fp8 => "fp8",
                KvDtype::Fp8Bf16 => "fp8_bf16",
            };
            out.push_str(&format!(
                ", draft KV {} bytes, {dtype}, {scope}",
                kv.bytes
            ));
        }
        out
    }
}

fn one_line(out: &mut String, text: &str) {
    for c in text.chars() {
        out.push(if c.is_control() { ' ' } else { c });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_engine::DraftNamed;

    /// Upstream: `draft_line.zig:44  test "draft sources: serving line text
    /// reflects engine info and off overrides"`.
    #[test]
    fn draft_sources_serving_line_text_reflects_engine_info_and_off_overrides() {
        struct Case {
            sources: DraftSources,
            no_drafts: bool,
            plain_only: bool,
            kv: Option<DraftKv>,
            text: &'static str,
        }
        let named = |kind: &str, name: &str| DraftNamed {
            kind: kind.to_string(),
            name: name.to_string(),
        };
        let cases = [
            Case {
                sources: DraftSources {
                    copies: true,
                    ..DraftSources::default()
                },
                no_drafts: false,
                plain_only: false,
                kv: None,
                text: "copies only",
            },
            Case {
                sources: DraftSources {
                    copies: true,
                    mtp: true,
                    drafter: None,
                },
                no_drafts: false,
                plain_only: false,
                kv: None,
                text: "MTP + copies",
            },
            Case {
                sources: DraftSources {
                    copies: false,
                    mtp: true,
                    drafter: None,
                },
                no_drafts: false,
                plain_only: false,
                kv: None,
                text: "MTP",
            },
            Case {
                sources: DraftSources {
                    copies: true,
                    mtp: false,
                    drafter: Some(named("DFlash2", "z-lab/Qwen3.8-27B-DFlash2")),
                },
                no_drafts: false,
                plain_only: false,
                kv: None,
                text: "DFlash2 (z-lab/Qwen3.8-27B-DFlash2) + copies",
            },
            Case {
                sources: DraftSources {
                    copies: false,
                    mtp: false,
                    drafter: Some(named("DSpark", "")),
                },
                no_drafts: false,
                plain_only: false,
                kv: Some(DraftKv {
                    bytes: 8192,
                    dtype: KvDtype::Bf16,
                    scope: KvScope::Stream,
                }),
                text: "DSpark, draft KV 8192 bytes, bf16, per stream",
            },
            Case {
                sources: DraftSources {
                    copies: false,
                    mtp: false,
                    drafter: Some(named("EAGLE", "example/draft")),
                },
                no_drafts: false,
                plain_only: false,
                kv: None,
                text: "EAGLE (example/draft)",
            },
            Case {
                sources: DraftSources::default(),
                no_drafts: false,
                plain_only: false,
                kv: None,
                text: "none",
            },
            Case {
                sources: DraftSources {
                    copies: true,
                    mtp: true,
                    drafter: None,
                },
                no_drafts: true,
                plain_only: false,
                kv: None,
                text: "off",
            },
            Case {
                sources: DraftSources {
                    copies: true,
                    mtp: true,
                    drafter: None,
                },
                no_drafts: false,
                plain_only: true,
                kv: None,
                text: "off",
            },
            Case {
                sources: DraftSources {
                    copies: false,
                    mtp: false,
                    drafter: Some(named("DFlash2", "example/one\ntwo\r\x1b")),
                },
                no_drafts: false,
                plain_only: false,
                kv: None,
                text: "DFlash2 (example/one two  )",
            },
        ];
        for c in cases {
            let info = Info {
                plain_only: c.plain_only,
                draft_sources: c.sources,
                draft_kv: c.kv,
                ..Info::default()
            };
            let got = shown(c.no_drafts, &info).format();
            assert_eq!(got, c.text);
        }
    }

    /// Upstream: `draft_line.zig:64  test "draft sources: resolved directories
    /// retain the original drafter name in engine options"`.
    #[test]
    fn draft_sources_resolved_directories_retain_the_original_drafter_name() {
        use crate::cli;
        use crate::cli_args::Args;

        let args = Args {
            drafter: Some("cache/drafter".to_string()),
            drafter_name: Some("example/DFlash2".to_string()),
            ..Args::default()
        };
        let o = cli::request("cache/target", "qwen3_5", &args).expect("request");
        assert_eq!(o.drafter, Some("cache/drafter"));
        assert_eq!(o.drafter_name, Some("example/DFlash2"));
        let direct_args = Args {
            drafter: Some("local-drafter".to_string()),
            ..Args::default()
        };
        let direct = cli::request("cache/target", "qwen3_5", &direct_args).expect("request");
        assert_eq!(direct.drafter_name, Some("local-drafter"));
    }
}
