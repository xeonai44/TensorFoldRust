//! A drafter release published before format v1 (Kolibri-1's two on the Hub)
//! as a v1 Config, under the same checks.
//!
//! Port of `zig/src/core/drafter_published.zig` (131 lines).
//!
//! Adaptations from upstream:
//! - The arena and allocator arguments are gone: `parse` returns an owned
//!   `Config` (`String`/`Vec` fields), and `Release` owns its manifest, vocab
//!   and `Names` table (`Names`' fixed strings stay static).
//! - `open` takes a `&Path`; config and vocabulary reads are bounded safe
//!   reads, and the weights' header is read by `drafter_layout::read_header`.
//! - The f64 fields use the release module's upstream-compatible float
//!   decoding (overflowing literals and `"inf"` become infinity so `validate`
//!   names them).

use crate::drafter_layout as layout;
use crate::drafter_release::{self as release, Error, Why};
use serde::Deserialize;
use std::path::Path;

/// Context rows a published drafter attends to: the window both were trained
/// with (not in their config.json) (`drafter_published.zig:10  window`).
pub const WINDOW: u32 = 2048;
/// The weights' file name in a published release (not in their config.json)
/// (`drafter_published.zig:12  weights`).
pub const WEIGHTS: &str = "model.safetensors";

/// A published config.json's architecture and what it is in the format
/// (`drafter_published.zig:15  Arch`).
#[derive(Clone, Copy, Debug)]
struct Arch {
    name: &'static str,
    as_arch: release::Architecture,
    names: layout::Names,
}

/// Upstream: `drafter_published.zig:17  archs`.
const ARCHS: [Arch; 2] = [
    Arch {
        name: "kolibri1-eagle3-drafter",
        as_arch: release::Architecture::Eagle3,
        names: layout::Names {
            layers: "blocks",
            own_target: true,
            unused: &[],
        },
    },
    Arch {
        name: "kolibri1-block-drafter",
        as_arch: release::Architecture::BlockDrafter,
        names: layout::Names {
            layers: "layers",
            own_target: true,
            unused: &["inp.weight"],
        },
    },
];

/// The published config.json, field for field (unknown fields refused)
/// (`drafter_published.zig:23  Published`).
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Published {
    architecture: String,
    target: String,
    drafter: PublishedDrafter,
    /// 0-based layers whose normed outputs the drafter reads
    taps: Vec<u32>,
    draft_vocab: String,
    draft_vocab_size: u32,
    #[serde(default)]
    serving: Option<PublishedServing>,
    #[serde(default)]
    #[allow(dead_code)] // parsed and type-checked for compatibility, as upstream
    training_tokens: Option<u64>,
    #[serde(default)]
    #[allow(dead_code)] // parsed and type-checked for compatibility, as upstream
    training_steps: Option<u64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PublishedDrafter {
    hidden: u32,
    heads: u32,
    head_dim: u32,
    ffn: u32,
    layers: u32,
    taps: u32,
    #[serde(deserialize_with = "release_de_f64")]
    eps: f64,
    #[serde(deserialize_with = "release_de_f64")]
    theta: f64,
    #[serde(default = "default_block")]
    block: u32,
    #[serde(default)]
    chain_ctx: bool,
    #[serde(default)]
    row0_chain: bool,
    #[serde(default)]
    pred_rank: u32,
    #[serde(default)]
    spine_rank: u32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PublishedServing {
    depth: u32,
    quant: release::Weight,
    head: release::Weight,
}

fn default_block() -> u32 {
    1
}

/// The target a published release names by repo, with the adapter of the
/// target the server loaded (`drafter_published.zig:47  Target`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Target<'a> {
    pub repo: &'a str,
    pub adapter: release::Adapter,
}

/// A published release read whole: its Config in the format's terms, its draft
/// vocabulary, how the file names tensors
/// (`drafter_published.zig:50  Release`).
#[derive(Clone, Debug, PartialEq)]
pub struct Release {
    pub manifest: release::Manifest,
    pub vocab: Vec<u32>,
    pub names: layout::Names,
}

impl Release {
    /// `drafter_published.zig:55  open` with owned paths and bounded safe
    /// reads.
    pub fn open(dir: &Path, target: Target<'_>, why: &mut Why) -> Result<Release, Error> {
        let text = release::read_limited(dir, "config.json", 1 << 20)?;
        let text = String::from_utf8(text).map_err(|_| {
            why.set("config.json does not parse as a published drafter release (SyntaxError)");
            Error::BadDrafterRelease
        })?;
        let got = parse(&text, target, why)?;
        let m = release::Manifest { config: got.config };
        release::validate(&m.config, why)?;
        release::check(&m.config, target.adapter, why)?;
        let vt = release::read_limited(dir, &m.config.draft_vocab.file, 64 << 20)?;
        let vt = String::from_utf8(vt).map_err(|_| {
            why.set(format!(
                "{} is not a JSON array of token ids (SyntaxError)",
                m.config.draft_vocab.file
            ));
            Error::BadDrafterRelease
        })?;
        let vocab = release::parse_vocab(&m.config, &vt, why)?;
        let header = layout::read_header(dir, WEIGHTS, why)?;
        layout::check_weights_named(&m.config, &header, got.names, why)?;
        Ok(Release {
            manifest: m,
            vocab,
            names: got.names,
        })
    }
}

/// Whether `text` is a published config.json (its architecture one of
/// `archs`); a v1 release says "format" (`drafter_published.zig:76  declared`).
pub fn declared(text: &str) -> bool {
    #[derive(Deserialize)]
    struct Probe {
        #[serde(default)]
        architecture: String,
    }
    let Ok(p) = serde_json::from_str::<Probe>(text) else {
        return false;
    };
    ARCHS.iter().any(|a| a.name == p.architecture)
}

/// The published `text` as the format's Config over `target`; validate and
/// check still run after (`drafter_published.zig:86  parse`).
pub fn parse(text: &str, target: Target<'_>, why: &mut Why) -> Result<Parsed, Error> {
    let p: Published = serde_json::from_str(&normalized_json(text)).map_err(|e| {
        why.set(format!(
            "config.json does not parse as a published drafter release ({})",
            release::json_error_name(&e)
        ));
        Error::BadDrafterRelease
    })?;
    let Some(arch) = ARCHS.iter().copied().find(|a| a.name == p.architecture) else {
        why.set(format!(
            "architecture \"{}\" is not a published drafter release ({} or {})",
            p.architecture, ARCHS[0].name, ARCHS[1].name
        ));
        return Err(Error::BadDrafterRelease);
    };
    if p.target != target.repo {
        why.set(format!(
            "the release drafts for {}; the loaded target is {}",
            p.target, target.repo
        ));
        return Err(Error::BadDrafterRelease);
    }
    let s = &p.drafter;
    if s.taps as usize != p.taps.len() {
        why.set(format!(
            "drafter taps {}, but {} layers listed",
            s.taps,
            p.taps.len()
        ));
        return Err(Error::BadDrafterRelease);
    }
    if arch.as_arch == release::Architecture::BlockDrafter && !(s.chain_ctx && s.row0_chain) {
        why.set("a block drafter serves with chain_ctx and row0_chain only".to_owned());
        return Err(Error::BadDrafterRelease);
    }
    // a layer's output is the stream after layer + 1 layers
    let ids: Vec<u32> = p.taps.iter().map(|layer| layer + 1).collect();
    let t = target.adapter;
    let serving = match &p.serving {
        Some(v) => release::Serving {
            depth: v.depth,
            body: v.quant,
            head: v.head,
        },
        None => release::Serving {
            depth: 2,
            body: release::Weight::Bf16,
            head: release::Weight::Bf16,
        },
    };
    Ok(Parsed {
        config: release::Config {
            format: release::FORMAT.to_owned(),
            version: release::VERSION,
            architecture: arch.as_arch,
            target: release::Target {
                repo: p.target,
                revision: String::new(),
                layers: t.layers,
                hidden: t.hidden,
                vocab: t.vocab,
                embed_scale: t.embed_scale,
                tied: t.tied,
                softcap: t.softcap,
                head_bias: t.head_bias,
            },
            taps: release::Taps {
                row_bytes: u32::try_from(ids.len() * t.hidden as usize * 2)
                    .expect("published row_bytes fits u32"),
                ids,
                stream: release::Stream::Residual,
                normed: true,
                dtype: release::Dtype::Bf16,
            },
            drafter: release::Shape {
                hidden: s.hidden,
                heads: s.heads,
                head_dim: s.head_dim,
                ffn: s.ffn,
                layers: s.layers,
                block: s.block,
                window: WINDOW,
                eps: s.eps,
                theta: s.theta,
                pred_rank: s.pred_rank,
                spine_rank: s.spine_rank,
            },
            draft_vocab: release::Vocab {
                file: p.draft_vocab,
                size: p.draft_vocab_size,
            },
            weights: WEIGHTS.to_owned(),
            serving,
        },
        names: arch.names,
    })
}

/// Upstream `parse`'s returned `{ config, names }` (`drafter_published.zig:86`).
#[derive(Clone, Debug, PartialEq)]
pub struct Parsed {
    pub config: release::Config,
    pub names: layout::Names,
}

/// The release module's float visitor, reused for this config's eps/theta.
fn release_de_f64<'de, D>(deserializer: D) -> Result<f64, D::Error>
where
    D: serde::Deserializer<'de>,
{
    release::de_f64_public(deserializer)
}

/// Same overflowing-number normalization the v1 release parser uses.
fn normalized_json(text: &str) -> String {
    release::normalize_overflow_numbers_public(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    const ADAPTER: release::Adapter = release::Adapter {
        layers: 6,
        hidden: 8,
        vocab: 16,
        embed_scale: 1.0,
        tied: false,
        softcap: None,
        head_bias: false,
    };

    fn target() -> Target<'static> {
        Target {
            repo: "test/small",
            adapter: ADAPTER,
        }
    }

    const EAGLE: &str = r#"{"architecture": "kolibri1-eagle3-drafter", "target": "test/small",
 "drafter": {"hidden": 8, "heads": 2, "head_dim": 4, "ffn": 16, "eps": 1e-06, "theta": 10000.0, "layers": 1, "taps": 3},
 "taps": [2, 4, 5], "draft_vocab": "draft_vocab.json", "draft_vocab_size": 5,
 "training_tokens": 10, "training_steps": 2}"#;

    const BLOCK: &str = r#"{"architecture": "kolibri1-block-drafter", "target": "test/small",
 "drafter": {"hidden": 8, "heads": 2, "head_dim": 4, "ffn": 16, "layers": 2, "taps": 3, "block": 4,
  "eps": 1e-06, "theta": 10000.0, "chain_ctx": true, "row0_chain": true, "pred_rank": 2, "spine_rank": 2},
 "taps": [2, 4, 5], "draft_vocab": "draft_vocab.json", "draft_vocab_size": 5,
 "serving": {"depth": 2, "quant": "fp8", "head": "nvfp4"}, "training_tokens": 10, "training_steps": 2}"#;

    #[derive(Clone)]
    struct Case {
        config: String,
        vocab: String,
        skip: Option<String>,
        extra: Option<String>,
        f32_norms: bool,
    }

    impl Default for Case {
        fn default() -> Case {
            Case {
                config: EAGLE.to_owned(),
                vocab: "[3, 1, 4, 15, 9]".to_owned(),
                skip: None,
                extra: None,
                f32_norms: false,
            }
        }
    }

    struct TempDir {
        path: std::path::PathBuf,
    }

    impl TempDir {
        fn new(label: &str) -> TempDir {
            use std::sync::atomic::{AtomicU64, Ordering};
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("tf-drafter-{label}-{}-{n}", std::process::id()));
            std::fs::create_dir_all(&path).expect("temp dir creates");
            TempDir { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    /// A safetensors image of every tensor `config` implies under its
    /// published names (bf16 zeros; norms f32 if asked)
    /// (`drafter_published_test.zig:28`).
    fn image(case: &Case) -> Result<Vec<u8>, Error> {
        use std::fmt::Write as _;
        let mut why = Why::default();
        let got = parse(&case.config, target(), &mut why)?;
        let mut header = String::from("{");
        let mut at: usize = 0;
        let mut first = true;
        let mut entries: Vec<(String, [usize; 2], u8)> = Vec::new();
        for w in layout::expected(&got.config) {
            if w.name.starts_with("target.") {
                continue;
            }
            let name = got.names.of(&w.name);
            if case.skip.as_deref() == Some(name.as_str()) {
                continue;
            }
            entries.push((name, w.shape, w.rank));
        }
        if let Some(e) = &case.extra {
            entries.push((e.clone(), [8, 8], 2));
        }
        for (name, sh, rank) in entries {
            let wide = case.f32_norms && rank == 1;
            let n = (if wide { 4 } else { 2 }) * sh[0] * if rank == 2 { sh[1] } else { 1 };
            if !first {
                header.push(',');
            }
            first = false;
            let dt = if wide { "F32" } else { "BF16" };
            if rank == 2 {
                write!(
                    header,
                    "\"{name}\":{{\"dtype\":\"{dt}\",\"shape\":[{},{}],\"data_offsets\":[{},{}]}}",
                    sh[0],
                    sh[1],
                    at,
                    at + n
                )
                .expect("header writes");
            } else {
                write!(
                    header,
                    "\"{name}\":{{\"dtype\":\"{dt}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
                    sh[0],
                    at,
                    at + n
                )
                .expect("header writes");
            }
            at += n;
        }
        header.push_str(",\"__metadata__\":{\"format\":\"pt\"}}");
        let mut out = vec![0u8; 8 + header.len() + at];
        out[..8].copy_from_slice(&(header.len() as u64).to_le_bytes());
        out[8..8 + header.len()].copy_from_slice(header.as_bytes());
        Ok(out)
    }

    fn open_case(case: &Case, why: &mut Why) -> Result<Release, Error> {
        let bytes = image(case)
            .unwrap_or_else(|_| image(&Case::default()).expect("the default fixture image builds"));
        let tmp = TempDir::new("published");
        std::fs::write(tmp.path.join("config.json"), &case.config).expect("config writes");
        std::fs::write(tmp.path.join("draft_vocab.json"), &case.vocab).expect("vocab writes");
        std::fs::write(tmp.path.join("model.safetensors"), bytes).expect("weights write");
        Release::open(&tmp.path, target(), why)
    }

    fn expect_refused(case: &Case, words: &[&str]) {
        let mut why = Why::default();
        let err = match open_case(case, &mut why) {
            Ok(_) => panic!("the published release should be refused"),
            Err(e) => e,
        };
        assert!(
            matches!(err, Error::BadDrafterRelease | Error::AdapterMismatch),
            "unexpected refusal: {err:?}"
        );
        for word in words {
            assert!(
                why.text().contains(word),
                "refusal \"{}\" does not name \"{word}\"",
                why.text()
            );
        }
    }

    /// `base` with `from` replaced by `to` refused, naming each of `words`
    /// (`drafter_published_test.zig:100`).
    fn expect_edited(base: &str, from: &str, to: &str, words: &[&str]) {
        let text = base.replace(from, to);
        assert_ne!(text, base);
        expect_refused(
            &Case {
                config: text,
                ..Case::default()
            },
            words,
        );
    }

    /// Upstream `drafter_published_test.zig:107`: "an EAGLE-3 release opens:
    /// taps after layers 3, 5, 6; one row a pass; layer names under blocks; f32
    /// norms".
    #[test]
    fn an_eagle3_release_opens_taps_after_layers_3_5_6_one_row_a_pass_layer_names_under_blocks_f32_norms()
     {
        let mut why = Why::default();
        let r = open_case(
            &Case {
                f32_norms: true,
                ..Case::default()
            },
            &mut why,
        )
        .expect("the EAGLE-3 release opens");
        let c = &r.manifest.config;
        assert_eq!(c.architecture, release::Architecture::Eagle3);
        assert_eq!(c.taps.ids, vec![3, 5, 6]);
        assert_eq!(c.taps.row_bytes, 3 * 8 * 2);
        assert_eq!(c.drafter.block, 1);
        assert_eq!(c.drafter.window, WINDOW);
        assert_eq!(
            c.serving,
            release::Serving {
                depth: 2,
                body: release::Weight::Bf16,
                head: release::Weight::Bf16,
            }
        );
        assert_eq!(r.vocab, vec![3, 1, 4, 15, 9]);
        assert_eq!(r.names.of("layers.0.q.weight"), "blocks.0.q.weight");
        assert!(declared(EAGLE) && declared(BLOCK));
    }

    /// Upstream `drafter_published_test.zig:125`: "a block release opens with
    /// its serving defaults, and its unused inp.weight is admitted by name".
    #[test]
    fn a_block_release_opens_with_its_serving_defaults_and_its_unused_inp_weight_is_admitted_by_name()
     {
        let mut why = Why::default();
        let r = open_case(
            &Case {
                config: BLOCK.to_owned(),
                extra: Some("inp.weight".to_owned()),
                ..Case::default()
            },
            &mut why,
        )
        .expect("the block release opens");
        let c = &r.manifest.config;
        assert_eq!(c.architecture, release::Architecture::BlockDrafter);
        assert_eq!(
            c.serving,
            release::Serving {
                depth: 2,
                body: release::Weight::Fp8,
                head: release::Weight::Nvfp4,
            }
        );
        assert_eq!(c.drafter.block, 4);
        expect_refused(
            &Case {
                extra: Some("inp.weight".to_owned()),
                ..Case::default()
            },
            &["inp.weight", "does not name"],
        );
    }

    /// Upstream `drafter_published_test.zig:136`: "a published release with the
    /// wrong layout is refused, naming what is wrong".
    #[test]
    fn a_published_release_with_the_wrong_layout_is_refused_naming_what_is_wrong() {
        expect_edited(
            EAGLE,
            "kolibri1-eagle3-drafter",
            "kolibri1-mtp",
            &["kolibri1-mtp", "not a published drafter release"],
        );
        expect_edited(
            EAGLE,
            "\"layers\": 1,",
            "\"layers\": 1, \"rope\": 1,",
            &["does not parse"],
        );
        expect_edited(
            EAGLE,
            "\"taps\": 3}",
            "\"taps\": 2}",
            &["taps 2", "3 layers"],
        );
        expect_edited(
            EAGLE,
            "\"layers\": 1,",
            "\"layers\": 1, \"block\": 4,",
            &["eagle3", "block 1"],
        );
        expect_edited(
            BLOCK,
            "\"chain_ctx\": true",
            "\"chain_ctx\": false",
            &["chain_ctx"],
        );
        expect_edited(EAGLE, "[2, 4, 5]", "[2, 4, 6]", &["tap 7", "6 layers"]);
        expect_refused(
            &Case {
                skip: Some("blocks.0.q.weight".to_owned()),
                ..Case::default()
            },
            &["has no blocks.0.q.weight"],
        );
        expect_refused(
            &Case {
                config: BLOCK.to_owned(),
                skip: Some("layers.1.ck.weight".to_owned()),
                ..Case::default()
            },
            &["has no layers.1.ck.weight"],
        );
        expect_refused(
            &Case {
                extra: Some("target.head".to_owned()),
                ..Case::default()
            },
            &["target.head", "does not name"],
        );
    }

    /// Upstream `drafter_published_test.zig:148`: "a release for another
    /// target, or with a vocabulary that does not fit it, is refused by name".
    #[test]
    fn a_release_for_another_target_or_with_a_vocabulary_that_does_not_fit_it_is_refused_by_name() {
        expect_edited(
            EAGLE,
            "\"target\": \"test/small\"",
            "\"target\": \"test/other\"",
            &["test/other", "test/small"],
        );
        expect_edited(
            EAGLE,
            "\"hidden\": 8",
            "\"hidden\": 16",
            &["hidden 16", "target's 8"],
        );
        expect_refused(
            &Case {
                vocab: "[3, 1, 4, 15]".to_owned(),
                ..Case::default()
            },
            &["4 ids", "says 5"],
        );
        expect_refused(
            &Case {
                vocab: "[3, 1, 4, 15, 16]".to_owned(),
                ..Case::default()
            },
            &["16", "vocab of 16"],
        );
        expect_refused(
            &Case {
                vocab: "[3, 1, 4, 3, 9]".to_owned(),
                ..Case::default()
            },
            &["3 appears twice"],
        );
        expect_edited(
            EAGLE,
            "\"draft_vocab_size\": 5",
            "\"draft_vocab_size\": 17",
            &["17 outside 1..16"],
        );
    }

    /// Upstream `drafter_published_test.zig:157`: "a v1 release is not a
    /// published one".
    #[test]
    fn a_v1_release_is_not_a_published_one() {
        assert!(!declared(
            "{\"format\": \"tensorfold-drafter\", \"version\": 1}"
        ));
        assert!(!declared("not json"));
    }
}
