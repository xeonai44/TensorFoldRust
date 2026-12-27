//! Nemotron-H admission on HIP before anything loads: the format, every
//! tensor, what is refused, a rank's bytes.
//!
//! Port of `zig/src/families/nemotron/hip/admit.zig` (281 lines) and its
//! `admit_test.zig` (350 lines, 7 tests).

use std::collections::HashSet;

use crate::config::{self, Allow, Config, Format, Width};
use crate::hip_plan as plan;
use crate::hip_tensors as tensors;
use crate::hip_widths as widths;

/// The MLX affine checkpoints the HIP engine reads.
pub const FORMATS: &[&str] = widths::FORMATS;
/// Device bytes a rank keeps for the forward's scratch until the engine counts
/// its own.
pub const SCRATCH_BYTES: u64 = 2 << 30;
/// Rows of the vocabulary head the MTP head drafts among (`draft_ids.txt`).
pub const DRAFT_ROWS: usize = 49152;

/// What admission reads from the model folder
/// (upstream `admit.zig:18  pub const Facts`).
#[derive(Clone, Copy, Debug, Default)]
pub struct Facts<'a> {
    /// config.json's text.
    pub config: &'a [u8],
    /// model.safetensors.index.json's text.
    pub index: &'a str,
    /// The tensor names of mtp-4bit.safetensors; null when the file is not there (no drafts).
    pub mtp: Option<&'a [&'a str]>,
    /// The quantization the MTP head's file states in its metadata; null: none stated.
    pub mtp_quantization: Option<&'a str>,
    /// A living-weights file sits beside the shards.
    pub living: bool,
}

/// The rank asking, the window it serves and the bytes its card grants
/// (upstream `admit.zig:39  pub const Ask`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ask {
    pub world: u32,
    pub rank: u32,
    pub window: u64,
    pub room: u64,
    pub act: u64,
}

impl Default for Ask {
    fn default() -> Self {
        Ask {
            world: 1,
            rank: 0,
            window: 0,
            room: 0,
            act: 2,
        }
    }
}

/// Upstream: `admit.zig:41  pub const Verdict`.
#[derive(Clone, Debug)]
pub struct Verdict {
    pub config: Config,
    pub mtp: bool,
    /// The MTP head's own width, as its file states.
    pub head: Width,
    pub weights: u64,
    pub token: u64,
    pub stream: u64,
    /// The longest window one stream may hold beside the weights and scratch.
    pub most: u64,
    pub fits: bool,
}

/// Why admission refused, with its reason (upstream `error{Refused}` plus the
/// `problem` out-parameter; the port carries the text in the error).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refused {
    pub problem: String,
}

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.problem)
    }
}

impl std::error::Error for Refused {}

fn refuse(text: impl Into<String>) -> Refused {
    Refused {
        problem: text.into(),
    }
}

#[must_use]
pub fn gibs(bytes: u64) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}

/// Names checked off against a set: the first one missing, and how many were
/// found (upstream `admit.zig:66  const Check`).
struct Check<'a> {
    have: &'a HashSet<String>,
    missing: Option<String>,
    found: usize,
}

impl Check<'_> {
    fn add(&mut self, name: &str) {
        if self.have.contains(name) {
            self.found += 1;
        } else if self.missing.is_none() {
            self.missing = Some(name.to_string());
        }
    }
}

/// A tensor name `have` holds that the checkpoint (or the MTP head when `mtp`)
/// does not list, or null (upstream `admit.zig:91  extra`).
fn extra(have: &HashSet<String>, c: &Config, mtp: bool) -> Option<String> {
    let mut want: HashSet<String> = HashSet::new();
    let mut add = |name: &str| {
        want.insert(name.to_string());
    };
    if mtp {
        tensors::each_mtp(&mut add);
    } else {
        tensors::each_text(c, &mut add);
    }
    let mut outside: Vec<&String> = have.iter().filter(|k| !want.contains(*k)).collect();
    outside.sort();
    outside.first().map(|s| (*s).clone())
}

/// Why `missing` is absent: a learned bf16 projection (its words without
/// tables) reads as Living Weights (upstream `admit.zig:103  missingWhy`).
fn missing_why(have: &HashSet<String>, missing: &str, where_: &str) -> Refused {
    if let Some(stem) = missing.strip_suffix(".scales") {
        let words = format!("{stem}.weight");
        if have.contains(&words) {
            return refuse(format!(
                "{stem} is stored unquantized (a projection Living Weights taught): Nemotron on HIP reads {} alone for now",
                widths::SERVED_TEXT
            ));
        }
    }
    refuse(format!("{where_} lacks the Nemotron-H tensor {missing}"))
}

/// Checks the names in `have` are exactly those the text checkpoint (or the
/// MTP head when `mtp`) holds (upstream `admit.zig:120  names`).
fn check_names(have: &HashSet<String>, c: &Config, mtp: bool, where_: &str) -> Result<(), Refused> {
    let mut check = Check {
        have,
        missing: None,
        found: 0,
    };
    let mut add = |name: &str| check.add(name);
    if mtp {
        tensors::each_mtp(&mut add);
    } else {
        tensors::each_text(c, &mut add);
    }
    if let Some(m) = &check.missing {
        return Err(missing_why(have, m, where_));
    }
    if check.found != have.len() {
        let name = extra(have, c, mtp).unwrap_or_else(|| "?".to_string());
        if !mtp && name.starts_with("mtp.") {
            return Err(refuse(format!(
                "{where_} holds the MTP head ({name}) inside the model's shards: Nemotron on HIP reads the head from {} beside them",
                tensors::MTP_FILE
            )));
        }
        return Err(refuse(format!(
            "{where_} holds {name}, which Nemotron-H on HIP does not read"
        )));
    }
    Ok(())
}

/// The index's weight map as a set of names (upstream `admit.zig:142
/// indexNames`).
fn index_names(text: &str) -> Result<HashSet<String>, &'static str> {
    let doc: serde_json::Value = serde_json::from_str(text).map_err(|_| "BadIndex")?;
    let o = doc.as_object().ok_or("BadIndex")?;
    let map = o.get("weight_map").and_then(|v| v.as_object()).ok_or("BadIndex")?;
    Ok(map.keys().cloned().collect())
}

/// The checkpoint's format and what it holds, refused unless the HIP engine
/// reads all of it (upstream `admit.zig:156  checkpoint`).
///
/// # Errors
/// [`Refused`] naming the first reason the checkpoint is not admitted.
pub fn checkpoint(f: Facts<'_>) -> Result<Config, Refused> {
    let mut why = config::Why::default();
    let mut c = config::parse_with(
        f.config,
        &mut why,
        Allow { bf16_embed: true },
    )
    .map_err(|err| {
        if !why.text().is_empty() {
            refuse(why.text().to_string())
        } else {
            refuse(format!(
                "config.json is not a Nemotron-H config the HIP engine reads ({err:?})"
            ))
        }
    })?;
    if c.format == Format::Modelopt {
        return Err(refuse(
            "this is a ModelOpt (FP8 and NVFP4) checkpoint: the CUDA engine serves it; Nemotron on HIP reads MLX affine checkpoints",
        ));
    }
    if let Some(m) = widths::unserved(&c) {
        return Err(refuse(format!(
            "{} is {}-bit in groups of {}: Nemotron on HIP reads {}",
            m.name, m.width.bits, m.width.group, widths::SERVED_TEXT
        )));
    }
    if c.pocket > 0 {
        return Err(refuse(format!(
            "config.json adds {} pocket neurons to the shared experts; Nemotron on HIP does not serve pocket neurons yet",
            c.pocket
        )));
    }
    if f.living {
        return Err(refuse(
            "living-weights files sit beside the shards: Nemotron on HIP does not serve Living Weights yet; serve a folder without them",
        ));
    }
    let have = index_names(f.index).map_err(|err| {
        refuse(format!("model.safetensors.index.json is unreadable ({err})"))
    })?;
    // as MLX loads it, a table without scales is not quantized, whatever config.json lists for it
    if tensors::has_bf16_embed(
        have.contains(&format!("{}.weight", tensors::EMBED)),
        have.contains(&format!("{}.scales", tensors::EMBED)),
    ) {
        c.embed_bf16 = true;
    }
    check_names(&have, &c, false, "the checkpoint's index")?;
    if let Some(list) = f.mtp {
        let head: HashSet<String> = list.iter().map(|s| (*s).to_string()).collect();
        check_names(&head, &c, true, tensors::MTP_FILE)?;
    }
    Ok(c)
}

/// The MTP head's width from its file's metadata, refused by name unless the
/// launches read it (upstream `admit.zig:207  headWidth`).
///
/// # Errors
/// [`Refused`] for unparsable metadata or an unserved width.
pub fn head_width(f: Facts<'_>) -> Result<Width, Refused> {
    let w = widths::head_of(f.mtp_quantization).map_err(|_| {
        refuse(format!(
            "{} states its quantization as {}: Nemotron on HIP reads the head as MLX affine bits and group_size",
            tensors::MTP_FILE,
            f.mtp_quantization.unwrap_or("")
        ))
    })?;
    if !widths::served(w) {
        return Err(refuse(format!(
            "{} is {}-bit in groups of {}: Nemotron on HIP reads {}",
            tensors::MTP_FILE,
            w.bits,
            w.group,
            widths::SERVED_TEXT
        )));
    }
    Ok(w)
}

/// Admits the checkpoint of `f` on rank `ask.rank` of `ask.world` at
/// `ask.window` positions in `ask.room` bytes (upstream `admit.zig:227  admit`).
///
/// # Errors
/// [`Refused`] naming why the checkpoint, head or split is refused.
pub fn admit(f: Facts<'_>, ask: Ask) -> Result<Verdict, Refused> {
    let c = checkpoint(f)?;
    let mtp = f.mtp.is_some();
    let head = head_width(f)?;
    let want = plan::Head {
        mtp,
        drafts: if mtp { DRAFT_ROWS } else { 0 },
        width: head,
    };
    let w = plan::weights(&c, ask.world, plan::Mode::Device, want).map_err(|_| {
        refuse(format!(
            "--tp {} does not split Nemotron-H's Mamba groups, heads, experts and vocabulary evenly; choose 1, 2, 4 or 8",
            ask.world
        ))
    })?;
    let token = plan::token_bytes(&c, ask.world, ask.act, mtp).map_err(|_| {
        refuse(format!(
            "--tp {} does not split Nemotron-H's kv heads",
            ask.world
        ))
    })?;
    let stream = plan::stream_bytes(&c, ask.world, ask.act).map_err(|_| {
        refuse(format!(
            "--tp {} does not split Nemotron-H's Mamba heads",
            ask.world
        ))
    })?;
    let bytes = w.device(ask.rank);
    let most = plan::window(ask.room, bytes, SCRATCH_BYTES, token, stream);
    Ok(Verdict {
        config: c,
        mtp,
        head,
        weights: bytes,
        token,
        stream,
        most,
        fits: most >= ask.window,
    })
}

/// The refusal of a verdict that does not fit, naming what the card grants
/// (upstream `admit.zig:267  tooBig`).
#[must_use]
pub fn too_big(v: &Verdict, ask: Ask) -> Refused {
    refuse(format!(
        "Nemotron on {} rank(s) holds {:.2} GiB of weights a rank and {:.1} GiB of scratch, of the {:.2} GiB this card grants: a {}-token window does not fit (at most {}); lower --context or add ranks (--tp)",
        ask.world,
        gibs(v.weights),
        gibs(SCRATCH_BYTES),
        gibs(ask.room),
        ask.window,
        v.most
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    const STOCK_BYTES: &[u8] = include_bytes!("../fixtures/config.json");
    const INDEX: &str = include_str!("../fixtures/index.json");
    const GIB: u64 = 1 << 30;

    fn stock() -> &'static str {
        std::str::from_utf8(STOCK_BYTES).unwrap()
    }

    /// The stock MTP file's names, from the fixture's lines.
    fn stock_mtp() -> Vec<&'static str> {
        include_str!("../fixtures/mtp_names.txt")
            .split_whitespace()
            .collect()
    }

    /// `text` with every `from` replaced by `to`.
    fn edit(text: &str, from: &str, to: &str) -> String {
        assert!(text.contains(from), "missing fixture substring {from:?}");
        text.replace(from, to)
    }

    /// The stock config with module `name` at `bits` in groups of `group`.
    fn module(name: &str, bits: u8, group: u16) -> String {
        let entry = format!(
            "\"group_size\": 64, \"{name}\": {{\"bits\": {bits}, \"group_size\": {group}}},"
        );
        edit(stock(), "\"group_size\": 64,", &entry)
    }

    /// `admit()` must refuse with a reason naming each of `words`.
    fn expect_refused(f: Facts<'_>, ask: Ask, words: &[&str]) {
        match admit(f, ask) {
            Ok(v) => panic!("admitted: {v:?}"),
            Err(r) => {
                for w in words {
                    assert!(
                        r.problem.contains(w),
                        "refusal \"{}\" does not name \"{w}\"",
                        r.problem
                    );
                }
            }
        }
    }

    /// Mirrors `admit_test.zig:68` test "the stock checkpoint and its MTP head are admitted; on one V620 a stream takes the model's window".
    #[test]
    fn stock_checkpoint_and_mtp_head_admitted() {
        let mtp = stock_mtp();
        let f = Facts {
            config: STOCK_BYTES,
            index: INDEX,
            mtp: Some(&mtp),
            mtp_quantization: None,
            living: false,
        };
        let one = admit(
            f,
            Ask {
                window: 262144,
                room: 30 * GIB,
                ..Ask::default()
            },
        )
        .unwrap();
        assert!(one.fits && one.mtp);
        assert_eq!(52, one.config.layers);
        let two = admit(
            f,
            Ask {
                world: 2,
                rank: 1,
                window: 262144,
                room: 30 * GIB,
                ..Ask::default()
            },
        )
        .unwrap();
        assert!(two.fits && two.weights < one.weights / 2);
        let lone = admit(
            Facts {
                config: STOCK_BYTES,
                index: INDEX,
                mtp: None,
                ..f
            },
            Ask {
                window: 4096,
                room: 30 * GIB,
                ..Ask::default()
            },
        )
        .unwrap();
        assert!(!lone.mtp && lone.weights < one.weights);
        let small_ask = Ask {
            window: 4096,
            room: 16 * GIB,
            ..Ask::default()
        };
        let small = admit(f, small_ask).unwrap();
        assert!(!small.fits);
        let big = too_big(&small, small_ask);
        assert!(big.problem.contains("16.00 GiB this card grants"));
    }

    /// Mirrors `admit_test.zig:93` test "uniform 8-bit and mixed 4/5/6/8-bit checkpoints in groups of 64 are admitted, their bytes at their widths".
    #[test]
    fn uniform_and_mixed_widths_admitted() {
        let ask = Ask {
            window: 4096,
            room: 60 * GIB,
            ..Ask::default()
        };
        let f = Facts {
            config: STOCK_BYTES,
            index: INDEX,
            ..Facts::default()
        };
        let four = admit(f, ask).unwrap();
        let eight_text = edit(stock(), "\"bits\": 4", "\"bits\": 8");
        let eight = admit(
            Facts {
                config: eight_text.as_bytes(),
                ..f
            },
            ask,
        )
        .unwrap();
        assert!(eight.fits && eight.weights > four.weights + four.weights / 2);
        let mut text = stock().to_string();
        for n in [
            "backbone.embeddings",
            "lm_head",
            "backbone.layers.1.mixer.shared_experts.up_proj",
        ] {
            let entry = format!("\"group_size\": 64, \"{n}\": {{\"bits\": 8}},");
            text = edit(&text, "\"group_size\": 64,", &entry);
        }
        text = edit(
            &text,
            "\"group_size\": 64,",
            "\"group_size\": 64, \"backbone.layers.0.mixer.in_proj\": {\"bits\": 5}, \"backbone.layers.0.mixer.out_proj\": {\"bits\": 6},",
        );
        let mixed = admit(
            Facts {
                config: text.as_bytes(),
                ..f
            },
            ask,
        )
        .unwrap();
        assert!(mixed.fits && mixed.weights > four.weights && mixed.weights < eight.weights);
        assert_eq!(5, mixed.config.widths[0][0].bits);
    }

    /// Mirrors `admit_test.zig:127` test "the MTP head file is admitted beside a model not stored 4-bit in groups of 64".
    #[test]
    fn mtp_file_admitted_beside_other_widths() {
        let ask = Ask {
            window: 4096,
            room: 60 * GIB,
            ..Ask::default()
        };
        let mtp = stock_mtp();
        for bits in ["\"bits\": 6", "\"bits\": 8"] {
            let text = edit(stock(), "\"bits\": 4", bits);
            let v = admit(
                Facts {
                    config: text.as_bytes(),
                    index: INDEX,
                    mtp: Some(&mtp),
                    ..Facts::default()
                },
                ask,
            )
            .unwrap();
            assert!(v.mtp && v.fits);
            assert_eq!(Width { bits: 4, group: 64 }, v.head);
        }
        let mixed = module("lm_head", 8, 64);
        let v = admit(
            Facts {
                config: mixed.as_bytes(),
                index: INDEX,
                mtp: Some(&mtp),
                ..Facts::default()
            },
            ask,
        )
        .unwrap();
        assert!(v.mtp && v.fits);
    }

    /// Mirrors `admit_test.zig:154` test "altered checkpoints are refused with a reason".
    #[test]
    fn altered_checkpoints_refused_with_reason() {
        let ask = Ask {
            window: 4096,
            room: 30 * GIB,
            ..Ask::default()
        };
        let mtp = stock_mtp();
        let gone = "backbone.layers.7.mixer.A_log";
        let miss = edit(
            INDEX,
            &format!("\"{gone}\""),
            "\"backbone.layers.7.mixer.B_log\"",
        );
        expect_refused(
            Facts {
                config: STOCK_BYTES,
                index: &miss,
                ..Facts::default()
            },
            ask,
            &[gone],
        );
        let scales = "backbone.layers.12.mixer.o_proj.scales";
        let no_scales = edit(INDEX, &format!("\"{scales}\""), "\"x\"");
        expect_refused(
            Facts {
                config: STOCK_BYTES,
                index: &no_scales,
                ..Facts::default()
            },
            ask,
            &["backbone.layers.12.mixer.o_proj", "Living Weights"],
        );
        let vision = edit(
            INDEX,
            "\"lm_head.weight\"",
            "\"lm_head.weight\": \"a\", \"vision.w\"",
        );
        expect_refused(
            Facts {
                config: STOCK_BYTES,
                index: &vision,
                ..Facts::default()
            },
            ask,
            &["vision.w"],
        );
        let g32 = edit(stock(), "\"group_size\": 64", "\"group_size\": 32");
        assert_ne!(g32, stock());
        expect_refused(
            Facts {
                config: g32.as_bytes(),
                index: INDEX,
                ..Facts::default()
            },
            ask,
            &[
                "backbone.embeddings is 4-bit in groups of 32",
                "groups of 64",
            ],
        );
        let three = module("backbone.layers.4.mixer.in_proj", 3, 64);
        expect_refused(
            Facts {
                config: three.as_bytes(),
                index: INDEX,
                ..Facts::default()
            },
            ask,
            &["backbone.layers.4.mixer.in_proj is 3-bit in groups of 64"],
        );
        let head128 = module("lm_head", 8, 128);
        expect_refused(
            Facts {
                config: head128.as_bytes(),
                index: INDEX,
                ..Facts::default()
            },
            ask,
            &["lm_head is 8-bit in groups of 128"],
        );
        let fc1 = module("backbone.layers.1.mixer.switch_mlp.fc1", 2, 64);
        expect_refused(
            Facts {
                config: fc1.as_bytes(),
                index: INDEX,
                ..Facts::default()
            },
            ask,
            &["backbone.layers.1.mixer.switch_mlp.fc1 is 2-bit"],
        );
        let bare_q = edit(
            stock(),
            "\"group_size\": 64,",
            "\"group_size\": 64, \"backbone.layers.5.mixer.q_proj\": false,",
        );
        expect_refused(
            Facts {
                config: bare_q.as_bytes(),
                index: INDEX,
                ..Facts::default()
            },
            ask,
            &["backbone.layers.5.mixer.q_proj", "unquantized"],
        );
        let in_shards = edit(
            INDEX,
            "\"lm_head.weight\"",
            "\"lm_head.weight\": \"a\", \"mtp.layers.0.eh_proj.weight\"",
        );
        expect_refused(
            Facts {
                config: STOCK_BYTES,
                index: &in_shards,
                ..Facts::default()
            },
            ask,
            &[
                "mtp.layers.0.eh_proj.weight",
                "inside the model's shards",
                tensors::MTP_FILE,
            ],
        );
        let modelopt = edit(
            stock(),
            "\"quantization\": {",
            "\"quantization\": {\"quant_method\": \"modelopt\",",
        );
        expect_refused(
            Facts {
                config: modelopt.as_bytes(),
                index: INDEX,
                ..Facts::default()
            },
            ask,
            &["ModelOpt", "CUDA"],
        );
        let nvfp4 = edit(stock(), "\"mode\": \"affine\"", "\"mode\": \"nvfp4\"");
        expect_refused(
            Facts {
                config: nvfp4.as_bytes(),
                index: INDEX,
                ..Facts::default()
            },
            ask,
            &["nvfp4"],
        );
        let pocket = edit(
            stock(),
            "\"model_type\": \"nemotron_h\"",
            "\"model_type\": \"nemotron_h\", \"tensorfold_learned_neurons\": 64",
        );
        expect_refused(
            Facts {
                config: pocket.as_bytes(),
                index: INDEX,
                ..Facts::default()
            },
            ask,
            &["pocket"],
        );
        expect_refused(
            Facts {
                config: STOCK_BYTES,
                index: INDEX,
                living: true,
                ..Facts::default()
            },
            ask,
            &["Living Weights"],
        );
        expect_refused(
            Facts {
                config: STOCK_BYTES,
                index: INDEX,
                mtp: Some(&mtp[1..]),
                ..Facts::default()
            },
            ask,
            &[tensors::MTP_FILE],
        );
        expect_refused(
            Facts {
                config: STOCK_BYTES,
                index: INDEX,
                ..Facts::default()
            },
            Ask {
                world: 3,
                window: 4096,
                room: 30 * GIB,
                ..Ask::default()
            },
            &["--tp 3"],
        );
    }

    /// The stock config with the raw quantization entries `raw` added to its block.
    fn entries(raw: &str) -> String {
        edit(
            stock(),
            "\"group_size\": 64,",
            &format!("\"group_size\": 64, {raw},"),
        )
    }

    /// The stock index without the embedding's scales and biases: a bf16 token
    /// table's tensors.
    fn bf16_index() -> String {
        let biases = "\"backbone.embeddings.biases\": \"model-00001-of-00004.safetensors\",";
        let scales = "\"backbone.embeddings.scales\": \"model-00001-of-00004.safetensors\",";
        edit(&edit(INDEX, biases, ""), scales, "")
    }

    /// Mirrors `admit_test.zig:254` test "a bf16 token table beside quantized projections is admitted, its bytes counted as stored".
    #[test]
    fn bf16_token_table_admitted() {
        let ask = Ask {
            window: 4096,
            room: 60 * GIB,
            ..Ask::default()
        };
        let text = entries("\"backbone.embeddings\": false");
        let mtp = stock_mtp();
        let raw = Facts {
            config: STOCK_BYTES,
            index: INDEX,
            mtp: Some(&mtp),
            ..Facts::default()
        };
        let stock_v = admit(raw, ask).unwrap();
        let bf_index = bf16_index();
        let f = Facts {
            config: text.as_bytes(),
            index: &bf_index,
            mtp: Some(&mtp),
            ..Facts::default()
        };
        let v = admit(f, ask).unwrap();
        assert!(v.fits && v.mtp && v.config.embed_bf16);
        let quantized = plan::affine(Width::default(), v.config.vocab as u64, v.config.hidden as u64);
        assert_eq!(
            stock_v.weights - quantized + v.config.vocab as u64 * v.config.hidden as u64 * 2,
            v.weights
        );
        // as MLX loads it, no scales in the files is enough: config.json need not list the table
        let unlisted = admit(
            Facts {
                config: STOCK_BYTES,
                index: &bf_index,
                mtp: Some(&mtp),
                ..Facts::default()
            },
            ask,
        )
        .unwrap();
        assert!(unlisted.config.embed_bf16);
        assert_eq!(v.weights, unlisted.weights);
        // the same text still refuses where the token table is not the engine's to read bare
        let mut why = config::Why::default();
        assert_eq!(
            Err(config::Error::UnsupportedQuantization),
            config::parse(text.as_bytes(), &mut why)
        );
        assert!(why.text().contains("backbone.embeddings"));
    }

    /// Mirrors `admit_test.zig:283` test "with a bf16 token table, every other unquantized or unread tensor is still refused by name".
    #[test]
    fn bf16_token_table_other_refusals_keep_their_names() {
        let ask = Ask {
            window: 4096,
            room: 60 * GIB,
            ..Ask::default()
        };
        let bare = "\"backbone.embeddings\": false";
        let index = bf16_index();
        // the table's own mismatches: scales left in the index, or none behind a quantized config
        let table = entries(bare);
        match admit(
            Facts {
                config: table.as_bytes(),
                index: INDEX,
                ..Facts::default()
            },
            ask,
        ) {
            Ok(_) => panic!("admitted"),
            Err(r) => {
                // port-adapted: the index's sorted extra name is the table's biases where
                // upstream's hash order reported scales
                assert!(
                    r.problem.contains("backbone.embeddings.biases")
                        || r.problem.contains("backbone.embeddings.scales"),
                    "{}",
                    r.problem
                );
                assert!(r.problem.contains("does not read"), "{}", r.problem);
            }
        }
        let no_weight = edit(
            &index,
            "\"backbone.embeddings.weight\"",
            "\"x\"",
        );
        expect_refused(
            Facts {
                config: STOCK_BYTES,
                index: &no_weight,
                ..Facts::default()
            },
            ask,
            &["backbone.embeddings.weight"],
        );
        let empty_table = entries("\"backbone.embeddings\": {}");
        expect_refused(
            Facts {
                config: empty_table.as_bytes(),
                index: &index,
                ..Facts::default()
            },
            ask,
            &["backbone.embeddings", "unquantized"],
        );
        // a bf16 head, projection or attention matrix is not the table
        for n in [
            "lm_head",
            "backbone.layers.1.mixer.shared_experts.up_proj",
            "backbone.layers.5.mixer.q_proj",
        ] {
            let text = entries(&format!("{bare}, \"{n}\": false"));
            expect_refused(
                Facts {
                    config: text.as_bytes(),
                    index: &index,
                    ..Facts::default()
                },
                ask,
                &[n, "unquantized"],
            );
        }
        let o_proj = "backbone.layers.12.mixer.o_proj.scales";
        let no_o = edit(&index, &format!("\"{o_proj}\""), "\"x\"");
        let bare_cfg = entries(bare);
        expect_refused(
            Facts {
                config: bare_cfg.as_bytes(),
                index: &no_o,
                ..Facts::default()
            },
            ask,
            &["backbone.layers.12.mixer.o_proj", "Living Weights"],
        );
        // other widths and group sizes
        let three = entries(&format!(
            "{bare}, \"backbone.layers.4.mixer.in_proj\": {{\"bits\": 3}}"
        ));
        expect_refused(
            Facts {
                config: three.as_bytes(),
                index: &index,
                ..Facts::default()
            },
            ask,
            &["backbone.layers.4.mixer.in_proj is 3-bit in groups of 64"],
        );
        let wide = entries(&format!(
            "{bare}, \"lm_head\": {{\"bits\": 8, \"group_size\": 128}}"
        ));
        expect_refused(
            Facts {
                config: wide.as_bytes(),
                index: &index,
                ..Facts::default()
            },
            ask,
            &["lm_head is 8-bit in groups of 128"],
        );
        let grouped = edit(&bare_cfg, "\"group_size\": 64,", "\"group_size\": 32,");
        expect_refused(
            Facts {
                config: grouped.as_bytes(),
                index: &index,
                ..Facts::default()
            },
            ask,
            &["groups of 32"],
        );
        // the MTP head inside the shards stays refused; its file drafts beside 8-bit unless the head itself is unserved
        let inside = edit(
            &index,
            "\"lm_head.weight\"",
            "\"lm_head.weight\": \"a\", \"mtp.layers.0.eh_proj.weight\"",
        );
        expect_refused(
            Facts {
                config: bare_cfg.as_bytes(),
                index: &inside,
                ..Facts::default()
            },
            ask,
            &[
                "mtp.layers.0.eh_proj.weight",
                "inside the model's shards",
            ],
        );
        let eight = edit(&bare_cfg, "\"bits\": 4", "\"bits\": 8");
        let stock_head = stock_mtp();
        let v8 = admit(
            Facts {
                config: eight.as_bytes(),
                index: &index,
                mtp: Some(&stock_head),
                ..Facts::default()
            },
            ask,
        )
        .unwrap();
        assert!(v8.fits && v8.mtp && v8.config.embed_bf16 && v8.head.bits == 4);
        expect_refused(
            Facts {
                config: eight.as_bytes(),
                index: &index,
                mtp: Some(&stock_head),
                mtp_quantization: Some("{\"group_size\": 32, \"bits\": 4}"),
                living: false,
            },
            ask,
            &[tensors::MTP_FILE, "4-bit in groups of 32"],
        );
    }

    /// Mirrors `admit_test.zig:322` test "the MTP head is read at the width its own file states, beside a model of any width".
    #[test]
    fn mtp_head_width_from_its_metadata() {
        let ask = Ask {
            window: 4096,
            room: 60 * GIB,
            ..Ask::default()
        };
        let mtp = stock_mtp();
        let eight = edit(stock(), "\"bits\": 4", "\"bits\": 8");
        let stock_head = "{\"group_size\": 64, \"bits\": 4}";
        let f = Facts {
            config: eight.as_bytes(),
            index: INDEX,
            mtp: Some(&mtp),
            mtp_quantization: Some(stock_head),
            living: false,
        };
        let v = admit(f, ask).unwrap();
        assert_eq!(Width { bits: 4, group: 64 }, v.head);
        let lone = admit(
            Facts {
                config: eight.as_bytes(),
                index: INDEX,
                ..Facts::default()
            },
            ask,
        )
        .unwrap();
        // the head at 4/64 and its draft rows at the 8-bit vocabulary head's width
        let want = plan::weights(
            &v.config,
            1,
            plan::Mode::Device,
            plan::Head {
                mtp: true,
                drafts: DRAFT_ROWS,
                ..plan::Head::default()
            },
        )
        .unwrap()
        .head;
        assert_eq!(lone.weights + want, v.weights);
        let unstated = admit(
            Facts {
                config: eight.as_bytes(),
                index: INDEX,
                mtp: Some(&mtp),
                ..Facts::default()
            },
            ask,
        )
        .unwrap();
        assert_eq!(v.weights, unstated.weights);
        let mut g = f;
        g.mtp_quantization = Some("{\"group_size\": 64, \"bits\": 6}");
        let wide = admit(g, ask).unwrap();
        assert_eq!(Width { bits: 6, group: 64 }, wide.head);
        assert!(wide.weights > v.weights);
        g.mtp_quantization = Some("{\"group_size\": 32, \"bits\": 4}");
        expect_refused(g, ask, &[tensors::MTP_FILE, "4-bit in groups of 32"]);
        g.mtp_quantization = Some("nvfp4");
        expect_refused(g, ask, &[tensors::MTP_FILE, "nvfp4"]);
    }
}
