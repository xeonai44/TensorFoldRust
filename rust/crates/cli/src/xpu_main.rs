//! `tensorfold-xpu` on Linux with an Intel GPU: a model run on token ids,
//! serial decode; model_type picks the family.
//!
//! Port of the pure CLI surface of `zig/src/cli/xpu_main.zig` (293 lines):
//! usage, the refused CUDA flags, token parsing, options and family choice.

pub const USAGE: &str = "\
usage: tensorfold-xpu run MODEL --tokens ID,ID,... | --tokens-file PATH [--max-tokens N] [--no-drafts] [--ignore-eos] [--context N]
         [--device N] [--force ID,ID,...] [--logits] [--report PATH]
       tensorfold-xpu devices
  --force   teacher forcing: feed these ids after the prompt, one step per id (the end token never stops)
  --prefill ROWS  the prompt in windows of ROWS tokens (16 and up)
  --logits  print each step's five largest logits (\"step N pos P top5: id:logit ...\")
  Serial decode only: MTP drafts, sampling and the CUDA engine's graph and kernel options are not available here.
";

/// CUDA `run` options this engine cannot honour; naming one is an error, not
/// a no-op.
///
/// Upstream: `xpu_main.zig:23  const unsupported`.
pub const UNSUPPORTED: &[&str] = &[
    "--temperature",
    "--top-k",
    "--top-p",
    "--min-p",
    "--seed",
    "--kernels",
    "--dump",
    "--costs",
    "--segments",
    "--counts",
    "--repeat",
    "--profile",
    "--eager",
    "--solo",
];

/// Upstream: `xpu_main.zig:27  const Options`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Options {
    pub model: String,
    pub tokens: Vec<u32>,
    pub force: Option<Vec<u32>>,
    pub max_tokens: usize,
    pub context: usize,
    pub stop_eos: bool,
    pub logits: bool,
    pub device: Option<u32>,
    pub report: Option<String>,
    pub prefill: u32,
}

impl Options {
    #[must_use]
    pub fn new(model: &str) -> Options {
        Options {
            model: model.to_string(),
            tokens: Vec::new(),
            force: None,
            max_tokens: 256,
            context: 4096,
            stop_eos: true,
            logits: false,
            device: None,
            report: None,
            prefill: 0,
        }
    }
}

/// Upstream: `xpu_main.zig:39  const Parsed`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Parsed {
    Run(Options),
    Refuse(String),
}

/// Upstream: `xpu_main.zig:41  fn isUnsupported`.
#[must_use]
pub fn is_unsupported(arg: &str) -> bool {
    UNSUPPORTED.contains(&arg)
}

/// Upstream: `xpu_main.zig:46  fn parseIds`.
///
/// # Errors
/// A token that is not a whole u32.
pub fn parse_ids(text: &str) -> Result<Vec<u32>, String> {
    text.split([',', ' '])
        .filter(|t| !t.is_empty())
        .map(|t| t.parse::<u32>().map_err(|e| e.to_string()))
        .collect()
}

/// The ids in a file (comma or space separated), for prompts too long for a
/// command line.
///
/// Upstream: `xpu_main.zig:55  fn readIds`.
///
/// # Errors
/// The file's I/O or a malformed id.
pub fn read_ids(path: &str) -> Result<Vec<u32>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    parse_ids(text.trim_matches([' ', '\r', '\n']))
}

/// The options after `run MODEL`; an unsupported or unknown one comes back as
/// a refusal naming it.
///
/// Upstream: `xpu_main.zig:69  fn parse`.
///
/// # Errors
/// A malformed numeric value or token file.
pub fn parse(model: &str, rest: &[&str]) -> Result<Parsed, String> {
    let mut o = Options::new(model);
    let mut i = 0usize;
    while i < rest.len() {
        let a = rest[i];
        let takes = matches!(
            a,
            "--tokens"
                | "--tokens-file"
                | "--max-tokens"
                | "--context"
                | "--ctx"
                | "--device"
                | "--force"
                | "--report"
                | "--prefill"
        );
        if takes && i + 1 >= rest.len() {
            return Ok(Parsed::Refuse("missing value after the option".into()));
        }
        let value = if takes { rest[i + 1] } else { "" };
        if takes {
            i += 1;
        }
        match a {
            "--tokens" => o.tokens = parse_ids(value)?,
            "--tokens-file" => o.tokens = read_ids(value)?,
            "--force" => o.force = Some(parse_ids(value)?),
            "--max-tokens" => o.max_tokens = value.parse().map_err(|e: std::num::ParseIntError| e.to_string())?,
            "--context" | "--ctx" => o.context = value.parse().map_err(|e: std::num::ParseIntError| e.to_string())?,
            "--device" => o.device = Some(value.parse().map_err(|e: std::num::ParseIntError| e.to_string())?),
            "--report" => o.report = Some(value.to_string()),
            "--prefill" => o.prefill = value.parse().map_err(|e: std::num::ParseIntError| e.to_string())?,
            "--ignore-eos" => o.stop_eos = false,
            "--logits" => o.logits = true,
            "--no-drafts" => {}
            _ => return Ok(Parsed::Refuse(a.to_string())),
        }
        i += 1;
    }
    Ok(Parsed::Run(o))
}

/// The family a config.json's model_type names; any other type is refused.
///
/// Upstream: `xpu_main.zig:163  const Family` and `family`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    Nemotron,
}

/// Upstream: `xpu_main.zig:166  fn family`.
#[must_use]
pub fn family(model_type: &str) -> Option<Family> {
    if model_type == "nemotron_h" {
        Some(Family::Nemotron)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `xpu_main.zig:268  test "the CUDA run options this engine cannot honour are refused by name"`.
    #[test]
    fn the_cuda_run_options_this_engine_cannot_honour_are_refused_by_name() {
        for u in UNSUPPORTED {
            let p = parse("m", &["--tokens", "1,2", u]).unwrap();
            assert_eq!(p, Parsed::Refuse((*u).to_string()));
        }
        let p = parse("m", &["--bogus"]).unwrap();
        assert_eq!(p, Parsed::Refuse("--bogus".into()));
    }

    /// Upstream: `xpu_main.zig:278  test "model types pick a family, others are refused"`.
    #[test]
    fn model_types_pick_a_family_others_are_refused() {
        assert_eq!(family("nemotron_h"), Some(Family::Nemotron));
        assert_eq!(family("llama"), None);
        assert_eq!(family(""), None);
    }

    /// Upstream: `xpu_main.zig:283  test "run options parse"`.
    #[test]
    fn run_options_parse() {
        let p = parse(
            "m",
            &[
                "--tokens",
                "1, 2,3",
                "--max-tokens",
                "5",
                "--no-drafts",
                "--ignore-eos",
                "--force",
                "7,8",
                "--device",
                "1",
                "--logits",
            ],
        )
        .unwrap();
        let Parsed::Run(run) = p else { panic!("expected run") };
        assert_eq!(run.tokens, [1, 2, 3]);
        assert_eq!(run.force.as_deref(), Some(&[7, 8][..]));
        assert_eq!(run.max_tokens, 5);
        assert!(!run.stop_eos && run.logits);
        assert_eq!(run.device, Some(1));
    }
}
