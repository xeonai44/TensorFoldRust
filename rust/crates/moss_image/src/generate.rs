//! tf-moss-image-generate's options: the parser the driver reads.
//!
//! Port of `zig/src/families/moss_image/generate.zig` (452 lines).

use crate::config;

pub const USAGE: &str = "\
tf-moss-image-generate TRANSFORMER_DIR [OPTIONS] OUT.png
--prompt TEXT and OUT.png are required. The card's defaults are 1024x1024, 50 steps, guidance 3.0, and the
negative branch skipping block 22; --negative TEXT defaults to the empty negative prompt, --seed to 42.
A side is at most 1536 and width times height at most 1572864; --steps is 1 to 200, --guidance at least 1,
--prompt and --negative TEXT at most 16384 bytes.
TRANSFORMER_DIR is the checkpoint's transformer/ folder: scheduler/scheduler_config.json beside it gives the
schedule, and its vae/ folder decodes the latents into OUT.png. Skip-layer guidance (--slg-layers, --slg-scale,
--slg-start, --slg-stop) is refused: this family does not implement it.
";

/// The card's: the negative branch skips block 22 (generate.zig:17).
pub const NEGATIVE_SKIP: usize = 22;

/// The served caps (generate.zig:20).
const MAX_SIDE: i64 = 1536;
const MAX_PIXELS: usize = 1_572_864;
const MAX_STEPS: i64 = 200;
const MAX_PROMPT_BYTES: usize = 16 * 1024;

/// The parsed options (generate.zig:25 Args).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Args<'a> {
    pub out: &'a str,
    pub prompt: &'a str,
    pub negative: &'a str,
    pub width: usize,
    pub height: usize,
    pub steps: usize,
    pub guidance: f32,
    pub seed: u64,
}

impl<'a> Args<'a> {
    fn empty() -> Args<'a> {
        Args {
            out: "",
            prompt: "",
            negative: "",
            width: 1024,
            height: 1024,
            steps: 50,
            guidance: 3.0,
            seed: 42,
        }
    }
}

/// The parser's refusals (generate.zig:36).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnknownOption,
    MissingValue,
    MissingPrompt,
    EmptyPrompt,
    MissingOutput,
    BadValue,
    BadImageSize,
    ImageTooLarge,
    BadStepCount,
    TooManySteps,
    SkipLayerGuidanceRefused,
}

/// The options taken, matched on the token after `--` (generate.zig:51).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Opt {
    Prompt,
    Negative,
    Width,
    Height,
    Steps,
    Seed,
    Guidance,
}

impl Opt {
    fn from_token(token: &str) -> Option<Opt> {
        Some(match token {
            "prompt" => Opt::Prompt,
            "negative" => Opt::Negative,
            "width" => Opt::Width,
            "height" => Opt::Height,
            "steps" => Opt::Steps,
            "seed" => Opt::Seed,
            "guidance" => Opt::Guidance,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Opt::Prompt => "prompt",
            Opt::Negative => "negative",
            Opt::Width => "width",
            Opt::Height => "height",
            Opt::Steps => "steps",
            Opt::Seed => "seed",
            Opt::Guidance => "guidance",
        }
    }
}

/// Whether `token` names skip-layer guidance, dashed or bare
/// (generate.zig:54).
fn skip_layer(token: &str) -> bool {
    let name = token.trim_start_matches('-');
    let Some(rest) = name.strip_prefix("slg") else {
        return false;
    };
    rest.is_empty() || rest.starts_with('-') || rest.starts_with('_')
}

/// A width or height: a non-negative number within the side limit
/// (generate.zig:62).
fn image_size(text: &str) -> Result<usize, Error> {
    let value: i64 = text.parse().map_err(|_| Error::BadValue)?;
    if value < 0 {
        return Err(Error::BadImageSize);
    }
    if value > MAX_SIDE {
        return Err(Error::ImageTooLarge);
    }
    Ok(value as usize)
}

/// The bounds on a finished pair of sides (generate.zig:70).
fn fit(args: &Args<'_>) -> Result<(), Error> {
    match config::grid(args.width, args.height) {
        Ok(_) => {}
        Err(config::Error::ImageTooLarge) => return Err(Error::ImageTooLarge),
        Err(_) => return Err(Error::BadImageSize),
    }
    if args.width * args.height > MAX_PIXELS {
        return Err(Error::ImageTooLarge);
    }
    Ok(())
}

/// The number of steps, the served 1 to 200 (generate.zig:76).
fn step_count(text: &str) -> Result<usize, Error> {
    let value: i64 = text.parse().map_err(|_| Error::BadValue)?;
    if value < 1 {
        return Err(Error::BadStepCount);
    }
    if value > MAX_STEPS {
        return Err(Error::TooManySteps);
    }
    Ok(value as usize)
}

/// The seed: the served non-negative int64 (generate.zig:84).
fn seed_value(text: &str) -> Result<u64, Error> {
    let value: i64 = text.parse().map_err(|_| Error::BadValue)?;
    if value < 0 {
        return Err(Error::BadValue);
    }
    Ok(value as u64)
}

/// The guidance scale: a finite number from 1 (generate.zig:91).
fn guidance_scale(text: &str) -> Result<f32, Error> {
    let value: f32 = text.parse().map_err(|_| Error::BadValue)?;
    if !value.is_finite() || value < 1.0 {
        return Err(Error::BadValue);
    }
    Ok(value)
}

/// A prompt's trimmed text, refused when blank (unless allowed) or past the
/// byte cap (generate.zig:98).
fn prompt_text(text: &str, blank_ok: bool) -> Result<&str, Error> {
    let kept = text.trim_matches([' ', '\t', '\r', '\n']);
    if kept.is_empty() && !blank_ok {
        return Err(Error::EmptyPrompt);
    }
    if kept.len() > MAX_PROMPT_BYTES {
        return Err(Error::BadValue);
    }
    Ok(kept)
}

/// The options in any order after the directory plus the output path;
/// `refused` names the bad token (generate.zig:106).
///
/// # Errors
/// The named refusal.
pub fn parse<'a>(
    tokens: &[&'a str],
    refused: &mut Option<&'a str>,
    option: &mut Option<Opt>,
) -> Result<Args<'a>, Error> {
    *refused = None;
    *option = None;
    let mut args = Args::empty();
    let mut prompt: Option<&'a str> = None;
    let mut out: Option<&'a str> = None;
    let mut side: Option<Opt> = None;
    let mut i = 0usize;
    while i < tokens.len() {
        *option = None;
        let token = tokens[i];
        if skip_layer(token) {
            *refused = Some(token);
            return Err(Error::SkipLayerGuidanceRefused);
        }
        if let Some(rest) = token.strip_prefix("--") {
            let Some(given) = Opt::from_token(rest) else {
                *refused = Some(token);
                return Err(Error::UnknownOption);
            };
            *option = Some(given);
            let Some(&value) = tokens.get(i + 1) else {
                return Err(Error::MissingValue);
            };
            i += 1;
            if value.starts_with("--") {
                // The refusal belongs to the token that should have been the
                // value, not to the option before it.
                *option = None;
                *refused = Some(value);
                if !skip_layer(value) {
                    return Err(Error::MissingValue);
                }
                return Err(Error::SkipLayerGuidanceRefused);
            }
            match given {
                Opt::Prompt => prompt = Some(prompt_text(value, false)?),
                Opt::Negative => args.negative = prompt_text(value, true)?,
                Opt::Width => args.width = image_size(value)?,
                Opt::Height => args.height = image_size(value)?,
                Opt::Steps => args.steps = step_count(value)?,
                Opt::Seed => args.seed = seed_value(value)?,
                Opt::Guidance => args.guidance = guidance_scale(value)?,
            }
            // The side a refused pair names: the last one given.
            if given == Opt::Width || given == Opt::Height {
                side = Some(given);
            }
            i += 1;
            continue;
        }
        if out.is_some() {
            *refused = Some(token);
            return Err(Error::UnknownOption);
        }
        out = Some(token);
        i += 1;
    }
    *option = None;
    // The finished pair, checked once: a later --width may rescue an earlier
    // side.
    if let Err(e) = fit(&args) {
        *option = side;
        return Err(e);
    }
    args.prompt = prompt.ok_or(Error::MissingPrompt)?;
    args.out = out.ok_or(Error::MissingOutput)?;
    Ok(args)
}

/// The sentence a refused value missed its option's bound by
/// (generate.zig:167).
fn value_reason(given: Opt, e: Error) -> &'static str {
    match given {
        Opt::Width | Opt::Height => match e {
            Error::BadImageSize => "must be a positive multiple of 16, at most 1536",
            Error::ImageTooLarge => "is past 1536 a side or 1572864 pixels",
            _ => "must be a whole number from 1 to 1536",
        },
        Opt::Steps => match e {
            Error::BadStepCount => "must be from 1 to 200",
            Error::TooManySteps => "is past 200",
            _ => "must be a whole number from 1 to 200",
        },
        Opt::Seed => "must be a whole number from 0",
        Opt::Guidance => "must be a finite number from 1",
        Opt::Prompt | Opt::Negative => match e {
            Error::EmptyPrompt => "is blank",
            _ => "is longer than 16384 bytes",
        },
    }
}

/// The refusal's sentence (generate.zig:189).
fn reason(e: Error, option: Option<Opt>) -> &'static str {
    if e == Error::MissingValue {
        return "the option has no value";
    }
    if let Some(given) = option {
        return value_reason(given, e);
    }
    match e {
        Error::SkipLayerGuidanceRefused => "skip-layer guidance is not implemented",
        Error::UnknownOption => "unknown option or extra argument",
        Error::MissingPrompt => "--prompt is required",
        Error::MissingOutput => "the output PNG path is required",
        _ => "the value is not a number in range",
    }
}

/// The one refusal line: the refused token, else the option, then its
/// sentence (generate.zig:202).
pub fn line(e: Error, option: Option<Opt>, refused: Option<&str>) -> String {
    let why = reason(e, option);
    if let Some(token) = refused {
        return format!("tf-moss-image-generate: {token}: {why}");
    }
    if let Some(given) = option {
        return format!("tf-moss-image-generate: --{}: {why}", given.name());
    }
    format!("tf-moss-image-generate: {why}")
}

/// The refusal's line, then the usage (generate.zig:210).
pub fn complain(e: Error, option: Option<Opt>, refused: Option<&str>) {
    eprintln!("{}\n{USAGE}", line(e, option, refused));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The parse result alone.
    fn check<'a>(tokens: &[&'a str]) -> Result<Args<'a>, Error> {
        let mut refused = None;
        let mut option = None;
        parse(tokens, &mut refused, &mut option)
    }

    /// The refusal line `tokens` produce; empty when they parse
    /// (generate.zig:223).
    fn refusal(tokens: &[&str]) -> String {
        let mut refused = None;
        let mut option = None;
        match parse(tokens, &mut refused, &mut option) {
            Ok(_) => String::new(),
            Err(e) => line(e, option, refused),
        }
    }

    /// Upstream's first walk (generate.zig:229): the card's defaults.
    #[test]
    fn the_cards_defaults() {
        let tokens = ["picture.png", "--prompt", "a fox"];
        let mut refused = None;
        let mut option = None;
        let args = parse(&tokens, &mut refused, &mut option).unwrap();
        assert_eq!(args.out, "picture.png");
        assert_eq!(args.prompt, "a fox");
        assert_eq!(args.negative, "");
        assert_eq!((args.width, args.height), (1024, 1024));
        assert_eq!(args.steps, 50);
        assert_eq!(args.guidance, 3.0);
        assert_eq!(args.seed, 42);
        assert_eq!(refused, None);
    }

    /// Upstream's second walk (generate.zig:245): every option.
    #[test]
    fn every_option() {
        let every = [
            "--negative",
            "blurry",
            "--steps",
            "20",
            "pic.png",
            "--seed",
            "42",
            "--guidance",
            "7.5",
            "--height",
            "880",
            "--width",
            "1200",
            "--prompt",
            "a fox",
        ];
        let args = check(&every).unwrap();
        assert_eq!(args.out, "pic.png");
        assert_eq!(args.prompt, "a fox");
        assert_eq!(args.negative, "blurry");
        assert_eq!((args.width, args.height), (1200, 880));
        assert_eq!(args.steps, 20);
        assert_eq!(args.guidance, 7.5);
        assert_eq!(args.seed, 42);
    }

    /// Upstream's third walk (generate.zig:258): options in any order.
    #[test]
    fn options_in_any_order() {
        let one = [
            "pic.png", "--prompt", "a fox", "--width", "1200", "--seed", "7",
        ];
        let other = [
            "--seed", "7", "--width", "1200", "pic.png", "--prompt", "a fox",
        ];
        let a = check(&one).unwrap();
        let b = check(&other).unwrap();
        assert_eq!((a.width, a.seed), (b.width, b.seed));
        assert_eq!((a.out, a.prompt), (b.out, b.prompt));
    }

    /// Upstream's fourth walk (generate.zig:269): sizes are positive
    /// multiples of 16 that the grid holds.
    #[test]
    fn sizes_are_positive_multiples_of_16() {
        for size in ["1000", "0", "-16", "15"] {
            let tokens = ["pic.png", "--prompt", "a fox", "--width", size];
            assert_eq!(check(&tokens).err(), Some(Error::BadImageSize));
            let tall = ["pic.png", "--prompt", "a fox", "--height", size];
            assert_eq!(check(&tall).err(), Some(Error::BadImageSize));
        }
        let huge = ["pic.png", "--prompt", "a fox", "--width", "4294967296"];
        assert_eq!(check(&huge).err(), Some(Error::ImageTooLarge));
        let loose = ["pic.png", "--prompt", "a fox", "--width", "wide"];
        assert_eq!(check(&loose).err(), Some(Error::BadValue));
    }

    /// Upstream's fifth walk (generate.zig:282): a side and the pixel count
    /// keep to the served bounds.
    #[test]
    fn the_side_and_pixel_bounds() {
        let widest = [
            "pic.png", "--prompt", "a fox", "--width", "1536", "--height", "1024",
        ];
        let args = check(&widest).unwrap();
        assert_eq!((args.width, args.height), (1536, 1024));
        let past_side = ["pic.png", "--prompt", "a fox", "--width", "1552"];
        assert_eq!(check(&past_side).err(), Some(Error::ImageTooLarge));
        let past_pixels = [
            "pic.png", "--prompt", "a fox", "--width", "1536", "--height", "1536",
        ];
        assert_eq!(check(&past_pixels).err(), Some(Error::ImageTooLarge));
        // the pair is checked once: the last --width counts
        let rescued = [
            "pic.png", "--prompt", "a fox", "--width", "1536", "--height", "1536", "--width", "512",
        ];
        let twice = check(&rescued).unwrap();
        assert_eq!((twice.width, twice.height), (512, 1536));
    }

    /// Upstream's sixth walk (generate.zig:298): steps are from 1 to 200.
    #[test]
    fn steps_are_from_1_to_200() {
        for count in ["0", "-1"] {
            let tokens = ["pic.png", "--prompt", "a fox", "--steps", count];
            assert_eq!(check(&tokens).err(), Some(Error::BadStepCount));
        }
        for count in ["201", "4097"] {
            let tokens = ["pic.png", "--prompt", "a fox", "--steps", count];
            assert_eq!(check(&tokens).err(), Some(Error::TooManySteps));
        }
        let loose = ["pic.png", "--prompt", "a fox", "--steps", "many"];
        assert_eq!(check(&loose).err(), Some(Error::BadValue));
        let last = ["pic.png", "--prompt", "a fox", "--steps", "200"];
        assert_eq!(check(&last).unwrap().steps, 200);
    }

    /// Upstream's seventh walk (generate.zig:313): a seed and a guidance
    /// scale are numbers in range.
    #[test]
    fn the_seed_and_guidance_ranges() {
        let most = [
            "pic.png",
            "--prompt",
            "a fox",
            "--seed",
            "9223372036854775807",
            "--guidance",
            "1.5",
        ];
        let args = check(&most).unwrap();
        assert_eq!(args.seed, 9_223_372_036_854_775_807);
        assert_eq!(args.guidance, 1.5);
        for seed in ["-1", "9223372036854775808", "seed"] {
            let tokens = ["pic.png", "--prompt", "a fox", "--seed", seed];
            assert_eq!(check(&tokens).err(), Some(Error::BadValue));
        }
        for scale in ["nan", "inf", "0.5", "heavy"] {
            let tokens = ["pic.png", "--prompt", "a fox", "--guidance", scale];
            assert_eq!(check(&tokens).err(), Some(Error::BadValue));
        }
        let least = [
            "pic.png",
            "--prompt",
            "a fox",
            "--seed",
            "0",
            "--guidance",
            "1",
        ];
        let first = check(&least).unwrap();
        assert_eq!((first.seed, first.guidance), (0, 1.0));
    }

    /// Upstream's eighth walk (generate.zig:332): a prompt keeps its trimmed
    /// text and the byte cap.
    #[test]
    fn the_prompt_is_trimmed_and_capped() {
        let spaced = [
            "pic.png",
            "--prompt",
            "  a fox  ",
            "--negative",
            "  blurry ",
        ];
        let args = check(&spaced).unwrap();
        assert_eq!(args.prompt, "a fox");
        assert_eq!(args.negative, "blurry");
        for blank in ["", " ", "\t\n"] {
            let tokens = ["pic.png", "--prompt", blank];
            assert_eq!(check(&tokens).err(), Some(Error::EmptyPrompt));
        }
        let at_cap = "a".repeat(16_384);
        let full = ["pic.png", "--prompt", &at_cap];
        assert_eq!(check(&full).unwrap().prompt.len(), 16_384);
        let past_cap = "a".repeat(16_385);
        let long = ["pic.png", "--prompt", &past_cap];
        assert_eq!(check(&long).err(), Some(Error::BadValue));
        let long_negative = ["pic.png", "--prompt", "a fox", "--negative", &past_cap];
        assert_eq!(check(&long_negative).err(), Some(Error::BadValue));
    }

    /// Upstream's ninth walk (generate.zig:353): an unknown option or extra
    /// argument is refused and named.
    #[test]
    fn unknown_options_and_extras_are_named() {
        let mut refused = None;
        let mut option = None;
        let unknown = ["pic.png", "--prompt", "a fox", "--cfg", "7"];
        assert_eq!(
            parse(&unknown, &mut refused, &mut option).err(),
            Some(Error::UnknownOption)
        );
        assert_eq!(refused, Some("--cfg"));
        let extra = ["pic.png", "second.png", "--prompt", "a fox"];
        assert_eq!(
            parse(&extra, &mut refused, &mut option).err(),
            Some(Error::UnknownOption)
        );
        assert_eq!(refused, Some("second.png"));
    }

    /// Upstream's tenth walk (generate.zig:364): an option without a value.
    #[test]
    fn an_option_without_a_value_refuses() {
        for option in ["--prompt", "--width", "--seed"] {
            let tokens = ["pic.png", option];
            assert_eq!(check(&tokens).err(), Some(Error::MissingValue));
        }
        let guidance = ["pic.png", "--prompt", "a fox", "--guidance"];
        assert_eq!(check(&guidance).err(), Some(Error::MissingValue));
    }

    /// Upstream's eleventh walk (generate.zig:373): a value cannot be
    /// another option.
    #[test]
    fn a_value_cannot_be_another_option() {
        let mut refused = None;
        let mut option = None;
        let swallowed = [
            "pic.png",
            "--prompt",
            "a fox",
            "--negative",
            "--slg-layers",
            "0.1",
        ];
        assert_eq!(
            parse(&swallowed, &mut refused, &mut option).err(),
            Some(Error::SkipLayerGuidanceRefused)
        );
        assert_eq!(refused, Some("--slg-layers"));
        let missing = ["pic.png", "--prompt", "--width", "1024"];
        assert_eq!(check(&missing).err(), Some(Error::MissingValue));
        let other = ["pic.png", "--prompt", "--cfg", "7"];
        assert_eq!(check(&other).err(), Some(Error::MissingValue));
        // a value that is another option names that option
        assert_eq!(
            refusal(&missing),
            "tf-moss-image-generate: --width: the option has no value"
        );
    }

    /// Upstream's twelfth walk (generate.zig:390): the output path and the
    /// prompt are required.
    #[test]
    fn the_output_and_prompt_are_required() {
        assert_eq!(
            check(&["--prompt", "a fox"]).err(),
            Some(Error::MissingOutput)
        );
        assert_eq!(check(&["pic.png"]).err(), Some(Error::MissingPrompt));
        assert_eq!(check(&[]).err(), Some(Error::MissingPrompt));
    }

    /// Upstream's thirteenth walk (generate.zig:399): an empty prompt.
    #[test]
    fn an_empty_prompt_refuses() {
        assert_eq!(
            check(&["pic.png", "--prompt", ""]).err(),
            Some(Error::EmptyPrompt)
        );
    }

    /// Upstream's fourteenth walk (generate.zig:404): every skip-layer
    /// spelling is refused and named.
    #[test]
    fn every_slg_spelling_is_named() {
        let mut refused = None;
        let mut option = None;
        for token in [
            "--slg",
            "--slg-layers",
            "--slg_scale",
            "--slg-start",
            "--slg_stop",
            "slg",
            "slg_layers",
            "slg_scale",
            "slg_start",
            "slg_stop",
        ] {
            let tokens = ["pic.png", "--prompt", "a fox", token, "0.5"];
            assert_eq!(
                parse(&tokens, &mut refused, &mut option).err(),
                Some(Error::SkipLayerGuidanceRefused)
            );
            assert_eq!(refused, Some(token));
        }
    }

    /// Upstream's fifteenth walk (generate.zig:415): a refused value names
    /// its option.
    #[test]
    fn a_refused_value_names_its_option() {
        let cases: [(&[&str], &str); 8] = [
            (
                &["pic.png", "--prompt", "a fox", "--width", "1000"],
                "tf-moss-image-generate: --width: must be a positive multiple of 16, at most 1536",
            ),
            (
                &["pic.png", "--prompt", "a fox", "--height", "1000"],
                "tf-moss-image-generate: --height: must be a positive multiple of 16, at most 1536",
            ),
            (
                &["pic.png", "--prompt", "a fox", "--width", "1552"],
                "tf-moss-image-generate: --width: is past 1536 a side or 1572864 pixels",
            ),
            (
                &["pic.png", "--prompt", "a fox", "--steps", "0"],
                "tf-moss-image-generate: --steps: must be from 1 to 200",
            ),
            (
                &["pic.png", "--prompt", "a fox", "--steps", "201"],
                "tf-moss-image-generate: --steps: is past 200",
            ),
            (
                &["pic.png", "--prompt", "a fox", "--seed", "-1"],
                "tf-moss-image-generate: --seed: must be a whole number from 0",
            ),
            (
                &["pic.png", "--prompt", "a fox", "--guidance", "0.5"],
                "tf-moss-image-generate: --guidance: must be a finite number from 1",
            ),
            (
                &["pic.png", "--prompt", " ", "--seed", "7"],
                "tf-moss-image-generate: --prompt: is blank",
            ),
        ];
        for (tokens, want) in cases {
            assert_eq!(refusal(tokens), want);
        }
    }

    /// Upstream's sixteenth walk (generate.zig:433): a refusal names the
    /// refused token, else the bare sentence.
    #[test]
    fn a_refusal_names_the_token_or_the_sentence() {
        let cases: [(&[&str], &str); 6] = [
            (
                &["pic.png", "--prompt", "a fox", "--cfg", "7"],
                "tf-moss-image-generate: --cfg: unknown option or extra argument",
            ),
            (
                &["pic.png", "--prompt", "a fox", "--negative", "--slg-layers"],
                "tf-moss-image-generate: --slg-layers: skip-layer guidance is not implemented",
            ),
            (
                &["pic.png", "--prompt", "a fox", "--width"],
                "tf-moss-image-generate: --width: the option has no value",
            ),
            (
                &[
                    "pic.png", "--prompt", "a fox", "--width", "1536", "--height", "1536",
                ],
                "tf-moss-image-generate: --height: is past 1536 a side or 1572864 pixels",
            ),
            (
                &["--width", "1024", "pic.png"],
                "tf-moss-image-generate: --prompt is required",
            ),
            (
                &["--prompt", "a fox"],
                "tf-moss-image-generate: the output PNG path is required",
            ),
        ];
        for (tokens, want) in cases {
            assert_eq!(refusal(tokens), want);
        }
    }
}
