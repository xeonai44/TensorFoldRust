//! tf-h3-image-prompt's edit options, independent of its Metal input readers.
//!
//! Port of `zig/src/families/h3/edit_options.zig` (40 lines).

/// Each `--reference FILE` and `--anchors PREFIX` on the command line, in
/// order.
///
/// Upstream: `edit_options.zig:5  pub const Options`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Options<'a> {
    pub references: Vec<&'a str>,
    pub anchors: Vec<&'a str>,
}

/// The parse's refusal (upstream's `error.BadArguments`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BadArguments;

impl std::fmt::Display for BadArguments {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadArguments")
    }
}

impl std::error::Error for BadArguments {}

/// Parse `args`; the rest of the line and the options.
///
/// Upstream: `edit_options.zig:8  pub fn take`.
///
/// # Errors
/// [`BadArguments`] for a missing value or repeated references.
pub fn take<'a>(args: &[&'a str]) -> Result<(Vec<&'a str>, Options<'a>), BadArguments> {
    let mut rest: Vec<&'a str> = Vec::new();
    let mut refs: Vec<&'a str> = Vec::new();
    let mut prefixes: Vec<&'a str> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i] {
            "--reference" => {
                i += 1;
                if i == args.len() {
                    return Err(BadArguments);
                }
                refs.push(args[i]);
            }
            "--anchors" => {
                i += 1;
                if i == args.len() {
                    return Err(BadArguments);
                }
                prefixes.push(args[i]);
            }
            other => rest.push(other),
        }
        i += 1;
    }
    if refs.len() > 1 {
        return Err(BadArguments);
    }
    Ok((
        rest,
        Options {
            references: refs,
            anchors: prefixes,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors edit_options.zig:26: multiple references are rejected, zero or
    /// one kept.
    #[test]
    fn multiple_references_are_rejected() {
        let (none_rest, none) =
            take(&["tf-h3-image-prompt", "model", "prompt"]).expect("no options");
        assert_eq!(none.references.len(), 0);
        assert_eq!(none.anchors.len(), 0);
        assert_eq!(none_rest, ["tf-h3-image-prompt", "model", "prompt"]);

        let (one_rest, one) = take(&[
            "tf-h3-image-prompt",
            "--reference",
            "vision",
            "--anchors",
            "latent",
            "prompt",
        ])
        .expect("one reference");
        assert_eq!(one.references, ["vision"]);
        assert_eq!(one.anchors, ["latent"]);
        assert_eq!(one_rest, ["tf-h3-image-prompt", "prompt"]);
        assert_eq!(
            take(&[
                "--reference",
                "one",
                "--anchors",
                "first",
                "--reference",
                "two",
                "--anchors",
                "second"
            ]),
            Err(BadArguments)
        );
        assert_eq!(take(&["--reference"]), Err(BadArguments));
        assert_eq!(take(&["--anchors"]), Err(BadArguments));
    }
}
