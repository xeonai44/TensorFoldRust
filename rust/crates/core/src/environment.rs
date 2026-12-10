//! Named environment validation before model, driver and transport work;
//! successful values keep their old semantics.
//!
//! Port of `zig/src/platform/environment.zig`'s rule record and the word
//! shapes it reads (`environment_words.zig`). The rule tables and the
//! parse/check/read logic follow.

/// The one refusal (environment.zig:7).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Error;

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("InvalidEnvironment")
    }
}

impl std::error::Error for Error {}

/// What a variable configures (environment.zig:8).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Scope {
    Common,
    Cuda,
    Metal,
    Xpu,
    Slide,
    Hooks,
    Dsv41,
    Gemma4,
    Drama3,
    Glm,
    Flashnext,
    Nemotron,
    MinimaxM3,
    Chat,
    Hub,
}

/// How a variable's text is read (environment.zig:9).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    U32,
    U64,
    Size,
    Percent,
    Positive,
    Device,
    Segments,
    Mib,
    BitWidth,
    Word,
    Prompt,
    Flag,
    Toggle,
    Real,
    PositiveReal,
    SignedReal,
    Range,
    Path,
    Parallel,
    Names,
    Pairs,
    WordSet,
    Pair,
}

/// One reviewed variable: its name, scope, read kind and the bounds and
/// shapes the reader checks (environment.zig:12 Rule).
#[derive(Clone, Copy, Debug)]
pub struct Rule {
    pub name: &'static str,
    pub scope: Scope,
    pub also: Option<Scope>,
    pub kind: Kind,
    pub forms: &'static str,
    pub trim: &'static str,
    pub first_digit: bool,
    pub blank_default: bool,
    /// True where only an exact empty defaults; other whitespace-only text is
    /// malformed.
    pub empty_default_only: bool,
    /// A whole number's own bounds inside its kind's.
    pub min: u64,
    pub max: u64,
    pub base: u8,
    /// When nonempty, the only whole numbers accepted.
    pub only: &'static [u64],
    /// A whole number must be a multiple of this (0 included).
    pub multiple: u64,
    /// A `.word` setting matches its texts in any case.
    pub ignore_case: bool,
    /// A `.word` setting's accepted texts; the parsed value is the index.
    pub words: &'static [&'static str],
    /// A legacy name ignored, and so never refused, while its canonical name
    /// is set.
    pub alias_of: Option<&'static str>,
    /// False where the old reader took only 0, false and off as off.
    pub no_word: bool,
    /// A rank variable kept as an alias of this server flag.
    pub flag: Option<&'static str>,
    /// The release from which the server refuses this alias.
    pub retire: Option<&'static str>,
    pub yes_word: bool,
    pub fold: bool,
    pub word_values: &'static [u64],
    pub word_fallback: Option<u64>,
    pub split: &'static str,
    pub items: usize,
    pub set_switch: bool,
    pub pair_default: u32,
    pub zero_ok: bool,
    pub step: u64,
}

impl Rule {
    /// The field defaults (environment.zig:12-53).
    pub const DEFAULT: Rule = Rule {
        name: "",
        scope: Scope::Common,
        also: None,
        kind: Kind::U32,
        forms: "",
        trim: "",
        first_digit: false,
        blank_default: true,
        empty_default_only: false,
        min: 0,
        max: u64::MAX,
        base: 10,
        only: &[],
        multiple: 1,
        ignore_case: false,
        words: &[],
        alias_of: None,
        no_word: true,
        flag: None,
        retire: None,
        yes_word: true,
        fold: false,
        word_values: &[],
        word_fallback: None,
        split: ", ",
        items: 0,
        set_switch: false,
        pair_default: 8,
        zero_ok: false,
        step: 1,
    };

    /// Whether the row applies to `scope` (environment.zig:54 matches).
    pub fn matches(&self, scope: Scope) -> bool {
        self.scope == scope || self.also == Some(scope)
    }
}

/// Whether the kind is one of the reals (environment.zig:59 isReal).
pub fn is_real(kind: Kind) -> bool {
    matches!(kind, Kind::Real | Kind::PositiveReal | Kind::SignedReal)
}

/// The release from which the server refuses the rank aliases
/// (environment.zig:11).
pub const ALIAS_RETIRE: &str = "1.4.0";

pub use crate::environment_words as words;
