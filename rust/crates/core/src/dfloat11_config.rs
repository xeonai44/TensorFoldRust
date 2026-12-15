//! config.json's dfloat11_config: the coding's two sizes, and which module
//! names are groups of which members.
//!
//! Port of `zig/src/core/dfloat11_config.zig` (237 lines): the config record,
//! its pattern language and the published configs' walks. The arena becomes
//! owned strings.

use std::fmt;

/// The longest pattern a config may hold; a longer one is refused by name
/// when the config is read.
///
/// Upstream: `dfloat11_config.zig:118  pub const max_pattern_bytes`.
pub const MAX_PATTERN_BYTES: usize = 2048;

/// Why a config was refused.
///
/// Upstream: `dfloat11_config.zig`'s error names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// The JSON is not the shape a config has.
    BadDfloat11Config,
    /// A pattern longer than [`MAX_PATTERN_BYTES`] or outside the language.
    UnsupportedDfloat11Pattern,
    /// Two patterns describe one module.
    AmbiguousDfloat11Pattern,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Error::BadDfloat11Config => "bad dfloat11 config",
            Error::UnsupportedDfloat11Pattern => "unsupported dfloat11 pattern",
            Error::AmbiguousDfloat11Pattern => "ambiguous dfloat11 pattern",
        })
    }
}

impl std::error::Error for Error {}

/// A module-name pattern and the members whose weights its group holds, in
/// order (none: the module's own weight).
///
/// Upstream: `dfloat11_config.zig:7  pub const Pattern`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pattern {
    pub text: String,
    pub members: Vec<String>,
}

/// The dfloat11 coding's sizes and patterns.
///
/// Upstream: `dfloat11_config.zig:12  pub const Config`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Config {
    pub bytes_per_thread: u32,
    pub threads_per_block: u32,
    pub patterns: Vec<Pattern>,
}

impl Config {
    /// The pattern that describes the whole of `module`; none when none
    /// does, an error when two do.
    ///
    /// Upstream: `dfloat11_config.zig:20  pub fn group`.
    ///
    /// # Errors
    /// [`Error::AmbiguousDfloat11Pattern`] when two patterns match.
    pub fn group(&self, module: &str) -> Result<Option<&Pattern>, Error> {
        let mut found: Option<&Pattern> = None;
        for p in &self.patterns {
            if !matches(p.text.as_bytes(), module.as_bytes()) {
                continue;
            }
            if let Some(first) = found {
                // captured by the test harness unless a walk fails
                eprintln!(
                    "dfloat11_config: {module} matches both {} and {}",
                    first.text, p.text
                );
                return Err(Error::AmbiguousDfloat11Pattern);
            }
            found = Some(p);
        }
        Ok(found)
    }
}

/// Upstream: `dfloat11_config.zig:48  pub fn parse`.
///
/// # Errors
/// [`Error::BadDfloat11Config`] for the wrong JSON shape,
/// [`Error::UnsupportedDfloat11Pattern`] for a pattern outside the language.
pub fn parse(text: &str) -> Result<Option<Config>, Error> {
    let root: serde_json::Value =
        serde_json::from_str(text).map_err(|_| Error::BadDfloat11Config)?;
    let serde_json::Value::Object(root) = root else {
        return Err(Error::BadDfloat11Config);
    };
    let Some(value) = root.get("dfloat11_config") else {
        return Ok(None);
    };
    let serde_json::Value::Object(o) = value else {
        return Err(Error::BadDfloat11Config);
    };
    let Some(threads) = o.get("threads_per_block") else {
        return Err(Error::BadDfloat11Config);
    };
    // the writers seen store the number in a list of one
    let serde_json::Value::Array(threads) = threads else {
        return Err(Error::BadDfloat11Config);
    };
    if threads.len() != 1 {
        return Err(Error::BadDfloat11Config);
    }
    let Some(dict) = o.get("pattern_dict") else {
        return Err(Error::BadDfloat11Config);
    };
    let serde_json::Value::Object(dict) = dict else {
        return Err(Error::BadDfloat11Config);
    };
    let mut patterns = Vec::with_capacity(dict.len());
    for (key, value) in dict {
        if key.len() > MAX_PATTERN_BYTES {
            return Err(Error::UnsupportedDfloat11Pattern);
        }
        if !readable(key.as_bytes()) {
            return Err(Error::UnsupportedDfloat11Pattern);
        }
        let serde_json::Value::Array(items) = value else {
            return Err(Error::BadDfloat11Config);
        };
        let mut members = Vec::with_capacity(items.len());
        for item in items {
            let serde_json::Value::String(m) = item else {
                return Err(Error::BadDfloat11Config);
            };
            if m.is_empty() {
                return Err(Error::BadDfloat11Config);
            }
            members.push(m.clone());
        }
        patterns.push(Pattern {
            text: key.clone(),
            members,
        });
    }
    Ok(Some(Config {
        bytes_per_thread: number(o.get("bytes_per_thread"))?,
        threads_per_block: number(Some(&threads[0]))?,
        patterns,
    }))
}

/// A JSON number as the config's size.
///
/// Upstream: `dfloat11_config.zig:73  fn number`.
fn number(v: Option<&serde_json::Value>) -> Result<u32, Error> {
    let Some(v) = v else {
        return Err(Error::BadDfloat11Config);
    };
    let Some(x) = v.as_u64() else {
        return Err(Error::BadDfloat11Config);
    };
    u32::try_from(x).map_err(|_| Error::BadDfloat11Config)
}

/// What one step of a pattern takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Byte,
    Any,
    Digit,
}

/// One step of a pattern: a byte as itself, `.` for any byte, `\.` for a dot,
/// `\d` for a digit, `\d+` for digits.
///
/// Upstream: `dfloat11_config.zig:80  const Atom`.
#[derive(Clone, Copy, Debug)]
struct Atom {
    kind: Kind,
    byte: u8,
    many: bool,
    len: usize,
}

impl Atom {
    /// Upstream: `dfloat11_config.zig:86  fn read`.
    fn read(p: &[u8]) -> Option<Atom> {
        let &first = p.first()?;
        match first {
            b'\\' => {
                let &second = p.get(1)?;
                if second == b'.' {
                    return Some(Atom {
                        kind: Kind::Byte,
                        byte: b'.',
                        many: false,
                        len: 2,
                    });
                }
                if second != b'd' {
                    return None;
                }
                let many = p.get(2) == Some(&b'+');
                Some(Atom {
                    kind: Kind::Digit,
                    byte: 0,
                    many,
                    len: if many { 3 } else { 2 },
                })
            }
            b'.' => Some(Atom {
                kind: Kind::Any,
                byte: 0,
                many: false,
                len: 1,
            }),
            b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'_' | b'-' => Some(Atom {
                kind: Kind::Byte,
                byte: first,
                many: false,
                len: 1,
            }),
            _ => None,
        }
    }

    /// Upstream: `dfloat11_config.zig:101  fn takes`.
    fn takes(self, c: u8) -> bool {
        match self.kind {
            Kind::Byte => c == self.byte,
            Kind::Any => true,
            Kind::Digit => c.is_ascii_digit(),
        }
    }
}

/// Whether every step of `pattern` is one this reader takes (the published
/// configs use no other).
///
/// Upstream: `dfloat11_config.zig:111  fn readable`.
fn readable(pattern: &[u8]) -> bool {
    let mut p = pattern;
    while !p.is_empty() {
        match Atom::read(p) {
            Some(a) => p = &p[a.len..],
            None => return false,
        }
    }
    true
}

/// Whether `name` (any length) is the whole of what `pattern` (a readable
/// one) describes, in O(atoms * name) time.
///
/// Upstream: `dfloat11_config.zig:121  fn matches`.
fn matches(pattern: &[u8], name: &[u8]) -> bool {
    if pattern.len() > MAX_PATTERN_BYTES {
        return false;
    }
    // each atom's offset in the pattern
    let mut at = [0u16; MAX_PATTERN_BYTES + 1];
    let mut n: usize = 0;
    let mut p: usize = 0;
    while p < pattern.len() {
        at[n] = p as u16;
        p += Atom::read(&pattern[p..]).expect("a readable pattern").len;
        n += 1;
    }
    // live[i]: the name read so far is the whole of atoms 0..i
    let mut live = [false; MAX_PATTERN_BYTES + 1];
    let mut next = [false; MAX_PATTERN_BYTES + 1];
    live[0] = true;
    for c in name {
        next[..=n].fill(false);
        let mut any = false;
        for i in 0..=n {
            if !live[i] {
                continue;
            }
            if i < n
                && Atom::read(&pattern[at[i] as usize..])
                    .expect("a readable pattern")
                    .takes(*c)
            {
                next[i + 1] = true;
                any = true;
            }
            if i > 0 {
                let prev = Atom::read(&pattern[at[i - 1] as usize..]).expect("a readable pattern");
                if prev.many && prev.takes(*c) {
                    next[i] = true;
                    any = true;
                }
            }
        }
        if !any {
            return false;
        }
        live[..=n].copy_from_slice(&next[..=n]);
    }
    live[n]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Four published repositories' dfloat11_config objects: keys and
    /// patterns as stored, the longer member lists cut short.
    ///
    /// Upstream: `dfloat11_config.zig:160  const published`.
    const PUBLISHED: [&str; 4] = [
        r#"{"dfloat11_config":{"bytes_per_thread":8,"pattern_dict":{"lm_head":[],"model.embed_tokens":[],"model.layers.\\d+":["self_attn.q_proj","self_attn.k_proj","self_attn.v_proj","self_attn.o_proj","mlp.gate_proj","mlp.up_proj","mlp.down_proj"]},"threads_per_block":[512],"version":"0.2.0"}}"#,
        r#"{"dfloat11_config":{"bytes_per_thread":8,"pattern_dict":{"transformer_blocks.\\d+":["norm1.linear","attn.to_q"],"single_transformer_blocks.\\d+":["norm.linear","proj_mlp"]},"threads_per_block":[512],"version":"0.2.0"}}"#,
        r#"{"dfloat11_config":{"bytes_per_thread":8,"pattern_dict":{"language_model.model.layers.\\d+":["self_attn.q_proj","mlp.down_proj"]},"threads_per_block":[512],"version":"0.2.0"}}"#,
        r#"{"dfloat11_config":{"bytes_per_thread":8,"pattern_dict":{"transformer_blocks\\.\\d+":["img_mod.1","attn.to_q"]},"threads_per_block":[512],"version":"0.5.0"}}"#,
    ];

    /// Upstream: `dfloat11_config.zig:175  test "the published configs read:
    /// sizes, patterns with and without an escaped dot, members in the
    /// list's order"`.
    #[test]
    fn the_published_configs_read() {
        let llama = parse(PUBLISHED[0]).expect("parsed").expect("present");
        assert_eq!(llama.bytes_per_thread, 8);
        assert_eq!(llama.threads_per_block, 512);
        assert_eq!(
            llama
                .group("lm_head")
                .expect("grouped")
                .expect("found")
                .members
                .len(),
            0
        );
        assert_eq!(
            llama
                .group("model.embed_tokens")
                .expect("grouped")
                .expect("found")
                .members
                .len(),
            0
        );
        let layer = llama
            .group("model.layers.31")
            .expect("grouped")
            .expect("found");
        assert_eq!(layer.members.len(), 7);
        assert_eq!(layer.members[0], "self_attn.q_proj");
        assert_eq!(layer.members[6], "mlp.down_proj");
        for name in [
            "model.layers",
            "model.layers.",
            "model.layers.3.mlp",
            "model.layers.x",
            "xmodel.layers.3",
            "lm_head2",
            "model.layerss.3",
        ] {
            assert_eq!(llama.group(name), Ok(None), "{name}");
        }

        // the whole name: a block of the single kind is not also a block of
        // the other kind
        let flux = parse(PUBLISHED[1]).expect("parsed").expect("present");
        assert_eq!(
            flux.group("single_transformer_blocks.7")
                .expect("grouped")
                .expect("found")
                .members[0],
            "norm.linear"
        );
        assert_eq!(
            flux.group("transformer_blocks.7")
                .expect("grouped")
                .expect("found")
                .members[0],
            "norm1.linear"
        );

        let gemma = parse(PUBLISHED[2]).expect("parsed").expect("present");
        assert!(
            gemma
                .group("language_model.model.layers.0")
                .expect("grouped")
                .is_some()
        );
        let edit = parse(PUBLISHED[3]).expect("parsed").expect("present");
        assert!(
            edit.group("transformer_blocks.59")
                .expect("grouped")
                .is_some()
        );
        // an escaped dot is a dot; a bare one is any byte, as the expression
        // says
        assert_eq!(edit.group("transformer_blocks_59"), Ok(None));
        assert!(
            flux.group("transformer_blocks_59")
                .expect("grouped")
                .is_some()
        );
    }

    /// Upstream: `dfloat11_config.zig:204  test "a config without the object
    /// is null; a pattern past the readable steps, or an odd size, is
    /// refused"`.
    #[test]
    fn a_config_without_the_object_is_null_and_odd_shapes_are_refused() {
        assert_eq!(parse("{\"model_type\":\"x\"}"), Ok(None));
        let head = "{\"dfloat11_config\":{\"bytes_per_thread\":8,\"threads_per_block\":[512],\"pattern_dict\":{\"";
        for pattern in [
            "layers.(\\\\d+)",
            "a|b",
            "x*",
            "x+",
            "layers.\\\\w+",
            "^lm_head$",
            "layers.[0-9]",
            "tail\\\\",
        ] {
            // upstream's format leaves the root object open; the port closes it
            let text = format!("{head}{pattern}\":[]}}}}}}");
            assert_eq!(
                parse(&text),
                Err(Error::UnsupportedDfloat11Pattern),
                "{pattern}"
            );
        }
        for text in [
            "[]",
            "{\"dfloat11_config\":7}",
            "{\"dfloat11_config\":{\"bytes_per_thread\":8,\"threads_per_block\":512,\"pattern_dict\":{}}}",
            "{\"dfloat11_config\":{\"bytes_per_thread\":8,\"threads_per_block\":[512,256],\"pattern_dict\":{}}}",
            "{\"dfloat11_config\":{\"bytes_per_thread\":8,\"threads_per_block\":[512]}}",
            "{\"dfloat11_config\":{\"threads_per_block\":[512],\"pattern_dict\":{}}}",
            "{\"dfloat11_config\":{\"bytes_per_thread\":-8,\"threads_per_block\":[512],\"pattern_dict\":{}}}",
            "{\"dfloat11_config\":{\"bytes_per_thread\":8,\"threads_per_block\":[512],\"pattern_dict\":{\"m\":[7]}}}",
            "{\"dfloat11_config\":{\"bytes_per_thread\":8,\"threads_per_block\":[512],\"pattern_dict\":{\"m\":\"w\"}}}",
            "{\"dfloat11_config\":",
        ] {
            assert_eq!(parse(text), Err(Error::BadDfloat11Config), "{text}");
        }
    }

    /// Upstream: `dfloat11_config.zig:228  test "a module two patterns
    /// describe is an error, not the first one's"`.
    #[test]
    fn a_module_two_patterns_describe_is_an_error() {
        let text = "{\"dfloat11_config\":{\"bytes_per_thread\":8,\"threads_per_block\":[512],\"pattern_dict\":\
                    {\"model.layers.\\\\d+\":[\"a\"],\"model.layers.\\\\d\\\\d\":[\"b\"]}}}";
        let c = parse(text).expect("parsed").expect("present");
        assert_eq!(
            c.group("model.layers.3")
                .expect("grouped")
                .expect("found")
                .members[0],
            "a"
        );
        assert_eq!(
            c.group("model.layers.12"),
            Err(Error::AmbiguousDfloat11Pattern)
        );
    }
}
