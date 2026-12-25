//! ``serve --config FILE.toml``: the file's keys become serve flags ahead of
//! the command line's, which then win.
//!
//! Port of `zig/src/server/cli_config.zig` (239 lines) with its 8
//! `cli_config_test.zig` walks.

use crate::cli;
use crate::cli_args::{Args, Repeated, Usage, UsageError};
use crate::toml_flat::{self, Scalar, Value};
use std::io::Read as _;

/// The largest file read, in bytes.
///
/// Upstream: `cli_config.zig:9  pub const limit`.
pub const LIMIT: usize = 1 << 20;

/// Upstream: `cli_config.zig:11  pub const Expanded`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Expanded {
    /// What ``cli.parse`` reads.
    pub argv: Vec<String>,
    /// The file, when one was read.
    pub path: Option<String>,
    /// The settings it held.
    pub options: usize,
    /// The line that sets ``api-key``, or 0: such a file must be unreadable by
    /// other users.
    pub secret: u32,
}

/// ``--config`` on the command line: its file, its place (`width` tokens from
/// `at`) and whether a model is named.
///
/// Upstream: `cli_config.zig:20  pub const Found`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Found {
    pub path: String,
    pub at: usize,
    pub width: usize,
    pub model: bool,
}

/// One argument of ``serve`` as ``cli.parse`` consumes it.
///
/// Upstream: `cli_config.zig:23  const Step`.
struct Step {
    at: usize,
    width: usize,
    name: Option<String>,
    value: Option<String>,
    valueless: bool,
}

/// ``serve``'s arguments, one flag or positional a step; an unknown flag takes
/// no value (parse refuses it later).
struct Walk<'a> {
    argv: &'a [String],
    i: usize,
}

impl<'a> Walk<'a> {
    fn next(&mut self) -> Option<Step> {
        if self.i >= self.argv.len() {
            return None;
        }
        let at = self.i;
        let token = &self.argv[at];
        self.i += 1;
        if !token.starts_with("--") {
            return Some(Step {
                at,
                width: 1,
                name: None,
                value: None,
                valueless: false,
            });
        }
        let eq = token.find('=');
        let name = match eq {
            Some(e) => &token[..e],
            None => token.as_str(),
        };
        let Some(flag) = cli::find(name) else {
            return Some(Step {
                at,
                width: 1,
                name: Some(name.to_string()),
                value: None,
                valueless: false,
            });
        };
        if flag.kind == crate::cli_flag::Kind::StoreTrue {
            return Some(Step {
                at,
                width: 1,
                name: Some(name.to_string()),
                value: None,
                valueless: false,
            });
        }
        if let Some(e) = eq {
            return Some(Step {
                at,
                width: 1,
                name: Some(name.to_string()),
                value: Some(token[e + 1..].to_string()),
                valueless: false,
            });
        }
        let disk = name == "--prompt-cache-disk";
        if self.i >= self.argv.len()
            || (disk && self.argv[self.i].starts_with("--"))
        {
            return Some(Step {
                at,
                width: 1,
                name: Some(name.to_string()),
                value: None,
                valueless: true,
            });
        }
        let value = self.argv[self.i].clone();
        self.i += 1;
        Some(Step {
            at,
            width: 2,
            name: Some(name.to_string()),
            value: Some(value),
            valueless: false,
        })
    }
}

fn fail<T>(u: &mut Usage, message: String) -> Result<T, UsageError> {
    cli::fail_usage(u, message)
}

/// Where ``--config`` is, walking the arguments as ``cli.parse`` consumes
/// them; None without one.
///
/// Upstream: `cli_config.zig:70  pub fn locate`.
///
/// # Errors
/// [`UsageError::Usage`] when `--config` is repeated, has a non-TOML name or
/// an argument lost its value.
pub fn locate(
    argv: &[String],
    u: &mut Usage,
) -> Result<Option<Found>, UsageError> {
    let mut found: Option<Found> = None;
    let mut model = false;
    let mut valueless: Option<String> = None;
    let mut walk = Walk { argv, i: 0 };
    while let Some(step) = walk.next() {
        let Some(name) = step.name.clone() else {
            model = true;
            continue;
        };
        if step.valueless && valueless.is_none() {
            valueless = Some(name.clone());
        }
        let Some(value) = step.value.clone() else {
            continue;
        };
        if name != "--config" {
            continue;
        }
        if found.is_some() {
            return fail(
                u,
                "argument --config: given twice; a command reads one config file".into(),
            );
        }
        if !value.to_ascii_lowercase().ends_with(".toml") {
            return fail(
                u,
                format!("argument --config: expected a .toml file: '{value}'"),
            );
        }
        found = Some(Found {
            path: value,
            at: step.at,
            width: step.width,
            model: false,
        });
    }
    let Some(mut found) = found else {
        return Ok(None);
    };
    if let Some(name) = valueless {
        return fail(u, format!("argument {name}: expected one argument"));
    }
    found.model = model;
    Ok(Some(found))
}

/// The command line names `flag`, so a repeatable flag's list in the file
/// gives way to it.
fn given(argv: &[String], flag: crate::cli_flag::Flag<'static>) -> bool {
    let mut walk = Walk { argv, i: 0 };
    while let Some(step) = walk.next() {
        if step.name.as_deref() == Some(flag.name) {
            return true;
        }
    }
    false
}

struct Where<'a> {
    u: &'a mut Usage,
    path: &'a str,
    line: u32,
    scratch: &'a mut Args,
    repeated: &'a mut Repeated,
}

impl Where<'_> {
    fn fail<T>(&mut self, message: String) -> Result<T, UsageError> {
        fail(
            self.u,
            format!("argument --config: {} line {}: {message}", self.path, self.line),
        )
    }

    /// The flag's own check of this value, as on the command line, so its
    /// refusal names the file's line.
    ///
    /// Upstream: `cli_config.zig:142  Where.check`.
    fn check(&mut self, flag: crate::cli_flag::Flag<'static>, value: Option<&str>) -> Result<(), UsageError> {
        // Check the single flag into scratch, then the late checks over the
        // whole scratch list; the file's line prefixes any refusal.
        match cli::one(self.scratch, self.repeated, flag, value, self.u) {
            Ok(()) => {
                if let Err(_err) = crate::cli_late::check(self.scratch, self.repeated, self.u) {
                    let message = self.u.message.clone();
                    return self.fail(message);
                }
                Ok(())
            }
            Err(_) => {
                let message = self.u.message.clone();
                self.fail(message)
            }
        }
    }

    /// ``--name=text`` for a string or a number, placed and checked; None for
    /// a boolean.
    ///
    /// Upstream: `cli_config.zig:150  Where.valued`.
    fn valued(
        &mut self,
        flag: crate::cli_flag::Flag<'static>,
        base: Option<&str>,
        scalar: &Scalar,
    ) -> Result<Option<String>, UsageError> {
        let raw = match scalar {
            Scalar::String(t) | Scalar::Integer(t) | Scalar::Float(t) => t,
            Scalar::Boolean(_) => return Ok(None),
        };
        let mut text = String::from_utf8_lossy(raw).into_owned();
        if flag.name == "--drafter" {
            text = anchored(base, &text);
        } else if flag.path && !text.is_empty() {
            if text.starts_with('~') {
                return self.fail(format!(
                    "{}: no shell expands ~ in a config file; write the whole path",
                    flag.name
                ));
            }
            if let Some(b) = base {
                if !std::path::Path::new(&text).is_absolute() {
                    text = join_path(b, &text);
                }
            }
        }
        self.check(flag, Some(&text))?;
        Ok(Some(format!("{}={text}", flag.name)))
    }
}

fn join_path(base: &str, rel: &str) -> String {
    std::path::Path::new(base)
        .join(rel)
        .to_string_lossy()
        .into_owned()
}

/// The served ``--no-x`` that undoes the switch ``--x``; None without one.
///
/// Upstream: `cli_config.zig:168  fn negative`.
fn negative(flag: crate::cli_flag::Flag<'static>) -> Option<crate::cli_flag::Flag<'static>> {
    served(&format!("--no-{}", &flag.name[2..]))
        .filter(|f| f.kind == crate::cli_flag::Kind::StoreTrue && f.native)
}

/// The served ``--x`` that ``--no-x`` undoes, which is then the one key for
/// the pair; None for any other flag.
///
/// Upstream: `cli_config.zig:173  fn positive`.
fn positive(flag: crate::cli_flag::Flag<'static>) -> Option<String> {
    let rest = flag.name.strip_prefix("--no-")?;
    served(&format!("--{rest}"))
        .filter(|f| f.kind == crate::cli_flag::Kind::StoreTrue && f.native)
        .map(|f| f.name.to_string())
}

fn served(name: &str) -> Option<crate::cli_flag::Flag<'static>> {
    cli::find(name).filter(|f| f.kind == crate::cli_flag::Kind::StoreTrue && f.native)
}

/// A model or drafter that starts with ./ or ../ is a folder beside the file;
/// any other text is left as written.
///
/// Upstream: `cli_config.zig:185  fn anchored`.
fn anchored(base: Option<&str>, text: &str) -> String {
    let Some(b) = base else {
        return text.to_string();
    };
    if !content_starts(text, "./") && !content_starts(text, "../") {
        return text.to_string();
    }
    let rel = if content_starts(text, "./") { &text[2..] } else { text };
    let joined = join_path(b, rel);
    if joined.starts_with("--") {
        join_path(".", &joined)
    } else {
        joined
    }
}

fn content_starts(text: &str, prefix: &str) -> bool {
    text.starts_with(prefix)
}

/// The file's text checked against the flag table and merged with the command
/// line; it reads no file.
///
/// Upstream: `cli_config.zig:102  pub fn merge`.
///
/// # Errors
/// [`UsageError::Usage`] naming the file's line and the refusal.
pub fn merge(
    argv: &[String],
    found: &Found,
    text: &str,
    u: &mut Usage,
) -> Result<Expanded, UsageError> {
    let entries = match toml_flat::parse(text.as_bytes()) {
        Ok(entries) => entries,
        Err(problem) => {
            return fail(
                u,
                format!(
                    "argument --config: {} line {}: {}",
                    found.path, problem.line, problem.message
                ),
            );
        }
    };
    let mut out: Vec<String> = Vec::new();
    let mut seen: Vec<String> = Vec::new();
    let mut model: Option<String> = None;
    let mut secret = 0u32;
    let base = std::path::Path::new(&found.path)
        .parent()
        .map(|p| p.to_string_lossy().into_owned())
        .filter(|s| !s.is_empty());
    for entry in &entries {
        let mut scratch = Args::default();
        let mut repeated = Repeated::default();
        let original_key = String::from_utf8_lossy(&entry.key).into_owned();
        let mut key = original_key.clone();
        key = key.replace('_', "-");
        let mut at = Where {
            u,
            path: &found.path,
            line: entry.line,
            scratch: &mut scratch,
            repeated: &mut repeated,
        };
        if key == "model" {
            let Value::Scalar(Scalar::String(raw)) = &entry.value else {
                return at.fail("model takes a string".into());
            };
            let m = anchored(base.as_deref(), &String::from_utf8_lossy(raw));
            if m.starts_with("--") {
                return at.fail(format!(
                    "model cannot start with --, which parse reads as a flag: write a folder as ./{m}"
                ));
            }
            model = Some(m);
            continue;
        }
        if key == "config" {
            return at.fail("a config file cannot name another config file".into());
        }
        let full = format!("--{key}");
        let Some(flag) = cli::find(&full) else {
            return at.fail(format!("unknown key '{original_key}'"));
        };
        if !flag.native {
            return at.fail(format!("{} is not served by this build", flag.name));
        }
        if let Some(prev) = seen.iter().find(|s| *s == flag.name) {
            let _ = prev;
            return at.fail(format!(
                "{} is set twice ('{original_key}' and its other spelling)",
                flag.name
            ));
        }
        seen.push(flag.name.to_string());
        if flag.name == "--api-key" {
            secret = entry.line;
        }
        let start = out.len();
        match flag.kind {
            crate::cli_flag::Kind::StoreTrue => {
                let Value::Scalar(Scalar::Boolean(on)) = &entry.value else {
                    return at.fail(format!(
                        "{} is a switch: use true or false",
                        flag.name
                    ));
                };
                if let Some(pos) = positive(flag) {
                    return at.fail(format!(
                        "{} has the switch {pos}: write {} = {}",
                        flag.name,
                        &pos[2..],
                        if *on { "false" } else { "true" }
                    ));
                }
                let on_flag = if *on {
                    flag
                } else {
                    match negative(flag) {
                        Some(other) => other,
                        None => continue,
                    }
                };
                at.check(on_flag, None)?;
                out.push(on_flag.name.to_string());
            }
            crate::cli_flag::Kind::Value => match &entry.value {
                Value::Array(_) => {
                    return at.fail(format!("{} takes one value, not a list", flag.name));
                }
                Value::Scalar(s) => match at.valued(flag, base.as_deref(), s)? {
                    Some(token) => out.push(token),
                    None => {
                        return at.fail(format!(
                            "{} takes a value, not true or false",
                            flag.name
                        ));
                    }
                },
            },
            crate::cli_flag::Kind::Append => match &entry.value {
                Value::Array(list) => {
                    let flag_copy = flag;
                    for item in list {
                        let s = Scalar::String(item.clone());
                        if let Some(token) = at.valued(flag_copy, base.as_deref(), &s)? {
                            out.push(token);
                        }
                    }
                }
                Value::Scalar(s) => match at.valued(flag, base.as_deref(), s)? {
                    Some(token) => out.push(token),
                    None => {
                        return at.fail(format!(
                            "{} takes values, not true or false",
                            flag.name
                        ));
                    }
                },
            },
        }
        // a repeatable flag the command line names replaces the file's list,
        // so an old key or host does not stay
        if flag.kind == crate::cli_flag::Kind::Append && given(argv, flag) {
            out.truncate(start);
        }
    }
    let mut merged: Vec<String> = Vec::new();
    if !found.model {
        if let Some(m) = model {
            merged.push(m);
        }
    }
    merged.extend(out);
    merged.extend(argv[..found.at].iter().cloned());
    merged.extend(argv[found.at + found.width..].iter().cloned());
    Ok(Expanded {
        argv: merged,
        path: Some(found.path.clone()),
        options: entries.len(),
        secret,
    })
}

/// The line ``serve`` adds under a usage error when a file was read, so a flag
/// nobody typed has a source.
///
/// Upstream: `cli_config.zig:155  pub fn note`.
#[must_use]
pub fn note(e: &Expanded) -> Option<String> {
    let path = e.path.as_ref()?;
    Some(format!(
        "--config {path} supplied {} option{}, read before the command line's",
        e.options,
        if e.options == 1 { "" } else { "s" }
    ))
}

/// ``serve``'s arguments with ``--config FILE.toml`` replaced by the file's
/// flags, ahead of the command line's.
///
/// Upstream: `cli_config.zig:34  pub fn expand`.
///
/// # Errors
/// [`UsageError::Usage`] for an unreadable, unsafe or invalid file.
pub fn expand(argv: &[String], u: &mut Usage) -> Result<Expanded, UsageError> {
    let Some(found) = locate(argv, u)? else {
        return Ok(Expanded {
            argv: argv.to_vec(),
            ..Expanded::default()
        });
    };
    let path = found.path.clone();
    let open = open_nofollow(&path).map_err(|e| {
        u.message = format!(
            "argument --config: cannot open {path} ({}); name an existing file, not a link",
            error_name(&e)
        );
        UsageError::Usage
    });
    let file = match open {
        Ok(f) => f,
        Err(_) => return Err(UsageError::Usage),
    };
    let st = match file.metadata() {
        Ok(m) => m,
        Err(_) => {
            return fail(
                u,
                format!("argument --config: cannot read the mode of {path}"),
            );
        }
    };
    #[cfg(unix)]
    let mode = {
        use std::os::unix::fs::MetadataExt as _;
        st.mode()
    };
    #[cfg(not(unix))]
    let mode: u32 = 0o100000;
    if (mode & 0o170000) != 0o100000 {
        return fail(
            u,
            format!("argument --config: {path} is not a regular file"),
        );
    }
    if (mode & 0o022) != 0 {
        return fail(
            u,
            format!(
                "argument --config: {path} can be written by other users (mode 0{:o}): it chooses what is served; use chmod go-w",
                mode & 0o7777
            ),
        );
    }
    let mut text: Vec<u8> = Vec::new();
    let mut limited = (&file).take(LIMIT as u64 + 1);
    if limited.read_to_end(&mut text).is_err() {
        return fail(
            u,
            format!("argument --config: cannot read {path} (Read)"),
        );
    }
    if text.len() > LIMIT {
        return fail(u, format!("argument --config: {path} is over 1 MiB"));
    }
    let Ok(text) = String::from_utf8(text) else {
        return fail(
            u,
            format!("argument --config: {path} is not valid UTF-8"),
        );
    };
    let out = merge(argv, &found, &text, u)?;
    if out.secret != 0 && (mode & 0o044) != 0 {
        return fail(
            u,
            format!(
                "argument --config: {path} line {}: api-key is set in a file other users can read (mode 0{:o}); use chmod 600, or api-key-file",
                out.secret,
                mode & 0o7777
            ),
        );
    }
    Ok(out)
}

fn open_nofollow(path: &str) -> std::io::Result<std::fs::File> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(path)
    }
    #[cfg(not(unix))]
    {
        std::fs::File::open(path)
    }
}

fn error_name(e: &std::io::Error) -> &'static str {
    #[cfg(unix)]
    if let Some(code) = e.raw_os_error() {
        if code == libc::ENOENT {
            return "FileNotFound";
        }
        if code == libc::ELOOP {
            return "SymLinkLoop";
        }
        if code == libc::EACCES || code == libc::EPERM {
            return "AccessDenied";
        }
    }
    match e.kind() {
        std::io::ErrorKind::NotFound => "FileNotFound",
        std::io::ErrorKind::PermissionDenied => "AccessDenied",
        _ => "OpenFailed",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli_args::Usage;
    use crate::cli as cli_mod;

    struct Fixture {
        u: Usage,
    }

    impl Fixture {
        fn new() -> Fixture {
            Fixture { u: Usage::default() }
        }

        fn merged(&mut self, text: &str, rest: &[&str]) -> Result<Vec<String>, UsageError> {
            let mut argv: Vec<String> = vec!["--config".into(), "f.toml".into()];
            argv.extend(rest.iter().map(|s| s.to_string()));
            let found = locate(&argv, &mut self.u)?.unwrap();
            let out = merge(&argv, &found, text, &mut self.u)?;
            Ok(out.argv)
        }

        fn tokens(&mut self, text: &str, want: &[&str]) -> Result<(), String> {
            let got = self.merged(text, &[]).map_err(|_| self.u.message.clone())?;
            if got.len() != want.len() {
                return Err(format!(
                    "file: {text}\n got {got:?}\n want {want:?}"
                ));
            }
            for (w, g) in want.iter().zip(got.iter()) {
                if w != g {
                    return Err(format!("got {g:?}, want {w:?}"));
                }
            }
            Ok(())
        }

        fn refused(&mut self, text: &str, line: u32, message: &str) -> Result<(), String> {
            let argv = vec!["--config".to_string(), "f.toml".to_string()];
            let found = locate(&argv, &mut self.u)
                .map_err(|_| self.u.message.clone())?
                .unwrap();
            if merge(&argv, &found, text, &mut self.u).is_ok() {
                return Err(format!("config parsed; expected refusal on line {line}: {message}"));
            }
            let want = format!("argument --config: f.toml line {line}: {message}");
            if self.u.message != want {
                return Err(format!(
                    "got {:?}, want {:?}",
                    self.u.message, want
                ));
            }
            Ok(())
        }

        fn locate_fails(&mut self, argv: &[&str], message: &str) -> Result<(), String> {
            let argv: Vec<String> = argv.iter().map(|s| s.to_string()).collect();
            match locate(&argv, &mut self.u) {
                Ok(_) => Err(format!("located; expected {message}")),
                Err(_) => {
                    if self.u.message != message {
                        Err(format!(
                            "got {:?}, want {:?}",
                            self.u.message, message
                        ))
                    } else {
                        Ok(())
                    }
                }
            }
        }
    }

    fn parse(argv: &[String], u: &mut Usage) -> Result<Args, UsageError> {
        cli_mod::parse(argv, u)
    }

    /// Upstream: `cli_config_test.zig:55  test "serve --config: locate finds the flag as parse consumes arguments"`.
    #[test]
    fn serve_config_locate_finds_the_flag_as_parse_consumes_arguments() {
        let mut f = Fixture::new();
        let strs = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert!(locate(&strs(&["m", "--port", "1"]), &mut f.u).unwrap().is_none());
        let spaced = locate(
            &strs(&["m", "--port", "1", "--config", "a.toml", "--dashboard"]),
            &mut f.u,
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            spaced,
            Found {
                path: "a.toml".into(),
                at: 3,
                width: 2,
                model: true
            }
        );
        let joined = locate(&strs(&["--config=dir/a.TOML", "m"]), &mut f.u)
            .unwrap()
            .unwrap();
        assert_eq!(
            joined,
            Found {
                path: "dir/a.TOML".into(),
                at: 0,
                width: 1,
                model: true
            }
        );
        assert!(!locate(&strs(&["--config", "a.toml", "--port", "1"]), &mut f.u)
            .unwrap()
            .unwrap()
            .model);
        assert!(locate(&strs(&["m", "--name", "--config"]), &mut f.u).unwrap().is_none());
        assert!(!locate(&strs(&["--name", "served", "--config", "a.toml"]), &mut f.u)
            .unwrap()
            .unwrap()
            .model);
        assert!(locate(&strs(&["m", "--name=--config", "a.toml"]), &mut f.u).unwrap().is_none());
        assert!(locate(&strs(&["m", "--port"]), &mut f.u).unwrap().is_none());
        assert!(locate(&strs(&["m", "--bogus", "--config"]), &mut f.u).unwrap().is_none());
        f.locate_fails(
            &["--config", "a.toml", "--config=b.toml"],
            "argument --config: given twice; a command reads one config file",
        )
        .unwrap();
        assert!(locate(&strs(&["m", "--config"]), &mut f.u).unwrap().is_none());
        let mut u = Usage::default();
        assert!(parse(&strs(&["m", "--config"]), &mut u).is_err());
        assert_eq!(u.message, "argument --config: expected one argument");
        f.locate_fails(
            &["--config", "a.yaml"],
            "argument --config: expected a .toml file: 'a.yaml'",
        )
        .unwrap();
        f.locate_fails(&["--config="], "argument --config: expected a .toml file: ''")
            .unwrap();
        f.locate_fails(
            &["--config", "toml"],
            "argument --config: expected a .toml file: 'toml'",
        )
        .unwrap();
        f.locate_fails(
            &["m", "--prompt-cache-disk", "--config", "a.toml", "cache"],
            "argument --prompt-cache-disk: expected one argument",
        )
        .unwrap();
        f.locate_fails(
            &["m", "--config", "a.toml", "--port"],
            "argument --port: expected one argument",
        )
        .unwrap();
    }

    /// Upstream: `cli_config_test.zig:82  test "serve --config: each kind of flag takes its values and refuses the rest by line"`.
    #[test]
    fn serve_config_each_kind_of_flag_takes_its_values_and_refuses_the_rest_by_line() {
        let mut f = Fixture::new();
        f.tokens("", &[]).unwrap();
        f.tokens(
            "host = \"0.0.0.0\"\nport = 9000\ntemperature = 0.5\n",
            &["--host=0.0.0.0", "--port=9000", "--temperature=0.5"],
        )
        .unwrap();
        f.tokens(
            "max_tokens = 1_024\ntop-k = +40\nparallel = \"auto\"\n",
            &["--max-tokens=1024", "--top-k=40", "--parallel=auto"],
        )
        .unwrap();
        f.tokens(
            "chat-template = \"-x\"\nname = \"\"\n",
            &["--chat-template=-x", "--name="],
        )
        .unwrap();
        f.tokens("alias = \"a\"\n", &["--alias=a"]).unwrap();
        f.tokens(
            "alias = [\"a\", \"b\"]\napi_key = []\n",
            &["--alias=a", "--alias=b"],
        )
        .unwrap();
        f.tokens(
            "dashboard = true\nmetrics-open = false\n",
            &["--dashboard"],
        )
        .unwrap();
        f.tokens("thinking = false\n", &["--no-thinking"]).unwrap();
        f.refused(
            "no-thinking = false\n",
            1,
            "--no-thinking has the switch --thinking: write thinking = true",
        )
        .unwrap();
        f.refused(
            "port = 1\nno_thinking = true\n",
            2,
            "--no-thinking has the switch --thinking: write thinking = false",
        )
        .unwrap();
        f.tokens("thinking = true\nno_drafts = true\n", &["--thinking", "--no-drafts"])
            .unwrap();
        f.tokens("no-drafts = false\n", &[]).unwrap();
        f.refused("port = 1\nprot = 2\n", 2, "unknown key 'prot'").unwrap();
        f.refused("\"--port\" = 2\n", 1, "unknown key '--port'").unwrap();
        f.refused(
            "config = \"other.toml\"\n",
            1,
            "a config file cannot name another config file",
        )
        .unwrap();
        f.refused("port = true\n", 1, "--port takes a value, not true or false")
            .unwrap();
        f.refused("port = [\"1\", \"2\"]\n", 1, "--port takes one value, not a list")
            .unwrap();
        f.refused("alias = true\n", 1, "--alias takes values, not true or false")
            .unwrap();
        f.refused(
            "# aliases\nalias = [\"a\",\n  false]\n",
            3,
            "an array holds strings only: quote each item",
        )
        .unwrap();
        f.refused("alias = [1]\n", 1, "an array holds strings only: quote each item")
            .unwrap();
        f.refused(
            "dashboard = \"yes\"\n",
            1,
            "--dashboard is a switch: use true or false",
        )
        .unwrap();
        f.refused(
            "dashboard = 1\n",
            1,
            "--dashboard is a switch: use true or false",
        )
        .unwrap();
        f.refused(
            "dashboard = [\"true\"]\n",
            1,
            "--dashboard is a switch: use true or false",
        )
        .unwrap();
        f.refused(
            "max-tokens = 1\nmax_tokens = 2\n",
            2,
            "--max-tokens is set twice ('max_tokens' and its other spelling)",
        )
        .unwrap();
        f.refused("model = 7\n", 1, "model takes a string").unwrap();
        f.refused("model = [\"m\"]\n", 1, "model takes a string").unwrap();
        f.refused(
            "model = \"--name\"\n",
            1,
            "model cannot start with --, which parse reads as a flag: write a folder as ./--name",
        )
        .unwrap();
        f.tokens("model = \"-m\"\n", &["-m"]).unwrap();
        f.refused(
            "port = 1\n[serve]\n",
            2,
            "tables are not read: every key is a top-level setting",
        )
        .unwrap();
        assert!(!cli_mod::find("--vision-offload").unwrap().native);
        assert!(!cli_mod::find("--policy").unwrap().native);
        f.refused(
            "vision-offload = false\n",
            1,
            "--vision-offload is not served by this build",
        )
        .unwrap();
        f.refused("port = 1\npolicy = []\n", 2, "--policy is not served by this build")
            .unwrap();
        f.refused(
            "lane-kernels = \"auto\"\n",
            1,
            "--lane-kernels is not served by this build",
        )
        .unwrap();
    }

    /// Upstream: `cli_config_test.zig:153  test "serve --config: the file's model yields to the command line's, and its flags come first"`.
    #[test]
    fn serve_config_the_files_model_yields_to_the_command_lines_and_its_flags_come_first() {
        let mut f = Fixture::new();
        let text = "port = 1\nmodel = \"file/model\"\nalias = [\"a\"]\n";
        let alone = f.merged(text, &["--port", "2"]).unwrap();
        assert_eq!(alone.len(), 5);
        for (w, g) in ["file/model", "--port=1", "--alias=a", "--port", "2"]
            .iter()
            .zip(alone.iter())
        {
            assert_eq!(w, g);
        }
        let named = f.merged(text, &["cli/model", "--alias", "z"]).unwrap();
        for (w, g) in ["--port=1", "cli/model", "--alias", "z"].iter().zip(named.iter()) {
            assert_eq!(w, g);
        }
        assert_eq!(named.len(), 4);
        let argv: Vec<String> = ["m", "--dashboard", "--config=f.toml", "--port", "3"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let found = locate(&argv, &mut f.u).unwrap().unwrap();
        let out = merge(&argv, &found, "port = 1\n", &mut f.u).unwrap();
        for (w, g) in ["--port=1", "m", "--dashboard", "--port", "3"]
            .iter()
            .zip(out.argv.iter())
        {
            assert_eq!(w, g);
        }
        assert_eq!(out.path.as_deref(), Some("f.toml"));
        assert_eq!(out.options, 1);
    }

    /// Upstream: `cli_config_test.zig:173  test "serve --config: a relative path in the file starts at the file's folder"`.
    #[test]
    fn serve_config_a_relative_path_in_the_file_starts_at_the_files_folder() {
        let mut f = Fixture::new();
        let text = "model = \"./weights/m\"\nchat-template = \"t.jinja\"\napi-key-file = \"../keys\"\nlearn-dir = \"/abs/learn\"\ndrafter = \"./drafter\"\nname = \"plain/name\"\nkv-cache = \"bf16\"\nglp = \"vec.gguf\"\nglp-alpha = 0.5\n";
        let argv: Vec<String> = ["--config", "conf/f.toml"].iter().map(|s| s.to_string()).collect();
        let found = locate(&argv, &mut f.u).unwrap().unwrap();
        let out = merge(&argv, &found, text, &mut f.u).unwrap();
        let want = [
            "conf/weights/m",
            "--chat-template=conf/t.jinja",
            "--api-key-file=conf/../keys",
            "--learn-dir=/abs/learn",
            "--drafter=conf/drafter",
            "--name=plain/name",
            "--kv-cache=bf16",
            "--glp=conf/vec.gguf",
            "--glp-alpha=0.5",
        ];
        assert_eq!(out.argv.len(), want.len());
        for (w, g) in want.iter().zip(out.argv.iter()) {
            assert_eq!(w, g);
        }
        f.tokens(
            "model = \"org/Model\"\ndrafter = \"org/Drafter\"\n",
            &["org/Model", "--drafter=org/Drafter"],
        )
        .unwrap();
        let rel = merge(
            &argv,
            &found,
            "model = \"org/Model\"\ndrafter = \"../d\"\n",
            &mut f.u,
        )
        .unwrap();
        for (w, g) in ["org/Model", "--drafter=conf/../d"].iter().zip(rel.argv.iter()) {
            assert_eq!(w, g);
        }
        let odd: Vec<String> = ["--config=--conf/f.toml"].iter().map(|s| s.to_string()).collect();
        let found = locate(&odd, &mut f.u).unwrap().unwrap();
        let dashed = merge(
            &odd,
            &found,
            "model = \"./weights\"\ncompact-memory = 123\n",
            &mut f.u,
        )
        .unwrap();
        for (w, g) in ["./--conf/weights", "--compact-memory=--conf/123"]
            .iter()
            .zip(dashed.argv.iter())
        {
            assert_eq!(w, g);
        }
        f.tokens(
            "model = \"./m\"\nchat-template = \"t.jinja\"\n",
            &["./m", "--chat-template=t.jinja"],
        )
        .unwrap();
    }

    /// Upstream: `cli_config_test.zig:211  test "serve --config: a file parses as its flags typed by hand, and the command line wins"`.
    #[test]
    fn serve_config_a_file_parses_as_its_flags_typed_by_hand_and_the_command_line_wins() {
        let mut f = Fixture::new();
        let text = "model = \"org/Model\"\nhost = \"0.0.0.0\"\nport = 9000\ncontext = 131072\ntemperature = 0.6\nthinking = false\ndashboard = true\nalias = [\"a\", \"b\"]\ncompact-at = \"auto\"\nprompt_cache_gib = 2.5\n";
        let typed: Vec<String> = [
            "org/Model", "--host", "0.0.0.0", "--port", "9000", "--context", "131072",
            "--temperature", "0.6", "--no-thinking", "--dashboard", "--alias", "a",
            "--alias", "b", "--compact-at", "auto", "--prompt-cache-gib", "2.5",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let merged_args = f.merged(text, &[]).unwrap();
        let from_file = parse(&merged_args, &mut f.u).unwrap();
        let by_hand = parse(&typed, &mut f.u).unwrap();
        assert_eq!(by_hand, from_file);
        assert_eq!(
            format!("{:?}", cli_mod::request("d", "t", &by_hand).unwrap()),
            format!("{:?}", cli_mod::request("d", "t", &from_file).unwrap())
        );
        assert_eq!(from_file.port, 9000);
        assert!(!from_file.thinking && from_file.dashboard && from_file.compact_auto);

        let over_argv = f
            .merged(
                text,
                &[
                    "other/model", "--port", "9001", "--thinking", "--alias", "z",
                    "--compact-at", "0.5", "--temperature=0",
                ],
            )
            .unwrap();
        let over = parse(&over_argv, &mut f.u).unwrap();
        assert_eq!(over.model, "other/model");
        assert_eq!(over.port, 9001);
        assert!(over.thinking);
        assert_eq!(over.temperature, Some(0.0));
        assert!(!over.compact_auto);
        assert_eq!(over.compact_fraction, Some(0.5));
        assert_eq!(over.alias.len(), 1);
        assert_eq!(over.alias[0], "z");
        let keys_argv = f
            .merged(
                "api-key = [\"old\", \"older\"]\nallowed-host = \"a.example\"\nalias = \"kept\"\n",
                &["m", "--api-key=new", "--allowed-host", "b.example"],
            )
            .unwrap();
        let keys = parse(&keys_argv, &mut f.u).unwrap();
        assert_eq!(keys.api_key.len(), 1);
        assert_eq!(keys.api_key[0], "new");
        assert_eq!(keys.allowed_host.len(), 1);
        assert_eq!(keys.allowed_host[0], "b.example");
        assert_eq!(keys.alias[0], "kept");
        assert_eq!(over.host, "0.0.0.0");
        assert!(over.dashboard);

        if !cfg!(windows) {
            let argv = f.merged("unix-socket = \"/tmp/s.sock\"\n", &["m", "--port", "1"]).unwrap();
            assert!(parse(&argv, &mut f.u).is_err());
            assert_eq!(f.u.message, "argument --unix-socket: not allowed with --port");
        }
        f.refused(
            "model = \"m\"\n\nport = 99999\n",
            3,
            "argument --port: invalid port: '99999'",
        )
        .unwrap();
        f.refused(
            "backend = \"vbogus\"\n",
            1,
            "argument --backend: invalid choice: 'vbogus'",
        )
        .unwrap();
        f.refused(
            "port = 1\ntemperature = \"warm\"\n",
            2,
            "argument --temperature: invalid float value: 'warm'",
        )
        .unwrap();
        f.refused(
            "alias = [\"a\"]\nallowed-host = [\"ok.example\",\n  \"bad host:1\"]\n",
            2,
            "argument --allowed-host: expected a hostname or bracketed IP without a port: 'bad host:1'",
        )
        .unwrap();
        f.refused(
            "compact-at = 1.5\n",
            1,
            "argument --compact-at: expected auto or a fraction in (0, 1]: '1.5'",
        )
        .unwrap();
        f.refused(
            "port = 1\nidle-unload = -1\n",
            2,
            "argument --idle-unload: expected a seconds count from 0 (off) under 9223372036: '-1'",
        )
        .unwrap();
        f.refused(
            "name-priority = [\"a=background\", \"broken\"]\n",
            1,
            "argument --name-priority: takes ID=background, not 'broken'",
        )
        .unwrap();
        {
            let mut hosts = String::from("allowed-host = [\n");
            for n in 0..65 {
                hosts.push_str(&format!("  \"h{n}.example\",\n"));
            }
            hosts.push_str("]\n");
            f.refused(
                &hosts,
                1,
                "at most 64 --allowed-host and 64 --allowed-origin entries are allowed",
            )
            .unwrap();
            let argv: Vec<String> = ["--config", "f.toml", "--name-priority", "x=background"]
                .iter()
                .map(|s| s.to_string())
                .collect();
            let found = locate(&argv, &mut f.u).unwrap().unwrap();
            assert!(merge(&argv, &found, "name-priority = [\"broken\"]\n", &mut f.u).is_err());
            assert_eq!(
                f.u.message,
                "argument --config: f.toml line 1: argument --name-priority: takes ID=background, not 'broken'"
            );
        }
        {
            let argv: Vec<String> = ["--config", "f.toml", "--allowed-host", "b.example"]
                .iter()
                .map(|s| s.to_string())
                .collect();
            let found = locate(&argv, &mut f.u).unwrap().unwrap();
            assert!(merge(&argv, &found, "allowed-host = \"bad host:1\"\n", &mut f.u).is_err());
            assert_eq!(
                f.u.message,
                "argument --config: f.toml line 1: argument --allowed-host: expected a hostname or bracketed IP without a port: 'bad host:1'"
            );
        }
        f.refused(
            "port = 1\nrecall-dir = \"~/recall\"\n",
            2,
            "--recall-dir: no shell expands ~ in a config file; write the whole path",
        )
        .unwrap();
        f.tokens(
            "model = \"~/models/m\"\ndrafter = \"~/d\"\n",
            &["~/models/m", "--drafter=~/d"],
        )
        .unwrap();
        let argv = f.merged("port = 1\n", &[]).unwrap();
        assert!(parse(&argv, &mut f.u).is_err());
        assert_eq!(f.u.message, "the following arguments are required: model");
    }

    /// Upstream: `cli_config_test.zig:296  test "serve --config: expand reads the file, passes other commands through and names what it cannot read"`.
    #[cfg(unix)]
    #[test]
    fn serve_config_expand_reads_the_file_passes_other_commands_through_and_names_what_it_cannot_read() {
        use std::os::unix::fs::PermissionsExt as _;
        let mut f = Fixture::new();
        let plain: Vec<String> = ["m", "--port", "1"].iter().map(|s| s.to_string()).collect();
        let same = expand(&plain, &mut f.u).unwrap();
        assert_eq!(same.argv, plain);
        assert_eq!(same.path, None);
        assert_eq!(note(&same), None);

        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "tf-cli-config-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let write_mode = |path: &std::path::Path, data: &str, mode: u32| {
            use std::io::Write as _;
            use std::os::unix::fs::OpenOptionsExt as _;
            let mut opts = std::fs::OpenOptions::new();
            opts.write(true).create(true).truncate(true).mode(mode);
            let mut file = opts.open(path).unwrap();
            file.write_all(data.as_bytes()).unwrap();
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)).unwrap();
        };
        let serve_toml = dir.join("serve.toml");
        write_mode(&serve_toml, "model = \"org/Model\"\nport = 9000\n", 0o600);
        let path = serve_toml.to_string_lossy().into_owned();
        let read = expand(
            &["--config".to_string(), path.clone(), "--dashboard".into()],
            &mut f.u,
        )
        .unwrap();
        assert_eq!(read.argv.len(), 3);
        for (w, g) in ["org/Model", "--port=9000", "--dashboard"]
            .iter()
            .zip(read.argv.iter())
        {
            assert_eq!(w, g);
        }
        assert_eq!(
            note(&read).as_deref(),
            Some(
                format!(
                    "--config {path} supplied 2 options, read before the command line's"
                )
                .as_str()
            )
        );
        assert_eq!(
            note(&Expanded {
                argv: vec![],
                path: Some("x.toml".into()),
                options: 1,
                secret: 0
            })
            .as_deref(),
            Some("--config x.toml supplied 1 option, read before the command line's")
        );

        for mode in [0o664u32, 0o646, 0o666] {
            std::fs::set_permissions(&serve_toml, std::fs::Permissions::from_mode(mode))
                .unwrap();
            assert!(expand(&["--config".to_string(), path.clone()], &mut f.u).is_err());
            assert_eq!(
                f.u.message,
                format!(
                    "argument --config: {path} can be written by other users (mode 0{:o}): it chooses what is served; use chmod go-w",
                    mode & 0o7777
                )
            );
        }
        for mode in [0o600u32, 0o644, 0o640] {
            std::fs::set_permissions(&serve_toml, std::fs::Permissions::from_mode(mode))
                .unwrap();
            assert_eq!(
                expand(&["--config".to_string(), path.clone()], &mut f.u)
                    .unwrap()
                    .options,
                2
            );
        }
        let key_toml = dir.join("key.toml");
        write_mode(&key_toml, "model = \"m\"\n\napi-key = \"k\"\n", 0o644);
        let key = key_toml.to_string_lossy().into_owned();
        for mode in [0o644u32, 0o640, 0o604] {
            std::fs::set_permissions(&key_toml, std::fs::Permissions::from_mode(mode)).unwrap();
            assert!(expand(&["--config".to_string(), key.clone()], &mut f.u).is_err());
            assert_eq!(
                f.u.message,
                format!(
                    "argument --config: {key} line 3: api-key is set in a file other users can read (mode 0{:o}); use chmod 600, or api-key-file",
                    mode & 0o7777
                )
            );
        }
        std::fs::set_permissions(&key_toml, std::fs::Permissions::from_mode(0o600)).unwrap();
        assert_eq!(
            expand(&["--config".to_string(), key.clone()], &mut f.u)
                .unwrap()
                .secret,
            3
        );
        let link = dir.join("link.toml");
        std::os::unix::fs::symlink(&serve_toml, &link).unwrap();
        let link_s = link.to_string_lossy().into_owned();
        assert!(expand(&["--config".to_string(), link_s.clone()], &mut f.u).is_err());
        assert_eq!(
            f.u.message,
            format!(
                "argument --config: cannot open {link_s} (SymLinkLoop); name an existing file, not a link"
            )
        );
        let folder = dir.join("folder.toml");
        std::fs::create_dir(&folder).unwrap();
        let folder_s = folder.to_string_lossy().into_owned();
        assert!(expand(&["--config".to_string(), folder_s.clone()], &mut f.u).is_err());
        assert_eq!(
            f.u.message,
            format!("argument --config: {folder_s} is not a regular file")
        );
        let missing = dir.join("none.toml");
        let missing_s = missing.to_string_lossy().into_owned();
        assert!(
            expand(&["m".to_string(), "--config".into(), missing_s.clone()], &mut f.u).is_err()
        );
        assert_eq!(
            f.u.message,
            format!(
                "argument --config: cannot open {missing_s} (FileNotFound); name an existing file, not a link"
            )
        );
        let filler = "#".repeat(3 * LIMIT);
        for size in [LIMIT, LIMIT + 1, 3 * LIMIT] {
            write_mode(&serve_toml, &filler[..size], 0o600);
            let big = serve_toml.to_string_lossy().into_owned();
            if size == LIMIT {
                assert_eq!(
                    expand(&["m".to_string(), "--config".into(), big], &mut f.u)
                        .unwrap()
                        .options,
                    0
                );
            } else {
                assert!(expand(&["m".to_string(), "--config".into(), big], &mut f.u).is_err());
                assert_eq!(
                    f.u.message,
                    format!("argument --config: {path} is over 1 MiB")
                );
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Upstream: `cli_config_test.zig:352  test "serve --config: parse refuses the flag itself and capabilities lists it"`.
    #[test]
    fn serve_config_parse_refuses_the_flag_itself_and_capabilities_lists_it() {
        let mut f = Fixture::new();
        let argv: Vec<String> = ["m", "--config", "f.toml"].iter().map(|s| s.to_string()).collect();
        assert!(parse(&argv, &mut f.u).is_err());
        assert_eq!(
            f.u.message,
            "argument --config: serve reads it before its other flags; it cannot appear here"
        );
        let mut out = String::new();
        let _ = cli_mod::capabilities(
            &mut out,
            &cli_mod::Engines {
                version: "test",
                ..cli_mod::Engines::default()
            },
        );
        assert!(out.contains("\"--config\": {}"));
    }

    /// Upstream: `cli_config_test.zig:365  test "serve --config: CORS list overrides and file-line limits"`.
    #[test]
    fn serve_config_cors_list_overrides_and_file_line_limits() {
        let mut f = Fixture::new();
        let merged = f
            .merged(
                "cors-origin = [\"https://file.invalid\"]\n",
                &["m", "--cors-origin", "https://cli.invalid"],
            )
            .unwrap();
        let got = parse(&merged, &mut f.u).unwrap();
        assert_eq!(got.cors_origin.len(), 1);
        assert_eq!(got.cors_origin[0], "https://cli.invalid");
        let mut text = String::from("cors-origin = [");
        for i in 0..65 {
            if i > 0 {
                text.push_str(", ");
            }
            text.push_str("\"https://ui.invalid\"");
        }
        text.push_str("]\n");
        f.refused(&text, 1, "at most 64 --cors-origin entries are allowed")
            .unwrap();
    }
}
