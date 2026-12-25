//! ``tensorfold chat``: a conversation in the terminal with a model it serves
//! itself, or with a server already running.
//!
//! Port of `zig/src/server/chat_cli.zig` (452 lines): the argument/help
//! dispatch, key readers, credential set, `/v1/models` discovery, piped
//! message, conversation loop and HTTP turns. The managed child-server path
//! (`chat_cli_child.zig` + serve parser) is reported as a gap rather than
//! silently stubbed.

use crate::auth;
use crate::benchmark_sse;
use crate::benchmark_stop::{self, Sig};
use crate::benchmark_stream::{self, Fetch, FetchFailed};
use crate::chat_cli_args;
use crate::chat_cli_history::{self, History};
use crate::chat_cli_turn::{self, Credentials, Ended, Settings, Show, USER_AGENT};
use std::collections::BTreeMap;
use std::io::{BufRead, Read, Write};

pub type Environ = BTreeMap<String, String>;

/// Upstream: `chat_cli.zig:27  const max_line`.
pub const MAX_LINE: usize = 1 << 20;
/// Upstream: `chat_cli.zig:28  const max_message`.
pub const MAX_MESSAGE: usize = 16 << 20;
/// Upstream: `chat_cli.zig:29  const banner`.
pub const BANNER: &str = "Chatting with {s}. /help lists the commands; /bye or Ctrl-D ends the chat.\n";
/// Upstream: `chat_cli.zig:30  const prompt_hint`.
pub const PROMPT_HINT: &str = "(Type /bye or press Ctrl-D to end the chat.)\n";
/// Upstream: `chat_cli.zig:31  const cut_note`.
pub const CUT_NOTE: &str = "The reply stopped at its token limit; --max-tokens raises it.";
/// Upstream: `chat_cli.zig:32  const thought_note`.
pub const THOUGHT_NOTE: &str =
    "The reply held only reasoning, which is hidden; --show-thinking shows it.";
/// Upstream: `chat_cli.zig:24  const windows_child`.
pub const WINDOWS_CHILD: &str = "starting a server is not supported on Windows yet: run tensorfold serve MODEL, then tensorfold chat --url http://127.0.0.1:8080";
/// Port gap: the managed child path needs chat_cli_child + the serve parser.
pub const PORT_CHILD_GAP: &str = "starting a server from chat is not ported yet; run tensorfold serve MODEL, then tensorfold chat --url http://127.0.0.1:8080";
/// Upstream: `chat_cli.zig:105  pub const bad_key`.
pub const BAD_KEY: &str =
    "TENSORFOLD_API_KEY: expected keys without spaces or control characters, at most 256 bytes each";
/// Upstream: `chat_cli.zig:106  pub const managed_bad_key`.
pub const MANAGED_BAD_KEY: &str = "TENSORFOLD_API_KEY: expected Latin-1 keys without spaces or control characters, at most 256 bytes each";

/// Upstream: `chat_cli.zig:11  error{Refused}`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Refused;

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Refused")
    }
}

impl std::error::Error for Refused {}

/// Everything the command touches, so tests run it with captured writers,
/// fixed input and a stand-in server.
///
/// Upstream: `chat_cli.zig:36  pub const Context`.
pub struct Context<'a> {
    pub environ: &'a Environ,
    pub out: &'a mut dyn Write,
    pub err: &'a mut dyn Write,
    pub input: &'a mut dyn BufRead,
    /// stdin is a terminal: a conversation; otherwise all of stdin is one message.
    pub interactive: bool,
    /// stdout is a terminal: reasoning dimmed, a hint while it is hidden, and control characters dropped.
    pub terminal: bool,
    pub self_exe: Option<&'a str>,
    pub signals: bool,
}

/// Upstream: `chat_cli.zig:90  pub fn command`.
///
/// # Errors
/// The writers' I/O error.
pub fn command(ctx: &mut Context<'_>, argv: &[&str]) -> std::io::Result<u8> {
    let args = match chat_cli_args::parse(argv) {
        Ok(a) => a,
        Err(problem) => {
            writeln!(
                ctx.err,
                "{}\ntensorfold chat: error: {problem}",
                chat_cli_args::USAGE_LINE
            )?;
            ctx.err.flush()?;
            return Ok(2);
        }
    };
    if args.help {
        ctx.out.write_all(chat_cli_args::help().as_bytes())?;
        ctx.out.flush()?;
        return Ok(0);
    }
    if args.url.is_none() {
        return fail(
            ctx,
            if cfg!(windows) {
                WINDOWS_CHILD
            } else {
                PORT_CHILD_GAP
            },
        );
    }
    let key = match env_key(ctx.environ) {
        Ok(k) => k,
        Err(_) => return fail(ctx, BAD_KEY),
    };
    let extra = caller_credentials(ctx.environ, None);
    let refs: Vec<&str> = extra.iter().map(String::as_str).collect();
    let credentials = Credentials::init(&refs);
    if ctx.signals {
        benchmark_stop::install();
    }
    let message = if !ctx.interactive {
        match piped(ctx) {
            Ok(Piped::Text(t)) => Some(t),
            Ok(Piped::Code(c)) => return Ok(c),
            Err(e) => return Err(e),
        }
    } else {
        None
    };
    let url = args.url.clone().unwrap();
    let sent = key.is_some();
    let target = Target {
        base: url,
        model: args.model.clone(),
        key,
        credentials,
        denied: Some(denied(sent)),
    };
    let code = session(ctx, &args, target, message)?;
    if ctx.signals {
        benchmark_stop::restore();
    }
    Ok(code)
}


/// The existing --url behavior: its first nonempty entry, with main's byte
/// and length checks.
///
/// Upstream: `chat_cli.zig:109  pub fn envKey`.
///
/// # Errors
/// [`Refused`] for an overlong key or one with spaces or controls.
pub fn env_key(environ: &Environ) -> Result<Option<String>, Refused> {
    let Some(text) = environ.get("TENSORFOLD_API_KEY") else {
        return Ok(None);
    };
    for raw in text.split(',') {
        let key = raw.trim_matches([' ', '\t', '\r', '\n', '\x0b', '\x0c']);
        if key.is_empty() {
            continue;
        }
        if key.len() > 256 {
            return Err(Refused);
        }
        if key.chars().any(|ch| (ch as u32) < 0x21 || ch == '\u{7f}') {
            return Err(Refused);
        }
        return Ok(Some(key.to_string()));
    }
    Ok(None)
}

/// Managed start validates every entry against the bounded matcher's Latin-1
/// header representation.
///
/// Upstream: `chat_cli.zig:125  pub fn managedKey`.
///
/// # Errors
/// [`Refused`] for any entry the bounded matcher cannot carry.
pub fn managed_key(environ: &Environ) -> Result<Option<String>, Refused> {
    let Some(text) = environ.get("TENSORFOLD_API_KEY") else {
        return Ok(None);
    };
    let mut selected: Option<String> = None;
    for raw in text.split(',') {
        let key = raw.trim_matches([' ', '\t', '\r', '\n', '\x0b', '\x0c']);
        if key.is_empty() {
            continue;
        }
        if !auth::valid_key(key) {
            return Err(Refused);
        }
        if selected.is_none() {
            selected = Some(key.to_string());
        }
    }
    Ok(selected)
}

/// Every configured caller credential, including an optional managed server's
/// private key.
///
/// Upstream: `chat_cli.zig:139  pub fn callerCredentials`.
#[must_use]
pub fn caller_credentials(environ: &Environ, extra: Option<&str>) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    if let Some(key) = extra {
        if !key.is_empty() {
            out.push(key.to_string());
        }
    }
    let Some(raw) = environ.get("TENSORFOLD_API_KEY") else {
        return out;
    };
    for entry in raw.split(',') {
        let key = entry.trim_matches([' ', '\t', '\r', '\n', '\x0b', '\x0c']);
        if !key.is_empty() {
            out.push(key.to_string());
        }
    }
    out
}

/// What a running server's 401 adds: whether TENSORFOLD_API_KEY gave the key it refused.
///
/// Upstream: `chat_cli.zig:153  fn denied`.
#[must_use]
pub fn denied(sent: bool) -> &'static str {
    if sent {
        "the server refused the key in TENSORFOLD_API_KEY"
    } else {
        "set TENSORFOLD_API_KEY to a key the server accepts"
    }
}

struct Target {
    base: String,
    model: Option<String>,
    key: Option<String>,
    credentials: Credentials,
    denied: Option<&'static str>,
}

/// One bounded look at ``/v1/models``: its first model when none was named,
/// and whether thinking can be turned off.
///
/// Upstream: `chat_cli.zig:326  fn discover`.
pub fn discover(
    chat_url: &str,
    model: Option<&str>,
    key: Option<&str>,
    credentials: &Credentials,
    denied_hint: Option<&str>,
    legacy_key: bool,
) -> Found {
    let base = chat_url
        .strip_suffix("/chat/completions")
        .unwrap_or(chat_url);
    let url = format!("{base}/models");
    let refs: Vec<&str> = credentials.forms.iter().map(String::as_str).collect();
    if tensorfold_core::credential::contains(
        url.as_bytes(),
        &refs.iter().map(|s| s.as_bytes()).collect::<Vec<_>>(),
    ) {
        return Found {
            problem: tensorfold_core::credential::WITHHELD.to_string(),
            ..Found::default()
        };
    }
    let got = benchmark_stream::fetch(&Fetch {
        method: "GET",
        url: &url,
        body: None,
        token: key,
        legacy_key,
        limit: 4 << 20,
        timeout_s: 10.0,
        agent: USER_AGENT,
    });
    if got.failed == FetchFailed::Stopped {
        return Found {
            stopped: Some(benchmark_stop::requested().unwrap_or(Sig::Int)),
            ..Found::default()
        };
    }
    let doc = if got.failed == FetchFailed::None && got.status == 200 {
        crate::json_parse::parse(&got.body).ok()
    } else {
        None
    };
    let raw_name = match model.map(str::to_string).or_else(|| first(doc.as_ref())) {
        Some(n) => n,
        None => {
            if got.failed == FetchFailed::None && got.status == 401 {
                if let Some(hint) = denied_hint {
                    return Found {
                        problem: format!(
                            "no model to chat with: {url} answered HTTP 401; {hint}"
                        ),
                        ..Found::default()
                    };
                }
            }
            let why = match got.failed {
                FetchFailed::None => {
                    if got.status != 200 {
                        format!("answered HTTP {}", got.status)
                    } else {
                        "listed no models".into()
                    }
                }
                FetchFailed::Network => "could not connect".into(),
                FetchFailed::Deadline => "gave no answer in 10 s".into(),
                FetchFailed::TooLarge => "answered with more than 4 MiB".into(),
                FetchFailed::Stopped => unreachable!(),
            };
            return Found {
                problem: format!("no model to chat with: {url} {why}; name one after the URL"),
                ..Found::default()
            };
        }
    };
    let Some(name) = credentials.clean(&raw_name, benchmark_sse::LINE_LIMIT) else {
        return Found {
            problem: credentials.check("the server supplied an unsafe model name"),
            ..Found::default()
        };
    };
    Found {
        model: Some(name),
        thinking_switch: doc
            .as_ref()
            .and_then(|d| benchmark_stream::thinking_switch(d, &raw_name)),
        ..Found::default()
    }
}

/// Upstream: `chat_cli.zig:367  const Found`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Found {
    pub model: Option<String>,
    pub thinking_switch: Option<bool>,
    pub problem: String,
    pub stopped: Option<Sig>,
}

/// The first ``data[].id`` of a ``/v1/models`` document.
///
/// Upstream: `chat_cli.zig:374  fn first`.
#[must_use]
pub fn first(doc: Option<&serde_json::Value>) -> Option<String> {
    let data = doc?.get("data")?.as_array()?;
    let first = data.first()?;
    first
        .get("id")
        .and_then(serde_json::Value::as_str)
        .map(str::to_string)
}

enum Piped {
    Text(String),
    Code(u8),
}

fn piped(ctx: &mut Context<'_>) -> std::io::Result<Piped> {
    let mut bytes = Vec::new();
    let mut take = ctx.input.take((MAX_MESSAGE + 1) as u64);
    if take.read_to_end(&mut bytes).is_err() {
        return Ok(Piped::Code(fail(ctx, "could not read stdin")?));
    }
    if bytes.len() > MAX_MESSAGE {
        return Ok(Piped::Code(fail(
            ctx,
            "stdin holds more than 16 MiB; a message must be smaller",
        )?));
    }
    let text = String::from_utf8_lossy(&bytes);
    let text = text.trim_matches([' ', '\t', '\r', '\n']);
    if text.is_empty() {
        return Ok(Piped::Code(fail(ctx, "stdin held no message to send")?));
    }
    Ok(Piped::Text(text.to_string()))
}

struct Session<'a, 'b> {
    ctx: &'a mut Context<'b>,
    url: String,
    target: Target,
    settings: Settings,
    show: Show,
    history: History,
}

impl Session<'_, '_> {
    fn ask(&mut self, message: &str) -> Ended {
        let Some(request) =
            chat_cli_turn::checked_body(&self.settings, &self.history, message, &self.target.credentials)
        else {
            return Ended::Failed(chat_cli_turn::Failure {
                reason: "the serialized request contains configured credentials".into(),
                connect: false,
                status: 0,
            });
        };
        chat_cli_turn::run(
            &self.url,
            self.target.key.as_deref(),
            &self.target.credentials,
            &request,
            self.ctx.out,
            self.show,
            true,
        )
    }

    fn notes(&mut self, f: &chat_cli_turn::Finished) -> std::io::Result<()> {
        if f.cut {
            writeln!(self.ctx.err, "{CUT_NOTE}")?;
        }
        if f.content.is_empty() && f.reasoned && !self.show.thinking {
            writeln!(self.ctx.err, "{THOUGHT_NOTE}")?;
        }
        Ok(())
    }

    fn failed(&mut self, f: &chat_cli_turn::Failure) -> std::io::Result<Option<u8>> {
        let hint = if f.status == 401 {
            self.target.denied
        } else {
            None
        };
        let reason = if let Some(h) = hint {
            format!("{}; {h}", f.reason)
        } else {
            f.reason.clone()
        };
        let _ = fail(self.ctx, &self.target.credentials.check(&reason))?;
        Ok(if self.ctx.interactive { None } else { Some(1) })
    }

    fn talk(&mut self, text: &str) -> std::io::Result<Option<u8>> {
        match self.ask(text) {
            Ended::Finished(f) => {
                if !f.content.is_empty() {
                    self.history.keep(text, &f.content);
                }
                self.notes(&f)?;
                Ok(None)
            }
            Ended::Stopped(content) => {
                let sig = benchmark_stop::requested().unwrap_or(Sig::Int);
                if sig != Sig::Int {
                    return Ok(Some(benchmark_stop::exit_code(sig)));
                }
                benchmark_stop::reset();
                if !content.is_empty() {
                    self.history.keep(text, &content);
                }
                Ok(None)
            }
            Ended::Failed(f) => self.failed(&f),
        }
    }
}

/// Finds the model and its thinking switch, then holds one exchange (a piped
/// message) or a conversation.
///
/// Upstream: `chat_cli.zig:264  fn session`.
fn session(
    ctx: &mut Context<'_>,
    args: &chat_cli_args::Args,
    target: Target,
    message: Option<String>,
) -> std::io::Result<u8> {
    let mut problem = String::new();
    let Some(url) = benchmark_stream::endpoint(&target.base, true, &mut problem) else {
        return fail(ctx, &target.credentials.check(&problem));
    };
    let found = discover(
        &url,
        target.model.as_deref(),
        target.key.as_deref(),
        &target.credentials,
        target.denied,
        true,
    );
    if let Some(sig) = found.stopped {
        return Ok(benchmark_stop::exit_code(sig));
    }
    let Some(model) = found.model else {
        return fail(ctx, &target.credentials.check(&found.problem));
    };
    if args.no_thinking && found.thinking_switch == Some(false) {
        return fail(
            ctx,
            &target.credentials.check(
                "--no-thinking: this model's chat template cannot turn thinking off (its /v1/models thinking_switch is false)",
            ),
        );
    }
    let settings = Settings {
        model,
        temperature: args.temperature,
        max_tokens: args.max_tokens,
        no_thinking: args.no_thinking,
    };
    let show = Show {
        thinking: args.show_thinking,
        terminal: ctx.terminal,
    };
    let mut s = Session {
        ctx,
        url,
        target,
        settings,
        show,
        history: History::new(),
    };
    if let Some(text) = &args.system {
        s.history.set_system(text);
    }
    if let Some(text) = message {
        return match s.ask(&text) {
            Ended::Finished(f) => {
                s.notes(&f)?;
                Ok(0)
            }
            Ended::Stopped(_) => Ok(benchmark_stop::exit_code(
                benchmark_stop::requested().unwrap_or(Sig::Int),
            )),
            Ended::Failed(f) => Ok(s.failed(&f)?.unwrap_or(1)),
        };
    }
    converse(&mut s)
}

fn converse(s: &mut Session<'_, '_>) -> std::io::Result<u8> {
    write!(s.ctx.out, "{}", BANNER.replace("{s}", &s.settings.model))?;
    loop {
        s.ctx.out.write_all(b"> ")?;
        s.ctx.out.flush()?;
        let mut raw = String::new();
        match s.ctx.input.read_line(&mut raw) {
            Ok(0) => {
                s.ctx.out.write_all(b"\n")?;
                s.ctx.out.flush()?;
                return Ok(0);
            }
            Ok(_) => {}
            Err(_) => return fail(s.ctx, "could not read the terminal"),
        }
        if raw.len() > MAX_LINE {
            writeln!(
                s.ctx.err,
                "That line is over 1 MiB and was not sent; pipe long text through stdin instead."
            )?;
            continue;
        }
        match chat_cli_history::command(&raw) {
            chat_cli_history::Command::Empty => {}
            chat_cli_history::Command::Bye => return Ok(0),
            chat_cli_history::Command::Help => {
                s.ctx.out.write_all(chat_cli_history::HELP_TEXT.as_bytes())?;
            }
            chat_cli_history::Command::Clear => {
                s.history.clear();
                s.ctx.out.write_all(b"Conversation cleared.\n")?;
            }
            chat_cli_history::Command::System(prompt) => {
                s.history.set_system(&prompt);
                s.ctx.out.write_all(
                    if prompt.is_empty() {
                        b"System prompt removed.\n".as_slice()
                    } else {
                        b"System prompt set.\n".as_slice()
                    },
                )?;
            }
            chat_cli_history::Command::Unknown(word) => {
                writeln!(
                    s.ctx.out,
                    "Unknown command {word}; /help lists the commands."
                )?;
            }
            chat_cli_history::Command::Say(said) => {
                if let Some(code) = s.talk(&said)? {
                    return Ok(code);
                }
            }
        }
    }
}

fn fail(ctx: &mut Context<'_>, message: &str) -> std::io::Result<u8> {
    writeln!(ctx.err, "tensorfold chat: {message}")?;
    ctx.err.flush()?;
    Ok(1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn env(pairs: &[(&str, &str)]) -> Environ {
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect()
    }

    /// Upstream: `chat_cli_key_test.zig:5  test "chat CLI: existing keys retain main's non-Latin-1 acceptance and bounded containment"`.
    #[test]
    fn chat_cli_existing_keys_retain_mains_non_latin1_acceptance_and_bounded_containment() {
        let key = "fixture-\u{20ac}";
        let e = env(&[("TENSORFOLD_API_KEY", key)]);
        assert_eq!(env_key(&e).unwrap().as_deref(), Some(key));
        let raw = benchmark_stream::raw_header(key).unwrap();
        assert_eq!(
            raw,
            {
                let mut v = b"Bearer ".to_vec();
                v.extend_from_slice(key.as_bytes());
                v
            }
        );
        let credentials = Credentials::init(&[key]);
        let safe = credentials.safe("server reflected fixture-\u{20ac}").unwrap();
        assert!(!safe.contains(key));
        let long = "k".repeat(257);
        let e = env(&[("TENSORFOLD_API_KEY", &long)]);
        assert_eq!(env_key(&e), Err(Refused));
    }

    /// Upstream: `chat_cli_key_test.zig:23  test "chat CLI: serve registration keeps main's long, non-Latin-1 and legacy-control acceptance"`.
    #[test]
    fn chat_cli_serve_registration_keeps_mains_long_non_latin1_and_legacy_control_acceptance() {
        let long = "k".repeat(300);
        let keys = vec![
            long,
            "fixture-\u{20ac}".to_string(),
            "fixture-\u{007f}".to_string(),
            "fixture-\u{009b}".to_string(),
        ];
        let auth = auth::Auth::init(&keys, "", None, false).expect("accepted keys");
        assert_eq!(
            auth.static_labels(),
            vec![
                "cli-1".to_string(),
                "cli-2".to_string(),
                "cli-3".to_string(),
                "cli-4".to_string()
            ]
        );
    }

    /// Port-added: managed keys are Latin-1, bounded and select the first entry.
    #[test]
    fn managed_keys_are_latin1_bounded_and_select_the_first_entry() {
        let ok = env(&[("TENSORFOLD_API_KEY", " ,fixture-caf\u{e9}, second ")]);
        assert_eq!(managed_key(&ok).unwrap().as_deref(), Some("fixture-caf\u{e9}"));
        for bad in ["fixture-\u{20ac}", "two words", "fixture-\u{009b}"] {
            let e = env(&[("TENSORFOLD_API_KEY", bad)]);
            assert_eq!(managed_key(&e), Err(Refused), "{bad}");
        }
        assert_eq!(env_key(&env(&[("TENSORFOLD_API_KEY", "two words")])), Err(Refused));
        assert_eq!(
            env_key(&env(&[("TENSORFOLD_API_KEY", "fixture-\u{20ac}")])).unwrap().as_deref(),
            Some("fixture-\u{20ac}")
        );
        assert_eq!(
            caller_credentials(&env(&[("TENSORFOLD_API_KEY", "a, b ,,")]), Some("extra")),
            vec!["extra".to_string(), "a".to_string(), "b".to_string()]
        );
        assert_eq!(
            denied(true),
            "the server refused the key in TENSORFOLD_API_KEY"
        );
        assert_eq!(denied(false), "set TENSORFOLD_API_KEY to a key the server accepts");
    }

    fn models_doc() -> String {
        "{\"object\": \"list\", \"data\": [{\"id\": \"example-model\", \"capabilities\": {\"thinking_switch\": true}}, {\"id\": \"other-model\"}]}".to_string()
    }

    fn event_delta(delta: &str) -> String {
        crate::benchmark_fake::event(&format!(
            "{{\"choices\": [{{\"index\": 0, \"delta\": {delta}, \"finish_reason\": null}}]}}"
        ))
    }

    /// Upstream: `chat_cli_test.zig:120  test "chat CLI: a piped message to --url asks for the server's first model and prints only its answer"`.
    #[test]
    fn chat_cli_a_piped_message_to_url_asks_for_the_servers_first_model_and_prints_only_its_answer() {
        use crate::benchmark_fake::{self, Fake, Route, Write};
        let head = benchmark_fake::head_of("200 OK", "text/event-stream");
        let mut stream = head;
        for part in [
            event_delta("{\"role\": \"assistant\", \"reasoning_content\": \"The user greets me.\"}"),
            event_delta("{\"content\": \"Hello \"}"),
            event_delta("{\"content\": \"there!\"}"),
            benchmark_fake::event(
                "{\"choices\": [{\"index\": 0, \"delta\": {}, \"finish_reason\": \"stop\"}]}",
            ),
            benchmark_fake::event("[DONE]"),
        ] {
            stream.extend_from_slice(part.as_bytes());
        }
        let doc = models_doc();
        let routes = vec![
            Route::new(
                "GET",
                "/v1/models",
                vec![benchmark_fake::json_reply("200 OK", &doc)],
            ),
            Route::new(
                "POST",
                "/v1/chat/completions",
                vec![vec![Write::new(stream)]],
            ),
        ];
        let fake = Fake::start(routes);
        let e = env(&[]);
        let mut input = Cursor::new(b"  Say hello.\n".to_vec());
        let mut out = Vec::new();
        let mut err = Vec::new();
        let url = fake.url("/v1");
        let code = {
            let mut ctx = Context {
                environ: &e,
                out: &mut out,
                err: &mut err,
                input: &mut input,
                interactive: false,
                terminal: false,
                self_exe: None,
                signals: false,
            };
            command(&mut ctx, &["--url", &url]).unwrap()
        };
        assert_eq!(code, 0);
        assert_eq!(String::from_utf8(out).unwrap(), "Hello there!\n");
        assert_eq!(String::from_utf8(err).unwrap(), "");
        assert_eq!(fake.count(), 2);
        assert_eq!(fake.request(0).path, "/v1/models");
        assert_eq!(
            String::from_utf8_lossy(&fake.request(1).body),
            "{\"model\": \"example-model\", \"messages\": [{\"role\": \"user\", \"content\": \"Say hello.\"}], \"stream\": true}"
        );
        assert_eq!(
            fake.header(1, "user-agent").as_deref(),
            Some(b"TensorFold-chat/1".as_slice())
        );
        assert!(fake.header(0, "authorization").is_none());
        assert_eq!(
            fake.header(1, "accept").as_deref(),
            Some(b"text/event-stream".as_slice())
        );
        fake.stop();
    }
}
