//! One-command coding-agent setup generator (`tensorfold setup <agent>`).
//!
//! Port of `zig/src/cli/setup_agents.zig` (304 lines). The `Io.Writer`
//! becomes a `String`, so the renderers are infallible.

/// A coding agent this setup knows.
///
/// Upstream: `setup_agents.zig:5  pub const Agent`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Agent {
    ClaudeCode,
    Cursor,
    Codex,
    Opencode,
    Aider,
    Cline,
}

impl Agent {
    /// The agent a name means (case-insensitive).
    ///
    /// Upstream: `setup_agents.zig:12  pub fn parse`.
    pub fn parse(name: &str) -> Option<Agent> {
        if name.eq_ignore_ascii_case("claude-code") || name.eq_ignore_ascii_case("claude") {
            return Some(Agent::ClaudeCode);
        }
        if name.eq_ignore_ascii_case("cursor") {
            return Some(Agent::Cursor);
        }
        if name.eq_ignore_ascii_case("codex") {
            return Some(Agent::Codex);
        }
        if name.eq_ignore_ascii_case("opencode") {
            return Some(Agent::Opencode);
        }
        if name.eq_ignore_ascii_case("aider") {
            return Some(Agent::Aider);
        }
        if name.eq_ignore_ascii_case("cline") {
            return Some(Agent::Cline);
        }
        None
    }

    /// The agent's canonical name.
    ///
    /// Upstream: `setup_agents.zig:22  pub fn canonical`.
    pub fn canonical(self) -> &'static str {
        match self {
            Agent::ClaudeCode => "claude-code",
            Agent::Cursor => "cursor",
            Agent::Codex => "codex",
            Agent::Opencode => "opencode",
            Agent::Aider => "aider",
            Agent::Cline => "cline",
        }
    }
}

/// The setup request.
///
/// Upstream: `setup_agents.zig:34  pub const Options`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Options<'a> {
    pub agent: Agent,
    pub url: &'a str,
    pub model: &'a str,
    pub json: bool,
}

/// The command's usage text.
///
/// Upstream: `setup_agents.zig:41  pub const usage`.
pub const USAGE: &str = "usage: tensorfold setup <claude-code|cursor|codex|opencode|aider|cline>\n                        [--url URL] [--model MODEL] [--json]\n";

/// Whether a string holds a control character.
///
/// Upstream: `setup_agents.zig:47  fn hasControlChar`.
fn has_control_char(s: &str) -> bool {
    s.bytes().any(|ch| ch < 0x20 || ch == 0x7f)
}

/// Whether a string is an http(s) URL with a host.
///
/// Upstream: `setup_agents.zig:52  fn isValidHttpUrl`.
fn is_valid_http_url(s: &str) -> bool {
    let rest = if let Some(rest) = s.strip_prefix("http://") {
        rest
    } else if let Some(rest) = s.strip_prefix("https://") {
        rest
    } else {
        return false;
    };
    if rest.is_empty() || rest.starts_with('/') {
        return false;
    }
    !s.bytes().any(|ch| ch <= 0x20 || ch == 0x7f)
}

/// The options the arguments name, or None for a bad flag or value.
///
/// Upstream: `setup_agents.zig:64  pub fn parseArgs`.
pub fn parse_args<'a>(args: &'a [&'a str]) -> Option<Options<'a>> {
    let agent = Agent::parse(args.first()?)?;
    let mut out = Options {
        agent,
        url: "http://127.0.0.1:8080",
        model: "default",
        json: false,
    };
    let mut i = 1;
    while i < args.len() {
        let flag = args[i];
        if flag == "--json" {
            out.json = true;
        } else if flag == "--url" {
            i += 1;
            if i >= args.len() || args[i].is_empty() || has_control_char(args[i]) {
                return None;
            }
            out.url = args[i].trim_end_matches('/');
            if !is_valid_http_url(out.url) {
                return None;
            }
        } else if flag == "--model" {
            i += 1;
            if i >= args.len() || args[i].is_empty() || has_control_char(args[i]) {
                return None;
            }
            out.model = args[i];
        } else {
            return None;
        }
        i += 1;
    }
    Some(out)
}

/// Writes `s` as a POSIX single-quoted literal so quotes and `$()` never
/// expand in a shell.
///
/// Upstream: `setup_agents.zig:88  fn writeShellSingleQuoted`.
fn write_shell_single_quoted(out: &mut String, s: &str) {
    out.push('\'');
    for ch in s.chars() {
        if ch == '\'' {
            out.push_str("'\\''");
        } else {
            out.push(ch);
        }
    }
    out.push('\'');
}

/// Writes `s` as a valid JSON string literal including surrounding quotes.
///
/// Upstream: `setup_agents.zig:101  fn writeJsonString`.
fn write_json_string(out: &mut String, s: &str) {
    out.push('"');
    write_json_inner(out, s);
    out.push('"');
}

/// Writes `s` as a valid TOML basic string literal including surrounding
/// quotes.
///
/// Upstream: `setup_agents.zig:108  fn writeTomlString`.
fn write_toml_string(out: &mut String, s: &str) {
    write_json_string(out, s);
}

/// Renders client setup instructions or config snippets with properly
/// escaped URL and model values.
///
/// Upstream: `setup_agents.zig:113  pub fn render`.
pub fn render(opts: &Options<'_>, out: &mut String) {
    if opts.json {
        return render_json(opts, out);
    }
    match opts.agent {
        Agent::ClaudeCode => {
            out.push_str("# TensorFold setup for Claude Code (Anthropic Messages API)\n");
            out.push_str("export ANTHROPIC_BASE_URL=");
            write_shell_single_quoted(out, opts.url);
            out.push_str("\nexport ANTHROPIC_AUTH_TOKEN=\"${TENSORFOLD_API_KEY}\"\n");
            out.push_str("export ANTHROPIC_MODEL=");
            write_shell_single_quoted(out, opts.model);
            out.push_str("\nexport CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1\n");
        }
        Agent::Cursor => {
            out.push_str("# TensorFold setup for Cursor (Settings -> Models -> API Keys)\n");
            out.push_str(
                "# Cursor stores custom OpenAI endpoints in the Settings UI, not settings.json.\n",
            );
            out.push_str("# 1. Enable \"Override OpenAI Base URL\" and set it to:\n");
            out.push_str(&format!("Base URL: {}/v1\n", opts.url));
            out.push_str(
                "# 2. Paste your TENSORFOLD_API_KEY into \"OpenAI API Key\" and enable it.\n",
            );
            out.push_str(
                "# 3. Click \"+ Add Custom Model\" (avoid names starting with \"claude-\"):\n",
            );
            out.push_str(&format!("Model ID: {}\n", opts.model));
        }
        Agent::Codex => {
            out.push_str("# TensorFold setup for Codex (~/.codex/config.toml)\n");
            out.push_str("model = ");
            write_toml_string(out, opts.model);
            out.push_str("\nmodel_provider = \"tensorfold\"\n\n[model_providers.tensorfold]\n");
            out.push_str("name = \"TensorFold\"\nbase_url = ");
            out.push('"');
            write_json_inner(out, opts.url);
            out.push_str("/v1\"\nenv_key = \"TENSORFOLD_API_KEY\"\nwire_api = \"responses\"\n");
        }
        Agent::Opencode => {
            out.push_str("{\n  \"provider\": {\n    \"tensorfold\": {\n");
            out.push_str("      \"npm\": \"@ai-sdk/openai-compatible\",\n");
            out.push_str("      \"options\": { \"baseURL\": \"");
            write_json_inner(out, opts.url);
            out.push_str("/v1\" },\n      \"models\": { ");
            write_json_string(out, opts.model);
            out.push_str(": { \"name\": ");
            write_json_string(out, opts.model);
            out.push_str(" } }\n    }\n  }\n}\n");
        }
        Agent::Aider => {
            out.push_str("# TensorFold setup for Aider\n");
            out.push_str("export OPENAI_API_BASE=");
            write_shell_single_quoted_concat(out, opts.url, "/v1");
            out.push_str("\nexport OPENAI_API_KEY=\"${TENSORFOLD_API_KEY}\"\n");
            out.push_str("aider --model ");
            write_shell_single_quoted_concat(out, "openai/", opts.model);
            out.push_str(" --no-auto-commits\n");
        }
        Agent::Cline => {
            out.push_str("# TensorFold setup for Cline (VS Code extension UI or Cline CLI)\n");
            out.push_str("# VS Code: Cline -> Settings -> API Provider: OpenAI Compatible\n");
            out.push_str(&format!("#   Base URL: {}/v1\n", opts.url));
            out.push_str("#   API Key:  $TENSORFOLD_API_KEY\n");
            out.push_str(&format!("#   Model ID: {}\n", opts.model));
            out.push_str("# Or via Cline CLI:\n");
            out.push_str("cline auth -p openai -b ");
            write_shell_single_quoted_concat(out, opts.url, "/v1");
            out.push_str(" -k \"${TENSORFOLD_API_KEY}\" -m ");
            write_shell_single_quoted(out, opts.model);
            out.push('\n');
        }
    }
}

/// Escapes `s` for inside a JSON string.
///
/// Upstream: `setup_agents.zig:180  fn writeJsonInner`.
fn write_json_inner(out: &mut String, s: &str) {
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            _ => {
                let cp = ch as u32;
                if cp < 0x20 {
                    out.push_str(&format!("\\u00{cp:02x}"));
                } else {
                    out.push(ch);
                }
            }
        }
    }
}

/// Writes `a` and `b` as one POSIX single-quoted literal.
///
/// Upstream: `setup_agents.zig:197  fn writeShellSingleQuotedConcat`.
fn write_shell_single_quoted_concat(out: &mut String, a: &str, b: &str) {
    out.push('\'');
    for part in [a, b] {
        for ch in part.chars() {
            if ch == '\'' {
                out.push_str("'\\''");
            } else {
                out.push(ch);
            }
        }
    }
    out.push('\'');
}

/// The machine-readable setup record.
///
/// Upstream: `setup_agents.zig:211  fn renderJson`.
fn render_json(opts: &Options<'_>, out: &mut String) {
    let wire = if opts.agent == Agent::ClaudeCode {
        "anthropic_messages"
    } else if opts.agent == Agent::Codex {
        "openai_responses"
    } else {
        "openai_chat"
    };
    out.push_str("{\"agent\":");
    write_json_string(out, opts.agent.canonical());
    out.push_str(",\"base_url\":");
    write_json_string(out, opts.url);
    out.push_str(",\"api_wire\":");
    write_json_string(out, wire);
    out.push_str(",\"model\":");
    write_json_string(out, opts.model);
    out.push_str("}\n");
}

/// The command: its exit code (0 printed, 2 usage error).
///
/// Upstream: `setup_agents.zig:224  pub fn run`.
pub fn run(args: &[&str], out: &mut String, err: &mut String) -> u8 {
    if args.is_empty() || args[0] == "--help" || args[0] == "-h" {
        out.push_str(USAGE);
        return 0;
    }
    let Some(opts) = parse_args(args) else {
        err.push_str(USAGE);
        return 2;
    };
    render(&opts, out);
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value as Json;

    /// Upstream: `setup_agents.zig:237  test "setup_agents emits authentic
    /// presets and refuses removed flags or control characters"`.
    #[test]
    fn emits_authentic_presets_and_refuses_removed_flags_or_control_characters() {
        let cases = [
            ("claude-code", "ANTHROPIC_BASE_URL='http://127.0.0.1:8080'"),
            ("cursor", "Override OpenAI Base URL"),
            ("codex", "wire_api = \"responses\""),
            ("opencode", "@ai-sdk/openai-compatible"),
            ("aider", "OPENAI_API_BASE='http://127.0.0.1:8080/v1'"),
            (
                "cline",
                "cline auth -p openai -b 'http://127.0.0.1:8080/v1'",
            ),
        ];
        for (name, needle) in cases {
            let mut buf = String::new();
            let mut err_buf = String::new();
            let code = run(
                &[
                    name,
                    "--url",
                    "http://127.0.0.1:8080/",
                    "--model",
                    "qwen3-coder",
                ],
                &mut buf,
                &mut err_buf,
            );
            assert_eq!(code, 0);
            assert!(buf.contains(needle), "{name}: {buf}");
            assert!(!buf.contains("TENSORFOLD_CARTRIDGE"));
        }

        assert!(parse_args(&["claude-code", "--cartridge", "repo.tfcart"]).is_none());
        assert!(parse_args(&["claude-code", "--model", "bad\nline"]).is_none());
        assert!(parse_args(&["codex", "--url", "http://127.0.0.1:8080\r\n"]).is_none());
        assert!(parse_args(&["codex", "--url", "javascript:alert(1)"]).is_none());
        assert!(parse_args(&["codex", "--url", "http://127.0.0.1:8080 with space"]).is_none());
        assert!(parse_args(&["codex", "--url", "http://"]).is_none());
        // The usage path writes nothing to stdout and the usage to stderr.
        let mut out = String::new();
        let mut err = String::new();
        assert_eq!(run(&["nope"], &mut out, &mut err), 2);
        assert!(out.is_empty());
        assert_eq!(err, USAGE);
        assert_eq!(run(&["--help"], &mut out, &mut err), 0);
        assert_eq!(out, USAGE);
    }

    /// Upstream: `setup_agents.zig:265  test "setup_agents safely escapes
    /// quotes, backslashes, and shell metacharacters in model and url"`.
    #[test]
    fn safely_escapes_quotes_backslashes_and_shell_metacharacters() {
        let weird_model = "evil\"model'$(id)\\x";
        let weird_url = "http://127.0.0.1:8080/p\"a'b";

        let mut jbuf = String::new();
        let mut jerr = String::new();
        let jcode = run(
            &["opencode", "--url", weird_url, "--model", weird_model],
            &mut jbuf,
            &mut jerr,
        );
        assert_eq!(jcode, 0);
        let parsed_oc: Json = serde_json::from_str(&jbuf).expect("opencode JSON");
        let tf_obj = parsed_oc["provider"]["tensorfold"]
            .as_object()
            .expect("tensorfold");
        assert_eq!(
            tf_obj["options"]["baseURL"].as_str(),
            Some(format!("{weird_url}/v1").as_str())
        );
        let model_obj = tf_obj["models"][weird_model]
            .as_object()
            .expect("the model");
        assert_eq!(model_obj["name"].as_str(), Some(weird_model));

        let mut json_flag = String::new();
        let jfcode = run(
            &[
                "claude-code",
                "--url",
                weird_url,
                "--model",
                weird_model,
                "--json",
            ],
            &mut json_flag,
            &mut jerr,
        );
        assert_eq!(jfcode, 0);
        let parsed_jf: Json = serde_json::from_str(&json_flag).expect("setup JSON");
        assert_eq!(parsed_jf["model"].as_str(), Some(weird_model));
        assert_eq!(parsed_jf["base_url"].as_str(), Some(weird_url));

        let mut shbuf = String::new();
        let scode = run(
            &["claude-code", "--url", weird_url, "--model", weird_model],
            &mut shbuf,
            &mut jerr,
        );
        assert_eq!(scode, 0);
        assert!(
            shbuf.contains("ANTHROPIC_MODEL='evil\"model'\\''$(id)\\x'"),
            "{shbuf}"
        );

        let mut tomlbuf = String::new();
        let tcode = run(
            &["codex", "--url", weird_url, "--model", weird_model],
            &mut tomlbuf,
            &mut jerr,
        );
        assert_eq!(tcode, 0);
        assert!(
            tomlbuf.contains("model = \"evil\\\"model'$(id)\\\\x\""),
            "{tomlbuf}"
        );
    }
}
