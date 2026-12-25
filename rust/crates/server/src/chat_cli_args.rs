//! ``tensorfold chat`` flags in one pass, the serve flags after ``--``, the
//! usage line and the help.
//!
//! Port of `zig/src/server/chat_cli_args.zig` (190 lines).

use crate::benchmark_stream::split_url;

/// Upstream: `chat_cli_args.zig:6  pub const Args`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Args {
    pub help: bool,
    /// The checkpoint to serve, or the model to ask a ``--url`` server for.
    pub model: Option<String>,
    pub url: Option<String>,
    pub system: Option<String>,
    pub temperature: Option<f64>,
    pub max_tokens: Option<i64>,
    pub show_thinking: bool,
    pub no_thinking: bool,
    pub startup_timeout: Option<f64>,
    /// What follows ``--``: flags for the started ``tensorfold serve``.
    pub serve: Vec<String>,
}

/// Upstream: `chat_cli_args.zig:21  pub const usage_line`.
pub const USAGE_LINE: &str = "usage: tensorfold chat [-h] [--url URL] [--system TEXT] [--temperature T] [--max-tokens N] [--show-thinking | --no-thinking] [--startup-timeout SECONDS] [MODEL] [-- SERVE_FLAGS...]";

/// Upstream: `chat_cli_args.zig:24  const Flag`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Flag {
    pub name: &'static str,
    pub value: bool,
    pub help: &'static str,
}

/// Upstream: `chat_cli_args.zig:26  pub const flags`.
pub const FLAGS: [Flag; 8] = [
    Flag {
        name: "--url",
        value: true,
        help: "chat with a server already running at this http(s) address instead of starting one",
    },
    Flag {
        name: "--system",
        value: true,
        help: "the system prompt (/system changes it in the chat)",
    },
    Flag {
        name: "--temperature",
        value: true,
        help: "sampling temperature, 0 for greedy (default: the server's)",
    },
    Flag {
        name: "--max-tokens",
        value: true,
        help: "the longest reply in tokens (default: the server's)",
    },
    Flag {
        name: "--show-thinking",
        value: false,
        help: "show the model's reasoning, dimmed, before its answer",
    },
    Flag {
        name: "--no-thinking",
        value: false,
        help: "ask the server to skip thinking (chat_template_kwargs.enable_thinking false)",
    },
    Flag {
        name: "--startup-timeout",
        value: true,
        help: "seconds the started server gets to load (default: 600, plus 6 per GB of weights past 20 GB, at most 3600)",
    },
    Flag {
        name: "--help",
        value: false,
        help: "show this help message and exit",
    },
];

fn find(name: &str) -> Option<Flag> {
    FLAGS.iter().copied().find(|f| f.name == name)
}

/// The arguments after ``chat``; Err names the usage problem.
///
/// Upstream: `chat_cli_args.zig:48  pub fn parse`.
pub fn parse(argv: &[&str]) -> Result<Args, String> {
    let mut out = Args::default();
    let mut i = 0usize;
    while i < argv.len() {
        let token = argv[i];
        if token == "--" {
            out.serve = argv[i + 1..].iter().map(|s| (*s).to_string()).collect();
            break;
        }
        if token == "-h" {
            return Ok(Args {
                help: true,
                ..Args::default()
            });
        }
        if !token.starts_with("--") {
            if out.model.is_some() {
                return Err(format!("unrecognized arguments: {token}"));
            }
            out.model = Some(token.to_string());
            i += 1;
            continue;
        }
        let eq = token.find('=');
        let name = &token[..eq.unwrap_or(token.len())];
        let Some(flag) = find(name) else {
            return Err(format!("unrecognized arguments: {token}"));
        };
        let mut value = "";
        if flag.value {
            if let Some(e) = eq {
                value = &token[e + 1..];
            } else {
                i += 1;
                if i >= argv.len() || argv[i].starts_with("--") {
                    return Err(format!("argument {name}: expected one argument"));
                }
                value = argv[i];
            }
        } else if let Some(e) = eq {
            return Err(format!(
                "argument {name}: ignored explicit argument '{}'",
                &token[e + 1..]
            ));
        }
        match name {
            "--help" => {
                return Ok(Args {
                    help: true,
                    ..Args::default()
                })
            }
            "--url" => out.url = Some(value.to_string()),
            "--system" => out.system = Some(value.to_string()),
            "--show-thinking" => out.show_thinking = true,
            "--no-thinking" => out.no_thinking = true,
            "--temperature" => {
                let parsed = crate::tool_params::py_float(value);
                let Some(t) = parsed.filter(|t| t.is_finite() && *t >= 0.0) else {
                    return Err(format!(
                        "argument --temperature: expected a number, 0 (greedy) or more: '{value}'"
                    ));
                };
                out.temperature = Some(t);
            }
            "--max-tokens" => {
                let n = value.parse::<i64>().unwrap_or(0);
                if n < 1 {
                    return Err(format!(
                        "argument --max-tokens: expected a positive token count: '{value}'"
                    ));
                }
                out.max_tokens = Some(n);
            }
            "--startup-timeout" => {
                let parsed = crate::tool_params::py_float(value);
                let Some(s) = parsed.filter(|s| s.is_finite() && *s > 0.0 && *s <= 3600.0)
                else {
                    return Err(format!(
                        "argument --startup-timeout: expected seconds above 0 and at most 3600: '{value}'"
                    ));
                };
                out.startup_timeout = Some(s);
            }
            _ => {}
        }
        i += 1;
    }
    checks(&out)?;
    Ok(out)
}

/// The combinations a chat refuses, the first that fails named.
///
/// Upstream: `chat_cli_args.zig:104  fn checks`.
fn checks(out: &Args) -> Result<(), String> {
    if out.show_thinking && out.no_thinking {
        return Err(
            "argument --show-thinking: not allowed with argument --no-thinking".into(),
        );
    }
    let Some(url) = &out.url else {
        if out.model.is_none() {
            return Err(
                "the following arguments are required: MODEL (a model to serve), or --url URL"
                    .into(),
            );
        }
        return Ok(());
    };
    if split_url(url).is_none() {
        return Err(format!(
            "argument --url: expected an http or https URL without credentials, query or fragment: '{url}'"
        ));
    }
    if !out.serve.is_empty() {
        return Err(
            "flags after -- go to the server tensorfold chat starts; --url names one already running"
                .into(),
        );
    }
    if out.startup_timeout.is_some() {
        return Err(
            "argument --startup-timeout: applies only to the server tensorfold chat starts, not to --url"
                .into(),
        );
    }
    Ok(())
}

/// ``-h``: the usage line, what the command does and one line per flag.
///
/// Upstream: `chat_cli_args.zig:116  pub fn help`.
pub fn help() -> String {
    let mut out = format!(
        "{USAGE_LINE}\n\nChat with a model in the terminal. tensorfold chat MODEL starts tensorfold serve MODEL on a free loopback port,\nwaits until it is ready, and stops it when the chat ends; --url chats with a server that is already running.\nWhen stdin is not a terminal, all of stdin is one message and only the reply is written to stdout.\n\npositional arguments:\n  MODEL               a cached repo ID or checkpoint directory to serve, or with --url the model to ask for\n                      (default with --url: the first in its /v1/models)\n  SERVE_FLAGS         after --, flags for the started tensorfold serve, such as --parallel 1\n\noptions:\n\n"
    );
    for f in FLAGS {
        out.push_str(&format!("  {:<19} {}\n", f.name, f.help));
    }
    out.push_str("\nIn the chat, /help lists the commands: /bye (or Ctrl-D) ends it, /clear, /system TEXT. Ctrl-C stops a reply.\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `chat_cli_args.zig:135  test "chat CLI: flags, the serve
    /// flags after --, and the model or --url a chat needs"`.
    #[test]
    fn chat_cli_flags_the_serve_flags_after_and_the_model_or_url_a_chat_needs() {
        let mut problem = String::new();
        let full = parse(&[
            "example-org/model",
            "--system",
            "Be brief.",
            "--temperature=0.5",
            "--max-tokens",
            "64",
            "--show-thinking",
            "--",
            "--parallel",
            "1",
            "--url",
        ])
        .map_err(|e| problem = e)
        .unwrap();
        assert_eq!(full.model.as_deref(), Some("example-org/model"));
        assert_eq!(full.system.as_deref(), Some("Be brief."));
        assert!(
            full.temperature == Some(0.5)
                && full.max_tokens == Some(64)
                && full.show_thinking
                && !full.no_thinking
        );
        assert_eq!(full.serve.len(), 3);
        assert_eq!(full.serve[2], "--url");
        let attached = parse(&["--url", "http://127.0.0.1:8080/v1", "--no-thinking"]).unwrap();
        assert!(attached.model.is_none() && attached.no_thinking && attached.serve.is_empty());
        assert!(parse(&["m", "-h"]).unwrap().help);
        assert!(parse(&["--help"]).unwrap().help);
        assert_eq!(
            parse(&["m", "--startup-timeout", "30"]).unwrap().startup_timeout,
            Some(30.0)
        );
    }

    /// Upstream: `chat_cli_args.zig:153  test "chat CLI: every refused
    /// argument is a usage error that names it"`.
    #[test]
    fn chat_cli_every_refused_argument_is_a_usage_error_that_names_it() {
        let cases: Vec<(Vec<&str>, &str)> = vec![
            (vec![], "the following arguments are required: MODEL (a model to serve), or --url URL"),
            (vec!["a", "b"], "unrecognized arguments: b"),
            (vec!["m", "--bogus"], "unrecognized arguments: --bogus"),
            (vec!["m", "--system"], "argument --system: expected one argument"),
            (vec!["m", "--system", "--no-thinking"], "argument --system: expected one argument"),
            (vec!["m", "--no-thinking=1"], "argument --no-thinking: ignored explicit argument '1'"),
            (vec!["m", "--temperature", "-1"], "argument --temperature: expected a number, 0 (greedy) or more: '-1'"),
            (vec!["m", "--temperature", "inf"], "argument --temperature: expected a number, 0 (greedy) or more: 'inf'"),
            (vec!["m", "--temperature", "warm"], "argument --temperature: expected a number, 0 (greedy) or more: 'warm'"),
            (vec!["m", "--max-tokens", "0"], "argument --max-tokens: expected a positive token count: '0'"),
            (vec!["m", "--max-tokens", "1.5"], "argument --max-tokens: expected a positive token count: '1.5'"),
            (vec!["m", "--startup-timeout", "3601"], "argument --startup-timeout: expected seconds above 0 and at most 3600: '3601'"),
            (vec!["m", "--show-thinking", "--no-thinking"], "argument --show-thinking: not allowed with argument --no-thinking"),
            (vec!["--url", "ftp://127.0.0.1:1"], "argument --url: expected an http or https URL without credentials, query or fragment: 'ftp://127.0.0.1:1'"),
            (vec!["--url", "http://user:secret@127.0.0.1:1"], "argument --url: expected an http or https URL without credentials, query or fragment: 'http://user:secret@127.0.0.1:1'"),
            (vec!["--url", "http://127.0.0.1:1", "--", "--parallel", "1"], "flags after -- go to the server tensorfold chat starts; --url names one already running"),
            (vec!["--url", "http://127.0.0.1:1", "--startup-timeout", "5"], "argument --startup-timeout: applies only to the server tensorfold chat starts, not to --url"),
        ];
        for (argv, want) in cases {
            let err = parse(&argv).expect_err("usage");
            assert_eq!(err, want);
        }
    }

    /// Upstream: `chat_cli_args.zig:183  test "chat CLI: the help names every
    /// flag and the in-chat commands"`.
    #[test]
    fn chat_cli_the_help_names_every_flag_and_the_in_chat_commands() {
        let out = help();
        for f in FLAGS {
            assert!(out.contains(f.name), "{}", f.name);
        }
        for want in [
            USAGE_LINE,
            "/bye",
            "/clear",
            "/system TEXT",
            "Ctrl-C stops a reply",
            "-- SERVE_FLAGS",
        ] {
            assert!(out.contains(want), "{want}");
        }
    }
}
