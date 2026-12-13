//! `tensorfold launch <agent> [args...]`: a coding agent against a local
//! server, set up in its environment only.
//!
//! Port of `zig/src/server/launch_cli.zig` (241 lines).

use std::collections::BTreeMap;
use std::io::{Read, Write};

/// The environment a child is handed.
pub type Environ = BTreeMap<String, String>;

/// One supported agent.
///
/// Upstream: `launch_cli.zig:6  pub const Agent`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Agent {
    pub name: &'static str,
    pub command: &'static str,
    /// The variables each tool documents for its API base URL.
    pub base_vars: &'static [&'static str],
    /// The variables each tool uses for the API key.
    pub key_vars: &'static [&'static str],
    /// The tool appends /v1/... itself, so it takes the server's root
    /// (Anthropic clients: docs/api.md).
    pub root: bool,
}

/// Agents whose base URL and key come from their environment. Names are
/// short so they are easy to type.
///
/// Upstream: `launch_cli.zig:18  pub const agents`.
pub const AGENTS: [Agent; 4] = [
    Agent {
        name: "claude",
        command: "claude",
        base_vars: &["ANTHROPIC_BASE_URL"],
        key_vars: &["ANTHROPIC_API_KEY"],
        root: true,
    },
    Agent {
        name: "codex",
        command: "codex",
        base_vars: &["OPENAI_BASE_URL"],
        key_vars: &["OPENAI_API_KEY"],
        root: false,
    },
    Agent {
        name: "opencode",
        command: "opencode",
        base_vars: &["OPENAI_BASE_URL"],
        key_vars: &["OPENAI_API_KEY"],
        root: false,
    },
    Agent {
        name: "hermes",
        command: "hermes",
        base_vars: &["TENSORFOLD_BASE_URL"],
        key_vars: &["TENSORFOLD_API_KEY"],
        root: false,
    },
];

/// The agent named `name`.
///
/// Upstream: `launch_cli.zig:25  pub fn find`.
pub fn find(name: &str) -> Option<Agent> {
    AGENTS.iter().copied().find(|a| a.name == name)
}

/// The known agents, comma-separated.
///
/// Upstream: `launch_cli.zig:30  pub fn names`.
pub fn names() -> String {
    AGENTS.iter().map(|a| a.name).collect::<Vec<_>>().join(", ")
}

/// The terminal, probe and process boundaries, injectable for host-only
/// command tests.
///
/// Upstream: `launch_cli.zig:40  pub const Context`.
pub struct Context<'a> {
    pub environ: &'a Environ,
    pub out: &'a mut dyn Write,
    pub hooks: Hooks<'a>,
}

/// The replaceable boundaries.
///
/// Upstream: `launch_cli.zig:49  pub const Hooks`.
pub struct Hooks<'a> {
    /// The model id a reachable server answers with, or none when it does not
    /// answer.
    pub probe: &'a mut dyn FnMut(&str) -> Option<String>,
    /// Runs the child and returns its exit code.
    pub spawn: &'a mut dyn FnMut(&[&str], &Environ) -> u8,
}

/// The URL a child is pointed at; tests set this to a loopback port.
///
/// Upstream: `launch_cli.zig:57  pub fn baseUrl`.
pub fn base_url(environ: &Environ) -> &str {
    environ
        .get("TENSORFOLD_LAUNCH_URL")
        .map(String::as_str)
        .unwrap_or("http://127.0.0.1:8080/v1")
}

/// BASE without a trailing /v1 (and without a trailing slash).
///
/// Upstream: `launch_cli.zig:62  pub fn rootUrl`.
pub fn root_url(base: &str) -> &str {
    let b = base.trim_end_matches('/');
    b.strip_suffix("/v1").unwrap_or(b)
}

/// The key a child sends: the first of TENSORFOLD_API_KEY's comma-separated
/// keys, or "local" when it is unset.
///
/// Upstream: `launch_cli.zig:68  pub fn keyFor`.
pub fn key_for(environ: &Environ) -> &str {
    let Some(keys) = environ.get("TENSORFOLD_API_KEY") else {
        return "local";
    };
    let first = keys.split(',').next().unwrap_or("").trim_matches(' ');
    if first.is_empty() { "local" } else { first }
}

/// Runs the launch command, returning its exit code.
///
/// Upstream: `launch_cli.zig:75  pub fn command`.
///
/// # Errors
/// Writing the terminal's lines fails.
pub fn command(ctx: &mut Context<'_>, args: &[&str]) -> std::io::Result<u8> {
    if args.is_empty() {
        writeln!(
            ctx.out,
            "usage: tensorfold launch <agent> [args...]\nagents: {}",
            names()
        )?;
        return Ok(2);
    }
    let Some(agent) = find(args[0]) else {
        writeln!(
            ctx.out,
            "unknown agent '{}'; known agents: {}",
            args[0],
            names()
        )?;
        return Ok(2);
    };
    let base = base_url(ctx.environ);
    let Some(model) = (ctx.hooks.probe)(base) else {
        writeln!(
            ctx.out,
            "no TensorFold server answered at {base}; start one before launching {}",
            agent.name
        )?;
        return Ok(1);
    };
    writeln!(
        ctx.out,
        "launching {} against {base} with model {model}",
        agent.name
    )?;
    // Before the agent takes the terminal.
    ctx.out.flush()?;

    let mut env = ctx.environ.clone();
    let url = if agent.root { root_url(base) } else { base };
    // A server started with keys wants one of them: TENSORFOLD_API_KEY when
    // set, else the keyless placeholder.
    let key = key_for(ctx.environ);
    for name in agent.base_vars {
        env.insert((*name).to_string(), url.to_string());
    }
    for name in agent.key_vars {
        env.insert((*name).to_string(), key.to_string());
    }

    let mut argv: Vec<&str> = Vec::with_capacity(args.len());
    argv.push(agent.command);
    argv.extend_from_slice(&args[1..]);
    Ok((ctx.hooks.spawn)(&argv, &env))
}

/// Asks a local server which model it serves; none when it cannot be reached.
///
/// Upstream: `launch_cli.zig:107  fn probeServer`. The workspace has no HTTP
/// client crate, so the plain-HTTP request is spoken over a socket, as the
/// pull path does.
pub fn probe_server(base: &str) -> Option<String> {
    let rest = base.strip_prefix("http://")?;
    let hostport = rest.split('/').next()?;
    let mut stream = std::net::TcpStream::connect(hostport).ok()?;
    let request =
        format!("GET {base}/models HTTP/1.1\r\nHost: {hostport}\r\nConnection: close\r\n\r\n");
    stream.write_all(request.as_bytes()).ok()?;
    let mut body = String::new();
    stream.read_to_string(&mut body).ok()?;
    let (head, json) = body.split_once("\r\n\r\n")?;
    if !head.lines().next()?.contains(" 200 ") {
        return None;
    }
    let parsed: serde_json::Value = serde_json::from_str(json).ok()?;
    parsed["data"][0]["id"].as_str().map(str::to_string)
}

/// Runs the child and waits for it, mapping a signal to 128 + it.
///
/// Upstream: `launch_cli.zig:126  pub fn spawnAndWait`.
pub fn spawn_and_wait(argv: &[&str], env: &Environ) -> u8 {
    let mut cmd = std::process::Command::new(argv[0]);
    cmd.args(&argv[1..]).envs(env);
    match cmd.status() {
        Ok(status) => {
            if let Some(code) = status.code() {
                return code.clamp(0, 255) as u8;
            }
            #[cfg(unix)]
            {
                use std::os::unix::process::ExitStatusExt;
                if let Some(sig) = status.signal() {
                    return 128 + (sig & 127) as u8;
                }
            }
            1
        }
        Err(_) => 1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Capture {
        argv: Vec<String>,
        env: Environ,
        calls: usize,
    }

    impl Capture {
        fn new() -> Capture {
            Capture {
                argv: Vec::new(),
                env: Environ::new(),
                calls: 0,
            }
        }
    }

    fn answers(_: &str) -> Option<String> {
        Some("local-model".to_string())
    }

    fn no_server(_: &str) -> Option<String> {
        None
    }

    /// Runs the command against a capture, returning the code, the terminal
    /// text and the capture.
    fn run(
        environ: &Environ,
        args: &[&str],
        probe: &mut dyn FnMut(&str) -> Option<String>,
    ) -> (u8, String, Capture) {
        let mut capture = Capture::new();
        let mut out: Vec<u8> = Vec::new();
        let code = {
            let mut spawn = |argv: &[&str], env: &Environ| {
                capture.argv = argv.iter().map(|s| s.to_string()).collect();
                capture.env = env.clone();
                capture.calls += 1;
                0
            };
            let mut ctx = Context {
                environ,
                out: &mut out,
                hooks: Hooks {
                    probe,
                    spawn: &mut spawn,
                },
            };
            command(&mut ctx, args).expect("command")
        };
        (code, String::from_utf8(out).expect("utf-8"), capture)
    }

    /// Mirrors launch_cli.zig:169: launch sets only each known agent's
    /// documented variables and passes its arguments through.
    #[test]
    fn launch_sets_only_each_agents_documented_variables() {
        let mut environ = Environ::new();
        environ.insert("HOME".into(), "test-home".into());
        environ.insert("PATH".into(), "/usr/bin".into());
        for agent in AGENTS {
            let (code, text, capture) =
                run(&environ, &[agent.name, "--flag", "value"], &mut answers);
            assert_eq!(code, 0);
            assert_eq!(capture.calls, 1);
            assert_eq!(capture.argv, [agent.command, "--flag", "value"]);
            let want = if agent.root {
                "http://127.0.0.1:8080"
            } else {
                "http://127.0.0.1:8080/v1"
            };
            for key in agent.base_vars {
                assert_eq!(capture.env[*key], want, "{key}");
            }
            for key in agent.key_vars {
                assert_eq!(capture.env[*key], "local", "{key}");
            }
            assert_eq!(capture.env["HOME"], "test-home");
            assert!(text.contains("local-model"), "{text}");
        }
    }

    /// Mirrors launch_cli.zig:195: launch refuses an unreachable server before
    /// the agent starts.
    #[test]
    fn launch_refuses_an_unreachable_server() {
        let environ = Environ::new();
        let (code, text, capture) = run(&environ, &["claude"], &mut no_server);
        assert_eq!(code, 1);
        assert_eq!(capture.calls, 0);
        assert!(text.contains("no TensorFold server answered"), "{text}");
    }

    /// Mirrors launch_cli.zig:210: launch refuses an unknown agent and names
    /// the known ones.
    #[test]
    fn launch_refuses_an_unknown_agent() {
        let environ = Environ::new();
        let (code, text, capture) = run(&environ, &["missing"], &mut answers);
        assert_eq!(code, 2);
        assert_eq!(capture.calls, 0);
        assert!(text.contains("unknown agent 'missing'"), "{text}");
        for agent in AGENTS {
            assert!(text.contains(agent.name), "{text}");
        }
    }

    /// Mirrors launch_cli.zig:226: launch hands the agent the server's key
    /// when TENSORFOLD_API_KEY is set.
    #[test]
    fn launch_hands_the_server_key() {
        let mut environ = Environ::new();
        environ.insert("TENSORFOLD_API_KEY".into(), "k-one, k-two".into());
        environ.insert(
            "TENSORFOLD_LAUNCH_URL".into(),
            "http://127.0.0.1:9000/v1/".into(),
        );
        let (code, _, capture) = run(&environ, &["claude"], &mut answers);
        assert_eq!(code, 0);
        assert_eq!(capture.env["ANTHROPIC_API_KEY"], "k-one");
        assert_eq!(capture.env["ANTHROPIC_BASE_URL"], "http://127.0.0.1:9000");
        assert_eq!(root_url("http://127.0.0.1:9000"), "http://127.0.0.1:9000");
    }

    /// The empty command prints the usage.
    #[test]
    fn no_arguments_print_the_usage() {
        let environ = Environ::new();
        let (code, text, capture) = run(&environ, &[], &mut answers);
        assert_eq!(code, 2);
        assert_eq!(capture.calls, 0);
        assert!(text.contains("usage: tensorfold launch"), "{text}");
    }
}
