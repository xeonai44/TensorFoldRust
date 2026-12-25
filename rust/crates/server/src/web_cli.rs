//! Model-free entry to the separately installed TensorFold Web application.
//!
//! Port of `zig/src/server/web_cli.zig` (153 lines).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Upstream: `web_cli.zig:7  pub const Version`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Version<'a> {
    pub version: &'a str,
    pub is_release: bool,
}

const DESCRIPTION: &str =
    "TensorFold Web, a small local web app for picking, running and chatting with models\n";

/// The terminal and launch boundaries are injectable for host-only command tests.
///
/// Upstream: `web_cli.zig:11  pub const Context`.
pub struct Context<'a> {
    pub environ: &'a BTreeMap<String, String>,
    pub out: &'a mut dyn std::io::Write,
    pub input: &'a [u8],
    pub interactive: bool,
    pub self_exe: Option<&'a str>,
    pub launch: Launch,
}

/// The launch boundary: spawn the app and return its exit code.
pub type Launch = fn(&[String], &BTreeMap<String, String>) -> std::io::Result<u8>;

/// Upstream: `web_cli.zig:22  pub fn main` — the stdio wiring; the command
/// itself is `command`.
pub fn main(args: &[String], version: Version<'_>, interactive: bool) -> std::io::Result<u8> {
    let environ: BTreeMap<String, String> = std::env::vars().collect();
    let mut out = std::io::stdout();
    let mut ctx = Context {
        environ: &environ,
        out: &mut out,
        input: &[],
        interactive,
        self_exe: None,
        launch: replace,
    };
    command(&mut ctx, args, version)
}

/// Upstream: `web_cli.zig:39  pub fn command`.
pub fn command(
    ctx: &mut Context<'_>,
    args: &[String],
    version: Version<'_>,
) -> std::io::Result<u8> {
    if let Some(app) = on_path(ctx.environ, "tensorfold-web") {
        return launch(ctx, &app, args);
    }
    let uv = on_path(ctx.environ, "uv");
    if let Some(tool) = &uv {
        if let Some(app) = in_uv_tool_dir(ctx.environ, tool) {
            return launch(ctx, &app, args);
        }
    }
    ctx.out.write_all(DESCRIPTION.as_bytes())?;
    let spec = format!(
        "tensorfold-web @ git+https://github.com/ashhart/TensorFold@v{}#subdirectory=web",
        version.version
    );
    if !version.is_release {
        writeln!(
            ctx.out,
            "Development build without a release tag; the command below targets the manifest version v{}.",
            version.version
        )?;
    } else if uv.is_none() {
        ctx.out.write_all(b"uv is not on PATH.\n")?;
    } else if !ctx.interactive
        || ctx
            .environ
            .get("TENSORFOLD_WEB_NO_PROMPT")
            .is_some_and(|v| v == "1")
    {
        ctx.out.write_all(
            b"Automatic installation needs an interactive terminal and prompting enabled.\n",
        )?;
    } else {
        ctx.out.write_all(b"Install it now with uv? [y/N] ")?;
        ctx.out.flush()?;
        let answer = match ctx.input.iter().position(|b| *b == b'\n') {
            Some(at) => &ctx.input[..at],
            None => ctx.input,
        };
        let answer = String::from_utf8_lossy(answer);
        let trimmed = answer.trim_matches(|c| c == ' ' || c == '\t' || c == '\r');
        if trimmed.eq_ignore_ascii_case("y") || trimmed.eq_ignore_ascii_case("yes") {
            let uv = uv.clone().unwrap_or_default();
            let argv = vec![
                uv.clone(),
                "tool".to_string(),
                "install".to_string(),
                spec.clone(),
            ];
            let status = match spawn_and_wait(&argv, ctx.environ) {
                Ok(code) => code,
                Err(err) => {
                    writeln!(
                        ctx.out,
                        "Could not run uv: {:?}.",
                        err.kind()
                    )?;
                    return instructions(ctx, &spec, false);
                }
            };
            if status != 0 {
                writeln!(ctx.out, "uv tool install failed (exit {status}).")?;
                return instructions(ctx, &spec, false);
            }
            if let Some(app) = on_path(ctx.environ, "tensorfold-web") {
                return launch(ctx, &app, args);
            }
            if let Some(app) = in_uv_tool_dir(ctx.environ, &uv) {
                return launch(ctx, &app, args);
            }
            ctx.out.write_all(
                b"uv finished, but its tensorfold-web executable could not be found.\n",
            )?;
        }
    }
    instructions(ctx, &spec, uv.is_none())
}

/// Upstream: `web_cli.zig:75  fn instructions`.
fn instructions(ctx: &mut Context<'_>, spec: &str, need_uv: bool) -> std::io::Result<u8> {
    if need_uv {
        ctx.out.write_all(
            b"Install uv and add it to PATH: https://docs.astral.sh/uv/getting-started/installation/\n",
        )?;
    }
    ctx.out.write_all(b"Run:\n")?;
    writeln!(ctx.out, "  uv tool install \"{spec}\"")?;
    ctx.out.write_all(b"Then run tensorfold web again.\n")?;
    Ok(1)
}

/// Upstream: `web_cli.zig:84  fn launch`.
fn launch(ctx: &mut Context<'_>, app: &str, args: &[String]) -> std::io::Result<u8> {
    let mut env = ctx.environ.clone();
    let self_exe = match ctx.self_exe {
        Some(e) => e.to_string(),
        None => std::env::current_exe()?.to_string_lossy().into_owned(),
    };
    env.insert("TENSORFOLD_BIN".into(), self_exe);
    let mut argv = Vec::with_capacity(args.len() + 1);
    argv.push(app.to_string());
    argv.extend(args.iter().cloned());
    ctx.out.flush()?;
    match (ctx.launch)(&argv, &env) {
        Ok(code) => Ok(code),
        Err(err) => {
            writeln!(
                ctx.out,
                "Could not launch tensorfold-web: {:?}.",
                err.kind()
            )?;
            Ok(1)
        }
    }
}

/// Upstream: `web_cli.zig:98  fn replace`.
pub fn replace(argv: &[String], env: &BTreeMap<String, String>) -> std::io::Result<u8> {
    #[cfg(windows)]
    {
        return spawn_and_wait(argv, env);
    }
    #[cfg(not(windows))]
    {
        use std::os::unix::process::CommandExt;
        let Some((exe, rest)) = argv.split_first() else {
            return Ok(1);
        };
        let err = Command::new(exe)
            .args(rest)
            .env_clear()
            .envs(env)
            .exec();
        Err(err)
    }
}

/// Upstream: `web_cli.zig:104  pub fn spawnAndWait`.
pub fn spawn_and_wait(
    argv: &[String],
    env: &BTreeMap<String, String>,
) -> std::io::Result<u8> {
    let Some((exe, rest)) = argv.split_first() else {
        return Ok(1);
    };
    let child = Command::new(exe)
        .args(rest)
        .env_clear()
        .envs(env)
        .spawn()?;
    let status = child.wait_with_output().map(|o| o.status)?;
    Ok(exit_code(status))
}

/// Upstream: `web_cli.zig:110  fn exitCode`.
fn exit_code(status: std::process::ExitStatus) -> u8 {
    if let Some(code) = status.code() {
        return code.clamp(0, 255) as u8;
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        if let Some(sig) = status.signal() {
            return 128 + (sig.clamp(0, 127) as u8);
        }
    }
    1
}

/// Upstream: `web_cli.zig:118  fn onPath`.
fn on_path(environ: &BTreeMap<String, String>, name: &str) -> Option<String> {
    let path = environ.get("PATH")?;
    for dir in path.split(':') {
        let dir = if dir.is_empty() { "." } else { dir };
        if let Some(app) = in_dir(dir, name) {
            return Some(app);
        }
    }
    None
}

/// Upstream: `web_cli.zig:125  fn inUvToolDir`.
fn in_uv_tool_dir(environ: &BTreeMap<String, String>, uv: &str) -> Option<String> {
    let output = Command::new(uv)
        .args(["tool", "dir", "--bin"])
        .env_clear()
        .envs(environ)
        .output()
        .ok()?;
    let dir = String::from_utf8_lossy(&output.stdout)
        .trim_matches(|c| c == '\r' || c == '\n')
        .to_string();
    if exit_code(output.status) != 0 || !Path::new(&dir).is_absolute() {
        return None;
    }
    in_dir(&dir, "tensorfold-web")
}

/// Upstream: `web_cli.zig:139  fn inDir`.
fn in_dir(dir: &str, name: &str) -> Option<String> {
    let extensions: &[&str] = if cfg!(windows) {
        &[".exe", ".com", ".cmd", ".bat", ""]
    } else {
        &[""]
    };
    for extension in extensions {
        let file = format!("{name}{extension}");
        let path = PathBuf::from(dir).join(file);
        let Ok(meta) = std::fs::metadata(&path) else {
            continue;
        };
        if !meta.is_file() {
            continue;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if meta.permissions().mode() & 0o111 == 0 {
                continue;
            }
        }
        return Some(path.to_string_lossy().into_owned());
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    const RELEASE: Version<'static> = Version {
        version: "9.8.7",
        is_release: true,
    };
    const SPEC: &str =
        "tensorfold-web @ git+https://github.com/ashhart/TensorFold@v9.8.7#subdirectory=web";
    const PROMPT: &str = "Install it now with uv? [y/N]";
    const APP_SCRIPT: &str = "#!/bin/sh\nprintf '%s\\n' \"$TENSORFOLD_BIN\" \"$@\" > \"$TF_WEB_TEST_LAUNCH\"\nexit \"${TF_WEB_TEST_STATUS:-0}\"\n";
    const UV_SCRIPT: &str = "#!/bin/sh\nprintf '%s\\n' \"$@\" >> \"$TF_WEB_TEST_UV_LOG\"\nif [ \"$1 $2\" = 'tool install' ]; then\n  [ \"${TF_WEB_TEST_FAIL:-0}\" = 0 ] || exit \"$TF_WEB_TEST_FAIL\"\n  [ \"${TF_WEB_TEST_MISSING:-0}\" = 0 ] || exit 0\n  /bin/cp \"$TF_WEB_TEST_SOURCE\" \"$TF_WEB_TEST_BIN/tensorfold-web\"\nelif [ \"$1 $2 $3\" = 'tool dir --bin' ]; then\n  printf '%s\\n' \"$TF_WEB_TEST_BIN\"\nelse exit 99\nfi\n";

    #[derive(Clone)]
    struct Case {
        installed: bool,
        uv: bool,
        interactive: bool,
        no_prompt: bool,
        version: Version<'static>,
        answer: &'static str,
        remote_bin: bool,
        install_fail: bool,
        missing_after_install: bool,
        web_status: u8,
        expected: u8,
        asks: bool,
        installs: bool,
        launches: bool,
    }

    impl Default for Case {
        fn default() -> Case {
            Case {
                installed: false,
                uv: true,
                interactive: true,
                no_prompt: false,
                version: RELEASE,
                answer: "y\n",
                remote_bin: false,
                install_fail: false,
                missing_after_install: false,
                web_status: 0,
                expected: 1,
                asks: false,
                installs: false,
                launches: false,
            }
        }
    }

    fn write_exec(path: &Path, text: &str) {
        std::fs::write(path, text).unwrap();
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o700)).unwrap();
    }

    fn check(c: Case) {
        let root = crate::benchmark_receipt::test_support::tmp_dir("web");
        let bin = root.join("bin");
        let other_bin = root.join("other bin");
        std::fs::create_dir_all(&bin).unwrap();
        std::fs::create_dir_all(&other_bin).unwrap();
        let target_bin = if c.remote_bin { other_bin.clone() } else { bin.clone() };
        let source = root.join("app-source");
        write_exec(&source, APP_SCRIPT);
        if c.installed {
            let path = if c.remote_bin {
                other_bin.join("tensorfold-web")
            } else {
                bin.join("tensorfold-web")
            };
            write_exec(&path, APP_SCRIPT);
        }
        if c.uv {
            write_exec(&bin.join("uv"), UV_SCRIPT);
        }
        let uv_log = root.join("uv.log");
        let launch_log = root.join("launch.log");
        let mut env = BTreeMap::new();
        env.insert("PATH".into(), bin.to_string_lossy().into_owned());
        env.insert("TF_WEB_TEST_BIN".into(), target_bin.to_string_lossy().into_owned());
        env.insert("TF_WEB_TEST_SOURCE".into(), source.to_string_lossy().into_owned());
        env.insert("TF_WEB_TEST_UV_LOG".into(), uv_log.to_string_lossy().into_owned());
        env.insert("TF_WEB_TEST_LAUNCH".into(), launch_log.to_string_lossy().into_owned());
        env.insert("TF_WEB_TEST_STATUS".into(), c.web_status.to_string());
        env.insert(
            "TF_WEB_TEST_FAIL".into(),
            if c.install_fail { "23" } else { "0" }.into(),
        );
        env.insert(
            "TF_WEB_TEST_MISSING".into(),
            if c.missing_after_install { "1" } else { "0" }.into(),
        );
        env.insert("TENSORFOLD_BIN".into(), "wrong-binary".into());
        if c.no_prompt {
            env.insert("TENSORFOLD_WEB_NO_PROMPT".into(), "1".into());
        }
        let mut out: Vec<u8> = Vec::new();
        let args: Vec<String> = ["--port", "9090", "two words", "$(untouched);*", ""]
            .into_iter()
            .map(str::to_string)
            .collect();
        let status = {
            let mut ctx = Context {
                environ: &env,
                out: &mut out,
                input: c.answer.as_bytes(),
                interactive: c.interactive,
                self_exe: Some("/example path/tensorfold"),
                launch: spawn_and_wait,
            };
            command(&mut ctx, &args, c.version).expect("command")
        };
        let out = String::from_utf8(out).unwrap();
        assert_eq!(status, c.expected);
        assert_eq!(c.asks, out.contains(PROMPT));
        if !c.installed {
            assert_eq!(out.matches("TensorFold Web,").count(), 1);
            if !c.launches {
                assert!(
                    out.contains(&format!("uv tool install \"{SPEC}\"")),
                    "{out}"
                );
            }
        } else {
            assert_eq!(out, "");
        }
        let uv_log_text = std::fs::read_to_string(&uv_log).unwrap_or_default();
        let query_tool_dir = "tool\ndir\n--bin\n";
        let mut expected_uv = String::new();
        if c.uv && (!c.installed || c.remote_bin) {
            expected_uv.push_str(query_tool_dir);
        }
        if c.installs {
            expected_uv.push_str(&format!("tool\ninstall\n{SPEC}\n"));
            if c.remote_bin || c.missing_after_install {
                expected_uv.push_str(query_tool_dir);
            }
        }
        assert_eq!(uv_log_text, expected_uv);
        let launched = std::fs::read_to_string(&launch_log).unwrap_or_default();
        assert_eq!(
            launched,
            if c.launches {
                "/example path/tensorfold\n--port\n9090\ntwo words\n$(untouched);*\n\n"
            } else {
                ""
            }
        );
        assert_eq!(env.get("TENSORFOLD_BIN").map(String::as_str), Some("wrong-binary"));
        let uv_guide = "Install uv and add it to PATH: https://docs.astral.sh/uv/getting-started/installation/";
        assert_eq!(!c.uv && !c.installed, out.contains(uv_guide));
        assert!(!out.contains("pip install --user uv"));
        if !c.version.is_release && !c.installed {
            assert!(out.contains("Development build without a release tag"));
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Upstream: `web_cli_test.zig:92  test "web: existing PATH app gets
    /// exact arguments and binary even without uv or prompting"`.
    #[test]
    fn web_existing_path_app_gets_exact_arguments_and_binary_even_without_uv_or_prompting() {
        check(Case {
            installed: true,
            uv: false,
            interactive: false,
            no_prompt: true,
            expected: 0,
            launches: true,
            ..Case::default()
        });
    }

    /// Upstream: `web_cli_test.zig:96  test "web: launched app status is retained"`.
    #[test]
    fn web_launched_app_status_is_retained() {
        check(Case {
            installed: true,
            web_status: 37,
            expected: 37,
            launches: true,
            ..Case::default()
        });
    }

    /// Upstream: `web_cli_test.zig:100  test "web: missing uv prints exact
    /// commands and never prompts"`.
    #[test]
    fn web_missing_uv_prints_exact_commands_and_never_prompts() {
        check(Case {
            uv: false,
            ..Case::default()
        });
    }

    /// Upstream: `web_cli_test.zig:104  test "web: no terminal never
    /// installs even with yes on input"`.
    #[test]
    fn web_no_terminal_never_installs_even_with_yes_on_input() {
        check(Case {
            interactive: false,
            ..Case::default()
        });
    }

    /// Upstream: `web_cli_test.zig:108  test "web: no-prompt environment
    /// prevents installation"`.
    #[test]
    fn web_no_prompt_environment_prevents_installation() {
        check(Case {
            no_prompt: true,
            ..Case::default()
        });
    }

    /// Upstream: `web_cli_test.zig:112  test "web: development build never installs"`.
    #[test]
    fn web_development_build_never_installs() {
        check(Case {
            version: Version {
                version: "9.8.7",
                is_release: false,
            },
            ..Case::default()
        });
    }

    /// Upstream: `web_cli_test.zig:116  test "web: no, blank, EOF and other
    /// replies decline"`.
    #[test]
    fn web_no_blank_eof_and_other_replies_decline() {
        for answer in ["n\n", "\n", "", "sure\n", "yes please\n"] {
            check(Case {
                answer,
                asks: true,
                ..Case::default()
            });
        }
    }

    /// Upstream: `web_cli_test.zig:120  test "web: affirmative reply pins
    /// the binary release then launches"`.
    #[test]
    fn web_affirmative_reply_pins_the_binary_release_then_launches() {
        for answer in ["y\n", "YES\n", " Yes \r\n"] {
            check(Case {
                answer,
                asks: true,
                installs: true,
                launches: true,
                expected: 0,
                ..Case::default()
            });
        }
    }

    /// Upstream: `web_cli_test.zig:124  test "web: successful install outside
    /// PATH uses uv tool dir --bin"`.
    #[test]
    fn web_successful_install_outside_path_uses_uv_tool_dir_bin() {
        check(Case {
            remote_bin: true,
            asks: true,
            installs: true,
            launches: true,
            expected: 0,
            ..Case::default()
        });
    }

    /// Upstream: `web_cli_test.zig:128  test "web: failed install never launches"`.
    #[test]
    fn web_failed_install_never_launches() {
        check(Case {
            install_fail: true,
            asks: true,
            installs: true,
            ..Case::default()
        });
    }

    /// Upstream: `web_cli_test.zig:132  test "web: missing executable after
    /// successful install does not retry"`.
    #[test]
    fn web_missing_executable_after_successful_install_does_not_retry() {
        check(Case {
            missing_after_install: true,
            asks: true,
            installs: true,
            ..Case::default()
        });
    }

    /// Upstream: `web_cli_test.zig:136  test "web: existing uv tool outside
    /// PATH launches without prompting or installing"`.
    #[test]
    fn web_existing_uv_tool_outside_path_launches_without_prompting_or_installing() {
        check(Case {
            installed: true,
            remote_bin: true,
            interactive: false,
            no_prompt: true,
            expected: 0,
            launches: true,
            ..Case::default()
        });
        check(Case {
            installed: true,
            remote_bin: true,
            answer: "yes\n",
            expected: 0,
            launches: true,
            ..Case::default()
        });
    }
}
