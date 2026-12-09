//! Validate the runner's command before opening a driver, bootstrap or fate
//! channel.
//!
//! Port of `zig/src/fabric/tp/gpu_cli.zig` (71 lines).

/// The documented command line.
pub const USAGE: &str = "usage: tf-tp-test suite | device | xchg | failfast RANK fatal|kill|transport [N [HOLD_S]] | roce-host | tcp-host | tcp-hip | hca | kernel\n";

/// What a failfast run does to its victim (upstream gpu_cli.zig:5 Mode).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Fatal,
    Kill,
    Transport,
}

/// A failfast run's settings (upstream gpu_cli.zig:6 Failure).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Failure {
    pub victim: u32,
    pub mode: Mode,
    pub n: u32,
    pub hold: Option<u32>,
}

/// The parsed command (upstream gpu_cli.zig:7 Command).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Command {
    Suite,
    Device,
    Xchg,
    Failfast(Failure),
    RoceHost,
    TcpHost,
    TcpHip,
    Hca,
    Kernel,
}

/// The argument refusal (upstream's `error.InvalidArguments`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InvalidArguments;

impl std::fmt::Display for InvalidArguments {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("InvalidArguments")
    }
}

impl std::error::Error for InvalidArguments {}

/// Parse the runner's arguments (upstream gpu_cli.zig:9 parse).
pub fn parse(args: &[&str]) -> Result<Command, InvalidArguments> {
    let Some(first) = args.first() else {
        return Err(InvalidArguments);
    };
    match *first {
        "suite" | "device" | "xchg" | "roce-host" | "tcp-host" | "tcp-hip" | "hca" | "kernel" => {
            if args.len() != 1 {
                return Err(InvalidArguments);
            }
            Ok(match *first {
                "suite" => Command::Suite,
                "device" => Command::Device,
                "xchg" => Command::Xchg,
                "roce-host" => Command::RoceHost,
                "tcp-host" => Command::TcpHost,
                "tcp-hip" => Command::TcpHip,
                "hca" => Command::Hca,
                _ => Command::Kernel,
            })
        }
        "failfast" => {
            if args.len() < 3 || args.len() > 5 {
                return Err(InvalidArguments);
            }
            let mode = match args[2] {
                "fatal" => Mode::Fatal,
                "kill" => Mode::Kill,
                "transport" => Mode::Transport,
                _ => return Err(InvalidArguments),
            };
            if mode != Mode::Transport && args.len() != 3 {
                return Err(InvalidArguments);
            }
            Ok(Command::Failfast(Failure {
                victim: number(args[1])?,
                mode,
                n: if args.len() > 3 { number(args[3])? } else { 50 },
                hold: if args.len() > 4 { Some(number(args[4])?) } else { None },
            }))
        }
        _ => Err(InvalidArguments),
    }
}

fn number(s: &str) -> Result<u32, InvalidArguments> {
    s.parse::<u32>().map_err(|_| InvalidArguments)
}

/// The argument lists that must be refused (upstream gpu_cli.zig:46
/// invalid).
pub fn invalid() -> Vec<Vec<&'static str>> {
    vec![
        vec![],
        vec!["UNKNOWN"],
        vec!["suite", "extra"],
        vec!["kernel", "extra"],
        vec!["device", "extra"],
        vec!["hca", "extra"],
        vec!["roce-host", "extra"],
        vec!["failfast"],
        vec!["failfast", "0"],
        vec!["failfast", "0", "typo"],
        vec!["failfast", "bad", "fatal"],
        vec!["failfast", "-1", "kill"],
        vec!["failfast", "4294967296", "fatal"],
        vec!["failfast", "0", "fatal", "50"],
        vec!["failfast", "0", "kill", "50"],
        vec!["failfast", "0", "transport", "bad"],
        vec!["failfast", "0", "transport", "50", "bad"],
        vec!["failfast", "0", "transport", "50", "0", "extra"],
        vec!["tcp-host", "extra"],
        vec!["tcp-hip", "extra"],
        vec!["xchg", "extra"],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_commands_are_refused_before_resources_open() {
        // upstream gpu_cli.zig:55's test
        for args in invalid() {
            assert_eq!(parse(&args), Err(InvalidArguments), "{args:?}");
        }
    }

    #[test]
    fn documented_commands_and_failfast_defaults() {
        // upstream gpu_cli.zig:59's test
        for (name, want) in [
            ("suite", Command::Suite),
            ("device", Command::Device),
            ("xchg", Command::Xchg),
            ("roce-host", Command::RoceHost),
            ("tcp-host", Command::TcpHost),
            ("tcp-hip", Command::TcpHip),
            ("hca", Command::Hca),
            ("kernel", Command::Kernel),
        ] {
            assert_eq!(parse(&[name]), Ok(want), "{name}");
        }
        for mode in [Mode::Fatal, Mode::Kill, Mode::Transport] {
            let f = match parse(&["failfast", "2", mode_name(mode)]) {
                Ok(Command::Failfast(f)) => f,
                other => panic!("{other:?}"),
            };
            assert_eq!(
                f,
                Failure {
                    victim: 2,
                    mode,
                    n: 50,
                    hold: None
                }
            );
        }
        let explicit = match parse(&["failfast", "63", "transport", "0", "0"]) {
            Ok(Command::Failfast(f)) => f,
            other => panic!("{other:?}"),
        };
        assert_eq!(
            explicit,
            Failure {
                victim: 63,
                mode: Mode::Transport,
                n: 0,
                hold: Some(0)
            }
        );
        let n = match parse(&["failfast", "1", "transport", "123"]) {
            Ok(Command::Failfast(f)) => f,
            other => panic!("{other:?}"),
        };
        assert_eq!(
            n,
            Failure {
                victim: 1,
                mode: Mode::Transport,
                n: 123,
                hold: None
            }
        );
    }

    fn mode_name(mode: Mode) -> &'static str {
        match mode {
            Mode::Fatal => "fatal",
            Mode::Kill => "kill",
            Mode::Transport => "transport",
        }
    }
}
