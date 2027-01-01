//! `tensorfold config validate FILE`: parse a cluster file, print every
//! problem, no planning or probes.
//!
//! Port of `zig/src/cluster/validate.zig` (65 lines): the host-only
//! `config validate` entry, its argument predicate and its exit codes
//! (0 valid, 1 unreadable or invalid, 2 usage).

use crate::config;

/// The usage line printed on bad arguments (upstream validate.zig:12 usage).
pub const USAGE: &str = "usage: tensorfold config validate FILE\n";

/// Upstream's readFileAlloc `.limited(16 << 20)` cap (validate.zig:31).
const READ_LIMIT: u64 = 16 << 20;

/// Output sinks for one run (upstream validate.zig:6 Env). The host port
/// uses owned `String` sinks instead of `std.Io.Writer` and std.Io.
pub struct Env<'a> {
    pub out: &'a mut String,
    pub err: &'a mut String,
}

/// Everything one invocation wrote and its exit code.
pub struct Run {
    pub out: String,
    pub err: String,
    pub code: u8,
}

/// True when argv starts with the config command (upstream
/// validate.zig:17 wants).
pub fn wants(args: &[&str]) -> bool {
    matches!(args.first(), Some(&"config"))
}

/// Exit: 0 valid, 1 unreadable or invalid, 2 usage (upstream
/// validate.zig:22 run).
pub fn run(env: Env<'_>, args: &[&str]) -> u8 {
    if args.len() != 3 || args[0] != "config" || args[1] != "validate" {
        return bad(env);
    }
    let path = args[2];
    if path.starts_with('-') {
        return bad(env);
    }
    let json = match read_bounded(path) {
        Ok(json) => json,
        Err(name) => {
            env.err.push_str(&format!("{path}: {name}\n"));
            return 1;
        }
    };
    let mut probs = config::Problems::default();
    match config::parse(&json, &mut probs) {
        Ok(c) => {
            env.out.push_str(&format!(
                "{path}: {} nodes, {} models\n",
                c.nodes.len(),
                c.models.len()
            ));
            0
        }
        Err(_) => {
            for p in &probs.list {
                env.err.push_str(p);
                env.err.push('\n');
            }
            1
        }
    }
}

fn bad(env: Env<'_>) -> u8 {
    env.err.push_str(USAGE);
    2
}

/// A bounded file read mapping the host's error to Zig's error names, so
/// a missing path still says `FileNotFound` (upstream validate.zig:31).
fn read_bounded(path: &str) -> Result<String, &'static str> {
    use std::io::Read;
    let file = std::fs::File::open(path).map_err(|e| io_name(&e))?;
    let mut buf = Vec::new();
    file.take(READ_LIMIT + 1)
        .read_to_end(&mut buf)
        .map_err(|e| io_name(&e))?;
    if buf.len() as u64 > READ_LIMIT {
        return Err("StreamTooLong");
    }
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn io_name(e: &std::io::Error) -> &'static str {
    use std::io::ErrorKind::*;
    match e.kind() {
        NotFound => "FileNotFound",
        PermissionDenied => "AccessDenied",
        AlreadyExists => "PathAlreadyExists",
        IsADirectory => "IsDir",
        NotADirectory => "NotDir",
        _ => "InputOutput",
    }
}
