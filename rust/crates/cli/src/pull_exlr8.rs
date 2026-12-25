//! `pull REPO --exlr8 PROFILE --node R/N --dir DIR`: one node's share of an
//! EXLR8 release, every byte checked.
//!
//! Port of the CLI flag surface of `zig/src/cli/pull_exlr8.zig` (212 lines)
//! and `pull_exlr8_plan.zig:21  profileOk`.

use tensorfold_core::exlr8_node::Node;

/// Upstream: `pull_exlr8.zig:13  pub const Options`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Options {
    pub profile: String,
    pub node: Node,
    pub dir: String,
}

/// Upstream: `pull_exlr8.zig:186  error{BadFlags, BadExlr8Node}`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadFlags,
    BadExlr8Node,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadFlags => "BadFlags",
            Error::BadExlr8Node => "BadExlr8Node",
        })
    }
}

impl std::error::Error for Error {}

/// A profile names a manifest file: letters, digits, '-' and '_' only.
///
/// Upstream: `pull_exlr8_plan.zig:22  pub fn profileOk`.
#[must_use]
pub fn profile_ok(p: &str) -> bool {
    !p.is_empty()
        && p.len() <= 64
        && p.bytes()
            .all(|c| c.is_ascii_alphanumeric() || c == b'-' || c == b'_')
}

/// `--exlr8 PROFILE --node R/N --dir DIR` after the repo; None when none of
/// them is there.
///
/// Upstream: `pull_exlr8.zig:187  pub fn parseFlags`.
///
/// # Errors
/// `BadFlags` for an odd pair, unknown flag, or missing/malformed profile or
/// directory; `BadExlr8Node` for a node split the release cannot use.
pub fn parse_flags(args: &[&str]) -> Result<Option<Options>, Error> {
    let mut profile = String::new();
    let mut node = Node::default();
    let mut dir = String::new();
    let mut any = false;
    let mut i = 0usize;
    while i < args.len() {
        if i + 1 >= args.len() {
            return Err(Error::BadFlags);
        }
        let v = args[i + 1];
        any = true;
        match args[i] {
            "--exlr8" => profile = v.to_string(),
            "--node" => node = Node::parse(v.as_bytes()).map_err(|_| Error::BadExlr8Node)?,
            "--dir" => dir = v.to_string(),
            _ => return Err(Error::BadFlags),
        }
        i += 2;
    }
    if !any {
        return Ok(None);
    }
    if profile.is_empty() || dir.is_empty() || !profile_ok(&profile) {
        return Err(Error::BadFlags);
    }
    Ok(Some(Options { profile, node, dir }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `pull_exlr8.zig:203  test "node flags parse; a missing profile or directory, or a stray flag, is refused"`.
    #[test]
    fn node_flags_parse_a_missing_profile_or_directory_or_a_stray_flag_is_refused() {
        let o = parse_flags(&[
            "--exlr8",
            "home",
            "--node",
            "1/2",
            "--dir",
            "/tmp/x",
        ])
        .unwrap()
        .unwrap();
        assert_eq!(o.profile, "home");
        assert_eq!(o.node.rank, 1);
        assert!(parse_flags(&[]).unwrap().is_none());
        assert_eq!(parse_flags(&["--exlr8", "home"]), Err(Error::BadFlags));
        assert_eq!(
            parse_flags(&["--dir", "/tmp/x", "--exlr8", "../x"]),
            Err(Error::BadFlags)
        );
        assert_eq!(
            parse_flags(&["--exlr8", "home", "--dir", "/x", "--fast", "1"]),
            Err(Error::BadFlags)
        );
        assert_eq!(
            parse_flags(&["--exlr8", "home", "--dir", "/x", "--node", "2/3"]),
            Err(Error::BadExlr8Node)
        );
    }
}
