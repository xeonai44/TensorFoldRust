//! The served engine without HTTP (`tf-dsv41 follow` / `generate`): the host
//! pure part — a loaded follower's startup/follow ordering.
//!
//! Port of `zig/src/families/deepseek_v41/serve_cli.zig` (171 lines) and its
//! host test `serve_cli.zig:133`. Model opening, signal installation,
//! replaying a JSONL trace over `Served`, and the HTTP/engine-api types are
//! outside this workspace slice; those are documented gaps.

/// What a follower's loop can fail with (upstream `anyerror`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    RankZeroServes,
    FollowFailed,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::RankZeroServes => "RankZeroServes",
            Error::FollowFailed => "FollowFailed",
        })
    }
}

impl std::error::Error for Error {}

/// The loaded model as `follow_loaded` sees it: its rank and its follow loop.
pub trait Follower {
    fn rank(&self) -> u32;
    /// Upstream `m.f.follow()`; fails with a follower error.
    fn follow(&mut self) -> Result<(), Error>;
}

/// Upstream: `serve_cli.zig:22  fn followLoaded`: rank 0 refuses (it serves);
/// every other rank reports startup once, then follows.
///
/// # Errors
/// [`Error::RankZeroServes`] on rank 0, or the follower loop's failure.
pub fn follow_loaded<M: Follower>(
    m: &mut M,
    startup: impl FnOnce(&mut M),
) -> Result<u8, Error> {
    if m.rank() == 0 {
        return Err(Error::RankZeroServes);
    }
    startup(m);
    m.follow()?;
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fake {
        me: u32,
        logged: u32,
        followed: u32,
        fail: bool,
    }

    impl Follower for Fake {
        fn rank(&self) -> u32 {
            self.me
        }
        fn follow(&mut self) -> Result<(), Error> {
            assert_eq!(1, self.logged);
            self.followed += 1;
            if self.fail {
                return Err(Error::FollowFailed);
            }
            Ok(())
        }
    }

    fn startup(m: &mut Fake) {
        m.logged += 1;
    }

    /// Mirrors `serve_cli.zig:133 test "loaded follower reports startup once
    /// before following; rank zero refuses and errors propagate"`.
    #[test]
    fn serve_cli_loaded_follower_startup_once_and_rank_zero_refuses() {
        let mut m = Fake {
            me: 1,
            logged: 0,
            followed: 0,
            fail: false,
        };
        assert_eq!(follow_loaded(&mut m, startup), Ok(0));
        assert_eq!(m.logged, 1);
        assert_eq!(m.followed, 1);
        m.logged = 0;
        m.followed = 0;
        m.me = 0;
        assert_eq!(follow_loaded(&mut m, startup), Err(Error::RankZeroServes));
        assert_eq!(m.logged, 0);
        assert_eq!(m.followed, 0);
        m.me = 1;
        m.fail = true;
        assert_eq!(follow_loaded(&mut m, startup), Err(Error::FollowFailed));
        assert_eq!(m.logged, 1);
        assert_eq!(m.followed, 1);
    }
}
