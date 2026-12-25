//! Muse Spark's plan-link words: the setup hello, its follower parser and the
//! drafter directory rule.
//!
//! Port of the host plan-link portion of `zig/src/families/muse_spark/engine.zig`
//! (`Op`, `Setup`, `hello`, `setupOf`, `drafterDir`). The engine model/loader
//! and per-rank execution need CUDA and a live pair link and are not part of this
//! slice.

/// The plan link's words: one GPU step each, executed by every rank in order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i64)]
pub enum Op {
    Hello = 0x3A5E,
    Forward = 1,
    Draft = 2,
    Stop = 3,
    Prompt = 4,
    Cache = 5,
}

/// What rank 0 announces first so every rank builds the same model (the prompt
/// path's chunking is prompt.zig's).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Setup {
    pub context: usize,
    pub slots: usize,
    pub drafts: bool,
}

const HELLO_VERSION: i64 = 9;

/// The hello words: `[hello, version, context, slots, drafts]`.
///
/// Upstream: `engine.zig:18  pub fn hello`.
#[must_use]
pub fn hello(su: Setup) -> [i64; 5] {
    [
        Op::Hello as i64,
        HELLO_VERSION,
        su.context as i64,
        su.slots as i64,
        i64::from(su.drafts),
    ]
}

/// The setup a follower reads from rank 0's hello; another build's hello is
/// refused.
///
/// Upstream: `engine.zig:23  pub fn setupOf`.
///
/// # Errors
/// `NoHello` or `OtherBuild`.
pub fn setup_of(words: &[i64]) -> Result<Setup, SetupError> {
    if words.len() < 2 || words[0] != Op::Hello as i64 {
        return Err(SetupError::NoHello);
    }
    if words[1] != HELLO_VERSION || words.len() != 5 {
        return Err(SetupError::OtherBuild);
    }
    Ok(Setup {
        context: words[2] as usize,
        slots: words[3] as usize,
        drafts: words[4] != 0,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SetupError {
    NoHello,
    OtherBuild,
}

impl std::fmt::Display for SetupError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for SetupError {}

/// The drafter pack: `given` (the same path on every rank), else `<pack>/dflash2`.
///
/// Upstream: `engine.zig:31  pub fn drafterDir`.
#[must_use]
pub fn drafter_dir(pack: &str, given: Option<&str>) -> String {
    match given {
        Some(g) => g.to_string(),
        None => format!("{pack}/dflash2"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `engine.zig:194  test "the hello carries the setup, and another build's is refused"`.
    #[test]
    fn the_hello_carries_the_setup_and_another_builds_is_refused() {
        let su = Setup {
            context: 131072,
            slots: 4,
            drafts: true,
        };
        assert_eq!(setup_of(&hello(su)), Ok(su));
        let plain = Setup {
            context: 65536,
            slots: 2,
            drafts: false,
        };
        assert_eq!(setup_of(&hello(plain)), Ok(plain));
        assert_eq!(
            setup_of(&[Op::Hello as i64, 7, 65536, 2, 0, 1024, 512, 1, 0]),
            Err(SetupError::OtherBuild)
        );
        assert_eq!(setup_of(&[3, 0]), Err(SetupError::NoHello));
        assert_eq!(drafter_dir("/p", Some("/custom")), "/custom");
        assert_eq!(drafter_dir("/p", None), "/p/dflash2");
    }
}
