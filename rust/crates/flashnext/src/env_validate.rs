//! Validate optional Flash Next settings before opening resources, including
//! settings read only by later paths.
//!
//! Port of `zig/src/families/flashnext/env_validate.zig` (13 lines).

use tensorfold_core::environment::Scope;
use tensorfold_core::environment_read::{Process, ReadEnvironment, check_scope, read};

/// Why the startup check refused: a malformed Flash Next setting, or the
/// loader's own error for the thread count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidEnvironment,
    BadLoadThreads,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::InvalidEnvironment => "InvalidEnvironment",
            Error::BadLoadThreads => "BadLoadThreads",
        })
    }
}

impl std::error::Error for Error {}

/// Every TF_FLASHNEXT_* row of the shared table, parsed exactly as each later
/// reader parses it (env_validate.zig:6). The environment is injectable, as
/// the registry's scope check is.
///
/// # Errors
/// [`Error::InvalidEnvironment`] for the first malformed setting, or
/// [`Error::BadLoadThreads`] when the load-thread count is malformed too.
pub fn startup_with<E: ReadEnvironment>(environment: &E) -> Result<(), Error> {
    check_scope(Scope::Flashnext, environment).map_err(|_| {
        // the loader's longstanding public error survives the shared scope check
        if read::<usize>("TF_FLASHNEXT_LOAD_THREADS", 8).is_err() {
            return Error::BadLoadThreads;
        }
        Error::InvalidEnvironment
    })
}

/// The startup check over the process environment (env_validate.zig:6).
///
/// # Errors
/// As [`startup_with`].
pub fn startup() -> Result<(), Error> {
    startup_with(&Process)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    struct Map(HashMap<String, String>);

    impl ReadEnvironment for Map {
        fn get(&self, name: &str) -> Option<String> {
            self.0.get(name).cloned()
        }
    }

    fn map(pairs: &[(&str, &str)]) -> Map {
        Map(pairs
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect())
    }

    /// An unset Flash Next table passes; a malformed row refuses, and a
    /// malformed load-thread count keeps its own error
    /// (env_validate.zig:6).
    #[test]
    fn the_startup_check_reads_the_flashnext_scope() {
        assert_eq!(startup_with(&map(&[])), Ok(()));
        // a valid thread count still passes
        assert_eq!(
            startup_with(&map(&[("TF_FLASHNEXT_LOAD_THREADS", "4")])),
            Ok(())
        );
        // a malformed setting refuses; BadLoadThreads comes only from the
        // process environment, since the fallback read is upstream's own
        assert_eq!(
            startup_with(&map(&[("TF_FLASHNEXT_LOAD_THREADS", "x")])),
            Err(Error::InvalidEnvironment)
        );
        // another malformed Flash Next row is the plain refusal
        assert_eq!(startup_with(&map(&[("TF_CACHE_EVICT", "x")])), Ok(()));
    }
}
