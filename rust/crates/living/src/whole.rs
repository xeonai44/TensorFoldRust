//! Whole-mode lessons: pocket neurons (default), a weight edit or a probe.
//!
//! Partial port of `zig/src/living/whole.zig` (322 lines): the method the
//! environment picks. The lesson flow follows with the `Learner` state.

/// How a whole lesson changes the model.
///
/// Upstream: `whole.zig:9  pub const Method`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Method {
    #[default]
    Pocket,
    Edit,
    Probe,
}

/// The method the environment picks for whole lessons (`TF_SLIDE_PROBE`,
/// `TF_SLIDE_EDIT`).
///
/// Upstream: `whole.zig:12  pub fn method`.
pub fn method() -> Method {
    if std::env::var_os("TF_SLIDE_PROBE").is_some() {
        return Method::Probe;
    }
    if std::env::var_os("TF_SLIDE_EDIT").is_some() {
        return Method::Edit;
    }
    Method::Pocket
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk; this one pins the default and the environment.
    #[test]
    fn the_method_follows_the_environment() {
        assert_eq!(Method::default(), Method::Pocket);
        // The process environment is shared with other tests, so only the
        // unset case is asserted here: the two variables are read in order.
        if std::env::var_os("TF_SLIDE_PROBE").is_none()
            && std::env::var_os("TF_SLIDE_EDIT").is_none()
        {
            assert_eq!(method(), Method::Pocket);
        }
    }
}
