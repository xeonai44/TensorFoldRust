//! The exact decode paths' strict, default-on switches, read before ranks
//! agree and graphs capture.
//!
//! Port of `zig/src/families/glm/cuda_decode_settings.zig` (16 lines).

/// A switch that is neither unset, `"0"` nor `"1"`; carries upstream's
/// `problem` text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BadSetting {
    SharedExpert,
    GatherPost,
}

impl BadSetting {
    /// The refusal text upstream writes into its `problem` out-parameter.
    pub fn problem(self) -> &'static str {
        match self {
            BadSetting::SharedExpert => "TF_GLM_SHARED_EXPERT: 0 or 1",
            BadSetting::GatherPost => "TF_GLM_GATHER_POST: 0 or 1",
        }
    }
}

impl std::fmt::Display for BadSetting {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.problem())
    }
}

impl std::error::Error for BadSetting {}

fn parse(value: Option<String>, refusal: BadSetting) -> Result<bool, BadSetting> {
    match value.as_deref() {
        None => Ok(true),
        Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(_) => Err(refusal),
    }
}

/// The shared-expert switch: on unless `"0"` or `"1"` says otherwise.
///
/// Upstream: `cuda_decode_settings.zig:3  pub fn sharedExpert`.
///
/// # Errors
/// [`BadSetting::SharedExpert`] for any other value.
pub fn shared_expert(get: impl Fn(&str) -> Option<String>) -> Result<bool, BadSetting> {
    parse(get("TF_GLM_SHARED_EXPERT"), BadSetting::SharedExpert)
}

/// The gather-post switch: on unless `"0"` or `"1"` says otherwise.
///
/// Upstream: `cuda_decode_settings.zig:10  pub fn gatherPost`.
///
/// # Errors
/// [`BadSetting::GatherPost`] for any other value.
pub fn gather_post(get: impl Fn(&str) -> Option<String>) -> Result<bool, BadSetting> {
    parse(get("TF_GLM_GATHER_POST"), BadSetting::GatherPost)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn get<'a>(map: &'a HashMap<&str, &str>) -> impl Fn(&str) -> Option<String> + 'a {
        move |name| map.get(name).map(|v| v.to_string())
    }

    /// Upstream has no walk; the port pins the default-on, the exact
    /// overrides, and each switch's own refusal text.
    #[test]
    fn the_switches_are_strict_and_default_on() {
        let none = HashMap::new();
        assert_eq!(shared_expert(get(&none)), Ok(true));
        assert_eq!(gather_post(get(&none)), Ok(true));

        for (value, want) in [("0", false), ("1", true)] {
            let m = HashMap::from([("TF_GLM_SHARED_EXPERT", value)]);
            assert_eq!(shared_expert(get(&m)), Ok(want), "{value:?}");
            let m = HashMap::from([("TF_GLM_GATHER_POST", value)]);
            assert_eq!(gather_post(get(&m)), Ok(want), "{value:?}");
        }

        let bad = HashMap::from([("TF_GLM_SHARED_EXPERT", "yes")]);
        assert_eq!(shared_expert(get(&bad)), Err(BadSetting::SharedExpert));
        let bad = HashMap::from([("TF_GLM_GATHER_POST", " 1")]);
        assert_eq!(gather_post(get(&bad)), Err(BadSetting::GatherPost));

        assert_eq!(
            BadSetting::SharedExpert.problem(),
            "TF_GLM_SHARED_EXPERT: 0 or 1"
        );
        assert_eq!(
            BadSetting::GatherPost.problem(),
            "TF_GLM_GATHER_POST: 0 or 1"
        );
    }
}
