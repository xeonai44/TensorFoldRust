//! The probe label selects the kernel source a resource probe compiles.
//!
//! Port of `families/qwen4/limits_sources.zig` (39 lines): the fault-word
//! scan, the MoE routing source and the EXL8/MoE dispatch. The label
//! families whose source generators are not yet ported (`hc`, `gdn`, `ple`,
//! `qsa`) are a marked refusal until their tranche.

use crate::qsa_control_source::Control;

/// Why a probe source was not produced: a label family whose generator is
/// not ported yet, or upstream's unknown launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// The family's source generator rides a later device/source tranche
    /// (TODO(upstream: limits_sources.zig:17) Phase 3).
    Unported,
    UnknownQwen4Launch,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::Unported => "Unported",
            Error::UnknownQwen4Launch => "UnknownQwen4Launch",
        })
    }
}

impl std::error::Error for Error {}

/// The MoE routing source with the top-k define
/// (limits_sources.zig:23 moe_source).
pub fn moe_source() -> String {
    format!(
        "#define Q4_MOE_TOP {}\n{}",
        crate::moe_geometry::TOP,
        include_str!("../../../kernels/metal/qwen4/moe_route.metal")
    )
}

/// The MoE routing source with a planted fault number
/// (limits_sources.zig:25 moe).
pub fn moe(fault: usize) -> String {
    format!("#define Q4_MOE_FAULT {fault}\n{}", moe_source())
}

/// The source for a probe label (limits_sources.zig:3 source).
///
/// # Errors
/// [`Error::Unported`] for a label family whose generator is not ported yet,
/// [`Error::UnknownQwen4Launch`] when no family matches.
pub fn source(label: &str) -> Result<String, Error> {
    let mut control = Control::Production;
    for (word, c) in [
        ("bad_nan", Control::Nan),
        ("bad_repeat", Control::Repeat),
        ("bad_tail", Control::Tail),
        ("bad_sums", Control::Sums),
    ] {
        if label.contains(word) {
            control = c;
        }
    }
    if label.starts_with("qwen4-native exlr8 ") {
        return Ok(crate::metal_exlr8::JOBS_SOURCE.to_owned());
    }
    if label.starts_with("qwen4-native moe ") {
        return Ok(moe(control as usize));
    }
    production(label)?;
    // TODO(upstream: limits_sources.zig:13-21) Phase 3: the hc, gdn, ple and
    // qsa control transforms once their production text is ported.
    Err(Error::Unported)
}

/// The production source for a label (limits_sources.zig:17 production).
fn production(label: &str) -> Result<String, Error> {
    for prefix in [
        "qwen4-native hc ",
        "qwen4-native gdn-",
        "qwen4-native ple ",
        "qwen4-native qsa ",
    ] {
        if label.starts_with(prefix) {
            // TODO(upstream: limits_sources.zig:17) Phase 3: the production
            // text once its source generator is ported.
            return Err(Error::Unported);
        }
    }
    Err(Error::UnknownQwen4Launch)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The MoE and EXL8 labels produce their sources, the fault words reach
    /// the MoE define, and the unported families refuse by name.
    /// (limits_sources.zig carries no test; this walk pins the dispatch.)
    #[test]
    fn the_probe_label_selects_its_source() {
        assert_eq!(
            source("qwen4-native exlr8 rotate").unwrap(),
            crate::metal_exlr8::JOBS_SOURCE
        );
        let plain = source("qwen4-native moe route").unwrap();
        assert!(plain.starts_with("#define Q4_MOE_FAULT 0\n"));
        assert!(plain.contains("#define Q4_MOE_TOP 8\n"));
        assert!(plain.contains("q4_route"));
        let faulted = source("qwen4-native moe bad_sums route").unwrap();
        assert!(faulted.starts_with("#define Q4_MOE_FAULT 4\n"));
        assert_eq!(source("qwen4-native hc norm").err(), Some(Error::Unported));
        assert_eq!(
            source("qwen4-native wat").err(),
            Some(Error::UnknownQwen4Launch)
        );
        assert_eq!(source("other").err(), Some(Error::UnknownQwen4Launch));
    }
}
