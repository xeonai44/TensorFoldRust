//! The probe label selects the kernel source a resource probe compiles.
//!
//! Port of `families/qwen4/limits_sources.zig` (39 lines): the fault-word
//! scan, the MoE routing source, the EXL8/MoE dispatch, and the HC, QSA, PLE
//! and GDN sources with their control transforms.

use crate::qsa_control_source::Control;

/// Why a probe source was not produced: a label family whose generator is
/// not ported yet, or upstream's unknown launch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// The family's source generator rides a later device/source tranche
    /// (TODO(upstream: limits_sources.zig:17) Phase 3).
    Unported,
    UnknownQwen4Launch,
    /// The HC production text refused.
    HcSource(String),
    /// The HC control transform refused.
    HcControl(String),
    /// The QSA production text refused.
    QsaSource(String),
    /// The QSA control transform refused.
    QsaControl(String),
    /// The PLE production text refused.
    PleSource(String),
    /// The PLE control transform refused.
    PleControl(String),
    /// The GDN production text refused.
    GdnSource(String),
    /// The GDN control transform refused.
    GdnControl(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Unported => f.write_str("Unported"),
            Error::UnknownQwen4Launch => f.write_str("UnknownQwen4Launch"),
            Error::HcSource(e)
            | Error::HcControl(e)
            | Error::QsaSource(e)
            | Error::QsaControl(e)
            | Error::PleSource(e)
            | Error::PleControl(e)
            | Error::GdnSource(e)
            | Error::GdnControl(e) => f.write_str(e),
        }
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
    let text = production(label)?;
    if label.starts_with("qwen4-native hc ") {
        let bytes = crate::hc_control_source::source(&text, hc_control(control))
            .map_err(|e| Error::HcControl(e.to_string()))?;
        return String::from_utf8(bytes)
            .map_err(|_| Error::HcControl("the source is not UTF-8".to_owned()));
    }
    if label.starts_with("qwen4-native ple ") {
        return crate::ple_control_source::metal(&text, ple_control(control))
            .map_err(|e| Error::PleControl(e.to_string()));
    }
    if label.starts_with("qwen4-native qsa ") {
        return if label.contains("qwen4_idx_scores") {
            crate::qsa_control_source::scores(&text, control)
        } else if label.contains("qwen4_idx_select") {
            crate::qsa_control_source::selection(&text, control)
        } else if label.contains("qwen4_attn_parts") || label.contains("qwen4_attn_merge") {
            crate::qsa_control_source::attention(&text, control)
        } else {
            crate::qsa_control_source::frontend(&text, control)
        }
        .map_err(|e| Error::QsaControl(e.to_string()));
    }
    if label.starts_with("qwen4-native gdn-") {
        return crate::gdn_control_source::metal(&text, gdn_control(control))
            .map_err(|e| Error::GdnControl(e.to_string()));
    }
    Err(Error::Unported)
}

/// The QSA fault word as the GDN transform's own control.
fn gdn_control(c: Control) -> crate::gdn_control_source::Control {
    use crate::gdn_control_source::Control as Gdn;
    match c {
        Control::Production => Gdn::Production,
        Control::Nan => Gdn::Nan,
        Control::Repeat => Gdn::Repeat,
        Control::Tail => Gdn::Tail,
        Control::Sums => Gdn::Sums,
    }
}

/// The QSA fault word as the PLE transform's own control.
fn ple_control(c: Control) -> crate::ple_control_source::Control {
    use crate::ple_control_source::Control as Ple;
    match c {
        Control::Production => Ple::Production,
        Control::Nan => Ple::Nan,
        Control::Repeat => Ple::Repeat,
        Control::Tail => Ple::Tail,
        Control::Sums => Ple::Sums,
    }
}

/// The QSA fault word as the HC transform's own control.
fn hc_control(c: Control) -> crate::hc_control_source::Control {
    use crate::hc_control_source::Control as Hc;
    match c {
        Control::Production => Hc::Production,
        Control::Nan => Hc::Nan,
        Control::Repeat => Hc::Repeat,
        Control::Tail => Hc::Tail,
        Control::Sums => Hc::Sums,
    }
}

/// The production source for a label (limits_sources.zig:17 production).
fn production(label: &str) -> Result<String, Error> {
    if label.starts_with("qwen4-native hc ") {
        return crate::metal_hc::source(crate::hc_layout::Geometry {
            hidden: 5120,
            streams: 8,
        })
        .map_err(|e| Error::HcSource(e.to_string()));
    }
    if label.starts_with("qwen4-native qsa ") {
        return crate::metal_attention_source::source(crate::cuda_attention::Geometry {
            heads: 24,
            kv: 4,
            index_heads: 4,
            index_dim: 128,
            rotary: 64,
            ratio: 4,
            top: 512,
        })
        .map_err(|e| Error::QsaSource(e.to_string()));
    }
    if label.starts_with("qwen4-native ple ") {
        let mut c = crate::config::parse(
            include_bytes!("../tests/fixtures/native-dense.json"),
            &mut crate::fields::Problem::default(),
        )
        .map_err(|e| Error::PleSource(e.to_string()))?;
        c.hidden = 5120;
        c.streams = 8;
        return crate::metal_ple::source(&c).map_err(|e| Error::PleSource(e.to_string()));
    }
    if label.starts_with("qwen4-native gdn-") {
        return tensorfold_flashnext::hybrid_sources::Gdn::metal(
            include_str!("../../../kernels/metal/decode/fn_gdn.metal"),
            include_str!("../../../kernels/metal/flashnext/q4_gdn_step_af87f500308a9afb.metal"),
            16,
            48,
            label.contains("gdn-sigmoid "),
        )
        .map_err(|e| Error::GdnSource(e.to_string()));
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
        let hc = source("qwen4-native hc norm").unwrap();
        assert!(hc.contains("qwen4_hc_normed") && hc.contains("qwen4_dense_act"));
        assert!(hc.contains("float pf_rinv("));
        assert_ne!(hc, source("qwen4-native hc bad_nan norm").unwrap());
        let qsa = source("qwen4-native qsa frontend").unwrap();
        assert!(qsa.contains("qwen4_attn_prep"));
        assert_ne!(qsa, source("qwen4-native qsa bad_nan frontend").unwrap());
        let ple = source("qwen4-native ple gate").unwrap();
        assert!(ple.contains("qwen4_ple_gate"));
        let gdn = source("qwen4-native gdn-chain").unwrap();
        assert!(gdn.contains("qwen4_gdn_chain"));
        assert_ne!(gdn, source("qwen4-native gdn-sigmoid chain").unwrap());
        assert_eq!(
            source("qwen4-native wat").err(),
            Some(Error::UnknownQwen4Launch)
        );
        assert_eq!(source("other").err(), Some(Error::UnknownQwen4Launch));
    }
}
