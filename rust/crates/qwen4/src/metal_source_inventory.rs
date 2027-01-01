//! The source compiler check covers every runtime library and all generated
//! operator controls.
//!
//! Port of `zig/src/families/qwen4/metal_source_inventory.zig` (59 lines):
//! the audited, text-deduplicated [`Entry`] list and [`generate`]'s walk over
//! the EXLR8 core/jobs images, draw images, HC/PLE/GDN/QSA geometry
//! specializations and the five planted controls of each operator for two
//! geometries.
//!
//! Labelled adaptations: owned `String` entries replace arena slices; the
//! Zig builder error unions collapse to their display strings. The six
//! core-adapter entries (`projection-{0,1}`, `activation-{0,1}`,
//! `pointwise-{0,1}`) are excluded because their kernel assets
//! (`kernels/metal/core/weight_only.h`, `weight_only.metal`,
//! `hc_activation.h`, `hc_activation.metal`, `hc_pointwise.metal`) are not
//! present in `rust/kernels`; the splice functions themselves are already
//! ported in `tensorfold_core`'s `*_metal_impl` modules. Compilation and GPU
//! use of the returned sources ride the unported Metal/device stack and
//! stay gaps.

use crate::config::{self, Config};
use crate::cuda_attention;
use crate::cuda_gdn::Gate;
use crate::fields::Problem;
use crate::gdn_control_source;
use crate::hc_control_source;
use crate::hc_layout;
use crate::metal_attention_source;
use crate::metal_draw;
use crate::metal_hc;
use crate::metal_ple;
use crate::ple_control_source;
use crate::qsa_control_source;

/// One generated source and its inventory name (metal_source_inventory.zig:4
/// Entry).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub name: String,
    pub text: String,
}

const GDN_ORIGINAL: &str = include_str!("../../../kernels/metal/decode/fn_gdn.metal");
const GDN_RECORDED: &str =
    include_str!("../../../kernels/metal/flashnext/q4_gdn_step_af87f500308a9afb.metal");
const NATIVE: &str = include_str!("../tests/fixtures/native-dense.json");

/// Adds one source after auditing its bindings and skipping exact duplicate
/// texts (metal_source_inventory.zig:6 add).
pub fn add(list: &mut Vec<Entry>, name: &str, text: &str) -> Result<(), String> {
    crate::metal_control::audit(text).map_err(|e| e.to_string())?;
    if list.iter().any(|item| item.text == text) {
        return Ok(());
    }
    list.push(Entry {
        name: name.to_string(),
        text: text.to_string(),
    });
    Ok(())
}

const HC_CONTROLS: [(hc_control_source::Control, &str); 5] = [
    (hc_control_source::Control::Production, "production"),
    (hc_control_source::Control::Nan, "nan"),
    (hc_control_source::Control::Repeat, "repeat"),
    (hc_control_source::Control::Tail, "tail"),
    (hc_control_source::Control::Sums, "sums"),
];

const PLE_CONTROLS: [(ple_control_source::Control, &str); 5] = [
    (ple_control_source::Control::Production, "production"),
    (ple_control_source::Control::Nan, "nan"),
    (ple_control_source::Control::Repeat, "repeat"),
    (ple_control_source::Control::Tail, "tail"),
    (ple_control_source::Control::Sums, "sums"),
];

const GDN_CONTROLS: [(gdn_control_source::Control, &str); 5] = [
    (gdn_control_source::Control::Production, "production"),
    (gdn_control_source::Control::Nan, "nan"),
    (gdn_control_source::Control::Repeat, "repeat"),
    (gdn_control_source::Control::Tail, "tail"),
    (gdn_control_source::Control::Sums, "sums"),
];

const QSA_CONTROLS: [(qsa_control_source::Control, &str); 5] = [
    (qsa_control_source::Control::Production, "production"),
    (qsa_control_source::Control::Nan, "nan"),
    (qsa_control_source::Control::Repeat, "repeat"),
    (qsa_control_source::Control::Tail, "tail"),
    (qsa_control_source::Control::Sums, "sums"),
];

/// Every runtime library and generated operator control, audited and
/// deduplicated by text (metal_source_inventory.zig:12 generate).
pub fn generate() -> Result<Vec<Entry>, String> {
    let mut list = Vec::new();
    add(&mut list, "exlr8-core", crate::metal_exlr8::SOURCE)?;
    add(&mut list, "exlr8-jobs", crate::metal_exlr8::JOBS_SOURCE)?;
    for i in 0..3 {
        let source = metal_draw::source(i, metal_draw::REPLAY_GLUE).map_err(|e| e.to_string())?;
        add(&mut list, &format!("draw-{i}"), &source)?;
    }
    for geometry in 0..2 {
        let mut p = Problem::new();
        let mut c: Config = config::parse(NATIVE.as_bytes(), &mut p).map_err(|e| e.to_string())?;
        if geometry == 1 {
            c.hidden = 5120;
            c.streams = 8;
            c.heads = 24;
            c.kv_heads = 4;
            c.index_heads = 4;
            c.index_budget = 512;
            c.index_ratio = 4;
            c.key_heads = 16;
            c.value_heads = 48;
        }
        let hc = metal_hc::source(hc_layout::Geometry {
            hidden: c.hidden,
            streams: c.streams,
        })
        .map_err(|e| e.to_string())?;
        let ple = metal_ple::source(&c).map_err(|e| e.to_string())?;
        for (control, kind) in HC_CONTROLS {
            let name = format!("hc-{geometry}-{kind}");
            let bytes = hc_control_source::source(&hc, control).map_err(|e| e.to_string())?;
            let text = String::from_utf8(bytes).map_err(|e| e.to_string())?;
            add(&mut list, &name, &text)?;
        }
        for (control, kind) in PLE_CONTROLS {
            let name = format!("ple-{geometry}-{kind}");
            let text = ple_control_source::metal(&ple, control).map_err(|e| e.to_string())?;
            add(&mut list, &name, &text)?;
        }
        for (gate, gate_name) in [(Gate::Silu, "silu"), (Gate::Sigmoid, "sigmoid")] {
            let gdn = tensorfold_flashnext::hybrid_sources::Gdn::metal(
                GDN_ORIGINAL,
                GDN_RECORDED,
                c.key_heads,
                c.value_heads,
                gate == Gate::Sigmoid,
            )
            .map_err(|e| e.to_string())?;
            for (control, kind) in GDN_CONTROLS {
                let name = format!("gdn-{geometry}-{gate_name}-{kind}");
                let text = gdn_control_source::metal(&gdn, control).map_err(|e| e.to_string())?;
                add(&mut list, &name, &text)?;
            }
        }
        let qsa = metal_attention_source::source(cuda_attention::Geometry {
            heads: c.heads,
            kv: c.kv_heads,
            rotary: c.rotary,
            index_heads: c.index_heads,
            index_dim: c.index_dim,
            ratio: c.index_ratio,
            top: c.index_budget,
        })
        .map_err(|e| e.to_string())?;
        for (control, fault) in QSA_CONTROLS {
            let front = qsa_control_source::frontend(&qsa, control).map_err(|e| e.to_string())?;
            add(&mut list, &format!("qsa-front-{geometry}-{fault}"), &front)?;
            let scores = qsa_control_source::scores(&qsa, control).map_err(|e| e.to_string())?;
            add(
                &mut list,
                &format!("qsa-scores-{geometry}-{fault}"),
                &scores,
            )?;
            if control != qsa_control_source::Control::Sums {
                let selection =
                    qsa_control_source::selection(&qsa, control).map_err(|e| e.to_string())?;
                add(
                    &mut list,
                    &format!("qsa-selection-{geometry}-{fault}"),
                    &selection,
                )?;
            }
            let attention =
                qsa_control_source::attention(&qsa, control).map_err(|e| e.to_string())?;
            add(
                &mut list,
                &format!("qsa-attention-{geometry}-{fault}"),
                &attention,
            )?;
        }
    }
    Ok(list)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inventory_names_order_and_audit_cover_every_runtime_and_control() {
        let entries = generate().expect("every source builds and passes the binding audit");
        assert_eq!(entries.len(), 77);
        assert_eq!(
            &entries[..5]
                .iter()
                .map(|e| e.name.as_str())
                .collect::<Vec<_>>(),
            &["exlr8-core", "exlr8-jobs", "draw-0", "draw-1", "draw-2"]
        );
        let names: std::collections::HashSet<&str> =
            entries.iter().map(|e| e.name.as_str()).collect();
        assert_eq!(names.len(), entries.len(), "names are unique");
        for geometry in 0..2 {
            for control in ["production", "nan", "repeat", "tail", "sums"] {
                assert!(names.contains(format!("hc-{geometry}-{control}").as_str()));
                assert!(names.contains(format!("ple-{geometry}-{control}").as_str()));
                for gate in ["silu", "sigmoid"] {
                    assert!(names.contains(format!("gdn-{geometry}-{gate}-{control}").as_str()));
                }
                assert!(names.contains(format!("qsa-front-{geometry}-{control}").as_str()));
                // Production scores/selection/attention return the exact same
                // production text as the frontend, so text dedupe keeps only
                // the first name; controls are distinct per operator.
                let production = control == "production";
                assert_eq!(
                    names.contains(format!("qsa-scores-{geometry}-{control}").as_str()),
                    !production
                );
                assert_eq!(
                    names.contains(format!("qsa-attention-{geometry}-{control}").as_str()),
                    !production
                );
                assert_eq!(
                    names.contains(format!("qsa-selection-{geometry}-{control}").as_str()),
                    !production && control != "sums"
                );
            }
        }
        let mut unique = std::collections::HashSet::new();
        for entry in &entries {
            crate::metal_control::audit(&entry.text).expect("audited");
            unique.insert(entry.text.as_str());
        }
        assert!(entries.iter().all(|e| !e.text.is_empty()));
        assert_eq!(unique.len(), entries.len());
    }

    #[test]
    fn add_audits_before_deduping_exact_texts_and_rejects_bad_bindings() {
        let mut list = Vec::new();
        add(&mut list, "a", "using namespace metal;\n[[buffer(0)]]").unwrap();
        add(&mut list, "b", "using namespace metal;\n[[buffer(0)]]").unwrap();
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].name, "a");
        add(&mut list, "c", "[[buffer(30)]]").unwrap();
        assert_eq!(list.len(), 2);
        assert!(add(&mut list, "bad", "[[buffer(31)]]").is_err());
        assert!(add(&mut list, "bad2", "[[buffer(x)]]").is_err());
        assert_eq!(list.len(), 2);
    }
}
