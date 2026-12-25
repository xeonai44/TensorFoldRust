//! The routing width (experts a token takes) and the shared expert's width,
//! chosen on load from config.json.
//!
//! Port of `zig/src/families/flashnext/cuda_widths.zig` (the width
//! selection half; the `Scratch` and source-text walks belong to the device
//! tranche).

/// The compiled `cuda_prompt_wt` constants this file is sized against:
/// the default routed picks (slots - 1) and the shared expert's width.
const WT_SLOTS: usize = 11;
const WT_MOE_W: usize = 640;

/// One supported shape: the routed experts a token takes and the shared
/// expert's intermediate width.
///
/// Upstream: `cuda_widths.zig:5  pub const Widths`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Widths {
    pub top_k: usize,
    pub shared: usize,
}

impl Widths {
    /// A row's slots in the expert outputs and their weights: the routed
    /// experts, then the shared expert (cuda_widths.zig:11 slots).
    pub fn slots(self) -> usize {
        self.top_k + 1
    }

    /// Whether this is the compiled shape (cuda_widths.zig:15 isDefault).
    pub fn is_default(self) -> bool {
        self.top_k == DEFAULT.top_k && self.shared == DEFAULT.shared
    }
}

/// The shape the `cuda_prompt_wt` constants hold: top-10 routing and a
/// 640-wide shared expert (cuda_widths.zig:21 default).
pub const DEFAULT: Widths = Widths {
    top_k: WT_SLOTS - 1,
    shared: WT_MOE_W,
};

/// Every shape the CUDA path serves: the default, and top-5 routing with a
/// 1280-wide shared expert (cuda_widths.zig:24 supported).
pub const SUPPORTED: [Widths; 2] = [
    DEFAULT,
    Widths {
        top_k: 5,
        shared: 2 * WT_MOE_W,
    },
];

/// A selection's result: the supported shape, or the name of the config
/// field that has no supported value (cuda_widths.zig:27 Selected).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Selected {
    Widths(Widths),
    Field(&'static str),
}

impl Selected {
    pub fn field(self) -> Option<&'static str> {
        match self {
            Selected::Field(f) => Some(f),
            Selected::Widths(_) => None,
        }
    }

    pub fn widths(self) -> Option<Widths> {
        match self {
            Selected::Widths(w) => Some(w),
            Selected::Field(_) => None,
        }
    }
}

/// config.json's Living Weights pocket: the neurons a taught folder adds to
/// each shared expert's rows (cuda_widths.zig:30 learned_key).
pub const LEARNED_KEY: &str = "tensorfold_learned_neurons";

/// The pocket counts a taught shared expert takes: whole 32-neuron groups,
/// 128 at most (cuda_widths.zig:32 learnedOk).
pub fn learned_ok(learned: i64) -> bool {
    (0..=128).contains(&learned) && learned % 32 == 0
}

/// The supported shape of `num_experts_per_tok` and
/// `shared_expert_intermediate_size` (less `learned` pocket neurons)
/// (cuda_widths.zig:37 select).
pub fn select(top_k: Option<i64>, shared: Option<i64>, learned: i64) -> Selected {
    // a pocket outside the rule is refused before the sum, which then cannot overflow
    if !learned_ok(learned) {
        return Selected::Field(LEARNED_KEY);
    }
    for w in SUPPORTED {
        if top_k != Some(w.top_k as i64) {
            continue;
        }
        if shared != Some(w.shared as i64 + learned) {
            return Selected::Field("shared_expert_intermediate_size");
        }
        return Selected::Widths(w);
    }
    Selected::Field("num_experts_per_tok")
}

/// Whether a shared expert of `rows` rows has a supported width (its
/// gate_proj's rows) (cuda_widths.zig:49 sharedSupported).
pub fn shared_supported(rows: usize) -> bool {
    SUPPORTED.iter().any(|w| w.shared == rows)
}

/// The MTP layer's widths: the main layers' top-k, and its shared expert's
/// rows if they are the main or routed width (cuda_widths.zig:55 mtp).
pub fn mtp(main: Widths, shared_rows: usize) -> Option<Widths> {
    if shared_rows != main.shared && shared_rows != WT_MOE_W {
        return None;
    }
    Some(Widths {
        top_k: main.top_k,
        shared: shared_rows,
    })
}

/// Whether a captured kernel set can serve the shape: its `_topk_rows` is
/// built for the default only (cuda_widths.zig:61 capturedServes).
pub fn captured_serves(w: Widths) -> bool {
    w.is_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream cuda_widths.zig:65's test.
    #[test]
    fn the_default_shape_is_the_constants_and_a_top_5_checkpoint_selects_a_1280_wide_shared_expert() {
        assert_eq!(DEFAULT.slots(), 11);
        assert_eq!(select(Some(10), Some(640), 0), Selected::Widths(DEFAULT));
        let Selected::Widths(five) = select(Some(5), Some(1280), 0) else {
            panic!("top-5 selects a width")
        };
        assert_eq!(
            five,
            Widths {
                top_k: 5,
                shared: 1280
            }
        );
        assert_eq!(five.slots(), 6);
        assert!(!five.is_default());
        assert_eq!(
            select(Some(10), Some(640 + 64), 64),
            Selected::Widths(DEFAULT)
        );
    }

    /// Upstream cuda_widths.zig:75's test.
    #[test]
    fn a_width_outside_the_supported_list_is_refused_by_its_fields_name() {
        let cases = [
            (Some(7), Some(640), "num_experts_per_tok"),
            (None, Some(640), "num_experts_per_tok"),
            (Some(5), Some(640), "shared_expert_intermediate_size"),
            (Some(10), Some(1280), "shared_expert_intermediate_size"),
            (Some(5), None, "shared_expert_intermediate_size"),
        ];
        for (top_k, shared, field) in cases {
            assert_eq!(select(top_k, shared, 0), Selected::Field(field));
        }
        assert!(shared_supported(640) && shared_supported(1280));
        assert!(!shared_supported(960) && !shared_supported(704));
    }

    /// Upstream cuda_widths.zig:92's test.
    #[test]
    fn a_learned_count_outside_the_pockets_rule_is_refused_by_its_field_never_summed_with_a_width() {
        assert!(learned_ok(0) && learned_ok(32) && learned_ok(128));
        assert!(!learned_ok(-32) && !learned_ok(40) && !learned_ok(160));
        for learned in [i64::MAX, i64::MIN, 129, 40] {
            assert!(!learned_ok(learned));
            assert_eq!(select(Some(10), Some(640), learned), Selected::Field(LEARNED_KEY));
            assert_eq!(select(Some(5), Some(1280), learned), Selected::Field(LEARNED_KEY));
        }
        // a count inside the rule still selects the taught width it describes
        assert_eq!(select(Some(10), Some(704), 64), Selected::Widths(DEFAULT));
    }

    /// Upstream cuda_widths.zig:104's test.
    #[test]
    fn the_mtp_layer_routes_at_the_main_layers_top_k_with_its_own_shared_width_and_another_width_is_refused()
    {
        let five = Widths {
            top_k: 5,
            shared: 1280,
        };
        assert_eq!(
            mtp(five, 640),
            Some(Widths {
                top_k: 5,
                shared: 640
            })
        );
        assert_eq!(mtp(five, 1280), Some(five));
        assert_eq!(mtp(DEFAULT, 640), Some(DEFAULT));
        assert_eq!(mtp(five, 960), None);
        assert_eq!(mtp(DEFAULT, 1280), None);
    }

    /// Upstream cuda_widths.zig:114's test.
    #[test]
    fn a_captured_kernel_set_serves_the_default_shape_only() {
        assert!(captured_serves(DEFAULT));
        assert!(!captured_serves(SUPPORTED[1]));
    }
}
