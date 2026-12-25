//! #3619's default: a family takes it only where its own refusals accept the
//! flags.
//!
//! Port of `zig/src/server/spill_default.zig` (45 lines) with its
//! `spill_default_test.zig` walks (7 tests). Zig's comptime family types and
//! registry become a [`Family`] descriptor list and a [`Refusals`] trait;
//! refusals still see the matched family's canonical model type, as Zig's
//! comptime `F` distinguished them.

use tensorfold_engine::{Open, Spill};

/// What the default asks a family to keep on disk: whole conversations, and
/// where it takes them, evicted states too.
///
/// Upstream: `spill_default.zig:7  pub const Shape`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    None,
    Conversations,
    Spilled,
}

/// Whether the command line named a disk-state flag: a serve then keeps the
/// flags' explicit semantics.
///
/// Upstream: `spill_default.zig:10  pub fn requested`.
#[must_use]
pub fn requested(learn: bool, learn_conversations: bool, spill_gib: Option<f64>) -> bool {
    learn || learn_conversations || spill_gib.is_some()
}

/// One registered family: its canonical model type and CUDA aliases.
///
/// Upstream: `comptime F` with `model_type` and `cuda_also_model_types`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Family {
    pub model_type: &'static str,
    pub cuda_also_model_types: &'static [&'static str],
}

impl Family {
    #[must_use]
    pub const fn new(model_type: &'static str, cuda_also_model_types: &'static [&'static str]) -> Family {
        Family {
            model_type,
            cuda_also_model_types,
        }
    }

    fn matches(&self, model_type: &str) -> bool {
        model_type == self.model_type
            || self.cuda_also_model_types.contains(&model_type)
    }
}

/// Each family's own `refusals.family(F, open)` check.
///
/// Upstream: `refusals.family(comptime F, o: api.Open)`.
pub trait Refusals {
    /// The refusal wording for the matched family, or None when it accepts `o`.
    fn family(&self, family: &Family, o: &Open<'_>) -> Option<String>;
}

fn same(a: &Option<String>, b: &Option<String>) -> bool {
    a == b
}

/// The family's answer through `refusals.family`: flags it takes; `.spilled`
/// first, then conversations alone (GLM).
///
/// Upstream: `spill_default.zig:16  pub fn shape`.
pub fn shape<R: Refusals + ?Sized>(
    refusals: &R,
    registry: &[Family],
    o: &Open<'_>,
) -> Shape {
    for f in registry {
        if !f.matches(o.model_type) {
            continue;
        }
        let mut learned = o.clone();
        learned.learn = Some("spill");
        learned.learn_conversations = true;
        learned.spill = Spill::Evicted;
        if same(&refusals.family(f, o), &refusals.family(f, &learned)) {
            return Shape::Spilled;
        }
        learned.spill = Spill::Off;
        return if same(&refusals.family(f, o), &refusals.family(f, &learned)) {
            Shape::Conversations
        } else {
            Shape::None
        };
    }
    Shape::None
}

/// The flags the default writes for a Shape once `root` resolves: what
/// `--spill-gib`/`--learn` give today.
///
/// Upstream: `spill_default.zig:32  pub fn flags`.
pub fn flags<'a>(o: &mut Open<'a>, root: &'a str, s: Shape) {
    o.learn = Some(root);
    o.learn_conversations = true;
    if s == Shape::Spilled {
        o.spill = Spill::Evicted;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;
    use tensorfold_engine::Given;

    const FAMILY: Family = Family::new("whole", &[]);
    const ONLY_CONVERSATIONS: Family = Family::new("conv_only", &["conv_alias"]);
    const NO_DISK: Family = Family::new("ram_only", &[]);
    const ONE_RANK: Family = Family::new("one_rank", &[]);
    const REGISTRY: [Family; 4] = [FAMILY, ONLY_CONVERSATIONS, NO_DISK, ONE_RANK];

    struct TestRefusals;

    impl Refusals for TestRefusals {
        fn family(&self, family: &Family, o: &Open<'_>) -> Option<String> {
            if family.model_type == "ram_only"
                && (o.learn.is_some() || o.learn_conversations || o.spill != Spill::Off)
            {
                return Some("this family keeps no states on disk".into());
            }
            if family.model_type == "conv_only" && o.spill != Spill::Off {
                return Some("conversations only: serve without --spill-gib".into());
            }
            if family.model_type == "one_rank" && o.learn_conversations && o.tp > 1 {
                return Some("one rank's states on disk only".into());
            }
            if o.slide {
                return Some("--slide is refused here".into());
            }
            None
        }
    }

    fn open(model: &str) -> Open<'_> {
        Open::new(Path::new("d"), model)
    }

    /// Upstream: `spill_default_test.zig:27  test "spill default: a family keeping whole and evicted states takes the spilled shape"`.
    #[test]
    fn spill_default_a_family_keeping_whole_and_evicted_states_takes_the_spilled_shape() {
        let o = open("whole");
        assert_eq!(shape(&TestRefusals, &REGISTRY, &o), Shape::Spilled);
    }

    /// Upstream: `spill_default_test.zig:33  test "spill default: a family refusing evicted spill still takes conversations, by alias too"`.
    #[test]
    fn spill_default_a_family_refusing_evicted_spill_still_takes_conversations_by_alias_too() {
        let o = open("conv_alias");
        assert_eq!(shape(&TestRefusals, &REGISTRY, &o), Shape::Conversations);
    }

    /// Upstream: `spill_default_test.zig:39  test "spill default: a family refusing the flags takes none, so its serve is untouched"`.
    #[test]
    fn spill_default_a_family_refusing_the_flags_takes_none_so_its_serve_is_untouched() {
        assert_eq!(shape(&TestRefusals, &REGISTRY, &open("ram_only")), Shape::None);
        assert_eq!(shape(&TestRefusals, &REGISTRY, &open("unlisted")), Shape::None);
    }

    /// Upstream: `spill_default_test.zig:46  test "spill default: a TP serve of a one-rank family takes none, as its flags refuse"`.
    #[test]
    fn spill_default_a_tp_serve_of_a_one_rank_family_takes_none_as_its_flags_refuse() {
        let mut o = open("one_rank");
        o.tp = 4;
        o.rank = 1;
        o.given = Given {
            rank: true,
            ..Given::default()
        };
        assert_eq!(shape(&TestRefusals, &REGISTRY, &o), Shape::None);
        let mut tp_only = open("one_rank");
        tp_only.tp = 4;
        assert_eq!(shape(&TestRefusals, &REGISTRY, &tp_only), Shape::None);
        assert_eq!(shape(&TestRefusals, &REGISTRY, &open("one_rank")), Shape::Spilled);
    }

    /// Upstream: `spill_default_test.zig:54  test "spill default: the flags' other refusals still hold when the default engages"`.
    #[test]
    fn spill_default_the_flags_other_refusals_still_hold_when_the_default_engages() {
        let mut o = open("whole");
        o.slide = true;
        assert_eq!(shape(&TestRefusals, &REGISTRY, &o), Shape::Spilled);
    }

    /// Upstream: `spill_default_test.zig:60  test "spill default: naming a disk flag keeps explicit semantics"`.
    #[test]
    fn spill_default_naming_a_disk_flag_keeps_explicit_semantics() {
        assert!(requested(true, false, None));
        assert!(requested(false, true, None));
        assert!(requested(false, false, Some(0.0)));
        assert!(!requested(false, false, None));
    }

    /// Upstream: `spill_default_test.zig:68  test "spill default: the flags written match --learn-conversations and --spill-gib"`.
    #[test]
    fn spill_default_the_flags_written_match_learn_conversations_and_spill_gib() {
        let mut o = open("m");
        flags(&mut o, "/root", Shape::Conversations);
        assert_eq!(o.learn, Some("/root"));
        assert!(o.learn_conversations);
        assert_eq!(o.spill, Spill::Off);
        flags(&mut o, "/root", Shape::Spilled);
        assert_eq!(o.spill, Spill::Evicted);
    }
}
