//! `--drafter` on the CUDA host: which families serve as they loaded, which
//! refuse, and the `MtpDepthZero` hand-back before a drafter is attached.
//!
//! Port of `zig/src/native/cuda_drafted.zig`'s host policy (`wrap`, lines
//! 10-123): the pure selection matrix and refusal words. The live `Drafted`
//! attachment, `first_rows`, `stream_bytes` and reserve-time pricing ride the
//! CUDA family runtime layer (see the port notes).

use tensorfold_engine::open::Open;
use tensorfold_engine::{DraftNamed, DraftSources};

/// A loaded family's declarations as `wrap` reads them.
pub trait DrafterFamily {
    const MODEL_TYPE: &'static str;
    /// The family's `Options` carries a `drafter` field and it loads its own
    /// drafter (GLM's DFlash2).
    const OPTIONS_HAS_DRAFTER: bool = false;
    /// The family declares `openDrafter`.
    const HAS_OPEN_DRAFTER: bool = false;
}

/// The loaded engine's fields `wrap` reads before any drafter opens.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Loaded {
    pub stream_bytes: usize,
    pub draft_kind: Option<&'static str>,
}

/// What the host serves: as loaded, or wrapped with a drafter in front.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Served {
    pub stream_bytes: usize,
    /// Whether a drafter was attached in front of the family backend.
    pub held: bool,
    pub source: Option<DraftNamed>,
}

/// A successful `openDrafter` call's result class (the live open stays in the
/// family layer).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OpenedDrafter {
    /// The family's `openDrafter` was called and returned a drafter (kind, prepared).
    #[default]
    Attached,
    /// The family returned `error.MtpDepthZero`: serve as loaded.
    MtpDepthZero,
}

/// The host's decision before attaching: as loaded, refused (with `problem`),
/// or a drafter should be opened.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Decision {
    AsLoaded(Served),
    Refused(String),
    /// The family opens the drafter; its source name is the supplied name or the directory.
    Open(String),
}

/// The pre-open half of `wrap`: the loaded source line, the drafter flags and
/// the family's own-drafter/no-drafter split.
///
/// Upstream: `cuda_drafted.zig:52  pub fn wrap` up to `F.openDrafter`.
#[must_use]
pub fn decide<F: DrafterFamily>(loaded: Loaded, o: &Open<'_>) -> Decision {
    let served = Served {
        stream_bytes: loaded.stream_bytes,
        held: false,
        source: loaded.draft_kind.map(|kind| DraftNamed {
            kind: kind.to_string(),
            name: o.drafter_name.or(o.drafter).unwrap_or("").to_string(),
        }),
    };
    let Some(dir) = o.drafter else {
        return Decision::AsLoaded(served);
    };
    if !o.drafts {
        return Decision::AsLoaded(served);
    }
    if !F::HAS_OPEN_DRAFTER {
        // a family that loads its drafter itself from its options (GLM's DFlash2) serves as it loaded
        if F::OPTIONS_HAS_DRAFTER {
            return Decision::AsLoaded(served);
        }
        return Decision::Refused(format!(
            "--drafter: {} checkpoints load no draft model on CUDA",
            F::MODEL_TYPE
        ));
    }
    // the family opens the drafter; the host records its source under the
    // supplied name or the directory (the opened kind replaces this on success)
    Decision::Open(o.drafter_name.unwrap_or(dir).to_string())
}

/// Apply an `openDrafter` result: `MtpDepthZero` hands back the as-loaded
/// serving, an attached drafter takes the opened kind and marks `held`.
///
/// Upstream: `cuda_drafted.zig:71  pub fn wrap`'s `catch`/`source`/`held`.
pub fn after_open<F: DrafterFamily>(
    decision: Decision,
    opened: Option<OpenedDrafter>,
    opened_kind: Option<&str>,
) -> Result<Served, String> {
    match decision {
        Decision::AsLoaded(s) => Ok(s),
        Decision::Refused(why) => Err(why),
        Decision::Open(name) => match opened {
            Some(OpenedDrafter::MtpDepthZero) => Ok(Served::default()),
            Some(OpenedDrafter::Attached) => Ok(Served {
                stream_bytes: 0,
                held: true,
                source: Some(DraftNamed {
                    kind: opened_kind.unwrap_or("").to_string(),
                    name,
                }),
            }),
            None => Ok(Served::default()),
        },
    }
}

/// The source line a served wrapper advertises (`served.source`).
#[must_use]
pub fn draft_sources(served: &Served) -> DraftSources {
    DraftSources { drafter: served.source.clone(), ..DraftSources::default() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    struct GlmFlash;
    impl DrafterFamily for GlmFlash {
        const MODEL_TYPE: &'static str = "glm5_next";
        const OPTIONS_HAS_DRAFTER: bool = true;
    }
    struct Plain;
    impl DrafterFamily for Plain {
        const MODEL_TYPE: &'static str = "plain";
    }
    struct OpenDrafterFamily;
    impl DrafterFamily for OpenDrafterFamily {
        const MODEL_TYPE: &'static str = "test";
        const HAS_OPEN_DRAFTER: bool = true;
    }

    fn open<'a>(dir: &'a str, model_type: &'a str) -> Open<'a> {
        Open::new(Path::new(dir), model_type)
    }

    /// Mirrors `cuda_drafted.zig` "--drafter: a family that loads its own drafter (GLM's DFlash2) serves as it loaded, and one with neither refuses".
    #[test]
    fn drafter_a_family_that_loads_its_own_drafter_serves_as_it_loaded_and_one_with_neither_refuses() {
        let loaded = Loaded { stream_bytes: 7, draft_kind: Some("DFlash2") };
        let mut o = open("glm", "glm5_next");
        o.drafter = Some("cache/dflash2");
        o.drafter_name = Some("example/DFlash2");
        let served = match decide::<GlmFlash>(loaded, &o) {
            Decision::AsLoaded(s) => s,
            other => panic!("unexpected {other:?}"),
        };
        assert!(!served.held && served.stream_bytes == 7);
        let source = served.source.as_ref().expect("source");
        assert_eq!(source.kind, "DFlash2");
        assert_eq!(source.name, "example/DFlash2");
        let mut plain_o = open("plain", "plain");
        plain_o.drafter = Some("cache/dflash2");
        let decision = decide::<Plain>(loaded, &plain_o);
        assert_eq!(
            decision,
            Decision::Refused("--drafter: plain checkpoints load no draft model on CUDA".into())
        );
    }

    /// Mirrors `cuda_drafted.zig` "--mtp-drafts 0 reaches drafter selection so an MTP refusal does not suppress other drafter kinds".
    #[test]
    fn mtp_drafts_0_reaches_drafter_selection_so_an_mtp_refusal_does_not_suppress_other_drafter_kinds() {
        let loaded = Loaded { stream_bytes: 0, draft_kind: None };
        let mut o = open("target", "test");
        o.drafter = Some("target");
        o.mtp_drafts = Some(0);
        let decision = decide::<OpenDrafterFamily>(loaded, &o);
        assert_eq!(decision, Decision::Open("target".into()));
        let served = after_open::<OpenDrafterFamily>(decision, Some(OpenedDrafter::MtpDepthZero), None)
            .expect("served");
        assert!(!served.held);
        // an attached drafter advertises its kind and the given name or directory
        let mut o2 = open("target", "test");
        o2.drafter = Some("cache/drafter");
        let decision = decide::<OpenDrafterFamily>(loaded, &o2);
        let served = after_open::<OpenDrafterFamily>(decision, Some(OpenedDrafter::Attached), Some("DFlash2"))
            .expect("served");
        assert!(served.held);
        let src = served.source.as_ref().unwrap();
        assert_eq!(src.kind, "DFlash2");
        assert_eq!(src.name, "cache/drafter");
        assert_eq!(draft_sources(&served).drafter.unwrap().kind, "DFlash2");
        // --no-drafts serves as loaded
        let mut off = open("target", "test");
        off.drafter = Some("cache/drafter");
        off.drafts = false;
        assert!(matches!(decide::<OpenDrafterFamily>(loaded, &off), Decision::AsLoaded(_)));
    }
}
