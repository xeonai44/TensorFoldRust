//! Every kernel a checkpoint's widths need, compiled at load: a compile
//! failure refuses the load, not a request.
//!
//! Port of `zig/src/families/flashnext/engine_warm.zig` (70 lines). The FSR
//! stream's pool is not ported, so the warm path compiles the un-slotted
//! kernels.

use crate::engine_widths::Experts;
use crate::lane_w::{self, PipelineError};
use crate::replay::{Hc, Lane, MAXR, Run};
use crate::variants::{self, Const, PatchedError};

/// Why a warm walk refused: the variant patch or the lane pipeline.
#[derive(Debug)]
pub enum WarmError {
    Patched(PatchedError),
    Lane(PipelineError),
}

impl std::fmt::Display for WarmError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WarmError::Patched(e) => e.fmt(f),
            WarmError::Lane(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for WarmError {}

impl From<PatchedError> for WarmError {
    fn from(e: PatchedError) -> Self {
        WarmError::Patched(e)
    }
}

impl From<PipelineError> for WarmError {
    fn from(e: PipelineError) -> Self {
        WarmError::Lane(e)
    }
}

/// `name` at every recorded row count on its kernel at `consts`, none being
/// the recorded width already compiled (engine_warm.zig:10 role).
///
/// # Errors
/// The patch or compile refusal.
pub fn role(r: &mut Run, name: &str, consts: &[Const<'_>]) -> Result<(), WarmError> {
    if consts.is_empty() {
        return Ok(());
    }
    for n in 1..=MAXR {
        if let Some(site) = r.roles.get(&format!("{name}|{n}")) {
            let v = site.v.clone();
            variants::patched(r, &v, consts, false)?;
        }
    }
    Ok(())
}

/// A hyper-connection's down and up widths at `at` (engine_warm.zig:18 hc).
///
/// # Errors
/// As [`role`].
pub fn hc(r: &mut Run, h: &Hc, at: &str) -> Result<(), WarmError> {
    let Some(w) = h.w else {
        return Ok(());
    };
    let mut c = [Const { name: "", value: 0 }; 2];
    role(
        r,
        &format!("qa_hc_down@{at}"),
        variants::width(&mut c, "BITS", "GS", Some(w[0])),
    )?;
    role(
        r,
        &format!("qa_hc_up@{at}"),
        variants::width(&mut c, "BITS", "GS", Some(w[1])),
    )
}

/// The MTP hyper-connection's widths (engine_warm.zig:25 mtpHc).
///
/// # Errors
/// As [`role`].
pub fn mtp_hc(r: &mut Run, h: &Hc, at: &str) -> Result<(), WarmError> {
    let Some(w) = h.w else {
        return Ok(());
    };
    let mut c = [Const { name: "", value: 0 }; 2];
    role(
        r,
        &format!("mtp:qa_hc_down@{at}"),
        variants::width(&mut c, "BITS", "GS", Some(w[0])),
    )?;
    role(
        r,
        &format!("mtp:qa_hc_up@{at}"),
        variants::width(&mut c, "BITS", "GS", Some(w[1])),
    )
}

/// The experts' gate/up and down widths (engine_warm.zig:32 experts).
///
/// # Errors
/// As [`role`].
pub fn experts(
    r: &mut Run,
    xw: Option<Experts>,
    gate_up: &str,
    down: &str,
) -> Result<(), WarmError> {
    let Some(w) = xw else {
        return Ok(());
    };
    let mut cg = [Const { name: "", value: 0 }; 4];
    let mut cd = [Const { name: "", value: 0 }; 4];
    role(r, gate_up, variants::four(&mut cg, w.gu))?;
    role(r, down, variants::four(&mut cd, w.down))
}

/// A lane's runs at both row tilings, 16 and 32 rows a tile
/// (engine_warm.zig:41 lane).
///
/// # Errors
/// The lane pipeline compile's refusal.
pub fn lane(r: &mut Run, l: &Lane) -> Result<(), WarmError> {
    let Some(w) = &l.w else {
        return Ok(());
    };
    let device = r.device().clone();
    for p in &w.runs {
        for tmr in [1usize, 2] {
            let _ = lane_w::pipeline(
                &device,
                &mut r.wide_pipes,
                lane_w::Spec {
                    n: p.n,
                    k: p.k,
                    bits: p.bits,
                    group: p.group,
                    tmr,
                    ld: w.n,
                    mapped: p.map.is_some(),
                    tiled: p.tiled,
                },
            )?;
        }
    }
    Ok(())
}

/// A layer's, the mixer's, head's and PLE's warm walks in model order
/// (engine_warm.zig:49 all). The port's `Model::layers` is the active set.
///
/// # Errors
/// As the walks it calls.
pub fn all(r: &mut Run, m: &crate::replay::Model) -> Result<(), WarmError> {
    for layer in &m.layers {
        hc(r, &layer.ahc, "ahc")?;
        hc(r, &layer.mhc, "mhc")?;
        if !layer.tfq3 {
            experts(
                r,
                layer.xw,
                "qa_expert_gateup@moe.gate",
                "qa_expert_down_y@moe.down",
            )?;
        }
        lane(r, &layer.proj)?;
        lane(r, &layer.out)?;
    }
    hc(r, &m.mix, "mix")?;
    for l in [&m.head, &m.ple.kv] {
        lane(r, l)?;
    }
    let mut c = [Const { name: "", value: 0 }; 2];
    role(
        r,
        "qa_embed_rows@embed",
        variants::width(&mut c, "BITS", "GS", m.embed_w),
    )?;
    role(
        r,
        "qa_ple_lookup@ple",
        variants::width(&mut c, "BITS", "GS", m.ple.w),
    )?;
    if m.has_mtp {
        mtp_hc(r, &m.mtp.ahc, "mtp.ahc")?;
        mtp_hc(r, &m.mtp.mhc, "mtp.mhc")?;
        mtp_hc(r, &m.mtp.mix, "mtp.mix")?;
        if !m.mtp.tfq3 {
            experts(
                r,
                m.mtp.xw,
                "mtp:qa_expert_gateup@mtp.moe.gate",
                "mtp:qa_expert_down_y@mtp.moe.down",
            )?;
        }
        for l in [
            &m.mtp.proj,
            &m.mtp.out,
            &m.mtp.fce,
            &m.mtp.fch,
            &m.mtp.draft,
        ] {
            lane(r, l)?;
        }
        role(
            r,
            "mtp:qa_embed_rows@embed",
            variants::width(&mut c, "BITS", "GS", m.embed_w),
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lane_w::Product;
    use crate::replay::{Site, Variant};
    use std::rc::Rc;
    use tensorfold_metal::{Gpu, Library};

    /// A variant whose kernel declares BITS/GS, so a width patch compiles.
    fn probe(r: &mut Run) -> Rc<Variant> {
        let text = r#"
#include <metal_stdlib>
using namespace metal;
[[kernel]] void warm_probe(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    constexpr int BITS = 6;
    constexpr int GS = 32;
    out[i] = float(BITS + GS);
}
"#;
        let lib = Library::from_source(
            r.device(),
            text,
            tensorfold_metal::library::CompileOptions::mlx(),
        )
        .unwrap();
        let pipe = lib.pipeline(r.device(), "warm_probe", false).unwrap();
        Rc::new(Variant {
            inputs: vec![],
            outputs: vec![],
            meta: vec![],
            pipe,
            file: String::new(),
            name: "warm_probe".to_owned(),
            text: text.to_owned(),
        })
    }

    /// The warm walks on a real device: a role compiled at both of a
    /// hyper-connection's widths and a lane compiled at both row tilings.
    #[test]
    fn the_warm_walks_compile_a_roles_widths_and_a_lanes_tilings() {
        let Some(gpu) = Gpu::open() else {
            return;
        };
        let mut r = Run::init(gpu);
        let v = probe(&mut r);
        let b = |r: &mut Run| r.buffer(64).unwrap();
        let connection = Hc {
            scale: b(&mut r),
            dw: b(&mut r),
            ds: b(&mut r),
            db: b(&mut r),
            uw: b(&mut r),
            us: b(&mut r),
            ub: b(&mut r),
            w: Some([[4, 32], [8, 64]]),
        };
        r.roles.insert(
            "qa_hc_down@ahc|1".to_owned(),
            Site {
                v: v.clone(),
                grid: (1, 1, 1),
                tg: (1, 1, 1),
            },
        );
        r.roles.insert(
            "qa_hc_up@ahc|1".to_owned(),
            Site {
                v: v.clone(),
                grid: (1, 1, 1),
                tg: (1, 1, 1),
            },
        );
        hc(&mut r, &connection, "ahc").unwrap();
        // the down at 4/32 and the up at 8/64 are two compiled variants
        assert_eq!(r.variants.len(), 2);
        assert!(r.variants.contains_key("warm_probe|BITS=4|GS=32"));
        assert!(r.variants.contains_key("warm_probe|BITS=8|GS=64"));

        let projection = Lane {
            wq: b(&mut r),
            sbt: b(&mut r),
            w: Some(lane_w::Wide {
                runs: vec![Product {
                    wq: b(&mut r),
                    sbt: b(&mut r),
                    n: 32,
                    k: 64,
                    bits: 4,
                    group: 32,
                    map: None,
                    tiled: true,
                }],
                n: 32,
            }),
        };
        lane(&mut r, &projection).unwrap();
        assert_eq!(r.wide_pipes.len(), 2);
    }

    /// `all` warms the model's widths in order: every role of a width-bearing
    /// hyper-connection compiles at that width, and the embedding and PLE
    /// lookups too.
    #[test]
    fn all_warms_a_models_roles() {
        let Some(gpu) = Gpu::open() else {
            return;
        };
        let mut r = Run::init(gpu);
        let mut m = crate::replay::test_support::dummy_model(&mut r, 1, 0);
        // the widths engine_widths::apply fills
        m.layers[0].ahc.w = Some([[4, 32], [4, 32]]);
        m.mix.w = Some([[4, 32], [4, 32]]);
        m.embed_w = Some([4, 32]);
        m.ple.w = Some([4, 32]);
        let v = probe(&mut r);
        for name in [
            "qa_hc_down@ahc",
            "qa_hc_up@ahc",
            "qa_hc_down@mix",
            "qa_hc_up@mix",
            "qa_embed_rows@embed",
            "qa_ple_lookup@ple",
        ] {
            r.roles.insert(
                format!("{name}|1"),
                Site {
                    v: v.clone(),
                    grid: (1, 1, 1),
                    tg: (1, 1, 1),
                },
            );
        }
        all(&mut r, &m).unwrap();
        // one width everywhere: one compiled variant
        assert_eq!(r.variants.len(), 1);
        assert!(r.variants.contains_key("warm_probe|BITS=4|GS=32"));
    }
}
