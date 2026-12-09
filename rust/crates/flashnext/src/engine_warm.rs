//! Every kernel a checkpoint's widths need, compiled at load: a compile
//! failure refuses the load, not a request.
//!
//! Port of `zig/src/families/flashnext/engine_warm.zig`'s warm walks (`role`,
//! `hc`, `mtpHc`, `experts`, `lane`). `all` waits on the model's warm-path
//! width fields (the runtime model, ADR-036); the FSR stream's pool is not
//! ported, so the warm path compiles the un-slotted kernels.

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lane_w::Product;
    use crate::replay::{Site, Variant};
    use std::rc::Rc;
    use tensorfold_metal::{Gpu, Library};

    /// The warm walks on a real device: a role compiled at both of a
    /// hyper-connection's widths and a lane compiled at both row tilings.
    #[test]
    fn the_warm_walks_compile_a_roles_widths_and_a_lanes_tilings() {
        let Some(gpu) = Gpu::open() else {
            return;
        };
        let mut r = Run::init(gpu);
        let probe = r#"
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
            probe,
            tensorfold_metal::library::CompileOptions::mlx(),
        )
        .unwrap();
        let pipe = lib.pipeline(r.device(), "warm_probe", false).unwrap();
        let v = Rc::new(Variant {
            inputs: vec![],
            outputs: vec![],
            meta: vec![],
            pipe,
            file: String::new(),
            name: "warm_probe".to_owned(),
            text: probe.to_owned(),
        });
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
}
