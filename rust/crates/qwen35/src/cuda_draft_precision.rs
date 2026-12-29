//! Draft arithmetic follows a row's role and the 1.1.0 recipe, independently
//! of storage and verify capacity.
//!
//! Port of `zig/src/families/qwen3_5/cuda_draft_precision.zig` (32 lines).
//! Zig's `anytype` engine becomes the safe [`Backend`] trait: the same
//! prompt/decode dispatch, sums launch grid and per-row verify tiling.

/// A row's role in the draft recipe.
///
/// Upstream: `cuda_draft_precision.zig:2  pub const Role`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Prompt,
    Live,
    Proposal,
}

/// Upstream: `cuda_draft_precision.zig:3
/// pub const dflash_projection_prompt_cutoff`.
pub const DFLASH_PROJECTION_PROMPT_CUTOFF: usize = 16;
/// Upstream: `cuda_draft_precision.zig:4
/// pub const mtp_projection_prompt_cutoff`.
pub const MTP_PROJECTION_PROMPT_CUTOFF: usize = 16;
/// Upstream: `cuda_draft_precision.zig:5
/// pub const mtp_moe_prompt_cutoff`.
pub const MTP_MOE_PROMPT_CUTOFF: usize = 16;
/// Upstream: `cuda_draft_precision.zig:6  pub const native_rows`.
pub const NATIVE_ROWS: usize = 16;

/// Whether `rows` takes the prompt arithmetic: only a prompt role past
/// `cutoff`.
///
/// Upstream: `cuda_draft_precision.zig:8  pub fn prompt`.
#[must_use]
pub fn prompt(role: Role, rows: usize, cutoff: usize) -> bool {
    role == Role::Prompt && rows > cutoff
}

/// A projection weight's shape (`l.k`, `l.n`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layer {
    pub k: usize,
    pub n: usize,
}

/// The `e.run(e.fns.sums, ...)` launch arguments.
///
/// Upstream: `cuda_draft_precision.zig:14` `.{ x, xs, @as(c_int, @intCast(l.k)), @as(u64, 0) }`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SumsArgs {
    pub x: u64,
    pub xs: u64,
    pub k: i32,
    pub zero: u64,
}

/// The CUDA engine operations draft projections dispatch to.
///
/// Upstream: the `anytype` `e` methods of `affine`/`project`/`routed`
/// (`cuda_draft_precision.zig:12`, `:22`, `:26`).
pub trait Backend {
    type Error;
    type Experts;

    /// `e.affine.prompt(e.stream, x, l, out, rows)`.
    fn affine_prompt(
        &mut self,
        x: u64,
        l: &Layer,
        out: u64,
        rows: usize,
    ) -> Result<(), Self::Error>;

    /// `e.run(e.fns.sums, grid, block, args)`.
    fn run_sums(
        &mut self,
        grid: [usize; 3],
        block: [usize; 3],
        args: SumsArgs,
    ) -> Result<(), Self::Error>;

    /// `e.affine.verifyRows()`.
    fn affine_verify_rows(&self) -> usize;

    /// `e.affine.verify(e.stream, x, xs, l, out, rows)`.
    fn affine_verify(
        &mut self,
        x: u64,
        xs: u64,
        l: &Layer,
        out: u64,
        rows: usize,
    ) -> Result<(), Self::Error>;

    /// `e.projSums(l, x, xs, out, rows, prompt, 0)`.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors upstream projSums' arguments"
    )]
    fn proj_sums(
        &mut self,
        l: &Layer,
        x: u64,
        xs: u64,
        out: u64,
        rows: usize,
        prompt: bool,
        zero: u64,
    ) -> Result<(), Self::Error>;

    /// `e.g.hidden`.
    fn hidden(&self) -> usize;

    /// `e.routedRows(router, experts, x, out, rows, prompt, 0)`.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors upstream routedRows' arguments"
    )]
    fn routed_rows(
        &mut self,
        router: u64,
        experts: &mut Self::Experts,
        x: u64,
        out: u64,
        rows: usize,
        prompt: bool,
        zero: u64,
    ) -> Result<(), Self::Error>;
}

/// Affine draft projection: prompt arithmetic past the DFlash cutoff, else
/// the optional sums reduction and verify rows tiled by `verifyRows`.
///
/// Upstream: `cuda_draft_precision.zig:12  pub fn affine`.
///
/// # Errors
/// The backend operation's refusal.
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors upstream affine's arguments"
)]
pub fn affine<B: Backend>(
    e: &mut B,
    l: &Layer,
    x: u64,
    xs: u64,
    out: u64,
    rows: usize,
    sums: bool,
    role: Role,
) -> Result<(), B::Error> {
    if prompt(role, rows, DFLASH_PROJECTION_PROMPT_CUTOFF) {
        return e.affine_prompt(x, l, out, rows);
    }
    if sums {
        e.run_sums(
            [rows, (l.k / 64).div_ceil(64), 1],
            [64, 1, 1],
            SumsArgs {
                x,
                xs,
                k: i32::try_from(l.k).expect("layer width fits i32"),
                zero: 0,
            },
        )?;
    }
    // verify keeps decode()'s chains a row: up to eight m16 tiles a weight
    // panel on GB10.
    let tile = e.affine_verify_rows();
    assert!(tile > 0, "verify tile rows must be positive");
    let k = l.k as u64;
    let n = l.n as u64;
    let mut at = 0usize;
    while at < rows {
        let take = tile.min(rows - at);
        let offset = at as u64;
        e.affine_verify(
            x + offset * k * 2,
            xs + offset * (k / 64) * 4,
            l,
            out + offset * n * 2,
            take,
        )?;
        at += tile;
    }
    Ok(())
}

/// Draft projection: the native verify tiles unless a prompt row passes
/// `cutoff`.
///
/// Upstream: `cuda_draft_precision.zig:22  pub fn project`.
///
/// # Errors
/// The backend operation's refusal.
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors upstream project's arguments"
)]
pub fn project<B: Backend>(
    e: &mut B,
    l: &Layer,
    x: u64,
    xs: u64,
    out: u64,
    rows: usize,
    role: Role,
    cutoff: usize,
) -> Result<(), B::Error> {
    let prompt = prompt(role, rows, cutoff);
    e.proj_sums(l, x, xs, out, rows, prompt, 0)
}

/// Routed draft projection: prompt arithmetic past the MTP MoE cutoff, else
/// native 16-row slices at `hidden * 2` byte strides.
///
/// Upstream: `cuda_draft_precision.zig:26  pub fn routed`.
///
/// # Errors
/// The backend operation's refusal.
pub fn routed<B: Backend>(
    e: &mut B,
    router: u64,
    experts: &mut B::Experts,
    x: u64,
    out: u64,
    rows: usize,
    role: Role,
) -> Result<(), B::Error> {
    if prompt(role, rows, MTP_MOE_PROMPT_CUTOFF) {
        return e.routed_rows(router, experts, x, out, rows, true, 0);
    }
    let hidden = e.hidden() as u64;
    let mut at = 0usize;
    while at < rows {
        let take = NATIVE_ROWS.min(rows - at);
        let offset = at as u64 * hidden * 2;
        e.routed_rows(router, experts, x + offset, out + offset, take, false, 0)?;
        at += NATIVE_ROWS;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Debug, PartialEq, Eq)]
    enum Call {
        AffinePrompt {
            x: u64,
            out: u64,
            rows: usize,
        },
        Sums {
            grid: [usize; 3],
            block: [usize; 3],
            args: SumsArgs,
        },
        Verify {
            x: u64,
            xs: u64,
            out: u64,
            rows: usize,
        },
        Proj {
            x: u64,
            xs: u64,
            out: u64,
            rows: usize,
            prompt: bool,
            zero: u64,
        },
        Routed {
            x: u64,
            out: u64,
            rows: usize,
            prompt: bool,
            zero: u64,
        },
    }

    struct Fake {
        tile: usize,
        hidden: usize,
        calls: Vec<Call>,
    }

    impl Backend for Fake {
        type Error = ();
        type Experts = ();

        fn affine_prompt(&mut self, x: u64, _l: &Layer, out: u64, rows: usize) -> Result<(), ()> {
            self.calls.push(Call::AffinePrompt { x, out, rows });
            Ok(())
        }
        fn run_sums(
            &mut self,
            grid: [usize; 3],
            block: [usize; 3],
            args: SumsArgs,
        ) -> Result<(), ()> {
            self.calls.push(Call::Sums { grid, block, args });
            Ok(())
        }
        fn affine_verify_rows(&self) -> usize {
            self.tile
        }
        fn affine_verify(
            &mut self,
            x: u64,
            xs: u64,
            _l: &Layer,
            out: u64,
            rows: usize,
        ) -> Result<(), ()> {
            self.calls.push(Call::Verify { x, xs, out, rows });
            Ok(())
        }
        fn proj_sums(
            &mut self,
            _l: &Layer,
            x: u64,
            xs: u64,
            out: u64,
            rows: usize,
            prompt: bool,
            zero: u64,
        ) -> Result<(), ()> {
            self.calls.push(Call::Proj {
                x,
                xs,
                out,
                rows,
                prompt,
                zero,
            });
            Ok(())
        }
        fn hidden(&self) -> usize {
            self.hidden
        }
        fn routed_rows(
            &mut self,
            _router: u64,
            _experts: &mut (),
            x: u64,
            out: u64,
            rows: usize,
            prompt: bool,
            zero: u64,
        ) -> Result<(), ()> {
            self.calls.push(Call::Routed {
                x,
                out,
                rows,
                prompt,
                zero,
            });
            Ok(())
        }
    }

    /// Mirrors the proposal cutoff guard of `cuda_draft_head_test.zig:99`
    /// ("Proposal projections never cross dflash_projection_prompt_cutoff at
    /// any pruned or unpruned row count").
    #[test]
    fn proposal_projections_never_cross_the_dflash_projection_prompt_cutoff() {
        for rows in 1..=128 {
            assert!(!prompt(
                Role::Proposal,
                rows,
                DFLASH_PROJECTION_PROMPT_CUTOFF
            ));
        }
        assert!(!prompt(Role::Prompt, 16, 16));
        assert!(prompt(Role::Prompt, 17, 16));
        assert!(!prompt(Role::Live, 17, 16));
    }

    /// Port-added: prompt role takes the prompt arm; decode tiles verify rows
    /// and adds the sums grid, with byte strides per row.
    #[test]
    fn affine_prompt_and_decode_dispatch() {
        let l = Layer { k: 128, n: 64 };
        let mut e = Fake {
            tile: 8,
            hidden: 0,
            calls: Vec::new(),
        };
        affine(&mut e, &l, 100, 200, 300, 17, true, Role::Prompt).unwrap();
        assert_eq!(
            e.calls,
            [Call::AffinePrompt {
                x: 100,
                out: 300,
                rows: 17
            }]
        );

        e.calls.clear();
        affine(&mut e, &l, 100, 200, 300, 17, true, Role::Live).unwrap();
        assert_eq!(
            e.calls,
            [
                Call::Sums {
                    grid: [17, 1, 1],
                    block: [64, 1, 1],
                    args: SumsArgs {
                        x: 100,
                        xs: 200,
                        k: 128,
                        zero: 0
                    }
                },
                Call::Verify {
                    x: 100,
                    xs: 200,
                    out: 300,
                    rows: 8
                },
                Call::Verify {
                    x: 100 + 8 * 128 * 2,
                    xs: 200 + 8 * 2 * 4,
                    out: 300 + 8 * 64 * 2,
                    rows: 8
                },
                Call::Verify {
                    x: 100 + 16 * 128 * 2,
                    xs: 200 + 16 * 2 * 4,
                    out: 300 + 16 * 64 * 2,
                    rows: 1
                },
            ]
        );

        // Without sums no reduction launches; the tile still slices rows.
        e.calls.clear();
        affine(&mut e, &l, 0, 0, 0, 5, false, Role::Proposal).unwrap();
        assert_eq!(
            e.calls,
            [Call::Verify {
                x: 0,
                xs: 0,
                out: 0,
                rows: 5
            }]
        );
        assert_eq!(1, (l.k / 64).div_ceil(64));
        let l640 = Layer { k: 640, n: 1 };
        assert_eq!(1, (l640.k / 64).div_ceil(64));
        let l8192 = Layer { k: 8192, n: 1 };
        assert_eq!(2, (l8192.k / 64).div_ceil(64));
    }

    /// Port-added: project forwards the cutoff decision; routed uses prompt
    /// past the MoE cutoff and 16-row hidden-stride slices otherwise.
    #[test]
    fn project_and_routed_dispatch() {
        let l = Layer { k: 64, n: 16 };
        let mut e = Fake {
            tile: 4,
            hidden: 32,
            calls: Vec::new(),
        };
        project(
            &mut e,
            &l,
            1,
            2,
            3,
            17,
            Role::Prompt,
            MTP_PROJECTION_PROMPT_CUTOFF,
        )
        .unwrap();
        project(
            &mut e,
            &l,
            1,
            2,
            3,
            16,
            Role::Live,
            MTP_PROJECTION_PROMPT_CUTOFF,
        )
        .unwrap();
        assert_eq!(
            e.calls,
            [
                Call::Proj {
                    x: 1,
                    xs: 2,
                    out: 3,
                    rows: 17,
                    prompt: true,
                    zero: 0
                },
                Call::Proj {
                    x: 1,
                    xs: 2,
                    out: 3,
                    rows: 16,
                    prompt: false,
                    zero: 0
                },
            ]
        );

        e.calls.clear();
        routed(&mut e, 9, &mut (), 10, 20, 17, Role::Prompt).unwrap();
        assert_eq!(
            e.calls,
            [Call::Routed {
                x: 10,
                out: 20,
                rows: 17,
                prompt: true,
                zero: 0
            }]
        );
        e.calls.clear();
        routed(&mut e, 9, &mut (), 10, 20, 33, Role::Proposal).unwrap();
        let stride = 16u64 * 32 * 2;
        assert_eq!(
            e.calls,
            [
                Call::Routed {
                    x: 10,
                    out: 20,
                    rows: 16,
                    prompt: false,
                    zero: 0
                },
                Call::Routed {
                    x: 10 + stride,
                    out: 20 + stride,
                    rows: 16,
                    prompt: false,
                    zero: 0
                },
                Call::Routed {
                    x: 10 + 2 * stride,
                    out: 20 + 2 * stride,
                    rows: 1,
                    prompt: false,
                    zero: 0
                },
            ]
        );
    }
}
