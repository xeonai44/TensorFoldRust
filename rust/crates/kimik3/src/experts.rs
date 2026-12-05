//! Routed experts behind one interface: this node runs the experts it
//! owns; the cluster layer adds the rest.
//!
//! Port of `zig/src/families/kimi_k3/experts.zig` (52 lines) — the MoE
//! call and the local half. macOS-gated.

#![cfg(target_os = "macos")]

use tensorfold_metal::{Buffer, Encoder};

use crate::config::Config;
use crate::kernels::{self, XpArgs};
use crate::round::Scratch;

/// The MoE layer's call: from `sc.lat` (latent rows), `sc.tids` and
/// `sc.tw` (routes), write `sc.ysum` (bf16 latent sum) — the port's trait
/// standing for upstream's vtable (upstream experts.zig:8  Experts).
pub trait Experts {
    fn run(&mut self, e: &Encoder<'_>, table: &Buffer, sc: &mut Scratch) -> Result<(), crate::store::Error>;
}

/// Experts [first, last) on this GPU (whole canonical groups of
/// experts/8): plan by expert, gate|up, down, combine (upstream
/// experts.zig:13  Local).
pub struct Local<'a> {
    pub k: &'a crate::kernels::Kernels,
    pub c: &'a Config,
    pub first: u32,
    pub last: u32,
    /// fp32 partial sums of a node's expert groups (the cluster adds them
    /// in the groups' tree); bf16 when alone.
    pub partial: Option<Buffer>,
}

impl<'a> Local<'a> {
    pub fn all(k: &'a crate::kernels::Kernels, c: &'a Config) -> Local<'a> {
        Local { k, c, first: 0, last: c.experts, partial: None }
    }

    fn run_impl(
        &mut self,
        e: &Encoder<'_>,
        table: &Buffer,
        sc: &mut Scratch,
    ) -> Result<(), crate::store::Error> {
        let c = self.c;
        let pairs = sc.rows * c.topk;
        self.k.plan(
            e,
            &sc.ref_of(&sc.tids),
            &sc.ref_of(&sc.slots),
            &sc.ref_of(&sc.nslots),
            &sc.ref_of(&sc.pairs),
            &sc.ref_of(&sc.where_),
            &kernels::PlanArgs {
                pairs,
                experts: c.experts,
                first: self.first,
                last: self.last,
            },
        );
        let max_slots = (self.last - self.first).min(pairs);
        let many = sc.rows > 1;
        let up = XpArgs {
            k: c.latent,
            n: c.moe_inter,
            topk: c.topk,
            rows_max: sc.rows,
            beta: c.situ_beta,
            lin: c.situ_linear,
        };
        self.k.experts(
            e,
            false,
            &sc.ref_of(&sc.lat),
            &crate::store::Ref { buf: table.clone(), off: 0 },
            &sc.ref_of(&sc.slots),
            &sc.ref_of(&sc.nslots),
            &sc.ref_of(&sc.pairs),
            &sc.ref_of(&sc.act),
            many,
            max_slots,
            &up,
        );
        let mut down = up;
        down.k = c.moe_inter;
        down.n = c.latent;
        self.k.experts(
            e,
            true,
            &sc.ref_of(&sc.act),
            &crate::store::Ref { buf: table.clone(), off: 0 },
            &sc.ref_of(&sc.slots),
            &sc.ref_of(&sc.nslots),
            &sc.ref_of(&sc.pairs),
            &sc.ref_of(&sc.xout),
            many,
            max_slots,
            &down,
        );
        let per = c.experts / 8;
        let out = match &self.partial {
            Some(p) => crate::store::Ref { buf: p.clone(), off: 0 },
            None => sc.ref_of(&sc.ysum),
        };
        self.k.combine(
            e,
            &sc.ref_of(&sc.xout),
            &sc.ref_of(&sc.where_),
            &sc.ref_of(&sc.tw),
            &out,
            &sc.ref_of(&sc.tids),
            sc.rows,
            self.partial.is_some(),
            per,
            self.first / per,
            (self.last - self.first) / per,
            &down,
        );
        Ok(())
    }
}

impl Experts for Local<'_> {
    fn run(&mut self, e: &Encoder<'_>, table: &Buffer, sc: &mut Scratch) -> Result<(), crate::store::Error> {
        self.run_impl(e, table, sc)
    }
}
