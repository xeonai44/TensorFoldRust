//! The prompt allocation sizes, shared by construction and preflight without a
//! device.
//!
//! Port of `zig/src/families/flashnext/prompt_memory.zig` (160 lines).

use crate::shape::{Shape, FLASHNEXT_125B};

pub const TRAINED: usize = 262_144;
pub const D: u64 = 2560;
pub const WIDE: u64 = 4 * D;
pub const PLE_TAIL: u64 = 9;
pub const PMAX: u64 = 8192;
pub const CS_ROW: u64 = 3 * WIDE * 2;
const R: u64 = PMAX;

/// Upstream: `prompt_memory.zig:12  pub const Sizes`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sizes {
    pub ids: u64,
    pub pids: u64,
    pub h: [u64; 2],
    pub ssp: u64,
    pub normed: u64,
    pub dn: u64,
    pub hact: u64,
    pub inj_a: u64,
    pub inj_m: u64,
    pub up: u64,
    pub mixed: u64,
    pub p: u64,
    pub gout: u64,
    pub branch: u64,
    pub cso: u64,
    pub q: u64,
    pub kout: u64,
    pub iq: u64,
    pub po: u64,
    pub pm: u64,
    pub aout: u64,
    pub pos: u64,
    pub pos3: u64,
    pub nk: u64,
    pub zeros: u64,
    pub kvmeta: u64,
    pub lg: u64,
    pub pick: u64,
    pub wts: u64,
    pub cnt: u64,
    pub off: u64,
    pub cur: u64,
    pub row_of: u64,
    pub xs: u64,
    pub g: u64,
    pub u: u64,
    pub a: u64,
    pub ds: u64,
    pub sg: u64,
    pub su: u64,
    pub sa: u64,
    pub ydown: u64,
    pub emb: u64,
    pub kvp: u64,
    pub gated: u64,
    pub hout: u64,
    pub cin: u64,
    pub rows: u64,
    pub part: u64,
    pub qn: u64,
    pub kn: u64,
    pub v: u64,
    pub gg: u64,
    pub beta: u64,
    pub ys: u64,
    pub mids: u64,
    pub n_add: u64,
}

/// Upstream: `prompt_memory.zig:72  pub fn sizesFor`.
pub fn sizes_for(s: Shape) -> Sizes {
    let wide: u64 = s.wide() as u64;
    let hidden: u64 = s.hidden as u64;
    let topk: u64 = s.topk as u64;
    let experts: u64 = s.experts as u64;
    let router_rows: u64 = s.router_rows() as u64;
    let key: u64 = s.key_width() as u64;
    let value: u64 = s.value_width() as u64;
    let attn: u64 = s.attn_width() as u64;
    let expert_width: u64 = s.expert_width as u64;
    let shared_width: u64 = s.shared_width as u64;
    Sizes {
        ids: R * 4,
        pids: R * s.ngram_total_heads() as u64 * 4,
        h: [R * wide * 2, R * wide * 2],
        ssp: R * s.ssp_tiles() as u64 * s.hc_count as u64 * 4,
        normed: R * wide * 2,
        dn: R * s.hc_down_width() as u64 * 2,
        hact: R * s.hc_lowrank as u64 * 2,
        inj_a: R * s.hc_count as u64 * 2,
        inj_m: R * s.hc_count as u64 * 2,
        up: R * wide * 2,
        mixed: R * hidden * 2,
        p: R * s.gdn_proj_width() as u64 * 2,
        gout: R * value * 2,
        branch: R * hidden * 2,
        cso: s.cs_row_bytes() as u64,
        q: R * attn * 2,
        kout: R * s.kv_width() as u64 * 2,
        iq: R * s.index_heads as u64 * s.index_dim as u64 * 2,
        po: 64,
        pm: 64,
        aout: R * attn * 2,
        pos: R * 4,
        pos3: R * 12,
        nk: R * 4,
        zeros: R * 4,
        kvmeta: 16,
        lg: R * router_rows * 4,
        pick: R * topk * 4,
        wts: R * topk * 4,
        cnt: experts * 4,
        off: router_rows * 4,
        cur: experts * 4,
        row_of: R * topk * 4,
        xs: R * topk * hidden * 2,
        g: R * topk * expert_width * 2,
        u: R * topk * expert_width * 2,
        a: R * topk * expert_width * 2,
        ds: R * topk * hidden * 2,
        sg: R * shared_width * 2,
        su: R * shared_width * 2,
        sa: R * shared_width * 2,
        ydown: R * s.expert_slots() as u64 * hidden * 2,
        emb: R * hidden * 2,
        kvp: R * s.ple_kvp_width() as u64 * 2,
        gated: R * wide * 2,
        hout: R * wide * 2,
        cin: (PLE_TAIL + R) * wide * 2,
        rows: 16,
        part: 8 * R * s.hc_down_width() as u64 * 4,
        qn: R * key * 4,
        kn: R * key * 4,
        v: R * value * 4,
        gg: R * s.value_heads as u64 * 4,
        beta: R * s.value_heads as u64 * 4,
        ys: R * value * 4,
        mids: R * 4,
        n_add: 16,
    }
}

impl Sizes {
    fn bytes(&self) -> u64 {
        let values = [
            self.ids,
            self.pids,
            self.h[0],
            self.h[1],
            self.ssp,
            self.normed,
            self.dn,
            self.hact,
            self.inj_a,
            self.inj_m,
            self.up,
            self.mixed,
            self.p,
            self.gout,
            self.branch,
            self.cso,
            self.q,
            self.kout,
            self.iq,
            self.po,
            self.pm,
            self.aout,
            self.pos,
            self.pos3,
            self.nk,
            self.zeros,
            self.kvmeta,
            self.lg,
            self.pick,
            self.wts,
            self.cnt,
            self.off,
            self.cur,
            self.row_of,
            self.xs,
            self.g,
            self.u,
            self.a,
            self.ds,
            self.sg,
            self.su,
            self.sa,
            self.ydown,
            self.emb,
            self.kvp,
            self.gated,
            self.hout,
            self.cin,
            self.rows,
            self.part,
            self.qn,
            self.kn,
            self.v,
            self.gg,
            self.beta,
            self.ys,
            self.mids,
            self.n_add,
        ];
        values.into_iter().map(|v| v.max(64)).sum()
    }
}

/// Upstream: `prompt_memory.zig:144  pub const sizes`.
pub fn sizes() -> Sizes {
    sizes_for(FLASHNEXT_125B)
}

/// Upstream: `prompt_memory.zig:146  pub fn bytesFor`.
pub fn bytes_for(s: Shape) -> u64 {
    sizes_for(s).bytes()
}

/// Upstream: `prompt_memory.zig:158  pub fn bytes`.
pub fn bytes() -> u64 {
    bytes_for(FLASHNEXT_125B)
}
