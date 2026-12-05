//! GLM-5.3-Flash's MoE block on a decode window: shared expert, route,
//! routed experts, combine.
//!
//! Port of `zig/src/families/glm/moe.zig` (178 lines).

use tensorfold_core::moe_route;
use tensorfold_metal::Encoder;

use crate::forward::{self, bind, on, shape, size, Ctx};
use crate::state::MAX_ROWS;
use crate::weights::{Moe, Ref};

/// The MoE block (shared expert, route, routed experts, combine); expert
/// parallel: this Mac's experts, sent, the peer's received.
///
/// Upstream: moe.zig:18  moe.
pub fn moe(x: &mut Ctx<'_>, e: &Encoder, w: &Moe<'_>, x_in: Ref<'_>, rows: u32) {
    assert!(rows as usize <= MAX_ROWS);
    let c = x.c;
    let k = x.k;
    let sc = x.sc;
    let top = c.topk;
    let s = x.skip;
    if let Some(ep) = x.ep {
        if c.by_rows() {
            // every expert's half on each Mac: both compute every pick, then swap their sums
            if s & forward::Class::EXCHANGE == 0 && on(x, "x_locpost") {
                ep.begin();
            }
            if s & forward::Class::ROUTE == 0 {
                route(x, e, w, x_in, rows);
            }
            if s & forward::Class::ROUTED == 0 {
                half_experts(x, e, w, x_in, rows);
            }
            if s & forward::Class::EXCHANGE == 0 && on(x, "x_locpost") {
                ep.send_rows(e, sc.yp, sc.wts, rows); // with its begin
            }
            if s & forward::Class::SHARED == 0 {
                experts(x, e, w, x_in, rows, 1, [sc.none; 3]);
            }
            if s & forward::Class::EXCHANGE == 0 {
                ep.receive_rows(e, sc.ys, sc.branch, rows);
            }
            return;
        }
        if s & forward::Class::EXCHANGE == 0 && on(x, "x_locpost") {
            ep.begin();
        }
        if s & forward::Class::ROUTE == 0 {
            route(x, e, w, x_in, rows);
        }
        if !x.fused_route && s & forward::Class::EXCHANGE == 0 && on(x, "x_locpost") {
            ep.localize(e, sc.pick, sc.uids, sc.umem, sc.ucount, rows);
        }
        if s & forward::Class::ROUTED == 0 {
            let group = ep.group();
            experts(x, e, w, x_in, rows, 2, group);
        }
        if s & forward::Class::EXCHANGE == 0 {
            let pack = on(x, "x_pack") && on(x, "x_locpost");
            let post = on(x, "x_locpost");
            ep.send(e, sc.ye, rows, pack, post);
        }
        if s & forward::Class::SHARED == 0 {
            experts(x, e, w, x_in, rows, 1, [sc.none; 3]);
        }
        if s & forward::Class::EXCHANGE == 0 && on(x, "x_unpack") {
            ep.receive(e, sc.ye, rows);
        }
    } else if s & (forward::Class::SHARED | forward::Class::ROUTED) == 0
        && on(x, "e_gateup")
        && on(x, "e_down")
        && on(x, "s_gateup")
        && on(x, "s_down")
    {
        if s & forward::Class::ROUTE == 0 {
            route(x, e, w, x_in, rows);
        }
        both(x, e, w, x_in, rows); // the shared expert as the gathers' last slot: two launches fewer
        if s & forward::Class::COMBINE != 0 || !on(x, "combine") {
            return;
        }
        e.set_pipeline(&k.combine_0);
        bind(e, 0, &[sc.ye, sc.ye, sc.wts]);
        shape(e, 3, &[rows, top]);
        bind(e, 4, &[sc.branch]);
        e.dispatch(
            size(rows as usize * c.hidden as usize, 1, 1),
            size(256, 1, 1),
        );
        return;
    } else {
        if s & forward::Class::SHARED == 0 {
            experts(x, e, w, x_in, rows, 1, [sc.none; 3]);
        }
        if s & forward::Class::ROUTE == 0 {
            route(x, e, w, x_in, rows);
        }
        if s & forward::Class::ROUTED == 0 {
            experts(x, e, w, x_in, rows, 2, [sc.uids, sc.umem, sc.ucount]);
        }
    }
    if s & forward::Class::COMBINE != 0 || !on(x, "combine") {
        return;
    }
    e.set_pipeline(&k.moe_combine);
    bind(e, 0, &[sc.ys, sc.ye, sc.wts]);
    shape(e, 3, &[rows, top]);
    bind(e, 4, &[sc.branch]);
    e.dispatch(
        size(rows as usize * c.hidden as usize, 1, 1),
        size(256, 1, 1),
    );
}

/// The router's fp32 logits and the route: picks, weights and the window's
/// unique experts with their members.
///
/// Upstream: moe.zig:66  route.
fn route(x: &Ctx<'_>, e: &Encoder, w: &Moe<'_>, x_in: Ref<'_>, rows: u32) {
    let c = x.c;
    let k = x.k;
    let sc = x.sc;
    if x.fused_route {
        if on(x, "r_router") {
            moe_route::logits(e, &k.route_logits, crate::kernels::ROUTE_SHAPE, x_in, w.router, sc.logits_r, rows);
        }
        if !on(x, "r_topk") {
            return;
        }
        if let Some(ep) = x.ep {
            if !c.by_rows() {
                let out = ep.outputs(sc.pick, sc.wts);
                moe_route::select(e, &k.route_select, sc.logits_r, w.bias, c.routed_scale, rows, [0, c.experts], &out);
                return;
            }
        }
        let rl = sc.rl;
        let t: usize = c.topk as usize * MAX_ROWS * 4;
        let out = moe_route::Outputs {
            pick: sc.pick,
            wts: sc.wts,
            ids: sc.uids,
            members: sc.umem,
            count: sc.ucount,
            mine: rl.at(0),
            theirs: rl.at(t),
            counts: rl.at(2 * t),
            word: rl.at(2 * t + 64),
        };
        moe_route::select(e, &k.route_select, sc.logits_r, w.bias, c.routed_scale, rows, [0, c.experts], &out);
        return;
    }
    if on(x, "r_cast") {
        e.set_pipeline(&k.cast_f32);
        bind(e, 0, &[x_in, sc.xf]);
        let n = rows * c.hidden;
        e.set_value(&n, 2);
        e.dispatch(
            size(rows as usize * c.hidden as usize, 1, 1),
            size(256, 1, 1),
        );
    }
    if on(x, "r_router") {
        e.set_pipeline(&k.router[rows as usize - 1]);
        bind(e, 0, &[sc.xf, w.router, sc.logits_r]);
        e.dispatch(
            size(1024 * c.experts as usize / 16, 1, 1),
            size(1024, 1, 1),
        );
    }
    if !on(x, "r_topk") {
        return;
    }
    e.set_pipeline(&k.moe_route);
    bind(e, 0, &[sc.logits_r]);
    shape(e, 1, &[rows, c.experts]);
    bind(e, 2, &[w.bias]);
    e.set_value(&c.routed_scale, 3);
    bind(e, 4, &[sc.pick, sc.wts, sc.uids, sc.umem, sc.ucount]);
    e.dispatch(size(512, 1, 1), size(512, 1, 1));
}

/// Part 1: the shared expert into `ys`; part 2: the routed experts of
/// `group` (unique ids, members, count) into `ye`.
///
/// Upstream: moe.zig:100  experts.
fn experts(x: &Ctx<'_>, e: &Encoder, w: &Moe<'_>, x_in: Ref<'_>, rows: u32, part: u32, group: [Ref<'_>; 3]) {
    let c = x.c;
    let k = x.k;
    let sc = x.sc;
    let d = c.hidden;
    let n = c.moe_inter;
    let zs: u32 = if part == 1 { 1 } else { rows * c.topk };
    let slots: u32 = if part == 1 { 1 } else { c.topk };
    let act = if part == 1 { sc.acts } else { sc.act };
    if if part == 1 { on(x, "s_gateup") } else { on(x, "e_gateup") } {
        gate_up(x, e, w, x_in, rows, part, group, zs, act);
    }
    if !(if part == 1 { on(x, "s_down") } else { on(x, "e_down") }) {
        return;
    }
    e.set_pipeline(if part == 1 { &k.shared_down } else { &k.moe_down_2 });
    bind(e, 0, &[act]);
    shape(e, 1, &[rows, slots, n]);
    bind(
        e,
        2,
        &[
            w.down.w,
            w.down.s,
            w.down.b,
            w.sh_down.w,
            w.sh_down.s,
            w.sh_down.b,
            group[0],
            group[1],
            group[2],
            if part == 1 { sc.ys } else { sc.ye },
        ],
    );
    // the shared expert: an output a simdgroup
    e.dispatch(
        size(32 * rows as usize, if part == 1 { d as usize } else { d as usize / 4 }, zs as usize),
        size(32 * rows as usize, 1, 1),
    );
}

/// The routed experts and the shared one (slot topk: grid z past the
/// routed ids, the kernels' last) into `act` and `ye`.
///
/// Upstream: moe.zig:119  both.
fn both(x: &Ctx<'_>, e: &Encoder, w: &Moe<'_>, x_in: Ref<'_>, rows: u32) {
    let c = x.c;
    let k = x.k;
    let sc = x.sc;
    let d = c.hidden;
    let n = c.moe_inter;
    let zs: u32 = rows * c.topk + 1; // the routed ids' slots, then the shared expert's
    let rps: u32 = if rows == 1 { 2 } else { 4 }; // one row: two outputs a simdgroup, more reads in flight (the same sums)
    e.set_pipeline(if rows == 1 { &k.moe_gateup_0_one } else { &k.moe_gateup_0 });
    bind(e, 0, &[x_in]);
    shape(e, 1, &[rows, d]);
    bind(
        e,
        2,
        &[
            w.gate.w,
            w.gate.s,
            w.gate.b,
            w.up.w,
            w.up.s,
            w.up.b,
            w.sh_gate_up.w,
            w.sh_gate_up.s,
            w.sh_gate_up.b,
            sc.uids,
            sc.umem,
            sc.ucount,
        ],
    );
    e.set_value(&c.swiglu_limit, 14);
    bind(e, 15, &[sc.act]);
    e.dispatch(
        size(32 * rows as usize, (n / rps) as usize, zs as usize),
        size(32 * rows as usize, 1, 1),
    );
    e.set_pipeline(if rows == 1 { &k.moe_down_0_one } else { &k.moe_down_0 });
    bind(e, 0, &[sc.act]);
    shape(e, 1, &[rows, c.topk + 1, n]);
    bind(
        e,
        2,
        &[
            w.down.w,
            w.down.s,
            w.down.b,
            w.sh_down.w,
            w.sh_down.s,
            w.sh_down.b,
            sc.uids,
            sc.umem,
            sc.ucount,
            sc.ye,
        ],
    );
    e.dispatch(
        size(32 * rows as usize, (d / rps) as usize, zs as usize),
        size(32 * rows as usize, 1, 1),
    );
}

/// By rows: every routed pick's half (this Mac's intermediate rows), down's
/// fp32 partials into `yp`.
///
/// Upstream: moe.zig:142  halfExperts.
fn half_experts(x: &Ctx<'_>, e: &Encoder, w: &Moe<'_>, x_in: Ref<'_>, rows: u32) {
    let c = x.c;
    let k = x.k;
    let sc = x.sc;
    let d = c.hidden;
    let n: u32 = c.inter[1] - c.inter[0];
    let zs: u32 = rows * c.topk;
    if on(x, "e_gateup") {
        e.set_pipeline(&k.moe_gateup_2h);
        bind(e, 0, &[x_in]);
        shape(e, 1, &[rows, d]);
        bind(
            e,
            2,
            &[
                w.gate.w,
                w.gate.s,
                w.gate.b,
                w.up.w,
                w.up.s,
                w.up.b,
                w.sh_gate_up.w,
                w.sh_gate_up.s,
                w.sh_gate_up.b,
                sc.uids,
                sc.umem,
                sc.ucount,
            ],
        );
        e.set_value(&c.swiglu_limit, 14);
        bind(e, 15, &[sc.act]);
        e.dispatch(
            size(32 * rows as usize, (n / 4) as usize, zs as usize),
            size(32 * rows as usize, 1, 1),
        );
    }
    if !on(x, "e_down") {
        return;
    }
    e.set_pipeline(&k.moe_down_2h);
    bind(e, 0, &[sc.act]);
    shape(e, 1, &[rows, c.topk, n]);
    bind(
        e,
        2,
        &[
            w.down.w,
            w.down.s,
            w.down.b,
            w.sh_down.w,
            w.sh_down.s,
            w.sh_down.b,
            sc.uids,
            sc.umem,
            sc.ucount,
            sc.yp,
        ],
    );
    e.dispatch(
        size(32 * rows as usize, (d / 4) as usize, zs as usize),
        size(32 * rows as usize, 1, 1),
    );
}

/// Upstream: moe.zig:166  gateUp.
#[allow(clippy::too_many_arguments)] // upstream's shape
fn gate_up(x: &Ctx<'_>, e: &Encoder, w: &Moe<'_>, x_in: Ref<'_>, rows: u32, part: u32, group: [Ref<'_>; 3], zs: u32, act: Ref<'_>) {
    let c = x.c;
    let k = x.k;
    let d = c.hidden;
    let n = c.moe_inter;
    e.set_pipeline(if part == 1 { &k.shared_gateup } else { &k.moe_gateup_2 });
    bind(e, 0, &[x_in]);
    shape(e, 1, &[rows, d]);
    bind(
        e,
        2,
        &[
            w.gate.w,
            w.gate.s,
            w.gate.b,
            w.up.w,
            w.up.s,
            w.up.b,
            w.sh_gate_up.w,
            w.sh_gate_up.s,
            w.sh_gate_up.b,
            group[0],
            group[1],
            group[2],
        ],
    );
    e.set_value(&c.swiglu_limit, 14);
    bind(e, 15, &[act]);
    e.dispatch(
        size(32 * rows as usize, if part == 1 { n as usize } else { (n / 4) as usize }, zs as usize),
        size(32 * rows as usize, 1, 1),
    );
}
