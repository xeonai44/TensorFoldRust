//! The MTP draft head (layer 45): enorm(embed(next)) | hnorm(h), eh_proj, a
//! plain MLA + MoE block, its norm and the LM head.
//!
//! Port of `zig/src/families/glm/mtp.zig` (76 lines).

use tensorfold_metal::Encoder;

use crate::forward::{self, Ctx};
use crate::weights::Ref;

/// `.{ .buf = a, .off = 0 }`-shaped additions — upstream's local `add`.
fn add(x: &Ctx<'_>, e: &Encoder, a: Ref<'_>, b: Ref<'_>, out: Ref<'_>, n: u32) {
    e.set_pipeline(&x.k.add);
    e.set_buffer(a.buf, a.off, 0);
    e.set_buffer(b.buf, b.off, 1);
    e.set_buffer(out.buf, out.off, 2);
    e.set_value(&n, 3);
    e.dispatch((n as u64, 1, 1), (256, 1, 1));
}

/// `rows` rows of h with their next tokens at head positions pos..: output
/// rows into m_x (pre-norm), drafts into `picks`.
///
/// Upstream: mtp.zig:18  run.
pub fn run(x: &mut Ctx<'_>, e: &Encoder, h: Ref<'_>, next: Ref<'_>, rows: u32, pos: u32, picks: Option<Ref<'_>>) {
    layer(x, e, h, next, rows, pos);
    let Some(out) = picks else {
        return; // the rows absorbed into the head's cache only, no draft
    };
    let at = (rows as usize - 1) * x.c.hidden as usize * 2;
    drafts(x, e, x.sc.m_x.at(at), 1, out);
}

/// The head's block over `rows` rows of h and their next tokens (positions
/// pos.., or each segment's): m_x, pre-norm.
///
/// Upstream: mtp.zig:25  layer.
pub fn layer(x: &mut Ctx<'_>, e: &Encoder, h: Ref<'_>, next: Ref<'_>, rows: u32, pos: u32) {
    absorb(x, e, h, next, rows, pos);
    let m_x = x.sc.m_x;
    let m_xn = x.sc.m_xn;
    finish(x, e, m_x, m_xn, rows, pos, false);
}

/// The rows' entries in the head's cache: embed, norms and eh_proj into
/// m_x, its norm into m_xn, then the key writes.
///
/// Upstream: mtp.zig:31  absorb.
pub fn absorb(x: &Ctx<'_>, e: &Encoder, h: Ref<'_>, next: Ref<'_>, rows: u32, pos: u32) {
    let c = x.c;
    let sc = x.sc;
    let d = c.hidden;
    let l = &x.w.layers[c.layers as usize];
    let m = x.w.mtp.expect("the head's weights");
    forward::embed_rows(x, e, next, sc.m_emb, rows);
    forward::rms(x, e, sc.m_emb, m.enorm, sc.m_eh, rows, d, d, 2 * d, c.eps);
    forward::rms(x, e, h, m.hnorm, sc.m_eh.at(d as usize * 2), rows, d, d, 2 * d, c.eps);
    forward::qmv(x, e, &x.k.qmv_kda_out, sc.m_eh, m.eh_proj, sc.m_x, rows);
    forward::rms(x, e, sc.m_x, l.in_norm, sc.m_xn, rows, d, d, d, c.eps);
    forward::mla_keys(x, e, c.count_kind(crate::config::Kind::Mla) as usize, mla_of(l), sc.m_xn, rows, pos);
}

/// The rest of the block for absorbed rows (`res`: m_x's, `normed`: m_xn's;
/// `gathered`: their x_proj again): m_x.
///
/// Upstream: mtp.zig:46  finish.
pub fn finish(x: &mut Ctx<'_>, e: &Encoder, res: Ref<'_>, normed: Ref<'_>, rows: u32, pos: u32, gathered: bool) {
    let c = x.c;
    let sc = x.sc;
    let d = c.hidden;
    let l = &x.w.layers[c.layers as usize];
    let mi = c.count_kind(crate::config::Kind::Mla) as usize;
    if gathered {
        // the rows' queries and indexer weights, as the absorb computed them where the rows were
        forward::qmv(x, e, &x.k.qmv_x, normed, mla_of(l).x_proj, sc.xp, rows);
        forward::index_weights(x, e, sc.xp, c.x_proj(), sc.iw, rows);
    }
    forward::mla_attend(x, e, mi, mla_of(l), rows, pos);
    add(x, e, res, sc.branch, sc.m_out, rows * d);
    forward::rms(x, e, sc.m_out, l.post_norm, sc.m_xn, rows, d, d, d, c.eps);
    // every Mac holds the MTP layer's experts whole: its MoE is one Mac's,
    // with no exchange
    let mut local = x.clone();
    local.ep = None;
    forward::moe(&mut local, e, moe_of(l), sc.m_xn, rows);
    add(x, e, sc.m_out, sc.branch, sc.m_x, rows * d);
}

/// Drafts for `rows` pre-norm head outputs at `out`: the head's norm, then
/// the LM head over the draft vocabulary.
///
/// Upstream: mtp.zig:66  drafts.
pub fn drafts(x: &Ctx<'_>, e: &Encoder, out: Ref<'_>, rows: u32, picks: Ref<'_>) {
    let c = x.c;
    let d = c.hidden;
    let m = x.w.mtp.expect("the head's weights");
    forward::rms(x, e, out, m.norm, x.sc.m_hn, rows, d, d, d, c.eps);
    forward::head_over(
        x,
        e,
        x.sc.m_hn,
        x.sc.m_logits.at(x.m_row as usize * c.vocab as usize * 2),
        picks,
        rows,
        x.draft_vocab,
    );
}

/// One chained draft from `h` (a row of the head's previous output, m_x)
/// and the draft before it (`token`, u32).
///
/// Upstream: mtp.zig:74  chain.
pub fn chain(x: &mut Ctx<'_>, e: &Encoder, h: Ref<'_>, token: Ref<'_>, pos: u32, picks: Ref<'_>) {
    run(x, e, h, token, 1, pos, Some(picks));
}

/// The MTP layer's attention weights — the layer's `attn` arm.
fn mla_of<'a, 'b>(l: &'b crate::weights::Layer<'a>) -> &'b crate::weights::Mla<'a> {
    match &l.attn {
        crate::weights::Attn::Mla(m) => m,
        crate::weights::Attn::Kda(_) => unreachable!("the MTP layer's attention is MLA"),
    }
}

/// The MTP layer's MoE weights — the layer's `mlp` arm.
fn moe_of<'a, 'b>(l: &'b crate::weights::Layer<'a>) -> &'b crate::weights::Moe<'a> {
    match &l.mlp {
        crate::weights::Mlp::Moe(m) => m,
        crate::weights::Mlp::Dense(_) => unreachable!("the MTP layer's MLP is MoE"),
    }
}

#[cfg(test)]
mod tests {
    /// The port's pure pin: every profile part and class name resolves to
    /// its own bit (upstream's comptime `Part.bit` and the `Class` consts).
    #[test]
    fn every_part_and_class_resolves_to_its_own_bit() {
        use crate::forward::{Class, Part};
        let mut seen = std::collections::HashSet::new();
        for name in Part::NAMES {
            let bit = Part::bit(name);
            assert!(seen.insert(bit), "duplicate part bit for {name}");
        }
        let mut bits = std::collections::HashSet::new();
        for name in Class::NAMES {
            let bit = match name {
                "hc" => Class::HC,
                "kda" => Class::KDA,
                "mla" => Class::MLA,
                "dense" => Class::DENSE,
                "route" => Class::ROUTE,
                "routed" => Class::ROUTED,
                "shared" => Class::SHARED,
                "exchange" => Class::EXCHANGE,
                "combine" => Class::COMBINE,
                "head" => Class::HEAD,
                "mtp" => Class::MTP,
                _ => Class::ENDS,
            };
            assert!(bits.insert(bit), "duplicate class bit for {name}");
        }
    }
}
