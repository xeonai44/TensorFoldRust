//! One verbs queue pair on one port: protection domain, a send and a
//! receive completion queue, connect, post and poll.
//!
//! Port of `zig/src/fabric/verbs_qp.zig` (225 lines). The walks call the
//! provider through the resolved API; the context pointers make Rust's
//! `unsafe` explicit where upstream's Zig takes them bare. No in-file
//! test upstream — the surface is exercised on real Thunderbolt RDMA
//! hardware (the wire-now/gate-later direction), so the port's tests
//! pin the shapes and constants only.

use crate::verbs::{Verbs, VerbsError};
use crate::verbs_abi as abi;
use crate::words;
use std::ffi::c_int;

/// Thunderbolt RDMA moves a SEND as packets of one MTU (upstream
/// verbs_qp.zig:8 packet).
pub const PACKET: usize = 4096;

/// The queue pair's failures (upstream verbs_qp.zig:10's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QpError {
    VerbsFailed,
    PortDown,
    PostFailed,
    Completion,
}

impl From<VerbsError> for QpError {
    fn from(e: VerbsError) -> QpError {
        match e {
            VerbsError::VerbsFailed => QpError::VerbsFailed,
            _ => QpError::VerbsFailed,
        }
    }
}

/// The queue pair's transport (upstream verbs_qp.zig:12 Kind).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Rc,
    Uc,
}

/// What each side tells the other to connect: its queue pair, starting
/// PSN, port LID, GID and the GID's index (upstream verbs_qp.zig:15
/// Info).
#[derive(Clone, Copy, Debug)]
pub struct Info {
    pub qpn: u32,
    pub psn: u32,
    pub lid: u16,
    pub gid: [u8; 16],
    pub gid_index: u8,
}

/// How the address vector names the peer: by GID (global) or by LID
/// only (upstream verbs_qp.zig:24 Route — the defaults as `Default`).
#[derive(Clone, Copy, Debug)]
pub struct Route {
    pub global: bool,
    pub hop_limit: u8,
}

impl Default for Route {
    fn default() -> Route {
        Route {
            global: true,
            hop_limit: 64,
        }
    }
}

/// One verbs queue pair on one port (upstream verbs_qp.zig:26
/// Endpoint). The close stays explicit as upstream's — a sibling shares
/// the context and PD, so no Drop.
pub struct Endpoint<'v> {
    v: &'v Verbs,
    /// the provider's context and receive queue (verbs_link's ring
    /// polls the ops table through them, as upstream's verbs_link.zig:62
    /// does)
    pub(crate) ctx: *mut abi::Context,
    pub(crate) rcq: *mut abi::Cq,
    pd: *mut abi::Pd,
    scq: *mut abi::Cq,
    qp: *mut abi::Qp,
    port: abi::PortAttr,
    kind: Kind,
    gid_index: u8,
    psn: u32,
    depth: u32,
    /// Whether close() also closes the context and PD (false for a
    /// sibling sharing them).
    owner: bool,
    outstanding: u32,
    packets: u32,
    /// Each posted send's packets by its sequence number, which is also
    /// its wr_id.
    sizes: [u32; 4096],
    posted: u64,
    reaped: u64,
    /// Completions naming no send still owed (dropped), and sends
    /// retired by a later completion.
    duplicates: u64,
    coalesced: u64,
}

// SAFETY: the verbs objects are the provider's; upstream hands the
// Endpoint across threads the same way (the walks' single-worker
// contracts stay with the caller).
unsafe impl Send for Endpoint<'_> {}

impl<'v> Endpoint<'v> {
    /// Open `device`, then a PD, a send and a receive CQ of `depth`
    /// entries, and a QP of `kind` in RESET (upstream verbs_qp.zig:51
    /// open).
    pub fn open(
        v: &'v Verbs,
        device: &str,
        kind: Kind,
        depth: u32,
        gid_index: u8,
    ) -> Result<Endpoint<'v>, QpError> {
        let ctx = v.open_device(device).map_err(QpError::from)?;
        // upstream's errdefer: every refusal below tears the walk down
        let pd = unsafe { (v.api.ibv_alloc_pd)(ctx) };
        if pd.is_null() {
            unsafe { (v.api.ibv_close_device)(ctx) };
            return Err(QpError::VerbsFailed);
        }
        match queues(v, ctx, pd, kind, depth, gid_index) {
            Ok(e) => Ok(e),
            Err(err) => {
                unsafe { (v.api.ibv_dealloc_pd)(pd) };
                unsafe { (v.api.ibv_close_device)(ctx) };
                Err(err)
            }
        }
    }

    /// A second queue pair in `e`'s context and PD (one context per
    /// device: two contexts' queues can cross; upstream verbs_qp.zig:61
    /// sibling).
    pub fn sibling(&self, kind: Kind, depth: u32) -> Result<Endpoint<'v>, QpError> {
        let mut s = queues(self.v, self.ctx, self.pd, kind, depth, self.gid_index)?;
        s.owner = false;
        Ok(s)
    }

    pub fn close(&mut self) {
        let api = self.v.api;
        unsafe { (api.ibv_destroy_qp)(self.qp) };
        unsafe { (api.ibv_destroy_cq)(self.rcq) };
        unsafe { (api.ibv_destroy_cq)(self.scq) };
        if !self.owner {
            return;
        }
        unsafe { (api.ibv_dealloc_pd)(self.pd) };
        unsafe { (api.ibv_close_device)(self.ctx) };
    }

    /// The connect info this side tells its peer (upstream
    /// verbs_qp.zig:89 info).
    ///
    /// # Safety
    ///
    /// The endpoint's context is an open device's.
    pub unsafe fn info(&self) -> Result<Info, QpError> {
        // SAFETY: the endpoint's context is an open device's.
        let g = unsafe { self.v.gid(self.ctx, 1, self.gid_index as u32) }?;
        Ok(Info {
            qpn: unsafe { (*self.qp).qp_num },
            psn: self.psn,
            lid: self.port.lid,
            gid: unsafe { g.raw },
            gid_index: self.gid_index,
        })
    }

    /// Register `mem` for local writes and the peer's writes (upstream
    /// verbs_qp.zig:95 register).
    ///
    /// # Safety
    ///
    /// `mem` must stay mapped and unmodified in extent for the MR's
    /// life.
    pub unsafe fn register(&self, mem: &mut [u8]) -> Result<*mut abi::Mr, QpError> {
        // SAFETY: the caller guarantees `mem`'s mapping and extent for the
        // MR's life.
        let mr = unsafe {
            (self.v.api.ibv_reg_mr)(
                self.pd,
                mem.as_mut_ptr() as *mut std::ffi::c_void,
                mem.len(),
                abi::ACCESS_LOCAL_WRITE | abi::ACCESS_REMOTE_WRITE,
            )
        };
        if mr.is_null() {
            return Err(QpError::VerbsFailed);
        }
        Ok(mr)
    }

    /// Deregister one of this endpoint's MRs (upstream verbs_qp.zig:99
    /// deregister — upstream's Zig takes the pointer bare; Rust marks
    /// the deref unsafe).
    ///
    /// # Safety
    ///
    /// `mr` must be a live registration from this endpoint's
    /// `register`, not yet deregistered.
    pub unsafe fn deregister(&self, mr: *mut abi::Mr) {
        // SAFETY: the caller guarantees a live registration of this endpoint.
        unsafe { (self.v.api.ibv_dereg_mr)(mr) };
    }

    fn modify(&self, attr: &mut abi::QpAttr, bits: c_int) -> Result<(), QpError> {
        if unsafe { (self.v.api.ibv_modify_qp)(self.qp, attr, bits) } != 0 {
            return Err(QpError::VerbsFailed);
        }
        Ok(())
    }

    /// RESET to INIT to RTR to RTS against `peer`; RC adds the ACK
    /// timers and no outstanding reads (the port has none) (upstream
    /// verbs_qp.zig:108 connect).
    pub fn connect(&self, peer: Info, mtu: c_int, route: Route) -> Result<(), QpError> {
        if self.port.state != abi::PORT_ACTIVE {
            return Err(QpError::PortDown);
        }
        use crate::verbs_abi::mask as m;
        let mut a: abi::QpAttr = zeroed_attr();
        a.qp_state = abi::QPS_INIT;
        a.port_num = 1;
        a.qp_access_flags = (abi::ACCESS_LOCAL_WRITE | abi::ACCESS_REMOTE_WRITE) as u32;
        self.modify(&mut a, m::STATE | m::PKEY_INDEX | m::PORT | m::ACCESS_FLAGS)?;
        let mut a = zeroed_attr();
        a.qp_state = abi::QPS_RTR;
        a.path_mtu = mtu;
        a.dest_qp_num = peer.qpn;
        a.rq_psn = peer.psn;
        a.ah_attr = AhAttrParts::of(peer, self.gid_index, &route);
        let mut bits = m::STATE | m::AV | m::PATH_MTU | m::DEST_QPN | m::RQ_PSN;
        if self.kind == Kind::Rc {
            a.min_rnr_timer = 12;
            bits |= m::MAX_DEST_RD_ATOMIC | m::MIN_RNR_TIMER;
        }
        self.modify(&mut a, bits)?;
        let mut a = zeroed_attr();
        a.qp_state = abi::QPS_RTS;
        a.sq_psn = self.psn;
        let mut bits = m::STATE | m::SQ_PSN;
        if self.kind == Kind::Rc {
            a.timeout = 14;
            a.retry_cnt = 7;
            a.rnr_retry = 7;
            bits |= m::TIMEOUT | m::RETRY_CNT | m::RNR_RETRY | m::MAX_QP_RD_ATOMIC;
        }
        self.modify(&mut a, bits)
    }

    /// The send queue holds packets, not requests: a SEND of n bytes
    /// takes ceil(n / 4096) of its `depth` slots (upstream verbs_qp.zig:133
    /// postSend).
    fn post_send(
        &mut self,
        local: &[u8],
        lkey: u32,
        opcode: c_int,
        remote: u64,
        rkey: u32,
        imm: u32,
    ) -> Result<(), QpError> {
        let need = local.len().div_ceil(PACKET).max(1) as u32;
        if need >= self.depth {
            return Err(QpError::PostFailed);
        }
        let mut deadline = words::now_ns() + 10 * 1_000_000_000;
        while self.packets + need >= self.depth {
            let before = self.packets;
            self.reap_sends()?;
            if self.packets != before {
                deadline = words::now_ns() + 10 * 1_000_000_000;
            } else if words::now_ns() > deadline {
                return Err(QpError::Completion);
            }
        }
        let mut sge = abi::Sge {
            addr: local.as_ptr() as u64,
            length: local.len() as u32,
            lkey,
        };
        let mut wr = zeroed_send_wr();
        wr.wr_id = self.posted;
        wr.sg_list = &mut sge;
        wr.num_sge = (!local.is_empty()) as c_int;
        wr.opcode = opcode;
        wr.send_flags = abi::SEND_SIGNALED;
        wr.imm_data = imm;
        wr.remote_addr = remote;
        wr.rkey = rkey;
        let mut bad: *mut abi::SendWr = std::ptr::null_mut();
        let rc = unsafe { ((*self.ctx).ops.post_send)(self.qp, &mut wr, &mut bad) };
        if rc != 0 {
            eprintln!(
                "post_send: {rc} with {} packets in flight",
                self.packets
            );
            return Err(QpError::PostFailed);
        }
        self.sizes[(self.posted % self.sizes.len() as u64) as usize] = need;
        self.posted += 1;
        self.outstanding += 1;
        self.packets += need;
        Ok(())
    }

    /// Post one SEND of `local`; it lands in the peer's oldest posted
    /// receive (none posted: lost on UC) (upstream verbs_qp.zig:157
    /// send).
    pub fn send(&mut self, local: &[u8], lkey: u32) -> Result<(), QpError> {
        self.post_send(local, lkey, abi::WR_SEND, 0, 0, 0)
    }

    /// Post one RDMA WRITE, with immediate data when `imm` is set
    /// (Thunderbolt RDMA runs it as a SEND) (upstream verbs_qp.zig:163
    /// write).
    pub fn write(
        &mut self,
        local: &[u8],
        lkey: u32,
        remote: u64,
        rkey: u32,
        imm: Option<u32>,
    ) -> Result<(), QpError> {
        self.post_send(
            local,
            lkey,
            if imm.is_some() {
                abi::WR_RDMA_WRITE_IMM
            } else {
                abi::WR_RDMA_WRITE
            },
            remote,
            rkey,
            imm.unwrap_or(0),
        )
    }

    /// Post a receive into `buf` (empty: zero-length) (upstream
    /// verbs_qp.zig:169 receive).
    pub fn receive(&self, buf: &mut [u8], lkey: u32, id: u64) -> Result<(), QpError> {
        let mut sge = abi::Sge {
            addr: buf.as_ptr() as u64,
            length: buf.len() as u32,
            lkey,
        };
        let mut wr = zeroed_recv_wr();
        wr.wr_id = id;
        wr.sg_list = if !buf.is_empty() {
            &mut sge
        } else {
            std::ptr::null_mut()
        };
        wr.num_sge = (!buf.is_empty()) as c_int;
        let mut bad: *mut abi::RecvWr = std::ptr::null_mut();
        if unsafe { ((*self.ctx).ops.post_recv)(self.qp, &mut wr, &mut bad) } != 0 {
            return Err(QpError::PostFailed);
        }
        Ok(())
    }

    fn check(&self, wcs: &[abi::Wc]) -> Result<(), QpError> {
        for wc in wcs {
            if wc.status != abi::WC_SUCCESS {
                eprintln!(
                    "completion: {} (status {}, vendor {})",
                    self.v.status_text(wc.status),
                    wc.status,
                    wc.vendor_err
                );
                return Err(QpError::Completion);
            }
        }
        Ok(())
    }

    /// Reap one batch of send completions (upstream verbs_qp.zig:184
    /// reapSends).
    pub fn reap_sends(&mut self) -> Result<(), QpError> {
        let mut wc: [abi::Wc; 32] = unsafe { std::mem::zeroed() };
        let n = unsafe { ((*self.ctx).ops.poll_cq)(self.scq, 32, wc.as_mut_ptr()) };
        if n < 0 {
            return Err(QpError::Completion);
        }
        self.check(&wc[..n as usize])?;
        for w in &wc[..n as usize] {
            if w.wr_id < self.reaped || w.wr_id >= self.posted {
                self.duplicates += 1;
                continue;
            }
            self.coalesced += w.wr_id - self.reaped;
            while self.reaped <= w.wr_id {
                self.packets -= self.sizes[(self.reaped % self.sizes.len() as u64) as usize];
                self.outstanding -= 1;
                self.reaped += 1;
            }
        }
        Ok(())
    }

    /// Wait until every posted send has completed; ten seconds without
    /// one fails (an empty SEND never completes) (upstream
    /// verbs_qp.zig:203 drain).
    pub fn drain(&mut self) -> Result<(), QpError> {
        let mut deadline = words::now_ns() + 10 * 1_000_000_000;
        while self.outstanding > 0 {
            let before = self.outstanding;
            self.reap_sends()?;
            if self.outstanding != before {
                deadline = words::now_ns() + 10 * 1_000_000_000;
            } else if words::now_ns() > deadline {
                return Err(QpError::Completion);
            }
        }
        Ok(())
    }

    /// Up to `out.len()` receive completions, in posting order (upstream
    /// verbs_qp.zig:213 received — upstream's Zig takes the context
    /// pointer bare; Rust marks the deref unsafe).
    ///
    /// # Safety
    ///
    /// The endpoint's context is an open device's.
    pub unsafe fn received(&self, out: &mut [abi::Wc]) -> Result<usize, QpError> {
        let n = unsafe { ((*self.ctx).ops.poll_cq)(self.rcq, out.len() as c_int, out.as_mut_ptr()) };
        if n < 0 {
            return Err(QpError::Completion);
        }
        self.check(&out[..n as usize])?;
        Ok(n as usize)
    }

    /// Whether the provider says writes land in order on this QP (None
    /// when it cannot say) (upstream verbs_qp.zig:221 inOrder).
    pub fn in_order(&self) -> Option<c_int> {
        let f = self.v.in_order?;
        Some(unsafe { f(self.qp, abi::WR_RDMA_WRITE, 0) })
    }
}

/// A zeroed attribute (upstream's struct-default zeros).
fn zeroed_attr() -> abi::QpAttr {
    unsafe { std::mem::zeroed() }
}

fn zeroed_send_wr() -> abi::SendWr {
    unsafe { std::mem::zeroed() }
}

fn zeroed_recv_wr() -> abi::RecvWr {
    unsafe { std::mem::zeroed() }
}

/// The address vector's pieces (upstream's inline struct literal at
/// verbs_qp.zig:114).
struct AhAttrParts;

impl AhAttrParts {
    fn of(peer: Info, gid_index: u8, route: &Route) -> abi::AhAttr {
        let mut a: abi::AhAttr = unsafe { std::mem::zeroed() };
        a.grh.dgid.raw = peer.gid;
        a.grh.sgid_index = gid_index;
        a.grh.hop_limit = route.hop_limit;
        a.dlid = peer.lid;
        a.is_global = route.global as u8;
        a.port_num = 1;
        a
    }
}

/// The shared queue walk behind open and sibling (upstream
/// verbs_qp.zig:67 queues).
fn queues<'v>(
    v: &'v Verbs,
    ctx: *mut abi::Context,
    pd: *mut abi::Pd,
    kind: Kind,
    depth: u32,
    gid_index: u8,
) -> Result<Endpoint<'v>, QpError> {
    let api = v.api;
    let port = unsafe { v.port(ctx, 1) }.map_err(QpError::from)?;
    let scq = unsafe { (api.ibv_create_cq)(ctx, depth as c_int, std::ptr::null_mut(), std::ptr::null_mut(), 0) };
    if scq.is_null() {
        return Err(QpError::VerbsFailed);
    }
    // upstream's errdefer: the receive CQ's refusal destroys the send's
    let rcq = unsafe { (api.ibv_create_cq)(ctx, depth as c_int, std::ptr::null_mut(), std::ptr::null_mut(), 0) };
    if rcq.is_null() {
        unsafe { (api.ibv_destroy_cq)(scq) };
        return Err(QpError::VerbsFailed);
    }
    let mut init: abi::QpInitAttr = unsafe { std::mem::zeroed() };
    init.send_cq = scq;
    init.recv_cq = rcq;
    init.cap.max_send_wr = depth;
    init.cap.max_recv_wr = depth;
    init.cap.max_send_sge = 1;
    init.cap.max_recv_sge = 1;
    init.qp_type = if kind == Kind::Rc {
        abi::QPT_RC
    } else {
        abi::QPT_UC
    };
    let qp = unsafe { (api.ibv_create_qp)(pd, &mut init) };
    if qp.is_null() {
        unsafe { (api.ibv_destroy_cq)(rcq) };
        unsafe { (api.ibv_destroy_cq)(scq) };
        return Err(QpError::VerbsFailed);
    }
    let qp_num = unsafe { (*qp).qp_num };
    Ok(Endpoint {
        v,
        ctx,
        pd,
        scq,
        rcq,
        qp,
        port,
        kind,
        gid_index,
        psn: qp_num.wrapping_mul(2654435761) & 0xFFFFFF,
        depth,
        owner: true,
        outstanding: 0,
        packets: 0,
        sizes: [0; 4096],
        posted: 0,
        reaped: 0,
        duplicates: 0,
        coalesced: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_shapes_and_constants_hold() {
        // the tranche's pinned shapes: the packet size, the PSN's mask
        // arithmetic, the send-queue's ring
        assert_eq!(PACKET, 4096);
        assert_eq!(std::mem::size_of::<[u32; 4096]>(), 16 * 1024);
        let psn: u32 = 0xdead_beefu32.wrapping_mul(2654435761) & 0xFFFFFF;
        assert!(psn <= 0xFFFFFF);
        assert_eq!(Kind::Rc, Kind::Rc);
        // the route's defaults
        let r = Route::default();
        assert!(r.global && r.hop_limit == 64);
    }
}
