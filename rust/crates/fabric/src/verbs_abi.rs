//! The verbs ABI (rdma-core's infiniband/verbs.h, which Apple's SDK
//! ships for librdma): the structs and constants we use.
//!
//! Port of `zig/src/fabric/verbs_abi.zig` (304 lines). Every struct is
//! the header's exact layout — the pinned sizes and offsets are the
//! test, as tools/zig/verbs_layout.c prints them on arm64 macOS. The
//! pthread objects inside the provider's structs ride the platform's
//! opaque sizes (64/48 bytes on macOS, 40/48 on Linux).

/// The device list's entry (upstream verbs_abi.zig:4 Device).
#[repr(C)]
pub struct Device {
    pub _ops: [*mut std::ffi::c_void; 2],
    pub node_type: std::ffi::c_int,
    pub transport_type: std::ffi::c_int,
    pub name: [u8; 64],
    pub dev_name: [u8; 64],
    pub dev_path: [u8; 256],
    pub ibdev_path: [u8; 256],
}

/// The provider's pthread objects (the opaque sizes the SDK ships).
#[cfg(target_os = "macos")]
pub type PthreadMutexT = [u8; 64];
/// The provider's pthread objects (the opaque sizes the SDK ships).
#[cfg(target_os = "macos")]
pub type PthreadCondT = [u8; 48];
/// Linux's libpthread opaque sizes.
#[cfg(not(target_os = "macos"))]
pub type PthreadMutexT = [u8; 40];
/// Linux's libpthread opaque sizes.
#[cfg(not(target_os = "macos"))]
pub type PthreadCondT = [u8; 48];

/// The queue pair (upstream verbs_abi.zig:14 Qp).
#[repr(C)]
pub struct Qp {
    pub context: *mut Context,
    pub qp_context: *mut std::ffi::c_void,
    pub pd: *mut Pd,
    pub send_cq: *mut Cq,
    pub recv_cq: *mut Cq,
    pub srq: *mut std::ffi::c_void,
    pub handle: u32,
    pub qp_num: u32,
    pub state: std::ffi::c_int,
    pub qp_type: std::ffi::c_int,
    pub mutex: PthreadMutexT,
    pub cond: PthreadCondT,
    pub events_completed: u32,
}

/// The completion queue (upstream verbs_abi.zig:30 Cq).
#[repr(C)]
pub struct Cq {
    pub context: *mut Context,
    pub channel: *mut std::ffi::c_void,
    pub cq_context: *mut std::ffi::c_void,
    pub handle: u32,
    pub cqe: std::ffi::c_int,
    pub mutex: PthreadMutexT,
    pub cond: PthreadCondT,
    pub comp_events_completed: u32,
    pub async_events_completed: u32,
}

/// The provider's data-path entry points; only these three are called
/// through the table (upstream verbs_abi.zig:47 ContextOps).
pub type PostSend =
    unsafe extern "C" fn(qp: *mut Qp, wr: *mut SendWr, bad: *mut *mut SendWr) -> std::ffi::c_int;
pub type PostRecv =
    unsafe extern "C" fn(qp: *mut Qp, wr: *mut RecvWr, bad: *mut *mut RecvWr) -> std::ffi::c_int;
pub type PollCq =
    unsafe extern "C" fn(cq: *mut Cq, n: std::ffi::c_int, wc: *mut Wc) -> std::ffi::c_int;

/// The provider's ops table, the header's exact holes (upstream
/// verbs_abi.zig:47 ContextOps).
#[repr(C)]
pub struct ContextOps {
    pub _before_poll: [*mut std::ffi::c_void; 11],
    pub poll_cq: PollCq,
    pub _before_post: [*mut std::ffi::c_void; 13],
    pub post_send: PostSend,
    pub post_recv: PostRecv,
    pub _after: [*mut std::ffi::c_void; 5],
}

/// The open device context (upstream verbs_abi.zig:56 Context).
#[repr(C)]
pub struct Context {
    pub device: *mut Device,
    pub ops: ContextOps,
    pub cmd_fd: std::ffi::c_int,
    pub async_fd: std::ffi::c_int,
    pub num_comp_vectors: std::ffi::c_int,
    pub mutex: PthreadMutexT,
    pub abi_compat: *mut std::ffi::c_void,
}

/// The protection domain (upstream verbs_abi.zig:66 Pd).
#[repr(C)]
pub struct Pd {
    pub context: *mut Context,
    pub handle: u32,
}

/// The registered memory region (upstream verbs_abi.zig:68 Mr).
#[repr(C)]
pub struct Mr {
    pub context: *mut Context,
    pub pd: *mut Pd,
    pub addr: *mut std::ffi::c_void,
    pub length: usize,
    pub handle: u32,
    pub lkey: u32,
    pub rkey: u32,
}

/// The GID's two views (upstream verbs_abi.zig:78 Gid — the raw bytes
/// and the subnet/interface halves).
#[repr(C)]
#[derive(Clone, Copy)]
pub union Gid {
    pub raw: [u8; 16],
    pub global: GidGlobal,
}

/// The GID's routed halves (upstream's global inline struct).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GidGlobal {
    pub subnet_prefix: u64,
    pub interface_id: u64,
}

impl Gid {
    /// The all-zero GID (upstream's `.{ .raw = @splat(0) }`).
    pub fn zeroed() -> Gid {
        Gid { raw: [0; 16] }
    }
}

/// The port's attributes (upstream verbs_abi.zig:80 PortAttr).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PortAttr {
    pub state: std::ffi::c_int,
    pub max_mtu: std::ffi::c_int,
    pub active_mtu: std::ffi::c_int,
    pub gid_tbl_len: std::ffi::c_int,
    pub port_cap_flags: u32,
    pub max_msg_sz: u32,
    pub bad_pkey_cntr: u32,
    pub qkey_viol_cntr: u32,
    pub pkey_tbl_len: u16,
    pub lid: u16,
    pub sm_lid: u16,
    pub lmc: u8,
    pub max_vl_num: u8,
    pub sm_sl: u8,
    pub subnet_timeout: u8,
    pub init_type_reply: u8,
    pub active_width: u8,
    pub active_speed: u8,
    pub phys_state: u8,
    pub link_layer: u8,
    pub flags: u8,
    pub port_cap_flags2: u16,
}

/// The device's attributes (upstream verbs_abi.zig:105 DeviceAttr).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DeviceAttr {
    pub fw_ver: [u8; 64],
    pub node_guid: u64,
    pub sys_image_guid: u64,
    pub max_mr_size: u64,
    pub page_size_cap: u64,
    pub vendor_id: u32,
    pub vendor_part_id: u32,
    pub hw_ver: u32,
    pub max_qp: std::ffi::c_int,
    pub max_qp_wr: std::ffi::c_int,
    pub device_cap_flags: u32,
    pub max_sge: std::ffi::c_int,
    pub max_sge_rd: std::ffi::c_int,
    pub max_cq: std::ffi::c_int,
    pub max_cqe: std::ffi::c_int,
    pub max_mr: std::ffi::c_int,
    pub max_pd: std::ffi::c_int,
    pub max_qp_rd_atom: std::ffi::c_int,
    pub max_ee_rd_atom: std::ffi::c_int,
    pub max_res_rd_atom: std::ffi::c_int,
    pub max_qp_init_rd_atom: std::ffi::c_int,
    pub max_ee_init_rd_atom: std::ffi::c_int,
    pub atomic_cap: std::ffi::c_int,
    pub _counts: [std::ffi::c_int; 12],
    pub max_srq_wr: std::ffi::c_int,
    pub max_srq_sge: std::ffi::c_int,
    pub max_pkeys: u16,
    pub local_ca_ack_delay: u8,
    pub phys_port_cnt: u8,
}

/// The queue pair's capacities (upstream verbs_abi.zig:137 QpCap).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct QpCap {
    pub max_send_wr: u32,
    pub max_recv_wr: u32,
    pub max_send_sge: u32,
    pub max_recv_sge: u32,
    pub max_inline_data: u32,
}

/// The create-time attributes (upstream verbs_abi.zig:139 QpInitAttr —
/// the port's zeroed defaults ride `Default`).
#[repr(C)]
pub struct QpInitAttr {
    pub qp_context: *mut std::ffi::c_void,
    pub send_cq: *mut Cq,
    pub recv_cq: *mut Cq,
    pub srq: *mut std::ffi::c_void,
    pub cap: QpCap,
    pub qp_type: std::ffi::c_int,
    pub sq_sig_all: std::ffi::c_int,
}

/// The global route (upstream verbs_abi.zig:149 GlobalRoute).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GlobalRoute {
    pub dgid: Gid,
    pub flow_label: u32,
    pub sgid_index: u8,
    pub hop_limit: u8,
    pub traffic_class: u8,
}

/// The address vector (upstream verbs_abi.zig:151 AhAttr).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct AhAttr {
    pub grh: GlobalRoute,
    pub dlid: u16,
    pub sl: u8,
    pub src_path_bits: u8,
    pub static_rate: u8,
    pub is_global: u8,
    pub port_num: u8,
}

/// The modify-time attributes (upstream verbs_abi.zig:161 QpAttr).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct QpAttr {
    pub qp_state: std::ffi::c_int,
    pub cur_qp_state: std::ffi::c_int,
    pub path_mtu: std::ffi::c_int,
    pub path_mig_state: std::ffi::c_int,
    pub qkey: u32,
    pub rq_psn: u32,
    pub sq_psn: u32,
    pub dest_qp_num: u32,
    pub qp_access_flags: u32,
    pub cap: QpCap,
    pub ah_attr: AhAttr,
    pub alt_ah_attr: AhAttr,
    pub pkey_index: u16,
    pub alt_pkey_index: u16,
    pub en_sqd_async_notify: u8,
    pub sq_draining: u8,
    pub max_rd_atomic: u8,
    pub max_dest_rd_atomic: u8,
    pub min_rnr_timer: u8,
    pub port_num: u8,
    pub timeout: u8,
    pub retry_cnt: u8,
    pub rnr_retry: u8,
    pub alt_port_num: u8,
    pub alt_timeout: u8,
    pub rate_limit: u32,
}

/// The scatter-gather entry (upstream verbs_abi.zig:190 Sge).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Sge {
    pub addr: u64,
    pub length: u32,
    pub lkey: u32,
}

/// The send work request (upstream verbs_abi.zig:192 SendWr — the
/// header's reserved tail pinned to the layout).
#[repr(C)]
pub struct SendWr {
    pub wr_id: u64,
    pub next: *mut SendWr,
    pub sg_list: *mut Sge,
    pub num_sge: std::ffi::c_int,
    pub opcode: std::ffi::c_int,
    pub send_flags: u32,
    pub imm_data: u32,
    pub remote_addr: u64,
    pub rkey: u32,
    pub _wr_rest: [u8; 20],
    pub _qp_type: u32,
    pub _tail: [u8; 52],
}

/// The receive work request (upstream verbs_abi.zig:207 RecvWr).
#[repr(C)]
pub struct RecvWr {
    pub wr_id: u64,
    pub next: *mut RecvWr,
    pub sg_list: *mut Sge,
    pub num_sge: std::ffi::c_int,
}

/// The completion (upstream verbs_abi.zig:209 Wc).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Wc {
    pub wr_id: u64,
    pub status: std::ffi::c_int,
    pub opcode: std::ffi::c_int,
    pub vendor_err: u32,
    pub byte_len: u32,
    pub imm_data: u32,
    pub qp_num: u32,
    pub src_qp: u32,
    pub wc_flags: u32,
    pub pkey_index: u16,
    pub slid: u16,
    pub sl: u8,
    pub dlid_path_bits: u8,
}

/// The extended GID query's entry (upstream verbs_abi.zig:225
/// GidEntry).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GidEntry {
    pub gid: Gid,
    pub gid_index: u32,
    pub port_num: u32,
    pub gid_type: u32,
    pub ndev_ifindex: u32,
}

pub const PORT_ACTIVE: std::ffi::c_int = 4;
pub const LINK_THUNDERBOLT: std::ffi::c_int = 100;
pub const QPT_RC: std::ffi::c_int = 2;
pub const QPT_UC: std::ffi::c_int = 3;
pub const QPS_INIT: std::ffi::c_int = 1;
pub const QPS_RTR: std::ffi::c_int = 2;
pub const QPS_RTS: std::ffi::c_int = 3;
pub const QPS_ERR: std::ffi::c_int = 6;
pub const ACCESS_LOCAL_WRITE: std::ffi::c_int = 1;
pub const ACCESS_REMOTE_WRITE: std::ffi::c_int = 2;
pub const ACCESS_REMOTE_READ: std::ffi::c_int = 4;
pub const WR_RDMA_WRITE: std::ffi::c_int = 0;
pub const WR_RDMA_WRITE_IMM: std::ffi::c_int = 1;
pub const WR_SEND: std::ffi::c_int = 2;
pub const SEND_SIGNALED: u32 = 2;
pub const SEND_INLINE: u32 = 8;
pub const WC_SUCCESS: std::ffi::c_int = 0;
pub const WC_WITH_IMM: std::ffi::c_int = 2;

/// ibv_qp_attr_mask bits (upstream verbs_abi.zig:247 mask).
pub mod mask {
    pub const STATE: i32 = 1 << 0;
    pub const ACCESS_FLAGS: i32 = 1 << 3;
    pub const PKEY_INDEX: i32 = 1 << 4;
    pub const PORT: i32 = 1 << 5;
    pub const AV: i32 = 1 << 7;
    pub const PATH_MTU: i32 = 1 << 8;
    pub const TIMEOUT: i32 = 1 << 9;
    pub const RETRY_CNT: i32 = 1 << 10;
    pub const RNR_RETRY: i32 = 1 << 11;
    pub const RQ_PSN: i32 = 1 << 12;
    pub const MAX_QP_RD_ATOMIC: i32 = 1 << 13;
    pub const MIN_RNR_TIMER: i32 = 1 << 15;
    pub const SQ_PSN: i32 = 1 << 16;
    pub const MAX_DEST_RD_ATOMIC: i32 = 1 << 17;
    pub const DEST_QPN: i32 = 1 << 20;
}

// The pinned sizes and offsets the SDK's verbs.h gives on arm64 macOS,
// as tools/zig/verbs_layout.c prints them (upstream verbs_abi.zig:266's
// test as compile-time assertions).
#[cfg(target_os = "macos")]
const _: () = {
    assert!(std::mem::size_of::<Device>() == 664);
    assert!(std::mem::offset_of!(Device, name) == 24);
    assert!(std::mem::size_of::<ContextOps>() == 256);
    assert!(std::mem::offset_of!(ContextOps, poll_cq) == 88);
    assert!(std::mem::offset_of!(ContextOps, post_send) == 200);
    assert!(std::mem::offset_of!(ContextOps, post_recv) == 208);
    assert!(std::mem::size_of::<Mr>() == 48);
    assert!(std::mem::offset_of!(Mr, lkey) == 36);
    assert!(std::mem::offset_of!(Qp, qp_num) == 52);
    assert!(std::mem::size_of::<Qp>() == 184);
    assert!(std::mem::size_of::<Cq>() == 152);
    assert!(std::mem::size_of::<Context>() == 352);
    assert!(std::mem::offset_of!(Context, cmd_fd) == 264);
    assert!(std::mem::size_of::<PortAttr>() == 52);
    assert!(std::mem::offset_of!(PortAttr, link_layer) == 46);
    assert!(std::mem::size_of::<DeviceAttr>() == 232);
    assert!(std::mem::offset_of!(DeviceAttr, max_mr_size) == 80);
    assert!(std::mem::offset_of!(DeviceAttr, atomic_cap) == 164);
    assert!(std::mem::offset_of!(DeviceAttr, phys_port_cnt) == 227);
    assert!(std::mem::size_of::<QpInitAttr>() == 64);
    assert!(std::mem::offset_of!(QpInitAttr, qp_type) == 52);
    assert!(std::mem::size_of::<AhAttr>() == 32);
    assert!(std::mem::offset_of!(AhAttr, is_global) == 29);
    assert!(std::mem::size_of::<QpAttr>() == 144);
    assert!(std::mem::offset_of!(QpAttr, ah_attr) == 56);
    assert!(std::mem::offset_of!(QpAttr, port_num) == 129);
    assert!(std::mem::offset_of!(QpAttr, rate_limit) == 136);
    assert!(std::mem::size_of::<SendWr>() == 128);
    assert!(std::mem::offset_of!(SendWr, imm_data) == 36);
    assert!(std::mem::offset_of!(SendWr, remote_addr) == 40);
    assert!(std::mem::offset_of!(SendWr, rkey) == 48);
    assert!(std::mem::offset_of!(SendWr, _qp_type) == 72);
    assert!(std::mem::size_of::<RecvWr>() == 32);
    assert!(std::mem::size_of::<Wc>() == 48);
    assert!(std::mem::offset_of!(Wc, wc_flags) == 36);
    assert!(std::mem::size_of::<GidEntry>() == 32);
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_abi_matches_verbs_h() {
        // upstream verbs_abi.zig:266's test, as the compile-time
        // assertions above; this run keeps the runtime form so the
        // tranche's gate names it
        let t = |ok: bool| assert!(ok);
        t(std::mem::size_of::<Device>() == 664);
        t(std::mem::offset_of!(Device, name) == 24);
        // The pthread members make these three platform-specific: the
        // macOS pthread_mutex_t is 24 bytes larger than glibc's.
        #[cfg(target_os = "macos")]
        let (qp, cq, context) = (184usize, 152usize, 352usize);
        #[cfg(target_os = "linux")]
        let (qp, cq, context) = (160usize, 128usize, 328usize);
        t(std::mem::size_of::<Qp>() == qp);
        t(std::mem::size_of::<Cq>() == cq);
        t(std::mem::size_of::<Context>() == context);
        t(std::mem::size_of::<SendWr>() == 128);
        t(std::mem::size_of::<Wc>() == 48);
    }
}
