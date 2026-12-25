//! Registered windows over first-party MCDMA: one progress context per
//! port, with staged sources held through flush.
//!
//! Port of `zig/src/fabric/mcdma.zig` (374 lines). The endpoint opens
//! one context per link, connects every port on its own thread, and
//! rides the Rdma trait's walks — the staging ring per peer, the
//! combined write-and-signal when the library has it. The checked clock
//! collapses: the port's monotonic read (the process-start Instant)
//! cannot fail, so upstream's ClockUnavailable shape has no case. The
//! walks are free functions over the endpoint's fields, because the
//! port lock wraps the walk while the library, memory and config ride
//! beside it (upstream mutates through the one `*Endpoint`).

use crate::mcdma_abi as abi;
use crate::rdma::{LinkKind, Rdma, RdmaError};
use crate::verbs;
use crate::words;
use std::ffi::CString;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// The registered memory's alignment (upstream mcdma.zig:8 alignment).
pub const ALIGNMENT: usize = 16384;

/// The ranks one endpoint serves (upstream mcdma.zig:9 max_ranks).
pub const MAX_RANKS: usize = 64;

/// MCDMA's ConnectX link kind (upstream mcdma.zig:16 roce).
pub const ROCE: i32 = 1;

/// The path MTUs MCDMA's queue pairs take (upstream mcdma.zig:18
/// path_mtus); it would quietly run any other value at 1024.
pub const PATH_MTUS: [i32; 3] = [1024, 2048, 4096];

/// The endpoint's failures (upstream mcdma.zig:10's error set — the
/// allocation failures ride the port's allocator's abort, so no
/// OutOfMemory shape).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum McdmaError {
    InvalidConfig,
    LibraryUnavailable,
    MissingSymbol,
    WrongAbi,
    InvalidPath,
    OpenFailed,
    ConnectFailed,
    UnsupportedLink,
    WindowMismatch,
    ThreadFailed,
    NeedNLinkLibrary,
    NeedGidIndex,
}

impl From<abi::AbiError> for McdmaError {
    fn from(e: abi::AbiError) -> McdmaError {
        match e {
            abi::AbiError::LibraryUnavailable => McdmaError::LibraryUnavailable,
            abi::AbiError::MissingSymbol => McdmaError::MissingSymbol,
            abi::AbiError::WrongAbi => McdmaError::WrongAbi,
            abi::AbiError::InvalidPath => McdmaError::InvalidPath,
        }
    }
}

/// One physical link's specification (upstream mcdma.zig:12 Link).
#[derive(Clone, Debug)]
pub struct Link {
    pub peer: u32,
    pub device: String,
    pub via: String,
    pub port: u16,
    pub peer_port: u16,
    pub name: String,
    pub gid: i32,
    pub ports: Vec<u16>,
    pub peer_ports: Vec<u16>,
    /// The RC path MTU, the same on both ends and at most the port's
    /// active MTU (upstream's `mtu` default 4096).
    pub mtu: i32,
    /// The link kind MCDMA must report, or none for either (`tb5` or
    /// `cx5`) (upstream's `kind`).
    pub kind: Option<LinkKind>,
}

impl Link {
    /// Upstream's field defaults (gid 1, empty port lists, mtu 4096, any
    /// kind).
    pub fn new(peer: u32, device: &str, via: &str, port: u16, name: &str) -> Link {
        Link {
            peer,
            device: device.to_string(),
            via: via.to_string(),
            port,
            peer_port: 0,
            name: name.to_string(),
            gid: 1,
            ports: Vec::new(),
            peer_ports: Vec::new(),
            mtu: 4096,
            kind: None,
        }
    }
}

/// The endpoint's configuration (upstream mcdma.zig:13 Config — the
/// timeouts' defaults as `Default`).
#[derive(Clone, Debug)]
pub struct Config {
    pub rank: u32,
    pub ranks: u32,
    pub window_bytes: usize,
    pub staging_bytes: usize,
    pub links: Vec<Link>,
    pub timeout_ns: u64,
    pub connect_timeout_ns: u64,
}

impl Default for Config {
    fn default() -> Config {
        Config {
            rank: 0,
            ranks: 0,
            window_bytes: 0,
            staging_bytes: 0,
            links: Vec::new(),
            timeout_ns: 10 * 1_000_000_000,
            connect_timeout_ns: 300 * 1_000_000_000,
        }
    }
}

/// Validate physical member counts before opening a device or
/// allocating its registered window (upstream mcdma.zig:16
/// memberCount).
fn member_count(link: &Link) -> Result<usize, McdmaError> {
    let devices = verbs::device_parts(&link.device).map_err(|_| McdmaError::InvalidConfig)?;
    if link.gid < -1 {
        return Err(McdmaError::InvalidConfig);
    }
    let mut count = 0usize;
    for via in link.via.split('+') {
        if via.is_empty() {
            return Err(McdmaError::InvalidConfig);
        }
        for c in via.chars() {
            if c <= ' ' || c == '\u{7f}' {
                return Err(McdmaError::InvalidConfig);
            }
        }
        count += 1;
    }
    if count != 1 && count != devices.len() {
        return Err(McdmaError::InvalidConfig);
    }
    for ports in [&link.ports, &link.peer_ports] {
        if ports.is_empty() {
            continue;
        }
        if ports.len() != devices.len() {
            return Err(McdmaError::InvalidConfig);
        }
        for (i, port) in ports.iter().enumerate() {
            if *port == 0 {
                return Err(McdmaError::InvalidConfig);
            }
            if ports[..i].contains(port) {
                return Err(McdmaError::InvalidConfig);
            }
        }
    }
    if (link.ports.is_empty()
        && (link.port == 0 || link.port as usize + devices.len() > 65536))
        || (link.peer_ports.is_empty()
            && link.peer_port > 0
            && link.peer_port as usize + devices.len() > 65536)
    {
        return Err(McdmaError::InvalidConfig);
    }
    Ok(devices.len())
}

/// The port's spin lock with a deadline (upstream mcdma.zig:44 Lock —
/// the checked clock's failure shape has no case in the port's
/// monotonic read).
struct Lock {
    held: AtomicBool,
}

impl Lock {
    const fn new() -> Lock {
        Lock {
            held: AtomicBool::new(false),
        }
    }

    fn lock(&self, deadline_ns: u64) -> Result<(), RdmaError> {
        while self
            .held
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            if words::now_ns() >= deadline_ns {
                return Err(RdmaError::Timeout);
            }
            words::pause(1000);
        }
        Ok(())
    }

    fn unlock(&self) {
        self.held.store(false, Ordering::Release);
    }
}

/// One physical link's opened context and peer (upstream mcdma.zig:59
/// Port). SAFETY: the connect threads take disjoint ports (upstream's
/// threads over the same `*Endpoint`), and the provider's context/peer
/// pointers carry its own threading contract (progress_thread).
unsafe impl Send for Port {}

/// One physical link's opened context and peer.
struct Port {
    spec: Link,
    context: *mut abi::Context,
    peer: *mut abi::Peer,
    used: usize,
    /// writes or signals posted since the last flush
    pending: bool,
    status: i32,
    mutex: Lock,
}

/// The registered window over first-party MCDMA (upstream mcdma.zig:69
/// Endpoint). The close stays explicit as upstream's deinit — the
/// progress threads must stop before the memory or the library free.
pub struct Endpoint {
    library: abi::Library,
    config: Config,
    memory: *mut u8,
    memory_len: usize,
    ports: Vec<Port>,
    deadline_ns: u64,
}

// SAFETY: the library's context pointers are the provider's; upstream
// hands the Endpoint across threads the same way (the walks'
// single-worker contracts stay with the caller, the ports' locks
// guarding their own walks).
unsafe impl Send for Endpoint {}

/// The walk's deadline (upstream mcdma.zig:179 end — the checked clock's
/// failure shape has no case).
fn end_of(now_ns: u64, timeout_ns: u64, deadline_ns: u64) -> Result<u64, RdmaError> {
    let local = now_ns.saturating_add(timeout_ns);
    let until = if deadline_ns != 0 {
        local.min(deadline_ns)
    } else {
        local
    };
    if now_ns >= until {
        return Err(RdmaError::Timeout);
    }
    Ok(until)
}

/// The walk's remaining time (upstream mcdma.zig:187 left).
fn left_of(now_ns: u64, until: u64) -> Result<u64, RdmaError> {
    if now_ns >= until {
        return Err(RdmaError::Timeout);
    }
    Ok(until - now_ns)
}

/// The library's status to the walk's error (upstream mcdma.zig:214
/// check).
fn check(status: i32) -> Result<(), RdmaError> {
    match status {
        0 => Ok(()),
        2 => Err(RdmaError::AccessDenied),
        7 => Err(RdmaError::OutOfBounds),
        6 => Err(RdmaError::Timeout),
        _ => Err(RdmaError::PeerDown),
    }
}

/// The bounds gate (upstream mcdma.zig:210 in).
fn in_bounds(window_bytes: usize, offset: usize, len: usize) -> bool {
    offset <= window_bytes && len <= window_bytes - offset
}

/// Every opened port's teardown (upstream mcdma.zig:141 closePorts —
/// the peers disconnect before the contexts close).
fn close_ports(library: &abi::Library, ports: &mut [Port]) {
    for port in ports.iter_mut() {
        if !port.peer.is_null() {
            unsafe { (library.api.disconnect)(&mut port.peer) };
        }
    }
    for port in ports.iter_mut() {
        if !port.context.is_null() {
            unsafe { (library.api.close)(&mut port.context) };
        }
    }
}

/// One port's connect walk on its own thread (upstream mcdma.zig:126
/// connect — the N-link direct configuration through connect_links, the
/// plain connect otherwise).
fn connect_port(library: &abi::Library, connect_timeout_ns: u64, port: &mut Port) {
    let spec = &port.spec;
    let Ok(via) = CString::new(spec.via.as_str()) else {
        port.status = -1;
        return;
    };
    let Ok(name) = CString::new(spec.name.as_str()) else {
        port.status = -1;
        return;
    };
    if !spec.ports.is_empty() || !spec.peer_ports.is_empty() {
        let Some(connect_links) = library.connect_links else {
            port.status = -1;
            return;
        };
        let n = spec.device.matches('+').count() + 1;
        let mut local = [0u16; verbs::MAX_LINKS];
        let mut peer_ports = [0u16; verbs::MAX_LINKS];
        for k in 0..n {
            local[k] = if !spec.ports.is_empty() {
                spec.ports[k]
            } else {
                (spec.port as usize + k) as u16
            };
            peer_ports[k] = if !spec.peer_ports.is_empty() {
                spec.peer_ports[k]
            } else if spec.peer_port > 0 {
                (spec.peer_port as usize + k) as u16
            } else {
                local[k]
            };
        }
        port.status = unsafe {
            connect_links(
                port.context,
                via.as_ptr(),
                local.as_ptr(),
                peer_ports.as_ptr(),
                n as u32,
                name.as_ptr(),
                connect_timeout_ns,
                &mut port.peer,
            )
        };
    } else {
        port.status = unsafe {
            (library.api.connect)(
                port.context,
                via.as_ptr(),
                spec.port as i32,
                spec.peer_port as i32,
                name.as_ptr(),
                connect_timeout_ns,
                &mut port.peer,
            )
        };
    }
}

/// The walks' shared context: the endpoint's fields beside the port
/// lock (upstream mutates through the one `*Endpoint`; the port's
/// disjoint field borrows ride this struct).
struct Walk<'a> {
    library: &'a abi::Library,
    memory: *mut u8,
    memory_len: usize,
    config: &'a Config,
    deadline_ns: u64,
}

/// Stage `bytes` through the port's staging ring and post them, fencing
/// first when the ring would wrap (upstream mcdma.zig:276 post).
fn post(
    w: &Walk,
    port: &mut Port,
    offset: usize,
    bytes: &[u8],
    now_ns: u64,
) -> Result<(), RdmaError> {
    let config = w.config;
    let mut done = 0usize;
    while done < bytes.len() {
        left_of(now_ns, end_of(now_ns, config.timeout_ns, w.deadline_ns)?)?;
        let take = (bytes.len() - done).min(config.staging_bytes);
        if take > config.staging_bytes - port.used {
            flush_port(w, port, now_ns)?;
        }
        let local = config.window_bytes
            + port.spec.peer as usize * config.staging_bytes
            + port.used;
        // the staging ring's copy (the caller's bytes never overlap the
        // registered memory)
        let mem = unsafe { std::slice::from_raw_parts_mut(w.memory, w.memory_len) };
        mem[local..local + take].copy_from_slice(&bytes[done..done + take]);
        let status = unsafe {
            (w.library.api.write)(
                port.peer,
                local as u64,
                (offset + done) as u64,
                take as u64,
            )
        };
        check(status)?;
        port.pending = true;
        port.used = (port.used + take).next_multiple_of(64);
        done += take;
    }
    Ok(())
}

/// The port's flush (upstream mcdma.zig:224 flushPort — the staged
/// bytes left at the peer, the ring emptied).
fn flush_port(w: &Walk, port: &mut Port, now_ns: u64) -> Result<(), RdmaError> {
    if !port.pending {
        return Ok(());
    }
    let until = end_of(now_ns, w.config.timeout_ns, w.deadline_ns)?;
    let timeout = left_of(now_ns, until)?;
    let status = unsafe { (w.library.api.flush)(port.peer, timeout) };
    check(status)?;
    port.used = 0;
    port.pending = false;
    Ok(())
}

/// Both parts staged back to back and posted as one write; parts too
/// large for one staging pass go separately (upstream mcdma.zig:250
/// write2).
fn write2_parts(
    w: &Walk,
    port: &mut Port,
    offset: usize,
    head: &[u8],
    body: &[u8],
    now_ns: u64,
) -> Result<(), RdmaError> {
    let config = w.config;
    let total = head.len() + body.len();
    if total > config.staging_bytes {
        post(w, port, offset, head, now_ns)?;
        return post(w, port, offset + head.len(), body, now_ns);
    }
    if total > config.staging_bytes - port.used {
        flush_port(w, port, now_ns)?;
    }
    let local = config.window_bytes
        + port.spec.peer as usize * config.staging_bytes
        + port.used;
    let mem = unsafe { std::slice::from_raw_parts_mut(w.memory, w.memory_len) };
    mem[local..local + head.len()].copy_from_slice(head);
    mem[local + head.len()..local + head.len() + body.len()].copy_from_slice(body);
    let status = unsafe {
        (w.library.api.write)(
            port.peer,
            local as u64,
            offset as u64,
            total as u64,
        )
    };
    check(status)?;
    port.pending = true;
    port.used = (port.used + total).next_multiple_of(64);
    Ok(())
}

/// write2 and signal in one message: staged after the library's room for
/// its head, in one staging pass (upstream mcdma.zig:292 write2Signal —
/// the header's signature carries the same parts).
#[allow(clippy::too_many_arguments)]
fn write2_signal_parts(
    w: &Walk,
    port: &mut Port,
    offset: usize,
    head: &[u8],
    body: &[u8],
    flag: usize,
    value: u64,
    now_ns: u64,
) -> Result<(), RdmaError> {
    let config = w.config;
    let total = head.len() + body.len();
    let room = abi::WS_ROOM;
    if total + room > config.staging_bytes - port.used {
        flush_port(w, port, now_ns)?;
    }
    let local = config.window_bytes
        + port.spec.peer as usize * config.staging_bytes
        + port.used
        + room;
    let mem = unsafe { std::slice::from_raw_parts_mut(w.memory, w.memory_len) };
    mem[local..local + head.len()].copy_from_slice(head);
    mem[local + head.len()..local + head.len() + body.len()].copy_from_slice(body);
    let Some(ws) = w.library.write_signal else {
        return Err(RdmaError::AccessDenied);
    };
    let status = unsafe {
        ws(
            port.peer,
            local as u64,
            offset as u64,
            total as u64,
            flag as u64,
            value,
        )
    };
    check(status)?;
    port.pending = true;
    port.used = (port.used + room + total).next_multiple_of(64);
    Ok(())
}

/// Whether a port may run over the link kind MCDMA reported
/// (upstream mcdma.zig:139 accepts): Thunderbolt as before, or one
/// unbonded ConnectX link.
fn accepts(spec: &Link, link: i32) -> bool {
    if let Some(kind) = spec.kind
        && (kind == LinkKind::Cx5) != (link == ROCE)
    {
        return false;
    }
    if link == abi::THUNDERBOLT {
        return true;
    }
    link == ROCE && !spec.device.contains('+') && spec.ports.is_empty() && spec.peer_ports.is_empty()
}

impl Endpoint {
    /// A heap-owned endpoint keeps all thread and library references
    /// stable until deinit closes every port (upstream mcdma.zig:78
    /// create — the port's caller owns the value; the validations run
    /// before anything opens).
    pub fn create(library_path: &str, config: Config) -> Result<Endpoint, McdmaError> {
        if config.ranks == 0
            || config.ranks as usize > MAX_RANKS
            || config.rank >= config.ranks
            || config.links.len() >= config.ranks as usize
            || config.timeout_ns == 0
            || config.connect_timeout_ns == 0
            || config.window_bytes == 0
            || config.staging_bytes == 0
            || !config.window_bytes.is_multiple_of(ALIGNMENT)
            || !config.staging_bytes.is_multiple_of(ALIGNMENT)
        {
            return Err(McdmaError::InvalidConfig);
        }
        for (i, link) in config.links.iter().enumerate() {
            if link.peer >= config.ranks
                || link.peer == config.rank
                || link.port == 0
                || link.device.is_empty()
                || link.via.is_empty()
                || link.name.is_empty()
                || link.name.len() > 20
            {
                return Err(McdmaError::InvalidConfig);
            }
            if !PATH_MTUS.contains(&link.mtu) {
                return Err(McdmaError::InvalidConfig);
            }
            let old = &config.links[..i];
            if old
                .iter()
                .any(|o| o.peer == link.peer || o.device == link.device)
            {
                return Err(McdmaError::InvalidConfig);
            }
            let n = member_count(link)?;
            if let Some(kind) = link.kind {
                match kind {
                    LinkKind::Tb5 => {}
                    // MCDMA scans for a GID on Thunderbolt only and refuses
                    // a RoCE bond; port lists stay Thunderbolt's here
                    LinkKind::Cx5 => {
                        if link.gid < 0 {
                            return Err(McdmaError::NeedGidIndex);
                        }
                        if n > 1 || !link.ports.is_empty() || !link.peer_ports.is_empty() {
                            return Err(McdmaError::UnsupportedLink);
                        }
                    }
                    LinkKind::Local | LinkKind::Nccl => return Err(McdmaError::InvalidConfig),
                }
            }
        }
        let stage = (config.ranks as usize)
            .checked_mul(config.staging_bytes)
            .ok_or(McdmaError::InvalidConfig)?;
        let bytes = config
            .window_bytes
            .checked_add(stage)
            .ok_or(McdmaError::InvalidConfig)?;
        let library = abi::Library::open(library_path)?;
        for link in &config.links {
            let n = member_count(link)?;
            let supported: usize = library
                .max_links
                .map(|f| unsafe { f() } as usize)
                .unwrap_or(2);
            if n > supported
                || ((!link.ports.is_empty() || !link.peer_ports.is_empty())
                    && library.connect_links.is_none())
            {
                return Err(McdmaError::NeedNLinkLibrary);
            }
        }
        // the registered memory: one 16 KiB-aligned allocation, zeroed
        // (upstream's alignedAlloc + memset)
        let layout = std::alloc::Layout::from_size_align(bytes, ALIGNMENT)
            .map_err(|_| McdmaError::InvalidConfig)?;
        let memory = unsafe { std::alloc::alloc(layout) };
        if memory.is_null() {
            return Err(McdmaError::InvalidConfig);
        }
        unsafe { std::ptr::write_bytes(memory, 0, bytes) };
        let mut ports: Vec<Port> = config
            .links
            .iter()
            .map(|spec| Port {
                spec: spec.clone(),
                context: std::ptr::null_mut(),
                peer: std::ptr::null_mut(),
                used: 0,
                pending: false,
                status: 0,
                mutex: Lock::new(),
            })
            .collect();
        // upstream's errdefer closePorts: every refusal below tears the
        // opened ports down before the error returns
        let built = (|| -> Result<(), McdmaError> {
            for port in &mut ports {
                let Ok(device) = CString::new(port.spec.device.as_str()) else {
                    return Err(McdmaError::InvalidConfig);
                };
                let status = unsafe {
                    (library.api.open)(
                        device.as_ptr(),
                        port.spec.gid,
                        port.spec.mtu,
                        memory as *mut std::ffi::c_void,
                        bytes,
                        -1,
                        0,
                        abi::PROGRESS_THREAD,
                        &mut port.context,
                    )
                };
                if status != 0 || port.context.is_null() {
                    // UNSUPPORTED: a ConnectX bond or more than one queue
                    // pair (a Thunderbolt open never returns it)
                    return Err(if status == 2 {
                        McdmaError::UnsupportedLink
                    } else {
                        McdmaError::OpenFailed
                    });
                }
            }
            // one connect thread per port, joined before the checks
            // (upstream mcdma.zig:106-117)
            std::thread::scope(|s| {
                for port in &mut ports {
                    let library = &library;
                    let connect_timeout_ns = config.connect_timeout_ns;
                    s.spawn(move || {
                        connect_port(library, connect_timeout_ns, port);
                    });
                }
            });
            for port in &ports {
                if port.status != 0 || port.peer.is_null() {
                    return Err(McdmaError::ConnectFailed);
                }
                if !accepts(&port.spec, unsafe { (library.api.link)(port.peer) }) {
                    return Err(McdmaError::UnsupportedLink);
                }
                if unsafe { (library.api.peer_length)(port.peer) } != bytes as u64 {
                    return Err(McdmaError::WindowMismatch);
                }
            }
            Ok(())
        })();
        if let Err(err) = built {
            close_ports(&library, &mut ports);
            unsafe { std::alloc::dealloc(memory, layout) };
            return Err(err);
        }
        Ok(Endpoint {
            library,
            config,
            memory,
            memory_len: bytes,
            ports,
            deadline_ns: 0,
        })
    }

    /// The caller stops GPU access first; progress threads close before
    /// their registered memory or code is freed (upstream mcdma.zig:147
    /// deinit — the port's teardown closes the ports and frees the
    /// memory; the library's handle rides the Drop).
    pub fn deinit(&mut self) {
        if self.memory.is_null() {
            return;
        }
        close_ports(&self.library, &mut self.ports);
        self.ports.clear();
        if let Ok(layout) = std::alloc::Layout::from_size_align(self.memory_len, ALIGNMENT) {
            unsafe { std::alloc::dealloc(self.memory, layout) };
        }
        self.memory = std::ptr::null_mut();
    }

    /// MCDMA's first reason the link to `peer` went down, into `buf`;
    /// None while it is up or the library cannot say (upstream
    /// mcdma.zig:273  peerStatus — an atomic load in MCDMA: a waiting rank
    /// may poll it).
    pub fn peer_status<'a>(&self, peer: u32, buf: &'a mut [u8]) -> Option<&'a [u8]> {
        if buf.is_empty() {
            return None;
        }
        let idx = self.port_index(peer).ok()?;
        let port = &self.ports[idx];
        let status = self.library.peer_status?;
        let p = port.peer;
        if p.is_null() {
            return None;
        }
        buf[0] = 0;
        let rc = unsafe { status(p, buf.as_mut_ptr().cast::<std::ffi::c_char>(), buf.len()) };
        if rc != 5 {
            return None;
        }
        buf[buf.len() - 1] = 0;
        let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        Some(&buf[..end])
    }

    fn port_index(&self, peer: u32) -> Result<usize, RdmaError> {
        if peer >= self.config.ranks {
            return Err(RdmaError::NoSuchRank);
        }
        self.ports
            .iter()
            .position(|p| p.spec.peer == peer)
            .ok_or(RdmaError::NoSuchRank)
    }

    /// Send `len` bytes already in this rank's window at `local` to the
    /// peer's window at `offset`, then store `value` at its `flag`, in
    /// one message and without staging (upstream mcdma.zig:156
    /// writeSignalFrom — the library uses the room just before `local`
    /// for its head; the caller leaves the bytes unchanged until the
    /// peer has them, a reply from the peer that needed them being
    /// proof).
    pub fn write_signal_from(
        &mut self,
        peer: u32,
        local: usize,
        offset: usize,
        len: usize,
        flag: usize,
        value: u64,
    ) -> Result<(), RdmaError> {
        if len == 0 {
            // the library takes a zero-length write-and-signal as a
            // dead peer
            return self.signal(peer, flag, value);
        }
        if local < abi::WS_ROOM
            || !in_bounds(self.config.window_bytes, local - abi::WS_ROOM, len + abi::WS_ROOM)
            || !in_bounds(self.config.window_bytes, offset, len)
            || !in_bounds(self.config.window_bytes, flag, 8)
        {
            return Err(RdmaError::OutOfBounds);
        }
        if !flag.is_multiple_of(8) {
            return Err(RdmaError::Unaligned);
        }
        let now = words::now_ns();
        let deadline = end_of(now, self.config.timeout_ns, self.deadline_ns)?;
        let idx = self.port_index(peer)?;
        let Endpoint {
            library, ports, ..
        } = self;
        let port = &mut ports[idx];
        port.mutex.lock(deadline)?;
        let out = (|| {
            let Some(ws) = library.write_signal else {
                return Err(RdmaError::AccessDenied);
            };
            let status = unsafe {
                ws(
                    port.peer,
                    local as u64,
                    offset as u64,
                    len as u64,
                    flag as u64,
                    value,
                )
            };
            check(status)?;
            port.pending = true;
            Ok(())
        })();
        port.mutex.unlock();
        out
    }
}

/// Upstream's explicit teardown still runs through `deinit`; Drop makes
/// every early error path close the ports and free the registered window
/// once too (the second `deinit` is a no-op).
impl Drop for Endpoint {
    fn drop(&mut self) {
        self.deinit();
    }
}

impl Rdma for Endpoint {
    fn rank(&self) -> u32 {
        self.config.rank
    }

    fn size(&self) -> u32 {
        self.config.ranks
    }

    fn window(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.memory, self.config.window_bytes) }
    }

    fn write(&mut self, peer: u32, offset: usize, bytes: &[u8]) -> Result<(), RdmaError> {
        if !in_bounds(self.config.window_bytes, offset, bytes.len()) {
            return Err(RdmaError::OutOfBounds);
        }
        if peer == self.config.rank {
            // the local write: a copy into this rank's window (the
            // caller's bytes may overlap it — memmove's order)
            let dst = unsafe { self.memory.add(offset) };
            unsafe { std::ptr::copy(bytes.as_ptr(), dst, bytes.len()) };
            return Ok(());
        }
        let now = words::now_ns();
        let deadline = end_of(now, self.config.timeout_ns, self.deadline_ns)?;
        let idx = self.port_index(peer)?;
        let Endpoint {
            library,
            config,
            memory,
            memory_len,
            ports,
            deadline_ns,
        } = self;
        let walk = Walk {
            library,
            memory: *memory,
            memory_len: *memory_len,
            config,
            deadline_ns: *deadline_ns,
        };
        let port = &mut ports[idx];
        port.mutex.lock(deadline)?;
        let out = post(&walk, port, offset, bytes, now);
        port.mutex.unlock();
        out
    }

    fn write2(
        &mut self,
        peer: u32,
        offset: usize,
        head: &[u8],
        body: &[u8],
    ) -> Result<(), RdmaError> {
        let total = head.len() + body.len();
        if !in_bounds(self.config.window_bytes, offset, total) {
            return Err(RdmaError::OutOfBounds);
        }
        if peer == self.config.rank {
            let dst = unsafe { self.memory.add(offset) };
            unsafe { std::ptr::copy(head.as_ptr(), dst, head.len()) };
            unsafe { std::ptr::copy(body.as_ptr(), dst.add(head.len()), body.len()) };
            return Ok(());
        }
        let now = words::now_ns();
        let deadline = end_of(now, self.config.timeout_ns, self.deadline_ns)?;
        let idx = self.port_index(peer)?;
        let Endpoint {
            library,
            config,
            memory,
            memory_len,
            ports,
            deadline_ns,
        } = self;
        let walk = Walk {
            library,
            memory: *memory,
            memory_len: *memory_len,
            config,
            deadline_ns: *deadline_ns,
        };
        let port = &mut ports[idx];
        port.mutex.lock(deadline)?;
        let out = write2_parts(&walk, port, offset, head, body, now);
        port.mutex.unlock();
        out
    }

    fn signal(&mut self, peer: u32, offset: usize, value: u64) -> Result<(), RdmaError> {
        if !offset.is_multiple_of(8) {
            return Err(RdmaError::Unaligned);
        }
        if !in_bounds(self.config.window_bytes, offset, 8) {
            return Err(RdmaError::OutOfBounds);
        }
        if peer == self.config.rank {
            let at = unsafe { self.memory.add(offset) as *const AtomicU64 };
            unsafe { (*at).store(value, Ordering::Release) };
            return Ok(());
        }
        let now = words::now_ns();
        let deadline = end_of(now, self.config.timeout_ns, self.deadline_ns)?;
        let idx = self.port_index(peer)?;
        let Endpoint {
            library, ports, ..
        } = self;
        let port = &mut ports[idx];
        port.mutex.lock(deadline)?;
        let status = unsafe { (library.api.signal)(port.peer, offset as u64, value) };
        let out = check(status);
        if out.is_ok() {
            port.pending = true;
        }
        port.mutex.unlock();
        out
    }

    fn write2_signal(
        &mut self,
        peer: u32,
        offset: usize,
        head: &[u8],
        body: &[u8],
        flag: usize,
        value: u64,
    ) -> Result<(), RdmaError> {
        let total = head.len() + body.len();
        if total == 0 {
            // the library takes a zero-length write-and-signal as a
            // dead peer
            return self.signal(peer, flag, value);
        }
        if peer == self.config.rank || total + abi::WS_ROOM > self.config.staging_bytes {
            self.write2(peer, offset, head, body)?;
            return self.signal(peer, flag, value);
        }
        if !in_bounds(self.config.window_bytes, offset, total)
            || !in_bounds(self.config.window_bytes, flag, 8)
        {
            return Err(RdmaError::OutOfBounds);
        }
        if !flag.is_multiple_of(8) {
            return Err(RdmaError::Unaligned);
        }
        let now = words::now_ns();
        let deadline = end_of(now, self.config.timeout_ns, self.deadline_ns)?;
        let idx = self.port_index(peer)?;
        let Endpoint {
            library,
            config,
            memory,
            memory_len,
            ports,
            deadline_ns,
        } = self;
        let walk = Walk {
            library,
            memory: *memory,
            memory_len: *memory_len,
            config,
            deadline_ns: *deadline_ns,
        };
        let port = &mut ports[idx];
        port.mutex.lock(deadline)?;
        let out = write2_signal_parts(&walk, port, offset, head, body, flag, value, now);
        port.mutex.unlock();
        out
    }

    fn fetch_add(&mut self, _peer: u32, _offset: usize, _add: u64) -> Result<u64, RdmaError> {
        Err(RdmaError::AccessDenied)
    }

    fn read(&mut self, peer: u32, offset: usize, out: &mut [u8]) -> Result<(), RdmaError> {
        if peer != self.config.rank {
            return Err(RdmaError::AccessDenied);
        }
        if !in_bounds(self.config.window_bytes, offset, out.len()) {
            return Err(RdmaError::OutOfBounds);
        }
        let src = unsafe { self.memory.add(offset) };
        // the read out of this rank's window (the caller's bytes may
        // overlap it — memmove's order)
        unsafe { std::ptr::copy(src, out.as_mut_ptr(), out.len()) };
        Ok(())
    }

    fn flush(&mut self) -> Result<(), RdmaError> {
        let now = words::now_ns();
        for idx in 0..self.ports.len() {
            let deadline = end_of(now, self.config.timeout_ns, self.deadline_ns)?;
            let Endpoint {
                library,
                config,
                memory,
                memory_len,
                ports,
                deadline_ns,
            } = self;
            let walk = Walk {
                library,
                memory: *memory,
                memory_len: *memory_len,
                config,
                deadline_ns: *deadline_ns,
            };
            let port = &mut ports[idx];
            port.mutex.lock(deadline)?;
            let out = flush_port(&walk, port, now);
            port.mutex.unlock();
            out?;
        }
        Ok(())
    }

    fn link(&self, peer: u32) -> LinkKind {
        if peer == self.config.rank {
            LinkKind::Local
        } else {
            LinkKind::Tb5
        }
    }

    fn set_deadline(&mut self, deadline_ns: u64) {
        self.deadline_ns = deadline_ns;
    }
}

/// The region alias (upstream mcdma.zig:355 Region = Endpoint).
pub type Region = Endpoint;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn n_link_direct_configurations_reject_invalid_ports_and_vias_before_opening_verbs() {
        // upstream mcdma.zig:357's test
        let mut link = Link::new(1, "a+b+c+d", "en4/192.0.2.2", 7400, "pair");
        link.gid = -1;
        assert_eq!(member_count(&link).unwrap(), 4);
        link.ports = vec![7400, 7410, 7420, 7430];
        link.peer_ports = vec![7500, 7510, 7520, 7530];
        assert_eq!(member_count(&link).unwrap(), 4);
        link.peer_ports = vec![7500, 7500, 7520, 7530];
        assert_eq!(member_count(&link), Err(McdmaError::InvalidConfig));
        link.peer_ports = vec![7500, 7510, 0, 7530];
        assert_eq!(member_count(&link), Err(McdmaError::InvalidConfig));
        link.peer_ports = Vec::new();
        link.ports = Vec::new();
        link.port = 65534;
        assert_eq!(member_count(&link), Err(McdmaError::InvalidConfig));
        link.port = 7400;
        link.via = "en3+en4".to_string();
        assert_eq!(member_count(&link), Err(McdmaError::InvalidConfig));
    }

    #[test]
    fn the_endpoint_refuses_configs_before_anything_opens() {
        // the validations run before the library opens (upstream
        // mcdma.zig:79-95's gates; the port's shapes)
        let base = Config {
            rank: 0,
            ranks: 2,
            window_bytes: ALIGNMENT,
            staging_bytes: ALIGNMENT,
            links: Vec::new(),
            ..Config::default()
        };
        // links.len >= ranks refuses
        let mut c = base.clone();
        c.links = vec![
            Link::new(1, "a", "en0", 1, "n"),
            Link::new(1, "b", "en1", 1, "n"),
        ];
        assert!(matches!(
            Endpoint::create("/nonexistent/libmcdma-fabric.dylib", c),
            Err(McdmaError::InvalidConfig)
        ));
        // zero timeouts refuse
        let mut c = base.clone();
        c.timeout_ns = 0;
        assert!(matches!(
            Endpoint::create("/nonexistent/libmcdma-fabric.dylib", c),
            Err(McdmaError::InvalidConfig)
        ));
        // unaligned windows refuse
        let mut c = base;
        c.window_bytes = 4096;
        assert!(matches!(
            Endpoint::create("/nonexistent/libmcdma-fabric.dylib", c),
            Err(McdmaError::InvalidConfig)
        ));
    }
}
