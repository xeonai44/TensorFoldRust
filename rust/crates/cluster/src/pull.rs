//! Shard pulls over the cluster's links: a pull names a file range; the
//! holder answers with the bytes and their SHA-256.
//!
//! Port of `zig/src/cluster/pull.zig` (133 lines). The agent is
//! re-entrant exactly as upstream's: the pump advances every node's
//! loop, the membership hands each chunk back through the agent's own
//! sink, and the waiting pull reads it — the port carries the raw
//! self-references as the erased-pointer pattern (the Sim owns the
//! memberships, transports and the pump; the agents point into them),
//! the pending want riding a Cell.

use crate::checkpoint;
use crate::loader::{self, LoaderError};
use crate::membership;
use crate::node;
use crate::transport::{LinkId, Transport};
use crate::wire;
use sha2::Sha256;
use std::cell::{Cell, RefCell};
use std::path::PathBuf;

/// The chunk's outcome (upstream pull.zig:13 Status).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Ok = 0,
    Missing = 1,
    Failed = 2,
}

impl Status {
    fn from_u8(b: u8) -> Option<Status> {
        match b {
            0 => Some(Status::Ok),
            1 => Some(Status::Missing),
            2 => Some(Status::Failed),
            _ => None,
        }
    }
}

/// Bytes of a chunk message besides the payload: the header, id, status
/// and SHA-256 (upstream pull.zig:16 overhead).
pub const OVERHEAD: usize = wire::HEADER_BYTES + 4 + 1 + 32;

/// The pending want: the chunk's id, the caller's buffer, the answer
/// (upstream's inline struct at pull.zig:31 — the port's out is a raw
/// pointer into the loader's buffer, alive across the pull).
struct WantSlot {
    id: u32,
    out: *mut u8,
    len: usize,
    sha: [u8; 32],
    status: Option<Status>,
}

/// One node's side of pulls: it serves the files it holds and waits for
/// the chunks it asked for (upstream pull.zig:19 Agent — the
/// members/transport/pump pointers are the erased self-references: the
/// Sim owns them and the agent points into it, upstream's pointers
/// exactly).
pub struct Agent<'p> {
    pub dir: PathBuf,
    pub files: Vec<checkpoint::File>,
    members: *mut membership::Membership,
    t: *mut dyn Transport,
    pump: *mut (dyn FnMut() + 'p),
    pub sources: Vec<node::NodeId>,
    next_id: Cell<u32>,
    want: Cell<Option<WantSlot>>,
    pub served: Cell<u64>,
    out: RefCell<Vec<u8>>,
}

// SAFETY: the agent's raw pointers are the Sim's own fields (upstream
// hands the same pointers around; the walks are the host's single
// worker).
unsafe impl Send for Agent<'_> {}

impl<'p> Agent<'p> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        dir: PathBuf,
        files: Vec<checkpoint::File>,
        members: *mut membership::Membership,
        t: *mut dyn Transport,
        pump: *mut (dyn FnMut() + 'p),
        sources: Vec<node::NodeId>,
    ) -> Agent<'p> {
        Agent {
            dir,
            files,
            members,
            t,
            pump,
            sources,
            next_id: Cell::new(0),
            want: Cell::new(None),
            served: Cell::new(0),
            out: RefCell::new(Vec::new()),
        }
    }

    /// The membership's sink over this agent (upstream pull.zig:35
    /// sink — the port's handle takes &self, the sink's closure over
    /// the agent's address).
    pub fn handle(&self, link: LinkId, h: wire::Header, body: &[u8]) {
        let mut input = wire::In::new(body);
        match h.kind {
            wire::Kind::Pull => {
                let _ = self.serve(link, h.from, &mut input);
            }
            wire::Kind::Chunk => {
                let Ok(id) = input.int::<u32>() else {
                    return;
                };
                let Some(status) = input.int::<u8>().ok().and_then(Status::from_u8) else {
                    return;
                };
                let Ok(sha_bytes) = input.bytes(32) else {
                    return;
                };
                let sha: [u8; 32] = sha_bytes.try_into().expect("32 bytes");
                let Some(mut w) = self.want.take() else {
                    return;
                };
                if w.id != id {
                    self.want.set(Some(w));
                    return;
                }
                w.status = Some(status);
                w.sha = sha;
                if status == Status::Ok {
                    let dst =
                        unsafe { std::slice::from_raw_parts_mut(w.out, w.len) };
                    match input.bytes(w.len) {
                        Ok(data) => dst.copy_from_slice(data),
                        Err(_) => w.status = Some(Status::Failed),
                    }
                }
                self.want.set(Some(w));
            }
            _ => {}
        }
    }

    fn serve(
        &self,
        link: LinkId,
        to: node::NodeId,
        input: &mut wire::In,
    ) -> Result<(), wire::WireError> {
        let id = input.int::<u32>()?;
        let file = input.int::<u32>()?;
        let offset = input.int::<u64>()?;
        let len = input.int::<u32>()? as usize;
        let limit = unsafe { (*self.t).limit() };
        {
            let mut out = self.out.borrow_mut();
            if out.len() < limit {
                out.resize(limit, 0);
            }
        }
        // the file's bytes read before the Out borrows the buffer (one
        // borrow_mut for the whole serve)
        let data = self.files.get(file as usize).and_then(|f| {
            let path = self.dir.join(&f.name);
            let st = std::fs::metadata(&path).ok()?;
            if st.len() != f.size || offset + len as u64 > f.size {
                return None; // missing
            }
            let all = std::fs::read(&path).ok()?;
            Some(all[offset as usize..offset as usize + len].to_vec())
        });
        let mut out_buf = self.out.borrow_mut();
        let mut o = wire::Out::new(&mut out_buf);
        o.int(id)?;
        let data_at = o.at() + 1 + 32;
        let status = match &data {
            None => Status::Missing,
            Some(bytes) => {
                o.from(data_at)[..len].copy_from_slice(bytes);
                Status::Ok
            }
        };
        o.int(status as u8)?;
        let mut sha = [0u8; 32];
        if status == Status::Ok {
            use sha2::Digest;
            let d = Sha256::digest(&o.from(data_at)[..len]);
            sha.copy_from_slice(&d);
        }
        o.bytes(&sha)?;
        if status == Status::Ok {
            o.skip(len);
        }
        if status == Status::Ok {
            self.served.set(self.served.get() + 1);
        }
        let msg = o.finish(wire::Header {
            kind: wire::Kind::Chunk,
            from: unsafe { (*self.members).me.id },
            to,
            ..wire::Header::default()
        });
        let _ = unsafe { (*self.t).send(link, msg) };
        Ok(())
    }

    /// loader.Source: ask each source node in turn until one holds the
    /// file; chunks larger than a message are split (upstream pull.zig:104
    /// pullFn — the pump's steps deliver the chunk into the want).
    fn pull_chunk(&self, file: u32, offset: u64, out: &mut [u8]) -> Result<[u8; 32], LoaderError> {
        let room = unsafe { (*self.t).limit().saturating_sub(OVERHEAD) };
        if out.len() > room {
            return Err(LoaderError::SizeMismatch);
        }
        for src in &self.sources {
            if *src == unsafe { (*self.members).me.id } {
                continue;
            }
            let Some(via) = (unsafe { (*self.members).find(*src) }).and_then(|m| m.route) else {
                continue;
            };
            let id = self.next_id.get() + 1;
            self.next_id.set(id);
            self.want.set(Some(WantSlot {
                id,
                out: out.as_mut_ptr(),
                len: out.len(),
                sha: [0; 32],
                status: None,
            }));
            let mut req = [0u8; 64];
            let mut o = wire::Out::new(&mut req);
            let _ = o.int(id);
            let _ = o.int(file);
            let _ = o.int(offset);
            let _ = o.int(out.len() as u32);
            let msg = o.finish(wire::Header {
                kind: wire::Kind::Pull,
                from: unsafe { (*self.members).me.id },
                to: *src,
                ..wire::Header::default()
            });
            if unsafe { (*self.t).send(via, msg) }.is_err() {
                self.want.set(None);
                continue;
            }
            let mut spins = 0u32;
            loop {
                let pending = self
                    .want
                    .take()
                    .map(|w| {
                        let pending = w.status.is_none();
                        self.want.set(Some(w));
                        pending
                    })
                    .unwrap_or(false);
                if !pending || spins >= 10_000 {
                    break;
                }
                unsafe { (*self.pump)() };
                spins += 1;
            }
            let Some(got) = self.want.take() else {
                continue;
            };
            if got.status == Some(Status::Ok) {
                return Ok(got.sha);
            }
        }
        Err(LoaderError::MissingShard)
    }
}

impl loader::Source for Agent<'_> {
    fn pull(
        &mut self,
        file: u32,
        offset: u64,
        out: &mut [u8],
    ) -> Result<[u8; 32], LoaderError> {
        self.pull_chunk(file, offset, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::{self, Spec};
    use crate::fake_net::Net;
    use crate::loader;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// Two nodes on the fake network: the one without a shard pulls its
    /// ranges from the one with it (upstream pull_test.zig:13 Sim).
    struct Sim {
        net: Net,
        members: Vec<membership::Membership>,
        transports: Vec<crate::fake_net::Endpoint>,
        agents: Vec<Agent<'static>>,
        now: AtomicU64,
        pump: Box<dyn FnMut()>,
    }

    impl Sim {
        fn new() -> Box<Sim> {
            let net = Net::init(2, 2);
            net.cable(0, 0, 1, 1);
            let mut sim = Box::new(Sim {
                net,
                members: vec![
                    membership::Membership::new(
                        membership::Config::default(),
                        node::Inventory {
                            id: 1,
                            ..node::Inventory::default()
                        },
                        1,
                    ),
                    membership::Membership::new(
                        membership::Config::default(),
                        node::Inventory {
                            id: 2,
                            ..node::Inventory::default()
                        },
                        1,
                    ),
                ],
                transports: vec![],
                agents: vec![],
                now: AtomicU64::new(0),
                pump: Box::new(|| {}),
            });
            for i in 0..2 {
                sim.transports.push(sim.net.transport(i));
            }
            // the pump steps every membership with its agent's sink
            // (upstream Sim.pump; the self-reference rides the erased
            // pointer)
            let sim_ptr: *mut Sim = &mut *sim;
            sim.pump = Box::new(move || {
                let s = unsafe { &mut *sim_ptr };
                let now = s.now.fetch_add(1_000_000, Ordering::Relaxed) + 1_000_000;
                for i in 0..2 {
                    let sim: &mut Sim = unsafe { &mut *sim_ptr };
                    let agent: *mut Agent = &mut sim.agents[i];
                    let mut sink = move |link, h, body: &[u8]| {
                        unsafe { (*agent).handle(link, h, body) }
                    };
                    let m: &mut membership::Membership = &mut sim.members[i];
                    let t: &mut dyn Transport = &mut s.transports[i];
                    m.step(now, t, Some(&mut sink)).unwrap();
                }
            });
            let pump_ptr: *mut (dyn FnMut() + 'static) = &mut *sim.pump;
            let files: Vec<checkpoint::File> = Vec::new();
            for i in 0..2u8 {
                let members: *mut membership::Membership =
                    &mut sim.members[i as usize];
                let t: *mut dyn Transport = &mut sim.transports[i as usize];
                sim.agents.push(Agent::new(
                    PathBuf::new(),
                    files.clone(),
                    members,
                    t,
                    pump_ptr,
                    vec![1, 2],
                ));
            }
            sim
        }
    }

    #[test]
    fn a_node_pulls_a_missing_shards_ranges_from_its_peer_over_the_links_and_loads_it() {
        // upstream pull_test.zig:26's test
        let have = std::env::temp_dir().join(format!(
            "tf-pull-have-{}-{}",
            std::process::id(),
            line!()
        ));
        let lack = std::env::temp_dir().join(format!(
            "tf-pull-lack-{}-{}",
            std::process::id(),
            line!()
        ));
        let _ = std::fs::remove_dir_all(&have);
        let _ = std::fs::remove_dir_all(&lack);
        std::fs::create_dir_all(&have).unwrap();
        std::fs::create_dir_all(&lack).unwrap();
        let bytes = checkpoint::image(&[
            Spec {
                name: "model.layers.0.mlp.experts.0.down_proj.weight",
                dtype: "U8",
                shape: &[100, 900],
                fill: 7,
            },
            Spec {
                name: "model.layers.0.mlp.experts.1.down_proj.weight",
                dtype: "U8",
                shape: &[100, 900],
                fill: 8,
            },
        ])
        .unwrap();
        std::fs::write(have.join("model.safetensors"), &bytes).unwrap();
        let files = vec![checkpoint::File {
            name: "model.safetensors".to_string(),
            size: bytes.len() as u64,
            sha256: None,
        }];
        let mut sim = Sim::new();
        for (i, ag) in sim.agents.iter_mut().enumerate() {
            ag.dir = if i == 0 {
                have.clone()
            } else {
                lack.clone()
            };
            ag.files = files.clone();
        }
        for _ in 0..400 {
            (sim.pump)();
        }
        assert!(sim.members[1].settled());
        let header = bytes.len() as u64 - 180_000;
        let ranges = [loader::Range {
            file: 0,
            offset: header + 90_000,
            len: 90_000,
        }];
        struct Check {
            want: Vec<u8>,
        }
        impl loader::Sink for Check {
            fn run(
                &mut self,
                r: loader::Range,
                view_offset: u64,
                view: &[u8],
            ) -> Result<(), loader::LoaderError> {
                assert_eq!(
                    &self.want[r.offset as usize..(r.offset + r.len) as usize],
                    &view[(r.offset - view_offset) as usize..]
                        [..r.len as usize]
                );
                Ok(())
            }
        }
        let mut check = Check {
            want: bytes.clone(),
        };
        let src: &mut dyn loader::Source = &mut sim.agents[1];
        let rep = loader::load(
            &lack,
            loader::Options {
                files: &files,
                chunk: 32 << 10,
                verify: false,
            },
            &ranges,
            Some(src),
            &mut check,
            None,
        )
        .unwrap();
        assert_eq!(rep.pulled_bytes, 90_000);
        assert_eq!(sim.agents[0].served.get(), 3);
        for b in &bytes[(header + 90_000) as usize..(header + 90_010) as usize] {
            assert_eq!(*b, 8);
        }
        let _ = std::fs::remove_dir_all(&have);
        let _ = std::fs::remove_dir_all(&lack);
    }
}
