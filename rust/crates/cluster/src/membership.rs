//! Who is in the cluster: hellos and heartbeats over the RDMA links,
//! gossip for nodes further away, one leader, agreed views.
//!
//! Port of `zig/src/cluster/membership.zig` (411 lines). The walks ride
//! index-based member access where upstream mutates through pointers
//! (Rust's borrows), and the sink rides `&mut dyn FnMut` where upstream
//! carries a ctx pointer. The view's digest is the incremental Wyhash
//! over the sorted ids and their incarnations (seed "VIEW").

use crate::node;
use crate::transport::{self, LinkId, Transport};
use crate::wire;
use tensorfold_core::wyhash::Wyhash;

/// A member's liveness (upstream membership.zig:12 State).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    Alive = 1,
    Suspect = 2,
    Dead = 3,
    Left = 4,
}

/// A member's load phase (upstream membership.zig:13 Phase).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Idle = 0,
    Planned = 1,
    Loading = 2,
    Ready = 3,
    Failed = 4,
}

impl State {
    fn from_u8(b: u8) -> Option<State> {
        match b {
            1 => Some(State::Alive),
            2 => Some(State::Suspect),
            3 => Some(State::Dead),
            4 => Some(State::Left),
            _ => None,
        }
    }
}

impl Phase {
    fn from_u8(b: u8) -> Option<Phase> {
        match b {
            0 => Some(Phase::Idle),
            1 => Some(Phase::Planned),
            2 => Some(Phase::Loading),
            3 => Some(Phase::Ready),
            4 => Some(Phase::Failed),
            _ => None,
        }
    }
}

/// The timers (upstream membership.zig:15 Config — the defaults as
/// `Default`).
#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub beat_ns: u64,
    pub suspect_ns: u64,
    pub dead_ns: u64,
    pub max_hops: u8,
}

impl Default for Config {
    fn default() -> Config {
        Config {
            beat_ns: 100 * 1_000_000,
            suspect_ns: 600 * 1_000_000,
            dead_ns: 3 * 1_000_000_000,
            max_hops: 8,
        }
    }
}

/// What every node gossips about each member, itself included (upstream
/// membership.zig:23 Entry).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Entry {
    pub id: node::NodeId,
    pub incarnation: u64,
    pub counter: u64,
    pub epoch: u64,
    pub digest: u64,
    pub plan: u64,
    pub state: State,
    pub phase: Phase,
    /// The member's load progress in basis points.
    pub progress: u16,
}

impl Default for Entry {
    fn default() -> Entry {
        Entry {
            id: 0,
            incarnation: 0,
            counter: 0,
            epoch: 0,
            digest: 0,
            plan: 0,
            state: State::Alive,
            phase: Phase::Idle,
            progress: 0,
        }
    }
}

impl Entry {
    fn put(&self, o: &mut wire::Out) -> Result<(), wire::WireError> {
        for v in [self.id, self.incarnation, self.counter, self.epoch, self.digest, self.plan] {
            o.int(v)?;
        }
        o.int(self.state as u8)?;
        o.int(self.phase as u8)?;
        o.int(self.progress)?;
        Ok(())
    }

    fn get(i: &mut wire::In) -> Result<Entry, wire::WireError> {
        let id = i.int()?;
        let incarnation = i.int()?;
        let counter = i.int()?;
        let epoch = i.int()?;
        let digest = i.int()?;
        let plan = i.int()?;
        let state = State::from_u8(i.int()?).ok_or(wire::WireError::Corrupt)?;
        let phase = Phase::from_u8(i.int()?).ok_or(wire::WireError::Corrupt)?;
        let progress = i.int()?;
        Ok(Entry {
            id,
            incarnation,
            counter,
            epoch,
            digest,
            plan,
            state,
            phase,
            progress,
        })
    }
}

/// One member's local view (upstream membership.zig:57 Member).
#[derive(Clone, Debug)]
pub struct Member {
    pub entry: Entry,
    pub inv: node::Inventory,
    pub known: bool,
    /// Local time its counter last rose.
    pub heard: u64,
    /// The link its freshest news came through (the next hop toward it).
    pub route: Option<LinkId>,
    pub asked: u64,
}

/// What the walk noted (upstream membership.zig:68 Event).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    Joined(node::NodeId),
    Suspect(node::NodeId),
    Dead(node::NodeId),
    Left(node::NodeId),
    Leader(node::NodeId),
    View(u64),
}

/// The walk's message sink for kinds the membership does not handle —
/// pulls, chunks — addressed to this node (upstream membership.zig:71
/// Sink as the port's closure).
pub type Sink<'a> = dyn FnMut(LinkId, wire::Header, &[u8]) + 'a;

/// The membership walk (upstream membership.zig:76 Membership).
pub struct Membership {
    pub cfg: Config,
    pub me: Entry,
    pub inv: node::Inventory,
    /// the members in id order (the status page reads them; upstream's
    /// membership.zig:81 list)
    pub members: Vec<Member>,
    peer: [Option<node::NodeId>; transport::MAX_LINKS],
    peer_inc: [u64; transport::MAX_LINKS],
    greeted: [bool; transport::MAX_LINKS],
    was_up: [bool; transport::MAX_LINKS],
    pub leader: node::NodeId,
    pub ids: Vec<node::NodeId>,
    last_beat: Option<u64>,
    pub events: Vec<Event>,
    out: Vec<u8>,
    small: Vec<u8>,
    rx: Vec<u8>,
}

impl Membership {
    pub fn new(cfg: Config, inv: node::Inventory, incarnation: u64) -> Membership {
        Membership {
            cfg,
            me: Entry {
                id: inv.id,
                incarnation,
                ..Entry::default()
            },
            inv: inv.clone(),
            members: Vec::new(),
            peer: [None; transport::MAX_LINKS],
            peer_inc: [0; transport::MAX_LINKS],
            greeted: [false; transport::MAX_LINKS],
            was_up: [false; transport::MAX_LINKS],
            leader: inv.id,
            ids: Vec::new(),
            last_beat: None,
            events: Vec::new(),
            out: Vec::new(),
            small: Vec::new(),
            rx: Vec::new(),
        }
    }

    pub fn find(&self, id: node::NodeId) -> Option<&Member> {
        self.members.iter().find(|x| x.entry.id == id)
    }

    pub fn find_mut(&mut self, id: node::NodeId) -> Option<&mut Member> {
        self.members.iter_mut().find(|x| x.entry.id == id)
    }

    fn find_ix(&self, id: node::NodeId) -> Option<usize> {
        self.members.iter().position(|x| x.entry.id == id)
    }

    /// Insert in id order, returning the index (upstream membership.zig:112
    /// add).
    fn add(&mut self, e: Entry, now: u64, route: Option<LinkId>) -> usize {
        let mut at = 0usize;
        while at < self.members.len() && self.members[at].entry.id < e.id {
            at += 1;
        }
        self.members.insert(
            at,
            Member {
                entry: e,
                inv: node::Inventory::default(),
                known: false,
                heard: now,
                route,
                asked: 0,
            },
        );
        at
    }

    fn note(&mut self, e: Event) {
        self.events.push(e);
    }

    /// Receive and handle every waiting message, relay those for others,
    /// send beats when due, and age silent members (upstream
    /// membership.zig:124 step).
    pub fn step(
        &mut self,
        now: u64,
        t: &mut dyn Transport,
        mut sink: Option<&mut Sink>,
    ) -> Result<(), wire::WireError> {
        if self.rx.len() < t.limit() {
            self.rx = vec![0; t.limit()];
            self.out = vec![0; 64 << 10];
            self.small = vec![0; 4 << 10];
        }
        if self.me.state == State::Left {
            return Ok(());
        }
        self.link_states(t);
        // the receive buffer rides beside the walk (upstream reads into
        // m.rx and passes the slice)
        let mut rx = std::mem::take(&mut self.rx);
        while let Some(r) = t.recv(&mut rx) {
            let data = rx[..r.len].to_vec();
            self.receive(now, t, r.link, &data, sink.as_deref_mut())?;
        }
        self.rx = rx;
        if self.last_beat.is_none_or(|b| now - b >= self.cfg.beat_ns) {
            self.last_beat = Some(now);
            self.me.counter += 1;
            self.beat(now, t)?;
        }
        self.age(now);
        self.recompute();
        Ok(())
    }

    fn link_states(&mut self, t: &mut dyn Transport) {
        let mut ls = Vec::new();
        ls.resize_with(transport::MAX_LINKS, transport::Link::default);
        let n = t.links(&mut ls);
        for l in &ls[..n] {
            if l.id as usize >= transport::MAX_LINKS {
                continue;
            }
            let id = l.id as usize;
            if !l.up && self.was_up[id] {
                self.peer[id] = None;
                self.greeted[id] = false;
                for x in self.members.iter_mut() {
                    if x.route == Some(l.id) {
                        x.route = None;
                    }
                }
            }
            self.was_up[id] = l.up;
        }
    }

    fn receive(
        &mut self,
        now: u64,
        t: &mut dyn Transport,
        link: LinkId,
        raw: &[u8],
        sink: Option<&mut Sink>,
    ) -> Result<(), wire::WireError> {
        let Ok(msg) = wire::open(raw) else {
            return Ok(());
        };
        let h = msg.header;
        if h.from == self.me.id {
            return Ok(());
        }
        if h.to != 0 && h.to != self.me.id {
            self.relay(t, h, raw);
            return Ok(());
        }
        let mut input = wire::In::new(msg.body);
        match h.kind {
            wire::Kind::Hello => self.on_hello(now, t, link, h.from, &mut input)?,
            wire::Kind::Beat => {
                let n = input.int::<u16>()?;
                for _ in 0..n {
                    let e = Entry::get(&mut input)?;
                    self.merge(e, link, now);
                }
            }
            wire::Kind::Leave => {
                if let Some(ix) = self.find_ix(h.from) {
                    let inc = input.int::<u64>()?;
                    let x = &mut self.members[ix];
                    if inc >= x.entry.incarnation && x.entry.state != State::Left {
                        x.entry.state = State::Left;
                        let id = x.entry.id;
                        self.note(Event::Left(id));
                    }
                }
            }
            wire::Kind::Want => self.send_inventory(t, h.from)?,
            wire::Kind::Inventory => {
                let inv = wire::get_inventory(&mut input)?;
                if let Some(x) = self.find_mut(inv.id) {
                    x.inv = inv;
                    x.known = true;
                }
            }
            _ => {
                if let Some(s) = sink {
                    s(link, h, msg.body);
                }
            }
        }
        Ok(())
    }

    fn relay(&mut self, t: &mut dyn Transport, h: wire::Header, raw: &[u8]) {
        if h.hops >= self.cfg.max_hops {
            return;
        }
        let Some(ix) = self.find_ix(h.to) else {
            return;
        };
        let Some(via) = self.members[ix].route else {
            return;
        };
        let mut msg = raw.to_vec();
        wire::set_hops(&mut msg, h.hops + 1);
        let _ = t.send(via, &msg);
    }

    fn on_hello(
        &mut self,
        now: u64,
        t: &mut dyn Transport,
        link: LinkId,
        from: node::NodeId,
        input: &mut wire::In,
    ) -> Result<(), wire::WireError> {
        let inc = input.int::<u64>()?;
        let inv = wire::get_inventory(input)?;
        let ix = match self.find_ix(from) {
            Some(ix) => {
                let e = &mut self.members[ix].entry;
                if inc > e.incarnation {
                    let was = e.state;
                    *e = Entry {
                        id: from,
                        incarnation: inc,
                        ..Entry::default()
                    };
                    if was != State::Alive && was != State::Suspect {
                        self.note(Event::Joined(from));
                    }
                }
                ix
            }
            None => {
                let ix = self.add(
                    Entry {
                        id: from,
                        incarnation: inc,
                        ..Entry::default()
                    },
                    now,
                    Some(link),
                );
                self.note(Event::Joined(from));
                ix
            }
        };
        {
            let x = &mut self.members[ix];
            if x.entry.incarnation == inc
                && (x.entry.state == State::Alive || x.entry.state == State::Suspect)
            {
                x.entry.state = State::Alive;
                x.heard = now;
                x.route = Some(link);
            }
            x.inv = inv;
            x.known = true;
        }
        if link as usize >= transport::MAX_LINKS {
            return Ok(());
        }
        let li = link as usize;
        if self.peer[li] != Some(from) || self.peer_inc[li] != inc {
            self.peer[li] = Some(from);
            self.peer_inc[li] = inc;
            self.greeted[li] = false;
        }
        if !self.greeted[li] {
            self.greeted[li] = true;
            let hello = self.hello()?;
            let _ = t.send(link, &hello);
        }
        Ok(())
    }

    fn merge(&mut self, e: Entry, link: LinkId, now: u64) {
        if e.id == self.me.id {
            if (e.state == State::Suspect || e.state == State::Dead)
                && e.incarnation >= self.me.incarnation
            {
                self.me.incarnation = e.incarnation + 1;
            }
            return;
        }
        let Some(ix) = self.find_ix(e.id) else {
            let fresh = e.state == State::Alive || e.state == State::Suspect;
            let ix = self.add(e, now, if fresh { Some(link) } else { None });
            if fresh {
                self.members[ix].entry.state = State::Alive;
                self.note(Event::Joined(e.id));
            }
            return;
        };
        let gone = e.state == State::Dead || e.state == State::Left;
        let x = &mut self.members[ix];
        if e.incarnation > x.entry.incarnation {
            let was = x.entry.state;
            x.entry = e;
            x.entry.state = if gone { e.state } else { State::Alive };
            x.heard = now;
            x.route = Some(link);
            if !gone && was != State::Alive && was != State::Suspect {
                self.note(Event::Joined(e.id));
            }
            return;
        }
        if e.incarnation < x.entry.incarnation {
            return;
        }
        if gone {
            if x.entry.state == State::Alive || x.entry.state == State::Suspect {
                x.entry.state = e.state;
                self.note(if e.state == State::Left {
                    Event::Left(e.id)
                } else {
                    Event::Dead(e.id)
                });
            }
            return;
        }
        if e.counter <= x.entry.counter
            || (x.entry.state != State::Alive && x.entry.state != State::Suspect)
        {
            return;
        }
        x.entry = e;
        x.entry.state = State::Alive;
        x.heard = now;
        x.route = Some(link);
    }

    fn hello(&mut self) -> Result<Vec<u8>, wire::WireError> {
        let mut o = wire::Out::new(&mut self.small);
        o.int(self.me.incarnation)?;
        wire::put_inventory(&mut o, &self.inv)?;
        Ok(o
            .finish(wire::Header {
                kind: wire::Kind::Hello,
                from: self.me.id,
                ..wire::Header::default()
            })
            .to_vec())
    }

    fn beat(&mut self, now: u64, t: &mut dyn Transport) -> Result<(), wire::WireError> {
        let msg = {
            let mut o = wire::Out::new(&mut self.out);
            o.int(self.members.len() as u16 + 1)?;
            self.me.put(&mut o)?;
            for x in &self.members {
                x.entry.put(&mut o)?;
            }
            o.finish(wire::Header {
                kind: wire::Kind::Beat,
                from: self.me.id,
                ..wire::Header::default()
            })
            .to_vec()
        };
        let mut ls = Vec::new();
        ls.resize_with(transport::MAX_LINKS, transport::Link::default);
        let n = t.links(&mut ls);
        for l in &ls[..n] {
            if !l.up || l.id as usize >= transport::MAX_LINKS {
                continue;
            }
            let li = l.id as usize;
            let out = if self.peer[li].is_none() {
                self.hello()?
            } else {
                msg.clone()
            };
            let _ = t.send(l.id, &out);
        }
        for ix in 0..self.members.len() {
            let (known, state, route, asked, id) = {
                let x = &self.members[ix];
                (
                    x.known,
                    x.entry.state,
                    x.route,
                    x.asked,
                    x.entry.id,
                )
            };
            if known || state != State::Alive || route.is_none() {
                continue;
            }
            if asked != 0 && now.saturating_sub(asked) < 10 * self.cfg.beat_ns {
                continue;
            }
            self.members[ix].asked = now;
            // upstream sends the want with an empty body over the small
            // buffer (membership.zig:291-292)
            let mut w = wire::Out::new(&mut self.small);
            let msg = w
                .finish(wire::Header {
                    kind: wire::Kind::Want,
                    from: self.me.id,
                    to: id,
                    ..wire::Header::default()
                })
                .to_vec();
            let _ = t.send(route.unwrap(), &msg);
        }
        Ok(())
    }

    fn send_inventory(&mut self, t: &mut dyn Transport, to: node::NodeId) -> Result<(), wire::WireError> {
        let Some(ix) = self.find_ix(to) else {
            return Ok(());
        };
        let Some(via) = self.members[ix].route else {
            return Ok(());
        };
        let msg = {
            let mut o = wire::Out::new(&mut self.small);
            wire::put_inventory(&mut o, &self.inv)?;
            o.finish(wire::Header {
                kind: wire::Kind::Inventory,
                from: self.me.id,
                to,
                ..wire::Header::default()
            })
            .to_vec()
        };
        let _ = t.send(via, &msg);
        Ok(())
    }

    fn age(&mut self, now: u64) {
        for ix in 0..self.members.len() {
            let x = &self.members[ix];
            if x.entry.state != State::Alive && x.entry.state != State::Suspect {
                continue;
            }
            let quiet = now.saturating_sub(x.heard);
            if quiet >= self.cfg.dead_ns {
                let id = x.entry.id;
                self.members[ix].entry.state = State::Dead;
                self.note(Event::Dead(id));
            } else if quiet >= self.cfg.suspect_ns && x.entry.state == State::Alive {
                let id = x.entry.id;
                self.members[ix].entry.state = State::Suspect;
                self.note(Event::Suspect(id));
            }
        }
    }

    /// The view is this node plus every alive or suspect member; the
    /// leader is its lowest id (upstream membership.zig:319 recompute).
    fn recompute(&mut self) {
        self.ids.clear();
        self.ids.push(self.me.id);
        let mut h = Wyhash::init(0x5649_4557);
        let mut highest = self.me.epoch;
        for x in &self.members {
            highest = highest.max(x.entry.epoch);
            if x.entry.state == State::Alive || x.entry.state == State::Suspect {
                self.ids.push(x.entry.id);
            }
        }
        self.ids.sort_unstable();
        for id in &self.ids {
            h.update(&id.to_le_bytes());
            let inc = if *id == self.me.id {
                self.me.incarnation
            } else {
                self.find(*id).expect("the view member").entry.incarnation
            };
            h.update(&inc.to_le_bytes());
        }
        let digest = h.final_();
        let leader = self.ids[0];
        if leader != self.leader {
            self.leader = leader;
            self.note(Event::Leader(leader));
        }
        if leader == self.me.id {
            if digest != self.me.digest {
                self.me.epoch = highest + 1;
                self.me.digest = digest;
                self.note(Event::View(self.me.epoch));
            }
            return;
        }
        let l = self.find(leader).expect("the leader").entry;
        if l.digest == digest && (l.epoch != self.me.epoch || self.me.digest != digest) {
            self.me.epoch = l.epoch;
            self.me.digest = digest;
            self.note(Event::View(self.me.epoch));
        } else if l.digest != digest {
            self.me.digest = digest;
        }
    }

    /// Every view member is alive, known, and reports this node's epoch
    /// and digest (upstream membership.zig:359 settled).
    pub fn settled(&self) -> bool {
        for id in &self.ids {
            if *id == self.me.id {
                continue;
            }
            let Some(x) = self.find(*id) else {
                return false;
            };
            if x.entry.state != State::Alive || !x.known {
                return false;
            }
            if x.entry.epoch != self.me.epoch || x.entry.digest != self.me.digest {
                return false;
            }
        }
        true
    }

    /// Settled, and every view member has computed the plan with digest
    /// `plan` (upstream membership.zig:370 agreed).
    pub fn agreed(&self, plan: u64) -> bool {
        if !self.settled() || self.me.plan != plan {
            return false;
        }
        for id in &self.ids {
            if *id != self.me.id && self.find(*id).map(|x| x.entry.plan) != Some(plan) {
                return false;
            }
        }
        true
    }

    pub fn set_plan(&mut self, digest: u64) {
        self.me.plan = digest;
    }

    pub fn set_progress(&mut self, phase: Phase, basis_points: u16) {
        self.me.phase = phase;
        self.me.progress = basis_points;
    }

    /// The view's inventories in id order (the planner's input); copied
    /// out where upstream's views live until the next step (upstream
    /// membership.zig:388 inventories).
    pub fn inventories(&self, out: &mut [node::Inventory]) -> usize {
        let mut k = 0usize;
        for id in &self.ids {
            if k == out.len() {
                break;
            }
            out[k] = if *id == self.me.id {
                self.inv.clone()
            } else {
                self.find(*id).expect("the view member").inv.clone()
            };
            k += 1;
        }
        k
    }

    /// Say goodbye on every link; the others drop this node at once
    /// instead of waiting out the timeout (upstream membership.zig:399
    /// leave).
    pub fn leave(&mut self, t: &mut dyn Transport) -> Result<(), wire::WireError> {
        let msg = {
            let mut o = wire::Out::new(&mut self.small);
            o.int(self.me.incarnation)?;
            o.finish(wire::Header {
                kind: wire::Kind::Leave,
                from: self.me.id,
                ..wire::Header::default()
            })
            .to_vec()
        };
        let mut ls = Vec::new();
        ls.resize_with(transport::MAX_LINKS, transport::Link::default);
        let n = t.links(&mut ls);
        for l in &ls[..n] {
            if l.up {
                let _ = t.send(l.id, &msg);
            }
        }
        self.me.state = State::Left;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fake_net::Net;
    use crate::node::{Inventory, Name, GIB};

    const MS: u64 = 1_000_000;

    /// Four in-process nodes over the fake network (upstream
    /// membership_test.zig:10 Sim).
    struct Sim {
        net: Net,
        nodes: Vec<Membership>,
        up: [bool; 4],
        now: u64,
    }

    impl Sim {
        fn new(cables: &[[u8; 4]]) -> Sim {
            let net = Net::init(4, 6);
            for c in cables {
                net.cable(c[0], c[1], c[2], c[3]);
            }
            let nodes = (0..4u64)
                .map(|i| {
                    let inv = Inventory {
                        id: 100 + 10 * i,
                        name: Name::of("n"),
                        memory: 512 * GIB,
                        ..Inventory::default()
                    };
                    Membership::new(Config::default(), inv, 1)
                })
                .collect();
            Sim {
                net,
                nodes,
                up: [true; 4],
                now: 0,
            }
        }

        fn run(&mut self, ns: u64) {
            let end = self.now + ns;
            while self.now < end {
                self.now += 10 * MS;
                for i in 0..4 {
                    if self.up[i] {
                        let mut ep = self.net.transport(i as u8);
                        self.nodes[i].step(self.now, &mut ep, None).unwrap();
                    }
                }
            }
        }

        fn crash(&mut self, i: u8) {
            self.up[i as usize] = false;
            self.net.kill(i);
        }

        /// Every running node has a settled view of exactly `want` ids
        /// with the same epoch and leader (upstream membership_test.zig:46
        /// agree).
        fn agree(&self, want: &[u64]) {
            let mut epoch: Option<u64> = None;
            for (i, m) in self.nodes.iter().enumerate() {
                if !self.up[i] || m.me.state == State::Left {
                    continue;
                }
                assert!(m.settled(), "node {i} not settled");
                assert_eq!(m.ids, want);
                assert_eq!(m.leader, want[0]);
                match epoch {
                    Some(e) => assert_eq!(e, m.me.epoch),
                    None => epoch = Some(m.me.epoch),
                }
            }
        }
    }

    /// The six-cable mesh (upstream membership_test.zig:58).
    const MESH: [[u8; 4]; 6] = [
        [0, 1, 3, 1],
        [0, 2, 2, 2],
        [0, 3, 1, 3],
        [1, 1, 2, 1],
        [1, 2, 3, 2],
        [2, 3, 3, 3],
    ];

    #[test]
    fn a_four_node_mesh_joins_elects_the_lowest_id_and_agrees_on_one_view_and_its_inventories() {
        // upstream membership_test.zig:60's test
        let mut s = Sim::new(&MESH);
        s.run(500 * MS);
        s.agree(&[100, 110, 120, 130]);
        let mut invs: Vec<Inventory> = (0..4).map(|_| Inventory::default()).collect();
        assert_eq!(s.nodes[2].inventories(&mut invs), 4);
        assert_eq!(invs[3].id, 130);
        for m in &mut s.nodes {
            m.set_plan(77);
        }
        s.run(300 * MS);
        for m in &s.nodes {
            assert!(m.agreed(77) && !m.agreed(78));
        }
    }

    #[test]
    fn a_crashed_leader_is_suspected_then_dropped_the_next_lowest_id_leads_a_new_epoch() {
        // upstream membership_test.zig:74's test
        let mut s = Sim::new(&MESH);
        s.run(500 * MS);
        let before = s.nodes[1].me.epoch;
        s.crash(0);
        s.run(1000 * MS);
        assert!(!s.nodes[1].settled());
        assert_eq!(s.nodes[1].find(100).unwrap().entry.state, State::Suspect);
        s.run(3000 * MS);
        s.agree(&[110, 120, 130]);
        assert!(s.nodes[1].me.epoch > before);
        assert!(s.nodes[2].events.contains(&Event::Dead(100)));
    }

    #[test]
    fn a_node_that_leaves_is_dropped_at_once_and_a_restart_with_a_new_incarnation_rejoins() {
        // upstream membership_test.zig:92's test
        let mut s = Sim::new(&MESH);
        s.run(500 * MS);
        let mut ep = s.net.transport(3);
        s.nodes[3].leave(&mut ep).unwrap();
        s.run(400 * MS);
        s.agree(&[100, 110, 120]);
        s.nodes[3] = Membership::new(
            Config::default(),
            Inventory {
                id: 130,
                name: Name::of("n"),
                ..Inventory::default()
            },
            2,
        );
        s.run(600 * MS);
        s.agree(&[100, 110, 120, 130]);
    }

    #[test]
    fn a_cut_cable_alone_kills_no_one_news_travels_through_the_other_nodes() {
        // upstream membership_test.zig:106's test
        let mut s = Sim::new(&MESH);
        s.run(500 * MS);
        s.net.set_cut(0, 1, true);
        s.run(5000 * MS);
        s.agree(&[100, 110, 120, 130]);
    }

    #[test]
    fn a_chain_learns_its_far_ends_by_gossip_and_fetches_their_inventories_through_relays() {
        // upstream membership_test.zig:116's test
        let mut s = Sim::new(&[[0, 3, 1, 3], [1, 1, 2, 1], [2, 3, 3, 3]]);
        s.run(2000 * MS);
        s.agree(&[100, 110, 120, 130]);
        assert!(s.nodes[0].find(130).unwrap().known);
        assert_eq!(s.nodes[0].find(130).unwrap().route, Some(3));
    }

    #[test]
    fn a_node_wrongly_declared_dead_refutes_it_with_a_higher_incarnation() {
        // upstream membership_test.zig:126's test
        let mut s = Sim::new(&MESH);
        s.run(500 * MS);
        s.up[2] = false;
        s.run(4000 * MS);
        s.agree(&[100, 110, 130]);
        s.up[2] = true;
        s.run(1000 * MS);
        assert!(s.nodes[2].me.incarnation > 1);
        s.agree(&[100, 110, 120, 130]);
    }

}
