//! NCCL's own INFO log during init, captured into a private file when the
//! user set no NCCL_DEBUG*, and parsed.
//!
//! Port of `zig/src/cuda/p2p_nccl_log.zig` (193 lines).

use crate::p2p_nvml::Text;
use std::io::Read;
use std::sync::atomic::{AtomicU64, Ordering};

/// The variables a capture sets; any of them set by the user leaves NCCL's
/// logging alone.
///
/// Upstream: `p2p_nccl_log.zig:7  pub const vars`.
pub const VARS: [&str; 3] = ["NCCL_DEBUG", "NCCL_DEBUG_SUBSYS", "NCCL_DEBUG_FILE"];
/// Upstream: `p2p_nccl_log.zig:8  pub const subsystems`.
pub const SUBSYSTEMS: &str = "INIT,P2P,SHM,NET";
const FILE_NAME: &str = "nccl.log";

/// The environment as a capture reads and writes it (the process's, or a
/// test's).
///
/// Upstream: `p2p_nccl_log.zig:11  pub const Env` (fn-pointer table; the
/// safe Rust shape is a trait).
pub trait Env {
    fn get(&self, name: &str) -> Option<String>;
    fn set(&self, name: &str, value: &str);
    fn unset(&self, name: &str);
}

/// The process environment.
///
/// Upstream: `p2p_nccl_log.zig:17  pub const process`.
pub struct Process;

impl Env for Process {
    fn get(&self, name: &str) -> Option<String> {
        std::env::var(name).ok()
    }

    fn set(&self, name: &str, value: &str) {
        // SAFETY: a capture runs once before worker threads start (the
        // upstream contract for NCCL_DEBUG* setup).
        unsafe { std::env::set_var(name, value) };
    }

    fn unset(&self, name: &str) {
        // SAFETY: as `set`, handed back before NCCL or our workers use the
        // variables.
        unsafe { std::env::remove_var(name) };
    }
}

/// Upstream: `p2p_nccl_log.zig:17  pub const process`.
pub static PROCESS: Process = Process;

/// Upstream: `p2p_nccl_log.zig:33  pub const State`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    Off,
    User,
    Unavailable,
    On,
}

static DIR_SEQ: AtomicU64 = AtomicU64::new(0);

/// A private temp directory NCCL logs into while it initializes; `restore`
/// hands the environment back.
///
/// Upstream: `p2p_nccl_log.zig:36  pub const Capture`.
#[derive(Clone, Debug, Default)]
pub struct Capture {
    pub state: Option<State>,
    dir: String,
    env_set: bool,
}

impl Capture {
    /// Sets NCCL_DEBUG=INFO, the subsystems and a private NCCL_DEBUG_FILE,
    /// unless the user set any of them.
    ///
    /// Upstream: `p2p_nccl_log.zig:43  pub fn begin`.
    pub fn begin(env: &dyn Env) -> Capture {
        for v in VARS {
            if env.get(v).is_some() {
                return Capture {
                    state: Some(State::User),
                    ..Capture::default()
                };
            }
        }
        if cfg!(target_os = "windows") {
            return Capture {
                state: Some(State::Unavailable),
                ..Capture::default()
            };
        }
        let mut c = Capture {
            state: Some(State::Unavailable),
            ..Capture::default()
        };
        let tmp = env.get("TMPDIR").unwrap_or_else(|| "/tmp".to_string());
        let base = tmp.trim_end_matches('/');
        // NCCL expands % in NCCL_DEBUG_FILE (%h host, %p pid): a path
        // holding one would not be ours
        if base.contains('%') {
            return c;
        }
        let base = if base.is_empty() { "/tmp" } else { base };
        let mut made = None;
        for _ in 0..64 {
            let seq = DIR_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = format!("{base}/tf-p2p-{}-{seq}", std::process::id());
            let mut builder = std::fs::DirBuilder::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                builder.mode(0o700);
            }
            match builder.create(&dir) {
                Ok(()) => {
                    made = Some(dir);
                    break;
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(_) => return c,
            }
        }
        let Some(dir) = made else {
            return c;
        };
        c.dir = dir;
        let Some(log_path) = c.path() else {
            let _ = std::fs::remove_dir(&c.dir);
            return c;
        };
        env.set("NCCL_DEBUG", "INFO");
        env.set("NCCL_DEBUG_SUBSYS", SUBSYSTEMS);
        env.set("NCCL_DEBUG_FILE", &log_path);
        c.env_set = true;
        c.state = Some(State::On);
        c
    }

    /// Upstream: `p2p_nccl_log.zig:68  pub fn path`.
    pub fn path(&self) -> Option<String> {
        if self.dir.is_empty() {
            None
        } else {
            Some(format!("{}/{FILE_NAME}", self.dir))
        }
    }

    /// The state as upstream's enum value.
    pub fn state(&self) -> State {
        self.state.unwrap_or(State::Off)
    }

    /// Unsets what `begin` set; NCCL read it at its first message and keeps
    /// its own copy.
    ///
    /// Upstream: `p2p_nccl_log.zig:74  pub fn restore`.
    pub fn restore(&mut self, env: &dyn Env) {
        if !self.env_set {
            return;
        }
        for v in VARS {
            env.unset(v);
        }
        self.env_set = false;
    }

    /// The log's first `buf.len()` bytes so far (empty when NCCL wrote
    /// nothing or the capture is off).
    ///
    /// Upstream: `p2p_nccl_log.zig:82  pub fn read`.
    pub fn read<'a>(&self, buf: &'a mut [u8]) -> &'a [u8] {
        if self.state() != State::On {
            return &buf[..0];
        }
        let Some(path) = self.path() else {
            return &buf[..0];
        };
        let Ok(mut file) = std::fs::File::open(path) else {
            return &buf[..0];
        };
        let mut n = 0usize;
        while n < buf.len() {
            match file.read(&mut buf[n..]) {
                Ok(0) | Err(_) => break,
                Ok(got) => n += got,
            }
        }
        &buf[..n]
    }

    /// Removes the log and its directory; NCCL's open handle, if any, keeps
    /// writing to the unlinked file.
    ///
    /// Upstream: `p2p_nccl_log.zig:97  pub fn remove`.
    pub fn remove(&mut self) {
        if self.state() != State::On {
            return;
        }
        if cfg!(not(target_os = "windows")) {
            if let Some(path) = self.path() {
                let _ = std::fs::remove_file(path);
            }
            let _ = std::fs::remove_dir(&self.dir);
        }
        self.state = Some(State::Off);
    }
}

/// Upstream: `p2p_nccl_log.zig:111  pub const Kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    P2p,
    Shm,
    Net,
}

/// One way this rank and `peer` connected, with how many channel connections
/// NCCL logged for it.
///
/// Upstream: `p2p_nccl_log.zig:114  pub const Link`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Link {
    pub peer: u32,
    pub kind: Kind,
    pub read: bool,
    pub net: Text<16>,
    pub connections: u32,
}

impl Link {
    fn same(&self, other: &Link) -> bool {
        self.peer == other.peer
            && self.kind == other.kind
            && self.read == other.read
            && self.net.slice() == other.net.slice()
    }
}

/// Upstream: `p2p_nccl_log.zig:126  pub const max_links`.
pub const MAX_LINKS: usize = 32;

/// Upstream: `p2p_nccl_log.zig:128  pub const Summary`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Summary {
    links: Vec<Link>,
}

impl Summary {
    pub fn count(&self) -> usize {
        self.links.len()
    }

    /// Upstream: `p2p_nccl_log.zig:133  pub fn list`.
    pub fn list(&self) -> &[Link] {
        &self.links
    }

    fn add(&mut self, l: Link) {
        for x in &mut self.links {
            if x.same(&l) {
                x.connections += 1;
                return;
            }
        }
        if self.links.len() == MAX_LINKS {
            return;
        }
        self.links.push(l);
    }
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    haystack
        .windows(needle.len())
        .position(|w| w == needle)
}

/// NCCL's "Channel NN[/C] : A[d] -> B[d] [send|receive] via P2P|SHM|NET/..."
/// lines involving rank `me`.
///
/// Upstream: `p2p_nccl_log.zig:146  pub fn parse`.
pub fn parse(text: &[u8], me: u32) -> Summary {
    let mut s = Summary::default();
    for line in text.split(|b| *b == b'\n') {
        if let Some(l) = parse_line(line, me) {
            s.add(l);
        }
    }
    s
}

fn parse_line(line: &[u8], me: u32) -> Option<Link> {
    let tag = b"NCCL INFO Channel ";
    let at = find(line, tag)?;
    let rest = &line[at + tag.len()..];
    let sep = find(rest, b" : ")? + 3;
    let ends = &rest[sep..];
    let arrow = find(ends, b" -> ")?;
    let via = find(ends, b" via ")?;
    if via < arrow {
        return None;
    }
    let from = rank_of(&ends[..arrow])?;
    let to = rank_of(&ends[arrow + 4..via])?;
    let mut how = &ends[via + 5..];
    while let Some(last) = how.last() {
        if *last == b' ' || *last == b'\r' {
            how = &how[..how.len() - 1];
        } else {
            break;
        }
    }
    let peer = if from == me {
        to
    } else if to == me {
        from
    } else {
        return None;
    };
    if how.starts_with(b"P2P/") {
        return Some(Link {
            peer,
            kind: Kind::P2p,
            read: find(how, b"/read").is_some(),
            net: Text::default(),
            connections: 1,
        });
    }
    if how.starts_with(b"SHM/") {
        return Some(Link {
            peer,
            kind: Kind::Shm,
            read: false,
            net: Text::default(),
            connections: 1,
        });
    }
    if !how.starts_with(b"NET/") {
        return None;
    }
    let net = &how[4..];
    let end = find(net, b"/").unwrap_or(net.len());
    Some(Link {
        peer,
        kind: Kind::Net,
        read: false,
        net: Text::of(&net[..end]),
        connections: 1,
    })
}

fn rank_of(text: &[u8]) -> Option<u32> {
    let mut start = 0;
    let mut end = text.len();
    while start < end && text[start] == b' ' {
        start += 1;
    }
    while end > start && text[end - 1] == b' ' {
        end -= 1;
    }
    let t = &text[start..end];
    let stop = find(t, b"[").unwrap_or(t.len());
    std::str::from_utf8(&t[..stop]).ok()?.parse().ok()
}

/// "rank 1 P2P read (2 connections); rank 2 NET/IB (4 connections)", or
/// nothing for an empty summary.
///
/// Upstream: `p2p_nccl_log.zig:180  pub fn render`.
pub fn render(s: &Summary) -> String {
    let mut out = String::new();
    for (i, l) in s.list().iter().enumerate() {
        if i > 0 {
            out.push_str("; ");
        }
        out.push_str(&format!("rank {} ", l.peer));
        match l.kind {
            Kind::P2p => out.push_str(if l.read { "P2P read" } else { "P2P write" }),
            Kind::Shm => out.push_str("SHM"),
            Kind::Net => {
                out.push_str("NET/");
                out.push_str(&String::from_utf8_lossy(l.net.slice()));
            }
        }
        out.push_str(&format!(
            " ({} connection{})",
            l.connections,
            if l.connections == 1 { "" } else { "s" }
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::p2p_nccl_log as log;
    use std::cell::{Cell, RefCell};

    fn rendered(s: &Summary) -> String {
        render(s)
    }

    /// Mirrors p2p_nccl_log_test.zig:12: P2P read and P2P write are told apart
    /// by NCCL's /read suffix.
    #[test]
    fn nccl_log_p2p_read_and_p2p_write_are_told_apart_by_nccls_read_suffix() {
        let text = concat!(
            "gpu-a:4101:4120 [0] NCCL INFO Channel 00/0 : 0[0] -> 1[1] via P2P/CUMEM/read\n",
            "gpu-a:4101:4120 [0] NCCL INFO Channel 01/0 : 0[0] -> 1[1] via P2P/CUMEM/read\n",
            "gpu-a:4101:4120 [0] NCCL INFO Channel 00/1 : 0[0] -> 2[2] via P2P/IPC\n",
            "gpu-a:4101:4120 [0] NCCL INFO Channel 02/0 : 0[0] -> 3[3] via P2P/direct pointer/read\n"
        );
        let s = log::parse(text.as_bytes(), 0);
        assert_eq!(
            rendered(&s),
            "rank 1 P2P read (2 connections); rank 2 P2P write (1 connection); rank 3 P2P read (1 connection)"
        );
    }

    /// Mirrors p2p_nccl_log_test.zig:28: SHM in the older and current
    /// spellings.
    #[test]
    fn nccl_log_shm_in_the_older_and_current_spellings() {
        let text = concat!(
            "[2026-10-27 09:00:00] gpu-a:4101:4120 [1] NCCL INFO Channel 00/0 : 1[1] -> 0[0] via SHM/direct/direct\n",
            "gpu-a:4101:4120 [1] NCCL INFO Channel 01 : 1[1] -> 0[0] via SHM/direct\n"
        );
        let s = log::parse(text.as_bytes(), 1);
        assert_eq!(rendered(&s), "rank 0 SHM (2 connections)");
    }

    /// Mirrors p2p_nccl_log_test.zig:38: NET over IB and over sockets, sends
    /// and receives, by the peer's rank.
    #[test]
    fn nccl_log_net_over_ib_and_over_sockets_sends_and_receives_by_the_peers_rank() {
        let text = concat!(
            "gpu-a:4101:4120 [0] NCCL INFO Channel 00/0 : 0[0] -> 1[0] [send] via NET/IB/0/GDRDMA\n",
            "gpu-a:4101:4120 [0] NCCL INFO Channel 00/0 : 1[0] -> 0[0] [receive] via NET/IB/0/GDRDMA\n",
            "gpu-a:4101:4120 [0] NCCL INFO Channel 01/0 : 2[0] -> 0[0] [receive] via NET/Socket/0\n"
        );
        let s = log::parse(text.as_bytes(), 0);
        assert_eq!(
            rendered(&s),
            "rank 1 NET/IB (2 connections); rank 2 NET/Socket (1 connection)"
        );
    }

    /// Mirrors p2p_nccl_log_test.zig:51: nothing reported when NCCL logged
    /// rings, versions and other ranks' links only.
    #[test]
    fn nccl_log_nothing_reported_when_nccl_logged_rings_versions_and_other_ranks_links_only() {
        let text = concat!(
            "gpu-a:4101:4101 [0] NCCL INFO NCCL version 2.30.7+cuda13.0\n",
            "gpu-a:4101:4120 [0] NCCL INFO Channel 00/02 :    0   1\n",
            "gpu-a:4101:4120 [0] NCCL INFO Connected all rings, use ring PXN 0 GDR 1\n",
            "gpu-a:4101:4120 [0] NCCL INFO Channel 00/0 : 2[2] -> 3[3] via P2P/CUMEM/read\n",
            "gpu-a:4101:4120 [0] NCCL INFO Channel 00/0 : 0[0] -> 1[1] via NVLS/unknown\n"
        );
        let s = log::parse(text.as_bytes(), 0);
        assert_eq!(s.count(), 0);
        assert_eq!(rendered(&s), "");
    }

    pub struct FakeEnv {
        slots: RefCell<Vec<(String, String)>>,
        pub sets: Cell<usize>,
        pub unsets: Cell<usize>,
    }

    impl FakeEnv {
        pub fn new() -> FakeEnv {
            FakeEnv {
                slots: RefCell::new(Vec::new()),
                sets: Cell::new(0),
                unsets: Cell::new(0),
            }
        }

        fn find(&self, name: &str) -> Option<usize> {
            self.slots
                .borrow()
                .iter()
                .position(|(k, _)| k == name)
        }

        pub fn put(&self, name: &str, value: &str) {
            if let Some(i) = self.find(name) {
                self.slots.borrow_mut()[i].1 = value.to_string();
                return;
            }
            self.slots
                .borrow_mut()
                .push((name.to_string(), value.to_string()));
        }

        pub fn get_text(&self, name: &str) -> Option<String> {
            self.slots
                .borrow()
                .iter()
                .find(|(k, _)| k == name)
                .map(|(_, v)| v.clone())
        }
    }

    impl Env for FakeEnv {
        fn get(&self, name: &str) -> Option<String> {
            self.get_text(name)
        }

        fn set(&self, name: &str, value: &str) {
            self.sets.set(self.sets.get() + 1);
            self.put(name, value);
        }

        fn unset(&self, name: &str) {
            self.unsets.set(self.unsets.get() + 1);
            if let Some(i) = self.find(name) {
                self.slots.borrow_mut().remove(i);
            }
        }
    }

    /// Writes `text` where the capture told NCCL to log, as NCCL would.
    ///
    /// Upstream: `p2p_nccl_log_test.zig:106  writeLog`.
    pub fn write_log(env: &FakeEnv, text: &str) -> Result<(), ()> {
        use std::io::Write;
        let Some(path) = env.get_text("NCCL_DEBUG_FILE") else {
            return Err(());
        };
        let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
        else {
            return Err(());
        };
        f.write_all(text.as_bytes()).map_err(|_| ())
    }

    fn exists(path: &str) -> bool {
        std::fs::File::open(path).is_ok()
    }

    /// Mirrors p2p_nccl_log_test.zig:123: a private file NCCL logs into, the
    /// environment handed back, the file removed.
    #[test]
    fn nccl_log_capture_a_private_file_nccl_logs_into_the_environment_handed_back_the_file_removed() {
        if cfg!(target_os = "windows") {
            return;
        }
        let env = FakeEnv::new();
        let mut c = log::Capture::begin(&env);
        assert_eq!(c.state(), log::State::On);
        assert_eq!(env.get_text("NCCL_DEBUG").as_deref(), Some("INFO"));
        assert_eq!(
            env.get_text("NCCL_DEBUG_SUBSYS").as_deref(),
            Some(log::SUBSYSTEMS)
        );
        let file = env.get_text("NCCL_DEBUG_FILE").expect("file");
        assert!(file.contains("/tf-p2p-") && !file.contains('%'));
        write_log(
            &env,
            "gpu-a:1:2 [0] NCCL INFO Channel 00/0 : 0[0] -> 1[1] via P2P/CUMEM/read\n",
        )
        .expect("write");
        c.restore(&env);
        assert_eq!(env.unsets.get(), 3);
        assert!(env.get_text("NCCL_DEBUG").is_none());
        assert!(env.get_text("NCCL_DEBUG_FILE").is_none());
        let mut buf = [0u8; 4096];
        let s = log::parse(c.read(&mut buf), 0);
        assert_eq!(s.count(), 1);
        c.remove();
        assert!(!exists(&c.dir));
    }

    /// Mirrors p2p_nccl_log_test.zig:150: any NCCL_DEBUG* the user set is
    /// left alone and nothing is captured.
    #[test]
    fn nccl_log_capture_any_nccl_debug_the_user_set_is_left_alone_and_nothing_is_captured() {
        for v in log::VARS {
            let env = FakeEnv::new();
            env.put(v, "WARN");
            let mut c = log::Capture::begin(&env);
            assert_eq!(c.state(), log::State::User);
            c.restore(&env);
            assert_eq!(env.sets.get() + env.unsets.get(), 0);
            assert_eq!(env.get_text(v).as_deref(), Some("WARN"));
        }
    }

    /// Mirrors p2p_nccl_log_test.zig:162: a temporary directory NCCL would
    /// expand (%) is not used.
    #[test]
    fn nccl_log_capture_a_temporary_directory_nccl_would_expand_is_not_used() {
        let env = FakeEnv::new();
        env.put("TMPDIR", "/tmp/%h");
        let c = log::Capture::begin(&env);
        assert_eq!(c.state(), log::State::Unavailable);
        assert_eq!(env.sets.get(), 0);
    }

    /// Port-added: the private capture directory is removed even when NCCL
    /// never wrote the file, and `state` defaults to `Off`.
    #[test]
    fn port_added_remove_without_a_log_and_default_capture_state() {
        let env = FakeEnv::new();
        let default = log::Capture::default();
        assert_eq!(default.state(), log::State::Off);
        let mut c = log::Capture::begin(&env);
        assert_eq!(c.state(), log::State::On);
        let dir = c.dir.clone();
        assert!(std::path::Path::new(&dir).exists());
        c.remove();
        assert!(!std::path::Path::new(&dir).exists());
        assert_eq!(c.state(), log::State::Off);
    }
}
