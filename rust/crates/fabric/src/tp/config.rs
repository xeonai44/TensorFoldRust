//! A rank's TP settings from the environment: rank, master, port, backend,
//! fail-fast knobs.
//!
//! Port of `zig/src/fabric/tp/config.zig` (489 lines) with its witnesses.

use crate::roce_guard::MAX_WRITE;
use sha2::{Digest, Sha256};
use std::fmt;
use tensorfold_core::rank_auth::{self, Secret};

/// Upstream: `config.zig:11  pub const Backend`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum Backend {
    /// NCCL for everything (the default).
    #[default]
    Nccl = 0,
    /// Exchanges of at most `mailbox_max_bytes` a rank through the one-shot
    /// mailbox kernel, NCCL above that.
    Mailbox = 1,
    /// The same split between two hosts: the small exchanges over RoCE, NCCL above.
    Roce = 2,
}

/// What `roce` does when its setup or load-time probe fails on any rank
/// (TF_TP_ROCE_FALLBACK).
///
/// Upstream: `config.zig:20  pub const Fallback`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum Fallback {
    #[default]
    Nccl = 0,
    Error = 1,
}

/// The settings' refusal (upstream `error{BadSetting}`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadSetting,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("BadSetting")
    }
}

impl std::error::Error for Error {}

/// Where mailbox inboxes live (TF_TP_INBOX): host pinned region, IPC device
/// memory, or auto with fallback.
///
/// Upstream: `config.zig:26  pub const Inbox`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum Inbox {
    #[default]
    Host = 0,
    Device = 1,
    Auto = 2,
}

/// TF_TP_PLAN_PIN: the CPU the plan threads pin to at their first plan
/// (auto: the highest cpu_capacity).
///
/// Upstream: `config.zig:32  pub const PlanPin`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanPin {
    Auto,
    Cpu(u32),
}

/// `shm` runs the RoCE protocol on one host without RDMA (tests); `verbs`
/// is the real wire.
///
/// Upstream: `config.zig:88  roce_wire`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum RoceWire {
    #[default]
    Verbs = 0,
    Shm = 1,
}

/// The keyed graph cache settings a family builds with (the cuda crate's
/// `graph_cache.Settings` shape with its default max and hold flag).
///
/// Upstream: `config.zig:97  graph_cache: ?graph_cache.Settings`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GraphSettings {
    pub max: u32,
    pub hold: bool,
}

impl Default for GraphSettings {
    fn default() -> GraphSettings {
        GraphSettings {
            max: 16,
            hold: false,
        }
    }
}

impl GraphSettings {
    /// Upstream: `graph_cache.Settings.effective` — TF_GRAPH_CACHE's value
    /// overrides: 0 or off disables; anything else enables with these fields.
    pub fn effective(self, env: Option<&str>) -> GraphSettings {
        let enabled = match env {
            Some(v) => {
                let t = v.trim();
                !(t.eq_ignore_ascii_case("0") || t.eq_ignore_ascii_case("off"))
            }
            None => true,
        };
        if !enabled {
            return GraphSettings { max: 0, hold: false };
        }
        self
    }

    /// A stable digest of the effective settings (disabled is one value).
    pub fn digest(self, env: Option<&str>) -> [u8; 32] {
        let e = self.effective(env);
        let mut h = Sha256::new();
        if e.max == 0 {
            h.update(b"graph-cache-off");
        } else {
            h.update(b"graph-cache-on");
            h.update(e.max.to_ne_bytes());
            h.update([u8::from(e.hold)]);
        }
        h.finalize().into()
    }
}

/// Upstream: `config.zig:34  pub const Config`.
#[derive(Clone, Debug)]
pub struct Config {
    pub world: u32,
    pub rank: u32,
    /// Rank 0's address as the other ranks reach it.
    pub master: String,
    /// Where rank 0 listens (TF_TP_LISTEN); None: `master`.
    pub listen: Option<String>,
    /// The rendezvous port (TF_TP_PORT); the link listens on `link_port`.
    pub port: u16,
    /// Rank 0 listens here: TF_TP_PLAN_PORT, else `port` + 7.
    pub link_port: u16,
    /// How long rank 0 waits for the others and they keep retrying the connect.
    pub connect_timeout_ns: u64,
    /// CUDA device ordinal this rank uses.
    pub device: u32,
    pub backend: Backend,
    pub mailbox_max_bytes: usize,
    /// Most ranks `Session.open` gives the mailbox (2..mailbox.max_world).
    pub mailbox_ranks: u32,
    /// `allGatherV` strides up to this go RoCE in ops of at most a slot (0: off).
    pub roce_chunked_bytes: usize,
    /// A mailbox wait for the peer gives up after this long and poisons the transport.
    pub mailbox_timeout_ns: u64,
    /// TF_TP_INBOX (Inbox): host keeps every existing family's region.
    pub mailbox_inbox: Inbox,
    /// Two-rank calls up to this many bytes per rank use the LL kernel (0: off).
    pub mailbox_ll_bytes: usize,
    /// Two-rank calls >= this size/rank use copy-engine (0 or > slot disables CE).
    pub mailbox_ce_bytes: usize,
    pub failfast: bool,
    /// After a failure: time for the HTTP threads to answer before exit 70.
    pub grace_ns: u64,
    /// Rank 1's memory report period on the fate channel.
    pub report_ns: u64,
    pub nccl_lib: String,
    /// `name[:gid],...` RDMA devices for `roce`.
    pub roce_hca: Option<String>,
    /// TF_TP_LINK: a label only, not in `digest`.
    pub link: Option<String>,
    /// Stripe over at most this many HCAs (auto detection only).
    pub roce_hcas: u8,
    pub roce_tc: u8,
    /// TF_TP_ROCE_FAST as the RoCE kernel's `opts` word.
    pub roce_fast: u32,
    /// TF_TP_ROCE_BLOCKS: the largest RoCE grid, a power of two 1..16.
    pub roce_blocks: u32,
    /// Pin the proxy thread.
    pub roce_cpu: Option<u32>,
    pub roce_wire: RoceWire,
    pub roce_fallback: Fallback,
    /// Four-rank neighbour relay only (TF_TP_ROCE_RELAY).
    pub roce_relay: bool,
    /// TF_TP_ROCE_RELAY_MAX_KB: gathers above this per-rank size stay on NCCL.
    pub roce_relay_max_bytes: usize,
    /// TF_TP_PLAN_LINK=rdma: the follower polls the plan socket this long.
    pub plan_spin_ns: u64,
    pub plan_pin: Option<PlanPin>,
    pub graph_cache: Option<GraphSettings>,
    /// TF_GRAPH_CACHE as read.
    pub graph_cache_env: Option<String>,
    /// TF_RANK_SECRET_FILE's key, proven on every bootstrap connection.
    pub secret: Secret,
}

impl Default for Config {
    fn default() -> Config {
        Config {
            world: 2,
            rank: 0,
            master: "localhost".to_string(),
            listen: None,
            port: 29500,
            link_port: 29507,
            connect_timeout_ns: 300 * 1_000_000_000,
            device: 0,
            backend: Backend::Nccl,
            mailbox_max_bytes: 256 * 1024,
            mailbox_ranks: 2,
            roce_chunked_bytes: 0,
            mailbox_timeout_ns: 120 * 1_000_000_000,
            mailbox_inbox: Inbox::Host,
            mailbox_ll_bytes: 0,
            mailbox_ce_bytes: 1024 * 1024,
            failfast: true,
            grace_ns: 1_000_000_000,
            report_ns: 500_000_000,
            nccl_lib: "libnccl.so.2".to_string(),
            roce_hca: None,
            link: None,
            roce_hcas: 2,
            roce_tc: 0,
            roce_fast: 0,
            roce_blocks: 16,
            roce_cpu: None,
            roce_wire: RoceWire::Verbs,
            roce_fallback: Fallback::Nccl,
            roce_relay: false,
            roce_relay_max_bytes: 64 * 1024,
            plan_spin_ns: 0,
            plan_pin: None,
            graph_cache: None,
            graph_cache_env: None,
            secret: Secret::NONE,
        }
    }
}

impl Config {
    /// Reads every setting from `get` (the environment in `from_env`); unset
    /// names keep the defaults.
    ///
    /// Upstream: `config.zig:106  pub fn parse`.
    pub fn parse<F: Fn(&str) -> Option<String>>(get: &F) -> Result<Config, Error> {
        Self::read(get, None)
    }

    /// A family's actual rank/world take precedence over the standalone
    /// runner's TF_TP_RANK and TF_TP_WORLD.
    ///
    /// Upstream: `config.zig:111  pub fn parseFor`.
    pub fn parse_for<F: Fn(&str) -> Option<String>>(
        get: &F,
        world: u32,
        rank: u32,
    ) -> Result<Config, Error> {
        Self::read(get, Some((world, rank)))
    }

    fn read<F: Fn(&str) -> Option<String>>(
        get: &F,
        place: Option<(u32, u32)>,
    ) -> Result<Config, Error> {
        let mut c = Config::default();
        if let Some((world, rank)) = place {
            if !(1..=64).contains(&world) || rank >= world {
                return Err(Error::BadSetting);
            }
            c.world = world;
            c.rank = rank;
        } else {
            c.world = int(get, "TF_TP_WORLD", c.world, 1, 64)?;
            c.rank = int(get, "TF_TP_RANK", c.rank, 0, c.world - 1)?;
        }
        if let Some(m) = get("TF_TP_MASTER") {
            c.master = m;
        }
        if let Some(l) = get("TF_TP_LISTEN") {
            c.listen = Some(l);
        }
        c.port = int(get, "TF_TP_PORT", c.port, 1, 65535 - 8)?;
        c.link_port = int(get, "TF_TP_PLAN_PORT", c.port + 7, 1, 65535)?;
        c.connect_timeout_ns = seconds(get, "TF_TP_PLAN_TIMEOUT", 300.0, 0.1, 86400.0)?;
        c.device = int(get, "TF_TP_DEVICE", c.device, 0, 63)?;
        let backend = "TF_COMM_BACKEND";
        if let Some(b) = get(backend) {
            c.backend = match b.trim() {
                "nccl" => Backend::Nccl,
                "mailbox" => Backend::Mailbox,
                "roce" => Backend::Roce,
                _ => {
                    warn(&format!("{backend}={b}: expected nccl, mailbox or roce"));
                    return Err(Error::BadSetting);
                }
            };
        }
        c.mailbox_max_bytes = 1024 * int(get, "TF_TP_MAILBOX_MAX_KB", 256usize, 4, 16 * 1024)?;
        if c.backend == Backend::Roce && c.mailbox_max_bytes > MAX_WRITE as usize {
            warn(&format!(
                "TF_TP_MAILBOX_MAX_KB={}: a RoCE write is capped at {} KiB; refusing to start",
                c.mailbox_max_bytes / 1024,
                MAX_WRITE / 1024
            ));
            return Err(Error::BadSetting);
        }
        c.roce_chunked_bytes = 1024 * int(get, "TF_TP_ROCE_CHUNKED_KB", 0usize, 0, 64 * 1024)?;
        c.mailbox_timeout_ns =
            seconds(get, "TF_TP_MAILBOX_TIMEOUT_S", 120.0, 0.001, 86400.0)?;
        if let Some(v) = get("TF_TP_INBOX") {
            c.mailbox_inbox = match v.trim() {
                "host" => Inbox::Host,
                "device" => Inbox::Device,
                "auto" => Inbox::Auto,
                _ => {
                    warn(&format!("TF_TP_INBOX={v}: expected host, device or auto"));
                    return Err(Error::BadSetting);
                }
            };
        }
        c.mailbox_ll_bytes = 1024 * int(get, "TF_TP_MAILBOX_LL_KB", 0usize, 0, 1024)?;
        c.mailbox_ce_bytes =
            1024 * int(get, "TF_TP_MAILBOX_CE_KB", 1024usize, 0, 1 << 20)?;
        if let Some(v) = get("TF_TP_FAILFAST") {
            c.failfast = !(v == "0" || v == "off");
        }
        c.grace_ns = seconds(get, "TF_TP_FAILFAST_GRACE_S", 1.0, 0.0, 60.0)?;
        c.report_ns = seconds(get, "TF_TP_PEER_MEM_S", 0.5, 0.01, 60.0)?;
        c.nccl_lib = nccl_path(get("TF_NCCL_LIB"))?;
        c.roce_hca = get("TF_TP_ROCE_HCA");
        c.link = get("TF_TP_LINK");
        c.roce_hcas = int(get, "TF_TP_ROCE_HCAS", 2u8, 1, 2)?;
        let ib_tc = int(get, "NCCL_IB_TC", 0u8, 0, 255)?;
        c.roce_tc = int(get, "TF_TP_ROCE_TC", ib_tc, 0, 255)?;
        if int(get, "TF_TP_ROCE_FAST", 0u8, 0, 1)? == 1 {
            let pollers = int(get, "TF_TP_ROCE_POLLERS", 1u32, 1, 8)?;
            let stagger = int(get, "TF_TP_ROCE_STAGGER_NS", 150u32, 0, 65535)?;
            c.roce_fast = 1 | (pollers << 8) | (stagger << 16);
        }
        c.roce_relay = int(get, "TF_TP_ROCE_RELAY", 0u8, 0, 1)? == 1;
        if c.roce_relay && c.world != 4 {
            warn(&format!(
                "TF_TP_ROCE_RELAY=1 needs a four-rank world (given {})",
                c.world
            ));
            return Err(Error::BadSetting);
        }
        c.roce_relay_max_bytes = 1024
            * int(
                get,
                "TF_TP_ROCE_RELAY_MAX_KB",
                64usize,
                4,
                MAX_WRITE as usize / 1024,
            )?;
        c.roce_blocks = int(get, "TF_TP_ROCE_BLOCKS", 16u32, 1, 16)?;
        if c.roce_blocks & (c.roce_blocks - 1) != 0 {
            warn(&format!(
                "TF_TP_ROCE_BLOCKS={}: expected a power of two",
                c.roce_blocks
            ));
            return Err(Error::BadSetting);
        }
        if get("TF_TP_ROCE_CPU").is_some() {
            c.roce_cpu = Some(int(get, "TF_TP_ROCE_CPU", 0u32, 0, 4095)?);
        }
        if let Some(w) = get("TF_TP_ROCE_WIRE") {
            c.roce_wire = match w.as_str() {
                "verbs" => RoceWire::Verbs,
                "shm" => RoceWire::Shm,
                _ => {
                    warn(&format!("TF_TP_ROCE_WIRE={w}: expected verbs or shm"));
                    return Err(Error::BadSetting);
                }
            };
        }
        let fallback = "TF_TP_ROCE_FALLBACK";
        if let Some(f) = get(fallback) {
            c.roce_fallback = match f.as_str() {
                "nccl" => Fallback::Nccl,
                "error" => Fallback::Error,
                _ => {
                    warn(&format!("{fallback}={f}: expected nccl or error"));
                    return Err(Error::BadSetting);
                }
            };
        }
        if let Some(l) = get("TF_TP_PLAN_LINK") {
            let mode = l.trim();
            if mode == "rdma" {
                c.plan_spin_ns =
                    1000 * int(get, "TF_TP_PLAN_SPIN_US", 5000u64, 0, 10_000_000)?;
            } else if mode != "tcp" && mode != "nccl" {
                warn(&format!("TF_TP_PLAN_LINK={l}: expected nccl, tcp or rdma"));
                return Err(Error::BadSetting);
            }
        }
        if let Some(raw) = get("TF_TP_PLAN_PIN") {
            let v = raw.trim();
            if v == "auto" {
                c.plan_pin = Some(PlanPin::Auto);
            } else if v != "-1" && v != "off" {
                c.plan_pin = Some(PlanPin::Cpu(int(get, "TF_TP_PLAN_PIN", 0u32, 0, 4095)?));
            }
        }
        c.graph_cache_env = get("TF_GRAPH_CACHE");
        let secret_path = secret_path(get("TF_RANK_SECRET_FILE"))?;
        if let Some(path) = secret_path {
            match Secret::from_file(&path) {
                Ok(s) => c.secret = s,
                Err(e) => {
                    warn(&format!(
                        "{}: {}",
                        rank_auth::ENV_NAME,
                        rank_auth::explain(&e).unwrap_or_else(|| format!("{e:?}"))
                    ));
                    return Err(Error::BadSetting);
                }
            }
        }
        Ok(c)
    }

    /// Upstream: `config.zig:194  pub fn fromEnv`.
    pub fn from_env() -> Result<Config, Error> {
        Self::parse(&env_get)
    }

    /// Upstream: `config.zig:198  pub fn fromEnvFor`.
    pub fn from_env_for(world: u32, rank: u32) -> Result<Config, Error> {
        Self::parse_for(&env_get, world, rank)
    }

    /// Upstream: `config.zig:202  pub fn resolved`.
    pub fn resolved(mut self) -> Config {
        if self.graph_cache_env.is_none() {
            self.graph_cache_env = env_get("TF_GRAPH_CACHE");
        }
        self
    }

    /// The settings both ranks must share (everything but rank, device and
    /// timeouts), as bytes to compare.
    ///
    /// Upstream: `config.zig:209  pub fn digest`.
    pub fn digest(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(self.world.to_ne_bytes());
        h.update([self.backend as u8]);
        h.update(self.mailbox_max_bytes.to_ne_bytes());
        if self.mailbox_ranks != 2 {
            h.update(b"mailbox-ranks");
            h.update(self.mailbox_ranks.to_ne_bytes());
        }
        h.update(self.roce_chunked_bytes.to_ne_bytes());
        h.update([u8::from(self.failfast)]);
        h.update([self.roce_wire as u8]);
        h.update([self.roce_fallback as u8]);
        if self.roce_relay {
            h.update(b"four-rank-relay");
            h.update(self.roce_relay_max_bytes.to_ne_bytes());
        }
        if let Some(g) = self.graph_cache {
            h.update(g.digest(self.graph_cache_env.as_deref()));
        }
        h.finalize().into()
    }

    /// TF_TP_LINK with quotes, backslashes and control bytes replaced, so a
    /// RESULT line stays JSON.
    ///
    /// Upstream: `config.zig:236  pub fn linkLabel`.
    pub fn link_label<'a>(&self, buf: &'a mut [u8]) -> &'a str {
        let s = self
            .link
            .as_deref()
            .unwrap_or("unnamed link (set TF_TP_LINK)");
        let mut n = s.len().min(buf.len());
        let bytes = s.as_bytes();
        if n < s.len() {
            while n > 0 && bytes[n] & 0xc0 == 0x80 {
                n -= 1;
            }
        }
        for (ch, o) in bytes[..n].iter().zip(buf[..n].iter_mut()) {
            *o = if *ch == b'"' || *ch == b'\\' || *ch < 0x20 {
                b'?'
            } else {
                *ch
            };
        }
        std::str::from_utf8(&buf[..n]).expect("cut on a character boundary")
    }
}

fn warn(text: &str) {
    if cfg!(not(test)) {
        eprintln!("[tensorfold] {text}");
    }
}

/// TF_NCCL_LIB follows the loader's rule: a path is kept, blank keeps
/// `libnccl.so.2`, a control byte is refused.
fn nccl_path(raw: Option<String>) -> Result<String, Error> {
    let Some(raw) = raw else {
        return Ok("libnccl.so.2".to_string());
    };
    if raw.trim_matches(|c| c == ' ' || c == '\t').is_empty() {
        return Ok("libnccl.so.2".to_string());
    }
    if raw.chars().any(|c| (c as u32) < 0x20 || c as u32 == 0x7f) {
        warn(&format!("TF_NCCL_LIB={raw}: a path without control characters"));
        return Err(Error::BadSetting);
    }
    Ok(raw)
}

/// The environment's path rule: blank selects none, control characters are
/// refused before any file is read.
fn secret_path(raw: Option<String>) -> Result<Option<String>, Error> {
    let Some(raw) = raw else {
        return Ok(None);
    };
    if raw.trim_matches(|c| c == ' ' || c == '\t').is_empty() {
        return Ok(None);
    }
    if raw.chars().any(|c| (c as u32) < 0x20 || c as u32 == 0x7f) {
        warn(&format!(
            "{}: expected a key-file path without control characters",
            rank_auth::ENV_NAME
        ));
        return Err(Error::BadSetting);
    }
    Ok(Some(raw))
}

fn env_get(name: &str) -> Option<String> {
    match std::env::var(name) {
        Ok(v) if !v.is_empty() => Some(v),
        _ => None,
    }
}

fn int<F: Fn(&str) -> Option<String>, T>(
    get: &F,
    name: &str,
    default: T,
    lo: T,
    hi: T,
) -> Result<T, Error>
where
    T: std::str::FromStr + PartialOrd + Copy + fmt::Display,
{
    let Some(raw) = get(name) else {
        return Ok(default);
    };
    let v: T = match raw.trim_matches(' ').parse() {
        Ok(v) => v,
        Err(_) => {
            warn(&format!("{name}={raw}: expected an integer"));
            return Err(Error::BadSetting);
        }
    };
    if v < lo || v > hi {
        warn(&format!("{name}={v}: expected {lo}..{hi}"));
        return Err(Error::BadSetting);
    }
    Ok(v)
}

fn seconds<F: Fn(&str) -> Option<String>>(
    get: &F,
    name: &str,
    default: f64,
    lo: f64,
    hi: f64,
) -> Result<u64, Error> {
    let v = match get(name) {
        Some(raw) => match raw.trim_matches(' ').parse::<f64>() {
            Ok(v) => v,
            Err(_) => {
                warn(&format!("{name}={raw}: expected seconds"));
                return Err(Error::BadSetting);
            }
        },
        None => default,
    };
    if !(v >= lo && v <= hi) {
        warn(&format!("{name}={v}: expected {lo}..{hi} s"));
        return Err(Error::BadSetting);
    }
    Ok((v * 1_000_000_000.0) as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pairs(v: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> + use<> {
        let held: Vec<(String, String)> = v
            .iter()
            .map(|(k, val)| ((*k).to_string(), (*val).to_string()))
            .collect();
        move |name| {
            held.iter()
                .find(|(k, _)| k == name)
                .map(|(_, val)| val.clone())
        }
    }

    /// Upstream: `config.zig:320  test "defaults: the plan link 7 ports past the rendezvous, NCCL, fail-fast on"`.
    #[test]
    fn defaults_plan_link_nccl_fail_fast_on() {
        let f = pairs(&[("TF_TP_RANK", "1"), ("TF_TP_PORT", "29600")]);
        let c = Config::parse(&f).expect("parse");
        assert_eq!(1, c.rank);
        assert_eq!(29607, c.link_port);
        assert_eq!(Backend::Nccl, c.backend);
        assert_eq!(1_000_000_000, c.grace_ns);
        assert_eq!(500_000_000, c.report_ns);
    }

    /// Upstream: `config.zig:331  test "rank 0 listens on the link's address (TF_TP_MASTER) unless TF_TP_LISTEN names another"`.
    #[test]
    fn rank_zero_listens_on_master_unless_listen_names_another() {
        let f = pairs(&[("TF_TP_MASTER", "192.0.2.7")]);
        assert!(Config::parse(&f).expect("parse").listen.is_none());
        let f = pairs(&[("TF_TP_MASTER", "192.0.2.7"), ("TF_TP_LISTEN", "0.0.0.0")]);
        assert_eq!(
            Some("0.0.0.0".to_string()),
            Config::parse(&f).expect("parse").listen
        );
    }

    /// Upstream: `config.zig:339  test "TF_NCCL_LIB follows the loader's rule: a path is kept, blank keeps libnccl.so.2, a control byte is refused"`.
    #[test]
    fn tf_nccl_lib_follows_the_loaders_rule() {
        let f = pairs(&[("TF_NCCL_LIB", "/fixture/nccl/libnccl.so.2")]);
        assert_eq!(
            "/fixture/nccl/libnccl.so.2",
            Config::parse(&f).expect("parse").nccl_lib
        );
        let f = pairs(&[("TF_NCCL_LIB", " \t")]);
        assert_eq!("libnccl.so.2", Config::parse(&f).expect("parse").nccl_lib);
        let f = pairs(&[("TF_NCCL_LIB", "libnccl.so.2\n")]);
        assert_eq!(Err(Error::BadSetting), Config::parse(&f).map(|_| ()));
    }

    /// Mirrors the config half of `split_roce_test.zig:330` test "a 10 MiB RoCE slot (TF_TP_MAILBOX_MAX_KB=10240) fails boot; a RoCE slot past the write cap is refused too".
    #[test]
    fn roce_mailbox_slot_past_write_cap_is_refused() {
        let f = pairs(&[
            ("TF_TP_WORLD", "2"),
            ("TF_COMM_BACKEND", "roce"),
            ("TF_TP_MAILBOX_MAX_KB", "10240"),
            ("TF_TP_ROCE_FAST", "1"),
        ]);
        assert_eq!(Err(Error::BadSetting), Config::parse(&f).map(|_| ()));
    }

    /// Upstream: `config.zig:348  test "bad settings are refused and the digest ignores the rank"`.
    #[test]
    fn bad_settings_are_refused_and_digest_ignores_rank() {
        let f = pairs(&[("TF_TP_RANK", "2")]);
        assert!(Config::parse(&f).is_err());
        let f = pairs(&[("TF_COMM_BACKEND", "rdma")]);
        assert!(Config::parse(&f).is_err());
        let f = pairs(&[
            ("TF_COMM_BACKEND", "roce"),
            ("TF_TP_ROCE_HCA", "rocep1s0f1,roceP2p1s0f1"),
            ("NCCL_IB_TC", "106"),
        ]);
        let r = Config::parse(&f).expect("parse");
        assert_eq!(Backend::Roce, r.backend);
        assert_eq!(106, r.roce_tc);
        assert_eq!(
            Some("rocep1s0f1,roceP2p1s0f1".to_string()),
            r.roce_hca
        );
        let f = pairs(&[
            ("TF_COMM_BACKEND", "mailbox"),
            ("TF_TP_MAILBOX_MAX_KB", "64"),
            ("TF_TP_FAILFAST_GRACE_S", "0.25"),
        ]);
        let a = Config::parse(&f).expect("parse");
        assert_eq!(64 * 1024, a.mailbox_max_bytes);
        assert_eq!(1_000_000_000 / 4, a.grace_ns);
        let mut b = a.clone();
        b.rank = 1;
        assert_eq!(a.digest(), b.digest());
        b.mailbox_max_bytes = 1024;
        assert_ne!(a.digest(), b.digest());
    }

    /// Upstream: `config.zig:375  test "the plan link's spin and pin, the RoCE grid cap"`.
    #[test]
    fn plan_link_spin_and_pin_roce_grid_cap() {
        let f = pairs(&[
            ("TF_COMM_BACKEND", "roce"),
            ("TF_TP_MAILBOX_MAX_KB", "1024"),
            ("TF_TP_ROCE_FALLBACK", "error"),
            ("TF_TP_PLAN_LINK", "rdma"),
            ("TF_TP_PLAN_PIN", "auto"),
        ]);
        let p = Config::parse(&f).expect("parse");
        assert_eq!(Backend::Roce, p.backend);
        assert_eq!(1024 * 1024, p.mailbox_max_bytes);
        assert_eq!(Fallback::Error, p.roce_fallback);
        assert_eq!(5000 * 1000, p.plan_spin_ns);
        assert_eq!(Some(PlanPin::Auto), p.plan_pin);
        let f = pairs(&[("TF_TP_PLAN_LINK", "tcp"), ("TF_TP_PLAN_PIN", "7")]);
        let o = Config::parse(&f).expect("parse");
        assert_eq!(0, o.plan_spin_ns);
        assert_eq!(Some(PlanPin::Cpu(7)), o.plan_pin);
        let f = pairs(&[
            ("TF_TP_PLAN_LINK", "rdma"),
            ("TF_TP_PLAN_SPIN_US", "200"),
            ("TF_TP_PLAN_PIN", "-1"),
        ]);
        let s = Config::parse(&f).expect("parse");
        assert_eq!(200 * 1000, s.plan_spin_ns);
        assert!(s.plan_pin.is_none());
        let f = pairs(&[("TF_TP_PLAN_LINK", "udp")]);
        assert!(Config::parse(&f).is_err());
        let f = pairs(&[]);
        assert_eq!(16, Config::parse(&f).expect("parse").roce_blocks);
        let f = pairs(&[("TF_TP_ROCE_BLOCKS", "4")]);
        assert_eq!(4, Config::parse(&f).expect("parse").roce_blocks);
        let f = pairs(&[("TF_TP_ROCE_BLOCKS", "12")]);
        assert!(Config::parse(&f).is_err());
    }

    /// Upstream: `config.zig:401  test "the digest holds the graph cache's effective settings: 0, off and OFF agree, on and off differ"`.
    #[test]
    fn digest_holds_graph_cache_effective_settings() {
        let f = pairs(&[("TF_GRAPH_CACHE", "0")]);
        let mut zero = Config::parse(&f).expect("parse");
        let f = pairs(&[("TF_GRAPH_CACHE", "OFF")]);
        let mut upper = Config::parse(&f).expect("parse");
        let f = pairs(&[("TF_GRAPH_CACHE", "1")]);
        let mut one = Config::parse(&f).expect("parse");
        let f = pairs(&[]);
        let mut unset = Config::parse(&f).expect("parse");
        assert_eq!(zero.digest(), unset.digest());
        for c in [&mut zero, &mut upper, &mut one, &mut unset] {
            c.graph_cache = Some(GraphSettings::default());
        }
        let mut max0 = unset.clone();
        max0.graph_cache = Some(GraphSettings { max: 0, hold: false });
        assert_eq!(zero.digest(), upper.digest());
        assert_eq!(zero.digest(), max0.digest());
        assert_eq!(one.digest(), unset.digest());
        assert_ne!(zero.digest(), unset.digest());
        let mut family = unset.clone();
        family.graph_cache = Some(GraphSettings { max: 8, hold: true });
        assert_ne!(family.digest(), unset.digest());
        let mut family_off = upper.clone();
        family_off.graph_cache = family.graph_cache;
        assert_eq!(zero.digest(), family_off.digest());
    }

    /// Upstream: `config.zig:429  test "relay setting is opt-in, agreed in the digest, and refuses other worlds"`.
    #[test]
    fn relay_setting_is_opt_in_agreed_and_refuses_other_worlds() {
        let f = pairs(&[]);
        assert!(!Config::parse(&f).expect("parse").roce_relay);
        let f = pairs(&[("TF_TP_WORLD", "4"), ("TF_TP_ROCE_RELAY", "1")]);
        let ring = Config::parse(&f).expect("parse");
        assert!(ring.roce_relay);
        let mut mesh = ring.clone();
        mesh.roce_relay = false;
        assert_ne!(ring.digest(), mesh.digest());
        let f = pairs(&[("TF_TP_ROCE_RELAY", "1")]);
        assert!(Config::parse(&f).is_err());
        let f = pairs(&[("TF_TP_WORLD", "3"), ("TF_TP_ROCE_RELAY", "1")]);
        assert!(Config::parse(&f).is_err());
        let f = pairs(&[("TF_TP_WORLD", "4"), ("TF_TP_ROCE_RELAY", "2")]);
        assert!(Config::parse(&f).is_err());
    }

    /// Upstream: `config.zig:448  test "relay family world: actual family placement wins over the standalone defaults or overrides"`.
    #[test]
    fn relay_family_world_actual_placement_wins() {
        let f = pairs(&[("TF_TP_ROCE_RELAY", "1")]);
        let family = Config::parse_for(&f, 4, 3).expect("parse");
        assert_eq!(4, family.world);
        assert_eq!(3, family.rank);
        assert!(Config::parse_for(&f, 3, 0).is_err());
        assert!(Config::parse_for(&f, 2, 0).is_err());
        let f = pairs(&[
            ("TF_TP_ROCE_RELAY", "1"),
            ("TF_TP_WORLD", "2"),
            ("TF_TP_RANK", "1"),
        ]);
        assert_eq!(3, Config::parse_for(&f, 4, 3).expect("parse").rank);
        assert!(Config::parse_for(&f, 2, 0).is_err());
    }

    /// Upstream: `config.zig:462  test "relay ceiling: default, named validation, slot independence and rank agreement"`.
    #[test]
    fn relay_ceiling_default_validation_slot_independence() {
        let f = pairs(&[("TF_TP_ROCE_RELAY", "1"), ("TF_TP_WORLD", "4")]);
        let a = Config::parse(&f).expect("parse");
        assert_eq!(64 * 1024, a.roce_relay_max_bytes);
        assert_eq!(256 * 1024, a.mailbox_max_bytes);
        let f = pairs(&[
            ("TF_TP_ROCE_RELAY", "1"),
            ("TF_TP_WORLD", "4"),
            ("TF_TP_ROCE_RELAY_MAX_KB", "128"),
        ]);
        let b = Config::parse(&f).expect("parse");
        assert_eq!(128 * 1024, b.roce_relay_max_bytes);
        assert_ne!(a.digest(), b.digest());
        for bad in ["0", "3", "1025", "-1", "invalid"] {
            let f = pairs(&[("TF_TP_ROCE_RELAY_MAX_KB", bad)]);
            assert!(Config::parse(&f).is_err(), "bad {bad}");
        }
    }

    /// Upstream: `config.zig:477  test "the link label: quotes, backslashes and control bytes become ?, and a cut name ends on a whole character"`.
    #[test]
    fn link_label_escapes_and_cuts_on_a_character() {
        let mut buf = [0u8; 8];
        let cases = [
            ("a\"b\\c\td", "a?b?c?d"),
            ("abcdefgh!", "abcdefgh"),
            ("abcdefgé", "abcdefg"),
            ("abcdef€", "abcdef"),
            ("abcde€", "abcde€"),
        ];
        for (raw, want) in cases {
            let c = Config {
                link: Some(raw.to_string()),
                ..Config::default()
            };
            assert_eq!(want, c.link_label(&mut buf));
        }
        let f = pairs(&[("TF_TP_LINK", "cable \"2\"")]);
        let mut wide = [0u8; 64];
        assert_eq!(
            "cable ?2?",
            Config::parse(&f).expect("parse").link_label(&mut wide)
        );
        let f = pairs(&[]);
        assert_eq!(
            "unnamed link (set TF_TP_LINK)",
            Config::parse(&f).expect("parse").link_label(&mut wide)
        );
    }

    /// Upstream: `config.zig:493  test "rank secret settings: unset and blank select no secret"`.
    #[test]
    fn rank_secret_settings_unset_and_blank_select_none() {
        for pairs_ in [
            vec![],
            vec![("TF_RANK_SECRET_FILE", "")],
            vec![("TF_RANK_SECRET_FILE", " \t")],
        ] {
            let f = pairs(&pairs_);
            assert!(!Config::parse(&f).expect("parse").secret.keyed);
        }
    }

    /// Upstream: `config.zig:503  test "rank secret settings: validate control bytes before reading an existing key file"`.
    #[test]
    fn rank_secret_settings_validate_control_bytes_before_reading() {
        let dir = std::env::temp_dir().join(format!(
            "tensorfold-config-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).expect("tmp dir");
        let path = dir.join("rank\nkey");
        std::fs::write(&path, b"a fictional group key of32 bytes!!").expect("write");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600))
                .expect("chmod");
        }
        let p = path.to_str().expect("utf8");
        let f = pairs(&[("TF_RANK_SECRET_FILE", p)]);
        assert_eq!(Err(Error::BadSetting), Config::parse(&f).map(|_| ()));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
