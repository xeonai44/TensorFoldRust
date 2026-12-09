//! A stage rank's ring settings from TF_STAGE_RANK, _WORLD, _PEERS,
//! _SECRET_FILE and _TIMEOUT_S.
//!
//! Port of `zig/src/fabric/stage/config.zig` (128 lines).

use crate::stage_ring::{Options, Peer};
use crate::stage_secret::{self as secret};

/// The most ranks a ring takes.
pub const MOST_RANKS: usize = 64;

/// The settings' refusals (upstream config.zig:9 Error).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConfigError {
    MissingStageSetting,
    BadStageRank,
    BadStageWorld,
    BadStagePeers,
    BadStageTimeout,
    Key(secret::key::KeyError),
}

impl std::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ConfigError::Key(e) => write!(f, "{e}"),
            other => f.write_str(match other {
                ConfigError::MissingStageSetting => "MissingStageSetting",
                ConfigError::BadStageRank => "BadStageRank",
                ConfigError::BadStageWorld => "BadStageWorld",
                ConfigError::BadStagePeers => "BadStagePeers",
                ConfigError::BadStageTimeout => "BadStageTimeout",
                _ => unreachable!(),
            }),
        }
    }
}

impl std::error::Error for ConfigError {}

impl From<secret::key::KeyError> for ConfigError {
    fn from(e: secret::key::KeyError) -> Self {
        ConfigError::Key(e)
    }
}

/// The parsed settings (upstream config.zig:12 Settings). The peer host
/// slices point at text leaked at parse, exactly the process-environment
/// lifetime the source's pointers have.
#[derive(Clone, Debug)]
pub struct Settings {
    pub rank: u32,
    pub world: u32,
    pub timeout_ns: u64,
    pub key: secret::Key,
    slots: Vec<Peer<'static>>,
}

impl Settings {
    /// The peers on the parsed text, in rank order.
    pub fn peers(&self) -> &[Peer<'static>] {
        &self.slots
    }

    /// The ring's options for these settings and the checkpoint's and layout's
    /// fingerprint (upstream config.zig:25 options).
    pub fn options(&self, fingerprint: [u8; 32]) -> Options<'_> {
        Options {
            rank: self.rank,
            world: self.world,
            peers: &self.slots,
            fingerprint,
            key: self.key,
            timeout_ns: self.timeout_ns,
            max_bytes: 256 << 20,
        }
    }
}

/// The environment lookups `parse` reads (upstream's `get.lookup`).
pub trait Lookup {
    fn lookup(&self, name: &str) -> Option<String>;
}

/// The settings named by `get`, refused by name when one is missing or
/// malformed (upstream config.zig:31 parse).
pub fn parse(get: &impl Lookup, s: &mut Settings) -> Result<(), ConfigError> {
    let rank = get.lookup("TF_STAGE_RANK").ok_or(ConfigError::MissingStageSetting)?;
    let world = get.lookup("TF_STAGE_WORLD").ok_or(ConfigError::MissingStageSetting)?;
    let list = get.lookup("TF_STAGE_PEERS").ok_or(ConfigError::MissingStageSetting)?;
    let path = get.lookup("TF_STAGE_SECRET_FILE").ok_or(ConfigError::MissingStageSetting)?;
    let mut slots = Vec::new();
    let mut out = Settings {
        rank: 0,
        world: 0,
        timeout_ns: 60_000_000_000,
        key: [0; 32],
        slots: Vec::new(),
    };
    out.world = world.parse::<u32>().map_err(|_| ConfigError::BadStageWorld)?;
    if !(2..=MOST_RANKS as u32).contains(&out.world) {
        return Err(ConfigError::BadStageWorld);
    }
    out.rank = rank.parse::<u32>().map_err(|_| ConfigError::BadStageRank)?;
    if out.rank >= out.world {
        return Err(ConfigError::BadStageRank);
    }
    if let Some(v) = get.lookup("TF_STAGE_TIMEOUT_S") {
        let secs = v.parse::<u32>().map_err(|_| ConfigError::BadStageTimeout)?;
        if secs == 0 {
            return Err(ConfigError::BadStageTimeout);
        }
        out.timeout_ns = secs as u64 * 1_000_000_000;
    }
    for entry in list.split(',') {
        if slots.len() == MOST_RANKS {
            return Err(ConfigError::BadStagePeers);
        }
        let colon = entry.rfind(':').ok_or(ConfigError::BadStagePeers)?;
        let (host, port_text) = (&entry[..colon], &entry[colon + 1..]);
        let port = port_text.parse::<u16>().map_err(|_| ConfigError::BadStagePeers)?;
        if host.is_empty() || port == 0 {
            return Err(ConfigError::BadStagePeers);
        }
        // the source's peer points into the process environment, which
        // outlives every ring: the leaked text is that lifetime
        let host: &'static str = Box::leak(host.to_string().into_boxed_str());
        slots.push(Peer { host, port });
    }
    if slots.len() != out.world as usize {
        return Err(ConfigError::BadStagePeers);
    }
    out.slots = slots;
    if path.len() >= 4096 {
        return Err(ConfigError::Key(secret::key::KeyError::SecretUnreadable));
    }
    out.key = secret::from_file(&path)?;
    *s = out;
    Ok(())
}

/// The process environment, for `parse`.
pub struct Env;

impl Lookup for Env {
    fn lookup(&self, name: &str) -> Option<String> {
        std::env::var(name).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[derive(Clone, Copy)]
    struct Fake<'a> {
        rank: Option<&'a str>,
        world: Option<&'a str>,
        peers: Option<&'a str>,
        timeout: Option<&'a str>,
        secret_file: Option<&'a str>,
    }

    impl Fake<'_> {
        fn stock() -> Fake<'static> {
            Fake {
                rank: Some("1"),
                world: Some("3"),
                peers: Some("192.0.2.1:7100,stage-b.example:7101,127.0.0.1:7102"),
                timeout: None,
                secret_file: Some("/nonexistent/stage-secret"),
            }
        }
    }

    impl Lookup for Fake<'_> {
        fn lookup(&self, name: &str) -> Option<String> {
            let v = match name {
                "TF_STAGE_RANK" => self.rank,
                "TF_STAGE_WORLD" => self.world,
                "TF_STAGE_PEERS" => self.peers,
                "TF_STAGE_TIMEOUT_S" => self.timeout,
                "TF_STAGE_SECRET_FILE" => self.secret_file,
                _ => None,
            };
            v.map(str::to_string)
        }
    }

    fn secret_file() -> std::path::PathBuf {
        // the walks run in parallel: each needs its own file
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("tf-stage-config-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("secret");
        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(b"a stage ring's test secret\n").unwrap();
        f.sync_all().unwrap();
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
        path
    }

    #[test]
    fn a_three_rank_rings_settings_parse_with_its_timeout_and_key() {
        // upstream config.zig:97's test
        let path = secret_file();
        let p = path.to_str().unwrap();
        let mut s = Settings {
            rank: 0,
            world: 0,
            timeout_ns: 0,
            key: [0; 32],
            slots: Vec::new(),
        };
        parse(
            &Fake {
                timeout: Some("5"),
                secret_file: Some(p),
                ..Fake::stock()
            },
            &mut s,
        )
        .unwrap();
        assert_eq!(s.key, secret::from_bytes(b"a stage ring's test secret").unwrap());
        assert_eq!(s.rank, 1);
        assert_eq!(s.world, 3);
        assert_eq!(s.timeout_ns, 5_000_000_000);
        assert_eq!(s.peers()[1].host, "stage-b.example");
        assert_eq!(s.peers()[2].port, 7102);
        // no timeout: the minute default
        parse(&Fake { secret_file: Some(p), ..Fake::stock() }, &mut s).unwrap();
        assert_eq!(s.timeout_ns, 60_000_000_000);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn a_missing_or_malformed_setting_is_refused_by_name() {
        // upstream config.zig:114's test
        let mut s = Settings {
            rank: 0,
            world: 0,
            timeout_ns: 0,
            key: [0; 32],
            slots: Vec::new(),
        };
        let p = secret_file();
        let path = p.to_str().unwrap();
        assert_eq!(parse(&Fake { peers: None, ..Fake::stock() }, &mut s).err(), Some(ConfigError::MissingStageSetting));
        assert_eq!(parse(&Fake { secret_file: None, ..Fake::stock() }, &mut s).err(), Some(ConfigError::MissingStageSetting));
        assert!(matches!(parse(&Fake::stock(), &mut s), Err(ConfigError::Key(_))));
        assert_eq!(parse(&Fake { world: Some("1"), secret_file: Some(path), ..Fake::stock() }, &mut s).err(), Some(ConfigError::BadStageWorld));
        assert_eq!(parse(&Fake { world: Some("65"), secret_file: Some(path), ..Fake::stock() }, &mut s).err(), Some(ConfigError::BadStageWorld));
        assert_eq!(parse(&Fake { rank: Some("3"), secret_file: Some(path), ..Fake::stock() }, &mut s).err(), Some(ConfigError::BadStageRank));
        assert_eq!(parse(&Fake { rank: Some("-1"), secret_file: Some(path), ..Fake::stock() }, &mut s).err(), Some(ConfigError::BadStageRank));
        assert_eq!(parse(&Fake { timeout: Some("0"), secret_file: Some(path), ..Fake::stock() }, &mut s).err(), Some(ConfigError::BadStageTimeout));
        assert_eq!(parse(&Fake { peers: Some("a:1,b:2"), secret_file: Some(path), ..Fake::stock() }, &mut s).err(), Some(ConfigError::BadStagePeers));
        assert_eq!(parse(&Fake { peers: Some("a:1,b:0,c:3"), secret_file: Some(path), ..Fake::stock() }, &mut s).err(), Some(ConfigError::BadStagePeers));
        assert_eq!(parse(&Fake { peers: Some("a:1,:2,c:3"), secret_file: Some(path), ..Fake::stock() }, &mut s).err(), Some(ConfigError::BadStagePeers));
        assert_eq!(parse(&Fake { peers: Some("a:1,b,c:3"), secret_file: Some(path), ..Fake::stock() }, &mut s).err(), Some(ConfigError::BadStagePeers));
        let _ = std::fs::remove_dir_all(p.parent().unwrap());
    }
}
