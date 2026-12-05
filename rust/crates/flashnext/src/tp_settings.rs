//! Speed-up mode's settings file: this rank, the MCDMA library and the
//! link to the peer. The fabric's verbs layer is Phase 3; this module ports
//! the settings parse (the shape the file must have, the validations) and
//! `pairMin` — both testable with no fabric.
//!
//! Port of `zig/src/families/flashnext/tp_settings.zig` (144 lines) — the
//! parse's JSON-values shape (a typed parse links compiler-rt's quad
//! floats upstream), the joined arrays describing one physical peer, and
//! the port-range validations.

use serde_json::Value;

/// Why the settings file refused (upstream's BadTpSettings).
#[derive(Debug, PartialEq)]
pub enum Error {
    BadTpSettings,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "bad speed-up settings")
    }
}

impl std::error::Error for Error {}

/// One link to the peer (upstream fabric.mcdma.Link's settings half; the
/// verbs layer that opens it is Phase 3).
#[derive(Debug, Clone, PartialEq)]
pub struct Link {
    pub peer: u32,
    /// the physical members plus-joined ("rdma_en4+rdma_en3"), the arrays
    /// joined upstream the same way
    pub device: String,
    /// the meeting addresses plus-joined
    pub via: String,
    pub port: u16,
    pub peer_port: u16,
    pub name: String,
    /// automatic per-device GIDs when the members exceed two
    pub gid: i32,
    /// explicit per-member ports (empty: `port` steps per member)
    pub ports: Vec<u16>,
    pub peer_ports: Vec<u16>,
}

/// The settings (upstream tp_settings.zig:7  Settings).
#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    pub rank: u32,
    pub library: String,
    pub links: Vec<Link>,
}

/// The physical members one link's device describes (upstream
/// fabric.verbs.deviceParts: the plus-join, whose duplicates, empties and
/// over-long parts are a BadDeviceList the settings turn into a refusal).
fn device_parts(device: &str) -> Result<Vec<&str>, Error> {
    let mut parts: Vec<&str> = Vec::new();
    for part in device.split('+') {
        if part.is_empty() || part.len() >= 64 || parts.len() == MAX_LINKS {
            return Err(Error::BadTpSettings);
        }
        if part.chars().any(|c| (c as u32) <= 0x20 || c as u32 == 127) {
            return Err(Error::BadTpSettings);
        }
        if parts.contains(&part) {
            return Err(Error::BadTpSettings);
        }
        parts.push(part);
    }
    Ok(parts)
}

const MAX_LINKS: usize = 8;

/// The settings read through JSON values (upstream tp_settings.zig:10
/// read).
pub fn read(bytes: &[u8]) -> Result<Settings, Error> {
    let root: Value = serde_json::from_slice(bytes).map_err(|_| Error::BadTpSettings)?;
    let object = root.as_object().ok_or(Error::BadTpSettings)?;
    let list = object.get("links").ok_or(Error::BadTpSettings)?;
    let list = list.as_array().ok_or(Error::BadTpSettings)?;
    let mut links = Vec::with_capacity(list.len());
    for v in list {
        let o = v.as_object().ok_or(Error::BadTpSettings)?;
        let device = joined(o, "devices", "device")?;
        let parts = device_parts(&device)?;
        let via = joined(o, "vias", "via")?;
        let vias = via.matches('+').count() + 1;
        if vias != 1 && vias != parts.len() {
            return Err(Error::BadTpSettings);
        }
        for one in via.split('+') {
            if one.is_empty() {
                return Err(Error::BadTpSettings);
            }
        }
        let ports = port_list(o, "ports", parts.len())?;
        let peer_ports = port_list(o, "peer_ports", parts.len())?;
        let port = if !ports.is_empty() {
            ports[0]
        } else {
            int::<u16>(o, "port", None)?
        };
        let peer_port = int::<u16>(o, "peer_port", Some(0))?;
        if port == 0
            || (ports.is_empty() && port as usize + parts.len() > 65536)
            || (peer_ports.is_empty() && peer_port > 0 && peer_port as usize + parts.len() > 65536)
        {
            return Err(Error::BadTpSettings);
        }
        let gid = int::<i64>(o, "gid", Some(if parts.len() > 2 { -1 } else { 1 }))?;
        if gid < -1 {
            return Err(Error::BadTpSettings);
        }
        links.push(Link {
            peer: int::<u32>(o, "peer", None)?,
            device,
            via,
            port,
            peer_port,
            name: text(o, "name")?,
            gid: gid as i32,
            ports,
            peer_ports,
        });
    }
    Ok(Settings {
        rank: int::<u32>(object, "rank", None)?,
        library: text(object, "library")?,
        links,
    })
}

/// Rows each Mac takes before a prompt call splits across the pair
/// (FZ_PAIR_MIN): positive and a u32 (the request head's word), else
/// `default` (upstream tp_settings.zig:40  pairMin).
pub fn pair_min(env: Option<&str>, default: u32) -> u32 {
    let Some(env) = env else {
        return default;
    };
    match env.parse::<u32>() {
        Ok(v) if v > 0 => v,
        _ => default,
    }
}

/// Arrays describe physical members of one peer; the old plus-joined string
/// retains its meaning (upstream tp_settings.zig:48  joined).
fn joined(o: &serde_json::Map<String, Value>, plural: &str, singular: &str) -> Result<String, Error> {
    let Some(list) = o.get(plural) else {
        return text(o, singular);
    };
    if o.contains_key(singular) {
        return Err(Error::BadTpSettings);
    }
    let list = list.as_array().ok_or(Error::BadTpSettings)?;
    if list.is_empty() || list.len() > MAX_LINKS {
        return Err(Error::BadTpSettings);
    }
    let mut items: Vec<&str> = Vec::with_capacity(list.len());
    for v in list {
        let s = v.as_str().ok_or(Error::BadTpSettings)?;
        if s.is_empty() || s.contains('+') || s.contains('\0') {
            return Err(Error::BadTpSettings);
        }
        items.push(s);
    }
    Ok(items.join("+"))
}

fn port_list(
    o: &serde_json::Map<String, Value>,
    key: &str,
    n: usize,
) -> Result<Vec<u16>, Error> {
    let Some(v) = o.get(key) else {
        return Ok(Vec::new());
    };
    let list = v.as_array().ok_or(Error::BadTpSettings)?;
    if list.len() != n {
        return Err(Error::BadTpSettings);
    }
    let mut ports = Vec::with_capacity(n);
    for item in list {
        let p = item.as_i64().ok_or(Error::BadTpSettings)?;
        let p = u16::try_from(p).map_err(|_| Error::BadTpSettings)?;
        if p == 0 {
            return Err(Error::BadTpSettings);
        }
        if ports.contains(&p) {
            return Err(Error::BadTpSettings);
        }
        ports.push(p);
    }
    Ok(ports)
}

fn int<T>(o: &serde_json::Map<String, Value>, key: &str, default: Option<T>) -> Result<T, Error>
where
    T: TryFrom<i64> + Copy,
    T::Error: std::fmt::Debug,
    i64: From<T>,
{
    let Some(v) = o.get(key) else {
        return default.ok_or(Error::BadTpSettings);
    };
    let v = v.as_i64().ok_or(Error::BadTpSettings)?;
    T::try_from(v).map_err(|_| Error::BadTpSettings)
}

fn text(o: &serde_json::Map<String, Value>, key: &str) -> Result<String, Error> {
    let v = o.get(key).ok_or(Error::BadTpSettings)?;
    let s = v.as_str().ok_or(Error::BadTpSettings)?;
    if s.contains('\0') {
        return Err(Error::BadTpSettings);
    }
    Ok(s.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Speed-up settings accept four devices, one meeting via, explicit
    /// ports and automatic per-device GIDs (upstream's first test).
    #[test]
    fn the_four_device_settings_pin() {
        let s = read(
            br#"{"rank":0,"library":"/opt/mcdma/libmcdma-fabric.dylib","links":[{"peer":1,"devices":["rdma_en4","rdma_en3","rdma_en2","rdma_en13"],"via":"en4/192.0.2.2","ports":[7400,7410,7420,7430],"peer_ports":[7500,7510,7520,7530],"name":"pair"}]}"#,
        )
        .unwrap();
        assert_eq!("rdma_en4+rdma_en3+rdma_en2+rdma_en13", s.links[0].device);
        assert_eq!(-1, s.links[0].gid);
        assert_eq!(&[7400u16, 7410, 7420, 7430], &s.links[0].ports[..]);
        assert_eq!(&[7500u16, 7510, 7520, 7530], &s.links[0].peer_ports[..]);
    }

    /// Speed-up settings validate N devices, vias, ports and port-range
    /// overflow (upstream's second test).
    #[test]
    fn the_validations_refuse() {
        for bad in [
            "\"devices\":[\"a\",\"a\"],\"via\":\"en4/192.0.2.2\",\"port\":7400",
            "\"devices\":[\"a\",\"b\",\"c\"],\"vias\":[\"en3\",\"en4\"],\"port\":7400",
            "\"devices\":[\"a\",\"b\",\"c\"],\"via\":\"en4\",\"ports\":[7400,7410]",
            "\"devices\":[\"a\",\"b\"],\"via\":\"en4\",\"ports\":[7400,7400]",
            "\"device\":\"a+b\",\"via\":\"en4\",\"port\":65535",
        ] {
            let json = format!(
                "{{\"rank\":0,\"library\":\"/opt/mcdma/libmcdma-fabric.dylib\",\"links\":[{{\"peer\":1,\"name\":\"pair\",{bad}}}]}}"
            );
            assert_eq!(Err(Error::BadTpSettings), read(json.as_bytes()), "{bad}");
        }
        let s = read(
            br#"{"rank":1,"library":"/opt/mcdma/libmcdma-fabric.dylib","links":[{"peer":0,"devices":["a","b","c"],"vias":["en3","en4","en2"],"ports":[7400,7401,7402],"name":"pair"}]}"#,
        )
        .unwrap();
        assert_eq!("en3+en4+en2", s.links[0].via);
    }

    /// Speed-up settings read through JSON values, with the link defaults
    /// (upstream's third test).
    #[test]
    fn the_defaults_pin() {
        let s = read(
            br#"{"rank":1,"library":"/opt/mcdma/libmcdma-fabric.dylib","links":[{"peer":0,"device":"rdma_en4+rdma_en3","via":"en4/192.0.2.2+en3/198.51.100.2","port":7490,"name":"tffntp"}]}"#,
        )
        .unwrap();
        assert_eq!(1, s.rank);
        assert_eq!("/opt/mcdma/libmcdma-fabric.dylib", s.library);
        assert_eq!(1, s.links.len());
        assert_eq!("rdma_en4+rdma_en3", s.links[0].device);
        assert_eq!(7490, s.links[0].port);
        assert_eq!(0, s.links[0].peer_port);
        assert_eq!(1, s.links[0].gid);
        assert_eq!(
            Err(Error::BadTpSettings),
            read(br#"{"rank":1.5,"library":"x","links":[]}"#)
        );
    }

    /// A pair minimum is positive and fits the request head (upstream's
    /// pairMin test, the stagger interplay included).
    #[test]
    fn the_pair_min_pins() {
        assert_eq!(256, pair_min(None, 256));
        assert_eq!(256, pair_min(Some("0"), 256));
        assert_eq!(256, pair_min(Some("-1"), 256));
        assert_eq!(256, pair_min(Some("4294967296"), 256));
        assert_eq!(4294967295, pair_min(Some("4294967295"), 256));
        assert_eq!(128, pair_min(Some("128"), 256));
        // zero would split the 96-token warm-up
        assert_eq!(2, tensorfold_core::stagger::next(96, 2048, 0).parts);
        assert_eq!(1, tensorfold_core::stagger::next(96, 2048, pair_min(Some("0"), 256) as usize).parts);
        assert_eq!(
            1,
            tensorfold_core::stagger::next(96, 2048, pair_min(Some("4294967295"), 256) as usize).parts
        );
    }
}
