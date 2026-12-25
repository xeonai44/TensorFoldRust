//! The display-memory lending daemon's client: one claim over its SEQPACKET
//! socket, mapped with CUDA's VMM.
//!
//! Port of `zig/src/cuda/carveout_lend.zig` (207 lines): the pure protocol
//! half — the daemon's reason formatting, the rounding bounds, the alloc
//! request JSON and the reply grant parser. The SEQPACKET socket calls, the
//! received-descriptor walk and the VMM mapping stay with the recorded
//! Linux/device walks.

/// The daemon's answer before any mapping: the connection that holds the
/// claim, the lent descriptor, the granted bytes.
///
/// Upstream: `carveout_lend.zig:12  pub const Slab`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Slab {
    pub sock: i32,
    pub fd: i32,
    pub size: usize,
}

/// Upstream: `carveout_lend.zig:8  Error`'s own names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    NoDaemon,
    DaemonSilent,
    DaemonRefused,
    SliceTooSmall,
    SliceTooLarge,
    VmmUnavailable,
    MapFailed,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::NoDaemon => "no display-memory daemon",
            Error::DaemonSilent => "the daemon did not answer",
            Error::DaemonRefused => "the daemon refused the claim",
            Error::SliceTooSmall => "the slice is too small",
            Error::SliceTooLarge => "the slice is too large",
            Error::VmmUnavailable => "CUDA VMM is unavailable",
            Error::MapFailed => "mapping the lent slice failed",
        })
    }
}

impl std::error::Error for Error {}

/// A request's JSON: a key longer than this cannot be sent, and the daemon
/// would refuse it as unknown anyway.
///
/// Upstream: `carveout_lend.zig:19  const request_max`.
pub const REQUEST_MAX: usize = 4096;
/// A reply's JSON: the daemon's own replies are a few hundred bytes.
///
/// Upstream: `carveout_lend.zig:21  pub const reply_max`.
pub const REPLY_MAX: usize = 4096;
/// The bytes of a refusal's `error` text kept for the log.
///
/// Upstream: `carveout_lend.zig:23  pub const reason_max`.
pub const REASON_MAX: usize = 128;
/// CMSG_SPACE for two descriptors is 40 bytes, and the daemon sends one.
///
/// Upstream: `carveout_lend.zig:25  const control_max`.
pub const CONTROL_MAX: usize = 64;
/// The bytes a sockaddr_un's path holds, terminator included.
///
/// Upstream: `carveout_lend.zig:30  const path_max`.
pub const PATH_MAX: usize = 108;
/// A lending daemon lends whole slices of this size; an ask is rounded UP to
/// it, so a grant is never short.
///
/// Upstream: `carveout_lend.zig:94  pub const gran`.
pub const GRAN: usize = 2 << 20;

/// A refusal's `error` text as the daemon sent it, its first `reason_max`
/// bytes; empty when the reply gave none.
///
/// Upstream: `carveout_lend.zig:33  pub const Reason`.
#[derive(Clone, Debug)]
pub struct Reason {
    held: [u8; REASON_MAX],
    len: usize,
    cut: bool,
}

impl Default for Reason {
    fn default() -> Reason {
        Reason {
            held: [0; REASON_MAX],
            len: 0,
            cut: false,
        }
    }
}

impl Reason {
    fn keep(&mut self, from: &[u8]) {
        self.len = from.len().min(REASON_MAX);
        self.held[..self.len].copy_from_slice(&from[..self.len]);
        self.cut = from.len() > REASON_MAX;
    }

    /// Upstream: `carveout_lend.zig:43  pub fn text`.
    pub fn text(&self) -> &[u8] {
        &self.held[..self.len]
    }

    /// Upstream: `carveout_lend.zig:43  pub fn text` as text for the log.
    pub fn text_lossy(&self) -> std::borrow::Cow<'_, str> {
        String::from_utf8_lossy(self.text())
    }

    /// `, the daemon said "..."` with each byte outside printable ASCII as
    /// `\xNN`; nothing when no text came.
    ///
    /// Upstream: `carveout_lend.zig:48  pub fn format`.
    pub fn format(&self) -> String {
        if self.len == 0 {
            return String::new();
        }
        let mut escaped = String::new();
        for &b in self.text() {
            if (0x20..=0x7e).contains(&b) {
                escaped.push(b as char);
            } else {
                escaped.push_str(&format!("\\x{b:02x}"));
            }
        }
        let mut out = format!(", the daemon said \"{escaped}\"");
        if self.cut {
            out.push_str(&format!(" (its first {REASON_MAX} bytes)"));
        }
        out
    }
}

/// Rounds an ask up to whole `GRAN` slices, refusing zero and inputs with no
/// rounded-up form before any connection.
///
/// Upstream: `carveout_lend.zig:100  pub fn slab`'s rounding guard.
pub fn slab_ask(want: usize) -> Result<usize, Error> {
    if want == 0 {
        return Err(Error::SliceTooSmall);
    }
    if want > usize::MAX - (GRAN - 1) {
        return Err(Error::SliceTooLarge);
    }
    Ok(want.div_ceil(GRAN) * GRAN)
}

/// One request datagram's JSON: the key, the op and the ask.
///
/// Upstream: `carveout_lend.zig:149  pub fn send`'s JSON body.
pub fn request_json(key: &str, ask: usize) -> Result<String, Error> {
    let key_json = serde_json::to_string(key).map_err(|_| Error::DaemonRefused)?;
    let text = format!("{{\"key\":{key_json},\"op\":\"alloc\",\"size\":{ask}}}");
    if text.len() > REQUEST_MAX {
        return Err(Error::DaemonRefused);
    }
    Ok(text)
}

/// The granted size of a reply: `ok` true and an integer `size`. A refusal's
/// `error` text is kept in `said`.
///
/// Upstream: `carveout_lend.zig:177  fn granted`.
pub fn granted(text: &[u8], said: &mut Reason) -> Option<usize> {
    let doc: serde_json::Value = serde_json::from_slice(text).ok()?;
    let obj = doc.as_object()?;
    let ok = obj.get("ok")?.as_bool()?;
    if !ok {
        let why = obj.get("error")?;
        if let Some(s) = why.as_str() {
            said.keep(s.as_bytes());
        }
        return None;
    }
    let size = obj.get("size")?;
    let n = size.as_u64()?;
    usize::try_from(n).ok()
}

/// Whether a granted reply is at least what was asked (and nonzero).
///
/// Upstream: `carveout_lend.zig:109  slab`'s `reply.size < want or
/// reply.size == 0` guard.
pub fn grant_covers(granted_size: usize, want: usize) -> bool {
    granted_size >= want && granted_size != 0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors carveout_lend_test.zig:135: an ask too large to round up is
    /// refused before any connection, not wrapped.
    #[test]
    fn an_ask_too_large_to_round_up_is_refused_before_any_connection_not_wrapped() {
        let first_bad = usize::MAX - (GRAN - 1) + 1;
        assert_eq!(slab_ask(first_bad), Err(Error::SliceTooLarge));
        assert_eq!(slab_ask(usize::MAX), Err(Error::SliceTooLarge));
        // One byte lower clears the guard: the boundary is the rounding, not
        // the size.
        assert_eq!(slab_ask(first_bad - 1), Ok(usize::MAX / GRAN * GRAN));
        assert_eq!(slab_ask(1 << 20), Ok(2 << 20));
        assert_eq!(slab_ask((3 << 20) + 1), Ok(4 << 20));
        assert_eq!(slab_ask(0), Err(Error::SliceTooSmall));
    }

    /// Mirrors carveout_lend_test.zig:118: a refusal's error text is kept and
    /// formatted with escapes, its first 128 bytes and a cut note.
    #[test]
    fn the_daemons_reason_is_cut_to_reason_max_bytes_and_every_non_ascii_byte_is_escaped() {
        let mut said = Reason::default();
        let mut payload = b"{\"ok\": false, \"error\": \"".to_vec();
        payload.extend_from_slice(b"\\u001b[2J\\u009b31m");
        payload.extend_from_slice(&[b'x'; 200]);
        payload.extend_from_slice(b"\"}");
        assert_eq!(granted(&payload, &mut said), None);
        assert_eq!(said.text().len(), REASON_MAX);
        let xs = "x".repeat(200);
        let line = said.format();
        assert_eq!(
            line,
            format!(
                ", the daemon said \"\\x1b[2J\\xc2\\x9b31m{}\" (its first 128 bytes)",
                &xs[..119]
            )
        );
        assert!(line.chars().all(|c| (' '..='~').contains(&c)));
        assert_eq!(said.text_lossy().len(), REASON_MAX);
    }

    /// Mirrors carveout_lend_test.zig:75: a reply that is not the expected
    /// JSON is DaemonRefused (granted returns None).
    #[test]
    fn a_reply_that_is_not_the_expected_json_is_refused() {
        let payloads: [&[u8]; 9] = [
            b"not json at all",
            b"[1, 2, 3]",
            b"{\"base\": 1, \"size\": 2097152}",
            b"{\"ok\": true, \"size\": \"2097152\"}",
            b"{\"ok\": true, \"size\": -1}",
            b"{\"ok\": true, \"size\": 2097152.5}",
            b"{\"ok\": \"yes\", \"size\": 2097152}",
            b"{\"ok\": false, \"size\": 2097152}",
            b"{\"ok\": false, \"error\": \"unknown op\"}",
        ];
        for payload in payloads {
            let mut said = Reason::default();
            assert_eq!(granted(payload, &mut said), None, "{payload:?}");
            if payload.starts_with(b"{\"ok\": false, \"error\":") {
                assert_eq!(said.text(), b"unknown op");
                assert_eq!(said.format(), ", the daemon said \"unknown op\"");
            }
        }
        let mut said = Reason::default();
        assert_eq!(
            granted(b"{\"ok\": true, \"base\": 10739515392, \"size\": 4194304}", &mut said),
            Some(4 << 20)
        );
        assert_eq!(granted(b"{\"ok\": true, \"size\": 0}", &mut said), Some(0));
        assert!(!grant_covers(0, 0));
        assert!(grant_covers(4 << 20, 1 << 20));
        assert!(!grant_covers(1 << 20, 4 << 20));
    }

    /// Mirrors carveout_lend_test.zig:37 and :189: the request JSON carries
    /// the key, op and rounded size; a wrong key's reason reaches the caller.
    #[test]
    fn the_request_json_carries_the_key_the_op_and_the_rounded_ask() {
        assert_eq!(
            request_json("kindlingai_1", 2 << 20).expect("json"),
            "{\"key\":\"kindlingai_1\",\"op\":\"alloc\",\"size\":2097152}"
        );
        let parsed: serde_json::Value =
            serde_json::from_str(&request_json("kindlingai_1", 2 << 20).expect("json"))
                .expect("parse");
        assert_eq!(parsed["key"], "kindlingai_1");
        assert_eq!(parsed["op"], "alloc");
        assert_eq!(parsed["size"], 2 << 20);
        let long = "k".repeat(REQUEST_MAX);
        assert_eq!(request_json(&long, 1 << 20), Err(Error::DaemonRefused));
        let mut said = Reason::default();
        assert_eq!(
            granted(
                b"{\"ok\": false, \"error\": \"missing or unknown key\"}",
                &mut said
            ),
            None
        );
        assert_eq!(said.text(), b"missing or unknown key");
        assert_eq!(
            said.format(),
            ", the daemon said \"missing or unknown key\""
        );
        assert_eq!(Reason::default().format(), "");
        assert_eq!(CONTROL_MAX, 64);
        assert_eq!(PATH_MAX, 108);
        assert_eq!(REPLY_MAX, 4096);
    }
}
