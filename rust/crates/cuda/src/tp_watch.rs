//! Ranks' liveness lines: a TCP line from each rank to rank 0, open before
//! NCCL: rank 0's NCCL id, ready, error, wake.
//!
//! Port of `zig/src/cuda/tp_watch.zig` (573 lines) and its host witnesses
//! `tp_watch_explain_test.zig`, `tp_watch_id_test.zig` and the wire parts of
//! `tp_watch.zig`'s own tests. The socket/thread/futex runtime (`start`,
//! `watch`, `sleep`, `takeId`, child-process tests) is the OS/FFI half and
//! is not ported; the record wire layout, NCCL-id assembly and oracle,
//! refusal wording and startup address parse are pure host state.

/// One record on a line: ready, an error and its name, rank 0's wake, or a
/// part of rank 0's NCCL id.
///
/// Upstream: `tp_watch.zig:10  const Record = extern struct { kind: u32, rank: u32, text: [56]u8 }`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Record {
    pub kind: u32,
    pub rank: u32,
    pub text: [u8; 56],
}

/// Upstream: `tp_watch.zig:10  @sizeOf(Record)`.
pub const RECORD_BYTES: usize = std::mem::size_of::<Record>();
const _: () = assert!(RECORD_BYTES == 64);

/// Record kinds (upstream `tp_watch.zig:11-14`).
pub const READY_KIND: u32 = 1;
pub const ERROR_KIND: u32 = 2;
pub const WAKE_KIND: u32 = 3;
pub const ID_KIND: u32 = 4;

/// Upstream `tp_line.zig:7  pub const max_lines`.
pub const MAX_LINES: usize = 16;
/// `ncclUniqueId`'s bytes (upstream `tp_watch.zig:16`).
pub const ID_LEN: usize = 128;
/// An id record's bytes, from `text[8]`; its part's number is `text[0]`.
/// Upstream: `tp_watch.zig:17`.
pub const ID_PART: usize = 48;
/// Upstream: `tp_watch.zig:18  const id_parts`.
pub const ID_PARTS: usize = ID_LEN.div_ceil(ID_PART);
/// Upstream: `tp_watch.zig:19  const id_all`.
pub const ID_ALL: u32 = (1 << ID_PARTS) - 1;

/// What a rank's liveness line failing to start means, for the load error;
/// `None` for any other error.
///
/// Upstream: `tp_watch.zig:52  pub fn explain`; the `else` arm delegates to
/// the platform's `rank_auth.explain`, whose key-file wording stays in the
/// unported platform half.
pub fn explain(e: WatchError) -> Option<&'static str> {
    match e {
        WatchError::BindFailed => Some("rank 0 could not listen on NCCL_COMM_ID's port + 1, where the ranks' liveness lines meet: another process may hold it (often an earlier server still exiting) or NCCL_COMM_ID's host may not be this machine's; wait for that process to exit or choose another NCCL_COMM_ID port"),
        WatchError::RankNeverCame => Some("not every rank connected its liveness line within 5 minutes on NCCL_COMM_ID's port + 1: start every rank with the same NCCL_COMM_ID and check that port is reachable"),
        WatchError::AcceptFailed => Some("rank 0 could not accept another rank's liveness line on NCCL_COMM_ID's port + 1"),
        _ => None,
    }
}

/// The named failures of the liveness line and its start-up.
///
/// Upstream: the error names `explain` switches on plus the other named
/// errors its test checks return null.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WatchError {
    BindFailed,
    RankNeverCame,
    AcceptFailed,
    OutOfMemory,
    SocketFailed,
    NoCommId,
    NcclUnavailable,
    RankNeverReady,
    RankNeverSentId,
    TooManyRanks,
    CheckpointBytesDiffer,
}

impl std::fmt::Display for WatchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            WatchError::BindFailed => "BindFailed",
            WatchError::RankNeverCame => "RankNeverCame",
            WatchError::AcceptFailed => "AcceptFailed",
            WatchError::OutOfMemory => "OutOfMemory",
            WatchError::SocketFailed => "SocketFailed",
            WatchError::NoCommId => "NoCommId",
            WatchError::NcclUnavailable => "NcclUnavailable",
            WatchError::RankNeverReady => "RankNeverReady",
            WatchError::RankNeverSentId => "RankNeverSentId",
            WatchError::TooManyRanks => "TooManyRanks",
            WatchError::CheckpointBytesDiffer => "CheckpointBytesDiffer",
        })
    }
}

impl std::error::Error for WatchError {}

impl Record {
    /// A record with zeroed text.
    pub const fn new(kind: u32, rank: u32) -> Record {
        Record {
            kind,
            rank,
            text: [0; 56],
        }
    }

    /// Serializes the fixed 64-byte wire record (little-endian fields, the
    /// upstream `extern struct` layout on the target).
    ///
    /// Upstream: `std.mem.asBytes(&r)` in `send`/`watch`.
    pub fn to_bytes(&self) -> [u8; RECORD_BYTES] {
        let mut out = [0u8; RECORD_BYTES];
        out[0..4].copy_from_slice(&self.kind.to_le_bytes());
        out[4..8].copy_from_slice(&self.rank.to_le_bytes());
        out[8..64].copy_from_slice(&self.text);
        out
    }

    /// Parses a fixed 64-byte wire record.
    pub fn from_bytes(bytes: &[u8; RECORD_BYTES]) -> Record {
        let mut text = [0u8; 56];
        text.copy_from_slice(&bytes[8..64]);
        Record {
            kind: u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
            rank: u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
            text,
        }
    }

    /// An error record naming the failure, cut to the record's 56 bytes.
    ///
    /// Upstream: `fail` (tp_watch.zig:121) and the error-name record test.
    pub fn error(rank: u32, name: &[u8]) -> Record {
        let mut r = Record::new(ERROR_KIND, rank);
        let n = name.len().min(r.text.len());
        r.text[..n].copy_from_slice(&name[..n]);
        r
    }

    /// A ready record carrying the checkpoint digest.
    ///
    /// Upstream: `ready` (tp_watch.zig:105).
    pub fn ready(rank: u32, digest: &[u8; 32]) -> Record {
        let mut r = Record::new(READY_KIND, rank);
        r.text[..32].copy_from_slice(digest);
        r
    }

    /// A wake record.
    ///
    /// Upstream: `wake` (tp_watch.zig:135).
    pub const fn wake(rank: u32) -> Record {
        Record::new(WAKE_KIND, rank)
    }

    /// The error record's name as a C string slice (zeros cut it).
    ///
    /// Upstream: `std.mem.sliceTo(&r.text, 0)` (tp_watch.zig:236).
    pub fn name(&self) -> &[u8] {
        let n = self
            .text
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(self.text.len());
        &self.text[..n]
    }
}

/// A part of rank 0's NCCL id as one record.
///
/// Upstream: `idRecord` (tp_watch.zig:168).
pub fn id_record(id: &[u8; ID_LEN], part: usize, rank: u32) -> Record {
    let mut r = Record::new(ID_KIND, rank);
    let at = part * ID_PART;
    let n = ID_PART.min(ID_LEN.saturating_sub(at));
    r.text[0] = part as u8;
    if at < ID_LEN {
        r.text[8..8 + n].copy_from_slice(&id[at..at + n]);
    }
    r
}

/// Rank 0's NCCL id as the three wire records `sendId` sends.
///
/// Upstream: `sendId` (tp_watch.zig:151).
pub fn id_records(id: &[u8; ID_LEN], rank: u32) -> [Record; ID_PARTS] {
    std::array::from_fn(|part| id_record(id, part, rank))
}

/// A rank's assembly of rank 0's NCCL id from its liveness line.
///
/// Upstream: the `id_bytes` / `id_seen` globals and `takePart`
/// (tp_watch.zig:32, 176).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IdAssembly {
    bytes: [u8; ID_LEN],
    seen: u32,
}

impl Default for IdAssembly {
    fn default() -> Self {
        IdAssembly {
            bytes: [0u8; ID_LEN],
            seen: 0,
        }
    }
}

impl IdAssembly {
    pub fn new() -> Self {
        IdAssembly::default()
    }

    /// Takes one part from `r`; a part past the id is ignored.
    ///
    /// Upstream: `takePart` (tp_watch.zig:176).
    pub fn take(&mut self, r: &Record) -> bool {
        if r.kind != ID_KIND {
            return false;
        }
        let part = r.text[0] as usize;
        if part >= ID_PARTS {
            return false;
        }
        let at = part * ID_PART;
        let n = ID_PART.min(ID_LEN - at);
        self.bytes[at..at + n].copy_from_slice(&r.text[8..8 + n]);
        self.seen |= 1 << part;
        true
    }

    /// Whether every part has been taken.
    pub fn complete(&self) -> bool {
        self.seen == ID_ALL
    }

    /// The assembled id once every part is present.
    pub fn id(&self) -> Option<[u8; ID_LEN]> {
        self.complete().then_some(self.bytes)
    }
}

/// The independent NCCL-ID wire oracle's refusals.
///
/// Upstream: `tp_watch_id_test.zig:18  verify` error names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IdWireError {
    IdPartsMissing,
    BadIdLength,
    BadIdHeader,
    BadIdPart,
    BadIdPadding,
    BadIdBytes,
}

/// The declared wire format, checked independently of `id_record`, `take`
/// and the production completion mask.
///
/// Upstream: `tp_watch_id_test.zig:18  pub fn verify`.
pub fn verify_id_records(records: &[Record], expected: &[u8]) -> Result<(), IdWireError> {
    if records.len() != ID_PARTS {
        return Err(IdWireError::IdPartsMissing);
    }
    if expected.len() != ID_LEN {
        return Err(IdWireError::BadIdLength);
    }
    let mut got = [0u8; ID_LEN];
    for (part, record) in records.iter().enumerate() {
        if RECORD_BYTES != 64 || record.kind != ID_KIND || record.rank != 0 {
            return Err(IdWireError::BadIdHeader);
        }
        if record.text[0] as usize != part {
            return Err(IdWireError::BadIdPart);
        }
        if record.text[1..8].iter().any(|&b| b != 0) {
            return Err(IdWireError::BadIdPadding);
        }
        let at = part * ID_PART;
        let n = ID_PART.min(ID_LEN - at);
        got[at..at + n].copy_from_slice(&record.text[8..8 + n]);
        if record.text[8 + n..].iter().any(|&b| b != 0) {
            return Err(IdWireError::BadIdPadding);
        }
    }
    if got.as_slice() != expected {
        return Err(IdWireError::BadIdBytes);
    }
    Ok(())
}

/// A peer's verdict that every rank loaded the same checkpoint digest.
///
/// Upstream: `ready` (tp_watch.zig:103): compares each peer's ready record
/// with this rank's digest and stops with `CheckpointBytesDiffer`.
pub fn check_ready_digests(peer_digests: &[[u8; 32]], mine: &[u8; 32]) -> Result<(), WatchError> {
    for d in peer_digests {
        if d != mine {
            return Err(WatchError::CheckpointBytesDiffer);
        }
    }
    Ok(())
}

/// `NCCL_COMM_ID`'s host (IPv4) at its port plus one: where the liveness
/// lines meet.
///
/// Upstream: `address` (tp_watch.zig:42). The upstream sockaddr stores the
/// port big-endian and the address as a little-endian u32; this returns the
/// same endpoint as `(ipv4 octets, port)`.
pub fn address(value: Option<&str>) -> Result<([u8; 4], u16), WatchError> {
    let id = value.ok_or(WatchError::NoCommId)?;
    let colon = id.rfind(':').ok_or(WatchError::NoCommId)?;
    let port: u16 = id[colon + 1..]
        .parse()
        .map_err(|_| WatchError::NoCommId)?;
    let port = port.wrapping_add(1);
    let host: std::net::Ipv4Addr = id[..colon].parse().map_err(|_| WatchError::NoCommId)?;
    Ok((host.octets(), port))
}

/// The bit an unknown record kind logs under: bit k for kind k, bit 63 for
/// 63 and up.
///
/// Upstream: `watch` (tp_watch.zig:231).
pub fn unknown_kind_bit(kind: u32) -> u64 {
    1u64 << kind.min(63)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id_bytes(seed: u8) -> [u8; ID_LEN] {
        let mut id = [0u8; ID_LEN];
        for (i, b) in id.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(37).wrapping_add(seed);
        }
        id
    }

    /// Upstream: `tp_watch_explain_test.zig:5` "a liveness line that cannot
    /// start names its port, not the glue kernels".
    #[test]
    fn explain_a_liveness_line_that_cannot_start_names_its_port_not_the_glue_kernels() {
        for e in [WatchError::BindFailed, WatchError::RankNeverCame, WatchError::AcceptFailed] {
            let text = explain(e).expect("named failure");
            assert!(text.contains("NCCL_COMM_ID's port + 1"));
            assert!(!text.contains("glue kernels"));
        }
        let bind = explain(WatchError::BindFailed).unwrap();
        assert!(bind.contains("earlier server still exiting"));
        assert!(bind.contains("host may not be this machine's"));
        let missing = explain(WatchError::RankNeverCame).unwrap();
        assert!(missing.contains("every rank"));
        assert!(!missing.contains("rank 0 waited"));
        for e in [
            WatchError::OutOfMemory,
            WatchError::SocketFailed,
            WatchError::NoCommId,
            WatchError::NcclUnavailable,
            WatchError::RankNeverReady,
        ] {
            assert_eq!(explain(e), None);
        }
    }

    /// Upstream: `tp_watch.zig:251` "a record is 64 bytes, and a name past 56
    /// bytes is cut".
    #[test]
    fn a_record_is_64_bytes_and_a_name_past_56_bytes_is_cut() {
        assert_eq!(RECORD_BYTES, 64);
        let r = Record::error(1, &[b'x'; 70]);
        assert_eq!(r.name().len(), 56);
        assert_eq!(RECORD_BYTES, r.to_bytes().len());
    }

    /// Upstream: `tp_watch.zig:379` "a rank takes rank 0's NCCL id from its
    /// line in any order, not a part past the id, and as sendId sends it".
    /// The socket/futex delivery is skipped; the record feed and assembly
    /// are the pure half.
    #[test]
    fn a_rank_takes_rank_0s_nccl_id_in_any_order_ignores_past_parts_and_matches_send_id() {
        let id = id_bytes(11);
        let mut past = id_record(&id, 1, 0);
        past.text[0] = ID_PARTS as u8;
        past.text[8..].fill(0xff);
        let mut assembly = IdAssembly::new();
        for r in [
            id_record(&id, 2, 0),
            past,
            id_record(&id, 0, 0),
            id_record(&id, 1, 0),
        ] {
            let wire = r.to_bytes();
            let decoded = Record::from_bytes(&wire);
            assembly.take(&decoded);
        }
        assert_eq!(assembly.id(), Some(id));

        // sendId again from a fresh assembly: every part of the next id
        let next = id_bytes(5);
        let mut again = IdAssembly::new();
        for r in id_records(&next, 0) {
            assert!(again.take(&r));
        }
        assert_eq!(again.id(), Some(next));
    }

    /// Upstream: `tp_watch.zig:525` "tp id coverage: rank zero fans all 128
    /// bytes to every TP2 TP3 TP4 and TP8 follower". The socketpair fanout
    /// is skipped; each world's follower decodes the three records.
    #[test]
    fn id_coverage_rank_zero_fans_all_128_bytes_to_every_tp2_tp3_tp4_and_tp8_follower() {
        for world in [2usize, 3, 4, 8] {
            let id = id_bytes(world as u8);
            let sent = id_records(&id, 0);
            for _ in 0..world - 1 {
                let records: Vec<Record> = sent.iter().map(|r| Record::from_bytes(&r.to_bytes())).collect();
                verify_id_records(&records, &id).unwrap();
            }
        }
    }

    /// Upstream: `tp_watch.zig:560` "tp id coverage: the wire oracle rejects
    /// missing parts and changed ID bytes".
    #[test]
    fn id_wire_oracle_rejects_missing_parts_and_changed_id_bytes() {
        let id = id_bytes(71);
        let mut records = [
            id_record(&id, 0, 0),
            id_record(&id, 1, 0),
            id_record(&id, 2, 0),
        ];
        verify_id_records(&records, &id).unwrap();
        assert_eq!(
            verify_id_records(&records[..2], &id),
            Err(IdWireError::IdPartsMissing)
        );
        records[1].text[8] ^= 1;
        assert_eq!(
            verify_id_records(&records, &id),
            Err(IdWireError::BadIdBytes)
        );
        records[1].text[8] ^= 1;
        records[2].text[0] = 1;
        assert_eq!(
            verify_id_records(&records, &id),
            Err(IdWireError::BadIdPart)
        );
    }

    /// Port-added: the startup endpoint parse takes the last colon's port,
    /// adds one (wrapping), and refuses a missing/malformed value or IPv6.
    #[test]
    fn port_added_address_parses_nccl_comm_id_host_and_port_plus_one() {
        assert_eq!(address(Some("10.0.0.2:29500")), Ok(([10, 0, 0, 2], 29501)));
        assert_eq!(address(Some("127.0.0.1:65535")), Ok(([127, 0, 0, 1], 0)));
        for bad in [None, Some("10.0.0.2"), Some("10.0.0.2:"), Some("::1:29500"), Some("10.0.0.2:x")] {
            assert_eq!(address(bad), Err(WatchError::NoCommId));
        }
    }

    /// Port-added: unknown kinds share bit 63 past 63 and each named kind has
    /// its own bit; ready checks refuse a mismatched digest.
    #[test]
    fn port_added_unknown_kind_bits_and_ready_digests() {
        assert_eq!(unknown_kind_bit(0), 1);
        assert_eq!(unknown_kind_bit(7), 1 << 7);
        assert_eq!(unknown_kind_bit(64), 1 << 63);
        assert_eq!(unknown_kind_bit(u32::MAX), 1 << 63);

        let mine = [3u8; 32];
        assert_eq!(check_ready_digests(&[mine, mine], &mine), Ok(()));
        let mut other = mine;
        other[0] = 4;
        assert_eq!(
            check_ready_digests(&[mine, other], &mine),
            Err(WatchError::CheckpointBytesDiffer)
        );
    }
}
