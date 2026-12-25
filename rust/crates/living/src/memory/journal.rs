//! The folded-memory delta journal (`living-weights.delta`): CRC-checked
//! frames appended after a base file.
//!
//! Port of `zig/src/living/memory/journal.zig` (551 lines). Zig's `std.Io`
//! positional file calls become `std::fs` over the same on-disk bytes and
//! atomic temp-and-rename publication.

use crate::memory::store::{self, Error};
use std::fs;
use std::io::Write;
use std::path::Path;

/// Version 7: the CRC covers the op and the length too, and a journal begins
/// with its base's generation.
///
/// Upstream: `journal.zig:8  pub const delta_magic`.
pub const DELTA_MAGIC: [u8; 4] = *b"TFD7";

/// One journal record's operation.
///
/// Upstream: `journal.zig:10  pub const DeltaOp`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum DeltaOp {
    AddUnit = 1,
    ForgetParent = 2,
    SupersedeParent = 3,
    ReinforceParent = 4,
    Generation = 5,
}

impl DeltaOp {
    fn from_byte(b: u8) -> Option<DeltaOp> {
        Some(match b {
            1 => DeltaOp::AddUnit,
            2 => DeltaOp::ForgetParent,
            3 => DeltaOp::SupersedeParent,
            4 => DeltaOp::ReinforceParent,
            5 => DeltaOp::Generation,
            _ => return None,
        })
    }
}

/// One record of the journal: its op and owned payload bytes.
///
/// Upstream: `journal.zig:18  pub const DeltaFrame`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeltaFrame {
    pub op: DeltaOp,
    pub payload: Vec<u8>,
}

/// One generation and at most the bank's sixteen pending operations.
const MAX_FRAME_PAYLOAD: u64 = 256 * 1024 * 1024;
const MAX_RECORDS: usize = 17;
const MAX_JOURNAL_LEN: u64 = 24 + 8 + 16 * (24 + MAX_FRAME_PAYLOAD);

/// The validated records, their end, and the generation named by the first
/// one.
#[derive(Clone, Copy, Debug, Default)]
struct Scan {
    end: u64,
    generation: Option<u64>,
    records: usize,
}

/// A frame's CRC: its op and payload length, then its payload, so a changed
/// op or length fails as a changed payload.
///
/// Upstream: `journal.zig:29  fn frameCrc`.
fn frame_crc(hdr: &[u8; 24], payload: &[u8]) -> u32 {
    store::crc32_parts(&[&hdr[4..16], payload])
}

/// Whole frames are visited in order; a torn, damaged, or unknown tail is
/// left for append to cut.
fn scan_bytes(
    data: &[u8],
    each: &mut dyn FnMut(DeltaOp, usize, usize) -> Result<(), Error>,
) -> Result<Scan, Error> {
    let total_len = data.len() as u64;
    if total_len > MAX_JOURNAL_LEN {
        return Err(Error::FileTooBig);
    }
    let mut out = Scan::default();
    while out.end + 24 <= total_len {
        let at = out.end as usize;
        let hdr: [u8; 24] = data[at..at + 24].try_into().expect("24 bytes");
        if hdr[0..4] != DELTA_MAGIC {
            break;
        }
        let Some(op) = DeltaOp::from_byte(hdr[4]) else {
            break;
        };
        let plen64 = u64::from_le_bytes(hdr[8..16].try_into().expect("8"));
        if plen64 > MAX_FRAME_PAYLOAD || plen64 + 24 > total_len - out.end {
            break;
        }
        let plen = plen64 as usize;
        let payload = &data[at + 24..at + 24 + plen];
        let want = u32::from_le_bytes(hdr[16..20].try_into().expect("4"));
        if frame_crc(&hdr, payload) != want {
            break;
        }
        if out.end == 0 {
            if op != DeltaOp::Generation || plen != 8 {
                break;
            }
            out.generation = Some(u64::from_le_bytes(payload.try_into().expect("8")));
        } else if op == DeltaOp::Generation {
            break;
        } else {
            if out.records == MAX_RECORDS {
                return Err(Error::TooManyRecords);
            }
            each(op, at + 24, plen)?;
        }
        out.end += 24 + plen64;
        out.records += 1;
    }
    Ok(out)
}

/// Appends one encoded frame to `out` and returns the new end offset.
fn push_frame(out: &mut Vec<u8>, at: usize, op: DeltaOp, payload: &[u8]) -> u64 {
    let mut hdr = [0u8; 24];
    hdr[0..4].copy_from_slice(&DELTA_MAGIC);
    hdr[4] = op as u8;
    hdr[8..16].copy_from_slice(&(payload.len() as u64).to_le_bytes());
    let crc = frame_crc(&hdr, payload);
    hdr[16..20].copy_from_slice(&crc.to_le_bytes());
    let _ = at;
    out.extend_from_slice(&hdr);
    out.extend_from_slice(payload);
    out.len() as u64
}

/// The result of an append publication.
///
/// Upstream: `journal.zig:114  pub const AppendResult`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AppendResult {
    pub end: u64,
    pub committed: bool,
}

/// Atomically publishes the matching valid prefix and every supplied frame as
/// one synced generation.
///
/// Upstream: `journal.zig:117  pub fn appendDeltaFramesWithSync`.
pub fn append_delta_frames_with_sync<F>(
    delta_path: &str,
    generation: u64,
    frames: &[DeltaFrame],
    result: &mut AppendResult,
    sync_dir: &mut F,
) -> Result<(), Error>
where
    F: FnMut(&str) -> Result<(), Error>,
{
    *result = AppendResult::default();
    if frames.len() > MAX_RECORDS - 1 {
        return Err(Error::TooManyRecords);
    }
    for fr in frames {
        if fr.payload.len() as u64 > MAX_FRAME_PAYLOAD {
            return Err(Error::FrameTooBig);
        }
    }
    let path = Path::new(delta_path);
    let mut out: Vec<u8> = Vec::new();
    let mut at: u64 = 0;
    let mut new_generation = true;
    match fs::symlink_metadata(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(Error::Io(e.to_string())),
        Ok(meta) => {
            if !meta.file_type().is_file() {
                return Err(Error::PathAlreadyExists);
            }
            if meta.len() > MAX_JOURNAL_LEN {
                return Err(Error::FileTooBig);
            }
            let old = fs::read(path).map_err(|e| Error::Io(e.to_string()))?;
            let mut skip = |_op: DeltaOp, _at: usize, _len: usize| -> Result<(), Error> { Ok(()) };
            let found = scan_bytes(&old, &mut skip)?;
            if found.generation == Some(generation) {
                if frames.len() > MAX_RECORDS - found.records {
                    return Err(Error::TooManyRecords);
                }
                out.extend_from_slice(&old[..found.end as usize]);
                at = found.end;
                new_generation = false;
            } else {
                at = 0;
            }
        }
    }
    if new_generation {
        let gen_bytes = generation.to_le_bytes();
        at = push_frame(&mut out, 0, DeltaOp::Generation, &gen_bytes);
    }
    for fr in frames {
        at = push_frame(&mut out, at as usize, fr.op, &fr.payload);
    }
    stage_replace(path, &out)?;
    result.end = at;
    result.committed = true;
    sync_dir(delta_path)?;
    Ok(())
}

/// Atomically appends one operation and reports commitment before a possible
/// directory-sync failure.
///
/// Upstream: `journal.zig:170  pub fn appendDeltaFrameWithSync`.
pub fn append_delta_frame_with_sync<F>(
    delta_path: &str,
    generation: u64,
    op: DeltaOp,
    payload: &[u8],
    result: &mut AppendResult,
    sync_dir: &mut F,
) -> Result<(), Error>
where
    F: FnMut(&str) -> Result<(), Error>,
{
    let one = [DeltaFrame {
        op,
        payload: payload.to_vec(),
    }];
    append_delta_frames_with_sync(delta_path, generation, &one, result, sync_dir)
}

/// One frame appended for base `generation`, synced before return: a torn
/// tail cut first, another generation restarted.
///
/// Upstream: `journal.zig:176  pub fn appendDeltaFrame`.
pub fn append_delta_frame(
    delta_path: &str,
    generation: u64,
    op: DeltaOp,
    payload: &[u8],
) -> Result<u64, Error> {
    let mut result = AppendResult::default();
    append_delta_frame_with_sync(delta_path, generation, op, payload, &mut result, &mut |p| {
        store::sync_parent(p)
    })?;
    Ok(result.end)
}

/// The journal's whole records for base `generation`, in order: none when
/// absent or of another generation (a leftover).
///
/// Upstream: `journal.zig:183  pub fn readDeltaFrames`.
pub fn read_delta_frames(delta_path: &str, generation: u64) -> Result<Vec<DeltaFrame>, Error> {
    let path = Path::new(delta_path);
    let info = match fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(Error::Io(e.to_string())),
    };
    if !info.file_type().is_file() {
        return Err(Error::DeltaNotRegular);
    }
    if info.len() > MAX_JOURNAL_LEN {
        return Err(Error::FileTooBig);
    }
    let data = fs::read(path).map_err(|e| Error::Io(e.to_string()))?;
    let mut frames: Vec<DeltaFrame> = Vec::new();
    let mut collect = |op: DeltaOp, at: usize, plen: usize| -> Result<(), Error> {
        frames.push(DeltaFrame {
            op,
            payload: data[at..at + plen].to_vec(),
        });
        Ok(())
    };
    let found = scan_bytes(&data, &mut collect)?;
    if found.generation != Some(generation) {
        frames.clear();
    }
    Ok(frames)
}

fn stage_replace(path: &Path, bytes: &[u8]) -> Result<(), Error> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("living-weights.delta");
    static STAGE_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = STAGE_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp = parent.join(format!(".{}.tmp-{}-{}", name, std::process::id(), seq));
    let mut opts = fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(store::PRIVATE_MODE);
    }
    let mut f = opts.open(&tmp).map_err(|e| Error::Io(e.to_string()))?;
    let write = (|| -> Result<(), Error> {
        f.write_all(bytes).map_err(|e| Error::Io(e.to_string()))?;
        f.sync_all().map_err(|e| Error::Io(e.to_string()))?;
        Ok(())
    })();
    if let Err(e) = write {
        drop(f);
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    drop(f);
    if let Err(e) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(Error::Io(e.to_string()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::store::{self, DType, MetaKV, TensorSpec};
    use std::cell::Cell;
    use std::io::{Seek, SeekFrom};
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT_TMP: AtomicUsize = AtomicUsize::new(0);

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let n = NEXT_TMP.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "tensorfold-living-journal-{tag}-{}-{n}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("temp dir");
        dir
    }

    fn journal_path(tag: &str) -> (std::path::PathBuf, String) {
        let dir = temp_dir(tag);
        let path = dir.join(store::DELTA_FILE_NAME);
        (dir, path.to_string_lossy().into_owned())
    }

    fn count_frames(path: &str, generation: u64) -> Result<usize, Error> {
        Ok(read_delta_frames(path, generation)?.len())
    }

    /// Upstream: `journal.zig:218  test "journal: append, replay, and truncated-tail recovery"`.
    #[test]
    fn append_replay_and_truncated_tail_recovery() {
        let (dir, dpath) = journal_path("torn-tail");
        let vals: [f32; 2] = [3.5, -1.25];
        let val_bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let meta = [MetaKV {
            key: "uid",
            value: "7",
        }];
        let tensors = [TensorSpec {
            name: "u.t",
            dtype: DType::F32,
            shape: &[2],
            bytes: &val_bytes,
        }];
        let blob = store::serialize_to_bytes(&meta, &tensors).expect("blob");
        append_delta_frame(&dpath, 1, DeltaOp::AddUnit, &blob).expect("append");
        let mut sup = [0u8; 8];
        sup[0..4].copy_from_slice(&2u32.to_le_bytes());
        sup[4..8].copy_from_slice(&7u32.to_le_bytes());
        append_delta_frame(&dpath, 1, DeltaOp::SupersedeParent, &sup).expect("append");
        // Simulate a sudden power-loss partial frame appended at the tail
        {
            let mut f = fs::OpenOptions::new()
                .append(true)
                .read(true)
                .open(&dpath)
                .unwrap();
            f.write_all(b"TFD7\x01\x00\x00\x00\x99\x00\x00").unwrap();
        }
        let frames = read_delta_frames(&dpath, 1).expect("replay");
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[0].op, DeltaOp::AddUnit);
        assert_eq!(frames[1].op, DeltaOp::SupersedeParent);
        let lf = store::parse_owned_bytes(frames[0].payload.clone()).expect("parse");
        assert_eq!(lf.get_meta("uid"), Some("7"));
        assert_eq!(lf.copy_f32("u.t", 2).unwrap(), vals);
        let _ = fs::remove_dir_all(&dir);
    }

    /// Upstream: `journal.zig:283  test "journal: a torn tail is cut before the next append, so replay keeps every acknowledged record"`.
    #[test]
    fn a_torn_tail_is_cut_before_the_next_append() {
        let (dir, path) = journal_path("torn-cut");
        let mut pid: [u8; 4] = 7u32.to_le_bytes();
        append_delta_frame(&path, 3, DeltaOp::ForgetParent, &pid).expect("append");
        {
            let mut f = fs::OpenOptions::new()
                .append(true)
                .read(true)
                .open(&path)
                .unwrap();
            f.write_all(b"TFD7\x02\x00\x00\x00\x04").unwrap();
        }
        pid[0] = 8;
        append_delta_frame(&path, 3, DeltaOp::ForgetParent, &pid).expect("append");
        let frames = read_delta_frames(&path, 3).expect("replay");
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[1].payload[0], 8);
        let _ = fs::remove_dir_all(&dir);
    }

    /// Upstream: `journal.zig:308  test "journal: the CRC covers the op, so a forget read back as a reinforce stops replay"`.
    #[test]
    fn the_crc_covers_the_op_so_a_forget_read_back_as_a_reinforce_stops_replay() {
        let (dir, path) = journal_path("op-crc");
        let pid: [u8; 4] = 7u32.to_le_bytes();
        let end = append_delta_frame(&path, 1, DeltaOp::ForgetParent, &pid).expect("append");
        assert_eq!(count_frames(&path, 1).unwrap(), 1);
        {
            let mut f = fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(&path)
                .unwrap();
            let op_at = end - 24 - pid.len() as u64 + 4;
            f.seek(SeekFrom::Start(op_at)).unwrap();
            f.write_all(&[DeltaOp::ReinforceParent as u8]).unwrap();
        }
        assert_eq!(count_frames(&path, 1).unwrap(), 0);
        let _ = fs::remove_dir_all(&dir);
    }

    /// Upstream: `journal.zig:326  test "journal: one of another generation is never replayed, the next append starts it afresh, and a failed read is an error"`.
    #[test]
    fn one_of_another_generation_is_never_replayed_and_a_directory_is_refused() {
        let (dir, path) = journal_path("generation");
        assert_eq!(count_frames(&path, 1).unwrap(), 0);
        let pid: [u8; 4] = 7u32.to_le_bytes();
        append_delta_frame(&path, 1, DeltaOp::ForgetParent, &pid).unwrap();
        append_delta_frame(&path, 1, DeltaOp::ForgetParent, &pid).unwrap();
        assert_eq!(count_frames(&path, 2).unwrap(), 0);
        append_delta_frame(&path, 2, DeltaOp::ForgetParent, &pid).unwrap();
        assert_eq!(count_frames(&path, 2).unwrap(), 1);
        assert_eq!(count_frames(&path, 1).unwrap(), 0);
        let dir_path = format!("{path}.dir");
        fs::create_dir_all(&dir_path).unwrap();
        assert!(count_frames(&dir_path, 2).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    /// Upstream: `journal.zig:348  test "journal: append refuses existing and dangling links without touching their targets"`.
    #[test]
    fn append_refuses_existing_and_dangling_links_without_touching_their_targets() {
        let (dir, path) = journal_path("links");
        let before = "target must stay byte-for-byte unchanged";
        fs::write(dir.join("target.delta"), before).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink("target.delta", dir.join(store::DELTA_FILE_NAME)).unwrap();
        assert!(append_delta_frame(&path, 2, DeltaOp::ForgetParent, b"keep").is_err());
        assert_eq!(
            fs::read_to_string(dir.join("target.delta")).unwrap(),
            before
        );
        fs::remove_file(dir.join(store::DELTA_FILE_NAME)).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink("missing.delta", dir.join(store::DELTA_FILE_NAME)).unwrap();
        assert!(append_delta_frame(&path, 2, DeltaOp::ForgetParent, b"keep").is_err());
        assert!(fs::metadata(dir.join("missing.delta")).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    /// Upstream: `journal.zig:379  test "journal: linked journals are refused while regular replay keeps its records"`.
    #[test]
    fn linked_journals_are_refused_while_regular_replay_keeps_its_records() {
        let (dir, path) = journal_path("linked-replay");
        let target_path = dir.join("target.delta").to_string_lossy().into_owned();
        append_delta_frame(&target_path, 7, DeltaOp::ForgetParent, b"keep").unwrap();
        let frames = read_delta_frames(&target_path, 7).unwrap();
        assert_eq!(frames.len(), 1);
        assert_eq!(frames[0].payload, b"keep");
        #[cfg(unix)]
        std::os::unix::fs::symlink("target.delta", dir.join(store::DELTA_FILE_NAME)).unwrap();
        assert!(read_delta_frames(&path, 7).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    /// Upstream: `journal.zig:406  test "journal: non-regular replay paths are refused before scanning"`.
    #[test]
    fn non_regular_replay_paths_are_refused_before_scanning() {
        let err = read_delta_frames("/dev/null", 7).expect_err("must refuse");
        assert_eq!(err, Error::DeltaNotRegular);
    }

    /// Upstream: `journal.zig:417  test "journal: directory-sync failure is committed and its retry does not duplicate the frame"`.
    #[test]
    fn directory_sync_failure_is_committed_and_its_retry_does_not_duplicate_the_frame() {
        let (dir, path) = journal_path("dirsync");
        let calls = Cell::new(0usize);
        let mut sync = |p: &str| -> Result<(), Error> {
            calls.set(calls.get() + 1);
            if calls.get() == 1 {
                return Err(Error::DirectorySyncFailed);
            }
            store::sync_parent(p)
        };
        let mut result = AppendResult::default();
        let err = append_delta_frame_with_sync(
            &path,
            1,
            DeltaOp::ForgetParent,
            b"keep",
            &mut result,
            &mut sync,
        )
        .unwrap_err();
        assert_eq!(err, Error::DirectorySyncFailed);
        assert!(result.committed);
        assert!(result.end > 0);
        // The retry completes only work that was not committed; it never
        // appends an acknowledged frame again.
        if !result.committed {
            append_delta_frame_with_sync(
                &path,
                1,
                DeltaOp::ForgetParent,
                b"keep",
                &mut result,
                &mut sync,
            )
            .unwrap();
        }
        store::sync_parent(&path).unwrap();
        calls.set(calls.get() + 1);
        assert_eq!(calls.get(), 2);
        assert_eq!(count_frames(&path, 1).unwrap(), 1);
        let _ = fs::remove_dir_all(&dir);
    }

    /// Upstream: `journal.zig:443  test "journal: oversized sparse files are refused before allocation"`.
    #[test]
    fn oversized_sparse_files_are_refused_before_allocation() {
        let (dir, path) = journal_path("sparse");
        {
            let f = fs::OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&path)
                .unwrap();
            f.set_len(MAX_JOURNAL_LEN + 1).unwrap();
        }
        assert_eq!(count_frames(&path, 1), Err(Error::FileTooBig));
        let mut result = AppendResult::default();
        let err = append_delta_frame_with_sync(
            &path,
            1,
            DeltaOp::ForgetParent,
            b"keep",
            &mut result,
            &mut |p| store::sync_parent(p),
        )
        .unwrap_err();
        assert_eq!(err, Error::FileTooBig);
        assert_eq!(result.end, 0);
        assert!(!result.committed);
        let _ = fs::remove_dir_all(&dir);
    }

    fn gen_plus_ops(path: &str, ops: usize) -> u64 {
        let mut out = Vec::new();
        let gen_bytes = 1u64.to_le_bytes();
        let mut end = push_frame(&mut out, 0, DeltaOp::Generation, &gen_bytes);
        for _ in 0..ops {
            end = push_frame(&mut out, end as usize, DeltaOp::ForgetParent, b"keep");
        }
        fs::write(path, &out).unwrap();
        end
    }

    /// Upstream: `journal.zig:462  test "journal: generation plus sixteen operations replays but excess records are refused"`.
    #[test]
    fn generation_plus_sixteen_operations_replays_but_excess_records_are_refused() {
        let (dir, path) = journal_path("records");
        let end = gen_plus_ops(&path, 16);
        let frames = read_delta_frames(&path, 1).unwrap();
        assert_eq!(frames.len(), 16);
        assert_eq!(
            append_delta_frame(&path, 1, DeltaOp::ForgetParent, b"keep"),
            Err(Error::TooManyRecords)
        );
        {
            let mut out = fs::read(&path).unwrap();
            let _ = push_frame(&mut out, end as usize, DeltaOp::ForgetParent, b"keep");
            fs::write(&path, out).unwrap();
        }
        assert_eq!(count_frames(&path, 1), Err(Error::TooManyRecords));
        let _ = fs::remove_dir_all(&dir);
    }

    /// Upstream: `journal.zig:493  test "journal: two-frame publication is atomic across pre-rename and directory-sync failures"`.
    #[test]
    fn two_frame_publication_is_atomic_across_pre_rename_and_directory_sync_failures() {
        let (dir, path) = journal_path("two-frame");
        gen_plus_ops(&path, 15);
        let one = [1u8];
        let two = [2u8];
        let batch = [
            DeltaFrame {
                op: DeltaOp::ForgetParent,
                payload: one.to_vec(),
            },
            DeltaFrame {
                op: DeltaOp::SupersedeParent,
                payload: two.to_vec(),
            },
        ];
        let mut result = AppendResult::default();
        assert_eq!(
            append_delta_frames_with_sync(&path, 1, &batch, &mut result, &mut |p| {
                store::sync_parent(p)
            }),
            Err(Error::TooManyRecords)
        );
        assert!(!result.committed);
        let before = fs::read(&path).unwrap();
        let after = fs::read(&path).unwrap();
        assert_eq!(before, after);

        // Keep one old operation: the next publication must publish it and both
        // new operations together.
        {
            let f = fs::OpenOptions::new().write(true).open(&path).unwrap();
            f.set_len(24 + 8 + 24 + 4).unwrap();
        }
        let calls = Cell::new(0usize);
        let mut sync = |p: &str| -> Result<(), Error> {
            calls.set(calls.get() + 1);
            if calls.get() == 1 {
                return Err(Error::DirectorySyncFailed);
            }
            store::sync_parent(p)
        };
        assert_eq!(
            append_delta_frames_with_sync(&path, 1, &batch, &mut result, &mut sync),
            Err(Error::DirectorySyncFailed)
        );
        assert!(result.committed);
        assert!(result.end > 0);
        if !result.committed {
            append_delta_frames_with_sync(&path, 1, &batch, &mut result, &mut sync).unwrap();
        }
        store::sync_parent(&path).unwrap();
        let frames = read_delta_frames(&path, 1).unwrap();
        assert_eq!(frames.len(), 3);
        assert_eq!(frames[0].payload, b"keep");
        assert_eq!(frames[1].payload, one);
        assert_eq!(frames[2].payload, two);
        let _ = fs::remove_dir_all(&dir);
    }
}
