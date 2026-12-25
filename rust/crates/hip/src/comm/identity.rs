//! What a rank runs, digested for its join: the executable, the checkpoint's
//! config.json, its index and its shards.
//!
//! Port of `zig/src/hip/comm/identity.zig` (166 lines) with its witness.

use crate::agree::Identity;
use std::fmt;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

/// Blocks of each shard's tensor bytes the weights' digest reads, spread
/// evenly from its first byte to its last.
const SAMPLES: usize = 64;
const BLOCK: usize = 4096;

/// The digest's refusals (upstream's `error{ FileShrank, BadIndex, BadHeader }`
/// plus file I/O).
#[derive(Debug)]
pub enum Error {
    FileShrank,
    BadIndex,
    BadHeader,
    Io(std::io::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::FileShrank => f.write_str("FileShrank"),
            Error::BadIndex => f.write_str("BadIndex"),
            Error::BadHeader => f.write_str("BadHeader"),
            Error::Io(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

/// This process's executable and the checkpoint in `dir` (Linux, where the
/// HIP engine runs).
///
/// Upstream: `identity.zig:12  pub fn ofThis`.
pub fn of_this(dir: &str) -> Result<Identity, Error> {
    of("/proc/self/exe", dir)
}

/// The digests of `program` (this executable) and of the checkpoint in
/// `dir`; paths are not part of them.
///
/// Upstream: `identity.zig:17  pub fn of`.
pub fn of(program: &str, dir: &str) -> Result<Identity, Error> {
    let config = Path::new(dir).join("config.json");
    Ok(Identity {
        program: file_digest(Path::new(program))?,
        config: file_digest(&config)?,
        weights: weights_digest(dir)?,
    })
}

/// sha256 of a whole file, read in pieces.
///
/// Upstream: `identity.zig:27  fn fileDigest`.
fn file_digest(path: &Path) -> Result<[u8; 32], Error> {
    let mut file = File::open(path)?;
    let size = file.metadata()?.len();
    let mut buf = vec![0u8; 4 << 20];
    let mut h = sha2::Sha256::new();
    use sha2::Digest;
    let mut at: u64 = 0;
    while at < size {
        let want = ((size - at) as usize).min(buf.len());
        let n = file.read(&mut buf[..want])?;
        if n == 0 {
            return Err(Error::FileShrank);
        }
        h.update(&buf[..n]);
        at += n as u64;
    }
    Ok(h.finalize().into())
}

/// sha256 of the weight index (when there is one) and, shard by shard in
/// name order, its size, header and samples.
///
/// Upstream: `identity.zig:44  fn weightsDigest`.
fn weights_digest(dir: &str) -> Result<[u8; 32], Error> {
    use sha2::Digest;
    let mut h = sha2::Sha256::new();
    let mut names: Vec<String> = Vec::new();
    let index_path = Path::new(dir).join("model.safetensors.index.json");
    match std::fs::read(&index_path) {
        Ok(bytes) => {
            h.update(&bytes);
            let root: serde_json::Value =
                serde_json::from_slice(&bytes).map_err(|_| Error::BadIndex)?;
            let root = root.as_object().ok_or(Error::BadIndex)?;
            let map = root.get("weight_map").ok_or(Error::BadIndex)?;
            let map = map.as_object().ok_or(Error::BadIndex)?;
            for v in map.values() {
                if let Some(s) = v.as_str() {
                    names.push(s.to_string());
                }
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            names.push("model.safetensors".to_string());
        }
        Err(e) => return Err(Error::Io(e)),
    }
    names.sort();
    let mut last: Option<String> = None;
    for name in names {
        if last.as_deref() == Some(name.as_str()) {
            continue;
        }
        last = Some(name.clone());
        shard_digest(&Path::new(dir).join(&name), &mut h)?;
    }
    Ok(h.finalize().into())
}

/// A shard's size, its header, and `samples` blocks of its tensor bytes (all
/// of them when they are fewer).
///
/// Upstream: `identity.zig:79  fn shardDigest`.
fn shard_digest(path: &Path, h: &mut sha2::Sha256) -> Result<(), Error> {
    use sha2::Digest;
    let mut file = File::open(path)?;
    let size = file.metadata()?.len();
    let mut head = [0u8; 8];
    if read_at(&mut file, &mut head, 0)? != 8 {
        return Err(Error::BadHeader);
    }
    let n = u64::from_le_bytes(head);
    if n > 1 << 30 || 8 + n > size {
        return Err(Error::BadHeader);
    }
    h.update(size.to_ne_bytes());
    let mut header = vec![0u8; n as usize];
    if read_at(&mut file, &mut header, 8)? != header.len() {
        return Err(Error::BadHeader);
    }
    h.update(&header);
    let start = 8 + n;
    let span = size - start;
    let mut buf = [0u8; BLOCK];
    if span <= (SAMPLES * BLOCK) as u64 {
        let mut at = start;
        while at < size {
            let want = ((size - at) as usize).min(BLOCK);
            let got = read_at(&mut file, &mut buf[..want], at)?;
            if got == 0 {
                return Err(Error::FileShrank);
            }
            h.update(&buf[..got]);
            at += got as u64;
        }
        return Ok(());
    }
    for i in 0..SAMPLES {
        let at = start + (i as u64) * (span - BLOCK as u64) / (SAMPLES as u64 - 1);
        if read_at(&mut file, &mut buf, at)? != BLOCK {
            return Err(Error::FileShrank);
        }
        h.update(buf);
    }
    Ok(())
}

fn read_at(file: &mut File, out: &mut [u8], at: u64) -> Result<usize, Error> {
    file.seek(SeekFrom::Start(at))?;
    let mut off = 0usize;
    while off < out.len() {
        let n = file.read(&mut out[off..])?;
        if n == 0 {
            break;
        }
        off += n;
    }
    Ok(off)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    static SERIAL: AtomicU64 = AtomicU64::new(0);

    /// Upstream: `identity.zig:120  fn writeCheckpoint`.
    fn write_checkpoint(root: &Path, sub: &str, config: &str, bytes: &[u8]) -> Result<(), Error> {
        let header = format!(
            "{{\"w\":{{\"dtype\":\"U8\",\"shape\":[{}],\"data_offsets\":[0,{}]}}}}",
            bytes.len(),
            bytes.len()
        );
        let mut file = Vec::new();
        file.extend_from_slice(&(header.len() as u64).to_le_bytes());
        file.extend_from_slice(header.as_bytes());
        file.extend_from_slice(bytes);
        let d = root.join(sub);
        fs::create_dir_all(&d)?;
        fs::write(d.join("config.json"), config)?;
        fs::write(d.join("model.safetensors"), &file)?;
        Ok(())
    }

    /// Upstream: `identity.zig:147  test "a checkpoint's identity follows its contents, not its path: config, header and sampled bytes"`.
    #[test]
    fn checkpoint_identity_follows_contents_not_path() {
        let root = std::env::temp_dir().join(format!(
            "tensorfold-hip-identity-{}-{}",
            std::process::id(),
            SERIAL.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&root).expect("tmp root");
        let big_len = 4 * SAMPLES * BLOCK;
        let mut big = vec![0u8; big_len];
        for (i, b) in big.iter_mut().enumerate() {
            *b = (i.wrapping_mul(7) & 0xff) as u8;
        }
        write_checkpoint(&root, "a", "{\"n\":1}", &big).expect("a");
        write_checkpoint(&root, "b/elsewhere", "{\"n\":1}", &big).expect("b");
        big[0] = big[0].wrapping_add(1);
        write_checkpoint(&root, "c", "{\"n\":1}", &big).expect("c");
        big[0] = big[0].wrapping_sub(1);
        write_checkpoint(&root, "d", "{\"n\":2}", &big).expect("d");
        write_checkpoint(&root, "e", "{\"n\":1}", &[1, 2, 3, 4, 5]).expect("e");
        write_checkpoint(&root, "f", "{\"n\":1}", &[1, 2, 3, 4, 6]).expect("f");
        let program = root.join("a").join("config.json");
        let mut ids = Vec::new();
        for sub in ["a", "b/elsewhere", "c", "d", "e", "f"] {
            let dir = root.join(sub);
            ids.push(
                of(program.to_str().expect("utf8"), dir.to_str().expect("utf8"))
                    .expect("identity"),
            );
        }
        assert_eq!(ids[0], ids[1]);
        assert_ne!(ids[0].weights, ids[2].weights);
        assert_eq!(ids[0].config, ids[2].config);
        assert_ne!(ids[0].config, ids[3].config);
        assert_eq!(ids[0].weights, ids[3].weights);
        assert_ne!(ids[4].weights, ids[5].weights);
        let _ = fs::remove_dir_all(&root);
    }
}
