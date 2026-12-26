//! Host-testable slice of `zig/src/cli/cuda_checks.zig`: the NumPy oracle
//! reader. The weight/teacher/prefill/draw/width/margin checks drive a live
//! Nemotron CUDA engine and stay with the CUDA host; their oracle-file
//! parsing lives here over `tensorfold_core::npy`.

use std::path::Path;

/// The raw data of a `.npy` file (little-endian, C order). Upstream:
/// `cuda_checks.zig:150  fn npy` (allocator/IO become owned output).
///
/// # Errors
/// [`NpyReadError::Io`] when the file cannot be read, or the parser's
/// [`NpyReadError::Npy`] refusal.
pub fn npy(dir: &Path, name: &str) -> Result<Vec<u8>, NpyReadError> {
    let all = std::fs::read(dir.join(name)).map_err(|_| NpyReadError::Io)?;
    let array = tensorfold_core::npy::parse(&all)?;
    Ok(array.data.to_vec())
}

/// Why [`npy`] refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NpyReadError {
    Io,
    Npy(tensorfold_core::npy::NpyError),
}

impl From<tensorfold_core::npy::NpyError> for NpyReadError {
    fn from(e: tensorfold_core::npy::NpyError) -> NpyReadError {
        NpyReadError::Npy(e)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_core::npy::NpyError;

    fn scratch(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "tf-cuda-checks-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Upstream: `cuda_checks.zig:155  test "security: CUDA oracle files reject
    /// incomplete NumPy headers"`.
    #[test]
    fn security_cuda_oracle_files_reject_incomplete_numpy_headers() {
        let dir = scratch("headers");
        for data in [
            b"\x93NUMPY\x02\x00\x00\x00".as_slice(),
            b"\x93NUMPY\x01\x00\xff\xff".as_slice(),
        ] {
            std::fs::write(dir.join("oracle.npy"), data).unwrap();
            assert_eq!(
                npy(&dir, "oracle.npy"),
                Err(NpyReadError::Npy(NpyError::BadHeader))
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Port-added: a valid `.npy` returns its data bytes and a missing file
    /// is an IO refusal.
    #[test]
    fn valid_numpy_data_and_missing_file() {
        let dir = scratch("valid");
        let header = "{'descr': '<u2', 'fortran_order': False, 'shape': (2, 3), }";
        let mut buf = [0u8; 128];
        buf[..6].copy_from_slice(b"\x93NUMPY");
        buf[6] = 1;
        buf[8..10].copy_from_slice(&(header.len() as u16).to_le_bytes());
        buf[10..10 + header.len()].copy_from_slice(header.as_bytes());
        let end = 10 + header.len();
        for (i, b) in buf[end..end + 12].iter_mut().enumerate() {
            *b = i as u8;
        }
        std::fs::write(dir.join("ok.npy"), &buf[..end + 12]).unwrap();
        assert_eq!(
            npy(&dir, "ok.npy"),
            Ok((0u8..12).collect::<Vec<u8>>())
        );
        assert_eq!(npy(&dir, "missing.npy"), Err(NpyReadError::Io));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
