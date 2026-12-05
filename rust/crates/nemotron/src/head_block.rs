//! A one-pass draft block's learned inputs: each placeholder lane's
//! residual row (mask embedding + lane position).
//!
//! Port of `zig/src/families/nemotron/head_block.zig` (37 lines).
//! macOS-gated.

#![cfg(target_os = "macos")]

use tensorfold_metal::{Buffer, Device};

use crate::state::options;

/// The loader's failures (upstream's `error.BadBlockWeights`; the file
/// read's own errors ride `Io`).
#[derive(Debug)]
pub enum BlockError {
    BadWeights,
    Io(std::io::Error),
}

impl From<std::io::Error> for BlockError {
    fn from(e: std::io::Error) -> BlockError {
        BlockError::Io(e)
    }
}

/// bf16 [lanes, D]: lane j's residual input in the block (row j + 1,
/// after the stock first level's row 0) (upstream head_block.zig:8
/// Weights).
pub struct Weights {
    pub rows: Buffer,
    pub lanes: usize,
}

impl Weights {
    /// Random rows (contract tests: a drafter's guesses change rounds,
    /// never verified tokens) (upstream head_block.zig:13 random).
    ///
    /// The port's deterministic fill — upstream seeds
    /// `std.Random.DefaultPrng`; the exact stream is not a fixture (the
    /// contract only needs a normal-shaped draw's upper 16 bits).
    pub fn random(device: &Device, d: usize, lanes: usize, seed: u64) -> Weights {
        let mut rows = device.buffer_with_options(lanes * d * 2, options());
        let mut prng = Rnd::new(seed);
        for chunk in rows.bytes_mut().chunks_exact_mut(2) {
            let v = ((prng.float_norm().to_bits()) >> 16) as u16;
            chunk.copy_from_slice(&v.to_le_bytes());
        }
        Weights { rows, lanes }
    }

    /// From a raw file: "TFBLOCK1", u32 lanes, u32 D, then bf16 [lanes,
    /// D] (the trainer's export, mask + position summed) (upstream
    /// head_block.zig:22 load).
    ///
    /// The port's read is uncapped (upstream caps at 64 MiB); the length
    /// check below rejects the bad sizes either way.
    pub fn load(device: &Device, path: &str, d: usize) -> Result<Weights, BlockError> {
        let bytes = std::fs::read(path)?;
        if bytes.len() < 16 || !bytes.starts_with(b"TFBLOCK1") {
            return Err(BlockError::BadWeights);
        }
        let lanes = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let width = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        if width != d || lanes == 0 || bytes.len() != 16 + lanes * d * 2 {
            return Err(BlockError::BadWeights);
        }
        let mut rows = device.buffer_with_options(lanes * d * 2, options());
        rows.bytes_mut().copy_from_slice(&bytes[16..]);
        Ok(Weights { rows, lanes })
    }
}

/// The port's deterministic fill for `random` — xorshift64*, then a
/// Box-Muller normal (upstream feeds Zig's DefaultPrng's `floatNorm`;
/// the exact stream is not a fixture).
struct Rnd(u64);

impl Rnd {
    fn new(seed: u64) -> Rnd {
        Rnd(seed | 1)
    }

    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn float_norm(&mut self) -> f32 {
        // two uniforms on the open interval, a standard normal out
        let scale = (1u64 << 53) as f64;
        let u = ((self.next() >> 11) as f64 + 1.0) / scale;
        let v = ((self.next() >> 11) as f64 + 1.0) / scale;
        ((-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::{Rnd, Weights};

    /// The fill's stream is deterministic and its normals are finite
    /// (the contract tests' only needs).
    #[test]
    fn the_fill_is_deterministic_and_finite() {
        let mut a = Rnd::new(7);
        let mut b = Rnd::new(7);
        for _ in 0..64 {
            let (x, y) = (a.float_norm(), b.float_norm());
            assert_eq!(x.to_bits(), y.to_bits());
            assert!(x.is_finite());
        }
        let mut c = Rnd::new(8);
        assert_ne!(a.float_norm().to_bits(), c.float_norm().to_bits());
    }

    /// The loader takes the trainer's export and rejects the bad files
    /// (upstream head_block.zig:22 load).
    #[test]
    fn the_block_weights_load_and_reject() {
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            eprintln!("no gpu; the block-weights test skips");
            return;
        };
        let d = 8usize;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"TFBLOCK1");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&(d as u32).to_le_bytes());
        bytes.extend(std::iter::repeat_n(0u8, 3 * d * 2));
        let dir = std::env::temp_dir().join(format!("tf_head_block_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("block");
        std::fs::write(&path, &bytes).unwrap();

        let w = Weights::load(gpu.device(), path.to_str().unwrap(), d).expect("the block loads");
        assert_eq!(w.lanes, 3);

        // a bad magic, a width that misses D, a truncated payload
        bytes[0] = b'X';
        std::fs::write(&path, &bytes).unwrap();
        assert!(matches!(
            Weights::load(gpu.device(), path.to_str().unwrap(), d),
            Err(super::BlockError::BadWeights)
        ));
        bytes[0] = b'T';
        bytes[12] = 9; // width != d
        std::fs::write(&path, &bytes).unwrap();
        assert!(matches!(
            Weights::load(gpu.device(), path.to_str().unwrap(), d),
            Err(super::BlockError::BadWeights)
        ));
        bytes[12] = d as u8;
        bytes.truncate(bytes.len() - 2);
        std::fs::write(&path, &bytes).unwrap();
        assert!(matches!(
            Weights::load(gpu.device(), path.to_str().unwrap(), d),
            Err(super::BlockError::BadWeights)
        ));
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_dir(&dir);

        // the random fill fills `lanes` rows (a contract-test helper)
        let r = Weights::random(gpu.device(), d, 3, 7);
        assert_eq!(r.lanes, 3);
    }
}
