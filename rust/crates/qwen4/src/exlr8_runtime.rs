//! One bounded GPU schedule for both backends; no expert bytes or picks return
//! to the host during inference.
//!
//! Port of `families/qwen4/exlr8_runtime.zig` (104 lines), the shape and
//! scratch table. The backend buffers and the schedule are the device half.

use crate::arena::Backend;
use crate::exlr8_pack::{HIDDEN as H, INTERMEDIATE as I, TOP as T, WINDOW as W};

/// The slots a window's picks fill.
pub const N: usize = W * T;

/// The scratch buffers' byte sizes, in the runtime's order
/// (exlr8_runtime.zig:12).
pub const SIZES: [usize; 10] = [
    W * H * 4,
    N * I * 4,
    N * I * 4,
    N * H * 4,
    N * 8 * std::mem::size_of::<tensorfold_core::exlr8_job::Job>(),
    N * 16 * std::mem::size_of::<tensorfold_core::exlr8_job::Job>(),
    N * 8,
    N * 4,
    N * 4,
    N * 4,
];

/// The runtime's one extra backend operation beside [`Backend`]: uploading
/// ready bytes (upstream `B.upload`).
pub trait Upload: Backend {
    /// A buffer holding `bytes`.
    fn upload(&mut self, bytes: &[u8]) -> Self::Buffer;
}

/// The scratch buffers opened (the ninth the all-ones vector), their total
/// bytes (exlr8_runtime.zig:96 openScratch).
///
/// # Panics
/// When the constant table's sum passes a `usize` (it cannot: it is under two
/// megabytes).
pub fn open_scratch<B: Backend + Upload>(
    b: &mut B,
    buffers: &mut [Option<B::Buffer>; SIZES.len()],
    made: &mut usize,
) -> usize {
    let ones = [1f32; N];
    let raw: Vec<u8> = ones.iter().flat_map(|v| v.to_ne_bytes()).collect();
    let mut bytes: usize = 0;
    for (j, n) in SIZES.iter().enumerate() {
        buffers[j] = Some(if j == 9 {
            b.upload(&raw)
        } else {
            b.allocate(*n)
        });
        *made += 1;
        bytes = bytes
            .checked_add(*n)
            .expect("the scratch table fits a usize");
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The model's shape is the pack's, and the scratch table is its ten
    /// buffers (exlr8_runtime.zig:5-12).
    #[test]
    fn the_scratch_table_follows_the_shape() {
        assert_eq!((H, I, T, W, N), (2048, 512, 8, 16, 128));
        assert_eq!(
            SIZES,
            [
                16 * 2048 * 4,
                128 * 512 * 4,
                128 * 512 * 4,
                128 * 2048 * 4,
                128 * 8 * 48,
                128 * 16 * 48,
                128 * 8,
                128 * 4,
                128 * 4,
                128 * 4
            ]
        );
        // the job records are the ported ABI size
        assert_eq!(std::mem::size_of::<tensorfold_core::exlr8_job::Job>(), 48);
    }

    /// A backend over counted byte vectors: the upload records its bytes.
    struct Fake {
        made: usize,
        uploaded: Vec<Vec<u8>>,
    }

    impl Backend for Fake {
        type Buffer = Vec<u8>;
        type Error = std::io::Error;
        fn allocation_bytes(n: usize) -> u64 {
            n as u64
        }
        fn allocate(&mut self, bytes: usize) -> Self::Buffer {
            self.made += 1;
            vec![0; bytes]
        }
        fn drain(&mut self) -> Result<(), Self::Error> {
            Ok(())
        }
        fn release(&mut self, buffer: Self::Buffer) {
            drop(buffer);
        }
    }

    impl Upload for Fake {
        fn upload(&mut self, bytes: &[u8]) -> Self::Buffer {
            self.uploaded.push(bytes.to_vec());
            self.made += 1;
            bytes.to_vec()
        }
    }

    /// Every scratch buffer is made once, the all-ones vector is uploaded as
    /// the ninth, and the total is the table's sum
    /// (exlr8_runtime.zig:96).
    #[test]
    fn the_scratch_buffers_open_once_each() {
        let mut b = Fake {
            made: 0,
            uploaded: Vec::new(),
        };
        let mut buffers: [Option<Vec<u8>>; SIZES.len()] = std::array::from_fn(|_| None);
        let mut made = 0;
        let bytes = open_scratch(&mut b, &mut buffers, &mut made);
        assert_eq!(bytes, SIZES.iter().sum::<usize>());
        assert_eq!(made, SIZES.len());
        assert_eq!(b.made, SIZES.len());
        // only the ninth is uploaded, the all-ones vector in native bytes
        assert_eq!(b.uploaded.len(), 1);
        assert_eq!(b.uploaded[0].len(), N * 4);
        assert_eq!(
            b.uploaded[0],
            [1f32; N]
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect::<Vec<u8>>()
        );
        // every buffer is the table's size, the ninth the ones'
        for (j, buffer) in buffers.iter().enumerate() {
            assert_eq!(buffer.as_ref().unwrap().len(), SIZES[j]);
        }
    }
}
