//! C argument values for `hipModuleLaunchKernel`; pointers are rebuilt after
//! the pack moves.
//!
//! Port of `zig/src/hip/args.zig` (69 lines).

use std::ffi::c_void;

/// The argument pack's refusal (upstream's `error.Invalid`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Invalid;

impl std::fmt::Display for Invalid {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Invalid")
    }
}

impl std::error::Error for Invalid {}

/// The 16-aligned byte storage.
#[repr(align(16))]
#[derive(Clone, Copy)]
struct Aligned([u8; Args::MAX_BYTES]);

/// C argument values, packed with their alignment and pointed at after a move.
///
/// Upstream: `args.zig:4  pub const Args`.
#[derive(Clone, Copy)]
pub struct Args {
    storage: Aligned,
    offsets: [u16; Args::MAX_ARGS],
    ptrs: [Option<*mut c_void>; Args::MAX_ARGS],
    used: usize,
    count: usize,
}

impl Default for Args {
    fn default() -> Self {
        Args {
            storage: Aligned([0; Args::MAX_BYTES]),
            offsets: [0; Args::MAX_ARGS],
            ptrs: [None; Args::MAX_ARGS],
            used: 0,
            count: 0,
        }
    }
}

impl Args {
    pub const MAX_ARGS: usize = 48;
    pub const MAX_BYTES: usize = 2048;

    /// Packs one value; values must match the kernel's C parameter types, and
    /// capacity failures leave the pack unchanged.
    ///
    /// Upstream: `args.zig:14  pub fn add`.
    ///
    /// # Errors
    /// [`Invalid`] past the argument count or the byte storage.
    pub fn add<T: Copy>(&mut self, value: T) -> Result<(), Invalid> {
        const {
            assert!(
                std::mem::size_of::<T>() != 0,
                "HIP arguments require nonzero size"
            )
        };
        const {
            assert!(
                std::mem::align_of::<T>() <= 16,
                "HIP arguments require alignment at most 16"
            )
        };
        let size = std::mem::size_of::<T>();
        let at = self.used.next_multiple_of(std::mem::align_of::<T>());
        if self.count == Self::MAX_ARGS || at > Self::MAX_BYTES || size > Self::MAX_BYTES - at {
            return Err(Invalid);
        }
        // SAFETY: value is a live local of `size` bytes, and the destination has
        // room from `at` (checked above) inside the storage.
        unsafe {
            std::ptr::copy_nonoverlapping(
                (&value as *const T).cast::<u8>(),
                self.storage.0.as_mut_ptr().add(at),
                size,
            );
        }
        self.offsets[self.count] = at as u16;
        self.count += 1;
        self.used = at + size;
        Ok(())
    }

    /// The packed values' pointers, rebuilt for this location.
    ///
    /// Upstream: `args.zig:29  pub fn pointers`.
    pub fn pointers(&mut self) -> Option<&[Option<*mut c_void>]> {
        if self.count == 0 {
            return None;
        }
        let base = self.storage.0.as_mut_ptr();
        for i in 0..self.count {
            self.ptrs[i] = Some(base.wrapping_add(self.offsets[i] as usize).cast());
        }
        Some(&self.ptrs[..self.count])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Pair {
        n: i32,
        scale: f32,
    }

    /// Mirrors args.zig:36: mixed C values preserve alignment and moved packs
    /// rebuild pointers.
    #[test]
    fn mixed_values_preserve_alignment_and_moved_packs_rebuild_pointers() {
        let mut original = Args::default();
        assert!(original.pointers().is_none());
        original.add(7u8).expect("a byte");
        original.add(0x1122_3344_5566_7788u64).expect("a word");
        original.add(-3i32).expect("an int");
        original.add(Pair { n: 9, scale: 2.5 }).expect("a pair");
        let _ = original.pointers();
        let mut moved = original;
        let offsets = moved.offsets[..moved.count].to_vec();
        let base = moved.storage.0.as_ptr();
        let p = moved.pointers().expect("pointers");
        assert_eq!(offsets, [0, 8, 16, 20]);
        assert_eq!(p[1].expect("p1"), base.wrapping_add(8) as *mut c_void);
        // SAFETY: the pointers name initialized values of the types written.
        unsafe {
            assert_eq!(
                (p[1].expect("p1") as *const u64).read_unaligned(),
                0x1122_3344_5566_7788
            );
            assert_eq!((p[2].expect("p2") as *const i32).read_unaligned(), -3);
            assert_eq!(
                (p[3].expect("p3") as *const Pair).read_unaligned().scale,
                2.5
            );
        }
    }

    /// Mirrors args.zig:54: argument count overflow is checked without
    /// mutation.
    #[test]
    fn argument_count_overflow_is_checked() {
        let mut a = Args::default();
        for _ in 0..Args::MAX_ARGS {
            a.add(1u8).expect("a byte");
        }
        assert_eq!(a.add(2u64), Err(Invalid));
        assert_eq!(a.count, Args::MAX_ARGS);
        assert_eq!(a.used, Args::MAX_ARGS);
    }

    /// Mirrors args.zig:62: storage overflow is checked without mutation.
    #[test]
    fn storage_overflow_is_checked() {
        let mut a = Args::default();
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Block {
            bytes: [u8; Args::MAX_BYTES],
        }
        a.add(Block {
            bytes: [0; Args::MAX_BYTES],
        })
        .expect("a block");
        assert_eq!(a.add(1u64), Err(Invalid));
        assert_eq!(a.count, 1);
        assert_eq!(a.used, Args::MAX_BYTES);
    }
}
