//! Ownership transfers to the run only after its held-buffer registration
//! succeeds.
//!
//! Port of `zig/src/families/flashnext/fsr_buffer.zig` (7 lines).

/// A buffer with a deinit the run may adopt.
pub trait HeldBuffer: Copy {
    fn deinit(self);
}

/// The run that allocates and keeps buffers.
pub trait BufferRun {
    type Buffer: HeldBuffer;
    type Error;
    fn allocate(&mut self, n: usize) -> Result<Self::Buffer, Self::Error>;
    fn keep(&mut self, b: Self::Buffer) -> Result<(), Self::Error>;
}

/// Allocate `n` bytes, registering the buffer with the run; a failed
/// registration de-inits it (upstream fsr_buffer.zig:3 allocate).
pub fn allocate<R: BufferRun>(r: &mut R, n: usize) -> Result<R::Buffer, R::Error> {
    let b = r.allocate(n)?;
    if let Err(e) = r.keep(b) {
        b.deinit();
        return Err(e);
    }
    Ok(b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Copy)]
    struct B(#[allow(dead_code)] usize);
    impl HeldBuffer for B {
        fn deinit(self) {}
    }
    struct R {
        keep_fails: bool,
    }
    impl BufferRun for R {
        type Buffer = B;
        type Error = &'static str;
        fn allocate(&mut self, n: usize) -> Result<B, &'static str> {
            Ok(B(n))
        }
        fn keep(&mut self, _b: B) -> Result<(), &'static str> {
            if self.keep_fails {
                Err("kept")
            } else {
                Ok(())
            }
        }
    }

    #[test]
    fn the_buffer_registers_or_fails() {
        assert!(allocate(&mut R { keep_fails: false }, 8).is_ok());
        assert_eq!(allocate(&mut R { keep_fails: true }, 8).err(), Some("kept"));
    }
}
