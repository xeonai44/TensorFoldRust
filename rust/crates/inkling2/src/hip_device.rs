//! Host-device seam for Inkling 2's HIP launch modules.
//!
//! The production backend implements [`Device`] over the HIP runtime; the
//! tests' recording mock implements it without a device. Opaque pointers are
//! kept as `u64` address values, never dereferenced.

/// A device address, kept as an integer (never dereferenced).
pub type Ptr = u64;

/// A stream handle, kept as an integer.
pub type Stream = u64;

/// Why a device call failed (the HIP runtime's error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    HipFailed,
    Invalid,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::HipFailed => "HipFailed",
            Error::Invalid => "Invalid",
        })
    }
}

impl std::error::Error for Error {}

/// One kernel argument, in the kernel's order. Struct arguments are carried
/// as their little-endian field bytes.
#[derive(Clone, Debug, PartialEq)]
pub enum Arg {
    Ptr(u64),
    U64(u64),
    I32(i32),
    F32(f32),
    Bytes(Vec<u8>),
}

impl Arg {
    /// The argument as a 64-bit little-endian word, zero-extended past its
    /// width, as the upstream mock's `int` reads its parameter buffer.
    pub fn word(&self) -> u64 {
        match self {
            Arg::Ptr(v) | Arg::U64(v) => *v,
            Arg::I32(v) => u64::from(*v as u32),
            Arg::F32(v) => u64::from(v.to_bits()),
            Arg::Bytes(b) => {
                let mut buf = [0u8; 8];
                let n = b.len().min(8);
                buf[..n].copy_from_slice(&b[..n]);
                u64::from_le_bytes(buf)
            }
        }
    }

    pub fn i32(&self) -> i32 {
        match self {
            Arg::I32(v) => *v,
            _ => self.word() as u32 as i32,
        }
    }

    pub fn f32(&self) -> f32 {
        match self {
            Arg::F32(v) => *v,
            _ => f32::from_bits(self.word() as u32),
        }
    }

    pub fn ptr(&self) -> u64 {
        self.word()
    }

    pub fn bytes(&self) -> &[u8] {
        match self {
            Arg::Bytes(b) => b,
            _ => &[],
        }
    }
}

/// Dev: Module, Function, Stream; load, unload, function, launch.
pub trait Device: Sized {
    type Context;
    type Module;
    type Function: Copy;
    type Stream: Copy;

    fn load(ctx: &Self::Context, image: &[u8]) -> Result<Self::Module, Error>;
    fn unload(module: &Self::Module);
    fn function(module: &Self::Module, name: &str) -> Result<Self::Function, Error>;
    fn launch(
        function: &Self::Function,
        stream: Self::Stream,
        grid: [u32; 3],
        block: [u32; 3],
        args: &[Arg],
    ) -> Result<(), Error>;
}

/// The module's launch has exited `Module::load` with a non-empty image.
pub fn require_image(image: &[u8]) -> Result<(), Error> {
    if image.is_empty() {
        Err(Error::Invalid)
    } else {
        Ok(())
    }
}

/// Little-endian byte encoders for the extern structs passed by value.
pub fn put_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

pub fn put_i64(out: &mut Vec<u8>, v: i64) {
    out.extend_from_slice(&v.to_le_bytes());
}

pub fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

pub fn put_i32(out: &mut Vec<u8>, v: i32) {
    out.extend_from_slice(&v.to_le_bytes());
}

pub fn put_f32(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&v.to_bits().to_le_bytes());
}

/// Reads a u64 at `at` of `b`.
pub fn get_u64(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().expect("8 bytes"))
}

/// Reads an i64 at `at` of `b`.
pub fn get_i64(b: &[u8], at: usize) -> i64 {
    i64::from_le_bytes(b[at..at + 8].try_into().expect("8 bytes"))
}

/// Reads a u32 at `at` of `b`.
pub fn get_u32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().expect("4 bytes"))
}

/// Reads an i32 at `at` of `b`.
pub fn get_i32(b: &[u8], at: usize) -> i32 {
    i32::from_le_bytes(b[at..at + 4].try_into().expect("4 bytes"))
}

/// Reads an f32 at `at` of `b`.
pub fn get_f32(b: &[u8], at: usize) -> f32 {
    f32::from_bits(get_u32(b, at))
}

/// The recording device shared by the host tests of the HIP modules.
#[cfg(test)]
pub mod test_support {
    use super::*;
    use std::cell::RefCell;

    #[derive(Clone, Debug, PartialEq)]
    pub struct Launch {
        pub function: u64,
        pub stream: u64,
        pub grid: [u32; 3],
        pub block: [u32; 3],
        pub args: Vec<Arg>,
    }

    struct State {
        next_function: u64,
        loaded_names: Vec<String>,
        launches: Vec<Launch>,
    }

    thread_local! {
        static STATE: RefCell<State> = const {
            RefCell::new(State {
                next_function: 1,
                loaded_names: Vec::new(),
                launches: Vec::new(),
            })
        };
    }

    /// The zero-sized context the mock modules load into.
    pub struct Mock;

    impl Device for Mock {
        type Context = ();
        type Module = u64;
        type Function = u64;
        type Stream = u64;

        fn load(_ctx: &(), _image: &[u8]) -> Result<u64, Error> {
            Ok(1)
        }

        fn unload(_module: &u64) {}

        fn function(_module: &u64, name: &str) -> Result<u64, Error> {
            STATE.with(|s| {
                let mut s = s.borrow_mut();
                let id = s.next_function;
                s.next_function += 1;
                s.loaded_names.push(name.to_string());
                Ok(id)
            })
        }

        fn launch(
            function: &u64,
            stream: u64,
            grid: [u32; 3],
            block: [u32; 3],
            args: &[Arg],
        ) -> Result<(), Error> {
            STATE.with(|s| {
                s.borrow_mut().launches.push(Launch {
                    function: *function,
                    stream,
                    grid,
                    block,
                    args: args.to_vec(),
                });
            });
            Ok(())
        }
    }

    /// Clears the recorded launches, loaded names, and function counter.
    pub fn reset() {
        STATE.with(|s| {
            let mut s = s.borrow_mut();
            s.next_function = 1;
            s.loaded_names.clear();
            s.launches.clear();
        });
    }

    pub fn launches() -> Vec<Launch> {
        STATE.with(|s| s.borrow().launches.clone())
    }

    pub fn count() -> usize {
        STATE.with(|s| s.borrow().launches.len())
    }

    pub fn loaded_names() -> Vec<String> {
        STATE.with(|s| s.borrow().loaded_names.clone())
    }
}
