//! One Level Zero device and its context on the XPU backend's loader table;
//! the Arc card preferred.
//!
//! Port of `zig/src/xpu/context.zig` (128 lines). The `Driver` loader and
//! `Context` device creation are hardware/FFI walks left unported; the error
//! names, device entry and selection rule are ported with the upstream test.

use crate::ze;

/// The context's errors: Level Zero's plus the runtime's own.
///
/// Upstream: `context.zig:6  pub const Error = ze.Error || error{...}`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    LoaderUnavailable,
    MissingSymbol,
    ZeFailed,
    NoDevice,
    OutOfMemory,
    OutOfDeviceMemory,
    BuildFailed,
    Invalid,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for Error {}

impl From<ze::Error> for Error {
    fn from(e: ze::Error) -> Self {
        match e {
            ze::Error::LoaderUnavailable => Error::LoaderUnavailable,
            ze::Error::MissingSymbol => Error::MissingSymbol,
            ze::Error::ZeFailed => Error::ZeFailed,
            ze::Error::NoDevice => Error::NoDevice,
            ze::Error::OutOfMemory => Error::OutOfMemory,
        }
    }
}

/// `ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY`.
///
/// Upstream: `context.zig:9  const out_of_device_memory`.
pub const OUT_OF_DEVICE_MEMORY: u32 = 0x7000_0002;

/// The most devices `enumerate` returns.
///
/// Upstream: `context.zig:45  pub const max_devices`.
pub const MAX_DEVICES: usize = 16;

/// One enumerated device and its properties.
///
/// Upstream: `context.zig:49  pub const Entry`.
#[derive(Clone, Copy)]
pub struct Entry {
    pub driver: ze::H,
    pub device: ze::H,
    pub props: ze::DeviceProperties,
}

/// The device name from the NUL-terminated properties buffer.
///
/// Upstream: `context.zig:51  pub fn entryName`.
pub fn entry_name(e: &Entry) -> &[u8] {
    let end = e
        .props
        .name
        .iter()
        .position(|&b| b == 0)
        .unwrap_or(e.props.name.len());
    &e.props.name[..end]
}

/// The index `--device` names, else the first name containing "Arc", else
/// the first device.
///
/// Upstream: `context.zig:82  pub fn select`.
pub fn select(names: &[&str], ordinal: Option<u32>) -> Result<usize, Error> {
    if names.is_empty() {
        return Err(Error::NoDevice);
    }
    if let Some(o) = ordinal {
        let i = o as usize;
        return if i < names.len() {
            Ok(i)
        } else {
            Err(Error::NoDevice)
        };
    }
    for (i, n) in names.iter().enumerate() {
        if n.contains("Arc") {
            return Ok(i);
        }
    }
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors context.zig:120: the Arc card is preferred, an ordinal wins, an
    /// unknown one is refused.
    #[test]
    fn the_arc_card_is_preferred_an_ordinal_wins_and_an_unknown_one_is_refused() {
        let names = [
            "Intel(R) Graphics [0x7d67]",
            "Intel(R) Arc(TM) Pro B70",
            "Intel(R) Arc(TM) A380",
        ];
        assert_eq!(select(&names, None), Ok(1));
        assert_eq!(select(&names, Some(0)), Ok(0));
        assert_eq!(select(&names, Some(2)), Ok(2));
        assert_eq!(select(&names, Some(3)), Err(Error::NoDevice));
        assert_eq!(select(&names[..1], None), Ok(0));
        assert_eq!(select(&[], None), Err(Error::NoDevice));
    }
}
