//! Shared Level Zero device selection and peer opening for the Xe2 runners.
//!
//! Port of `zig/src/xpu/device_id.zig` (163 lines), including all four
//! upstream tests. Hardware discovery (`detectDeviceId`'s loader walk and
//! `Gpu.openPeers`) needs the XPU FFI runtime; the environment override and
//! the fail-closed selection logic are ported.

use crate::ze;

/// The environment variable that bypasses discovery.
pub const ENV_NAME: &str = "XPU_DEVICE_ID";
/// The incumbent B70 PCI id.
pub const B70_DEVICE_ID: u32 = 0xe223;

/// Parses the `XPU_DEVICE_ID` text (decimal or `0x` hexadecimal).
pub fn parse_device_id(text: &str) -> Result<u32, ze::Error> {
    let t = text.trim();
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        u32::from_str_radix(hex, 16).map_err(|_| ze::Error::NoDevice)
    } else {
        t.parse::<u32>().map_err(|_| ze::Error::NoDevice)
    }
}

/// The environment override's answer, or `LoaderUnavailable` when the
/// platform has no Level Zero loader path here.
pub fn detect_device_id_with(env: Option<&str>) -> Result<u32, ze::Error> {
    if let Some(text) = env {
        return parse_device_id(text);
    }
    // A confined process asks the loader policy first, on any system; only
    // Linux has Level Zero's loader. The policy/service check is hardware
    // glue in this port.
    Err(ze::Error::LoaderUnavailable)
}

/// Discover the first Level Zero device's PCI ID; XPU_DEVICE_ID bypasses
/// discovery (for example 0xe211 B60).
///
/// Upstream: `device_id.zig:7  pub fn detectDeviceId`.
pub fn detect_device_id() -> Result<u32, ze::Error> {
    let value = std::env::var(ENV_NAME).ok();
    detect_device_id_with(value.as_deref())
}

/// Default B70 first; only NoDevice permits discovery.
fn open_peers_with<T>(
    out: &mut [T],
    detect: &mut impl FnMut() -> Result<u32, ze::Error>,
    open: &mut impl FnMut(u32, &mut [T]) -> Result<(), ze::Error>,
) -> Result<(), ze::Error> {
    match open(B70_DEVICE_ID, out) {
        Ok(()) => Ok(()),
        Err(err) if err != ze::Error::NoDevice => Err(err),
        Err(_) => {
            let id = detect()?;
            if id == B70_DEVICE_ID {
                return Err(ze::Error::NoDevice);
            }
            open(id, out)
        }
    }
}

/// Open the peer group for the selected device.
///
/// Upstream: `device_id.zig:38  pub fn openPeers`.
pub fn open_peers<T>(
    out: &mut [T],
    detect: &mut impl FnMut() -> Result<u32, ze::Error>,
    open: &mut impl FnMut(u32, &mut [T]) -> Result<(), ze::Error>,
) -> Result<(), ze::Error> {
    if let Ok(text) = std::env::var(ENV_NAME) {
        let id = parse_device_id(&text)?;
        return open(id, out);
    }
    open_peers_with(out, detect, open)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    #[derive(Default)]
    struct Fake {
        allow_b60: bool,
        detected: u32,
        detect_calls: usize,
        attempts: [u32; 2],
        opened: usize,
    }

    /// Mirrors device_id.zig:53: XPU device selection: B60 discovery follows
    /// only a missing B70 group.
    #[test]
    fn xpu_device_selection_b60_discovery_follows_only_a_missing_b70_group() {
        for (allow_b60, detected) in [(true, 0xe211), (false, 0xe211), (false, 0xe223)] {
            let fake = Rc::new(RefCell::new(Fake {
                allow_b60,
                detected,
                ..Default::default()
            }));
            let mut out = [(); 2];
            let f1 = Rc::clone(&fake);
            let mut detect = move || {
                let mut f = f1.borrow_mut();
                f.detect_calls += 1;
                Ok(f.detected)
            };
            let f2 = Rc::clone(&fake);
            let mut open = move |id: u32, out: &mut [()]| {
                let mut f = f2.borrow_mut();
                assert_eq!(out.len(), 2);
                let idx = f.opened;
                f.attempts[idx] = id;
                f.opened += 1;
                if id == 0xe223 || !f.allow_b60 {
                    return Err(ze::Error::NoDevice);
                }
                Ok(())
            };
            let got = open_peers_with(&mut out, &mut detect, &mut open);
            if allow_b60 {
                assert_eq!(got, Ok(()));
            } else {
                assert_eq!(got, Err(ze::Error::NoDevice));
            }
            let f = fake.borrow();
            assert_eq!(
                f.opened,
                if detected == 0xe211 { 2 } else { 1 }
            );
            assert_eq!(f.attempts[0], 0xe223);
            if detected == 0xe211 {
                assert_eq!(f.attempts[1], 0xe211);
            }
            assert_eq!(f.detect_calls, 1);
        }
    }

    /// Mirrors device_id.zig:95: XPU device selection: opener errors other than
    /// NoDevice propagate.
    #[test]
    fn xpu_device_selection_opener_errors_other_than_nodevice_propagate() {
        let fake = Rc::new(RefCell::new(Fake::default()));
        let mut out = [(); 1];
        let f1 = Rc::clone(&fake);
        let mut detect = move || {
            f1.borrow_mut().detect_calls += 1;
            Ok(0xe211)
        };
        let f2 = Rc::clone(&fake);
        let mut open = move |id: u32, out: &mut [()]| {
            let mut f = f2.borrow_mut();
            assert_eq!(id, 0xe223);
            assert_eq!(out.len(), 1);
            f.opened += 1;
            Err(ze::Error::ZeFailed)
        };
        assert_eq!(
            open_peers_with(&mut out, &mut detect, &mut open),
            Err(ze::Error::ZeFailed)
        );
        let f = fake.borrow();
        assert_eq!(f.opened, 1);
        assert_eq!(f.detect_calls, 0);
    }

    /// Mirrors device_id.zig:116: XPU device selection: mixed enumerations keep
    /// B70 for TP=1 and TP=2.
    #[test]
    fn xpu_device_selection_mixed_enumerations_keep_b70_for_tp_1_and_tp_2() {
        #[derive(Default)]
        struct OpenFake {
            detected: u32,
            detect_calls: usize,
            opened: u32,
            peers: usize,
        }
        for first_detected in [0xe211u32, 0xe223] {
            for tp in [1usize, 2] {
                let fake = Rc::new(RefCell::new(OpenFake {
                    detected: first_detected,
                    ..Default::default()
                }));
                let mut out = [(); 2];
                let f1 = Rc::clone(&fake);
                let mut detect = move || {
                    let mut f = f1.borrow_mut();
                    f.detect_calls += 1;
                    Ok(f.detected)
                };
                let f2 = Rc::clone(&fake);
                let mut open = move |id: u32, out: &mut [()]| {
                    let mut f = f2.borrow_mut();
                    f.opened = id;
                    f.peers = out.len();
                    Ok(())
                };
                assert_eq!(open_peers_with(&mut out[..tp], &mut detect, &mut open), Ok(()));
                let f = fake.borrow();
                assert_eq!(f.opened, 0xe223);
                assert_eq!(f.peers, tp);
                assert_eq!(f.detect_calls, 0);
            }
        }
    }

    /// Mirrors device_id.zig:146: XPU device selection: the environment
    /// override needs no device or driver. The environment reader is tested
    /// through the same parser without mutating the process environment.
    #[test]
    fn xpu_device_selection_the_environment_override_needs_no_device_or_driver() {
        for (raw, id) in [("0xe211", 0xe211u32), ("0xe223", 0xe223)] {
            assert_eq!(detect_device_id_with(Some(raw)), Ok(id));
        }
    }
}
