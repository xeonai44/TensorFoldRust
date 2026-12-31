//! Startup receipts share the same short communicator identity and never
//! change a transfer.
//!
//! Port of `zig/src/cuda/startup_log.zig` (89 lines, host half). Labelled
//! adaptations: the raw NCCL/CUDA function-pointer tables and the `std.Io`
//! clock become the safe [`Library`], [`DeviceApi`] traits and a clock
//! closure; the dynamic-library `init` entry is left to the device runtime.
//! Every log string, ordering and failure rule matches upstream.

use crate::nccl;
use crate::p2p_cuda as cudap;
use crate::p2p_nvml::Text;
use std::ffi::c_int;
use tensorfold_core::sha2::{Digest, Sha256};

/// Upstream: `startup_log.zig:5  pub const Sink` (a caller-supplied line sink).
pub type Sink<'a> = &'a mut dyn FnMut(&str);

/// Upstream: `startup_log.zig:7  pub fn log`.
pub fn log(line: &str) {
    eprintln!("{line}");
}

/// SHA256's first four bytes as lowercase hex.
///
/// Upstream: `startup_log.zig:11  pub fn idHash`.
#[must_use]
pub fn id_hash(id: &[u8; 128]) -> [u8; 8] {
    let digest = Sha256::digest(id);
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = [0u8; 8];
    for i in 0..4 {
        out[2 * i] = HEX[(digest[i] >> 4) as usize];
        out[2 * i + 1] = HEX[(digest[i] & 15) as usize];
    }
    out
}

/// Upstream: `startup_log.zig:17  pub fn connected`.
pub fn connected(sink: Sink<'_>, rank: usize, peers: usize, port: u16, tries: usize) {
    let text = if rank == 0 {
        format!("rank 0: liveness lines from {peers} ranks on port {port}")
    } else {
        format!("rank {rank}: liveness line to rank 0 connected after {tries} tries")
    };
    sink(&text);
}

/// Upstream: `startup_log.zig:26  pub fn handoff`.
pub fn handoff(sink: Sink<'_>, rank: usize, id: &[u8; 128], sent: bool) {
    let hash = id_hash(id);
    let hash = std::str::from_utf8(&hash).unwrap_or("?");
    let state = if sent { "sent" } else { "taken" };
    sink(&format!("rank {rank}: NCCL id {hash} {state}"));
}

/// The CUDA driver queries the device receipt uses, as safe methods.
///
/// Upstream: `p2p_cuda.zig:15  pub const Api` (raw pointers become this trait).
pub trait DeviceApi {
    fn cu_ctx_get_device(&self, out: &mut c_int) -> c_int;
    fn cu_device_get_count(&self, out: &mut c_int) -> c_int;
    fn cu_device_get(&self, out: &mut c_int, ordinal: c_int) -> c_int;
    fn cu_device_get_pci_bus_id(&self, out: &mut [u8], handle: c_int) -> c_int;
}

/// Only the current device's ordinal and bus: no capability query, peer
/// enable or transfer.
///
/// Upstream: `startup_log.zig:48  pub fn deviceWith`.
#[must_use]
pub fn device_with(api: &dyn DeviceApi) -> Option<cudap::Dev> {
    let mut current: c_int = -1;
    if api.cu_ctx_get_device(&mut current) != 0 {
        return None;
    }
    let mut count: c_int = 0;
    if api.cu_device_get_count(&mut count) != 0 {
        return None;
    }
    for i in 0..count.max(0) {
        let mut handle: c_int = -1;
        if api.cu_device_get(&mut handle, i) != 0 || handle != current {
            continue;
        }
        let mut device = cudap::Dev {
            ordinal: i as u32,
            handle,
            ..Default::default()
        };
        let mut bus = [0u8; 32];
        if api.cu_device_get_pci_bus_id(&mut bus, handle) == 0 {
            device.bus = Text::<32>::of_c(&bus);
        }
        return Some(device);
    }
    None
}

/// The NCCL entry points the startup receipt calls, as safe methods.
///
/// Upstream: `nccl.zig:18  pub const Api` (function pointers become this trait).
pub trait Library {
    fn nccl_get_version(&self) -> Result<c_int, nccl::Error>;
    fn nccl_comm_init_rank(
        &self,
        world: c_int,
        id: nccl::UniqueId,
        rank: c_int,
    ) -> Result<nccl::Comm, nccl::Error>;
}

/// Upstream: `startup_log.zig:64  pub fn initWith`.
///
/// # Errors
/// The communicator refusal from `ncclCommInitRank`; diagnostics never refuse.
pub fn init_with(
    lib: &dyn Library,
    id: nccl::UniqueId,
    rank: usize,
    world: usize,
    device: Option<&cudap::Dev>,
    clock: &mut dyn FnMut() -> u64,
    sink: Sink<'_>,
) -> Result<nccl::Comm, nccl::Error> {
    if world > 1 {
        let v = match lib.nccl_get_version() {
            Ok(version) => format!(
                "{}.{}.{}",
                version.div_euclid(10000),
                version.div_euclid(100).rem_euclid(100),
                version.rem_euclid(100)
            ),
            Err(_) => "?".to_string(),
        };
        let ordinal = device.map_or_else(|| "?".to_string(), |d| d.ordinal.to_string());
        let bus = device.map_or("?", |d| {
            if d.bus.slice().is_empty() {
                "?"
            } else {
                std::str::from_utf8(d.bus.slice()).unwrap_or("?")
            }
        });
        let hash = id_hash(&id.internal);
        let hash = std::str::from_utf8(&hash).unwrap_or("?");
        sink(&format!(
            "rank {rank} startup: entering NCCL init ({world} ranks, id {hash}, NCCL {v}, CUDA device {ordinal} {bus})"
        ));
    }
    let since = clock();
    let comm = lib.nccl_comm_init_rank(world as c_int, id, rank as c_int)?;
    if world > 1 {
        let elapsed = clock().saturating_sub(since);
        sink(&format!(
            "rank {rank} startup: NCCL init done in {elapsed} ms"
        ));
    }
    Ok(comm)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};
    use std::rc::Rc;

    /// Mirrors `startup_log_test.zig:6`'s `Fake` with interior mutability.
    struct Fake {
        buf: RefCell<String>,
        ms: Cell<u64>,
        fail: Cell<bool>,
        no_version: Cell<bool>,
        calls: Cell<usize>,
    }

    impl Fake {
        fn new() -> Rc<Fake> {
            Rc::new(Fake {
                buf: RefCell::new(String::new()),
                ms: Cell::new(900),
                fail: Cell::new(false),
                no_version: Cell::new(false),
                calls: Cell::new(0),
            })
        }

        fn reset(&self) {
            self.buf.borrow_mut().clear();
            self.ms.set(900);
            self.fail.set(false);
            self.no_version.set(false);
            self.calls.set(0);
        }

        fn now(&self) -> u64 {
            self.ms.get()
        }

        fn text(&self) -> String {
            self.buf.borrow().clone()
        }
    }

    impl Library for Fake {
        fn nccl_get_version(&self) -> Result<c_int, nccl::Error> {
            if self.no_version.get() {
                Err(nccl::Error::NcclFailed)
            } else {
                Ok(23007)
            }
        }

        fn nccl_comm_init_rank(
            &self,
            world: c_int,
            id: nccl::UniqueId,
            rank: c_int,
        ) -> Result<nccl::Comm, nccl::Error> {
            assert_eq!(world, 2);
            assert_eq!(rank, 1);
            assert_eq!(id.internal, [0u8; 128]);
            self.buf.borrow_mut().push_str("fake ncclCommInitRank\n");
            self.ms.set(self.ms.get() + 47);
            self.calls.set(self.calls.get() + 1);
            if self.fail.get() {
                Err(nccl::Error::NcclFailed)
            } else {
                Ok(0x1000 as nccl::Comm)
            }
        }
    }

    fn sink(fake: &Rc<Fake>, line: &str) {
        fake.buf.borrow_mut().push_str(line);
        fake.buf.borrow_mut().push('\n');
    }

    /// Mirrors `startup_log_test.zig:54`: liveness, sent and taken id hashes,
    /// init entry, call and elapsed completion print in order.
    #[test]
    fn liveness_sent_and_taken_id_hashes_init_entry_call_and_elapsed_completion_print_in_order() {
        let fake = Fake::new();
        fake.reset();
        let id = nccl::UniqueId {
            internal: [0u8; 128],
        };
        assert_eq!(&id_hash(&id.internal), b"38723a2e");
        {
            let mut out = |line: &str| sink(&fake, line);
            connected(&mut out, 0, 1, 23457, 0);
            connected(&mut out, 1, 1, 0, 3);
            handoff(&mut out, 0, &id.internal, true);
            handoff(&mut out, 1, &id.internal, false);
        }
        let mut dev = cudap::Dev {
            ordinal: 0,
            ..Default::default()
        };
        dev.bus = Text::<32>::of_c(b"0000:01:00.0");
        let mut out = |line: &str| sink(&fake, line);
        let mut clock = || fake.now();
        let comm =
            init_with(&*fake, id, 1, 2, Some(&dev), &mut clock, &mut out).expect("communicator");
        assert_eq!(comm as usize, 0x1000);
        assert_eq!(fake.calls.get(), 1);
        assert_eq!(
            fake.text(),
            concat!(
                "rank 0: liveness lines from 1 ranks on port 23457\n",
                "rank 1: liveness line to rank 0 connected after 3 tries\n",
                "rank 0: NCCL id 38723a2e sent\n",
                "rank 1: NCCL id 38723a2e taken\n",
                "rank 1 startup: entering NCCL init (2 ranks, id 38723a2e, NCCL 2.30.7, CUDA device 0 0000:01:00.0)\n",
                "fake ncclCommInitRank\n",
                "rank 1 startup: NCCL init done in 47 ms\n",
            )
        );
        let unchanged = nccl::UniqueId {
            internal: [0u8; 128],
        };
        let mut changed = [0u8; 128];
        changed[127] = 1;
        assert_ne!(id_hash(&unchanged.internal), id_hash(&changed));
    }

    /// Mirrors `startup_log_test.zig:85`: missing diagnostic facts never refuse
    /// init, a failed init never claims done.
    #[test]
    fn missing_diagnostic_facts_never_refuse_init_and_a_failed_init_never_claims_done() {
        for fail in [false, true] {
            let fake = Fake::new();
            fake.reset();
            fake.fail.set(fail);
            fake.no_version.set(true);
            let id = nccl::UniqueId {
                internal: [0u8; 128],
            };
            let mut out = |line: &str| sink(&fake, line);
            let mut clock = || fake.now();
            let result = init_with(&*fake, id, 1, 2, None, &mut clock, &mut out);
            assert_eq!(result.is_err(), fail);
            assert_eq!(fake.calls.get(), 1);
            assert!(fake.text().contains("NCCL ?, CUDA device ? ?"));
            assert_eq!(
                fake.text().contains("done in 47 ms"),
                !fail,
                "failed init must not claim completion"
            );
        }
    }

    const TEST_CURRENT: c_int = 9;

    struct DeviceFake {
        missing: bool,
        unknown_bus: bool,
    }

    impl DeviceApi for DeviceFake {
        fn cu_ctx_get_device(&self, out: &mut c_int) -> c_int {
            *out = TEST_CURRENT;
            i32::from(self.missing)
        }

        fn cu_device_get_count(&self, out: &mut c_int) -> c_int {
            *out = 2;
            0
        }

        fn cu_device_get(&self, out: &mut c_int, ordinal: c_int) -> c_int {
            *out = if ordinal == 0 { 7 } else { 9 };
            0
        }

        fn cu_device_get_pci_bus_id(&self, out: &mut [u8], handle: c_int) -> c_int {
            assert_eq!(handle, 9);
            let text = b"0000:02:00.0";
            out[..text.len()].copy_from_slice(text);
            out[text.len()] = 0;
            i32::from(self.unknown_bus)
        }
    }

    /// Mirrors `startup_log_test.zig:120`: current handle maps to its visible
    /// ordinal and bus, query failures stay unknown.
    #[test]
    fn current_handle_maps_to_its_visible_ordinal_and_bus_and_query_failures_stay_unknown() {
        let api = DeviceFake {
            missing: false,
            unknown_bus: false,
        };
        let d = device_with(&api).expect("current device");
        assert_eq!(d.ordinal, 1);
        assert_eq!(d.handle, TEST_CURRENT);
        assert_eq!(d.bus.slice(), b"0000:02:00.0");
        let unknown = DeviceFake {
            missing: false,
            unknown_bus: true,
        };
        assert!(
            device_with(&unknown)
                .expect("device")
                .bus
                .slice()
                .is_empty()
        );
        let missing = DeviceFake {
            missing: true,
            unknown_bus: false,
        };
        assert!(device_with(&missing).is_none());
    }
}
