//! Host metadata and planning halves of the prefill contract fixture
//! (`tf-dsv41-prefill-contract`): registration shape admission, planted-fault
//! selection, relative-P choice and the guarded host buffer map.
//!
//! Port of the device-free pieces of
//! `zig/src/families/deepseek_v41/prefill_contract.zig`:
//! - `Reg` shape admission (`:165`-`:169` `Op.prepare` first checks);
//! - `pRel` (`:321`-`:323`);
//! - planted copy faults (`:236`-`:242`);
//! - `Memory.add`/`data`/`fetch`/`put`/`intact` (`:88`-`:110`, `:290`-`:294`,
//!   `:313`-`:319`) as an owned host buffer map without CUDA device buffers;
//! - the bound-role extent loop with output poisoning (`:225`-`:234`).
//!
//! Excluded (CUDA/driver/AOT/emitter gaps): `Memory.tensorAddr`/`address`,
//! device allocation/upload/download/launch (`:111`-`:125`, `:285`),
//! `Op.prepare`'s emitter call selection (`:178`-`:221`, needs `block.Emitter`
//! / `block_prefill` / `prefill_heads` call emission), `run` (`:296`-`:301`),
//! `check`/`reference` over device outputs (`:325`-`:346`), `main` and the
//! `Hooks` vtable (`:355`-`:430`).

use crate::block_calls::{Arg, Call, Role, Tensor};
use crate::prefill_contract::{Ctl, Reg};
use crate::prefill_contract_ref as rf;
pub use tensorfold_core::contract::Shape;

/// Guard bytes on each side of a host buffer (`prefill_contract.zig:95`-
/// `:96`: 16 bytes of 0xA5 before and after the payload).
pub const GUARD_BYTES: usize = 16;
/// The guard/poison fill byte (`0xA5`).
pub const GUARD_BYTE: u8 = 0xA5;

/// The refusal names used by the host memory and buffer plan
/// (upstream's inferred error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// No host buffer under that role (`fetch`'s `error.Unbound`; `data`'s
    /// `.?` became a safe refusal).
    Unbound,
    /// A `put` payload is longer than the buffer's interior
    /// (`error.InputPastItsBuffer`).
    InputPastItsBuffer,
    /// An existing role's buffer is smaller than the extent a later call binds
    /// (`error.GrowingBuffer`).
    GrowingBuffer,
    /// `buffers.extent` overflowed.
    OutOfMemory,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::Unbound => "Unbound",
            Error::InputPastItsBuffer => "InputPastItsBuffer",
            Error::GrowingBuffer => "GrowingBuffer",
            Error::OutOfMemory => "OutOfMemory",
        })
    }
}

impl std::error::Error for Error {}

/// `prefill_contract.zig:168`-`:169`: whether `prepare` accepts `shape` for
/// `reg` before allocating the fixture (`n` = `heads * 512`, nonempty rows
/// inside the ring, compressed `k` only for a compressed share and never past
/// `max_selected`).
#[must_use]
pub fn admits(reg: &Reg, shape: Shape) -> bool {
    if shape.n != reg.heads * rf::D || shape.rows == 0 || shape.rows + rf::WINDOW - 1 > reg.ring {
        return false;
    }
    if (!reg.comp && shape.k != 0) || shape.k > rf::MAX_SELECTED {
        return false;
    }
    true
}

/// `prefill_contract.zig:321`-`:323  fn pRel`: the exact-P control checks
/// with a zero relative P, every other control uses the kernel's bf16 P
/// rounding.
#[must_use]
pub fn p_rel(ctl: Ctl) -> f64 {
    if ctl == Ctl::ExactP { 0.0 } else { rf::P_BF16 }
}

/// The planted copy fault selected for a non-Triton call
/// (`prefill_contract.zig:236`-`:242`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    None,
    /// `extract_late`: `glue.pf_heads_out` arg 0's offset moved `2 * stride[0]`
    /// (one group late).
    OutArg0OffsetByTwoStride,
    /// `extract_past`: `glue.pf_heads_out` arg 1's offset moved `+2` bytes
    /// (the last element lands in the guard).
    OutArg1OffsetByTwo,
    /// `sink16`: `glue.pf_heads_sink` arg 0's shape cut to `[16]`.
    SinkArg0Shape16,
}

/// The fault a control plants on call `call_name` (`:238`-`:241`). Triton
/// calls are untouched (`:236`).
#[must_use]
pub fn fault_for(ctl: Ctl, call_name: &str, triton: bool) -> Fault {
    if triton {
        return Fault::None;
    }
    if call_name == "glue.pf_heads_out" {
        return match ctl {
            Ctl::ExtractLate => Fault::OutArg0OffsetByTwoStride,
            Ctl::ExtractPast => Fault::OutArg1OffsetByTwo,
            _ => Fault::None,
        };
    }
    if call_name == "glue.pf_heads_sink" && ctl == Ctl::Sink16 {
        return Fault::SinkArg0Shape16;
    }
    Fault::None
}

/// The role name of a tensor (`prefill_contract.zig:128`-`:134  nameOf`).
#[must_use]
pub fn tensor_name<'a>(t: &Tensor<'a>) -> &'a str {
    match t.role {
        Role::Buf(s) | Role::Weight(s) => s,
        Role::Empty => "",
    }
}

/// The host side of `prefill_contract.zig`'s `Memory` (`:80`-`:110`): every
/// bound role's host bytes with 16 bytes of 0xA5 on each side and a poisoned
/// interior. Upstream also allocates a CUDA device buffer per role and uploads
/// it; this safe host map stops before the device.
#[derive(Clone, Debug, Default)]
pub struct HostMemory {
    buffers: Vec<(String, Vec<u8>)>,
}

impl HostMemory {
    #[must_use]
    pub fn new() -> HostMemory {
        HostMemory::default()
    }

    /// `Memory.add` (`:93`-`:101`): registering an existing name is a no-op;
    /// otherwise allocates `len + 32` bytes, fills the guards with 0xA5 and the
    /// interior with `poison`.
    pub fn add(&mut self, name: &str, len: usize, poison: u8) {
        if self.buffers.iter().any(|(n, _)| n == name) {
            return;
        }
        let mut host = vec![GUARD_BYTE; len + 2 * GUARD_BYTES];
        host[GUARD_BYTES..GUARD_BYTES + len].fill(poison);
        self.buffers.push((name.to_owned(), host));
    }

    /// The role's guarded host bytes, guards included.
    #[must_use]
    pub fn host(&self, name: &str) -> Option<&[u8]> {
        self.buffers
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, b)| b.as_slice())
    }

    /// `Memory.data` (`:102`-`:105`): the payload between the guards.
    #[must_use]
    pub fn data(&self, name: &str) -> Option<&[u8]> {
        self.host(name)
            .map(|b| &b[GUARD_BYTES..b.len() - GUARD_BYTES])
    }

    /// `Memory.fetch` without the device download (`:106`-`:110`): the host
    /// copy's payload.
    ///
    /// # Errors
    /// [`Error::Unbound`] when no buffer has that role.
    pub fn fetch(&self, name: &str) -> Result<&[u8], Error> {
        self.data(name).ok_or(Error::Unbound)
    }

    /// `Memory.data` mutable for host-only setup/tests.
    pub fn data_mut(&mut self, name: &str) -> Option<&mut [u8]> {
        self.buffers
            .iter_mut()
            .find(|(n, _)| n == name)
            .map(|(_, b)| {
                let end = b.len() - GUARD_BYTES;
                &mut b[GUARD_BYTES..end]
            })
    }

    /// `prefill_contract.zig:290`-`:294  fn put`: copy `bytes` into the role's
    /// payload, refusing an overlong input.
    ///
    /// # Errors
    /// [`Error::Unbound`] or [`Error::InputPastItsBuffer`].
    pub fn put(&mut self, name: &str, bytes: &[u8]) -> Result<(), Error> {
        let dst = self.data_mut(name).ok_or(Error::Unbound)?;
        if bytes.len() > dst.len() {
            return Err(Error::InputPastItsBuffer);
        }
        dst[..bytes.len()].copy_from_slice(bytes);
        Ok(())
    }

    /// `prefill_contract.zig:313`-`:319  fn intact`: every buffer's first and
    /// last 16 bytes still read 0xA5. (The device download is absent here: the
    /// host copy is the only copy.)
    #[must_use]
    pub fn intact(&self) -> bool {
        self.buffers.iter().all(|(_, b)| {
            b.len() >= 2 * GUARD_BYTES
                && b[..GUARD_BYTES].iter().all(|&x| x == GUARD_BYTE)
                && b[b.len() - GUARD_BYTES..].iter().all(|&x| x == GUARD_BYTE)
        })
    }

    /// `prefill_contract.zig:225`-`:234`: bind every tensor role in the
    /// emitted calls at its extent; an existing shorter buffer refuses with
    /// [`Error::GrowingBuffer`], and new outputs `L.o` / `L.pf.o32` are
    /// poisoned with 0xA5 while every other role starts at 0.
    ///
    /// # Errors
    /// [`Error::GrowingBuffer`] or [`Error::OutOfMemory`].
    pub fn plan_calls(&mut self, calls: &[Call<'_>]) -> Result<(), Error> {
        for call in calls {
            for named in call.args {
                let Arg::T(t) = named.arg else {
                    continue;
                };
                let size =
                    usize::try_from(crate::buffers::extent(&t)?).map_err(|_| Error::OutOfMemory)?;
                let name = tensor_name(&t);
                if name.is_empty() {
                    continue;
                }
                if let Some((_, host)) = self.buffers.iter().find(|(n, _)| n == name) {
                    if host.len() - 2 * GUARD_BYTES < size {
                        return Err(Error::GrowingBuffer);
                    }
                } else {
                    let poison = if name == "L.o" || name == "L.pf.o32" {
                        GUARD_BYTE
                    } else {
                        0
                    };
                    self.add(name, size, poison);
                }
            }
        }
        Ok(())
    }
}

impl From<crate::buffers::Error> for Error {
    fn from(_: crate::buffers::Error) -> Self {
        Error::OutOfMemory
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block_calls::{Begin, Dt, Named};

    fn reg(heads: usize, comp: bool, ring: usize, comp_k: u8) -> Reg {
        Reg {
            name: "test".to_owned(),
            heads,
            world: 3,
            rank: 0,
            comp,
            ring,
            psh: comp_k,
            ctl: Ctl::None,
        }
    }

    /// Port-added: `prepare`'s shape admission (`prefill_contract.zig:168`-
    /// `:169`) accepts the served window sizes and refuses wrong head width,
    /// empty rows, rings that cannot hold the window, compressed keys on a
    /// window-only share and keys past `max_selected`.
    #[test]
    fn prepare_shape_admission_matches_the_contract_gates() {
        let r = reg(24, true, 256, 0);
        assert!(admits(
            &r,
            Shape {
                rows: 17,
                n: 24 * rf::D,
                k: 37
            }
        ));
        assert!(admits(
            &r,
            Shape {
                rows: 1,
                n: 24 * rf::D,
                k: 512
            }
        ));
        assert!(admits(
            &r,
            Shape {
                rows: 129,
                n: 24 * rf::D,
                k: 512
            }
        ));
        assert!(!admits(
            &r,
            Shape {
                rows: 130,
                n: 24 * rf::D,
                k: 512
            }
        ));
        assert!(!admits(
            &r,
            Shape {
                rows: 0,
                n: 24 * rf::D,
                k: 0
            }
        ));
        assert!(!admits(
            &r,
            Shape {
                rows: 17,
                n: 23 * rf::D,
                k: 0
            }
        ));
        assert!(!admits(
            &r,
            Shape {
                rows: 17,
                n: 24 * rf::D,
                k: 513
            }
        ));
        let flat = reg(16, false, 4096, 0);
        assert!(admits(
            &flat,
            Shape {
                rows: 4096 - (rf::WINDOW - 1),
                n: 16 * rf::D,
                k: 0
            }
        ));
        // window only: rows + 127 <= 4096
        assert!(!admits(
            &flat,
            Shape {
                rows: 4097 - (rf::WINDOW - 1),
                n: 16 * rf::D,
                k: 0
            }
        ));
        assert!(!admits(
            &flat,
            Shape {
                rows: 1,
                n: 16 * rf::D,
                k: 1
            }
        ));
    }

    /// Port-added: `pRel` is zero only for `exact_p`; the copy faults select
    /// the right call/arg for each control (`prefill_contract.zig:236`-`:242`,
    /// `:321`-`:323`).
    #[test]
    fn p_rel_and_planted_faults_follow_the_controls() {
        assert_eq!(p_rel(Ctl::ExactP), 0.0);
        for ctl in [
            Ctl::None,
            Ctl::ExtractLate,
            Ctl::ExtractPast,
            Ctl::Sink16,
            Ctl::LastKey,
            Ctl::Twice,
            Ctl::PageLate,
            Ctl::PageSwap,
            Ctl::PageRow,
            Ctl::PageShift,
        ] {
            assert_eq!(p_rel(ctl), rf::P_BF16);
        }
        assert_eq!(
            fault_for(Ctl::ExtractLate, "glue.pf_heads_out", false),
            Fault::OutArg0OffsetByTwoStride
        );
        assert_eq!(
            fault_for(Ctl::ExtractPast, "glue.pf_heads_out", false),
            Fault::OutArg1OffsetByTwo
        );
        assert_eq!(
            fault_for(Ctl::Sink16, "glue.pf_heads_sink", false),
            Fault::SinkArg0Shape16
        );
        assert_eq!(
            fault_for(Ctl::Sink16, "glue.pf_heads_out", false),
            Fault::None
        );
        assert_eq!(
            fault_for(Ctl::ExtractLate, "glue.pf_heads_out", true),
            Fault::None,
            "Triton calls are not faulted"
        );
        assert_eq!(
            fault_for(Ctl::None, "glue.pf_heads_out", false),
            Fault::None
        );
    }

    /// Port-added: the host `Memory` guards, poison and `put`/`intact`
    /// contracts (`prefill_contract.zig:93`-`:110`, `:290`-`:294`,
    /// `:313`-`:319`).
    #[test]
    fn host_memory_guards_poison_put_and_intact_match_memory() {
        let mut m = HostMemory::new();
        m.add("L.q", 8, 0);
        assert_eq!(m.host("L.q").unwrap().len(), 8 + 32);
        assert!(m.host("L.q").unwrap()[..16].iter().all(|&x| x == 0xA5));
        assert!(m.host("L.q").unwrap()[24..].iter().all(|&x| x == 0xA5));
        assert_eq!(m.data("L.q"), Some(&[0u8; 8][..]));
        assert!(m.intact());
        m.add("L.o", 4, 0xA5);
        assert_eq!(m.data("L.o"), Some(&[0xA5u8; 4][..]));
        // duplicate add is a no-op: existing contents survive.
        m.put("L.q", &[1, 2, 3, 4]).unwrap();
        m.add("L.q", 64, 0);
        assert_eq!(m.data("L.q").unwrap().len(), 8);
        assert_eq!(&m.data("L.q").unwrap()[..4], &[1, 2, 3, 4]);
        // fetch returns the host payload; unknown role is Unbound.
        assert_eq!(m.fetch("L.q"), Ok(&[1u8, 2, 3, 4, 0, 0, 0, 0][..]));
        assert_eq!(m.fetch("nope"), Err(Error::Unbound));
        // put past the payload refuses without touching bytes.
        assert_eq!(m.put("L.q", &[9; 9]), Err(Error::InputPastItsBuffer));
        assert_eq!(&m.data("L.q").unwrap()[..4], &[1, 2, 3, 4]);
        assert_eq!(m.put("nope", &[1]), Err(Error::Unbound));
        // interior overwrite leaves intact true; corrupting a guard fails it.
        m.data_mut("L.q").unwrap()[0] = 0x77;
        assert!(m.intact());
        let guard_at = m.host("L.q").unwrap().len() - 1;
        let _ = guard_at;
        if let Some((_, b)) = m.buffers.iter_mut().find(|(n, _)| n == "L.q") {
            b[16 + 8] = 0;
        }
        assert!(!m.intact());
    }

    fn tensor<'a>(role: Role<'a>, shape: &'a [i64], stride: &'a [i64]) -> Arg<'a> {
        Arg::T(Tensor {
            role,
            dt: Dt::Bf16,
            shape,
            stride,
            offset: 0,
        })
    }

    /// Port-added: the bound-role extent loop sizes each role, skips empty
    /// roles, poisons outputs `L.o` / `L.pf.o32`, pre-registers whole buffers
    /// and refuses a later larger view (`prefill_contract.zig:223`-`:233`).
    #[test]
    fn plan_calls_sizes_roles_poisons_outputs_and_refuses_growth() {
        let args1 = [
            Named {
                name: "Q",
                arg: tensor(Role::Buf("L.q"), &[2, 4], &[4, 1]),
            },
            Named {
                name: "O",
                arg: tensor(Role::Buf("L.o"), &[1, 2], &[2, 1]),
            },
            Named {
                name: "X",
                arg: tensor(Role::Empty, &[1, 100], &[100, 1]),
            },
            Named {
                name: "K",
                arg: Arg::I(7),
            },
        ];
        let c1 = Call {
            name: "glue.pf_heads_out",
            args: &args1,
            ..Call::default()
        };
        let mut m = HostMemory::new();
        // the paged record buffer is added whole before the views
        m.add("c.rec", 584 * 9, 0);
        assert_eq!(m.plan_calls(&[c1]), Ok(()));
        assert_eq!(m.data("L.q").unwrap().len(), 16);
        assert!(m.data("L.q").unwrap().iter().all(|&x| x == 0));
        assert_eq!(m.data("L.o").unwrap().len(), 4);
        assert!(m.data("L.o").unwrap().iter().all(|&x| x == 0xA5));
        assert_eq!(m.data("c.rec").unwrap().len(), 584 * 9);
        assert!(m.intact());

        // a later call binding a larger view of an existing role refuses.
        let args2 = [Named {
            name: "Q",
            arg: tensor(Role::Buf("L.q"), &[3, 4], &[4, 1]),
        }];
        let c2 = Call {
            name: "_fused",
            args: &args2,
            ..Call::default()
        };
        assert_eq!(m.plan_calls(&[c2]), Err(Error::GrowingBuffer));
        assert_eq!(m.data("L.q").unwrap().len(), 16);
        // same or smaller view passes.
        let args3 = [Named {
            name: "Q",
            arg: tensor(Role::Buf("L.q"), &[2, 4], &[4, 1]),
        }];
        let c3 = Call {
            name: "_fused",
            begin: Begin::Layer,
            args: &args3,
            ..Call::default()
        };
        assert_eq!(m.plan_calls(&[c3]), Ok(()));

        // padded output poison applies to L.pf.o32 too.
        let args4 = [Named {
            name: "O32",
            arg: tensor(Role::Buf("L.pf.o32"), &[4, 1], &[1, 1]),
        }];
        let c4 = Call {
            name: "glue.pf_heads_out",
            args: &args4,
            ..Call::default()
        };
        let mut m2 = HostMemory::new();
        m2.plan_calls(&[c4]).unwrap();
        assert!(m2.data("L.pf.o32").unwrap().iter().all(|&x| x == 0xA5));
    }
}
