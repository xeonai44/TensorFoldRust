//! Host metadata and checks of the padded prefill-heads GPU harness:
//! the 18 rank/row cases, the deterministic bf16/f32 byte writers, the
//! guarded host buffer model, the call-selection/extent walk and the direct
//! launch's reference-role rewrite.
//!
//! Host subset of `zig/src/families/deepseek_v41/prefill_heads_check.zig`
//! (202 lines): [`Case`] (`:11`), [`Receipt`] (`:12`), the guarded buffer
//! model of `Memory` (`:14`-`:36`, host bytes and address arithmetic only),
//! [`word`] (`:57`), [`bf16`] (`:60`), [`name_of`] (`:63`), the call
//! filter/extent walk of `one` (`:93`-`:105`), the reference buffer sizes
//! (`:107`-`:109`) and the direct launch's role rewrite (`:139`-`:145`), plus
//! the case matrix built in `main` (`:186`-`:195`).
//!
//! Labelled adaptations:
//! - Upstream `Memory` holds `cuda.DeviceBuffer` handles, uploads/downloads
//!   and launches `ptx`/glue through `triton_call.split` and `cuda.aot.Set`;
//!   that CUDA driver/kernel execution (`Memory.launch`, `one`'s device
//!   copies, `main`'s `Driver`/`Context`/`Stream`/`Set`/SHA-256 receipts) is
//!   the documented device gap (the harness is a CUDA program, not a host
//!   test). [`Memory`] is the host byte half: the same `len + 32` allocation,
//!   16-byte `0xA5` guards and poison fill, plus deterministic fake device
//!   base addresses (`FAKE_BASE` + 2^32 per buffer) for
//!   `tensor_addr = base + 16 + offset`.
//! - Safe refusals replace `@intCast`/slice traps: [`Error::TooLarge`],
//!   [`Error::Unbound`], [`Error::BadOffset`], [`Error::NotTensor`].
//!   `Receipt::sha256` is an owned `[u8; 64]` hex buffer like upstream (no
//!   digest is produced here; the GPU comparison is the device gap).

use tensorfold_core::contract::to_bf16;

use crate::block_calls::{Arg, Call, Named, Role, Tensor};
use crate::buffers;

/// Guard bytes before and after every harness buffer (`prefill_heads_check.zig:26`-`:28`).
pub const GUARD: usize = 16;
/// The guard fill (`:27`).
pub const GUARD_BYTE: u8 = 0xA5;
/// Host stand-in base of the first buffer's fake device allocation.
pub const FAKE_BASE: u64 = 0x7f00_0000_0000;

/// A rank of a world (its share: 16 heads at four ranks, 24 or 16 at three)
/// and its rows (`prefill_heads_check.zig:11  const Case`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Case {
    /// Defaults to 16 in upstream; every matrix case overwrites it.
    pub heads: i64,
    /// Defaults to 4 in upstream; every matrix case overwrites it.
    pub world: u32,
    /// Defaults to 0 in upstream; every matrix case overwrites it.
    pub rank: u32,
    pub total: i64,
    pub rows: i64,
    /// Defaults to 0 in upstream.
    pub row0: i64,
}

/// One case's receipt (`prefill_heads_check.zig:12  const Receipt`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Receipt {
    pub heads: i64,
    pub world: u32,
    pub rank: u32,
    pub total: i64,
    pub rows: i64,
    pub row0: i64,
    pub sha256: [u8; 64],
}

/// The six row shapes (`prefill_heads_check.zig:186`) with the struct
/// defaults `heads=16, world=4, rank=0, row0=0`.
pub const ROWS: [Case; 6] = [
    Case {
        heads: 16,
        world: 4,
        rank: 0,
        total: 1,
        rows: 1,
        row0: 0,
    },
    Case {
        heads: 16,
        world: 4,
        rank: 0,
        total: 16,
        rows: 16,
        row0: 0,
    },
    Case {
        heads: 16,
        world: 4,
        rank: 0,
        total: 17,
        rows: 17,
        row0: 0,
    },
    Case {
        heads: 16,
        world: 4,
        rank: 0,
        total: 33,
        rows: 33,
        row0: 0,
    },
    Case {
        heads: 16,
        world: 4,
        rank: 0,
        total: 129,
        rows: 129,
        row0: 0,
    },
    Case {
        heads: 16,
        world: 4,
        rank: 0,
        total: 50,
        rows: 17,
        row0: 33,
    },
];

/// `(heads, world, rank)`: four ranks' share, then three ranks' 24-head rank
/// 0 and 16-head rank 2 (`prefill_heads_check.zig:188`).
pub const RANKS: [[u32; 3]; 3] = [[16, 4, 0], [24, 3, 0], [16, 3, 2]];

/// The 18 cases in `main`'s order (`prefill_heads_check.zig:189`-`:195`):
/// rank outer, row shape inner.
#[must_use]
pub fn case_matrix() -> Vec<Case> {
    let mut shapes = Vec::with_capacity(RANKS.len() * ROWS.len());
    for rk in RANKS {
        for row in ROWS {
            shapes.push(Case {
                heads: i64::from(rk[0]),
                world: rk[1],
                rank: rk[2],
                total: row.total,
                rows: row.rows,
                row0: row.row0,
            });
        }
    }
    shapes
}

/// Reference buffer sizes (`prefill_heads_check.zig:107`-`:109`): `ref.q`
/// `total * 32768` bytes, `ref.sink` 128 bytes, `ref.out` `4 * total * 8192`
/// bytes (which equals `ref.q`'s byte count); `None` for a negative total or
/// overflow.
#[must_use]
pub fn ref_sizes(total: i64) -> Option<(usize, usize, usize)> {
    let total = usize::try_from(total).ok()?;
    let q = total.checked_mul(32_768)?;
    // `ref.out` is `4 * total * 8192` bytes, the same size as `ref.q`.
    Some((q, 128, q))
}

/// Writes an f32 as little-endian bits at word `i` (`prefill_heads_check.zig:57
/// fn word`).
///
/// # Panics
/// When `bytes` has fewer than `i * 4 + 4` bytes (upstream's slice trap).
pub fn word(bytes: &mut [u8], i: usize, value: f32) {
    let at = i * 4;
    bytes[at..at + 4].copy_from_slice(&value.to_bits().to_le_bytes());
}

/// Writes an f32 rounded to bf16 bits at half-word `i`
/// (`prefill_heads_check.zig:60  fn bf16`, via core `contract.spec.toBf16`).
///
/// # Panics
/// When `bytes` has fewer than `i * 2 + 2` bytes (upstream's slice trap).
pub fn bf16(bytes: &mut [u8], i: usize, value: f32) {
    let at = i * 2;
    bytes[at..at + 2].copy_from_slice(&to_bf16(value).to_le_bytes());
}

/// A tensor's role name, or `""` for an empty one
/// (`prefill_heads_check.zig:63  fn nameOf`).
#[must_use]
pub fn name_of<'a>(t: &Tensor<'a>) -> &'a str {
    match t.role {
        Role::Buf(s) | Role::Weight(s) => s,
        Role::Empty => "",
    }
}

/// A harness buffer's host bytes and fake device base
/// (`prefill_heads_check.zig:9  const Buffer`, host half).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostBuffer {
    pub host: Vec<u8>,
    pub base: u64,
}

/// Why a host memory operation was refused (safe replacement for upstream's
/// `Unbound`/trap paths).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    TooLarge,
    Unbound,
    BadOffset,
    NotTensor,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::TooLarge => "TooLarge",
            Error::Unbound => "Unbound",
            Error::BadOffset => "BadOffset",
            Error::NotTensor => "NotTensor",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// Host half of the harness's named buffer table (`prefill_heads_check.zig:14
/// const Memory`): insertion order preserved like `StringArrayHashMap`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Memory {
    pub buffers: Vec<(String, HostBuffer)>,
    next_base: u64,
}

impl Memory {
    #[must_use]
    pub fn new() -> Memory {
        Memory {
            buffers: Vec::new(),
            next_base: FAKE_BASE,
        }
    }

    /// Allocates `len + 32` bytes guarded with `0xA5` and poisons the middle
    /// `len` with `poison`; a name already present is left unchanged
    /// (`prefill_heads_check.zig:24  fn add`).
    ///
    /// # Errors
    /// [`Error::TooLarge`] when `len + 32` overflows or fake device bases run
    /// out.
    pub fn add(&mut self, name: &str, len: usize, poison: u8) -> Result<(), Error> {
        if self.buffers.iter().any(|(n, _)| n == name) {
            return Ok(());
        }
        let total = len.checked_add(2 * GUARD).ok_or(Error::TooLarge)?;
        let mut host = vec![GUARD_BYTE; total];
        host[GUARD..GUARD + len].fill(poison);
        let base = self.next_base;
        self.next_base = self.next_base.checked_add(1 << 32).ok_or(Error::TooLarge)?;
        self.buffers
            .push((name.to_owned(), HostBuffer { host, base }));
        Ok(())
    }

    /// The buffer's `len` data bytes between the two guards
    /// (`prefill_heads_check.zig:33  fn data`).
    #[must_use]
    pub fn data(&self, name: &str) -> Option<&[u8]> {
        let (_, b) = self.buffers.iter().find(|(n, _)| n == name)?;
        Some(&b.host[GUARD..b.host.len() - GUARD])
    }

    /// Mutable data bytes between the guards (host test setup).
    pub fn data_mut(&mut self, name: &str) -> Option<&mut [u8]> {
        let (_, b) = self.buffers.iter_mut().find(|(n, _)| n == name)?;
        let len = b.host.len();
        Some(&mut b.host[GUARD..len - GUARD])
    }

    /// The device address of a tensor argument: `0` for an empty role, else
    /// base + 16 + offset (`prefill_heads_check.zig:37  fn tensorAddr`).
    ///
    /// # Errors
    /// [`Error::Unbound`] when the named role has no buffer;
    /// [`Error::BadOffset`] for a negative offset; [`Error::TooLarge`] on
    /// address overflow.
    pub fn tensor_addr(&self, t: &Tensor<'_>) -> Result<u64, Error> {
        let name = match t.role {
            Role::Buf(s) | Role::Weight(s) => s,
            Role::Empty => return Ok(0),
        };
        let (_, b) = self
            .buffers
            .iter()
            .find(|(n, _)| n == name)
            .ok_or(Error::Unbound)?;
        let offset = u64::try_from(t.offset).map_err(|_| Error::BadOffset)?;
        b.base
            .checked_add(GUARD as u64)
            .and_then(|x| x.checked_add(offset))
            .ok_or(Error::TooLarge)
    }
}

impl crate::triton_call::Address for Memory {
    fn of(&self, t: Tensor<'_>) -> Result<u64, crate::triton_call::Error> {
        self.tensor_addr(&t)
            .map_err(|_| crate::triton_call::Error::Address)
    }
}

/// Whether `one` selects this call: a prefill-heads glue copy or the fused
/// core (`prefill_heads_check.zig:94`).
#[must_use]
pub fn selected_call(name: &str) -> bool {
    name.starts_with("glue.pf_heads_") || name == "_fused"
}

/// The selected calls, the last selected Triton call and the largest byte
/// extent of each role reached by a selected tensor argument
/// (`prefill_heads_check.zig:90`-`:105`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Selection {
    pub selected: Vec<usize>,
    pub fused: Option<usize>,
    pub sizes: Vec<(String, u64)>,
}

/// Walks a call list as `one` does to build its buffer table
/// (`prefill_heads_check.zig:93`-`:105`).
///
/// # Errors
/// [`buffers::Error::OutOfMemory`] from the existing extent helper.
pub fn select_calls(cs: &[Call<'_>]) -> Result<Selection, buffers::Error> {
    let mut s = Selection::default();
    for (i, c) in cs.iter().enumerate() {
        if !selected_call(c.name) {
            continue;
        }
        s.selected.push(i);
        if c.triton {
            s.fused = Some(i);
        }
        for x in c.args {
            if let Arg::T(t) = x.arg {
                let size = buffers::extent(&t)?;
                let name = name_of(&t);
                match s.sizes.iter_mut().find(|(n, _)| n == name) {
                    Some((_, slot)) => *slot = (*slot).max(size),
                    None => s.sizes.push((name.to_owned(), size)),
                }
            }
        }
    }
    Ok(s)
}

/// The direct launch's arguments with Q/SINK/OUT pointed at the separately
/// poisoned reference buffers (`prefill_heads_check.zig:139`-`:145`).
///
/// # Errors
/// [`Error::NotTensor`] when one of Q/SINK/OUT is not a tensor argument.
pub fn direct_reference_args<'a>(direct: &Call<'a>) -> Result<Vec<Named<'a>>, Error> {
    let mut out = Vec::with_capacity(direct.args.len());
    for x in direct.args {
        let arg = match x.name {
            "Q" | "SINK" | "OUT" => match x.arg {
                Arg::T(t) => {
                    let role = match x.name {
                        "Q" => Role::Buf("ref.q"),
                        "SINK" => Role::Buf("ref.sink"),
                        _ => Role::Buf("ref.out"),
                    };
                    Arg::T(Tensor { role, ..t })
                }
                _ => return Err(Error::NotTensor),
            },
            _ => x.arg,
        };
        out.push(Named { name: x.name, arg });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block_calls::Dt;
    use crate::partition;
    use crate::prefill_heads::{CORE_HEADS, padded};

    fn tensor<'a>(role: &'a str, dt: Dt, shape: &'a [i64], stride: &'a [i64]) -> Tensor<'a> {
        Tensor {
            role: Role::Buf(role),
            dt,
            shape,
            stride,
            offset: 0,
        }
    }

    /// Port-added: the 18-case matrix and its rank heads match the partition
    /// rules for the default 64-head/8-group config
    /// (`prefill_heads_check.zig:186`-`:195`).
    #[test]
    fn case_matrix_covers_three_ranks_and_six_row_shapes() {
        let cases = case_matrix();
        assert_eq!(cases.len(), 18);
        assert_eq!(
            cases[..6].iter().map(|c| c.total).collect::<Vec<_>>(),
            [1, 16, 17, 33, 129, 50]
        );
        assert_eq!(
            cases[..6].iter().map(|c| c.rows).collect::<Vec<_>>(),
            [1, 16, 17, 33, 129, 17]
        );
        assert_eq!(
            cases[..6].iter().map(|c| c.row0).collect::<Vec<_>>(),
            [0, 0, 0, 0, 0, 33]
        );
        for (j, rk) in RANKS.iter().enumerate() {
            for i in 0..ROWS.len() {
                let c = cases[j * ROWS.len() + i];
                assert_eq!((c.heads as u32, c.world, c.rank), (rk[0], rk[1], rk[2]));
                assert_eq!(c.total, ROWS[i].total);
                assert_eq!(c.rows, ROWS[i].rows);
                assert_eq!(c.row0, ROWS[i].row0);
                assert_eq!(
                    partition::output_share(64, 8, c.rank as usize, c.world as usize)
                        .unwrap()
                        .len as i64,
                    c.heads
                );
                let _ = padded(c.heads);
            }
        }
        // The core is the 32-head padded target; the reference buffers scale
        // with total rows (ref.q and ref.out are equal byte counts).
        assert_eq!(CORE_HEADS, 32);
        assert_eq!(ref_sizes(1), Some((32_768, 128, 32_768)));
        assert_eq!(ref_sizes(50), Some((1_638_400, 128, 1_638_400)));
        assert_eq!(ref_sizes(129), Some((4_227_072, 128, 4_227_072)));
        assert_eq!(ref_sizes(-1), None);
        assert_eq!(ref_sizes(i64::MAX), None);
    }

    /// Port-added: `word`/`bf16` write little-endian bits and `nameOf`
    /// returns the role string or empty (`prefill_heads_check.zig:57`-`:69`).
    #[test]
    fn word_bf16_and_name_of_match_upstream_encodings() {
        let mut bytes = vec![0xA5u8; 32];
        word(&mut bytes, 1, 1.5);
        assert_eq!(&bytes[4..8], &1.5f32.to_bits().to_le_bytes());
        assert_eq!(&bytes[0..4], &[0xA5; 4]);
        assert_eq!(&bytes[8..], &[0xA5; 24]);

        let mut half = vec![0u8; 8];
        bf16(&mut half, 0, 1.0);
        bf16(&mut half, 1, -0.4);
        bf16(&mut half, 2, 0.0);
        bf16(&mut half, 3, -0.0);
        assert_eq!(&half[0..2], &to_bf16(1.0).to_le_bytes());
        assert_eq!(&half[2..4], &to_bf16(-0.4).to_le_bytes());
        assert_eq!(to_bf16(1.0), 0x3f80);
        assert_eq!(to_bf16(-0.0), 0x8000);

        let shape = [1i64];
        assert_eq!(name_of(&tensor("L.q", Dt::Bf16, &shape, &shape)), "L.q");
        let w = Tensor {
            role: Role::Weight("w.x"),
            dt: Dt::Bf16,
            shape: &shape,
            stride: &shape,
            offset: 0,
        };
        assert_eq!(name_of(&w), "w.x");
        let empty = Tensor {
            role: Role::Empty,
            ..tensor("ignored", Dt::Bf16, &shape, &shape)
        };
        assert_eq!(name_of(&empty), "");
    }

    /// Port-added: the host buffer table mirrors `Memory.add`/`data`/
    /// `tensorAddr` (`prefill_heads_check.zig:24`-`:44`): idempotent names,
    /// 16-byte A5 guards, poison fill, offset addresses and safe refusals.
    #[test]
    fn host_memory_guards_poison_and_tensor_addresses() {
        let mut m = Memory::new();
        m.add("L.q", 8, 0).unwrap();
        let b0 = m.buffers[0].1.base;
        assert_eq!(b0, FAKE_BASE);
        assert_eq!(m.buffers[0].1.host.len(), 8 + 32);
        assert!(m.buffers[0].1.host[..16].iter().all(|&x| x == 0xA5));
        assert!(m.buffers[0].1.host[24..].iter().all(|&x| x == 0xA5));
        assert!(m.data("L.q").unwrap().iter().all(|&x| x == 0));
        // A second add of the same name is a no-op even with another poison.
        m.add("L.q", 99, 0x5A).unwrap();
        assert_eq!(m.buffers.len(), 1);
        assert_eq!(m.data("L.q").unwrap().len(), 8);
        assert!(m.data("L.q").unwrap().iter().all(|&x| x == 0));
        // Distinct names get distinct fake bases; poison fills only the data.
        m.add("L.o", 4, 0x5A).unwrap();
        let b1 = m.buffers[1].1.base;
        assert_eq!(b1, FAKE_BASE + (1 << 32));
        assert_eq!(m.data("L.o").unwrap(), &[0x5A; 4]);
        assert_eq!(&m.buffers[1].1.host[..16], &[0xA5; 16]);
        m.data_mut("L.q").unwrap()[3] = 7;
        assert_eq!(m.data("L.q").unwrap()[3], 7);

        let shape = [2i64, 4];
        let stride = [4i64, 1];
        let q0 = tensor("L.q", Dt::Bf16, &shape, &stride);
        assert_eq!(m.tensor_addr(&q0), Ok(b0 + 16));
        let q_off = Tensor { offset: 12, ..q0 };
        assert_eq!(m.tensor_addr(&q_off), Ok(b0 + 28));
        let w = Tensor {
            role: Role::Weight("L.o"),
            ..q0
        };
        assert_eq!(m.tensor_addr(&w), Ok(b1 + 16));
        let empty = Tensor {
            role: Role::Empty,
            ..q0
        };
        assert_eq!(m.tensor_addr(&empty), Ok(0));
        let missing = tensor("L.missing", Dt::Bf16, &shape, &stride);
        assert_eq!(m.tensor_addr(&missing), Err(Error::Unbound));
        let neg = Tensor { offset: -1, ..q0 };
        assert_eq!(m.tensor_addr(&neg), Err(Error::BadOffset));
        // The Address trait used by triton_call maps failures to Address.
        use crate::triton_call::Address;
        assert_eq!(m.of(q0), Ok(b0 + 16));
        assert_eq!(m.of(missing), Err(crate::triton_call::Error::Address));
        assert_eq!(Memory::new().add("x", usize::MAX, 0), Err(Error::TooLarge));
    }

    /// Port-added: the selected-call/extent walk mirrors
    /// `prefill_heads_check.zig:93`-`:105`, keeping first-role order and the
    /// largest extent per role.
    #[test]
    fn select_calls_filters_and_keeps_the_largest_role_extent() {
        let q_shape = [17i64, 16];
        let q_stride = [16i64, 1];
        let q32_shape = [17i64, 32];
        let q32_stride = [32i64, 1];
        let sink_shape = [24i64];
        let sink_stride = [1i64];
        let q_args = [
            Named {
                name: "q",
                arg: Arg::T(tensor("L.q", Dt::Bf16, &q_shape, &q_stride)),
            },
            Named {
                name: "full",
                arg: Arg::T(tensor("L.pf.q32", Dt::Bf16, &q32_shape, &q32_stride)),
            },
        ];
        let sink_args = [Named {
            name: "src",
            arg: Arg::T(tensor("L0.attn.sink", Dt::F32, &sink_shape, &sink_stride)),
        }];
        let fused_args = [
            Named {
                name: "Q",
                arg: Arg::T(tensor("L.pf.q32", Dt::Bf16, &q32_shape, &q32_stride)),
            },
            Named {
                name: "SINK",
                arg: Arg::T(tensor("L.pf.q32", Dt::Bf16, &q_shape, &q_stride)),
            },
        ];
        let cs = [
            Call {
                glue: true,
                name: "glue.pf_heads_q",
                args: &q_args,
                ..Call::default()
            },
            Call {
                glue: true,
                name: "glue.pf_heads_sink",
                args: &sink_args,
                ..Call::default()
            },
            Call {
                name: "k.other",
                args: &q_args,
                ..Call::default()
            },
            Call {
                triton: true,
                name: "_fused",
                args: &fused_args,
                ..Call::default()
            },
            Call {
                name: "_fused_extra",
                ..Call::default()
            },
        ];
        let sel = select_calls(&cs).unwrap();
        assert_eq!(sel.selected, vec![0, 1, 3]);
        assert_eq!(sel.fused, Some(3));
        let q_extent = 17 * 16 * 2;
        let q32_extent = 17 * 32 * 2;
        let sink_extent = 24 * 4;
        assert_eq!(
            sel.sizes,
            vec![
                ("L.q".to_owned(), q_extent),
                ("L.pf.q32".to_owned(), q32_extent),
                ("L0.attn.sink".to_owned(), sink_extent),
            ]
        );
        assert!(selected_call("glue.pf_heads_out"));
        assert!(selected_call("_fused"));
        assert!(!selected_call("glue.pf_heads"));
        assert!(!selected_call("xglue.pf_heads_q"));
        // A non-Triton _fused does not become the fused launch.
        let sel2 = select_calls(&[Call {
            name: "_fused",
            ..Call::default()
        }])
        .unwrap();
        assert_eq!(sel2.fused, None);
    }

    /// Port-added: the direct launch's Q/SINK/OUT roles are retargeted to the
    /// reference buffers and other arguments keep their roles
    /// (`prefill_heads_check.zig:139`-`:145`).
    #[test]
    fn direct_reference_args_rewrites_q_sink_and_out_roles() {
        let shape = [2i64, 4];
        let stride = [4i64, 1];
        let args = [
            Named {
                name: "Q",
                arg: Arg::T(tensor("L.pf.q32", Dt::Bf16, &shape, &stride)),
            },
            Named {
                name: "SINK",
                arg: Arg::T(tensor("L.pf.sink32", Dt::F32, &shape, &stride)),
            },
            Named {
                name: "OUT",
                arg: Arg::T(tensor("L.pf.o32", Dt::Bf16, &shape, &stride)),
            },
            Named {
                name: "H",
                arg: Arg::I(32),
            },
            Named {
                name: "X",
                arg: Arg::T(tensor("L.x", Dt::Bf16, &shape, &stride)),
            },
        ];
        let direct = Call {
            triton: true,
            name: "_fused",
            args: &args,
            ..Call::default()
        };
        let got = direct_reference_args(&direct).unwrap();
        let role = |i: usize| match got[i].arg {
            Arg::T(t) => match t.role {
                Role::Buf(s) => s,
                _ => "",
            },
            _ => "",
        };
        assert_eq!(role(0), "ref.q");
        assert_eq!(role(1), "ref.sink");
        assert_eq!(role(2), "ref.out");
        assert_eq!(role(4), "L.x");
        assert_eq!(got[3].arg, Arg::I(32));
        match got[0].arg {
            Arg::T(t) => {
                assert_eq!(t.shape, &shape);
                assert_eq!(t.stride, &stride);
                assert_eq!(t.dt, Dt::Bf16);
            }
            _ => panic!("tensor"),
        }
        let bad_args = [Named {
            name: "Q",
            arg: Arg::I(1),
        }];
        let bad = Call {
            triton: true,
            name: "_fused",
            args: &bad_args,
            ..Call::default()
        };
        assert_eq!(direct_reference_args(&bad), Err(Error::NotTensor));
    }
}
