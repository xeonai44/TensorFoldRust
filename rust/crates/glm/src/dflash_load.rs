//! DFlash2's checkpoint onto the device: the config checked, linears tiled
//! for glm_mm, scratch carved from one buffer.
//!
//! Port of the host-testable parts of `zig/src/families/glm/dflash_load.zig`
//! (327 lines) with both upstream tests mirrored: the safetensors header
//! entries (`addEntries`), `checkConfig`, and the pre-I/O load refusals
//! (`TargetVocab`/`BadDrafterBits` before checkpoint reads). The CUDA
//! tiling, packing and scratch carve ride the device tape.

use std::collections::HashMap;

use tensorfold_safetensors::dtype::DType;
use tensorfold_safetensors::safetensors;

use crate::dflash::{self, Drafter, BLOCK, FF, LAYERS, MASK, RANK, TAP_LAYERS, TOPK, VOCAB};

/// One tensor's place in the drafter's data region (`dflash_load.zig:15`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ent {
    pub off: u64,
    pub n: u64,
}

/// Why the drafter's load refused (`dflash_load.zig`'s error set on the
/// host paths).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadError {
    BadSafetensors,
    DrafterNotBf16,
    DrafterBits,
    TargetVocab,
    NotDFlash2,
    DrafterConfigUnexpected,
    FileNotFound,
    OpenFailed,
    BadDrafterHeader,
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            LoadError::BadSafetensors => "BadSafetensors",
            LoadError::DrafterNotBf16 => "DrafterNotBf16",
            LoadError::DrafterBits => "BadDrafterBits",
            LoadError::TargetVocab => "TargetVocab",
            LoadError::NotDFlash2 => "NotDFlash2",
            LoadError::DrafterConfigUnexpected => "DrafterConfigUnexpected",
            LoadError::FileNotFound => "FileNotFound",
            LoadError::OpenFailed => "OpenFailed",
            LoadError::BadDrafterHeader => "BadDrafterHeader",
        })
    }
}

impl std::error::Error for LoadError {}

/// The drafter's tensors from `json`, a header of `data_len` data bytes:
/// core's checks, then every tensor BF16.
///
/// Upstream: `dflash_load.zig:118  fn addEntries`.
///
/// # Errors
/// [`LoadError::BadSafetensors`] for a malformed header or a range past
/// the data; [`LoadError::DrafterNotBf16`] for another dtype.
pub fn add_entries(json: &str, data_len: u64) -> Result<HashMap<String, Ent>, LoadError> {
    let data_len = usize::try_from(data_len).map_err(|_| LoadError::BadDrafterHeader)?;
    let names = safetensors::parse_header(json, data_len).map_err(|_| LoadError::BadSafetensors)?;
    let mut ents = HashMap::with_capacity(names.len());
    for (name, e) in names {
        if e.dtype != DType::BF16 {
            return Err(LoadError::DrafterNotBf16);
        }
        ents.insert(
            name,
            Ent {
                off: 8 + json.len() as u64 + e.start as u64,
                n: (e.end - e.start) as u64,
            },
        );
    }
    Ok(ents)
}

fn int_field(o: &serde_json::Map<String, serde_json::Value>, key: &str) -> Result<i64, LoadError> {
    o.get(key)
        .and_then(serde_json::Value::as_i64)
        .ok_or(LoadError::DrafterConfigUnexpected)
}

/// Device bytes the drafter's scratch takes beside its weights (the memory
/// budget's share, before loading): the config.json checked.
///
/// Upstream: `dflash_load.zig:224  pub fn checkConfig`.
///
/// # Errors
/// [`LoadError::FileNotFound`]/[`LoadError::OpenFailed`] for the file,
/// [`LoadError::NotDFlash2`] without `dflash_config`,
/// [`LoadError::DrafterConfigUnexpected`] for another shape.
pub fn check_config(dir: &str) -> Result<(), LoadError> {
    let path = format!("{dir}/config.json");
    let text = match std::fs::read_to_string(&path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(LoadError::FileNotFound);
        }
        Err(_) => return Err(LoadError::OpenFailed),
    };
    let p: serde_json::Value = serde_json::from_str(&text).map_err(|_| LoadError::NotDFlash2)?;
    let o = p.as_object().ok_or(LoadError::NotDFlash2)?;
    let dc = o
        .get("dflash_config")
        .and_then(serde_json::Value::as_object)
        .ok_or(LoadError::NotDFlash2)?;
    let ok = int_field(o, "hidden_size")? == 4096
        && int_field(o, "num_hidden_layers")? == LAYERS as i64
        && int_field(o, "num_attention_heads")? == 32
        && int_field(o, "num_key_value_heads")? == 8
        && int_field(o, "intermediate_size")? == FF as i64
        && int_field(o, "vocab_size")? == VOCAB as i64
        && int_field(dc, "block_size")? == BLOCK as i64
        && int_field(dc, "mask_token_id")? == i64::from(MASK)
        && int_field(dc, "selector_top_k")? == TOPK as i64
        && int_field(dc, "selector_rank")? == RANK as i64
        && int_field(dc, "conv_kernel_size")? == 2
        && int_field(dc, "conv_group_size")? == 16;
    if !ok {
        return Err(LoadError::DrafterConfigUnexpected);
    }
    let taps = dc
        .get("target_layer_ids")
        .and_then(serde_json::Value::as_array)
        .ok_or(LoadError::DrafterConfigUnexpected)?;
    if taps.len() != TAP_LAYERS.len() {
        return Err(LoadError::DrafterConfigUnexpected);
    }
    for (t, w) in taps.iter().zip(TAP_LAYERS) {
        if t.as_i64() != Some(w as i64) {
            return Err(LoadError::DrafterConfigUnexpected);
        }
    }
    Ok(())
}

/// The pre-device load checks: bits, target vocabulary, then the config
/// read. Upstream `load` refuses a small target before checkpoint I/O
/// (`dflash_load.zig:141`); the callback reproduces its order without the
/// CUDA device.
///
/// Upstream: `dflash_load.zig:141  pub fn load` (the host head).
///
/// # Errors
/// [`LoadError::DrafterBits`], [`LoadError::TargetVocab`], then
/// [`check_config`]'s refusals.
pub fn load_precheck(
    vocab: u32,
    dir: &str,
    _rank: usize,
    world: usize,
    bits: u8,
    wide: bool,
) -> Result<(), LoadError> {
    let _ = dflash::mlp_split(world, wide);
    if bits != 0 && bits != 4 {
        return Err(LoadError::DrafterBits);
    }
    if vocab < VOCAB as u32 {
        return Err(LoadError::TargetVocab);
    }
    check_config(dir)
}

/// The loader's tail allocation sizes.
///
/// Upstream: `dflash_load_owner.zig:3  pub const Sizes`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sizes {
    pub book: usize,
    pub ctx: usize,
    pub cand: usize,
    pub hidden: usize,
}

/// The fields the tail loader fills. Upstream `acquire` takes `dr: anytype`;
/// the port writes through this small accessor trait so both the drafter and
/// a test resource owner can be filled without duplicating the owner logic.
pub trait TailOwner {
    fn pred_mut(&mut self) -> &mut Vec<u16>;
    fn succ_mut(&mut self) -> &mut Vec<u16>;
    fn h_cpos_mut(&mut self) -> &mut Vec<i64>;
    fn h_crings_mut(&mut self) -> &mut Vec<u64>;
    fn cand_mut(&mut self) -> &mut Vec<i32>;
    fn gh_mut(&mut self) -> &mut Vec<f32>;
}

impl TailOwner for Drafter {
    fn pred_mut(&mut self) -> &mut Vec<u16> {
        &mut self.pred
    }
    fn succ_mut(&mut self) -> &mut Vec<u16> {
        &mut self.succ
    }
    fn h_cpos_mut(&mut self) -> &mut Vec<i64> {
        &mut self.h_cpos
    }
    fn h_crings_mut(&mut self) -> &mut Vec<u64> {
        &mut self.h_crings
    }
    fn cand_mut(&mut self) -> &mut Vec<i32> {
        &mut self.cand
    }
    fn gh_mut(&mut self) -> &mut Vec<f32> {
        &mut self.gh
    }
}

/// The loader's side effects for the tail: the two codebook reads and the
/// scratch carve/free. Upstream passes a comptime `Ops` type with these
/// static functions (`dflash_load_owner.zig:5  acquire`).
pub trait TailOps<Dr> {
    type Error;

    /// Reads book `which` (0 predecessor, 1 successor) into `dst`.
    ///
    /// # Errors
    /// The implementation's read refusal.
    fn read_book(&mut self, which: usize, dst: &mut [u16]) -> Result<(), Self::Error>;

    /// Carves/prepares the drafter's device scratch.
    ///
    /// # Errors
    /// The implementation's scratch refusal.
    fn scratch(&mut self, dr: &mut Dr) -> Result<(), Self::Error>;

    /// Releases the scratch after a later tail allocation refused.
    fn free_scratch(&mut self, dr: &mut Dr);
}

/// A tail allocation refused (upstream's `error.OutOfMemory`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AllocError;

/// The allocation seam of `acquire_with` (upstream's `std.mem.Allocator`,
/// injectable so the failure sweep can run without production `unsafe`).
pub trait TailAlloc {
    /// Allocates `n` default-initialized elements.
    ///
    /// # Errors
    /// [`AllocError`] when the allocator refuses.
    fn alloc<T: Clone + Default>(&mut self, n: usize) -> Result<Vec<T>, AllocError>;
}

/// The production allocator: a checked `Vec` reserve, so a real allocation
/// failure comes back as [`AllocError`] instead of aborting.
#[derive(Clone, Copy, Debug, Default)]
pub struct HeapAlloc;

impl TailAlloc for HeapAlloc {
    fn alloc<T: Clone + Default>(&mut self, n: usize) -> Result<Vec<T>, AllocError> {
        let mut out: Vec<T> = Vec::new();
        out.try_reserve_exact(n).map_err(|_| AllocError)?;
        out.resize(n, T::default());
        Ok(out)
    }
}

/// Why the loader's tail acquire refused: a tail allocation or a book/scratch
/// read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AcquireError<E> {
    OutOfMemory,
    Read(E),
}

impl<E: std::fmt::Display> std::fmt::Display for AcquireError<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AcquireError::OutOfMemory => f.write_str("OutOfMemory"),
            AcquireError::Read(e) => write!(f, "{e}"),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for AcquireError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            AcquireError::Read(e) => Some(e),
            AcquireError::OutOfMemory => None,
        }
    }
}

/// The loader owns each tail allocation until all books, scratch and tables
/// are ready. On error every earlier piece is released (owned locals drop;
/// a scratch that was already carved is freed through `free_scratch`).
///
/// Upstream: `dflash_load_owner.zig:5  pub fn acquire`.
///
/// # Errors
/// [`AcquireError::OutOfMemory`] from an allocation,
/// [`AcquireError::Read`] from a book read or the scratch carve.
pub fn acquire<Dr, Ctx>(
    dr: &mut Dr,
    ctx: &mut Ctx,
    n: Sizes,
) -> Result<(), AcquireError<Ctx::Error>>
where
    Dr: TailOwner,
    Ctx: TailOps<Dr>,
{
    let mut heap = HeapAlloc;
    acquire_with(&mut heap, dr, ctx, n)
}

/// [`acquire`] with an explicit allocation seam.
///
/// # Errors
/// As [`acquire`].
pub fn acquire_with<A, Dr, Ctx>(
    alloc: &mut A,
    dr: &mut Dr,
    ctx: &mut Ctx,
    n: Sizes,
) -> Result<(), AcquireError<Ctx::Error>>
where
    A: TailAlloc,
    Dr: TailOwner,
    Ctx: TailOps<Dr>,
{
    let mut pred = alloc.alloc::<u16>(n.book).map_err(|_| AcquireError::OutOfMemory)?;
    ctx.read_book(0, &mut pred).map_err(AcquireError::Read)?;
    let mut succ = alloc.alloc::<u16>(n.book).map_err(|_| AcquireError::OutOfMemory)?;
    ctx.read_book(1, &mut succ).map_err(AcquireError::Read)?;
    ctx.scratch(dr).map_err(AcquireError::Read)?;
    macro_rules! tail {
        ($n:expr, $t:ty) => {
            match alloc.alloc::<$t>($n) {
                Ok(v) => v,
                Err(_) => {
                    ctx.free_scratch(dr);
                    return Err(AcquireError::OutOfMemory);
                }
            }
        };
    }
    let h_cpos = tail!(n.ctx, i64);
    let h_crings = tail!(n.ctx, u64);
    let cand = tail!(n.cand, i32);
    let gh = tail!(n.hidden, f32);
    *dr.pred_mut() = pred;
    *dr.succ_mut() = succ;
    *dr.h_cpos_mut() = h_cpos;
    *dr.h_crings_mut() = h_crings;
    *dr.cand_mut() = cand;
    *dr.gh_mut() = gh;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_malformed_drafter_header_is_refused_with_an_error_and_a_range_past_the_data_is_refused() {
        // upstream dflash_load.zig:294
        let bad = [
            "[]",
            "{\"a\":1}",
            "{\"a\":{\"shape\":[1],\"data_offsets\":[0,2]}}",
            "{\"a\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[0]}}",
            "{\"a\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[4,2]}}",
            "{\"a\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[0.0,2]}}",
            "{\"a\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[0,999999]}}",
        ];
        for json in bad {
            assert_eq!(
                add_entries(json, 4).err(),
                Some(LoadError::BadSafetensors),
                "{json}"
            );
        }
        let json = "{\"a\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[0,4]}}";
        let ents = add_entries(json, 4).unwrap();
        assert_eq!(
            Ent {
                off: 8 + json.len() as u64,
                n: 4
            },
            ents["a"]
        );
        assert_eq!(
            add_entries(
                "{\"f\":{\"dtype\":\"F16\",\"shape\":[2],\"data_offsets\":[0,4]}}",
                4
            )
            .err(),
            Some(LoadError::DrafterNotBf16)
        );
    }

    #[test]
    fn glm_embedding_dflash_refuses_a_small_target_before_checkpoint_io() {
        // upstream dflash_load.zig:321
        assert_eq!(
            load_precheck(128, "missing-dflash-small-target", 0, 1, 0, false),
            Err(LoadError::TargetVocab)
        );
        assert_eq!(
            load_precheck(154880, "missing-dflash-valid-target", 0, 1, 0, false),
            Err(LoadError::FileNotFound)
        );
    }

    #[test]
    fn check_config_accepts_the_matching_dflash_config_and_refuses_another_shape() {
        // port-added: exercises check_config's success/NotDFlash2/refusal paths.
        let dir = std::env::temp_dir().join(format!("tf-dflash-cfg-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("config.json");
        let good = r#"{"hidden_size":4096,"num_hidden_layers":5,"num_attention_heads":32,"num_key_value_heads":8,"intermediate_size":12288,"vocab_size":154880,"dflash_config":{"block_size":8,"mask_token_id":154856,"selector_top_k":16,"selector_rank":256,"conv_kernel_size":2,"conv_group_size":16,"target_layer_ids":[5,14,24,33,42]}}"#;
        std::fs::write(&path, good).unwrap();
        let dir_s = dir.to_str().unwrap();
        assert_eq!(check_config(dir_s), Ok(()));
        std::fs::write(&path, "{}").unwrap();
        assert_eq!(check_config(dir_s), Err(LoadError::NotDFlash2));
        std::fs::write(&path, good.replace("\"block_size\":8", "\"block_size\":16")).unwrap();
        assert_eq!(
            check_config(dir_s),
            Err(LoadError::DrafterConfigUnexpected)
        );
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_dir(&dir);
    }

    use std::cell::RefCell;
    use std::rc::Rc;

    #[derive(Default)]
    struct Resources {
        pred: Vec<u16>,
        succ: Vec<u16>,
        scratch: Vec<u8>,
        h_cpos: Vec<i64>,
        h_crings: Vec<u64>,
        cand: Vec<i32>,
        gh: Vec<f32>,
    }

    impl TailOwner for Resources {
        fn pred_mut(&mut self) -> &mut Vec<u16> {
            &mut self.pred
        }
        fn succ_mut(&mut self) -> &mut Vec<u16> {
            &mut self.succ
        }
        fn h_cpos_mut(&mut self) -> &mut Vec<i64> {
            &mut self.h_cpos
        }
        fn h_crings_mut(&mut self) -> &mut Vec<u64> {
            &mut self.h_crings
        }
        fn cand_mut(&mut self) -> &mut Vec<i32> {
            &mut self.cand
        }
        fn gh_mut(&mut self) -> &mut Vec<f32> {
            &mut self.gh
        }
    }

    #[derive(Default)]
    struct FailState {
        fail_index: Option<usize>,
        calls: usize,
    }

    impl FailState {
        fn alloc<T: Clone + Default>(&mut self, n: usize) -> Result<Vec<T>, AllocError> {
            let index = self.calls;
            self.calls += 1;
            if self.fail_index == Some(index) {
                return Err(AllocError);
            }
            Ok(vec![T::default(); n])
        }
    }

    #[derive(Clone)]
    struct SharedAlloc(Rc<RefCell<FailState>>);

    impl TailAlloc for SharedAlloc {
        fn alloc<T: Clone + Default>(&mut self, n: usize) -> Result<Vec<T>, AllocError> {
            self.0.borrow_mut().alloc::<T>(n)
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum OpsError {
        BadBook,
        OutOfMemory,
    }

    impl std::fmt::Display for OpsError {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str(match self {
                OpsError::BadBook => "BadBook",
                OpsError::OutOfMemory => "OutOfMemory",
            })
        }
    }

    impl std::error::Error for OpsError {}

    struct Ops {
        fail_read: Option<usize>,
        shared: Rc<RefCell<FailState>>,
        free_calls: usize,
    }

    impl TailOps<Resources> for Ops {
        type Error = OpsError;

        fn read_book(&mut self, which: usize, dst: &mut [u16]) -> Result<(), OpsError> {
            if self.fail_read == Some(which) {
                return Err(OpsError::BadBook);
            }
            dst.fill(7);
            Ok(())
        }

        fn scratch(&mut self, dr: &mut Resources) -> Result<(), OpsError> {
            dr.scratch = self
                .shared
                .borrow_mut()
                .alloc::<u8>(64)
                .map_err(|_| OpsError::OutOfMemory)?;
            Ok(())
        }

        fn free_scratch(&mut self, dr: &mut Resources) {
            self.free_calls += 1;
            let _ = std::mem::take(&mut dr.scratch);
        }
    }

    fn release(r: &mut Resources) {
        let _ = std::mem::take(&mut r.pred);
        let _ = std::mem::take(&mut r.succ);
        let _ = std::mem::take(&mut r.scratch);
        let _ = std::mem::take(&mut r.h_cpos);
        let _ = std::mem::take(&mut r.h_crings);
        let _ = std::mem::take(&mut r.cand);
        let _ = std::mem::take(&mut r.gh);
    }

    /// Mirrors `zig/glm_dflash_host.zig:82  fn attempt`: the seven allocations
    /// are pred, succ, scratch (in Ops), h_cpos, h_crings, cand, gh.
    /// Labelled adaptation: Rust allocations are owned locals dropped on
    /// error, so cleanup is observed through empty owner fields and
    /// `free_scratch` counts instead of Zig's FailingAllocator byte counters.
    fn attempt(fail_index: usize, fail_read: Option<usize>) {
        let shared = Rc::new(RefCell::new(FailState {
            fail_index: if fail_index == 99 {
                None
            } else {
                Some(fail_index)
            },
            calls: 0,
        }));
        let mut alloc = SharedAlloc(shared.clone());
        let mut r = Resources::default();
        let mut o = Ops {
            fail_read,
            shared,
            free_calls: 0,
        };
        let n = Sizes {
            book: 16,
            ctx: 8,
            cand: 32,
            hidden: 16,
        };
        match acquire_with(&mut alloc, &mut r, &mut o, n) {
            Ok(()) => {
                assert!(fail_index >= 7 && fail_read.is_none());
                assert_eq!(16, r.pred.len());
                assert!(r.pred.iter().all(|&v| v == 7));
                assert_eq!(16, r.succ.len());
                assert!(r.succ.iter().all(|&v| v == 7));
                assert_eq!(64, r.scratch.len());
                assert_eq!(8, r.h_cpos.len());
                assert_eq!(8, r.h_crings.len());
                assert_eq!(32, r.cand.len());
                assert_eq!(16, r.gh.len());
                assert_eq!(0, o.free_calls);
                release(&mut r);
                assert!(r.pred.is_empty() && r.succ.is_empty() && r.scratch.is_empty());
                assert!(r.h_cpos.is_empty() && r.h_crings.is_empty());
                assert!(r.cand.is_empty() && r.gh.is_empty());
            }
            Err(err) => {
                assert!(
                    matches!(
                        err,
                        AcquireError::OutOfMemory
                            | AcquireError::Read(OpsError::OutOfMemory)
                            | AcquireError::Read(OpsError::BadBook)
                    ),
                    "{err:?}"
                );
                assert!(r.pred.is_empty() && r.succ.is_empty() && r.scratch.is_empty());
                assert!(r.h_cpos.is_empty() && r.h_crings.is_empty());
                assert!(r.cand.is_empty() && r.gh.is_empty());
                // scratch was carved exactly when allocation 2 succeeded and a
                // later one failed; it must have been freed through Ops.
                let carved = (3..7).contains(&fail_index);
                assert_eq!(if carved { 1 } else { 0 }, o.free_calls);
            }
        }
    }

    /// Mirrors `zig/glm_dflash_host.zig:105  test "glm dflash: every
    /// allocation failure releases earlier tail resources"`.
    #[test]
    fn glm_dflash_every_allocation_failure_releases_earlier_tail_resources() {
        for i in 0..8 {
            attempt(i, None);
        }
    }

    /// Mirrors `zig/glm_dflash_host.zig:109  test "glm dflash: either book
    /// read failure releases its allocated storage"`.
    #[test]
    fn glm_dflash_either_book_read_failure_releases_its_allocated_storage() {
        attempt(99, Some(0));
        attempt(99, Some(1));
    }

    struct DrafterOps;

    impl TailOps<Drafter> for DrafterOps {
        type Error = ();

        fn read_book(&mut self, which: usize, dst: &mut [u16]) -> Result<(), ()> {
            dst.fill(if which == 0 { 0x1111 } else { 0x2222 });
            Ok(())
        }

        fn scratch(&mut self, _dr: &mut Drafter) -> Result<(), ()> {
            Ok(())
        }

        fn free_scratch(&mut self, _dr: &mut Drafter) {}
    }

    /// Port-added: the production `acquire` path over the real `Drafter`
    /// host tables and the checked `HeapAlloc`.
    #[test]
    fn acquire_fills_the_drafter_tail_tables_through_the_default_heap_alloc() {
        let mut dr = Drafter {
            world: 1,
            temp: 1.0,
            knobs: crate::dflash::Knobs::default(),
            cand: Vec::new(),
            gh: Vec::new(),
            pred: Vec::new(),
            succ: Vec::new(),
            h_cpos: Vec::new(),
            h_crings: Vec::new(),
        };
        let mut ops = DrafterOps;
        acquire(
            &mut dr,
            &mut ops,
            Sizes {
                book: 4,
                ctx: 3,
                cand: 5,
                hidden: 2,
            },
        )
        .unwrap();
        assert_eq!(vec![0x1111u16; 4], dr.pred);
        assert_eq!(vec![0x2222u16; 4], dr.succ);
        assert_eq!(vec![0i64; 3], dr.h_cpos);
        assert_eq!(vec![0u64; 3], dr.h_crings);
        assert_eq!(vec![0i32; 5], dr.cand);
        assert_eq!(vec![0f32; 2], dr.gh);
    }
}
