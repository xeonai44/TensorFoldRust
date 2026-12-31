//! Validate an EXL3 projection before the dry run can allocate or upload
//! anything.
//!
//! Port of `zig/src/families/qwen3_5/cuda_exl3_admit.zig` (49 lines):
//! `MUL1_MAGIC`/`MCG_MAGIC` (`:5`–`:6`), `Group` (`:12`), `group` (`:14`) and
//! `denseGroup` (`:45`), with all six live walks of
//! `cuda_exl3_loader_test.zig` (`:32`, `:50`, `:61` minus its allocator-failure
//! loop, `:107`, `:121`, `:151`) and `cuda_exl3_admission_test.zig` (already
//! mirrored on `cuda_geometry.rs`). The real mapped safetensors images are
//! synthesized in a temp directory by the safe test-local writer over
//! `checkpoint_fixture`, so no fixture file is copied and `cmp` is not
//! applicable.
//!
//! Labelled adaptations: the checkpoint's `Tensor` is borrowed (`Group<'_>`),
//! `ck.get`'s `CheckpointError` is kept in [`AdmitError::Checkpoint`] instead
//! of Zig's flat error set, `numel` is a checked shape product, and the
//! allocator-failure walk (`cuda_exl3_loader_test.zig:61`'s
//! `FailingAllocator` loop) is excluded as allocator-failure-only. The
//! loader/dry-run/device upload (`cuda_exl3_weights.zig`) stays a device gap.

use std::fmt;

use tensorfold_core::checkpoint::{Checkpoint, CheckpointError};
use tensorfold_core::safetensors::{DType, Tensor};
use tensorfold_cuda::exl3::{self, Codebook};

/// `.mul1` marker magic (`cuda_exl3_admit.zig:5`).
pub const MUL1_MAGIC: u32 = 0x83DCD12D;
/// `.mcg` marker magic (`cuda_exl3_admit.zig:6`).
pub const MCG_MAGIC: u32 = 0xCBAC1FED;

/// Why an EXL3 projection was refused before upload.
#[derive(Debug)]
pub enum AdmitError {
    /// `ck.get` refused (missing tensor, bad safetensors, ...).
    Checkpoint(CheckpointError),
    /// `error.UnexpectedTensor`: widths/tensor dtypes/shapes.
    UnexpectedTensor,
    /// `error.UnsupportedQwenQuantization`: width bounds, marker, codebook
    /// or a dense shape with no compiled linear variant.
    UnsupportedQwenQuantization,
}

impl fmt::Display for AdmitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AdmitError::Checkpoint(e) => write!(f, "{e}"),
            AdmitError::UnexpectedTensor => f.write_str("UnexpectedTensor"),
            AdmitError::UnsupportedQwenQuantization => f.write_str("UnsupportedQwenQuantization"),
        }
    }
}

impl std::error::Error for AdmitError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            AdmitError::Checkpoint(e) => Some(e),
            _ => None,
        }
    }
}

impl From<CheckpointError> for AdmitError {
    fn from(e: CheckpointError) -> Self {
        AdmitError::Checkpoint(e)
    }
}

/// One EXL3 group's tensors: trellis `[k/16][n/16][16*bits]` i16, a mul1/mcg
/// marker, fp16 suh `[k]` and svh `[n]`.
///
/// Upstream: `cuda_exl3_admit.zig:12  pub const Group`.
#[derive(Clone, Debug)]
pub struct Group<'a> {
    pub trellis: Tensor<'a>,
    pub suh: Tensor<'a>,
    pub svh: Tensor<'a>,
    pub halves: u32,
    pub codebook: Codebook,
}

/// `marker.numel() == 1` and its back-to-back four bytes equal `magic`.
fn marker_matches(marker: &Tensor<'_>, magic: u32) -> bool {
    let numel = marker
        .shape
        .iter()
        .try_fold(1_usize, |acc, &dim| acc.checked_mul(dim));
    (marker.dtype == DType::I32 || marker.dtype == DType::U32)
        && numel == Some(1)
        && marker.data.len() == 4
        && u32::from_le_bytes([
            marker.data[0],
            marker.data[1],
            marker.data[2],
            marker.data[3],
        ]) == magic
}

/// Upstream: `cuda_exl3_admit.zig:14  pub fn group`.
///
/// # Errors
/// [`AdmitError::UnexpectedTensor`] for zero/unaligned/oversized widths or a
/// wrong trellis/suh/svh dtype or shape; [`AdmitError::UnsupportedQwenQuantization`]
/// for a half count outside 2..=16, both or neither marker, or an ill-typed or
/// wrong-magic marker; [`AdmitError::Checkpoint`] when `ck.get` refuses.
pub fn group<'a>(
    ck: &'a Checkpoint,
    base: &str,
    n: usize,
    k: usize,
) -> Result<Group<'a>, AdmitError> {
    if n == 0
        || k == 0
        || n % 128 != 0
        || k % 128 != 0
        || n > u32::MAX as usize
        || k > u32::MAX as usize
    {
        return Err(AdmitError::UnexpectedTensor);
    }
    let trellis_name = format!("{base}.trellis");
    let t = ck.get(&trellis_name)?;
    if t.dtype != DType::I16
        || t.rank() != 3
        || t.shape[0] != k / 16
        || t.shape[1] != n / 16
        || t.shape[2] % 8 != 0
    {
        return Err(AdmitError::UnexpectedTensor);
    }
    let halves = t.shape[2] / 8;
    if !(2..=16).contains(&halves) {
        return Err(AdmitError::UnsupportedQwenQuantization);
    }
    // Accept .mul1 (magic 0x83DCD12D) or .mcg (magic 0xCBAC1FED); exactly one
    // marker tensor per group.
    let mul1_name = format!("{base}.mul1");
    let mcg_name = format!("{base}.mcg");
    if ck.has(&mul1_name) && ck.has(&mcg_name) {
        return Err(AdmitError::UnsupportedQwenQuantization);
    }
    let cb = if ck.has(&mul1_name) {
        let marker = ck.get(&mul1_name)?;
        if !marker_matches(&marker, MUL1_MAGIC) {
            return Err(AdmitError::UnsupportedQwenQuantization);
        }
        Codebook::Mul1
    } else {
        if !ck.has(&mcg_name) {
            return Err(AdmitError::UnsupportedQwenQuantization);
        }
        let marker = ck.get(&mcg_name)?;
        if !marker_matches(&marker, MCG_MAGIC) {
            return Err(AdmitError::UnsupportedQwenQuantization);
        }
        Codebook::Mcg
    };
    let suh = ck.get(&format!("{base}.suh"))?;
    let svh = ck.get(&format!("{base}.svh"))?;
    if !suh.is(DType::F16, &[k]) || !svh.is(DType::F16, &[n]) {
        return Err(AdmitError::UnexpectedTensor);
    }
    Ok(Group {
        trellis: t,
        suh,
        svh,
        halves: halves as u32,
        codebook: cb,
    })
}

/// Dense projections must also have a compiled linear variant.
///
/// Upstream: `cuda_exl3_admit.zig:45  pub fn denseGroup`.
///
/// # Errors
/// [`group`]'s refusals, or [`AdmitError::UnsupportedQwenQuantization`] when
/// `exl3::variant_index(halves, codebook, 4)` is `None`.
pub fn dense_group<'a>(
    ck: &'a Checkpoint,
    base: &str,
    n: usize,
    k: usize,
) -> Result<Group<'a>, AdmitError> {
    let g = group(ck, base, n, k)?;
    if exl3::variant_index(g.halves, g.codebook, 4).is_none() {
        return Err(AdmitError::UnsupportedQwenQuantization);
    }
    Ok(g)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tensorfold_core::checkpoint_fixture::{self, Entry};

    static NEXT: AtomicUsize = AtomicUsize::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new() -> TempDir {
            let id = NEXT.fetch_add(1, Ordering::SeqCst);
            let root = std::env::temp_dir()
                .join(format!("tf-qwen35-exl3-admit-{}-{id}", std::process::id()));
            let _ = std::fs::remove_dir_all(&root);
            std::fs::create_dir_all(&root).expect("temp dir");
            TempDir(root)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn write_entries(dir: &Path, entries: &[Entry<'_>]) {
        checkpoint_fixture::write(&dir.join("model.safetensors"), entries).unwrap();
    }

    /// The test-local writer of `cuda_exl3_loader_test.zig:7-21`: trellis
    /// `[8,8,halves*8]` I16, a `.mul1` marker, F16/F32 suh `[128]`, F16 svh.
    fn write_case(dir: &Path, halves: usize, marker_dtype: &str, scale_dtype: &str) {
        let tn = 8 * 8 * halves * 8 * 2;
        let trellis = vec![0_u8; tn];
        let marker = MUL1_MAGIC.to_le_bytes();
        let (suh_dtype, sn) = if scale_dtype == "F16" {
            ("F16", 256)
        } else {
            ("F32", 512)
        };
        let suh = vec![0_u8; sn];
        let svh = vec![0_u8; 256];
        let entries = [
            Entry {
                name: "p.trellis",
                dtype: "I16",
                shape: &[8, 8, halves * 8],
                bytes: &trellis,
            },
            Entry {
                name: "p.mul1",
                dtype: marker_dtype,
                shape: &[],
                bytes: &marker,
            },
            Entry {
                name: "p.suh",
                dtype: suh_dtype,
                shape: &[128],
                bytes: &suh,
            },
            Entry {
                name: "p.svh",
                dtype: "F16",
                shape: &[128],
                bytes: &svh,
            },
        ];
        write_entries(dir, &entries);
    }

    /// `cuda_exl3_loader_test.zig:88-105`'s `writeMcg`.
    fn write_mcg(dir: &Path, halves: usize, magic: u32) {
        let tn = 8 * 8 * halves * 8 * 2;
        let trellis = vec![0_u8; tn];
        let marker = magic.to_le_bytes();
        let suh = vec![0_u8; 256];
        let svh = vec![0_u8; 256];
        let entries = [
            Entry {
                name: "p.trellis",
                dtype: "I16",
                shape: &[8, 8, halves * 8],
                bytes: &trellis,
            },
            Entry {
                name: "p.mcg",
                dtype: "I32",
                shape: &[],
                bytes: &marker,
            },
            Entry {
                name: "p.suh",
                dtype: "F16",
                shape: &[128],
                bytes: &suh,
            },
            Entry {
                name: "p.svh",
                dtype: "F16",
                shape: &[128],
                bytes: &svh,
            },
        ];
        write_entries(dir, &entries);
    }

    /// `cuda_exl3_loader_test.zig:130-149`'s `writeBoth`.
    fn write_both(dir: &Path, halves: usize) {
        let tn = 8 * 8 * halves * 8 * 2;
        let trellis = vec![0_u8; tn];
        let mul1 = MUL1_MAGIC.to_le_bytes();
        let mcg = MCG_MAGIC.to_le_bytes();
        let suh = vec![0_u8; 256];
        let svh = vec![0_u8; 256];
        let entries = [
            Entry {
                name: "p.trellis",
                dtype: "I16",
                shape: &[8, 8, halves * 8],
                bytes: &trellis,
            },
            Entry {
                name: "p.mul1",
                dtype: "I32",
                shape: &[],
                bytes: &mul1,
            },
            Entry {
                name: "p.mcg",
                dtype: "I32",
                shape: &[],
                bytes: &mcg,
            },
            Entry {
                name: "p.suh",
                dtype: "F16",
                shape: &[128],
                bytes: &suh,
            },
            Entry {
                name: "p.svh",
                dtype: "F16",
                shape: &[128],
                bytes: &svh,
            },
        ];
        write_entries(dir, &entries);
    }

    fn open(dir: &Path) -> Checkpoint {
        Checkpoint::open(dir).unwrap()
    }

    /// Mirrors `cuda_exl3_loader_test.zig:32  test "EXL3 admission: invalid
    /// widths refuse before upload and dense admits only compiled variants"`.
    #[test]
    fn invalid_widths_refuse_before_upload_and_dense_admits_only_compiled_variants() {
        let tmp = TempDir::new();
        for width in [1_usize, 17] {
            write_case(&tmp.0, width, "I32", "F16");
            let ck = open(&tmp.0);
            assert!(matches!(
                group(&ck, "p", 128, 128),
                Err(AdmitError::UnsupportedQwenQuantization)
            ));
        }
        write_case(&tmp.0, 15, "I32", "F16");
        let ck = open(&tmp.0);
        assert_eq!(group(&ck, "p", 128, 128).unwrap().halves, 15);
        assert!(matches!(
            dense_group(&ck, "p", 128, 128),
            Err(AdmitError::UnsupportedQwenQuantization)
        ));
    }

    /// Mirrors `cuda_exl3_loader_test.zig:50  test "EXL3 admission: marker
    /// dtype and scale shape are checked on real mapped tensors"`.
    #[test]
    fn marker_dtype_and_scale_shape_are_checked_on_real_mapped_tensors() {
        let tmp = TempDir::new();
        write_case(&tmp.0, 2, "F32", "F16");
        let ck = open(&tmp.0);
        assert!(matches!(
            group(&ck, "p", 128, 128),
            Err(AdmitError::UnsupportedQwenQuantization)
        ));
    }

    /// Mirrors `cuda_exl3_loader_test.zig:61  test "EXL3 admission: mixed
    /// supported widths and allocator failures stay host owned"` without its
    /// allocator-failure loop (no failing Rust allocator; labelled exclusion).
    #[test]
    fn mixed_supported_widths_admit_and_f32_scale_refuses() {
        let tmp = TempDir::new();
        for width in [2_usize, 3, 8, 13, 14, 16] {
            write_case(&tmp.0, width, "I32", "F16");
            let ck = open(&tmp.0);
            let g = dense_group(&ck, "p", 128, 128).unwrap();
            assert_eq!(g.halves, width as u32);
            assert_eq!(g.codebook, Codebook::Mul1);
        }
        write_case(&tmp.0, 2, "I32", "F32");
        let ck = open(&tmp.0);
        assert!(matches!(
            dense_group(&ck, "p", 128, 128),
            Err(AdmitError::UnexpectedTensor)
        ));
    }

    /// Mirrors `cuda_exl3_loader_test.zig:107  test "EXL3 admission: an
    /// mcg-codebook group admits and reports codebook .mcg"`.
    #[test]
    fn an_mcg_codebook_group_admits_and_reports_codebook_mcg() {
        let tmp = TempDir::new();
        write_mcg(&tmp.0, 16, MCG_MAGIC);
        let ck = open(&tmp.0);
        let g = group(&ck, "p", 128, 128).unwrap();
        assert_eq!(g.codebook, Codebook::Mcg);
        assert_eq!(g.halves, 16);
        dense_group(&ck, "p", 128, 128).unwrap();
    }

    /// Mirrors `cuda_exl3_loader_test.zig:121  test "EXL3 admission: an mcg
    /// marker with the wrong magic is refused"`.
    #[test]
    fn an_mcg_marker_with_the_wrong_magic_is_refused() {
        let tmp = TempDir::new();
        write_mcg(&tmp.0, 16, 0xDEAD_BEEF);
        let ck = open(&tmp.0);
        assert!(matches!(
            group(&ck, "p", 128, 128),
            Err(AdmitError::UnsupportedQwenQuantization)
        ));
    }

    /// Mirrors `cuda_exl3_loader_test.zig:151  test "EXL3 admission: a group
    /// carrying both mul1 and mcg markers is refused"`.
    #[test]
    fn a_group_carrying_both_mul1_and_mcg_markers_is_refused() {
        let tmp = TempDir::new();
        write_both(&tmp.0, 16);
        let ck = open(&tmp.0);
        assert!(matches!(
            group(&ck, "p", 128, 128),
            Err(AdmitError::UnsupportedQwenQuantization)
        ));
    }

    /// Port-added: dimension refusals, trellis rank/shape/dtype, marker
    /// variants, suh/svh shapes and the dense Mcg odd-half refusal.
    #[test]
    fn dimension_trellis_marker_and_scale_refusals_are_host_owned() {
        let empty = Checkpoint::empty();
        for (n, k) in [
            (0, 128),
            (128, 0),
            (127, 128),
            (128, 127),
            (u32::MAX as usize + 1, 128),
            (128, u32::MAX as usize + 1),
        ] {
            assert!(
                matches!(group(&empty, "p", n, k), Err(AdmitError::UnexpectedTensor)),
                "{n}x{k}"
            );
        }
        assert!(matches!(
            group(&empty, "p", 128, 128),
            Err(AdmitError::Checkpoint(CheckpointError::MissingTensor(_)))
        ));

        let tmp = TempDir::new();
        // trellis dtype F16, rank 2 or dims wrong
        let halves = 2_usize;
        let trellis = vec![0_u8; 8 * 8 * halves * 8 * 2];
        let marker = MUL1_MAGIC.to_le_bytes();
        let suh = vec![0_u8; 256];
        let svh = vec![0_u8; 256];
        let bad_trellis = [
            Entry {
                name: "p.trellis",
                dtype: "F16",
                shape: &[8, 8, halves * 8],
                bytes: &trellis,
            },
            Entry {
                name: "p.mul1",
                dtype: "I32",
                shape: &[],
                bytes: &marker,
            },
            Entry {
                name: "p.suh",
                dtype: "F16",
                shape: &[128],
                bytes: &suh,
            },
            Entry {
                name: "p.svh",
                dtype: "F16",
                shape: &[128],
                bytes: &svh,
            },
        ];
        write_entries(&tmp.0, &bad_trellis[..1]);
        let ck = open(&tmp.0);
        assert!(matches!(
            group(&ck, "p", 128, 128),
            Err(AdmitError::UnexpectedTensor)
        ));
        drop(ck);
        let bad_dims = [Entry {
            name: "p.trellis",
            dtype: "I16",
            shape: &[8, 8, 10],
            bytes: &trellis[..8 * 8 * 10 * 2],
        }];
        write_entries(&tmp.0, &bad_dims);
        let ck = open(&tmp.0);
        assert!(matches!(
            group(&ck, "p", 128, 128),
            Err(AdmitError::UnexpectedTensor)
        ));
        drop(ck);
        let cols_trellis = vec![0_u8; 8 * 9 * 16 * 2];
        let bad_cols = [Entry {
            name: "p.trellis",
            dtype: "I16",
            shape: &[8, 9, 16],
            bytes: &cols_trellis[..8 * 9 * 16 * 2],
        }];
        write_entries(&tmp.0, &bad_cols);
        let ck = open(&tmp.0);
        assert!(matches!(
            group(&ck, "p", 128, 128),
            Err(AdmitError::UnexpectedTensor)
        ));
        drop(ck);

        // U32 marker and shape [1] are accepted; wrong magics and missing
        // marker/scale tensors refuse as upstream.
        write_case(&tmp.0, 2, "U32", "F16");
        let ck = open(&tmp.0);
        assert_eq!(group(&ck, "p", 128, 128).unwrap().codebook, Codebook::Mul1);
        drop(ck);

        let marker_u32 = [
            Entry {
                name: "p.trellis",
                dtype: "I16",
                shape: &[8, 8, 16],
                bytes: &trellis,
            },
            Entry {
                name: "p.mul1",
                dtype: "U32",
                shape: &[1],
                bytes: &marker,
            },
            Entry {
                name: "p.suh",
                dtype: "F16",
                shape: &[128],
                bytes: &suh,
            },
            Entry {
                name: "p.svh",
                dtype: "F16",
                shape: &[128],
                bytes: &svh,
            },
        ];
        write_entries(&tmp.0, &marker_u32);
        let ck = open(&tmp.0);
        assert!(group(&ck, "p", 128, 128).is_ok());
        drop(ck);

        let wrong_magic = 0x0102_0304_u32.to_le_bytes();
        let bad_magic = [
            Entry {
                name: "p.trellis",
                dtype: "I16",
                shape: &[8, 8, 16],
                bytes: &trellis,
            },
            Entry {
                name: "p.mul1",
                dtype: "I32",
                shape: &[],
                bytes: &wrong_magic,
            },
            Entry {
                name: "p.suh",
                dtype: "F16",
                shape: &[128],
                bytes: &suh,
            },
            Entry {
                name: "p.svh",
                dtype: "F16",
                shape: &[128],
                bytes: &svh,
            },
        ];
        write_entries(&tmp.0, &bad_magic);
        let ck = open(&tmp.0);
        assert!(matches!(
            group(&ck, "p", 128, 128),
            Err(AdmitError::UnsupportedQwenQuantization)
        ));
        drop(ck);

        let bad_suh_shape = [
            Entry {
                name: "p.trellis",
                dtype: "I16",
                shape: &[8, 8, 16],
                bytes: &trellis,
            },
            Entry {
                name: "p.mul1",
                dtype: "I32",
                shape: &[],
                bytes: &marker,
            },
            Entry {
                name: "p.suh",
                dtype: "F16",
                shape: &[127],
                bytes: &suh[..254],
            },
            Entry {
                name: "p.svh",
                dtype: "F16",
                shape: &[128],
                bytes: &svh,
            },
        ];
        write_entries(&tmp.0, &bad_suh_shape);
        let ck = open(&tmp.0);
        assert!(matches!(
            group(&ck, "p", 128, 128),
            Err(AdmitError::UnexpectedTensor)
        ));
        drop(ck);

        // Mcg with odd halves 15 is admitted by group() but has no compiled
        // dense linear variant at 4 warps (only mul1 has half steps).
        write_mcg(&tmp.0, 15, MCG_MAGIC);
        let ck = open(&tmp.0);
        assert_eq!(group(&ck, "p", 128, 128).unwrap().halves, 15);
        assert!(matches!(
            dense_group(&ck, "p", 128, 128),
            Err(AdmitError::UnsupportedQwenQuantization)
        ));
    }
}
