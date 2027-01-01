//! GLM's threaded NVFP4 expert loader settings and host packing sizes.
//!
//! Port of the host planning portion of `zig/src/families/glm/cuda_load_pack.zig`
//! (454 lines): `default_packers`/`max_packers` (`:11`–`:12`), `wordsOf`
//! (`:18`), `Cut` (`:25`), `staging_bytes` (`:28`), `Staging.per` (`:40`),
//! `packers` (`:67`) and `part` (`:102`), with the block-16 and block-32
//! expert byte formulas from `cuda/experts.zig:481` and
//! `cuda/experts32.zig:126`. The threaded `pack`/`pieces`/`share`/`share32`
//! paths pack device buffers and stay CUDA gaps.
//!
//! Labelled adaptations:
//! - `words_of`, `Staging::per` and `part` use checked arithmetic and return
//!   `LoadPackError::BadNvfp4` / `BadSetting` (or `None` for an invalid
//!   thread share) where upstream's unchecked products could overflow or
//!   divide by zero; valid inputs give the upstream values.
//! - `packers` keeps upstream's `?[]const u8` signature as an injectable
//!   seam; [`packers_from_env`] reads `TF_GLM_LOAD_PACK` through the process
//!   environment.

/// Packers when TF_GLM_LOAD_PACK is unset.
///
/// Upstream: `cuda_load_pack.zig:11  pub const default_packers`.
pub const DEFAULT_PACKERS: usize = 8;
/// Upstream: `cuda_load_pack.zig:12  pub const max_packers`.
pub const MAX_PACKERS: usize = 16;
/// The pinned staging's most bytes.
///
/// Upstream: `cuda_load_pack.zig:28  pub const staging_bytes = 192 << 20`.
pub const STAGING_BYTES: usize = 192 << 20;

/// `Nvfp4Experts`' block-16 geometry (`cuda/experts.zig:358`–`:359`).
const X_COLS: usize = 32;
const X_WORDS: usize = 144;
/// `Nvfp4b32Experts`' block-32 geometry (`cuda/experts32.zig:38`–`:41`).
const Y_COLS: usize = 32;
const Y_PAIR_WORDS: usize = 264;
const Y_BASE_WORDS: usize = 8;

/// Why the loader host helper refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadPackError {
    BadSetting,
    BadNvfp4,
}

impl std::fmt::Display for LoadPackError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            LoadPackError::BadSetting => "BadSetting",
            LoadPackError::BadNvfp4 => "BadNvfp4",
        })
    }
}

impl std::error::Error for LoadPackError {}

/// Layer `index`'s cut: hidden `d`, the rank's `ni` rows from `lo`, `per`
/// scale bytes a matrix, expert `first` on.
///
/// Upstream: `cuda_load_pack.zig:25  pub const Cut`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cut {
    pub index: u32,
    pub d: usize,
    pub ni: usize,
    pub lo: usize,
    pub per: usize,
    pub first: usize,
}

/// Bytes of `count` block-16 NVFP4 experts: `[E][n/32][k/32][parts][144]` int32.
///
/// Upstream: `cuda/experts.zig:481  Nvfp4Experts.bytes`.
fn x_bytes(count: usize, n: usize, k: usize, parts: usize) -> Result<usize, LoadPackError> {
    let mut v = count;
    for factor in [n / X_COLS, k / 32, parts, X_WORDS, 4] {
        v = v.checked_mul(factor).ok_or(LoadPackError::BadNvfp4)?;
    }
    Ok(v)
}

/// int32 of a block-32 column block: each matrix's row bases, then
/// `[k/64][parts][264]`.
///
/// Upstream: `cuda/experts32.zig:131  cbWords`.
fn y_cb_words(k: usize, parts: usize) -> Result<usize, LoadPackError> {
    let groups = (k / 64)
        .checked_mul(Y_PAIR_WORDS)
        .and_then(|v| v.checked_add(Y_BASE_WORDS))
        .ok_or(LoadPackError::BadNvfp4)?;
    groups.checked_mul(parts).ok_or(LoadPackError::BadNvfp4)
}

/// Bytes of `count` block-32 NVFP4 experts, n outputs from k inputs:
/// `[E][n/32]` column blocks of `cbWords(k, parts)` int32.
///
/// Upstream: `cuda/experts32.zig:126  Nvfp4b32Experts.bytes`.
fn y_bytes(count: usize, n: usize, k: usize, parts: usize) -> Result<usize, LoadPackError> {
    let mut v = count
        .checked_mul(n / Y_COLS)
        .ok_or(LoadPackError::BadNvfp4)?;
    v = v
        .checked_mul(y_cb_words(k, parts)?)
        .ok_or(LoadPackError::BadNvfp4)?;
    v.checked_mul(4).ok_or(LoadPackError::BadNvfp4)
}

/// Int32 of an expert's up and down: block 16's, or a csf0_v1 layer's, whose
/// offsets cut by the byte: 64 inputs.
///
/// Upstream: `cuda_load_pack.zig:18  pub fn wordsOf`.
///
/// # Errors
/// [`LoadPackError::BadNvfp4`] on a non-64-multiple csf0 cut or an
/// overflowing size.
pub fn words_of(csf0: bool, lo: usize, ni: usize, d: usize) -> Result<[usize; 2], LoadPackError> {
    if !csf0 {
        let up = x_bytes(1, ni, d, 2)? / 4;
        let down = x_bytes(1, d, ni, 1)? / 4;
        return Ok([up, down]);
    }
    if lo % 64 != 0 || ni % 64 != 0 || d % 64 != 0 {
        return Err(LoadPackError::BadNvfp4);
    }
    let up = y_bytes(1, ni, d, 2)? / 4;
    let down = y_bytes(1, d, ni, 1)? / 4;
    Ok([up, down])
}

/// Pinned staging host sizing: its capacity and the experts a piece holds.
///
/// Upstream: `cuda_load_pack.zig:31  pub const Staging` (host `per` only;
/// the mapped host buffer and GPU copies are device gaps).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Staging {
    pub cap: usize,
}

impl Default for Staging {
    fn default() -> Staging {
        Staging { cap: STAGING_BYTES }
    }
}

impl Staging {
    /// Experts in a piece under `cap`: a multiple of the packers when that
    /// many fit, and at least one.
    ///
    /// Upstream: `cuda_load_pack.zig:40  Staging.per`.
    ///
    /// Labelled: a zero expert size or overflowing multiply is refused by
    /// keeping one expert; a zero `threads` keeps `fit.max(1)` instead of
    /// taking `% 0`.
    #[must_use]
    pub fn per(self, up_len: usize, down_len: usize, threads: usize) -> usize {
        let Some(word_bytes) = up_len.checked_add(down_len).and_then(|v| v.checked_mul(4)) else {
            return 1;
        };
        if word_bytes == 0 {
            return 1;
        }
        let fit = self.cap / word_bytes;
        if threads != 0 && fit >= threads {
            fit - fit % threads
        } else {
            fit.max(1)
        }
    }
}

/// TF_GLM_LOAD_PACK as a packer count: unset for `default_packers`, 1 for
/// the loader's thread alone.
///
/// Upstream: `cuda_load_pack.zig:67  pub fn packers`.
///
/// # Errors
/// [`LoadPackError::BadSetting`] for text that is not a decimal count in
/// `1..=max_packers`.
pub fn packers(value: Option<&str>) -> Result<usize, LoadPackError> {
    let Some(text) = value else {
        return Ok(DEFAULT_PACKERS);
    };
    let Ok(n) = text.parse::<usize>() else {
        return Err(LoadPackError::BadSetting);
    };
    if (1..=MAX_PACKERS).contains(&n) {
        Ok(n)
    } else {
        Err(LoadPackError::BadSetting)
    }
}

/// [`packers`] over the process's `TF_GLM_LOAD_PACK`.
///
/// # Errors
/// [`LoadPackError::BadSetting`] for a malformed or out-of-range setting.
pub fn packers_from_env() -> Result<usize, LoadPackError> {
    let raw = std::env::var("TF_GLM_LOAD_PACK").ok();
    packers(raw.as_deref())
}

/// Thread `t`'s experts of `count` split `n` ways, as `[from, to)`.
///
/// Upstream: `cuda_load_pack.zig:102  fn part`.
///
/// Labelled: `None` when `n == 0`, `t >= n`, or the products overflow.
#[must_use]
pub fn part(count: usize, n: usize, t: usize) -> Option<[usize; 2]> {
    if n == 0 || t >= n {
        return None;
    }
    let from = count.checked_mul(t)? / n;
    let to = count.checked_mul(t + 1)? / n;
    Some([from, to])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrored: `cuda_load_pack.zig:195` `test "TF_GLM_LOAD_PACK: 8 when
    /// unset, the loader alone at 1, a count up to the limit, a refusal for 0,
    /// past it or a word"`.
    #[test]
    fn tf_glm_load_pack_8_when_unset_1_alone_up_to_the_limit_and_refusals() {
        assert_eq!(packers(None), Ok(8));
        assert_eq!(packers(Some("1")), Ok(1));
        assert_eq!(packers(Some("16")), Ok(16));
        for bad in ["0", "17", "eight", ""] {
            assert_eq!(packers(Some(bad)), Err(LoadPackError::BadSetting));
        }
    }

    /// Port-added: `words_of` mirrors the block-16 and csf0_v1 sizing refusals
    /// of `cuda_load_pack.zig:270`'s tail without the device packing.
    #[test]
    fn port_added_words_of_block16_and_csf0_sizes_and_refusals() {
        // Block-16: bi = (n/32)*(k/32)*parts*144 int32.
        assert_eq!(words_of(false, 32, 96, 64), Ok([1728, 864]));
        assert_eq!(words_of(false, 32, 96, 64).unwrap()[0], 3 * 2 * 2 * 144);
        // csf0_v1: (n/32) * parts * (8 + (k/64)*264) int32.
        assert_eq!(words_of(true, 64, 64, 64), Ok([1088, 544]));
        assert_eq!(
            words_of(true, 0, 192, 64),
            Ok([(192 / 32) * 2 * (8 + 264), (64 / 32) * (8 + 3 * 264)])
        );
        assert_eq!(words_of(true, 0, 96, 64), Err(LoadPackError::BadNvfp4));
        assert_eq!(words_of(true, 32, 64, 64), Err(LoadPackError::BadNvfp4));
        assert_eq!(words_of(true, 64, 64, 32), Err(LoadPackError::BadNvfp4));
        assert_eq!(
            words_of(false, 32, 96, 64).unwrap()[0],
            x_bytes(1, 96, 64, 2).unwrap() / 4
        );
        assert_eq!(LoadPackError::BadNvfp4.to_string(), "BadNvfp4");
        assert_eq!(LoadPackError::BadSetting.to_string(), "BadSetting");
    }

    /// Port-added: staging piece sizing follows `Staging.per` (multiple of
    /// packers when that many fit, at least one) and its safe zero guards.
    #[test]
    fn port_added_staging_per_is_a_packer_multiple_when_it_fits_and_at_least_one() {
        let s = Staging::default();
        assert_eq!(s.cap, 192 << 20);
        let up = 2048usize;
        let down = 1024usize;
        let fit = s.cap / ((up + down) * 4);
        assert_eq!(s.per(up, down, 8), fit - fit % 8);
        assert_eq!(s.per(up, down, 16), fit - fit % 16);
        assert_eq!(s.per(up, down, 1), fit);
        // Fewer fit than packers: one expert.
        let huge = Staging { cap: 1024 };
        assert_eq!(huge.per(up, down, 8), 1);
        assert_eq!(huge.per(usize::MAX, 1, 8), 1);
        assert_eq!(huge.per(0, 0, 8), 1);
        let fits_one = Staging { cap: 3 * 4 };
        assert_eq!(fits_one.per(2, 1, 8), 1);
        let fits_three = Staging { cap: 3 * 3 * 4 };
        assert_eq!(fits_three.per(2, 1, 4), 3);
        assert_eq!(fits_three.per(2, 1, 0), 3);
    }

    /// Port-added: `part` splits experts across threads in order and refuses
    /// an empty or out-of-range thread split.
    #[test]
    fn port_added_part_splits_every_expert_once_in_order() {
        assert_eq!(part(5, 3, 0), Some([0, 1]));
        assert_eq!(part(5, 3, 1), Some([1, 3]));
        assert_eq!(part(5, 3, 2), Some([3, 5]));
        for n in 1..=8usize {
            let mut next = 0;
            for t in 0..n {
                let [from, to] = part(36, n, t).unwrap();
                assert_eq!(from, next);
                assert!(from <= to);
                next = to;
            }
            assert_eq!(next, 36);
        }
        assert_eq!(part(5, 0, 0), None);
        assert_eq!(part(5, 3, 3), None);
        assert_eq!(part(usize::MAX, 2, 1), None);
    }
}
