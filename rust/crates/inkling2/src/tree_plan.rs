//! Pure host launch shapes, ABI structs, and FP64 references for Inkling 2
//! Mini tree conv and compaction.
//!
//! Port of `zig/src/families/inkling2/metal/tree_plan.zig` (146 lines).

pub const HIDDEN: usize = 2304;
pub const VISIT_SLOTS: usize = 48;
pub const KV_HEADS: usize = 8;
pub const HEAD_DIM: usize = 128;
pub const CONV_STATES: usize = 4;
pub const WINDOW_ROWS: usize = 16;
pub const CONV_WIDTHS: [usize; CONV_STATES] = [1024, 1024, 2304, 2304];
pub const CONV_ROW_VALUES: usize = 1024 + 1024 + 2304 + 2304;

/// Upstream: `tree_plan.zig:13  pub const ConvTreeArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ConvTreeArgs {
    pub rows: u32,
    pub channels: u32,
}

/// Upstream: `tree_plan.zig:14  pub const KeepKvArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KeepKvArgs {
    pub key_at: [u64; VISIT_SLOTS],
    pub value_at: [u64; VISIT_SLOTS],
    pub rings: [u32; VISIT_SLOTS],
    pub start: u32,
    pub path_len: u32,
    pub path: [u32; WINDOW_ROWS],
}

/// Upstream: `tree_plan.zig:22  pub const KeepConvArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KeepConvArgs {
    pub src: [u32; 3],
    pub tap_rows: u32,
}

// The ABI sizes the kernels read (upstream's comptime block, tree_plan.zig:24).
const _: () = assert!(
    std::mem::size_of::<ConvTreeArgs>() == 8
        && std::mem::size_of::<KeepKvArgs>() == 1032
        && std::mem::size_of::<KeepConvArgs>() == 16,
    "Inkling tree ABI drift"
);

/// A tree kernel.
///
/// Upstream: `tree_plan.zig:29  pub const Kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    ConvStaticTree,
    ConvDynamicTree,
    KeepKv,
    KeepConv,
}

impl Kind {
    /// The kernel's exported symbol.
    ///
    /// Upstream: `tree_plan.zig:35  pub fn symbol`.
    pub fn symbol(self) -> &'static str {
        match self {
            Kind::ConvStaticTree => "tf_ink2_conv_static_tree",
            Kind::ConvDynamicTree => "tf_ink2_conv_dynamic_tree",
            Kind::KeepKv => "tf_ink2_keep_kv",
            Kind::KeepConv => "tf_ink2_keep_conv",
        }
    }

    /// The kernel's label.
    ///
    /// Upstream: `tree_plan.zig:44  pub fn label`.
    pub fn label(self) -> &'static str {
        match self {
            Kind::ConvStaticTree => "metal inkling2 tree conv_static tf_ink2_conv_static_tree",
            Kind::ConvDynamicTree => "metal inkling2 tree conv_dynamic tf_ink2_conv_dynamic_tree",
            Kind::KeepKv => "metal inkling2 tree keep_kv tf_ink2_keep_kv",
            Kind::KeepConv => "metal inkling2 tree keep_conv tf_ink2_keep_conv",
        }
    }
}

/// `v` rounded to bf16 and read back as f64: nearest, ties to even, NaN kept.
///
/// Upstream: `tree_plan.zig:54  pub fn roundBf16`.
pub fn round_bf16(v: f64) -> f64 {
    let x = v as f32;
    let bits = x.to_bits();
    let rounded: u16 = if x.is_nan() {
        ((bits >> 16) | 0x40) as u16
    } else {
        (bits.wrapping_add(0x7fff).wrapping_add((bits >> 16) & 1) >> 16) as u16
    };
    f64::from(f32::from_bits(u32::from(rounded) << 16))
}

/// One output of the static tree convolution, in FP64.
///
/// Upstream: `tree_plan.zig:65  pub fn convStaticTree`.
#[allow(clippy::too_many_arguments)] // mirrors upstream's index facts
pub fn conv_static_tree(
    taps: &[f32],
    weight: &[f32],
    src: &[u32],
    channels: usize,
    r: usize,
    c: usize,
) -> f64 {
    let mut sum = f64::from(taps[src[r * 4 + 3] as usize * channels + c]);
    for tap in 0..4 {
        sum += f64::from(weight[c * 4 + tap])
            * f64::from(taps[src[r * 4 + tap] as usize * channels + c]);
    }
    sum / 5.0f64.sqrt()
}

/// One output of the dynamic tree convolution, in FP64.
///
/// Upstream: `tree_plan.zig:71  pub fn convDynamicTree`.
#[allow(clippy::too_many_arguments)] // mirrors upstream's index facts
pub fn conv_dynamic_tree(
    taps: &[f32],
    input: &[f32],
    static_w: &[f32],
    projection: &[f32],
    src: &[u32],
    channels: usize,
    r: usize,
    c: usize,
) -> f64 {
    let mut sum = f64::from(taps[src[r * 4 + 3] as usize * channels + c]);
    for lag in 0..4 {
        let mut dot: f64 = 0.0;
        for d in 0..HIDDEN {
            dot += f64::from(projection[(4 * (c / 128) + lag) * HIDDEN + d])
                * f64::from(input[r * HIDDEN + d]);
        }
        let w = f64::from(static_w[lag * channels + c]) + round_bf16(dot);
        sum += w * f64::from(taps[src[r * 4 + 3 - lag] as usize * channels + c]);
    }
    sum / 3.0
}

/// Fills each row's depth from its parent, refusing a row whose parent is not
/// an earlier row.
///
/// Upstream: `tree_plan.zig:82  pub fn validateParents`.
///
/// # Errors
/// [`Error::BadParents`] for an empty or too-long tree, a missing -1 root, or
/// a parent that is not earlier.
pub fn validate_parents(parents: &[i32], depths_out: &mut [u32]) -> Result<(), Error> {
    if parents.is_empty() || parents.len() > WINDOW_ROWS || depths_out.len() != parents.len() {
        return Err(Error::BadParents);
    }
    if parents[0] != -1 {
        return Err(Error::BadParents);
    }
    depths_out[0] = 0;
    for (r, &p) in parents.iter().enumerate().skip(1) {
        if p < 0 || p as usize >= r {
            return Err(Error::BadParents);
        }
        depths_out[r] = depths_out[p as usize] + 1;
    }
    Ok(())
}

/// Whether every row's parent is the row before it.
///
/// Upstream: `tree_plan.zig:92  pub fn isChain`.
pub fn is_chain(parents: &[i32]) -> bool {
    for (r, &p) in parents.iter().enumerate() {
        if p != r as i32 - 1 {
            return false;
        }
    }
    true
}

/// Whether a keep path is the tree's (or, with no parents, the identity's).
///
/// Upstream: `tree_plan.zig:97  pub fn validateKeepPath`.
///
/// # Errors
/// [`Error::UnsupportedInklingWindow`] for an empty path, one past the rows,
/// one not starting at row 0, or one whose rows do not follow the parents.
pub fn validate_keep_path(rows: usize, parents: Option<&[i32]>, path: &[u32]) -> Result<(), Error> {
    if path.is_empty() || path.len() > rows || path[0] != 0 {
        return Err(Error::UnsupportedInklingWindow);
    }
    for (j, &r) in path.iter().enumerate().skip(1) {
        let r = r as usize;
        if r >= rows {
            return Err(Error::UnsupportedInklingWindow);
        }
        match parents {
            Some(ps) => {
                if ps[r] != path[j - 1] as i32 {
                    return Err(Error::UnsupportedInklingWindow);
                }
            }
            None => {
                if r != j {
                    return Err(Error::UnsupportedInklingWindow);
                }
            }
        }
    }
    Ok(())
}

/// Each row's four tap sources: its own row, then its ancestors, then the
/// history ring.
///
/// Upstream: `tree_plan.zig:107  pub fn buildConvSrc`.
pub fn build_conv_src(parents: &[i32], out: &mut [u32]) {
    debug_assert!(out.len() == parents.len() * 4);
    for r in 0..parents.len() {
        let mut at: i32 = r as i32;
        let mut hist: u32 = 2;
        for back in 0..4 {
            let tap = 3 - back;
            if at >= 0 {
                out[r * 4 + tap] = 3 + at as u32;
                at = parents[at as usize];
            } else {
                out[r * 4 + tap] = hist;
                hist = hist.saturating_sub(1);
            }
        }
    }
}

/// Each row's path back to its root, padded to the window width.
///
/// Upstream: `tree_plan.zig:125  pub fn buildTreePaths`.
pub fn build_tree_paths(parents: &[i32], depths: &[u32], out: &mut [u32]) {
    debug_assert!(depths.len() == parents.len() && out.len() == parents.len() * WINDOW_ROWS);
    out.fill(0);
    for r in 0..parents.len() {
        let mut at: usize = r;
        let mut k: usize = depths[r] as usize + 1;
        while k > 0 {
            k -= 1;
            out[r * WINDOW_ROWS + k] = at as u32;
            if k > 0 {
                at = parents[at] as usize;
            }
        }
    }
}

/// The three history-ring sources of a kept path.
///
/// Upstream: `tree_plan.zig:139  pub fn convHistorySrc`.
pub fn conv_history_src(path: &[u32]) -> [u32; 3] {
    debug_assert!(!path.is_empty());
    match path.len() {
        1 => [1, 2, 3 + path[0]],
        2 => [2, 3 + path[0], 3 + path[1]],
        n => [3 + path[n - 3], 3 + path[n - 2], 3 + path[n - 1]],
    }
}

/// The tree plan's refusals (upstream's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadParents,
    UnsupportedInklingWindow,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadParents => "BadParents",
            Error::UnsupportedInklingWindow => "UnsupportedInklingWindow",
        })
    }
}

impl std::error::Error for Error {}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walks for this file; these pin the bf16 rounding, the
    /// tree validators and the reference geometry.
    #[test]
    fn bf16_rounds_to_nearest_even_and_keeps_nan() {
        assert_eq!(round_bf16(1.0), 1.0);
        assert_eq!(round_bf16(0.0), 0.0);
        // exact ties: 0x3f808000 goes to the even 0x3f80, 0x3f818000 to 0x3f82
        assert_eq!(
            round_bf16(f64::from(f32::from_bits(0x3f80_8000))),
            f64::from(f32::from_bits(0x3f80_0000))
        );
        assert_eq!(
            round_bf16(f64::from(f32::from_bits(0x3f81_8000))),
            f64::from(f32::from_bits(0x3f82_0000))
        );
        assert!(round_bf16(f64::NAN).is_nan());
        // 0.1's f32 nearest rounds to the same bf16 as its top half
        let x = 0.1f32;
        assert_eq!(
            round_bf16(f64::from(x)),
            f64::from(f32::from_bits(
                (x.to_bits() + 0x7fff + ((x.to_bits() >> 16) & 1)) & 0xffff_0000
            ))
        );
    }

    #[test]
    fn parents_validate_to_depths_and_chains() {
        let mut depths = [0u32; 4];
        validate_parents(&[-1, 0, 1, 2], &mut depths).expect("a chain");
        assert_eq!(depths, [0, 1, 2, 3]);
        let mut depths = [0u32; 3];
        validate_parents(&[-1, 0, 0], &mut depths).expect("a fork");
        assert_eq!(depths, [0, 1, 1]);
        for bad in [
            &[][..],
            &[0][..],
            &[-1, 1][..],
            &[-1, -2][..],
            &[-1, 0, 2][..],
        ] {
            let mut d = vec![0u32; bad.len()];
            assert_eq!(
                validate_parents(bad, &mut d),
                Err(Error::BadParents),
                "{bad:?}"
            );
        }
        let long = [0i32; WINDOW_ROWS + 1];
        let mut d = [0u32; WINDOW_ROWS + 1];
        assert_eq!(validate_parents(&long, &mut d), Err(Error::BadParents));
        assert!(is_chain(&[-1, 0, 1, 2]));
        assert!(!is_chain(&[-1, 0, 0]));
    }

    #[test]
    fn keep_paths_follow_the_tree_or_the_identity() {
        validate_keep_path(4, None, &[0, 1, 2]).expect("identity");
        validate_keep_path(4, Some(&[-1, 0, 1, 2]), &[0, 1, 2]).expect("a tree path");
        for (rows, parents, path) in [
            (4, None, &[1][..]),
            (4, None, &[0, 2][..]),
            (4, None, &[0, 1, 2, 3, 4][..]),
            (4, Some(&[-1i32, 0, 1, 2][..]), &[0, 2][..]),
        ] {
            assert_eq!(
                validate_keep_path(rows, parents, path),
                Err(Error::UnsupportedInklingWindow),
                "{path:?}"
            );
        }
    }

    #[test]
    fn conv_sources_climb_the_tree_then_the_history_ring() {
        let parents = [-1i32, 0, 1];
        let mut out = [0u32; 12];
        build_conv_src(&parents, &mut out);
        assert_eq!(&out[0..4], &[0, 1, 2, 3]);
        assert_eq!(&out[4..8], &[1, 2, 3, 4]);
        assert_eq!(&out[8..12], &[2, 3, 4, 5]);
        let mut paths = [0u32; 3 * WINDOW_ROWS];
        build_tree_paths(&parents, &[0, 1, 2], &mut paths);
        assert_eq!(paths[0], 0);
        assert_eq!(&paths[WINDOW_ROWS..WINDOW_ROWS + 2], &[0, 1]);
        assert_eq!(&paths[2 * WINDOW_ROWS..2 * WINDOW_ROWS + 3], &[0, 1, 2]);
    }

    #[test]
    fn history_sources_are_the_last_three_path_rows() {
        assert_eq!(conv_history_src(&[5]), [1, 2, 8]);
        assert_eq!(conv_history_src(&[5, 6]), [2, 8, 9]);
        assert_eq!(conv_history_src(&[1, 2, 3, 4]), [5, 6, 7]);
    }

    #[test]
    fn the_static_conv_reference_sums_taps_over_sqrt_five() {
        let taps = [1.0f32, 2.0, 3.0, 4.0];
        let weight = [0.25f32; 4];
        let src = [0u32, 1, 2, 3];
        let got = conv_static_tree(&taps, &weight, &src, 1, 0, 0);
        let want = (4.0 + 0.25 * (1.0 + 2.0 + 3.0 + 4.0)) / 5.0f64.sqrt();
        assert!((got - want).abs() < 1e-12);
    }

    #[test]
    fn the_dynamic_conv_reference_reads_the_projection_and_static_weights() {
        let taps = [1.0f32; 4];
        let input = vec![0.0f32; HIDDEN];
        let static_w = [1.0f32; 4];
        let projection = vec![0.0f32; 4 * HIDDEN];
        let src = [0u32; 4];
        let got = conv_dynamic_tree(&taps, &input, &static_w, &projection, &src, 1, 0, 0);
        // a zero input: the four static weights times the same tap, over 3
        assert!((got - 5.0 / 3.0).abs() < 1e-12);
    }

    #[test]
    fn kind_names_its_symbol_and_label() {
        for k in [
            Kind::ConvStaticTree,
            Kind::ConvDynamicTree,
            Kind::KeepKv,
            Kind::KeepConv,
        ] {
            assert!(k.symbol().starts_with("tf_ink2_"));
            assert!(k.label().contains(k.symbol()));
        }
        assert_eq!(CONV_ROW_VALUES, 1024 + 1024 + 2304 + 2304);
    }
}
