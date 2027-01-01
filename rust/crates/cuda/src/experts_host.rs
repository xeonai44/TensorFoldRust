//! Host-safe refusals of grouped experts before any launch: a format not
//! loaded, an epilogue or option the build does not have, shape and scale
//! checks of the bf16 and mxfp4 formats.
//!
//! Port of the pre-launch checks in `zig/src/cuda/experts.zig` (`Grouped.decode`
//! `:64`, `Grouped.prompt` `:93`, `promptTile` `:122`, `iq2Run` `:131`),
//! `zig/src/cuda/experts_bf16.zig:53` (`Bf16Experts.run`), and
//! `zig/src/cuda/experts_mxfp4.zig:52`/`:89` (`Mxfp4Experts.run`/`checkScales`),
//! plus all four walks of `zig/src/cuda/experts_host_test.zig` (`:9`, `:26`,
//! `:42`, `:56`).
//!
//! Labelled adaptations: device buffer handles become host `u64` addresses
//! (never dereferenced) and each kernel table becomes a loaded-format `bool`
//! mask on [`Grouped`]; a stream is not needed because every refusal returns
//! before it is read. `Ok(())` means the host checks admitted the call — the
//! device launch itself is not performed here.

/// Experts storage formats served by `Grouped`.
/// Upstream: `experts.zig:17  pub const Format`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Affine4,
    Affine3,
    Fp8g,
    Nvfp4,
    Nvfp4Csf0,
    Exl3,
    Iq2xxs,
    Bf16,
    Mxfp4,
}

/// Every format in upstream's declaration order.
pub const FORMATS: [Format; 9] = [
    Format::Affine4,
    Format::Affine3,
    Format::Fp8g,
    Format::Nvfp4,
    Format::Nvfp4Csf0,
    Format::Exl3,
    Format::Iq2xxs,
    Format::Bf16,
    Format::Mxfp4,
];

/// A call's epilogue.
/// Upstream: `experts.zig:49  pub const Epi`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Epi {
    Up,
    DownF32,
    DownBf16,
}

/// One layer's expert tensors as each format's `make()` lays them out.
/// Upstream: `experts.zig:20  pub const Layer`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Layer {
    pub format: Format,
    pub up: u64,
    pub down: u64,
    pub up_scale: u64,
    pub down_scale: u64,
    pub width: usize,
    pub dims: usize,
    pub experts: usize,
    pub limit: f32,
    pub situ: [f32; 2],
    pub after: bool,
    pub relu2: bool,
    pub swiglu: bool,
}

impl Layer {
    /// The fields upstream defaults leave zeroed/false, for this format.
    pub fn new(format: Format) -> Layer {
        Layer {
            format,
            up: 0,
            down: 0,
            up_scale: 0,
            down_scale: 0,
            width: 0,
            dims: 0,
            experts: 0,
            limit: 0.0,
            situ: [0.0, 0.0],
            after: false,
            relu2: false,
            swiglu: false,
        }
    }
}

/// The kernels of every format a family loaded; a layer whose format is not
/// loaded is refused.
/// Upstream: `experts.zig:56  pub const Grouped` (pointer fields become a
/// loaded mask).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Grouped {
    pub exl3: bool,
    pub affine4: bool,
    pub affine3: bool,
    pub fp8g: bool,
    pub nvfp4: bool,
    pub nvfp4_csf0: bool,
    pub iq2xxs: bool,
    pub bf16: bool,
    pub mxfp4: bool,
}

impl Grouped {
    fn loaded(&self, format: Format) -> bool {
        match format {
            Format::Affine4 => self.affine4,
            Format::Affine3 => self.affine3,
            Format::Fp8g => self.fp8g,
            Format::Nvfp4 => self.nvfp4,
            Format::Nvfp4Csf0 => self.nvfp4_csf0,
            Format::Exl3 => self.exl3,
            Format::Iq2xxs => self.iq2xxs,
            Format::Bf16 => self.bf16,
            Format::Mxfp4 => self.mxfp4,
        }
    }
}

/// The pre-launch refusal names (`experts.zig`'s errors).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    FormatNotLoaded,
    EpilogueNotBuilt,
    OptionNotBuilt,
    UnexpectedShape,
    MissingScales,
    Mxfp4ScaleRange,
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let name = match self {
            Refusal::FormatNotLoaded => "FormatNotLoaded",
            Refusal::EpilogueNotBuilt => "EpilogueNotBuilt",
            Refusal::OptionNotBuilt => "OptionNotBuilt",
            Refusal::UnexpectedShape => "UnexpectedShape",
            Refusal::MissingScales => "MissingScales",
            Refusal::Mxfp4ScaleRange => "Mxfp4ScaleRange",
        };
        f.write_str(name)
    }
}

impl std::error::Error for Refusal {}

impl Grouped {
    /// Decode rows: `skip` is an expert or -1. Mirrors the host checks of
    /// `Grouped.decode` (`experts.zig:64`).
    pub fn decode(&self, epi: Epi, l: Layer, skip: i32) -> Result<(), Refusal> {
        if l.after && l.format != Format::Exl3 {
            return Err(Refusal::OptionNotBuilt);
        }
        if !self.loaded(l.format) {
            return Err(Refusal::FormatNotLoaded);
        }
        match l.format {
            Format::Exl3 => Ok(()),
            Format::Affine4 => {
                if epi == Epi::DownBf16 {
                    return Err(Refusal::EpilogueNotBuilt);
                }
                if skip >= 0 || l.limit != 0.0 {
                    return Err(Refusal::OptionNotBuilt);
                }
                Ok(())
            }
            Format::Affine3 => {
                if epi == Epi::DownBf16 {
                    return Err(Refusal::EpilogueNotBuilt);
                }
                if skip >= 0 || l.limit != 0.0 || !l.swiglu {
                    return Err(Refusal::OptionNotBuilt);
                }
                Ok(())
            }
            Format::Fp8g | Format::Nvfp4 | Format::Nvfp4Csf0 => Ok(()),
            Format::Iq2xxs => iq2_check(l),
            Format::Bf16 => bf16_run(l),
            Format::Mxfp4 => mxfp4_run(l, epi),
        }
    }

    /// Prompt rows: `skip` is an expert or -1. Mirrors the host checks of
    /// `Grouped.prompt` (`experts.zig:93`).
    pub fn prompt(&self, epi: Epi, l: Layer, skip: i32) -> Result<(), Refusal> {
        if l.after && l.format != Format::Exl3 {
            return Err(Refusal::OptionNotBuilt);
        }
        if !self.loaded(l.format) {
            return Err(Refusal::FormatNotLoaded);
        }
        match l.format {
            Format::Exl3 => Ok(()),
            Format::Affine4 => {
                if epi == Epi::DownF32 {
                    return Err(Refusal::EpilogueNotBuilt);
                }
                if skip >= 0 || l.limit != 0.0 {
                    return Err(Refusal::OptionNotBuilt);
                }
                Ok(())
            }
            Format::Affine3 => {
                if epi == Epi::DownF32 {
                    return Err(Refusal::EpilogueNotBuilt);
                }
                if skip >= 0 || l.limit != 0.0 || !l.swiglu {
                    return Err(Refusal::OptionNotBuilt);
                }
                Ok(())
            }
            Format::Fp8g | Format::Nvfp4 | Format::Nvfp4Csf0 => Ok(()),
            Format::Iq2xxs => iq2_check(l),
            Format::Bf16 => bf16_run(l),
            Format::Mxfp4 => mxfp4_run(l, epi),
        }
    }
}

/// Pairs a prompt item holds, per format.
/// Upstream: `experts.zig:122  pub fn promptTile`.
pub fn prompt_tile(_f: Format) -> usize {
    64
}

/// Mirrors `iq2Run`'s limit check (`experts.zig:131`).
fn iq2_check(l: Layer) -> Result<(), Refusal> {
    if l.limit != 0.0 {
        return Err(Refusal::OptionNotBuilt);
    }
    Ok(())
}

/// The bf16 format's output columns and warps a block; block bytes.
/// Upstream: `experts_bf16.zig:21`/`:22`/`:24`.
pub const BF16_COLS: usize = 32;
pub const BF16_WARPS: usize = 4;
pub const BF16_BLOCK: usize = 32 * 32 * 2;

fn bf16_run(l: Layer) -> Result<(), Refusal> {
    if !l.relu2 || l.swiglu || l.limit != 0.0 {
        return Err(Refusal::OptionNotBuilt);
    }
    if l.width % 32 != 0 || l.dims % 32 != 0 {
        return Err(Refusal::UnexpectedShape);
    }
    Ok(())
}

/// The mxfp4 format's output columns, warps and valid E8M0 scale codes.
/// Upstream: `experts_mxfp4.zig:21`/`:22`/`:26`/`:27`.
pub const MXFP4_COLS: usize = 32;
pub const MXFP4_WARPS: usize = 4;
pub const MXFP4_SCALE_MIN: u8 = 2;
pub const MXFP4_SCALE_MAX: u8 = 252;

fn mxfp4_run(l: Layer, epi: Epi) -> Result<(), Refusal> {
    let up = epi == Epi::Up;
    if up && !(l.situ[0] > 0.0 && l.situ[1] > 0.0) {
        return Err(Refusal::EpilogueNotBuilt);
    }
    let k = if up { l.dims } else { l.width };
    let n = if up { l.width } else { l.dims };
    if k % 32 != 0 || n % MXFP4_COLS != 0 {
        return Err(Refusal::UnexpectedShape);
    }
    if (if up { l.up_scale } else { l.down_scale }) == 0 {
        return Err(Refusal::MissingScales);
    }
    Ok(())
}

/// A checkpoint's scales, refused unless every code is in
/// `[MXFP4_SCALE_MIN, MXFP4_SCALE_MAX]` (255 is E8M0's NaN).
/// Upstream: `experts_mxfp4.zig:89  pub fn checkScales`.
pub fn check_scales(scales: &[u8]) -> Result<(), Refusal> {
    for &c in scales {
        if !(MXFP4_SCALE_MIN..=MXFP4_SCALE_MAX).contains(&c) {
            return Err(Refusal::Mxfp4ScaleRange);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `experts_host_test.zig:9`: a format that is not loaded, or an
    /// option it was not built with, is refused before any launch.
    #[test]
    fn a_format_that_is_not_loaded_or_an_option_it_was_not_built_with_is_refused_before_any_launch()
    {
        let g = Grouped::default();
        let mut l = Layer::new(Format::Fp8g);
        l.width = 64;
        l.dims = 64;
        l.experts = 2;
        assert_eq!(g.decode(Epi::Up, l, -1), Err(Refusal::FormatNotLoaded));

        let h = Grouped {
            affine4: true,
            ..Grouped::default()
        };
        let mut la = l;
        la.format = Format::Affine4;
        assert_eq!(
            h.decode(Epi::DownBf16, la, -1),
            Err(Refusal::EpilogueNotBuilt)
        );
        assert_eq!(
            h.prompt(Epi::DownF32, la, -1),
            Err(Refusal::EpilogueNotBuilt)
        );
        assert_eq!(h.decode(Epi::Up, la, 3), Err(Refusal::OptionNotBuilt));
        let mut after = la;
        after.after = true;
        assert_eq!(h.prompt(Epi::Up, after, -1), Err(Refusal::OptionNotBuilt));
    }

    /// Mirrors `experts_host_test.zig:26`: exl3 takes clamp-after on both
    /// paths, every other format refuses it on both.
    #[test]
    fn the_clamp_after_order_exl3_takes_it_on_both_paths_every_other_format_refuses_it_on_both() {
        let g = Grouped::default();
        let in_ = Layer::new(Format::Exl3);
        let mut l = in_;
        l.width = 64;
        l.dims = 64;
        l.experts = 2;
        l.limit = 10.0;
        l.after = true;
        assert_eq!(g.decode(Epi::Up, l, -1), Err(Refusal::FormatNotLoaded));
        assert_eq!(g.prompt(Epi::Up, l, -1), Err(Refusal::FormatNotLoaded));
        for f in FORMATS {
            if f == Format::Exl3 {
                continue;
            }
            let mut lf = l;
            lf.format = f;
            assert_eq!(
                g.decode(Epi::Up, lf, -1),
                Err(Refusal::OptionNotBuilt),
                "{f:?}"
            );
            assert_eq!(
                g.prompt(Epi::Up, lf, -1),
                Err(Refusal::OptionNotBuilt),
                "{f:?}"
            );
        }
    }

    /// Mirrors `experts_host_test.zig:42`: bf16 experts refuse dims or widths
    /// off the 32-wide blocks before any launch.
    #[test]
    fn bf16_experts_refuse_dims_or_widths_off_the_32_wide_blocks_before_any_launch() {
        let g = Grouped {
            bf16: true,
            ..Grouped::default()
        };
        for [width, dims] in [[48usize, 64], [64, 48], [2688, 1880]] {
            let mut l = Layer::new(Format::Bf16);
            l.width = width;
            l.dims = dims;
            l.experts = 2;
            l.relu2 = true;
            for epi in [Epi::Up, Epi::DownF32, Epi::DownBf16] {
                assert_eq!(
                    g.decode(epi, l, -1),
                    Err(Refusal::UnexpectedShape),
                    "{width}/{dims} {epi:?}"
                );
                assert_eq!(
                    g.prompt(epi, l, -1),
                    Err(Refusal::UnexpectedShape),
                    "{width}/{dims} {epi:?}"
                );
            }
        }
    }

    /// Mirrors `experts_host_test.zig:56`: mxfp4 experts take SiTU's up and
    /// the two downs, on whole 32-value groups with scales, and E8M0 codes 2
    /// to 252.
    #[test]
    fn mxfp4_experts_take_situ_s_up_and_the_two_downs_on_whole_32_value_groups_with_scales_and_e8m0_codes_2_to_252()
     {
        let g = Grouped {
            mxfp4: true,
            ..Grouped::default()
        };
        let mut l = Layer::new(Format::Mxfp4);
        l.up = 1;
        l.up_scale = 1;
        l.down = 1;
        l.down_scale = 1;
        l.width = 64;
        l.dims = 64;
        l.experts = 2;
        for b in [[0.0f32, 0.0], [4.0, 0.0], [0.0, 25.0]] {
            let mut o = l;
            o.situ = b;
            assert_eq!(
                g.decode(Epi::Up, o, -1),
                Err(Refusal::EpilogueNotBuilt),
                "{b:?}"
            );
            assert_eq!(
                g.prompt(Epi::Up, o, -1),
                Err(Refusal::EpilogueNotBuilt),
                "{b:?}"
            );
        }
        let mut situ = l;
        situ.situ = [4.0, 25.0];
        for [width, dims] in [[48usize, 64], [64, 48], [2048, 2040]] {
            let mut o = situ;
            o.width = width;
            o.dims = dims;
            for epi in [Epi::Up, Epi::DownF32, Epi::DownBf16] {
                assert_eq!(
                    g.decode(epi, o, -1),
                    Err(Refusal::UnexpectedShape),
                    "{width}/{dims} {epi:?}"
                );
                assert_eq!(
                    g.prompt(epi, o, -1),
                    Err(Refusal::UnexpectedShape),
                    "{width}/{dims} {epi:?}"
                );
            }
        }
        let mut bare = situ;
        bare.down_scale = 0;
        assert_eq!(
            g.decode(Epi::DownF32, bare, -1),
            Err(Refusal::MissingScales)
        );
        bare = situ;
        bare.up_scale = 0;
        assert_eq!(g.decode(Epi::Up, bare, -1), Err(Refusal::MissingScales));
        check_scales(&[2, 113, 122, 252]).unwrap();
        for c in [0u8, 1, 253, 254, 255] {
            assert_eq!(
                check_scales(&[120, c]),
                Err(Refusal::Mxfp4ScaleRange),
                "{c}"
            );
        }
    }

    /// Port-added: loaded-format checks pass the later format-specific host
    /// gates for affine4/affine3/exl3/iq2xxs and all prompt tiles are 64.
    #[test]
    fn loaded_formats_pass_host_gates_and_prompt_tiles_are_64() {
        let mut l = Layer::new(Format::Affine4);
        l.width = 64;
        l.dims = 64;
        l.swiglu = true;
        let g = Grouped {
            affine4: true,
            ..Grouped::default()
        };
        assert_eq!(g.decode(Epi::Up, l, -1), Ok(()));
        assert_eq!(g.prompt(Epi::DownBf16, l, -1), Ok(()));
        let tri = Grouped {
            affine3: true,
            ..Grouped::default()
        };
        l.format = Format::Affine3;
        assert_eq!(tri.decode(Epi::Up, l, -1), Ok(()));
        l.swiglu = false;
        assert_eq!(tri.decode(Epi::Up, l, -1), Err(Refusal::OptionNotBuilt));
        assert_eq!(
            tri.decode(Epi::DownBf16, l, -1),
            Err(Refusal::EpilogueNotBuilt)
        );
        l.swiglu = true;
        assert_eq!(
            tri.prompt(Epi::DownF32, l, -1),
            Err(Refusal::EpilogueNotBuilt)
        );
        assert_eq!(tri.prompt(Epi::Up, l, -1), Ok(()));
        let iq = Grouped {
            iq2xxs: true,
            ..Grouped::default()
        };
        l = Layer::new(Format::Iq2xxs);
        l.limit = 2.0;
        assert_eq!(iq.decode(Epi::Up, l, -1), Err(Refusal::OptionNotBuilt));
        l.limit = 0.0;
        assert_eq!(iq.prompt(Epi::DownF32, l, -1), Ok(()));
        let ex = Grouped {
            exl3: true,
            ..Grouped::default()
        };
        l = Layer::new(Format::Exl3);
        l.after = true;
        assert_eq!(ex.decode(Epi::Up, l, 3), Ok(()));
        assert_eq!(ex.prompt(Epi::DownF32, l, -1), Ok(()));
        for f in FORMATS {
            assert_eq!(prompt_tile(f), 64);
        }
    }
}
