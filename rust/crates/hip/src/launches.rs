//! The launcher's choice types: the product tile switches a resolved policy
//! hands to the kernel registry.
//!
//! Port of `zig/src/hip/launches.zig` (choices at :212) and
//! `zig/src/hip/launches/affine.zig` (:19-23). Only the pure host types live
//! here; the loaded launcher and launches stay with the recorded device walks.

/// The affine product tile choices.
///
/// Upstream: `launches/affine.zig:19-23`.
pub mod affine {
    /// Matrix cores for products: `off` keeps every product on dot2 tiles;
    /// `auto` and `on` use them where a tile exists.
    ///
    /// Upstream: `launches/affine.zig:19  pub const Matrix`.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub enum Matrix {
        #[default]
        Auto,
        On,
        Off,
    }

    /// Which product tiles a run takes; every one defaults on but gfx12's
    /// matrix tiles (`gfx12`, TF_HIP_GFX12_WMMA).
    ///
    /// Upstream: `launches/affine.zig:22  pub const Choices`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Choices {
        pub matrix: Matrix,
        pub stream: bool,
        pub gemm: bool,
        pub gfx12: bool,
    }

    impl Default for Choices {
        fn default() -> Choices {
            Choices {
                matrix: Matrix::Auto,
                stream: true,
                gemm: true,
                gfx12: false,
            }
        }
    }
}

/// Upstream: `launches.zig:212  pub const Choices`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Choices {
    pub fuse: bool,
    pub wide: bool,
    pub products: affine::Choices,
}

impl Default for Choices {
    fn default() -> Choices {
        Choices {
            fuse: true,
            wide: true,
            products: affine::Choices::default(),
        }
    }
}

/// The launcher marker; only its `Choices` shape is ported so far.
///
/// Upstream: `launches.zig:214  pub const Launcher`.
pub struct Launcher;

/// Name of a matrix choice as upstream's enum tag prints it.
pub fn matrix_name(m: affine::Matrix) -> &'static str {
    match m {
        affine::Matrix::Auto => "auto",
        affine::Matrix::On => "on",
        affine::Matrix::Off => "off",
    }
}

/// Parse a matrix choice as upstream's enum tag accepts it.
pub fn parse_matrix(text: &str) -> Option<affine::Matrix> {
    match text {
        "auto" => Some(affine::Matrix::Auto),
        "on" => Some(affine::Matrix::On),
        "off" => Some(affine::Matrix::Off),
        _ => None,
    }
}
