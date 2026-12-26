//! Qwen-Image: the host side (port of zig/src/families/qwen_image).

pub mod config;
pub mod host;
pub mod model;

#[cfg(test)]
mod tests {
    /// Mirrors `qwen_image.zig:10`'s root import block (`port-added`: the host
    /// modules compile and the root's geometry stays linked; the Metal
    /// `weights`/`kernels` and `model` device orchestration remain gaps).
    #[test]
    fn qwen_image_root_imports_and_geometry_stay_linked() {
        use super::*;
        assert_eq!(config::HIDDEN, 4096);
        assert_eq!(config::LAYERS, 32);
        assert_eq!(host::bf16(1.0), 0x3f80);
        assert_eq!(model::Scratch::of(1, 1).unwrap().parts.len(), 18);
        assert_eq!(config::grid(1024, 1024).unwrap().rows, 64);
    }
}
