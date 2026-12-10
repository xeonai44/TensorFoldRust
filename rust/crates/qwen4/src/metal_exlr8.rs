//! The Metal EXL8 kernel sources the runtime compiles.
//!
//! Port of `families/qwen4/metal_exlr8.zig` (113 lines) -- the source half:
//! the projection source and the jobs source. The `Experts` alias and the
//! `Kernels` struct (its six pipelines, checked bindings and the encodes over
//! the Metal command session) ride the Metal device tranche.

/// The projection source: the codebook header then the kernel text
/// (metal_exlr8.zig:6 source).
pub const SOURCE: &str = concat!(
    include_str!("../../../kernels/metal/core/exlr8_codebooks.h"),
    include_str!("../../../kernels/metal/core/exlr8_projection.metal"),
);

/// The jobs source: the host prefix, then the family's select and jobs
/// kernels (metal_exlr8.zig:7 jobs_source).
pub const JOBS_SOURCE: &str = concat!(
    "#include <metal_stdlib>\nusing namespace metal;\n",
    "#define Q4_EXLR8_CONST device const\n",
    "#define Q4_EXLR8_WRITE device\n",
    include_str!("../../../kernels/metal/qwen4/exlr8_jobs.h"),
    include_str!("../../../kernels/metal/qwen4/exlr8_jobs.metal"),
);

#[cfg(test)]
mod tests {
    use super::*;

    /// The two sources carry the kernels their pipelines are named for, the
    /// jobs source's prefix before the family text.
    /// (metal_exlr8.zig carries no test; this walk pins the assembled text.)
    #[test]
    fn the_sources_carry_the_kernels_they_compile() {
        for name in ["tf_exlr8_rotate", "tf_exlr8_project_1", "tf_exlr8_combine"] {
            assert!(SOURCE.contains(name), "missing {name}");
        }
        for name in ["q4_exlr8_select", "q4_exlr8_jobs"] {
            assert!(JOBS_SOURCE.contains(name), "missing {name}");
        }
        for define in [
            "#define Q4_EXLR8_CONST device const\n",
            "#define Q4_EXLR8_WRITE device\n",
        ] {
            assert!(JOBS_SOURCE.contains(define), "missing {define}");
        }
        // the prefix comes first, then the family's job declarations
        assert!(
            JOBS_SOURCE.find("Q4Exlr8Descriptor").unwrap()
                > JOBS_SOURCE.find("using namespace metal;").unwrap()
        );
    }
}
