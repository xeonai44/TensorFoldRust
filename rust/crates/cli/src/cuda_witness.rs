//! The execution witness's CUDA path admission: only dense Qwen3.5 with the
//! flag, one rank, text and nothing learned, drafted or recorded takes the
//! first path.
//!
//! Port of `zig/src/native/cuda_witness.zig`'s `wanted` (lines 10-15). The
//! `Cuda` backend's kernel/captured-set/device components and `bind`/`bound`
//! paths ride the CUDA witness backend.

use tensorfold_core::weights_witness::{self, Wanted};
use tensorfold_engine::open::Open;

/// Whether `o` may take the first CUDA witness path before the weights load.
///
/// Upstream: `cuda_witness.zig:10  pub fn wanted`.
#[must_use]
pub fn wanted(is_dense_qwen35: bool, o: &Open<'_>) -> bool {
    if !is_dense_qwen35 {
        return false;
    }
    weights_witness::wanted(&Wanted {
        execution_witness: o.execution_witness,
        tp: o.tp,
        vision: o.vision.is_some(),
        glp: o.glp.is_some(),
        slide: o.slide,
        record: o.record.is_some(),
        learn: o.learn.is_some(),
        recall: o.recall,
        mtp_drafts: o.mtp_drafts,
        drafter: o.drafter,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    /// Mirrors `cuda_witness_test.zig` "execution witness: only dense Qwen with the flag, one rank, text and nothing learned wants the first path".
    #[test]
    fn execution_witness_only_dense_qwen_with_the_flag_one_rank_text_and_nothing_learned_wants_the_first_path() {
        let mut on = Open::new(Path::new("d"), "qwen3_5");
        on.execution_witness = true;
        assert!(wanted(true, &on));
        assert!(!wanted(false, &on)); // MoE Qwen
        let mut off = on.clone();
        off.execution_witness = false;
        assert!(!wanted(true, &off));
        let mut variants = Vec::new();
        let mut v = on.clone();
        v.tp = 2;
        variants.push(v);
        let mut v = on.clone();
        v.vision = Some(tensorfold_engine::vision::VisionOpen::default());
        variants.push(v);
        let mut v = on.clone();
        v.drafter = Some("x");
        variants.push(v);
        let mut v = on.clone();
        v.slide = true;
        variants.push(v);
        let mut v = on.clone();
        v.record = Some("x");
        variants.push(v);
        let mut v = on.clone();
        v.learn = Some("x");
        variants.push(v);
        let mut v = on.clone();
        v.recall = true;
        variants.push(v);
        let mut v = on.clone();
        v.mtp_drafts = Some(2);
        variants.push(v);
        for o in variants {
            assert!(!wanted(true, &o), "variant {:?}", o.model_type);
        }
    }
}
