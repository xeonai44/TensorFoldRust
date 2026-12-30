//! The HIP families' gate-5 records, one array a family (`hip_records_<family>.zig`); hip_records.zig joins them.
//!
//! Port of `zig/src/core/contract/hip_records_families.zig` (71 lines).
//! Comptime string-building helpers (`tile`, `relu2Tile`, ...) are expanded into
//! static literals here; every record, symbol and usage row matches upstream.

use super::hip_records::Record;

/// Upstream: `hip_records_families.zig:5  pub const records`.
pub fn records() -> [&'static [Record]; 13] {
    [
        &super::hip_records_glm_ocr::RECORDS,
        &super::hip_records_inkling2::RECORDS,
        &super::hip_records_inkling2_loop::RECORDS,
        &super::hip_records_inkling2_experts::RECORDS,
        &super::hip_records_inkling2_dense::RECORDS,
        &super::hip_records_inkling2_logits::RECORDS,
        &super::hip_records_inkling2_conv::RECORDS,
        &super::hip_records_inkling2_norms::RECORDS,
        &super::hip_records_joint::RECORDS,
        &super::hip_records_lighton_ocr::RECORDS,
        &super::hip_records_qwen_vision::RECORDS,
        &super::hip_records_relu2_widths::RECORDS,
        &super::hip_records_tfq6::RECORDS,
    ]
}

/// Every family's records as one array.
///
/// Upstream: `hip_records_families.zig:22  pub const all`.
pub fn all() -> Vec<Record> {
    let mut out = Vec::new();
    for list in records() {
        out.extend_from_slice(list);
    }
    out
}

#[cfg(test)]
mod tests {
    /// Upstream: `hip_records_families.zig:28  test "HIP record counts stay pinned in their owning files"`.
    #[test]
    fn hip_record_counts_stay_pinned_in_their_owning_files() {
        use super::super::hip_records;
        let counts = [
            super::super::hip_records_apply_rows::RECORDS.len(),
            super::super::hip_records_columns::RECORDS.len(),
            super::super::hip_records_dense_text::RECORDS.len(),
            super::super::hip_records_draft::RECORDS.len(),
            super::super::hip_records_dsv41::RECORDS.len(),
            super::super::hip_records_embed::RECORDS.len(),
            super::super::hip_records_exl3::RECORDS.len(),
            super::super::hip_records_gdn::RECORDS.len(),
            super::super::hip_records_glm_ocr::RECORDS.len(),
            super::super::hip_records_inkling2::RECORDS.len(),
            super::super::hip_records_inkling2_loop::RECORDS.len(),
            super::super::hip_records_inkling2_experts::RECORDS.len(),
            super::super::hip_records_inkling2_dense::RECORDS.len(),
            super::super::hip_records_inkling2_logits::RECORDS.len(),
            super::super::hip_records_inkling2_conv::RECORDS.len(),
            super::super::hip_records_inkling2_norms::RECORDS.len(),
            super::super::hip_records_item::RECORDS.len(),
            super::super::hip_records_nvfp4::RECORDS.len(),
            super::super::hip_records_joint::RECORDS.len(),
            super::super::hip_records_lighton_ocr::RECORDS.len(),
            super::super::hip_records_pair::RECORDS.len(),
            super::super::hip_records_prompt::RECORDS.len(),
            super::super::hip_records_qwen3::RECORDS.len(),
            super::super::hip_records_qwen_vision::RECORDS.len(),
            super::super::hip_records_relu2_widths::RECORDS.len(),
            super::super::hip_records_router::RECORDS.len(),
            super::super::hip_records_score::RECORDS.len(),
            super::super::hip_records_score_rows::RECORDS.len(),
            super::super::hip_records_skew::RECORDS.len(),
            super::super::hip_records_sparse::RECORDS.len(),
            super::super::hip_records_stream_plain::RECORDS.len(),
            super::super::hip_records_stream_swiglu::RECORDS.len(),
            super::super::hip_records_tail::RECORDS.len(),
            super::super::hip_records_tap::RECORDS.len(),
            super::super::hip_records_tfq6::RECORDS.len(),
            super::super::hip_records_vision::RECORDS.len(),
        ];
        let mut expected: usize = hip_records::OWN_COUNT;
        for count in counts {
            expected += count;
        }
        assert_eq!(expected, hip_records::records().len());
    }
}
