//! Host-only Ling family package checks: the float64 oracle fixtures.
//! Port of the fixture-content tests of `zig/src/families/ling/host_test.zig`
//! (lines 17-38; config/names/mla modules are their own Rust modules).

#[cfg(test)]
mod tests {
    const LING_FORWARD: &str = include_str!("../fixtures/oracle/ling_forward.py");
    const MLA_DUMP: &str = include_str!("../fixtures/oracle/mla_dump.py");

    #[test]
    fn the_float64_oracle_handles_tinys_null_swiglu_lists() {
        // Mirrors host_test.zig:17.
        assert!(LING_FORWARD.contains("null (Ling-3.0-tiny)"));
    }

    #[test]
    fn the_float64_oracles_mla_takes_a_pos0_so_a_chunk_is_not_always_arange_t_from_0() {
        // Mirrors host_test.zig:23.
        assert!(LING_FORWARD.contains("def mla(self, x, p, pos0=0)"));
        assert!(LING_FORWARD.contains("def one_mla("));
        assert!(LING_FORWARD.contains("pos0 + torch.arange(T, dtype=torch.float64)"));
        assert!(LING_FORWARD.contains("attends only over the rows it is given"));
        assert!(LING_FORWARD.contains("kv_a_proj_with_mqa"));
    }

    #[test]
    fn mla_dump_runs_ling_forward_py_mla_layer_for_tflinga1() {
        // Mirrors host_test.zig:31.
        assert!(MLA_DUMP.contains("ling_forward.py"));
        assert!(MLA_DUMP.contains("--mla-layer"));
        assert!(MLA_DUMP.contains("TFLINGA1"));
        assert!(MLA_DUMP.contains("Random values in Ling-3.0-tiny tensor shapes"));
        assert!(MLA_DUMP.contains("sys.argv"));
    }
}
