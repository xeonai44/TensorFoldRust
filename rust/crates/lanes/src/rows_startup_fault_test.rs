//! A transient allocation failure at startup must leave every valid stored
//! state available to the next open.
//!
//! Port of `zig/src/core/rows_startup_fault_test.zig` (59 lines): the wrapped
//! position open walk is mirrored; the failing-allocator walk is not (Rust
//! has no failing allocator seam).

#[cfg(test)]
mod tests {
    use crate::rows_scale_fixture::Fixture;
    use crate::rows_store::{self, Rows};
    use tensorfold_core::rows_chain;
    use tensorfold_core::rows_file;

    /// A state file whose trailer puts it at 2^32 - 1 (one token, lookahead
    /// 1), beside one valid state; open keeps one.
    ///
    /// Upstream: `rows_startup_fault_test.zig:35  fn wrappedPosition`.
    fn wrapped_position() {
        let mut x = Fixture::init("wrap");
        x.seed(1);
        {
            let mut fam = x.f.clone();
            let r = Rows::open(&mut fam, x.options()).unwrap();
            let tokens = [17u32];
            let counts = [1u32, 0, 0];
            let name = [0xabu8; 32];
            let hex = rows_chain::hex(&rows_chain::stem(name));
            let stem = std::str::from_utf8(&hex).unwrap();
            let mut w = rows_file::Writer::open(&r.dir, stem, ".st").unwrap();
            w.append(b"own").unwrap();
            let at = u32::MAX;
            let mut cb = Vec::new();
            for c in counts {
                cb.extend_from_slice(&c.to_ne_bytes());
            }
            let mut tb = Vec::new();
            for t in tokens {
                tb.extend_from_slice(&t.to_ne_bytes());
            }
            let trailer = rows_file::Trailer {
                kind: rows_file::Kind::State.code(),
                name,
                at,
                block: rows_store::BLOCK_TOKENS,
                ..rows_file::Trailer::default()
            };
            let _ = w.finish(trailer, &[&cb, &tb], false).unwrap();
        }
        assert_eq!(1, x.files());
        x.close();
    }

    /// Mirrors `rows_startup_fault_test.zig:56`.
    #[test]
    fn a_state_whose_position_plus_its_lookahead_wraps_past_max_is_dropped_at_open() {
        wrapped_position();
    }
}
