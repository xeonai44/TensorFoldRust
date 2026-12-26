//! Compatibility names for the shared process-resident reader.
//!
//! Port of `zig/src/server/process_resident.zig` (12 lines). The shared
//! reader lives in `tensorfold_core::platform::process_resident`; these
//! aliases keep the server's upstream names.

pub use tensorfold_core::platform::process_resident::{parse, read, Snapshot};

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `process_resident.zig:7  test "process resident: server
    /// aliases preserve shared types and function identity"`.
    ///
    /// Adaptation: Rust function items are compared through their function
    /// pointers; the alias calls are also checked directly.
    #[test]
    fn process_resident_server_aliases_preserve_shared_types_and_function_identity() {
        let parse_ptr: fn(&str) -> Option<Snapshot> = parse;
        let shared_parse: fn(&str) -> Option<Snapshot> =
            tensorfold_core::platform::process_resident::parse;
        assert!(std::ptr::fn_addr_eq(parse_ptr, shared_parse));
        let read_ptr: fn() -> Option<Snapshot> = read;
        let shared_read: fn() -> Option<Snapshot> =
            tensorfold_core::platform::process_resident::read;
        assert!(std::ptr::fn_addr_eq(read_ptr, shared_read));
        let s = parse("VmRSS:\t 1 kB\n").expect("parsed");
        assert_eq!(s.resident_bytes, Some(1024));
        let _: Option<Snapshot> = read();
    }
}
