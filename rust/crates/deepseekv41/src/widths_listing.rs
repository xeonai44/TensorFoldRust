//! Parse the loader's dense-width and expert-width listings into
//! [`crate::block::Widths`].
//!
//! Port of `zig/src/families/deepseek_v41/widths_listing.zig` (22 lines).
//! Upstream has no tests; the tests below are port-added.

use crate::block::Widths;

/// Why a listing line was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadListing,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadListing")
    }
}

impl std::error::Error for Error {}

/// Parse dense widths: `<name> <k2>` per line, `#` comments skipped.
///
/// Upstream: `widths_listing.zig:4  pub fn parseDense`.
///
/// # Errors
/// [`Error::BadListing`] for a line with a missing name or non-u32 width.
pub fn parse_dense(w: &mut Widths, text: &str) -> Result<(), Error> {
    for line in text.split('\n').filter(|line| !line.is_empty()) {
        if line.starts_with('#') {
            continue;
        }
        let mut f = line.split(' ').filter(|s| !s.is_empty());
        let name = f.next().ok_or(Error::BadListing)?;
        let width: u32 = f
            .next()
            .ok_or(Error::BadListing)?
            .parse()
            .map_err(|_| Error::BadListing)?;
        w.dense.insert(name.to_owned(), width);
    }
    Ok(())
}

/// Parse expert widths: `<layer> <g0lo> <g0hi> <g1lo> <g1hi>` per line.
///
/// Upstream: `widths_listing.zig:14  pub fn parseExperts`.
///
/// # Errors
/// [`Error::BadListing`] for a line with fewer than five u32 fields.
pub fn parse_experts(w: &mut Widths, text: &str) -> Result<(), Error> {
    for line in text.split('\n').filter(|line| !line.is_empty()) {
        if line.starts_with('#') {
            continue;
        }
        let mut f = line.split(' ').filter(|s| !s.is_empty());
        let mut v = [0u32; 5];
        for x in &mut v {
            *x = f
                .next()
                .ok_or(Error::BadListing)?
                .parse()
                .map_err(|_| Error::BadListing)?;
        }
        w.experts.insert(v[0], [[v[1], v[2]], [v[3], v[4]]]);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: dense and expert listings parse with comments and refuse
    /// malformed rows (upstream has no tests in this file).
    #[test]
    fn port_added_dense_and_expert_listings_parse() {
        let mut w = Widths::default();
        parse_dense(
            &mut w,
            "# widths\nL0.attn.wq_a 3\nL0.attn.wq_b 0\n",
        )
        .unwrap();
        assert_eq!(Ok(3), w.k2("L0.attn.wq_a"));
        assert!(w.plain("L0.attn.wq_b"));
        assert_eq!(Err(Error::BadListing), parse_dense(&mut w, "only-name\n"));
        assert_eq!(Err(Error::BadListing), parse_dense(&mut w, "x nope\n"));

        parse_experts(&mut w, "# layer lo hi lo hi\n0 8 10 8 12\n").unwrap();
        assert_eq!([[8, 10], [8, 12]], w.experts[&0]);
        assert_eq!(
            Err(Error::BadListing),
            parse_experts(&mut w, "0 1 2 3\n")
        );
    }
}
