//! Exact image identities beside cache words; one image row cannot hold a
//! 62-bit identity in a u32.
//!
//! Port of `zig/src/core/cache_images.zig` (211 lines): the pure identity half
//! (the store-coupled lookup and keep wrappers follow). It lives in the lanes
//! crate because it reads [`crate::stream::Image`], and core cannot depend on
//! lanes (ADR-071).

use crate::stream::Image;

/// An image's exact identity: its position, rows, patch grid and content hash.
///
/// Upstream: `cache_images.zig:8  pub const Identity` (in core's radix
/// contract, since the session store names it too, ADR-074).
pub use tensorfold_core::prompt_radix::Identity;

fn identity(i: &Image<'_>) -> Identity {
    Identity { at: i.at, tokens: i.tokens, gh: i.gh, gw: i.gw, hash: i.hash }
}

/// A request image as the stream/prompt-cache record (the two records
/// mirror upstream's single `stream.Image`; the engine crate keeps a copy
/// below lanes in the dependency graph).
pub fn of_request<'a>(i: &tensorfold_engine::Image<'a>) -> Image<'a> {
    Image {
        pixels: i.pixels,
        gh: i.gh,
        gw: i.gw,
        at: i.at,
        tokens: i.tokens,
        content_size: i.content_size,
        hash: i.hash,
    }
}

/// A request's images in the stream/prompt-cache record.
pub fn from_request<'a>(images: &[tensorfold_engine::Image<'a>]) -> Vec<Image<'a>> {
    images.iter().map(of_request).collect()
}

/// The identity of a stream image (upstream `cache_images.zig  identity`).
pub fn identity_of(i: &Image<'_>) -> Identity {
    identity(i)
}

/// The identities of query images, owned for a scoped lookup or keep.
pub fn identities(images: &[Image<'_>]) -> Vec<Identity> {
    images.iter().map(identity).collect()
}

/// Include the image when its first row enters the keyed prefix, including any
/// required lookahead.
///
/// Upstream: `cache_images.zig:14  pub fn prefix`.
#[must_use]
pub fn prefix(images: &[Image<'_>], at: u32) -> Vec<Identity> {
    images.iter().filter(|i| i.at < at).map(identity).collect()
}

/// Whether `kept` is exactly the identities of the images before `at`.
///
/// Upstream: `cache_images.zig:27  pub fn equal`.
#[must_use]
pub fn equal(kept: &[Identity], images: &[Image<'_>], at: u32) -> bool {
    let mut n = 0;
    for i in images {
        if i.at < at {
            if n == kept.len() || kept[n] != identity(i) {
                return false;
            }
            n += 1;
        }
    }
    n == kept.len()
}

/// Whether `kept` is exactly the identities before `at` (the owned form of
/// `equal`, for a store's scoped image query).
#[must_use]
pub fn equal_ids(kept: &[Identity], images: &[Identity], at: u32) -> bool {
    let mut n = 0;
    for i in images {
        if i.at < at {
            if n == kept.len() || kept[n] != *i {
                return false;
            }
            n += 1;
        }
    }
    n == kept.len()
}

/// Whether the entry's images are the query identities' under the same frame.
#[must_use]
pub fn matches_ids(e: &crate::prompt_cache::Entry, query: &[Identity], frame: u32) -> bool {
    e.image_frame == frame && equal_ids(&e.images, query, e.tokens.len() as u32)
}

/// Whether the entry's images are the query's, under the same frame.
///
/// Upstream: `cache_images.zig:36  pub fn matches` (the store's query is an
/// argument here, so no request slice lives in the store).
#[must_use]
pub fn matches(e: &crate::prompt_cache::Entry, query: &[Image<'_>], frame: u32) -> bool {
    e.image_frame == frame && equal(&e.images, query, e.tokens.len() as u32)
}

/// Current disk formats have no image metadata: a reserved image word cannot
/// be read or published safely.
///
/// Upstream: `cache_images.zig:72  pub fn diskSafe`.
#[must_use]
pub fn disk_safe(tokens: &[u32]) -> bool {
    tokens.iter().all(|w| w & 0x8000_0000 == 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(at: u32, gh: u32, gw: u32, tokens: u32, hash: u64) -> Image<'static> {
        Image { pixels: &[], gh, gw, at, tokens, content_size: None, hash }
    }

    /// Mirrors `cache_images.zig:77`: the prefix identity includes geometry,
    /// keeps text prefixes and ignores future images.
    #[test]
    fn prefix_identity_includes_geometry_keeps_text_prefixes_and_ignores_future_images() {
        let original = image(4, 2, 2, 1, 7);
        let kept = prefix(&[original], 5);
        assert!(equal(&kept, &[original], 5));
        assert!(equal(&[], &[original], 4));
        assert!(!equal(&kept, &[], 5));
        let mut changed = original;
        changed.hash += 1;
        assert!(!equal(&kept, &[changed], 5));
        changed = original;
        changed.tokens += 1;
        assert!(!equal(&kept, &[changed], 5));
        changed = original;
        changed.gh += 1;
        assert!(!equal(&kept, &[changed], 5));
        changed = original;
        changed.at += 2;
        assert!(equal(&kept, &[original, changed], 5));
        assert!(!disk_safe(&[1, 0x8000_0000, 2]));
        assert!(disk_safe(&[1, 2, 3]));
    }
}
