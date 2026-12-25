//! An image held as pieces (Step-5's crops, then its overview) in a prompt:
//! rows numbered across the image.
//!
//! Port of `zig/src/server/image_pieces.zig` (34 lines before its tests).

use crate::images::{both, ExpandedImage};
use crate::image_key;
use tensorfold_engine::PreparedImage;

/// Appends an image's pieces, each its tokens before, its rows and its tokens
/// after; its first and last words name it.
///
/// Upstream: `place` (image_pieces.zig:16).
pub fn place(
    ids: &mut Vec<u32>,
    key: &mut Vec<u32>,
    imgs: &mut Vec<ExpandedImage>,
    token: u32,
    img: &PreparedImage,
) {
    let first = key.len();
    let mut j: usize = 0;
    for pc in &img.pieces {
        for &w in &pc.before {
            both(ids, key, w);
        }
        imgs.push(ExpandedImage {
            pixels: pc.pixels.clone(),
            gh: pc.gh,
            gw: pc.gw,
            at: ids.len() as u32,
            tokens: pc.tokens,
            content_size: None,
            hash: 0,
        });
        for _ in 0..pc.tokens {
            ids.push(token);
            key.push(image_key::row(img.hash, j));
            j += 1;
        }
        for &w in &pc.after {
            both(ids, key, w);
        }
    }
    if first < key.len() {
        key[first] = image_key::open(img.hash);
        let last = key.len() - 1;
        key[last] = image_key::close(img.hash);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_engine::Piece;

    /// Port-added: the pieces keep their before/after tokens and number rows
    /// across the image with the identity on the first and last words.
    #[test]
    fn pieces_carry_their_tokens_around_rows_and_name_the_first_and_last_words() {
        let img = PreparedImage {
            pixels: Vec::new(),
            gh: 1,
            gw: 1,
            tokens: 3,
            content_size: None,
            hash: 0x61,
            pieces: vec![
                Piece {
                    pixels: Vec::new(),
                    gh: 1,
                    gw: 1,
                    tokens: 2,
                    before: vec![3],
                    after: vec![4],
                },
                Piece {
                    pixels: Vec::new(),
                    gh: 1,
                    gw: 1,
                    tokens: 1,
                    before: vec![5],
                    after: vec![6],
                },
            ],
            frame: None,
        };
        let (mut ids, mut key, mut imgs) = (
            vec![1u32],
            vec![1u32],
            Vec::new(),
        );
        place(&mut ids, &mut key, &mut imgs, 9, &img);
        assert_eq!(ids, vec![1, 3, 9, 9, 4, 5, 9, 6]);
        assert_eq!(key[1], image_key::open(0x61));
        assert_eq!(key[7], image_key::close(0x61));
        assert_eq!(key[6], image_key::row(0x61, 2));
        assert_eq!(key[4], 4);
        assert_eq!(key[5], 5);
        assert_eq!(imgs.len(), 2);
        assert_eq!(imgs[0].at, 2);
        assert_eq!(imgs[1].at, 6);
        assert_eq!(imgs[1].tokens, 1);
    }
}
