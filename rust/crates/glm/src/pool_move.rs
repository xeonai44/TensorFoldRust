//! Shared MLA prefixes moved after GPU completion, with memmove order for
//! overlapping pool regions.
//!
//! Port of `zig/src/families/glm/pool_move.zig` (18 lines). The four buffer
//! views and the geometry are named where upstream takes `anytype`, and the
//! hand-written forward/backward copy is Rust's `copy_within` (a memmove).

/// The MLA geometry the offsets come from (the config fields upstream reads).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub kv_lora: usize,
    pub i_dim: usize,
    pub kpool: usize,
}

/// One block's pool views: the KV latent keys, the index keys and values, and
/// the pooled keys.
pub struct Block<'a> {
    pub keys: &'a mut [u8],
    pub ik: &'a mut [u8],
    pub ig: &'a mut [u8],
    pub pool: &'a mut [u8],
}

/// Moves `at` rows of the prefix at `from` to `to` in every block, each buffer
/// at its own stride (pool rows a `kpool`), overlapping regions in memmove
/// order (pool_move.zig:4).
pub fn prefix(g: &Geometry, base: &mut [Block<'_>], from: u32, to: u32, at: u32) {
    if from == to {
        return;
    }
    for m in base {
        let refs: [&mut [u8]; 4] = [&mut m.keys, &mut m.ik, &mut m.ig, &mut m.pool];
        let strides = [g.kv_lora * 2, g.i_dim * 2, g.i_dim * 2, g.i_dim * 2];
        for (k, (r, stride)) in refs.into_iter().zip(strides).enumerate() {
            let divisor = if k == 3 { g.kpool } else { 1 };
            let src = from as usize * 256 / divisor * stride;
            let dst = to as usize * 256 / divisor * stride;
            let n = (at as usize / divisor + usize::from(k == 3)) * stride;
            // memmove: the direction follows the addresses, which
            // `copy_within` decides for the overlapping case
            r.copy_within(src..src + n, dst);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn geometry() -> Geometry {
        Geometry {
            kv_lora: 4,
            i_dim: 4,
            kpool: 2,
        }
    }

    fn block<'a>(
        keys: &'a mut [u8],
        ik: &'a mut [u8],
        ig: &'a mut [u8],
        pool: &'a mut [u8],
    ) -> Block<'a> {
        Block { keys, ik, ig, pool }
    }

    /// Each buffer moves its own rows at its stride, the pool rows a kpool,
    /// and an overlapping move keeps its source (pool_move.zig:4).
    #[test]
    fn the_prefix_moves_at_each_stride() {
        let g = geometry();
        let mut keys = vec![0u8; 4096];
        let mut ik = vec![0u8; 4096];
        let mut ig = vec![0u8; 4096];
        let mut pool = vec![0u8; 4096];
        for (i, b) in keys.iter_mut().enumerate() {
            *b = i as u8;
        }
        for (i, b) in pool.iter_mut().enumerate() {
            *b = i as u8;
        }
        let before_keys = keys.clone();
        let before_pool = pool.clone();
        {
            let mut blocks = [block(&mut keys, &mut ik, &mut ig, &mut pool)];
            prefix(&g, &mut blocks, 0, 1, 16);
        }
        // keys: stride 8, n = 16 * 8 = 128, dst = 256 * 8
        assert_eq!(&keys[2048..2048 + 128], &before_keys[..128]);
        // pool: stride 8, divisor 2, n = (8 + 1) * 8 = 72, dst = 256 / 2 * 8
        assert_eq!(&pool[1024..1024 + 72], &before_pool[..72]);
        // a move to an earlier region overlaps forwards and keeps its source
        let mut pool2 = before_pool.clone();
        let expected = pool2.clone();
        let mut ik2 = vec![0u8; 4096];
        let mut ig2 = vec![0u8; 4096];
        let mut keys2 = vec![0u8; 4096];
        {
            let mut blocks = [block(&mut keys2, &mut ik2, &mut ig2, &mut pool2)];
            prefix(&g, &mut blocks, 1, 0, 16);
        }
        assert_eq!(&pool2[..72], &expected[1024..1024 + 72]);
        // from == to moves nothing
        let mut pool3 = before_pool.clone();
        let mut keys3 = vec![0u8; 4096];
        let mut ik3 = vec![0u8; 4096];
        let mut ig3 = vec![0u8; 4096];
        {
            let mut blocks = [block(&mut keys3, &mut ik3, &mut ig3, &mut pool3)];
            prefix(&g, &mut blocks, 2, 2, 16);
        }
        assert_eq!(pool3, before_pool);
    }
}
