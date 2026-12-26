//! Lane-local token positions to physical latent KV slots for Metal and CUDA.
//!
//! Port of `zig/src/families/hy4_flash/attention_slots.zig` (66 lines).

/// The module's refusals (upstream's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadHy4CachePage,
    BadHy4CacheSlot,
    ShortHy4KeyList,
    NonCausalHy4Key,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadHy4CachePage => "BadHy4CachePage",
            Error::BadHy4CacheSlot => "BadHy4CacheSlot",
            Error::ShortHy4KeyList => "ShortHy4KeyList",
            Error::NonCausalHy4Key => "NonCausalHy4Key",
        })
    }
}

impl std::error::Error for Error {}

/// Upstream: `attention_slots.zig:5  pub const Cache`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cache<'a> {
    /// Offset of each logical page's first row in the layer's contiguous
    /// latent arena.
    pub page_bases: &'a [u32],
    pub page_tokens: u32,
    pub capacity: u32,
}

impl Cache<'_> {
    /// Upstream: `attention_slots.zig:11  Cache.slot`.
    ///
    /// # Errors
    /// [`Error::BadHy4CachePage`] for a zero page size or a page past the
    /// table, [`Error::BadHy4CacheSlot`] for a row past capacity or `i32`.
    pub fn slot(&self, position: u32) -> Result<u32, Error> {
        if self.page_tokens == 0 {
            return Err(Error::BadHy4CachePage);
        }
        let page = position / self.page_tokens;
        let base = *self
            .page_bases
            .get(page as usize)
            .ok_or(Error::BadHy4CachePage)?;
        let row = u64::from(base) + u64::from(position % self.page_tokens);
        if row >= u64::from(self.capacity) || row > i32::MAX as u64 {
            return Err(Error::BadHy4CacheSlot);
        }
        Ok(row as u32)
    }

    /// Includes the query row itself; length is the final per-row attention
    /// count (attention_slots.zig:23).
    ///
    /// # Errors
    /// [`Error::ShortHy4KeyList`] when `output` cannot hold the window, or a
    /// slot refusal.
    pub fn sliding(&self, visible_end: u32, width: u32, output: &mut [u32]) -> Result<u32, Error> {
        let count = visible_end.min(width);
        if count as usize > output.len() {
            return Err(Error::ShortHy4KeyList);
        }
        let first = visible_end - count;
        for i in 0..count {
            output[i as usize] = self.slot(first + i)?;
        }
        Ok(count)
    }

    /// Compacts the sparse selector's positions (also used for DFly2 reuse) in
    /// their original order (`attention_slots.zig:31`).
    ///
    /// # Errors
    /// [`Error::NonCausalHy4Key`] for a position at or past `visible_end`,
    /// [`Error::ShortHy4KeyList`] for a short output, or a slot refusal.
    pub fn retained(
        &self,
        visible_end: u32,
        positions: &[i32],
        output: &mut [u32],
    ) -> Result<u32, Error> {
        let mut count: u32 = 0;
        for &position in positions {
            if position == -1 {
                continue;
            }
            if position < 0 || position as u32 >= visible_end {
                return Err(Error::NonCausalHy4Key);
            }
            if count as usize == output.len() {
                return Err(Error::ShortHy4KeyList);
            }
            output[count as usize] = self.slot(position as u32)?;
            count += 1;
        }
        Ok(count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: attention_slots.zig:42 "a 512-token window crosses a
    /// physically reordered cache page".
    #[test]
    fn a_512_token_window_crosses_a_physically_reordered_cache_page() {
        let cache = Cache {
            page_bases: &[512, 0],
            page_tokens: 512,
            capacity: 1024,
        };
        let mut keys = [0xffff_ffffu32; 513];
        for end in [511u32, 512, 513] {
            let count = cache.sliding(end, 512, &mut keys).unwrap();
            assert_eq!(end.min(512), count);
            assert_eq!(if end > 512 { 513 } else { 512 }, keys[0]);
            assert_eq!(
                if end > 512 { 0 } else { 512 + end - 1 },
                keys[count as usize - 1]
            );
            assert_eq!(0xffff_ffff, keys[count as usize]);
        }
    }

    /// Upstream: attention_slots.zig:54 "draft attention compacts masked
    /// target keys and future draft rows".
    #[test]
    fn draft_attention_compacts_masked_target_keys_and_future_draft_rows() {
        let cache = Cache {
            page_bases: &[8, 12, 0, 4, 16],
            page_tokens: 4,
            capacity: 20,
        };
        let frame = crate::dfly2_inputs::Frame {
            source_row: 2,
            anchor: 13,
            query_rows: 6,
        };
        let mut positions = [0i32; 16];
        crate::dfly2_inputs::reuse_indices(frame, &[0, 8, 10, 12, 13, -1], 3, 2, &mut positions)
            .unwrap();
        let mut keys = [0xffff_ffffu32; 16];
        let count = cache
            .retained(frame.anchor + 3, &positions, &mut keys)
            .unwrap();
        assert_eq!(&keys[..count as usize], &[8, 0, 2, 3, 4, 5, 6, 7]);
        assert_eq!(keys[count as usize], 0xffff_ffff);
        assert_eq!(
            cache.retained(frame.anchor + 2, &positions, &mut keys),
            Err(Error::NonCausalHy4Key)
        );
        assert_eq!(cache.slot(20), Err(Error::BadHy4CachePage));
    }
}
