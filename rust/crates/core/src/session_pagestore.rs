//! The bytes behind the pool's pages: a family's tensor of pages, read and
//! written a page run at a time.
//!
//! Port of `zig/src/sessions/pagestore.zig` (129 lines).

use crate::session_pool::{Family, Pool};

/// A page store's refusal.
///
/// Upstream: the stores' `anyerror`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// The buffer is not the pages' bytes.
    BadLength,
    /// A device store's own failure.
    Backend(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::BadLength => f.write_str("BadLength"),
            Error::Backend(text) => f.write_str(text),
        }
    }
}

impl std::error::Error for Error {}

/// The page bytes a session store reads and writes.
///
/// Upstream: `pagestore.zig:8  pub const PageStore` (a pointer and vtable; the
/// port's trait).
pub trait PageStore {
    /// Family `fam`'s pages, back to back into `dst` (pages.len x a page's
    /// bytes).
    fn read(&mut self, fam: u32, pages: &[u32], dst: &mut [u8]) -> Result<(), Error>;
    /// `src` (pages.len x a page's bytes) into family `fam`'s pages.
    fn write(&mut self, fam: u32, pages: &[u32], src: &[u8]) -> Result<(), Error>;
    /// One page's rows of family `fam` into another page (copy on write of a
    /// RAM resume's partial page).
    fn copy_page(&mut self, fam: u32, src: u32, dst: u32) -> Result<(), Error>;
    /// Round thread: a point after every row the compute stream has written so
    /// far.
    fn fence(&mut self) -> Result<u64, Error>;
    /// Before reads: wait until the fence's rows are visible.
    fn wait_fence(&mut self, token: u64) -> Result<(), Error>;
    /// After writes: make them visible to the compute stream.
    fn publish(&mut self) -> Result<(), Error>;
}

/// Every family's pages in host memory: [familyTensorPages x page bytes] a
/// family, zeroed (the null page stays zero).
///
/// Upstream: `pagestore.zig:48  pub const HostPool`.
pub struct HostPool<'a> {
    pub page: u32,
    pub families: &'a [Family<'a>],
    pub tensors: Vec<Vec<u8>>,
}

impl<'a> HostPool<'a> {
    /// The host pages of every family in `p`.
    ///
    /// Upstream: `pagestore.zig:54  pub fn init`.
    pub fn init(p: &Pool<'a>) -> HostPool<'a> {
        let tensors = p
            .layout
            .families
            .iter()
            .map(|f| {
                vec![
                    0u8;
                    p.book.family_tensor_pages(*f) as usize * f.page_bytes(p.book.page) as usize
                ]
            })
            .collect();
        HostPool { page: p.book.page, families: p.layout.families, tensors }
    }

    /// One page of family `fam` (a view).
    ///
    /// Upstream: `pagestore.zig:78  pub fn pageOf`.
    pub fn page_of(&mut self, fam: u32, pg: u32) -> &mut [u8] {
        let n = self.families[fam as usize].page_bytes(self.page) as usize;
        &mut self.tensors[fam as usize][pg as usize * n..][..n]
    }
}

impl PageStore for HostPool<'_> {
    fn read(&mut self, fam: u32, pages: &[u32], dst: &mut [u8]) -> Result<(), Error> {
        let n = self.families[fam as usize].page_bytes(self.page) as usize;
        if dst.len() != pages.len() * n {
            return Err(Error::BadLength);
        }
        for (i, pg) in pages.iter().enumerate() {
            dst[i * n..][..n].copy_from_slice(self.page_of(fam, *pg));
        }
        Ok(())
    }

    fn write(&mut self, fam: u32, pages: &[u32], src: &[u8]) -> Result<(), Error> {
        let n = self.families[fam as usize].page_bytes(self.page) as usize;
        if src.len() != pages.len() * n {
            return Err(Error::BadLength);
        }
        for (i, pg) in pages.iter().enumerate() {
            self.page_of(fam, *pg).copy_from_slice(&src[i * n..][..n]);
        }
        Ok(())
    }

    fn copy_page(&mut self, fam: u32, src: u32, dst: u32) -> Result<(), Error> {
        if src == dst {
            return Ok(());
        }
        let n = self.families[fam as usize].page_bytes(self.page) as usize;
        let t = &mut self.tensors[fam as usize];
        // Two disjoint page views of one tensor, without a copy.
        let (from, to): (&[u8], &mut [u8]) = if src < dst {
            let (a, b) = t.split_at_mut(dst as usize * n);
            (&a[src as usize * n..][..n], &mut b[..n])
        } else {
            let (a, b) = t.split_at_mut(src as usize * n);
            (&b[..n], &mut a[dst as usize * n..][..n])
        };
        to.copy_from_slice(from);
        Ok(())
    }

    fn fence(&mut self) -> Result<u64, Error> {
        Ok(0)
    }

    fn wait_fence(&mut self, _token: u64) -> Result<(), Error> {
        Ok(())
    }

    fn publish(&mut self) -> Result<(), Error> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session_pool::Layout;

    /// Mirrors `pagestore.zig:111`: host pool pages round-trip through the
    /// interface.
    #[test]
    fn host_pool_pages_round_trip_through_the_interface() {
        let fams = [
            Family { name: "comp", ratio: 1, row_bytes: 8, split: false },
            Family { name: "ik", ratio: 2, row_bytes: 4, split: false },
        ];
        let p = Pool::init(Layout { families: &fams, page: 16 }, 64, 1, 0).unwrap();
        let mut h = HostPool::init(&p);
        let mut src = [0u8; 2 * 128];
        for (i, b) in src.iter_mut().enumerate() {
            *b = (i * 7 + 3) as u8;
        }
        h.write(0, &[3, 1], &src).unwrap();
        let mut dst = [0u8; 2 * 128];
        h.read(0, &[3, 1], &mut dst).unwrap();
        assert_eq!(src, dst);
        h.copy_page(0, 3, 0).unwrap();
        assert_eq!(h.page_of(0, 0), &src[..128]);
        assert!(h.page_of(0, p.book.null_page).iter().all(|&b| b == 0));
        assert_eq!(h.read(1, &[0], &mut dst).err(), Some(Error::BadLength));
    }
}
