//! Rank 0's engine command framing: the `Kind` codes and the ordered word reader
//! that rank 1's loop uses.
//!
//! Port of the host command-word portion of `zig/src/families/glm_dsa/follow.zig`
//! (`Kind`, `Reader`). The Engine calls, pair transport and snapshot GPU copies
//! are omitted; they need a device and a live pair link.

/// A command kind on the pair link.
///
/// Upstream: `follow.zig:11  pub const Kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Kind {
    Begin = 1,
    Chunk = 2,
    Window = 3,
    Keep = 4,
    Draft = 5,
    Release = 6,
    Save = 7,
    Restore = 8,
    Drop = 9,
}

impl Kind {
    /// Upstream: `std.enums.fromInt(Kind, k)`.
    #[must_use]
    pub fn from_u32(k: u32) -> Option<Kind> {
        match k {
            1 => Some(Kind::Begin),
            2 => Some(Kind::Chunk),
            3 => Some(Kind::Window),
            4 => Some(Kind::Keep),
            5 => Some(Kind::Draft),
            6 => Some(Kind::Release),
            7 => Some(Kind::Save),
            8 => Some(Kind::Restore),
            9 => Some(Kind::Drop),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReaderError {
    CommandOutOfStep,
}

impl std::fmt::Display for ReaderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("CommandOutOfStep")
    }
}

impl std::error::Error for ReaderError {}

/// A command's words, read in order; a short command is out of step with rank 0.
///
/// Upstream: `follow.zig:93  const Reader`.
#[derive(Clone, Copy, Debug)]
pub struct Reader<'a> {
    words: &'a [u32],
    at: usize,
}

impl<'a> Reader<'a> {
    #[must_use]
    pub fn new(words: &'a [u32]) -> Reader<'a> {
        Reader { words, at: 0 }
    }

    /// Upstream: `follow.zig:98  fn one`.
    ///
    /// # Errors
    /// [`ReaderError::CommandOutOfStep`] on a short command.
    pub fn one(&mut self) -> Result<u32, ReaderError> {
        if self.at >= self.words.len() {
            return Err(ReaderError::CommandOutOfStep);
        }
        self.at += 1;
        Ok(self.words[self.at - 1])
    }

    /// Upstream: `follow.zig:104  fn many`.
    ///
    /// # Errors
    /// [`ReaderError::CommandOutOfStep`] when fewer than `n` words remain.
    pub fn many(&mut self, n: usize) -> Result<&'a [u32], ReaderError> {
        if self.at.checked_add(n).is_none_or(|end| end > self.words.len()) {
            return Err(ReaderError::CommandOutOfStep);
        }
        self.at += n;
        Ok(&self.words[self.at - n..self.at])
    }

    /// The words not yet read.
    #[must_use]
    pub fn rest(&self) -> &'a [u32] {
        &self.words[self.at..]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: the reader walks single words and spans in order and refuses short commands.
    #[test]
    fn port_added_the_reader_walks_words_and_refuses_short_commands() {
        let mut r = Reader::new(&[1, 20, 30, 40]);
        assert_eq!(Kind::from_u32(r.one().unwrap()), Some(Kind::Begin));
        assert_eq!(r.one(), Ok(20));
        assert_eq!(r.many(2), Ok(&[30u32, 40][..]));
        assert_eq!(r.one(), Err(ReaderError::CommandOutOfStep));
        assert_eq!(Reader::new(&[7]).many(2), Err(ReaderError::CommandOutOfStep));
        assert_eq!(Kind::from_u32(0), None);
        assert_eq!(Kind::from_u32(9), Some(Kind::Drop));
    }
}
