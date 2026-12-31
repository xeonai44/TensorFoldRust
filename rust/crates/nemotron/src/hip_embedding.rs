//! Nemotron-H's token table stored bf16: its rows kept as the file holds
//! them, gathered with no arithmetic.
//!
//! Port of the host loader of `zig/src/families/nemotron/hip/embedding.zig`
//! (124 lines): `read` `:11`-`:18` and its two inline walks `:73`, `:106`.
//! The device gather launch and round sender stay unported; the vocabulary
//! guard is `hip_round::check_windows` (upstream `round.Plan.send`).

use tensorfold_core::quant::dense::{self, DenseError};
use tensorfold_safetensors::DType;

use crate::config::Config;
use crate::hip_tensors;

/// Why the bf16 token-table loader refused.
#[derive(Debug)]
pub enum Error {
    /// The dense reader refused (missing tensor or conversion failure).
    Dense(DenseError),
    /// The tensor is not a bf16 `[vocab, hidden]` table.
    UnexpectedTensor,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Dense(e) => write!(f, "{e:?}"),
            Error::UnexpectedTensor => f.write_str("UnexpectedTensor"),
        }
    }
}

impl std::error::Error for Error {}

/// The bf16 table `t` holds, its file bytes shared and not widened:
/// `[vocab, hidden]`, else [`Error::UnexpectedTensor`].
///
/// Upstream: `embedding.zig:11  pub fn read`.
/// Labelled adaptation: upstream's `quant.Host` union has a dense branch;
/// the port's `quant::dense::read_stored` returns the dense host directly.
///
/// # Errors
/// [`Error::Dense`] when the table is missing or unreadable,
/// [`Error::UnexpectedTensor`] when it is not bf16 `[vocab, hidden]`.
pub fn read<'a>(t: &'a impl dense::Source, c: &Config) -> Result<dense::Host<'a>, Error> {
    let h = dense::read_stored(t, hip_tensors::EMBED).map_err(Error::Dense)?;
    let w = &h.weight;
    if w.dtype != DType::BF16
        || w.shape.len() != 2
        || w.shape[0] != c.vocab
        || w.shape[1] != c.hidden
    {
        return Err(Error::UnexpectedTensor);
    }
    Ok(h)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::{Path, PathBuf};

    use tensorfold_core::checkpoint::Checkpoint;
    use tensorfold_core::checkpoint_fixture::{self, Entry};
    use tensorfold_core::quant::{convert, types};
    use tensorfold_safetensors::Tensor;

    use crate::config::{self, Why};
    use crate::hip_round::{self, RoundError, Window};

    const ROWS: usize = 5;
    const HIDDEN: usize = 8;

    /// A small table of every kind of bf16 pattern: signed zeros, a subnormal,
    /// infinities, NaNs and a mixed hash.
    fn pattern(out: &mut [u16]) {
        const SPECIAL: [u16; 8] = [
            0x0000, 0x8000, 0x0001, 0x7F80, 0xFF80, 0x7FC1, 0xFFFF, 0x3F80,
        ];
        for (i, v) in out.iter_mut().enumerate() {
            *v = if i < SPECIAL.len() {
                SPECIAL[i]
            } else {
                ((i + 1).wrapping_mul(0x9E37) ^ (i >> 3).wrapping_mul(0x7F4B)) as u16
            };
        }
    }

    /// The Lightning config cut down to a `ROWS` x `HIDDEN` table.
    fn small() -> Config {
        let mut why = Why::default();
        let mut c = config::parse(include_bytes!("../fixtures/config.json"), &mut why)
            .expect("the Lightning fixture parses");
        c.vocab = ROWS;
        c.hidden = HIDDEN;
        c.embed_bf16 = true;
        c
    }

    fn write(dir: &Path, name: &str, dtype: &str, shape: &[usize], bytes: &[u8]) {
        let entry = Entry {
            name,
            dtype,
            shape,
            bytes,
        };
        checkpoint_fixture::write(&dir.join("model.safetensors"), &[entry]).unwrap();
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("tf-hip-embed-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// The checkpoint as the loader's table reads it: tensors by name, no
    /// width of its own.
    struct Table<'a> {
        ck: &'a Checkpoint,
    }

    impl dense::Source for Table<'_> {
        fn get(&self, key: &str) -> Result<Tensor<'_>, types::Error> {
            self.ck.get(key).map_err(|_| types::Error::UnexpectedTensor)
        }

        fn has(&self, key: &str) -> bool {
            self.ck.has(key)
        }
    }

    fn opened(dir: &Path) -> Checkpoint {
        Checkpoint::open(dir).expect("the fixture checkpoint opens")
    }

    /// Mirrors `embedding.zig:73` test "the gathered rows are the file's
    /// bytes, first row and last, widened exactly; an id past the table is
    /// refused".
    #[test]
    fn gathered_rows_are_the_files_bytes_widened_exactly_and_an_id_past_the_table_is_refused() {
        let dir = temp_dir("gather");
        let mut values = [0u16; ROWS * HIDDEN];
        pattern(&mut values);
        let file: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let name = format!("{}.weight", hip_tensors::EMBED);
        write(&dir, &name, "BF16", &[ROWS, HIDDEN], &file);
        let ck = opened(&dir);
        let c = small();
        let table = Table { ck: &ck };
        let h = read(&table, &c).expect("the bf16 table loads");
        assert_eq!(h.weight.dtype, DType::BF16);
        assert_eq!(h.weight.shape, [ROWS, HIDDEN]);
        assert_eq!(h.weight.data.as_ref(), file.as_slice());
        // the row the gather launch reads for `id`: `hidden` values at
        // id * hidden, as stored
        for id in [0usize, 1, ROWS - 2, ROWS - 1] {
            let row = &h.weight.data[id * HIDDEN * 2..][..HIDDEN * 2];
            assert_eq!(&file[id * HIDDEN * 2..][..HIDDEN * 2], row);
            let tensor = h.weight.tensor();
            let widened = convert::float32(&tensor).expect("bf16 widens");
            for col in 0..HIDDEN {
                let stored = u16::from_le_bytes(row[col * 2..][..2].try_into().unwrap());
                let bits =
                    u32::from_le_bytes(widened[(id * HIDDEN + col) * 4..][..4].try_into().unwrap());
                assert_eq!((stored as u32) << 16, bits);
            }
        }
        // no kernel bounds an id: a round refuses one at the table's row count
        // before its plan is written
        let vocab = ROWS;
        let last = [Window {
            desc: 0,
            pos: 0,
            tokens: &[ROWS as u32],
        }];
        assert_eq!(
            Err(RoundError::TokenOutsideVocabulary),
            hip_round::check_windows(4, 1, vocab, &last)
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Mirrors `embedding.zig:106` test "a table that is not bf16 [vocab,
    /// hidden] is refused".
    #[test]
    fn a_table_that_is_not_bf16_vocab_hidden_is_refused() {
        let c = small();
        let dir = temp_dir("f32");
        let wide = [0f32; ROWS * HIDDEN];
        let bytes: Vec<u8> = wide.iter().flat_map(|v| v.to_le_bytes()).collect();
        let name = format!("{}.weight", hip_tensors::EMBED);
        write(&dir, &name, "F32", &[ROWS, HIDDEN], &bytes);
        let ck = opened(&dir);
        let table = Table { ck: &ck };
        assert!(matches!(read(&table, &c), Err(Error::UnexpectedTensor)));
        let _ = std::fs::remove_dir_all(&dir);

        let dir = temp_dir("short");
        let mut short = [0u16; (ROWS - 1) * HIDDEN];
        pattern(&mut short);
        let bytes: Vec<u8> = short.iter().flat_map(|v| v.to_le_bytes()).collect();
        write(&dir, &name, "BF16", &[ROWS - 1, HIDDEN], &bytes);
        let ck = opened(&dir);
        let table = Table { ck: &ck };
        assert!(matches!(read(&table, &c), Err(Error::UnexpectedTensor)));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
