//! Gather Hy4-flash's selected affine Engram rows from the mapped checkpoint.
//!
//! Port of `zig/src/families/hy4_flash/engram_rows.zig` (93 lines). The
//! `madvise(WILLNEED)` read-ahead hint `engram_rows.zig:9  fn willNeed` is an
//! OS hint on the mapping and is not applied here; `adviseRandom` is likewise
//! skipped.

use tensorfold_core::quant::convert;
use tensorfold_core::quant::mlx_dequant;
use tensorfold_core::quant::slice::{self, Span};
use tensorfold_safetensors::DType;

use crate::engram::{self, EngramConfig, TokenMap};
use crate::loader::Loaded;
use crate::rank_weights::Affine;

const GROUP: usize = 32;

/// The module's refusals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnknownEngramLayer,
    BadEngramGeometry,
    BadEngramOutput,
    Overflow,
    Quant,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::UnknownEngramLayer => "UnknownEngramLayer",
            Error::BadEngramGeometry => "BadEngramGeometry",
            Error::BadEngramOutput => "BadEngramOutput",
            Error::Overflow => "Overflow",
            Error::Quant => "UnexpectedTensor",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

fn engram_config(text: &crate::config::Text) -> EngramConfig {
    EngramConfig {
        lookup_table_size: text.engram_lookup_table_size,
        pad_id: text.engram_pad_id,
        seed: text.engram_seed,
        max_ngram_size: text.engram_max_ngram_size,
        n_head_per_ngram: text.engram_n_head_per_ngram,
        layer_head_vocab_sizes: text.engram_layer_head_vocab_sizes.clone(),
    }
}

/// Upstream: `engram_rows.zig:22  pub const Table`.
#[derive(Clone, Debug)]
pub struct Table<'a> {
    pub map: TokenMap<'a>,
    pub hash: engram::Layer,
    pub affine: Affine<'a>,
    pub width: usize,
}

impl<'a> Table<'a> {
    /// Upstream: `engram_rows.zig:29  Table.open`.
    ///
    /// # Errors
    /// [`Error::UnknownEngramLayer`] for a layer outside `engram_layer_ids`,
    /// an Engram hash/map refusal, [`Error::BadEngramGeometry`], or a
    /// checkpoint refusal.
    pub fn open(
        model: &'a Loaded,
        layer_number: u32,
    ) -> Result<Table<'a>, crate::loader::Error> {
        let text = &model.config.text_config;
        let config = engram_config(text);
        if !text.engram_layer_ids.contains(&layer_number) {
            return Err(Error::UnknownEngramLayer.into());
        }
        let hash = engram::Layer::open(&config, layer_number)?;
        let rows = text.engram_rows(layer_number)?;
        let width = (text.engram_n_embed_per_ngram / engram::HEADS as u32) as usize;
        if width == 0 || width % GROUP != 0 {
            return Err(Error::BadEngramGeometry.into());
        }
        let layer = layer_number - 1;
        let lookup = model.checkpoint.expect(
            &format!("model.layers.{layer}.engram_layer.lookup_table"),
            DType::I32,
            &[text.engram_lookup_table_size as usize],
        )?;
        let map = TokenMap::open(lookup.data, &config)?;
        let prefix = format!("model.layers.{layer}.engram_layer.multi_head_embedding.embedding");
        let words = model.checkpoint.expect(
            &format!("{prefix}.weight"),
            DType::U32,
            &[rows, width * usize::from(model.bits) / 32],
        )?;
        let scales = model.checkpoint.expect(
            &format!("{prefix}.scales"),
            DType::BF16,
            &[rows, width / GROUP],
        )?;
        let biases = model.checkpoint.expect(
            &format!("{prefix}.biases"),
            DType::BF16,
            &[rows, width / GROUP],
        )?;
        Ok(Table {
            map,
            hash,
            affine: Affine::from_host(mlx_dequant::Host {
                words,
                scales,
                biases,
                bits: model.bits,
                group: GROUP as u16,
            }),
            width,
        })
    }

    /// The table rows a token window reads, one a column (upstream
    /// `engram_rows.zig:54  Table.windowRows`).
    #[must_use]
    pub fn window_rows(&self, window: [u32; engram::ORDER]) -> [u32; engram::COLUMNS] {
        self.hash.hash(&self.map, window)
    }

    /// Upstream: `engram_rows.zig:58  Table.elementsPerToken`.
    #[must_use]
    pub fn elements_per_token(&self) -> usize {
        engram::COLUMNS * self.width
    }

    /// Each window is current token first, then older tokens, padded by the
    /// caller for a new stream (upstream `engram_rows.zig:62  Table.gather`).
    ///
    /// # Errors
    /// [`Error::BadEngramOutput`] for a wrong output length, or a dequant or
    /// slice refusal.
    pub fn gather(
        &self,
        windows: &[[u32; engram::ORDER]],
        output: &mut [u16],
    ) -> Result<(), crate::loader::Error> {
        let cells = windows
            .len()
            .checked_mul(self.elements_per_token())
            .ok_or(Error::Overflow)?;
        if output.len() != cells {
            return Err(Error::BadEngramOutput.into());
        }
        if windows.is_empty() {
            return Ok(());
        }
        let mut spans = Vec::with_capacity(windows.len() * engram::COLUMNS);
        for window in windows {
            for row in self.hash.hash(&self.map, *window) {
                let index = row as usize;
                spans.push(Span {
                    from: index,
                    to: index + 1,
                });
            }
        }
        let host = self.affine.host();
        let words = slice::take_rows(&host.words, &spans);
        let scales = slice::take_rows(&host.scales, &spans);
        let biases = slice::take_rows(&host.biases, &spans);
        let values = mlx_dequant::dequant(
            &words.tensor(),
            &scales.tensor(),
            &biases.tensor(),
            GROUP,
        )
        .map_err(|_| Error::Quant)?;
        for (word, value) in output.iter_mut().zip(values) {
            *word = convert::bf16(value);
        }
        Ok(())
    }

}
