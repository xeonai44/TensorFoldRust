//! Folded Memory Weights: whitening, gating, routing, chunking and bank composition.
//!
//! Port of `zig/src/living/memory/`.

use std::fmt;

pub mod bank;
pub mod bridges;
pub mod chunker;
pub mod cluster_index;
pub mod compress;
pub mod compose;
pub mod cuda_bridge;
pub mod gate;
pub mod journal;
pub mod quant;
pub mod store;
pub mod teach;
pub mod types;
pub mod unit_store;
pub mod whitener;

/// Errors shared by the living-memory bank modules.
///
/// Upstream: the Zig error sets (`error.EmptyCalibration`, `BankNotCalibrated`,
/// `EmptyChunk`, `UnitIdExhausted`, `EpochExhausted`) plus a backend message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    EmptyCalibration,
    BankNotCalibrated,
    EmptyChunk,
    UnitIdExhausted,
    EpochExhausted,
    Backend(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::EmptyCalibration => f.write_str("EmptyCalibration"),
            Error::BankNotCalibrated => f.write_str("BankNotCalibrated"),
            Error::EmptyChunk => f.write_str("EmptyChunk"),
            Error::UnitIdExhausted => f.write_str("UnitIdExhausted"),
            Error::EpochExhausted => f.write_str("EpochExhausted"),
            Error::Backend(s) => f.write_str(s),
        }
    }
}

impl std::error::Error for Error {}

#[cfg(test)]
mod bank_test;
