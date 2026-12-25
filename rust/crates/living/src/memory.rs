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
pub mod lesson;
pub mod load;
pub mod quant;
pub mod save;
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
    BadLivingWeights,
    LivingWeightsInexact,
    LivingWeightsArchMismatch,
    LivingWeightsUnchecked,
    LivingWeightsCorrupt,
    BadSafetensors,
    BadTensorShape,
    MissingMetadata,
    MissingTensor,
    BadDeltaFrame,
    VersionExhausted,
    TooManyRecords,
    PathAlreadyExists,
    AccessDenied,
    IsDir,
    MissingLessonUnit,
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
            Error::BadLivingWeights => f.write_str("BadLivingWeights"),
            Error::LivingWeightsInexact => f.write_str("LivingWeightsInexact"),
            Error::LivingWeightsArchMismatch => f.write_str("LivingWeightsArchMismatch"),
            Error::LivingWeightsUnchecked => f.write_str("LivingWeightsUnchecked"),
            Error::LivingWeightsCorrupt => f.write_str("LivingWeightsCorrupt"),
            Error::BadSafetensors => f.write_str("BadSafetensors"),
            Error::BadTensorShape => f.write_str("BadTensorShape"),
            Error::MissingMetadata => f.write_str("MissingMetadata"),
            Error::MissingTensor => f.write_str("MissingTensor"),
            Error::BadDeltaFrame => f.write_str("BadDeltaFrame"),
            Error::VersionExhausted => f.write_str("VersionExhausted"),
            Error::TooManyRecords => f.write_str("TooManyRecords"),
            Error::PathAlreadyExists => f.write_str("PathAlreadyExists"),
            Error::AccessDenied => f.write_str("AccessDenied"),
            Error::IsDir => f.write_str("IsDir"),
            Error::MissingLessonUnit => f.write_str("MissingLessonUnit"),
            Error::Backend(s) => f.write_str(s),
        }
    }
}

impl std::error::Error for Error {}

impl From<store::Error> for Error {
    fn from(e: store::Error) -> Error {
        match e {
            store::Error::BadLivingWeights => Error::BadLivingWeights,
            store::Error::LivingWeightsCorrupt => Error::LivingWeightsCorrupt,
            store::Error::BadSafetensors => Error::BadSafetensors,
            store::Error::BadTensorShape => Error::BadTensorShape,
            store::Error::MissingMetadata => Error::MissingMetadata,
            store::Error::MissingTensor => Error::MissingTensor,
            store::Error::TooManyRecords => Error::TooManyRecords,
            store::Error::PathAlreadyExists => Error::PathAlreadyExists,
            store::Error::AccessDenied => Error::AccessDenied,
            store::Error::Io(s) => Error::Backend(s),
            other => Error::Backend(other.to_string()),
        }
    }
}

#[cfg(test)]
mod bank_test;
#[cfg(test)]
mod durable_test;
#[cfg(test)]
mod exact_test;
#[cfg(test)]
mod replay_test;
#[cfg(test)]
mod transaction_test;
#[cfg(test)]
mod validate_test;
