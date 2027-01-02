//! The living-memory text pipeline.
//!
//! Port of `zig/src/living/`.

pub mod editor;
pub mod families;
pub mod affine;
pub mod choice;
#[cfg(test)]
mod commit_test;
#[cfg(test)]
mod correction_test;
#[cfg(test)]
mod host_test;
#[cfg(test)]
mod pocket_forget_test;
pub mod family;
pub mod learn_shape;
pub mod host;
pub mod learner;
pub mod lesson_examples;
pub mod lesson_route;
pub mod memory;
pub mod memory_controller;
pub mod neuron;
pub mod pocket;
pub mod pocket_audit;
pub mod pocket_clock;
pub mod pocket_correction;
pub mod pocket_dump;
pub mod pocket_fit;
pub mod pocket_forget;
pub mod pocket_joint;
pub mod pocket_load;
pub mod pocket_locate;
pub mod pocket_mark;
pub mod pocket_round;
pub mod pocket_save;
pub mod pocket_selection;
pub mod pocket_pack;
pub mod pocket_place;
pub mod pocket_prefix;
#[cfg(test)]
mod pocket_quiet_legacy_test;
pub mod pocket_quiet;
pub mod pocket_read;
pub mod pocket_shrink;
pub mod pocket_vacancy;
pub mod pocket_values;
pub mod probe;
pub mod restart_fixture;
#[cfg(test)]
mod fixed_shards_test;
pub mod router;
pub mod shards;
pub mod slide_registry;
pub mod subspace;
pub mod whole;
pub mod widths;
pub mod train_mode;
pub mod trainer;
