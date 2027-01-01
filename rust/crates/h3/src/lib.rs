//! H3: the host side (port of `zig/src/families/h3`).

pub mod block;
pub mod case_tables;
pub mod cuda_lib;
pub mod cuda_weights_host;
pub mod cuda_loop;
pub mod cuda_validation;
pub mod checkpoint;
pub mod clock;
pub mod edit_options;
pub mod euler;
pub mod geometry;
pub mod image_decoder;
pub mod image_decoder_host;
pub mod image_decoder_reference;
pub mod image_encoder_host;
pub mod load_barrier;
pub mod modulation;
pub mod modulation_shape;
pub mod reference_decode;
pub mod picture;
pub mod picture_prompt;
pub mod picture_reference;
pub mod picture_vae;
pub mod prompt;
pub mod prompt_case;
pub mod prompt_weights;
pub mod prompt_reference;
pub mod qwen_copy;
pub mod report;
pub mod schedule;
pub mod schedule_replace;
pub mod read_ahead;

#[cfg(test)]
mod prompt_case_walks;
#[cfg(test)]
mod image_decoder_host_walks;
#[cfg(test)]
mod image_decoder_walks;
#[cfg(test)]
mod picture_reference_walks;
#[cfg(test)]
mod picture_vae_walks;
