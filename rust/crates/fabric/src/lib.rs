//! The two-Mac fabric: the MCDMA link daemon's protocol layers, the
//! typed packets over them, and the collectives the pair runs.
//!
//! Phase 3's port, bottom-up: the protocol layers (`layout`, `words`)
//! first — the shared mailbox's offsets and words, the release/acquire
//! walks — then the frames, packets, manifest, producer and collectives,
//! then the dlopen'd library and the cluster bring-up. The fakes
//! (`fake`, `link_fake`, `sendrecv_fake`) run the logic in-process, so
//! every layer tests on one Mac before the link's hardware exists.

pub mod alloc_cap;
pub mod collective;
pub mod cost;
pub mod decoder;
pub mod fake;
pub mod frames;
pub mod layout;
pub mod link_fake;
pub mod mailbox;
pub mod mailbox_host;
pub mod mailbox_layout;
pub mod mcdma;
pub mod mcdma_abi;
pub mod manifest;
pub mod metal_link;
pub mod packet;
pub mod prefill_source;
pub mod producer;
pub mod rdma;
pub mod registration;
pub mod roce_multi_guard;
pub mod roce_relay;
pub mod roce_relay_collectives;
pub mod roce_guard;
pub mod sendrecv;
pub mod sendrecv_fake;
pub mod stage_boot;
pub mod stage_config;
pub mod stage_driver;
pub mod stage_fixtures;
#[cfg(test)]
mod stage_fixtures_files;
#[cfg(test)]
mod stage_protocol_walks;
pub mod stage_frame;
pub mod stage_inbox;
pub mod stage_keepalive;
pub mod stage_net;
pub mod stage_payload;
pub mod stage_plan;
pub mod stage_ring;
pub mod stage_secret;
pub mod step_header;
pub mod step_message;
pub mod step_section;
#[cfg(test)]
pub(crate) mod step_fixtures;
pub mod mesh;
pub mod mesh_contract;
pub mod mesh_launch;
pub mod tp;
pub mod tp_gpu_cli;
pub mod verbs;
pub mod verbs_abi;
pub mod verbs_link;
pub mod verbs_qp;
pub mod wire;
pub mod words;
