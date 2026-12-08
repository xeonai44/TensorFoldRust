# Vendored agent skills

Three open Rust skill sets, vendored into `.agents/skills/` (the shared
agent-skills location most coding agents read), and installed into the
user profiles (`~/.agents/skills`, `~/.copilot/skills`, `~/.claude/skills`).
Each skill is a folder with a `SKILL.md` (frontmatter: name, description).

## rewrite-rs/skills (BSD-3-Clause)

<https://github.com/rewrite-rs/skills> — Rust craft, porting, workflow and
misc skills: `idiomatic-rust`, `ownership-not-clone`, `rust-errors`,
`type-driven-design`, `rust-api-design`, `async-rust`, `unsafe-rust`,
`rust-performance`, `rust-concurrency`, `rust-observability`, `rust-docs`;
`port-to-rust` plus one per source language (C, C++, Go, Java, Python,
TypeScript); `rust-testing`, `rust-code-review`, `rust-skills-map`,
`setup-rust-skills`; `rust-supply-chain`, `rust-macros`, `rust-serde`,
`rust-ffi`, `setup-rust-ci`, `setup-rust-pre-commit`.

## morganlinton/BeautifulRust (MIT)

<https://github.com/morganlinton/BeautifulRust> — distilled from the Google
Rust Style Guide, Rust API Guidelines, Effective Rust, Rust Design
Patterns, and Microsoft's Pragmatic Rust Guidelines: `rust-best-practices`
(with per-source digests under `references/`), `rust-review`, `rust-port`.

## huiali/rust-skills (MIT)

<https://github.com/huiali/rust-skills> — the 39-skill expert layer routed
by `rust-skill`/`rust-skill-index`: ownership, mutability, concurrency,
async, errors, unsafe/FFI, performance, macros, pinning, type-driven design,
web/auth/middleware, and the systems specializations (embedded, eBPF, GPU,
DPDK, distributed).

## How this port uses them

- `port-to-rust` is the parity contract this project's tranche discipline
  follows: behaviour-preserving moves only, tests characterized against the
  source, parity proven not asserted, `PORTING.md` notes for the reviewer.
- `rust-best-practices` and `idiomatic-rust` govern the shape of new code;
  `unsafe-rust` is the standard the port's raw-pointer patterns (and their
  SAFETY notes) follow; `rust-testing` is the exactness-walks discipline.
- `rust-skills-map` routes the rest when a tranche hits its area.

The `evals/` folders belong to the upstream projects' own eval harnesses
and are inert here.
