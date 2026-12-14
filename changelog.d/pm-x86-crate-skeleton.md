### Changes

- **PeaceMaker x86-64 backend: added the `peacemaker-x86` crate skeleton (build-time only).** `lib.rs` freezes the nineteen authored `FormId`s and the validated typed schema (registers, memory operands, rows, encoding choices, instructions, errors). The runtime-leak test in `peacemaker-ir` now runs `cargo metadata --all-features`, forbids `peacemaker-x86` and adds `hipfire-cpu` and `hipfire-dispatch` as roots. `hipfire-cpu`'s `build.rs` declares `cfg(pm_cpu_qt53)` unconditionally. Nothing is wired into dispatch, and no runtime code changes.
