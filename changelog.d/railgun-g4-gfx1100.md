### Changes: railgun gfx1100 G4 receipt

- **Added (internal, default off, not wired into any route): railgun pins an exact-gfx1100 (7900 XTX) G4 silicon table and admits it only for full dependent traces on the probed stack.** A requalification on a 7900 XTX (2026-11-30, sha256 `da2cf3b4…ba1a`, a redacted re-signing of `eef9923e…17b6` with the host name and local paths removed) backs all four gfx1100 cache rows at their own rungs: 0 stale in 1,048,576 trials each. Every row's discriminating control was stale: `raw_vmem@wait` 182,896/245,760, `raw_smem@wait_vmem` 147,456/245,760, and `war`/`waw`/`war_pre_writer@none` 245,760/245,760. The table records the live stack it ran under (kernel, amdgpu build, ROCm, loaded ME/MEC/PFP/RLC/MES/IMU firmware, queue settings) and each rung's exact packet dwords; `g4_probe` now writes both. It is checked in with its SSHSIG signature and its six invocation receipts under `crates/railgun/receipts/g4/gfx1100/`. The earlier entries saying "no gfx1100 G4 receipt exists" are out of date. The 2026-11-02 table recorded no loaded firmware, so it is not pinned. `railgun::g4::plan_with_pinned_g4` (and `Gpu::railgun_plan_with_pinned_g4`) admits the table only when every check below passes:
  - the digest matches the pin;
  - the Ed25519 signature verifies under a pinned trust-root key;
  - every invocation hash, count and control checks out;
  - every live-stack field equals the probed one;
  - a fresh table attaches exactly four rows;
  - every mutable hazard resource is local `hipMalloc` VRAM in the caller's ledger;
  - the plan equals the `TierD` plan with a RAW edge and `WaitIdle + InterNode` at every boundary.

  Otherwise the strict `UnreceiptedSystem` plan stays. Product lowering is unchanged, and the Raon owner is not opted in.
