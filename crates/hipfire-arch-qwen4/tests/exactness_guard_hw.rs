// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! The shipped 35B row-exact cells against this machine's real toolchain (no model, one GPU):
//! the compile environment and the `.text` digests of the cells' bound objects a load would
//! read, and the cell status they give.
//!
//! The test is `#[ignore]`d (it needs a HIP GPU of a listed architecture and a device
//! compiler). `EXACTNESS_GUARD_EXPECT` selects what it asserts:
//!
//! * `qualified`: the F32 and Q8 cells of the device's architecture are `Qualified` (the HIP
//!   7.16 control, default recipe);
//! * `refused:<text>`: both cells are refused and the one refusal line contains `<text>` (a
//!   forced difference such as `HIPFIRE_SCHED_PROFILE=max_ilp` in the environment, expect
//!   `HIPFIRE_SCHED_PROFILE`);
//! * unset: only print the identity and statuses.

use hipfire_arch_qwen4::gpu_forward::{
    moe35b_cell_bound_modules, moe35b_cell_status_of, Moe35bCellStatus,
};
use hipfire_arch_qwen4::GdnStateFormat;
use rdna_compute::Gpu;

#[test]
#[ignore = "needs a HIP GPU of a listed architecture and a device compiler"]
fn shipped_cells_follow_the_machines_toolchain() {
    let mut gpu = Gpu::init().expect("GPU");
    let identity = gpu.exactness_toolchain();
    println!("arch {}", gpu.arch);
    println!("toolchain {}", identity.toolchain());
    println!(
        "compile inputs {}",
        identity.compile_inputs_digest().unwrap_or("(not read)")
    );
    let statuses: Vec<_> = [GdnStateFormat::F32, GdnStateFormat::Q8]
        .into_iter()
        .map(|gdn| (gdn, moe35b_cell_status_of(&mut gpu, gdn)))
        .collect();
    for (gdn, status) in &statuses {
        println!("cell {gdn:?}: {status:?}");
    }
    let mut modules = moe35b_cell_bound_modules(&gpu.arch_caps, GdnStateFormat::F32);
    for module in moe35b_cell_bound_modules(&gpu.arch_caps, GdnStateFormat::Q8) {
        if !modules.contains(&module) {
            modules.push(module);
        }
    }
    let identity = gpu.exactness_toolchain_with_objects(&modules);
    for module in modules {
        println!(
            "object {module} {}",
            identity.object_digest(module).unwrap_or("(not built)")
        );
    }
    match std::env::var("EXACTNESS_GUARD_EXPECT").ok().as_deref() {
        None | Some("") => {}
        Some("qualified") => {
            for (gdn, status) in &statuses {
                assert!(status.qualified(), "{gdn:?}: {status:?}");
            }
        }
        Some(expect) => {
            let text = expect
                .strip_prefix("refused:")
                .expect("EXACTNESS_GUARD_EXPECT is `qualified` or `refused:<text>`");
            for (gdn, status) in &statuses {
                match status {
                    Moe35bCellStatus::Toolchain(refusal) => {
                        assert!(refusal.reason().contains(text), "{gdn:?}: {refusal}")
                    }
                    other => panic!("{gdn:?}: expected a toolchain refusal, got {other:?}"),
                }
            }
        }
    }
}
