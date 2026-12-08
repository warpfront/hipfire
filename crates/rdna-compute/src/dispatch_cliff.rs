// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Dispatch-cliff pad for short gfx1201 launches.
//!
//! On exact gfx1201 a launch whose total thread count (`grid.x * grid.y * grid.z * block`, i.e.
//! the workgroup count times the workgroup size) lies just under a multiple of 65536 pays a
//! fixed extra launch latency when the kernel itself is short. Measured on one Radeon AI PRO R9700
//! (gfx1201) with an empty kernel in a HIP stream, chain time per launch: 256 workgroups of 256
//! threads (65536) take 14.6 us, 252 take 2.6 us and 257 take 2.8 us; the slow window is
//! `(k * 65536 - ~4096, k * 65536]` (workgroup counts 2033..=2048 at 32 threads, 253..=256 at 256,
//! 61..=64 at 1024), independent of block shape, kernarg size and VGPR use, present under hipGraph
//! replay, and gone for workgroups with 32 KiB or more of LDS. The penalty fades once the kernel
//! runs for about 2 us.
//!
//! One extra workgroup on `grid.x` leaves the window. That is only free for a short kernel: a
//! kernel that runs long enough for the machine's wave slots to matter can take a second round
//! for the extra workgroup (`gemv_mq6g256v2` M = 2048, K = 4096: 15.6 -> 24.5 us padded; the
//! one-row BF16 otile GEMV at K = 2048 is already 26 us and gains nothing). So the launch funnel
//! pads only the kernels below, whose padded form was measured faster on their production shape;
//! each returns before any load or store when its `blockIdx.x` is past its work and never reads
//! `gridDim.x`.
//!
//! | launch (production shape)                           | unpadded | padded |
//! |-----------------------------------------------------|---------:|-------:|
//! | `qwen4_moe_rotate128_i8` (K = 512, 2048 workgroups) | 14.7 us  | 4.3 us |
//! | `hyper_write_f32`, `add_f32` at 8 rows x 8192       | ~14 us   | ~3 us  |
//!
//! Retained PM4 replay pays the cliff the same way (`hyper_write_f32` 12.0 -> 1.9 us per launch,
//! `add_f32` 12.3 -> 1.0 us).
//!
//! Every other launch, and every other architecture, keeps its grid.

/// The cliff edges are the multiples `k * 65536` for `k` in `1..=EDGE_MULTIPLES`.
const EDGE_MULTIPLES: u64 = 3;
/// Width in threads of the slow window below each edge (half-open: `(edge - BAND, edge]`).
const BAND: u64 = 4096;
const EDGE: u64 = 65536;

/// Whether a launch of `threads` total threads sits in a slow window.
pub(crate) fn in_cliff_window(threads: u64) -> bool {
    (1..=EDGE_MULTIPLES).any(|k| {
        let edge = k * EDGE;
        threads > edge - BAND && threads <= edge
    })
}

/// Kernels whose padded launch is measured faster and whose body returns early past its work.
const PADDED: &[&str] = &[
    "add_f32",
    "copy_f32_buffer",
    "hyper_write_f32",
    "qwen4_moe_rotate128_i8",
];

fn padded_kernel(kernel: &str) -> bool {
    PADDED.contains(&kernel)
}

/// Lab switch: the A/B examples turn the pad off to time and byte-compare the unpadded launch.
#[cfg(feature = "lab")]
static LAB_DISABLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Lab only: `true` launches every grid unpadded (process-wide), `false` restores the pad.
#[cfg(feature = "lab")]
pub fn lab_set_disabled(disabled: bool) {
    LAB_DISABLED.store(disabled, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(feature = "lab")]
fn lab_disabled() -> bool {
    LAB_DISABLED.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(not(feature = "lab"))]
const fn lab_disabled() -> bool {
    false
}

/// Extra workgroups to launch: one on exact gfx1201 when `threads` sits in a slow window, else 0.
pub(crate) fn extra_blocks(gfx1201: bool, threads: u64) -> u32 {
    u32::from(gfx1201 && !lab_disabled() && in_cliff_window(threads))
}

/// The grid to launch: `grid` with one extra workgroup on `x` when the arch is exact gfx1201, the
/// kernel is on the measured allowlist and the launch sits in a slow window; `grid` unchanged
/// otherwise.
pub(crate) fn padded_grid(
    gfx1201: bool,
    kernel: &str,
    grid: [u32; 3],
    block: [u32; 3],
) -> [u32; 3] {
    if !padded_kernel(kernel) || grid[0] == u32::MAX {
        return grid;
    }
    let threads = grid[0] as u64
        * grid[1] as u64
        * grid[2] as u64
        * block[0] as u64
        * block[1] as u64
        * block[2] as u64;
    [grid[0] + extra_blocks(gfx1201, threads), grid[1], grid[2]]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_boundaries() {
        for k in 1..=3u64 {
            let edge = k * 65536;
            assert!(in_cliff_window(edge));
            assert!(in_cliff_window(edge - 4095));
            assert!(!in_cliff_window(edge - 4096));
            assert!(!in_cliff_window(edge + 1));
        }
        assert!(!in_cliff_window(0));
        assert!(!in_cliff_window(57344));
        assert!(!in_cliff_window(4 * 65536));
    }

    #[test]
    fn pads_only_listed_gfx1201_launches_in_a_window() {
        // 8 rows x 8192 columns / 256 threads: the DFlash R8 hyper_write grid.
        assert_eq!(
            padded_grid(true, "hyper_write_f32", [32, 8, 1], [256, 1, 1]),
            [33, 8, 1]
        );
        assert_eq!(
            padded_grid(true, "hyper_write_f32", [32, 7, 1], [256, 1, 1]),
            [32, 7, 1]
        );
        // The MoE down producer at 4 verify rows: 2048 one-wave workgroups.
        assert_eq!(
            padded_grid(true, "qwen4_moe_rotate128_i8", [2048, 1, 1], [32, 1, 1]),
            [2049, 1, 1]
        );
        assert_eq!(extra_blocks(true, 2048 * 32), 1);
        assert_eq!(extra_blocks(true, 1024 * 32), 0);
        assert_eq!(extra_blocks(false, 2048 * 32), 0);
        assert_eq!(extra_blocks(false, 65536), 0);
        // A long kernel in a window keeps its grid (the extra workgroup would run as a second round).
        assert_eq!(
            padded_grid(true, "gemv_mq6g256v2", [2048, 1, 1], [32, 1, 1]),
            [2048, 1, 1]
        );
        // Other archs and unlisted kernels keep their grid.
        assert_eq!(
            padded_grid(false, "hyper_write_f32", [32, 8, 1], [256, 1, 1]),
            [32, 8, 1]
        );
        assert_eq!(
            padded_grid(true, "some_other_kernel", [256, 1, 1], [256, 1, 1]),
            [256, 1, 1]
        );
    }

    #[test]
    fn allowlist() {
        assert!(padded_kernel("add_f32"));
        assert!(padded_kernel("copy_f32_buffer"));
        assert!(padded_kernel("hyper_write_f32"));
        assert!(padded_kernel("qwen4_moe_rotate128_i8"));
        assert!(!padded_kernel("gemv_bf16_xf32_x4_rows_otile_r2"));
        assert!(!padded_kernel("hyper_read_projected_f32"));
    }
}
