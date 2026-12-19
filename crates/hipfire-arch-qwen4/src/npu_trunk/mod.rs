// SPDX-License-Identifier: Apache-2.0
//! Weight preparation, program selection and thin GPU glue for the opt-in NPU trunk of the pinned Flash-Next
//! and Qwen4-35B-A3B geometries ([`TrunkGeometry`]). References live in peacemaker-npu; no device opens here.

#[cfg(target_os = "linux")]
pub use calibration::{bounded_memlock_bytes, trunk_pin_bytes, trunk_pin_bytes_for};
pub use calibration::{host_facts, HostFacts};
#[cfg(target_os = "linux")]
pub(crate) use calibration::{TRUNK_BANKS, TRUNK_ROWS_MAX};
#[cfg(target_os = "linux")]
pub use railgun::npu::fclk;
mod calibration;
mod config;
pub(crate) mod containment;
mod gpu;
mod packing;
mod programs;
pub mod route;
mod shapes;

pub(crate) use packing::{pack_matrix_direct, source_bytes};
pub(crate) use programs::build_rowmajor_programs_for_families;

pub use calibration::{
    builtin_record, builtin_record_for, load_calibration, load_calibration_for,
    model_index_identity,
};
pub use config::{arch_admits_auto, NPU_TRUNK_DAEMON_KEY, NPU_TRUNK_ENV, SWITCH};
pub use packing::{
    pack_matrix, pack_out, pack_out_layers, pack_shape, pack_shape_with_contract, pack_trunk,
    pack_trunk_with_contract, LayerTrunkRefs, MatrixRef, PackedB, PackedOut, PackedTrunk,
};
pub use programs::{
    build_out_programs, build_program_for_rows, build_programs, build_programs_for_families,
    wave_padded_rows, NpuOutPrograms, NpuPrograms, ShapeProgram,
};
pub use route::{diagnostic_gpu_route, set_diagnostic_gpu_route};
pub use shapes::{
    ColumnMap, Family, FamilyMask, GeometryId, Shape, TrunkGeometry, FLASH_NEXT, FLASH_NEXT_GEOM,
    OUT_COLS, OUT_K, OUT_PANELS, OUT_PANEL_COLS, PANEL_COLS, QWEN4_35B, QWEN4_35B_GEOM, TRUNK_K,
    TRUNK_K_35B,
};

#[cfg(test)]
mod plan_tests;
#[cfg(test)]
mod rates_tests;
