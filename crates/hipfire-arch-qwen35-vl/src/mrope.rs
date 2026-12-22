// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Re-export of shared 3D M-RoPE position construction from
//! [`hipfire_runtime::vision`] for transition compatibility.

pub use hipfire_runtime::vision::{
    build_mrope_positions, mrope_axis_for_freq, ImageSpan, MropePositions, DEFAULT_MROPE_SECTION,
};
