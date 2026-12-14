// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.
//! M0 capture input for the PeaceMaker x86-64 backend (design §4, "M0").
//!
//! Compiled once by `rustc` into the committed `qt53.o`; never built by cargo
//! and never linked or executed. The three imported files are the unmodified
//! `hipfire-cpu` kernel sources, so the object is the real AVX-512 qt53 row dot
//! the emitter is meant to re-lift, not a wrapper.
#![allow(dead_code, unused_imports, unused_unsafe, clippy::all)]

#[path = "../../../hipfire-cpu/src/quant.rs"]
mod quant;
#[path = "../../../hipfire-cpu/src/simd/x86.rs"]
mod x86;
#[path = "../../../hipfire-cpu/src/simd/x86_512.rs"]
mod x86_512;

#[used]
#[no_mangle]
pub static PM_CPU_QT53: unsafe fn(*const u8, usize, *const f32, *const f32) -> f32 =
    x86_512::mq4g128v2_row_dot_cached;
