// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! The device-code toolchains the Qwen4 exactness claims (the 35B row-exact verify cells and
//! the lane row-twin proof rows) were measured under, as [`QualifiedToolchain`] data
//! ([`rdna_compute::exactness_toolchain`]).
//!
//! Every claim here ran on HIP 7.16.26385 / AMD clang 24 (ROCm 10.1.0 packages). The entry adds
//! what the version line does not pin:
//!
//! - **compile environment** (gfx1151, gfx1201): the digest of the compile inputs of a machine
//!   whose hipcc objects are the receipts' (`exactness_identity <arch>`: compiler build, the
//!   driver's job lines, device-library bitcode, every header the HIP/C++ preprocessor opens).
//!   It is the same on both development hosts (the Halo / R9700 host and the 4-card R9700 host)
//!   since the JIT argv puts the selected ROCm root's headers ahead of `/usr/include`; before
//!   that, a host with a distro `libamdhip64-dev` resolved `hip/hip_runtime.h` from it and
//!   built five modules (`tensor_ops`, `qwen4_gemv_q8g`, `gemv_bf16_xf32` and the two wave64
//!   router/scatter kernels) to other bytes under the same version line;
//! - **exactness-critical objects**: the `.text` digests of the gate/up pair. The AR singleton
//!   (`gemv_mq4g256v2_moe_gate_up_k8_indexed_bf16rt`) takes its float contraction from the
//!   compiler, and the pair is necessary and sufficient for the Halo row-exact verify gate
//!   (G1) to pass under HIP 7.16 and fail under ROCm 7.2.0 (`qwen4/TOOLCHAIN-EXACTNESS.md`,
//!   hybrid runs hA/hC); the gfx1151 digests equal the `.text` digests recorded beside those
//!   receipts. The gfx1201 pair is the decode singleton the exact rows must equal (the no-LDS
//!   M=1024, K=2048 arm) and the batched gate/up the row-exact verify launches (the gfx1201
//!   pair is not separately gated under another compiler: its claim rests on the same
//!   mechanism);
//! - gfx942 (Flash-Next on MI300X) claims have no recorded environment: the build host that
//!   ran those lane receipts is not probed from this repository, so they stay version-line
//!   claims ([`QualifiedInputs::VersionOnly`]) until its digest is read with
//!   `exactness_identity gfx942` there.

#[cfg(test)]
use rdna_compute::exactness_toolchain::ExactnessToolchain;
use rdna_compute::exactness_toolchain::{
    QualifiedInputs, QualifiedObject, QualifiedToolchain, HIP_7_16_26385,
};

/// Compile-input digest of the HIP 7.16 toolchain for gfx1151.
const GFX1151_INPUTS: &[&str] =
    &["b1b384aa47ddf8d92a1c7ee93f80c6ba044214fd5d52101d52e0b85ef3de2f56"];

/// Compile-input digest of the HIP 7.16 toolchain for gfx1201.
const GFX1201_INPUTS: &[&str] =
    &["6375d8240fbb8b375749ffc72e4a19b03427088505773b6bfca58257f816f986"];

/// The gfx1151 gate/up pair: the AR singleton and the seed-matched split of the grouped verify.
const GFX1151_PAIR: &[QualifiedObject] = &[
    QualifiedObject {
        module: "gemv_mq4g256v2_moe_gate_up_k8_indexed_bf16rt",
        text_sha256: "5e09a2d22cf51c480831faae7996344c41c2ebde0f9dd2dfd7bc4d6d738d96db",
    },
    QualifiedObject {
        module: "gemv_mq4g256v2_moe_gate_up_k8_split_rows_bf16rt",
        text_sha256: "0b9e743888ce8720b1311a0f5b902591a67bca0ec875ccadf9b5c3fdbe5483b8",
    },
];

/// The gfx1201 gate/up pair: the no-LDS decode singleton and the batched gate/up of the
/// row-exact verify.
const GFX1201_PAIR: &[QualifiedObject] = &[
    QualifiedObject {
        module: "gemv_mq4g256v2_moe_gate_up_k8_indexed_k2048_nolds_bf16rt_gfx1201",
        text_sha256: "ade9abba7b4197395bfe7cfa80973826e2385c50461b31d4cee282c862261a48",
    },
    QualifiedObject {
        module: "gemv_mq4g256v2_moe_gate_up_k8_indexed_batched",
        text_sha256: "dece0ca6cc8fb537baffdecad050aa2b2d00fedfecf7b8fdb8ac302200ea6eb5",
    },
];

const GFX1151_ENV_ONLY: &[QualifiedToolchain] = &[QualifiedToolchain {
    version: HIP_7_16_26385,
    inputs: QualifiedInputs::Digests(GFX1151_INPUTS),
    objects: &[],
}];

const GFX1151_WITH_OBJECTS: &[QualifiedToolchain] = &[QualifiedToolchain {
    version: HIP_7_16_26385,
    inputs: QualifiedInputs::Digests(GFX1151_INPUTS),
    objects: GFX1151_PAIR,
}];

const GFX1201_ENV_ONLY: &[QualifiedToolchain] = &[QualifiedToolchain {
    version: HIP_7_16_26385,
    inputs: QualifiedInputs::Digests(GFX1201_INPUTS),
    objects: &[],
}];

const GFX1201_WITH_OBJECTS: &[QualifiedToolchain] = &[QualifiedToolchain {
    version: HIP_7_16_26385,
    inputs: QualifiedInputs::Digests(GFX1201_INPUTS),
    objects: GFX1201_PAIR,
}];

/// No recorded environment (gfx942, and the table tests' unlisted architectures).
const VERSION_ONLY: &[QualifiedToolchain] = &[QualifiedToolchain {
    version: HIP_7_16_26385,
    inputs: QualifiedInputs::VersionOnly,
    objects: &[],
}];

/// The toolchains the receipts of `arch` were measured under. `bind_objects` adds the
/// exactness-critical gate/up pair ([`GFX1151_PAIR`], [`GFX1201_PAIR`]) for the claims that
/// run it (the 35B cells and the 35B lane Moe row); an architecture without a recorded
/// environment has none to bind.
pub(crate) const fn release_toolchains(
    arch: &str,
    bind_objects: bool,
) -> &'static [QualifiedToolchain] {
    if arch_is(arch, "gfx1151") {
        if bind_objects {
            GFX1151_WITH_OBJECTS
        } else {
            GFX1151_ENV_ONLY
        }
    } else if arch_is(arch, "gfx1201") {
        if bind_objects {
            GFX1201_WITH_OBJECTS
        } else {
            GFX1201_ENV_ONLY
        }
    } else {
        VERSION_ONLY
    }
}

/// `a == b` for a const context (`str` equality is not const yet).
const fn arch_is(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0;
    while i < a.len() {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}

/// An identity equal to the receipts' on `arch` (objects included): a load on a qualified
/// machine, for the table tests.
#[cfg(test)]
pub(crate) fn release_identity(arch: &str) -> ExactnessToolchain {
    ExactnessToolchain::matching(&release_toolchains(arch, true)[0])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every recorded digest is a SHA-256 hex string, and each pair module is distinct.
    #[test]
    fn recorded_digests_are_wellformed() {
        let hex =
            |digest: &str| digest.len() == 64 && digest.bytes().all(|b| b.is_ascii_hexdigit());
        for inputs in [GFX1151_INPUTS, GFX1201_INPUTS] {
            assert!(!inputs.is_empty() && inputs.iter().all(|digest| hex(digest)));
        }
        for pair in [GFX1151_PAIR, GFX1201_PAIR] {
            assert_eq!(pair.len(), 2);
            assert_ne!(pair[0].module, pair[1].module);
            assert!(pair.iter().all(|object| hex(object.text_sha256)));
        }
        assert_ne!(GFX1151_INPUTS, GFX1201_INPUTS);
    }

    /// The recorded identities admit themselves and nothing else: no entry is a wildcard except
    /// the version-only claims, which exist only for architectures with no probed environment.
    #[test]
    fn release_identity_is_admitted_by_its_own_arch_only() {
        for arch in ["gfx1151", "gfx1201"] {
            for bind in [false, true] {
                assert_eq!(
                    release_identity(arch).admitted_by(release_toolchains(arch, bind)),
                    Ok(())
                );
            }
        }
        assert!(release_identity("gfx1151")
            .admitted_by(release_toolchains("gfx1201", false))
            .is_err());
        assert!(release_identity("gfx1201")
            .admitted_by(release_toolchains("gfx1151", false))
            .is_err());
        assert!(matches!(
            release_toolchains("gfx942", true)[0].inputs,
            QualifiedInputs::VersionOnly
        ));
    }
}
