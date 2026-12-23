// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! The device-code toolchains the Qwen4 exactness claims (the 35B row-exact verify cells and
//! the lane row-twin proof rows) were measured under, as [`QualifiedToolchain`] data
//! ([`rdna_compute::exactness_toolchain`]).
//!
//! Every claim here ran on HIP 7.16.26385 / AMD clang 24 (ROCm 10.1.0 packages); the gfx1201
//! 35B cells also ran on ROCm 7.2.0 and 7.2.1, and the 35B cells on both architectures and the
//! gfx1151 35B single-device lane rows on HIP 7.17.26434 (see below). An entry adds what the
//! version line does not pin:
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
//!
//! **ROCm 7.2.0 and 7.2.1** (HIP 7.2.26015 / 7.2.53211, AMD clang 22, the classic packages at
//! `/opt/rocm-7.2.x` behind `/opt/rocm`): the gfx1201 35B cells (F32 and Q8 GDN) passed G1/G2
//! and the sampled law under each, with each release's own compile environment; both build
//! the gfx1201 gate/up pair to the same `.text` ([`GFX1201_PAIR_72`]). Not measured on gfx1151.
//!
//! **HIP 7.17** (ROCm 10.2.0 at `/opt/rocm/core`, HIP 7.17.26434, clang build `bdc35841c97f`),
//! each architecture with its own compile environment and gate/up objects:
//!
//! - gfx1151: the 35B cells (F32 and Q8 GDN) passed G1/G2, the sampled law (0/60 each), greedy
//!   MTP identity and the code24 digests ([`GFX1151_PAIR_717`]), and the 35B single-device lane
//!   rows passed the lane oracle ([`GFX1151_HIP717_BOUND`]).
//! - gfx1201: the 35B cells (F32 and Q8 GDN) passed G1/G2, the sampled law and the code24
//!   digests ([`GFX1201_PAIR_717`]). They need the few-row BF16 GEMV module
//!   (`qwen4_gemv_bf16_xf32_otile`) built without SLP vectorization (`compiler.rs` module
//!   flags): without it, 7.17 spilled `_k4_rows_otile_o1_r4`..`r8`, the PM4 tape refused them
//!   and verify windows of 4 to 8 rows ran eager.

#[cfg(test)]
use rdna_compute::exactness_toolchain::ExactnessToolchain;
use rdna_compute::exactness_toolchain::{
    QualifiedInputs, QualifiedObject, QualifiedToolchain, HIP_7_16_26385, HIP_7_17_26434,
    HIP_7_2_26015, HIP_7_2_53211,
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
        text_sha256: "5d9c3961a5f71db8930308908a724ad782204404dde653a9caeecb97c9cfa735",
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
        text_sha256: "73c56ee21f9b2a942c4bf6d33312651e15d71aaec2742c569298e7c00ebda8ae",
    },
    QualifiedObject {
        module: "gemv_mq4g256v2_moe_gate_up_k8_indexed_batched",
        text_sha256: "dece0ca6cc8fb537baffdecad050aa2b2d00fedfecf7b8fdb8ac302200ea6eb5",
    },
];

/// Compile-input digest of the ROCm 7.2.0 toolchain for gfx1201.
const GFX1201_INPUTS_720: &[&str] =
    &["b4009c6baf31c051d699902a3b31ddd06ac6236bf8c9609b13a83e8972cdddc6"];

/// Compile-input digest of the ROCm 7.2.1 toolchain for gfx1201.
const GFX1201_INPUTS_721: &[&str] =
    &["99951832d9cb6caf3ec52210fb7d34b90a23dc7f4b32752442cae7e74d0085f1"];

/// The gfx1201 gate/up pair as ROCm 7.2.0 and 7.2.1 build it (equal `.text`).
const GFX1201_PAIR_72: &[QualifiedObject] = &[
    QualifiedObject {
        module: "gemv_mq4g256v2_moe_gate_up_k8_indexed_k2048_nolds_bf16rt_gfx1201",
        text_sha256: "3b71af0690eb3b106e55c3c172d0edd94feecc5bec815c30a7d6a114e6ac3a67",
    },
    QualifiedObject {
        module: "gemv_mq4g256v2_moe_gate_up_k8_indexed_batched",
        text_sha256: "d7dfc627c93621063644751712dcd1177b701964581bd1e990e6aa37f5e2ae61",
    },
];

/// Compile-input digest of the HIP 7.17 toolchain for gfx1201.
const GFX1201_INPUTS_717: &[&str] =
    &["454f5820038d5b9aba1443f32d631f950a58465140a5d968aec388eac084a668"];

/// The gfx1201 gate/up pair as HIP 7.17 builds it.
const GFX1201_PAIR_717: &[QualifiedObject] = &[
    QualifiedObject {
        module: "gemv_mq4g256v2_moe_gate_up_k8_indexed_k2048_nolds_bf16rt_gfx1201",
        text_sha256: "4242d58db7167c0f9ac9a0017f8510912f8076fbee1898340e42be7ce2a486bc",
    },
    QualifiedObject {
        module: "gemv_mq4g256v2_moe_gate_up_k8_indexed_batched",
        text_sha256: "d2402ea3ca94d5115d97d589d88c5f9fda00f8926e2886473e2e3c5be9c8dced",
    },
];

/// Compile-input digest of the HIP 7.17 toolchain for gfx1151.
const GFX1151_INPUTS_717: &[&str] =
    &["ddcd21f9c5a5ecbf5ae169927611842e79c4d5b6d8befb76f868cf4b0ffb0a00"];

/// The gfx1151 gate/up pair as HIP 7.17 builds it.
const GFX1151_PAIR_717: &[QualifiedObject] = &[
    QualifiedObject {
        module: "gemv_mq4g256v2_moe_gate_up_k8_indexed_bf16rt",
        text_sha256: "0d9d82e4ccae85c691dfeeadc083b9479dd82e2e4f3d54a09f93f20f83bc437a",
    },
    QualifiedObject {
        module: "gemv_mq4g256v2_moe_gate_up_k8_split_rows_bf16rt",
        text_sha256: "255754b12397226cc06f19fbaf236f3b880f2de186988eb1a37559436e22522d",
    },
];

const GFX1151_717: QualifiedToolchain = QualifiedToolchain {
    version: HIP_7_17_26434,
    inputs: QualifiedInputs::Digests(GFX1151_INPUTS_717),
    objects: GFX1151_PAIR_717,
};

const GFX1151_716: QualifiedToolchain = QualifiedToolchain {
    version: HIP_7_16_26385,
    inputs: QualifiedInputs::Digests(GFX1151_INPUTS),
    objects: GFX1151_PAIR,
};

/// The 35B single-device Moe lane row of the HIP 7.16 L1 receipt (object-bound).
pub(crate) const GFX1151_HIP716_BOUND: &[QualifiedToolchain] = &[GFX1151_716];

/// The 35B single-device lane rows of the HIP 7.17 receipt, one per shared stage
/// (object-bound). The stages' 7.16 rows evidence Flash-Next and the 35B together; the 7.17
/// oracle ran the 35B alone, so these rows are the 35B's own.
pub(crate) const GFX1151_HIP717_BOUND: &[QualifiedToolchain] = &[GFX1151_717];

const GFX1151_ENV_ONLY: &[QualifiedToolchain] = &[QualifiedToolchain {
    version: HIP_7_16_26385,
    inputs: QualifiedInputs::Digests(GFX1151_INPUTS),
    objects: &[],
}];

/// The gfx1151 35B cells: HIP 7.16 and HIP 7.17, each with its own pair.
const GFX1151_WITH_OBJECTS: &[QualifiedToolchain] = &[GFX1151_716, GFX1151_717];

const GFX1201_ENV_ONLY: &[QualifiedToolchain] = &[QualifiedToolchain {
    version: HIP_7_16_26385,
    inputs: QualifiedInputs::Digests(GFX1201_INPUTS),
    objects: &[],
}];

/// The gfx1201 35B cells: HIP 7.16, ROCm 7.2.0, ROCm 7.2.1 and HIP 7.17, each with its own
/// environment.
const GFX1201_WITH_OBJECTS: &[QualifiedToolchain] = &[
    QualifiedToolchain {
        version: HIP_7_16_26385,
        inputs: QualifiedInputs::Digests(GFX1201_INPUTS),
        objects: GFX1201_PAIR,
    },
    QualifiedToolchain {
        version: HIP_7_2_26015,
        inputs: QualifiedInputs::Digests(GFX1201_INPUTS_720),
        objects: GFX1201_PAIR_72,
    },
    QualifiedToolchain {
        version: HIP_7_2_53211,
        inputs: QualifiedInputs::Digests(GFX1201_INPUTS_721),
        objects: GFX1201_PAIR_72,
    },
    QualifiedToolchain {
        version: HIP_7_17_26434,
        inputs: QualifiedInputs::Digests(GFX1201_INPUTS_717),
        objects: GFX1201_PAIR_717,
    },
];

/// No recorded environment (gfx942, and the table tests' unlisted architectures).
const VERSION_ONLY: &[QualifiedToolchain] = &[QualifiedToolchain {
    version: HIP_7_16_26385,
    inputs: QualifiedInputs::VersionOnly,
    objects: &[],
}];

/// The toolchains the receipts of `arch` were measured under. `bind_objects` adds the
/// exactness-critical gate/up pair ([`GFX1151_PAIR`], [`GFX1201_PAIR`]; [`GFX1151_PAIR_717`]
/// under HIP 7.17 on gfx1151, [`GFX1201_PAIR_72`] under ROCm 7.2.x and [`GFX1201_PAIR_717`]
/// under HIP 7.17 on gfx1201) for the claims that run it (the 35B cells); an architecture
/// without a recorded environment has none to bind.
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
        let inputs = [
            GFX1151_INPUTS,
            GFX1201_INPUTS,
            GFX1151_INPUTS_717,
            GFX1201_INPUTS_720,
            GFX1201_INPUTS_721,
            GFX1201_INPUTS_717,
        ];
        for listed in inputs {
            assert!(!listed.is_empty() && listed.iter().all(|digest| hex(digest)));
        }
        for (i, a) in inputs.iter().enumerate() {
            assert!(inputs[i + 1..].iter().all(|b| a != b));
        }
        for (pair, base) in [
            (GFX1151_PAIR, GFX1151_PAIR),
            (GFX1201_PAIR, GFX1201_PAIR),
            (GFX1151_PAIR_717, GFX1151_PAIR),
            (GFX1201_PAIR_72, GFX1201_PAIR),
            (GFX1201_PAIR_717, GFX1201_PAIR),
        ] {
            assert_eq!(pair.len(), 2);
            assert_ne!(pair[0].module, pair[1].module);
            assert!(pair.iter().all(|object| hex(object.text_sha256)));
            // Each toolchain binds the same modules as the 7.16 receipt of its arch.
            assert!(pair.iter().zip(base).all(|(a, b)| a.module == b.module));
        }
    }

    /// ROCm 7.2.0, ROCm 7.2.1 and HIP 7.17 are admitted by the gfx1201 cells only, each with
    /// its own compile environment; none by a lane row or on gfx1151.
    #[test]
    fn gfx1201_extra_toolchains_are_admitted_by_the_cells_only() {
        for entry in &release_toolchains("gfx1201", true)[1..] {
            let identity = ExactnessToolchain::matching(entry);
            assert_eq!(
                identity.admitted_by(release_toolchains("gfx1201", true)),
                Ok(())
            );
            assert!(identity
                .admitted_by(release_toolchains("gfx1201", false))
                .is_err());
            for bind in [false, true] {
                assert!(identity
                    .admitted_by(release_toolchains("gfx1151", bind))
                    .is_err());
            }
        }
        let [_, rocm720, rocm721, hip717] = release_toolchains("gfx1201", true) else {
            panic!("gfx1201 cells list HIP 7.16, ROCm 7.2.0, ROCm 7.2.1 and HIP 7.17");
        };
        // The 7.2.1 environment does not stand in for the 7.2.0 one behind its version line.
        let crossed = ExactnessToolchain::matching(rocm720)
            .with_compile_inputs(Ok(GFX1201_INPUTS_721[0].to_owned()));
        assert!(crossed
            .admitted_by(release_toolchains("gfx1201", true))
            .is_err());
        assert_eq!(rocm721.version, HIP_7_2_53211);
        // HIP 7.17 needs its own gate/up objects; the 7.16 pair under its version line is refused.
        let with_716_pair =
            GFX1201_PAIR
                .iter()
                .fold(ExactnessToolchain::matching(hip717), |identity, object| {
                    identity.with_object(object.module, Ok(object.text_sha256.to_owned()))
                });
        assert!(with_716_pair
            .admitted_by(release_toolchains("gfx1201", true))
            .is_err());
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

    /// HIP 7.17 on gfx1151 is admitted by the gfx1151 cells (object-bound) and the 35B-only
    /// 7.17 lane rows, never by the env-only rows, the 7.16 lane rows or gfx1201; its own
    /// objects are required, the 7.16 pair is not one of them.
    #[test]
    fn hip717_is_admitted_only_where_its_gates_ran() {
        let hip717 = ExactnessToolchain::matching(&GFX1151_717);
        assert_eq!(hip717.admitted_by(GFX1151_HIP717_BOUND), Ok(()));
        assert_eq!(
            hip717.admitted_by(release_toolchains("gfx1151", true)),
            Ok(())
        );
        assert!(hip717.admitted_by(GFX1151_HIP716_BOUND).is_err());
        assert!(hip717
            .admitted_by(release_toolchains("gfx1151", false))
            .is_err());
        for bind in [false, true] {
            assert!(hip717
                .admitted_by(release_toolchains("gfx1201", bind))
                .is_err());
        }
        assert!(release_identity("gfx1151")
            .admitted_by(GFX1151_HIP717_BOUND)
            .is_err());
        let with_716_pair = GFX1151_PAIR
            .iter()
            .fold(hip717.clone(), |identity, object| {
                identity.with_object(object.module, Ok(object.text_sha256.to_owned()))
            });
        assert!(with_716_pair.admitted_by(GFX1151_HIP717_BOUND).is_err());
        assert!(with_716_pair
            .admitted_by(release_toolchains("gfx1151", true))
            .is_err());
    }
}
