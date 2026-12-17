// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! The device-code toolchain an exactness claim is qualified under.
//!
//! A qualified exactness cell (a row-exact verify cell, the gfx1151 greedy flip, a lane row-twin
//! proof) is a measurement: bytes equal to the AR singleton, on the kernels the measuring
//! machine built. hipfire compiles its hipcc kernels on the user's machine with the user's
//! ROCm toolchain (or loads the release pack, built by one pinned toolchain), and another
//! compiler schedules the same source differently: under ROCm 7.2.0's compiler the shipped G1
//! gate fails 280/280 windows that pass under HIP 7.16 / clang 24. So every claim records the
//! compiler identities it was measured under, and a load whose hipcc objects come from any other
//! identity does not take the claim.
//!
//! Identity is the first line of `hipcc --version`, the same string the kernel cache key hashes
//! (`KernelCompiler::toolchain_id`), plus whether the compile flags are the arch default (an
//! extra `-D` changes the object like a different compiler does). Known up front: the plan of a
//! load is fixed before the verify path's modules load, so per-object digests would only be
//! available after the decision.
//!
//! Only hipcc objects carry an identity. PeaceMaker `.hxaco` bundles and other native embedded
//! images are assembled by hipfire itself and are compiler-independent: a toolchain mismatch
//! never touches their keys, admission or routes.
//!
//! Extending a claim to another compiler is data: run its full gates under that compiler (the G1
//! gate, the lane oracle, greedy MTP identity for the cell), then add the identity string to the
//! `toolchains` list of exactly the cell or row the receipt covers.

use std::fmt;

/// `hipcc --version` first line of the release toolchain: ROCm 10.1.0 packages, HIP 7.16.26385,
/// AMD clang 24 (the compiler of the release kernel packs and of every exactness receipt of the
/// qualified cells and lane rows).
pub const HIP_7_16_26385: &str = "HIP version: 7.16.26385-0000000";

/// Where the hipcc objects of a load come from.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DeviceCodeSource {
    /// A device compiler resolves: every hipcc object is built by it (a pack object is used only
    /// when its index records this same compiler).
    LocalCompiler,
    /// No device compiler: the installed kernel pack loads verbatim, built by the pack's
    /// recorded toolchain.
    InstalledPack,
    /// Neither a compiler nor a pack index: the identity of hipcc objects is unknown.
    Unresolved,
}

/// The identity of the hipcc-built device code of one load.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExactnessToolchain {
    source: DeviceCodeSource,
    /// `hipcc --version` first line; empty when unresolved.
    toolchain: String,
    /// The compile flags are the arch default.
    default_flags: bool,
}

/// Why a load's device code is not admitted by a claim.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ToolchainRefusal(String);

impl ToolchainRefusal {
    pub fn reason(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ToolchainRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl ExactnessToolchain {
    /// Hipcc objects built by the local device compiler `toolchain`.
    pub fn local_compiler(toolchain: impl Into<String>, default_flags: bool) -> Self {
        Self {
            source: DeviceCodeSource::LocalCompiler,
            toolchain: toolchain.into(),
            default_flags,
        }
    }

    /// Hipcc objects of the installed kernel pack, built by `toolchain`.
    pub fn installed_pack(toolchain: impl Into<String>, default_flags: bool) -> Self {
        Self {
            source: DeviceCodeSource::InstalledPack,
            toolchain: toolchain.into(),
            default_flags,
        }
    }

    /// No device compiler and no pack index: nothing names the compiler.
    pub fn unresolved() -> Self {
        Self {
            source: DeviceCodeSource::Unresolved,
            toolchain: String::new(),
            default_flags: false,
        }
    }

    /// The identity string, empty when unresolved.
    pub fn toolchain(&self) -> &str {
        &self.toolchain
    }

    /// Short label for load lines: the identity and where it comes from.
    pub fn describe(&self) -> String {
        match self.source {
            DeviceCodeSource::LocalCompiler => format!("local compiler `{}`", self.toolchain),
            DeviceCodeSource::InstalledPack => {
                format!("installed kernel pack built by `{}`", self.toolchain)
            }
            DeviceCodeSource::Unresolved => "an unidentified device compiler".to_owned(),
        }
    }

    /// `Ok` when a claim qualified under `qualified` (the `hipcc --version` first lines it was
    /// measured under) covers this load's hipcc objects.
    pub fn admitted_by(&self, qualified: &[&str]) -> Result<(), ToolchainRefusal> {
        if self.source == DeviceCodeSource::Unresolved {
            return Err(ToolchainRefusal(
                "no device compiler resolves and no installed kernel pack names one, so the \
                 compiler of the hipcc kernels is unknown"
                    .to_owned(),
            ));
        }
        if !qualified.contains(&self.toolchain.as_str()) {
            return Err(ToolchainRefusal(format!(
                "the hipcc kernels come from the {}, which is not a toolchain this was \
                 qualified under ({})",
                self.describe(),
                qualified
                    .iter()
                    .map(|id| format!("`{id}`"))
                    .collect::<Vec<_>>()
                    .join(", ")
            )));
        }
        if !self.default_flags {
            return Err(ToolchainRefusal(
                "the hipcc compile flags differ from the arch default (HIPFIRE_HIPCC_EXTRA_FLAGS \
                 or a flag-selecting knob is set), which changes the device code"
                    .to_owned(),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RELEASE: &[&str] = &[HIP_7_16_26385];
    const SHIM_72: &str =
        "HIP version: 7.2-hiprtc-shim-rtc720 (AMD clang version 22.0.0git via comgr)";

    #[test]
    fn the_qualified_toolchain_is_admitted() {
        for identity in [
            ExactnessToolchain::local_compiler(HIP_7_16_26385, true),
            ExactnessToolchain::installed_pack(HIP_7_16_26385, true),
        ] {
            assert_eq!(identity.admitted_by(RELEASE), Ok(()), "{identity:?}");
        }
        // A claim qualified under several compilers admits any of them.
        let both = [SHIM_72, HIP_7_16_26385];
        assert_eq!(
            ExactnessToolchain::local_compiler(SHIM_72, true).admitted_by(&both),
            Ok(())
        );
    }

    #[test]
    fn another_compiler_is_refused_by_name() {
        let refusal = ExactnessToolchain::local_compiler(SHIM_72, true)
            .admitted_by(RELEASE)
            .unwrap_err();
        assert!(refusal.reason().contains(SHIM_72), "{refusal}");
        assert!(refusal.reason().contains(HIP_7_16_26385), "{refusal}");
        // The pack path is judged by the toolchain that built the pack.
        let pack = ExactnessToolchain::installed_pack(SHIM_72, true)
            .admitted_by(RELEASE)
            .unwrap_err();
        assert!(pack.reason().contains("installed kernel pack"), "{pack}");
    }

    #[test]
    fn unknown_identity_and_changed_flags_are_refused() {
        let unknown = ExactnessToolchain::unresolved()
            .admitted_by(RELEASE)
            .unwrap_err();
        assert!(unknown.reason().contains("unknown"), "{unknown}");
        let flags = ExactnessToolchain::local_compiler(HIP_7_16_26385, false)
            .admitted_by(RELEASE)
            .unwrap_err();
        assert!(flags.reason().contains("compile flags"), "{flags}");
        // An empty qualified list admits nothing.
        assert!(ExactnessToolchain::local_compiler(HIP_7_16_26385, true)
            .admitted_by(&[])
            .is_err());
    }
}
