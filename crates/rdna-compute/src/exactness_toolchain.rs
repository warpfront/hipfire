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
//! toolchains it was measured under, and a load whose hipcc objects come from any other identity
//! does not take the claim.
//!
//! The `hipcc --version` first line alone does not pin the bytes: two machines with the same
//! line, compiler build and argv produced different objects for `tensor_ops`, `qwen4_gemv_q8g`,
//! `gemv_bf16_xf32` and the two wave64 router kernels, because one of them resolved
//! `hip/hip_runtime.h` and its closure from a distro `libamdhip64-dev` under `/usr/include/hip`
//! that sits ahead of the ROCm root's own headers in clang's search order. So an identity is:
//!
//! 1. the `hipcc --version` first line (the cache key hashes it too);
//! 2. the compile recipe is the arch default: no `HIPFIRE_HIPCC_EXTRA_FLAGS` or flag-selecting
//!    knob, no `HIPFIRE_SCHED_PROFILE`, no `HIPFIRE_GFX1151_CUMODE_MODULES` (each changes the
//!    object and is keyed in the JIT cache, but is not part of the version line);
//! 3. for a local compiler, the digest of its **compile inputs** (`compile_inputs`): the
//!    `--version` build line, the driver's complete job lines for a probe compile (so `CPATH`,
//!    `HIPCC_COMPILE_FLAGS_APPEND`, `--rocm-path` and every include or library directory the
//!    driver resolves show up), the contents of every device-library bitcode file it links and
//!    the contents of every header the HIP/C++ preprocessor opens (`-E -H`). Equal digests mean
//!    the same compiler build resolved the same flags and the same files for the same source;
//! 4. optionally, `.text` digests of the exactness-critical objects the claim's receipts ran
//!    ([`QualifiedObject`]), compared at the decision against the objects this load builds. The
//!    pack path has no compile of its own (its objects load verbatim, verified against the pack
//!    index), so there only (1), (2) and (4) apply.
//!
//! Only hipcc objects carry an identity. PeaceMaker `.hxaco` bundles and other native embedded
//! images are assembled by hipfire itself and are compiler-independent: a toolchain mismatch
//! never touches their keys, admission or routes.
//!
//! Extending a claim to another toolchain or environment is data: run its full gates (the G1
//! gate, the lane oracle, greedy MTP identity for the cell) under it, then add a
//! [`QualifiedToolchain`] entry to exactly the cell or row the receipt covers, with the
//! environment digest and object digests `exactness_identity` prints for that machine.

use sha2::{Digest, Sha256};
use std::fmt;

/// `hipcc --version` first line of the release toolchain: ROCm 10.1.0 packages, HIP 7.16.26385,
/// AMD clang 24 (the compiler of the release kernel packs and of every exactness receipt of the
/// qualified cells and lane rows).
pub const HIP_7_16_26385: &str = "HIP version: 7.16.26385-0000000";

/// `hipcc --version` first line of ROCm 10.2.0: HIP 7.17.26434, AMD clang 24 (build
/// `bdc35841c97f`). Claims qualified under it list it beside [`HIP_7_16_26385`].
pub const HIP_7_17_26434: &str = "HIP version: 7.17.26434-0000000";

/// `hipcc --version` first line of ROCm 7.2.0 (HIP 7.2.26015, AMD clang 22 `roc-7.2.0`).
pub const HIP_7_2_26015: &str = "HIP version: 7.2.26015-fc0010cf6a";

/// `hipcc --version` first line of ROCm 7.2.1 (HIP 7.2.53211, AMD clang 22 `roc-7.2.1`).
pub const HIP_7_2_53211: &str = "HIP version: 7.2.53211-e1a6bc5663";

/// `hipcc --version` first line of ROCm 7.2.2 (HIP 7.2.53211, AMD clang 22 `roc-7.2.2`, build
/// `671d39a71e`). Distinct from [`HIP_7_2_53211`] (`e1a6bc5663`) and [`HIP_7_2_53211_NIXPKGS`].
pub const HIP_7_2_53211_671D: &str = "HIP version: 7.2.53211-671d39a71e";

/// `hipcc --version` first line of halo's nixpkgs ROCm 7.2.3 build (HIP 7.2.53211, AMD clang
/// 22 `rocm-7.2.3`, build suffix `-9999`). It carries the same version number as
/// [`HIP_7_2_53211`] (the classic ROCm 7.2.1 packages) but a different compiler build, and
/// the version line differs, so the two are distinct identities: a claim qualified under one
/// does not cover the other.
pub const HIP_7_2_53211_NIXPKGS: &str = "HIP version: 7.2.53211-9999";

/// The environments a [`QualifiedToolchain`] holds under.
#[derive(Clone, Copy, Debug)]
pub enum QualifiedInputs {
    /// Digests of the compile inputs (module docs, item 3) of the machines the claim holds on.
    /// A load that builds its hipcc objects with a local compiler must produce one of them.
    Digests(&'static [&'static str]),
    /// No environment digest is recorded for this claim: the version line and default recipe
    /// are all it binds. A claim measured on a machine this repository cannot probe stays here
    /// until that machine's digest is read with `exactness_identity`.
    VersionOnly,
}

/// The `.text` digest of one exactness-critical object a claim's receipts ran.
#[derive(Clone, Copy, Debug)]
pub struct QualifiedObject {
    /// Registry module name (`kernel_registry`).
    pub module: &'static str,
    /// SHA-256 (hex) of the `.text` section of the module's device code object.
    pub text_sha256: &'static str,
}

/// One toolchain a claim was qualified under.
#[derive(Clone, Copy, Debug)]
pub struct QualifiedToolchain {
    /// The `hipcc --version` first line.
    pub version: &'static str,
    pub inputs: QualifiedInputs,
    /// The exactness-critical objects the receipts ran; a load must build byte-equal `.text`
    /// for each. Empty: no object binding (the version, recipe and environment are all).
    pub objects: &'static [QualifiedObject],
}

/// The modules whose `.text` a claim's entries bind, in first-seen order without repeats.
pub fn qualified_object_modules(qualified: &[QualifiedToolchain]) -> Vec<&'static str> {
    let mut out: Vec<&'static str> = Vec::new();
    for object in qualified.iter().flat_map(|entry| entry.objects) {
        if !out.contains(&object.module) {
            out.push(object.module);
        }
    }
    out
}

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

/// The compile inputs of a local compiler (module docs, item 3).
#[derive(Clone, Debug, Eq, PartialEq)]
enum CompileInputs {
    /// Nothing builds locally (a pack or no identity at all): no environment to digest.
    NotApplicable,
    /// A local compiler whose environment was not probed.
    Unprobed,
    /// SHA-256 (hex) of the compile inputs.
    Digest(String),
    /// The probe failed: the environment is unknown.
    Failed(String),
}

/// The identity of the hipcc-built device code of one load.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExactnessToolchain {
    source: DeviceCodeSource,
    /// `hipcc --version` first line; empty when unresolved.
    toolchain: String,
    /// Why the compile recipe is not the arch default; empty for the default recipe.
    recipe_overrides: Vec<String>,
    inputs: CompileInputs,
    /// `.text` digests (or why there is none) of the objects the decision asked for.
    objects: Vec<(String, Result<String, String>)>,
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

/// First 16 hex characters: enough to name a digest in a log line.
fn short(digest: &str) -> &str {
    digest.get(..16).unwrap_or(digest)
}

impl ExactnessToolchain {
    fn new(source: DeviceCodeSource, toolchain: String, default_flags: bool) -> Self {
        let mut identity = Self {
            source,
            toolchain,
            recipe_overrides: Vec::new(),
            inputs: match source {
                DeviceCodeSource::LocalCompiler => CompileInputs::Unprobed,
                _ => CompileInputs::NotApplicable,
            },
            objects: Vec::new(),
        };
        if !default_flags {
            identity = identity.with_recipe_override(
                "the compile flags (HIPFIRE_HIPCC_EXTRA_FLAGS or a flag-selecting knob) are not \
                 the arch default",
            );
        }
        identity
    }

    /// Hipcc objects built by the local device compiler `toolchain`. Its compile inputs are
    /// unprobed until [`Self::with_compile_inputs`].
    pub fn local_compiler(toolchain: impl Into<String>, default_flags: bool) -> Self {
        Self::new(
            DeviceCodeSource::LocalCompiler,
            toolchain.into(),
            default_flags,
        )
    }

    /// Hipcc objects of the installed kernel pack, built by `toolchain`.
    pub fn installed_pack(toolchain: impl Into<String>, default_flags: bool) -> Self {
        Self::new(
            DeviceCodeSource::InstalledPack,
            toolchain.into(),
            default_flags,
        )
    }

    /// No device compiler and no pack index: nothing names the compiler.
    pub fn unresolved() -> Self {
        Self::new(DeviceCodeSource::Unresolved, String::new(), false)
    }

    /// An identity exactly equal to `qualified`, as a load on a machine the claim holds on
    /// observes it: the table tests' stand-in for a qualified load.
    pub fn matching(qualified: &QualifiedToolchain) -> Self {
        let mut identity = Self::local_compiler(qualified.version, true);
        if let QualifiedInputs::Digests([first, ..]) = qualified.inputs {
            identity = identity.with_compile_inputs(Ok((*first).to_owned()));
        }
        for object in qualified.objects {
            identity = identity.with_object(object.module, Ok(object.text_sha256.to_owned()));
        }
        identity
    }

    /// Record the compile inputs a probe of the local compiler read (a digest, or why it
    /// could not be read).
    pub fn with_compile_inputs(mut self, inputs: Result<String, String>) -> Self {
        if self.source == DeviceCodeSource::LocalCompiler {
            self.inputs = match inputs {
                Ok(digest) => CompileInputs::Digest(digest),
                Err(reason) => CompileInputs::Failed(reason),
            };
        }
        self
    }

    /// Record why the compile recipe is not the arch default.
    pub fn with_recipe_override(mut self, reason: impl Into<String>) -> Self {
        self.recipe_overrides.push(reason.into());
        self
    }

    /// Record the `.text` digest of `module`'s object this load builds, or why none exists.
    pub fn with_object(mut self, module: &str, text_sha256: Result<String, String>) -> Self {
        self.objects.retain(|(known, _)| known != module);
        self.objects.push((module.to_owned(), text_sha256));
        self
    }

    /// The identity string, empty when unresolved.
    pub fn toolchain(&self) -> &str {
        &self.toolchain
    }

    /// The compile-input digest of a probed local compiler.
    pub fn compile_inputs_digest(&self) -> Option<&str> {
        match &self.inputs {
            CompileInputs::Digest(digest) => Some(digest),
            _ => None,
        }
    }

    /// The observed `.text` digest of `module`.
    pub fn object_digest(&self, module: &str) -> Option<&str> {
        self.objects
            .iter()
            .find(|(known, _)| known == module)
            .and_then(|(_, digest)| digest.as_deref().ok())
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

    /// `Ok` when a claim qualified under `qualified` covers this load's hipcc objects: the
    /// version line is listed, the recipe is the default, and for one entry of that version the
    /// compile environment (local compiler) and every bound object digest are equal.
    pub fn admitted_by(&self, qualified: &[QualifiedToolchain]) -> Result<(), ToolchainRefusal> {
        let refuse = |why: String| Err(ToolchainRefusal(why));
        if self.source == DeviceCodeSource::Unresolved {
            return refuse(
                "no device compiler resolves and no installed kernel pack names one, so the \
                 compiler of the hipcc kernels is unknown"
                    .to_owned(),
            );
        }
        let candidates: Vec<&QualifiedToolchain> = qualified
            .iter()
            .filter(|entry| entry.version == self.toolchain)
            .collect();
        if candidates.is_empty() {
            return refuse(format!(
                "the hipcc kernels come from the {}, which is not a toolchain this was \
                 qualified under ({})",
                self.describe(),
                qualified
                    .iter()
                    .map(|entry| format!("`{}`", entry.version))
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
        if !self.recipe_overrides.is_empty() {
            return refuse(format!(
                "the hipcc compile recipe differs from the arch default ({}), which changes the \
                 device code",
                self.recipe_overrides.join("; ")
            ));
        }
        let mut first_refusal: Option<String> = None;
        for entry in candidates {
            match self.admitted_by_entry(entry) {
                Ok(()) => return Ok(()),
                Err(why) => {
                    first_refusal.get_or_insert(why);
                }
            }
        }
        refuse(first_refusal.unwrap_or_default())
    }

    fn admitted_by_entry(&self, entry: &QualifiedToolchain) -> Result<(), String> {
        if self.source == DeviceCodeSource::LocalCompiler {
            if let QualifiedInputs::Digests(listed) = entry.inputs {
                match &self.inputs {
                    CompileInputs::Digest(digest) if listed.contains(&digest.as_str()) => {}
                    CompileInputs::Digest(digest) => {
                        return Err(format!(
                            "the hipcc compile environment (compiler build, flags, include \
                             search results and device libraries behind `{}`) digests to {}, \
                             which is not an environment this was qualified under ({}); a \
                             shadowing header directory or another compiler install changes \
                             the device code under the same version line",
                            self.toolchain,
                            short(digest),
                            listed
                                .iter()
                                .map(|digest| format!("`{}`", short(digest)))
                                .collect::<Vec<_>>()
                                .join(", ")
                        ));
                    }
                    CompileInputs::Failed(reason) => {
                        return Err(format!(
                            "the hipcc compile environment could not be read ({reason}), so \
                             the files behind the compiler are unknown"
                        ));
                    }
                    CompileInputs::Unprobed | CompileInputs::NotApplicable => {
                        return Err(
                            "the hipcc compile environment was not probed, so the files behind \
                             the compiler are unknown"
                                .to_owned(),
                        );
                    }
                }
            }
        }
        for want in entry.objects {
            match self
                .objects
                .iter()
                .find(|(module, _)| module == want.module)
            {
                Some((_, Ok(digest))) if digest == want.text_sha256 => {}
                Some((_, Ok(digest))) => {
                    return Err(format!(
                        "the exactness-critical object `{}` has `.text` digest {}, not the \
                         receipts' {}",
                        want.module,
                        short(digest),
                        short(want.text_sha256)
                    ));
                }
                Some((_, Err(reason))) => {
                    return Err(format!(
                        "the exactness-critical object `{}` could not be built to check its \
                         `.text` digest ({reason})",
                        want.module
                    ));
                }
                None => {
                    return Err(format!(
                        "the exactness-critical object `{}` was not built to check its `.text` \
                         digest",
                        want.module
                    ));
                }
            }
        }
        Ok(())
    }
}

/// The bytes of the section named `name` in a little-endian ELF64 image.
fn elf_section<'a>(elf: &'a [u8], name: &str) -> Option<&'a [u8]> {
    let u16_at = |at: usize| -> Option<usize> {
        Some(u16::from_le_bytes(elf.get(at..at.checked_add(2)?)?.try_into().ok()?) as usize)
    };
    let u32_at = |at: usize| -> Option<usize> {
        usize::try_from(u32::from_le_bytes(
            elf.get(at..at.checked_add(4)?)?.try_into().ok()?,
        ))
        .ok()
    };
    let u64_at = |at: usize| -> Option<usize> {
        usize::try_from(u64::from_le_bytes(
            elf.get(at..at.checked_add(8)?)?.try_into().ok()?,
        ))
        .ok()
    };
    if elf.get(..4)? != b"\x7fELF" || *elf.get(4)? != 2 || *elf.get(5)? != 1 {
        return None;
    }
    let (shoff, shentsize, shnum, shstrndx) = (u64_at(40)?, u16_at(58)?, u16_at(60)?, u16_at(62)?);
    if shoff == 0 || shentsize < 64 || shstrndx >= shnum {
        return None;
    }
    let header = |index: usize| shoff.checked_add(index.checked_mul(shentsize)?);
    let strtab_header = header(shstrndx)?;
    let strtab = elf.get(
        u64_at(strtab_header + 24)?
            ..u64_at(strtab_header + 24)?.checked_add(u64_at(strtab_header + 32)?)?,
    )?;
    for index in 0..shnum {
        let at = header(index)?;
        let name_at = u32_at(at)?;
        let section_name = strtab.get(name_at..)?.split(|byte| *byte == 0).next()?;
        if section_name == name.as_bytes() {
            let (offset, size) = (u64_at(at + 24)?, u64_at(at + 32)?);
            return elf.get(offset..offset.checked_add(size)?);
        }
    }
    None
}

/// SHA-256 (hex) of the `.text` section of the `arch` device code object in `image` (a raw ELF
/// or an uncompressed clang offload bundle): the bytes that execute, without the metadata
/// notes, the kernel descriptors or any path the compile recorded.
pub fn text_section_sha256(image: &[u8], arch: &str) -> Result<String, String> {
    let elf = crate::scratch::device_code_object(image, arch)
        .ok_or_else(|| format!("no uncompressed {arch} device code object in the image"))?;
    let text = elf_section(elf, ".text").ok_or("the device code object has no `.text` section")?;
    Ok(format!("{:x}", Sha256::digest(text)))
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHIM_72: &str =
        "HIP version: 7.2-hiprtc-shim-rtc720 (AMD clang version 22.0.0git via comgr)";
    const ENV_A: &str = "a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1";
    const ENV_B: &str = "b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2";
    const ENV_SHADOWED: &str = "c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3";
    const TEXT_PAIR: &str = "d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4";
    const TEXT_MOVED: &str = "e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5";

    const GATE_UP: QualifiedObject = QualifiedObject {
        module: "gate_up",
        text_sha256: TEXT_PAIR,
    };
    const RELEASE: &[QualifiedToolchain] = &[QualifiedToolchain {
        version: HIP_7_16_26385,
        inputs: QualifiedInputs::Digests(&[ENV_A, ENV_B]),
        objects: &[GATE_UP],
    }];

    fn observed(inputs: &str, text: &str) -> ExactnessToolchain {
        ExactnessToolchain::local_compiler(HIP_7_16_26385, true)
            .with_compile_inputs(Ok(inputs.to_owned()))
            .with_object("gate_up", Ok(text.to_owned()))
    }

    #[test]
    fn the_qualified_toolchain_is_admitted_in_every_listed_environment() {
        for inputs in [ENV_A, ENV_B] {
            assert_eq!(observed(inputs, TEXT_PAIR).admitted_by(RELEASE), Ok(()));
        }
        assert_eq!(
            ExactnessToolchain::matching(&RELEASE[0]).admitted_by(RELEASE),
            Ok(())
        );
        // A claim qualified under several compilers admits any of them.
        let both = [
            QualifiedToolchain {
                version: SHIM_72,
                inputs: QualifiedInputs::VersionOnly,
                objects: &[],
            },
            RELEASE[0],
        ];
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
    fn unknown_identity_and_changed_recipe_are_refused() {
        let unknown = ExactnessToolchain::unresolved()
            .admitted_by(RELEASE)
            .unwrap_err();
        assert!(unknown.reason().contains("unknown"), "{unknown}");
        let flags = ExactnessToolchain::local_compiler(HIP_7_16_26385, false)
            .with_compile_inputs(Ok(ENV_A.to_owned()))
            .with_object("gate_up", Ok(TEXT_PAIR.to_owned()))
            .admitted_by(RELEASE)
            .unwrap_err();
        assert!(flags.reason().contains("compile flags"), "{flags}");
        // An empty qualified list admits nothing.
        assert!(observed(ENV_A, TEXT_PAIR).admitted_by(&[]).is_err());
    }

    /// `HIPFIRE_SCHED_PROFILE` and `HIPFIRE_GFX1151_CUMODE_MODULES` change the object under the
    /// same version line: the refusal names each override.
    #[test]
    fn a_recipe_override_is_refused_by_name() {
        let identity = observed(ENV_A, TEXT_PAIR)
            .with_recipe_override("HIPFIRE_SCHED_PROFILE selects scheduler profile `latency`")
            .with_recipe_override(
                "HIPFIRE_GFX1151_CUMODE_MODULES compiles `tensor_ops` in CU mode",
            );
        let refusal = identity.admitted_by(RELEASE).unwrap_err();
        assert!(
            refusal.reason().contains("HIPFIRE_SCHED_PROFILE"),
            "{refusal}"
        );
        assert!(
            refusal.reason().contains("HIPFIRE_GFX1151_CUMODE_MODULES"),
            "{refusal}"
        );
    }

    #[test]
    fn a_different_compile_environment_is_refused_with_its_digest() {
        let shadowed = observed(ENV_SHADOWED, TEXT_PAIR)
            .admitted_by(RELEASE)
            .unwrap_err();
        assert!(shadowed.reason().contains("c3c3c3c3c3c3c3c3"), "{shadowed}");
        assert!(shadowed.reason().contains("a1a1a1a1a1a1a1a1"), "{shadowed}");
        // Unprobed and failed probes are unknown environments: refused, not assumed equal.
        let unprobed = ExactnessToolchain::local_compiler(HIP_7_16_26385, true)
            .with_object("gate_up", Ok(TEXT_PAIR.to_owned()))
            .admitted_by(RELEASE)
            .unwrap_err();
        assert!(unprobed.reason().contains("not probed"), "{unprobed}");
        let failed = ExactnessToolchain::local_compiler(HIP_7_16_26385, true)
            .with_compile_inputs(Err("hipcc -### failed".to_owned()))
            .with_object("gate_up", Ok(TEXT_PAIR.to_owned()))
            .admitted_by(RELEASE)
            .unwrap_err();
        assert!(failed.reason().contains("hipcc -### failed"), "{failed}");
    }

    /// An environment is not recorded for a claim measured where it cannot be probed: only the
    /// version line, the recipe and the object digests bind it.
    #[test]
    fn version_only_claims_bind_the_version_recipe_and_objects() {
        const LEGACY: &[QualifiedToolchain] = &[QualifiedToolchain {
            version: HIP_7_16_26385,
            inputs: QualifiedInputs::VersionOnly,
            objects: &[],
        }];
        for identity in [
            ExactnessToolchain::local_compiler(HIP_7_16_26385, true),
            ExactnessToolchain::installed_pack(HIP_7_16_26385, true),
            observed(ENV_SHADOWED, TEXT_MOVED),
        ] {
            assert_eq!(identity.admitted_by(LEGACY), Ok(()), "{identity:?}");
        }
        assert!(ExactnessToolchain::local_compiler(HIP_7_16_26385, false)
            .admitted_by(LEGACY)
            .is_err());
    }

    /// The object digests are the second check: equal environment, moved `.text` refuses.
    #[test]
    fn a_moved_exactness_critical_object_is_refused() {
        let moved = observed(ENV_A, TEXT_MOVED)
            .admitted_by(RELEASE)
            .unwrap_err();
        assert!(moved.reason().contains("`gate_up`"), "{moved}");
        assert!(moved.reason().contains("e5e5e5e5e5e5e5e5"), "{moved}");
        let unbuilt = ExactnessToolchain::local_compiler(HIP_7_16_26385, true)
            .with_compile_inputs(Ok(ENV_A.to_owned()))
            .with_object("gate_up", Err("no hipcc".to_owned()))
            .admitted_by(RELEASE)
            .unwrap_err();
        assert!(unbuilt.reason().contains("no hipcc"), "{unbuilt}");
        let unchecked = ExactnessToolchain::local_compiler(HIP_7_16_26385, true)
            .with_compile_inputs(Ok(ENV_A.to_owned()))
            .admitted_by(RELEASE)
            .unwrap_err();
        assert!(unchecked.reason().contains("was not built"), "{unchecked}");
        // The pack has no compile of its own: its environment is not probed, its objects are.
        let pack = ExactnessToolchain::installed_pack(HIP_7_16_26385, true)
            .with_object("gate_up", Ok(TEXT_PAIR.to_owned()));
        assert_eq!(pack.admitted_by(RELEASE), Ok(()));
        let pack_moved = ExactnessToolchain::installed_pack(HIP_7_16_26385, true)
            .with_object("gate_up", Ok(TEXT_MOVED.to_owned()));
        assert!(pack_moved.admitted_by(RELEASE).is_err());
    }

    /// Two entries of one version: the claim holds when either admits.
    #[test]
    fn a_claim_with_two_entries_of_one_version_holds_under_either() {
        const OTHER: QualifiedObject = QualifiedObject {
            module: "gate_up",
            text_sha256: TEXT_MOVED,
        };
        let two = [
            QualifiedToolchain {
                version: HIP_7_16_26385,
                inputs: QualifiedInputs::Digests(&[ENV_A]),
                objects: &[GATE_UP],
            },
            QualifiedToolchain {
                version: HIP_7_16_26385,
                inputs: QualifiedInputs::Digests(&[ENV_B]),
                objects: &[OTHER],
            },
        ];
        assert_eq!(observed(ENV_A, TEXT_PAIR).admitted_by(&two), Ok(()));
        assert_eq!(observed(ENV_B, TEXT_MOVED).admitted_by(&two), Ok(()));
        assert!(observed(ENV_A, TEXT_MOVED).admitted_by(&two).is_err());
        assert_eq!(qualified_object_modules(&two), vec!["gate_up"]);
    }

    /// A minimal ELF64 with a `.text` section (and a decoy `.text2`) around `text`.
    fn elf_with_text(text: &[u8]) -> Vec<u8> {
        let shstr = b"\0.text\0.text2\0.shstrtab\0";
        let mut elf = vec![0u8; 64];
        elf[..4].copy_from_slice(b"\x7fELF");
        elf[4] = 2;
        elf[5] = 1;
        let text_off = elf.len();
        elf.extend_from_slice(text);
        let str_off = elf.len();
        elf.extend_from_slice(shstr);
        let sh_off = (elf.len() + 7) & !7;
        elf.resize(sh_off, 0);
        let header = |name: u32, off: usize, size: usize| {
            let mut h = vec![0u8; 64];
            h[0..4].copy_from_slice(&name.to_le_bytes());
            h[4..8].copy_from_slice(&1u32.to_le_bytes());
            h[24..32].copy_from_slice(&(off as u64).to_le_bytes());
            h[32..40].copy_from_slice(&(size as u64).to_le_bytes());
            h
        };
        elf.extend(vec![0u8; 64]);
        elf.extend(header(1, text_off, text.len()));
        elf.extend(header(7, text_off, 1));
        elf.extend(header(14, str_off, shstr.len()));
        elf[40..48].copy_from_slice(&(sh_off as u64).to_le_bytes());
        elf[58..60].copy_from_slice(&64u16.to_le_bytes());
        elf[60..62].copy_from_slice(&4u16.to_le_bytes());
        elf[62..64].copy_from_slice(&3u16.to_le_bytes());
        elf
    }

    #[test]
    fn text_digest_hashes_only_the_text_section_of_the_arch_object() {
        let elf = elf_with_text(b"\x01\x02\x03\x04text-bytes");
        let digest = text_section_sha256(&elf, "gfx1151").unwrap();
        assert_eq!(
            digest,
            format!("{:x}", Sha256::digest(b"\x01\x02\x03\x04text-bytes"))
        );
        // The same text in a different ELF layout hashes the same.
        let mut padded = elf_with_text(b"\x01\x02\x03\x04text-bytes");
        padded.extend_from_slice(b"trailing notes");
        assert_eq!(text_section_sha256(&padded, "gfx1151").unwrap(), digest);
        // Moved bytes move the digest.
        assert_ne!(
            text_section_sha256(&elf_with_text(b"\x01\x02\x03\x04text-bytez"), "gfx1151").unwrap(),
            digest
        );
        // Anything that is not an ELF or has no `.text` is an error, never an empty digest.
        assert!(text_section_sha256(b"not an elf", "gfx1151").is_err());
        let mut broken = elf.clone();
        broken[60..62].copy_from_slice(&1u16.to_le_bytes());
        assert!(text_section_sha256(&broken, "gfx1151").is_err());
    }
}
