// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Compile HIP kernels to code objects (.hsaco) via hipcc.
//! Supports pre-compiled .hsaco blobs for deployment without ROCm SDK.

use hip_bridge::HipResult;
use radiowave::{CodeObjectCertification, ExistingCodeObjectRequest, SchedulerProfile};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};

use crate::code_object::CodeObjectRegistry;
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::thread;

struct PreparedModule {
    name: String,
    hash: String,
}

struct PreparedJob {
    source: String,
    module_flags: Vec<String>,
    modules: Vec<PreparedModule>,
}

struct CompletedJob {
    job: PreparedJob,
    result: HipResult<()>,
}

/// Finite CPU-only compilation work. Dropping a batch drains its workers.
pub struct KernelBatch {
    handles: Vec<thread::JoinHandle<Vec<CompletedJob>>>,
}

impl Drop for KernelBatch {
    fn drop(&mut self) {
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

use crate::compile_jobs::host_compile_job_budget;

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

/// True when `a` and `b` name the same filesystem object. Lexical equality is
/// checked first; if both paths exist, canonicalization also equates aliases
/// (symlinks, `.` / `..` segments) so two-directory logic never treats one
/// underlying dir as two targets.
fn same_path(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(ca), Ok(cb)) => ca == cb,
        _ => false,
    }
}

/// True when `path` is an existing nonempty regular file (usable HSACO blob).
fn nonempty_blob(path: &Path) -> bool {
    std::fs::metadata(path)
        .map(|m| m.is_file() && m.len() > 0)
        .unwrap_or(false)
}

/// Unique same-dir staging token (pid + counter + nanos) for parallel-safe temps.
fn unique_token() -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("{}_{n}_{nanos}", std::process::id())
}

/// Shared on-disk kernel cache root: `$HIPFIRE_KERNEL_CACHE` when set,
/// otherwise `$HOME/.hipfire_kernels` so every worktree and daemon on the
/// machine shares one content-keyed store instead of recompiling per CWD.
/// Falls back to the legacy CWD-relative dir only when `HOME` is unset.
/// Pre-existing CWD `.hipfire_kernels` dirs are left alone — they simply go
/// unused, never deleted or migrated by this code.
fn default_cache_root() -> PathBuf {
    if let Some(dir) = std::env::var_os("HIPFIRE_KERNEL_CACHE") {
        return PathBuf::from(dir);
    }
    if let Some(home) = std::env::var_os("HOME") {
        return PathBuf::from(home).join(".hipfire_kernels");
    }
    PathBuf::from(".hipfire_kernels")
}

/// Content-keyed stem for hot entries: module name plus the full cache hash
/// (source + flags + arch + toolchain + ABI). Distinct triples map to
/// distinct paths, so a nonempty hit needs no sidecar validation and two
/// daemons from different builds sharing one root never collide on a path.
fn hot_stem(name: &str, src_hash: &str) -> String {
    format!("{name}.{src_hash}")
}

/// Process-wide lock for one cache path's compile and publish; see
/// `KernelCompiler::hipcc_compile_publish`. Entries live for the process:
/// one per distinct kernel stem it JIT-compiles.
fn stem_publish_lock(stem_path: &Path) -> Arc<Mutex<()>> {
    static LOCKS: std::sync::LazyLock<Mutex<HashMap<PathBuf, Arc<Mutex<()>>>>> =
        std::sync::LazyLock::new(|| Mutex::new(HashMap::new()));
    let mut locks = LOCKS.lock().unwrap_or_else(|e| e.into_inner());
    Arc::clone(locks.entry(stem_path.to_path_buf()).or_default())
}

/// Final hot object filename for a (`name`, `src_hash`) pair.
fn hot_object_name(name: &str, src_hash: &str) -> String {
    format!("{}.hsaco", hot_stem(name, src_hash))
}

/// Validated pair: nonempty regular HSACO **and** matching hash sidecar.
/// A hash alone never certifies a missing/empty/directory blob. A blob alone
/// is never treated as hash-validated.
fn pair_valid(hsaco: &Path, hash: &Path, src_hash: &str) -> bool {
    if !nonempty_blob(hsaco) {
        return false;
    }
    hash.exists() && {
        let stored = std::fs::read_to_string(hash).unwrap_or_default();
        stored.trim() == src_hash
    }
}

const PACK_INDEX_VERSION: u32 = 1;

/// One object per module; the index authenticates the bytes and records the
/// producing compiler separately from the portable lookup key.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PackIndex {
    version: u32,
    module: String,
    symbols: Vec<String>,
    arch: String,
    source_sha256: String,
    flags: Vec<String>,
    scheduler_profile: String,
    cache_abi: u32,
    packaging_key: String,
    object_sha256: String,
    toolchain_id: String,
    toolchain_sha256: String,
}

fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

/// The recorded toolchain of one pack index (`<module>.index.json`), `None` for bytes that
/// are not an index or record no toolchain.
fn index_toolchain_id(bytes: &[u8]) -> Option<String> {
    serde_json::from_slice::<PackIndex>(bytes)
        .ok()
        .map(|index| index.toolchain_id)
        .filter(|id| !id.is_empty())
}

/// The toolchain an installed pack directory was built by: the first index's record. A pack
/// is uniform by construction (`kernel_pack::verify_dir` rejects a mixed one at install).
fn pack_toolchain_id(dir: &Path) -> Option<String> {
    std::fs::read_dir(dir)
        .ok()?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.ends_with(".index.json"))
        })
        .find_map(|path| index_toolchain_id(&std::fs::read(path).ok()?))
}

fn valid_identifier(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompileRecipe {
    pub arch: String,
    pub flags: Vec<String>,
    pub scheduler_profile: Option<String>,
    pub cache_abi: u32,
}

/// Transactionally publish a blob+hash pair into `dest_dir`.
///
/// Staging uses same-directory temps so `rename` is atomic on one volume.
/// Order: stage blob → verify nonempty → stage hash → **invalidate old hash**
/// → publish blob → publish hash. A crash mid-publish never leaves a hash that
/// certifies a missing/wrong-generation blob. `force` replaces even when the
/// destination pair already matches `src_hash`.
///
/// When `src_blob` is already the destination blob path, only the hash sidecar
/// is repaired (still via stage+rename). Never copies a path onto itself.
fn publish_pair(
    dest_dir: &Path,
    name: &str,
    src_blob: &Path,
    src_hash: &str,
    force: bool,
) -> Result<(), String> {
    let dest_hsaco = dest_dir.join(format!("{name}.hsaco"));
    let dest_hash = dest_dir.join(format!("{name}.hash"));

    if !force && pair_valid(&dest_hsaco, &dest_hash, src_hash) {
        return Ok(());
    }

    if !nonempty_blob(src_blob) {
        return Err(format!("{name}: source blob missing or empty"));
    }

    let token = unique_token();
    let tmp_hsaco = dest_dir.join(format!(".{name}.{token}.hsaco.tmp"));
    let tmp_hash = dest_dir.join(format!(".{name}.{token}.hash.tmp"));
    let cleanup = || {
        let _ = std::fs::remove_file(&tmp_hsaco);
        let _ = std::fs::remove_file(&tmp_hash);
    };

    let same_blob = same_path(src_blob, &dest_hsaco);

    if !same_blob {
        if let Err(e) = std::fs::copy(src_blob, &tmp_hsaco) {
            cleanup();
            return Err(format!("{name}: blob stage failed ({e})"));
        }
        if !nonempty_blob(&tmp_hsaco) {
            cleanup();
            return Err(format!("{name}: staged blob empty"));
        }
    }

    if let Err(e) = std::fs::write(&tmp_hash, src_hash) {
        cleanup();
        return Err(format!("{name}: hash stage failed ({e})"));
    }

    // Invalidate old hash before publishing a replacement blob so an old
    // sidecar can never certify a new generation.
    let _ = std::fs::remove_file(&dest_hash);

    if !same_blob {
        if let Err(e) = std::fs::rename(&tmp_hsaco, &dest_hsaco) {
            cleanup();
            return Err(format!("{name}: blob publish failed ({e})"));
        }
    }

    if let Err(e) = std::fs::rename(&tmp_hash, &dest_hash) {
        let _ = std::fs::remove_file(&tmp_hash);
        return Err(format!("{name}: hash publish failed ({e})"));
    }

    Ok(())
}

/// Ordered candidates for the read-only pre-compiled kernel directory:
/// beside the running executable, then `kernels/compiled` under the CWD, then
/// `bin/kernels/compiled` under the hipfire home.
///
/// The home candidate goes through [`hipfire_config::hipfire_home`], so an
/// explicit `HIPFIRE_HOME` is honored. The previous hard-coded `$HOME/.hipfire`
/// fallback ignored it and could silently serve another install's kernels:
/// with `HIPFIRE_HOME` pointed at a test install whose kernel dir was absent,
/// the loader fell back across homes to objects packaged against a different
/// source tree and every load died in `packaged object rejected (index
/// mismatch)` naming the other home's paths.
fn precompiled_dir_for(arch: &str) -> Option<PathBuf> {
    precompiled_dir_choice(
        std::env::current_exe().ok().and_then(|exe| {
            exe.parent()
                .map(|p| crate::kernel_pack::pack_arch_dir(p, arch))
        }),
        Some(PathBuf::from("kernels/compiled").join(arch)),
        hipfire_config::hipfire_home()
            .ok()
            .map(|home| home.join("bin").join("kernels").join("compiled").join(arch)),
    )
}

/// First candidate that exists as a directory, in probe order.
fn precompiled_dir_choice(
    exe: Option<PathBuf>,
    cwd: Option<PathBuf>,
    home: Option<PathBuf>,
) -> Option<PathBuf> {
    exe.filter(|p| p.is_dir())
        .or_else(|| cwd.filter(|p| p.is_dir()))
        .or_else(|| home.filter(|p| p.is_dir()))
}

/// Publish only a nonempty blob into `dest_dir`, removing any orphan hash so
/// it cannot certify the copied content. Used for hashless cold seed fallback.
fn publish_blob_only(dest_dir: &Path, name: &str, src_blob: &Path) -> Result<(), String> {
    let dest_hsaco = dest_dir.join(format!("{name}.hsaco"));
    let dest_hash = dest_dir.join(format!("{name}.hash"));

    if !nonempty_blob(src_blob) {
        return Err(format!("{name}: source blob missing or empty"));
    }
    if same_path(src_blob, &dest_hsaco) {
        // Drop orphan hash that would certify this blob under the wrong key.
        let _ = std::fs::remove_file(&dest_hash);
        return Ok(());
    }

    let token = unique_token();
    let tmp_hsaco = dest_dir.join(format!(".{name}.{token}.hsaco.tmp"));
    if let Err(e) = std::fs::copy(src_blob, &tmp_hsaco) {
        let _ = std::fs::remove_file(&tmp_hsaco);
        return Err(format!("{name}: blob stage failed ({e})"));
    }
    if !nonempty_blob(&tmp_hsaco) {
        let _ = std::fs::remove_file(&tmp_hsaco);
        return Err(format!("{name}: staged blob empty"));
    }

    // Remove hash before blob publish so it cannot certify the new content.
    let _ = std::fs::remove_file(&dest_hash);

    if let Err(e) = std::fs::rename(&tmp_hsaco, &dest_hsaco) {
        let _ = std::fs::remove_file(&tmp_hsaco);
        return Err(format!("{name}: blob publish failed ({e})"));
    }
    Ok(())
}

fn publish_index(dir: &Path, index: &PackIndex) -> Result<(), String> {
    let path = dir.join(format!("{}.index.json", index.module));
    let temp = dir.join(format!(".{}.{}.index.tmp", index.module, unique_token()));
    let bytes = serde_json::to_vec_pretty(index).map_err(|e| e.to_string())?;
    std::fs::write(&temp, bytes).map_err(|e| e.to_string())?;
    std::fs::rename(&temp, &path).map_err(|e| {
        let _ = std::fs::remove_file(&temp);
        e.to_string()
    })
}

/// Seed hot from cold using **complete kernel pairs**, never independent
/// entry-by-entry copies.
///
/// - Orphan cold hashes and empty/directory blobs are ignored.
/// - Skip only when hot is already a nonempty pair with the **same** cold hash.
/// - Pair replacement publishes blob then hash as a unit (via `publish_pair`).
/// - Hashless nonempty cold may seed only when hot has no validated pair, and
///   any orphan hot hash is removed before the blob is published.
fn seed_hot_from_cold(cold: &Path, hot: &Path) -> std::io::Result<()> {
    if same_path(cold, hot) {
        return Ok(());
    }
    std::fs::create_dir_all(hot)?;

    for entry in std::fs::read_dir(cold)? {
        let entry = entry?;
        let src = entry.path();
        let ext = src.extension().and_then(|s| s.to_str()).unwrap_or("");
        // Blob-centric: never iterate orphan .hash files as seed units.
        if ext != "hsaco" {
            continue;
        }
        if !nonempty_blob(&src) {
            continue;
        }
        let stem = match src.file_stem().and_then(|s| s.to_str()) {
            Some(s) if !s.is_empty() && !s.starts_with('.') => s,
            _ => continue,
        };
        // Index-managed objects must be checked at their original path: a
        // seed of only the pair would discard object SHA and toolchain identity.
        if cold.join(format!("{stem}.index.json")).exists() {
            continue;
        }

        let cold_hash_path = cold.join(format!("{stem}.hash"));
        let hot_hsaco = hot.join(format!("{stem}.hsaco"));
        let hot_hash = hot.join(format!("{stem}.hash"));

        let cold_hash = std::fs::read_to_string(&cold_hash_path)
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());

        match &cold_hash {
            Some(h) => {
                // Complete cold pair: skip only when hot already matches that hash.
                if pair_valid(&hot_hsaco, &hot_hash, h) {
                    continue;
                }
                if let Err(e) = publish_pair(hot, stem, &src, h, true) {
                    return Err(std::io::Error::other(e));
                }
            }
            None => {
                // Hashless cold fallback: only when hot has no validated pair
                // (nonempty blob + any hash sidecar written by a prior compile).
                let hot_has_validated_pair = nonempty_blob(&hot_hsaco) && hot_hash.exists();
                if hot_has_validated_pair {
                    continue;
                }
                if let Err(e) = publish_blob_only(hot, stem, &src) {
                    return Err(std::io::Error::other(e));
                }
            }
        }
    }
    Ok(())
}

/// Cache-key version. Bump when the kernel ABI or hipcc invocation changes in a
/// way that makes previously-cached `.hsaco` blobs incompatible, to force a clean
/// recompile instead of loading a stale "invalid device image".
///
/// 5: `core_hipcc_flags` gained `-fuse-cuid=none`, so objects built under 4
/// carry a path-derived `__hip_cuid_*` symbol that current builds do not.
///
/// 6: `core_hipcc_flags` gained `-mcode-object-version=6`, so the code-object
/// version no longer follows the compiler default (which LLVM 24 may move).
///
/// 7: the JIT argv gained `-isystem<root>/include`, so objects built under 6 on a host with
/// distro HIP development headers (`/usr/include/hip`) were compiled against those headers
/// instead of the selected ROCm root's; on a clean host the bytes do not change, but the key
/// cannot tell the two apart, so a hot cache or pack built under 6 is rebuilt.
pub const KERNEL_CACHE_ABI: u32 = 7;

/// Leading hipcc flags of every runtime JIT and packaged compile. The argv and
/// the recipe recorded in pack indexes both come from here, so they cannot drift.
///
/// - `--no-offload-compress`: clang ≥19 compresses offload bundles by default.
///   HIP's loader accepts the compressed container; the public HSA reader
///   Redline uses does not, so a CCOB blob demotes every retained route to
///   plain HIP.
/// - `-fuse-cuid=none`: without it hipcc emits a `__hip_cuid_<md5>` symbol named
///   after the input path and the full argv. JIT inputs and outputs live under
///   the cache root with unique temp names, so two compiles of the same source
///   and recipe produced different bytes with identical code. With it, the
///   bytes depend only on the source, the recipe and the toolchain and headers
///   the compile resolves.
/// - `-mcode-object-version=6`: pins the AMDGPU code-object version instead of
///   inheriting the compiler default, which a newer LLVM may change. The
///   current toolchain already defaults to v6, so its objects do not change.
fn core_hipcc_flags(arch: &str) -> Vec<String> {
    vec![
        "--genco".to_owned(),
        format!("--offload-arch={arch}"),
        "-O3".to_owned(),
        "--no-offload-compress".to_owned(),
        "-fuse-cuid=none".to_owned(),
        "-mcode-object-version=6".to_owned(),
    ]
}

/// Compiles HIP kernel sources to code objects, with caching.
///
/// Two-directory contract:
/// - **hot** (`cache_dir`): shared JIT workspace
///   (`$HOME/.hipfire_kernels/{arch}` by default). Hot filenames are
///   content-keyed (`{name}.{hash}.hsaco`), so a nonempty hit is by
///   construction the right blob. Preferred for lookup after seeding.
/// - **cold** (`cold_dir`): the installed kernel pack
///   (`kernels/compiled/{arch}` under the installed binary). Read-only to the
///   runtime: it is only read for indexed-package verification and to seed
///   hot. Distinct from hot; must not be collapsed into the lookup dir.
///
/// `precompiled_dir` is the lookup view: hot when it has blobs, otherwise cold.
/// Tries that first (with hash validation), then falls back to hipcc into hot.
/// JIT misses and rejected packaged objects are rebuilt into hot only; the
/// runtime never writes under an installed pack.
pub struct KernelCompiler {
    cache_dir: PathBuf,
    arch: String,
    compiled: HashMap<String, PathBuf>,
    /// Admitted in-memory code objects, bound once per successful load.
    code_objects: CodeObjectRegistry,
    /// Lookup directory for pre-compiled blobs (hot when seeded, else cold).
    precompiled_dir: Option<PathBuf>,
    /// Installed kernel pack (`kernels/compiled/{arch}`). Read-only: consulted
    /// for indexed-package verification and hot seeding, never written. Kept
    /// even when lookup prefers the hot path.
    cold_dir: Option<PathBuf>,
    has_hipcc: bool,
    pub extra_flags: String,
    /// Exact gfx1151 JIT module names compiled in CU mode. This is an
    /// experiment boundary for per-code-object admission; other arches and
    /// unlisted modules retain their existing WGP-mode code objects.
    gfx1151_cumode_modules: HashSet<String>,
    /// Toolchain fingerprint (hipcc --version first line). Folded into the cache
    /// hash so blobs built by a different compiler/ROCm don't get reused across
    /// builds sharing one `.hipfire_kernels` dir (the "invalid device image" trap).
    toolchain_id: String,
    /// Resolved device-compiler binary. Bare "hipcc" when PATH provides it;
    /// otherwise an absolute path discovered under a resolved ROCm root.
    hipcc_bin: std::path::PathBuf,
    /// ROCM_PATH handed to the spawned compiler so it can find its own LLVM.
    /// None when the environment already sets it.
    rocm_env_root: Option<std::path::PathBuf>,
    /// ROCm root every compile names with `--rocm-path`/`--hip-path`/`-I`
    /// ([`hipfire_config::rocm::compile_root`]); hipcc builds with this
    /// root's clang, so `toolchain_id` describes it.
    device_root: Option<std::path::PathBuf>,
    /// Override scheduler profile applied to all kernels when set via
    /// `HIPFIRE_SCHED_PROFILE`. `None` selects the per-kernel table.
    sched_profile_override: Option<SchedulerProfile>,
    /// [`Self::exactness_compile_inputs`], probed on first use.
    exactness_inputs: std::sync::OnceLock<Result<String, String>>,
}

/// Resolved device compiler and its identity, probed once per process use.
struct DeviceCompilerProbe {
    /// Resolved device-compiler binary. Bare "hipcc" when PATH provides it;
    /// otherwise an absolute path discovered under a resolved ROCm root.
    hipcc_bin: PathBuf,
    /// ROCM_PATH handed to the spawned compiler so it can find its own LLVM.
    rocm_env_root: Option<PathBuf>,
    /// Root passed to every compile; see [`KernelCompiler::device_root`].
    device_root: Option<PathBuf>,
    has_hipcc: bool,
    /// `hipcc --version` first line, plus the rooted compiler's identity when
    /// `device_root` is not the compiler's own root and changes it (see
    /// [`toolchain_identity`]); empty when no compiler ran.
    toolchain_id: String,
    /// `HIPFIRE_NO_DEVICE_COMPILER` forced the compiler absent.
    disabled: bool,
}

fn probe_device_compiler() -> DeviceCompilerProbe {
    // Probe for hipcc once at init, not per-kernel. Capture its version line
    // as a toolchain fingerprint for the cache hash (Fix #1).
    //
    // Resolve hipcc through the same selected ROCm root as the runtime and
    // headers. Probing a bare PATH hipcc first could pair a configured
    // ROCM_PATH from one version with another version's compiler.
    let resolved_hipcc = hipfire_config::rocm::tool("hipcc");
    let hipcc_bin = resolved_hipcc
        .clone()
        .unwrap_or_else(|| std::path::PathBuf::from("hipcc"));
    // hipcc resolves its LLVM as $ROCM_PATH/lib/llvm/bin/clang++ and
    // ROCM_PATH defaults to /opt/rocm. On a root elsewhere the probe below
    // still succeeds while every real compile fails, so hand the child the
    // selected compiler's installation root unless the operator already
    // set one that matches.
    let rocm_env_root = hipfire_config::rocm::compiler_env_root(&hipcc_bin);
    // The root named in every compile's argv. hipcc builds with the clang of
    // the root its `--rocm-path` names, not its own, so this is the
    // compiler's own root whenever that is complete.
    let device_root = resolved_hipcc
        .as_deref()
        .and_then(hipfire_config::rocm::compile_root);

    // HIPFIRE_NO_DEVICE_COMPILER=1 makes the engine behave as if no device
    // compiler exists, so pre-compiled blobs are used verbatim instead of
    // being recompiled locally.
    //
    // This has to be an explicit switch. It used to be achievable by
    // removing the compiler from PATH, because the probe was a bare
    // `Command::new("hipcc")`. Resolved-root discovery (added so a ROCm
    // rooted outside /opt/rocm still works) finds the compiler regardless
    // of PATH, which silently defeated PATH-shadowing and made
    // "pin these exact code objects" quietly recompile instead. Verified:
    // a pinned cross-machine run reported 0 recompiles while actually
    // executing locally-built blobs. The probe runs before and without a
    // `Gpu`, so it reads the resolved process config through `FeatureFlags`.
    let disabled = crate::feature_flags::FeatureFlags::no_device_compiler_from_active_config();

    let hipcc_out = if disabled || resolved_hipcc.is_none() {
        None
    } else {
        let mut probe = Command::new(&hipcc_bin);
        probe.arg("--version");
        if let Some(root) = &rocm_env_root {
            probe.env("ROCM_PATH", root);
        }
        probe.output().ok()
    };
    let has_hipcc = hipcc_out
        .as_ref()
        .map(|o| o.status.success())
        .unwrap_or(false);
    let version_of = |o: &std::process::Output| String::from_utf8_lossy(&o.stdout).into_owned();
    let toolchain_id = match &hipcc_out {
        Some(plain) if has_hipcc => {
            // A root other than the compiler's own (a split install whose
            // compiler prefix has no headers) can swap the clang behind the
            // same version line; probe the version as the compiles run it.
            // Before compiles named the compiler's own root they named the
            // selected runtime root when it was complete (and no root
            // otherwise, so hipcc used its own). Where that root differs from
            // today's, an existing cache holds objects another clang built
            // under this version line.
            let legacy_root =
                hipfire_config::rocm::root().filter(|r| hipfire_config::rocm::is_complete_root(r));
            let moved = matches!(
                (&legacy_root, &device_root),
                (Some(old), Some(new)) if !hipfire_config::rocm::paths_same_root(old, new)
            );
            let rooted = device_root
                .as_deref()
                .filter(|root| {
                    moved || !hipfire_config::rocm::is_compiler_own_root(&hipcc_bin, root)
                })
                .map(|root| {
                    let mut probe = Command::new(&hipcc_bin);
                    probe
                        .args(KernelCompiler::rocm_root_flags(root))
                        .arg("--version");
                    if let Some(env_root) = &rocm_env_root {
                        probe.env("ROCM_PATH", env_root);
                    }
                    probe
                        .output()
                        .ok()
                        .filter(|o| o.status.success())
                        .map(|o| version_of(&o))
                        .unwrap_or_else(|| format!("unprobed --rocm-path={}", root.display()))
                });
            // hipcc builds with the clang `HIP_CLANG_PATH` names and clang links
            // the device libraries `HIP_DEVICE_LIB_PATH` names, whatever root the
            // flags name; the version line names neither. Name them when they are
            // another compiler or library set than the compile root's own.
            let plain_text = version_of(plain);
            let env_dir = |var: &str| {
                std::env::var_os(var)
                    .filter(|v| !v.is_empty())
                    .map(PathBuf::from)
            };
            let used_clang = plain_text
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .nth(1)
                .unwrap_or("");
            let clang_swapped = device_root
                .as_deref()
                .zip(env_dir("HIP_CLANG_PATH"))
                .is_some_and(|(root, dir)| {
                    env_clang_differs(root, &dir, used_clang, clang_version_line)
                });
            let device_libs = device_root
                .as_deref()
                .zip(env_dir("HIP_DEVICE_LIB_PATH"))
                .and_then(|(root, dir)| env_device_libs_differ(root, &dir, bitcode_digest));
            let identity = toolchain_identity(
                &plain_text,
                rooted
                    .as_deref()
                    .or(clang_swapped.then_some(plain_text.as_str())),
                moved || clang_swapped,
            );
            match device_libs {
                Some(digest) => format!("{identity} (device libraries {digest})"),
                None => identity,
            }
        }
        Some(plain) => version_of(plain)
            .lines()
            .next()
            .unwrap_or("")
            .trim()
            .to_string(),
        None => String::new(),
    };
    DeviceCompilerProbe {
        hipcc_bin,
        rocm_env_root,
        device_root,
        has_hipcc,
        toolchain_id,
        disabled,
    }
}

/// Where hipcc finds clang under a ROCm root when `HIP_CLANG_PATH` is unset.
const ROOT_CLANGS: &[&str] = &["lib/llvm/bin/clang", "llvm/bin/clang"];

/// Where clang finds the device libraries under a ROCm root when
/// `HIP_DEVICE_LIB_PATH` is unset.
const ROOT_DEVICE_LIBS: &[&str] = &["amdgcn/bitcode", "lib/llvm/amdgcn/bitcode"];

/// Whether `HIP_CLANG_PATH` (`clang_dir`) makes hipcc build with another
/// compiler than the clang the compile root `root` supplies. `used` is the
/// clang line hipcc reports with the environment applied; `version_line` runs
/// `<clang> --version`. A root without a clang of its own has nothing to swap
/// (such installs, Nix among them, name their clang only through the
/// variable), and another file reporting the same build (a wrapper) is the
/// same compiler.
fn env_clang_differs(
    root: &Path,
    clang_dir: &Path,
    used: &str,
    version_line: impl Fn(&Path) -> Option<String>,
) -> bool {
    let Some(own) = ROOT_CLANGS
        .iter()
        .find_map(|clang| std::fs::canonicalize(root.join(clang)).ok())
    else {
        return false;
    };
    if std::fs::canonicalize(clang_dir.join("clang")).is_ok_and(|named| named == own) {
        return false;
    }
    version_line(&own).is_none_or(|line| line.trim() != used.trim())
}

/// The first line of `<clang> --version`.
fn clang_version_line(clang: &Path) -> Option<String> {
    let output = Command::new(clang).arg("--version").output().ok()?;
    output.status.success().then(|| {
        String::from_utf8_lossy(&output.stdout)
            .lines()
            .next()
            .unwrap_or("")
            .to_owned()
    })
}

/// The digest of the device libraries `HIP_DEVICE_LIB_PATH` (`lib_dir`) names
/// when they differ from the ones the compile root `root` supplies, by
/// `digest` (or `unreadable <dir>`); `None` when they are the same directory or
/// the same files, or the root has none of its own.
fn env_device_libs_differ(
    root: &Path,
    lib_dir: &Path,
    digest: impl Fn(&Path) -> Option<String>,
) -> Option<String> {
    let own = ROOT_DEVICE_LIBS
        .iter()
        .find_map(|dir| std::fs::canonicalize(root.join(dir)).ok())?;
    if std::fs::canonicalize(lib_dir).is_ok_and(|named| named == own) {
        return None;
    }
    let named = digest(lib_dir);
    if named.is_some() && named == digest(&own) {
        return None;
    }
    Some(named.unwrap_or_else(|| format!("unreadable {}", lib_dir.display())))
}

/// SHA-256 over the sorted names and contents of the `.bc` files in `dir`;
/// `None` when it cannot be read or holds none.
fn bitcode_digest(dir: &Path) -> Option<String> {
    use sha2::{Digest, Sha256};
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| path.extension().is_some_and(|ext| ext == "bc"))
        .collect();
    if files.is_empty() {
        return None;
    }
    files.sort();
    let mut hasher = Sha256::new();
    for file in &files {
        hasher.update(file.file_name()?.as_encoded_bytes());
        hasher.update([0]);
        hasher.update(std::fs::read(file).ok()?);
    }
    Some(format!("{:x}", hasher.finalize()))
}

/// JIT toolchain identity from `hipcc --version` (`plain`) and, when the
/// compiles name a root other than the compiler's own, `hipcc --version` run
/// with that root's flags (`rooted`). `moved`: the compiles name another root
/// than the selected runtime root, which is what they named before they
/// followed the compiler.
///
/// Only the first two lines (HIP version, clang version) are compared:
/// install paths further down differ between equal compilers.
///
/// The identity stays the plain first line, which every single-root install
/// and every existing cache and exactness row is keyed by, unless the rooted
/// run reports a different compiler (hipcc builds with another clang than the
/// version line names) or the root moved (an existing cache may hold objects
/// another clang built under this version line). Then the rooted lines are
/// appended, so those objects get their own key and no version-line claim
/// matches them.
fn toolchain_identity(plain: &str, rooted: Option<&str>, moved: bool) -> String {
    let head = |text: &str| {
        text.lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .take(2)
            .collect::<Vec<_>>()
            .join("; ")
    };
    let first = plain.lines().next().unwrap_or("").trim();
    match rooted.map(head) {
        Some(rooted) if moved || rooted != head(plain) => {
            format!("{first} (compiles with {rooted})")
        }
        _ => first.to_string(),
    }
}

impl KernelCompiler {
    /// The toolchain identity a runtime on this machine checks pack indexes
    /// against, or `None` when no device compiler resolves (then any recorded
    /// toolchain is accepted and packaged objects load verbatim).
    pub fn local_toolchain_id() -> Option<String> {
        Some(probe_device_compiler().toolchain_id).filter(|id| !id.is_empty())
    }

    pub fn new(arch: &str, extra_flags: String) -> HipResult<Self> {
        // Hot JIT cache defaults to the shared `$HOME/.hipfire_kernels` root
        // (overridable via `HIPFIRE_KERNEL_CACHE`), so parallel worktrees and
        // daemons on one machine share compiled kernels instead of each
        // recompiling into its own CWD dir. Sharing is safe because hot
        // filenames are content-keyed (`{name}.{hash}.hsaco`, hash covering
        // source + flags + arch + toolchain + ABI): distinct builds map to
        // distinct paths and never clobber each other's blobs, and all entry
        // writes are atomic (same-dir temp + rename) so a concurrent reader
        // only ever sees a complete entry. Per-arch subdirs still isolate
        // hetero processes (gfx906 + gfx1031) as before.
        let cache_root = default_cache_root();
        let cache_dir = cache_root.join(arch);
        std::fs::create_dir_all(&cache_dir).map_err(|e| {
            hip_bridge::HipError::new(0, &format!("failed to create cache dir: {e}"))
        })?;

        // Probe for pre-compiled kernels: exe-relative → CWD-relative → the
        // hipfire home (HIPFIRE_HOME, else ~/.hipfire).
        let precompiled_dir = precompiled_dir_for(arch);

        // Seed the hot path from the installed pack (read-only to the runtime).
        // Cold survives reboots / process restarts; hot may not (or may be
        // worktree-local). Copy is incremental — only copies files not already
        // present as a JIT-validated hot pair (see seed_hot_from_cold skip rule).
        // Stale pairs are not wiped by update: a rejected or stale packaged
        // object is recompiled by hipcc into hot only; the install dir is never
        // rewritten.
        // cache_dir is already arch-keyed; the hot dir IS the cache dir.
        let cold_dir = precompiled_dir;
        let hot_dir = cache_dir.clone();
        if let Some(cold) = &cold_dir {
            if let Err(e) = seed_hot_from_cold(cold, &hot_dir) {
                eprintln!(
                    "  hot-path seed failed at {} ({e}) — falling back to install dir reads",
                    hot_dir.display()
                );
            }
        }
        // Prefer the hot-path dir when it exists and has contents.
        // This is what the `compile()` lookup uses from here on. Cold stays
        // on `cold_dir` for indexed verification only, never for writes.
        let effective_precompiled = if hot_dir.is_dir()
            && std::fs::read_dir(&hot_dir)
                .map(|mut it| {
                    it.any(|e| {
                        e.map(|e| e.path().extension().map(|x| x == "hsaco").unwrap_or(false))
                            .unwrap_or(false)
                    })
                })
                .unwrap_or(false)
        {
            Some(hot_dir.clone())
        } else {
            cold_dir.clone()
        };

        if let Some(ref dir) = effective_precompiled {
            eprintln!("  pre-compiled kernels: {}", dir.display());
        }
        let precompiled_dir = effective_precompiled;

        let probe = probe_device_compiler();
        if probe.disabled {
            eprintln!(
                "  HIPFIRE_NO_DEVICE_COMPILER set — treating the device compiler as absent; \
                 pre-compiled blobs will be used verbatim"
            );
        }
        let DeviceCompilerProbe {
            hipcc_bin,
            rocm_env_root,
            device_root,
            has_hipcc,
            toolchain_id,
            ..
        } = probe;

        let gfx1151_cumode_modules = if arch == "gfx1151" {
            hipfire_config::developer_var("HIPFIRE_GFX1151_CUMODE_MODULES")
                .unwrap_or_default()
                .split(|character: char| {
                    character == ',' || character == ';' || character.is_whitespace()
                })
                .filter(|module| !module.is_empty())
                .map(str::to_owned)
                .collect::<HashSet<_>>()
        } else {
            HashSet::new()
        };
        if !gfx1151_cumode_modules.is_empty() {
            let mut modules = gfx1151_cumode_modules.iter().cloned().collect::<Vec<_>>();
            modules.sort();
            eprintln!("  gfx1151 CU-mode modules: {}", modules.join(","));
        }

        let sched_profile_override = hipfire_config::developer_var("HIPFIRE_SCHED_PROFILE")
            .ok()
            .and_then(|value| SchedulerProfile::parse(&value));

        Ok(Self {
            cache_dir,
            arch: arch.to_string(),
            compiled: HashMap::new(),
            code_objects: CodeObjectRegistry::default(),
            precompiled_dir,
            cold_dir,
            has_hipcc,
            hipcc_bin,
            rocm_env_root,
            device_root,
            extra_flags,
            gfx1151_cumode_modules,
            toolchain_id,
            sched_profile_override,
            exactness_inputs: std::sync::OnceLock::new(),
        })
    }

    /// Returns a reference to all compiled kernel paths (name → .hsaco path).
    pub fn compiled_kernels(&self) -> &HashMap<String, PathBuf> {
        &self.compiled
    }

    /// Module/function → admitted code-object bindings shared by every loader
    /// (hipcc cache and embedded images). Recording resolves launched
    /// functions here; it never reopens a file.
    pub fn code_objects(&self) -> &CodeObjectRegistry {
        &self.code_objects
    }

    pub(crate) fn code_objects_mut(&mut self) -> &mut CodeObjectRegistry {
        &mut self.code_objects
    }

    fn module_flags_for(
        arch: &str,
        name: &str,
        gfx1151_cumode_modules: &HashSet<String>,
    ) -> Vec<String> {
        if matches!(arch, "gfx1100" | "gfx1151" | "gfx1201")
            && matches!(
                name,
                "gdn_chunk_prep"
                    | "gdn_chunk_prep_fixup"
                    | "gdn_chunk_kkt_solve"
                    | "gdn_chunk_kkt_solve_batched"
                    | "gdn_chunk_scan"
                    | "gdn_chunk_scan_emu_bf16"
                    | "gdn_chunk_scan_emu_f16"
                    | "gdn_chunk_scan_bf16"
                    | "gdn_chunk_scan_bf16_mseg"
                    | "gdn_chunk_scan_gfx1151"
                    | "gdn_chunk_prep_gfx11"
                    | "gdn_chunk_kkt_solve_gfx1100"
            )
        {
            let mut flags = vec!["-ffp-contract=off".to_owned()];
            if arch == "gfx1201" && name.starts_with("gdn_chunk_scan") {
                flags.push("-mcumode".to_owned());
            }
            flags
        } else if arch == "gfx1151" && gfx1151_cumode_modules.contains(name) {
            vec!["-mcumode".to_owned()]
        } else if name == "qwen4_gemv_bf16_xf32_otile" {
            // Only the gfx1201 kernel registry builds this module, so the name scopes the flag
            // to gfx1201. Its pipelined entries pin their load issue points with
            // `sched_barrier`, which the IR-level SLP vectorizer does not respect: HIP 7.17's SLP
            // gathers the products of all pipelined groups into one vector after the last
            // barrier, keeps every group's loads live at once and spills (228 to 1932 bytes of
            // scratch, which the PM4 tape refuses). Without SLP no entry uses scratch under HIP
            // 7.16 or 7.17; HIP 7.16 builds every entry but the six `x4_rows_otile_o2_r<R>` to
            // the same code, and ROCm 7.2.0 / 7.2.1 build all of them to the same code.
            vec!["-fno-slp-vectorize".to_owned()]
        } else {
            Vec::new()
        }
    }

    fn module_flags(&self, name: &str) -> Vec<String> {
        Self::module_flags_with_profile(
            &self.arch,
            name,
            &self.gfx1151_cumode_modules,
            self.scheduler_profile_for(name),
        )
    }

    fn module_flags_with_profile(
        arch: &str,
        name: &str,
        gfx1151_cumode_modules: &HashSet<String>,
        profile: SchedulerProfile,
    ) -> Vec<String> {
        let mut flags = Self::module_flags_for(arch, name, gfx1151_cumode_modules);
        flags.extend(profile.llvm_args().iter().map(|flag| flag.to_string()));
        flags
    }

    /// Select the profile registered for this module; the developer-only
    /// `HIPFIRE_SCHED_PROFILE` overrides it for whole-run experiments.
    fn scheduler_profile_for(&self, name: &str) -> SchedulerProfile {
        if let Some(profile) = self.sched_profile_override {
            return profile;
        }
        crate::kernels::scheduler_profile_for_module(&self.arch, name)
    }

    /// Single hashing sequence for all kernel cache keys. Every caller must
    /// go through this so KERNEL_CACHE_ABI or field order changes cannot
    /// silently diverge between JIT and packaging paths.
    fn hash_parts(
        source: &str,
        arch: &str,
        extra_flags: &str,
        module_flags: &[String],
        toolchain_id: &str,
        scheduler_profile: SchedulerProfile,
        arm: &str,
        builder_version: &str,
        kernel_id_variant: &str,
        assembler_identity: &str,
    ) -> String {
        let mut hasher = DefaultHasher::new();
        source.hash(&mut hasher);
        arch.hash(&mut hasher);
        extra_flags.hash(&mut hasher);
        if !module_flags.is_empty() {
            "module-flags-v1".hash(&mut hasher);
            module_flags.hash(&mut hasher);
        }
        toolchain_id.hash(&mut hasher);
        scheduler_profile.as_str().hash(&mut hasher);
        arm.hash(&mut hasher);
        builder_version.hash(&mut hasher);
        kernel_id_variant.hash(&mut hasher);
        assembler_identity.hash(&mut hasher);
        KERNEL_CACHE_ABI.hash(&mut hasher);
        format!("{:016x}", hasher.finish())
    }

    /// Distinct identity for a builder-authored object. This computes the key
    /// only; custom `.hxaco` publication is owned by the later admission path.
    pub fn custom_isa_hash_for(
        source: &str,
        arch: &str,
        builder_version: &str,
        kernel_id_variant: &str,
        assembler_identity: &str,
    ) -> String {
        Self::hash_parts(
            source,
            arch,
            "",
            &[],
            "",
            SchedulerProfile::Default,
            "custom-isa",
            builder_version,
            kernel_id_variant,
            assembler_identity,
        )
    }

    fn cache_hash(&self, name: &str, source: &str) -> String {
        Self::hash_parts(
            source,
            &self.arch,
            &self.extra_flags,
            &self.module_flags(name),
            &self.toolchain_id,
            self.scheduler_profile_for(name),
            "hipcc",
            "",
            "",
            "",
        )
    }

    /// Hash a kernel as a **packaged** blob will be validated on a
    /// compiler-free runtime. Identical to `cache_hash` except
    /// `toolchain_id` is empty — the value `KernelCompiler::new` computes
    /// when `hipcc --version` cannot be run (`unwrap_or_default()`).
    ///
    /// Dropping `toolchain_id` for shipped blobs is sound: that field exists
    /// to stop different builds sharing one mutable `.hipfire_kernels` dir from
    /// reusing each other's blobs (the "invalid device image" trap). A baked,
    /// read-only, shipped-as-a-unit `kernels/compiled/{arch}` directory has no
    /// such sharing, and the key still binds source + arch + flags + ABI.
    pub fn packaging_hash(&self, name: &str, source: &str) -> String {
        Self::hash_parts(
            source,
            &self.arch,
            &self.extra_flags,
            &self.module_flags(name),
            "",
            self.scheduler_profile_for(name),
            "hipcc",
            "",
            "",
            "",
        )
    }

    /// Static packaging hash for the `hipfire-kernel-hash` binary: same inputs
    /// as `packaging_hash` but without needing a `KernelCompiler` instance.
    /// Resolves `gfx1151` CU-mode modules from the environment so the key
    /// matches what a runtime constructed with the same env would compute.
    pub fn packaging_hash_for(arch: &str, name: &str, source: &str, extra_flags: &str) -> String {
        Self::cache_hash_for(arch, name, source, extra_flags, "")
    }

    /// Static [`Self::jit_cache_key`]: the hot-cache key a runtime on `arch`
    /// with `extra_flags` and device-compiler identity `toolchain_id` (what
    /// [`Self::local_toolchain_id`] returns, empty without a compiler) names
    /// `{name}.{key}.hsaco` with. Needs no `KernelCompiler`, hipcc or GPU, and
    /// resolves `gfx1151` CU-mode modules and the scheduler-profile override
    /// from the environment like [`Self::packaging_hash_for`].
    pub fn jit_cache_key_for(
        arch: &str,
        name: &str,
        source: &str,
        extra_flags: &str,
        toolchain_id: &str,
    ) -> String {
        Self::cache_hash_for(arch, name, source, extra_flags, toolchain_id)
    }

    fn cache_hash_for(
        arch: &str,
        name: &str,
        source: &str,
        extra_flags: &str,
        toolchain_id: &str,
    ) -> String {
        let gfx1151_cumode_modules = if arch == "gfx1151" {
            hipfire_config::developer_var("HIPFIRE_GFX1151_CUMODE_MODULES")
                .unwrap_or_default()
                .split(|c: char| c == ',' || c == ';' || c.is_whitespace())
                .filter(|m| !m.is_empty())
                .map(str::to_owned)
                .collect::<HashSet<_>>()
        } else {
            HashSet::new()
        };
        let sched_profile_override = hipfire_config::developer_var("HIPFIRE_SCHED_PROFILE")
            .ok()
            .and_then(|value| SchedulerProfile::parse(&value));
        let scheduler_profile = sched_profile_override
            .unwrap_or_else(|| crate::kernels::scheduler_profile_for_module(arch, name));
        let module_flags =
            Self::module_flags_with_profile(arch, name, &gfx1151_cumode_modules, scheduler_profile);
        Self::hash_parts(
            source,
            arch,
            extra_flags,
            &module_flags,
            toolchain_id,
            scheduler_profile,
            "hipcc",
            "",
            "",
            "",
        )
    }

    /// Portable compile recipe. Source-specific flags are added by
    /// `recipe_for_source`; neither path requires hipcc or a GPU.
    pub fn recipe_for(arch: &str, module: &str, extra_flags: &[String]) -> CompileRecipe {
        let selected = if arch == "gfx1151" {
            hipfire_config::developer_var("HIPFIRE_GFX1151_CUMODE_MODULES")
                .unwrap_or_default()
                .split(|c: char| c == ',' || c == ';' || c.is_whitespace())
                .filter(|name| !name.is_empty())
                .map(str::to_owned)
                .collect()
        } else {
            HashSet::new()
        };
        let profile = hipfire_config::developer_var("HIPFIRE_SCHED_PROFILE")
            .ok()
            .and_then(|value| SchedulerProfile::parse(&value))
            .unwrap_or_else(|| crate::kernels::scheduler_profile_for_module(arch, module));
        let mut flags = core_hipcc_flags(arch);
        flags.extend(extra_flags.iter().cloned());
        flags.extend(Self::module_flags_with_profile(
            arch, module, &selected, profile,
        ));
        CompileRecipe {
            arch: arch.to_owned(),
            flags,
            scheduler_profile: Some(profile.as_str().to_owned()),
            cache_abi: KERNEL_CACHE_ABI,
        }
    }

    pub fn recipe_for_source(
        arch: &str,
        module: &str,
        source: &str,
        extra_flags: &str,
    ) -> CompileRecipe {
        let extra = extra_flags
            .split_whitespace()
            .map(str::to_owned)
            .collect::<Vec<_>>();
        let mut recipe = Self::recipe_for(arch, module, &extra);
        recipe.flags.extend(Self::per_kernel_flags(source));
        recipe
    }

    pub fn packaging_flags_for(
        arch: &str,
        module: &str,
        source: &str,
        extra_flags: &str,
    ) -> Vec<String> {
        Self::recipe_for_source(arch, module, source, extra_flags).flags
    }

    fn pack_index(
        &self,
        module: &str,
        source: &str,
        symbols: Vec<String>,
        object: &Path,
    ) -> Result<PackIndex, String> {
        if !valid_identifier(module)
            || symbols.is_empty()
            || !symbols.iter().all(|s| valid_identifier(s))
        {
            return Err(format!("invalid module/symbol for package: {module}"));
        }
        if self.toolchain_id.is_empty() {
            return Err(format!("{module}: missing hipcc toolchain identity"));
        }
        let object_sha256 = sha256_hex(&std::fs::read(object).map_err(|e| e.to_string())?);
        let recipe = Self::recipe_for_source(&self.arch, module, source, &self.extra_flags);
        Ok(PackIndex {
            version: PACK_INDEX_VERSION,
            module: module.to_owned(),
            symbols,
            arch: self.arch.clone(),
            source_sha256: sha256_hex(source.as_bytes()),
            flags: recipe.flags,
            scheduler_profile: recipe.scheduler_profile.unwrap_or_default(),
            cache_abi: KERNEL_CACHE_ABI,
            packaging_key: self.packaging_hash(module, source),
            object_sha256,
            toolchain_id: self.toolchain_id.clone(),
            toolchain_sha256: sha256_hex(self.toolchain_id.as_bytes()),
        })
    }

    fn indexed_object(
        &self,
        dir: &Path,
        module: &str,
        source: &str,
        symbol: &str,
    ) -> Result<Option<PathBuf>, String> {
        #[cfg(windows)]
        let local_toolchain = "";
        #[cfg(not(windows))]
        let local_toolchain = self.toolchain_id.as_str();
        Self::check_indexed_object(
            dir,
            &self.arch,
            module,
            source,
            &[symbol],
            &self.extra_flags,
            &self.packaging_hash(module, source),
            // Windows: installed pack objects come from the Linux release
            // build and are loaded by the HIP runtime, so a differing local
            // hipcc identity must not reject them ("" skips the comparison).
            local_toolchain,
        )
        .map(|found| found.map(|(object, _)| object))
    }

    /// Check one installed indexed object against the recipe this build
    /// computes for `source`. The runtime lookup and whole-pack installer
    /// verification both go through here, so they cannot disagree about what a
    /// valid object is. Returns the object path and its recorded toolchain.
    ///
    /// `local_toolchain_id` is the resolved device compiler's identity; empty
    /// means no compiler, which accepts any recorded toolchain. A present
    /// compiler with a different identity rejects the object so it is rebuilt.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn check_indexed_object(
        dir: &Path,
        arch: &str,
        module: &str,
        source: &str,
        symbols: &[&str],
        extra_flags: &str,
        packaging_key: &str,
        local_toolchain_id: &str,
    ) -> Result<Option<(PathBuf, String)>, String> {
        let index_path = dir.join(format!("{module}.index.json"));
        if !index_path.exists() {
            if dir.join(format!("{module}.hsaco")).exists() {
                return Err(format!(
                    "{}: index missing for installed object",
                    index_path.display()
                ));
            }
            return Ok(None);
        }
        let fail = |reason: &str| format!("{}: {reason}", index_path.display());
        let bytes = std::fs::read(&index_path).map_err(|e| fail(&e.to_string()))?;
        let index: PackIndex = serde_json::from_slice(&bytes).map_err(|e| fail(&e.to_string()))?;
        let recipe = Self::recipe_for_source(arch, module, source, extra_flags);
        // Every check still runs and any failure rejects; the failed fields
        // are only named, so a symbol the packager never indexed is reported
        // by name instead of as a blanket identity mismatch.
        let mut failed: Vec<String> = Vec::new();
        if index.version != PACK_INDEX_VERSION {
            failed.push(format!(
                "index version {} (expected {PACK_INDEX_VERSION})",
                index.version
            ));
        }
        if index.module != module {
            failed.push(format!("module `{}` (requested `{module}`)", index.module));
        }
        if index.arch != arch {
            failed.push(format!("arch `{}` (requested `{arch}`)", index.arch));
        }
        let unindexed: Vec<&str> = symbols
            .iter()
            .copied()
            .filter(|symbol| !index.symbols.iter().any(|entry| entry == symbol))
            .collect();
        if !unindexed.is_empty() {
            failed.push(format!(
                "symbol not in the module index: {}",
                unindexed.join(", ")
            ));
        }
        if index.source_sha256 != sha256_hex(source.as_bytes()) {
            failed.push("source sha256 differs".to_owned());
        }
        if index.flags != recipe.flags {
            failed.push("flags differ".to_owned());
        }
        if index.scheduler_profile != recipe.scheduler_profile.unwrap_or_default() {
            failed.push("scheduler profile differs".to_owned());
        }
        if index.cache_abi != KERNEL_CACHE_ABI {
            failed.push(format!(
                "cache ABI {} (expected {KERNEL_CACHE_ABI})",
                index.cache_abi
            ));
        }
        if index.packaging_key != packaging_key {
            failed.push("packaging key differs".to_owned());
        }
        if index.toolchain_id.is_empty() {
            failed.push("toolchain missing".to_owned());
        } else if index.toolchain_sha256 != sha256_hex(index.toolchain_id.as_bytes()) {
            failed.push("toolchain digest differs".to_owned());
        }
        if !local_toolchain_id.is_empty() && index.toolchain_id != local_toolchain_id {
            failed.push(format!(
                "toolchain mismatch (indexed `{}`, local `{local_toolchain_id}`)",
                index.toolchain_id
            ));
        }
        if !failed.is_empty() {
            return Err(fail(&format!("index mismatch: {}", failed.join("; "))));
        }
        let object = dir.join(format!("{module}.hsaco"));
        if !pair_valid(
            &object,
            &dir.join(format!("{module}.hash")),
            &index.packaging_key,
        ) {
            return Err(fail("object/hash pair missing or stale"));
        }
        let bytes = std::fs::read(&object).map_err(|e| fail(&e.to_string()))?;
        if sha256_hex(&bytes) != index.object_sha256 {
            return Err(fail("object SHA-256 mismatch"));
        }
        Ok(Some((object, index.toolchain_id)))
    }

    /// The symbols the installed index of `module` advertises, read without
    /// admitting the object (pack verification checks them against the
    /// compiled object's exports).
    pub(crate) fn indexed_symbols(dir: &Path, module: &str) -> Result<Vec<String>, String> {
        let path = dir.join(format!("{module}.index.json"));
        let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        serde_json::from_slice::<PackIndex>(&bytes)
            .map(|index| index.symbols)
            .map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Build or retrieve one object, publishing a verified install package.
    pub fn pack_to(
        &mut self,
        module: &str,
        source: &str,
        symbols: &[String],
        dir: &Path,
    ) -> HipResult<PathBuf> {
        if symbols.is_empty() || !self.has_hipcc {
            return Err(self.compiler_unavailable_error(
                module,
                "packaging requires hipcc and at least one symbol",
            ));
        }
        let object = self
            .compile_for_symbol(module, source, &symbols[0])?
            .to_path_buf();
        self.publish_package(module, source, symbols, &object, dir)
            .map_err(|e| hip_bridge::HipError::new(0, &e))
    }

    /// Publish an existing object for `module` as an indexed install package
    /// in `dir` (the same `{module}.hsaco` + `.hash` + `.index.json` triple
    /// `pack_to` writes). The index binds the object's SHA-256 to this
    /// compiler's recipe and toolchain for `source`.
    pub fn publish_package(
        &self,
        module: &str,
        source: &str,
        symbols: &[String],
        object: &Path,
        dir: &Path,
    ) -> Result<PathBuf, String> {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        let index = self.pack_index(module, source, symbols.to_vec(), object)?;
        let sidecar = dir.join(format!("{module}.radiowave.json"));
        let _ = std::fs::remove_file(dir.join(format!("{module}.index.json")));
        // A sidecar left from an older object must never sit beside the new one.
        let _ = std::fs::remove_file(&sidecar);
        publish_pair(dir, module, object, &index.packaging_key, true)
            .and_then(|_| publish_index(dir, &index))?;
        // Ship the Radiowave certification the compile wrote beside the cache
        // object: packs have no `.hip` source, so the runtime cannot certify
        // them itself and VMEM-classified acquires would otherwise never fire.
        // Only a sidecar that certifies these bytes ships (a stale one would be
        // ignored at load), with the host-specific fields the runtime never
        // reads zeroed so packs stay byte-reproducible.
        let certified = object.with_extension("radiowave.json");
        if let Ok(json) = std::fs::read_to_string(&certified) {
            let bytes = std::fs::read(object).map_err(|e| format!("{module}: {e}"))?;
            match CodeObjectCertification::from_json(&bytes, &json) {
                Err(e) => eprintln!("  {module}: cache radiowave sidecar not shipped: {e}"),
                Ok(_) => {
                    let mut manifest: radiowave::CompileManifest = serde_json::from_str(&json)
                        .map_err(|e| format!("{module}: radiowave sidecar: {e}"))?;
                    manifest.generated_unix_seconds = 0;
                    manifest.source = format!("{module}.hip").into();
                    manifest.output = format!("{module}.hsaco").into();
                    // Toolchain prefix is host-specific; keep only the binary name and version line.
                    if let Some(name) = manifest.hipcc.file_name().map(PathBuf::from) {
                        manifest.hipcc = name;
                    }
                    if let Some(first) = manifest.command.first_mut() {
                        if let Some(name) = Path::new(first.as_str()).file_name() {
                            *first = name.to_string_lossy().into_owned();
                        }
                    }
                    manifest.hipcc_version = manifest
                        .hipcc_version
                        .lines()
                        .next()
                        .unwrap_or("")
                        .to_owned();
                    let encoded =
                        serde_json::to_vec_pretty(&manifest).map_err(|e| e.to_string())?;
                    let temp = dir.join(format!(".{module}.{}.radiowave.tmp", unique_token()));
                    std::fs::write(&temp, encoded)
                        .and_then(|_| std::fs::rename(&temp, &sidecar))
                        .map_err(|e| {
                            let _ = std::fs::remove_file(&temp);
                            format!("{module}: radiowave sidecar: {e}")
                        })?;
                }
            }
        }
        Ok(dir.join(format!("{module}.hsaco")))
    }

    /// First line of `hipcc --version`, empty without a compiler: the
    /// toolchain identity folded into [`Self::jit_cache_key`].
    pub fn toolchain_id(&self) -> &str {
        &self.toolchain_id
    }

    /// The identity of the hipcc objects this compiler hands out, for exactness claims
    /// ([`crate::exactness_toolchain`]). `default_flags`: `extra_flags` are the arch default.
    /// With a device compiler every hipcc object is built by it (an installed pack object
    /// is used only when its index records that same compiler, so a mismatching pack is
    /// rebuilt); without one the installed pack loads verbatim and its recorded toolchain
    /// is the identity. Windows loads the Linux-built pack even beside a local compiler, so
    /// there the pack wins. A load that names neither is unresolved.
    ///
    /// A local compiler's identity carries the digest of its compile inputs (the compiler build
    /// and every flag and file the driver and preprocessor resolve, read once per compiler by
    /// [`Self::exactness_compile_inputs`]). Both paths carry the recipe overrides that change
    /// the object under the same version line: `HIPFIRE_SCHED_PROFILE` and
    /// `HIPFIRE_GFX1151_CUMODE_MODULES`, both keyed in the JIT cache and neither in the version.
    pub fn exactness_toolchain(
        &self,
        default_flags: bool,
    ) -> crate::exactness_toolchain::ExactnessToolchain {
        use crate::exactness_toolchain::ExactnessToolchain;
        let pack = || {
            self.cold_dir
                .as_deref()
                .and_then(pack_toolchain_id)
                .map(|id| ExactnessToolchain::installed_pack(id, default_flags))
        };
        let local = || {
            (self.has_hipcc && !self.toolchain_id.is_empty()).then(|| {
                ExactnessToolchain::local_compiler(self.toolchain_id.clone(), default_flags)
                    .with_compile_inputs(self.exactness_compile_inputs().clone())
            })
        };
        let found = if cfg!(windows) {
            pack().or_else(local)
        } else {
            local().or_else(pack)
        };
        let mut identity = found.unwrap_or_else(ExactnessToolchain::unresolved);
        if let Some(profile) = self.sched_profile_override {
            identity = identity.with_recipe_override(format!(
                "HIPFIRE_SCHED_PROFILE selects scheduler profile `{}` for every kernel",
                profile.as_str()
            ));
        }
        if !self.gfx1151_cumode_modules.is_empty() {
            let mut modules: Vec<&str> = self
                .gfx1151_cumode_modules
                .iter()
                .map(String::as_str)
                .collect();
            modules.sort_unstable();
            identity = identity.with_recipe_override(format!(
                "HIPFIRE_GFX1151_CUMODE_MODULES compiles {} in CU mode",
                modules.join(",")
            ));
        }
        identity
    }

    /// The digest of everything the local hipcc resolves for a compile besides the source
    /// ([`crate::compile_inputs`]), or why it could not be read. Probed once per compiler: two
    /// short driver runs (`-###` and `-E -H`) on a fixed header-only source, with the runtime's
    /// own argv.
    pub fn exactness_compile_inputs(&self) -> &Result<String, String> {
        self.exactness_inputs
            .get_or_init(|| self.probe_compile_inputs())
    }

    fn probe_compile_inputs(&self) -> Result<String, String> {
        use crate::compile_inputs::{digest, ProbeOutput, PROBE_SOURCE, PROBE_STEM};
        if !self.has_hipcc {
            return Err("no device compiler resolves".to_owned());
        }
        let scratch = self
            .cache_dir
            .join(format!(".exactness-probe-{}", unique_token()));
        std::fs::create_dir_all(&scratch)
            .map_err(|e| format!("cannot create {}: {e}", scratch.display()))?;
        let result = (|| {
            let src = scratch.join(format!("{PROBE_STEM}.hip"));
            let obj = scratch.join(format!("{PROBE_STEM}.hsaco"));
            std::fs::write(&src, PROBE_SOURCE)
                .map_err(|e| format!("cannot write {}: {e}", src.display()))?;
            let passthrough = Self::hipcc_passthrough(
                self.device_root.as_deref(),
                PROBE_STEM,
                PROBE_SOURCE,
                &self.extra_flags,
                &[],
            );
            let args = Self::direct_hipcc_args(&self.arch, &src, &obj, passthrough);
            let run = |leading: &[&str], tail: &[String]| -> Result<std::process::Output, String> {
                let mut cmd = Command::new(&self.hipcc_bin);
                cmd.args(leading).args(tail).current_dir(&scratch);
                if let Some(root) = &self.rocm_env_root {
                    cmd.env("ROCM_PATH", root);
                }
                let output = cmd
                    .output()
                    .map_err(|e| format!("cannot run {}: {e}", self.hipcc_bin.display()))?;
                if output.status.success() {
                    Ok(output)
                } else {
                    Err(format!(
                        "{} {} failed: {}",
                        self.hipcc_bin.display(),
                        leading.join(" "),
                        String::from_utf8_lossy(&output.stderr)
                            .lines()
                            .last()
                            .unwrap_or("")
                    ))
                }
            };
            let version = run(&["--version"], &[])?;
            let driver = run(&["-###"], &args)?;
            let headers = run(&["-E", "-H"], &args)?;
            digest(
                &ProbeOutput {
                    version: &String::from_utf8_lossy(&version.stdout),
                    driver_dump: &String::from_utf8_lossy(&driver.stderr),
                    header_listing: &String::from_utf8_lossy(&headers.stderr),
                },
                &scratch,
                &self.arch,
                &mut |path| std::fs::read(path),
            )
        })();
        let _ = std::fs::remove_dir_all(&scratch);
        result
    }

    /// The `.text` digest ([`crate::exactness_toolchain::text_section_sha256`]) of the object
    /// this compiler hands out for the registry module `module` of its arch: the installed
    /// pack's verified object, the hot cache entry or a fresh compile, exactly what a later load
    /// of the module reads (the registry's source is the source the launchers compile).
    pub fn exactness_module_text_digest(&mut self, module: &str) -> Result<String, String> {
        let entries = crate::kernel_registry::corpus_entries(&self.arch, &self.extra_flags)
            .map_err(|error| format!("no kernel registry for {}: {error:?}", self.arch))?;
        let entry = entries
            .iter()
            .find(|entry| entry.module == module)
            .ok_or_else(|| format!("`{module}` is not a registry module of {}", self.arch))?;
        let symbol = entry
            .symbols
            .first()
            .ok_or_else(|| format!("`{module}` exports no symbol"))?;
        let path = self
            .compile_for_symbol(entry.module, entry.source(), symbol)
            .map_err(|e| e.to_string())?
            .to_path_buf();
        let image =
            std::fs::read(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        crate::exactness_toolchain::text_section_sha256(&image, &self.arch)
    }

    /// The installed kernel pack (`kernels/compiled/<arch>`) this compiler
    /// loads packaged objects from; `None` when no pack was found. Read-only:
    /// the loaded objects are validated copies of this directory's files.
    pub fn installed_pack_dir(&self) -> Option<&Path> {
        self.cold_dir.as_deref()
    }

    /// The arch-keyed hot cache directory (`<cache root>/<arch>`) JIT-compiled
    /// and seeded objects live in.
    pub fn hot_cache_dir(&self) -> &Path {
        &self.cache_dir
    }

    /// The target the compiler builds for (`gfx1201`, …).
    pub fn arch(&self) -> &str {
        &self.arch
    }

    /// The hot JIT cache key `compile_for_symbol` names `{module}.{key}.hsaco`
    /// with: source, arch, extra/module flags, toolchain, profile and ABI.
    pub fn jit_cache_key(&self, module: &str, source: &str) -> String {
        self.cache_hash(module, source)
    }

    /// The complete hipcc invocation (compiler path first) the JIT runs for
    /// `module`, with `src_path`/`obj_path` in place of its cache paths.
    pub fn jit_argv(
        &self,
        module: &str,
        source: &str,
        src_path: &Path,
        obj_path: &Path,
    ) -> Vec<String> {
        let passthrough = Self::hipcc_passthrough(
            self.device_root.as_deref(),
            module,
            source,
            &self.extra_flags,
            &self.module_flags(module),
        );
        std::iter::once(self.hipcc_bin.display().to_string())
            .chain(Self::direct_hipcc_args(
                &self.arch,
                src_path,
                obj_path,
                passthrough,
            ))
            .collect()
    }

    /// `ROCM_PATH` handed to the compiler child, when the runtime sets one.
    pub fn rocm_env_root(&self) -> Option<&Path> {
        self.rocm_env_root.as_deref()
    }

    /// ROCm root every compile names with `--rocm-path`/`--hip-path`/`-I`;
    /// hipcc builds with this root's clang and headers.
    pub fn device_root(&self) -> Option<&Path> {
        self.device_root.as_deref()
    }

    /// Compile `source` exactly as the JIT does, but write the source to
    /// `src_path` and the object to `obj_path` instead of the unique cache
    /// temporaries. hipcc names the `__hip_cuid_*` marker after the input
    /// path and argv, so a fixed pair makes the bytes repeatable on one host.
    pub fn compile_to_paths(
        &self,
        module: &str,
        source: &str,
        src_path: &Path,
        obj_path: &Path,
    ) -> HipResult<()> {
        if !self.has_hipcc {
            return Err(self.compiler_unavailable_error(module, "an offline compile was requested"));
        }
        Self::hipcc_compile_to(
            &self.hipcc_bin,
            self.rocm_env_root.as_deref(),
            self.device_root.as_deref(),
            &self.arch,
            src_path,
            obj_path,
            module,
            source,
            &self.extra_flags,
            &self.module_flags(module),
        )
    }

    fn compiler_unavailable_error(&self, name: &str, action: &str) -> hip_bridge::HipError {
        let tried = vec![self.hipcc_bin.display().to_string()];
        let guidance =
            hipfire_config::rocm::resolution_failure("the ROCm HIP compiler (hipcc)", &tried);
        hip_bridge::HipError::new(
            0,
            &format!("{name}: {action}, but hipcc is unavailable.\n{guidance}"),
        )
    }

    fn unverified_object_error(
        &self,
        name: &str,
        expected_key: &str,
        found: &Path,
    ) -> hip_bridge::HipError {
        self.compiler_unavailable_error(
            name,
            &format!(
                "unverified kernel image for arch {}: expected key {expected_key} for {} \
                 (missing or mismatched .hash, or empty/non-file object); \
                 reinstall kernels with matching .hash sidecars or install hipcc to recompile",
                self.arch,
                found.display()
            ),
        )
    }

    /// Attach a hash-bound Radiowave inspection to an already validated
    /// Hipfire kernel-cache artifact. Retained PM4 consumes this adjacent
    /// manifest for cache-scope and argument-effect proofs; without it the
    /// replay path correctly fails closed to broad acquires and unknown
    /// resource effects even when the code object itself is already safe.
    ///
    /// Certification never recompiles or replaces the HSACO. It is best-effort
    /// because packaged installs may intentionally have no ROCm inspection
    /// tools; those installs retain the conservative replay policy.
    fn ensure_radiowave_certification(&self, name: &str, artifact: &Path) {
        if !self.has_hipcc {
            return;
        }
        let manifest = artifact.with_extension("radiowave.json");
        let is_valid = || {
            std::fs::read(artifact)
                .ok()
                .zip(std::fs::read_to_string(&manifest).ok())
                .is_some_and(|(code, encoded)| {
                    CodeObjectCertification::from_json(&code, &encoded).is_ok_and(|certification| {
                        certification.manifest().scheduler_profile
                            == self.scheduler_profile_for(name)
                    })
                })
        };
        if is_valid() {
            return;
        }

        let source = artifact.with_extension("hip");
        if !source.is_file() {
            return;
        }
        let lock = stem_publish_lock(&manifest);
        let _certifying = lock.lock().unwrap_or_else(|e| e.into_inner());
        if is_valid() {
            return;
        }
        if let Err(error) = self.certify_radiowave(name, &source, artifact, &manifest) {
            eprintln!(
                "  WARNING: {name}: Radiowave could not certify existing cache artifact: {error}"
            );
        }
    }

    /// Radiowave-certify `artifact`, compiled from `source` by this compiler,
    /// into `manifest`: the inspection the runtime attaches to its own cache
    /// entries, for offline packagers that ship the manifest beside the object.
    pub fn certify_radiowave(
        &self,
        name: &str,
        source: &Path,
        artifact: &Path,
        manifest: &Path,
    ) -> Result<(), String> {
        let request = ExistingCodeObjectRequest::new(source, artifact, &self.arch)
            .hipcc(&self.hipcc_bin)
            .command(vec![
                self.hipcc_bin.display().to_string(),
                "hipfire-kernel-cache".to_owned(),
                name.to_owned(),
            ])
            .manifest(manifest)
            .scheduler_profile(self.scheduler_profile_for(name));
        radiowave::Compiler
            .certify_existing(&request)
            .map(|_| ())
            .map_err(|error| error.to_string())
    }

    /// Compile a HIP kernel source string. Returns path to .hsaco file.
    /// Tries pre-compiled blob first (with hash validation), falls back to hipcc.
    pub fn compile(&mut self, name: &str, source: &str) -> HipResult<&Path> {
        self.compile_for_symbol(name, source, name)
    }

    /// Check the exact exported symbol before a packaged object reaches HIP.
    pub fn compile_for_symbol(
        &mut self,
        name: &str,
        source: &str,
        symbol: &str,
    ) -> HipResult<&Path> {
        if !valid_identifier(name) || !valid_identifier(symbol) {
            return Err(hip_bridge::HipError::new(
                0,
                "invalid kernel module or symbol",
            ));
        }
        if let Some(dir) = &self.cold_dir {
            match self.indexed_object(dir, name, source, symbol) {
                Ok(Some(object)) => {
                    eprintln!("  {name}: indexed package verified: {}", object.display());
                    self.compiled.insert(name.to_owned(), object);
                    return Ok(&self.compiled[name]);
                }
                Ok(None) => {}
                Err(error) if !self.has_hipcc => {
                    return Err(hip_bridge::HipError::new(0, &format!(
                        "{name} {}: packaged object rejected ({error}); reinstall kernels or install hipcc",
                        self.arch
                    )));
                }
                Err(error) => {
                    eprintln!("  {name}: packaged object rejected ({error}); falling back to JIT")
                }
            }
        }

        // Hash source + arch + flags + toolchain + ABI for cache validation (used by
        // both pre-compiled and runtime paths). Flags and toolchain matter: identical
        // source compiled with different hipcc flags / ROCm versions yields a different
        // .hsaco, and reusing the wrong one surfaces as "device kernel image is invalid".
        let module_flags = self.module_flags(name);
        let src_hash = self.cache_hash(name, source);

        // Only a nonempty object with a matching sidecar can be selected.
        // Keep the rejected path for a useful compiler-free error, but try
        // content-keyed hot and validated legacy entries before failing.
        let mut unverified_object = None;
        let mut stale_precompiled = false;
        if let Some(dir) = &self.precompiled_dir {
            let precompiled = dir.join(format!("{name}.hsaco"));
            if precompiled.exists() {
                if nonempty_blob(&precompiled) {
                    // A content-keyed hot entry may still hit below.
                    stale_precompiled = true;
                }
                unverified_object = Some(precompiled);
            }
        }

        // Hot entries are content-keyed (`{name}.{hash}.hsaco`): the filename
        // IS the key, so a nonempty hit is by construction correct — no
        // sidecar check, and no collision between builds sharing this root.
        let stem = hot_stem(name, &src_hash);
        let obj_path = self.cache_dir.join(hot_object_name(name, &src_hash));

        if nonempty_blob(&obj_path) {
            self.ensure_radiowave_certification(name, &obj_path);
            self.compiled.insert(name.to_string(), obj_path);
            return Ok(&self.compiled[name]);
        }

        // Legacy `{name}.hsaco` + hash fallback: entries written before
        // content-keying, plus cold-seeded pairs. On a validated hit, promote
        // once into the content-keyed name so later lookups take the direct
        // path; if promotion fails the legacy path itself is still a valid hit.
        let legacy_obj = self.cache_dir.join(format!("{name}.hsaco"));
        let legacy_hash = self.cache_dir.join(format!("{name}.hash"));
        if pair_valid(&legacy_obj, &legacy_hash, &src_hash) {
            let hit_path =
                if publish_pair(&self.cache_dir, &stem, &legacy_obj, &src_hash, true).is_ok() {
                    obj_path
                } else {
                    legacy_obj
                };
            self.ensure_radiowave_certification(name, &hit_path);
            self.compiled.insert(name.to_string(), hit_path);
            return Ok(&self.compiled[name]);
        }

        if !self.has_hipcc {
            if unverified_object.is_none() && legacy_obj.exists() {
                unverified_object = Some(legacy_obj);
            }
            return Err(match unverified_object {
                Some(found) => self.unverified_object_error(name, &src_hash, &found),
                None => {
                    self.compiler_unavailable_error(name, "no usable cached kernel image exists")
                }
            });
        }

        if stale_precompiled {
            eprintln!("  {name}: pre-compiled blob hash is stale and no cached build matches; recompiling");
        }
        Self::hipcc_compile_publish(
            &self.hipcc_bin,
            self.rocm_env_root.as_deref(),
            self.device_root.as_deref(),
            &self.arch,
            &self.cache_dir,
            name,
            source,
            &src_hash,
            &self.extra_flags,
            &module_flags,
            true,
        )?;
        self.ensure_radiowave_certification(name, &obj_path);

        self.compiled.insert(name.to_string(), obj_path);
        Ok(&self.compiled[name])
    }

    /// Force a fresh hipcc recompile after the driver rejects a loaded image.
    ///
    /// Does **not** pre-delete hot artifacts (safe when hot==cold or the
    /// dirs are aliased). Bypasses all lookup and invokes transactional hipcc
    /// publication directly into the hot cache; the installed pack is never
    /// touched. A failed hipcc leaves prior durable pairs intact.
    pub(crate) fn recompile(&mut self, name: &str, source: &str) -> HipResult<PathBuf> {
        if !self.has_hipcc {
            return Err(self.compiler_unavailable_error(
                name,
                "the cached kernel image is invalid and must be recompiled",
            ));
        }

        self.compiled.remove(name);

        let module_flags = self.module_flags(name);
        let src_hash = self.cache_hash(name, source);
        let obj_path = self.cache_dir.join(hot_object_name(name, &src_hash));

        Self::hipcc_compile_publish(
            &self.hipcc_bin,
            self.rocm_env_root.as_deref(),
            self.device_root.as_deref(),
            &self.arch,
            &self.cache_dir,
            name,
            source,
            &src_hash,
            &self.extra_flags,
            &module_flags,
            false,
        )?;
        self.ensure_radiowave_certification(name, &obj_path);

        self.compiled.insert(name.to_string(), obj_path.clone());
        Ok(obj_path)
    }

    /// Extract per-kernel hipcc flags from magic comments in the source.
    /// The marker must be the dominant content of a comment line — i.e. a
    /// line whose non-whitespace starts with `//` followed (possibly after
    /// more whitespace) by `HIPFIRE_COMPILER_FLAGS:`. Flags after the colon
    /// are split on whitespace and appended to the hipcc invocation.
    /// Lines that merely *mention* the tag in prose (e.g. in a docstring
    /// explaining how to use it) are ignored, so we don't accidentally turn
    /// documentation into command-line arguments.
    fn per_kernel_flags(source: &str) -> Vec<String> {
        const TAG: &str = "HIPFIRE_COMPILER_FLAGS:";
        let mut out = Vec::new();
        for line in source.lines() {
            let trimmed = line.trim_start();
            let after_slashes = match trimmed.strip_prefix("//") {
                Some(rest) => rest.trim_start(),
                None => continue,
            };
            if let Some(rest) = after_slashes.strip_prefix(TAG) {
                for tok in rest.split_whitespace() {
                    out.push(tok.to_string());
                }
            }
        }
        out
    }

    /// On Windows, convert a path containing spaces to its 8.3 short-path
    /// form (e.g. `C:\Program Files\AMD\ROCm\6.4\include` to
    /// `C:\PROGRA~1\AMD\ROCm\6.4\include`) so it can be embedded as a single
    /// argv element to hipcc.bat without being split by the inner clang.exe
    /// re-tokenisation. Falls back to the original path on any error or on
    /// non-Windows hosts. Reported as #82.
    #[cfg(target_os = "windows")]
    fn win_short_path_if_needed(p: &str) -> String {
        if !p.contains(' ') {
            return p.to_string();
        }
        // Use cmd.exe's `for %A in (LONG) do echo %~sA` to ask the OS for the
        // 8.3 alias. Subprocess approach avoids pulling in a winapi crate dep
        // for this single call site.
        let out = Command::new("cmd")
            .raw_arg("/c")
            .raw_arg(&format!("for %A in (\"{}\") do @echo %~sA", p))
            .output();
        match out {
            Ok(o) if o.status.success() => {
                let s = String::from_utf8_lossy(&o.stdout).trim().to_string();
                if !s.is_empty() && !s.contains(' ') {
                    s
                } else {
                    p.to_string()
                }
            }
            _ => p.to_string(),
        }
    }

    /// No-op on non-Windows: POSIX argv handling preserves embedded spaces
    /// and ROCm's standard `/opt/rocm/include` has no spaces anyway.
    #[cfg(not(target_os = "windows"))]
    fn win_short_path_if_needed(p: &str) -> String {
        p.to_string()
    }

    /// Root-scoped flags passed through hipcc to the device compiler.
    ///
    /// `hipcc.bat` re-tokenises its arguments on Windows, so both flags must
    /// use the same space-free path policy as the explicit include directory.
    /// Keep the resolver injectable so the Windows-shaped argv contract can be
    /// tested on hosts without a Windows SDK.
    fn rocm_root_flags_with(
        root: &Path,
        resolve_for_hipcc: impl FnOnce(&str) -> String,
    ) -> Vec<String> {
        let root = root.to_string_lossy();
        let resolved = resolve_for_hipcc(&root);
        vec![
            format!("--rocm-path={resolved}"),
            format!("--hip-path={resolved}"),
        ]
    }

    fn rocm_root_flags(root: &Path) -> Vec<String> {
        Self::rocm_root_flags_with(root, Self::win_short_path_if_needed)
    }

    /// Core hipcc argv: `core_hipcc_flags`, then passthrough, then -o out src.
    ///
    /// A source in a directory also gets `-fmacro-prefix-map=<dir>/=`. Device
    /// `assert` expands `__FILE__` into the object's rodata, and the source
    /// lives in a per-host cache (a per-build `mktemp` tree in the pack
    /// script), so without the map the same module's bytes depend on where it
    /// compiled. With it the object names only `{stem}.hip`, a function of the
    /// module key. It is argv, not recipe: no cache key or pack index changes,
    /// and the only objects that change are those that expand `__FILE__`. An
    /// `=` in the directory cannot be spelled in a prefix map, so such a
    /// directory keeps the unmapped (path-dependent) bytes.
    fn direct_hipcc_args(
        arch: &str,
        src_path: &Path,
        obj_path: &Path,
        passthrough: Vec<String>,
    ) -> Vec<String> {
        let mut args = core_hipcc_flags(arch);
        args.extend(passthrough);
        let src = src_path.to_str().unwrap();
        let dir = &src[..src.len() - src_path.file_name().map_or(src.len(), |n| n.len())];
        if !dir.is_empty() && !dir.contains('=') {
            args.push(format!("-fmacro-prefix-map={dir}="));
        }
        args.push("-o".into());
        args.push(obj_path.to_str().unwrap().into());
        args.push(src.into());
        args
    }

    /// Build hipcc passthrough flags (include paths, extras, module, per-kernel).
    fn hipcc_passthrough(
        device_root: Option<&Path>,
        name: &str,
        source: &str,
        extra_flags: &str,
        module_flags: &[String],
    ) -> Vec<String> {
        let per_kernel = Self::per_kernel_flags(source);
        let mut passthrough: Vec<String> = Vec::new();
        // Some hipcc installs (notably V620's CachyOS build of ROCm 7.2) do not
        // auto-inject the HIP include path, so `#include <hip/hip_runtime.h>`
        // fails with "file not found". Add well-known candidates as -I flags;
        // existence-checked so wrong paths on other distros don't leak in.
        //
        // The include path comes from the same root as the compile flags
        // (`device_root`, see `hipfire_config::rocm::compile_root`). Do not
        // separately prepend ambient HIP_PATH or /opt/rocm: either could
        // belong to another side-by-side ROCm version.
        //
        // Tell the device compiler where ROCm is rather than relying on its
        // self-relative probe. That probe needs marker files (`bin/.hipVersion`
        // and friends) which some installs omit; without them clang reports
        // "cannot find ROCm device library" and, once headers are supplied by
        // -I alone, still resolves device math like `rsqrtf` against the host
        // `/usr/include/math.h` instead of the HIP runtime wrapper. Only a
        // complete root is passed, so a shim directory can never be handed to
        // clang as authoritative; on a conventional install this resolves to
        // the same path clang would have found by itself. hipcc builds with
        // the clang under the root named here, so it is the compiler's own
        // root whenever that is complete: the cache key's version line then
        // names the compiler that built the object.
        if let Some(root) = device_root {
            passthrough.extend(Self::rocm_root_flags(root));
        }
        if let Some(candidate) =
            device_root.map(|root| root.join("include").to_string_lossy().into_owned())
        {
            if Path::new(&candidate).join("hip/hip_runtime.h").exists() {
                // Windows hipcc (hipcc.bat) re-tokenises its argv on the inner
                // clang.exe command line WITHOUT preserving quoting around
                // embedded spaces, so an include path inside `Program Files`
                // gets split at the space and clang sees the half before the
                // split. Convert to the 8.3 short-path form (e.g.
                // C:\PROGRA~1\AMD\ROCm\6.4\include) which contains no spaces.
                // Reported in #82.
                let resolved = Self::win_short_path_if_needed(&candidate);
                passthrough.push(format!("-I{resolved}"));
                // `-I` alone does not order this directory: hipcc also lists the ROCm root's
                // include directory as an implicit system directory, and clang keeps that
                // later system position and drops the duplicate `-I`, which puts it behind
                // `/usr/include`. A distro `libamdhip64-dev` (`/usr/include/hip`) then wins
                // `#include <hip/hip_runtime.h>` and the kernels build against another HIP
                // version's headers under the same `hipcc --version`. `-isystem` is the first
                // system directory, ahead of every default one, so the selected root's headers
                // are the ones that resolve; on a host without shadowing headers the objects
                // are byte-identical to the `-I`-only argv.
                passthrough.push(format!("-isystem{resolved}"));
            }
        }
        for flag in extra_flags.split_whitespace() {
            passthrough.push(flag.to_string());
        }
        for flag in module_flags {
            passthrough.push(flag.clone());
        }
        for flag in &per_kernel {
            passthrough.push(flag.clone());
        }
        if !module_flags.is_empty() || !per_kernel.is_empty() {
            let flags = module_flags
                .iter()
                .chain(per_kernel.iter())
                .cloned()
                .collect::<Vec<_>>();
            eprintln!("  {name}: per-kernel flags: {}", flags.join(" "));
        }
        passthrough
    }

    /// Low-level hipcc invocation writing the object to `obj_path` (may be a temp).
    /// Does not mutate hash sidecars. Shared by the transactional publisher.
    fn hipcc_compile_to(
        hipcc_bin: &Path,
        rocm_env_root: Option<&Path>,
        device_root: Option<&Path>,
        arch: &str,
        src_path: &Path,
        obj_path: &Path,
        name: &str,
        source: &str,
        extra_flags: &str,
        module_flags: &[String],
    ) -> HipResult<()> {
        std::fs::write(src_path, source).map_err(|e| {
            hip_bridge::HipError::new(0, &format!("failed to write kernel source: {e}"))
        })?;

        let passthrough =
            Self::hipcc_passthrough(device_root, name, source, extra_flags, module_flags);
        let args = Self::direct_hipcc_args(arch, src_path, obj_path, passthrough);

        let mut cmd = Command::new(hipcc_bin);
        cmd.args(&args);
        if let Some(root) = rocm_env_root {
            cmd.env("ROCM_PATH", root);
        }
        let output = cmd.output().map_err(|e| {
            let tried = vec![hipcc_bin.display().to_string()];
            let guidance =
                hipfire_config::rocm::resolution_failure("the ROCm HIP compiler (hipcc)", &tried);
            hip_bridge::HipError::new(
                0,
                &format!("failed to run {}: {e}\n{guidance}", hipcc_bin.display()),
            )
        })?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            // A missing hip_runtime.h is a missing PACKAGE, not a missing flag.
            // clang reports it as a bare "file not found" that names neither the
            // ROCm root it searched nor the component that would supply it, so
            // spell both out rather than leaving the user to guess.
            let hint = if stderr.contains("hip/hip_runtime.h") {
                let root = device_root
                    .map(Path::to_path_buf)
                    .or_else(hipfire_config::rocm::root);
                let guidance = hipfire_config::rocm::install_guidance()
                    .into_iter()
                    .map(|line| format!("\n  {line}"))
                    .collect::<String>();
                format!(
                    "\n\nThe HIP headers are not installed under the ROCm root ({}).\n\
                     A working hipcc does not imply them — they ship in a separate\n\
                     package.{guidance}\n\
                     Run `hipfire diag` for the per-root component inventory.",
                    root.map(|r| r.display().to_string())
                        .unwrap_or_else(|| "none resolved".into()),
                )
            } else {
                String::new()
            };
            return Err(hip_bridge::HipError::new(
                0,
                &format!("hipcc compilation failed for {name}:\n{stderr}{hint}"),
            ));
        }
        Ok(())
    }

    /// Compile via hipcc into a unique same-dir temp object, then transactionally
    /// publish the final hot blob+hash. Never writes final hashes directly.
    /// On any failure, temps are cleaned and prior hot pairs remain intact.
    /// Hash publication errors are **not** ignored.
    ///
    /// One stem compiles and publishes under a process-wide lock: an
    /// expert-parallel mesh runs one `Gpu` per rank in one process and every
    /// rank JITs the same kernels on first use. Unserialized, one rank's forced
    /// republish removed the hash sidecar while another rank's post-publish
    /// check read it, and rewrote the `.hip` source another rank's hipcc was
    /// reading. With `reuse_published`, a pair another thread published while
    /// this one waited is taken as is; `recompile` passes `false`.
    fn hipcc_compile_publish(
        hipcc_bin: &Path,
        rocm_env_root: Option<&Path>,
        device_root: Option<&Path>,
        arch: &str,
        cache_dir: &Path,
        name: &str,
        source: &str,
        src_hash: &str,
        extra_flags: &str,
        module_flags: &[String],
        reuse_published: bool,
    ) -> HipResult<()> {
        // Content-keyed outputs: the source file, final blob, and temps all
        // carry the hash, so concurrent builds compiling different sources
        // under one module name never share a path. `name` stays the human
        // label in messages. The hash sidecar is still published (same stem)
        // for tooling that validates pairs; lookup needs only the blob.
        let stem = hot_stem(name, src_hash);
        let src_path = cache_dir.join(format!("{stem}.hip"));
        let final_hsaco = cache_dir.join(format!("{stem}.hsaco"));
        let final_hash = cache_dir.join(format!("{stem}.hash"));
        let stem_lock = stem_publish_lock(&cache_dir.join(&stem));
        let _publishing = stem_lock.lock().unwrap_or_else(|e| e.into_inner());
        if reuse_published && pair_valid(&final_hsaco, &final_hash, src_hash) {
            return Ok(());
        }
        let token = unique_token();
        let tmp_obj = cache_dir.join(format!(".{stem}.{token}.hsaco.tmp"));
        let cleanup_tmp = || {
            let _ = std::fs::remove_file(&tmp_obj);
        };

        let compile_result = Self::hipcc_compile_to(
            hipcc_bin,
            rocm_env_root,
            device_root,
            arch,
            &src_path,
            &tmp_obj,
            name,
            source,
            extra_flags,
            module_flags,
        );

        if let Err(e) = compile_result {
            cleanup_tmp();
            return Err(e);
        }

        // The one place hipcc really ran (a cache miss): cache hits, packaged
        // objects and embedded native images never reach here. Bracketed by
        // the loader's route begin/ready lines, a line after ready is a
        // request-time compile.
        eprintln!("  {name}: hipcc compiled ({arch}, key {src_hash})");

        if !nonempty_blob(&tmp_obj) {
            cleanup_tmp();
            return Err(hip_bridge::HipError::new(
                0,
                &format!("hipcc produced empty object for {name}"),
            ));
        }

        // Publish blob then hash via the shared transactional helper.
        // On failure, leave prior durable pair intact (temps cleaned inside).
        if let Err(e) = publish_pair(cache_dir, &stem, &tmp_obj, src_hash, true) {
            cleanup_tmp();
            // If publish moved the temp already, final may exist without hash —
            // that is the safe invalid state (blob without certifying hash).
            let _ = std::fs::remove_file(&tmp_obj);
            return Err(hip_bridge::HipError::new(
                0,
                &format!("failed to publish compiled kernel {name}: {e}"),
            ));
        }

        // publish_pair copies then leaves the source temp behind when src != dest.
        cleanup_tmp();

        // Defensive: final pair must be valid after publication.
        if !pair_valid(&final_hsaco, &final_hash, src_hash) {
            return Err(hip_bridge::HipError::new(
                0,
                &format!("post-publish pair invalid for {name}"),
            ));
        }

        Ok(())
    }

    /// Compile multiple kernels in parallel. Returns paths to .hsaco files.
    /// Kernels already compiled or cached are skipped.
    pub fn compile_batch(&mut self, kernels: &[(&str, &str)]) -> HipResult<()> {
        let with_symbols = kernels
            .iter()
            .map(|&(name, source)| (name, source, name))
            .collect::<Vec<_>>();
        self.compile_batch_for_symbols(&with_symbols)
    }

    /// Compile synchronously with the same bounded executor used during load.
    pub fn compile_batch_for_symbols(&mut self, kernels: &[(&str, &str, &str)]) -> HipResult<()> {
        let jobs = host_compile_job_budget().map_err(|e| hip_bridge::HipError::new(0, &e))?;
        let batch = self.prepare_batch(kernels, jobs)?;
        self.finish_batch(batch)
    }

    /// Freeze a registry plan and start only its missing CPU compilation work.
    pub fn begin_batch(
        &mut self,
        kernels: Vec<crate::kernel_registry::KernelEntry>,
        jobs: usize,
    ) -> HipResult<KernelBatch> {
        for entry in &kernels {
            let recipe = Self::recipe_for_source(
                &self.arch,
                entry.module,
                entry.source(),
                &self.extra_flags,
            );
            if entry.arch != self.arch
                || entry.flags != recipe.flags
                || entry.scheduler_profile != recipe.scheduler_profile
                || entry.symbols.is_empty()
            {
                return Err(hip_bridge::HipError::new(
                    0,
                    &format!("{}: batch recipe mismatch", entry.module),
                ));
            }
        }
        let requests = kernels
            .iter()
            .flat_map(|entry| {
                entry
                    .symbols
                    .iter()
                    .map(move |symbol| (entry.module, entry.source(), *symbol))
            })
            .collect::<Vec<_>>();
        self.prepare_batch(&requests, jobs)
    }

    fn prepare_batch(
        &mut self,
        kernels: &[(&str, &str, &str)],
        jobs: usize,
    ) -> HipResult<KernelBatch> {
        if jobs == 0 {
            return Err(hip_bridge::HipError::new(
                0,
                "JIT batch jobs must be positive",
            ));
        }
        // Refuse conflicting module identities before any lookup/publication.
        let mut identities = HashMap::new();
        for &(name, source, symbol) in kernels {
            if !valid_identifier(name) || !valid_identifier(symbol) {
                return Err(hip_bridge::HipError::new(
                    0,
                    "invalid kernel module or symbol",
                ));
            }
            let hash = self.cache_hash(name, source);
            if identities
                .insert(name, hash.clone())
                .is_some_and(|prior| prior != hash)
            {
                return Err(hip_bridge::HipError::new(
                    0,
                    &format!("{name}: conflicting batch recipes"),
                ));
            }
        }
        let mut to_compile: Vec<PreparedJob> = Vec::new();

        for &(name, source, symbol) in kernels {
            if !valid_identifier(name) || !valid_identifier(symbol) {
                return Err(hip_bridge::HipError::new(
                    0,
                    "invalid kernel module or symbol",
                ));
            }
            if let Some(dir) = &self.cold_dir {
                match self.indexed_object(dir, name, source, symbol) {
                    Ok(Some(object)) => {
                        eprintln!("  {name}: indexed package verified: {}", object.display());
                        self.compiled.insert(name.to_owned(), object);
                        continue;
                    }
                    Ok(None) => {}
                    Err(error) if !self.has_hipcc => {
                        return Err(hip_bridge::HipError::new(0, &format!(
                            "{name} {}: packaged object rejected ({error}); reinstall kernels or install hipcc",
                            self.arch
                        )));
                    }
                    Err(error) => eprintln!(
                        "  {name}: packaged object rejected ({error}); falling back to JIT"
                    ),
                }
            }

            let module_flags = self.module_flags(name);
            let src_hash = self.cache_hash(name, source);
            let mut unverified_object = None;

            // Check precompiled with valid pair (nonempty blob + matching hash).
            if let Some(dir) = &self.precompiled_dir {
                let precompiled = dir.join(format!("{name}.hsaco"));
                if precompiled.exists() {
                    unverified_object = Some(precompiled);
                }
            }

            // Hot lookup mirrors compile(): content-keyed hit first (correct
            // by construction), then legacy pair with one-time promotion.
            let stem = hot_stem(name, &src_hash);
            let obj_path = self.cache_dir.join(hot_object_name(name, &src_hash));

            if nonempty_blob(&obj_path) {
                self.ensure_radiowave_certification(name, &obj_path);
                self.compiled.insert(name.to_string(), obj_path);
                continue;
            }

            let legacy_obj = self.cache_dir.join(format!("{name}.hsaco"));
            let legacy_hash = self.cache_dir.join(format!("{name}.hash"));
            if pair_valid(&legacy_obj, &legacy_hash, &src_hash) {
                let hit_path =
                    if publish_pair(&self.cache_dir, &stem, &legacy_obj, &src_hash, true).is_ok() {
                        obj_path
                    } else {
                        legacy_obj
                    };
                self.ensure_radiowave_certification(name, &hit_path);
                self.compiled.insert(name.to_string(), hit_path);
                continue;
            }

            if !self.has_hipcc {
                if unverified_object.is_none() && legacy_obj.exists() {
                    unverified_object = Some(legacy_obj);
                }
                return Err(match unverified_object {
                    Some(found) => self.unverified_object_error(name, &src_hash, &found),
                    None => self
                        .compiler_unavailable_error(name, "no usable cached kernel image exists"),
                });
            }

            if let Some(job) = to_compile
                .iter_mut()
                .find(|job| job.modules[0].hash == src_hash)
            {
                if !job.modules.iter().any(|module| module.name == name) {
                    job.modules.push(PreparedModule {
                        name: name.to_owned(),
                        hash: src_hash,
                    });
                }
            } else {
                to_compile.push(PreparedJob {
                    source: source.to_owned(),
                    module_flags,
                    modules: vec![PreparedModule {
                        name: name.to_owned(),
                        hash: src_hash,
                    }],
                });
            }
        }

        let workers = jobs.min(to_compile.len());
        let queue = Arc::new(Mutex::new(to_compile.into_iter()));
        let mut batch = KernelBatch {
            handles: Vec::with_capacity(workers),
        };
        for _ in 0..workers {
            let queue = Arc::clone(&queue);
            let arch = self.arch.clone();
            let cache_dir = self.cache_dir.clone();
            let hipcc_bin = self.hipcc_bin.clone();
            let rocm_env_root = self.rocm_env_root.clone();
            let device_root = self.device_root.clone();
            let extra_flags = self.extra_flags.clone();
            let handle = thread::Builder::new()
                .name("hipfire-jit".to_owned())
                .spawn(move || {
                    let mut completed = Vec::new();
                    loop {
                        let job = queue.lock().unwrap_or_else(|e| e.into_inner()).next();
                        let Some(job) = job else {
                            break;
                        };
                        let module = &job.modules[0];
                        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            Self::hipcc_compile_publish(
                                &hipcc_bin,
                                rocm_env_root.as_deref(),
                                device_root.as_deref(),
                                &arch,
                                &cache_dir,
                                &module.name,
                                &job.source,
                                &module.hash,
                                &extra_flags,
                                &job.module_flags,
                                true,
                            )
                        }))
                        .unwrap_or_else(|panic| {
                            let reason = panic
                                .downcast_ref::<&str>()
                                .copied()
                                .or_else(|| panic.downcast_ref::<String>().map(String::as_str))
                                .unwrap_or("unknown panic");
                            Err(hip_bridge::HipError::new(
                                0,
                                &format!("{}: JIT worker panicked: {reason}", module.name),
                            ))
                        });
                        completed.push(CompletedJob { job, result });
                    }
                    completed
                })
                .map_err(|e| hip_bridge::HipError::new(0, &format!("starting JIT worker: {e}")))?;
            batch.handles.push(handle);
        }
        Ok(batch)
    }

    /// Join every worker before publishing results on the compiler owner thread.
    pub fn finish_batch(&mut self, mut batch: KernelBatch) -> HipResult<()> {
        let mut error = None;
        for handle in batch.handles.drain(..) {
            match handle.join() {
                Ok(completed) => {
                    for CompletedJob { job, result } in completed {
                        if let Err(e) = result {
                            if error.is_none() {
                                error = Some(e);
                            }
                            continue;
                        }
                        let first = &job.modules[0];
                        let artifact = self
                            .cache_dir
                            .join(hot_object_name(&first.name, &first.hash));
                        for module in job.modules {
                            let object = self
                                .cache_dir
                                .join(hot_object_name(&module.name, &module.hash));
                            if object != artifact {
                                if let Err(e) = publish_pair(
                                    &self.cache_dir,
                                    &hot_stem(&module.name, &module.hash),
                                    &artifact,
                                    &module.hash,
                                    false,
                                ) {
                                    if error.is_none() {
                                        error = Some(hip_bridge::HipError::new(
                                            0,
                                            &format!("{}: alias publication: {e}", module.name),
                                        ));
                                    }
                                    continue;
                                }
                                // Certification needs the source next to each artifact alias.
                                if let Err(e) =
                                    std::fs::write(object.with_extension("hip"), &job.source)
                                {
                                    if error.is_none() {
                                        error = Some(hip_bridge::HipError::new(
                                            0,
                                            &format!("{}: alias source: {e}", module.name),
                                        ));
                                    }
                                    continue;
                                }
                            }
                            self.ensure_radiowave_certification(&module.name, &object);
                            self.compiled.insert(module.name, object);
                        }
                    }
                }
                Err(_) => {
                    if error.is_none() {
                        error = Some(hip_bridge::HipError::new(
                            0,
                            "JIT worker panicked outside compilation",
                        ));
                    }
                }
            }
        }
        error.map_or(Ok(()), Err)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_compiler(extra_flags: &str, toolchain_id: &str) -> KernelCompiler {
        KernelCompiler {
            cache_dir: PathBuf::from(".test-cache"),
            arch: "gfx1151".to_string(),
            compiled: HashMap::new(),
            code_objects: CodeObjectRegistry::default(),
            precompiled_dir: None,
            cold_dir: None,
            has_hipcc: false,
            extra_flags: extra_flags.to_string(),
            gfx1151_cumode_modules: HashSet::new(),
            toolchain_id: toolchain_id.to_string(),
            hipcc_bin: PathBuf::from("hipcc"),
            rocm_env_root: None,
            device_root: None,
            sched_profile_override: None,
            exactness_inputs: std::sync::OnceLock::new(),
        }
    }

    fn index_json(toolchain: &str) -> String {
        serde_json::json!({
            "version": PACK_INDEX_VERSION, "module": "m", "symbols": ["m"], "arch": "gfx1151",
            "source_sha256": "", "flags": [], "scheduler_profile": "default",
            "cache_abi": KERNEL_CACHE_ABI, "packaging_key": "", "object_sha256": "",
            "toolchain_id": toolchain, "toolchain_sha256": "",
        })
        .to_string()
    }

    #[test]
    fn exactness_identity_follows_the_compiler_then_the_installed_pack() {
        use crate::exactness_toolchain::{ExactnessToolchain, HIP_7_16_26385};
        let none = test_compiler("", "");
        assert_eq!(
            none.exactness_toolchain(true),
            ExactnessToolchain::unresolved()
        );

        let mut local = test_compiler("", HIP_7_16_26385);
        local.has_hipcc = true;
        local
            .exactness_inputs
            .set(Ok("probe-digest".to_owned()))
            .unwrap();
        assert_eq!(
            local.exactness_toolchain(true),
            ExactnessToolchain::local_compiler(HIP_7_16_26385, true)
                .with_compile_inputs(Ok("probe-digest".to_owned()))
        );
        assert_eq!(
            local.exactness_toolchain(false),
            ExactnessToolchain::local_compiler(HIP_7_16_26385, false)
                .with_compile_inputs(Ok("probe-digest".to_owned()))
        );

        // No compiler: the pack index names the identity.
        let dir = std::env::temp_dir().join(format!(
            "hipfire-exactness-identity-{}-{}",
            std::process::id(),
            line!()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("m.index.json"), index_json(HIP_7_16_26385)).unwrap();
        let mut packed = test_compiler("", "");
        packed.cold_dir = Some(dir.clone());
        assert_eq!(
            packed.exactness_toolchain(true),
            ExactnessToolchain::installed_pack(HIP_7_16_26385, true)
        );
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(index_toolchain_id(b"not json"), None);
        assert_eq!(index_toolchain_id(index_json("").as_bytes()), None);
    }

    /// The overrides that change the object under one version line (`HIPFIRE_SCHED_PROFILE`,
    /// `HIPFIRE_GFX1151_CUMODE_MODULES`) are named by the identity of a local compiler and of an
    /// installed pack alike, and an identity that carries one is not admitted.
    #[test]
    fn exactness_identity_carries_the_recipe_overrides() {
        use crate::exactness_toolchain::{
            ExactnessToolchain, QualifiedInputs, QualifiedToolchain, HIP_7_16_26385,
        };
        const DIGEST: &str = "0123456789abcdef0123456789abcdef";
        const QUALIFIED: &[QualifiedToolchain] = &[QualifiedToolchain {
            version: HIP_7_16_26385,
            inputs: QualifiedInputs::Digests(&[DIGEST]),
            objects: &[],
        }];
        let mut local = test_compiler("", HIP_7_16_26385);
        local.has_hipcc = true;
        local.exactness_inputs.set(Ok(DIGEST.to_owned())).unwrap();
        assert_eq!(
            local.exactness_toolchain(true).admitted_by(QUALIFIED),
            Ok(())
        );

        local.sched_profile_override = Some(SchedulerProfile::MaxIlp);
        let refusal = local
            .exactness_toolchain(true)
            .admitted_by(QUALIFIED)
            .unwrap_err();
        assert!(
            refusal.reason().contains("HIPFIRE_SCHED_PROFILE"),
            "{refusal}"
        );
        assert!(refusal.reason().contains("max_ilp"), "{refusal}");

        local.sched_profile_override = None;
        local.gfx1151_cumode_modules = ["tensor_ops".to_owned(), "add".to_owned()].into();
        let refusal = local
            .exactness_toolchain(true)
            .admitted_by(QUALIFIED)
            .unwrap_err();
        assert!(
            refusal
                .reason()
                .contains("HIPFIRE_GFX1151_CUMODE_MODULES compiles add,tensor_ops in CU mode"),
            "{refusal}"
        );

        // The pack path names them too: its objects are rejected and rebuilt under an override.
        let dir = std::env::temp_dir().join(format!(
            "hipfire-exactness-override-{}-{}",
            std::process::id(),
            line!()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("m.index.json"), index_json(HIP_7_16_26385)).unwrap();
        let mut packed = test_compiler("", "");
        packed.cold_dir = Some(dir.clone());
        assert_eq!(
            packed.exactness_toolchain(true).admitted_by(QUALIFIED),
            Ok(())
        );
        packed.sched_profile_override = Some(SchedulerProfile::PipelineIlp);
        assert!(packed
            .exactness_toolchain(true)
            .admitted_by(QUALIFIED)
            .is_err());
        std::fs::remove_dir_all(&dir).unwrap();
        let _ = ExactnessToolchain::unresolved();
    }

    /// A hipcc that answers the three probe commands (`--version`, `-###`, `-E -H`) from a root
    /// holding one HIP header tree, one device library and one forced include.
    fn install_probe_hipcc(root: &Path, runtime_header: &str) -> PathBuf {
        let include = root.join("include");
        std::fs::create_dir_all(include.join("hip")).unwrap();
        std::fs::write(include.join("hip/hip_runtime.h"), runtime_header).unwrap();
        std::fs::write(include.join("wrap.h"), "wrapper").unwrap();
        std::fs::write(root.join("ocml.bc"), "ocml").unwrap();
        let hipcc = root.join("probe_hipcc");
        let script = format!(
            "#!/bin/sh\n\
             case \"$1\" in\n\
             --version) printf 'HIP version: 7.16.26385-0000000\\nAMD clang version 24.0.0git (abc)\\n' ;;\n\
             -###) printf ' \"/rocm/clang-24\" \"-cc1\" \"-mlink-builtin-bitcode\" \"{root}/ocml.bc\" \"-include\" \"wrap.h\" \"-internal-isystem\" \"{include}\" \"-o\" \"x.o\"\\n' >&2 ;;\n\
             -E) printf '. {include}/hip/hip_runtime.h\\n' >&2 ;;\n\
             esac\n",
            root = root.display(),
            include = include.display()
        );
        write_executable(&hipcc, &script);
        hipcc
    }

    fn probe_compiler(root: &Path, hipcc: PathBuf) -> KernelCompiler {
        let mut compiler =
            test_compiler("-DIU4_A4_CANDIDATES=2", "HIP version: 7.16.26385-0000000");
        compiler.cache_dir = root.join("cache");
        std::fs::create_dir_all(&compiler.cache_dir).unwrap();
        compiler.has_hipcc = true;
        compiler.hipcc_bin = hipcc;
        compiler
    }

    /// The identity of a local compiler reads the compile inputs the driver resolves: another
    /// header behind the same version line moves it, the probe leaves nothing behind, and a
    /// compiler that cannot answer the probe has an unknown (refused) environment.
    #[test]
    fn exactness_compile_inputs_follow_the_files_the_compiler_resolves() {
        use crate::exactness_toolchain::{QualifiedInputs, QualifiedToolchain};
        let root = temp_root("exactness_inputs");
        let _ = std::fs::remove_dir_all(&root);
        let clean = root.join("clean");
        let probed = |dir: &Path, header: &str| {
            let hipcc = install_probe_hipcc(dir, header);
            let compiler = probe_compiler(dir, hipcc);
            let digest = compiler.exactness_compile_inputs().clone();
            let leftovers = std::fs::read_dir(&compiler.cache_dir).unwrap().count();
            (compiler, digest, leftovers)
        };
        let (clean_compiler, clean_digest, leftovers) = probed(&clean, "ROCm 10.1 runtime");
        let clean_digest = clean_digest.unwrap();
        assert_eq!(clean_digest.len(), 64);
        assert_eq!(leftovers, 0, "the probe removes its scratch directory");
        // Probed once: a second read is the same answer without another run.
        assert_eq!(
            clean_compiler.exactness_compile_inputs(),
            &Ok(clean_digest.clone())
        );
        // A new compiler over the same files (and a new scratch directory) reads the same digest.
        let (_, again, _) = probed(&clean, "ROCm 10.1 runtime");
        assert_eq!(again, Ok(clean_digest.clone()));
        // The same version line and paths over another header content is another environment.
        let (shadow_compiler, shadow_digest, _) = probed(&clean, "distro runtime 7.1.0");
        let shadow_digest = shadow_digest.unwrap();
        assert_ne!(shadow_digest, clean_digest);
        assert_eq!(
            clean_compiler
                .exactness_toolchain(true)
                .compile_inputs_digest(),
            Some(clean_digest.as_str())
        );
        assert_eq!(
            shadow_compiler
                .exactness_toolchain(true)
                .compile_inputs_digest(),
            Some(shadow_digest.as_str())
        );

        // Neither digest is listed: the claim refuses both, naming the environment.
        const OTHER: &[QualifiedToolchain] = &[QualifiedToolchain {
            version: "HIP version: 7.16.26385-0000000",
            inputs: QualifiedInputs::Digests(&["feedfacefeedfacefeedfacefeedface"]),
            objects: &[],
        }];
        let refusal = shadow_compiler
            .exactness_toolchain(true)
            .admitted_by(OTHER)
            .unwrap_err();
        assert!(
            refusal.reason().contains("compile environment"),
            "{refusal}"
        );
        assert!(refusal.reason().contains(&shadow_digest[..16]), "{refusal}");

        // A compiler that fails the probe is an unknown environment, not an equal one.
        let failing = install_fake_hipcc(&root.join("failing"), b"", true);
        let broken = probe_compiler(&root, failing);
        assert!(broken.exactness_compile_inputs().is_err());
        let refusal = broken
            .exactness_toolchain(true)
            .admitted_by(OTHER)
            .unwrap_err();
        assert!(refusal.reason().contains("could not be read"), "{refusal}");
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The compiler identity keys hipcc objects only: a builder-authored (PeaceMaker) image
    /// is keyed with an empty toolchain whatever compiler resolves, so a toolchain mismatch
    /// never reaches PM objects.
    #[test]
    fn compiler_identity_keys_hipcc_objects_and_never_native_images() {
        let release = test_compiler("", "HIP version: 7.16.26385-0000000");
        let other = test_compiler("", "HIP version: 7.2-hiprtc-shim-rtc720");
        assert_ne!(release.cache_hash("m", "src"), other.cache_hash("m", "src"));
        let native = KernelCompiler::custom_isa_hash_for("src", "gfx1151", "v1", "", "asm");
        let keyed_without_toolchain = KernelCompiler::hash_parts(
            "src",
            "gfx1151",
            "",
            &[],
            "",
            SchedulerProfile::Default,
            "custom-isa",
            "v1",
            "",
            "asm",
        );
        assert_eq!(native, keyed_without_toolchain);
    }

    /// Install `text` at `path` as an executable script, without this process
    /// ever holding a write descriptor on it. A script written with `fs::write`
    /// and then exec'd fails `ETXTBSY` whenever another thread forks while the
    /// write descriptor is open (the child keeps its copy until its own exec):
    /// the tests of this module fork hipcc from several threads. The write is
    /// done by a short-lived `sh` that exits before this returns, so no fork of
    /// this process can ever inherit a writer of the script.
    fn write_executable(path: &Path, text: &str) {
        #[cfg(unix)]
        {
            let status = Command::new("sh")
                .args(["-c", "printf %s \"$1\" > \"$2\" && chmod 755 \"$2\"", "sh"])
                .arg(text)
                .arg(path)
                .status()
                .expect("spawn sh to install the script");
            assert!(status.success(), "installing {}: {status}", path.display());
        }
        #[cfg(not(unix))]
        std::fs::write(path, text).unwrap();
    }

    #[test]
    fn custom_arm_cache_key_cannot_alias_hipcc() {
        let baseline = KernelCompiler::hash_parts(
            "source",
            "gfx1201",
            "",
            &[],
            "llvm",
            SchedulerProfile::Default,
            "hipcc",
            "",
            "",
            "",
        );
        let custom = KernelCompiler::custom_isa_hash_for(
            "source",
            "gfx1201",
            "0.1.0",
            "iu4_k1:cacc2=0",
            "llvm-mc 23",
        );
        assert_ne!(baseline, custom);
        let other_variant = KernelCompiler::custom_isa_hash_for(
            "source",
            "gfx1201",
            "0.1.0",
            "iu4_k1:cacc2=1",
            "llvm-mc 23",
        );
        assert_ne!(custom, other_variant);
    }

    #[test]
    fn same_path_equates_lexical_identity() {
        let p = Path::new("/tmp/hipfire_hot/gfx1201");
        assert!(same_path(p, p));
        assert!(!same_path(
            Path::new("/tmp/hipfire_hot/gfx1201"),
            Path::new("/home/user/.hipfire/bin/kernels/compiled/gfx1201"),
        ));
    }

    /// The pre-compiled dir probe must fall through in order (exe, CWD, home)
    /// and must never skip an absent candidate into a directory from a
    /// different install. The regression this pins: the home fallback used to
    /// read `$HOME/.hipfire` directly, ignoring `HIPFIRE_HOME`, so a
    /// test home without kernels silently served the default home's objects
    /// packaged against another source tree.
    #[test]
    fn precompiled_dir_choice_falls_through_in_order_and_skips_absent() {
        let root = temp_root("precompiled_choice");
        let _ = std::fs::remove_dir_all(&root);
        let exe = root.join("exe-kernels");
        let cwd = root.join("cwd-kernels");
        let home = root.join("home-kernels");
        for dir in [&exe, &cwd, &home] {
            std::fs::create_dir_all(dir).unwrap();
        }

        // All present: exe wins.
        assert_eq!(
            precompiled_dir_choice(Some(exe.clone()), Some(cwd.clone()), Some(home.clone())),
            Some(exe.clone())
        );
        // Exe absent: CWD wins, not the home.
        assert_eq!(
            precompiled_dir_choice(None, Some(cwd.clone()), Some(home.clone())),
            Some(cwd.clone())
        );
        // Only the home exists: the home wins (this is the HIPFIRE_HOME case
        // once precompiled_dir_for routes it through hipfire_home()).
        assert_eq!(
            precompiled_dir_choice(None, None, Some(home.clone())),
            Some(home.clone())
        );
        // Nothing exists: no silent fallback to any candidate path.
        let absent = root.join("absent-kernels");
        assert_eq!(
            precompiled_dir_choice(Some(absent.clone()), Some(absent.clone()), Some(absent)),
            None
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    fn temp_root(label: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "hipfire_{label}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ))
    }

    /// File name → SHA-256 of every entry directly under `dir`.
    fn snapshot_dir(dir: &Path) -> std::collections::BTreeMap<String, String> {
        std::fs::read_dir(dir)
            .unwrap()
            .map(|entry| {
                let entry = entry.unwrap();
                let path = entry.path();
                let digest = if path.is_file() {
                    sha256_hex(&std::fs::read(&path).unwrap())
                } else {
                    "<not a file>".to_owned()
                };
                (entry.file_name().to_string_lossy().into_owned(), digest)
            })
            .collect()
    }

    /// Build an installed pack in `root/cold` the way the packaging tool does:
    /// an explicit output dir, compiled from a scratch hot cache so the
    /// consumer under test starts with an empty `root/hot`.
    fn install_pack(root: &Path, name: &str, source: &str, symbols: &[&str]) {
        let symbols = symbols.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>();
        prebuilt_gate_compiler(&root.join("producer"), true)
            .pack_to(name, source, &symbols, &root.join("cold"))
            .unwrap();
    }

    #[test]
    fn pair_valid_requires_nonempty_blob() {
        let root = temp_root("pair_valid");
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();

        let hsaco = root.join("k.hsaco");
        let hash = root.join("k.hash");
        std::fs::write(&hash, "deadbeef").unwrap();

        // Missing blob.
        assert!(!pair_valid(&hsaco, &hash, "deadbeef"));

        // Empty blob.
        std::fs::write(&hsaco, b"").unwrap();
        assert!(!nonempty_blob(&hsaco));
        assert!(!pair_valid(&hsaco, &hash, "deadbeef"));

        // Nonempty blob + matching hash.
        std::fs::write(&hsaco, b"BLOB").unwrap();
        assert!(pair_valid(&hsaco, &hash, "deadbeef"));

        // Hash mismatch.
        assert!(!pair_valid(&hsaco, &hash, "other"));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn validated_hot_lookup_never_rewrites_stale_cold() {
        // A validated hot hit must leave a stale, unindexed installed pair
        // byte-identical: the runtime never writes under the install dir.
        let root = temp_root("hot_lookup_wb");
        let hot = root.join("hot");
        let cold = root.join("cold");
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&hot).unwrap();
        std::fs::create_dir_all(&cold).unwrap();

        let mut c = test_compiler("", "hipcc 7.2");
        c.cache_dir = hot.clone();
        c.precompiled_dir = Some(hot.clone());
        c.cold_dir = Some(cold.clone());
        c.has_hipcc = true;

        let name = "add_inplace";
        let source = "__global__ void add_inplace() {}";
        let src_hash = c.cache_hash(name, source);

        std::fs::write(hot.join(format!("{name}.hsaco")), b"HOT_BLOB_V1").unwrap();
        std::fs::write(hot.join(format!("{name}.hash")), &src_hash).unwrap();
        std::fs::write(cold.join(format!("{name}.hsaco")), b"OLD_COLD_BLOB").unwrap();
        std::fs::write(cold.join(format!("{name}.hash")), "stale").unwrap();
        let before = snapshot_dir(&cold);

        let path = c
            .compile(name, source)
            .expect("validated hot lookup must succeed")
            .to_path_buf();
        assert_eq!(path, hot.join(hot_object_name(name, &src_hash)));
        assert_eq!(std::fs::read(&path).unwrap(), b"HOT_BLOB_V1");

        assert_eq!(
            snapshot_dir(&cold),
            before,
            "a hot hit must not rewrite the installed pack"
        );
        assert_eq!(
            std::fs::read(cold.join(format!("{name}.hsaco"))).unwrap(),
            b"OLD_COLD_BLOB"
        );
        assert_eq!(
            std::fs::read_to_string(cold.join(format!("{name}.hash"))).unwrap(),
            "stale"
        );
        // Hot pair must remain the source of truth (no self-clobber).
        assert_eq!(
            std::fs::read(hot.join(format!("{name}.hsaco"))).unwrap(),
            b"HOT_BLOB_V1"
        );
        assert_eq!(
            std::fs::read_to_string(hot.join(format!("{name}.hash")))
                .unwrap()
                .trim(),
            src_hash
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn validated_hot_lookup_does_not_restore_missing_cold_blob() {
        // Hot hit + cold hash present + cold hsaco missing: the runtime must
        // not recreate the cold blob (install-time repair is the installer's job).
        let root = temp_root("hot_lookup_missing_cold");
        let hot = root.join("hot");
        let cold = root.join("cold");
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&hot).unwrap();
        std::fs::create_dir_all(&cold).unwrap();

        let mut c = test_compiler("", "hipcc 7.2");
        c.cache_dir = hot.clone();
        c.precompiled_dir = Some(hot.clone());
        c.cold_dir = Some(cold.clone());
        c.has_hipcc = false;

        let name = "add_inplace";
        let source = "__global__ void add_inplace() {}";
        let src_hash = c.cache_hash(name, source);

        std::fs::write(hot.join(format!("{name}.hsaco")), b"HOT_BLOB_V1").unwrap();
        std::fs::write(hot.join(format!("{name}.hash")), &src_hash).unwrap();
        // Cold hash matches, but blob is gone.
        std::fs::write(cold.join(format!("{name}.hash")), &src_hash).unwrap();
        let before = snapshot_dir(&cold);

        let path = c
            .compile(name, source)
            .expect("validated hot lookup must succeed without hipcc");
        assert_eq!(std::fs::read(path).unwrap(), b"HOT_BLOB_V1");

        assert_eq!(snapshot_dir(&cold), before);
        assert!(
            !cold.join(format!("{name}.hsaco")).exists(),
            "the runtime must not restore a missing cold hsaco"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn hip_clang_path_counts_only_when_it_swaps_the_roots_compiler() {
        let root = temp_root("env_clang");
        let write = |path: &Path| {
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, path.to_string_lossy().as_bytes()).unwrap();
        };
        let rocm = root.join("rocm");
        let own = rocm.join("lib/llvm/bin/clang");
        write(&own);
        let other_dir = root.join("other/bin");
        write(&other_dir.join("clang"));
        let own_canon = std::fs::canonicalize(&own).unwrap();
        // `own_line` for the root's clang, `other_line` for any other file.
        let lines = |own_line: &'static str, other_line: &'static str| {
            let own_canon = own_canon.clone();
            move |clang: &Path| {
                let canon = std::fs::canonicalize(clang).ok()?;
                let line = if canon == own_canon {
                    own_line
                } else {
                    other_line
                };
                Some(line.to_owned())
            }
        };
        let d6 = "AMD clang version 24.0.0git (llvm-project.git d6f6cb6)";
        let bd = "AMD clang version 24.0.0git (llvm-project.git bdc3584)";
        // The root's own clang named through the variable: nothing swapped.
        assert!(!env_clang_differs(
            &rocm,
            &rocm.join("lib/llvm/bin"),
            bd,
            lines(bd, d6)
        ));
        // Another file of the same build (a wrapper): the same compiler.
        assert!(!env_clang_differs(&rocm, &other_dir, bd, lines(bd, bd)));
        // Another build: hipcc compiles with it, not with the root's clang.
        assert!(env_clang_differs(&rocm, &other_dir, d6, lines(bd, d6)));
        // The root's clang cannot be run: count it as swapped.
        assert!(env_clang_differs(&rocm, &other_dir, d6, |_: &Path| None));
        // A root without a clang of its own (a Nix clr): the variable is its only clang.
        let bare = root.join("clr");
        std::fs::create_dir_all(&bare).unwrap();
        assert!(!env_clang_differs(&bare, &other_dir, d6, lines(bd, d6)));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn hip_device_lib_path_counts_only_when_its_libraries_differ() {
        let root = temp_root("env_devlibs");
        let lib = |dir: &str, body: &str| {
            let path = root.join(dir);
            std::fs::create_dir_all(&path).unwrap();
            std::fs::write(path.join("ocml.bc"), body).unwrap();
            path
        };
        let rocm = root.join("rocm");
        let own = lib("rocm/amdgcn/bitcode", "16");
        let copy = lib("copy", "16");
        let other = lib("other", "17");
        assert_eq!(env_device_libs_differ(&rocm, &own, bitcode_digest), None);
        assert_eq!(env_device_libs_differ(&rocm, &copy, bitcode_digest), None);
        assert_eq!(
            env_device_libs_differ(&rocm, &other, bitcode_digest),
            bitcode_digest(&other)
        );
        assert!(
            env_device_libs_differ(&rocm, &root.join("missing"), bitcode_digest)
                .is_some_and(|digest| digest.starts_with("unreadable"))
        );
        // A root without device libraries of its own: nothing to differ from.
        assert_eq!(
            env_device_libs_differ(&root.join("clr"), &other, bitcode_digest),
            None
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn toolchain_identity_names_the_clang_a_foreign_root_supplies() {
        // Measured outputs: 7.17's hipcc alone, and with 7.16's root flags.
        let own = "HIP version: 7.17.26434-0000000\n\
                   AMD clang version 24.0.0git (https://github.com/ROCm/llvm-project.git bdc3584)\n\
                   InstalledDir: /a/lib/llvm/bin\n";
        let foreign = "HIP version: 7.17.26434-0000000\n\
                       AMD clang version 24.0.0git (https://github.com/ROCm/llvm-project.git d6f6cb6)\n\
                       InstalledDir: /b/lib/llvm/bin\n";
        let plain = "HIP version: 7.17.26434-0000000";
        // Single root, or a root that supplies the same compiler: the key every
        // existing cache and exactness row uses.
        assert_eq!(toolchain_identity(own, None, false), plain);
        let relocated = own.replace("/a/", "/c/");
        assert_eq!(toolchain_identity(own, Some(&relocated), false), plain);
        // Another clang behind the same version line gets its own identity.
        let split = toolchain_identity(own, Some(foreign), false);
        assert!(split.starts_with(plain) && split != plain && split.contains("d6f6cb6"));
        // Compiles that used to name another root: a new key even for the same clang.
        let moved = toolchain_identity(own, Some(&relocated), true);
        assert!(moved.starts_with(plain) && moved != plain && moved.contains("bdc3584"));
    }

    #[test]
    fn cache_hash_includes_flags_and_toolchain() {
        let source = "__global__ void kernel() {}";
        let base = test_compiler("", "hipcc 7.2").cache_hash("kernel", source);
        let flags_changed = test_compiler("-mllvm -amdgpu-enable-flat-scratch=false", "hipcc 7.2")
            .cache_hash("kernel", source);
        let toolchain_changed = test_compiler("", "hipcc 7.3").cache_hash("kernel", source);

        assert_ne!(
            base, flags_changed,
            "cache key must change when hipcc flags change"
        );
        assert_ne!(
            base, toolchain_changed,
            "cache key must change when hipcc toolchain changes"
        );
    }

    #[test]
    fn cache_key_covers_source_flags_and_arch() {
        // The content key must be a pure function of (source, flags, arch):
        // same triple → same key; changing any one of the three → new key.
        // A hit is then by construction the right blob for this build.
        let source = "__global__ void kernel() {}";
        let base = test_compiler("", "hipcc 7.2").cache_hash("kernel", source);
        assert_eq!(
            base,
            test_compiler("", "hipcc 7.2").cache_hash("kernel", source),
            "same source + flags + arch must produce the same key"
        );
        assert_ne!(
            base,
            test_compiler("", "hipcc 7.2").cache_hash("kernel", "__global__ void kernel2() {}"),
            "cache key must change when the source changes"
        );
        assert_ne!(
            base,
            test_compiler("-O0", "hipcc 7.2").cache_hash("kernel", source),
            "cache key must change when compile flags change"
        );
        let mut other_arch = test_compiler("", "hipcc 7.2");
        other_arch.arch = "gfx1100".to_string();
        assert_ne!(
            base,
            other_arch.cache_hash("kernel", source),
            "cache key must change when the target arch changes"
        );
    }

    #[test]
    fn hot_names_isolate_distinct_builds() {
        // Content-keyed filenames: same (name, hash) → same path; any change
        // → a different path, so daemons from different builds sharing one
        // root never collide on an entry (the `named symbol not found` race).
        assert_eq!(
            hot_object_name("gemv_hfq4g256", "abc123"),
            hot_object_name("gemv_hfq4g256", "abc123")
        );
        assert_ne!(
            hot_object_name("gemv_hfq4g256", "abc123"),
            hot_object_name("gemv_hfq4g256", "def456"),
            "different source/flags/arch must map to a different entry path"
        );
        assert_ne!(
            hot_object_name("gemv_hfq4g256", "abc123"),
            hot_object_name("gemm_hfq4g128", "abc123"),
            "different kernels must map to different entry paths"
        );
        let name = hot_object_name("gemv_hfq4g256", "abc123");
        assert!(
            name.contains("gemv_hfq4g256") && name.contains("abc123"),
            "entry layout must stay self-describing: {name}"
        );
    }

    #[test]
    fn atomic_publish_never_shows_partial() {
        // A concurrent reader must only ever observe a complete entry.
        // Publish cycles several generations (distinct sizes + contents)
        // while a reader thread samples the destination path; any truncation
        // or interleave — the half-written object behind
        // `named symbol not found` — fails the exact-equality check.
        // No GPU needed: this exercises the same stage-temp + rename path
        // every hot entry write uses.
        let root = temp_root("atomic_publish");
        let _ = std::fs::remove_dir_all(&root);
        let dest = root.join("dest");
        let src_dir = root.join("src");
        std::fs::create_dir_all(&dest).unwrap();
        std::fs::create_dir_all(&src_dir).unwrap();

        let name = "k";
        let gens: Vec<Vec<u8>> = (0..8u8).map(|g| vec![g; 1024 * (g as usize + 1)]).collect();
        let seed = src_dir.join("seed.hsaco");
        std::fs::write(&seed, &gens[0]).unwrap();
        publish_pair(&dest, name, &seed, "gen0", true).unwrap();

        let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let reader_done = std::sync::Arc::clone(&done);
        let dest_path = dest.join(format!("{name}.hsaco"));

        // The reader owns its observations locally and returns them through
        // the scoped join — no shared lock between the threads. It samples
        // until it has seen the writer finish, and the read after that
        // observation is guaranteed to see the final generation, so the test
        // does not depend on how the two threads are scheduled.
        let (seen, missings) = std::thread::scope(|scope| {
            let reader = scope.spawn(move || {
                let mut seen: Vec<Vec<u8>> = Vec::new();
                let mut missings = 0;
                loop {
                    let finished = reader_done.load(std::sync::atomic::Ordering::SeqCst);
                    match std::fs::read(&dest_path) {
                        Ok(bytes) => {
                            if !seen.contains(&bytes) {
                                seen.push(bytes);
                            }
                        }
                        Err(_) => missings += 1,
                    }
                    if finished {
                        break;
                    }
                }
                (seen, missings)
            });
            for (g, content) in gens.iter().enumerate().skip(1) {
                let src = src_dir.join(format!("gen{g}.hsaco"));
                std::fs::write(&src, content).unwrap();
                publish_pair(&dest, name, &src, &format!("gen{g}"), true).unwrap();
            }
            done.store(true, std::sync::atomic::Ordering::SeqCst);
            reader.join().unwrap()
        });

        assert_eq!(
            missings, 0,
            "atomic rename must never expose a missing entry once seeded"
        );
        assert!(
            seen.iter().all(|b| gens.contains(b)),
            "reader saw a partial/mixed entry: sizes {:?}",
            seen.iter().map(|b| b.len()).collect::<Vec<_>>()
        );
        assert!(
            seen.iter().any(|b| *b != gens[0]),
            "reader never observed a new generation — test sampled nothing"
        );
        assert!(
            leftover_temps(&dest).is_empty(),
            "publish series must leave no temps: {:?}",
            leftover_temps(&dest)
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn default_cache_root_honors_env_and_shared_default() {
        // Race-free (no env mutation): assert the ambient resolution.
        match std::env::var_os("HIPFIRE_KERNEL_CACHE") {
            Some(v) => assert_eq!(
                default_cache_root(),
                PathBuf::from(v),
                "explicit HIPFIRE_KERNEL_CACHE must win"
            ),
            None => {
                let root = default_cache_root();
                assert_eq!(
                    root.file_name().and_then(|n| n.to_str()),
                    Some(".hipfire_kernels"),
                    "default must be a single shared .hipfire_kernels root, not the CWD"
                );
                if let Some(home) = std::env::var_os("HOME") {
                    assert_eq!(
                        root,
                        PathBuf::from(home).join(".hipfire_kernels"),
                        "default must live under HOME so all worktrees share it"
                    );
                }
            }
        }
    }

    #[test]
    fn direct_hipcc_args_keep_rocm_as_the_default_compiler() {
        let args = KernelCompiler::direct_hipcc_args(
            "gfx1100",
            Path::new("kernel.hip"),
            Path::new("kernel.hsaco"),
            vec!["-I/opt/rocm/include".to_owned()],
        );

        assert_eq!(
            args,
            vec![
                "--genco",
                "--offload-arch=gfx1100",
                "-O3",
                "--no-offload-compress",
                "-fuse-cuid=none",
                "-mcode-object-version=6",
                "-I/opt/rocm/include",
                "-o",
                "kernel.hsaco",
                "kernel.hip",
            ]
        );
        assert!(
            args.iter().all(|arg| !arg.contains("RADIOWAVE")),
            "the product compiler must not inject Radiowave"
        );
    }

    #[test]
    fn direct_hipcc_args_map_the_source_directory_out_of_file_macros() {
        let argv = |dir: &str| {
            KernelCompiler::direct_hipcc_args(
                "gfx1201",
                &Path::new(dir).join("m.0123456789abcdef.hip"),
                &Path::new(dir).join(".m.tmp"),
                Vec::new(),
            )
        };
        // The `__FILE__` baked into the object is `m.0123456789abcdef.hip`
        // whatever directory the cache lives in.
        let args = argv("/build-a/kernel-cache/gfx1201");
        assert!(args.contains(&"-fmacro-prefix-map=/build-a/kernel-cache/gfx1201/=".to_owned()));
        // The directory is the only difference apart from the paths themselves.
        let other = argv("/build-b/kernel-cache/gfx1201");
        assert_eq!(args.len(), other.len());
        assert_eq!(
            args.iter().filter(|a| a.contains("build-a")).count(),
            other.iter().filter(|a| a.contains("build-b")).count()
        );
        // A directory with `=` cannot be spelled in a prefix map: no flag.
        assert!(argv("/odd=dir")
            .iter()
            .all(|a| !a.starts_with("-fmacro-prefix-map")));
    }

    #[test]
    fn windows_shaped_rocm_root_flags_share_the_short_path_policy() {
        let long = Path::new(r"C:\Program Files\AMD\ROCm\7.2");
        let flags = KernelCompiler::rocm_root_flags_with(long, |path| {
            assert_eq!(path, r"C:\Program Files\AMD\ROCm\7.2");
            r"C:\PROGRA~1\AMD\ROCm\7.2".to_owned()
        });

        assert_eq!(
            flags,
            vec![
                r"--rocm-path=C:\PROGRA~1\AMD\ROCm\7.2",
                r"--hip-path=C:\PROGRA~1\AMD\ROCm\7.2",
            ]
        );
        assert!(
            flags.iter().all(|arg| !arg.contains(' ')),
            "hipcc.bat must receive each root-scoped flag without spaces"
        );
    }

    #[test]
    fn gfx1151_cumode_is_module_exact_and_cache_keyed() {
        let source = "__global__ void kernel() {}";
        let control = test_compiler("", "hipcc 7.2");
        let mut candidate = test_compiler("", "hipcc 7.2");
        candidate
            .gfx1151_cumode_modules
            .insert("selected".to_owned());

        assert_eq!(candidate.module_flags("selected"), vec!["-mcumode"]);
        assert!(candidate.module_flags("other").is_empty());
        assert_ne!(
            control.cache_hash("selected", source),
            candidate.cache_hash("selected", source)
        );
        assert_eq!(
            control.cache_hash("other", source),
            candidate.cache_hash("other", source)
        );

        candidate.arch = "gfx1100".to_owned();
        assert!(candidate.module_flags("selected").is_empty());
    }

    #[test]
    fn gfx1100_muse_rm_bt_uses_iterative_ilp_and_is_cache_keyed() {
        let source = "__global__ void kernel() {}";
        let module = "gemm_hfq4g256_residual_wmma_gfx1100_muse_rm_bt";
        let mut gfx1100 = test_compiler("", "hipcc 7.2");
        gfx1100.arch = "gfx1100".to_owned();
        let control = test_compiler("", "hipcc 7.2");

        assert_eq!(
            gfx1100.module_flags(module),
            vec!["-mllvm".to_owned(), "-misched=gcn-iterative-ilp".to_owned(),]
        );
        assert!(gfx1100.module_flags("other").is_empty());
        assert!(control.module_flags(module).is_empty());
        assert_ne!(
            control.cache_hash(module, source),
            gfx1100.cache_hash(module, source)
        );
    }

    #[test]
    fn gfx1201_k1_scheduler_is_module_exact_and_cache_keyed() {
        let source = "__global__ void kernel() {}";
        let module = "gemm_mq4g256v2_residual_mmq_iu4_gfx12_v3";
        let shipping = "gemm_mq4g256v2_residual_mmq_iu4_gfx12_g12r";
        let mut compiler = test_compiler("", "hipcc 7.2");
        compiler.arch = "gfx1201".to_owned();

        assert_eq!(
            compiler.module_flags(module),
            SchedulerProfile::IterativeIlp
                .llvm_args()
                .iter()
                .copied()
                .collect::<Vec<_>>()
        );
        assert_eq!(
            compiler.scheduler_profile_for(module),
            SchedulerProfile::IterativeIlp
        );
        assert!(compiler.module_flags(shipping).is_empty());
        assert!(compiler.module_flags("gemv_mq4g256v2_mq4v2").is_empty());
        assert_ne!(
            compiler.cache_hash(module, source),
            KernelCompiler::hash_parts(
                source,
                "gfx1201",
                "",
                &[],
                "hipcc 7.2",
                SchedulerProfile::Default,
                "hipcc",
                "",
                "",
                "",
            )
        );
        assert_eq!(
            compiler.cache_hash(shipping, source),
            KernelCompiler::hash_parts(
                source,
                "gfx1201",
                "",
                &[],
                "hipcc 7.2",
                SchedulerProfile::Default,
                "hipcc",
                "",
                "",
                "",
            )
        );
    }

    /// Write an executable fake hipcc that copies a canned blob to `-o` path,
    /// or exits nonzero when `fail` is true.
    fn install_fake_hipcc(bin_dir: &Path, canned_blob: &[u8], fail: bool) -> PathBuf {
        std::fs::create_dir_all(bin_dir).unwrap();
        let blob_path = bin_dir.join("canned.hsaco");
        std::fs::write(&blob_path, canned_blob).unwrap();
        let hipcc = bin_dir.join("fake_hipcc");
        let script = if fail {
            "#!/bin/sh\necho 'fake hipcc failure' >&2\nexit 1\n".to_string()
        } else {
            format!(
                "#!/bin/sh\nout=\"\"\nwhile [ $# -gt 0 ]; do\n  if [ \"$1\" = \"-o\" ]; then out=\"$2\"; shift 2; continue; fi\n  shift\ndone\n[ -n \"$out\" ] || exit 0\ncp \"{}\" \"$out\"\n",
                blob_path.display()
            )
        };
        write_executable(&hipcc, &script);
        hipcc
    }

    fn leftover_temps(dir: &Path) -> Vec<String> {
        std::fs::read_dir(dir)
            .map(|rd| {
                rd.filter_map(|e| e.ok())
                    .map(|e| e.file_name().to_string_lossy().into_owned())
                    .filter(|n| n.contains(".tmp"))
                    .collect()
            })
            .unwrap_or_default()
    }

    #[test]
    fn seed_orphan_cold_hash_cannot_certify_stale_hot_blob() {
        // CRITICAL: orphan cold .hash must never be copied beside a stale hot
        // blob and make compile() accept it as current.
        let root = temp_root("seed_orphan_hash");
        let _ = std::fs::remove_dir_all(&root);
        let cold = root.join("cold");
        let hot = root.join("hot");
        std::fs::create_dir_all(&cold).unwrap();
        std::fs::create_dir_all(&hot).unwrap();

        let name = "k";
        let current = "current_hash";
        // Cold has only the current hash (missing blob — repair case).
        std::fs::write(cold.join(format!("{name}.hash")), current).unwrap();
        // Hot has a stale-but-loadable blob with no hash.
        std::fs::write(hot.join(format!("{name}.hsaco")), b"STALE_BLOB").unwrap();

        seed_hot_from_cold(&cold, &hot).unwrap();

        assert!(
            !hot.join(format!("{name}.hash")).exists(),
            "orphan cold hash must not be seeded beside a stale hot blob"
        );
        assert_eq!(
            std::fs::read(hot.join(format!("{name}.hsaco"))).unwrap(),
            b"STALE_BLOB"
        );
        // pair_valid must still reject (no matching hash on hot).
        assert!(!pair_valid(
            &hot.join(format!("{name}.hsaco")),
            &hot.join(format!("{name}.hash")),
            current
        ));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn seed_pair_replaces_mismatched_hot_pair_as_unit() {
        let root = temp_root("seed_pair_replace");
        let _ = std::fs::remove_dir_all(&root);
        let cold = root.join("cold");
        let hot = root.join("hot");
        std::fs::create_dir_all(&cold).unwrap();
        std::fs::create_dir_all(&hot).unwrap();

        let name = "k";
        std::fs::write(cold.join(format!("{name}.hsaco")), b"COLD_BLOB").unwrap();
        std::fs::write(cold.join(format!("{name}.hash")), "cold_hash").unwrap();
        std::fs::write(hot.join(format!("{name}.hsaco")), b"HOT_OLD").unwrap();
        std::fs::write(hot.join(format!("{name}.hash")), "hot_old_hash").unwrap();

        seed_hot_from_cold(&cold, &hot).unwrap();

        assert_eq!(
            std::fs::read(hot.join(format!("{name}.hsaco"))).unwrap(),
            b"COLD_BLOB"
        );
        assert_eq!(
            std::fs::read_to_string(hot.join(format!("{name}.hash")))
                .unwrap()
                .trim(),
            "cold_hash"
        );
        assert!(pair_valid(
            &hot.join(format!("{name}.hsaco")),
            &hot.join(format!("{name}.hash")),
            "cold_hash"
        ));
        assert!(
            leftover_temps(&hot).is_empty(),
            "no temp residue after pair seed: {:?}",
            leftover_temps(&hot)
        );

        // Matching hot pair must not be overwritten.
        std::fs::write(hot.join(format!("{name}.hsaco")), b"HOT_MATCH").unwrap();
        std::fs::write(hot.join(format!("{name}.hash")), "cold_hash").unwrap();
        seed_hot_from_cold(&cold, &hot).unwrap();
        assert_eq!(
            std::fs::read(hot.join(format!("{name}.hsaco"))).unwrap(),
            b"HOT_MATCH",
            "matching hot pair must be preserved"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn empty_or_directory_blob_rejected_without_hipcc_single_and_batch() {
        let root = temp_root("empty_dir_blob");
        let _ = std::fs::remove_dir_all(&root);
        let hot = root.join("hot");
        std::fs::create_dir_all(&hot).unwrap();

        let mut c = test_compiler("", "hipcc 7.2");
        c.cache_dir = hot.clone();
        c.precompiled_dir = Some(hot.clone());
        c.has_hipcc = false;

        let name = "add_inplace";
        let source = "__global__ void add_inplace() {}";
        let src_hash = c.cache_hash(name, source);

        // Empty file with matching hash.
        std::fs::write(hot.join(format!("{name}.hsaco")), b"").unwrap();
        std::fs::write(hot.join(format!("{name}.hash")), &src_hash).unwrap();

        c.compile(name, source).unwrap_err();
        assert!(!c.compiled.contains_key(name));

        // Directory named like a blob with matching hash.
        c.compiled.clear();
        let _ = std::fs::remove_file(hot.join(format!("{name}.hsaco")));
        std::fs::create_dir(hot.join(format!("{name}.hsaco"))).unwrap();
        std::fs::write(hot.join(format!("{name}.hash")), &src_hash).unwrap();

        c.compile(name, source).unwrap_err();

        // Batch path must agree.
        c.compiled.clear();
        c.compile_batch(&[(name, source)]).unwrap_err();
        assert!(!c.compiled.contains_key(name));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn failed_recompile_preserves_pair_when_hot_equals_cold() {
        let root = temp_root("recompile_hot_eq_cold");
        let _ = std::fs::remove_dir_all(&root);
        let shared = root.join("shared");
        std::fs::create_dir_all(&shared).unwrap();
        let hipcc = install_fake_hipcc(&root.join("bin"), b"NEW", true);

        let mut c = test_compiler("", "hipcc 7.2");
        c.cache_dir = shared.clone();
        c.precompiled_dir = Some(shared.clone());
        c.cold_dir = Some(shared.clone());
        c.has_hipcc = true;
        c.hipcc_bin = hipcc;

        let name = "k";
        let source = "__global__ void k() {}";
        let src_hash = c.cache_hash(name, source);
        std::fs::write(shared.join(format!("{name}.hsaco")), b"PRIOR_PAIR").unwrap();
        std::fs::write(shared.join(format!("{name}.hash")), &src_hash).unwrap();

        let err = c.recompile(name, source).unwrap_err();
        assert!(err.to_string().contains("hipcc"), "{err}");

        assert_eq!(
            std::fs::read(shared.join(format!("{name}.hsaco"))).unwrap(),
            b"PRIOR_PAIR",
            "failed recompile must not delete hot==cold blob"
        );
        assert_eq!(
            std::fs::read_to_string(shared.join(format!("{name}.hash")))
                .unwrap()
                .trim(),
            src_hash,
            "failed recompile must not delete hot==cold hash"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn failed_recompile_preserves_pair_when_dirs_aliased() {
        let root = temp_root("recompile_alias");
        let _ = std::fs::remove_dir_all(&root);
        let real = root.join("real");
        std::fs::create_dir_all(&real).unwrap();
        let alias = root.join("alias");
        #[cfg(unix)]
        std::os::unix::fs::symlink(&real, &alias).unwrap();
        #[cfg(not(unix))]
        {
            let _ = std::fs::remove_dir_all(&root);
            return;
        }
        let hipcc = install_fake_hipcc(&root.join("bin"), b"NEW", true);

        let mut c = test_compiler("", "hipcc 7.2");
        c.cache_dir = real.clone();
        c.precompiled_dir = Some(alias.clone());
        c.cold_dir = Some(alias.clone());
        c.has_hipcc = true;
        c.hipcc_bin = hipcc;

        let name = "k";
        let source = "__global__ void k() {}";
        let src_hash = c.cache_hash(name, source);
        std::fs::write(real.join(format!("{name}.hsaco")), b"ALIAS_PRIOR").unwrap();
        std::fs::write(real.join(format!("{name}.hash")), &src_hash).unwrap();

        let _ = c.recompile(name, source).unwrap_err();

        assert_eq!(
            std::fs::read(real.join(format!("{name}.hsaco"))).unwrap(),
            b"ALIAS_PRIOR"
        );
        assert_eq!(
            std::fs::read_to_string(real.join(format!("{name}.hash")))
                .unwrap()
                .trim(),
            src_hash
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn failed_transactional_hipcc_leaves_old_hot_pair_intact() {
        let root = temp_root("tx_hipcc_fail");
        let _ = std::fs::remove_dir_all(&root);
        let hot = root.join("hot");
        std::fs::create_dir_all(&hot).unwrap();
        let hipcc = install_fake_hipcc(&root.join("bin"), b"NEW", true);

        let mut c = test_compiler("", "hipcc 7.2");
        c.cache_dir = hot.clone();
        c.precompiled_dir = None;
        c.cold_dir = None;
        c.has_hipcc = true;
        c.hipcc_bin = hipcc;

        let name = "k";
        let source = "__global__ void k() {}";
        // Prior pair with a different hash so compile must attempt hipcc.
        std::fs::write(hot.join(format!("{name}.hsaco")), b"OLD_HOT").unwrap();
        std::fs::write(hot.join(format!("{name}.hash")), "old_hash").unwrap();

        let err = c.compile(name, source).unwrap_err();
        assert!(err.to_string().contains("hipcc"), "{err}");

        assert_eq!(
            std::fs::read(hot.join(format!("{name}.hsaco"))).unwrap(),
            b"OLD_HOT"
        );
        assert_eq!(
            std::fs::read_to_string(hot.join(format!("{name}.hash")))
                .unwrap()
                .trim(),
            "old_hash"
        );
        assert!(
            leftover_temps(&hot).is_empty(),
            "failed hipcc must clean temps: {:?}",
            leftover_temps(&hot)
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn successful_publish_pair_has_no_temp_residue() {
        let root = temp_root("publish_ok");
        let _ = std::fs::remove_dir_all(&root);
        let dest = root.join("dest");
        let src_dir = root.join("src");
        std::fs::create_dir_all(&dest).unwrap();
        std::fs::create_dir_all(&src_dir).unwrap();

        let name = "k";
        let src_blob = src_dir.join("blob.hsaco");
        std::fs::write(&src_blob, b"FRESH_BLOB").unwrap();
        // Prior pair to replace.
        std::fs::write(dest.join(format!("{name}.hsaco")), b"OLD").unwrap();
        std::fs::write(dest.join(format!("{name}.hash")), "old").unwrap();

        publish_pair(&dest, name, &src_blob, "new_hash", true).unwrap();

        assert_eq!(
            std::fs::read(dest.join(format!("{name}.hsaco"))).unwrap(),
            b"FRESH_BLOB"
        );
        assert_eq!(
            std::fs::read_to_string(dest.join(format!("{name}.hash")))
                .unwrap()
                .trim(),
            "new_hash"
        );
        assert!(pair_valid(
            &dest.join(format!("{name}.hsaco")),
            &dest.join(format!("{name}.hash")),
            "new_hash"
        ));
        assert!(
            leftover_temps(&dest).is_empty(),
            "successful publish must leave no temps: {:?}",
            leftover_temps(&dest)
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn successful_hipcc_publish_yields_matching_pair_no_temps() {
        let root = temp_root("hipcc_publish_ok");
        let _ = std::fs::remove_dir_all(&root);
        let hot = root.join("hot");
        std::fs::create_dir_all(&hot).unwrap();
        let hipcc = install_fake_hipcc(&root.join("bin"), b"COMPILED_OK", false);

        let mut c = test_compiler("", "hipcc 7.2");
        c.cache_dir = hot.clone();
        c.precompiled_dir = None;
        c.cold_dir = None;
        c.has_hipcc = true;
        c.hipcc_bin = hipcc;

        let name = "k";
        let source = "__global__ void k() {}";
        let src_hash = c.cache_hash(name, source);

        // Stale prior pair forces recompile path.
        std::fs::write(hot.join(format!("{name}.hsaco")), b"STALE").unwrap();
        std::fs::write(hot.join(format!("{name}.hash")), "stale").unwrap();

        let path = c.compile(name, source).expect("fake hipcc must succeed");
        // Hot outputs are content-keyed: the blob carries the full cache hash.
        let keyed = hot.join(hot_object_name(name, &src_hash));
        assert_eq!(path, &keyed);
        assert_eq!(std::fs::read(path).unwrap(), b"COMPILED_OK");
        assert_eq!(
            std::fs::read_to_string(hot.join(format!("{name}.{src_hash}.hash")))
                .unwrap()
                .trim(),
            src_hash
        );
        assert!(pair_valid(
            &hot.join(hot_object_name(name, &src_hash)),
            &hot.join(format!("{name}.{src_hash}.hash")),
            &src_hash
        ));
        assert!(
            leftover_temps(&hot).is_empty(),
            "successful hipcc publish must leave no temps: {:?}",
            leftover_temps(&hot)
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn concurrent_compilers_of_one_kernel_compile_once_and_all_succeed() {
        // Expert-parallel ranks are separate compilers in one process sharing
        // one cache root; all of them miss the same kernel at once.
        let root = temp_root("hipcc_publish_concurrent");
        let _ = std::fs::remove_dir_all(&root);
        let hot = root.join("hot");
        let bin = root.join("bin");
        std::fs::create_dir_all(&hot).unwrap();
        std::fs::create_dir_all(&bin).unwrap();
        let calls = root.join("calls");
        let hipcc = bin.join("slow_hipcc");
        write_executable(
            &hipcc,
            &format!(
                "#!/bin/sh\nout=\"\"\nwhile [ $# -gt 0 ]; do\n  if [ \"$1\" = \"-o\" ]; then out=\"$2\"; shift 2; continue; fi\n  shift\ndone\n[ -n \"$out\" ] || exit 0\necho x >> \"{}\"\nsleep 0.3\nprintf COMPILED > \"$out\"\n",
                calls.display()
            ),
        );
        let ranks = 4;
        let start = Arc::new(std::sync::Barrier::new(ranks));
        let results = (0..ranks)
            .map(|_| {
                let (hot, hipcc, start) = (hot.clone(), hipcc.clone(), Arc::clone(&start));
                thread::spawn(move || {
                    let mut c = test_compiler("", "hipcc 7.2");
                    c.cache_dir = hot;
                    c.has_hipcc = true;
                    c.hipcc_bin = hipcc;
                    start.wait();
                    c.compile("k", "__global__ void k() {}")
                        .map(Path::to_path_buf)
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|worker| worker.join().unwrap())
            .collect::<Vec<_>>();
        for result in &results {
            let path = result
                .as_ref()
                .expect("every concurrent compile must succeed");
            assert_eq!(std::fs::read(path).unwrap(), b"COMPILED");
        }
        assert_eq!(std::fs::read_to_string(&calls).unwrap().lines().count(), 1);
        assert!(
            leftover_temps(&hot).is_empty(),
            "{:?}",
            leftover_temps(&hot)
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn packaging_hash_matches_without_a_local_compiler() {
        let name = "packaged_kernel";
        let source = "__global__ void packaged_kernel() {}";
        let arch = "gfx1201";

        // Builder has a real toolchain, but packaging must use empty id.
        let mut builder = test_compiler("", "hipcc 7.2");
        builder.arch = arch.to_string();
        let packaging_via_instance = builder.packaging_hash(name, source);
        let packaging_via_static = KernelCompiler::packaging_hash_for(arch, name, source, "");
        assert_eq!(
            packaging_via_instance, packaging_via_static,
            "instance and static packaging hashes must agree (same hash_parts)"
        );

        // Compiler-free runtime computes with empty toolchain_id.
        let mut runtime = test_compiler("", "");
        runtime.arch = arch.to_string();
        let runtime_hash = runtime.cache_hash(name, source);
        assert_eq!(
            packaging_via_instance, runtime_hash,
            "packaging hash must equal what a hipcc-free runtime computes"
        );
        // And must differ from a builder's normal cache_hash (which folds in toolchain).
        let builder_hash = builder.cache_hash(name, source);
        assert_ne!(
            packaging_via_instance, builder_hash,
            "packaging (empty toolchain) must differ from normal cache hash"
        );
    }

    #[test]
    fn static_jit_cache_key_matches_the_instance_key_under_its_toolchain() {
        let name = "keyed_kernel";
        let source = "__global__ void keyed_kernel() {}";
        for toolchain in ["", "HIP version: 7.2.0-test"] {
            let compiler = test_compiler("-O3", toolchain);
            assert_eq!(
                KernelCompiler::jit_cache_key_for("gfx1151", name, source, "-O3", toolchain),
                compiler.jit_cache_key(name, source),
                "toolchain `{toolchain}`"
            );
        }
        assert_ne!(
            KernelCompiler::jit_cache_key_for("gfx1151", name, source, "-O3", "a"),
            KernelCompiler::jit_cache_key_for("gfx1151", name, source, "-O3", "b")
        );
    }
    // Exercise both public lookup paths with separate instances so an earlier
    // successful lookup cannot hide a subsequent batch lookup.
    fn prebuilt_gate_compiler(root: &Path, with_hipcc: bool) -> KernelCompiler {
        let mut compiler = test_compiler("", "");
        compiler.arch = "gfx1201".to_owned();
        compiler.cache_dir = root.join("hot");
        std::fs::create_dir_all(&compiler.cache_dir).unwrap();
        let cold = root.join("cold");
        std::fs::create_dir_all(&cold).unwrap();
        compiler.precompiled_dir = Some(cold.clone());
        compiler.cold_dir = Some(cold);
        compiler.has_hipcc = with_hipcc;
        if with_hipcc {
            compiler.toolchain_id = "hipcc 7.2".to_owned();
            compiler.hipcc_bin = install_fake_hipcc(&root.join("bin"), b"FRESH", false);
        }
        compiler
    }

    #[test]
    fn prebuilt_gate_missing_or_wrong_hash_rejected() {
        for hash in [None, Some("wrong-key")] {
            let root = temp_root("gate_bad_hash");
            let name = "gate";
            let source = "__global__ void gate() {}";
            let cold = root.join("cold");
            install_pack(&root, name, source, &[name]);
            let single = prebuilt_gate_compiler(&root, false);
            let hash_path = cold.join("gate.hash");
            match hash {
                None => {
                    std::fs::remove_file(&hash_path).unwrap();
                }
                Some(bad) => {
                    std::fs::write(&hash_path, bad).unwrap();
                }
            }
            let before = snapshot_dir(&cold);
            for (batch, mut compiler) in [single, prebuilt_gate_compiler(&root, false)]
                .into_iter()
                .enumerate()
            {
                let err = if batch == 0 {
                    compiler.compile(name, source).unwrap_err()
                } else {
                    compiler.compile_batch(&[(name, source)]).unwrap_err()
                };
                assert!(err.to_string().contains("pair missing or stale"), "{err}");
                assert!(!compiler.compiled.contains_key(name));
            }
            assert_eq!(
                snapshot_dir(&cold),
                before,
                "a rejected packaged object must not be touched"
            );
            let _ = std::fs::remove_dir_all(root);
        }
    }

    #[test]
    fn prebuilt_gate_truncated_to_empty_and_legacy_without_hash_rejected() {
        for legacy in [false, true] {
            let root = temp_root("gate_empty_or_legacy");
            let name = "gate";
            let source = "__global__ void gate() {}";
            let single = prebuilt_gate_compiler(&root, false);
            let dir = if legacy {
                root.join("hot")
            } else {
                root.join("cold")
            };
            let object = dir.join("gate.hsaco");
            std::fs::write(&object, b"PREBUILT").unwrap();
            if legacy {
                // A legacy hot entry without its sidecar is not content-keyed.
            } else {
                std::fs::write(dir.join("gate.hash"), single.cache_hash(name, source)).unwrap();
                // Simulate an interrupted/truncated copy of a formerly valid pair.
                std::fs::write(&object, b"").unwrap();
            }
            for (batch, mut compiler) in [single, prebuilt_gate_compiler(&root, false)]
                .into_iter()
                .enumerate()
            {
                if batch == 0 {
                    compiler.compile(name, source).unwrap_err();
                } else {
                    compiler.compile_batch(&[(name, source)]).unwrap_err();
                }
                assert!(!compiler.compiled.contains_key(name));
            }
            let _ = std::fs::remove_dir_all(root);
        }
    }

    #[test]
    fn prebuilt_gate_bad_cold_falls_through_to_hipcc() {
        for batch in [false, true] {
            let root = temp_root("gate_recompile");
            let name = "gate";
            let source = "__global__ void gate() {}";
            let mut compiler = prebuilt_gate_compiler(&root, true);
            let old = root.join("cold/gate.hsaco");
            std::fs::write(&old, b"STALE").unwrap();
            std::fs::write(root.join("cold/gate.hash"), "wrong-key").unwrap();
            let before = snapshot_dir(&root.join("cold"));
            let key = compiler.cache_hash(name, source);
            if batch {
                compiler.compile_batch(&[(name, source)]).unwrap();
            } else {
                compiler.compile(name, source).unwrap();
            }
            let hot = root.join("hot").join(hot_object_name(name, &key));
            assert_eq!(compiler.compiled[name], hot);
            assert_eq!(std::fs::read(&hot).unwrap(), b"FRESH");
            assert_eq!(std::fs::read(&old).unwrap(), b"STALE");
            assert_eq!(
                snapshot_dir(&root.join("cold")),
                before,
                "a rejected packaged object must be rebuilt into hot, not rewritten in the pack"
            );
            let _ = std::fs::remove_dir_all(root);
        }
    }

    #[test]
    fn stale_indexed_cold_cannot_fall_through_to_hot_without_compiler() {
        for batch in [false, true] {
            let root = temp_root("gate_hot_hit");
            let name = "gate";
            let source = "__global__ void gate() {}";
            install_pack(&root, name, source, &[name]);
            let mut compiler = prebuilt_gate_compiler(&root, false);
            std::fs::write(root.join("cold/gate.hsaco"), b"CORRUPTED").unwrap();
            let before = snapshot_dir(&root.join("cold"));
            let key = compiler.cache_hash(name, source);
            let hot = root.join("hot").join(hot_object_name(name, &key));
            std::fs::write(&hot, b"HOT_VALID").unwrap();
            if batch {
                compiler.compile_batch(&[(name, source)]).unwrap_err();
            } else {
                compiler.compile(name, source).unwrap_err();
            }
            assert!(!compiler.compiled.contains_key(name));
            assert_eq!(std::fs::read(&hot).unwrap(), b"HOT_VALID");
            assert_eq!(snapshot_dir(&root.join("cold")), before);
            let _ = std::fs::remove_dir_all(root);
        }
    }

    #[test]
    fn precompile_indexed_pair_is_accepted_without_compiler_for_both_lookups() {
        let root = temp_root("indexed_precompile");
        let mut producer = prebuilt_gate_compiler(&root, true);
        let source = "__global__ void rmsnorm_f32() {}";
        let name = "rmsnorm";
        let symbol = "rmsnorm_f32";
        let hot_key = producer.cache_hash(name, source);
        let portable_key = producer.packaging_hash(name, source);
        assert_ne!(hot_key, portable_key);
        let cold = root.join("cold");
        producer
            .pack_to(name, source, &[symbol.to_owned()], &cold)
            .unwrap();
        let object = cold.join("rmsnorm.hsaco");
        assert!(pair_valid(
            &object,
            &cold.join("rmsnorm.hash"),
            &portable_key
        ));
        let index: PackIndex =
            serde_json::from_slice(&std::fs::read(cold.join("rmsnorm.index.json")).unwrap())
                .unwrap();
        assert_eq!(index.toolchain_id, "hipcc 7.2");
        assert_eq!(index.object_sha256, sha256_hex(b"FRESH"));
        assert_eq!(index.symbols, [symbol]);

        for batch in [false, true] {
            let mut consumer = prebuilt_gate_compiler(&root, false);
            if batch {
                consumer
                    .compile_batch_for_symbols(&[(name, source, symbol)])
                    .unwrap();
                assert_eq!(consumer.compiled[name], object);
            } else {
                assert_eq!(
                    consumer.compile_for_symbol(name, source, symbol).unwrap(),
                    object
                );
            }
        }
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn indexed_pack_preserves_all_symbols_in_shared_module() {
        let root = temp_root("shared_module_symbols");
        let source = "__global__ void a() {} __global__ void b() {}";
        install_pack(&root, "shared", source, &["a", "b"]);
        let mut consumer = prebuilt_gate_compiler(&root, false);
        assert!(consumer.compile_for_symbol("shared", source, "a").is_ok());
        assert!(consumer.compile_for_symbol("shared", source, "b").is_ok());
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn gfx11_residual_mmq_pack_admits_every_fallback_symbol() {
        let root = temp_root("residual_mmq_fallback");
        for arch in ["gfx1100", "gfx1151"] {
            let extra_flags = "-DIU4_A4_CANDIDATES=2";
            let entry =
                crate::kernel_registry::lookup(arch, "gemm_mq4g256v2_residual_mmq", extra_flags)
                    .unwrap();
            let compiler = test_compiler(extra_flags, "hipcc 7.16");
            let dir = root.join(arch);
            std::fs::create_dir_all(&dir).unwrap();
            let object = dir.join(format!("{}.hsaco", entry.module));
            std::fs::write(&object, b"INDEX ADMISSION TEST").unwrap();
            let symbols = entry
                .symbols
                .iter()
                .map(|symbol| (*symbol).to_owned())
                .collect();
            let mut compiler = compiler;
            compiler.arch = arch.to_owned();
            let index = compiler
                .pack_index(entry.module, entry.source(), symbols, &object)
                .unwrap();
            std::fs::write(
                dir.join(format!("{}.hash", entry.module)),
                &index.packaging_key,
            )
            .unwrap();
            publish_index(&dir, &index).unwrap();
            for symbol in entry.symbols {
                assert_eq!(
                    compiler
                        .indexed_object(&dir, entry.module, entry.source(), symbol)
                        .unwrap(),
                    Some(object.clone()),
                    "{arch}: {symbol}",
                );
            }
        }
        let _ = std::fs::remove_dir_all(root);
    }

    /// The sealed Hold 1 / j1778 gfx1100 `tensor_ops` index omitted nine
    /// supported Q8 exports. The old inventory is rejected naming the symbol;
    /// the repaired per-arch inventory is accepted for every supported symbol.
    #[test]
    fn indexed_package_names_unindexed_symbol_and_accepts_repaired_arch_inventory() {
        const SEALED: &str =
            include_str!("../tests/fixtures/pack-closure/tensor_ops-gfx1100-j1778.symbols.txt");
        const REPAIRED: [&str; 9] = [
            "gated_delta_step_halves_state128_persistent256_canon_q8",
            "gated_delta_step_halves_state128_persistent256_canon_q8ef",
            "indexed_attention_attention_q8",
            "indexed_attention_attention_q8_batched",
            "indexed_attention_attention_q8_batched_hg4",
            "indexed_attention_attention_q8_batched_serial",
            "indexed_attention_attention_q8_serial",
            "indexed_attention_cache_append_q8_batched",
            "indexed_attention_decode_prologue_q8",
        ];
        let sealed: std::collections::BTreeSet<&str> = SEALED
            .lines()
            .filter_map(|line| line.strip_prefix("index "))
            .collect();
        let root = temp_root("sealed_index_closure");
        for arch in ["gfx1100", "gfx1151", "gfx1201"] {
            let entry = crate::kernel_registry::lookup(arch, "tensor_ops", "").unwrap();
            let old: Vec<&str> = entry
                .symbols
                .iter()
                .copied()
                .filter(|s| !REPAIRED.contains(s))
                .collect();
            if arch == "gfx1100" {
                // Keep the sealed inventory unchanged. The later HC x8
                // export is gfx1201-only and does not alter gfx11 exports; the
                // q8 hg4 low-LDS twin, the rope table and the BF16-rounding
                // region copy are later gfx11 exports the sealed object predates.
                assert_eq!(
                    old.iter()
                        .copied()
                        .collect::<std::collections::BTreeSet<_>>(),
                    sealed
                        .iter()
                        .copied()
                        .chain([
                            "copy_regions_bf16_f32",
                            "indexed_attention_attention_q8_batched_hg4_lite",
                            "indexed_attention_rope_table_f32",
                        ])
                        .collect::<std::collections::BTreeSet<_>>()
                );
            }
            let mut compiler = test_compiler("", "hipcc 7.16");
            compiler.arch = arch.to_owned();
            let dir = root.join(arch);
            std::fs::create_dir_all(&dir).unwrap();
            let object = dir.join("tensor_ops.hsaco");
            std::fs::write(&object, b"INDEX CLOSURE TEST").unwrap();
            let publish = |symbols: &[&str]| {
                let symbols = symbols.iter().map(|s| (*s).to_owned()).collect();
                let index = compiler
                    .pack_index(entry.module, entry.source(), symbols, &object)
                    .unwrap();
                std::fs::write(dir.join("tensor_ops.hash"), &index.packaging_key).unwrap();
                publish_index(&dir, &index).unwrap();
            };
            let load =
                |symbol: &str| compiler.indexed_object(&dir, entry.module, entry.source(), symbol);

            publish(&old);
            for symbol in &old {
                assert_eq!(
                    load(symbol).unwrap(),
                    Some(object.clone()),
                    "{arch}: {symbol}"
                );
            }
            for symbol in REPAIRED {
                let error = load(symbol).unwrap_err();
                assert!(
                    error.contains("symbol not in the module index"),
                    "{arch}: {error}"
                );
                assert!(error.contains(symbol), "{arch}: {error}");
                assert!(
                    !error.contains("source sha256") && !error.contains("flags differ"),
                    "{arch}: {error}"
                );
            }

            publish(entry.symbols);
            for symbol in entry.symbols {
                assert_eq!(
                    load(symbol).unwrap(),
                    Some(object.clone()),
                    "{arch}: {symbol}"
                );
            }
        }
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn indexed_package_rejects_wrong_object_symbol_source_and_identity() {
        let root = temp_root("indexed_negative");
        let source = "__global__ void rmsnorm_f32() {}";
        let name = "rmsnorm";
        let symbol = "rmsnorm_f32";
        install_pack(&root, name, source, &[symbol]);
        let cold = root.join("cold");
        let object = cold.join("rmsnorm.hsaco");
        let index_path = cold.join("rmsnorm.index.json");
        let original = std::fs::read(&index_path).unwrap();

        for field in [
            "version",
            "module",
            "symbols",
            "arch",
            "source_sha256",
            "flags",
            "scheduler_profile",
            "cache_abi",
            "packaging_key",
            "object_sha256",
            "toolchain_id",
            "toolchain_sha256",
        ] {
            let mut mutated: serde_json::Value = serde_json::from_slice(&original).unwrap();
            mutated[field] = match field {
                "version" => serde_json::json!(PACK_INDEX_VERSION + 1),
                "symbols" => serde_json::json!(["other_symbol"]),
                "flags" => serde_json::json!(["-O0"]),
                "cache_abi" => serde_json::json!(0),
                _ => serde_json::json!("wrong"),
            };
            std::fs::write(&index_path, serde_json::to_vec(&mutated).unwrap()).unwrap();
            let mut consumer = prebuilt_gate_compiler(&root, false);
            let err = consumer
                .compile_for_symbol(name, source, symbol)
                .unwrap_err();
            assert!(
                err.to_string().contains("packaged object rejected"),
                "{field}: {err}"
            );
        }
        std::fs::write(&index_path, &original).unwrap();
        let mut consumer = prebuilt_gate_compiler(&root, false);
        assert!(consumer
            .compile_for_symbol(name, source, "other_symbol")
            .is_err());
        assert!(consumer
            .compile_for_symbol(name, "__global__ void changed() {}", symbol)
            .is_err());
        std::fs::write(&object, b"CORRUPTED").unwrap();
        let mut consumer = prebuilt_gate_compiler(&root, false);
        assert!(consumer
            .compile_batch_for_symbols(&[(name, source, symbol)])
            .unwrap_err()
            .to_string()
            .contains("SHA-256"));
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn indexed_package_from_another_compiler_build_is_rebuilt_not_loaded() {
        let root = temp_root("indexed_foreign_toolchain");
        let (name, source, symbol) = ("rmsnorm", "__global__ void rmsnorm_f32() {}", "rmsnorm_f32");
        install_pack(&root, name, source, &[symbol]);
        let cold = root.join("cold");
        assert_eq!(std::fs::read(cold.join("rmsnorm.hsaco")).unwrap(), b"FRESH");
        let before = snapshot_dir(&cold);

        // The installed index is intact, but this machine's compiler is a
        // different build: the object must not load, it must be rebuilt.
        let mut consumer = prebuilt_gate_compiler(&root, true);
        consumer.toolchain_id = "hipcc 9.9".to_owned();
        consumer.hipcc_bin = install_fake_hipcc(&root.join("local-bin"), b"LOCAL", false);
        let loaded = consumer
            .compile_for_symbol(name, source, symbol)
            .unwrap()
            .to_path_buf();
        assert_eq!(std::fs::read(&loaded).unwrap(), b"LOCAL");
        assert_ne!(loaded, cold.join("rmsnorm.hsaco"));
        assert!(
            loaded.starts_with(root.join("hot")),
            "the rebuilt object must land in the hot cache: {}",
            loaded.display()
        );
        let index: PackIndex =
            serde_json::from_slice(&std::fs::read(cold.join("rmsnorm.index.json")).unwrap())
                .unwrap();
        assert_eq!(index.toolchain_id, "hipcc 7.2");
        assert_eq!(std::fs::read(cold.join("rmsnorm.hsaco")).unwrap(), b"FRESH");
        assert_eq!(snapshot_dir(&cold), before);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn pack_verification_requires_exact_registry_one_toolchain_and_no_strays() {
        use crate::kernel_registry::KernelEntry;
        let root = temp_root("pack_verify");
        let mut producer = prebuilt_gate_compiler(&root, true);
        // Minimal AMDGPU HSA ELF header: OS/ABI 64, ABI version 4 (code object v6).
        let mut elf = b"\x7fELF\x02\x01\x01\x40\x04".to_vec();
        elf.resize(64, 0);
        producer.hipcc_bin = install_fake_hipcc(&root.join("elf-bin"), &elf, false);
        let entries = vec![
            KernelEntry {
                arch: "gfx1201",
                module: "alpha",
                symbols: &["alpha_f32"],
                source: "__global__ void alpha_f32() {}".into(),
                flags: Vec::new(),
                scheduler_profile: None,
            },
            KernelEntry {
                arch: "gfx1201",
                module: "beta",
                symbols: &["beta_a", "beta_b"],
                source: "__global__ void beta_a() {} __global__ void beta_b() {}".into(),
                flags: Vec::new(),
                scheduler_profile: None,
            },
        ];
        let pack = root.join("pack").join("gfx1201");
        for entry in &entries {
            let symbols = entry
                .symbols
                .iter()
                .map(|s| (*s).to_owned())
                .collect::<Vec<_>>();
            producer
                .pack_to(entry.module, entry.source(), &symbols, &pack)
                .unwrap();
        }
        let verify = |local: Option<&str>| {
            crate::kernel_pack::verify_entries(&entries, "gfx1201", "", &pack, local)
        };
        let verified = verify(None).unwrap();
        assert_eq!(verified.modules, 2);
        assert_eq!(verified.toolchain_id, "hipcc 7.2");
        assert_eq!(verified.code_object_version, 6);
        assert_eq!(verified.radiowave_certified, 0);
        // A shipped sidecar that does not certify the object is a broken pack.
        let sidecar = pack.join("alpha.radiowave.json");
        std::fs::write(&sidecar, "{}").unwrap();
        assert!(verify(None).unwrap_err().contains("alpha.radiowave.json"));
        std::fs::remove_file(&sidecar).unwrap();
        // A cache sidecar that certifies the object ships, normalized so packs
        // stay byte-reproducible.
        let cached = root.join("alpha.cache.hsaco");
        std::fs::copy(pack.join("alpha.hsaco"), &cached).unwrap();
        let digest = sha2::Sha256::digest(std::fs::read(&cached).unwrap());
        let manifest = radiowave::CompileManifest {
            schema_version: 5,
            compiler: "radiowave".to_owned(),
            generated_unix_seconds: 1_795_000_000,
            source: "/tmp/build-xyz/alpha.0123.hip".into(),
            output: "/tmp/build-xyz/alpha.0123.hsaco".into(),
            arch: "gfx1201".to_owned(),
            wavefront: radiowave::Wavefront::Wave32,
            scheduler_profile: SchedulerProfile::Default,
            hipcc: "hipcc".into(),
            hipcc_version: "test".to_owned(),
            command: Vec::new(),
            source_sha256: "source".to_owned(),
            support_header_sha256: "header".to_owned(),
            peacemaker: None,
            output_sha256: digest.iter().map(|b| format!("{b:02x}")).collect(),
            inspection: Some(radiowave::CodeObjectInspection {
                bundle_target: "hipv4-amdgcn-amd-amdhsa--gfx1201".to_owned(),
                identity: None,
                kernels: vec![radiowave::KernelReport {
                    name: "alpha_f32".to_owned(),
                    ..Default::default()
                }],
            }),
        };
        std::fs::write(
            cached.with_extension("radiowave.json"),
            serde_json::to_string(&manifest).unwrap(),
        )
        .unwrap();
        producer
            .publish_package(
                "alpha",
                entries[0].source(),
                &["alpha_f32".to_owned()],
                &cached,
                &pack,
            )
            .unwrap();
        assert_eq!(verify(None).unwrap().radiowave_certified, 1);
        let shipped: radiowave::CompileManifest =
            serde_json::from_slice(&std::fs::read(&sidecar).unwrap()).unwrap();
        assert_eq!(shipped.generated_unix_seconds, 0);
        assert_eq!(shipped.output, Path::new("alpha.hsaco"));
        assert_eq!(shipped.source, Path::new("alpha.hip"));
        std::fs::remove_file(&sidecar).unwrap();
        assert!(verify(Some("hipcc 7.2")).is_ok());
        // A different local compiler would reject every object at load time.
        assert!(verify(Some("hipcc 9.9"))
            .unwrap_err()
            .contains("toolchain mismatch"));

        // An unindexed pair would be seeded into the hot cache unchecked.
        std::fs::write(pack.join("stray.hsaco"), &elf).unwrap();
        assert!(verify(None).unwrap_err().contains("not part of"));
        std::fs::remove_file(pack.join("stray.hsaco")).unwrap();

        let beta_index = std::fs::read(pack.join("beta.index.json")).unwrap();
        std::fs::remove_file(pack.join("beta.index.json")).unwrap();
        assert!(verify(None).unwrap_err().contains("index missing"));
        std::fs::write(pack.join("beta.index.json"), &beta_index).unwrap();
        assert!(verify(None).is_ok());
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    #[cfg(unix)]
    fn bounded_batch_identity_exports_hits_and_limit() {
        use std::os::unix::fs::PermissionsExt;
        let root = temp_root("bounded_batch");
        for arch in ["gfx1100", "gfx1151", "gfx1201"] {
            let mut expected = None;
            for jobs in [1, 3] {
                let arm = root.join(format!("{arch}-jobs{jobs}"));
                let mut compiler = prebuilt_gate_compiler(&arm, true);
                compiler.arch = arch.to_owned();
                let inner = std::env::var_os("HIPFIRE_TEST_REAL_HIPCC")
                    .map(PathBuf::from)
                    .unwrap_or_else(|| compiler.hipcc_bin.clone());
                let log = arm.join("events");
                let wrapper = arm.join("timed-hipcc");
                write_executable(&wrapper, &format!(
                "#!/bin/sh\ncase \" $* \" in *' -o '*) ;; *) exec '{}' \"$@\" ;; esac\nprintf 'start %s %s\\n' \"$(date +%s%N)\" \"$$\" >> '{}'\n'{}' \"$@\"\nstatus=$?\nprintf 'end %s %s\\n' \"$(date +%s%N)\" \"$$\" >> '{}'\nexit \"$status\"\n",
                inner.display(), log.display(), inner.display(), log.display()));
                compiler.hipcc_bin = wrapper;
                let sources = [
                "extern \"C\" __global__ void first() {} extern \"C\" __global__ void second() {}",
                "extern \"C\" __global__ void third() {}",
                "extern \"C\" __global__ void fourth() {}",
            ];
                let requests = [
                    ("alpha", sources[0], "first"),
                    ("alpha", sources[0], "second"),
                    ("alpha", sources[0], "first"),
                    ("alias", sources[0], "second"),
                    ("beta", sources[1], "third"),
                    ("gamma", sources[2], "fourth"),
                ];
                // Exercise the public registry contract as well as tuple preparation.
                let recipe = KernelCompiler::recipe_for_source(arch, "alpha", sources[0], "");
                let entry = crate::kernel_registry::KernelEntry {
                    arch,
                    module: "alpha",
                    symbols: &["first", "second"],
                    source: std::borrow::Cow::Borrowed(sources[0]),
                    flags: recipe.flags,
                    scheduler_profile: recipe.scheduler_profile,
                };
                let empty = compiler.begin_batch(vec![entry], 0);
                assert!(empty.is_err());
                let entries = [
                    ("alpha", sources[0], &["first", "second", "first"][..]),
                    ("alias", sources[0], &["second"][..]),
                    ("beta", sources[1], &["third"][..]),
                    ("gamma", sources[2], &["fourth"][..]),
                ]
                .into_iter()
                .map(|(module, source, symbols)| {
                    let recipe = KernelCompiler::recipe_for_source(arch, module, source, "");
                    crate::kernel_registry::KernelEntry {
                        arch,
                        module,
                        symbols,
                        source: std::borrow::Cow::Borrowed(source),
                        flags: recipe.flags,
                        scheduler_profile: recipe.scheduler_profile,
                    }
                })
                .collect();
                let batch = compiler.begin_batch(entries, jobs).unwrap();
                assert_eq!(batch.handles.len(), jobs);
                compiler.finish_batch(batch).unwrap();
                let mut events = std::fs::read_to_string(&log)
                    .unwrap()
                    .lines()
                    .map(|line| {
                        let parts = line.split_whitespace().collect::<Vec<_>>();
                        (parts[1].parse::<u64>().unwrap(), parts[0] == "start")
                    })
                    .collect::<Vec<_>>();
                events.sort_by_key(|event| event.0);
                assert_eq!(events.iter().filter(|event| event.1).count(), 3);
                let mut active = 0;
                for (_, start) in events {
                    if start {
                        active += 1;
                    } else {
                        active -= 1;
                    }
                    assert!(active <= jobs);
                }
                assert_eq!(active, 0);
                let mut identities = Vec::new();
                for (module, source) in [
                    ("alpha", sources[0]),
                    ("alias", sources[0]),
                    ("beta", sources[1]),
                    ("gamma", sources[2]),
                ] {
                    let key = compiler.cache_hash(module, source);
                    let hot = arm.join("hot");
                    identities
                        .push(std::fs::read(hot.join(hot_object_name(module, &key))).unwrap());
                    identities
                        .push(std::fs::read(hot.join(format!("{module}.{key}.hash"))).unwrap());
                }
                if let Some(expected) = &expected {
                    assert_eq!(&identities, expected);
                } else {
                    expected = Some(identities);
                }
                assert!(
                    snapshot_dir(&arm.join("cold")).is_empty(),
                    "the batch must not write under the installed pack dir"
                );
                if std::env::var_os("HIPFIRE_TEST_REAL_HIPCC").is_some() {
                    for &(module, _, symbol) in &requests {
                        let object = &compiler.compiled[module];
                        let code = std::fs::read(object).unwrap();
                        let manifest =
                            std::fs::read_to_string(object.with_extension("radiowave.json"))
                                .unwrap();
                        let certification =
                            CodeObjectCertification::from_json(&code, &manifest).unwrap();
                        assert!(
                            certification.kernel(symbol).is_some(),
                            "missing export {symbol}"
                        );
                    }
                }
                let before = std::fs::read(&log).unwrap();
                let batch = compiler.prepare_batch(&requests, jobs).unwrap();
                assert!(batch.handles.is_empty());
                compiler.finish_batch(batch).unwrap();
                assert_eq!(std::fs::read(&log).unwrap(), before);
                eprintln!("{arch}: jobs={jobs}, compiler starts=3, aliases=4, hot objects/hash identical, installed pack untouched, hot-hit starts=0");
            }
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn batch_joins_all_handles_on_error_panic_and_drop() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        for finish in [false, true] {
            let joined = Arc::new(AtomicUsize::new(0));
            let mut handles = vec![thread::spawn(|| -> Vec<CompletedJob> {
                panic!("test worker");
            })];
            for _ in 0..3 {
                let joined = Arc::clone(&joined);
                handles.push(thread::spawn(move || {
                    thread::sleep(std::time::Duration::from_millis(20));
                    joined.fetch_add(1, Ordering::SeqCst);
                    vec![CompletedJob {
                        job: PreparedJob {
                            source: String::new(),
                            module_flags: vec![],
                            modules: vec![],
                        },
                        result: Err(hip_bridge::HipError::new(0, "test compile failure")),
                    }]
                }));
            }
            let batch = KernelBatch { handles };
            if finish {
                assert!(test_compiler("", "").finish_batch(batch).is_err());
            } else {
                drop(batch);
            }
            assert_eq!(joined.load(Ordering::SeqCst), 3);
        }
    }

    #[test]
    fn batch_refuses_zero_jobs_and_conflicting_recipes() {
        let mut compiler = test_compiler("", "");
        assert!(compiler.prepare_batch(&[], 0).is_err());
        assert!(compiler
            .prepare_batch(&[("one", "first", "one"), ("one", "second", "two")], 2)
            .is_err());
        assert!(compiler.compiled.is_empty());
    }

    #[test]
    fn jit_miss_and_recompile_write_hot_only() {
        for batch in [false, true] {
            let root = temp_root("jit_miss_hot_only");
            let (name, source) = ("gate", "__global__ void gate() {}");
            // The installed pack holds only an unrelated module: `gate` misses.
            install_pack(&root, "other", "__global__ void other() {}", &["other"]);
            let cold = root.join("cold");
            let before = snapshot_dir(&cold);
            assert!(!before.is_empty());

            let mut compiler = prebuilt_gate_compiler(&root, true);
            let key = compiler.cache_hash(name, source);
            let hot = root.join("hot").join(hot_object_name(name, &key));
            if batch {
                compiler.compile_batch(&[(name, source)]).unwrap();
            } else {
                compiler.compile(name, source).unwrap();
            }
            assert_eq!(compiler.compiled[name], hot);
            assert_eq!(std::fs::read(&hot).unwrap(), b"FRESH");
            assert_eq!(
                snapshot_dir(&cold),
                before,
                "a JIT miss must not write under the installed pack (batch={batch})"
            );

            // A driver-rejected image recompiles into hot as well.
            assert_eq!(compiler.recompile(name, source).unwrap(), hot);
            assert_eq!(snapshot_dir(&cold), before);
            let _ = std::fs::remove_dir_all(root);
        }
    }

    #[test]
    fn rejected_packaged_object_is_rebuilt_into_hot_and_pack_is_untouched() {
        let (name, symbol) = ("rmsnorm", "rmsnorm_f32");
        let source = "__global__ void rmsnorm_f32() {}";
        // (label, source offered, symbol requested, corrupt the packaged blob)
        let cases = [
            (
                "stale index",
                "__global__ void rmsnorm_f32() { /* changed */ }",
                symbol,
                false,
            ),
            ("missing symbol", source, "other_symbol", false),
            ("corrupt object", source, symbol, true),
        ];
        for (label, offered, wanted, corrupt) in cases {
            for batch in [false, true] {
                let root = temp_root("rejected_pack_hot_only");
                install_pack(&root, name, source, &[symbol]);
                let cold = root.join("cold");
                if corrupt {
                    std::fs::write(cold.join("rmsnorm.hsaco"), b"CORRUPTED").unwrap();
                }
                let before = snapshot_dir(&cold);

                let mut compiler = prebuilt_gate_compiler(&root, true);
                let key = compiler.cache_hash(name, offered);
                let hot = root.join("hot").join(hot_object_name(name, &key));
                if batch {
                    compiler
                        .compile_batch_for_symbols(&[(name, offered, wanted)])
                        .unwrap();
                } else {
                    compiler.compile_for_symbol(name, offered, wanted).unwrap();
                }
                assert_eq!(compiler.compiled[name], hot, "{label} batch={batch}");
                assert_eq!(std::fs::read(&hot).unwrap(), b"FRESH", "{label}");
                assert_eq!(
                    snapshot_dir(&cold),
                    before,
                    "{label} batch={batch}: the installed pack must stay byte-identical"
                );

                // A fresh process keeps rejecting the pack and reuses the hot object.
                let mut next = prebuilt_gate_compiler(&root, true);
                assert_eq!(
                    next.compile_for_symbol(name, offered, wanted).unwrap(),
                    hot,
                    "{label}"
                );
                assert_eq!(snapshot_dir(&cold), before, "{label}");
                let _ = std::fs::remove_dir_all(root);
            }
        }
    }
}
