// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! The digest of everything a local hipcc resolves for a compile except the source itself
//! ([`crate::exactness_toolchain`], item 3 of the identity).
//!
//! `hipcc --version` names the HIP version, not the files behind the compiler: the same
//! version line, build and argv produced different `tensor_ops` bytes on two machines because one
//! resolved `hip/hip_runtime.h` from `/usr/include/hip` (a distro `libamdhip64-dev`) ahead of the
//! ROCm root. The digest therefore covers what the driver and preprocessor actually did for a
//! probe compile with the runtime's own argv:
//!
//! - the first two `--version` lines (HIP version, clang build with its commit);
//! - the driver's job lines (`-###`), minus the output and scratch paths and the temp names the
//!   driver invents, so a `CPATH`, `HIPCC_COMPILE_FLAGS_APPEND`, `--rocm-path` or any other
//!   input that reaches the argv is in;
//! - the content of every device-library bitcode file the compile job links;
//! - the content of every file the preprocessor opens (`-E -H`) and of every `-include` file.
//!
//! This module is pure: the caller runs the two driver commands and supplies file reads.

use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

/// The source the probe compiles: the system and HIP headers the registry's kernels include.
pub(crate) const PROBE_SOURCE: &str = "\
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>
#include <hip/hip_bf16.h>
#include <stdint.h>
#include <math.h>
#include <float.h>
#include <limits.h>
#include <type_traits>
#include <assert.h>
";

/// File stem of the probe source: clang names its temporaries `<stem>-<arch>-<hex>.<ext>`.
pub(crate) const PROBE_STEM: &str = "exactness_probe";

/// What the probe's three commands printed.
pub(crate) struct ProbeOutput<'a> {
    /// `hipcc --version`, stdout.
    pub version: &'a str,
    /// The probe compile with `-###`, stderr.
    pub driver_dump: &'a str,
    /// The probe compile with `-E -H`, stderr.
    pub header_listing: &'a str,
}

/// The quoted arguments of one `-###` job line; `None` for a line that is not one.
fn job_tokens(line: &str) -> Option<Vec<String>> {
    let mut chars = line.trim_start().chars().peekable();
    if chars.peek() != Some(&'"') {
        return None;
    }
    let mut tokens = Vec::new();
    while chars.peek().is_some() {
        while chars.peek() == Some(&' ') {
            chars.next();
        }
        if chars.next()? != '"' {
            return None;
        }
        let mut token = String::new();
        loop {
            match chars.next()? {
                '"' => break,
                '\\' => token.push(chars.next()?),
                c => token.push(c),
            }
        }
        tokens.push(token);
    }
    Some(tokens)
}

/// Extensions of the temporaries clang hands between its jobs.
const TEMP_EXTENSIONS: &[&str] = &[".o", ".out", ".bc", ".s", ".hipi", ".ii", ".tmp.bc"];

/// A job line without what varies per run and per machine layout: the output and dump paths, the
/// compilation directories, the scratch directory prefix and the driver's temporary names.
fn normalized_job(tokens: &[String], scratch: &Path, arch: &str) -> Vec<String> {
    let scratch = scratch.to_string_lossy();
    let temp_prefix = format!("{PROBE_STEM}-{arch}");
    let mut out = Vec::with_capacity(tokens.len());
    let mut skip_next = false;
    for token in tokens {
        if std::mem::take(&mut skip_next) {
            continue;
        }
        if matches!(token.as_str(), "-o" | "-dumpdir") {
            skip_next = true;
            continue;
        }
        // Diagnostics colouring follows the caller's terminal, not the code.
        if matches!(
            token.as_str(),
            "-fcolor-diagnostics" | "-fno-color-diagnostics"
        ) {
            continue;
        }
        if [
            "-fdebug-compilation-dir=",
            "-fcoverage-compilation-dir=",
            "-fmacro-prefix-map=",
            "-output=",
        ]
        .iter()
        .any(|prefix| token.starts_with(prefix))
        {
            continue;
        }
        let (flag, value) = match token.strip_prefix("-input=") {
            Some(value) => ("-input=", value),
            None => ("", token.as_str()),
        };
        let file_name = Path::new(value)
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        if file_name.starts_with(&temp_prefix)
            && TEMP_EXTENSIONS.iter().any(|ext| file_name.ends_with(ext))
        {
            out.push(format!("{flag}<tmp>"));
        } else {
            out.push(token.replace(scratch.as_ref(), "<scratch>"));
        }
    }
    out
}

fn feed(hasher: &mut Sha256, tag: &str, bytes: &[u8]) {
    hasher.update(tag.as_bytes());
    hasher.update((bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
}

/// The directories a `#include`/`-include` search walks, in the order the job lists them.
fn search_dirs(tokens: &[String]) -> Vec<PathBuf> {
    tokens
        .windows(2)
        .filter(|pair| {
            matches!(
                pair[0].as_str(),
                "-I" | "-isystem"
                    | "-internal-isystem"
                    | "-internal-externc-isystem"
                    | "-idirafter"
            )
        })
        .map(|pair| PathBuf::from(&pair[1]))
        .collect()
}

/// SHA-256 (hex) of the file at `path`.
fn read_digest(
    read: &mut dyn FnMut(&Path) -> std::io::Result<Vec<u8>>,
    path: &Path,
) -> Result<String, String> {
    read(path)
        .map(|bytes| format!("{:x}", Sha256::digest(bytes)))
        .map_err(|e| format!("cannot read {}: {e}", path.display()))
}

/// The compile-input digest (SHA-256 hex) of one probe, or why the probe says too little to
/// pin the compile (no compile job, no device library, no HIP runtime header resolved): an
/// empty digest is never produced.
///
/// `scratch` and `arch` locate the probe's own paths and temporaries in the job lines; `read`
/// reads one file (the real file system outside tests).
pub(crate) fn digest(
    probe: &ProbeOutput<'_>,
    scratch: &Path,
    arch: &str,
    read: &mut dyn FnMut(&Path) -> std::io::Result<Vec<u8>>,
) -> Result<String, String> {
    let mut version_lines = probe
        .version
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty());
    let (Some(hip_line), Some(clang_line)) = (version_lines.next(), version_lines.next()) else {
        return Err("`hipcc --version` printed fewer than two lines".to_owned());
    };
    let mut hasher = Sha256::new();
    feed(&mut hasher, "compile-inputs-v1", b"");
    feed(&mut hasher, "hip", hip_line.as_bytes());
    feed(&mut hasher, "clang", clang_line.as_bytes());

    let jobs: Vec<Vec<String>> = probe.driver_dump.lines().filter_map(job_tokens).collect();
    let Some(compile) = jobs.iter().find(|job| job.iter().any(|t| t == "-cc1")) else {
        return Err("the driver dump (-###) names no compile job".to_owned());
    };
    for job in &jobs {
        feed(
            &mut hasher,
            "job",
            normalized_job(job, scratch, arch).join("\n").as_bytes(),
        );
    }

    let bitcode: Vec<&String> = compile
        .windows(2)
        .filter(|pair| pair[0] == "-mlink-builtin-bitcode")
        .map(|pair| &pair[1])
        .collect();
    if bitcode.is_empty() {
        return Err("the compile job links no device library bitcode".to_owned());
    }
    for path in bitcode {
        feed(&mut hasher, "bitcode", path.as_bytes());
        feed(
            &mut hasher,
            "bitcode-content",
            read_digest(read, Path::new(path))?.as_bytes(),
        );
    }

    let dirs = search_dirs(compile);
    for pair in compile.windows(2).filter(|pair| pair[0] == "-include") {
        let named = Path::new(&pair[1]);
        let found = if named.is_absolute() {
            Some(named.to_path_buf())
        } else {
            dirs.iter()
                .map(|dir| dir.join(named))
                .find(|p| read(p).is_ok())
        };
        let Some(found) = found else {
            return Err(format!("cannot resolve the forced include {}", pair[1]));
        };
        feed(&mut hasher, "include", found.to_string_lossy().as_bytes());
        feed(
            &mut hasher,
            "include-content",
            read_digest(read, &found)?.as_bytes(),
        );
    }

    let mut opened: Vec<&str> = Vec::new();
    for line in probe.header_listing.lines() {
        let dots = line.bytes().take_while(|b| *b == b'.').count();
        let Some(path) = line[dots..].strip_prefix(' ').filter(|_| dots > 0) else {
            continue;
        };
        if !opened.contains(&path) {
            opened.push(path);
        }
    }
    if !opened.iter().any(|p| p.ends_with("hip/hip_runtime.h")) {
        return Err("the preprocessor opened no hip/hip_runtime.h".to_owned());
    }
    for path in opened {
        feed(&mut hasher, "header", path.as_bytes());
        feed(
            &mut hasher,
            "header-content",
            read_digest(read, Path::new(path))?.as_bytes(),
        );
    }
    Ok(format!("{:x}", hasher.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    const VERSION: &str = "HIP version: 7.16.26385-0000000\n\
        AMD clang version 24.0.0git (https://github.com/ROCm/llvm-project.git d6f6cb69)\n\
        Target: x86_64-unknown-linux-gnu\n";

    fn dump(scratch: &str, tmp: &str, headers_dir: &str) -> String {
        format!(
            "AMD clang version 24.0.0git\nTarget: x86_64\n \
             \"/rocm/bin/clang-24\" \"-cc1\" \"-O3\" \"-emit-obj\" \"-dumpdir\" \"{scratch}/o.hsaco-\" \
             \"-main-file-name\" \"{PROBE_STEM}.hip\" \
             \"-mlink-builtin-bitcode\" \"/rocm/amdgcn/bitcode/ocml.bc\" \
             \"-fdebug-compilation-dir={scratch}\" \"-resource-dir\" \"/rocm/clang/24\" \
             \"-internal-isystem\" \"/rocm/clang/24/include\" \
             \"-internal-isystem\" \"{headers_dir}\" \
             \"-include\" \"__wrapper.h\" \"-I\" \"{headers_dir}\" \
             \"-o\" \"{tmp}/{PROBE_STEM}-gfx1151-9c37fb.o\" \"{scratch}/{PROBE_STEM}.hip\"\n \
             \"/rocm/bin/lld\" \"-flavor\" \"gnu\" \"-o\" \"{tmp}/{PROBE_STEM}-gfx1151-b531f2.out\" \
             \"{tmp}/{PROBE_STEM}-gfx1151-9c37fb.o\"\n \
             \"/rocm/bin/clang-offload-bundler\" \"-input=/dev/null\" \
             \"-input={tmp}/{PROBE_STEM}-gfx1151-b531f2.out\" \"-output={scratch}/o.hsaco\"\n"
        )
    }

    fn listing(headers_dir: &str) -> String {
        format!(
            "clang++: warning: argument unused\n. {headers_dir}/hip/hip_runtime.h\n\
             .. {headers_dir}/hip/hip_common.h\n. /usr/include/assert.h\n\
             .. {headers_dir}/hip/hip_common.h\n"
        )
    }

    fn files(headers_dir: &str, runtime: &str) -> HashMap<PathBuf, Vec<u8>> {
        [
            ("/rocm/amdgcn/bitcode/ocml.bc".to_owned(), "ocml".to_owned()),
            (format!("{headers_dir}/__wrapper.h"), "wrapper".to_owned()),
            (
                format!("{headers_dir}/hip/hip_runtime.h"),
                runtime.to_owned(),
            ),
            (
                format!("{headers_dir}/hip/hip_common.h"),
                "common".to_owned(),
            ),
            ("/usr/include/assert.h".to_owned(), "assert".to_owned()),
        ]
        .into_iter()
        .map(|(p, c)| (PathBuf::from(p), c.into_bytes()))
        .collect()
    }

    fn run(
        scratch: &str,
        tmp: &str,
        headers_dir: &str,
        files: &HashMap<PathBuf, Vec<u8>>,
    ) -> Result<String, String> {
        let dump = dump(scratch, tmp, headers_dir);
        let listing = listing(headers_dir);
        digest(
            &ProbeOutput {
                version: VERSION,
                driver_dump: &dump,
                header_listing: &listing,
            },
            Path::new(scratch),
            "gfx1151",
            &mut |p| {
                files
                    .get(p)
                    .cloned()
                    .ok_or_else(|| std::io::Error::from(std::io::ErrorKind::NotFound))
            },
        )
    }

    /// Where the probe ran and what the driver named its temporaries do not move the digest.
    #[test]
    fn digest_ignores_scratch_paths_and_temp_names() {
        let files = files("/rocm/include", "runtime");
        let a = run("/home/a/cache/probe-1", "/tmp", "/rocm/include", &files).unwrap();
        let b = run(
            "/home/b/cache/probe-77",
            "/var/tmp",
            "/rocm/include",
            &files,
        )
        .unwrap();
        assert_eq!(a, b);
        assert_eq!(a.len(), 64);
    }

    /// Whether the driver coloured its diagnostics (a terminal on one side of an ssh) is not an
    /// input of the code.
    #[test]
    fn digest_ignores_diagnostics_colouring() {
        let files = files("/rocm/include", "runtime");
        let base = run("/s", "/tmp", "/rocm/include", &files).unwrap();
        let dump = dump("/s", "/tmp", "/rocm/include")
            .replace("\"-O3\"", "\"-O3\" \"-fno-color-diagnostics\"");
        let listing = listing("/rocm/include");
        let coloured = digest(
            &ProbeOutput {
                version: VERSION,
                driver_dump: &dump,
                header_listing: &listing,
            },
            Path::new("/s"),
            "gfx1151",
            &mut |p| {
                files
                    .get(p)
                    .cloned()
                    .ok_or_else(|| std::io::Error::from(std::io::ErrorKind::NotFound))
            },
        )
        .unwrap();
        assert_eq!(base, coloured);
    }

    /// The failure the digest exists for: another copy of the HIP headers resolved first.
    #[test]
    fn a_shadowing_or_edited_header_moves_the_digest() {
        let clean = files("/rocm/include", "runtime");
        let base = run("/s", "/tmp", "/rocm/include", &clean).unwrap();
        // Same file names, different `hip_runtime.h` content.
        let edited = files("/rocm/include", "runtime of another HIP");
        assert_ne!(base, run("/s", "/tmp", "/rocm/include", &edited).unwrap());
        // The preprocessor resolved the same header from another directory.
        let shadow = files("/usr/include", "runtime");
        assert_ne!(base, run("/s", "/tmp", "/usr/include", &shadow).unwrap());
        // A device library, a forced include and the compiler build each move it.
        let mut bitcode = clean.clone();
        bitcode.insert(
            PathBuf::from("/rocm/amdgcn/bitcode/ocml.bc"),
            b"ocml2".to_vec(),
        );
        assert_ne!(base, run("/s", "/tmp", "/rocm/include", &bitcode).unwrap());
        let mut wrapper = clean.clone();
        wrapper.insert(
            PathBuf::from("/rocm/include/__wrapper.h"),
            b"wrapper2".to_vec(),
        );
        assert_ne!(base, run("/s", "/tmp", "/rocm/include", &wrapper).unwrap());
    }

    #[test]
    fn a_changed_driver_argument_moves_the_digest() {
        let files = files("/rocm/include", "runtime");
        let base = run("/s", "/tmp", "/rocm/include", &files).unwrap();
        let dump =
            dump("/s", "/tmp", "/rocm/include").replace("\"-O3\"", "\"-O3\" \"-DCPATH_ADDED\"");
        let listing = listing("/rocm/include");
        let moved = digest(
            &ProbeOutput {
                version: VERSION,
                driver_dump: &dump,
                header_listing: &listing,
            },
            Path::new("/s"),
            "gfx1151",
            &mut |p| {
                files
                    .get(p)
                    .cloned()
                    .ok_or_else(|| std::io::Error::from(std::io::ErrorKind::NotFound))
            },
        )
        .unwrap();
        assert_ne!(base, moved);
    }

    /// A probe that says too little to pin the compile is an error, never a digest.
    #[test]
    fn an_empty_or_partial_probe_is_an_error() {
        let files = files("/rocm/include", "runtime");
        let mut read = |p: &Path| {
            files
                .get(p)
                .cloned()
                .ok_or_else(|| std::io::Error::from(std::io::ErrorKind::NotFound))
        };
        let full_dump = dump("/s", "/tmp", "/rocm/include");
        let full_listing = listing("/rocm/include");
        fn probe<'a>(
            version: &'a str,
            driver_dump: &'a str,
            header_listing: &'a str,
        ) -> ProbeOutput<'a> {
            ProbeOutput {
                version,
                driver_dump,
                header_listing,
            }
        }
        fn digest_of(
            p: &ProbeOutput<'_>,
            read: &mut dyn FnMut(&Path) -> std::io::Result<Vec<u8>>,
        ) -> Result<String, String> {
            digest(p, Path::new("/s"), "gfx1151", read)
        }
        assert!(digest_of(
            &probe("HIP version: 1\n", &full_dump, &full_listing),
            &mut read
        )
        .is_err());
        assert!(digest_of(&probe(VERSION, "no jobs here\n", &full_listing), &mut read).is_err());
        assert!(digest_of(&probe(VERSION, &full_dump, "no headers\n"), &mut read).is_err());
        let no_bitcode = full_dump.replace(
            "\"-mlink-builtin-bitcode\" \"/rocm/amdgcn/bitcode/ocml.bc\"",
            "",
        );
        assert!(digest_of(&probe(VERSION, &no_bitcode, &full_listing), &mut read).is_err());
        // A header the listing names but the file system cannot read.
        let missing_header = full_listing.replace("/usr/include/assert.h", "/usr/include/gone.h");
        let err = digest_of(&probe(VERSION, &full_dump, &missing_header), &mut read).unwrap_err();
        assert!(err.contains("gone.h"), "{err}");
        assert!(digest_of(&probe(VERSION, &full_dump, &full_listing), &mut read).is_ok());
    }

    #[test]
    fn job_lines_parse_quotes_and_escapes() {
        assert_eq!(
            job_tokens(" \"/bin/clang\" \"-D\\\"X\\\"\" \"a b\""),
            Some(vec![
                "/bin/clang".to_owned(),
                "-D\"X\"".to_owned(),
                "a b".to_owned()
            ])
        );
        assert_eq!(job_tokens("clang version 24"), None);
    }
}
