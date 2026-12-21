// SPDX-License-Identifier: Apache-2.0
//! Trunk calibration identity (Flash-Next and Qwen4-35B-A3B): the compiled-in measured Halo records, the model trunk
//! index digest and the host facts a record is keyed on. The schema-4 record itself is `hipfire_runtime::coproc::calibration`.
use super::{
    arch_admits_auto,
    shapes::{GeometryId, TrunkGeometry, FLASH_NEXT_GEOM},
    SWITCH,
};
use hipfire_runtime::coproc::calibration::model_trunk_index_sha256;
use hipfire_runtime::coproc::{Calibration, Mode};
use rdna_compute::DType;
use std::{fs, path::Path};

/// The compiled-in measured Halo record of a Flash-Next trunk route (`stock` or the overlay).
pub fn builtin_record(route: &str) -> &'static str {
    match route {
        "stock" => include_str!("calibrations/halo-xdna2-stock-v2.json"),
        _ => include_str!("calibrations/halo-xdna2-overlay-v4.json"),
    }
}

/// The compiled-in measured Halo record of `route` for `geom` and `dtype`; `None` when that combination has no built-in.
pub fn builtin_record_for(geom: &TrunkGeometry, dtype: DType, route: &str) -> Option<&'static str> {
    match (geom.id, dtype) {
        (GeometryId::FlashNext, DType::MQ6G256V2) => Some(builtin_record(route)),
        (GeometryId::Qwen4_35bA3b, DType::MQ6G256V2) => {
            (route == "stock").then_some(include_str!("calibrations/halo-xdna2-35b-a3b-v1.json"))
        }
        (GeometryId::Qwen4_35bA3b, DType::Q8_0) => {
            (route == "stock").then_some(include_str!("calibrations/halo-xdna2-35b-a3b-q8-v1.json"))
        }
        _ => None,
    }
}

/// The Flash-Next MQ6 calibration at `path`, else its built-in record of `route`, validated against its stage map.
/// Only a missing file falls back; invalid or unreadable files are authoritative.
pub fn load_calibration(
    path: impl AsRef<Path>,
    route: &str,
) -> Result<(Calibration, &'static str), String> {
    load_calibration_for(&FLASH_NEXT_GEOM, DType::MQ6G256V2, path, route)
}

/// [`load_calibration`] for `geom` and `dtype`. A geometry/source/route without a built-in needs the file:
/// its absence is an error naming the path, never an invented record.
pub fn load_calibration_for(
    geom: &TrunkGeometry,
    dtype: DType,
    path: impl AsRef<Path>,
    route: &str,
) -> Result<(Calibration, &'static str), String> {
    if !geom.admits_source(dtype) {
        return Err(format!(
            "{} does not admit {dtype:?} as an NPU trunk source",
            geom.name
        ));
    }
    match builtin_record_for(geom, dtype, route) {
        Some(builtin) => Calibration::load_with_builtin(path, geom.stage, builtin),
        None => {
            let path = path.as_ref();
            if matches!(fs::metadata(path), Err(e) if e.kind() == std::io::ErrorKind::NotFound) {
                return Err(format!(
                    "no measured {} calibration record (source {dtype:?}, route {route}): no built-in record and no file at {}",
                    geom.name,
                    path.display()
                ));
            }
            Calibration::load(path, geom.stage).map(|cal| (cal, "file"))
        }
    }
}

/// Host facts the armed `npu-trunk:` line reports so stock-kernel reports are triageable:
/// `kernel=<k> iommu=gpu:<g>,npu:<n> amdxdna=<x> npu_fw=<f>`. `<k>` is the kernel release;
/// `<g>`/`<n>` are the IOMMU group domain types of the GPU (by PCI address) and `accel0`, i.e. the
/// kernel's `identity` (iommu=pt), `DMA`, or `DMA-FQ` (the default translated domain); `<x>` is the
/// out-of-tree xdna-driver version, `in-tree` for the mainline module without a version, else
/// `unknown`; `<f>` is the NPU firmware version. Values are trimmed, whitespace becomes `_`, and
/// missing/empty/unreadable values are `unknown`. Reads only unprivileged proc/sysfs files.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HostFacts {
    pub kernel: Option<String>,
    pub iommu_gpu: Option<String>,
    pub iommu_npu: Option<String>,
    pub amdxdna: Option<String>,
    pub npu_fw: Option<String>,
}

impl HostFacts {
    /// Read the facts under `root` (`/` in production, a fixture in tests).
    #[cfg(unix)]
    pub fn read(root: &Path, gpu_pci: Option<&str>) -> Self {
        fn fact(path: &Path) -> Option<String> {
            let text = fs::read_to_string(path).ok()?;
            let text = text.split_whitespace().collect::<Vec<_>>().join("_");
            (!text.is_empty()).then_some(text)
        }
        let accel = root.join("sys/class/accel/accel0/device");
        let module = root.join("sys/module/amdxdna");
        Self {
            kernel: fact(&root.join("proc/sys/kernel/osrelease")),
            iommu_gpu: gpu_pci.and_then(|pci| {
                fact(
                    &root
                        .join("sys/bus/pci/devices")
                        .join(pci.to_lowercase())
                        .join("iommu_group/type"),
                )
            }),
            iommu_npu: fact(&accel.join("iommu_group/type")),
            amdxdna: fact(&module.join("version"))
                .or_else(|| module.is_dir().then(|| "in-tree".into())),
            npu_fw: fact(&accel.join("fw_version")),
        }
    }

    #[cfg(not(unix))]
    pub fn read(_root: &Path, _gpu_pci: Option<&str>) -> Self {
        Self::default()
    }
}

impl std::fmt::Display for HostFacts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let v = |value: &Option<String>| value.as_deref().unwrap_or("unknown").to_owned();
        write!(
            f,
            "kernel={} iommu=gpu:{},npu:{} amdxdna={} npu_fw={}",
            v(&self.kernel),
            v(&self.iommu_gpu),
            v(&self.iommu_npu),
            v(&self.amdxdna),
            v(&self.npu_fw),
        )
    }
}

pub fn host_facts(gpu_pci: Option<&str>) -> String {
    HostFacts::read(Path::new("/"), gpu_pci).to_string()
}

#[cfg(unix)]
fn host_facts_from(root: &Path, gpu_pci: Option<&str>) -> String {
    HostFacts::read(root, gpu_pci).to_string()
}

/// Rows and banks of the serving trunk transport (what `forward.rs` opens).
#[cfg(target_os = "linux")]
pub(crate) const TRUNK_ROWS_MAX: usize = 8192;
#[cfg(target_os = "linux")]
pub(crate) const TRUNK_BANKS: usize = 2;

/// Bytes the armed Flash-Next trunk pins against `RLIMIT_MEMLOCK` (userptr arenas of both banks), computed by
/// the layout code the transport open itself uses, for the serving 8192-row, all-family programs.
#[cfg(target_os = "linux")]
pub fn trunk_pin_bytes() -> u64 {
    trunk_pin_bytes_for(&FLASH_NEXT_GEOM)
}

/// [`trunk_pin_bytes`] for `geom`'s input shapes (its all-family programs at the serving rows and banks).
#[cfg(target_os = "linux")]
pub fn trunk_pin_bytes_for(geom: &TrunkGeometry) -> u64 {
    use super::shapes::{FamilyMask, Shape};
    use railgun::npu::trunk::{ArenaLayout, Shape as Transport};
    let programs: Vec<(Transport, usize)> = Shape::ALL
        .into_iter()
        .map(|shape| {
            (
                geom.transport(shape),
                geom.column_map(shape, FamilyMask::ALL).padded_cols(),
            )
        })
        .filter(|&(_, pitch)| pitch != 0)
        .collect();
    ArenaLayout::trunk_pinned_bytes(TRUNK_ROWS_MAX, TRUNK_BANKS, &programs)
        .expect("serving trunk rows are a valid layout") as u64
}

// Host memlock bound for `required` pinned bytes: required x1.25 rounded up to the MiB.
#[cfg(target_os = "linux")]
pub use railgun::npu::bounded_memlock_bytes;

/// Capture the base before it moves into the source owner. Off does nothing; on reads only the
/// index the open file already parsed.
pub fn model_index_identity(
    hfq: &hipfire_runtime::hfq::HfqFile,
    arch: &str,
) -> Option<Result<String, String>> {
    if Mode::from_config(SWITCH, Mode::Auto)
        .ok()
        .is_none_or(|mode| mode.resolve(arch_admits_auto(arch)).is_off())
    {
        return None;
    }
    Some(model_trunk_index_sha256(hfq).map_err(|e| format!("model index identity: {e}")))
}

#[cfg(test)]
mod builtin_tests {
    use super::super::shapes::FLASH_NEXT;
    use super::*;
    use hipfire_runtime::coproc::*;

    /// Normalized trunk index of the real Flash-Next MQ4: the monolithic gptq3 file and its split XTS base.
    pub(super) const NORMALIZED_TRUNK_INDEX: &str =
        "098bd75fd3a6a5174d06033f2b3ec7febeb7777e7eba4696b64cecca5e3418b6";

    #[test]
    fn measured_builtin_keys_validate_for_this_build() {
        for (json, route) in [
            (
                include_str!("calibrations/halo-xdna2-overlay-v4.json"),
                "overlay:gfx1151-zab-v1",
            ),
            (
                include_str!("calibrations/halo-xdna2-stock-v2.json"),
                "stock",
            ),
        ] {
            let cal: Calibration = serde_json::from_str(json).unwrap();
            cal.validate(&FLASH_NEXT).unwrap();
            assert_eq!(cal.key.build, calibration_build_identity());
            assert_eq!(cal.key.trunk_route, route);
            let key = calibration_key(
                "gfx1151",
                "0000:c0:00.0",
                "1.1.2.65",
                "7.3.0-rc7-perfopt+",
                NORMALIZED_TRUNK_INDEX,
                route,
            );
            cal.key_matches(&key).unwrap();
            assert!(!auto_admission(&FLASH_NEXT, &cal, &key).unwrap().is_empty());
            let mut mismatched = key;
            mismatched.device.npu_fw_version.push('x');
            assert_eq!(
                cal.key_matches(&mismatched),
                Err("calibration key mismatch: device.npu_fw_version".into())
            );
        }
    }

    fn builtin_with_host(
        route: &str,
        uname: &str,
        fw: &str,
        bdf: &str,
    ) -> (Calibration, CalKey, Result<Vec<&'static str>, String>) {
        let (mut cal, source) =
            load_calibration("/nonexistent/npu-trunk-calibration.json", route).unwrap();
        assert_eq!(source, "builtin");
        let key = calibration_key("gfx1151", bdf, fw, uname, NORMALIZED_TRUNK_INDEX, route);
        let differ = cal.bind_builtin(&key);
        (cal, key, differ)
    }

    #[test]
    fn builtin_binds_any_kernel_firmware_gpu_address_at_margin_zero() {
        for route in ["overlay:gfx1151-zab-v1", "stock"] {
            let (cal, key, differ) =
                builtin_with_host(route, "7.3.0-rc7-perfopt+", "1.1.2.65", "0000:c0:00.0");
            assert!(differ.unwrap().is_empty());
            assert_eq!(cal.margin, 0.0);
            let (cal, key2, differ) =
                builtin_with_host(route, "6.17.0-stock", "1.1.9.9", "0000:c1:00.0");
            assert_eq!(
                differ.unwrap(),
                [
                    "device.pci_bdf",
                    "device.npu_fw_version",
                    "kernel.uname_release"
                ]
            );
            assert_eq!(cal.margin, 0.0);
            assert_eq!(cal.key, key2);
            assert_ne!(key2, key);
            cal.key_matches(&key2).unwrap();
            let families = auto_admission(&FLASH_NEXT, &cal, &key2).unwrap();
            assert!(!families.is_empty());
            let p = plan(&FLASH_NEXT, &cal, families.into(), 16384);
            assert!(
                p.steps.iter().any(|s| matches!(s, Step::Pipe { .. })),
                "{route}: {p:?}"
            );
            let (cal, _, differ) =
                builtin_with_host(route, "6.17.0-stock", "1.1.2.65", "0000:c0:00.0");
            assert_eq!(differ.unwrap(), ["kernel.uname_release"]);
            assert_eq!(cal.margin, 0.0);
        }
    }

    #[test]
    fn builtin_hard_fields_and_file_calibrations_stay_strict() {
        let route = "stock";
        let (cal, _) = load_calibration("/nonexistent/npu-trunk-calibration.json", route).unwrap();
        let base = calibration_key(
            "gfx1151",
            "0000:c0:00.0",
            "1.1.2.65",
            "6.17.0-stock",
            NORMALIZED_TRUNK_INDEX,
            route,
        );
        let mut arch = base.clone();
        arch.device.arch = "gfx1150".into();
        assert_eq!(
            cal.clone().bind_builtin(&arch),
            Err("calibration key mismatch: device.arch".into())
        );
        let mut build = base.clone();
        build.build.push('x');
        assert_eq!(
            cal.clone().bind_builtin(&build),
            Err("calibration key mismatch: build".into())
        );
        let mut model = base.clone();
        model.model_trunk_index_sha256 = "0".repeat(64);
        assert_eq!(
            cal.clone().bind_builtin(&model),
            Err("calibration key mismatch: model_trunk_index_sha256".into())
        );
        let mut epilogue = base.clone();
        epilogue.epilogue = "f32".into();
        assert_eq!(
            cal.clone().bind_builtin(&epilogue),
            Err("calibration key mismatch: epilogue".into())
        );
        let mut other_route = base.clone();
        other_route.trunk_route = "overlay:gfx1151-zab-v1".into();
        assert_eq!(
            cal.clone().bind_builtin(&other_route),
            Err("calibration key mismatch: trunk_route".into())
        );
        // A refused bind leaves the record untouched.
        let mut refused = cal.clone();
        assert!(refused.bind_builtin(&model).is_err());
        assert_eq!(refused.key, cal.key);
        // A calibration file is never bound: the host's kernel differs from the record's, so the strict key refuses it.
        assert_eq!(
            auto_admission(&FLASH_NEXT, &cal, &base),
            Err("calibration key mismatch: kernel.uname_release".into())
        );
    }

    #[test]
    fn file_precedes_builtin_and_invalid_file_never_falls_back() {
        let dir = std::env::temp_dir().join(format!("hipfire-builtin-cal-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("calibration.json");
        let (mut builtin, source) = load_calibration(&path, "stock").unwrap();
        assert_eq!(source, "builtin");
        assert_eq!(builtin.key.trunk_route, "stock");
        builtin.key.device.npu_fw_version = "custom-file".into();
        builtin.store(&path, &FLASH_NEXT).unwrap();
        let (file, source) = load_calibration(&path, "stock").unwrap();
        assert_eq!(source, "file");
        assert_eq!(file.key.device.npu_fw_version, "custom-file");
        fs::write(&path, b"{}").unwrap();
        assert!(load_calibration(&path, "stock").is_err());
        fs::remove_file(&path).unwrap();
        let (overlay, source) = load_calibration(&path, "overlay:gfx1151-zab-v1").unwrap();
        assert_eq!(source, "builtin");
        assert_eq!(overlay.key.trunk_route, "overlay:gfx1151-zab-v1");
        fs::remove_dir(dir).unwrap();
    }

    /// Hard-binds a built-in to the real normalized digest, then proves every other hard field and a
    /// foreign/zero index are still refused (the PLE split is invisible to the key, nothing else is).
    #[test]
    fn builtins_accept_only_the_normalized_index_with_all_other_hard_fields() {
        for (route, other_route) in [
            ("stock", "overlay:gfx1151-zab-v1"),
            ("overlay:gfx1151-zab-v1", "stock"),
        ] {
            let (cal, _) =
                load_calibration("/nonexistent/npu-trunk-calibration.json", route).unwrap();
            assert_eq!(cal.key.model_trunk_index_sha256, NORMALIZED_TRUNK_INDEX);
            let base = calibration_key(
                "gfx1151",
                "0000:c0:00.0",
                "1.1.2.65",
                "6.17.0-stock",
                NORMALIZED_TRUNK_INDEX,
                route,
            );
            assert!(cal.clone().bind_builtin(&base).is_ok());
            for index in [
                "0".repeat(64),
                "8703bb1626ff48b976a84d5f4f7d18b4aad8e9d1d9b780a52f963d73cb83c013".into(),
            ] {
                let mut other = base.clone();
                other.model_trunk_index_sha256 = index;
                assert_eq!(
                    cal.clone().bind_builtin(&other),
                    Err("calibration key mismatch: model_trunk_index_sha256".into())
                );
            }
            let mut device = base.clone();
            device.device.arch = "gfx1150".into();
            assert_eq!(
                cal.clone().bind_builtin(&device),
                Err("calibration key mismatch: device.arch".into())
            );
            let mut build = base.clone();
            build.build.push('x');
            assert_eq!(
                cal.clone().bind_builtin(&build),
                Err("calibration key mismatch: build".into())
            );
            let mut epilogue = base.clone();
            epilogue.epilogue = "f32".into();
            assert_eq!(
                cal.clone().bind_builtin(&epilogue),
                Err("calibration key mismatch: epilogue".into())
            );
            let mut wrong_route = base;
            wrong_route.trunk_route = other_route.into();
            assert_eq!(
                cal.clone().bind_builtin(&wrong_route),
                Err("calibration key mismatch: trunk_route".into())
            );
        }
    }
}

#[cfg(test)]
mod trunk_index_tests {
    use super::super::shapes::FLASH_NEXT;
    use super::*;
    use hipfire_runtime::coproc::calibration_key;
    use hipfire_runtime::hfq::HfqFile;
    use hipfire_runtime::ple_sidecar::ple_shard_name;
    use std::io::Write;

    type Tensor = (String, u8, Vec<u32>, usize);

    /// Minimal HFQM v1 container: header, metadata JSON, index, 4096-aligned zeroed payloads.
    fn write_hfq(path: &Path, arch_id: u32, metadata: &str, tensors: &[Tensor]) {
        let mut index = Vec::new();
        index.extend_from_slice(&(tensors.len() as u32).to_le_bytes());
        for (name, quant_type, shape, data_size) in tensors {
            index.extend_from_slice(&(name.len() as u16).to_le_bytes());
            index.extend_from_slice(name.as_bytes());
            index.push(*quant_type);
            index.push(shape.len() as u8);
            for dim in shape {
                index.extend_from_slice(&dim.to_le_bytes());
            }
            index.extend_from_slice(&0u32.to_le_bytes());
            index.extend_from_slice(&(*data_size as u64).to_le_bytes());
        }
        let unaligned = 32 + metadata.len() + index.len();
        let data_offset = unaligned.next_multiple_of(4096);
        let mut file = fs::File::create(path).unwrap();
        file.write_all(b"HFQM").unwrap();
        file.write_all(&1u32.to_le_bytes()).unwrap();
        file.write_all(&arch_id.to_le_bytes()).unwrap();
        file.write_all(&(tensors.len() as u32).to_le_bytes())
            .unwrap();
        file.write_all(&32u64.to_le_bytes()).unwrap();
        file.write_all(&(data_offset as u64).to_le_bytes()).unwrap();
        file.write_all(metadata.as_bytes()).unwrap();
        file.write_all(&index).unwrap();
        file.write_all(&vec![0u8; data_offset - unaligned]).unwrap();
        for (_, _, _, data_size) in tensors {
            file.write_all(&vec![0u8; *data_size]).unwrap();
        }
    }

    fn trunk() -> Vec<Tensor> {
        vec![
            ("embed.weight".into(), 13, vec![8, 256], 32),
            ("layers.0.qkv.weight".into(), 13, vec![4, 256], 16),
        ]
    }
    fn shards() -> Vec<Tensor> {
        (0..128)
            .map(|s| (ple_shard_name(s), 3, vec![2, 32], 8))
            .collect()
    }
    const META: &str = r#"{"b":{"y":2,"x":[1,{"d":4,"c":3}]},"a":"s"}"#;
    const MARKER: &str =
        r#","hipfire_ple_rows":{"version":1,"location":"sidecar","shard_count":128}"#;

    fn digest(label: &str, arch_id: u32, metadata: &str, tensors: &[Tensor]) -> String {
        let path = std::env::temp_dir().join(format!(
            "hipfire-trunk-index-{}-{label}.hfq",
            std::process::id()
        ));
        write_hfq(&path, arch_id, metadata, tensors);
        let hfq = HfqFile::open(&path).unwrap();
        let digest = model_trunk_index_sha256(&hfq).unwrap();
        fs::remove_file(path).unwrap();
        digest
    }
    fn with(extra: Vec<Tensor>) -> Vec<Tensor> {
        [trunk(), extra].concat()
    }
    fn meta_with_marker() -> String {
        format!("{}{MARKER}}}", &META[..META.len() - 1])
    }

    #[test]
    fn ple_split_and_key_order_do_not_change_the_digest_but_trunk_fields_do() {
        let monolithic = digest("mono", 16, META, &with(shards()));
        assert_eq!(monolithic.len(), 64);
        // Split base: marker in metadata, no shard tensors.
        assert_eq!(
            monolithic,
            digest("split", 16, &meta_with_marker(), &trunk())
        );
        // Object key order and tensor file order are irrelevant (canonical, sorted).
        let reordered = r#"{"a":"s","b":{"x":[1,{"c":3,"d":4}],"y":2}}"#;
        assert_eq!(
            monolithic,
            digest(
                "order",
                16,
                reordered,
                &with(shards()).into_iter().rev().collect::<Vec<_>>()
            )
        );
        // Offsets are not an input: whitespace only moves them.
        assert_eq!(
            monolithic,
            digest(
                "space",
                16,
                r#"{ "b": {"y":2, "x":[1,{"d":4,"c":3}]}, "a":"s" }"#,
                &with(shards())
            )
        );
        let changed = |label: &str, arch_id: u32, metadata: &str, tensors: Vec<Tensor>| {
            assert_ne!(
                monolithic,
                digest(label, arch_id, metadata, &tensors),
                "{label}"
            );
        };
        changed("arch", 17, META, with(shards()));
        let mut tensors = with(shards());
        tensors[0].1 = 15;
        changed("quant", 16, META, tensors);
        let mut tensors = with(shards());
        tensors[1].2 = vec![4, 128];
        changed("shape", 16, META, tensors);
        let mut tensors = with(shards());
        tensors[0].3 = 64;
        changed("size", 16, META, tensors);
        changed(
            "meta-scalar",
            16,
            r#"{"b":{"y":3,"x":[1,{"d":4,"c":3}]},"a":"s"}"#,
            with(shards()),
        );
        changed(
            "meta-nested-key",
            16,
            r#"{"b":{"y":2,"x":[1,{"d":4,"e":3}]},"a":"s"}"#,
            with(shards()),
        );
        changed(
            "meta-added",
            16,
            r#"{"b":{"y":2,"x":[1,{"d":4,"c":3}]},"a":"s","z":0}"#,
            with(shards()),
        );
        changed("tensor-removed", 16, META, with(shards())[1..].to_vec());
        // Only a canonical-decimal PLE shard name is excluded: look-alikes are trunk tensors.
        for (label, name) in [
            ("padded", ple_shard_name(0).replace("shard_0", "shard_00")),
            (
                "other-layer",
                ple_shard_name(0).replace("layers.1.", "layers.2."),
            ),
            ("suffix", ple_shard_name(0).replace(".weight", ".bias")),
            (
                "nonnumeric",
                ple_shard_name(0).replace("shard_0", "shard_x"),
            ),
        ] {
            changed(
                label,
                16,
                META,
                with(vec![(name, 3, vec![2, 32], 8)])
                    .into_iter()
                    .chain(shards())
                    .collect(),
            );
        }
    }

    #[test]
    fn marker_is_ignored_only_at_the_top_level() {
        // A nested look-alike key is trunk metadata, not the split marker.
        let nested = r#"{"a":{"hipfire_ple_rows":1}}"#;
        assert_ne!(
            digest("nested-marker", 16, nested, &trunk()),
            digest("no-nested-marker", 16, r#"{"a":{}}"#, &trunk())
        );
    }

    /// Everything the loader and the prefill planner derive from a model's trunk digest, computed
    /// with the shared production functions in the order `forward.rs` calls them: `bind_builtin`,
    /// `auto_admission`, `select_families` (eligibility table), `crossover`, and the per-request
    /// `plan_executable` + `executable_plan_for` (auto arms from `n_star`, forced modes from row 0).
    /// Exact `f64` equality is intended: the same record and the same pure functions must give
    /// bit-identical numbers.
    #[derive(Debug, PartialEq)]
    struct Resolved {
        bound_fields_differing: Vec<&'static str>,
        family_mask: u8,
        eligibility: Vec<(u8, bool, bool, [f64; 3])>,
        best_families: u8,
        n_star: Option<usize>,
        pairs_16k_auto: Vec<(std::ops::Range<usize>, std::ops::Range<usize>)>,
        pairs_16k_forced: Vec<(std::ops::Range<usize>, std::ops::Range<usize>)>,
        pairs_64k_auto: Vec<(std::ops::Range<usize>, std::ops::Range<usize>)>,
        pairs_64k_forced: Vec<(std::ops::Range<usize>, std::ops::Range<usize>)>,
    }

    fn resolve(template: &Calibration, route: &str, digest: &str) -> Result<Resolved, String> {
        use crate::npu_trunk::FamilyMask;
        use hipfire_runtime::coproc::{
            auto_admission, crossover, executable_plan_for, plan_executable, select_families, Step,
        };
        let mut cal = template.clone();
        let key = calibration_key(
            "gfx1151",
            "0000:c0:00.0",
            "1.1.2.65",
            "7.3.0-rc7-perfopt+",
            digest,
            route,
        );
        let bound_fields_differing = cal.bind_builtin(&key)?;
        let families = auto_admission(&FLASH_NEXT, &cal, &key)?;
        let (_, report) = select_families(&FLASH_NEXT, &cal);
        let n_star = crossover(&FLASH_NEXT, &cal, families.into());
        let pairs = |rows: usize, armed: Option<usize>| {
            let planned = plan_executable(&FLASH_NEXT, &cal, families.into(), rows);
            executable_plan_for(&FLASH_NEXT, &cal, families.into(), &planned, rows, armed)
                .steps
                .into_iter()
                .filter_map(|step| match step {
                    Step::Pipe { a, b } => Some((a, b)),
                    Step::Gpu { .. } => None,
                })
                .collect::<Vec<_>>()
        };
        Ok(Resolved {
            bound_fields_differing,
            family_mask: FamilyMask::from(families).bits(),
            eligibility: report
                .subsets
                .iter()
                .map(|row| {
                    (
                        FamilyMask::from(row.families).bits(),
                        row.beats_margin_16384,
                        row.selectable,
                        row.relative,
                    )
                })
                .collect(),
            best_families: FamilyMask::from(report.best_families).bits(),
            n_star,
            pairs_16k_auto: pairs(16384, n_star),
            pairs_16k_forced: pairs(16384, Some(0)),
            pairs_64k_auto: pairs(65536, n_star),
            pairs_64k_forced: pairs(65536, Some(0)),
        })
    }

    const ROUTES: [&str; 2] = ["stock", "overlay:gfx1151-zab-v1"];

    fn builtin(route: &str) -> Calibration {
        load_calibration("/nonexistent/npu-trunk-calibration.json", route)
            .unwrap()
            .0
    }

    /// What the real Flash-Next MQ4 (monolithic and split base alike) resolves to: the built-in
    /// record bound with its own normalized identity, with the invariants that make it a usable proof.
    fn builtin_baseline(route: &str) -> Resolved {
        let baseline = resolve(
            &builtin(route),
            route,
            super::builtin_tests::NORMALIZED_TRUNK_INDEX,
        )
        .unwrap();
        assert_ne!(
            baseline.family_mask, 0,
            "{route}: built-in admits no family"
        );
        assert!(
            baseline.n_star.is_some(),
            "{route}: built-in has no crossover"
        );
        assert!(
            baseline
                .eligibility
                .iter()
                .any(|(bits, beats, selectable, _)| *bits == baseline.family_mask
                    && *beats
                    && *selectable),
            "{route}: admitted mask is not an eligible, margin-beating row"
        );
        let natural = vec![(0..8192, 8192..16384)];
        assert_eq!(baseline.pairs_16k_forced, natural, "{route}");
        assert_eq!(baseline.pairs_16k_auto, natural, "{route}");
        baseline
    }

    fn ple_layout(hfq: &HfqFile) -> (bool, usize) {
        use hipfire_runtime::ple_sidecar::{PLE_BASE_MARKER_KEY, PLE_SHARD_PREFIX};
        let metadata: serde_json::Value = serde_json::from_str(&hfq.metadata_json).unwrap();
        (
            metadata.get(PLE_BASE_MARKER_KEY).is_some(),
            hfq.tensors()
                .iter()
                .filter(|t| t.name.starts_with(PLE_SHARD_PREFIX))
                .count(),
        )
    }

    /// Always runs: a monolithic fixture (128 embedded PLE shards) and its split twin (marker, no
    /// shards) resolve to the identical admission, eligibility table, family mask and executable
    /// 16K/64K pair ranges as the built-in record keyed by the real normalized digest, while a
    /// different trunk is refused on `model_trunk_index_sha256` alone.
    #[test]
    fn split_and_monolithic_resolve_the_same_calibration_admission_and_pairs() {
        let mono = digest("proof-mono", 16, META, &with(shards()));
        let split = digest("proof-split", 16, &meta_with_marker(), &trunk());
        assert_eq!(mono, split);
        let other_trunk = digest(
            "proof-other",
            16,
            META,
            &[
                trunk(),
                vec![("layers.1.qkv.weight".into(), 13, vec![4, 256], 16)],
            ]
            .concat(),
        );
        assert_ne!(mono, other_trunk);
        for route in ROUTES {
            let baseline = builtin_baseline(route);
            // The fixture record is the built-in with only its trunk identity replaced by the fixture's
            // digest; every measured number is untouched.
            let mut record = builtin(route);
            let measured = serde_json::to_string(&record.gpu).unwrap();
            record.key.model_trunk_index_sha256.clone_from(&mono);
            assert_eq!(serde_json::to_string(&record.gpu).unwrap(), measured);
            for (label, digest) in [("monolithic", &mono), ("split", &split)] {
                let resolved = resolve(&record, route, digest).unwrap();
                assert_eq!(resolved, baseline, "{label} ({route})");
            }
            assert_eq!(
                resolve(&record, route, &other_trunk),
                Err("calibration key mismatch: model_trunk_index_sha256".into()),
                "{route}"
            );
        }
    }

    /// `NPU_TRUNK_TEST_MODELS` (test-harness input only, not a product setting) = `:`-separated real
    /// HFQ paths: it MUST name at least one monolithic MQ4 (embedded PLE shards) and one split MQ4 XTS
    /// base (`hipfire_ple_rows` marker). Each must digest to the built-in calibration identity and,
    /// through the shared bind/admission/planner functions, resolve to the same admission,
    /// eligibility table, family mask and executable 16K/64K pair ranges. Skips when unset.
    #[test]
    fn real_models_match_the_builtin_trunk_identity() {
        let Ok(paths) = std::env::var("NPU_TRUNK_TEST_MODELS") else {
            eprintln!("skip: set NPU_TRUNK_TEST_MODELS to `:`-separated HFQ paths");
            return;
        };
        let (mut monolithic, mut split) = (0, 0);
        let digests: Vec<_> = paths
            .split(':')
            .filter(|p| !p.is_empty())
            .map(|path| {
                let hfq = HfqFile::open(Path::new(path)).unwrap();
                match ple_layout(&hfq) {
                    (false, shards) if shards > 0 => monolithic += 1,
                    (true, 0) => split += 1,
                    layout => panic!("{path}: neither monolithic nor split PLE layout: {layout:?}"),
                }
                let digest = model_trunk_index_sha256(&hfq).unwrap();
                println!("model_trunk_index_sha256 {digest} {path}");
                (path, digest)
            })
            .collect();
        assert!(
            monolithic > 0 && split > 0,
            "NPU_TRUNK_TEST_MODELS must name a monolithic and a split base (got {monolithic} monolithic, {split} split)"
        );
        for route in ROUTES {
            let baseline = builtin_baseline(route);
            for (path, digest) in &digests {
                assert_eq!(
                    *digest,
                    builtin(route).key.model_trunk_index_sha256,
                    "{path} ({route})"
                );
                let resolved = resolve(&builtin(route), route, digest).unwrap();
                println!(
                    "route={route} mask={:#04x} n_star={:?} pairs16k={:?} {path}",
                    resolved.family_mask, resolved.n_star, resolved.pairs_16k_auto
                );
                assert_eq!(resolved, baseline, "{path} ({route})");
            }
        }
    }
}

#[cfg(test)]
mod geometry_tests {
    use super::super::shapes::{QWEN4_35B, QWEN4_35B_GEOM};
    use super::*;
    use hipfire_runtime::coproc::{auto_admission, calibration_build_identity, calibration_key};

    /// Normalized trunk index of the real Qwen4-35B-A3B MQ4 (`qwen4-35b-a3b.mq4-xts`).
    const Q35_TRUNK_INDEX: &str =
        "fb8599ef30f0614d002fe68e8dacc9085365743d309be2560c46defa1af56775";
    const Q35_Q8_INDEX: &str = "424ffd24d19383fb8300c24dbdcbefb0acd783900e2e7d9d0d28061a80e98794";

    #[test]
    fn q35_stock_builtin_record_validates_and_admits_for_this_build() {
        let json = builtin_record_for(&QWEN4_35B_GEOM, DType::MQ6G256V2, "stock").unwrap();
        let cal: Calibration = serde_json::from_str(json).unwrap();
        cal.validate(&QWEN4_35B).unwrap();
        assert_eq!(cal.key.build, calibration_build_identity());
        assert_eq!(cal.key.trunk_route, "stock");
        assert_eq!(cal.key.model_trunk_index_sha256, Q35_TRUNK_INDEX);
        let key = calibration_key(
            "gfx1151",
            "0000:c0:00.0",
            "1.1.2.65",
            "7.3.0-rc7-perfopt+",
            Q35_TRUNK_INDEX,
            "stock",
        );
        cal.key_matches(&key).unwrap();
        let mut other_source = key.clone();
        // The published Q8_0 file has the same widths as MQ6.
        other_source.model_trunk_index_sha256 = Q35_Q8_INDEX.into();
        assert_eq!(
            cal.clone().bind_builtin(&other_source),
            Err("calibration key mismatch: model_trunk_index_sha256".into())
        );
        assert!(!auto_admission(&QWEN4_35B, &cal, &key).unwrap().is_empty());
        let (_, source) = load_calibration_for(
            &QWEN4_35B_GEOM,
            DType::MQ6G256V2,
            "/nonexistent/npu-trunk-35b.json",
            "stock",
        )
        .unwrap();
        assert_eq!(source, "builtin");
    }

    #[test]
    fn q35_q8_stock_pairs_only_with_the_matching_index() {
        use hipfire_runtime::coproc::{crossover, executable_plan_for, plan_executable, Step};
        assert!(
            builtin_record_for(&QWEN4_35B_GEOM, DType::Q8_0, "overlay:gfx1151-zab-v1").is_none()
        );
        let (mut cal, source) = load_calibration_for(
            &QWEN4_35B_GEOM,
            DType::Q8_0,
            "/nonexistent/npu-trunk-35b-q8.json",
            "stock",
        )
        .unwrap();
        assert_eq!(source, "builtin");
        let key = calibration_key(
            "gfx1151",
            "0000:c5:00.0",
            "1.1.2.65",
            "7.3.1-cachyos-lto",
            Q35_Q8_INDEX,
            "stock",
        );
        cal.key_matches(&key).unwrap();
        let families = auto_admission(&QWEN4_35B, &cal, &key).unwrap();
        let armed = crossover(&QWEN4_35B, &cal, families.into());
        for rows in [16384, 57344] {
            let plan = plan_executable(&QWEN4_35B, &cal, families.into(), rows);
            let exec = executable_plan_for(&QWEN4_35B, &cal, families.into(), &plan, rows, armed);
            assert!(
                exec.steps.iter().any(|s| matches!(s, Step::Pipe { .. })),
                "{rows}"
            );
        }
        let mut mq6 = key;
        mq6.model_trunk_index_sha256 = Q35_TRUNK_INDEX.into();
        assert_eq!(
            cal.bind_builtin(&mq6),
            Err("calibration key mismatch: model_trunk_index_sha256".into())
        );
    }

    #[test]
    fn q35_q8_wrong_source_override_is_refused_not_replaced() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("src/npu_trunk/calibrations/halo-xdna2-35b-a3b-v1.json");
        let (cal, source) =
            load_calibration_for(&QWEN4_35B_GEOM, DType::Q8_0, path, "stock").unwrap();
        assert_eq!(source, "file");
        let mut key = cal.key.clone();
        key.model_trunk_index_sha256 = Q35_Q8_INDEX.into();
        assert_eq!(
            auto_admission(&QWEN4_35B, &cal, &key).unwrap_err(),
            "calibration key mismatch: model_trunk_index_sha256"
        );
    }

    #[test]
    fn q35_overlay_route_has_no_builtin_record_so_a_missing_file_is_an_error() {
        let route = "overlay:gfx1151-zab-v1";
        assert_eq!(
            builtin_record_for(&QWEN4_35B_GEOM, DType::MQ6G256V2, route),
            None
        );
        let err = load_calibration_for(
            &QWEN4_35B_GEOM,
            DType::MQ6G256V2,
            "/nonexistent/npu-trunk-35b.json",
            route,
        )
        .unwrap_err();
        assert!(
            err.contains("Qwen4-35B-A3B") && err.contains("no built-in record"),
            "{err}"
        );
    }

    #[test]
    fn flash_next_keeps_its_builtin_records() {
        for route in ["stock", "overlay:gfx1151-zab-v1"] {
            assert_eq!(
                builtin_record_for(&FLASH_NEXT_GEOM, DType::MQ6G256V2, route),
                Some(builtin_record(route))
            );
            let (_, source) = load_calibration_for(
                &FLASH_NEXT_GEOM,
                DType::MQ6G256V2,
                "/nonexistent/npu-trunk.json",
                route,
            )
            .unwrap();
            assert_eq!(source, "builtin");
        }
    }
}

#[cfg(all(test, unix))]
mod host_facts_tests {
    use super::*;

    struct TempRoot(std::path::PathBuf);
    impl TempRoot {
        fn new(tag: &str) -> Self {
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let dir = std::env::temp_dir().join(format!(
                "hipfire-host-facts-{tag}-{}-{nanos}",
                std::process::id()
            ));
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
        fn put(&self, rel: &str, text: &str) {
            let path = self.0.join(rel);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, text).unwrap();
        }
    }
    impl Drop for TempRoot {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn host_facts_stock_kernel_fixture() {
        let root = TempRoot::new("stock");
        root.put("proc/sys/kernel/osrelease", "7.2.8\n");
        root.put(
            "sys/bus/pci/devices/0000:c0:00.0/iommu_group/type",
            "DMA-FQ\n",
        );
        root.put("sys/class/accel/accel0/device/iommu_group/type", "DMA-FQ\n");
        fs::create_dir_all(root.0.join("sys/module/amdxdna")).unwrap();
        root.put("sys/class/accel/accel0/device/fw_version", "1.1.2.65\n");
        assert_eq!(
            host_facts_from(&root.0, Some("0000:C0:00.0")),
            "kernel=7.2.8 iommu=gpu:DMA-FQ,npu:DMA-FQ amdxdna=in-tree npu_fw=1.1.2.65"
        );
    }

    #[test]
    fn host_facts_perfopt_kernel_fixture() {
        let root = TempRoot::new("perfopt");
        root.put("proc/sys/kernel/osrelease", "7.3.0-rc7-perfopt+\n");
        root.put(
            "sys/bus/pci/devices/0000:c0:00.0/iommu_group/type",
            "identity\n",
        );
        root.put(
            "sys/class/accel/accel0/device/iommu_group/type",
            "identity\n",
        );
        root.put("sys/module/amdxdna/version", "2.21.0\n");
        root.put("sys/class/accel/accel0/device/fw_version", "1.1.2.65\n");
        assert_eq!(host_facts_from(&root.0, Some("0000:c0:00.0")),
            "kernel=7.3.0-rc7-perfopt+ iommu=gpu:identity,npu:identity amdxdna=2.21.0 npu_fw=1.1.2.65");
    }

    #[test]
    fn host_facts_missing_values_are_unknown() {
        let root = TempRoot::new("empty");
        let unknown = "kernel=unknown iommu=gpu:unknown,npu:unknown amdxdna=unknown npu_fw=unknown";
        assert_eq!(host_facts_from(&root.0, Some("0000:c0:00.0")), unknown);
        assert_eq!(host_facts_from(&root.0, None), unknown);
        root.put("sys/bus/pci/devices/0000:c0:00.0/iommu_group/type", "DMA\n");
        root.put("proc/sys/kernel/osrelease", "7.2.8\n");
        assert_eq!(
            host_facts_from(&root.0, None),
            "kernel=7.2.8 iommu=gpu:unknown,npu:unknown amdxdna=unknown npu_fw=unknown"
        );
    }

    #[test]
    fn host_facts_struct_fields_match_the_line() {
        let root = TempRoot::new("fields");
        root.put("proc/sys/kernel/osrelease", "7.3.0-rc7-perfopt+\n");
        root.put(
            "sys/bus/pci/devices/0000:c0:00.0/iommu_group/type",
            "identity\n",
        );
        root.put("sys/class/accel/accel0/device/iommu_group/type", "DMA-FQ\n");
        fs::create_dir_all(root.0.join("sys/module/amdxdna")).unwrap();
        let facts = HostFacts::read(&root.0, Some("0000:C0:00.0"));
        assert_eq!(
            facts,
            HostFacts {
                kernel: Some("7.3.0-rc7-perfopt+".into()),
                iommu_gpu: Some("identity".into()),
                iommu_npu: Some("DMA-FQ".into()),
                amdxdna: Some("in-tree".into()),
                npu_fw: None,
            }
        );
        assert_eq!(
            facts.to_string(),
            host_facts_from(&root.0, Some("0000:C0:00.0"))
        );
        assert_eq!(facts.to_string(),
            "kernel=7.3.0-rc7-perfopt+ iommu=gpu:identity,npu:DMA-FQ amdxdna=in-tree npu_fw=unknown");
    }
}

#[cfg(all(test, target_os = "linux"))]
mod pin_tests {
    use super::*;

    #[test]
    fn serving_trunk_pins_two_banks_of_userptr_arenas() {
        // 2 x (A 8192x2880 + GdnIn C 272,629,760 + QsaIn C 230,686,720 + seven 4 KiB pages).
        assert_eq!(trunk_pin_bytes(), 1_053_876_224);
        assert_eq!(bounded_memlock_bytes(trunk_pin_bytes()), 1_318_060_032);
    }
}
