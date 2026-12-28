// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! HFQ (.hfq) file loader for hipfire-native Q4_F16 quantized models.

use crate::llama::{
    f16_to_f32, EmbeddingFormat, LayerWeights, LlamaConfig, LlamaWeights, ModelArch, WeightTensor,
};
use crate::model_load::{load_weights as rt_load_weights, LoadedWeights, WeightSource};
use crate::model_source::{
    capture_file_identity, read_file_exact_at, read_file_nowait_at, verify_path_identity,
    ModelSource, SourceError, SourceFileIdentity, SourceFormat, SourceIdentity,
    SourceRangeDescriptor, SourceRangeIdentity, SourceReader, SourceReaderImpl,
};
use crate::offload::LayerResidency;
use crate::ple_hot_store::NowaitRead;
use crate::ple_sidecar::PleRowsFile;
use crate::weight_backend::{
    decode_raw_codec, flat_name_candidates, load_embedding, raw_codec, resolve_lm_head,
    reupload_f16_as_f32, upload_decoded_bytes, HfqBackend, MemoryTarget, WeightBackend,
};
use crate::weight_manifest::WeightResidency;
use hip_bridge::{HipError, HipResult};
use memmap2::Mmap;
use rdna_compute::{DType, Gpu, GpuTensor};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::Arc;

/// High bit in the legacy HFQM version word indicating an appended metadata
/// overlay. The low 31 bits remain the base container version, so the updated
/// generic reader validates the extension and exposes `format_version == 1`.
/// Strict architecture readers from before this extension compare the raw
/// version word and intentionally reject overlaid files; that discoverable
/// rejection is why an updated reader is required for repaired artifacts.
const HFQ_METADATA_OVERLAY_FLAG: u32 = 1 << 31;
const HFQ_BASE_FORMAT_VERSION: u32 = 1;
const HFQ_METADATA_OVERLAY_SCHEMA: u32 = 1;
const HFQ_METADATA_OVERLAY_MAX_BYTES: usize = 64 * 1024 * 1024;
/// Footer layout: metadata bytes, u64 length, u32 schema, 32-byte SHA-256,
/// and this eight-byte magic. Its fixed tail lets readers find the overlay
/// without changing the legacy metadata/data offsets.
const HFQ_METADATA_OVERLAY_MAGIC: &[u8; 8] = b"HFQMDOV1";
const HFQ_METADATA_OVERLAY_FOOTER_LEN: usize = 8 + 4 + 32 + 8;
/// Append one generic metadata overlay without moving the legacy tensor index
/// or payload. The overlay is fsynced before the version pointer is committed;
/// readers that see a torn/invalid pointer fail closed instead of silently
/// falling back to stale metadata. A second committed overlay is rejected:
/// replacement callers must start from the original artifact, not stack stale
/// metadata generations.
pub fn append_hfq_metadata_overlay(path: &Path, metadata_json: &str) -> std::io::Result<()> {
    if metadata_json.len() > HFQ_METADATA_OVERLAY_MAX_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "HFQ metadata overlay is {} bytes, above {}-byte limit",
                metadata_json.len(),
                HFQ_METADATA_OVERLAY_MAX_BYTES
            ),
        ));
    }
    let metadata_value: serde_json::Value =
        serde_json::from_str(metadata_json).map_err(|error| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("HFQ metadata overlay is not valid JSON: {error}"),
            )
        })?;
    if !metadata_value.is_object() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "HFQ metadata overlay must be a JSON object",
        ));
    }

    let mut file = OpenOptions::new().read(true).write(true).open(path)?;
    let mut header = [0_u8; 32];
    file.read_exact(&mut header)?;
    if &header[..4] != b"HFQM" {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("{}: bad HFQ magic", path.display()),
        ));
    }
    let raw_version = u32::from_le_bytes(header[4..8].try_into().unwrap());
    if raw_version & !HFQ_METADATA_OVERLAY_FLAG != HFQ_BASE_FORMAT_VERSION {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "{}: unsupported HFQ format version {}; this model file was written by a newer hipfire. Update hipfire (`hipfire update`) or re-download a compatible build of the model",
                path.display(),
                raw_version & !HFQ_METADATA_OVERLAY_FLAG
            ),
        ));
    }
    if raw_version & HFQ_METADATA_OVERLAY_FLAG != 0 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            format!(
                "{}: metadata overlay already committed; refusing a second overlay",
                path.display()
            ),
        ));
    }
    let metadata_offset = u64::from_le_bytes(header[16..24].try_into().unwrap());
    let data_offset = u64::from_le_bytes(header[24..32].try_into().unwrap());
    let file_len = file.metadata()?.len();
    if metadata_offset != 32 || metadata_offset > data_offset || data_offset > file_len {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "{}: invalid HFQ metadata/data offsets {metadata_offset}/{data_offset} \
                 for {file_len}-byte file",
                path.display()
            ),
        ));
    }
    // Validate the complete legacy container before appending. This also
    // rejects a previously torn overlay pointer rather than stacking another
    // overlay on an already ambiguous file.
    let _ = HfqFile::open(path)?;

    let digest = Sha256::digest(metadata_json.as_bytes());
    file.seek(SeekFrom::End(0))?;
    file.write_all(metadata_json.as_bytes())?;
    file.write_all(&(metadata_json.len() as u64).to_le_bytes())?;
    file.write_all(&HFQ_METADATA_OVERLAY_SCHEMA.to_le_bytes())?;
    file.write_all(&digest)?;
    file.write_all(HFQ_METADATA_OVERLAY_MAGIC)?;
    file.sync_all()?;

    let committed_version = raw_version | HFQ_METADATA_OVERLAY_FLAG;
    file.seek(SeekFrom::Start(4))?;
    file.write_all(&committed_version.to_le_bytes())?;
    file.sync_all()?;
    Ok(())
}

fn read_hfq_metadata_overlay(mmap: &Mmap, payload_end: usize) -> std::io::Result<String> {
    let file_len = mmap.len();
    if file_len < HFQ_METADATA_OVERLAY_FOOTER_LEN {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "HFQ metadata overlay footer is truncated",
        ));
    }
    let footer_start = file_len - HFQ_METADATA_OVERLAY_FOOTER_LEN;
    let metadata_len = u64::from_le_bytes(mmap[footer_start..footer_start + 8].try_into().unwrap());
    let metadata_len = usize::try_from(metadata_len).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "HFQ metadata overlay length does not fit usize",
        )
    })?;
    if metadata_len == 0 || metadata_len > HFQ_METADATA_OVERLAY_MAX_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "HFQ metadata overlay length {metadata_len} is outside 1..={HFQ_METADATA_OVERLAY_MAX_BYTES}"
            ),
        ));
    }
    let schema = u32::from_le_bytes(
        mmap[footer_start + 8..footer_start + 12]
            .try_into()
            .unwrap(),
    );
    if schema != HFQ_METADATA_OVERLAY_SCHEMA {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("unsupported HFQ metadata overlay schema {schema}"),
        ));
    }
    if &mmap[footer_start + 44..footer_start + 52] != HFQ_METADATA_OVERLAY_MAGIC {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "HFQ metadata overlay magic is missing or corrupt",
        ));
    }
    let metadata_start = footer_start.checked_sub(metadata_len).ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "HFQ metadata overlay length underflows file bounds",
        )
    })?;
    if metadata_start < payload_end {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "HFQ metadata overlay starts at {metadata_start}, before payload end {payload_end}"
            ),
        ));
    }
    let bytes = &mmap[metadata_start..footer_start];
    let expected = Sha256::digest(bytes);
    if expected.as_slice() != &mmap[footer_start + 12..footer_start + 44] {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "HFQ metadata overlay checksum mismatch",
        ));
    }
    let metadata = std::str::from_utf8(bytes).map_err(|error| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("HFQ metadata overlay is not UTF-8: {error}"),
        )
    })?;
    let value: serde_json::Value = serde_json::from_str(metadata).map_err(|error| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("HFQ metadata overlay JSON is invalid: {error}"),
        )
    })?;
    if !value.is_object() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "HFQ metadata overlay JSON must be an object",
        ));
    }
    Ok(metadata.to_string())
}

/// Drop page cache for a file byte range via posix_fadvise(FADV_DONTNEED).
/// On unified-memory APUs (e.g. Strix Halo), mmap'd model data and
/// hipMalloc'd GPU copies share physical RAM — without this, loading
/// a 65 GB model consumes ~130 GB (mmap cache + GPU copy).
/// Note: madvise(MADV_DONTNEED) does NOT work on MAP_SHARED file-backed
/// mappings (memmap2 default). posix_fadvise on the fd does.
#[cfg(unix)]
fn fadvise_dontneed(fd: std::os::unix::io::RawFd, offset: usize, len: usize) {
    unsafe {
        libc::posix_fadvise(
            fd,
            offset as libc::off_t,
            len as libc::off_t,
            libc::POSIX_FADV_DONTNEED,
        );
    }
}

#[cfg(not(unix))]
fn fadvise_dontneed(_fd: i32, _offset: usize, _len: usize) {}

/// One positioned read (`pread` on unix, `seek_read` on Windows) that does not
/// need the file's mmap. Neither call is guaranteed to fill the buffer.
#[cfg(any(unix, windows))]
fn file_read_at(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<usize> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_at(buf, offset)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        file.seek_read(buf, offset)
    }
}

/// Fill `buf` from `read_at(chunk, absolute_offset)`, looping over short
/// reads and retrying `Interrupted`. Returns the bytes filled and the error
/// that stopped the loop, if any. `total < buf.len()` with no error means EOF:
/// the file is shorter than the index claims, so the caller must refuse rather
/// than serve the untouched (zero-initialized) tail as tensor data.
///
/// Platform-neutral so the offset/short-read/EOF logic is unit-tested on every
/// target; [`file_read_at`] supplies the OS call.
#[cfg(any(unix, windows, test))]
fn read_positional_exact(
    mut read_at: impl FnMut(&mut [u8], u64) -> std::io::Result<usize>,
    offset: u64,
    buf: &mut [u8],
) -> (usize, Option<std::io::Error>) {
    let mut total = 0usize;
    while total < buf.len() {
        let Some(absolute) = offset.checked_add(total as u64) else {
            return (
                total,
                Some(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "read offset overflows u64",
                )),
            );
        };
        match read_at(&mut buf[total..], absolute) {
            Ok(0) => break,
            Ok(n) => total += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return (total, Some(e)),
        }
    }
    (total, None)
}

/// The only tensor a head overlay may carry.
const HEAD_TENSOR_NAME: &str = "lm_head.weight";

impl HfqFile {
    /// Start a background parallel cache warmer: N worker threads pread the
    /// data region chunk-sequentially into the page cache while the loader
    /// uploads tensors. Rationale (measured 2026-08-22, gfx1100 + btrfs md0):
    /// a single `FADV_WILLNEED` does not saturate the array (~1.7 GB/s
    /// effective serial reads), while 6 concurrent readers reach ~4.5 GB/s;
    /// overlapping those reads with H2D uploads hides most of the disk time.
    /// No-op when page-cache eviction is enabled (UMA — warming would double
    /// RAM pressure). The returned guard stops the workers on drop.
    #[cfg(unix)]
    pub fn start_cache_warmup(&self) -> CacheWarmerGuard {
        if self.evict_page_cache || self.mostly_page_cached() {
            return CacheWarmerGuard::empty();
        }
        let end = self
            .tensors
            .last()
            .map(|t| t.data_offset + t.data_size)
            .unwrap_or(0);
        if end == 0 {
            return CacheWarmerGuard::empty();
        }
        const CHUNK: usize = 16 << 20;
        // Measured 2026-08-23 on gfx1100 + btrfs md0, time-to-99%-resident for
        // a 5.3 GB mq4 after drop_caches: 4 threads 3.69 GB/s, 8 threads
        // 4.58 GB/s, 12 threads 5.00 GB/s (plateau = array sequential
        // ceiling). 8 captures most of the win without a small army of
        // threads competing with the upload thread.
        const THREADS: usize = 8;
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let next = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let path = self.path.clone();
        let mut handles = Vec::with_capacity(THREADS);
        for _ in 0..THREADS {
            let stop = stop.clone();
            let next = next.clone();
            let path = path.clone();
            // Fallible spawn: under thread exhaustion (RLIMIT_NPROC, cgroup
            // pids.max) `thread::spawn` would panic mid-load and kill the
            // daemon. Degrade instead — fewer warmers only costs disk
            // bandwidth; zero means the upload proceeds unwarmed.
            match std::thread::Builder::new()
                .name("hfq-cache-warmer".into())
                .spawn(move || {
                    let Ok(file) = std::fs::File::open(&path) else {
                        return;
                    };
                    use std::os::unix::io::AsRawFd;
                    let fd = file.as_raw_fd();
                    let mut buf = vec![0u8; CHUNK];
                    loop {
                        if stop.load(std::sync::atomic::Ordering::Relaxed) {
                            return;
                        }
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let off = i * CHUNK;
                        if off >= end {
                            return;
                        }
                        let len = CHUNK.min(end - off);
                        let mut got = 0usize;
                        while got < len {
                            let n = unsafe {
                                libc::pread(
                                    fd,
                                    buf[got..].as_mut_ptr() as *mut libc::c_void,
                                    len - got,
                                    (off + got) as libc::off_t,
                                )
                            };
                            if n <= 0 {
                                return;
                            }
                            got += n as usize;
                        }
                    }
                }) {
                Ok(handle) => handles.push(handle),
                Err(_) => break,
            }
        }
        if handles.is_empty() {
            return CacheWarmerGuard::empty();
        }
        CacheWarmerGuard {
            stop,
            handles: Some(handles),
        }
    }

    /// Fraction of data pages already resident in the page cache, via
    /// `mincore` over an untouched shared mapping (mapping does not fault
    /// pages in, so this is free). Used to skip the warmer when a repeat
    /// load would only re-copy an already-resident file.
    #[cfg(unix)]
    pub fn mostly_page_cached(&self) -> bool {
        let end = self
            .tensors
            .last()
            .map(|t| t.data_offset + t.data_size)
            .unwrap_or(0);
        if end == 0 {
            return false;
        }
        let Ok(file) = std::fs::File::open(&self.path) else {
            return false;
        };
        let Ok(mmap) = (unsafe { memmap2::Mmap::map(&file) }) else {
            return false;
        };
        let page = 4096usize;
        let n_pages = mmap.len().div_ceil(page);
        let mut vec = vec![0u8; n_pages];
        let rc = unsafe {
            libc::mincore(
                mmap.as_ptr() as *mut libc::c_void,
                mmap.len(),
                vec.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return false;
        }
        let resident = vec.iter().filter(|b| *b & 1 != 0).count();
        resident * 100 >= n_pages * 90
    }

    /// [`Self::mostly_page_cached`] memoized per file instance. The probe
    /// maps + mincores the whole multi-GB file (~0.4 s on an 18.8 GB model),
    /// so callers inside a layer sweep must not re-run it per layer — but the
    /// answer belongs to THIS file: a process-global memo goes stale when the
    /// daemon swaps models (a warm model A would make a cold model B take the
    /// zero-copy path and soft-fault serially at ~0.25 GB/s).
    #[cfg(unix)]
    pub fn mostly_page_cached_memo(&self) -> bool {
        match self.pages_resident_memo.get() {
            1 => true,
            2 => false,
            _ => {
                let resident = self.mostly_page_cached();
                self.pages_resident_memo.set(if resident { 1 } else { 2 });
                resident
            }
        }
    }

    /// Non-unix fallback: no mincore probe available; never pre-detected as
    /// cached (callers fall back to the pread path).
    #[cfg(not(unix))]
    pub fn mostly_page_cached_memo(&self) -> bool {
        false
    }

    /// Non-unix fallback: never pre-detected as cached.
    #[cfg(not(unix))]
    fn mostly_page_cached(&self) -> bool {
        false
    }

    /// Non-unix fallback: nothing to warm.
    #[cfg(not(unix))]
    pub fn start_cache_warmup(&self) -> CacheWarmerGuard {
        CacheWarmerGuard::empty()
    }
}

/// Stops the cache-warmup workers when dropped (load finished or abandoned).
pub struct CacheWarmerGuard {
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    #[cfg(unix)]
    handles: Option<Vec<std::thread::JoinHandle<()>>>,
    #[cfg(not(unix))]
    handles: Option<()>,
}

impl CacheWarmerGuard {
    fn empty() -> Self {
        Self {
            stop: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
            handles: None,
        }
    }
}

#[cfg(unix)]
impl Drop for CacheWarmerGuard {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        if let Some(handles) = self.handles.take() {
            for h in handles {
                let _ = h.join();
            }
        }
    }
}

/// Message for HFQ quant-type ids that were removed from the format. Ids 28/29
/// (formerly PARO4G128 / PARO4G128T) stay reserved and are never reused.
pub const REMOVED_QUANT_TYPE_MSG: &str = "ParoQuant was removed in 0.5.0 (qt 28/29: PARO4G128/PARO4G128T); re-quantize the model with a supported format such as MQ4 (hipfire quantize) or pull a non-Paro registry model";

/// Refusal for a safetensors model directory on a route whose only directory
/// loader was the ParoQuant one.
pub const REMOVED_SAFETENSORS_DIR_MSG: &str = "ParoQuant safetensors directories were removed in 0.5.0; this model directory cannot be loaded — convert it to an HFQ file with `hipfire quantize` (e.g. MQ4) or pull a non-Paro registry model";

/// `Some(message)` when `qt` is a quant-type id removed from the format (28/29),
/// so every decoder that reads qt numbers can refuse with the same text.
pub fn removed_quant_type_error(qt: u32) -> Option<&'static str> {
    match qt {
        28 | 29 => Some(REMOVED_QUANT_TYPE_MSG),
        _ => None,
    }
}

#[derive(Clone)]
pub struct HfqTensorInfo {
    pub name: String,
    pub quant_type: u8, // serialized QuantType byte (e.g. 13=MQ4G256, 15=MQ6G256, 31=MQ5G256); see hipfire-quantize QuantType enum
    pub shape: Vec<u32>,
    pub group_size: u32,
    pub data_offset: usize,
    pub data_size: usize,
}
/// Ordered absolute tensor manifest entry for source identity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HfqTensorManifestEntry {
    pub name: String,
    pub quant_type: u8,
    pub shape: Vec<u32>,
    pub group_size: u32,
    pub data_offset: usize,
    pub data_size: usize,
}

/// Exact immutable source seal for an HFQ file.
///
/// Equality is exact byte/field equality over canonical path, platform file
/// identity (dev/ino), file length, mtime, arch, metadata_json, and the
/// ordered absolute tensor manifest (name, quant_type, shape, group_size,
/// data_offset, data_size). The opened base offset is captured through the
/// absolute data_offset values. This is an immutable value; callers store it
/// behind an `Arc` and never mutate it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HfqSourceIdentity {
    pub canonical_path: std::path::PathBuf,
    pub dev: u64,
    pub ino: u64,
    pub len: u64,
    pub mtime_secs: i64,
    pub mtime_nanos: u32,
    pub arch_id: u32,
    pub metadata_json: String,
    pub manifest: Vec<HfqTensorManifestEntry>,
}
/// Positional reader for one HFQ container file. The effective source identity
/// may contain a base and an overlay, but this reader targets exactly one of
/// those sealed files.
struct HfqRangeReader {
    identity: Arc<SourceIdentity>,
    /// The container's own open file, shared by every range of it: one
    /// descriptor per HFQ file however many ranges are live (a Flash-Next EP
    /// rank keeps ~130 ranges for its lifetime; a descriptor each ran a
    /// many-rank load into `RLIMIT_NOFILE`). Reads are positional.
    file: Arc<File>,
    file_identity: SourceFileIdentity,
    /// The file's `evict_page_cache` policy when the range was taken: the
    /// weight upload's bytes are dropped from the page cache after upload.
    evict_after_upload: bool,
}

impl SourceReaderImpl for HfqRangeReader {
    fn identity(&self) -> &SourceIdentity {
        self.identity.as_ref()
    }

    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> Result<(), SourceError> {
        // The effective seal includes every participating file. Check all of
        // them, not only the selected base/overlay shard, so a changed base
        // cannot be hidden by a still-readable overlay range.
        for expected in &self.identity.files {
            verify_path_identity(expected)?;
        }
        read_file_exact_at(&self.file, &self.file_identity, offset, dst)
    }

    fn read_nowait_at(&self, offset: u64, dst: &mut [u8]) -> Result<NowaitRead, SourceError> {
        for expected in &self.identity.files {
            verify_path_identity(expected)?;
        }
        read_file_nowait_at(&self.file, &self.file_identity, offset, dst)
    }

    fn release_uploaded(&self, offset: u64, len: u64) {
        #[cfg(unix)]
        if self.evict_after_upload {
            use std::os::unix::io::AsRawFd;
            fadvise_dontneed(self.file.as_raw_fd(), offset as usize, len as usize);
        }
    }
}

/// Author-recommended sampling defaults baked into a .hfq's
/// `generation_config` metadata, surfaced by [`HfqFile::recommended_sampling`].
/// Each field is independently `Option` so the consumer can fall through to its
/// own default per-knob. `repeat_penalty` is HF's `repetition_penalty` under
/// the daemon's field name.
#[derive(Debug, Clone, Copy, Default)]
pub struct RecommendedSampling {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<u32>,
    pub repeat_penalty: Option<f32>,
}

/// Backs [`HfqFile::open_count`].
static HFQ_OPEN_COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub struct HfqFile {
    /// Open container file, shared with every range reader handed out by
    /// [`Self::tensor_range`] / [`Self::span_range`].
    _file: Arc<File>,
    /// Path used to open the file. Exposed via [`Self::path`] so the
    /// weight pager can open its own file handle for paged reads without
    /// going through this struct (cleanly separates HfqFile's mmap-based
    /// tensor lookup from the pager's pread/io_uring transport).
    path: std::path::PathBuf,
    /// File identity captured when the container was opened. Range readers
    /// compare the live file against this seal before every positional read.
    source_file_identity: SourceFileIdentity,
    /// mmap for tensor data access on discrete-GPU systems where GPU VRAM
    /// is separate from system RAM (no double-buffering cost).
    /// `None` on unified-memory APUs (Strix Halo etc.) where mmap pages
    /// and hipMalloc share physical RAM — keeping the mmap alive doubles
    /// memory consumption. Dropped after header/index parsing via
    /// `drop_mmap()`. When `None`, all tensor reads go through `pread`.
    mmap: Option<Mmap>,
    /// HFQM container format version from the immutable header.
    pub format_version: u32,
    /// Original metadata JSON from the HFQM container.
    pub metadata_json: String,
    pub arch_id: u32,
    mq4v2_symmetric: bool,
    /// Artifact-level MQ3V2 symmetric grid contract (`mq3v2.symmetric` metadata).
    /// When true, every qt49 group stores `z = f16(-4·d)` (code 4 = 0).
    mq3v2_symmetric: bool,
    tensors: Vec<HfqTensorInfo>,
    tensor_map: HashMap<String, usize>,
    /// Reusable read buffer for pread-based tensor reads.
    /// Avoids page cache buildup on unified-memory APUs where mmap pages
    /// can't be evicted while the mapping exists (FADV_DONTNEED is ignored
    /// for mmap'd regions per Linux kernel docs).
    pread_buf: std::cell::RefCell<Vec<u8>>,
    /// Whether tensor reads evict their pages after reading
    /// (`posix_fadvise(DONTNEED)`). Defaults to `true` — the historical
    /// behavior, required on unified-memory APUs where cached model pages
    /// compete 1:1 with hipMalloc'd VRAM staging in system RAM. Discrete-GPU
    /// loaders should disable this via [`Self::set_evict_page_cache`] so
    /// repeat loads hit the page cache and kernel readahead works; measured
    /// 2026-08-22 on gfx1100: fadvise-per-tensor forces a full disk re-read
    /// of the model on every load (~1.3 GB/s effective vs multi-GB/s cache).
    /// Range descriptors ([`Self::tensor_range`]) capture it: the weight
    /// upload of a range drops each chunk after uploading it, while other
    /// range reads (PLE rows) keep their pages.
    evict_page_cache: bool,
    /// Memoized result of [`Self::mostly_page_cached`] for THIS file:
    /// 0 = not probed, 1 = resident, 2 = not resident. Per-instance (not a
    /// process global) so loading a second model in the same daemon probes
    /// its own file instead of inheriting the previous model's answer.
    pages_resident_memo: std::cell::Cell<u8>,
    /// Optional overlay HFQ whose tensors shadow this file's by name (the
    /// REAP load-time splice, SP3). When `Some`, every tensor read method
    /// consults the overlay first and falls back to the base. When `None`
    /// (the common case), every read path is byte-identical to pre-overlay
    /// behavior — each overlay check is gated on `self.overlay.is_some()`.
    overlay: Option<Box<HfqFile>>,
    /// Absolute file offset of the data section (see [`Self::data_offset`]).
    data_offset: u64,
    /// Optional PLE row sidecar bound by [`Self::attach_ple_rows`]. `None`
    /// (the default) leaves every read path untouched; it takes no part in
    /// the effective source identity, overlays, or `tensor_range`.
    ple_rows: Option<PleRowsFile>,
}

impl HfqFile {
    pub fn open(path: &Path) -> std::io::Result<Self> {
        let reap_plan = hipfire_config::developer_var("HIPFIRE_REAP_PLAN")
            .ok()
            .map(std::path::PathBuf::from);
        Self::open_with_reap_plan(path, reap_plan.as_deref())
    }
    pub fn mq4v2_symmetric(&self) -> bool {
        self.mq4v2_symmetric
    }

    /// Header-only sibling of [`Self::open`]: the container's `arch_id` from
    /// its 32-byte header, no mmap, no metadata parse, no tensor index.
    ///
    /// Delegates to [`hipfire_registry::probe_hfq_arch_id`], which
    /// owns the header layout (the one [`Self::open_at_offset`] parses) so the
    /// registry's local-file classification and the loader cannot drift. `Err`
    /// for anything that is not a container, or is shorter than one.
    pub fn probe_arch_id(path: &Path) -> std::io::Result<u32> {
        hipfire_registry::probe_hfq_arch_id(path)
    }
    /// True when the HFQ metadata carries `mq3v2.symmetric = 1` (or `true`).
    /// Open-time validation has already enforced the qt49 zero contract when
    /// this returns true; absent marker remains the legacy asymmetric path.
    pub fn mq3v2_symmetric(&self) -> bool {
        self.mq3v2_symmetric
    }

    /// Validate every effective qt49 (MQ3G256V2) group's symmetric zero contract.
    ///
    /// For each 104-byte group, both fp16 zero fields must equal
    /// `f16(-4 * f16_to_f32(d))`. A half with `d == 0` must store ±0 zero and
    /// an all-code-4 payload. Streams group-sized reads (mmap slice or pread)
    /// so Halo-sized artifacts are not pulled into a single allocation.
    /// When `mq3v2.symmetric` is set, at least one qt49 group is required.
    pub fn validate_mq3v2_symmetric_groups(&self) -> Result<(), String> {
        validate_mq3v2_symmetric_groups_impl(self)
    }

    /// `open` with the REAP plan injected instead of taken from process config.
    ///
    /// Public because the process config is a START-TIME SNAPSHOT
    /// (`hipfire_config::active_or_local_process_config` is a `OnceLock`), so a
    /// test that does `set_var("HIPFIRE_REAP_PLAN")` then `open()` only works if
    /// it happens to be the first thing in the process to read config — an
    /// order-dependent coin flip. Inject the plan here instead.
    pub fn open_with_reap_plan(path: &Path, reap_plan: Option<&Path>) -> std::io::Result<Self> {
        let mut f = Self::open_at_offset(path, 0)?;
        // REAP load-time overlay splice (SP3): when the process policy points
        // at a dir containing `overlay.hfq`, attach it so its re-quantized
        // tensors shadow the base by name. Opened via `open_at_offset` (NOT
        // `open`) so the overlay does NOT recursively auto-attach. A mismatched
        // arch_id is logged and we proceed base-only — the safe default for
        // unrelated model opens that happen to share the process policy.
        if let Some(dir) = reap_plan {
            let ov_path = dir.join("overlay.hfq");
            if ov_path.exists() {
                // NOTE: a failure to attach (unreadable overlay, arch mismatch,
                // missing tensor, or shape mismatch) is logged and we proceed
                // base-only — the safe default for an unrelated model open that
                // merely shares the env var. The tradeoff (tracked on PR #445):
                // if the overlay WAS meant for this model but is broken, the
                // model silently loads UNPRUNED — watch stderr for this WARNING.
                match Self::open_at_offset(&ov_path, 0)
                    .map_err(|e| e.to_string())
                    .and_then(|ov| {
                        let n = ov.tensors.len();
                        f.attach_overlay(ov).map(|_| n)
                    }) {
                    Ok(n) => eprintln!(
                        "reap: overlay ACTIVE — {n} tensor(s) from {ov_path:?} shadow the base"
                    ),
                    Err(e) => eprintln!(
                        "reap: WARNING overlay at {ov_path:?} not attached, \
                         loading UNPRUNED base: {e}"
                    ),
                }
            }
        }
        Ok(f)
    }

    /// Attach a HEAD overlay: a single-tensor `.hfq` (built by
    /// `hipfire-quantize --head-only`) whose `lm_head.weight` shadows the
    /// base's, so one body can serve several head carriers.
    ///
    /// Same guards as [`Self::attach_overlay`] — matching arch_id, the name
    /// must already exist in the base, and the logical shape must match; only
    /// the quant tier may differ. Failure is an ERROR, not a warning: unlike
    /// the REAP path (where proceeding unpruned is a safe default for an
    /// unrelated model that merely shares an env var), a head overlay is
    /// requested explicitly, so silently serving the base's head would hand
    /// back a model the operator did not ask for.
    pub fn attach_head_overlay(&mut self, head_path: &Path) -> Result<(), String> {
        let ov = Self::open_at_offset(head_path, 0)
            .map_err(|e| format!("head overlay {head_path:?}: {e}"))?;
        self.attach_opened_head(ov, head_path)
    }

    /// Attach an already-open, range-validated head overlay file. Same entry
    /// guards as [`Self::attach_head_overlay`]; the open step lives with the
    /// caller so admission can validate and retain the effective base+head
    /// source before any teardown, and loading consumes it without reopening.
    pub fn attach_opened_head(&mut self, ov: HfqFile, head_path: &Path) -> Result<(), String> {
        // A head overlay must contain ONLY head tensors. Without this, passing
        // a full model to --head "succeeds": every name exists in the base with
        // a matching shape, so attach_overlay's guards all pass and the entire
        // model silently shadows itself. Caught by a negative control that
        // passed the base as its own overlay.
        let foreign: Vec<&str> = ov
            .tensors
            .iter()
            .map(|t| t.name.as_str())
            .filter(|n| *n != HEAD_TENSOR_NAME)
            .collect();
        if !foreign.is_empty() {
            return Err(format!(
                "head overlay {head_path:?}: expected only `{HEAD_TENSOR_NAME}`, found {} \
                 tensor(s) including `{}` — this looks like a full model, not a \
                 `hipfire-quantize --head-only` build",
                ov.tensors.len(),
                foreign[0],
            ));
        }
        if ov.tensors.is_empty() {
            return Err(format!("head overlay {head_path:?}: contains no tensors"));
        }
        let n = ov.tensors.len();
        self.attach_overlay(ov)
            .map_err(|e| format!("head overlay {head_path:?}: {e}"))?;
        eprintln!("  head overlay: {n} tensor(s) from {head_path:?} shadow the base");
        Ok(())
    }

    /// Attach an overlay whose tensors shadow this file's by name. Used by the
    /// REAP load-time splice (SP3). Errors if arch_id differs (wrong model).
    pub fn attach_overlay(&mut self, overlay: HfqFile) -> Result<(), String> {
        if overlay.arch_id != self.arch_id {
            return Err(format!(
                "reap overlay: arch_id {} != base arch_id {}",
                overlay.arch_id, self.arch_id
            ));
        }
        // A pure-shadow overlay only RE-quantizes existing tensors; it must not
        // introduce names absent from the base, and each shadow must have the
        // SAME logical shape as the base tensor it replaces (only the quant tier
        // — quant_type/group_size/data_size — may differ). The name check catches
        // an overlay built for a DIFFERENT model; the shape check catches two
        // same-arch checkpoints (e.g. a 0.8B vs 9B at the same arch_id) whose
        // tensors collide by name but differ in dimensions — splicing those would
        // silently corrupt the weights. Called BEFORE self.overlay is set, so
        // find_tensor_info searches only the base — correct.
        for ti in &overlay.tensors {
            match self.find_tensor_info(&ti.name) {
                None => {
                    return Err(format!(
                        "reap overlay: tensor '{}' not present in base — overlay likely built for a different model",
                        ti.name
                    ));
                }
                Some(base_ti) if base_ti.shape != ti.shape => {
                    return Err(format!(
                        "reap overlay: tensor '{}' shape {:?} != base shape {:?} — overlay built for a different model",
                        ti.name, ti.shape, base_ti.shape
                    ));
                }
                Some(_) => {}
            }
        }
        self.overlay = Some(Box::new(overlay));
        Ok(())
    }

    /// True when an overlay is attached (its tensors shadow the base).
    pub fn has_overlay(&self) -> bool {
        self.overlay.is_some()
    }

    /// Absolute file offset of the data section (the end of the header,
    /// metadata, tensor index and alignment padding).
    pub fn data_offset(&self) -> u64 {
        self.data_offset
    }

    /// Length of the container file as sealed when it was opened.
    pub fn file_len(&self) -> u64 {
        self.source_file_identity.len
    }

    /// sha256 of the file bytes `[0, data_offset)`: header, metadata JSON,
    /// tensor index and padding. This is what a PLE sidecar's
    /// `base_index_sha256` binds. Read with positional I/O from the open file,
    /// so it works after [`Self::drop_mmap`]; the sealed file identity is
    /// re-checked on every read.
    pub fn index_sha256(&self) -> std::io::Result<[u8; 32]> {
        const CHUNK: u64 = 1 << 20;
        let mut hasher = Sha256::new();
        let mut buf = vec![0u8; self.data_offset.min(CHUNK) as usize];
        let mut offset = 0u64;
        while offset < self.data_offset {
            let n = (self.data_offset - offset).min(buf.len() as u64) as usize;
            read_file_exact_at(
                &self._file,
                &self.source_file_identity,
                offset,
                &mut buf[..n],
            )
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))?;
            hasher.update(&buf[..n]);
            offset += n as u64;
        }
        Ok(hasher.finalize().into())
    }

    /// The split-base marker object (`hipfire_ple_rows`) from the effective
    /// metadata JSON, if present. Its fields are validated by
    /// [`Self::attach_ple_rows`].
    pub fn ple_rows_marker(&self) -> Option<serde_json::Value> {
        let metadata: serde_json::Value = serde_json::from_str(&self.metadata_json).ok()?;
        metadata
            .get(crate::ple_sidecar::PLE_BASE_MARKER_KEY)
            .cloned()
    }

    /// Bind a PLE row sidecar to this base. A monolithic base (embedded shard
    /// tensors, no marker) is bound to exactly one file: the sidecar must
    /// carry this file's length and sha256 over `[0, data_offset)`, and the
    /// embedded shards must match the sidecar's geometry (Q8_0
    /// `[rows_per_shard, row_width]`). A split base (marker, no shard
    /// tensors) is bound by row identity instead: the marker's geometry and
    /// `q8_rows_sha256` must equal the sidecar's geometry and
    /// `source_rows_sha256`; its own file length and index hash are free, so
    /// one sidecar serves every split base marked for the same rows. One
    /// attach only. The sidecar takes no part in the effective source
    /// identity, overlays or [`Self::tensor_range`].
    pub fn attach_ple_rows(&mut self, rows: PleRowsFile) -> Result<(), String> {
        use crate::ple_sidecar::{
            embedded_shard_count, ple_shard_name, short_hex, PLE_BASE_MARKER_KEY, Q8_QUANT_TYPE,
        };
        let sidecar = rows.path().display().to_string();
        let base = self.path.display().to_string();
        let table = rows.table();
        let (shard_count, rows_per_shard, row_width) =
            (rows.shard_count(), rows.rows_per_shard(), rows.row_width());
        let remedy = match rows.encoding() {
            crate::external_rows::RowEncoding::Q4Lm => {
                "delete it and run `hipfire ple derive --format q4 <model>` to rebuild it for this base, or re-pull the matching files with `hipfire pull <model tag> --ple q4`"
            }
            _ => "re-pull the matching base and sidecar files with `hipfire pull <model tag> --ple q8` (a q8 sidecar must match its base: the same file for a monolithic base, the same source rows for a split base)",
        };
        if let Some(existing) = &self.ple_rows {
            return Err(format!(
                "{base}: PLE rows sidecar {} is already attached; refusing to attach {sidecar} as well",
                existing.path().display()
            ));
        }
        let embedded = embedded_shard_count(&self.tensors).map_err(|e| format!("{base}: {e}"))?;
        let marker = self.ple_rows_marker();
        if embedded > 0 {
            if self.file_len() != table.base_file_bytes {
                return Err(format!(
                    "PLE sidecar {sidecar} was built for a base file of {} bytes, but {base} is {} bytes ({remedy})",
                    table.base_file_bytes,
                    self.file_len()
                ));
            }
            if marker.is_some() {
                return Err(format!(
                    "{base} carries `{PLE_BASE_MARKER_KEY}` (rows in a sidecar) but its index also holds {embedded} embedded PLE shard tensors; PLE sidecar {sidecar} cannot bind to it"
                ));
            }
            if embedded != shard_count {
                return Err(format!(
                    "PLE sidecar {sidecar} has {} shards but {base} embeds {embedded} PLE shard tensors ({remedy})",
                    shard_count
                ));
            }
            for shard in 0..embedded {
                let name = ple_shard_name(shard);
                let info = &self.tensors[self.tensor_map[&name]];
                let shape_ok = info.shape.len() == 2
                    && info.shape[0] as usize == rows_per_shard
                    && info.shape[1] as usize == row_width;
                if info.quant_type != Q8_QUANT_TYPE || !shape_ok {
                    return Err(format!(
                        "PLE sidecar {sidecar} expects `{name}` to be Q8_0 [{}, {}] but {base} has quant type {} shape {:?} ({remedy})",
                        rows_per_shard, row_width, info.quant_type, info.shape
                    ));
                }
            }
            let actual = crate::ple_sidecar::hex_lower(
                &self
                    .index_sha256()
                    .map_err(|e| format!("{base}: hashing the container index: {e}"))?,
            );
            if actual != table.base_index_sha256 {
                return Err(format!(
                    "PLE sidecar {sidecar} is bound to base index sha256 {} but {base} has {} ({remedy})",
                    short_hex(&table.base_index_sha256),
                    short_hex(&actual)
                ));
            }
        } else {
            let marker = marker.ok_or_else(|| {
                format!(
                    "{base} has neither embedded PLE shard tensors nor a `{PLE_BASE_MARKER_KEY}` marker, so PLE sidecar {sidecar} cannot bind to it ({remedy})"
                )
            })?;
            let marker = crate::ple_sidecar::parse_base_marker(&marker)
                .map_err(|e| format!("{base}: {e}"))?;
            for (field, in_base, in_sidecar) in [
                ("shard_count", marker.shard_count, shard_count),
                ("rows_per_shard", marker.rows_per_shard, rows_per_shard),
                ("row_width", marker.row_width, row_width),
            ] {
                if in_base != in_sidecar {
                    return Err(format!(
                        "PLE sidecar {sidecar} has {field} {in_sidecar} but {base} declares {field} {in_base} ({remedy})"
                    ));
                }
            }
            if marker.q8_rows_sha256 != table.source_rows_sha256 {
                return Err(format!(
                    "{base} was split from q8 rows {} but PLE sidecar {sidecar} was built from rows {} ({remedy})",
                    short_hex(&marker.q8_rows_sha256),
                    short_hex(&table.source_rows_sha256)
                ));
            }
        }
        self.ple_rows = Some(rows);
        Ok(())
    }

    /// The attached PLE row sidecar, if any.
    pub fn ple_rows(&self) -> Option<&PleRowsFile> {
        self.ple_rows.as_ref()
    }

    /// Whether this source carries any AWQ scale sidecar. The carrier uses
    /// this classification before allocation so supported sidecars stay on the
    /// legacy loader until the manifest resolver can represent them.
    pub fn has_awq_sidecars(&self) -> bool {
        self.tensors
            .iter()
            .any(|tensor| tensor.name.ends_with(".awq_scale.weight"))
            || self
                .overlay
                .as_ref()
                .is_some_and(|overlay| overlay.has_awq_sidecars())
    }

    /// Process-wide count of container opens ([`Self::open_at_offset`] calls,
    /// failed ones included; every `open*` entry funnels through it). An open
    /// parses the index and, for a symmetric MQ3 file, validates every qt49
    /// group (~1 s on a 27B), so request paths must not open: the spec-route
    /// test pins that a generation leaves this count unchanged.
    pub fn open_count() -> u64 {
        HFQ_OPEN_COUNT.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Open an HFQM container that lives inside a larger file, starting at
    /// `base_offset`. Used by the bundled `.mq4-mtp` loader to parse the
    /// MTP section embedded after the trunk's tensor data.
    ///
    /// The whole file is mmap'd, and the HFQM header is read starting at
    /// `base_offset`. All stored offsets inside the HFQM container are
    /// rebased to absolute file offsets (`base_offset + stored_offset`).
    ///
    /// Callers passing `base_offset = 0` go through the canonical [`Self::open`]
    /// entry point.
    pub fn open_at_offset(path: &Path, base_offset: u64) -> std::io::Result<Self> {
        HFQ_OPEN_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let file = File::open(path)?;
        let source_file_identity = capture_file_identity(path)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))?;
        let mmap = unsafe { Mmap::map(&file)? };
        // Sequential access hint: helps the kernel readahead and drop pages sooner.
        #[cfg(unix)]
        {
            mmap.advise(memmap2::Advice::Sequential).ok();
            // Also advise the file descriptor for the data region.
            use std::os::unix::io::AsRawFd;
            unsafe {
                libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_SEQUENTIAL);
            }
        }

        let base = usize::try_from(base_offset).map_err(|_| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("HfqFile: base offset {base_offset} does not fit usize"),
            )
        })?;
        let file_len = mmap.len();
        // A truncated or corrupt container must surface as an error instead of
        // panicking on an out-of-bounds slice: open_at_offset advertises a
        // fallible signature, so malformed input is an `Err`, not a panic (#578).
        let need = |end: usize, what: &str| -> std::io::Result<()> {
            if end > file_len {
                Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    format!(
                        "HfqFile: truncated or corrupt HFQ container: reading {what} \
                         needs {end} bytes but the file is only {file_len}. The download may be incomplete; re-download the model with `hipfire pull <model>`"
                    ),
                ))
            } else {
                Ok(())
            }
        };
        need(
            base.checked_add(32).ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "HfqFile: base offset overflows header range",
                )
            })?,
            "the 32-byte header",
        )?;

        // Parse header (32 bytes) at base offset.
        let magic = &mmap[base..base + 4];
        if magic != b"HFQM" {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("HfqFile: not an HFQ container at offset {base}"),
            ));
        }
        let raw_format_version = u32::from_le_bytes(mmap[base + 4..base + 8].try_into().unwrap());
        let has_metadata_overlay = raw_format_version & HFQ_METADATA_OVERLAY_FLAG != 0;
        let format_version = raw_format_version & !HFQ_METADATA_OVERLAY_FLAG;
        if format_version != HFQ_BASE_FORMAT_VERSION {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "HfqFile: unsupported HFQ format version {format_version} \
                     (raw header word {raw_format_version}); this model file was written by a newer hipfire. Update hipfire (`hipfire update`) or re-download a compatible build of the model"
                ),
            ));
        }
        if has_metadata_overlay && base_offset != 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "HfqFile: metadata overlays are only supported on standalone HFQ files",
            ));
        }
        let arch_id = u32::from_le_bytes(mmap[base + 8..base + 12].try_into().unwrap());
        let n_tensors = u32::from_le_bytes(mmap[base + 12..base + 16].try_into().unwrap()) as usize;
        // Stored offsets are relative to the container start; rebase to absolute
        // file offsets so all the existing mmap slicing below works unchanged.
        let metadata_rel = u64::from_le_bytes(mmap[base + 16..base + 24].try_into().unwrap());
        let data_rel = u64::from_le_bytes(mmap[base + 24..base + 32].try_into().unwrap());
        let metadata_abs = base_offset.checked_add(metadata_rel).ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "HfqFile: metadata offset overflows file range",
            )
        })?;
        let data_abs = base_offset.checked_add(data_rel).ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "HfqFile: data offset overflows file range",
            )
        })?;
        let metadata_offset = usize::try_from(metadata_abs).map_err(|_| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "HfqFile: metadata offset does not fit usize",
            )
        })?;
        let data_offset = usize::try_from(data_abs).map_err(|_| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "HfqFile: data offset does not fit usize",
            )
        })?;
        // Guard the metadata slice below: a truncated/corrupt container can hold
        // offsets that overrun the file or cross over each other (#578).
        if metadata_offset > data_offset || data_offset > file_len {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "HfqFile: invalid metadata/data offsets ({metadata_offset}, {data_offset}) \
                     for a {file_len}-byte file"
                ),
            ));
        }

        // Read metadata JSON
        // Metadata ends at the tensor index, which starts right after metadata
        // The tensor index is at metadata_offset + metadata_len
        // We need to find where the index starts - it's right after metadata
        // The index starts with a u32 tensor count
        // Let's scan for it by reading from metadata_offset until we find the tensor count
        let index_start = metadata_offset;
        // First, find the metadata end by looking for the tensor count in the index
        // The metadata is a JSON blob. The index follows immediately.
        // We know data_offset, so index is between metadata_offset and data_offset.
        // The index format starts with n_tensors u32. We need to find where metadata ends.
        // Since we wrote metadata then index, and metadata_offset = 32 (header size),
        // we need the metadata length. Let's parse the JSON to find its end.
        let meta_bytes = &mmap[metadata_offset..data_offset];
        // Find end of JSON by scanning for matching braces
        let mut brace_depth = 0i32;
        let mut in_string = false;
        let mut escape = false;
        let mut json_end = 0;
        for (i, &b) in meta_bytes.iter().enumerate() {
            if escape {
                escape = false;
                continue;
            }
            if b == b'\\' && in_string {
                escape = true;
                continue;
            }
            if b == b'"' {
                in_string = !in_string;
                continue;
            }
            if !in_string {
                if b == b'{' {
                    brace_depth += 1;
                }
                if b == b'}' {
                    brace_depth -= 1;
                    if brace_depth == 0 {
                        json_end = i + 1;
                        break;
                    }
                }
            }
        }
        // A truncated/corrupt container whose metadata JSON never closes its
        // top-level brace leaves `json_end == 0`. Without this guard we'd slice
        // an empty metadata string and read the tensor-index count from the
        // metadata start (the wrong offset) → a bogus `idx_n` that panics the
        // `assert_eq!` below or silently mis-parses the index. Now that overlays
        // (`overlay.hfq`) are user-built artifacts fed through this same parser,
        // surface it as a clean error instead. (`{}` ⇒ json_end == 2, fine.)
        if json_end == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "HfqFile: metadata JSON at offset {metadata_offset} is not brace-terminated \
                     (truncated or corrupt HFQ container)"
                ),
            ));
        }
        let mut metadata_json = String::from_utf8_lossy(&meta_bytes[..json_end]).to_string();
        let mq4v2_symmetric = serde_json::from_str::<serde_json::Value>(&metadata_json)
            .ok()
            .and_then(|metadata| metadata.get("mq4v2.symmetric").cloned())
            .is_some_and(|marker| {
                marker == serde_json::json!(1) || marker == serde_json::json!(true)
            });
        let mq3v2_symmetric = serde_json::from_str::<serde_json::Value>(&metadata_json)
            .ok()
            .and_then(|metadata| metadata.get("mq3v2.symmetric").cloned())
            .is_some_and(|marker| {
                marker == serde_json::json!(1) || marker == serde_json::json!(true)
            });

        // Parse tensor index (follows metadata JSON)
        let mut pos = metadata_offset.checked_add(json_end).ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "HfqFile: metadata/index offset overflows usize",
            )
        })?;
        need(
            pos.checked_add(4).ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "HfqFile: tensor-index count offset overflows usize",
                )
            })?,
            "the tensor-index count",
        )?;
        let idx_n = u32::from_le_bytes(mmap[pos..pos + 4].try_into().unwrap()) as usize;
        if idx_n != n_tensors {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "HfqFile: tensor-index count {idx_n} does not match header count {n_tensors}"
                ),
            ));
        }
        pos += 4;

        let mut tensors = Vec::with_capacity(n_tensors);
        let mut tensor_map = HashMap::new();
        let mut cumulative_offset = data_offset;

        for i in 0..n_tensors {
            need(pos + 2, "a tensor name length")?;
            let name_len = u16::from_le_bytes(mmap[pos..pos + 2].try_into().unwrap()) as usize;
            pos += 2;
            need(pos + name_len, "a tensor name")?;
            let name = String::from_utf8_lossy(&mmap[pos..pos + name_len]).to_string();
            if tensor_map.contains_key(&name) {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    SourceError::DuplicateTensor { name },
                ));
            }
            pos += name_len;
            need(pos + 2, "a tensor quant type and dimension count")?;
            let quant_type = mmap[pos];
            if let Some(msg) = removed_quant_type_error(u32::from(quant_type)) {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("HfqFile: tensor '{name}': {msg}"),
                ));
            }
            pos += 1;
            let n_dims = mmap[pos] as usize;
            pos += 1;
            need(pos + n_dims * 4, "a tensor shape")?;
            let mut shape = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                shape.push(u32::from_le_bytes(mmap[pos..pos + 4].try_into().unwrap()));
                pos += 4;
            }
            need(pos + 12, "a tensor group and data size")?;
            let group_size = u32::from_le_bytes(mmap[pos..pos + 4].try_into().unwrap());
            pos += 4;
            let data_size_u64 = u64::from_le_bytes(mmap[pos..pos + 8].try_into().unwrap());
            let data_size = usize::try_from(data_size_u64).map_err(|_| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    SourceError::Overflow {
                        offset: cumulative_offset as u64,
                        length: data_size_u64,
                    },
                )
            })?;
            pos += 8;

            // Every indexed payload range must lie within the file: a
            // truncated container (valid header/index, short payload) must
            // refuse here, not attach and serve corrupted logits later.
            // Extents pack contiguously from data_offset, so each tensor's
            // end is checked as it is indexed.
            let end = cumulative_offset.checked_add(data_size).ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("HfqFile: tensor '{name}' payload size overflows usize"),
                )
            })?;
            if end > file_len {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    format!(
                        "HfqFile: tensor '{name}' payload [{cumulative_offset}, {end}) \
                         extends past the {file_len}-byte file (truncated container); the download may be incomplete, so re-download the model with `hipfire pull <model>`"
                    ),
                ));
            }
            tensor_map.insert(name.clone(), i);
            tensors.push(HfqTensorInfo {
                name,
                quant_type,
                shape,
                group_size,
                data_offset: cumulative_offset,
                data_size,
            });
            cumulative_offset = end;
        }
        if has_metadata_overlay {
            metadata_json = read_hfq_metadata_overlay(&mmap, cumulative_offset)?;
        }
        if mq4v2_symmetric {
            // Inkling-2-Mini (arch 24) `qt44-padded-awq-v1` keeps the incumbent
            // AFFINE qt44 embedding byte-for-byte (a host row lookup, never an
            // activation GEMM), so the marker's sampler must not read it: sample
            // the next qt44 tensors instead. Every other file is unchanged.
            let inkling2_xts_layout = arch_id == 24
                && serde_json::from_str::<serde_json::Value>(&metadata_json)
                    .ok()
                    .and_then(|m| m.get("hipfire_inkling2_mq4_layout").cloned())
                    .is_some_and(|v| v == serde_json::json!("qt44-padded-awq-v1"));
            let mut sampled_groups = 0usize;
            for tensor in tensors
                .iter()
                .filter(|tensor| tensor.quant_type == 44)
                .filter(|tensor| !(inkling2_xts_layout && tensor.name == "model.llm.embed.weight"))
                .take(4)
            {
                let groups = tensor.data_size / 136;
                if groups == 0 {
                    continue;
                }
                for group in [0, groups / 2, groups - 1] {
                    let header = tensor.data_offset + group * 136;
                    for half_idx in 0..2 {
                        let offset = header + half_idx * 4;
                        let d_bits =
                            u16::from_le_bytes(mmap[offset..offset + 2].try_into().unwrap());
                        let z_bits =
                            u16::from_le_bytes(mmap[offset + 2..offset + 4].try_into().unwrap());
                        let d = half::f16::from_bits(d_bits).to_f32();
                        let expected = half::f16::from_f32(-8.0 * d).to_bits();
                        if z_bits != expected {
                            return Err(std::io::Error::new(
                                std::io::ErrorKind::InvalidData,
                                format!(
                                    "HfqFile: symmetric MQ4V2 marker/header mismatch in '{}' \
                                     group {group} half {half_idx}: z=0x{z_bits:04x}, \
                                     expected -8*d=0x{expected:04x}",
                                    tensor.name
                                ),
                            ));
                        }
                    }
                    sampled_groups += 1;
                }
            }
            if sampled_groups == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "HfqFile: symmetric MQ4V2 marker set but no qt=44 groups exist",
                ));
            }
        }
        if mq3v2_symmetric {
            // Full qt49 zero contract (every group, both halves). Marker=1 with
            // no qt49 body is a load error — same fail-closed posture as mq4v2.
            let mut n_groups = 0usize;
            for tensor in tensors.iter().filter(|t| t.quant_type == MQ3V2_QUANT_TYPE) {
                if tensor.data_size % MQ3V2_GROUP_BYTES != 0 {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        format!(
                            "HfqFile: qt49 tensor '{}' data_size {} is not a multiple of {}",
                            tensor.name, tensor.data_size, MQ3V2_GROUP_BYTES
                        ),
                    ));
                }
                let groups = tensor.data_size / MQ3V2_GROUP_BYTES;
                for group_idx in 0..groups {
                    let base = tensor.data_offset + group_idx * MQ3V2_GROUP_BYTES;
                    let group = &mmap[base..base + MQ3V2_GROUP_BYTES];
                    if let Err(msg) = check_mq3v2_symmetric_group(&tensor.name, group_idx, group) {
                        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, msg));
                    }
                    n_groups += 1;
                }
            }
            if n_groups == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "HfqFile: symmetric MQ3V2 marker set but no qt=49 groups exist",
                ));
            }
        }
        let me = Self {
            _file: Arc::new(file),
            path: path.to_path_buf(),
            source_file_identity,
            mmap: Some(mmap),
            format_version,
            arch_id,
            metadata_json,
            tensors,
            mq4v2_symmetric,
            mq3v2_symmetric,
            tensor_map,
            pread_buf: std::cell::RefCell::new(Vec::new()),
            evict_page_cache: true,
            pages_resident_memo: std::cell::Cell::new(0),
            overlay: None,
            data_offset: data_abs,
            ple_rows: None,
        };

        // Structural-pillar tripwire: a qwen3.5/3.6 **causal LM** checkpoint
        // MUST carry arch_id 5 (dense) or 6 (MoE) so the daemon's
        // chat-template resolver routes it through the froggeric pillar and
        // its forward dispatches to the qwen35 crate. If the retained source
        // provenance says qwen3* but the stamped arch_id is anything else, the
        // pillar cannot fire — hard-fail at load rather than silently serving
        // a mis-framed model.
        //
        // 17 (the qwen3.5 multi-vector embedding encoder) shares the family's
        // `model_type` and architecture-string prefix but is deliberately NOT
        // a chat model: it has no chat pillar and no qwen35 forward, and it is
        // served only through the `embed` verb. It is a valid classification
        // for this provenance, so it is exempt from the pillar requirement.
        if !matches!(me.arch_id, 5 | 6 | 17) {
            if let Some(prov) = me.qwen3_provenance() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!(
                        "qwen3* model ({prov}) is stamped arch_id={}, which is wrong for a Qwen3 model; re-quantize it with the correct arch_id (5 = dense, 6 = MoE) or download a corrected build",
                        me.arch_id
                    ),
                ));
            }
        }

        Ok(me)
    }

    /// Drop the mmap to free the virtual address mapping. After this call,
    /// `tensor_data()` returns `None` and all reads go through `tensor_data_pread()`
    /// (`pread` on unix, `seek_read` on Windows) or `tensor_data_vec()`.
    ///
    /// On unified-memory APUs (Strix Halo, Steam Deck, etc.), GPU and CPU
    /// share physical RAM. Keeping the mmap alive while hipMalloc copies
    /// tensor data into GPU buffers doubles memory consumption (mmap pages
    /// + GPU copy both resident). Dropping the mmap after header/index
    /// parsing lets the kernel reclaim those pages.
    ///
    /// On discrete-GPU systems this is unnecessary (GPU VRAM is separate),
    /// so callers should only invoke this when UMA is detected.
    pub fn drop_mmap(&mut self) {
        self.mmap = None;
    }

    /// Enable/disable post-read page-cache eviction for this file. See the
    /// `evict_page_cache` field docs. Discrete-GPU loaders call this with
    /// `false` before loading; UMA paths keep the default (`true`).
    pub fn set_evict_page_cache(&mut self, evict: bool) {
        self.evict_page_cache = evict;
    }

    /// Whether reads on this file evict pages after reading.
    pub fn evicts_page_cache(&self) -> bool {
        self.evict_page_cache
    }

    /// Release the pread reuse buffer back to the allocator. After a
    /// large tensor is read (e.g. DeepSeek V4's `head.weight` at ~560 MB on a Q8F16
    /// build), `pread_buf` keeps that capacity for the rest of the
    /// `HfqFile`'s lifetime. On UMA systems where GPU and CPU share
    /// physical RAM, that competes with the routed-expert upload pass —
    /// the difference between fitting and OOM-at-layer-42 on the 88 GB
    /// deepseek4-q8-mtp build.
    ///
    /// Call between load phases when you know subsequent reads will be
    /// much smaller than the peak. Safe at any time; the next pread
    /// auto-grows the buffer as needed.
    pub fn shrink_pread_buf(&self) {
        let mut buf = self.pread_buf.borrow_mut();
        buf.clear();
        buf.shrink_to_fit();
    }

    /// Path the HFQ file was opened from. The weight pager uses this to
    /// open its own file handle for paged reads — keeping the pager's
    /// transport independent of this struct's lifetime / mmap.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The upstream HuggingFace Jinja `chat_template` baked into this
    /// .hfq's `tokenizer_config` metadata. `None` when the source model
    /// did not ship a chat_template (rare for instruct models, common
    /// for base models). The runtime renders this when present so prompt
    /// framing matches the model's training-time expectation; absent or
    /// failing renders fall back to the hand-rolled `prompt_frame` path.
    pub fn chat_template(&self) -> Option<String> {
        let meta: serde_json::Value = serde_json::from_str(&self.metadata_json).ok()?;
        let ct = meta.get("tokenizer_config")?.get("chat_template")?;
        // Plain-string form: return it directly.
        if let Some(s) = ct.as_str() {
            return Some(s.to_string());
        }
        // List form (Cohere-style {name, template}): fall back to the "default"
        // entry (else the first) so we don't return None on the list shape.
        self.chat_template_named("default")
    }

    /// Select a named chat template. Cohere-style models ship `chat_template`
    /// as a LIST of {name, template}; older models ship a plain string. Returns
    /// the requested name, else the "default" entry, else the first; for a plain
    /// string, returns it directly.
    pub fn chat_template_named(&self, name: &str) -> Option<String> {
        let meta: serde_json::Value = serde_json::from_str(&self.metadata_json).ok()?;
        let ct = meta.get("tokenizer_config")?.get("chat_template")?;
        if let Some(s) = ct.as_str() {
            return Some(s.to_string());
        }
        let arr = ct.as_array()?;
        let pick = |want: &str| {
            arr.iter()
                .find(|t| t.get("name").and_then(|v| v.as_str()) == Some(want))
                .and_then(|t| t.get("template"))
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
        };
        pick(name).or_else(|| pick("default")).or_else(|| {
            arr.first()
                .and_then(|t| t.get("template"))
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
        })
    }

    /// Author-recommended sampling defaults baked into this .hfq's
    /// `generation_config` metadata. The quantizer copies the source model's
    /// `generation_config.json` verbatim into `metadata.generation_config`
    /// (hipfire-quantize/src/main.rs); HF stores the model author's preferred
    /// inference defaults there (`temperature`, `top_p`, `top_k`,
    /// `repetition_penalty`). This is the lowest-priority, *baked* layer of the
    /// sampling-inheritance ladder — the daemon prefers an explicit per-request
    /// value or the curated registry `recommended_settings` over it, and uses
    /// it only as a fallback ahead of the hardcoded arch ladder. Every field is
    /// independently `Option`: absent keys stay `None` so the daemon falls
    /// through to its own default for just that one knob.
    ///
    /// Note the key remap: HF's `repetition_penalty` is surfaced here as
    /// `repeat_penalty`, matching the daemon's sampler field name (the daemon
    /// reads the `repeat_penalty` request key, not `repetition_penalty`).
    /// Returns `None` only when the metadata is unparseable or carries no
    /// `generation_config` block at all.
    pub fn recommended_sampling(&self) -> Option<RecommendedSampling> {
        let meta: serde_json::Value = serde_json::from_str(&self.metadata_json).ok()?;
        // `generation_config` is `null` when the source model shipped no
        // generation_config.json (the quantizer writes `Option` → JSON null).
        let gc = meta.get("generation_config")?;
        if gc.is_null() {
            return None;
        }
        let f32_at = |k: &str| gc.get(k).and_then(|v| v.as_f64()).map(|x| x as f32);
        let u32_at = |k: &str| gc.get(k).and_then(|v| v.as_u64()).map(|x| x as u32);
        Some(RecommendedSampling {
            temperature: f32_at("temperature"),
            top_p: f32_at("top_p"),
            top_k: u32_at("top_k"),
            // HF spells it `repetition_penalty`; map to the daemon's name.
            repeat_penalty: f32_at("repetition_penalty"),
        })
    }

    /// Detect whether this .hfq's retained source provenance indicates a
    /// qwen3.5 / qwen3.6 model. The quantizer writes the original family
    /// identity into the .hfq metadata blob: the safetensors path stores
    /// `metadata.architecture` (= `config.model_type`) and the full
    /// `metadata.config` (which carries `architectures[]` and `model_type`);
    /// the GGUF path stores `metadata.architecture` (e.g. "qwen3moe") and
    /// `metadata.config.model_type`. This scans all of those for the same
    /// qwen3_5/qwen3.5/qwen3_6/qwen3.6 substrings used by
    /// `safetensors_source::detect_arch_id` so the load-time pillar tripwire
    /// can flag a qwen3* checkpoint whose `arch_id` header was mis-stamped
    /// (i.e. not 5/6). Returns the matched provenance string for the error
    /// message, or `None` when no qwen3* marker is present (or metadata is
    /// unparseable / absent).
    pub fn qwen3_provenance(&self) -> Option<String> {
        let meta: serde_json::Value = serde_json::from_str(&self.metadata_json).ok()?;
        let is_qwen35 = |s: &str| {
            let l = s.to_lowercase();
            l.contains("qwen3_5")
                || l.contains("qwen3.5")
                || l.contains("qwen3_6")
                || l.contains("qwen3.6")
        };
        // metadata.architecture (model_type str for safetensors; GGUF arch str).
        if let Some(a) = meta.get("architecture").and_then(|v| v.as_str()) {
            if is_qwen35(a) {
                return Some(format!("architecture={a}"));
            }
        }
        // metadata.config.model_type and metadata.config.architectures[].
        let cfg = meta.get("config");
        if let Some(mt) = cfg
            .and_then(|c| c.get("model_type"))
            .and_then(|v| v.as_str())
        {
            if is_qwen35(mt) {
                return Some(format!("model_type={mt}"));
            }
        }
        if let Some(archs) = cfg
            .and_then(|c| c.get("architectures"))
            .and_then(|v| v.as_array())
        {
            for v in archs {
                if let Some(a) = v.as_str() {
                    if is_qwen35(a) {
                        return Some(format!("architectures={a}"));
                    }
                }
            }
        }
        None
    }

    /// Resolve a tensor name, trying common prefix variants.
    ///
    /// Qwen3.5 safetensors-converted files store tensors under
    /// `model.language_model.layers.N.` while the canonical GGUF-derived
    /// hipfire-quantize path produces `model.layers.N.`. Callers consistently
    /// pass one prefix style; this helper tries the exact name first, then
    /// strips or adds the `model.language_model.` prefix so a model file
    /// from either pipeline loads cleanly. Returns `None` only when no
    /// variant matches — the per-callsite `?` early-return is preserved.
    fn resolve_idx(&self, name: &str) -> Option<usize> {
        if let Some(&idx) = self.tensor_map.get(name) {
            return Some(idx);
        }
        // Strip "model.language_model." → "model."
        if let Some(rest) = name.strip_prefix("model.language_model.") {
            let short = format!("model.{rest}");
            if let Some(&idx) = self.tensor_map.get(&short) {
                return Some(idx);
            }
        }
        // Add "model.language_model." prefix: "model.X" → "model.language_model.X"
        if let Some(rest) = name.strip_prefix("model.") {
            let long = format!("model.language_model.{rest}");
            if let Some(&idx) = self.tensor_map.get(&long) {
                return Some(idx);
            }
        }
        // Try with `model.` / `model.language_model.` added when name has no
        // `model.` prefix at all (e.g. `lm_head.weight`).
        if !name.starts_with("model.") {
            let with_model = format!("model.{name}");
            if let Some(&idx) = self.tensor_map.get(&with_model) {
                return Some(idx);
            }
            let with_lm = format!("model.language_model.{name}");
            if let Some(&idx) = self.tensor_map.get(&with_lm) {
                return Some(idx);
            }
        }
        None
    }

    /// Look up a tensor's metadata (name, quant_type, shape, byte offset/size)
    /// without copying its data. The weight pager calls this at load time to
    /// register byte ranges without forcing eager VRAM allocation.
    pub fn find_tensor_info(&self, name: &str) -> Option<&HfqTensorInfo> {
        // Overlay-first resolution (SP3): an attached overlay shadows the base
        // by name. Gated on `is_some()` so the no-overlay path is unchanged.
        if self.overlay.is_some() {
            if let Some(ov) = &self.overlay {
                if let Some(info) = ov.find_tensor_info(name) {
                    return Some(info);
                }
            }
        }
        let idx = self.resolve_idx(name)?;
        Some(&self.tensors[idx])
    }

    pub fn tensor_data(&self, name: &str) -> Option<(&HfqTensorInfo, &[u8])> {
        // Overlay-first resolution (SP3): if the overlay has this tensor,
        // return its data; otherwise fall through to the base.
        if self.overlay.is_some() {
            if let Some(ov) = &self.overlay {
                if ov.find_tensor_info(name).is_some() {
                    return ov.tensor_data(name);
                }
            }
        }
        let idx = self.resolve_idx(name)?;
        let info = &self.tensors[idx];
        // NOTE: `self.mmap` may legitimately be None here — UMA loads drop the
        // mapping in prepare() and callers probe tensor_data() first, falling
        // back to tensor_data_vec()/tensor_data_pread() on None. Do NOT
        // assert-fail debug builds on that expected path.
        let mmap = self.mmap.as_ref()?;
        // A file truncated in its data region (intact header+index — exactly
        // what a partial copy leaves) must not panic on the slice below.
        // The index loop validated every header field, but the data region's
        // END is only known here. Surface it as None so callers treat the
        // tensor as missing instead of crashing the loader.
        let end = info.data_offset.checked_add(info.data_size)?;
        if end > mmap.len() {
            eprintln!(
                "HfqFile: tensor {name:?} data region [{}, {}) overruns the \
                 {}-byte file — truncated or corrupt HFQ container; re-download the model with `hipfire pull <model>`",
                info.data_offset,
                info.data_offset + info.data_size,
                mmap.len()
            );
            return None;
        }
        Some((info, &mmap[info.data_offset..end]))
    }

    /// Read tensor data via a positioned read (`pread` on unix, `seek_read`
    /// on Windows) into a reusable buffer, then FADV_DONTNEED the file range
    /// (unix only). On unified-memory APUs (Strix Halo etc.), mmap pages
    /// can't be evicted while the mapping exists, so a positioned read after
    /// [`Self::drop_mmap`] is the only way to prevent page cache from starving
    /// hipMalloc. This path never touches the mmap, so it keeps working after
    /// `drop_mmap()`.
    ///
    /// Returns (info, guard) where guard derefs to `&[u8]`. The buffer is
    /// reused across calls — the previous data is overwritten.
    #[cfg(any(unix, windows))]
    pub fn tensor_data_pread(
        &self,
        name: &str,
    ) -> Option<(&HfqTensorInfo, std::cell::Ref<'_, Vec<u8>>)> {
        // Overlay-first resolution (SP3): the overlay reads from its own fd /
        // pread_buf, so the returned guard borrows the overlay, not the base.
        if self.overlay.is_some() {
            if let Some(ov) = &self.overlay {
                if ov.find_tensor_info(name).is_some() {
                    return ov.tensor_data_pread(name);
                }
            }
        }
        let idx = self.resolve_idx(name)?;
        let info = &self.tensors[idx];
        {
            let mut buf = self.pread_buf.borrow_mut();
            buf.resize(info.data_size, 0);
            let (total_read, read_err) = read_positional_exact(
                |chunk, at| file_read_at(&self._file, chunk, at),
                info.data_offset as u64,
                &mut buf,
            );
            // A short read means the file shrank after a successful open
            // (open validates every indexed range up front). Return None so
            // the caller refuses — never hand back a zero-filled tail as if
            // it were weights. EOF (`read_err == None`) and I/O errors both
            // land here.
            if total_read < info.data_size {
                eprintln!(
                    "HfqFile: tensor {name:?} short read ({total_read} of {} \
                     bytes at offset {}) — truncated or corrupt HFQ container; the file may have been cut short on disk, so re-download the model with `hipfire pull <model>`{}",
                    info.data_size,
                    info.data_offset,
                    read_err
                        .as_ref()
                        .map(|e| format!(": {e}"))
                        .unwrap_or_default()
                );
                buf.clear();
                return None;
            }
            // Evict these pages from cache — works because a positioned read
            // doesn't hold a mapping. Skipped when the loader disabled
            // eviction (discrete-GPU loads want the page cache warm for
            // repeat loads); a no-op on non-unix.
            self.drop_pages_range(info.data_offset, info.data_size);
        }
        Some((info, self.pread_buf.borrow()))
    }

    /// Fallback for targets with neither `pread` nor `seek_read`: delegates to
    /// the mmap-based `tensor_data`, so it returns `None` after `drop_mmap()`.
    #[cfg(not(any(unix, windows)))]
    pub fn tensor_data_pread(&self, name: &str) -> Option<(&HfqTensorInfo, &[u8])> {
        // Overlay-first resolution (SP3). `tensor_data` already consults the
        // overlay, so delegating preserves it; the explicit guard keeps this
        // symmetric with the unix/windows path.
        if self.overlay.is_some() {
            if let Some(ov) = &self.overlay {
                if ov.find_tensor_info(name).is_some() {
                    return ov.tensor_data_pread(name);
                }
            }
        }
        self.tensor_data(name)
    }

    /// Read tensor data using the best available path:
    /// - Unix / Windows: positioned read (`pread` / `seek_read`), independent
    ///   of the mmap, so it works after `drop_mmap()`; unix also fadvise_dontneeds
    /// - Other targets: mmap slice (returns None if mmap was dropped)
    ///
    /// Returns owned Vec<u8> to avoid lifetime issues with the pread RefCell.
    pub fn tensor_data_vec(&self, name: &str) -> Option<(&HfqTensorInfo, Vec<u8>)> {
        // Overlay-first resolution (SP3): the returned info reference borrows
        // the overlay (which lives as long as `&self`), and the Vec is owned.
        if self.overlay.is_some() {
            if let Some(ov) = &self.overlay {
                if ov.find_tensor_info(name).is_some() {
                    return ov.tensor_data_vec(name);
                }
            }
        }
        let idx = self.resolve_idx(name)?;
        let info = &self.tensors[idx];

        #[cfg(any(unix, windows))]
        {
            let mut buf = vec![0u8; info.data_size];
            let (total_read, _) = read_positional_exact(
                |chunk, at| file_read_at(&self._file, chunk, at),
                info.data_offset as u64,
                &mut buf,
            );
            // A short read means the file shrank after a successful open
            // (open validates every indexed range up front). Return None so
            // the caller refuses — never hand back a zero-filled tail as if
            // it were weights.
            if total_read < info.data_size {
                return None;
            }
            self.drop_pages_range(info.data_offset, info.data_size);
            return Some((info, buf));
        }

        #[cfg(not(any(unix, windows)))]
        {
            let mmap = self.mmap.as_ref()?;
            Some((
                info,
                mmap[info.data_offset..info.data_offset + info.data_size].to_vec(),
            ))
        }
    }

    /// Borrowed mmap byte range `[offset, offset+len)`. Zero-copy accessor for
    /// callers that verified a set of tensors is contiguous in-file (via
    /// `find_tensor_info` offsets) and want one slice covering all of them —
    /// e.g. packed-expert blob uploads straight from the page cache.
    ///
    /// Returns `None` when the mapping was dropped (UMA / post-`drop_mmap`) or
    /// when an overlay is attached (a range may span two files). Bounds-checked.
    pub fn data_range(&self, offset: usize, len: usize) -> Option<&[u8]> {
        if self.overlay.is_some() {
            return None;
        }
        let mmap = self.mmap.as_ref()?;
        let end = offset.checked_add(len)?;
        if end > mmap.len() {
            return None;
        }
        Some(&mmap[offset..end])
    }

    /// Release page cache for a byte range. Only works if the range is NOT mmap'd.
    #[allow(dead_code)]
    pub fn drop_pages_range(&self, offset: usize, len: usize) {
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            if self.evict_page_cache {
                fadvise_dontneed(self._file.as_raw_fd(), offset, len);
            }
        }
        #[cfg(not(unix))]
        {
            let _ = (offset, len);
        }
    }

    /// Return the (start_offset, end_offset) byte range covering all tensors
    /// whose name contains `prefix.` (e.g. "layers.5.").
    #[allow(dead_code)]
    pub fn layer_data_range(&self, prefix: &str) -> Option<(usize, usize)> {
        let needle = format!("{prefix}.");
        let mut lo = usize::MAX;
        let mut hi = 0usize;
        for t in &self.tensors {
            if t.name.contains(&needle) {
                lo = lo.min(t.data_offset);
                hi = hi.max(t.data_offset + t.data_size);
            }
        }
        if lo < hi {
            Some((lo, hi))
        } else {
            None
        }
    }

    fn find_tensor(&self, name: &str) -> Option<&HfqTensorInfo> {
        self.resolve_idx(name).map(|i| &self.tensors[i])
    }

    /// Returns the name of the first tensor whose `quant_type` matches `qt`,
    /// or `None` if none match. Used by the daemon's DFlash-refusal guard to
    /// detect MQ3/MQ2 body weights without iterating the index outside this
    /// module.
    pub fn first_tensor_with_quant_type(&self, qt: u8) -> Option<&str> {
        self.tensors
            .iter()
            .find(|t| t.quant_type == qt)
            .map(|t| t.name.as_str())
    }

    /// All tensors in index order. For tools that scan the file (e.g.
    /// dump_norms, quant_quality_mse, compare_hfq) — the engine itself
    /// looks tensors up by name via `find_tensor_info` /
    /// `tensor_data_vec`.
    pub fn tensors(&self) -> &[HfqTensorInfo] {
        &self.tensors
    }

    /// SHA-256 of architecture, metadata JSON, ordered tensor manifest, and
    /// file length (spec §4.1 C1). Path, inode and mtime are excluded so a
    /// byte-identical copy at another path is the same content. Computed
    /// once at load for cache-domain identity.
    pub fn content_digest(&self) -> Vec<u8> {
        use sha2::{Digest as Sha256Digest, Sha256};
        let mut h = Sha256::new();
        h.update(self.arch_id.to_le_bytes());
        h.update((self.metadata_json.len() as u64).to_le_bytes());
        h.update(self.metadata_json.as_bytes());
        h.update((self.tensors.len() as u64).to_le_bytes());
        for t in &self.tensors {
            h.update((t.name.len() as u64).to_le_bytes());
            h.update(t.name.as_bytes());
            h.update([t.quant_type]);
            h.update((t.shape.len() as u64).to_le_bytes());
            for d in &t.shape {
                h.update(d.to_le_bytes());
            }
            h.update(t.group_size.to_le_bytes());
            h.update((t.data_offset as u64).to_le_bytes());
            h.update((t.data_size as u64).to_le_bytes());
        }
        let len = std::fs::metadata(&self.path).map(|m| m.len()).unwrap_or(0);
        h.update(len.to_le_bytes());
        h.finalize().to_vec()
    }

    /// Compute the exact immutable source identity for this opened HFQ file.
    ///
    /// Equality is over canonical path, platform file identity (dev/ino on
    /// Unix), file length, mtime, arch_id, exact metadata_json, and the
    /// ordered absolute tensor manifest (name, quant_type, shape, group_size,
    /// data_offset, data_size). The base offset is captured via the absolute
    /// data_offset values. This must be called before any EP GPU allocation
    /// so the admitted seal binds the exact bytes that will be loaded.
    pub fn load_identity(&self) -> HipResult<HfqSourceIdentity> {
        let canonical_path =
            std::fs::canonicalize(&self.path).unwrap_or_else(|_| self.path.clone());
        let meta = std::fs::metadata(&self.path).map_err(|e| {
            HipError::new(
                0,
                &format!("HfqFile::load_identity: metadata({:?}): {}", self.path, e),
            )
        })?;
        let len = meta.len();
        #[cfg(unix)]
        let (dev, ino) = {
            use std::os::unix::fs::MetadataExt;
            (meta.dev(), meta.ino())
        };
        #[cfg(not(unix))]
        let (dev, ino) = (0u64, 0u64);
        let (mtime_secs, mtime_nanos) = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| (d.as_secs() as i64, d.subsec_nanos()))
            .unwrap_or((0, 0));
        let manifest = self
            .tensors
            .iter()
            .map(|t| HfqTensorManifestEntry {
                name: t.name.clone(),
                quant_type: t.quant_type,
                shape: t.shape.clone(),
                group_size: t.group_size,
                data_offset: t.data_offset,
                data_size: t.data_size,
            })
            .collect();
        Ok(HfqSourceIdentity {
            canonical_path,
            dev,
            ino,
            len,
            mtime_secs,
            mtime_nanos,
            arch_id: self.arch_id,
            metadata_json: self.metadata_json.clone(),
            manifest,
        })
    }

    /// Build an effective source seal for this HFQ file and any attached
    /// overlay. A nested overlay cannot be represented by one immutable
    /// descriptor identity and is refused rather than silently dropping a
    /// layer of shadowing.
    fn effective_source_identity(&self) -> Result<Arc<SourceIdentity>, SourceError> {
        let mut files = vec![self.source_file_identity.clone()];
        let mut metadata_json = self.metadata_json.clone();
        let mut manifest = self
            .tensors
            .iter()
            .map(|info| SourceRangeIdentity {
                name: info.name.clone(),
                file_index: 0,
                offset: info.data_offset as u64,
                length: info.data_size as u64,
                dtype: quant_type_to_dtype(info.quant_type).to_string(),
                logical_shape: info.shape.iter().map(|&dim| dim as usize).collect(),
            })
            .collect::<Vec<_>>();

        if let Some(overlay) = &self.overlay {
            if overlay.overlay.is_some() {
                return Err(SourceError::MissingEffectiveSeal {
                    reason: "nested HFQ overlays are not sealable".to_string(),
                });
            }
            files.push(overlay.source_file_identity.clone());
            metadata_json.push_str("\n--hipfire-effective-overlay--\n");
            metadata_json.push_str(&overlay.metadata_json);
            for info in &overlay.tensors {
                // A shadowed name is one effective logical range, not a
                // duplicate source tensor. Replace the base manifest entry
                // with the overlay's range while retaining deterministic order.
                manifest.retain(|entry| entry.name != info.name);
                manifest.push(SourceRangeIdentity {
                    name: info.name.clone(),
                    file_index: 1,
                    offset: info.data_offset as u64,
                    length: info.data_size as u64,
                    dtype: quant_type_to_dtype(info.quant_type).to_string(),
                    logical_shape: info.shape.iter().map(|&dim| dim as usize).collect(),
                });
            }
        }

        Ok(Arc::new(SourceIdentity {
            canonical_path: self.source_file_identity.canonical_path.clone(),
            format: SourceFormat::Hfq,
            files,
            metadata_json,
            manifest,
        }))
    }

    /// Immutable effective source seal used by bounded HFQ descriptors.
    pub fn source_identity(&self) -> Result<Arc<SourceIdentity>, SourceError> {
        self.effective_source_identity()
    }

    /// Open a checked positional descriptor for one tensor. The selected
    /// tensor may come from the base or its attached overlay; its descriptor
    /// identity records the complete effective source.
    pub fn tensor_range(&self, name: &str) -> Result<Option<SourceRangeDescriptor>, SourceError> {
        let (target, file_index) = match self.overlay.as_deref() {
            Some(overlay) if overlay.resolve_idx(name).is_some() => (overlay, 1usize),
            _ => (self, 0usize),
        };
        let Some(tensor_idx) = target.resolve_idx(name) else {
            return Ok(None);
        };
        let info = &target.tensors[tensor_idx];
        let source_identity = self.effective_source_identity()?;
        let file_identity = source_identity
            .files
            .get(file_index)
            .ok_or_else(|| SourceError::MissingEffectiveSeal {
                reason: format!("HFQ source file index {file_index} is not sealed"),
            })?
            .clone();
        let file = Arc::clone(&target._file);
        let reader = SourceReader::from_inner(HfqRangeReader {
            identity: source_identity.clone(),
            file,
            file_identity,
            evict_after_upload: target.evict_page_cache,
        });
        SourceRangeDescriptor::from_parts(
            source_identity,
            info.data_offset as u64,
            info.data_size as u64,
            quant_type_to_dtype(info.quant_type).to_string(),
            info.shape.iter().map(|&dim| dim as usize).collect(),
            reader,
        )
        .map(Some)
    }

    /// A checked positional descriptor over an arbitrary byte span of the
    /// BASE container (not an index entry). Used for derived views such as a
    /// layer's contiguous expert slab arena.
    pub fn span_range(
        &self,
        offset: usize,
        len: usize,
        dtype: &str,
        logical_shape: Vec<usize>,
    ) -> Result<SourceRangeDescriptor, SourceError> {
        let source_identity = self.effective_source_identity()?;
        let file_identity = source_identity
            .files
            .first()
            .ok_or_else(|| SourceError::MissingEffectiveSeal {
                reason: "HFQ source file index 0 is not sealed".to_string(),
            })?
            .clone();
        let file = Arc::clone(&self._file);
        let reader = SourceReader::from_inner(HfqRangeReader {
            identity: source_identity.clone(),
            file,
            file_identity,
            evict_after_upload: self.evict_page_cache,
        });
        SourceRangeDescriptor::from_parts(
            source_identity,
            offset as u64,
            len as u64,
            dtype.to_string(),
            logical_shape,
            reader,
        )
    }

    /// The mapped bytes of `[offset, offset + len)`; `None` when the mapping
    /// was dropped or the span overruns the file.
    pub fn span_bytes(&self, offset: usize, len: usize) -> Option<&[u8]> {
        let mmap = self.mmap.as_ref()?;
        mmap.get(offset..offset.checked_add(len)?)
    }

    /// Full tensor index of this HFQ file, in on-disk order.
    pub fn tensor_infos(&self) -> &[HfqTensorInfo] {
        &self.tensors
    }
}

// ─── ModelSource impl for HfqFile ───────────────────────────────────────────

impl crate::model_source::ModelSource for HfqFile {
    fn metadata_json(&self) -> &str {
        &self.metadata_json
    }

    fn arch_id(&self) -> u32 {
        self.arch_id
    }

    fn quant_config(&self) -> Option<&crate::model_source::QuantConfig> {
        None // HFQ files encode quant_type per-tensor, not via a global config
    }

    fn tensor_data(&self, name: &str) -> Option<(&crate::model_source::TensorInfo, &[u8])> {
        // HfqFile's tensor_data returns (&HfqTensorInfo, &[u8]).
        // We can't return a reference to a TensorInfo we don't own,
        // so this method is not directly usable for HFQ. The HFQ path
        // continues to use HfqFile's native methods; ModelSource is
        // primarily for safetensors. See the blanket adapter below.
        None
    }

    fn tensor_info(&self, name: &str) -> Option<&crate::model_source::TensorInfo> {
        None // HFQ uses its own HfqTensorInfo type
    }
    fn tensor_range(&self, name: &str) -> Result<Option<SourceRangeDescriptor>, SourceError> {
        HfqFile::tensor_range(self, name)
    }

    fn tensor_names(&self) -> Vec<&str> {
        // Overlay-first resolution (SP3): the union of base ∪ overlay names,
        // deduped. Deterministic order = base index order, then any
        // overlay-only names sorted, so callers that sort get a stable result.
        if let Some(ov) = &self.overlay {
            let mut names: Vec<&str> = self.tensors.iter().map(|t| t.name.as_str()).collect();
            let base: std::collections::HashSet<&str> = names.iter().copied().collect();
            let mut extra: Vec<&str> = ov
                .tensors
                .iter()
                .map(|t| t.name.as_str())
                .filter(|n| !base.contains(n))
                .collect();
            extra.sort();
            extra.dedup();
            names.extend(extra);
            return names;
        }
        self.tensors.iter().map(|t| t.name.as_str()).collect()
    }

    fn path(&self) -> &std::path::Path {
        &self.path
    }

    fn chat_template(&self) -> Option<String> {
        // Delegate to HfqFile's own chat_template method
        HfqFile::chat_template(self)
    }
}

// ─── HfqModelSource: owned HFQ → ModelSource bridge ─────────────────────────
//
// HfqFile's plain ModelSource impl cannot serve `tensor_data` (the trait wants
// `&TensorInfo` that outlives the call, and HfqFile stores `HfqTensorInfo`), so
// this adapter materializes the tensor index ONCE and serves stable references
// to it, with bytes backed by the HfqFile's mmap.
//
// Consumers: arch loaders that read weights through `&dyn ModelSource`. A pack
// written by `hipfire-quantize` (F16 weights / F32 bias+scale) loads through
// here unchanged, with no loader-side knowledge of the HFQ container.
//
// The caller must keep the underlying HfqFile's mmap alive for the life of the
// adapter (do not call `prepare()`/`drop_mmap`): returned byte slices back the
// mmap. Overlay (REAP) shadowing is not consulted for `tensor_info`; the
// adapter serves the on-disk index only.

/// Map a packed HFQ `quant_type` byte to the source/compute dtype name exposed
/// by [`crate::model_source::SourceRangeDescriptor`]. Host-decoded records
/// retain their scalar dtypes; raw records use the canonical [`DType`] variant
/// name so range fulfillment can validate their format instead of seeing the
/// old unknown `"?"` marker.
fn quant_type_to_dtype(quant_type: u8) -> &'static str {
    match quant_type {
        0 => "Q4F16G64",
        1 => "F16",
        2 => "F32",
        3 => "Q8_0",
        4 => "Q4K",
        5 => "Q8HFQ",
        6 => "HFQ4G256",
        7 => "HFQ4G128",
        8 => "HFQ6G256",
        9 => "HFQ2G256",
        10 => "HFQ2G128",
        11 => "HFQ3G256",
        12 => "HFQ3G128",
        13 => "MQ4G256",
        14 => "MQ8G256",
        15 => "MQ6G256",
        16 => "BF16",
        17 => "MQ3G256",
        18 => "MQ2G256",
        19 => "MQ2G256Lloyd",
        20 => "MQ3G256Lloyd",
        21 => "HFP4G32",
        24 => "MFP4G32",
        30 => "MQ4G256Lloyd",
        38 => "MQ2G256GL",
        39 => "MQ3G256GL",
        35 => "MFP4G32E8SOA",
        42 => "MFP4G32E8G128",
        44 => "MQ4G256V2",
        45 => "MQ4CG256",
        47 => "MQ6G256V2",
        48 => "MQ5G256V2",
        49 => "MQ3G256V2",
        50 => "MQ2G256V2",
        51 => "MQ2G256LloydU",
        52 => "MQ4G256V2L",
        53 => "MQ4G128V2",
        54 => "I64",
        55 => "FP8E4M3B128",
        56 => "FP8E4M3PT",
        57 => "HC8E4M3Row",
        60 => "W3G256",
        61 => "W3G128",
        62 => "W6G256",
        63 => "W6G128",
        64 => "W5G256",
        65 => "W5G128",
        66 => "W2G256",
        67 => "W2G128",
        68 => "NL3G256",
        69 => "NL3G128",
        70 => "NL4G256",
        71 => "NL4G128",
        72 => "NL34G256",
        73 => "NL34G128",
        74 => "NL234G256",
        75 => "NL234G128",
        131 => "MQ3I4G128R256",
        132 => "MQ3I4G128R128",
        133 => "MQ2I4G128R256",
        134 => "MQ2I4G128R128",
        _ => "?",
    }
}

/// An owned [`HfqFile`] served through [`ModelSource`](crate::model_source::ModelSource)
/// with a materialized [`TensorInfo`](crate::model_source::TensorInfo) index.
pub struct HfqModelSource {
    hfq: HfqFile,
    infos: Vec<crate::model_source::TensorInfo>,
    index: std::collections::HashMap<String, usize>,
    prefer_ranges: bool,
}

impl HfqModelSource {
    /// Wrap an owned [`HfqFile`] (the caller reopens the pack). Owning the
    /// file rather than borrowing it keeps the adapter `Send` (`&HfqFile` is
    /// not, because of the pread `RefCell`), so a boxed adapter can be held
    /// by a model type that must itself be `Send`.
    pub fn from_hfq(hfq: HfqFile) -> Self {
        let mut index = std::collections::HashMap::with_capacity(hfq.tensor_infos().len());
        let infos = hfq
            .tensor_infos()
            .iter()
            .enumerate()
            .map(|(i, t)| {
                index.insert(t.name.clone(), i);
                crate::model_source::TensorInfo {
                    name: t.name.clone(),
                    dtype: quant_type_to_dtype(t.quant_type).to_string(),
                    shape: t.shape.iter().map(|&s| s as usize).collect(),
                    quant_type: t.quant_type,
                    data_offset: t.data_offset,
                    data_size: t.data_size,
                }
            })
            .collect();
        Self {
            hfq,
            infos,
            index,
            prefer_ranges: false,
        }
    }
    /// Prefer checked file ranges without discarding the discrete-GPU mmap.
    pub fn set_prefer_ranges(&mut self, enabled: bool) {
        self.prefer_ranges = enabled;
    }
    pub fn source_identity(&self) -> Result<Arc<SourceIdentity>, SourceError> {
        self.hfq.source_identity()
    }

    pub fn tensor_range(&self, name: &str) -> Result<Option<SourceRangeDescriptor>, SourceError> {
        self.hfq.tensor_range(name)
    }

    /// See [`HfqFile::span_range`].
    pub fn span_range(
        &self,
        offset: usize,
        len: usize,
        dtype: &str,
        logical_shape: Vec<usize>,
    ) -> Result<SourceRangeDescriptor, SourceError> {
        self.hfq.span_range(offset, len, dtype, logical_shape)
    }

    /// See [`HfqFile::span_bytes`].
    pub fn span_bytes(&self, offset: usize, len: usize) -> Option<&[u8]> {
        self.hfq.span_bytes(offset, len)
    }
}

impl crate::model_source::ModelSource for HfqModelSource {
    fn metadata_json(&self) -> &str {
        &self.hfq.metadata_json
    }

    fn arch_id(&self) -> u32 {
        self.hfq.arch_id
    }

    fn quant_config(&self) -> Option<&crate::model_source::QuantConfig> {
        None // HFQ files encode quant_type per-tensor
    }

    fn tensor_data(&self, name: &str) -> Option<(&crate::model_source::TensorInfo, &[u8])> {
        let idx = *self.index.get(name)?;
        let (_info, bytes) = self.hfq.tensor_data(name)?;
        Some((&self.infos[idx], bytes))
    }

    fn tensor_info(&self, name: &str) -> Option<&crate::model_source::TensorInfo> {
        self.index.get(name).map(|&i| &self.infos[i])
    }
    fn tensor_range(&self, name: &str) -> Result<Option<SourceRangeDescriptor>, SourceError> {
        HfqModelSource::tensor_range(self, name)
    }

    fn tensor_payload<'a>(
        &'a self,
        name: &str,
    ) -> Result<Option<crate::model_source::SourcePayload<'a>>, SourceError> {
        use crate::model_source::SourcePayload;
        if !self.prefer_ranges {
            if let Some((info, bytes)) = self.tensor_data(name) {
                return Ok(Some(SourcePayload::Borrowed { info, bytes }));
            }
        }
        Ok(self.tensor_range(name)?.map(SourcePayload::Range))
    }

    fn tensor_names(&self) -> Vec<&str> {
        self.hfq.tensor_names()
    }

    fn path(&self) -> &std::path::Path {
        self.hfq.path()
    }
}

// ─── Config from HFQ / safetensors metadata ─────────────────────────────────

#[derive(Deserialize)]
struct RawLlamaConfig {
    model_type: String,
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    #[serde(default)]
    num_key_value_heads: Option<usize>,
    intermediate_size: usize,
    vocab_size: usize,
    #[serde(default)]
    head_dim: Option<usize>,
    #[serde(default = "default_llama_eps")]
    rms_norm_eps: f32,
    #[serde(default = "default_llama_max_pos")]
    max_position_embeddings: usize,
    #[serde(default)]
    rope_theta: Option<f32>,
    // Real safetensors configs ship `bos_token_id`/`eos_token_id` as either a
    // scalar (most LLaMA/Mistral) or an array (Llama-3.1: `[128001, 128009]`).
    // Keep them as raw Values and resolve to the FIRST element in finalize
    // (uniform with qwen2's `eos_token_id = eos_token_ids[0]`).
    #[serde(default)]
    bos_token_id: Option<serde_json::Value>,
    #[serde(default)]
    eos_token_id: Option<serde_json::Value>,
}

fn default_llama_eps() -> f32 {
    1e-5
}
fn default_llama_max_pos() -> usize {
    2048
}
fn default_llama_rope() -> f32 {
    10000.0
}
/// Resolve a scalar-or-array `bos_token_id`/`eos_token_id` to a single token,
/// using the first element of an array (uniform with qwen2). Absent/null/
/// unexpected → default.
fn first_token_or(v: Option<&serde_json::Value>, default: u32) -> u32 {
    match v {
        Some(serde_json::Value::Number(n)) => n.as_u64().map(|x| x as u32).unwrap_or(default),
        Some(serde_json::Value::Array(a)) => a
            .first()
            .and_then(|e| e.as_u64())
            .map(|x| x as u32)
            .unwrap_or(default),
        _ => default,
    }
}

/// Shared finalize for the LLaMA-family config parsers. `has_qk_norm` is a
/// tensor-presence probe that can't go through a `&str`-only deserializer, so
/// the caller supplies it.
fn llama_config_from_value(
    config: &serde_json::Value,
    has_qk_norm: bool,
) -> Result<LlamaConfig, String> {
    let raw: RawLlamaConfig = serde_json::from_value(config.clone())
        .map_err(|e| format!("llama: parsing config failed: {e}"))?;
    let arch = match raw.model_type.as_str() {
        "llama" | "mistral" => ModelArch::Llama,
        "qwen3" | "qwen2" => ModelArch::Qwen3,
        _ => ModelArch::Llama,
    };
    let n_kv_heads = raw.num_key_value_heads.unwrap_or(raw.num_attention_heads);
    let head_dim = raw
        .head_dim
        .unwrap_or(raw.hidden_size / raw.num_attention_heads);
    Ok(LlamaConfig {
        arch,
        dim: raw.hidden_size,
        hidden_dim: raw.intermediate_size,
        n_layers: raw.num_hidden_layers,
        n_heads: raw.num_attention_heads,
        n_kv_heads,
        vocab_size: raw.vocab_size,
        head_dim,
        norm_eps: raw.rms_norm_eps,
        max_seq_len: raw.max_position_embeddings,
        // transformers >= 5 nests theta inside `rope_parameters` and prefers it
        // over a top-level key (`convert_rope_params_to_dict`).
        rope_freq_base: config["rope_parameters"]["rope_theta"]
            .as_f64()
            .map(|t| t as f32)
            .or(raw.rope_theta)
            .unwrap_or_else(default_llama_rope),
        rope_llama3: llama3_rope(config)?,
        bos_token: first_token_or(raw.bos_token_id.as_ref(), 1),
        eos_token: first_token_or(raw.eos_token_id.as_ref(), 2),
        has_qk_norm,
    })
}

/// The checkpoint's `rope_parameters` / `rope_scaling` as the LLaMA carrier's
/// RoPE: plain, or the `llama3` remap (HF `_compute_llama3_parameters`). Other
/// `rope_type`s refuse rather than run unscaled.
fn llama3_rope(config: &serde_json::Value) -> Result<rdna_compute::rope::RopeLlama3, String> {
    use rdna_compute::rope::RopeLlama3;
    let Some(p) = ["rope_parameters", "rope_scaling"]
        .iter()
        .find_map(|key| config.get(*key).filter(|v| v.is_object()))
    else {
        return Ok(RopeLlama3::OFF);
    };
    let kind = p
        .get("rope_type")
        .or_else(|| p.get("type"))
        .and_then(serde_json::Value::as_str)
        .unwrap_or("default");
    match kind {
        "default" => return Ok(RopeLlama3::OFF),
        "llama3" => {}
        other => {
            return Err(format!(
                "llama: unsupported rope_type {other:?} (supported: default, llama3)"
            ))
        }
    }
    let float = |key: &str| {
        p.get(key)
            .and_then(serde_json::Value::as_f64)
            .ok_or_else(|| format!("llama: llama3 rope_parameters missing {key}"))
    };
    let (factor, low, high) = (
        float("factor")?,
        float("low_freq_factor")?,
        float("high_freq_factor")?,
    );
    let original = p
        .get("original_max_position_embeddings")
        .and_then(serde_json::Value::as_u64)
        .ok_or("llama: llama3 rope_parameters missing original_max_position_embeddings")?;
    if !(factor.is_finite() && factor >= 1.0 && high > low) {
        return Err(format!(
            "llama: llama3 rope needs factor >= 1 and high_freq_factor > low_freq_factor \
             (factor {factor}, low {low}, high {high})"
        ));
    }
    Ok(RopeLlama3::new(factor, low, high, original as usize))
}

pub fn config_from_hfq(hfq: &HfqFile) -> Result<LlamaConfig, String> {
    let meta: serde_json::Value = serde_json::from_str(&hfq.metadata_json)
        .map_err(|e| format!("llama: metadata_json invalid: {e}"))?;
    let config = meta
        .get("config")
        .ok_or_else(|| "llama: metadata_json missing `config`".to_string())?;
    let has_qk_norm = hfq
        .find_tensor("model.layers.0.self_attn.q_norm.weight")
        .is_some();
    llama_config_from_value(config, has_qk_norm)
}

// ─── Weight Loading ─────────────────────────────────────────────────────────

/// Load a tensor as F32 on GPU (for norms, embeddings).
fn load_f16_tensor(
    hfq: &HfqFile,
    gpu: &mut Gpu,
    st_name: &str,
    shape: &[usize],
) -> HipResult<GpuTensor> {
    let (info, data) = hfq
        .tensor_data(st_name)
        .unwrap_or_else(|| panic!("tensor not found: {st_name}"));

    let f32_data: Vec<f32> = match info.quant_type {
        1 => {
            // F16
            data.chunks_exact(2)
                .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect()
        }
        2 => {
            // F32
            data.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        }
        _ => panic!(
            "expected F16/F32 tensor for {st_name}, got quant_type={}",
            info.quant_type
        ),
    };

    gpu.upload_f32(&f32_data, shape)
}

/// Resolve a validated AWQ scale sidecar payload as little-endian F32 bytes.
///
/// Phase A Stage A — AWQ sidecar lookup. The quantizer emits per-tensor
/// sidecars named `<weight_name>.awq_scale.weight` (1D F16, length K)
/// alongside MQ4-quantized weights. Returns `None` when no sidecar exists
/// or it fails validation (callers keep `awq_scale` as `None`, matching
/// pre-Stage-A behavior).
///
/// This is the single parse core for both the legacy direct uploader below
/// and pool-aware constructor paths (e.g. DFlash): the naming convention,
/// validation, and F16 → F32 conversion live here exactly once so the two
/// upload paths cannot drift into parallel parsers.
///
/// Naming convention: replace trailing `.weight` with `.awq_scale.weight`.
/// Matches hipfire-quantize's emit pattern.
///
/// Internally uses `tensor_data_vec`, which on Unix routes through pread
/// + fadvise_dontneed (avoids page cache buildup on unified-memory APUs)
/// and on non-Unix falls back to mmap. Sidecars are small (K ≤ ~12288
/// elements, ~48 KB peak), so the owned-Vec copy is negligible.
pub fn awq_scale_f32_bytes(hfq: &HfqFile, weight_name: &str, k: usize) -> Option<Vec<u8>> {
    let sidecar_name = match weight_name.strip_suffix(".weight") {
        Some(stem) => format!("{stem}.awq_scale.weight"),
        None => format!("{weight_name}.awq_scale.weight"),
    };
    let (sc_info, sc_data) = hfq.tensor_data_vec(&sidecar_name)?;
    // Must be 1D F16, length K. quant_type 1 = F16 per the existing
    // load_f16_tensor path.
    if sc_info.quant_type != 1 {
        eprintln!(
            "warning: AWQ sidecar {sidecar_name} has quant_type={} (expected 1=F16); skipping",
            sc_info.quant_type
        );
        return None;
    }
    if sc_info.shape.len() != 1 || sc_info.shape[0] as usize != k {
        eprintln!(
            "warning: AWQ sidecar {sidecar_name} shape mismatch ({:?} vs expected [{}]); skipping",
            sc_info.shape, k
        );
        return None;
    }
    // Convert F16 → F32 on host before upload, so the kernel receives
    // a `const float*` and doesn't need <hip/hip_fp16.h>. The 2× VRAM
    // cost vs raw F16 is negligible at these sizes.
    let f32_data: Vec<f32> = sc_data
        .chunks_exact(2)
        .map(|c| crate::llama::f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect();
    Some(f32_data.iter().flat_map(|&v| v.to_le_bytes()).collect())
}

/// Load an AWQ scale sidecar tensor from an HFQ file onto GPU.
///
/// The forward path uses these to apply `x /= awq_scale` before the rotation
/// kernel, completing the AWQ math `(W·s) · (x/s) = W·x`. Backward-compatible:
/// when no sidecar exists (the common case for pre-Stage-A .hfq files), this
/// returns None and the runtime behaves identically to before.
pub fn load_awq_scale(hfq: &HfqFile, gpu: &Gpu, weight_name: &str, k: usize) -> Option<GpuTensor> {
    let f32_bytes = awq_scale_f32_bytes(hfq, weight_name, k)?;
    gpu.upload_raw(&f32_bytes, &[f32_bytes.len()]).ok()
}

/// Load an MQ4G256V2-Lloyd (qt=52) codebook sidecar and build kernel LUTs.
///
/// Reads `<weight>.lloyd_levels.weight` (F32, shape [16], levels in [0,15]
/// units — see `crate::lloyd_lut`) and returns the centered kernel-arg LUTs
/// `(e4m3, f16, c16)`. Hard-fails when the sidecar is absent or malformed: a
/// Lloyd tensor without its codebook must fail the load, never silently
/// decode on the uniform grid.
pub fn load_lloyd_lut(
    hfq: &HfqFile,
    weight_name: &str,
) -> Result<([u32; 4], [u32; 8], [u32; 4]), HipError> {
    use crate::lloyd_lut::{
        lloyd_levels_from_sidecar, lloyd_lut_c16_from_levels, lloyd_luts_from_levels,
        lloyd_sidecar_name,
    };
    let sidecar = lloyd_sidecar_name(weight_name);
    let (info, data) = hfq.tensor_data_vec(&sidecar).ok_or_else(|| {
        HipError::new(
            0,
            &format!(
                "MQ4G256V2Lloyd weight {weight_name} has no codebook sidecar {sidecar}: \
                 re-quantize with a build that emits lloyd_levels (F32 [16])"
            ),
        )
    })?;
    let levels = lloyd_levels_from_sidecar(info.quant_type, &info.shape, &data).map_err(|e| {
        HipError::new(
            0,
            &format!("MQ4G256V2Lloyd weight {weight_name} sidecar {sidecar} invalid: {e}"),
        )
    })?;
    let (e4m3, f16) = lloyd_luts_from_levels(&levels);
    let c16 = lloyd_lut_c16_from_levels(&levels).map_err(|e| {
        HipError::new(
            0,
            &format!("MQ4G256V2Lloyd weight {weight_name} sidecar {sidecar} invalid: {e}"),
        )
    })?;
    Ok((e4m3, f16, c16))
}

/// Load a weight tensor (quantized or F16) onto GPU.
pub(crate) fn load_weight_tensor(
    hfq: &HfqFile,
    gpu: &mut Gpu,
    name: &str,
    m: usize,
    k: usize,
    candidates: fn(&str) -> Vec<String>,
    target: MemoryTarget,
) -> HipResult<WeightTensor> {
    let st_name = candidates(name)
        .into_iter()
        .find(|c| hfq.find_tensor_info(c).is_some())
        .ok_or_else(|| HipError::new(0, &format!("tensor not found: {name}")))?;
    let (info, data) = hfq
        .tensor_data(&st_name)
        .ok_or_else(|| HipError::new(0, &format!("tensor not found: {st_name}")))?;

    let mut wt = match info.quant_type {
        1 => {
            // F16 — the HFQ path host-decodes to F32 for the F32 GEMV (NOT a
            // verbatim upload, so not a RAW_CODECS row; dequant_weight_raw keeps F16).
            let f32_data: Vec<f32> = data
                .chunks_exact(2)
                .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect();
            let bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(f32_data.as_ptr() as *const u8, f32_data.len() * 4)
            };
            let buf = upload_decoded_bytes(gpu, target, bytes, &[m, k])?;
            Ok::<WeightTensor, HipError>(WeightTensor {
                buf,
                gpu_dtype: DType::F32,
                m,
                k,
                row_stride: 0,
                awq_scale: None,
                lloyd_lut_e4m3: None,
                lloyd_lut_f16: None,
                lloyd_lut_c16: None,
            })
        }
        52 => match raw_codec(52) {
            Some(c) => {
                // Centered headers: zp → zp' BEFORE upload. `data` borrows the
                // mmap, so center an owned copy (one memcpy per Lloyd tensor).
                let mut centered = data.to_vec();
                crate::lloyd_lut::apply_lloyd_centering(&mut centered, m, k)
                    .map_err(|e| HipError::new(0, &format!("weight {st_name}: {e}")))?;
                decode_raw_codec(gpu, c, &centered, m, k, &st_name, target)
            }
            None => Err(HipError::new(0, "weight format qt=52 has no decoder in this hipfire build; update hipfire or re-download a build of the model in a supported format")),
        },
        other => match raw_codec(other) {
            Some(c) => decode_raw_codec(gpu, c, data, m, k, &st_name, target),
            None => Err(HipError::new(
                0,
                &format!("weight {st_name} uses quant_type {other}, which this hipfire build cannot load; update hipfire or re-download a build of the model in a supported format"),
            )),
        },
    }?;
    // Centralized AWQ sidecar attachment. Replaces the prior per-arm
    // inline `load_awq_scale()` calls at the qt=13 / qt=17 arms — those
    // were the only loaders touching `awq_scale` and missing arms (qt=15
    // MQ6, qt=18 MQ2, qt=19/20 Lloyd, qt=24 MFP4) would silently drop
    // sidecars if added later. Routed through `DType::supports_awq_sidecar`
    // so future widening is a single helper edit, not a scattered
    // per-loader hunt. See dispatch.rs for the allow-list rationale.
    if wt.gpu_dtype.supports_awq_sidecar() {
        wt.awq_scale = load_awq_scale(hfq, gpu, &st_name, k);
    }
    // Lloyd codebook attachment: fail CLOSED when a qt=52 tensor has no
    // valid sidecar (load_lloyd_lut errors). `lloyd_lut_*` stay None for
    // every other dtype; dispatch refuses Lloyd tensors with None LUTs.
    if wt.gpu_dtype == DType::MQ4G256V2Lloyd {
        let (e4m3, f16, c16) = load_lloyd_lut(hfq, &st_name)?;
        wt.lloyd_lut_e4m3 = Some(e4m3);
        wt.lloyd_lut_f16 = Some(f16);
        wt.lloyd_lut_c16 = Some(c16);
    }
    Ok(wt)
}

/// Pread-safe variant of [`load_weight_tensor`]: uses `tensor_data_vec` so it
/// works after `drop_mmap()`. Signature matches the `HfqBackend::read_proj`
/// function-pointer type. Used by sidecar loaders that call `drop_mmap()`
/// before loading (e.g. the DSpark qwen3 sidecar loader on UMA).
pub fn load_weight_tensor_pread(
    hfq: &HfqFile,
    gpu: &mut Gpu,
    name: &str,
    m: usize,
    k: usize,
    candidates: fn(&str) -> Vec<String>,
    target: MemoryTarget,
) -> HipResult<WeightTensor> {
    let st_name = candidates(name)
        .into_iter()
        .find(|c| hfq.find_tensor_info(c).is_some())
        .ok_or_else(|| HipError::new(0, &format!("tensor not found: {name}")))?;
    let (info, data) = hfq
        .tensor_data_vec(&st_name)
        .ok_or_else(|| HipError::new(0, &format!("tensor not found: {st_name}")))?;

    let mut wt = match info.quant_type {
        1 => {
            // F16 — host-decode to F32 for the F32 GEMV path.
            let f32_data: Vec<f32> = data
                .chunks_exact(2)
                .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect();
            let bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(f32_data.as_ptr() as *const u8, f32_data.len() * 4)
            };
            let buf = upload_decoded_bytes(gpu, target, bytes, &[m, k])?;
            Ok::<WeightTensor, HipError>(WeightTensor {
                buf,
                gpu_dtype: DType::F32,
                m,
                k,
                row_stride: 0,
                awq_scale: None,
                lloyd_lut_e4m3: None,
                lloyd_lut_f16: None,
                lloyd_lut_c16: None,
            })
        }
        52 => match raw_codec(52) {
            Some(c) => {
                // Owned Vec: center headers in place, then upload.
                let mut centered = data;
                crate::lloyd_lut::apply_lloyd_centering(&mut centered, m, k)
                    .map_err(|e| HipError::new(0, &format!("weight {st_name}: {e}")))?;
                decode_raw_codec(gpu, c, &centered, m, k, &st_name, target)
            }
            None => Err(HipError::new(0, "weight format qt=52 has no decoder in this hipfire build; update hipfire or re-download a build of the model in a supported format")),
        },
        other => match raw_codec(other) {
            Some(c) => decode_raw_codec(gpu, c, &data, m, k, &st_name, target),
            None => Err(HipError::new(
                0,
                &format!("weight {st_name} uses quant_type {other}, which this hipfire build cannot load; update hipfire or re-download a build of the model in a supported format"),
            )),
        },
    }?;
    if wt.gpu_dtype.supports_awq_sidecar() {
        wt.awq_scale = load_awq_scale(hfq, gpu, &st_name, k);
    }
    if wt.gpu_dtype == DType::MQ4G256V2Lloyd {
        let (e4m3, f16, c16) = load_lloyd_lut(hfq, &st_name)?;
        wt.lloyd_lut_e4m3 = Some(e4m3);
        wt.lloyd_lut_f16 = Some(f16);
        wt.lloyd_lut_c16 = Some(c16);
    }
    Ok(wt)
}

/// Llama-family HFQ weight source. Single-GPU only in practice; preserves the
/// pre-refactor behaviour exactly — no mmap drop, no tied-lm_head alias
/// (always reupload), flat name layout, `norm_bias = 0.0`.
struct LlamaHfqSource<'a> {
    hfq: &'a HfqFile,
    cfg: &'a LlamaConfig,
}
impl WeightSource for LlamaHfqSource<'_> {
    type Layer = LayerWeights;

    fn n_layers(&self) -> usize {
        self.cfg.n_layers
    }

    fn mq4v2_symmetric(&self) -> bool {
        self.hfq.mq4v2_symmetric()
    }

    fn mq3v2_symmetric(&self) -> bool {
        // Open already fail-closed on marker=1 with bad/missing qt49 groups.
        self.hfq.mq3v2_symmetric()
    }

    fn prepare(&mut self, _n_devices: usize) -> HipResult<()> {
        Ok(()) // llama keeps the mmap (read-only `&HfqFile`); matches pre-refactor.
    }

    fn read_embed(&mut self, gpu: &mut Gpu) -> HipResult<(GpuTensor, EmbeddingFormat)> {
        load_embedding_llama(self.hfq, gpu, self.cfg)
    }

    fn read_final_norm(&mut self, gpu: &mut Gpu) -> HipResult<GpuTensor> {
        eprintln!("  loading output_norm...");
        load_f16_tensor(self.hfq, gpu, "model.norm.weight", &[self.cfg.dim])
    }

    fn read_output(
        &mut self,
        gpu: &mut Gpu,
        embd: &GpuTensor,
        embd_fmt: EmbeddingFormat,
        can_alias: bool,
    ) -> HipResult<(WeightTensor, bool)> {
        let cfg = self.cfg;
        let hfq = self.hfq;
        let has_separate = hfq.find_tensor("lm_head.weight").is_some();
        resolve_lm_head(
            gpu,
            has_separate,
            can_alias,
            embd,
            embd_fmt,
            cfg.vocab_size,
            cfg.dim,
            |gpu| {
                load_weight_tensor(
                    hfq,
                    gpu,
                    "lm_head.weight",
                    cfg.vocab_size,
                    cfg.dim,
                    flat_name_candidates,
                    MemoryTarget::Device,
                )
            },
            |gpu| {
                let data = hfq
                    .tensor_data("model.embed_tokens.weight")
                    .ok_or_else(|| HipError::new(0, "embed_tokens not found"))?
                    .1;
                reupload_f16_as_f32(gpu, &data, cfg.vocab_size, cfg.dim)
            },
        )
    }

    fn read_layer(
        &mut self,
        gpu: &mut Gpu,
        i: usize,
        _residency: LayerResidency,
    ) -> HipResult<LayerWeights> {
        let cfg = self.cfg;
        let q_out_dim = cfg.n_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        eprintln!("  loading layer {i}/{} ...", cfg.n_layers);
        let mut b = HfqBackend {
            hfq: self.hfq,
            gpu,
            norm_bias: 0.0,
            candidates: flat_name_candidates,
            read_proj: load_weight_tensor,
            layer: i,
            // Generic llama-family reader is always fully resident — no offload support.
            residency: WeightResidency::Resident,
        };
        load_layer(&mut b, cfg, q_out_dim, kv_dim, i)
    }
    fn free_layer(&mut self, gpu: &mut Gpu, layer: Self::Layer) {
        layer.free_gpu(gpu);
    }
}

/// Load llama-family `model.embed_tokens.weight` and classify its embedding
/// format. Verbatim extraction of the former inline block in `load_weights_hfq`.
fn load_embedding_llama(
    hfq: &HfqFile,
    gpu: &mut Gpu,
    config: &LlamaConfig,
) -> HipResult<(GpuTensor, EmbeddingFormat)> {
    eprintln!("  loading token_embd...");
    let (info, data) = hfq
        .tensor_data("model.embed_tokens.weight")
        .ok_or_else(|| HipError::new(0, "embed_tokens not found"))?;
    // Q4K embeddings are llama-family-only (GGUF-derived). qwen2/qwen35 have no
    // Q4K embedding-lookup kernel — that is why the shared `load_embedding` /

    // `embed_classify` deliberately rejects qt 4 (rejecting at load gives a clean
    // error instead of an "unsupported embedding format" panic deep in the qwen
    // forward pass). So Q4K stays an explicit llama-only branch here; everything
    // else delegates to the shared loader, which also handles the bf16 (qt 16)
    // case that the old `load_f16_tensor` path silently panicked on.
    if info.quant_type == 4 {
        eprintln!("    (Q4K raw, {} MB)", data.len() / 1_000_000);
        let buf = gpu.upload_raw(data, &[data.len()])?;
        return Ok((buf, EmbeddingFormat::Q4K));
    }
    load_embedding(gpu, info.quant_type, data, config.vocab_size, config.dim)
}

/// Reject a mis-tagged Qwen2 HFQ before any model allocation.
///
/// The LLaMA-family `LayerWeights` type has no attention-bias tensors. A
/// Qwen2 file carrying `q_proj.bias` would therefore load and produce
/// silently-wrong output unless this admission check runs before every loader
/// route, including the manifest pilot.
pub fn validate_llama_hfq_admission(hfq: &HfqFile) -> HipResult<()> {
    if hfq
        .find_tensor_info("model.layers.0.self_attn.q_proj.bias")
        .is_some()
    {
        return Err(hip_bridge::HipError::new(
            0,
            &format!(
                "refusing to load Qwen2 HFQ through the LLaMA family path: \
                 this file is a Qwen2 model (tensor \
                 `model.layers.0.self_attn.q_proj.bias` is present, so it has attention \
                 biases) but it is labelled arch_id = {} (LLaMA). The LLaMA loader drops \
                 the Q/K/V biases and would produce wrong output. Re-quantize the model \
                 with `hipfire-quantize --arch-id 7 ...` so it loads as a Qwen2 model.",
                hfq.arch_id
            ),
        ));
    }
    Ok(())
}

/// Load LLaMA weights from an HFQ file onto GPU.
pub fn load_weights_hfq(
    hfq: &HfqFile,
    config: &LlamaConfig,
    gpu: &mut Gpu,
) -> HipResult<LlamaWeights> {
    validate_llama_hfq_admission(hfq)?;

    let mut source = LlamaHfqSource { hfq, cfg: config };
    let layout = crate::model_load::Layout::single(config.n_layers);
    let LoadedWeights {
        token_embd,
        embd_format,
        output_norm,
        output,
        layers,
        lm_head_aliases_embd,
    } = rt_load_weights(&mut source, std::slice::from_mut(gpu), &layout)?;
    Ok(LlamaWeights {
        token_embd,
        embd_format,
        output_norm,
        output,
        layers,
        lm_head_aliases_embd,
    })
}

struct PendingLlamaLayer {
    attn_norm: Option<GpuTensor>,
    wq: Option<WeightTensor>,
    wk: Option<WeightTensor>,
    wv: Option<WeightTensor>,
    wo: Option<WeightTensor>,
    q_norm: Option<GpuTensor>,
    k_norm: Option<GpuTensor>,
    ffn_norm: Option<GpuTensor>,
    w_gate: Option<WeightTensor>,
    w_up: Option<WeightTensor>,
    w_down: Option<WeightTensor>,
}

impl PendingLlamaLayer {
    fn cleanup<B: WeightBackend>(&mut self, b: &mut B) {
        fn free_weight<B: WeightBackend>(b: &mut B, weight: WeightTensor) {
            if let Some(awq) = weight.awq_scale {
                b.free_tensor(awq);
            }
            b.free_tensor(weight.buf);
        }

        for weight in [
            self.w_down.take(),
            self.w_up.take(),
            self.w_gate.take(),
            self.wo.take(),
            self.wv.take(),
            self.wk.take(),
            self.wq.take(),
        ]
        .into_iter()
        .flatten()
        {
            free_weight(b, weight);
        }
        for tensor in [
            self.ffn_norm.take(),
            self.k_norm.take(),
            self.q_norm.take(),
            self.attn_norm.take(),
        ]
        .into_iter()
        .flatten()
        {
            b.free_tensor(tensor);
        }
    }
}

/// Single llama per-layer walk over a `WeightBackend`. Dense-only (no MoE,
/// no DeltaNet). `q_out_dim`/`kv_dim` are passed in so the caller reuses the
/// exact dims it already computes.
pub fn load_layer<B: WeightBackend>(
    b: &mut B,
    config: &crate::llama::LlamaConfig,
    q_out_dim: usize,
    kv_dim: usize,
    i: usize,
) -> HipResult<LayerWeights> {
    b.set_layer(i);
    let mut pending = PendingLlamaLayer {
        attn_norm: None,
        wq: None,
        wk: None,
        wv: None,
        wo: None,
        q_norm: None,
        k_norm: None,
        ffn_norm: None,
        w_gate: None,
        w_up: None,
        w_down: None,
    };
    macro_rules! stage {
        ($slot:ident, $load:expr) => {
            match $load {
                Ok(owner) => pending.$slot = Some(owner),
                Err(err) => {
                    pending.cleanup(b);
                    return Err(err);
                }
            }
        };
    }
    macro_rules! take {
        ($slot:ident) => {
            pending.$slot.take().expect(concat!(
                "load_layer: missing staged owner ",
                stringify!($slot)
            ))
        };
    }

    stage!(attn_norm, b.norm("input_layernorm.weight", &[config.dim]));
    stage!(wq, b.proj("self_attn.q_proj", q_out_dim, config.dim));
    stage!(wk, b.proj("self_attn.k_proj", kv_dim, config.dim));
    stage!(wv, b.proj("self_attn.v_proj", kv_dim, config.dim));
    stage!(wo, b.proj("self_attn.o_proj", config.dim, q_out_dim));
    if config.has_qk_norm {
        stage!(
            q_norm,
            b.norm("self_attn.q_norm.weight", &[config.head_dim])
        );
        stage!(
            k_norm,
            b.norm("self_attn.k_norm.weight", &[config.head_dim])
        );
    }
    stage!(
        ffn_norm,
        b.norm("post_attention_layernorm.weight", &[config.dim])
    );
    stage!(
        w_gate,
        b.proj("mlp.gate_proj", config.hidden_dim, config.dim)
    );
    stage!(w_up, b.proj("mlp.up_proj", config.hidden_dim, config.dim));
    stage!(
        w_down,
        b.proj("mlp.down_proj", config.dim, config.hidden_dim)
    );

    Ok(LayerWeights {
        attn_norm: take!(attn_norm),
        wq: take!(wq),
        wk: take!(wk),
        wv: take!(wv),
        wo: take!(wo),
        q_norm: pending.q_norm.take(),
        k_norm: pending.k_norm.take(),
        ffn_norm: take!(ffn_norm),
        w_gate: take!(w_gate),
        w_up: take!(w_up),
        w_down: take!(w_down),
    })
}

// ─── Safetensors-directory config parsing (LLaMA / Qwen3 arch) ─────────────

/// Parse a LlamaConfig from a SafetensorsSource's metadata JSON.
/// The metadata JSON has structure: `{ "config": { ...config.json... } }`.
pub fn config_from_safetensors_llama(
    source: &dyn crate::model_source::ModelSource,
) -> Result<LlamaConfig, String> {
    let meta: serde_json::Value = serde_json::from_str(source.metadata_json())
        .map_err(|e| format!("llama: metadata_json invalid: {e}"))?;
    let config = meta
        .get("config")
        .ok_or_else(|| "llama: metadata_json missing `config`".to_string())?;
    let has_qk_norm = source
        .tensor_info("model.layers.0.self_attn.q_norm.weight")
        .is_some();
    llama_config_from_value(config, has_qk_norm)
}

// ─── HFQM streaming writer (calibration collector) ──────────────────────────

/// One in-memory tensor for [`write_hfqm_package_mem`].
pub struct HfqMemTensor {
    pub name: String,
    pub quant_type: u8,
    pub shape: Vec<u32>,
    pub group_size: u32,
    pub data: Vec<u8>,
}

/// Descriptor for one tensor in a streaming HFQM write. `data_len` is the exact
/// payload byte count (deterministic from `shape` + `quant_type`), so the index
/// can be written before any payload is materialized — that is what lets the
/// collector stream multi-GB Hessians one tensor at a time instead of holding
/// them all in RAM.
pub struct HfqStreamEntry {
    pub name: String,
    pub quant_type: u8,
    pub shape: Vec<u32>,
    pub group_size: u32,
    pub data_len: u64,
}

/// Streaming HFQM writer: write the header + metadata + index up front (payload
/// sizes come from `entries`), then call `write_nth(i, w)` once per entry, in
/// index order, to stream that tensor's `data_len` bytes directly to the file.
/// Only one tensor's payload need exist in memory at a time. `write_nth` MUST
/// write exactly `entries[i].data_len` bytes. This is the canonical HFQM layout
/// impl (the in-memory [`write_hfqm_package_mem`] is a thin wrapper over it).
pub fn write_hfqm_package_streaming(
    path: &Path,
    arch_id: u32,
    metadata_json: &str,
    entries: &[HfqStreamEntry],
    mut write_nth: impl FnMut(usize, &mut dyn Write) -> std::io::Result<()>,
) -> std::io::Result<()> {
    let meta = metadata_json.as_bytes();
    let metadata_offset = 32u64;
    let index_offset = metadata_offset + meta.len() as u64;
    let mut index = Vec::new();
    index.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for e in entries {
        let nb = e.name.as_bytes();
        if nb.len() > u16::MAX as usize {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("HFQM entry name too long: {}", e.name),
            ));
        }
        index.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        index.extend_from_slice(nb);
        index.push(e.quant_type);
        index.push(e.shape.len() as u8);
        for &d in &e.shape {
            index.extend_from_slice(&d.to_le_bytes());
        }
        index.extend_from_slice(&e.group_size.to_le_bytes());
        index.extend_from_slice(&e.data_len.to_le_bytes());
    }
    let data_start = index_offset + index.len() as u64;
    let data_offset = (data_start + 4095) & !4095;
    let mut f = std::io::BufWriter::new(File::create(path)?);
    f.write_all(b"HFQM")?;
    f.write_all(&1u32.to_le_bytes())?;
    f.write_all(&arch_id.to_le_bytes())?;
    f.write_all(&(entries.len() as u32).to_le_bytes())?;
    f.write_all(&metadata_offset.to_le_bytes())?;
    f.write_all(&data_offset.to_le_bytes())?;
    f.write_all(meta)?;
    f.write_all(&index)?;
    f.write_all(&vec![0u8; (data_offset - data_start) as usize])?;
    for (i, e) in entries.iter().enumerate() {
        let mut counter = CountingWriter {
            inner: &mut f,
            written: 0,
        };
        write_nth(i, &mut counter)?;
        if counter.written != e.data_len {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "HFQM entry {}: wrote {} bytes, index declared {}",
                    e.name, counter.written, e.data_len
                ),
            ));
        }
    }
    f.flush()?;
    Ok(())
}

struct CountingWriter<'a, W: Write> {
    inner: &'a mut W,
    written: u64,
}

impl<W: Write> Write for CountingWriter<'_, W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.written += n as u64;
        Ok(n)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

/// Write an HFQM container from in-memory tensors. Thin wrapper over
/// [`write_hfqm_package_streaming`] for callers that already hold every payload
/// in RAM (e.g. small sidecars, tests). Large producers (the calibration
/// collector) should stream instead.
pub fn write_hfqm_package_mem(
    path: &Path,
    arch_id: u32,
    metadata_json: &str,
    tensors: &[HfqMemTensor],
) -> std::io::Result<()> {
    let entries: Vec<HfqStreamEntry> = tensors
        .iter()
        .map(|t| HfqStreamEntry {
            name: t.name.clone(),
            quant_type: t.quant_type,
            shape: t.shape.clone(),
            group_size: t.group_size,
            data_len: t.data.len() as u64,
        })
        .collect();
    write_hfqm_package_streaming(path, arch_id, metadata_json, &entries, |i, w| {
        w.write_all(&tensors[i].data)
    })
}

/// HFQM package reader for calibration part files. Thin wrapper over
/// [`HfqFile`] that exposes the collector's `combine_calib_parts` API
/// (`entries()` + `blob_data(name)`) without duplicating index parsing.
pub struct HfqPackage {
    inner: HfqFile,
}

impl HfqPackage {
    pub fn open(path: &Path) -> std::io::Result<Self> {
        Ok(Self {
            inner: HfqFile::open(path)?,
        })
    }
    pub fn entries(&self) -> Vec<HfqPackageEntry> {
        self.inner
            .tensors()
            .iter()
            .map(|t| HfqPackageEntry {
                name: t.name.clone(),
                quant_type: t.quant_type,
                shape: t.shape.clone(),
                group_size: t.group_size,
                data_offset: t.data_offset,
                data_size: t.data_size,
            })
            .collect()
    }
    pub fn blob_data(&self, name: &str) -> Option<&[u8]> {
        let info = self.inner.tensors().iter().find(|t| t.name == name)?;
        self.inner
            .mmap
            .as_ref()
            .map(|m| &m[info.data_offset..info.data_offset + info.data_size] as &[u8])
    }
}
#[derive(Debug, Clone)]
pub struct HfqPackageEntry {
    pub name: String,
    pub quant_type: u8,
    pub shape: Vec<u32>,
    pub group_size: u32,
    pub data_offset: usize,
    pub data_size: usize,
}

#[cfg(test)]
mod llama_config_tests {
    use super::*;

    fn config_value(model_type: &str) -> serde_json::Value {
        serde_json::json!({
            "architecture": "llama",
            "config": {
                "model_type": model_type,
                "hidden_size": 4096,
                "num_hidden_layers": 32,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "intermediate_size": 11008,
                "vocab_size": 32000,
                "head_dim": 128,
                "rms_norm_eps": 1e-6,
                "max_position_embeddings": 8192,
                "rope_theta": 500000.0,
                "bos_token_id": 128000,
                "eos_token_id": 128001
            }
        })
    }

    #[test]
    fn full_envelope_every_field() {
        let envelope = config_value("llama");
        let config = envelope.get("config").unwrap();
        let c = llama_config_from_value(config, false).unwrap();
        assert_eq!(c.arch, ModelArch::Llama);
        assert_eq!(c.dim, 4096);
        assert_eq!(c.hidden_dim, 11008);
        assert_eq!(c.n_layers, 32);
        assert_eq!(c.n_heads, 32);
        assert_eq!(c.n_kv_heads, 8);
        assert_eq!(c.vocab_size, 32000);
        assert_eq!(c.head_dim, 128);
        assert_eq!(c.norm_eps, 1e-6);
        assert_eq!(c.max_seq_len, 8192);
        assert_eq!(c.rope_freq_base, 500000.0);
        assert_eq!(c.bos_token, 128000);
        assert_eq!(c.eos_token, 128001);
        assert!(!c.has_qk_norm);
    }

    #[test]
    fn transformers5_rope_parameters_theta() {
        use rdna_compute::rope::RopeLlama3;
        let mut config = config_value("llama")["config"].clone();
        config.as_object_mut().unwrap().remove("rope_theta");
        let c = llama_config_from_value(&config, false).unwrap();
        assert_eq!(c.rope_freq_base, 10000.0);
        config["rope_parameters"] = serde_json::json!({
            "rope_type": "llama3", "rope_theta": 500000.0, "factor": 32.0,
            "low_freq_factor": 1.0, "high_freq_factor": 4.0,
            "original_max_position_embeddings": 8192
        });
        let c = llama_config_from_value(&config, false).unwrap();
        assert_eq!(c.rope_freq_base, 500000.0);
        assert_eq!(c.rope_llama3, RopeLlama3::new(32.0, 1.0, 4.0, 8192));
        config["rope_theta"] = serde_json::json!(10000.0);
        let c = llama_config_from_value(&config, false).unwrap();
        assert_eq!(
            c.rope_freq_base, 500000.0,
            "rope_parameters wins, as in HF 5.x"
        );
    }

    #[test]
    fn rope_scaling_llama3_parses_and_unknown_types_refuse() {
        use rdna_compute::rope::RopeLlama3;
        let mut config = config_value("llama")["config"].clone();
        assert_eq!(
            llama_config_from_value(&config, false).unwrap().rope_llama3,
            RopeLlama3::OFF
        );
        config["rope_scaling"] = serde_json::json!({
            "rope_type": "llama3", "factor": 32.0, "low_freq_factor": 1.0,
            "high_freq_factor": 4.0, "original_max_position_embeddings": 8192
        });
        assert_eq!(
            llama_config_from_value(&config, false).unwrap().rope_llama3,
            RopeLlama3::new(32.0, 1.0, 4.0, 8192)
        );
        config["rope_scaling"] = serde_json::json!({"rope_type": "yarn", "factor": 4.0});
        let err = llama_config_from_value(&config, false).unwrap_err();
        assert!(err.contains("unsupported rope_type \"yarn\""), "{err}");
    }

    #[test]
    fn arch_enum_mapping() {
        let cases = [
            ("llama", ModelArch::Llama),
            ("mistral", ModelArch::Llama),
            ("qwen3", ModelArch::Qwen3),
            ("qwen2", ModelArch::Qwen3),
            ("something_else", ModelArch::Llama),
        ];
        for (mt, expect) in cases {
            let envelope = config_value(mt);
            let config = envelope.get("config").unwrap();
            let c = llama_config_from_value(config, false).unwrap();
            assert_eq!(c.arch, expect, "model_type {mt:?}");
        }
    }

    #[test]
    fn defaults_when_optional_absent() {
        let config = serde_json::json!({
            "model_type": "llama",
            "hidden_size": 4096,
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "intermediate_size": 11008,
            "vocab_size": 32000
        });
        let c = llama_config_from_value(&config, false).unwrap();
        assert_eq!(c.norm_eps, 1e-5);
        assert_eq!(c.max_seq_len, 2048);
        assert_eq!(c.rope_freq_base, 10000.0);
        assert_eq!(c.bos_token, 1);
        assert_eq!(c.eos_token, 2);
        assert_eq!(c.n_kv_heads, 32); // defaults to n_heads
        assert_eq!(c.head_dim, 128); // dim / n_heads = 4096 / 32
    }

    #[test]
    fn array_eos_token_id_uses_first_element() {
        // Llama-3.1 ships `eos_token_id` as an array `[128001, 128009]`. The OLD
        // hand-walked parser silently fell back to the default on an array; the
        // serde port (scalar u32) would HARD-ERROR. We now take the first
        // element (uniform with qwen2's `eos_token_id = eos_token_ids[0]`).
        let config = serde_json::json!({
            "model_type": "llama",
            "hidden_size": 4096,
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "intermediate_size": 11008,
            "vocab_size": 32000,
            "bos_token_id": 128000,
            "eos_token_id": [128001, 128009]
        });
        let c = llama_config_from_value(&config, false).unwrap();
        assert_eq!(c.eos_token, 128001);
        assert_eq!(c.bos_token, 128000);
    }

    #[test]
    fn missing_required_is_err() {
        let config = serde_json::json!({
            "model_type": "llama",
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "intermediate_size": 11008,
            "vocab_size": 32000
        });
        assert!(llama_config_from_value(&config, false).is_err());
    }

    #[test]
    fn has_qk_norm_passthrough() {
        let envelope = config_value("qwen3");
        let config = envelope.get("config").unwrap();
        let c = llama_config_from_value(config, true).unwrap();
        assert!(c.has_qk_norm);
    }
}

/// Shared minimal-HFQ fixture writer for constructor regression tests.
///
/// Home for the writer previously private to `overlay_tests` so DFlash
/// leaf-upload tests can build tiny containers (weight + AWQ sidecar)
/// without duplicating the container layout.

/// MQ3G256V2 (qt=49) group stride: fp16 (d0,z0,d1,z1) + 96 B packed 3-bit codes.
const MQ3V2_GROUP_BYTES: usize = 104;
const MQ3V2_QUANT_TYPE: u8 = 49;
/// 8× code-4 packed as one little-endian 3-byte octet (matches the quantizer).
const MQ3V2_ALL_CODE4_OCTET: [u8; 3] = [0x24, 0x49, 0x92];

fn check_mq3v2_symmetric_group(
    tensor_name: &str,
    group_idx: usize,
    group: &[u8],
) -> Result<(), String> {
    debug_assert_eq!(group.len(), MQ3V2_GROUP_BYTES);
    for half_idx in 0..2 {
        let hoff = half_idx * 4;
        let d_bits = u16::from_le_bytes(group[hoff..hoff + 2].try_into().unwrap());
        let z_bits = u16::from_le_bytes(group[hoff + 2..hoff + 4].try_into().unwrap());
        let d = half::f16::from_bits(d_bits).to_f32();
        if d == 0.0 {
            // Degenerate half: zero must be ±0 and payload all code 4.
            let z_ok = z_bits == 0 || z_bits == 0x8000;
            if !z_ok {
                return Err(format!(
                    "mq3v2 symmetric: tensor '{tensor_name}' group {group_idx} half {half_idx}:                      d==0 but z=0x{z_bits:04x} (expected ±0)"
                ));
            }
            let payload_off = 8 + half_idx * 16 * 3;
            for octet in 0..16 {
                let o = payload_off + octet * 3;
                let got = [group[o], group[o + 1], group[o + 2]];
                if got != MQ3V2_ALL_CODE4_OCTET {
                    return Err(format!(
                        "mq3v2 symmetric: tensor '{tensor_name}' group {group_idx} half {half_idx}:                          d==0 payload octet {octet} is {got:02x?} (expected all code 4 = {MQ3V2_ALL_CODE4_OCTET:02x?})"
                    ));
                }
            }
        } else {
            let expected = half::f16::from_f32(-4.0 * d).to_bits();
            if z_bits != expected {
                return Err(format!(
                    "mq3v2 symmetric: tensor '{tensor_name}' group {group_idx} half {half_idx}:                      z=0x{z_bits:04x}, expected -4*d=0x{expected:04x}"
                ));
            }
        }
    }
    Ok(())
}

fn pread_exact_at(file: &File, offset: usize, dst: &mut [u8]) -> Result<(), String> {
    #[cfg(unix)]
    {
        use std::os::unix::io::AsRawFd;
        let fd = file.as_raw_fd();
        let mut got = 0usize;
        while got < dst.len() {
            let n = unsafe {
                libc::pread(
                    fd,
                    dst[got..].as_mut_ptr() as *mut libc::c_void,
                    dst.len() - got,
                    (offset + got) as libc::off_t,
                )
            };
            if n < 0 {
                return Err(format!(
                    "mq3v2 symmetric: pread failed at offset {}: {}",
                    offset + got,
                    std::io::Error::last_os_error()
                ));
            }
            if n == 0 {
                return Err(format!(
                    "mq3v2 symmetric: short pread at offset {} (got {got}, need {})",
                    offset,
                    dst.len()
                ));
            }
            got += n as usize;
        }
        Ok(())
    }
    #[cfg(not(unix))]
    {
        let _ = (file, offset, dst);
        Err("mq3v2 symmetric: pread streaming requires unix".into())
    }
}

fn validate_mq3v2_symmetric_groups_impl(hfq: &HfqFile) -> Result<(), String> {
    use crate::model_source::ModelSource;
    let mut n_groups = 0usize;
    // Effective name set (base ∪ overlay); each name resolves overlay-first.
    for name in hfq.tensor_names() {
        let Some(info) = hfq.find_tensor_info(name) else {
            continue;
        };
        if info.quant_type != MQ3V2_QUANT_TYPE {
            continue;
        }
        if info.data_size % MQ3V2_GROUP_BYTES != 0 {
            return Err(format!(
                "mq3v2 symmetric: tensor '{name}' data_size {} is not a multiple of {}",
                info.data_size, MQ3V2_GROUP_BYTES
            ));
        }
        let groups = info.data_size / MQ3V2_GROUP_BYTES;
        if let Some((_, data)) = hfq.tensor_data(name) {
            for group_idx in 0..groups {
                let lo = group_idx * MQ3V2_GROUP_BYTES;
                check_mq3v2_symmetric_group(name, group_idx, &data[lo..lo + MQ3V2_GROUP_BYTES])?;
                n_groups += 1;
            }
        } else {
            // Mmap dropped (UMA path): stream one group at a time via pread.
            // Overlay-owned tensors live on the overlay's file handle.
            let owner = if let Some(ov) = &hfq.overlay {
                if ov.find_tensor_info(name).is_some() {
                    ov
                } else {
                    hfq
                }
            } else {
                hfq
            };
            let mut buf = [0u8; MQ3V2_GROUP_BYTES];
            for group_idx in 0..groups {
                let off = info.data_offset + group_idx * MQ3V2_GROUP_BYTES;
                pread_exact_at(&owner._file, off, &mut buf)?;
                check_mq3v2_symmetric_group(name, group_idx, &buf)?;
                n_groups += 1;
            }
        }
    }
    if hfq.mq3v2_symmetric && n_groups == 0 {
        return Err("mq3v2 symmetric: marker mq3v2.symmetric=1 but no qt=49 groups exist".into());
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod hfq_test_fixture {
    use std::io::Write;
    use std::path::Path;

    /// Minimal HFQ writer mirroring `hipfire-quantize`'s `write_hfq`
    /// (`crates/hipfire-quantize/src/main.rs:3398`) byte-for-byte for the
    /// layout `HfqFile::open` parses:
    ///   - 32B header: magic "HFQM", u32 version, u32 arch_id, u32 n_tensors,
    ///     u64 metadata_offset, u64 data_offset.
    ///   - metadata JSON (we emit `{}`; the parser scans matching braces to
    ///     find its end, so it must be valid balanced JSON).
    ///   - index: u32 n; per tensor: u16 name_len, name bytes, u8 quant_type,
    ///     u8 n_dims, n_dims×u32 shape, u32 group_size, u64 data_size.
    ///   - zero padding so the data region starts 4096-aligned.
    ///   - tensor data, concatenated in index order (offsets are derived at
    ///     read time cumulatively from `data_offset`).
    pub(crate) fn write_min_hfq(path: &Path, arch_id: u32, tensors: &[(&str, u8, &[u32], &[u8])]) {
        write_min_hfq_with_meta(path, arch_id, b"{}", tensors);
    }

    /// Like [`write_min_hfq`] but with an explicit metadata JSON blob (must be
    /// brace-balanced; the open parser scans to the matching top-level `}`).
    pub(crate) fn write_min_hfq_with_meta(
        path: &Path,
        arch_id: u32,
        metadata: &[u8],
        tensors: &[(&str, u8, &[u32], &[u8])],
    ) {
        let header_size: u64 = 32;
        let metadata_offset = header_size;
        let index_offset = metadata_offset + metadata.len() as u64;

        let mut index = Vec::new();
        index.extend_from_slice(&(tensors.len() as u32).to_le_bytes());
        for (name, qt, shape, data) in tensors {
            let nb = name.as_bytes();
            index.extend_from_slice(&(nb.len() as u16).to_le_bytes());
            index.extend_from_slice(nb);
            index.push(*qt);
            index.push(shape.len() as u8);
            for &d in *shape {
                index.extend_from_slice(&d.to_le_bytes());
            }
            index.extend_from_slice(&0u32.to_le_bytes()); // group_size
            index.extend_from_slice(&(data.len() as u64).to_le_bytes());
        }

        let data_start_unaligned = index_offset + index.len() as u64;
        let data_offset = (data_start_unaligned + 4095) & !4095;

        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(b"HFQM").unwrap();
        f.write_all(&1u32.to_le_bytes()).unwrap(); // version
        f.write_all(&arch_id.to_le_bytes()).unwrap();
        f.write_all(&(tensors.len() as u32).to_le_bytes()).unwrap();
        f.write_all(&metadata_offset.to_le_bytes()).unwrap();
        f.write_all(&data_offset.to_le_bytes()).unwrap();
        f.write_all(metadata).unwrap();
        f.write_all(&index).unwrap();
        let pad = (data_offset - data_start_unaligned) as usize;
        f.write_all(&vec![0u8; pad]).unwrap();
        for (_, _, _, data) in tensors {
            f.write_all(data).unwrap();
        }
        f.flush().unwrap();
    }
    pub(crate) const COMPACT_PLE_ROW_COUNT: usize = 2;
    pub(crate) const COMPACT_PLE_ROW_WIDTH: usize = 160;
    pub(crate) const COMPACT_PLE_ROW_BYTES: usize = COMPACT_PLE_ROW_WIDTH * 2;
    pub(crate) const COMPACT_PLE_NAMES: [&str; 2] = [
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_10.weight",
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_2.weight",
    ];
    pub(crate) const COMPACT_I64_NAMES: [&str; 3] = [
        "model.language_model.layers.1.ple.ple_embedding.layer_multipliers",
        "model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes",
        "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets",
    ];

    fn qwen4_ple_metadata_json() -> String {
        serde_json::json!({
            "format": "hfqm",
            "format_version": 1,
            "arch_id": 16,
            "model_type": "qwen4_exp",
            "config": {"model_type": "qwen4_exp"},
            "qwen4_ple": {
                "version": 1,
                "multipliers": [
                    23_703_573_157_769i64,
                    20_109_073_645_365i64,
                    8_052_911_324_071i64
                ],
                "head_vocab_sizes": [
                    20_000_003u64, 20_000_023, 20_000_033, 20_000_047,
                    20_000_059, 20_000_063, 20_000_069, 20_000_077,
                    20_000_081, 20_000_093, 20_000_107, 20_000_147,
                    20_000_153, 20_000_159, 20_000_161, 20_000_171
                ],
                "head_offsets": [
                    0u64, 20_000_003, 40_000_026, 60_000_059,
                    80_000_106, 100_000_165, 120_000_228, 140_000_297,
                    160_000_374, 180_000_455, 200_000_548, 220_000_655,
                    240_000_802, 260_000_955, 280_001_114, 300_001_275
                ],
                "padded_rows": 320_001_536u64
            }
        })
        .to_string()
    }

    fn bf16_rows(first: u16, last: u16) -> Vec<u8> {
        [first, last]
            .into_iter()
            .flat_map(|bits| {
                std::iter::repeat(bits.to_le_bytes())
                    .take(COMPACT_PLE_ROW_WIDTH)
                    .flatten()
            })
            .collect()
    }

    fn i64_bytes(values: &[i64]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    }

    pub(crate) fn write_compact_qwen4_ple_hfq(path: &Path) -> std::io::Result<()> {
        let tensors = vec![
            super::HfqMemTensor {
                name: COMPACT_PLE_NAMES[0].to_string(),
                quant_type: 16,
                shape: vec![COMPACT_PLE_ROW_COUNT as u32, COMPACT_PLE_ROW_WIDTH as u32],
                group_size: 0,
                data: bf16_rows(0x10, 0x11),
            },
            super::HfqMemTensor {
                name: COMPACT_PLE_NAMES[1].to_string(),
                quant_type: 16,
                shape: vec![COMPACT_PLE_ROW_COUNT as u32, COMPACT_PLE_ROW_WIDTH as u32],
                group_size: 0,
                data: bf16_rows(0x20, 0x21),
            },
            super::HfqMemTensor {
                name: COMPACT_I64_NAMES[0].to_string(),
                quant_type: 54,
                shape: vec![3],
                group_size: 0,
                data: i64_bytes(&[23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071]),
            },
            super::HfqMemTensor {
                name: COMPACT_I64_NAMES[1].to_string(),
                quant_type: 54,
                shape: vec![16],
                group_size: 0,
                data: i64_bytes(&[
                    20_000_003, 20_000_023, 20_000_033, 20_000_047, 20_000_059, 20_000_063,
                    20_000_069, 20_000_077, 20_000_081, 20_000_093, 20_000_107, 20_000_147,
                    20_000_153, 20_000_159, 20_000_161, 20_000_171,
                ]),
            },
            super::HfqMemTensor {
                name: COMPACT_I64_NAMES[2].to_string(),
                quant_type: 54,
                shape: vec![16],
                group_size: 0,
                data: i64_bytes(&[
                    0,
                    20_000_003,
                    40_000_026,
                    60_000_059,
                    80_000_106,
                    100_000_165,
                    120_000_228,
                    140_000_297,
                    160_000_374,
                    180_000_455,
                    200_000_548,
                    220_000_655,
                    240_000_802,
                    260_000_955,
                    280_001_114,
                    300_001_275,
                ]),
            },
        ];
        super::write_hfqm_package_mem(path, 16, &qwen4_ple_metadata_json(), &tensors)
    }
}

#[cfg(test)]
mod compact_qwen4_ple_tests {
    use super::hfq_test_fixture::{
        write_compact_qwen4_ple_hfq, COMPACT_I64_NAMES, COMPACT_PLE_NAMES, COMPACT_PLE_ROW_BYTES,
        COMPACT_PLE_ROW_COUNT, COMPACT_PLE_ROW_WIDTH,
    };
    use super::*;
    use crate::model_source::{ModelSource, SourceError, SourceFormat, SourcePayload};

    #[test]
    fn direct_source_range_preference_retains_mmap_and_old_payload() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("range-preference.hfq");
        write_compact_qwen4_ple_hfq(&path).unwrap();
        let mut source = HfqModelSource::from_hfq(HfqFile::open(&path).unwrap());
        let name = COMPACT_PLE_NAMES[0];
        assert!(matches!(
            source.tensor_payload(name).unwrap(),
            Some(SourcePayload::Borrowed { .. })
        ));
        let expected = source.tensor_data(name).unwrap().1.to_vec();
        source.set_prefer_ranges(true);
        let Some(SourcePayload::Range(range)) = source.tensor_payload(name).unwrap() else {
            panic!("direct source must prefer checked ranges");
        };
        let mut actual = vec![0; expected.len()];
        range.read_exact(&mut actual).unwrap();
        assert_eq!(actual, expected);
        assert_eq!(source.tensor_data(name).unwrap().1, expected);
        source.set_prefer_ranges(false);
        assert!(matches!(
            source.tensor_payload(name).unwrap(),
            Some(SourcePayload::Borrowed { .. })
        ));
    }

    fn range(hfq: &HfqFile, name: &str) -> SourceRangeDescriptor {
        let source: &dyn ModelSource = hfq;
        match source
            .tensor_payload(name)
            .expect("HFQ range lookup")
            .expect("fixture tensor")
        {
            SourcePayload::Range(descriptor) => descriptor,
            SourcePayload::Borrowed { .. } | SourcePayload::Owned { .. } => {
                panic!("HFQ source must preserve a lazy range payload")
            }
        }
    }

    fn row(descriptor: &SourceRangeDescriptor, local_row: usize) -> Vec<u8> {
        let mut bytes = vec![0u8; COMPACT_PLE_ROW_BYTES];
        let offset = descriptor.offset + (local_row * COMPACT_PLE_ROW_BYTES) as u64;
        descriptor
            .read_exact_at(offset, &mut bytes)
            .expect("bounded PLE row read");
        bytes
    }

    fn assert_bf16_row(bytes: &[u8], bits: u16) {
        assert_eq!(bytes.len(), COMPACT_PLE_ROW_BYTES);
        assert!(bytes
            .chunks_exact(2)
            .all(|chunk| chunk == bits.to_le_bytes()));
        assert_eq!(bytes.len() / 2, COMPACT_PLE_ROW_WIDTH);
    }

    fn i64_values(descriptor: &SourceRangeDescriptor) -> Vec<i64> {
        let mut bytes = vec![0u8; descriptor.length as usize];
        descriptor
            .read_exact(&mut bytes)
            .expect("I64 metadata read");
        bytes
            .chunks_exact(8)
            .map(|chunk| i64::from_le_bytes(chunk.try_into().expect("I64 chunk")))
            .collect()
    }

    #[test]
    fn compact_qwen4_ple_round_trip_binds_lazy_ranges_and_metadata() {
        let dir = tempfile::tempdir().expect("fixture directory");
        let path = dir.path().join("qwen4-ple.hfq");
        write_compact_qwen4_ple_hfq(&path).expect("write compact Qwen4 fixture");

        let hfq = HfqFile::open(&path).expect("reopen compact Qwen4 fixture");
        let metadata: serde_json::Value =
            serde_json::from_str(&hfq.metadata_json).expect("canonical metadata JSON");
        let ple = metadata
            .get("qwen4_ple")
            .expect("canonical qwen4_ple object");
        assert_eq!(
            ple.get("version").and_then(serde_json::Value::as_u64),
            Some(1)
        );
        assert_eq!(
            ple.get("padded_rows").and_then(serde_json::Value::as_u64),
            Some(320_001_536)
        );
        assert_eq!(
            ple.get("multipliers")
                .and_then(serde_json::Value::as_array)
                .map(Vec::len),
            Some(3)
        );
        assert_eq!(
            ple.get("head_vocab_sizes")
                .and_then(serde_json::Value::as_array)
                .map(Vec::len),
            Some(16)
        );
        assert_eq!(
            ple.get("head_offsets")
                .and_then(serde_json::Value::as_array)
                .map(Vec::len),
            Some(16)
        );

        let source: &dyn ModelSource = &hfq;
        assert_eq!(
            source.tensor_names().len(),
            COMPACT_PLE_NAMES.len() + COMPACT_I64_NAMES.len()
        );
        assert_eq!(hfq.pread_buf.borrow().capacity(), 0);
        let first_index_range = range(&hfq, COMPACT_PLE_NAMES[0]);
        assert_eq!(first_index_range.dtype(), "BF16");
        assert_eq!(
            first_index_range.logical_shape(),
            &[COMPACT_PLE_ROW_COUNT, COMPACT_PLE_ROW_WIDTH]
        );
        assert!(matches!(
            source
                .tensor_payload(COMPACT_PLE_NAMES[0])
                .expect("lazy range payload lookup"),
            Some(SourcePayload::Range(_))
        ));
        assert_eq!(hfq.pread_buf.borrow().capacity(), 0);

        let shard_10 = first_index_range;
        let shard_2 = range(&hfq, COMPACT_PLE_NAMES[1]);
        assert_eq!(shard_10.source_identity(), shard_2.source_identity());
        assert_eq!(shard_10.source_identity().format, SourceFormat::Hfq);
        assert_eq!(shard_10.source_identity().manifest.len(), 5);
        assert_eq!(
            shard_10
                .source_identity()
                .manifest
                .iter()
                .map(|entry| entry.name.as_str())
                .collect::<Vec<_>>(),
            COMPACT_PLE_NAMES
                .iter()
                .copied()
                .chain(COMPACT_I64_NAMES.iter().copied())
                .collect::<Vec<_>>()
        );

        let mut numeric_order = COMPACT_PLE_NAMES;
        numeric_order.sort_by_key(|name| {
            name.rsplit_once("shard_")
                .and_then(|(_, suffix)| suffix.strip_suffix(".weight"))
                .and_then(|suffix| suffix.parse::<usize>().ok())
                .expect("numeric PLE suffix")
        });
        assert_eq!(numeric_order, [COMPACT_PLE_NAMES[1], COMPACT_PLE_NAMES[0]]);
        assert_bf16_row(&row(&shard_2, 0), 0x20);
        assert_bf16_row(&row(&shard_2, 1), 0x21);
        assert_bf16_row(&row(&shard_10, 0), 0x10);
        assert_bf16_row(&row(&shard_10, 1), 0x11);
        assert_bf16_row(&row(&shard_2, COMPACT_PLE_ROW_COUNT - 1), 0x21);
        assert_bf16_row(&row(&shard_10, 0), 0x10);

        assert_eq!(
            i64_values(&range(&hfq, COMPACT_I64_NAMES[0])),
            vec![23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071]
        );
        assert_eq!(
            i64_values(&range(&hfq, COMPACT_I64_NAMES[1])),
            vec![
                20_000_003, 20_000_023, 20_000_033, 20_000_047, 20_000_059, 20_000_063, 20_000_069,
                20_000_077, 20_000_081, 20_000_093, 20_000_107, 20_000_147, 20_000_153, 20_000_159,
                20_000_161, 20_000_171,
            ]
        );
        assert_eq!(
            i64_values(&range(&hfq, COMPACT_I64_NAMES[2])),
            vec![
                0,
                20_000_003,
                40_000_026,
                60_000_059,
                80_000_106,
                100_000_165,
                120_000_228,
                140_000_297,
                160_000_374,
                180_000_455,
                200_000_548,
                220_000_655,
                240_000_802,
                260_000_955,
                280_001_114,
                300_001_275,
            ]
        );
    }

    /// `(rchar, read_bytes)` from `/proc/self/io`: bytes the process asked for
    /// and bytes the block layer actually delivered for it.
    fn read_proc_self_io() -> (u64, u64) {
        let text = std::fs::read_to_string("/proc/self/io").unwrap_or_default();
        let field = |name: &str| {
            text.lines()
                .find_map(|line| line.strip_prefix(name))
                .and_then(|value| value.trim().parse::<u64>().ok())
                .unwrap_or(0)
        };
        (field("rchar: "), field("read_bytes: "))
    }

    /// Disk-only probe: does the container's `POSIX_FADV_SEQUENTIAL` hint cost
    /// the row-addressed PLE reader anything?
    ///
    ///   HIPFIRE_PROBE_MODEL=<artifact.hfq> cargo test -p hipfire-runtime --lib \
    ///     ple_window_readahead_probe -- --ignored --nocapture
    ///
    /// The container fd is opened with `POSIX_FADV_SEQUENTIAL` for the ordered
    /// model load, and the PLE reader's descriptor is a dup of it, so PLE rows
    /// are read on a sequentially-advised description. This reads the PLE's
    /// real 3,840 B windows (and a 128 KiB window, where read-ahead has
    /// something to spend) from two independently opened descriptions, one
    /// advised SEQUENTIAL and one advised RANDOM, dropping each window's pages
    /// with `POSIX_FADV_DONTNEED` first, and reports bytes the block layer
    /// delivered per read (`/proc/self/io`: `read_bytes`).
    ///
    /// Measured 2026-09-22, ext4, kernel 7.0.9-cachyos-lto, 192 windows per arm,
    /// arms alternating order over 3 repetitions: 7,851 B/read for BOTH arms at
    /// 3,840 B (the ~1.92 pages a crossing window needs) and 135,168 B/read for
    /// both arms at 128 KiB (exactly the window, no read-ahead). The advice is
    /// therefore inert for this access shape on this kernel/filesystem; the
    /// earlier 1.93x reading was an arm-ordering artifact and was not
    /// reproducible with alternation. Keep this probe: it is the evidence for
    /// not carrying a second descriptor flavour. Run it with no build or model
    /// write in flight — a saturated queue is a confounded number, not a
    /// measurement.
    #[test]
    #[ignore = "disk-only readahead probe; set HIPFIRE_PROBE_MODEL to an HFQ artifact"]
    fn ple_window_readahead_probe() {
        let Ok(model) = hipfire_config::developer_var("HIPFIRE_PROBE_MODEL") else {
            println!("ple-window-probe: skipped, HIPFIRE_PROBE_MODEL is unset");
            return;
        };
        let reads: usize = hipfire_config::developer_var("HIPFIRE_PROBE_READS")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(192);
        // Row width the reader aligns to: 320 B for today's BF16 shards, 170 B
        // for a Q8F16 shard. Offsets are multiples of this, exactly like the
        // reader's page offsets.
        let align: u64 = hipfire_config::developer_var("HIPFIRE_PROBE_ALIGN")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(320);
        // 170/340/680/1360/2040 are 1/2/4/8/12 Q8F16 rows; 3840 is today's
        // BF16 page (12 x 320); 128 KiB is the control where read-ahead would
        // have room to spend if the kernel did any.
        let windows: [u64; 7] = [170, 340, 680, 1_360, 2_040, 3_840, 128 * 1024];

        let hfq = HfqFile::open(Path::new(&model)).expect("open probe artifact");
        let shards: Vec<(u64, u64)> = hfq
            .tensor_infos()
            .iter()
            .filter(|info| info.name.contains(".ngram_embedding.shard_"))
            .map(|info| (info.data_offset as u64, info.data_size as u64))
            .take(8)
            .collect();
        assert!(
            !shards.is_empty(),
            "probe artifact has no external PLE shards to read"
        );
        assert!(
            shards[0].1 > 256 * 1024,
            "probe shards are too small for the 128 KiB arm"
        );
        #[cfg(unix)]
        let advised = |advice: libc::c_int| -> File {
            use std::os::unix::io::AsRawFd;
            let file = File::open(&model).expect("probe fd");
            unsafe {
                libc::posix_fadvise(file.as_raw_fd(), 0, 0, advice);
            }
            file
        };

        // Read one arm and return bytes fetched from the block layer per read.
        #[cfg(unix)]
        let run_arm = |advice: libc::c_int, window: u64, offsets: &[(usize, u64)]| -> f64 {
            use std::os::unix::fs::FileExt as _;
            use std::os::unix::io::AsRawFd;
            let files: Vec<File> = shards.iter().map(|_| advised(advice)).collect();
            let dropper = File::open(&model).expect("drop fd");
            let mut buffer = vec![0u8; window as usize];
            let before = read_proc_self_io().1;
            for (shard, offset) in offsets {
                let drop_from = *offset & !4095;
                unsafe {
                    libc::posix_fadvise(
                        dropper.as_raw_fd(),
                        drop_from as libc::off_t,
                        (window + 8192) as libc::off_t,
                        libc::POSIX_FADV_DONTNEED,
                    );
                }
                files[*shard]
                    .read_exact_at(&mut buffer, *offset)
                    .expect("probe read");
            }
            read_proc_self_io().1.saturating_sub(before) as f64 / offsets.len() as f64
        };

        #[cfg(unix)]
        {
            let mut report: Vec<(u64, &'static str, f64)> = Vec::new();
            for window in windows {
                let mut seed = 0x9e37_79b9_7f4a_7c15u64;
                let mut next = move || {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    seed
                };
                let mut offsets = Vec::with_capacity(reads);
                for _ in 0..reads {
                    let shard = (next() as usize) % shards.len();
                    let (offset, length) = shards[shard];
                    let span = length.saturating_sub(window).max(1);
                    // Row-aligned, exactly like the reader's page offsets.
                    let row = (next() % (span / align).max(1)) * align;
                    offsets.push((shard, offset + row));
                }
                // Alternate arm order per repetition: whichever arm runs second
                // absorbs any asynchronous read-ahead still in flight.
                for repetition in 0..3 {
                    let order = if repetition % 2 == 0 {
                        [
                            ("sequential", libc::POSIX_FADV_SEQUENTIAL),
                            ("random", libc::POSIX_FADV_RANDOM),
                        ]
                    } else {
                        [
                            ("random", libc::POSIX_FADV_RANDOM),
                            ("sequential", libc::POSIX_FADV_SEQUENTIAL),
                        ]
                    };
                    for (label, advice) in order {
                        let bytes_per_read = run_arm(advice, window, &offsets);
                        println!(
                            "ple-window-probe window={window}B {label}: rep={repetition} reads={} \
                             bytes/read={bytes_per_read:.0}",
                            offsets.len()
                        );
                        report.push((window, label, bytes_per_read));
                    }
                }
            }

            let median = |window: u64, label: &str| -> f64 {
                let mut values: Vec<f64> = report
                    .iter()
                    .filter(|(w, l, _)| *w == window && *l == label)
                    .map(|(_, _, bytes)| *bytes)
                    .collect();
                values.sort_by(f64::total_cmp);
                values[values.len() / 2]
            };
            println!(
                "ple-window-probe page-cost curve (row_aligned={align}B, {reads} reads/arm, \
                 3 reps, median bytes fetched per read):"
            );
            for window in windows {
                let sequential = median(window, "sequential");
                let random = median(window, "random");
                println!(
                    "ple-window-probe window={window}B sequential={sequential:.0} \
                     random={random:.0} ratio={:.2}x",
                    if random > 0.0 {
                        sequential / random
                    } else {
                        0.0
                    }
                );
            }
        }
    }

    #[test]
    fn compact_qwen4_ple_range_rejects_identity_change_and_truncation() {
        let dir = tempfile::tempdir().expect("fixture directory");
        let path = dir.path().join("qwen4-ple.hfq");
        write_compact_qwen4_ple_hfq(&path).expect("write compact Qwen4 fixture");
        let hfq = HfqFile::open(&path).expect("open compact fixture");
        let descriptor = range(&hfq, COMPACT_PLE_NAMES[0]);

        let replacement = dir.path().join("replacement.hfq");
        write_compact_qwen4_ple_hfq(&replacement).expect("write replacement fixture");
        std::fs::rename(&replacement, &path).expect("replace fixture path");
        let mut bytes = vec![0u8; COMPACT_PLE_ROW_BYTES];
        assert!(matches!(
            descriptor.read_exact_at(descriptor.offset, &mut bytes),
            Err(SourceError::IdentityChanged { .. })
        ));

        let truncated = dir.path().join("truncated.hfq");
        write_compact_qwen4_ple_hfq(&truncated).expect("write truncation fixture");
        let len = std::fs::metadata(&truncated)
            .expect("truncation fixture metadata")
            .len();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&truncated)
            .expect("open truncation fixture")
            .set_len(len - 1)
            .expect("truncate payload");
        let error = match HfqFile::open(&truncated) {
            Ok(_) => panic!("truncated payload must refuse"),
            Err(error) => error,
        };
        assert_eq!(error.kind(), std::io::ErrorKind::UnexpectedEof);
    }
}

#[cfg(all(test, unix))]
mod range_upload_release_tests {
    use super::*;
    use std::os::unix::io::AsRawFd;

    /// Page-cache residency of every page of `path[offset..offset + len]`.
    fn resident_pages(path: &Path, offset: u64, len: u64) -> Vec<bool> {
        let file = File::open(path).unwrap();
        let page = 4096u64;
        let start = offset / page * page;
        let map_len = (offset + len - start) as usize;
        // SAFETY: a read-only shared mapping only handed to mincore, unmapped
        // below; `vec` holds one byte per page.
        unsafe {
            let addr = libc::mmap(
                std::ptr::null_mut(),
                map_len,
                libc::PROT_READ,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                start as libc::off_t,
            );
            assert_ne!(addr, libc::MAP_FAILED);
            let mut vec = vec![0u8; map_len.div_ceil(page as usize)];
            assert_eq!(libc::mincore(addr, map_len, vec.as_mut_ptr()), 0);
            libc::munmap(addr, map_len);
            vec.into_iter().map(|state| state & 1 == 1).collect()
        }
    }

    /// A tensor carrying a removed quant type (qt 28/29) is refused at open with
    /// the removal message, never a panic or a generic unknown-qt error.
    #[test]
    fn removed_quant_types_are_refused_with_the_removal_message() {
        for qt in [28u8, 29u8] {
            assert_eq!(
                removed_quant_type_error(u32::from(qt)),
                Some(REMOVED_QUANT_TYPE_MSG)
            );
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("removed.hfq");
            let tensors = vec![HfqMemTensor {
                name: "w".to_string(),
                quant_type: qt,
                shape: vec![1, 128],
                group_size: 128,
                data: vec![0u8; 72],
            }];
            write_hfqm_package_mem(&path, 16, "{}", &tensors).unwrap();
            let err = match HfqFile::open(&path) {
                Ok(_) => panic!("qt {qt} must be refused at open"),
                Err(e) => e.to_string(),
            };
            assert!(
                err.contains("ParoQuant was removed in 0.5.0"),
                "qt {qt}: {err}"
            );
            assert!(err.contains("'w'"), "qt {qt}: {err}");
        }
        for qt in [13u32, 27, 30] {
            assert_eq!(removed_quant_type_error(qt), None);
        }
    }

    /// An evicting file's range drops the uploaded pages; a keeping one does
    /// not; neither changes the bytes.  (Skipped where the file system keeps
    /// every page, e.g. tmpfs.)
    #[test]
    fn range_upload_release_follows_the_eviction_policy() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("weights.hfq");
        let data: Vec<u8> = (0..(1u32 << 20)).map(|i| (i % 251) as u8).collect();
        let tensors = vec![HfqMemTensor {
            name: "w".to_string(),
            quant_type: 16,
            shape: vec![512, 1024],
            group_size: 0,
            data: data.clone(),
        }];
        write_hfqm_package_mem(&path, 16, "{}", &tensors).unwrap();
        File::open(&path).unwrap().sync_all().unwrap();
        for evict in [true, false] {
            let mut hfq = HfqFile::open(&path).unwrap();
            hfq.set_evict_page_cache(evict);
            // As the unified-memory carriers do before the sweep: mapped
            // pages are not dropped.
            hfq.drop_mmap();
            let range = hfq.tensor_range("w").unwrap().unwrap();
            let mut bytes = vec![0u8; range.length as usize];
            range.read_exact(&mut bytes).unwrap();
            assert_eq!(bytes, data);
            // Interior pages only: fadvise keeps partial edge pages.
            let (inner, inner_len) = (range.offset.div_ceil(4096) * 4096, 128 * 4096);
            if !resident_pages(&path, inner, inner_len).iter().all(|&r| r) {
                eprintln!("the file system did not cache the read; nothing to check");
                return;
            }
            range.release_uploaded(range.offset, range.length);
            let resident = resident_pages(&path, inner, inner_len);
            if evict {
                if resident.iter().all(|&r| r) {
                    eprintln!("the file system keeps every page; nothing to check");
                    return;
                }
                assert!(resident.iter().all(|&r| !r), "evicting range keeps pages");
            } else {
                assert!(resident.iter().all(|&r| r), "keeping range dropped pages");
            }
            range.read_exact(&mut bytes).unwrap();
            assert_eq!(bytes, data);
        }
    }

    /// Every range of one container reads through the container's own
    /// descriptor: holding many ranges (as an EP rank does for its lifetime)
    /// opens no further descriptors on the file, and the ranges stay readable
    /// after the container is dropped.
    #[cfg(target_os = "linux")]
    #[test]
    fn ranges_share_the_container_descriptor() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("weights.hfq");
        let data: Vec<u8> = (0..4096u32).map(|i| (i % 251) as u8).collect();
        let tensors = vec![HfqMemTensor {
            name: "w".to_string(),
            quant_type: 16,
            shape: vec![32, 64],
            group_size: 0,
            data: data.clone(),
        }];
        write_hfqm_package_mem(&path, 16, "{}", &tensors).unwrap();
        let target = std::fs::canonicalize(&path).unwrap();
        let open_on_path = || {
            std::fs::read_dir("/proc/self/fd")
                .unwrap()
                .filter_map(|entry| std::fs::read_link(entry.ok()?.path()).ok())
                .filter(|link| *link == target)
                .count()
        };
        let hfq = HfqFile::open(&path).unwrap();
        let base = open_on_path();
        let mut ranges = Vec::new();
        for _ in 0..256 {
            ranges.push(hfq.tensor_range("w").unwrap().unwrap());
            ranges.push(hfq.span_range(0, 64, "u8", vec![64]).unwrap());
        }
        assert_eq!(open_on_path(), base);
        drop(hfq);
        let mut bytes = vec![0u8; data.len()];
        ranges[0].read_exact(&mut bytes).unwrap();
        assert_eq!(bytes, data);
    }
}
#[cfg(test)]
mod metadata_overlay_tests {
    use super::hfq_test_fixture::write_min_hfq;
    use super::*;
    use std::io::{Seek, SeekFrom, Write};

    #[test]
    fn overlay_round_trip_preserves_legacy_offsets_and_payload() {
        let dir = tempfile::tempdir().expect("fixture directory");
        let path = dir.path().join("model.hfq");
        let payload = b"payload!";
        write_min_hfq(&path, 16, &[("weight", 3, &[2, 4], payload)]);
        let legacy = HfqFile::open(&path).expect("open legacy fixture");
        assert_eq!(legacy.format_version, HFQ_BASE_FORMAT_VERSION);
        assert_eq!(legacy.metadata_json, "{}");
        assert_eq!(
            legacy.tensor_data("weight").expect("legacy payload").1,
            payload
        );
        let before = std::fs::read(&path).expect("read original fixture");
        let metadata_offset = u64::from_le_bytes(before[16..24].try_into().unwrap());
        let data_offset = u64::from_le_bytes(before[24..32].try_into().unwrap());
        let original_payload = before[data_offset as usize..].to_vec();

        let metadata = r#"{"tokenizer":"hf-tokenizer","marker":1}"#;
        append_hfq_metadata_overlay(&path, metadata).expect("append overlay");

        let after = std::fs::read(&path).expect("read overlaid fixture");
        assert_eq!(
            &after[16..24],
            &metadata_offset.to_le_bytes(),
            "legacy metadata offset moved"
        );
        assert_eq!(
            &after[24..32],
            &data_offset.to_le_bytes(),
            "legacy data offset moved"
        );
        assert_eq!(
            &after[data_offset as usize..data_offset as usize + original_payload.len()],
            original_payload
        );
        assert_eq!(
            after.len(),
            before.len() + metadata.len() + HFQ_METADATA_OVERLAY_FOOTER_LEN
        );
        let raw_version = u32::from_le_bytes(after[4..8].try_into().unwrap());
        assert_eq!(
            raw_version & !HFQ_METADATA_OVERLAY_FLAG,
            HFQ_BASE_FORMAT_VERSION
        );
        assert_ne!(raw_version & HFQ_METADATA_OVERLAY_FLAG, 0);

        let file = HfqFile::open(&path).expect("open overlaid fixture");
        assert_eq!(file.metadata_json, metadata);
        assert_eq!(file.tensors()[0].data_offset, data_offset as usize);
        let (_, bytes) = file.tensor_data("weight").expect("weight payload");
        assert_eq!(bytes, original_payload.as_slice());
        assert_eq!(file.format_version, HFQ_BASE_FORMAT_VERSION);
        drop(file);
        let error = append_hfq_metadata_overlay(&path, metadata).expect_err("duplicate overlay");
        assert_eq!(error.kind(), std::io::ErrorKind::AlreadyExists);
    }

    #[test]
    fn overlay_rejects_torn_checksum_and_bounds() {
        let dir = tempfile::tempdir().expect("fixture directory");

        let torn = dir.path().join("torn.hfq");
        write_min_hfq(&torn, 16, &[("weight", 3, &[2, 4], b"payload!")]);
        append_hfq_metadata_overlay(&torn, r#"{"tokenizer":"x"}"#).expect("append overlay");
        let torn_len = std::fs::metadata(&torn).expect("torn metadata").len();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&torn)
            .expect("open torn fixture")
            .set_len(torn_len - 1)
            .expect("truncate footer");
        assert!(
            HfqFile::open(&torn).is_err(),
            "torn footer must fail closed"
        );

        let corrupt = dir.path().join("corrupt.hfq");
        write_min_hfq(&corrupt, 16, &[("weight", 3, &[2, 4], b"payload!")]);
        append_hfq_metadata_overlay(&corrupt, r#"{"tokenizer":"x"}"#).expect("append overlay");
        let corrupt_len = std::fs::metadata(&corrupt).expect("corrupt metadata").len();
        let mut file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&corrupt)
            .expect("open corrupt fixture");
        file.seek(SeekFrom::Start(
            corrupt_len - HFQ_METADATA_OVERLAY_FOOTER_LEN as u64 + 12,
        ))
        .expect("seek checksum");
        file.write_all(&[0xFF]).expect("corrupt checksum");
        file.sync_all().expect("sync corruption");
        assert!(
            HfqFile::open(&corrupt).is_err(),
            "checksum corruption must fail closed"
        );

        let bounds = dir.path().join("bounds.hfq");
        write_min_hfq(&bounds, 16, &[("weight", 3, &[2, 4], b"payload!")]);
        let mut file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&bounds)
            .expect("open bounds fixture");
        file.seek(SeekFrom::End(0)).expect("seek bounds footer");
        file.write_all(&u64::MAX.to_le_bytes())
            .expect("write huge overlay length");
        file.write_all(&HFQ_METADATA_OVERLAY_SCHEMA.to_le_bytes())
            .expect("write overlay schema");
        file.write_all(&[0u8; 32]).expect("write overlay checksum");
        file.write_all(HFQ_METADATA_OVERLAY_MAGIC)
            .expect("write overlay magic");
        file.seek(SeekFrom::Start(4)).expect("seek version");
        file.write_all(&(HFQ_BASE_FORMAT_VERSION | HFQ_METADATA_OVERLAY_FLAG).to_le_bytes())
            .expect("commit malformed pointer");
        file.sync_all().expect("sync malformed pointer");
        assert!(
            HfqFile::open(&bounds).is_err(),
            "out-of-bounds overlay length must fail closed"
        );
    }

    #[test]
    fn overlay_writer_rejects_non_object_without_mutating_file() {
        let dir = tempfile::tempdir().expect("fixture directory");
        let path = dir.path().join("model.hfq");
        write_min_hfq(&path, 16, &[("weight", 3, &[2, 4], b"payload!")]);
        let before = std::fs::read(&path).expect("read fixture");
        assert!(append_hfq_metadata_overlay(&path, "[]").is_err());
        assert_eq!(
            std::fs::read(&path).expect("read unchanged fixture"),
            before
        );
    }
}

// ─── Header-only arch-id probe ─────────────────────────────────────────────

/// `HfqFile::probe_arch_id` backs serve's `/v1/models` discovery filter, which
/// classifies files the registry does not vouch for by their container arch id.
#[cfg(test)]
mod probe_tests {
    use super::hfq_test_fixture::write_min_hfq;
    use super::*;

    #[test]
    fn probe_reads_the_arch_id_of_a_container() {
        let dir = tempfile::tempdir().unwrap();
        let trunk = dir.path().join("trunk.hfq");
        write_min_hfq(&trunk, 5, &[("A", 3, &[2, 4], &[1u8; 8])]);
        assert_eq!(HfqFile::probe_arch_id(&trunk).unwrap(), 5);

        // The sidecar class the discovery filter exists for: a DFlash draft.
        let draft = dir.path().join("draft.hfq");
        write_min_hfq(&draft, 20, &[("A", 3, &[2, 4], &[1u8; 8])]);
        assert_eq!(HfqFile::probe_arch_id(&draft).unwrap(), 20);
    }

    #[test]
    fn probe_fails_closed_on_a_non_container() {
        let dir = tempfile::tempdir().unwrap();
        let not_hfq = dir.path().join("README.md");
        std::fs::write(&not_hfq, b"# not a model\n").unwrap();
        assert!(HfqFile::probe_arch_id(&not_hfq).is_err());
        // Shorter than the 32-byte header: `Err`, not a panic.
        let truncated = dir.path().join("truncated.hfq");
        std::fs::write(&truncated, b"HFQM\x01\x00\x00\x00").unwrap();
        assert!(HfqFile::probe_arch_id(&truncated).is_err());
        assert!(HfqFile::probe_arch_id(&dir.path().join("absent.hfq")).is_err());
    }
}

// ─── Overlay resolution tests (SP3) ─────────────────────────────────────────

#[cfg(test)]
mod overlay_tests {
    use super::hfq_test_fixture::write_min_hfq;
    use super::*;
    use crate::model_source::ModelSource; // for `tensor_names`
    #[test]
    fn duplicate_tensor_names_are_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("duplicate.hfq");
        write_min_hfq(
            &path,
            9,
            &[
                ("A", 3, &[1, 4], &vec![1u8; 4]),
                ("A", 3, &[1, 4], &vec![2u8; 4]),
            ],
        );
        let err = match HfqFile::open(&path) {
            Ok(_) => panic!("duplicate tensor names must be rejected"),
            Err(err) => err,
        };
        assert!(
            err.to_string().contains("duplicate source tensor"),
            "got: {err}"
        );
    }

    #[test]
    fn truncated_container_errors_instead_of_panicking() {
        // #578: open_at_offset advertises `io::Result` but used to panic on an
        // out-of-bounds slice for a truncated/corrupt container. Every prefix of
        // a valid container that lands in the header/metadata/index region (i.e.
        // below the 4096-aligned data region, which open does not read) must now
        // return Err rather than panic.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.hfq");
        write_min_hfq(&path, 9, &[("A", 3, &[2, 4], &vec![1u8; 8])]);

        // Sanity: the full, valid container opens.
        assert!(HfqFile::open_at_offset(&path, 0).is_ok());

        let full = std::fs::read(&path).unwrap();
        for len in [0usize, 4, 16, 31, 32, 34, 40, 100, 2048, 4095] {
            let p = dir.path().join(format!("trunc_{len}.hfq"));
            std::fs::write(&p, &full[..len]).unwrap();
            assert!(
                HfqFile::open_at_offset(&p, 0).is_err(),
                "truncating to {len} bytes should error, not panic"
            );
        }

        // A header-valid container whose tensor-index name length runs past the
        // end of the file must also error (exercises the index-loop bounds check
        // rather than the header/offset guards).
        let mut crafted = Vec::new();
        crafted.extend_from_slice(b"HFQM");
        crafted.extend_from_slice(&1u32.to_le_bytes()); // version
        crafted.extend_from_slice(&9u32.to_le_bytes()); // arch_id
        crafted.extend_from_slice(&1u32.to_le_bytes()); // n_tensors
        crafted.extend_from_slice(&32u64.to_le_bytes()); // metadata_offset
        crafted.extend_from_slice(&40u64.to_le_bytes()); // data_offset (== file len)
        crafted.extend_from_slice(b"{}"); // metadata JSON (offsets 32..34)
        crafted.extend_from_slice(&1u32.to_le_bytes()); // index tensor count (34..38)
        crafted.extend_from_slice(&9999u16.to_le_bytes()); // name_len past EOF (38..40)
        assert_eq!(crafted.len(), 40);
        let cpath = dir.path().join("bad_namelen.hfq");
        std::fs::write(&cpath, &crafted).unwrap();
        assert!(HfqFile::open_at_offset(&cpath, 0).is_err());
    }

    #[test]
    fn overlay_tensor_shadows_base() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("base.hfq");
        let ov = dir.path().join("overlay.hfq");
        // base has tensorA (qt=3) + tensorB (qt=3); overlay re-quantizes A to qt=8.
        write_min_hfq(
            &base,
            9,
            &[
                ("A", 3, &[2, 4], &vec![1u8; 2 * 4]),
                ("B", 3, &[2, 4], &vec![2u8; 2 * 4]),
            ],
        );
        write_min_hfq(&ov, 9, &[("A", 8, &[2, 4], &vec![9u8; 2 * 4])]);
        let mut f = HfqFile::open(&base).unwrap();
        f.attach_overlay(HfqFile::open(&ov).unwrap()).unwrap();
        // A resolves to overlay (qt 8, bytes 9); B falls through to base (qt 3, bytes 2).
        let (ia, da) = f.tensor_data_vec("A").unwrap();
        assert_eq!(ia.quant_type, 8);
        assert!(da.iter().all(|&b| b == 9));
        let (ib, db) = f.tensor_data_vec("B").unwrap();
        assert_eq!(ib.quant_type, 3);
        assert!(db.iter().all(|&b| b == 2));
        assert_eq!(f.find_tensor_info("A").unwrap().quant_type, 8);
        // tensor_names is the union (base ∪ overlay), no dup.
        let mut names = f.tensor_names();
        names.sort();
        assert_eq!(names, vec!["A", "B"]);
    }

    #[test]
    fn overlay_arch_mismatch_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("b.hfq");
        let ov = dir.path().join("o.hfq");
        write_min_hfq(&base, 9, &[("A", 3, &[1, 4], &vec![0u8; 4])]);
        write_min_hfq(&ov, 6, &[("A", 3, &[1, 4], &vec![0u8; 4])]);
        let mut f = HfqFile::open(&base).unwrap();
        let err = f.attach_overlay(HfqFile::open(&ov).unwrap()).unwrap_err();
        assert!(err.contains("arch_id 6 != base arch_id 9"), "got: {err}");
    }

    #[test]
    fn open_auto_attaches_overlay_from_process_policy() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("base.hfq");
        write_min_hfq(&base, 9, &[("A", 3, &[1, 4], &vec![1u8; 4])]);
        // overlay.hfq lives in the plan dir.
        let plan = tempfile::tempdir().unwrap();
        write_min_hfq(
            &plan.path().join("overlay.hfq"),
            9,
            &[("A", 8, &[1, 4], &vec![7u8; 4])],
        );
        let f = HfqFile::open_with_reap_plan(&base, Some(plan.path())).unwrap();
        assert!(f.has_overlay());
        assert_eq!(f.find_tensor_info("A").unwrap().quant_type, 8); // overlay won
    }

    #[test]
    fn overlay_with_foreign_tensor_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("b.hfq");
        let ov = dir.path().join("o.hfq");
        write_min_hfq(&base, 9, &[("A", 3, &[1, 4], &vec![0u8; 4])]);
        // same arch_id 9, but overlay has a tensor "Z" the base lacks
        write_min_hfq(
            &ov,
            9,
            &[
                ("A", 8, &[1, 4], &vec![1u8; 4]),
                ("Z", 8, &[1, 4], &vec![1u8; 4]),
            ],
        );
        let mut f = HfqFile::open(&base).unwrap();
        let err = f.attach_overlay(HfqFile::open(&ov).unwrap()).unwrap_err();
        assert!(err.contains("'Z' not present in base"), "got: {err}");
    }

    fn write_head_pair(
        dir: &std::path::Path,
        byte: u8,
    ) -> (std::path::PathBuf, std::path::PathBuf) {
        let base = dir.join("base.hfq");
        let head = dir.join("head.hfq");
        write_min_hfq(
            &base,
            15,
            &[
                ("model.embed_tokens.weight", 1, &[4, 4], &vec![0u8; 32]),
                ("lm_head.weight", 3, &[2, 4], &vec![1u8; 32]),
            ],
        );
        write_min_hfq(
            &head,
            15,
            &[("lm_head.weight", 13, &[2, 4], &vec![byte; 32])],
        );
        (base, head)
    }

    #[test]
    fn truncated_payload_open_refuses() {
        let dir = tempfile::tempdir().unwrap();
        let (_, head) = write_head_pair(dir.path(), 7);
        let len = std::fs::metadata(&head).unwrap().len();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&head)
            .unwrap()
            .set_len(len - 10)
            .unwrap();
        let err = match HfqFile::open_at_offset(&head, 0) {
            Ok(_) => panic!("truncated open must refuse"),
            Err(e) => e,
        };
        assert!(err.to_string().contains("truncated"), "got: {err}");
    }

    #[test]
    fn short_read_vec_returns_none_not_zero_fill() {
        let dir = tempfile::tempdir().unwrap();
        let (_, head) = write_head_pair(dir.path(), 7);
        let f = HfqFile::open(&head).unwrap();
        assert!(f.tensor_data_vec("lm_head.weight").is_some());
        // Shrink the file after a successful open: the indexed range no
        // longer reads fully, so the call must refuse, not zero-fill.
        let len = std::fs::metadata(&head).unwrap().len();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&head)
            .unwrap()
            .set_len(len - 10)
            .unwrap();
        assert!(
            f.tensor_data_vec("lm_head.weight").is_none(),
            "short pread must refuse, not return zero-filled weights"
        );
    }

    #[test]
    fn short_read_pread_returns_none_not_zero_fill() {
        let dir = tempfile::tempdir().unwrap();
        let (_, head) = write_head_pair(dir.path(), 7);
        let f = HfqFile::open(&head).unwrap();
        assert!(f.tensor_data_pread("lm_head.weight").is_some());
        let len = std::fs::metadata(&head).unwrap().len();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&head)
            .unwrap()
            .set_len(len - 10)
            .unwrap();
        assert!(
            f.tensor_data_pread("lm_head.weight").is_none(),
            "short pread must refuse, not return zero-filled weights"
        );
    }

    #[test]
    fn opened_head_attaches_and_shadows() {
        let dir = tempfile::tempdir().unwrap();
        let (base, head) = write_head_pair(dir.path(), 7);
        let mut f = HfqFile::open(&base).unwrap();
        let ov = HfqFile::open(&head).unwrap();
        f.attach_opened_head(ov, &head)
            .expect("valid head attaches");
        let (_, data) = f.tensor_data("lm_head.weight").expect("head served");
        assert_eq!(data, &vec![7u8; 32], "overlay shadows the base head");
    }

    #[test]
    fn opened_head_full_model_refuses() {
        let dir = tempfile::tempdir().unwrap();
        let (base, _) = write_head_pair(dir.path(), 7);
        let mut f = HfqFile::open(&base).unwrap();
        let ov = HfqFile::open(&base).unwrap();
        let err = f.attach_opened_head(ov, &base).unwrap_err();
        assert!(err.contains("expected only"), "got: {err}");
    }

    #[test]
    fn opened_head_empty_refuses() {
        let dir = tempfile::tempdir().unwrap();
        let (base, _) = write_head_pair(dir.path(), 7);
        let empty = dir.path().join("empty.hfq");
        write_min_hfq(&empty, 15, &[]);
        let mut f = HfqFile::open(&base).unwrap();
        let ov = HfqFile::open(&empty).unwrap();
        let err = f.attach_opened_head(ov, &empty).unwrap_err();
        assert!(err.contains("no tensors"), "got: {err}");
    }
}

#[cfg(test)]
mod positional_read_tests {
    use super::*;
    use std::io::{Error, ErrorKind};

    /// A `read_at` over an in-memory file that serves at most `max_chunk`
    /// bytes per call and records every `(offset, requested_len)`.
    fn memory_reader<'a>(
        data: &'a [u8],
        max_chunk: usize,
        calls: &'a mut Vec<(u64, usize)>,
    ) -> impl FnMut(&mut [u8], u64) -> std::io::Result<usize> + 'a {
        move |buf, at| {
            calls.push((at, buf.len()));
            let at = at as usize;
            if at >= data.len() {
                return Ok(0);
            }
            let n = buf.len().min(max_chunk).min(data.len() - at);
            buf[..n].copy_from_slice(&data[at..at + n]);
            Ok(n)
        }
    }

    #[test]
    fn loops_over_short_reads_at_advancing_offsets() {
        let data: Vec<u8> = (0u8..64).collect();
        let mut calls = Vec::new();
        let mut out = [0u8; 10];
        let (n, err) = read_positional_exact(memory_reader(&data, 3, &mut calls), 20, &mut out);
        assert!(err.is_none());
        assert_eq!(n, 10);
        assert_eq!(&out[..], &data[20..30]);
        assert_eq!(calls, vec![(20, 10), (23, 7), (26, 4), (29, 1)]);
    }

    #[test]
    fn eof_reports_short_total_without_error_and_keeps_tail_untouched() {
        let data = [9u8; 12];
        let mut calls = Vec::new();
        let mut out = [0xEEu8; 16];
        let (n, err) = read_positional_exact(memory_reader(&data, 5, &mut calls), 4, &mut out);
        assert!(err.is_none(), "EOF is a short total, not an error");
        assert_eq!(n, 8);
        assert_eq!(&out[..8], &[9u8; 8]);
        assert_eq!(
            &out[8..],
            &[0xEEu8; 8],
            "bytes past EOF must not be written"
        );
    }

    #[test]
    fn retries_interrupted_and_returns_other_errors_with_partial_count() {
        let data = [1u8, 2, 3, 4, 5, 6];
        let mut step = 0;
        let mut out = [0u8; 6];
        let (n, err) = read_positional_exact(
            |buf: &mut [u8], at: u64| {
                step += 1;
                match step {
                    1 => Err(Error::from(ErrorKind::Interrupted)),
                    2 => {
                        buf[..2].copy_from_slice(&data[at as usize..at as usize + 2]);
                        Ok(2)
                    }
                    3 => Err(Error::from(ErrorKind::Interrupted)),
                    4 => Err(Error::new(ErrorKind::PermissionDenied, "denied")),
                    _ => unreachable!("loop must stop at the first non-interrupt error"),
                }
            },
            0,
            &mut out,
        );
        assert_eq!(n, 2);
        assert_eq!(
            err.expect("error surfaced").kind(),
            ErrorKind::PermissionDenied
        );
    }

    #[test]
    fn offset_overflow_is_an_error_not_a_wrap() {
        let mut out = [0u8; 4];
        let (n, err) = read_positional_exact(
            |buf: &mut [u8], _at: u64| Ok(buf.len().min(2)),
            u64::MAX - 1,
            &mut out,
        );
        assert_eq!(n, 2);
        assert_eq!(err.expect("overflow error").kind(), ErrorKind::InvalidInput);
    }

    /// The Windows `seek_read` / unix `pread` OS call: positioned, so reads at
    /// two offsets in either order are correct whatever the file cursor is.
    #[cfg(any(unix, windows))]
    #[test]
    fn file_read_at_is_positioned() {
        use std::io::Write;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("f.bin");
        let bytes: Vec<u8> = (0u8..=255).collect();
        File::create(&path).unwrap().write_all(&bytes).unwrap();
        let file = File::open(&path).unwrap();
        let mut a = [0u8; 8];
        let mut b = [0u8; 8];
        let mut got = 0;
        while got < 8 {
            got += file_read_at(&file, &mut b[got..], 200 + got as u64).unwrap();
        }
        got = 0;
        while got < 8 {
            got += file_read_at(&file, &mut a[got..], 10 + got as u64).unwrap();
        }
        assert_eq!(&b[..], &bytes[200..208]);
        assert_eq!(&a[..], &bytes[10..18]);
        let mut past = [0u8; 4];
        assert_eq!(
            file_read_at(&file, &mut past, 256).unwrap(),
            0,
            "EOF reads 0"
        );
    }

    /// Regression for #869: UMA loads `drop_mmap()` and then read every tensor
    /// through `tensor_data_pread`. The Windows build delegated to the mmap
    /// accessor and so reported every tensor missing ("tensor 'embed.weight'
    /// missing in HFQ"). Runs on unix and Windows (positioned read on both).
    #[cfg(any(unix, windows))]
    #[test]
    fn pread_and_vec_serve_tensors_after_mmap_is_dropped() {
        use super::hfq_test_fixture::write_min_hfq;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("uma.hfq");
        let first: Vec<u8> = (0u8..32).collect();
        let second: Vec<u8> = (100u8..148).collect();
        write_min_hfq(
            &path,
            15,
            &[
                ("embed.weight", 13, &[2, 4], &first),
                ("norm.weight", 13, &[3, 4], &second),
            ],
        );
        let mut f = HfqFile::open(&path).unwrap();
        assert!(
            f.tensor_data("embed.weight").is_some(),
            "mmap serves before the drop"
        );
        f.drop_mmap();
        assert!(
            f.tensor_data("embed.weight").is_none(),
            "precondition: mmap dropped"
        );
        {
            let (info, data) = f
                .tensor_data_pread("embed.weight")
                .expect("pread after drop");
            assert_eq!(info.data_size, first.len());
            assert_eq!(&data[..], &first[..]);
        }
        {
            let (_, data) = f.tensor_data_pread("norm.weight").expect("second tensor");
            assert_eq!(&data[..], &second[..], "offset of the second tensor");
        }
        let (_, v) = f
            .tensor_data_vec("norm.weight")
            .expect("vec after drop_mmap");
        assert_eq!(v, second);
        assert!(f.tensor_data_pread("absent.weight").is_none());
    }
}

#[cfg(test)]
mod ple_rows_binding_tests {
    use super::hfq_test_fixture::write_min_hfq;
    use super::*;

    #[test]
    fn index_hash_covers_exactly_the_bytes_before_the_data_section() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m.hfq");
        write_min_hfq(
            &path,
            16,
            &[("a", 2, &[4], &[1u8; 16]), ("b", 2, &[2], &[2u8; 8])],
        );
        let raw = std::fs::read(&path).unwrap();
        let mut f = HfqFile::open(&path).unwrap();
        assert_eq!(f.file_len(), raw.len() as u64);
        let data_offset = f.data_offset();
        assert_eq!(data_offset % 4096, 0);
        assert_eq!(f.tensors()[0].data_offset as u64, data_offset);
        let expected = <[u8; 32]>::from(Sha256::digest(&raw[..data_offset as usize]));
        assert_eq!(f.index_sha256().unwrap(), expected);
        // pread-only: the mmap is gone but the hash is unchanged
        f.drop_mmap();
        assert_eq!(f.index_sha256().unwrap(), expected);
        // tensor payload bytes are not part of the binding
        let mut changed = raw.clone();
        *changed.last_mut().unwrap() ^= 0xFF;
        let other = dir.path().join("n.hfq");
        std::fs::write(&other, changed).unwrap();
        assert_eq!(
            HfqFile::open(&other).unwrap().index_sha256().unwrap(),
            expected
        );
        // an index byte is
        let mut changed = raw;
        changed[data_offset as usize - 1] ^= 1;
        std::fs::write(&other, changed).unwrap();
        assert_ne!(
            HfqFile::open(&other).unwrap().index_sha256().unwrap(),
            expected
        );
    }

    #[test]
    fn index_hash_refuses_a_replaced_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m.hfq");
        write_min_hfq(&path, 16, &[("a", 2, &[4], &[1u8; 16])]);
        let f = HfqFile::open(&path).unwrap();
        f.index_sha256().unwrap();
        let replacement = dir.path().join("r.hfq");
        write_min_hfq(&replacement, 16, &[("a", 2, &[4], &[1u8; 16])]);
        std::fs::rename(&replacement, &path).unwrap();
        assert!(f.index_sha256().is_err());
    }

    #[test]
    fn no_sidecar_by_default_and_marker_is_read_from_metadata() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m.hfq");
        write_min_hfq(&path, 16, &[("a", 2, &[4], &[1u8; 16])]);
        let f = HfqFile::open(&path).unwrap();
        assert!(f.ple_rows().is_none());
        assert!(f.ple_rows_marker().is_none());

        let marked = dir.path().join("marked.hfq");
        write_hfqm_package_mem(
            &marked,
            16,
            r#"{"hipfire_ple_rows":{"version":1,"location":"sidecar"},"other":1}"#,
            &[HfqMemTensor {
                name: "a".to_string(),
                quant_type: 2,
                shape: vec![4],
                group_size: 0,
                data: vec![1u8; 16],
            }],
        )
        .unwrap();
        let marker = HfqFile::open(&marked).unwrap().ple_rows_marker().unwrap();
        assert_eq!(marker["location"], "sidecar");
    }
}

#[cfg(test)]
mod mq_i4_header_tests {
    use super::*;
    use crate::mq_i4::{decode_tensor, encode_tensor, tensor_bytes, MqI4Profile, GROUP};

    /// Tiny legal shape per profile: R256 profiles `[2,256]`, R128 `[2,128]`.
    fn shape_for(profile: MqI4Profile) -> (usize, usize) {
        (2, profile.rotation.width())
    }

    fn fixture(profile: MqI4Profile) -> (Vec<u8>, Vec<u16>, Vec<u8>) {
        let (m, k) = shape_for(profile);
        let levels = usize::from(profile.codec.levels()) + 1;
        let codes: Vec<u8> = (0..m * k).map(|i| ((i * 5 + 1) % levels) as u8).collect();
        let scales: Vec<u16> = (0..m * (k / GROUP)).map(|g| 0x3C00 + g as u16).collect();
        let bytes = encode_tensor(profile, m, k, &codes, &scales).unwrap();
        (codes, scales, bytes)
    }

    #[test]
    fn qt131_to_134_round_trip_through_hfqm_header() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mqi4.hfq");

        let mut tensors = Vec::new();
        let mut expected = Vec::new();
        for profile in MqI4Profile::ALL {
            let (codes, scales, bytes) = fixture(profile);
            let (m, k) = shape_for(profile);
            assert_eq!(bytes.len(), tensor_bytes(profile, m, k).unwrap());
            let name = format!("model.layers.0.mlp.experts.0.{}", profile.name());
            tensors.push(HfqMemTensor {
                name: name.clone(),
                quant_type: profile.quant_type(),
                shape: vec![m as u32, k as u32],
                group_size: GROUP as u32,
                data: bytes,
            });
            expected.push((name, profile, m, k, codes, scales));
        }
        write_hfqm_package_mem(&path, 16, r#"{"x":1}"#, &tensors).unwrap();

        let f = HfqFile::open(&path).unwrap();
        assert_eq!(f.tensors().len(), 4);
        for (i, (name, profile, m, k, codes, scales)) in expected.iter().enumerate() {
            let info = &f.tensors()[i];
            assert_eq!(&info.name, name);
            assert_eq!(info.quant_type, profile.quant_type());
            assert_eq!(info.shape, vec![*m as u32, *k as u32]);
            assert_eq!(info.group_size, 128);
            assert_eq!(info.data_size, tensor_bytes(*profile, *m, *k).unwrap());
            assert_eq!(quant_type_to_dtype(info.quant_type), profile.name());

            let (_, payload) = f.tensor_data(name).expect("tensor payload");
            assert_eq!(payload, &tensors[i].data[..]);
            let decoded = decode_tensor(*profile, *m, *k, payload).unwrap();
            assert_eq!(&decoded.codes, codes);
            assert_eq!(&decoded.scale_bits, scales);
        }
    }

    #[test]
    fn quant_type_to_dtype_names_131_to_134() {
        assert_eq!(quant_type_to_dtype(131), "MQ3I4G128R256");
        assert_eq!(quant_type_to_dtype(132), "MQ3I4G128R128");
        assert_eq!(quant_type_to_dtype(133), "MQ2I4G128R256");
        assert_eq!(quant_type_to_dtype(134), "MQ2I4G128R128");
        // Neighbours stay unknown (130 is the compact-Hessian record id).
        assert_eq!(quant_type_to_dtype(130), "?");
        assert_eq!(quant_type_to_dtype(135), "?");
    }
}

// ─── MQ3V2 symmetric marker + qt49 zero contract (MQ V2.5 S4) ───────────────

#[cfg(test)]
mod mq3v2_symmetric_tests {
    use super::hfq_test_fixture::{write_min_hfq, write_min_hfq_with_meta};
    use super::*;

    /// One 104-byte MQ3G256V2 group with symmetric zeros for scale `d`.
    fn sym_group(d: f32) -> [u8; 104] {
        let mut g = [0u8; 104];
        if d == 0.0 {
            // d=0, z=-0, all code 4
            let z = half::f16::from_f32(-0.0).to_bits().to_le_bytes();
            g[0..2].copy_from_slice(&0u16.to_le_bytes());
            g[2..4].copy_from_slice(&z);
            g[4..6].copy_from_slice(&0u16.to_le_bytes());
            g[6..8].copy_from_slice(&z);
            for chunk in 0..32 {
                let o = 8 + chunk * 3;
                g[o..o + 3].copy_from_slice(&MQ3V2_ALL_CODE4_OCTET);
            }
        } else {
            let d_bits = half::f16::from_f32(d).to_bits();
            let d_f = half::f16::from_bits(d_bits).to_f32();
            let z_bits = half::f16::from_f32(-4.0 * d_f).to_bits();
            let db = d_bits.to_le_bytes();
            let zb = z_bits.to_le_bytes();
            g[0..2].copy_from_slice(&db);
            g[2..4].copy_from_slice(&zb);
            g[4..6].copy_from_slice(&db);
            g[6..8].copy_from_slice(&zb);
            // Non-degenerate payload: pack codes 0..7 repeating (any valid 3-bit).
            for chunk in 0..32 {
                let mut qq = [0u8; 8];
                for j in 0..8 {
                    qq[j] = (j as u8) & 7;
                }
                let b0 = (qq[0] & 7) | ((qq[1] & 7) << 3) | ((qq[2] & 3) << 6);
                let b1 = ((qq[2] >> 2) & 1)
                    | ((qq[3] & 7) << 1)
                    | ((qq[4] & 7) << 4)
                    | ((qq[5] & 1) << 7);
                let b2 = ((qq[5] >> 1) & 3) | ((qq[6] & 7) << 2) | ((qq[7] & 7) << 5);
                let o = 8 + chunk * 3;
                g[o] = b0;
                g[o + 1] = b1;
                g[o + 2] = b2;
            }
        }
        g
    }

    fn bad_zero_group(d: f32) -> [u8; 104] {
        let mut g = sym_group(d);
        // Corrupt half-0 zero to something other than -4*d.
        let wrong = half::f16::from_f32(1.0).to_bits().to_le_bytes();
        g[2..4].copy_from_slice(&wrong);
        g
    }

    #[test]
    fn mq3v2_symmetric_marker_absent_is_false() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("abs.hfq");
        let g = sym_group(0.25);
        write_min_hfq(&path, 9, &[("w", 49, &[1, 256], &g)]);
        let f = HfqFile::open(&path).unwrap();
        assert!(!f.mq3v2_symmetric());
        // Validator is a no-op on unmarked files with respect to the marker
        // gate; groups are still checked when present so a deliberate call on
        // a well-formed symmetric body returns Ok.
        assert!(f.validate_mq3v2_symmetric_groups().is_ok());
    }

    #[test]
    fn mq3v2_symmetric_marker_present_and_groups_ok() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sym.hfq");
        let mut body = Vec::new();
        body.extend_from_slice(&sym_group(0.25));
        body.extend_from_slice(&sym_group(0.0)); // degenerate half path
        write_min_hfq_with_meta(
            &path,
            9,
            br#"{"mq3v2.symmetric":1}"#,
            &[("proj.weight", 49, &[2, 256], &body)],
        );
        let f = HfqFile::open(&path).unwrap();
        assert!(f.mq3v2_symmetric());
        f.validate_mq3v2_symmetric_groups().unwrap();
    }

    #[test]
    fn mq3v2_symmetric_wrong_zero_fails() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("badz.hfq");
        let g = bad_zero_group(0.25);
        write_min_hfq_with_meta(
            &path,
            9,
            br#"{"mq3v2.symmetric":1}"#,
            &[("bad.weight", 49, &[1, 256], &g)],
        );
        let err = match HfqFile::open(&path) {
            Ok(_) => panic!("expected open failure on wrong zero"),
            Err(e) => e.to_string(),
        };
        assert!(
            err.contains("bad.weight") && err.contains("group 0"),
            "expected precise tensor/group error, got: {err}"
        );
    }

    #[test]
    fn mq3v2_symmetric_marker_without_qt49_fails() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("noqt.hfq");
        write_min_hfq_with_meta(
            &path,
            9,
            br#"{"mq3v2.symmetric":1}"#,
            &[("norm.weight", 3, &[4], &[0u8; 8])], // f16, not qt49
        );
        let err = match HfqFile::open(&path) {
            Ok(_) => panic!("expected open failure when marker set without qt49"),
            Err(e) => e.to_string(),
        };
        assert!(
            err.contains("no qt=49") || err.contains("no qt49"),
            "expected no-qt49 error, got: {err}"
        );
    }

    #[test]
    fn mq3v2_symmetric_validator_reports_group_index() {
        // Marker absent so open succeeds; validator still walks qt49 bodies.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("val.hfq");
        let mut body = Vec::new();
        body.extend_from_slice(&sym_group(0.5));
        body.extend_from_slice(&bad_zero_group(0.5));
        write_min_hfq(&path, 9, &[("t.weight", 49, &[2, 256], &body)]);
        let f = HfqFile::open(&path).unwrap();
        assert!(!f.mq3v2_symmetric());
        let err = f.validate_mq3v2_symmetric_groups().unwrap_err();
        assert!(
            err.contains("t.weight") && err.contains("group 1"),
            "expected group 1 error, got: {err}"
        );
    }

    #[test]
    #[ignore = "real multi-GB HFQ artifacts; run with --ignored"]
    fn mq3v2_symmetric_real_b1a_artifact_passes() {
        let path = std::path::Path::new(
            "/home/kaden/qcal/qat/v3/mi300x2/qwen3.8-27b.b1a.mq3v2-sym.base.hfq",
        );
        assert!(path.is_file(), "missing B1a artifact at {}", path.display());
        let f = HfqFile::open(path).expect("B1a open");
        assert!(f.mq3v2_symmetric(), "B1a must carry mq3v2.symmetric=1");
        f.validate_mq3v2_symmetric_groups()
            .expect("B1a qt49 symmetric groups must validate");
    }

    #[test]
    #[ignore = "real multi-GB HFQ artifacts; run with --ignored"]
    fn mq3v2_symmetric_real_asymmetric_base_marker_false() {
        let path =
            std::path::Path::new("/home/kaden/qcal/ladder-v2/artifacts/qwen3.8-27b.mq3v2.base.hfq");
        assert!(
            path.is_file(),
            "missing asymmetric base at {}",
            path.display()
        );
        let f = HfqFile::open(path).expect("base open");
        assert!(
            !f.mq3v2_symmetric(),
            "asymmetric ladder base must report marker=false"
        );
    }
}

// ─── mq4v2.symmetric sampler vs the Inkling-2 `qt44-padded-awq-v1` embed ────

#[cfg(test)]
mod mq4v2_symmetric_inkling_xts_tests {
    use super::hfq_test_fixture::write_min_hfq_with_meta;
    use super::*;

    /// One 136-byte qt44 group with equal halves; `symmetric` picks z = f16(-8d)
    /// versus an affine z = 1.0 (the incumbent embedding).
    fn qt44_group(symmetric: bool) -> [u8; 136] {
        let mut g = [0u8; 136];
        let d = half::f16::from_f32(0.25);
        let z = if symmetric {
            half::f16::from_f32(-8.0 * d.to_f32())
        } else {
            half::f16::from_f32(1.0)
        };
        for half_idx in 0..2 {
            g[half_idx * 4..half_idx * 4 + 2].copy_from_slice(&d.to_bits().to_le_bytes());
            g[half_idx * 4 + 2..half_idx * 4 + 4].copy_from_slice(&z.to_bits().to_le_bytes());
        }
        g
    }

    const XTS_META: &[u8] =
        br#"{"mq4v2.symmetric":1,"hipfire_inkling2_mq4_layout":"qt44-padded-awq-v1"}"#;
    const PLAIN_META: &[u8] = br#"{"mq4v2.symmetric":1}"#;

    fn open_with(arch_id: u32, meta: &[u8], with_sym: bool) -> Result<HfqFile, String> {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x.hfq");
        let affine = qt44_group(false);
        let sym = qt44_group(true);
        let mut tensors: Vec<(&str, u8, &[u32], &[u8])> =
            vec![("model.llm.embed.weight", 44, &[1, 256], &affine)];
        if with_sym {
            for name in ["a.weight", "b.weight"] {
                tensors.push((name, 44, &[1, 256], &sym));
            }
        }
        write_min_hfq_with_meta(&path, arch_id, meta, &tensors);
        HfqFile::open(&path).map_err(|e| e.to_string())
    }

    #[test]
    fn arch24_xts_layout_opens_with_affine_embed_first() {
        let f = open_with(24, XTS_META, true).expect("arch-24 XTS file must open");
        assert!(f.mq4v2_symmetric());
    }

    #[test]
    fn arch24_without_layout_key_still_fails_on_affine_embed() {
        let err = open_with(24, PLAIN_META, true).err().expect("must fail");
        assert!(err.contains("model.llm.embed.weight"), "{err}");
    }

    #[test]
    fn non_arch24_file_with_layout_key_is_unchanged() {
        let err = open_with(9, XTS_META, true).err().expect("must fail");
        assert!(err.contains("model.llm.embed.weight"), "{err}");
    }

    #[test]
    fn arch24_xts_embed_only_has_nothing_to_sample() {
        let err = open_with(24, XTS_META, false).err().expect("must fail");
        assert!(err.contains("no qt=44 groups"), "{err}");
    }

    #[test]
    fn arch24_xts_still_rejects_an_asymmetric_non_embed_tensor() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bad.hfq");
        let affine = qt44_group(false);
        write_min_hfq_with_meta(
            &path,
            24,
            XTS_META,
            &[
                ("model.llm.embed.weight", 44, &[1, 256], &affine),
                ("w.weight", 44, &[1, 256], &affine),
            ],
        );
        let err = HfqFile::open(&path).err().expect("must fail").to_string();
        assert!(err.contains("w.weight"), "{err}");
    }
}
