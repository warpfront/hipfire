// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Allocation red zones for the C1 oracle (gate 2 "guards").
//!
//! C0 could only compare the rows inside each KV plane. Here every mutable per-load allocation a decode
//! step can name (each K/V plane, each conv history, the two FA2 scratch tensors) is re-homed right after
//! the load: its bytes move into the middle of ONE exact `hipMalloc` (a registered, `Malloc`-kind
//! allocation, so the owned ledger sees a normal parent allocation), with [`GUARD`] bytes of a per-plane
//! deterministic pattern on each side, and the loader's own tensor is replaced by a borrowed view of exactly
//! the logical plane (`rows * row_bytes`). Kernels, snapshots and restores see the same logical tensor as
//! before; a write that leaves the plane at either end lands in a guard and [`GuardSet::verify`] names the
//! plane, the end and the byte.
//!
//! The decode arena slab is allocated by `ensure_decode_arena` and cannot be wrapped from a test: its
//! alignment gaps are covered by the equal-seed full-slab compare (C0), nothing outside it is.

use crate::Rng;
use hipfire_arch_inkling2::arch_model::Inkling2Bundle;
use rdna_compute::{DType, Gpu, GpuTensor};

/// Guard bytes on each side of a plane (a multiple of the 4 KiB page, many rows of either codec).
pub const GUARD: usize = 32 * 1024;

fn fnv(s: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// The deterministic guard pattern of a plane name and end (never constant, so a stray write of any single
/// value cannot equal it everywhere).
pub fn pattern(name: &str, tail: bool) -> Vec<u8> {
    let salt = if tail {
        0xD1B5_4A32_D192_ED03u64
    } else {
        0x8CB9_2BA7_2F3D_8DD7u64
    };
    let mut r = Rng(fnv(name) ^ salt | 1);
    let mut v = vec![0u8; GUARD];
    r.fill(&mut v);
    v
}

pub struct Guard {
    pub name: String,
    /// The owning allocation (`GUARD + plane + GUARD`).
    pub parent: GpuTensor,
    head: GpuTensor,
    tail: GpuTensor,
    want_head: Vec<u8>,
    want_tail: Vec<u8>,
    pub plane_bytes: usize,
}

#[derive(Default)]
pub struct GuardSet {
    pub guards: Vec<Guard>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GuardHit {
    pub name: String,
    pub tail: bool,
    pub off: usize,
    pub want: u8,
    pub got: u8,
}

fn view(parent: &GpuTensor, off: usize, len: usize, shape: Vec<usize>, dtype: DType) -> GpuTensor {
    GpuTensor {
        buf: parent.buf.byte_view(off, len),
        shape,
        dtype,
    }
}

impl GuardSet {
    fn wrap(&mut self, gpu: &mut Gpu, t: &mut GpuTensor, name: String) {
        let len = t.byte_size();
        assert_eq!(len % 4, 0, "{name}: plane bytes not word aligned");
        let content = gpu.download_raw_bytes(t).expect("guard: read the plane");
        let total = GUARD + len + GUARD;
        let parent = gpu
            .alloc_tensor_exact(&[total / 4], DType::F32)
            .unwrap_or_else(|e| panic!("guard: exact allocation of {total} B for {name}: {e:?}"));
        let (want_head, want_tail) = (pattern(&name, false), pattern(&name, true));
        let mut img = Vec::with_capacity(total);
        img.extend_from_slice(&want_head);
        img.extend_from_slice(&content);
        img.extend_from_slice(&want_tail);
        gpu.memcpy_htod_auto(&parent.buf, &img)
            .expect("guard: seed the parent");
        let plane = view(&parent, GUARD, len, t.shape.clone(), t.dtype);
        let head = view(&parent, 0, GUARD, vec![GUARD / 4], DType::F32);
        let tail = view(&parent, GUARD + len, GUARD, vec![GUARD / 4], DType::F32);
        let old = std::mem::replace(t, plane);
        gpu.free_tensor(old)
            .expect("guard: free the loader's plane");
        self.guards.push(Guard {
            name,
            parent,
            head,
            tail,
            want_head,
            want_tail,
            plane_bytes: len,
        });
    }

    /// Re-home every mutable per-load allocation of the decode state. Call right after the load, before any
    /// arena, plan or step exists (nothing caches a plane address yet).
    pub fn install(b: &mut Inkling2Bundle, gpu: &mut Gpu) -> Self {
        let gs = b.gpu_state.as_mut().expect("gpu state");
        let mut set = GuardSet::default();
        for v in 0..gs.k_cache.len() {
            for h in 0..gs.k_cache[v].len() {
                set.wrap(gpu, &mut gs.k_cache[v][h], format!("K v{v} p{h}"));
            }
            for h in 0..gs.v_cache[v].len() {
                set.wrap(gpu, &mut gs.v_cache[v][h], format!("V v{v} p{h}"));
            }
            set.wrap(gpu, &mut gs.conv[v], format!("conv v{v}"));
        }
        set.wrap(gpu, &mut gs.fa2_lse, "fa2 lse".into());
        set.wrap(gpu, &mut gs.fa2_oacc, "fa2 oacc".into());
        set
    }

    /// Bytes of guard checked by one [`Self::verify`].
    pub fn guard_bytes(&self) -> u64 {
        (self.guards.len() * 2 * GUARD) as u64
    }

    pub fn plane_bytes(&self) -> u64 {
        self.guards.iter().map(|g| g.plane_bytes as u64).sum()
    }

    /// Every guard byte against its pattern. `Ok(bytes checked)`, or the first hits.
    pub fn verify(&self, gpu: &Gpu) -> Result<u64, Vec<GuardHit>> {
        let mut hits = Vec::new();
        for g in &self.guards {
            for (tail, t, want) in [
                (false, &g.head, &g.want_head),
                (true, &g.tail, &g.want_tail),
            ] {
                let got = gpu.download_raw_bytes(t).expect("guard: read");
                if got != *want {
                    if let Some(off) = got.iter().zip(want).position(|(a, b)| a != b) {
                        hits.push(GuardHit {
                            name: g.name.clone(),
                            tail,
                            off,
                            want: want[off],
                            got: got[off],
                        });
                    }
                }
            }
        }
        if hits.is_empty() {
            Ok(self.guard_bytes())
        } else {
            Err(hits)
        }
    }

    /// Mechanism (d), guard sensitivity: flip one byte of one guard (index `i`, end `tail`, byte `off`).
    pub fn poke(&self, gpu: &Gpu, i: usize, tail: bool, off: usize) {
        let g = &self.guards[i];
        let (t, want) = if tail {
            (&g.tail, &g.want_tail)
        } else {
            (&g.head, &g.want_head)
        };
        gpu.memcpy_htod_auto(&t.buf.byte_view(off, 1), &[want[off] ^ 0x01])
            .expect("guard: flip");
    }

    /// Undo [`Self::poke`].
    pub fn unpoke(&self, gpu: &Gpu, i: usize, tail: bool, off: usize) {
        let g = &self.guards[i];
        let (t, want) = if tail {
            (&g.tail, &g.want_tail)
        } else {
            (&g.head, &g.want_head)
        };
        gpu.memcpy_htod_auto(&t.buf.byte_view(off, 1), &[want[off]])
            .expect("guard: unflip");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patterns_are_per_plane_per_end_and_never_constant() {
        let a = pattern("K v0 p0", false);
        assert_eq!(a.len(), GUARD);
        assert_ne!(a, pattern("K v0 p0", true));
        assert_ne!(a, pattern("K v0 p1", false));
        assert_eq!(a, pattern("K v0 p0", false));
        assert!(a.iter().any(|&x| x != a[0]));
        assert_eq!(GUARD % 4096, 0);
    }
}
