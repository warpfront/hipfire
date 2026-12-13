### Fixes: hip-bridge VMM TLB flush poke on gfx1151

- **Fixed: enable the in-tree amdgpu VMM TLB flush poke for every VMM map on
  gfx1151 (HIPF-985).** On Strix Halo (`gfx1151`, in-tree Linux `7.3.1`),
  compute page tables use CPU updates, but the in-tree `DRM_IOCTL_AMDGPU_GEM_VA`
  path never calls `amdgpu_vm_flush_compute_tlb`. Reused VMM VAs silently
  clobber the first physical handle (100/100 handles at 2 MiB and 50/50 at
  64 MiB without the poke; 0/100 with it), and fresh VMM maps can hit a
  `PERMISSION_FAULTS: 0x5` write fault after PDE updates or page-table moves.
  `VMM_TLB_POKE_ARCHS` now includes `gfx1151`, and `VMM_TLB_POKE_FRESH_ARCHS`
  pokes after every VMM map on `gfx1151` under the in-tree driver (~153 us per
  map idle, ~181 us under active memset load). Large-BAR discrete cards
  (`gfx1100`, `gfx1200`, `gfx1201`) keep reuse-only behavior, and `amdgpu-dkms`
  is unchanged. Also strengthen `vmm_va_reuse_reads_back_its_own_pages_hw` to
  pre-create three handles before the reuse loop and verify handle 0 through a
  fresh VA, so `HIPFIRE_VMM_TLB_POKE=0` fails on `gfx1151`.
