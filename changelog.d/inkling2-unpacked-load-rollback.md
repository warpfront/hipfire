### Fixes: Inkling-2-Mini load rollback and KV admission with unpacked weights

- **Fixed: a refused or failed Inkling-2-Mini load returns its weights to HIP
  when they were not slab-packed.** This is a product fix, not lab-only: the
  default packed load was never affected, but the incumbent runs unpacked under
  `HIPFIRE_WEIGHT_SLAB=off`, and whenever the allocation registry is on
  (`HIPFIRE_RAILGUN_CHECK` other than `off`, or `HIPFIRE_RAILGUN_DIGEST=1`; the
  lab owned route turns it on too), because the registry turns weight-slab
  packing off. Such a load holds every weight as its own allocation, and rolling
  it back parked each tensor of at most 64 MiB in the buffer pool, which the
  next load's direct quantized-weight uploads cannot reclaim: an in-process
  retry after a KV-admission refusal ran out of memory in layer 6 with
  19,069 MiB parked. The rollback now drains what it parked. This covers
  Inkling-2 loads only; other architectures are unchanged.
- **Fixed: Inkling-2-Mini KV admission counts pool-parked bytes only after
  returning them to HIP.** The exact Q8 planes allocate straight from HIP and
  cannot reclaim the pool, so a request admitted on parked bytes could fail
  mid-allocation (the F16 planes and the τ table go through the pool and could).
  The pool is drained before the first state allocation when the admission
  needed the credit, and the request is refused (with the same
  `this device admits max_seq <= N` text) when HIP still reports too little.
  Admitted `max_seq` values are unchanged.
