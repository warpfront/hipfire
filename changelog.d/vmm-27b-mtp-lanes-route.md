### Fixes

- Qwen3.6/3.8-27B on gfx1201 with `serve.vmm_batch` and MTP: when two or more requests ran in MTP lanes together, each one failed after its first token with `kernel "tape_copy_batched" is outside this load's planned kernel route`. The load's kernel plan was missing three kernels the shared MTP check uses. They are now part of the MTP plan, so shared MTP lanes run and every request gets the same text it gets alone. Broken since v0.4.2.
