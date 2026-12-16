### Changes

- **PeaceMaker x86-64 backend: committed the hermetic qt53 rustc object fixture (`qt53.o`).** The object is the AVX-512 qt53 `k = 640` cached row dot (`hipfire-cpu`'s `x86_512::mq4g128v2_row_dot_cached`) compiled once with the pinned `rustc 1.98.1` (LLVM 22.1.8), with its SHA-256, input hashes, tool versions and a forms and relocation receipt (`qt53-forms.json`) beside it. No product code changes; the object is never linked or executed.
