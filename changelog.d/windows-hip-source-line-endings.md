### Fixed

- Windows checkouts keep embedded HIP kernel sources on LF, preventing a kernel precompile panic with Git's `core.autocrlf=true`. The gfx1100 source assembler also handles existing CRLF copies of its guarded kernels.
